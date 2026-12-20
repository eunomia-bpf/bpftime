#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "session.h"
#include "process_filter.h"
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

typedef void (*control_fn)(const char *);

// The text transformer also sets this flag when loading an injected copy.
bool injected_with_frida = true;

enum agent_state { UNINITIALIZED, INITIALIZING, READY, UPDATING, EXITING };
static _Atomic enum agent_state state;
static _Atomic pid_t agent_pid;
static _Atomic pthread_t updating_tid;
static pid_t session_pid;
static _Thread_local unsigned loader_depth
	__attribute__((tls_model("initial-exec")));

void set_agent_pid(pid_t pid)
{
	atomic_store_explicit(&agent_pid, pid, memory_order_release);
}

// Read the startup snapshot without changing the environment for children.
bool skip_agent(const char *argv0)
{
	const BootstrapConfig *cfg = agent_config();
	return cfg->invalid_process_filter ||
	       skip_current_process(cfg->deny_process, cfg->allow_process,
				    argv0);
}

void configure_logger(const char *sink)
{
	if (!sink && state != UNINITIALIZED)
		return;
	const BootstrapConfig *cfg = agent_config();
	const char *output = cfg->has_log_output ? cfg->log_output : NULL;
	// The session selects output. No local descriptor is opened, even
	// when the collector requests console diagnostics.
	set_agent_logger(sink && *sink ? sink : output);
}

void quiesce_agent_for_process_exit(void)
{
	// A host lock held by this thread (e.g. stderr) can block detach.
	// Give an in-flight update at most one second to finish.
	struct timespec deadline, now;
	bool timed = clock_gettime(CLOCK_MONOTONIC, &deadline) == 0;
	if (timed)
		++deadline.tv_sec;
	enum agent_state current = state;
	for (;;) {
		if (current == EXITING)
			return;
		// Only the updater itself or a fork child can skip the wait.
		if (current == UPDATING && session_pid == getpid() &&
		    updating_tid != pthread_self()) {
			// Leave teardown to the OS if the updater still owns the session.
			if (!timed || clock_gettime(CLOCK_MONOTONIC, &now) ||
			    now.tv_sec > deadline.tv_sec ||
			    (now.tv_sec == deadline.tv_sec &&
			     now.tv_nsec >= deadline.tv_nsec))
				return;
			sched_yield();
			current = state;
			continue;
		}
		if (atomic_compare_exchange_strong(&state, &current, EXITING))
			break;
	}
	quiesce_callbacks();
}

// Serialize control and late attachment without waiting on the host loader.
// Only READY publishes a fully constructed context. Exit takes precedence.
int update_session(enum session_op op, const char *data)
{
	enum agent_state expected = READY;
	if (!atomic_compare_exchange_strong(&state, &expected, UPDATING))
		return expected == UPDATING ? SESSION_BUSY : -EINVAL;

	updating_tid = pthread_self();
	++loader_depth;
	int rc = 0;
	// Recheck after dlopen in case of detach or fork.
	if (op != SESSION_LATE_ATTACH ||
	    atomic_load_explicit(&agent_pid, memory_order_acquire) == getpid())
		rc = apply_session_update(op, data);
	--loader_depth;
	updating_tid = 0;
	expected = UPDATING;
	atomic_compare_exchange_strong(&state, &expected, READY);
	return rc;
}

static void request_refresh(const char *data)
{
	if (update_session(SESSION_REFRESH, data) != SESSION_BUSY)
		return;
#ifdef __linux__
	// Injection can race a host load before the IPC worker has started.
	start_agent_ipc();
	forward_refresh(data);
#endif
}

__attribute__((visibility("default"))) void
bpftime_agent_control(const char *data)
{
	injected_with_frida = true;
	configure_logger(NULL);
	request_refresh(data);
}

void bpftime_agent_main(const char *data, int *stay_resident)
{
	injected_with_frida = true;
	start_agent(data, stay_resident);
}

#ifdef __linux__
#include <limits.h>
#include <link.h>
#include <fcntl.h>
#include <sys/mman.h>

typedef int (*main_fn)(int, char **, char **);
static main_fn original_main;

int bpftime_hooked_main(int argc, char **argv, char **envp)
{
	start_preload();
	int rc = original_main(argc, argv, envp);
	quiesce_agent_for_process_exit();
	return rc;
}

int __libc_start_main(main_fn main, int argc, char **argv, main_fn init,
		      void (*fini)(void), void (*rtld_fini)(void),
		      void *stack_end)
{
	original_main = main;
	__typeof__(&__libc_start_main) orig =
		dlsym(RTLD_NEXT, "__libc_start_main");
	if (!skip_agent(argc > 0 && argv ? argv[0] : NULL))
		main = bpftime_hooked_main;
	return orig(main, argc, argv, init, fini, rtld_fini, stack_end);
}

typedef void *(*dlopen_fn)(const char *, int);

// Only ORIGIN depends on the calling object. Keep LIB and PLATFORM for
// ld.so's own token expansion (multiarch directory and CPU selection).
static const char *expand_origin(struct link_map *map, const char *name,
				 char *path)
{
	char *origin = path + PATH_MAX;
	// The main executable can have a lazy, still-null l_origin.
	if (!map->l_name || !*map->l_name) {
		ssize_t n = readlink("/proc/self/exe", origin, PATH_MAX);
		if (n <= 0 || n == PATH_MAX)
			return name;
		origin[n] = 0;
		char *slash = strrchr(origin, '/');
		if (!slash)
			return name;
		*slash = 0;
	} else if (dlinfo(map, RTLD_DI_ORIGIN, origin)) {
		return name;
	}
	size_t len = strlen(origin), used = 0;
	for (const char *p = name; *p;) {
		size_t token = 0;
		if (!strncmp(p, "${ORIGIN}", 9))
			token = 9;
		else if (!strncmp(p, "$ORIGIN", 7) &&
			 !(p[7] == '_' || (p[7] >= '0' && p[7] <= '9') ||
			   (p[7] >= 'A' && p[7] <= 'Z') ||
			   (p[7] >= 'a' && p[7] <= 'z')))
			token = 7;
		size_t n = token ? len : 1;
		if (n >= PATH_MAX - used)
			return name;
		memcpy(path + used, token ? origin : p, n);
		used += n;
		p += token ? token : 1;
	}
	path[used] = 0;
	return path;
}

// Skip only confirmed ELF mismatches before loading. After a failure
// the pathname may already refer to a different file. Preserve dlerror().
static bool wrong_arch(const char *path)
{
	ElfW(Ehdr) hdr;
	int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	if (fd < 0)
		return false;
	ssize_t n = read(fd, &hdr, sizeof(hdr));
	close(fd);
	if (n < EI_NIDENT || memcmp(hdr.e_ident, ELFMAG, SELFMAG))
		return false;
	if (hdr.e_ident[EI_CLASS] ==
	    (sizeof(void *) == 8 ? ELFCLASS32 : ELFCLASS64))
		return true;
	if (n != sizeof(hdr))
		return false;
#if defined(__x86_64__)
	return hdr.e_machine != EM_X86_64;
#elif defined(__aarch64__)
	return hdr.e_machine != EM_AARCH64;
#elif defined(__riscv)
	return hdr.e_machine != EM_RISCV;
#else
	return false;
#endif
}

static void *search_dirs(dlopen_fn open_dso, const char *name, int flags,
			 Dl_serinfo *dirs)
{
	char *path = (char *)dirs + dirs->dls_size;
	size_t len = strlen(name);
	for (unsigned i = 0; i < dirs->dls_cnt; ++i) {
		const Dl_serpath *entry = &dirs->dls_serpath[i];
		if (!entry->dls_name || (entry->dls_flags & LA_SER_DEFAULT))
			continue;
		size_t n = strlen(entry->dls_name);
		if (n + len + 2 > PATH_MAX)
			continue;
		memcpy(path, entry->dls_name, n);
		path[n] = '/';
		memcpy(path + n + 1, name, len + 1);
		if (access(path, F_OK) || wrong_arch(path))
			continue;
		return open_dso(path, flags);
	}
	return open_dso(name, flags);
}

// The caller may have a very small stack. Use private, reentrant scratch
// only for token expansion and a cold search through the caller's RUNPATH.
static void *open_by_name(dlopen_fn open_dso, const char *name, int flags,
			  const void *caller)
{
	bool origin = strstr(name, "$ORIGIN") || strstr(name, "${ORIGIN}");
	if (!origin) {
		if (strchr(name, '/') || (flags & RTLD_NOLOAD))
			return open_dso(name, flags);
		void *handle = open_dso(name, flags | RTLD_NOLOAD);
		if (handle)
			return handle;
		(void)dlerror();
	}

	Dl_info info;
	void *map = NULL;
	Dl_serinfo size;
	if (!dladdr1(caller, &info, &map, RTLD_DL_LINKMAP) || !map)
		return open_dso(name, flags);
	if (!origin && (dlinfo(map, RTLD_DI_SERINFOSIZE, &size) ||
			size.dls_size < sizeof(size) ||
			size.dls_size > SIZE_MAX - PATH_MAX))
		return open_dso(name, flags);
	size_t bytes = PATH_MAX + (origin ? PATH_MAX : size.dls_size);
	void *buf = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
			 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (buf == MAP_FAILED)
		return open_dso(name, flags);
	void *handle;
	if (origin) {
		handle = open_dso(expand_origin(map, name, buf), flags);
	} else {
		Dl_serinfo *dirs = buf;
		dirs->dls_size = size.dls_size;
		dirs->dls_cnt = size.dls_cnt;
		handle = dlinfo(map, RTLD_DI_SERINFO, dirs) ?
				 open_dso(name, flags) :
				 search_dirs(open_dso, name, flags, dirs);
	}
	munmap(buf, bytes);
	return handle;
}

static void *dlopen_as_caller(const char *name, int flags, const void *caller)
{
	static dlopen_fn cached;
	dlopen_fn open_dso = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
	if (!open_dso) {
		open_dso = (dlopen_fn)dlsym(RTLD_NEXT, "dlopen");
		if (!open_dso)
			return NULL;
		__atomic_store_n(&cached, open_dso, __ATOMIC_RELEASE);
	}
	if (!name)
		return open_dso(name, flags);
	return open_by_name(open_dso, name, flags, caller);
}

__attribute__((visibility("default"))) void *dlopen(const char *name, int flags)
{
	const void *caller = __builtin_return_address(0);
	pid_t pid = atomic_load_explicit(&agent_pid, memory_order_acquire);
	if (!pid || pid != getpid() || loader_depth)
		return dlopen_as_caller(name, flags, caller);

	++loader_depth;
	void *handle = dlopen_as_caller(name, flags, caller);
	if (handle && name && !(flags & RTLD_NOLOAD) && !ipc_pending)
		update_session(SESSION_LATE_ATTACH, NULL);
	--loader_depth;
	return handle;
}

struct control_search {
	const char *self;
	control_fn found;
};

static int visit_module(struct dl_phdr_info *info, size_t size, void *data)
{
	struct control_search *ctx = data;
	const char *name = info->dlpi_name;
	if (!name || !*name || (ctx->self && !strcmp(name, ctx->self)))
		return 0;
	void *h = dlopen(name, RTLD_NOLOAD | RTLD_NOW);
	if (!h)
		return 0;
	ctx->found = (control_fn)dlsym(h, "bpftime_agent_control");
	dlclose(h);
	return ctx->found && ctx->found != bpftime_agent_control;
}
#endif

// Injection via anonymous fd paths may load more than one copy. Look for
// the resident one in local modules too when RTLD_NEXT cannot see it.
static bool delegate_to_resident(const char *data)
{
#ifdef __linux__
	// Refresh a resident copy before setting up a logger or attach state.
	if (forward_refresh(data))
		return true;
#endif
	configure_logger(NULL);
	control_fn control = dlsym(RTLD_NEXT, "bpftime_agent_control");
#ifdef __linux__
	if (!control || control == bpftime_agent_control) {
		Dl_info self;
		struct control_search ctx = { 0 };
		if (dladdr((void *)bpftime_agent_control, &self))
			ctx.self = self.dli_fname;
		dl_iterate_phdr(visit_module, &ctx);
		control = ctx.found;
	}
#endif
	if (!control || control == bpftime_agent_control)
		return false;
	control(data);
	return true;
}

static void apply_cuda_override(const char *name, const char *value, size_t len)
{
	if (len < 4096) {
		char *buf = strndup(value, len);
		if (!buf)
			return;
		setenv(name, buf, 1);
		free(buf);
	}
}

// Scan without changing the injected string. The first force_reinit wins.
// Only apply CUDA overrides after acquiring the session.
bool parse_injected_args(const char *data, bool apply_overrides)
{
	const char *sep = "; \t";
	while (data && *data) {
		const char *key = data + strspn(data, sep);
		data = key + strcspn(key, sep);
		const char *eq = memchr(key, '=', data - key);
		if (!eq)
			continue;
		const char *value = eq + 1;
		size_t n = eq - key, len = data - value;
		if (apply_overrides) {
			if (token_is(key, n, "cuda_late_ptx_dir"))
				apply_cuda_override("BPFTIME_CUDA_LATE_PTX_DIR",
						    value, len);
			else if (token_is(key, n, "cuda_disable_cuobjdump"))
				apply_cuda_override(
					"BPFTIME_CUDA_DISABLE_CUOBJDUMP", value,
					len);
		} else if (token_is(key, n, "force_reinit")) {
			return token_is(value, len, "1") ||
			       token_is(value, len, "true") ||
			       token_is(value, len, "yes");
		}
	}
	return false;
}

void start_agent(const char *data, int *stay_resident)
{
	pid_t pid = atomic_load_explicit(&agent_pid, memory_order_acquire);
	if ((pid && pid != getpid()) || skip_agent(NULL)) {
		*stay_resident = 0;
		return;
	}
	++loader_depth;
	enum agent_state expected = UNINITIALIZED;
	if (delegate_to_resident(data)) {
		*stay_resident = 0;
	} else if (atomic_compare_exchange_strong(&state, &expected,
						  INITIALIZING)) {
		session_pid = getpid();
		set_agent_pid(session_pid);
		if (init_attach_session(data)) {
			// Published callbacks require a resident library.
			start_agent_ipc();
			atexit(quiesce_agent_for_process_exit);
			*stay_resident = 1;
			setenv("BPFTIME_USED", "1", 0);
			state = READY;
		} else {
			state = UNINITIALIZED;
		}
	} else if (expected != READY && expected != UPDATING) {
		*stay_resident = 0;
	} else if (parse_injected_args(data, false)) {
		request_refresh(data);
		*stay_resident = 1;
	} else
		start_agent_ipc();
	--loader_depth;
}

#ifdef BPFTIME_ENABLE_ROCM_ATTACH
__attribute__((visibility("hidden"))) bool initialize_rocm_agent(void)
{
	injected_with_frida = false;
	// No HIP/HSA initialization or host signal changes during SDK
	// registration.
	if (state == UNINITIALIZED) {
		int resident = 0;
		start_agent("", &resident);
	}
	enum agent_state current = state;
	return current == READY || current == UPDATING;
}
#endif
