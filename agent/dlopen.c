#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "session.h"
#include "attach_callback.h"
#include "process_filter.h"
#include <dlfcn.h>
#include <errno.h>
#include <stdlib.h>
#include <unistd.h>

typedef void (*control_fn)(const char *);

static _Thread_local unsigned depth __attribute__((tls_model("initial-exec")));

void loader_depth(int delta)
{
	depth += delta;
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
	if (!sink && !session_idle())
		return;
	const BootstrapConfig *cfg = agent_config();
	const char *output = cfg->has_log_output ? cfg->log_output : NULL;
	// The session selects output. No local descriptor is opened, even
	// when the collector requests console diagnostics.
	set_agent_logger(sink && *sink ? sink : output);
}

int attach_handlers(bpftime_attach_ctx *ctx)
{
	bool previous = current_thread_attach_callbacks_suppressed;
	current_thread_attach_callbacks_suppressed = true;
	int failed = 0;
	int rc = bpftime_attach_ctx_init_from_handlers(ctx, &failed);
	current_thread_attach_callbacks_suppressed = previous;
	return rc < 0 ? rc : failed;
}

#ifdef __APPLE__
bool preload_ready(void)
{
	// Darwin can run this initializer before the runtime initializer.
	// Snapshot the environment before checking filters or the SHM name.
	BootstrapConfig *cfg = (BootstrapConfig *)agent_config();
	bpftime_rs_bootstrap_config(cfg);
	return !skip_agent(NULL) && bpftime_rs_shm_exists(cfg->global_shm_name);
}
#endif

__attribute__((visibility("default"))) void bpftime_agent_control(const char *);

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
	return original_main(argc, argv, envp);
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
static bool wrong_arch(const char *path, ElfW(Ehdr) * hdr)
{
	int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
	if (fd < 0)
		return false;
	ssize_t n = read(fd, hdr, sizeof(*hdr));
	close(fd);
	if (n < EI_NIDENT || memcmp(hdr->e_ident, ELFMAG, SELFMAG))
		return false;
	if (hdr->e_ident[EI_CLASS] ==
	    (sizeof(void *) == 8 ? ELFCLASS32 : ELFCLASS64))
		return true;
	if (n != sizeof(*hdr))
		return false;
#if defined(__x86_64__)
	return hdr->e_machine != EM_X86_64;
#elif defined(__aarch64__)
	return hdr->e_machine != EM_AARCH64;
#elif defined(__riscv)
	return hdr->e_machine != EM_RISCV;
#else
	return false;
#endif
}

static void *search_dirs(dlopen_fn open_dso, const char *name, int flags,
			 Dl_serinfo *dirs, ElfW(Ehdr) * hdr)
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
		if (access(path, F_OK) || wrong_arch(path, hdr))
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

	// These three lookups never overlap. Reuse one stack slot.
	union {
		Dl_info info;
		Dl_serinfo size;
		ElfW(Ehdr) hdr;
	} lookup;
	void *map = NULL;
	if (!dladdr1(caller, &lookup.info, &map, RTLD_DL_LINKMAP) || !map)
		return open_dso(name, flags);
	if (!origin && (dlinfo(map, RTLD_DI_SERINFOSIZE, &lookup.size) ||
			lookup.size.dls_size < sizeof(lookup.size) ||
			lookup.size.dls_size > SIZE_MAX - PATH_MAX))
		return open_dso(name, flags);
	size_t bytes = PATH_MAX + (origin ? PATH_MAX : lookup.size.dls_size);
	void *buf = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
			 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (buf == MAP_FAILED)
		return open_dso(name, flags);
	void *handle;
	if (origin) {
		handle = open_dso(expand_origin(map, name, buf), flags);
	} else {
		Dl_serinfo *dirs = buf;
		dirs->dls_size = lookup.size.dls_size;
		dirs->dls_cnt = lookup.size.dls_cnt;
		handle = dlinfo(map, RTLD_DI_SERINFO, dirs) ?
				 open_dso(name, flags) :
				 search_dirs(open_dso, name, flags, dirs,
					     &lookup.hdr);
	}
	munmap(buf, bytes);
	return handle;
}

__attribute__((visibility("default"))) void *dlopen(const char *name, int flags)
{
	const void *caller = __builtin_return_address(0);
	bool refresh =
		name && !(flags & RTLD_NOLOAD) && !depth && active_here();
	++depth;
	static _Atomic(dlopen_fn) cached;
	dlopen_fn open_dso = cached;
	if (!open_dso) {
		open_dso = dlsym(RTLD_NEXT, "dlopen");
		if (open_dso)
			cached = open_dso;
	}
	void *handle = NULL;
	if (open_dso)
		handle = name ? open_by_name(open_dso, name, flags, caller) :
				open_dso(NULL, flags);
	if (refresh && handle && !ipc_pending)
		update_session(SESSION_LATE, NULL);
	--depth;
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
bool delegate_to_resident(const char *data)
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
