#include "static_loader.hpp"
#include <frida-core.h>
#include <gelf.h>
#include <libelf.h>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <string_view>
#include <sys/ptrace.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
extern "C" long __real_ptrace(enum __ptrace_request, ...) noexcept;
extern "C" const unsigned char bpftime_frida_bootstrap_start[], bpftime_frida_bootstrap_end[];

namespace
{
long pt(enum __ptrace_request req, pid_t pid, uintptr_t addr = 0,
	const void *data = nullptr) noexcept
{
	return __real_ptrace(req, pid, (void *)addr, const_cast<void *>(data));
}

bool peek(pid_t pid, uint64_t addr, long &out) noexcept
{
	errno = 0;
	out = pt(PTRACE_PEEKDATA, pid, addr);
	return out != -1 || errno == 0;
}

pid_t wait_child(pid_t pid, int *status, int flags = 0) noexcept
{
	pid_t w;
	do {
		w = waitpid(pid, status, flags);
	} while (w < 0 && errno == EINTR);
	return w;
}

struct ElfInfo {
	dev_t dev = 0;
	ino_t ino = 0;
	std::string path;
	uint64_t entry = 0, first_page = UINT64_MAX, sym = 0;
	bool has_interp = false;
	std::vector<GElf_Phdr> loads;
};

const char *load_elf(const char *path, const char *sym_name, ElfInfo &out)
{
	int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY);
	if (fd < 0) return "unsupported ELF";
	struct stat st {};
	Elf *elf = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0
		? elf_begin(fd, ELF_C_READ, nullptr) : nullptr;
	auto done = [&](const char *e) { if (elf) elf_end(elf); close(fd); return e; };
	GElf_Ehdr eh{};
	size_t phnum = 0;
	if (!elf || !gelf_getehdr(elf, &eh) || gelf_getclass(elf) != ELFCLASS64 ||
	    eh.e_ident[EI_DATA] != ELFDATA2LSB || eh.e_machine != EM_X86_64 ||
	    (eh.e_type != ET_EXEC && eh.e_type != ET_DYN) ||
	    elf_getphdrnum(elf, &phnum) != 0)
		return done("unsupported ELF");
	out.dev = st.st_dev;
	out.ino = st.st_ino;
	out.entry = eh.e_entry;
	// Keep the canonical path so mappings can be matched by name when an
	// overlay filesystem reports a different device in stat and maps.
	if (char *real = realpath(path, nullptr)) {
		out.path = real;
		free(real);
	}
	const uint64_t fsz = st.st_size, pg = getpagesize();
	for (size_t i = 0; i < phnum; ++i) {
		GElf_Phdr ph{};
		if (!gelf_getphdr(elf, i, &ph) || ph.p_offset > fsz ||
		    ph.p_filesz > fsz - ph.p_offset)
			return done("invalid ELF segment");
		out.has_interp |= ph.p_type == PT_INTERP;
		if (ph.p_type != PT_LOAD) continue;
		if (ph.p_memsz < ph.p_filesz || ph.p_memsz > UINT64_MAX - ph.p_vaddr)
			return done("invalid ELF segment");
		out.loads.push_back(ph);
		if (ph.p_offset == 0) out.first_page = ph.p_vaddr & ~(pg - 1);
	}
	if (out.first_page == UINT64_MAX) return done("ELF has no initial load segment");
	if (!sym_name) return done(nullptr);
	for (Elf_Scn *scn = nullptr; (scn = elf_nextscn(elf, scn));) {
		GElf_Shdr sh{}, str{};
		if (!gelf_getshdr(scn, &sh)) return done("invalid ELF section");
		if (sh.sh_type != SHT_DYNSYM) continue;
		if (sh.sh_entsize != sizeof(Elf64_Sym) ||
		    !gelf_getshdr(elf_getscn(elf, sh.sh_link), &str) ||
		    str.sh_type != SHT_STRTAB)
			return done("invalid ELF symbol table");
		for (Elf_Data *d = nullptr; (d = elf_getdata(scn, d));)
			for (size_t i = 0; i < d->d_size / sh.sh_entsize; ++i) {
				GElf_Sym s{};
				if (!gelf_getsym(d, i, &s)) return done("invalid ELF symbol");
				const char *t = elf_strptr(elf, sh.sh_link, s.st_name);
				size_t rem = s.st_name < str.sh_size ? str.sh_size - s.st_name : 0;
				if (!t || !rem || strnlen(t, rem) >= rem)
					return done("invalid ELF symbol");
				if (s.st_shndx != SHN_UNDEF && !strcmp(t, sym_name)) {
					out.sym = s.st_value;
					return done(nullptr);
				}
			}
	}
	return done("required injection symbol is absent");
}

struct Region {
	unsigned long long start, end, off, ino;
	dev_t dev;
	char perm[5];
	std::string path;
	bool has(uint64_t a, size_t n) const { return a >= start && a < end && n <= end - a; }
};

bool read_maps(pid_t pid, std::vector<Region> &out)
{
	out.clear();
	std::ifstream f("/proc/" + std::to_string(pid) + "/maps");
	if (!f) return false;
	for (std::string line; std::getline(f, line);) {
		Region r{};
		unsigned maj = 0, min = 0;
		if (sscanf(line.c_str(), "%llx-%llx %4s %llx %x:%x %llu",
			   &r.start, &r.end, r.perm, &r.off, &maj, &min, &r.ino) != 7 ||
		    r.start >= r.end)
			return false;
		r.dev = makedev(maj, min);
		if (size_t p = line.find('/'); p != std::string::npos)
			r.path = line.substr(p);
		out.push_back(r);
	}
	return true;
}

// Resolve against mappings matching device/inode (or anonymous BSS pages in
// the same PT_LOAD). Returns 0 if unmapped, UINT64_MAX on bounds error.
uint64_t resolve(const std::vector<Region> &maps, const ElfInfo &img,
		 uint64_t val, size_t sz, size_t perm)
{
	const uint64_t pg = getpagesize();
	auto same = [&](const Region &r) {
		if (r.ino != img.ino)
			return false;
		// An overlay filesystem can expose the upper device in stat and
		// the lower device in /proc/pid/maps; match by canonical path
		// and inode in that case.
		return r.dev == img.dev ||
		       (!r.path.empty() && r.path == img.path);
	};
	for (const auto &base : maps) {
		if (base.off || !same(base) || base.start < img.first_page) continue;
		const uint64_t bias = base.start - img.first_page;
		if (val > UINT64_MAX - bias) return UINT64_MAX;
		const uint64_t addr = bias + val;
		for (const auto &ph : img.loads) {
			if (val < ph.p_vaddr || val - ph.p_vaddr >= ph.p_memsz ||
			    sz > ph.p_memsz - (val - ph.p_vaddr))
				continue;
			for (const auto &r : maps) {
				if (!r.has(addr, sz) || r.perm[perm] == '-') continue;
				if (same(r)) return addr;
				if (!r.ino && val >= ph.p_vaddr + ph.p_filesz) {
					const uint64_t fend = bias + ph.p_vaddr + ph.p_filesz;
					if (fend <= UINT64_MAX - pg + 1 &&
					    r.start >= (fend + pg - 1) / pg * pg)
						return addr;
				}
			}
		}
		return UINT64_MAX;
	}
	return 0;
}

struct Launch;
std::atomic<Launch *> active_launch{ nullptr };

struct Launch {
	const ElfInfo &program, &server, &libc;
	const std::string &path, &server_path;
	std::vector<char *> argv, envp;
	std::atomic<int> &child_slot;
	GMainLoop *loop;
	FridaInjector *injector = nullptr;
	pid_t pid = -1;
	int result = 1, pending_sig = 0;
	std::optional<int> reaped;
	bool orig_valid = false, stopped = false, finished = false, bootstrap_err = false;
	uint64_t code_addr = 0, stack_addr = 0;
	long code_word = 0, stack_word = 0;
	user_regs_struct orig{};
	std::vector<unsigned char> xstate;

	void restore() noexcept
	{
		if (!stopped) return;
		// Keep the first failure, but still attempt every restore step and detach.
		const char *failure = nullptr;
		int error = 0;
		auto fail = [&](const char *step, int err = errno) {
			if (!failure) {
				failure = step;
				error = err;
			}
		};
		if (code_addr && pt(PTRACE_POKEDATA, pid, code_addr, (void *)code_word) != 0)
			fail("PTRACE_POKEDATA (code)");
		if (stack_addr && pt(PTRACE_POKEDATA, pid, stack_addr, (void *)stack_word) != 0)
			fail("PTRACE_POKEDATA (stack)");
		if (!xstate.empty()) {
			iovec st{ xstate.data(), xstate.size() };
			if (pt(PTRACE_SETREGSET, pid, NT_X86_XSTATE, &st) != 0)
				fail("PTRACE_SETREGSET (NT_X86_XSTATE)");
			xstate.clear();
		}
		if (orig_valid) {
			user_regs_struct r{};
			if (pt(PTRACE_SETREGS, pid, 0, &orig) != 0)
				fail("PTRACE_SETREGS");
			else if (pt(PTRACE_GETREGS, pid, 0, &r) != 0)
				fail("PTRACE_GETREGS");
			else {
				// The fixed EFLAGS bit can differ from the exec stop.
				constexpr unsigned long fixed = 1UL << 1;
				r.eflags = (r.eflags & ~fixed) | (orig.eflags & fixed);
				if (memcmp(&r, &orig, sizeof(orig)) != 0)
					fail("register readback mismatch", 0);
			}
		}
		if (pt(PTRACE_DETACH, pid, 0, (void *)(intptr_t)pending_sig) != 0)
			fail("PTRACE_DETACH");
		stopped = false;
		if (failure)
			fprintf(stderr, "bpftime: could not restore static startup state: %s%s%s\n",
				failure, error ? ": " : "", error ? strerror(error) : "");
	}

	// Point the injected libc's __environ at the prepared environment.
	const char *repair_env(uint64_t sel, std::vector<Region> &maps)
	{
		if (!read_maps(pid, maps)) return "cannot read child mappings";
		const uint64_t addr = resolve(maps, libc, libc.sym, sizeof(sel), 1);
		if (addr == UINT64_MAX)
			return "injection address is outside its mapped extent";
		if (!addr) return sel ? "injected libc is absent" : nullptr;
		iovec loc{ &sel, sizeof(sel) }, rem{ (void *)addr, sizeof(sel) };
		return process_vm_writev(pid, &loc, 1, &rem, 1, 0) == sizeof(sel)
			? nullptr : "cannot set injected libc environment";
	}

	const char *inject()
	{
		if (pt(PTRACE_GETREGS, pid, 0, &orig) != 0)
			return "cannot save initial registers";
		orig_valid = true;
		xstate.resize(65536);
		iovec st{ xstate.data(), xstate.size() };
		if (pt(PTRACE_GETREGSET, pid, NT_X86_XSTATE, &st) != 0 ||
		    st.iov_len < 512 || st.iov_len >= xstate.size()) {
			xstate.clear();
			return "cannot save complete initial extended registers";
		}
		xstate.resize(st.iov_len);
		std::vector<Region> maps;
		if (!read_maps(pid, maps)) return "cannot read child mappings";
		const uint64_t entry = resolve(maps, program, program.entry, 1, 2);
		if (!entry || entry == UINT64_MAX || entry != orig.rip || orig.fs_base)
			return "unexpected static executable entry state";
		const uint64_t words = argv.size() + envp.size() + 1;
		const uint64_t saddr = orig.rsp >= 144 ? ((orig.rsp - 128) & ~uint64_t(15)) - 8 : 0;
		bool stack_ok = false;
		for (const auto &r : maps)
			stack_ok |= r.perm[0] == 'r' && r.perm[1] == 'w' &&
				    r.has(saddr, sizeof(long)) &&
				    r.has(orig.rsp, words * sizeof(long));
		long argc_w = 0, env_end = 0;
		const uint64_t env_addr = orig.rsp + (argv.size() + 1) * sizeof(long);
		const uint64_t caddr = orig.rip & ~uint64_t(sizeof(long) - 1);
		if (!saddr || !stack_ok || !peek(pid, orig.rsp, argc_w) ||
		    argc_w != long(argv.size() - 1) ||
		    !peek(pid, env_addr + (envp.size() - 1) * sizeof(long), env_end) ||
		    env_end || !peek(pid, caddr, code_word) ||
		    !peek(pid, saddr, stack_word))
			return "invalid initial stack or child state";
		injector = frida_injector_new_inprocess();
		g_signal_connect(injector, "uninjected",
			G_CALLBACK(+[](FridaInjector *, guint, gpointer d) {
				static_cast<Launch *>(d)->finished = true;
			}), this);
		active_launch.store(this, std::memory_order_release);
		GError *err = nullptr;
		GBytes *blob = g_bytes_new_static(
			bpftime_frida_bootstrap_start,
			bpftime_frida_bootstrap_end - bpftime_frida_bootstrap_start);
		frida_injector_inject_library_blob_sync(injector, pid, blob,
			"bpftime_static_loader_bootstrap", server_path.c_str(), nullptr, &err);
		g_bytes_unref(blob);
		if (err) {
			fprintf(stderr, "bpftime: injection: %s\n", err->message);
			g_error_free(err);
			return "static library bootstrap failed";
		}
		if (bootstrap_err) return "static library bootstrap failed";
		while (!finished)
			g_main_context_iteration(frida_get_main_context(), TRUE);
		active_launch.store(nullptr, std::memory_order_release);
		if (const char *e = repair_env(env_addr, maps)) return e;
		const uint64_t fn = resolve(maps, server, server.sym, 1, 2);
		long cur_code = 0;
		user_regs_struct call{};
		if (!fn || fn == UINT64_MAX || !peek(pid, caddr, cur_code) ||
		    cur_code != code_word || pt(PTRACE_GETREGS, pid, 0, &call) != 0 ||
		    !call.fs_base)
			return "invalid injected entry or thread state";
		const unsigned shift = (orig.rip - caddr) * 8;
		const unsigned long trap = (code_word & ~(0xffUL << shift)) | (0xccUL << shift);
		if (pt(PTRACE_POKEDATA, pid, caddr, (void *)trap) != 0)
			return "cannot set startup return trap";
		code_addr = caddr;
		if (pt(PTRACE_POKEDATA, pid, saddr, (void *)orig.rip) != 0)
			return "cannot set startup return address";
		stack_addr = saddr;
		call.rip = fn;
		call.rsp = saddr;
		call.rdi = call.rsi = call.rax = 0;
		call.orig_rax = -1;
		if (pt(PTRACE_SETREGS, pid, 0, &call) != 0 || pt(PTRACE_CONT, pid) != 0)
			return "cannot activate static loader";
		stopped = false;
		int status = 0;
		if (wait_child(pid, &status, __WALL) == pid) {
			stopped = WIFSTOPPED(status);
			if (WIFEXITED(status) || WIFSIGNALED(status)) reaped = status;
		}
		siginfo_t si{};
		if (stopped && pt(PTRACE_GETSIGINFO, pid, 0, &si) == 0 && si.si_code <= 0)
			pending_sig = WSTOPSIG(status);
		if (!stopped || WSTOPSIG(status) != SIGTRAP ||
		    pt(PTRACE_GETREGS, pid, 0, &call) != 0 ||
		    call.rip != orig.rip + 1 || pending_sig)
			return "static loader entry did not return normally";
		return nullptr;
	}

	void run()
	{
		auto fail = [](const char *m) {
			fprintf(stderr, "bpftime: static loader: %s\n", m);
		};
		pid = fork();
		if (pid < 0) return fail("cannot spawn executable");
		if (pid == 0) {
			pt(PTRACE_TRACEME, 0);
			execve(path.c_str(), argv.data(), envp.data());
			_exit(errno == ENOENT ? 127 : 126);
		}
		child_slot.store(pid, std::memory_order_relaxed);
		int status = 0;
		if (wait_child(pid, &status) != pid) return fail("cannot wait for child");
		if (WIFSTOPPED(status)) {
			stopped = true;
			const char *err = WSTOPSIG(status) == SIGTRAP ? inject() : "unexpected exec stop";
			if (err)
				fprintf(stderr, "bpftime: static loader: %s; resuming application\n", err);
			active_launch.store(nullptr, std::memory_order_release);
			restore();
			if (reaped)
				status = *reaped;
			else if (wait_child(pid, &status) != pid)
				return fail("cannot wait for application");
		}
		result = WIFEXITED(status) ? WEXITSTATUS(status)
		       : WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1;
	}
};
} // namespace

// Preserve the bootstrap's new TCB when Frida restores the exec-stop FS=0.
extern "C" long __wrap_ptrace(enum __ptrace_request req, ...) noexcept
{
	va_list ap;
	va_start(ap, req);
	pid_t pid = va_arg(ap, pid_t);
	void *addr = va_arg(ap, void *), *data = va_arg(ap, void *);
	va_end(ap);
	Launch *job = active_launch.load(std::memory_order_acquire);
	user_regs_struct *st = nullptr, cur{};
	if (job && pid == job->pid && data) {
		if (req == PTRACE_SETREGS)
			st = static_cast<user_regs_struct *>(data);
		else if (req == PTRACE_SETREGSET && (uintptr_t)addr == NT_PRSTATUS &&
			 static_cast<iovec *>(data)->iov_len >= sizeof(user_regs_struct))
			st = static_cast<user_regs_struct *>(static_cast<iovec *>(data)->iov_base);
	}
	if (st && !st->fs_base && pt(PTRACE_GETREGS, pid, 0, &cur) == 0 && cur.fs_base) {
		std::vector<Region> maps;
		if (const char *err = job->repair_env(0, maps)) {
			fprintf(stderr, "bpftime: bootstrap: %s\n", err);
			job->bootstrap_err = true;
			errno = EIO;
			return -1;
		}
		st->fs_base = cur.fs_base;
	}
	return __real_ptrace(req, pid, addr, data);
}

std::optional<int> run_static_loader(const std::string &path,
	const std::vector<std::string> &arguments, const std::string &server_path,
	const std::vector<std::string> &environment, std::atomic<int> &child_pid)
{
	std::string exe = path;
	if (path.find('/') == std::string::npos) {
		const char *path_env = getenv("PATH");
		for (std::string_view rest = path_env ? path_env : "/bin:/usr/bin";;) {
			const size_t e = rest.find(':');
			const std::string dir(rest.substr(0, e));
			exe = (dir.empty() ? "." : dir) + "/" + path;
			if (access(exe.c_str(), X_OK) == 0) break;
			if (e == std::string_view::npos) return std::nullopt;
			rest.remove_prefix(e + 1);
		}
	}
	elf_version(EV_CURRENT);
	ElfInfo prog, srv, libc;
	if (load_elf(exe.c_str(), nullptr, prog) || prog.has_interp) return std::nullopt;
	Dl_info dl{};
	const char *err = load_elf(server_path.c_str(), "bpftime_syscall_server_main", srv);
	if (!err && (!dladdr((void *)getenv, &dl) || !dl.dli_fname))
		err = "cannot locate bootstrap libc";
	if (!err) err = load_elf(dl.dli_fname, "__environ", libc);
	if (err) {
		fprintf(stderr, "bpftime: static loader: %s; using ordinary startup\n", err);
		return std::nullopt;
	}
	std::vector<char *> argv{ const_cast<char *>(path.c_str()) };
	for (const auto &a : arguments)
		argv.push_back(const_cast<char *>(a.c_str()));
	argv.push_back(nullptr);
	// Omit LD_PRELOAD so server unsetenv does not compact envp before auxv.
	std::vector<char *> envp;
	for (char **p = environ; *p; ++p)
		if (strncmp(*p, "LD_PRELOAD=", 11) != 0) envp.push_back(*p);
	auto set = [&](const char *v) {
		const size_t n = strcspn(v, "=") + 1;
		for (auto &s : envp)
			if (strncmp(s, v, n) == 0) {
				s = const_cast<char *>(v);
				return;
			}
		envp.push_back(const_cast<char *>(v));
	};
	set("BPFTIME_GO_SECCOMP=1");
	if (!getenv("BPFTIME_LOG_OUTPUT")) set("BPFTIME_LOG_OUTPUT=");
	for (const auto &v : environment) set(v.c_str());
	envp.push_back(nullptr);
	frida_init();
	GMainLoop *loop = g_main_loop_new(nullptr, FALSE);
	Launch job{ prog, srv, libc, exe, server_path, std::move(argv), std::move(envp),
		    child_pid, loop };
	g_idle_add(+[](gpointer d) -> gboolean {
		g_main_context_invoke(frida_get_main_context(), +[](gpointer p) -> gboolean {
			auto &j = *static_cast<Launch *>(p);
			j.run();
			active_launch.store(nullptr, std::memory_order_release);
			j.child_slot.store(0, std::memory_order_relaxed);
			if (j.injector) {
				frida_injector_close_sync(j.injector, nullptr, nullptr);
				frida_unref(j.injector);
			}
			g_main_loop_quit(j.loop);
			return G_SOURCE_REMOVE;
		}, d);
		return G_SOURCE_REMOVE;
	}, &job);
	g_main_loop_run(loop);
	g_main_loop_unref(loop);
	frida_deinit();
	return job.result;
}
