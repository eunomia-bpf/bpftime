#include "static_loader.hpp"
#include <frida-core.h>
#include <gelf.h>
#include <libelf.h>
#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <sys/ptrace.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
extern "C" long __real_ptrace(enum __ptrace_request, ...) noexcept;

namespace
{
FILE *open_regular(const std::string &path)
{
	int fd = open(path.c_str(),
		      O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOCTTY);
	if (fd < 0)
		return nullptr;
	struct stat info {};
	if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode)) {
		close(fd);
		return nullptr;
	}
	FILE *file = fdopen(fd, "r");
	if (!file)
		close(fd);
	return file;
}

void require(bool condition, const char *message)
{
	if (!condition)
		throw std::runtime_error(message);
}

struct elf_image {
	std::unique_ptr<FILE, int (*)(FILE *)> file;
	std::unique_ptr<Elf, decltype(&elf_end)> elf;
	struct stat identity {};
	GElf_Ehdr header{};
	uint64_t first_page = 0;
	bool interpreter = false;
	std::vector<GElf_Phdr> loads;

	explicit elf_image(const std::string &path)
		: file(open_regular(path), fclose),
		  elf(file ? elf_begin(fileno(file.get()), ELF_C_READ,
				       nullptr) :
			     nullptr,
		      elf_end)
	{
		require(file && elf &&
				fstat(fileno(file.get()), &identity) == 0 &&
				gelf_getehdr(elf.get(), &header) &&
				gelf_getclass(elf.get()) == ELFCLASS64 &&
				header.e_ident[EI_DATA] == ELFDATA2LSB &&
				header.e_machine == EM_X86_64 &&
				(header.e_type == ET_EXEC ||
				 header.e_type == ET_DYN),
			"unsupported ELF executable");
		size_t count = 0;
		require(elf_getphdrnum(elf.get(), &count) == 0,
			"invalid ELF program headers");
		bool load = false;
		for (size_t i = 0; i < count; ++i) {
			GElf_Phdr ph{};
			require(gelf_getphdr(elf.get(), i, &ph) &&
					ph.p_offset <=
						uint64_t(identity.st_size) &&
					ph.p_filesz <=
						uint64_t(identity.st_size) -
							ph.p_offset,
				"invalid ELF segment extent");
			interpreter |= ph.p_type == PT_INTERP;
			if (ph.p_type == PT_LOAD) {
				require(ph.p_memsz >= ph.p_filesz &&
						ph.p_memsz <=
							UINT64_MAX - ph.p_vaddr,
					"invalid ELF memory extent");
				loads.push_back(ph);
			}
			if (ph.p_type == PT_LOAD && ph.p_offset == 0) {
				first_page = ph.p_vaddr &
					     ~(uint64_t(getpagesize()) - 1);
				load = true;
			}
		}
		require(load, "ELF has no initial load segment");
	}

	uint64_t symbol(const char *name)
	{
		Elf_Scn *section = nullptr;
		while ((section = elf_nextscn(elf.get(), section))) {
			GElf_Shdr sh{};
			require(gelf_getshdr(section, &sh),
				"invalid ELF section");
			if (sh.sh_type != SHT_DYNSYM)
				continue;
			require(sh.sh_entsize == sizeof(Elf64_Sym),
				"invalid ELF symbol size");
			GElf_Shdr strings{};
			require(gelf_getshdr(elf_getscn(elf.get(), sh.sh_link),
					     &strings) &&
					strings.sh_type == SHT_STRTAB,
				"invalid ELF string table");
			Elf_Data *data = nullptr;
			while ((data = elf_getdata(section, data))) {
				for (size_t i = 0;
				     i < data->d_size / sh.sh_entsize; ++i) {
					GElf_Sym sym{};
					require(gelf_getsym(data, i, &sym),
						"invalid ELF symbol");
					const char *text =
						elf_strptr(elf.get(),
							   sh.sh_link,
							   sym.st_name);
					require(text &&
							sym.st_name <
								strings.sh_size &&
							strnlen(text,
								strings.sh_size -
									sym.st_name) <
								strings.sh_size -
									sym.st_name,
						"invalid ELF symbol name");
					if (sym.st_shndx != SHN_UNDEF &&
					    !strcmp(text, name))
						return sym.st_value;
				}
			}
		}
		throw std::runtime_error("required injection symbol is absent");
	}
};

struct region {
	unsigned long long start, end, offset, inode;
	unsigned int device_major, device_minor;
	char permissions[5];
	bool contains(uint64_t address, size_t size) const
	{
		return address >= start && address < end &&
		       size <= end - address;
	}
	bool belongs_to(const elf_image &image) const
	{
		return inode == image.identity.st_ino &&
		       device_major == major(image.identity.st_dev) &&
		       device_minor == minor(image.identity.st_dev);
	}
};

std::vector<region> mappings(pid_t pid)
{
	std::ifstream file("/proc/" + std::to_string(pid) + "/maps");
	require(file.good(), "cannot read child mappings");
	std::vector<region> result;
	std::string line;
	while (std::getline(file, line)) {
		region r{};
		require(sscanf(line.c_str(), "%llx-%llx %4s %llx %x:%x %llu",
			       &r.start, &r.end, r.permissions, &r.offset,
			       &r.device_major, &r.device_minor,
			       &r.inode) == 7 &&
				r.start < r.end,
			"invalid child mapping");
		result.push_back(r);
	}
	return result;
}

// Resolve only mappings backed by the same device/inode as the inspected ELF.
uint64_t resolve(const std::vector<region> &maps, const elf_image &image,
		 uint64_t value, size_t size, size_t permission)
{
	for (const auto &base : maps) {
		if (base.offset || !base.belongs_to(image) ||
		    base.start < image.first_page)
			continue;
		uint64_t bias = base.start - image.first_page;
		require(value <= UINT64_MAX - bias, "ELF address overflow");
		uint64_t address = bias + value;
		for (const auto &ph : image.loads) {
			if (value < ph.p_vaddr ||
			    value - ph.p_vaddr >= ph.p_memsz ||
			    size > ph.p_memsz - (value - ph.p_vaddr))
				continue;
			for (const auto &r : maps) {
				if (!r.contains(address, size) ||
				    r.permissions[permission] == '-')
					continue;
				if (r.belongs_to(image))
					return address;
				// The loader maps full BSS pages anonymously.
				// They must be inside this PT_LOAD and follow
				// its file-backed extent.
				if (!r.inode &&
				    value >= ph.p_vaddr + ph.p_filesz) {
					uint64_t file_end =
						bias + ph.p_vaddr + ph.p_filesz;
					uint64_t page = getpagesize();
					if (file_end <= UINT64_MAX - page + 1 &&
					    r.start >= (file_end + page - 1) /
							       page * page)
						return address;
				}
			}
		}
		throw std::runtime_error(
			"injection address is outside its mapped extent");
	}
	return 0; // The bootstrap has not mapped this module yet.
}

long peek(pid_t pid, uint64_t address)
{
	errno = 0;
	long word =
		__real_ptrace(PTRACE_PEEKDATA, pid, (void *)address, nullptr);
	require(word != -1 || errno == 0, "cannot read child state");
	return word;
}

struct launch;
std::atomic<launch *> active_launch{ nullptr };

struct launch {
	const elf_image &program, &server, &libc;
	uint64_t entry, environ_symbol;
	const std::string &path, &server_path;
	std::vector<char *> argv, envp;
	std::atomic<int> &child_slot;
	GMainLoop *loop;
	FridaInjector *injector = nullptr;
	pid_t pid = -1;
	int result = 1, pending_signal = 0;
	bool saved = false, original_valid = false, stopped = false,
	     reaped = false, finished = false;
	int reaped_status = 0;
	bool patched_code = false, patched_stack = false;
	uint64_t code_address = 0, stack_address = 0;
	long code_word = 0, stack_word = 0;
	user_regs_struct original{};
	std::vector<unsigned char> xstate;
	bool bootstrap_error = false;

	bool restore() noexcept
	{
		if (!stopped)
			return true;
		bool ok = true;
		if (patched_code)
			ok &= __real_ptrace(PTRACE_POKEDATA, pid,
					    (void *)code_address,
					    (void *)code_word) == 0;
		if (patched_stack)
			ok &= __real_ptrace(PTRACE_POKEDATA, pid,
					    (void *)stack_address,
					    (void *)stack_word) == 0;
		if (saved) {
			iovec state{ xstate.data(), xstate.size() };
			ok &= __real_ptrace(PTRACE_SETREGSET, pid,
					    (void *)NT_X86_XSTATE, &state) == 0;
		}
		if (original_valid) {
			ok &= __real_ptrace(PTRACE_SETREGS, pid, nullptr,
					    &original) == 0;
			user_regs_struct restored{};
			ok &= __real_ptrace(PTRACE_GETREGS, pid, nullptr,
					    &restored) == 0 &&
			      memcmp(&restored, &original, sizeof(original)) ==
				      0;
		}
		ok &= __real_ptrace(PTRACE_DETACH, pid, nullptr,
				    (void *)(intptr_t)pending_signal) == 0;
		saved = false;
		stopped = false;
		return ok;
	}

	void repair_environment(uint64_t selected)
	{
		auto maps = mappings(pid);
		uint64_t address = resolve(maps, libc, environ_symbol,
					   sizeof(selected), 1);
		if (!address) {
			require(!selected, "injected libc is absent");
			return;
		}
		iovec local{ &selected, sizeof(selected) },
			remote{ (void *)address, sizeof(selected) };
		require(process_vm_writev(pid, &local, 1, &remote, 1, 0) ==
				sizeof(selected),
			"cannot set injected libc environment");
	}

	void inject();
	void run()
	{
		pid = fork();
		require(pid >= 0, "cannot spawn static executable");
		if (pid == 0) {
			// All argv/env storage was prepared before Frida's
			// multithreaded fork.
			__real_ptrace(PTRACE_TRACEME, 0, nullptr, nullptr);
			execve(path.c_str(), argv.data(), envp.data());
			_exit(errno == ENOENT ? 127 : 126);
		}
		child_slot.store(pid, std::memory_order_relaxed);
		int status = 0;
		pid_t waited;
		do {
			waited = waitpid(pid, &status, 0);
		} while (waited < 0 && errno == EINTR);
		require(waited == pid, "cannot wait for static executable");
		if (WIFSTOPPED(status)) {
			stopped = true;
			try {
				require(WSTOPSIG(status) == SIGTRAP,
					"unexpected exec stop");
				inject();
			} catch (const std::exception &error) {
				fprintf(stderr,
					"bpftime: static loader: %s; resuming application\n",
					error.what());
			}
			active_launch.store(nullptr, std::memory_order_release);
			if (!restore())
				fprintf(stderr,
					"bpftime: could not restore complete static startup state\n");
			if (reaped) {
				status = reaped_status;
			} else {
				do {
					waited = waitpid(pid, &status, 0);
				} while (waited < 0 && errno == EINTR);
				require(waited == pid,
					"cannot wait for static application");
			}
		}
		result = WIFEXITED(status)   ? WEXITSTATUS(status) :
			 WIFSIGNALED(status) ? 128 + WTERMSIG(status) :
					       1;
		child_slot.store(0, std::memory_order_relaxed);
	}
};

void launch::inject()
{
	require(__real_ptrace(PTRACE_GETREGS, pid, nullptr, &original) == 0,
		"cannot save initial registers");
	original_valid = true;
	xstate.resize(65536);
	iovec state{ xstate.data(), xstate.size() };
	require(__real_ptrace(PTRACE_GETREGSET, pid, (void *)NT_X86_XSTATE,
			      &state) == 0 &&
			state.iov_len >= 512 && state.iov_len < xstate.size(),
		"cannot save complete initial extended registers");
	xstate.resize(state.iov_len);
	saved = true;
	auto maps = mappings(pid);
	require(resolve(maps, program, program.header.e_entry, 1, 2) ==
				original.rip &&
			original.fs_base == 0,
		"unexpected static executable entry state");
	uint64_t words = argv.size() + envp.size() + 1;
	bool stack_valid = false;
	stack_address = ((original.rsp - 128) & ~uint64_t(15)) - 8;
	for (const auto &r : maps)
		stack_valid |= r.permissions[0] == 'r' &&
			       r.permissions[1] == 'w' &&
			       r.contains(stack_address, sizeof(long)) &&
			       r.contains(original.rsp, words * sizeof(long));
	require(original.rsp >= 144 && stack_valid &&
			peek(pid, original.rsp) == long(argv.size() - 1),
		"invalid initial stack");
	uint64_t environment = original.rsp + (argv.size() + 1) * sizeof(long);
	require(peek(pid, environment + (envp.size() - 1) * sizeof(long)) == 0,
		"invalid initial environment");
	code_address = original.rip & ~uint64_t(sizeof(long) - 1);
	code_word = peek(pid, code_address);
	stack_word = peek(pid, stack_address);

	injector = frida_injector_new_inprocess();
	g_signal_connect(injector, "uninjected",
			 G_CALLBACK(+[](FridaInjector *, guint, gpointer data) {
				 static_cast<launch *>(data)->finished = true;
			 }),
			 this);
	active_launch.store(this, std::memory_order_release);
	GError *error = nullptr;
	frida_injector_inject_library_file_sync(injector, pid,
						server_path.c_str(),
						"bpftime_syscall_server_main",
						"", nullptr, &error);
	if (error) {
		fprintf(stderr, "bpftime: injection: %s\n", error->message);
		g_error_free(error);
	}
	require(!error && !bootstrap_error, "static library bootstrap failed");
	// Resident policy keeps the library mapped; uninjected means its entry
	// thread has returned, so it can no longer race main-thread activation.
	while (!finished)
		g_main_context_iteration(frida_get_main_context(), TRUE);
	active_launch.store(nullptr, std::memory_order_release);
	repair_environment(environment);
	maps = mappings(pid);
	uint64_t function = resolve(maps, server, entry, 1, 2);
	require(function && peek(pid, code_address) == code_word,
		"invalid injected entry or original code");
	user_regs_struct call{};
	require(__real_ptrace(PTRACE_GETREGS, pid, nullptr, &call) == 0 &&
			call.fs_base,
		"injected libc has no thread pointer");
	unsigned shift = (original.rip - code_address) * 8;
	unsigned long trap =
		(code_word & ~(0xffUL << shift)) | (0xccUL << shift);
	require(__real_ptrace(PTRACE_POKEDATA, pid, (void *)code_address,
			      (void *)trap) == 0,
		"cannot set startup return trap");
	patched_code = true;
	require(__real_ptrace(PTRACE_POKEDATA, pid, (void *)stack_address,
			      (void *)original.rip) == 0,
		"cannot set startup return address");
	patched_stack = true;
	call.rip = function;
	call.rsp = stack_address;
	call.rdi = call.rsi = call.rax = 0;
	call.orig_rax = -1;
	require(__real_ptrace(PTRACE_SETREGS, pid, nullptr, &call) == 0 &&
			__real_ptrace(PTRACE_CONT, pid, nullptr, nullptr) == 0,
		"cannot activate static loader");
	stopped = false;
	int status;
	pid_t waited;
	do {
		waited = waitpid(pid, &status, __WALL);
	} while (waited < 0 && errno == EINTR);
	stopped = waited == pid && WIFSTOPPED(status);
	if (waited == pid && (WIFEXITED(status) || WIFSIGNALED(status))) {
		reaped = true;
		reaped_status = status;
	}
	if (waited == pid && WIFSTOPPED(status)) {
		siginfo_t info{};
		if (__real_ptrace(PTRACE_GETSIGINFO, pid, nullptr, &info) ==
			    0 &&
		    info.si_code <= 0)
			pending_signal = WSTOPSIG(status);
	}
	require(waited == pid && WIFSTOPPED(status) &&
			WSTOPSIG(status) == SIGTRAP &&
			__real_ptrace(PTRACE_GETREGS, pid, nullptr, &call) ==
				0 &&
			call.rip == original.rip + 1 && !pending_signal,
		"static loader entry did not return normally");
}

gboolean launch_on_context(gpointer data) noexcept
{
	auto &job = *static_cast<launch *>(data);
	try {
		job.run();
	} catch (const std::exception &error) {
		job.restore();
		fprintf(stderr, "bpftime: static loader: %s\n", error.what());
	} catch (...) {
		job.restore();
	}
	active_launch.store(nullptr, std::memory_order_release);
	if (job.injector) {
		frida_injector_close_sync(job.injector, nullptr, nullptr);
		frida_unref(job.injector);
	}
	g_main_loop_quit(job.loop);
	return G_SOURCE_REMOVE;
}
} // namespace

// Frida 16.1.2 restores the exec-stop FS=0 over the bootstrap's new TCB.
// This applies only to our own stopped child during this injection operation.
extern "C" long __wrap_ptrace(enum __ptrace_request request, ...) noexcept
{
	va_list args;
	va_start(args, request);
	pid_t pid = va_arg(args, pid_t);
	void *address = va_arg(args, void *), *data = va_arg(args, void *);
	va_end(args);
	launch *job = active_launch.load(std::memory_order_acquire);
	if (job && pid == job->pid &&
	    (request == PTRACE_SETREGS ||
	     (request == PTRACE_SETREGSET &&
	      (uintptr_t)address == NT_PRSTATUS))) {
		if (!data || (request == PTRACE_SETREGSET &&
			      static_cast<iovec *>(data)->iov_len <
				      sizeof(user_regs_struct)))
			return __real_ptrace(request, pid, address, data);
		auto *state =
			request == PTRACE_SETREGS ?
				static_cast<user_regs_struct *>(data) :
				static_cast<user_regs_struct *>(
					static_cast<iovec *>(data)->iov_base);
		user_regs_struct current{};
		if (state && !state->fs_base &&
		    __real_ptrace(PTRACE_GETREGS, pid, nullptr, &current) ==
			    0 &&
		    current.fs_base) {
			try {
				job->repair_environment(0);
			} catch (const std::exception &error) {
				fprintf(stderr, "bpftime: bootstrap: %s\n",
					error.what());
				job->bootstrap_error = true;
				errno = EIO;
				return -1;
			} catch (...) {
				job->bootstrap_error = true;
				errno = EIO;
				return -1;
			}
			state->fs_base = current.fs_base;
		}
	}
	return __real_ptrace(request, pid, address, data);
}

std::optional<int>
run_static_loader(const std::string &path,
		  const std::vector<std::string> &arguments,
		  const std::string &server_path,
		  const std::vector<std::string> &environment,
		  std::atomic<int> &child_pid)
{
	// Dynamic commands, scripts and errors retain execvpe's existing
	// behavior.
	std::string executable = path;
	if (path.find('/') == std::string::npos) {
		const char *search = getenv("PATH");
		std::string paths = search ? search : "/bin:/usr/bin";
		size_t start = 0;
		for (;;) {
			size_t end = paths.find(':', start);
			executable =
				paths.substr(start, end - start) + "/" + path;
			if (end == start || start == paths.size())
				executable = "./" + path;
			if (access(executable.c_str(), X_OK) == 0)
				break;
			if (end == std::string::npos)
				return std::nullopt;
			start = end + 1;
		}
	}
	std::unique_ptr<elf_image> program, server, libc;
	uint64_t entry, environ_symbol;
	bool selected = false;
	try {
		elf_version(EV_CURRENT);
		program = std::make_unique<elf_image>(executable);
		if (program->interpreter)
			return std::nullopt;
		selected = true;
		server = std::make_unique<elf_image>(server_path);
		entry = server->symbol("bpftime_syscall_server_main");
		Dl_info info{};
		require(dladdr((void *)getenv, &info) && info.dli_fname,
			"cannot locate bootstrap libc");
		libc = std::make_unique<elf_image>(info.dli_fname);
		environ_symbol = libc->symbol("__environ");
	} catch (const std::exception &error) {
		if (selected)
			fprintf(stderr,
				"bpftime: static loader: %s; using ordinary startup\n",
				error.what());
		return std::nullopt;
	}

	std::vector<std::string> env;
	for (char **p = environ; *p; ++p)
		if (strncmp(*p, "LD_PRELOAD=", 11) != 0)
			env.emplace_back(*p);
	auto set = [&](const std::string &value) {
		auto prefix = value.substr(0, value.find('=') + 1);
		auto it = std::find_if(env.begin(), env.end(),
				       [&](const auto &s) {
					       return s.rfind(prefix, 0) == 0;
				       });
		if (it == env.end())
			env.push_back(value);
		else
			*it = value;
	};
	// The server removes LD_PRELOAD during setup. On a static executable
	// its unsetenv would compact the initial envp table before libc reads
	// auxv.
	set("BPFTIME_GO_SECCOMP=1");
	if (!getenv("BPFTIME_LOG_OUTPUT"))
		set("BPFTIME_LOG_OUTPUT=");
	for (const auto &value : environment)
		set(value);
	std::vector<std::string> args{ path };
	args.insert(args.end(), arguments.begin(), arguments.end());
	frida_init();
	GMainLoop *loop = g_main_loop_new(nullptr, FALSE);
	launch job{ *program,	*server,     *libc, entry, environ_symbol,
		    executable, server_path, {},    {},	   child_pid,
		    loop };
	for (auto &arg : args)
		job.argv.push_back(arg.data());
	for (auto &value : env)
		job.envp.push_back(value.data());
	job.argv.push_back(nullptr);
	job.envp.push_back(nullptr);
	// Queue from the caller's running loop so completion cannot precede
	// run().
	g_idle_add(
		+[](gpointer data) -> gboolean {
			g_main_context_invoke(frida_get_main_context(),
					      launch_on_context, data);
			return G_SOURCE_REMOVE;
		},
		&job);
	g_main_loop_run(loop);
	g_main_loop_unref(loop);
	frida_deinit();
	return job.result;
}
