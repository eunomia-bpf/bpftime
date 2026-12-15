// Tests for the bpftime CLI tool.
//
// A terminated launcher forwards the signal and waits for its real child.
//
// `bpftime load` registers its child-PID handler for SIGINT only; SIGTERM
// killed the launcher alone and left the loader running. After the fix the
// launcher forwards SIGTERM and returns what the child actually did: 143 for
// the default disposition, or the child's own code when it handles the signal.
//
// Also covers the window before a child exists: the launcher must restore and
// re-raise the default SIGTERM disposition so an early cancellation still ends
// the process by signal rather than leaving it alive.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <chrono>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

#ifndef BPFTIME_CLI_BINARY
#error "BPFTIME_CLI_BINARY must point at the built CLI"
#endif

#ifndef BPFTIME_SYSCALL_SERVER_LIBRARY
#error "BPFTIME_SYSCALL_SERVER_LIBRARY must point at the built syscall server"
#endif

namespace
{
namespace fs = std::filesystem;

constexpr int kReadyTimeoutSeconds = 20;
constexpr int kExitTimeoutSeconds = 10;

std::string unique_name(const char *prefix)
{
	auto now = std::chrono::steady_clock::now().time_since_epoch().count();
	return std::string(prefix) + "-" + std::to_string(::getpid()) + "-" +
	       std::to_string(now);
}

std::string read_file(const fs::path &path)
{
	std::ifstream in(path, std::ios::binary);
	return std::string((std::istreambuf_iterator<char>(in)),
			   std::istreambuf_iterator<char>());
}

void remove_shm(const std::string &name)
{
	std::error_code ec;
	for (auto &entry : fs::directory_iterator("/dev/shm", ec))
		if (entry.path().filename().string().rfind(name, 0) == 0)
			fs::remove(entry.path(), ec);
}

bool wait_for_marker(const fs::path &log, const std::string &marker,
		     std::chrono::seconds timeout)
{
	auto deadline = std::chrono::steady_clock::now() + timeout;
	while (std::chrono::steady_clock::now() < deadline) {
		if (read_file(log).find(marker) != std::string::npos)
			return true;
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
	return read_file(log).find(marker) != std::string::npos;
}

struct terminated_child {
	int wait_status = -1;
	bool exited = false;
	std::string output;
};

// Launches the CLI, waits for `marker` in its output, sends SIGTERM, and waits
// for the launcher to end. `reason` receives a description when the launcher
// never reaches the marker or never ends.
terminated_child terminate_after_marker(const std::vector<std::string> &args,
					const std::vector<std::string> &env,
					const std::string &marker,
					const fs::path &log,
					std::string &reason)
{
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		setpgid(0, 0);
		int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd < 0)
			_exit(125);
		dup2(fd, STDOUT_FILENO);
		dup2(fd, STDERR_FILENO);
		std::vector<std::string> argv_storage = args;
		std::vector<char *> argv;
		for (auto &item : argv_storage)
			argv.push_back(item.data());
		argv.push_back(nullptr);
		std::vector<std::string> env_storage = env;
		std::vector<char *> envp;
		for (auto &item : env_storage)
			envp.push_back(item.data());
		envp.push_back(nullptr);
		execve(argv[0], argv.data(), envp.data());
		_exit(errno == ENOENT ? 127 : 126);
	}

	terminated_child run;
	if (!wait_for_marker(log, marker, std::chrono::seconds(kReadyTimeoutSeconds))) {
		reason = "marker never appeared";
		kill(-pid, SIGKILL);
		waitpid(pid, &run.wait_status, 0);
		run.output = read_file(log);
		return run;
	}
	kill(pid, SIGTERM);

	auto deadline = std::chrono::steady_clock::now() +
			std::chrono::seconds(kExitTimeoutSeconds);
	for (;;) {
		pid_t done = waitpid(pid, &run.wait_status, WNOHANG);
		if (done == pid) {
			run.exited = true;
			break;
		}
		if (done < 0 && errno != EINTR)
			break;
		if (std::chrono::steady_clock::now() > deadline)
			break;
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
	if (!run.exited) {
		reason = "launcher outlived SIGTERM";
		kill(-pid, SIGKILL);
		waitpid(pid, &run.wait_status, 0);
	} else {
		// Nothing of the child may survive the launcher.
		kill(-pid, SIGKILL);
	}
	run.output = read_file(log);
	return run;
}
} // namespace

TEST_CASE("the launcher forwards SIGTERM and returns the child's result",
	  "[cli][sigterm]")
{
	// "" is the child's default TERM disposition; the launcher reports it as
	// 128+SIGTERM. The other row is a child that handles TERM itself.
	auto row = GENERATE(table<std::string, int>({ { "", 143 },
						     { "trap 'exit 37' TERM; ",
						       37 } }));
	const std::string trap = std::get<0>(row);
	const int expected = std::get<1>(row);

	fs::path log = fs::temp_directory_path() /
		       (unique_name("bpftime-cli-term") + ".log");
	const std::string shm = unique_name("bpftime-cli-term");
	std::vector<std::string> env;
	for (char **entry = environ; *entry; ++entry) {
		std::string item(*entry);
		if (item.rfind("LD_PRELOAD=", 0) == 0 ||
		    item.rfind("BPFTIME_GO_SECCOMP=", 0) == 0 ||
		    item.rfind("BPFTIME_GLOBAL_SHM_NAME=", 0) == 0 ||
		    item.rfind("BPFTIME_SHM_MEMORY_MB=", 0) == 0 ||
		    item.rfind("BPFTIME_LOG_OUTPUT=", 0) == 0)
			continue;
		env.push_back(item);
	}
	env.push_back("BPFTIME_GLOBAL_SHM_NAME=" + shm);
	env.push_back("BPFTIME_SHM_MEMORY_MB=8");
	env.push_back("BPFTIME_LOG_OUTPUT=console");
	env.push_back("SPDLOG_LEVEL=off");

	const fs::path install =
		fs::path(BPFTIME_SYSCALL_SERVER_LIBRARY).parent_path();
	std::string reason;
	terminated_child run = terminate_after_marker(
		{ BPFTIME_CLI_BINARY, "-i", install.string(), "load", "/bin/sh",
		  "-c", trap + "printf 'TERM_READY\\n'; while :; do :; done" },
		env, "TERM_READY", log, reason);
	remove_shm(shm);
	std::error_code ec;
	fs::remove(log, ec);

	INFO("expected " << expected << ", reason: " << reason << "\n"
			 << run.output);
	REQUIRE(run.exited);
	REQUIRE(WIFEXITED(run.wait_status));
	CHECK(WEXITSTATUS(run.wait_status) == expected);
}

// Library discovery after a privilege drop that leaves an ancestor of the CLI
// untraversable, so std::filesystem::exists reports EACCES. Automatic
// discovery must skip those candidates and run the command; an inaccessible
// explicit -i location must take the normal "Library not found" exit.

TEST_CASE("library discovery tolerates an inaccessible ancestor",
	  "[cli][library-discovery]")
{
	// true: a valid -i; false: -i inside the inaccessible directory.
	const bool valid_install = GENERATE(true, false);
	const std::string name = "bpftime-library-discovery-" +
				 std::to_string(getpid()) +
				 (valid_install ? "-valid" : "-hidden");
	const fs::path root = fs::temp_directory_path() / name;
	const fs::path hidden = root / "private";
	// Discovery walks up to six ancestors of the executable, so two levels
	// below `hidden` reach it.
	const fs::path leaf = hidden / "installed" / "installed";
	fs::create_directories(leaf);
	fs::permissions(hidden, fs::perms::owner_all, fs::perm_options::replace);
	fs::copy_file(BPFTIME_CLI_BINARY, leaf / "bpftime");
	const fs::path install =
		valid_install ?
			fs::path(BPFTIME_SYSCALL_SERVER_LIBRARY).parent_path() :
			hidden;
	const fs::path log = root / "run.log";
	// Root traverses any directory, so it drops to the build tree's owner,
	// or to nobody when root owns the tree.
	struct stat lib {};
	uid_t uid = 65534;
	gid_t gid = 65534;
	if (stat(BPFTIME_SYSCALL_SERVER_LIBRARY, &lib) == 0 && lib.st_uid != 0) {
		uid = lib.st_uid;
		gid = lib.st_gid;
	}

	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd < 0 || dup2(fd, STDOUT_FILENO) < 0 ||
		    dup2(fd, STDERR_FILENO) < 0 || chdir(leaf.c_str()) != 0)
			_exit(125);
		// Another user removes its own search permission instead.
		if (geteuid() == 0) {
			if (setgroups(0, nullptr) != 0 || setgid(gid) != 0 ||
			    setuid(uid) != 0)
				_exit(125);
		} else if (chmod(hidden.c_str(), 0) != 0) {
			_exit(125);
		}
		unsetenv("LD_PRELOAD");
		setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1);
		setenv("BPFTIME_SHM_MEMORY_MB", "8", 1);
		setenv("BPFTIME_LOG_OUTPUT", "console", 1);
		// Relative to the cwd: an absolute path would traverse `hidden`.
		execl("./bpftime", "./bpftime", "-i", install.c_str(), "load",
		      "/bin/sh", "-c", "printf LIBRARY_DISCOVERY_PASS; exit 37",
		      (char *)nullptr);
		_exit(127);
	}
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	chmod(hidden.c_str(), 0700);
	std::ifstream in(log);
	const std::string output((std::istreambuf_iterator<char>(in)),
				 std::istreambuf_iterator<char>());
	std::error_code ec;
	fs::remove_all(root, ec);
	fs::remove(fs::path("/dev/shm") / name, ec);

	INFO("wait status " << status << "\n" << output);
	REQUIRE(WIFEXITED(status));
	if (valid_install) {
		CHECK(WEXITSTATUS(status) == 37);
		CHECK(output.find("LIBRARY_DISCOVERY_PASS") !=
		      std::string::npos);
	} else {
		CHECK(WEXITSTATUS(status) == 1);
		CHECK(output.find("Library not found") != std::string::npos);
	}
}

namespace
{
// Attach `attaches` times to a forked child that runs `body` on its main
// thread next to an idle thread. `body` increments `*progress` as it runs;
// after each attach the child must still be making progress.
template <typename Body>
void check_attach_keeps_target_running(Body body, int attaches)
{
	auto *progress = static_cast<volatile unsigned long *>(
		mmap(nullptr, sizeof(long), PROT_READ | PROT_WRITE,
		     MAP_SHARED | MAP_ANONYMOUS, -1, 0));
	REQUIRE(progress != MAP_FAILED);
	pid_t target = fork();
	REQUIRE(target >= 0);
	if (target == 0) {
		prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY);
		std::thread([] {
			for (;;)
				usleep(100000);
		}).detach();
		body(progress);
		_exit(0);
	}
	struct reaper {
		pid_t pid;
		~reaper()
		{
			kill(pid, SIGKILL);
			waitpid(pid, nullptr, 0);
		}
	} reap{ target };
	// Longer than the injector's 60 s call timeout; the output must show
	// that the ptrace injector, not the Frida fallback, did the attach.
	const std::string attach =
		std::string("BPFTIME_LOG_OUTPUT=console timeout 90 ") +
		BPFTIME_CLI_BINARY + " attach " + std::to_string(target) +
		" 2>&1";
	for (int i = 0; i < attaches; i++) {
		INFO("attach " << i);
		std::string output;
		FILE *cli = popen(attach.c_str(), "r");
		REQUIRE(cli != nullptr);
		char buf[512];
		for (size_t n; (n = fread(buf, 1, sizeof(buf), cli)) > 0;)
			output.append(buf, n);
		INFO(output);
		CHECK(pclose(cli) == 0);
		CHECK(output.find("with ptrace") != std::string::npos);
		unsigned long before = *progress;
		std::this_thread::sleep_for(std::chrono::milliseconds(200));
		REQUIRE(*progress != before);
	}
}

void allocate_forever(volatile unsigned long *progress)
{
	for (;;) {
		void *volatile p = calloc(1, 24);
		free(p);
		*progress = *progress + 1;
	}
}

volatile unsigned long *small_stack_progress;

void allocate_forever_on_small_stack()
{
	allocate_forever(small_stack_progress);
}

void *map_page0()
{
	return mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
		    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
}
} // namespace

// `bpftime attach` must not deadlock a target whose main thread is inside
// malloc() (#860). Frida's loader called pthread_create() on that thread and
// waited forever on the glibc arena lock the thread itself held.
TEST_CASE("attach does not hang a target that is allocating", "[cli][attach]")
{
	check_attach_keeps_target_running(allocate_forever, 20);
}

// `bpftime attach -s` maps page 0 executable with a NOP sled, so a call that
// returns to address 0 does not fault there; the injector must still see its
// calls complete and give the thread back.
TEST_CASE("attach works when the target maps page 0", "[cli][attach]")
{
	void *probe = map_page0();
	if (probe == MAP_FAILED)
		SKIP("cannot map page 0 here (needs CAP_SYS_RAWIO)");
	munmap(probe, 4096);
	check_attach_keeps_target_running(
		[](volatile unsigned long *progress) {
			void *page0 = map_page0();
			if (page0 == MAP_FAILED)
				_exit(1);
			memset(page0, 0x90, 4096); // nop
			allocate_forever(progress);
		},
		5);
}

// A main thread on a small stack (a coroutine, a goroutine) must not run
// dlopen() and the agent on that stack. Loading the agent needs more than the
// 4 KiB here, and the guard page below it turns an overflow into a crash
// instead of silent corruption.
TEST_CASE("attach works when the main thread runs on a small stack",
	  "[cli][attach]")
{
	check_attach_keeps_target_running(
		[](volatile unsigned long *progress) {
			const size_t page = 4096, size = 4096;
			auto *mem = static_cast<char *>(
				mmap(nullptr, page + size,
				     PROT_READ | PROT_WRITE,
				     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
			if (mem == MAP_FAILED ||
			    mprotect(mem, page, PROT_NONE) != 0)
				_exit(1);
			ucontext_t caller, coroutine;
			getcontext(&coroutine);
			coroutine.uc_stack.ss_sp = mem + page;
			coroutine.uc_stack.ss_size = size;
			coroutine.uc_link = nullptr;
			small_stack_progress = progress;
			makecontext(&coroutine, allocate_forever_on_small_stack,
				    0);
			swapcontext(&caller, &coroutine);
		},
		5);
}
