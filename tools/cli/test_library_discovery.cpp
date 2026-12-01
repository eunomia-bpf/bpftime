// Library discovery after a privilege drop that leaves an ancestor of the CLI
// untraversable, so std::filesystem::exists reports EACCES. Automatic
// discovery must skip those candidates and run the command; an inaccessible
// explicit -i location must take the normal "Library not found" exit.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <fcntl.h>
#include <grp.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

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
