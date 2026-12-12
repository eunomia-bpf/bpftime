#include "catch2/catch_message.hpp"
#include <boost/interprocess/creation_tags.hpp>
#include <boost/interprocess/interprocess_fwd.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <bpf_map/userspace/per_cpu_array_map.hpp>
#include <bpftime_shm_json.hpp>
#include <bpftime_shm_internal.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdlib>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <json.hpp>
#include <sched.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <bpf_map/map_common_def.hpp>
#include "common_def.hpp"
#include "catch2/internal/catch_run_context.hpp"
#include <algorithm>
#include <random>
#include <linux/bpf.h>
#include "bpf_attach_ctx.hpp"

using namespace boost::interprocess;
using namespace bpftime;
using json = nlohmann::json;

TEST_CASE("Test buffer_to_hex_string function")
{
	unsigned char buffer[] = { 0x12, 0x34, 0x56, 0x78 };
	std::string expected = "12345678";
	std::string result = buffer_to_hex_string(buffer, sizeof(buffer));
	REQUIRE(result == expected);
}

TEST_CASE("Test hex_string_to_buffer function")
{
	std::string hexString = "12345678";
	unsigned char expected[] = { 0x12, 0x34, 0x56, 0x78 };
	unsigned char buffer[sizeof(expected)];
	int result = hex_string_to_buffer(hexString, buffer, sizeof(buffer));
	REQUIRE(result == 0);
	REQUIRE(std::memcmp(buffer, expected, sizeof(buffer)) == 0);
}

TEST_CASE("Test hex_string_to_buffer function with invalid input")
{
	std::string hexString = "1234567";
	unsigned char buffer[4];
	int result = hex_string_to_buffer(hexString, buffer, sizeof(buffer));
	REQUIRE(result == -1);
}

static const char *SHM_NAME = "BPFTIME_TEST_SHM_JSON_IMPORT_EXPORT";
// original code from libebpf repo
const unsigned char bpf_add_mem_64_bit_minimal[] =
	""
	"\x61\x12\x00\x00\x00\x00\x00\x00"
	"\x61\x10\x04\x00\x00\x00\x00\x00"
	"\x0f\x20\x00\x00\x00\x00\x00\x00"
	"\x95\x00\x00\x00\x00\x00\x00\x00"
	"";

TEST_CASE("Test bpftime shm json import/export")
{
	bpftime_shm shm(SHM_NAME, shm_open_type::SHM_REMOVE_AND_CREATE);
	shm_write_window_guard shm_window(shm);

	SECTION("Test shm json export")
	{
		// export empty shm to json
		REQUIRE(bpftime_export_shm_to_json(shm,
					   "/tmp/bpftime_test_shm_json.json") == 0);
		shm.add_bpf_prog(4,
				 (const ebpf_inst *)bpf_add_mem_64_bit_minimal,
				 4, "test_prog", BPF_PROG_TYPE_SOCKET_FILTER);
		shm.add_tracepoint(5, 123245, 6);
		bpf_link_create_args args = {
			.prog_fd = 4,
			.target_fd = 5,
		};
		shm.add_bpf_link(7, &args);
		shm.add_bpf_map(8, "test_map1",
				bpf_map_attr{ .type = BPF_MAP_TYPE_ARRAY,
					      .key_size = 4,
					      .value_size = 4,
					      .max_ents = 10 });
		shm.add_bpf_map(9, "test_map2",
				bpf_map_attr{ .type = BPF_MAP_TYPE_PERCPU_ARRAY,
					      .key_size = 4,
					      .value_size = 4,
					      .max_ents = 10 });
		shm.attach_perf_to_bpf(5, 4,{});
		int res = bpftime_export_shm_to_json(shm,
					   "/tmp/bpftime_test_shm_json.json");
        REQUIRE(res == 0);
	}

	SECTION("Test shm json import")
	{
		bpftime_shm shm2(SHM_NAME, shm_open_type::SHM_OPEN_ONLY);
		bpftime_import_shm_from_json(shm2,
		                 "/tmp/bpftime_test_shm_json.json");
		REQUIRE(shm2.is_prog_fd(4));
		REQUIRE(shm2.is_perf_fd(5));
		REQUIRE(shm2.is_exist_fake_fd(7));
		REQUIRE(shm2.is_map_fd(8));
		REQUIRE(shm2.is_map_fd(9));

		bpftime::bpf_attach_ctx ctx;
		ctx.init_attach_ctx_from_handlers(bpftime_get_runtime_config());
	}
}

static std::string make_temp_dir()
{
	char tmpl[] = "/tmp/bpftime_shm_json_XXXXXX";
	char *created = ::mkdtemp(tmpl);
	REQUIRE(created != nullptr);
	return std::string(created);
}

struct temp_dir_cleanup {
	std::string path;
	~temp_dir_cleanup()
	{
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
	}
};

static std::string unique_shm_name(const char *tag)
{
	return std::string("BPFTIME_TEST_SHM_JSON_") + tag + "_" +
	       std::to_string(::getpid());
}

struct shm_segment_cleanup {
	std::string name;
	~shm_segment_cleanup()
	{
		boost::interprocess::shared_memory_object::remove(name.c_str());
	}
};

static std::string read_text_file(const std::string &path)
{
	std::ifstream in(path, std::ios::binary);
	return std::string(std::istreambuf_iterator<char>(in),
			   std::istreambuf_iterator<char>());
}

static void write_text_file(const std::string &path,
			    const std::string &content, ::mode_t mode)
{
	int fd = ::open(path.c_str(),
			O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode);
	REQUIRE(fd >= 0);
	REQUIRE(::fchmod(fd, mode) == 0);
	REQUIRE(::write(fd, content.data(), content.size()) ==
		static_cast<ssize_t>(content.size()));
	REQUIRE(::close(fd) == 0);
}

static ::mode_t mode_of(const std::string &path)
{
	struct stat st {};
	REQUIRE(::stat(path.c_str(), &st) == 0);
	return st.st_mode & 0777;
}

struct umask_guard {
	::mode_t previous;
	explicit umask_guard(::mode_t mask) : previous(::umask(mask)) {}
	~umask_guard()
	{
		::umask(previous);
	}
};

static int count_export_temps(const std::string &dir)
{
	int count = 0;
	for (const auto &entry :
	     std::filesystem::directory_iterator(dir)) {
		if (entry.path().filename().string().rfind(
			    ".bpftime-export-", 0) == 0)
			count++;
	}
	return count;
}

TEST_CASE("Atomic JSON export creates and replaces regular files")
{
	const auto dir = make_temp_dir();
	temp_dir_cleanup dir_cleanup{ dir };
	const auto shm_name = unique_shm_name("replace");
	shm_segment_cleanup shm_cleanup{ shm_name };
	bpftime_shm shm(shm_name.c_str(),
			shm_open_type::SHM_REMOVE_AND_CREATE);
	shm_write_window_guard shm_window(shm);
	REQUIRE(shm.add_bpf_map(8, "atomic_map1",
				bpf_map_attr{ .type = BPF_MAP_TYPE_ARRAY,
					      .key_size = 4,
					      .value_size = 4,
					      .max_ents = 10 }) >= 0);

	const auto path = dir + "/export.json";
	REQUIRE(bpftime_export_shm_to_json(shm, path.c_str()) == 0);
	struct stat first {};
	REQUIRE(::stat(path.c_str(), &first) == 0);
	REQUIRE(S_ISREG(first.st_mode));
	json parsed = json::parse(read_text_file(path));
	REQUIRE(parsed["8"]["type"] == "bpf_map_handler");

	REQUIRE(shm.add_bpf_map(9, "atomic_map2",
				bpf_map_attr{ .type = BPF_MAP_TYPE_ARRAY,
					      .key_size = 4,
					      .value_size = 4,
					      .max_ents = 10 }) >= 0);
	REQUIRE(bpftime_export_shm_to_json(shm, path.c_str()) == 0);
	struct stat second {};
	REQUIRE(::stat(path.c_str(), &second) == 0);
	REQUIRE(second.st_ino != first.st_ino);
	parsed = json::parse(read_text_file(path));
	REQUIRE(parsed["9"]["type"] == "bpf_map_handler");
	REQUIRE(count_export_temps(dir) == 0);
}

TEST_CASE("Atomic JSON export respects the caller's umask")
{
	const auto dir = make_temp_dir();
	temp_dir_cleanup dir_cleanup{ dir };
	const auto shm_name = unique_shm_name("umask");
	shm_segment_cleanup shm_cleanup{ shm_name };
	bpftime_shm shm(shm_name.c_str(),
			shm_open_type::SHM_REMOVE_AND_CREATE);
	shm_write_window_guard shm_window(shm);
	REQUIRE(shm.add_bpf_map(8, "umask_map",
				bpf_map_attr{ .type = BPF_MAP_TYPE_ARRAY,
					      .key_size = 4,
					      .value_size = 4,
					      .max_ents = 10 }) >= 0);

	const auto private_path = dir + "/private.json";
	{
		umask_guard guard(077);
		REQUIRE(bpftime_export_shm_to_json(shm,
						   private_path.c_str()) == 0);
	}
	REQUIRE(mode_of(private_path) == 0600);
	REQUIRE(json::parse(read_text_file(private_path))["8"]["type"] ==
		"bpf_map_handler");

	const auto public_path = dir + "/public.json";
	{
		umask_guard guard(022);
		REQUIRE(bpftime_export_shm_to_json(shm,
						   public_path.c_str()) == 0);
	}
	REQUIRE(mode_of(public_path) == 0644);

	const auto existing = dir + "/existing.json";
	write_text_file(existing, "old", 0640);
	{
		umask_guard guard(077);
		REQUIRE(bpftime_export_shm_to_json(shm, existing.c_str()) == 0);
	}
	REQUIRE(mode_of(existing) == 0640);
	REQUIRE(json::parse(read_text_file(existing))["8"]["type"] ==
		"bpf_map_handler");
	REQUIRE(count_export_temps(dir) == 0);
}

TEST_CASE("Atomic JSON export writes through symlinked targets")
{
	const auto dir = make_temp_dir();
	temp_dir_cleanup dir_cleanup{ dir };
	const auto dir_a = dir + "/dir_a";
	const auto dir_b = dir + "/dir_b";
	REQUIRE(::mkdir(dir_a.c_str(), 0755) == 0);
	REQUIRE(::mkdir(dir_b.c_str(), 0755) == 0);
	const auto shm_name = unique_shm_name("symlink");
	shm_segment_cleanup shm_cleanup{ shm_name };
	bpftime_shm shm(shm_name.c_str(),
			shm_open_type::SHM_REMOVE_AND_CREATE);
	shm_write_window_guard shm_window(shm);
	REQUIRE(shm.add_bpf_map(8, "symlink_map",
				bpf_map_attr{ .type = BPF_MAP_TYPE_ARRAY,
					      .key_size = 4,
					      .value_size = 4,
					      .max_ents = 10 }) >= 0);

	const auto real_path = dir_b + "/real.json";
	write_text_file(real_path, "old", 0640);
	struct stat real_before {};
	REQUIRE(::stat(real_path.c_str(), &real_before) == 0);
	const auto link_path = dir_a + "/link.json";
	REQUIRE(::symlink("../dir_b/real.json", link_path.c_str()) == 0);
	REQUIRE(bpftime_export_shm_to_json(shm, link_path.c_str()) == 0);
	struct stat link_st {};
	REQUIRE(::lstat(link_path.c_str(), &link_st) == 0);
	REQUIRE(S_ISLNK(link_st.st_mode));
	const std::string expected_link = "../dir_b/real.json";
	char link_target[256];
	ssize_t link_len =
		::readlink(link_path.c_str(), link_target, sizeof(link_target));
	REQUIRE(link_len == static_cast<ssize_t>(expected_link.size()));
	REQUIRE(std::string(link_target, expected_link.size()) ==
		expected_link);
	struct stat real_after {};
	REQUIRE(::stat(real_path.c_str(), &real_after) == 0);
	REQUIRE(real_after.st_ino != real_before.st_ino);
	REQUIRE((real_after.st_mode & 0777) == 0640);
	REQUIRE(json::parse(read_text_file(real_path))["8"]["type"] ==
		"bpf_map_handler");
	REQUIRE(count_export_temps(dir_a) == 0);
	REQUIRE(count_export_temps(dir_b) == 0);

	const auto dangling_path = dir_a + "/dangling.json";
	REQUIRE(::symlink("../dir_b/created.json", dangling_path.c_str()) == 0);
	{
		umask_guard guard(077);
		REQUIRE(bpftime_export_shm_to_json(shm,
						   dangling_path.c_str()) == 0);
	}
	struct stat dangling_st {};
	REQUIRE(::lstat(dangling_path.c_str(), &dangling_st) == 0);
	REQUIRE(S_ISLNK(dangling_st.st_mode));
	const auto created_path = dir_b + "/created.json";
	REQUIRE(mode_of(created_path) == 0600);
	REQUIRE(json::parse(read_text_file(created_path))["8"]["type"] ==
		"bpf_map_handler");
	REQUIRE(count_export_temps(dir_a) == 0);
	REQUIRE(count_export_temps(dir_b) == 0);

	const auto dir_link = dir_a + "/dirlink.json";
	REQUIRE(::symlink("../dir_b", dir_link.c_str()) == 0);
	struct stat dir_b_before {};
	REQUIRE(::stat(dir_b.c_str(), &dir_b_before) == 0);
	REQUIRE(bpftime_export_shm_to_json(shm, dir_link.c_str()) == -1);
	struct stat dir_link_st {};
	REQUIRE(::lstat(dir_link.c_str(), &dir_link_st) == 0);
	REQUIRE(S_ISLNK(dir_link_st.st_mode));
	struct stat dir_b_after {};
	REQUIRE(::stat(dir_b.c_str(), &dir_b_after) == 0);
	REQUIRE(dir_b_after.st_ino == dir_b_before.st_ino);
	REQUIRE(dir_b_after.st_mode == dir_b_before.st_mode);
	REQUIRE(count_export_temps(dir_a) == 0);
	REQUIRE(count_export_temps(dir_b) == 0);
}

TEST_CASE("Atomic JSON export writes to a character device")
{
	const auto shm_name = unique_shm_name("devnull");
	shm_segment_cleanup shm_cleanup{ shm_name };
	bpftime_shm shm(shm_name.c_str(),
			shm_open_type::SHM_REMOVE_AND_CREATE);
	shm_write_window_guard shm_window(shm);
	REQUIRE(shm.add_bpf_map(8, "devnull_map",
				bpf_map_attr{ .type = BPF_MAP_TYPE_ARRAY,
					      .key_size = 4,
					      .value_size = 4,
					      .max_ents = 10 }) >= 0);

	struct stat before {};
	REQUIRE(::stat("/dev/null", &before) == 0);
	REQUIRE(S_ISCHR(before.st_mode));
	REQUIRE(bpftime_export_shm_to_json(shm, "/dev/null") == 0);
	struct stat after {};
	REQUIRE(::stat("/dev/null", &after) == 0);
	REQUIRE(S_ISCHR(after.st_mode));
	REQUIRE(after.st_rdev == before.st_rdev);
}

TEST_CASE("Atomic JSON export preserves targets on pre-commit failure")
{
	const auto dir = make_temp_dir();
	temp_dir_cleanup dir_cleanup{ dir };
	const auto shm_name = unique_shm_name("failure");
	shm_segment_cleanup shm_cleanup{ shm_name };
	bpftime_shm shm(shm_name.c_str(),
			shm_open_type::SHM_REMOVE_AND_CREATE);
	shm_write_window_guard shm_window(shm);
	REQUIRE(shm.add_bpf_map(8, "failure_map",
				bpf_map_attr{ .type = BPF_MAP_TYPE_ARRAY,
					      .key_size = 4,
					      .value_size = 4,
					      .max_ents = 10 }) >= 0);

	REQUIRE(bpftime_export_shm_to_json(shm, nullptr) == -1);
	REQUIRE(bpftime_export_shm_to_json(shm, "") == -1);

	const auto subdir = dir + "/target-dir";
	REQUIRE(::mkdir(subdir.c_str(), 0750) == 0);
	struct stat dir_before {};
	REQUIRE(::stat(subdir.c_str(), &dir_before) == 0);
	REQUIRE(bpftime_export_shm_to_json(shm, subdir.c_str()) == -1);
	struct stat dir_after {};
	REQUIRE(::stat(subdir.c_str(), &dir_after) == 0);
	REQUIRE(S_ISDIR(dir_after.st_mode));
	REQUIRE(dir_after.st_ino == dir_before.st_ino);
	REQUIRE(dir_after.st_mode == dir_before.st_mode);
	REQUIRE(std::filesystem::is_empty(subdir));
	const auto missing = dir + "/missing/out.json";
	REQUIRE(bpftime_export_shm_to_json(shm, missing.c_str()) == -1);
	struct stat missing_st {};
	REQUIRE((::stat(missing.c_str(), &missing_st) == -1 &&
		 errno == ENOENT));

	const auto sentinel_path = dir + "/sentinel.json";
	write_text_file(sentinel_path, "SENTINEL_KEEP", 0640);
	struct stat sentinel_before {};
	REQUIRE(::stat(sentinel_path.c_str(), &sentinel_before) == 0);
	bpftime_shm no_manager(shm_open_type::SHM_NO_CREATE);
	REQUIRE(no_manager.get_manager() == nullptr);
	REQUIRE(bpftime_export_shm_to_json(no_manager,
					   sentinel_path.c_str()) == -1);
	REQUIRE(read_text_file(sentinel_path) == "SENTINEL_KEEP");
	struct stat sentinel_after {};
	REQUIRE(::stat(sentinel_path.c_str(), &sentinel_after) == 0);
	REQUIRE(sentinel_after.st_ino == sentinel_before.st_ino);
	REQUIRE((sentinel_after.st_mode & 0777) ==
		(sentinel_before.st_mode & 0777));
	REQUIRE(count_export_temps(dir) == 0);
}
