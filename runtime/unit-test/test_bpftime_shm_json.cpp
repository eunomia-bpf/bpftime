#include <bpftime_shm_json.hpp>
#include <bpftime_shm_internal.hpp>
#include <boost/interprocess/creation_tags.hpp>
#include <boost/interprocess/interprocess_fwd.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#include <bpf_map/userspace/per_cpu_array_map.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <json.hpp>
#include <linux/bpf.h>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sched.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "common_def.hpp"

using namespace bpftime;
using json = nlohmann::json;

namespace
{
struct json_fixture {
	static unsigned next_id;
	std::string name = "bpftime-json-" + std::to_string(getpid()) + "-" +
			   std::to_string(++next_id);
	::shm_remove remover{ std::string(name) };
	bpftime_shm shm{ name.c_str(), shm_open_type::SHM_REMOVE_AND_CREATE };
	shm_write_window_guard write_window{ shm };
	std::string directory;
	std::string path;

	json_fixture()
	{
		auto pattern = (std::filesystem::temp_directory_path() /
				"bpftime-json-XXXXXX").string();
		auto result = mkdtemp(pattern.data());
		REQUIRE(result != nullptr);
		directory = result;
		path = directory + "/state.json";
	}
	~json_fixture()
	{
		std::error_code error;
		std::filesystem::remove_all(directory, error);
	}
	void write(const std::string &value)
	{
		std::ofstream file(path);
		file << value;
		file.close();
		REQUIRE(file.good());
	}
	std::string read() const
	{
		std::ifstream file(path);
		REQUIRE(file.is_open());
		return { std::istreambuf_iterator<char>(file), {} };
	}
	json snapshot()
	{
		REQUIRE(bpftime_export_shm_to_json(shm, path.c_str()) == 0);
		return json::parse(read());
	}
};
unsigned json_fixture::next_id = 0;

// r0 = 0; exit. No relocation, helper, or attachment is needed to encode it.
const ebpf_inst instructions[] = {
	{ .code = 0xb7, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
	{ .code = 0x95, .dst_reg = 0, .src_reg = 0, .off = 0, .imm = 0 },
};

void add_program(bpftime_shm &shm, int fd)
{
	REQUIRE(shm.add_bpf_prog(fd, instructions, 2, "json_program",
				 BPF_PROG_TYPE_SOCKET_FILTER) == fd);
	CHECK(static_cast<int>(std::get<bpf_prog_handler>(shm.get_manager()->get_handler(fd)).type) ==
	      BPF_PROG_TYPE_SOCKET_FILTER);
}
void add_map(bpftime_shm &shm, int fd)
{
	REQUIRE(shm.add_bpf_map(fd, "json_map",
			       { .type = BPF_MAP_TYPE_ARRAY, .key_size = 4,
				 .value_size = 8, .max_ents = 1 }) == fd);
}
} // namespace

TEST_CASE("C JSON import entry points report ENODEV without global shared memory",
	  "[json]")
{
	if (bpftime_global_shm_is_initialized())
		SKIP("global shared memory is already initialized in this process");
	errno = 0;
	CHECK(bpftime_import_global_shm_from_json("/nonexistent.json") == -1);
	CHECK(errno == ENODEV);
	errno = 0;
	CHECK(bpftime_import_shm_handler_from_json(3, "{}") == -1);
	CHECK(errno == ENODEV);
}

TEST_CASE("JSON instruction hex decoding is strict", "[json]")
{
	unsigned char expected[] = { 0x12, 0x34, 0xab, 0xff };
	CHECK(buffer_to_hex_string(expected, sizeof(expected)) == "1234abff");
	unsigned char actual[4]{};
	REQUIRE(hex_string_to_buffer("1234ABff", actual, sizeof(actual)) == 0);
	CHECK(std::memcmp(actual, expected, sizeof(actual)) == 0);
	for (const auto *bad : { "1234567", "123456789", "zz345678", "1z345678",
				"-1345678", "+1345678", " 1345678" }) {
		CAPTURE(bad);
		int result = 0;
		REQUIRE_NOTHROW(result = hex_string_to_buffer(bad, actual, sizeof(actual)));
		CHECK(result < 0);
	}
}

TEST_CASE("JSON definition graph round-trips with existing export", "[json]")
{
	json_fixture source;
	json_fixture restored;
	add_program(source.shm, 20);
	add_map(source.shm, 8);
	REQUIRE(source.shm.add_bpf_map(9, "json_percpu_array",
				     { .type = BPF_MAP_TYPE_PERCPU_ARRAY, .key_size = 4,
				       .value_size = 4, .max_ents = 10 }) == 9);
	REQUIRE(source.shm.add_tracepoint(30, -1, 1) == 30);
	// The link is read before the endpoints in fd order.
	bpf_link_create_args args{ .prog_fd = 20, .target_fd = 30 };
	REQUIRE(source.shm.add_bpf_link(10, &args) == 10);
	REQUIRE(source.shm.add_software_perf_event(40, 0, 1024, 10) == 40);
	REQUIRE(source.shm.perf_event_enable(40) == 0);
	const auto first = source.snapshot();
	REQUIRE(bpftime_import_shm_from_json(restored.shm, source.path.c_str()) == 0);
	CHECK(restored.snapshot() == first);
	const auto *manager = restored.shm.get_manager();
	const auto &link = std::get<bpf_link_handler>(manager->get_handler(10));
	CHECK(link.prog_id == 20);
	CHECK(link.attach_target_id == 30);
	const auto &prog = std::get<bpf_prog_handler>(manager->get_handler(20));
	CHECK(static_cast<int>(prog.type) == BPF_PROG_TYPE_SOCKET_FILTER);
	REQUIRE(prog.insns.size() == 2);
	CHECK(std::memcmp(prog.insns.data(), instructions, sizeof(instructions)) == 0);
}

TEST_CASE("JSON legacy links avoid standard and reserved descriptors", "[json]")
{
	json_fixture source;
	json_fixture restored;
	add_program(source.shm, 20);
	REQUIRE(source.shm.add_tracepoint(30, -1, 1) == 30);
	auto legacy = source.snapshot();
	legacy["20"]["attr"]["attach_fds"] = { 30, 30 };
	int link_fd = STDERR_FILENO + 1;
	SECTION("standard descriptors are not synthesized") {}
	SECTION("existing and explicitly reserved descriptors are skipped")
	{
		add_map(restored.shm, 3);
		add_map(source.shm, 4);
		legacy["4"] = source.snapshot()["4"];
		link_fd = 5;
	}
	source.write(legacy.dump());
	REQUIRE(bpftime_import_shm_from_json(restored.shm, source.path.c_str()) == 0);
	const auto *manager = restored.shm.get_manager();
	REQUIRE(std::holds_alternative<bpf_link_handler>(manager->get_handler(link_fd)));
	const auto &link = std::get<bpf_link_handler>(manager->get_handler(link_fd));
	CHECK(link.prog_id == 20);
	CHECK(link.attach_target_id == 30);
	const auto normalized = restored.snapshot();
	size_t link_count = 0;
	for (const auto &record : normalized)
		if (record.at("type") == "bpf_link_handler") ++link_count;
	CHECK(link_count == 1);
	for (int fd = STDIN_FILENO; fd <= STDERR_FILENO; ++fd) {
		CHECK_FALSE(manager->is_allocated(fd));
		// Exercise the intercepted close path without closing the test's stdio.
		restored.shm.close_fd(fd);
	}
	CHECK(restored.snapshot() == normalized);
}

TEST_CASE("JSON import failures preserve existing objects and references", "[json]")
{
	json_fixture fixture;
	add_program(fixture.shm, 20);
	add_map(fixture.shm, 8);
	REQUIRE(fixture.shm.add_tracepoint(30, -1, 1) == 30);
	bpf_link_create_args args{};
	args.prog_fd = 20;
	args.target_fd = 30;
	args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	REQUIRE(fixture.shm.add_bpf_link(10, &args) == 10);
	const auto original = fixture.snapshot();
	for (int invalid_fd : { -1, STDIN_FILENO, STDOUT_FILENO, STDERR_FILENO,
				static_cast<int>(fixture.shm.get_manager()->size()) }) {
		int result = 0;
		REQUIRE_NOTHROW(result = bpftime::bpftime_import_shm_handler_from_json(
				       fixture.shm, invalid_fd, original["8"].dump().c_str()));
		CHECK(result < 0);
		CHECK(fixture.snapshot() == original);
	}
	CHECK(bpftime::bpftime_import_shm_handler_from_json(fixture.shm, 100, nullptr) < 0);
	CHECK(bpftime_import_shm_from_json(fixture.shm, nullptr) < 0);
	const uint32_t key = 0;
	const uint64_t value = 0x123456789abcdef0;
	REQUIRE(fixture.shm.bpf_map_update_elem(8, &key, &value, 0, false) == 0);

	for (const auto *bad : { "", "{", "[]", "null", "0", "{}",
				"{\"type\":\"unknown_handler\"}" }) {
		CAPTURE(bad);
		int result = 0;
		REQUIRE_NOTHROW(result = bpftime::bpftime_import_shm_handler_from_json(
				fixture.shm, 100, bad));
		CHECK(result < 0);
		CHECK(fixture.snapshot() == original);
	}
	// Replacing a link with a map used to cascade deletion to the old perf
	// target. A collision must be rejected before any graph mutation.
	for (int fd : { 8, 10, 20, 30 }) {
		CAPTURE(fd);
		CHECK(bpftime::bpftime_import_shm_handler_from_json(
			      fixture.shm, fd, original["8"].dump().c_str()) < 0);
		CHECK(fixture.snapshot() == original);
	}
	json invalid = { { "40", original["8"] },
			 { "100", { { "type", "unknown_handler" } } } };
	fixture.write(invalid.dump());
	int result = 0;
	REQUIRE_NOTHROW(result = bpftime_import_shm_from_json(fixture.shm, fixture.path.c_str()));
	CHECK(result < 0);
	CHECK(fixture.snapshot() == original);
	// Definitions are checked before an otherwise valid map can be installed.
	auto external_map = original["8"];
	external_map["attr"]["map_type"] =
		static_cast<int>(bpftime::bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY);
	auto oversized_map = original["8"];
	oversized_map["attr"]["max_entries"] = UINT32_MAX;
	const std::vector<json> invalid_definitions = {
		external_map,
		oversized_map,
		{ { "type", "bpf_link_handler" },
		  { "attr", { { "prog_fd", 8 }, { "target_fd", 30 } } } },
		{ { "type", "bpf_link_handler" },
		  { "attr", { { "prog_fd", 20 }, { "target_fd", 101 } } } },
		{ { "type", "epoll_handler" } },
	};
	for (const auto &definition : invalid_definitions) {
		fixture.write(json{ { "40", original["8"] }, { "100", definition } }.dump());
		CHECK(bpftime_import_shm_from_json(fixture.shm, fixture.path.c_str()) < 0);
		CHECK(fixture.snapshot() == original);
	}
	// Unique staging IDs come from the decoded map, not publication-time
	// deduplication. Reject repeated keys and noncanonical numeric aliases.
	for (const auto *second_key : { "100", "0100" }) {
		const auto record = original["8"].dump();
		fixture.write(R"({"100":)" + record + R"(,")" +
			      second_key + R"(":)" + record + "}");
		CHECK(bpftime_import_shm_from_json(fixture.shm, fixture.path.c_str()) < 0);
		CHECK(fixture.snapshot() == original);
	}
	const auto *restored_value = fixture.shm.bpf_map_lookup_elem(8, &key, false);
	REQUIRE(restored_value != nullptr);
	CHECK(*static_cast<const uint64_t *>(restored_value) == value);
}

TEST_CASE("JSON resource preparation failures release unpublished maps", "[json]")
{
	json_fixture fixture;
	add_map(fixture.shm, 8);
	const auto original = fixture.snapshot();
	boost::interprocess::managed_shared_memory observer(
		boost::interprocess::open_only, fixture.name.c_str());
	const auto free_before = observer.get_free_memory();
	auto oversized_map = original["8"];
	// The dimensions fit uint32_t, but the allocation cannot fit this
	// segment. No backing pages need to be touched to discover that.
	REQUIRE(observer.get_size() / 8 + 1 < std::numeric_limits<uint32_t>::max());
	oversized_map["attr"]["max_entries"] = observer.get_size() / 8 + 1;
	const json input = { { "40", original["8"] }, { "41", oversized_map } };
	for (int attempt = 0; attempt < 3; ++attempt) {
		fixture.write(input.dump());
		int result = 0;
		REQUIRE_NOTHROW(result = bpftime_import_shm_from_json(
				       fixture.shm, fixture.path.c_str()));
		const int error = errno;
		CHECK(result == -1);
		CHECK(error == ENOMEM);
		CHECK(fixture.snapshot() == original);
		CHECK(observer.get_free_memory() == free_before);
	}
}

TEST_CASE("JSON rollback frees a map when its refcount allocation fails", "[json]")
{
	json_fixture fixture;
	add_map(fixture.shm, 8);
	const auto original = fixture.snapshot();
	const auto payload = original["8"].dump();
	const auto attr = std::get<bpf_map_handler>(
		fixture.shm.get_manager()->get_handler(8)).attr;
	boost::interprocess::managed_shared_memory observer(
		boost::interprocess::open_only, fixture.name.c_str());
	const auto free_before = observer.get_free_memory();
	bool reached_refcount_failure = false;
	for (size_t available = 64; available <= 4096; available += 16) {
		REQUIRE(free_before > available);
		void *allocation = nullptr;
		try {
			allocation = observer.allocate(free_before - available);
		} catch (const boost::interprocess::bad_alloc &) {
			continue;
		}
		struct reservation_guard {
			boost::interprocess::managed_shared_memory &memory;
			void *allocation;
			~reservation_guard() { memory.deallocate(allocation); }
		} reservation{ observer, allocation };
		const auto constrained_free = observer.get_free_memory();
		// Calibrate against this allocator instead of assuming Boost's block
		// size. has_map_impl && !can_share_map_impl proves the failure occurs
		// after the map implementation succeeds, at its refcount allocation.
		{
			bpf_map_handler probe(40, "json_map", observer, attr);
			try {
				probe.map_init(observer);
			} catch (const boost::interprocess::bad_alloc &) {
				reached_refcount_failure = probe.has_map_impl() &&
							   !probe.can_share_map_impl();
			}
			probe.map_free(observer);
		}
		REQUIRE(observer.get_free_memory() == constrained_free);
		if (!reached_refcount_failure)
			continue;
		for (int attempt = 0; attempt < 3; ++attempt) {
			int result = 0;
			REQUIRE_NOTHROW(result = bpftime::bpftime_import_shm_handler_from_json(
					       fixture.shm, 40, payload.c_str()));
			const int error = errno;
			CHECK(result == -1);
			CHECK(error == ENOMEM);
			CHECK(observer.get_free_memory() == constrained_free);
			CHECK(fixture.snapshot() == original);
		}
		break;
	}
	REQUIRE(reached_refcount_failure);
	CHECK(observer.get_free_memory() == free_before);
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

TEST_CASE("Atomic JSON export creates and replaces regular files", "[json]")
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

TEST_CASE("Atomic JSON export respects the caller's umask", "[json]")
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

TEST_CASE("Atomic JSON export writes through symlinked targets", "[json]")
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

TEST_CASE("Atomic JSON export writes to a character device", "[json]")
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

TEST_CASE("Atomic JSON export preserves targets on pre-commit failure", "[json]")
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
