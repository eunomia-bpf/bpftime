/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_shm_internal.hpp"
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include "bpftime_thread_ctx.hpp"
#endif
#include <boost/interprocess/exceptions.hpp>
#include <boost/interprocess/shared_memory_object.hpp>
#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
#include "cuda.h"
#endif
#include "syscall_context.hpp"
#include "synthetic_kallsyms.hpp"
#if __linux__
// Self-contained rootless tracepoint id synthesis. The syscall name->number
// table is generated inside runtime/ (syscall_id_table target); the syscall
// server must not include or link anything under attach/ to read it.
#include "syscall_id_list.h"
#include "platform_utils.hpp"
#endif
#include <cstdint>
#include <cerrno>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <signal.h>
#include <sys/stat.h>
#include <spdlog/spdlog.h>
#include <bpftime_shm.hpp>
#include <string>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <system_error>
#include <unistd.h>
#ifdef ENABLE_BPFTIME_VERIFIER
#include <bpftime-verifier.hpp>
#include <iomanip>
#include <sstream>
#endif
namespace bpftime
{
struct syscall_server_startup_state {
	std::once_flag once;
	// Negative errno-style code records the one-time startup failure.
	int startup_result = 0;
	std::string shm_name;
	pid_t owner_pid = -1;
	bool owns_shm = false;
};

static syscall_server_startup_state &startup_state()
{
	// HIP dependencies can call interposed libc functions before this DSO's
	// global constructors run. Initialize state on first use, before registering
	// its exit cleanup, so the name remains valid throughout that cleanup.
	static syscall_server_startup_state state;
	return state;
}
using namespace bpftime;
namespace {
// Probe a tracefs event id file through the next (non-interposed) libc
// symbols. This translation unit belongs to the LD_PRELOADed syscall server,
// whose open/openat/fopen handlers call resolve_redirected_path().
// Opening the file with std::ifstream here re-enters those interposed handlers
// and recurses until the stack is exhausted, so the real syscalls must be
// resolved with RTLD_NEXT.
bool read_real_tracepoint_id(const std::string &path_text, uint32_t &out_id)
{
	using openat_fn = int (*)(int, const char *, int, ...);
	using read_fn = ssize_t (*)(int, void *, size_t);
	using close_fn = int (*)(int);
	static openat_fn next_openat =
		(openat_fn)dlsym(RTLD_NEXT, "openat");
	static read_fn next_read = (read_fn)dlsym(RTLD_NEXT, "read");
	static close_fn next_close = (close_fn)dlsym(RTLD_NEXT, "close");
	if (next_openat == nullptr || next_read == nullptr ||
	    next_close == nullptr)
		return false;
	int fd = next_openat(AT_FDCWD, path_text.c_str(),
			     O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return false;
	char buffer[32];
	size_t filled = 0;
	while (filled < sizeof(buffer) - 1) {
		ssize_t n = next_read(fd, buffer + filled,
				      sizeof(buffer) - 1 - filled);
		if (n > 0) {
			filled += static_cast<size_t>(n);
			continue;
		}
		if (n == 0)
			break;
		if (errno != EINTR)
			break;
	}
	next_close(fd);
	if (filled == 0)
		return false;
	buffer[filled] = '\0';
	char *end = nullptr;
	unsigned long id = strtoul(buffer, &end, 10);
	if (end == buffer || id == 0 || id > UINT32_MAX)
		return false;
	out_id = static_cast<uint32_t>(id);
	return true;
}

// Whether the real /proc/kallsyms hides its addresses, read through
// RTLD_NEXT for the same reason as read_real_tracepoint_id above. Only a
// small sample is needed: one nonzero address means kptr_restrict does not
// apply here, and the real file must then be served unchanged.
bool real_kallsyms_hides_addresses()
{
	using openat_fn = int (*)(int, const char *, int, ...);
	using read_fn = ssize_t (*)(int, void *, size_t);
	using close_fn = int (*)(int);
	static openat_fn next_openat =
		(openat_fn)dlsym(RTLD_NEXT, "openat");
	static read_fn next_read = (read_fn)dlsym(RTLD_NEXT, "read");
	static close_fn next_close = (close_fn)dlsym(RTLD_NEXT, "close");
	if (next_openat == nullptr || next_read == nullptr ||
	    next_close == nullptr)
		return false;
	int fd = next_openat(AT_FDCWD, "/proc/kallsyms", O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return false;
	char buffer[1024];
	size_t filled = 0;
	while (filled < sizeof(buffer)) {
		ssize_t n = next_read(fd, buffer + filled,
				      sizeof(buffer) - filled);
		if (n > 0) {
			filled += static_cast<size_t>(n);
			continue;
		}
		if (n == 0)
			break;
		if (errno != EINTR)
			break;
	}
	next_close(fd);
	if (filled == 0)
		return false;
	return kallsyms_addresses_hidden(std::string_view(buffer, filled));
}

#if __linux__
// Rootless synthetic tracepoint id base. Must match the encoding consumed on
// the attach side so a synthesized ".../id" resolves to the same event.
constexpr int32_t rootless_synthetic_id_base = 0x40000000;

// Syscall name -> number map built once from the runtime-generated table.
// Local to this translation unit on purpose: reaching into attach/ for this
// mapping would re-introduce the layering inversion the self-contained
// syscall server exists to avoid.
const std::unordered_map<std::string, int32_t> &
rootless_syscall_name_to_nr()
{
	static const auto map = [] {
		std::unordered_map<std::string, int32_t> built;
		std::istringstream ss(table);
		std::string name;
		int32_t nr = 0;
		while (ss >> name >> nr)
			built.emplace(name, nr);
		// Tracepoint spelling vs kernel syscall name.
		if (auto it = built.find("umount2"); it != built.end())
			built.emplace("umount", it->second);
		return built;
	}();
	return map;
}

// Behaviourally identical to the attach-side synthetic tracepoint id
// encoder (same base, prefixes, bounds and return values), reimplemented
// here so the syscall server keeps zero attach/frida dependencies.
// Returns 0 for events that cannot be encoded so the caller falls back to
// the normal tracefs/open path.
int32_t rootless_synthetic_id_for_event(std::string_view event)
{
	if (event == "raw_syscalls/sys_enter")
		return rootless_synthetic_id_base;
	if (event == "raw_syscalls/sys_exit")
		return rootless_synthetic_id_base + 1;
	constexpr std::string_view enter_prefix = "syscalls/sys_enter_";
	constexpr std::string_view exit_prefix = "syscalls/sys_exit_";
	bool enter = event.starts_with(enter_prefix);
	if (!enter && !event.starts_with(exit_prefix))
		return 0;
	auto name = event.substr(
		enter ? enter_prefix.size() : exit_prefix.size());
	const auto &names = rootless_syscall_name_to_nr();
	auto found = names.find(std::string(name));
	if (name.empty() || found == names.end() || found->second < 0 ||
	    found->second >=
		    (INT32_MAX - rootless_synthetic_id_base) / 2 - 1)
		return 0;
	return rootless_synthetic_id_base + 2 * (found->second + 1) +
	       (enter ? 0 : 1);
}
#endif
// Real libc entry points resolved through RTLD_NEXT. Every filesystem
// operation below runs inside the LD_PRELOADed syscall server, whose
// open/openat/fopen handlers call resolve_redirected_path(); going through
// the interposed symbols would re-enter those handlers and recurse.
struct real_libc_fs {
	using openat_fn = int (*)(int, const char *, int, ...);
	using write_fn = ssize_t (*)(int, const void *, size_t);
	using close_fn = int (*)(int);
	using faccessat_fn = int (*)(int, const char *, int, int);
	openat_fn openat = nullptr;
	write_fn write = nullptr;
	close_fn close = nullptr;
	faccessat_fn faccessat = nullptr;
	using unlink_fn = int (*)(const char *);
	unlink_fn unlink = nullptr;

	static const real_libc_fs &instance()
	{
		static const real_libc_fs fs = [] {
			real_libc_fs fs;
			fs.openat = (openat_fn)dlsym(RTLD_NEXT, "openat");
			fs.write = (write_fn)dlsym(RTLD_NEXT, "write");
			fs.close = (close_fn)dlsym(RTLD_NEXT, "close");
			fs.faccessat =
				(faccessat_fn)dlsym(RTLD_NEXT, "faccessat");
			fs.unlink = (unlink_fn)dlsym(RTLD_NEXT, "unlink");
			return fs;
		}();
		return fs;
	}
};

bool is_tracefs_probe_event_list(std::string_view path)
{
	return path == "/sys/kernel/tracing/kprobe_events" ||
	       path == "/sys/kernel/tracing/uprobe_events" ||
	       path == "/sys/kernel/debug/tracing/kprobe_events" ||
	       path == "/sys/kernel/debug/tracing/uprobe_events";
}

// Per-process private directory backing the cached synthetic files. The
// owner pid makes fork handling explicit: a child process gets its own
// directory on first use and only the owner removes its directory at exit,
// so a forked child never deletes the parent's live cache.
struct synthetic_fs_state {
	std::mutex lock;
	std::string temp_dir;
	pid_t owner_pid = -1;
	bool atexit_registered = false;
	std::unordered_map<std::string, std::string> cached_files;
};

synthetic_fs_state &synthetic_fs()
{
	static synthetic_fs_state state;
	return state;
}

void cleanup_synthetic_fs() noexcept
{
	auto &state = synthetic_fs();
	std::lock_guard guard(state.lock);
	if (state.temp_dir.empty() || state.owner_pid != getpid())
		return;
	std::error_code ec;
	std::filesystem::remove_all(state.temp_dir, ec);
	state.temp_dir.clear();
	state.cached_files.clear();
	state.owner_pid = -1;
}

// Create the private 0700 temp directory. Caller holds synthetic_fs().lock
// and has already decided the current process owns no live directory.
bool create_synthetic_fs_dir_locked()
{
	auto &state = synthetic_fs();
	const char *tmp_root = getenv("TMPDIR");
	if (tmp_root == nullptr || tmp_root[0] == '\0')
		tmp_root = "/tmp";
	std::string templ = std::string(tmp_root) +
			    "/bpftime-synthetic-fs-" +
			    std::to_string(getpid()) + "-XXXXXX";
	std::vector<char> buffer(templ.begin(), templ.end());
	buffer.push_back('\0');
	if (mkdtemp(buffer.data()) == nullptr) {
		SPDLOG_WARN("Unable to create synthetic fs directory: {}",
			    errno);
		return false;
	}
	state.temp_dir = buffer.data();
	state.owner_pid = getpid();
	state.cached_files.clear();
	if (!state.atexit_registered) {
		// atexit handlers are inherited across fork and run in each
		// process; cleanup_synthetic_fs() re-checks ownership.
		std::atexit(cleanup_synthetic_fs);
		state.atexit_registered = true;
	}
	return true;
}

// Flatten a virtual absolute path into a single safe file name component.
std::string flatten_virtual_path(const std::string &virtual_path)
{
	std::string name;
	name.reserve(virtual_path.size());
	for (char ch : virtual_path)
		name.push_back(ch == '/' ? '_' : ch);
	return name;
}

// Write content once into a 0400 file inside the private directory. All
// syscalls use the RTLD_NEXT entries so materialization cannot recurse into
// the interposed open path. Caller holds synthetic_fs().lock.
std::optional<std::string>
materialize_synthetic_file_locked(const std::string &virtual_path,
				  const std::string &content)
{
	const auto &fs = real_libc_fs::instance();
	if (fs.openat == nullptr || fs.write == nullptr ||
	    fs.close == nullptr)
		return {};
	if (synthetic_fs().temp_dir.empty() &&
	    !create_synthetic_fs_dir_locked())
		return {};
	const std::string real_path =
		synthetic_fs().temp_dir + "/" +
		flatten_virtual_path(virtual_path);
	int fd = fs.openat(AT_FDCWD, real_path.c_str(),
			   O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
	if (fd < 0 && errno == EEXIST) {
		// No cache entry points at this name, so the file is a stale
		// remnant of an aborted materialization in this private dir.
		// Drop it and recreate instead of serving truncated content.
		if (fs.unlink == nullptr ||
		    fs.unlink(real_path.c_str()) != 0)
			return {};
		fd = fs.openat(AT_FDCWD, real_path.c_str(),
			       O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
	}
	if (fd < 0) {
		SPDLOG_WARN("Unable to create synthetic file for {}: {}",
			    virtual_path, errno);
		return {};
	}
	const char *data = content.data();
	size_t bytes_left = content.size();
	bool write_ok = true;
	while (bytes_left > 0) {
		ssize_t written = fs.write(fd, data, bytes_left);
		if (written < 0) {
			if (errno == EINTR)
				continue;
			write_ok = false;
			break;
		}
		if (written == 0) {
			write_ok = false;
			break;
		}
		data += written;
		bytes_left -= static_cast<size_t>(written);
	}
	// Read-only: callers must not mutate content shared through the cache.
	if (fchmod(fd, S_IRUSR) != 0)
		SPDLOG_WARN("Unable to chmod synthetic file {}: {}",
			    real_path, errno);
	if (!write_ok) {
		fs.close(fd);
		if (fs.unlink != nullptr)
			fs.unlink(real_path.c_str());
		return {};
	}
	fs.close(fd);
	return real_path;
}

} // namespace
// Why not use string_view? because parse_uint_from_file requires a c-string
static const std::string UPROBE_TYPE_FILE_NAME =
	"/sys/bus/event_source/devices/uprobe/type";
static const std::string URETPROBE_BIT_FILE_NAME =
	"/sys/bus/event_source/devices/uprobe/format/retprobe";
static const std::string KPROBE_TYPE_FILE_NAME =
	"/sys/bus/event_source/devices/kprobe/type";
static const std::string KRETPROBE_BIT_FILE_NAME =
	"/sys/bus/event_source/devices/kprobe/format/retprobe";

static bool pid_is_alive(int pid)
{
	return kill(pid, 0) == 0 || errno == EPERM;
}

// Returns true if another live syscall-server PID is registered, or if the
// snapshot fails (conservative: never wipe a potentially active session).
static bool has_other_alive_syscall_server(pid_t skip_pid) noexcept
{
	bool has_alive = false;
	const bool snapshot_ok =
		shm_holder.global_shared_memory
			.iterate_all_pids_in_alive_syscall_server_set(
				[&](int pid) {
					if (!has_alive && pid != skip_pid &&
					    pid_is_alive(pid)) {
						has_alive = true;
					}
				});
	return !snapshot_ok || has_alive;
}

static void remove_syscall_server_global_shm() noexcept
{
	if (startup_state().shm_name.empty()) {
		return;
	}
	// Static teardown (__destruct_shm) may already have unmapped the segment
	// before this atexit handler runs; touching the in-segment pid-set mutex
	// would then fault. The liveness flag lives in ordinary .bss and stays
	// readable, so once cleared only a name-based unlink is safe.
	if (!bpftime_global_shm_is_initialized()) {
		if (startup_state().owns_shm &&
		    getpid() == startup_state().owner_pid) {
			boost::interprocess::shared_memory_object::remove(
				startup_state().shm_name.c_str());
		}
		return;
	}
	// Non-owners/non-creators only detach bookkeeping; the PID set is lock-free.
	if (getpid() != startup_state().owner_pid ||
	    !startup_state().owns_shm) {
		shm_holder.global_shared_memory
			.remove_pid_from_alive_syscall_server_set(getpid());
		return;
	}
	shm_lifecycle_lock lifecycle_lock(startup_state().shm_name.c_str());
	shm_holder.global_shared_memory
		.remove_pid_from_alive_syscall_server_set(getpid());

	if (has_other_alive_syscall_server(-1)) {
		return;
	}

	bool has_alive_agent = false;
	bool agent_snapshot_ok =
		shm_holder.global_shared_memory
			.iterate_all_pids_in_alive_agent_set([&](int pid) {
				if (has_alive_agent) {
					return;
				}
				if (pid_is_alive(pid)) {
					has_alive_agent = true;
				}
			});
	if (!agent_snapshot_ok || has_alive_agent) {
		return;
	}
	boost::interprocess::shared_memory_object::remove(
		startup_state().shm_name.c_str());
}

// 1 = created the segment, 0 = attached to an existing one, negative = error.
// Narrow Boost-only boundary until boost::interprocess is replaced.
static int initialize_global_shm_with_ownership()
{
	for (const auto mode : { shm_open_type::SHM_CREATE_ONLY,
				 shm_open_type::SHM_CREATE_OR_OPEN }) {
		try {
			bpftime_initialize_global_shm(mode);
			return mode == shm_open_type::SHM_CREATE_ONLY ? 1 : 0;
		} catch (const boost::interprocess::interprocess_exception
				 &error) {
			if (mode == shm_open_type::SHM_CREATE_ONLY &&
			    error.get_error_code() ==
				    boost::interprocess::already_exists_error)
				continue;
			SPDLOG_ERROR("Failed to initialize shared memory: {}",
				     error.what());
			if (mode == shm_open_type::SHM_CREATE_ONLY)
				boost::interprocess::shared_memory_object::remove(
					startup_state().shm_name.c_str());
			return -EIO;
		}
	}
	return -EIO;
}

int start_up(syscall_context &ctx)
{
	std::call_once(startup_state().once, [&ctx]() {
		SPDLOG_INFO("Starting syscall server..");
		auto runtime_config = construct_runtime_config_from_env();
		SPDLOG_INFO("Initialize syscall server");

		startup_state().shm_name = get_global_shm_name();
		startup_state().owner_pid = getpid();
		shm_lifecycle_lock lifecycle_lock(
			startup_state().shm_name.c_str());
		const int shm_ownership =
			initialize_global_shm_with_ownership();
		if (shm_ownership < 0) {
			startup_state().startup_result = shm_ownership;
			return;
		}
		// Only the segment creator — or a loader reclaiming a
		// stale segment left by a crashed/SIGKILL'd server with
		// no other live syscall-server PID — may reset handlers.
		// Removing the segment at exit stays with its creator.
		const bool owns_session =
			shm_ownership == 1 ||
			!has_other_alive_syscall_server(getpid());
		startup_state().owns_shm = shm_ownership == 1;
		std::atexit(remove_syscall_server_global_shm);
		if (!shm_holder.global_shared_memory
			     .add_pid_into_alive_syscall_server_set(getpid())) {
			SPDLOG_WARN(
				"Unable to record alive syscall-server pid; disabling automatic shm removal");
			startup_state().owns_shm = false;
		}
#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
		if (!ctx.initialize_cuda()) {
			startup_state().startup_result = -EIO;
			return;
		}
#endif
		if (owns_session) {
			shm_holder.global_shared_memory.begin_new_session();
		} else {
			SPDLOG_DEBUG(
				"start_up: attaching to active syscall-server session; preserving live handlers");
		}
		shm_holder.global_shared_memory.set_mock_flag(
			&ctx.enable_mock_after_initialized);
#ifdef ENABLE_BPFTIME_VERIFIER
		std::vector<int32_t> helper_ids;
		std::map<int32_t, bpftime::verifier::BpftimeHelperProrotype>
			non_kernel_helpers;
		if (runtime_config.enable_kernel_helper_group) {
			for (auto x : bpftime_helper_group::
				     get_kernel_utils_helper_group()
					     .get_helper_ids()) {
				helper_ids.push_back(x);
			}
		}
		if (runtime_config.enable_shm_maps_helper_group) {
			for (auto x : bpftime_helper_group::
				     get_shm_maps_helper_group()
					     .get_helper_ids()) {
				helper_ids.push_back(x);
			}
		}
		if (runtime_config.enable_ufunc_helper_group) {
			for (const auto &[k, v] : get_ufunc_helper_protos()) {
				helper_ids.push_back(k);
				non_kernel_helpers[k] = v;
			}
		}
		verifier::set_available_helpers(helper_ids);
		SPDLOG_INFO("Enabling {} helpers", helper_ids.size());
		verifier::set_non_kernel_helpers(non_kernel_helpers);
#endif
		bpftime_set_runtime_config(std::move(runtime_config));
		// Set a variable to indicate the program that it's
		// controlled by bpftime
		setenv("BPFTIME_USED", "1", 0);
		SPDLOG_DEBUG("Set environment variable BPFTIME_USED");
		SPDLOG_INFO("bpftime-syscall-server started");
	});
	return startup_state().startup_result;
}

/*
 * this function is expected to parse integer in the range of [0, 2^31-1] from
 * given file using scanf format string fmt. If actual parsed value is
 * negative, the result might be indistinguishable from error
 */
static int parse_uint_from_file(const char *file, const char *fmt)
{
	int err, ret;
	FILE *f;

	f = fopen(file, "re");
	if (!f) {
		err = -errno;
		SPDLOG_ERROR("Failed to open {}: {}", file, err);
		return err;
	}
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wformat-nonliteral"
	err = fscanf(f, fmt, &ret);
#pragma GCC diagnostic pop
	if (err != 1) {
		err = err == EOF ? -EIO : -errno;
		SPDLOG_ERROR("Failed to parse {}: {}", file, err);
		fclose(f);
		return err;
	}
	fclose(f);
	return ret;
}

int determine_uprobe_perf_type()
{
	std::error_code ec;
	if (!std::filesystem::exists(UPROBE_TYPE_FILE_NAME, ec) || ec) {
		SPDLOG_DEBUG("Using mocked uporbe type value {} for file {}",
			     MOCKED_UPROBE_TYPE_VALUE, UPROBE_TYPE_FILE_NAME);
		return MOCKED_UPROBE_TYPE_VALUE;
	}
	return parse_uint_from_file(UPROBE_TYPE_FILE_NAME.c_str(), "%d\n");
}

int determine_uprobe_retprobe_bit()
{
	std::error_code ec;
	if (!std::filesystem::exists(URETPROBE_BIT_FILE_NAME, ec) || ec) {
		SPDLOG_DEBUG("Using mocked uretprobe bit value {} for file {}",
			     MOCKED_URETPROBE_BIT, URETPROBE_BIT_FILE_NAME);
		return MOCKED_URETPROBE_BIT;
	}
	return parse_uint_from_file(URETPROBE_BIT_FILE_NAME.c_str(),
				    "config:%d\n");
}
int determine_kprobe_perf_type()
{
	std::error_code ec;
	if (!std::filesystem::exists(KPROBE_TYPE_FILE_NAME, ec) || ec) {
		SPDLOG_DEBUG("Using mocked kprobe type value {} for file {}",
			     MOCKED_KPROBE_TYPE_VALUE, KPROBE_TYPE_FILE_NAME);
		return MOCKED_KPROBE_TYPE_VALUE;
	}
	return parse_uint_from_file(KPROBE_TYPE_FILE_NAME.c_str(), "%d\n");
}
int determine_kprobe_retprobe_bit()
{
	std::error_code ec;
	if (!std::filesystem::exists(KRETPROBE_BIT_FILE_NAME, ec) || ec) {
		SPDLOG_DEBUG("Using mocked uretprobe bit value {} for file {}",
			     MOCKED_KRETPROBE_BIT, KRETPROBE_BIT_FILE_NAME);
		return MOCKED_KRETPROBE_BIT;
	}
	return parse_uint_from_file(KRETPROBE_BIT_FILE_NAME.c_str(),
				    "config:%d\n");
}
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
namespace
{
// Self-contained BTF emitter, no libbpf: built from sizeof/offsetof so the
// blob matches bpftime_task_struct byte-for-byte. x86_64/arm64 are LE.
constexpr uint32_t BTF_KIND_INT = 1, BTF_KIND_PTR = 2, BTF_KIND_ARRAY = 3,
		   BTF_KIND_STRUCT = 4, BTF_KIND_FUNC = 12,
		   BTF_KIND_FUNC_PROTO = 13;
struct btf_writer {
	uint8_t types[1600];
	char strings[512] = {};
	size_t tlen = 0, slen = 1; // strings[0] is the empty NUL string
	uint32_t id = 0;
	static void le32(uint8_t *p, uint32_t v)
	{
		memcpy(p, &v, sizeof(v));
	}
	void u32(uint32_t v)
	{
		le32(types + tlen, v);
		tlen += 4;
	}
	uint32_t str(const char *s)
	{
		uint32_t off = static_cast<uint32_t>(slen);
		size_t n = strlen(s) + 1;
		memcpy(strings + slen, s, n);
		slen += n;
		return off;
	}
	// 12-byte type header (name, kind/vlen, size/type); returns new id.
	uint32_t type(const char *name, uint32_t kind, uint32_t vlen,
		      uint32_t size_or_type)
	{
		u32(name[0] ? str(name) : 0);
		u32((kind << 24) | (vlen & 0xff));
		u32(size_or_type);
		return ++id;
	}
	void member(const char *name, uint32_t mtype, uint32_t byte_off)
	{
		u32(str(name));
		u32(mtype);
		u32(byte_off * 8);
	}
	std::string finalize() const
	{
		std::string out(24 + tlen + slen, '\0');
		auto *p = reinterpret_cast<uint8_t *>(out.data());
		static const uint8_t magic[8] = {
			0x9f, 0xeb, 1, 0, 24, 0, 0, 0
		};
		memcpy(p, magic, sizeof(magic));
		le32(p + 8, 0);
		le32(p + 12, static_cast<uint32_t>(tlen));
		le32(p + 16, static_cast<uint32_t>(tlen));
		le32(p + 20, static_cast<uint32_t>(slen));
		memcpy(p + 24, types, tlen);
		memcpy(p + 24 + tlen, strings, slen);
		return out;
	}
};
} // namespace

// Build the fallback vmlinux BTF. Kept outside the anonymous namespace so its
// fixed-layout blob can be validated directly by the unit tests; the
// generator serves it only while no readable host BTF exists.
std::string emit_synthetic_vmlinux_btf()
{
	btf_writer w;
	using task = bpftime::bpftime_task_struct;
	const uint32_t u64 = w.type("u64", BTF_KIND_INT, 0, 8);
	w.u32(64);
	const uint32_t u32 = w.type("u32", BTF_KIND_INT, 0, 4);
	w.u32(32);
	const uint32_t ch = w.type("char", BTF_KIND_INT, 0, 1);
	w.u32(0x01000008); // signed, 8 bits
	const uint32_t comm_arr = w.type("", BTF_KIND_ARRAY, 0, 0);
	w.u32(ch);
	w.u32(u32);
	w.u32(sizeof(task::comm));
	const uint32_t sched = w.type("sched_entity", BTF_KIND_STRUCT, 1, 8);
	w.member("sum_exec_runtime", u64, 0);
#if defined(__aarch64__)
	const uint32_t uw = w.type("", BTF_KIND_STRUCT, 1, 8);
	w.member("tp_value", u64, 0);
#endif
	const uint32_t thread = w.type("thread_struct", BTF_KIND_STRUCT, 1, 8);
#if defined(__x86_64__)
	w.member("fsbase", u64, 0);
#else
	w.member("uw", uw, 0);
#endif
	const uint32_t task_id =
		w.type("task_struct", BTF_KIND_STRUCT, 9, sizeof(task));
	w.member("pid", u32, offsetof(task, pid));
	w.member("tgid", u32, offsetof(task, tgid));
	w.member("__state", u32, offsetof(task, state));
	w.member("flags", u32, offsetof(task, flags));
	w.member("nvcsw", u64, offsetof(task, nvcsw));
	w.member("nivcsw", u64, offsetof(task, nivcsw));
	w.member("se", sched, offsetof(task, sum_exec_runtime));
	w.member("thread", thread, offsetof(task, tpbase));
	w.member("comm", comm_arr, offsetof(task, comm));
	const uint32_t void_ptr = w.type("", BTF_KIND_PTR, 0, 0);
	const uint32_t meta = w.type("bpf_iter_meta", BTF_KIND_STRUCT, 3, 24);
	w.member("seq", void_ptr, 0);
	w.member("session_id", u64, 8);
	w.member("seq_num", u64, 16);
	// PTR types must be emitted before the struct/member referencing them.
	const uint32_t meta_ptr = w.type("", BTF_KIND_PTR, 0, meta);
	const uint32_t task_ptr = w.type("", BTF_KIND_PTR, 0, task_id);
	const uint32_t iter = w.type("bpf_iter__task", BTF_KIND_STRUCT, 2, 16);
	w.member("meta", meta_ptr, 0);
	w.member("task", task_ptr, 8);
	const uint32_t iter_ptr = w.type("", BTF_KIND_PTR, 0, iter);
	const uint32_t proto = w.type("", BTF_KIND_FUNC_PROTO, 1, 0);
	w.u32(w.str("ctx"));
	w.u32(iter_ptr);
	w.type("bpf_iter_task", BTF_KIND_FUNC, 1, proto);
	return w.finalize();
}
#endif
std::optional<std::string>
get_synthetic_file_content(const std::filesystem::path &path)
{
	auto path_text = path.string();
	constexpr std::string_view debug_tracepoint_root =
		"/sys/kernel/debug/tracing/events/";
	constexpr std::string_view tracepoint_root =
		"/sys/kernel/tracing/events/";
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
	// Serve the aligned synthetic BTF only when the shared layout decision
	// rejects the host BTF (unreadable, unparseable, or an offset outside
	// the fixed task slot). The runtime writes its current-task fields at
	// that same decision's offsets, so the served BTF always matches the
	// bytes a consumer reads. An explicit BPFTIME_BTF_PATH override is
	// returned directly in resolve_redirected_path() and never reaches
	// this generator.
	if (path_text == "/sys/kernel/btf/vmlinux" &&
	    !bpftime::bpftime_resolve_current_task_btf_layout().use_host_btf)
		return emit_synthetic_vmlinux_btf();
#endif
	if (is_tracefs_probe_event_list(path_text)) {
		const auto &fs = real_libc_fs::instance();
		if (fs.openat == nullptr || fs.close == nullptr)
			return {};
		int fd = fs.openat(AT_FDCWD, path.c_str(), O_RDONLY | O_CLOEXEC);
		if (fd >= 0) {
			fs.close(fd);
			return {}; // Preserve a readable native event list.
		}
		if (errno == ENOENT || errno == EACCES || errno == EPERM)
			return std::string{}; // No tracefs events in userspace PMUs.
		return {};
	}
	const bool is_tracepoint_id =
		(path_text.starts_with(debug_tracepoint_root) ||
		 path_text.starts_with(tracepoint_root)) &&
		path_text.ends_with("/id");
	// Rootless containers expose an all-zero /proc/kallsyms. Serve a
	// built-in synthetic table so an unmodified profiler can initialize
	// without an external System.map, but only while the real file hides
	// its addresses: a privileged kernel reports real ones, and its
	// addresses must survive. An explicit BPFTIME_KALLSYMS_PATH redirect
	// takes precedence in resolve_redirected_path() and never reaches here.
	if (is_synthetic_kallsyms_path(path_text) &&
	    real_kallsyms_hides_addresses()) {
		SPDLOG_DEBUG("serving built-in synthetic /proc/kallsyms");
		return synthetic_kallsyms_content();
	}
	if (is_tracepoint_id) {
		// When tracefs is accessible, the real id file carries a valid
		// kernel tracepoint id. Returning no content lets the normal
		// open path read that ID and keeps kernel-mode opens unchanged.
		uint32_t real_id = 0;
		if (read_real_tracepoint_id(path_text, real_id))
			return {};
		// Encode only syscall events understood by the receiving attach
		// implementation. The same event has one ID under both mounts.
#if __linux__
		const size_t root_size = path_text.starts_with(tracepoint_root) ?
			tracepoint_root.size() : debug_tracepoint_root.size();
		const auto event = std::string_view(path_text).substr(
			root_size, path_text.size() - root_size - 3);
		int32_t id = rootless_synthetic_id_for_event(event);
		if (id != 0)
			return std::to_string(id) + "\n";
		// rootless_synthetic_id_for_event only encodes
		// syscalls/sys_enter_* and syscalls/sys_exit_*. Every other
		// tracepoint (sched/..., raw_syscalls/...) falls back to the
		// same path-derived id used to build the rootless tracepoint
		// table, so the id the profiler reads resolves back to this
		// event when it attaches. Without this fallback an unreadable
		// tracefs id file yields ENOENT and an unmodified profiler
		// aborts during startup.
		return std::to_string(
			       rootless::synthetic_tracepoint_id(path_text)) +
		       "\n";
#endif
		return {};
	}
	if (path == UPROBE_TYPE_FILE_NAME) {
		SPDLOG_DEBUG("{} is uprobe type file", path.c_str());
		return std::to_string(MOCKED_UPROBE_TYPE_VALUE);
	} else if (path == URETPROBE_BIT_FILE_NAME) {
		SPDLOG_DEBUG("{} is uretprobe bit file", path.c_str());
		return "config:" + std::to_string(MOCKED_URETPROBE_BIT);
	} else if (path == KPROBE_TYPE_FILE_NAME) {
		SPDLOG_DEBUG("{} is kprobe type file", path.c_str());
		return std::to_string(MOCKED_KPROBE_TYPE_VALUE);
	} else if (path == KRETPROBE_BIT_FILE_NAME) {
		SPDLOG_DEBUG("{} is kretprobe bit file", path.c_str());
		return "config:" + std::to_string(MOCKED_KRETPROBE_BIT);
	}
	SPDLOG_DEBUG("Unmocked file path: {}", path.c_str());
	return {};
}

std::optional<std::string>
resolve_redirected_path(const std::filesystem::path &full_path, bool writable)
{
	const std::string virtual_path = full_path.string();
	if (writable && is_tracefs_probe_event_list(virtual_path))
		return {}; // Tracefs registration writes must remain native.
	// Explicit user-supplied overrides redirect straight to the given real
	// file: no generated content, no temp copy, and empty values are treated
	// as unset.
	const char *kallsyms_override = getenv("BPFTIME_KALLSYMS_PATH");
	if (is_synthetic_kallsyms_path(virtual_path) &&
	    kallsyms_override != nullptr && kallsyms_override[0] != '\0')
		return std::string(kallsyms_override);
	const char *btf_override = getenv("BPFTIME_BTF_PATH");
	if (virtual_path == "/sys/kernel/btf/vmlinux" && btf_override != nullptr &&
	    btf_override[0] != '\0')
		return std::string(btf_override);
	// Everything else is only redirected when generated content exists.
	auto content = get_synthetic_file_content(full_path);
	if (!content)
		return {};
	auto &state = synthetic_fs();
	std::lock_guard guard(state.lock);
	// Fork safety: a child inherits the parent's directory path but must not
	// touch it. Drop the inherited mapping and lazily create a directory the
	// child actually owns on its first redirect.
	if (state.owner_pid != -1 && state.owner_pid != getpid()) {
		state.temp_dir.clear();
		state.cached_files.clear();
		state.owner_pid = -1;
	}
	if (auto cached = state.cached_files.find(virtual_path);
	    cached != state.cached_files.end()) {
		const auto &fs = real_libc_fs::instance();
		// Re-materialize if the cached file was removed out of band.
		if (fs.faccessat == nullptr ||
		    fs.faccessat(AT_FDCWD, cached->second.c_str(), F_OK, 0) ==
			    0)
			return cached->second;
		state.cached_files.erase(cached);
	}
	auto real_path =
		materialize_synthetic_file_locked(virtual_path, *content);
	if (!real_path)
		return {};
	state.cached_files.emplace(virtual_path, *real_path);
	return real_path;
}

std::optional<std::filesystem::path>
resolve_filename_and_fd_to_full_path(int fd, const char *file)
{
	if (file == nullptr) {
		return {};
	}
	if (file[0] == '/') {
		return std::filesystem::path(file);
	}
	if (fd == AT_FDCWD) {
		return std::filesystem::path(file);
	}
	std::error_code ec;
	auto dir_path = std::filesystem::read_symlink(
		"/proc/self/fd/" + std::to_string(fd), ec);
	if (dir_path.empty()) {
		SPDLOG_ERROR("Unable to read exact path of fd {}, error={}: ",
			     fd, ec.value(), ec.message());
		return {};
	}
	if (!std::filesystem::is_directory(dir_path, ec) || ec) {
		SPDLOG_ERROR("fd {}, referring {}, is not a directory", fd,
			     dir_path.c_str());
		return {};
	}
	return dir_path / file;
}

} // namespace bpftime
