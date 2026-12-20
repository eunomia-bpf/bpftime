/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_shm_internal.hpp"
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include "bpftime_runtime_rs.h"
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
#include <sys/mman.h>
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
// Probe a file through the next (non-interposed) libc symbols. This
// translation unit belongs to the LD_PRELOADed syscall server, whose
// open/openat/fopen handlers call resolve_redirected_path(). Opening a file
// with std::ifstream here re-enters those interposed handlers and recurses
// until the stack is exhausted, so the real syscalls must be resolved with
// RTLD_NEXT. Returns the bytes read (never exceeding capacity), 0 on failure.
size_t read_real_file_once(const char *path, char *buffer, size_t capacity)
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
		return 0;
	int fd = next_openat(AT_FDCWD, path, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return 0;
	size_t filled = 0;
	while (filled < capacity) {
		ssize_t n = next_read(fd, buffer + filled,
				      capacity - filled);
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
	return filled;
}

bool read_real_tracepoint_id(const std::string &path_text, uint32_t &out_id)
{
	char buffer[32];
	size_t filled = read_real_file_once(path_text.c_str(), buffer,
						 sizeof(buffer) - 1);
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

// Whether the real /proc/kallsyms hides its addresses. Only a small sample is
// needed: one nonzero address means kptr_restrict does not apply here, and the
// real file must then be served unchanged.
bool real_kallsyms_hides_addresses()
{
	char buffer[1024];
	size_t filled = read_real_file_once("/proc/kallsyms", buffer,
						 sizeof(buffer));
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
	using read_fn = ssize_t (*)(int, void *, size_t);
	using write_fn = ssize_t (*)(int, const void *, size_t);
	using close_fn = int (*)(int);
	using faccessat_fn = int (*)(int, const char *, int, int);
	openat_fn openat = nullptr;
	read_fn read = nullptr;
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
			fs.read = (read_fn)dlsym(RTLD_NEXT, "read");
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

// Lazily read and rewrite the real /proc/kallsyms on its first open, inside a
// growable private anonymous mapping. Every filesystem call goes through the
// RTLD_NEXT libc entries above so the interposed open/read path can never
// recurse back into resolve_redirected_path(). The destructor unmaps the
// buffer as soon as the rewritten body has been copied into the materialized
// cache file, so this cold path keeps no resident mapping: a process that
// never opens /proc/kallsyms pays nothing, and the cached copy afterwards
// lives only on disk. When the real file cannot be read or turns out empty,
// the curated fallback table is served instead.
struct kallsyms_lazy_mapping {
	char *map = nullptr;
	size_t cap = 0;
	std::string_view rewritten;
	bool is_fallback = false;

	explicit kallsyms_lazy_mapping(const real_libc_fs &fs) noexcept
	{
#if __linux__
		if (fs.openat == nullptr || fs.read == nullptr ||
		    fs.close == nullptr) {
			is_fallback = true;
			return;
		}
		int fd = fs.openat(AT_FDCWD, "/proc/kallsyms",
				   O_RDONLY | O_CLOEXEC);
		if (fd < 0) {
			is_fallback = true;
			return;
		}
		// Single cleanup path for every read/grow failure: release
		// the fd and any partial mapping, then use the fallback table.
		auto give_up = [&]() noexcept {
			fs.close(fd);
			if (map != nullptr) {
				::munmap(map, cap);
				map = nullptr;
				cap = 0;
			}
			is_fallback = true;
		};
		size_t len = 0;
		for (;;) {
			if (len == cap) {
				size_t grow = cap ? cap << 1 : (1u << 20);
				void *p = map ? mremap(map, cap, grow,
						       MREMAP_MAYMOVE) :
						::mmap(nullptr, grow,
						       PROT_READ | PROT_WRITE,
						       MAP_PRIVATE |
							       MAP_ANONYMOUS,
						       -1, 0);
				if (p == MAP_FAILED) {
					give_up();
					return;
				}
				map = static_cast<char *>(p);
				cap = grow;
			}
			ssize_t n = fs.read(fd, map + len, cap - len);
			if (n > 0) {
				len += static_cast<size_t>(n);
			} else if (n == 0) {
				break;
			} else if (errno != EINTR) {
				give_up();
				return;
			}
		}
		if (len == 0) {
			give_up();
			return;
		}
		fs.close(fd);
		uint64_t next = SYNTHETIC_KALLSYMS_FIRST_ADDR;
		rewrite_hidden_kallsyms(map, len, next);
		rewritten = std::string_view(map, len);
#else
		// /proc/kallsyms does not exist off Linux; the redirect is
		// never selected because real_kallsyms_hides_addresses() cannot
		// observe a hidden table there.
		(void)fs;
		is_fallback = true;
#endif
	}

	std::string_view content() const noexcept
	{
		return is_fallback ? synthetic_kallsyms_fallback() : rewritten;
	}

	~kallsyms_lazy_mapping()
	{
		if (map != nullptr)
			::munmap(map, cap);
	}

	// The holder owns the mapping for one materialization only.
	kallsyms_lazy_mapping(const kallsyms_lazy_mapping &) = delete;
	kallsyms_lazy_mapping &
	operator=(const kallsyms_lazy_mapping &) = delete;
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
				  std::string_view content)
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

// Read a PMU type/format file when tracefs exposes it; rootless
// environments without the file get the matching mocked fallback.
static int determine_pmu_file_value(const std::string &file, int fallback,
					    const char *scanf_fmt)
{
	std::error_code ec;
	if (!std::filesystem::exists(file, ec) || ec) {
		SPDLOG_DEBUG("Using mocked value {} for file {}", fallback,
			     file);
		return fallback;
	}
	return parse_uint_from_file(file.c_str(), scanf_fmt);
}

int determine_uprobe_perf_type()
{
	return determine_pmu_file_value(UPROBE_TYPE_FILE_NAME,
					 MOCKED_UPROBE_TYPE_VALUE, "%d\n");
}

int determine_uprobe_retprobe_bit()
{
	return determine_pmu_file_value(URETPROBE_BIT_FILE_NAME,
					 MOCKED_URETPROBE_BIT,
					 "config:%d\n");
}

int determine_kprobe_perf_type()
{
	return determine_pmu_file_value(KPROBE_TYPE_FILE_NAME,
					 MOCKED_KPROBE_TYPE_VALUE, "%d\n");
}

int determine_kprobe_retprobe_bit()
{
	return determine_pmu_file_value(KRETPROBE_BIT_FILE_NAME,
					 MOCKED_KRETPROBE_BIT,
					 "config:%d\n");
}
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
namespace
{
// Minimal little-endian BTF writer. Offsets come from the same TaskStruct ABI
// used by current-task writes, so the fallback and the populated bytes agree.
struct btf_writer {
	struct member {
		const char *name;
		uint32_t type;
		uint32_t offset;
	};
	uint8_t types[1600]{};
	char strings[512]{};
	size_t tlen = 0, slen = 1;
	uint32_t next_id = 0;
	void u32(uint32_t value)
	{
		memcpy(types + tlen, &value, 4);
		tlen += 4;
	}
	uint32_t name(const char *s)
	{
		const uint32_t offset = slen;
		const size_t size = strlen(s) + 1;
		memcpy(strings + slen, s, size);
		slen += size;
		return offset;
	}
	uint32_t type(const char *s, uint32_t kind, uint32_t count,
		      uint32_t size)
	{
		u32(s[0] ? name(s) : 0);
		u32((kind << 24) | count);
		u32(size);
		return ++next_id;
	}
	void members(std::initializer_list<member> list)
	{
		for (const auto &m : list) {
			u32(name(m.name));
			u32(m.type);
			u32(m.offset * 8);
		}
	}
	std::string finish()
	{
		std::string out(24 + tlen + slen, '\0');
		auto *p = reinterpret_cast<uint8_t *>(out.data());
		const uint8_t header[24] = { 0x9f, 0xeb, 1, 0, 24, 0, 0, 0 };
		memcpy(p, header, sizeof(header));
		memcpy(p + 12, &tlen, 4);
		memcpy(p + 16, &tlen, 4);
		const uint32_t strings_len = slen;
		memcpy(p + 20, &strings_len, 4);
		memcpy(p + 24, types, tlen);
		memcpy(p + 24 + tlen, strings, slen);
		return out;
	}
};

std::string emit_synthetic_vmlinux_btf()
{
	constexpr uint32_t INT = 1, PTR = 2, ARRAY = 3, STRUCT = 4,
			       FUNC = 12, FUNC_PROTO = 13;
	using task = TaskStruct;
	btf_writer w;
	const uint32_t u64 = w.type("u64", INT, 0, 8);
	w.u32(64);
	const uint32_t u32 = w.type("u32", INT, 0, 4);
	w.u32(32);
	const uint32_t ch = w.type("char", INT, 0, 1);
	w.u32(0x01000008);
	const uint32_t comm = w.type("", ARRAY, 0, 0);
	w.u32(ch); w.u32(u32); w.u32(sizeof(((task *)0)->comm));
	const uint32_t sched = w.type("sched_entity", STRUCT, 1, 8);
	w.members({ { "sum_exec_runtime", u64, 0 } });
#if defined(__aarch64__)
	const uint32_t uw = w.type("", STRUCT, 1, 8);
	w.members({ { "tp_value", u64, 0 } });
#endif
	const uint32_t thread = w.type("thread_struct", STRUCT, 1, 8);
#if defined(__x86_64__)
	w.members({ { "fsbase", u64, 0 } });
#else
	w.members({ { "uw", uw, 0 } });
#endif
	const uint32_t task_id = w.type("task_struct", STRUCT, 9, sizeof(task));
	w.members({
		{ "pid", u32, offsetof(task, pid) },
		{ "tgid", u32, offsetof(task, tgid) },
		{ "__state", u32, offsetof(task, state) },
		{ "flags", u32, offsetof(task, flags) },
		{ "nvcsw", u64, offsetof(task, nvcsw) },
		{ "nivcsw", u64, offsetof(task, nivcsw) },
		{ "se", sched, offsetof(task, sum_exec_runtime) },
		{ "thread", thread, offsetof(task, tpbase) },
		{ "comm", comm, offsetof(task, comm) },
	});
	const uint32_t void_ptr = w.type("", PTR, 0, 0);
	const uint32_t meta = w.type("bpf_iter_meta", STRUCT, 3, 24);
	w.members({ { "seq", void_ptr, 0 }, { "session_id", u64, 8 },
		    { "seq_num", u64, 16 } });
	const uint32_t meta_ptr = w.type("", PTR, 0, meta);
	const uint32_t task_ptr = w.type("", PTR, 0, task_id);
	const uint32_t iter = w.type("bpf_iter__task", STRUCT, 2, 16);
	w.members({ { "meta", meta_ptr, 0 }, { "task", task_ptr, 8 } });
	const uint32_t iter_ptr = w.type("", PTR, 0, iter);
	const uint32_t proto = w.type("", FUNC_PROTO, 1, 0);
	w.u32(w.name("ctx")); w.u32(iter_ptr);
	w.type("bpf_iter_task", FUNC, 1, proto);
	return w.finish();
}
} // namespace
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
	// Use the real host BTF whenever the shared layout accepts it. The
	// explicit BTF-path override is resolved before synthetic content.
	// The host parser opens this same path through libc interposition.
	// Let that open reach the native file instead of recursively serving
	// the limited fallback BTF (which lacks pt_regs and tracepoint types).
	if (path_text == "/sys/kernel/btf/vmlinux" &&
	    !bpftime::bpftime_current_task_btf_resolving() &&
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
	// /proc/kallsyms never reaches this fallback table: when its addresses
	// are hidden, resolve_redirected_path() reads and rewrites the real
	// file lazily on its first open instead of generating content here.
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
	const bool is_kallsyms = is_synthetic_kallsyms_path(virtual_path);
	std::optional<std::string> owned;
	std::string_view content;
	if (is_kallsyms) {
		// A privileged kernel reports real addresses, which must be
		// served from the real file: fabricated offsets would make
		// every address-to-symbol lookup in the traced process wrong.
		// In an unprivileged container the hidden table is read and
		// rewritten lazily below.
		if (!real_kallsyms_hides_addresses())
			return {};
	} else if (!(owned = get_synthetic_file_content(full_path)))
		return {};
	else
		content = *owned;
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
	// Build the rewritten table on the first uncached open only. The
	// holder releases its temporary mapping at scope exit, so once the
	// body is materialized the only surviving copy is the cache file on
	// disk; a process that never opens /proc/kallsyms never maps it.
	std::optional<kallsyms_lazy_mapping> kallsyms;
	if (is_kallsyms)
		kallsyms.emplace(real_libc_fs::instance());
	auto real_path = materialize_synthetic_file_locked(
		virtual_path, is_kallsyms ? kallsyms->content() : content);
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
