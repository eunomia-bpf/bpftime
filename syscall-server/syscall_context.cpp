/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_logger.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "bpf_attach_ctx.hpp"
#include "platform_utils.hpp"
#include <algorithm>
#include <bit>
#include <boost/interprocess/exceptions.hpp>
#ifdef ENABLE_BPFTIME_VERIFIER
#include <bpftime-verifier.hpp>
#endif
#include <cstdint>
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include "cuda.h"
#endif
#include "spdlog/fmt/fmt.h"
#include <cstdio>
#include <ebpf-vm.h>
#include "syscall_context.hpp"
#include "handler/map_handler.hpp"
#include <cstring>
#include <fcntl.h>
#if __linux__
#include "linux/perf_event.h"
#include <linux/bpf.h>
#include <asm/unistd.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <pthread.h>
#include <sys/resource.h>
#ifdef BPFTIME_BUILD_WITH_LIBBPF
#include <bpf/bpf.h>
#endif
#include <linux/perf_event.h>
#include <linux/filter.h>
#include <limits.h>
#include <linux/memfd.h>
#elif __APPLE__
#include "bpftime_epoll.h"
#endif
#include "spdlog/spdlog.h"
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <new>
#include <sched.h>
#include <vector>
#include "syscall_server_utils.hpp"
#include "local_epoll.hpp"
#include "rootless_map_files.hpp"
#include "seccomp_raw_syscall.hpp"
#include "perf_event_sampler.hpp"
#include "synthetic_kallsyms.hpp"
#include <optional>
#include <string>
#include <unistd.h>
#include <regex>

// In build option without libbpf, there might be no BPF_EXIT_INSN
#ifndef BPF_EXIT_INSN
#define BPF_EXIT_INSN()                                                        \
	((struct bpf_insn){ .code = BPF_JMP | BPF_EXIT,                        \
			    .dst_reg = 0,                                      \
			    .src_reg = 0,                                      \
			    .off = 0,                                          \
			    .imm = 0 })
#endif

#ifndef BPF_MOV64_IMM
#define BPF_MOV64_IMM(DST, IMM)                                                \
	((struct bpf_insn){ .code = BPF_ALU64 | BPF_MOV | BPF_K,               \
			    .dst_reg = DST,                                    \
			    .src_reg = 0,                                      \
			    .off = 0,                                          \
			    .imm = IMM })
#endif

using namespace bpftime;

namespace fmt_lib = spdlog::fmt_lib;

namespace {
thread_local unsigned int mock_disable_depth = 0;

std::string resolve_uprobe_map_file(const char *name)
{
	pid_t pid = 0;
	unsigned long long start = 0, end = 0;
	const bool map_file =
		rootless::parse_map_files_path(name, pid, start, end);
	if (!map_file
#if defined(__x86_64__) || defined(__aarch64__)
	    && strncmp(name, "/proc/self/fd/", 14) != 0
#endif
	)
		return std::string(name);
#if defined(__linux__)
	// Raw readlinkat bypasses the interposed syscall/open symbols and keeps
	// the exact kernel errno so a permission denial can be retried below.
	char buffer[PATH_MAX];
	int64_t rc = seccomp::raw_syscall(
		__NR_readlinkat, AT_FDCWD, (intptr_t)name, (intptr_t)buffer,
		sizeof(buffer) - 1, 0, 0);
	if (rc > 0) {
		buffer[rc] = '\0';
		if (buffer[0] == '/')
			return std::string(buffer, (size_t)rc);
	} else if (map_file && (rc == -EPERM || rc == -EACCES)) {
		if (auto resolution = rootless::resolve_map_files_path(name))
			return std::string(resolution->logical_path);
	}
	SPDLOG_WARN("Unable to resolve uprobe map file {}", name);
	return std::string(name);
#else
	std::error_code error;
	auto mapped_path =
		std::filesystem::read_symlink(std::string(name), error);
	if (error || !mapped_path.is_absolute()) {
		SPDLOG_WARN("Unable to resolve uprobe map file {}: {}", name,
			    error.message());
		return std::string(name);
	}
	return mapped_path.string();
#endif
}

void set_mock_fd_cloexec(int fd)
{
	int flags = fcntl(fd, F_GETFD);
	if (flags < 0) {
		return;
	}
	(void)fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
}

int create_unlinked_mock_fd(bool close_on_exec)
{
	char filename_buf[] = "/tmp/bpftime-mock.XXXXXX";
#if defined(__linux__)
	int fd = close_on_exec ? mkostemp(filename_buf, O_CLOEXEC) :
				 mkstemp(filename_buf);
#else
	int fd = mkstemp(filename_buf);
#endif
	if (fd < 0) {
		return fd;
	}
#if !defined(__linux__)
	if (close_on_exec) {
		set_mock_fd_cloexec(fd);
	}
#else
	(void)close_on_exec;
#endif
	if (unlink(filename_buf) != 0) {
		int err = errno;
		SPDLOG_WARN("Unable to unlink mock file {}: {}", filename_buf,
			    err);
	}
	return fd;
}


bool reject_unsupported_program_helpers(const union bpf_attr *attr)
{
	const auto *insns = reinterpret_cast<const ebpf_inst *>(
		(uintptr_t)attr->insns);
	for (uint32_t i = 0; i < attr->insn_cnt; ++i) {
		const auto &insn = insns[i];
		if (insn.code != (BPF_JMP | BPF_CALL) || insn.src_reg != 0 ||
		    insn.imm != BPF_FUNC_find_vma)
			continue;

		if (attr->log_buf != 0 && attr->log_size != 0) {
			auto *log = reinterpret_cast<char *>((uintptr_t)attr->log_buf);
			(void)snprintf(log, attr->log_size,
				       "invalid func bpf_find_vma#%d\n",
				       BPF_FUNC_find_vma);
		}
		errno = EINVAL;
		return true;
	}
	return false;
}

int get_bpf_obj_info_by_fd(int fd, void *info, uint32_t *info_len,
			   long (*syscall_fn)(long, ...))
{
#ifdef BPFTIME_BUILD_WITH_LIBBPF
	return bpf_obj_get_info_by_fd(fd, info, info_len);
#elif defined(__linux__)
	union bpf_attr attr = {};
	attr.info.bpf_fd = fd;
	attr.info.info_len = *info_len;
	attr.info.info = reinterpret_cast<uintptr_t>(info);
	int result = syscall_fn(__NR_bpf, BPF_OBJ_GET_INFO_BY_FD, &attr,
				sizeof(attr.info));
	if (result == 0)
		*info_len = attr.info.info_len;
	return result;
#else
	errno = ENOTSUP;
	return -1;
#endif
}

std::string format_verifier_program_dump(const uint64_t *instructions,
					 size_t instruction_count)
{
	fmt_lib::memory_buffer buffer;
	for (size_t i = 0; i < instruction_count; i++) {
		uint64_t inst = instructions[i];
		fmt_lib::format_to(std::back_inserter(buffer), "{:03}: ", i);
		for (int j = 0; j < 8; j++) {
			fmt_lib::format_to(std::back_inserter(buffer), "{:02X} ",
					   inst & 0xff);
			inst >>= 8;
		}
		fmt_lib::format_to(std::back_inserter(buffer), "\n");
	}
	return fmt_lib::to_string(buffer);
}
} // namespace

int syscall_context::reserve_handle_fd(bool close_on_exec)
{
#if defined(__linux__)
	// A mocked BPF handle only needs a unique kernel fd number, so a
	// /dev/null descriptor is sufficient and avoids creating and
	// unlinking a temp file for every BTF/map/prog/link handle.
	int open_flags = O_RDONLY | (close_on_exec ? O_CLOEXEC : 0);
	int fd = orig_openat_fn(AT_FDCWD, "/dev/null", open_flags, 0);
	if (fd < 0)
		return -1;
	if (fd <= 2) {
		// Standard descriptors must never become mocked handles,
		// even when the process closed one of them. Move the
		// descriptor above fd 2 atomically and release the low one.
		int dup_cmd = close_on_exec ? F_DUPFD_CLOEXEC : F_DUPFD;
		int duped = (int)orig_syscall_fn(__NR_fcntl, fd, dup_cmd, 3);
		orig_close_fn(fd);
		if (duped < 0)
			return -1;
		fd = duped;
	}
	return fd;
#else
	return create_unlinked_mock_fd(close_on_exec);
#endif
}

void syscall_context::load_config_from_env()
{
	const char *run_with_kernel_env = getenv("BPFTIME_RUN_WITH_KERNEL");
	if (run_with_kernel_env != nullptr) {
		run_with_kernel = true;
		SPDLOG_INFO("Using kernel eBPF runtime and maps");
	} else {
		run_with_kernel = false;
	}
	const char *not_load_pattern = getenv("BPFTIME_NOT_LOAD_PATTERN");
	if (not_load_pattern != nullptr) {
		SPDLOG_INFO("By pass kernel verifier pattern: {}",
			    not_load_pattern);
		by_pass_kernel_verifier_pattern = std::string(not_load_pattern);
	} else {
		by_pass_kernel_verifier_pattern.clear();
	}
}

#if __linux__
extern "C" uint64_t bpftime_get_current_pid_tgid(uint64_t, uint64_t, uint64_t,
						 uint64_t, uint64_t) noexcept;
namespace {
// Rootless synthetic id of syscalls/sys_enter_bpf (rootless_synthetic_id_for_event).
constexpr int32_t SYS_ENTER_BPF_SYNTHETIC_ID =
	0x40000000 + 2 * (__NR_bpf + 1);

// Kernel contexts: tracepoint sys_enter_bpf and raw sys_enter (args[0] = pt_regs).
struct tracepoint_sys_enter_context {
	unsigned short common_type;
	unsigned char common_flags;
	unsigned char common_preempt_count;
	int common_pid;
	long syscall_id;
	unsigned long args[6];
};
struct raw_tracepoint_context {
	uint64_t args[2];
};

enum class analysis_event_kind : uint8_t {
	sys_enter_bpf_tracepoint,
	sys_enter_raw_tracepoint,
};

// Flat fixed-size .bss table, no lock. handle_fd is FREE, BUSY (being
// filled or torn down) or the live handle the client closes. A live entry
// owns its program, JIT-compiled once at attach. Lookups pin an entry
// through `users` before running it; the closer retires the handle first,
// then frees the program once no lookup holds it.
//
// Close lifetime contract: the pin drain has no timeout, the same way
// bpf_link_release() synchronously waits for running callbacks. A cap could
// only free the program while a lookup runs (use-after-free) or leave the
// slot BUSY forever (table exhaustion), both rejected earlier. The wait is
// nevertheless bounded in fact: a pin is held only across one program run on
// the pinning thread, and every accepted program terminates - the uBPF
// interpreter enforces a fixed instruction limit, uBPF JIT admits only
// forward-only programs (backward jumps fall back to the bounded interpreter)
// and the LLVM JIT runs verifier-accepted programs. Thread death across
// fork() is the one way a pin can outlive its run; the atfork child handler
// below clears those inherited pins.
constexpr int ANALYSIS_SLOT_FREE = -1;
constexpr int ANALYSIS_SLOT_BUSY = -2;
struct analysis_attach_entry {
	std::atomic<int> handle_fd{ ANALYSIS_SLOT_FREE };
	std::atomic<uint32_t> users{ 0 };
	bpftime::bpftime_prog *prog = nullptr;
	uint64_t cookie = 0;
	analysis_event_kind kind =
		analysis_event_kind::sys_enter_bpf_tracepoint;
};
analysis_attach_entry analysis_attaches[16];

// Only the forking thread survives in the child, so pins inherited from
// threads that died in fork must not make a later close wait forever.
[[maybe_unused]] static const int analysis_atfork_status = pthread_atfork(
	nullptr, nullptr, [] {
		for (auto &entry : analysis_attaches)
			entry.users.store(0, std::memory_order_relaxed);
	});

void forget_analysis_attach(int handle_fd) noexcept
{
	if (handle_fd < 0)
		return;
	for (auto &entry : analysis_attaches) {
		int expected = handle_fd;
		if (entry.handle_fd.load(std::memory_order_relaxed) != handle_fd ||
		    !entry.handle_fd.compare_exchange_strong(
			    expected, ANALYSIS_SLOT_BUSY))
			continue;
		// Drain per the close lifetime contract above: every pin is
		// released by the same thread that ran the now-terminating
		// program, and pins of threads lost in fork() are cleared by
		// the atfork child handler. Close therefore always reclaims
		// the slot and the program with bounded progress.
		while (entry.users.load(std::memory_order_acquire) != 0)
			sched_yield();
		delete entry.prog;
		entry.prog = nullptr;
		entry.handle_fd.store(ANALYSIS_SLOT_FREE,
				      std::memory_order_release);
	}
}

// Lets an ioctl fail with -ENOSPC before it installs any attachment.
bool has_free_analysis_slot() noexcept
{
	for (const auto &entry : analysis_attaches)
		if (entry.handle_fd.load(std::memory_order_relaxed) ==
		    ANALYSIS_SLOT_FREE)
			return true;
	return false;
}

// Compiles the program once and registers it under the handle the client
// closes. Returns 0 or a negative errno: -EINVAL when the program cannot
// be loaded (the kernel rejects such a program before attach), -ENOSPC
// when the table is full.
int register_analysis_attach(int handle_fd, int prog_fd, uint64_t cookie,
			     analysis_event_kind kind) noexcept
{
	const auto *handler = std::get_if<bpftime::bpf_prog_handler>(
		&bpftime::shm_holder.global_shared_memory.get_handler(prog_fd));
	if (handler == nullptr)
		return -EBADF;
	auto *prog = new (std::nothrow) bpftime::bpftime_prog(
		handler->insns.data(), handler->insns.size(),
		handler->name.c_str());
	if (prog == nullptr)
		return -ENOMEM;
	prog->set_prog_fd(prog_fd);
	if (bpftime::load_prog_and_helpers(
		    prog, bpftime::bpftime_get_runtime_config()) < 0) {
		delete prog;
		return -EINVAL;
	}
	for (auto &entry : analysis_attaches) {
		int expected = ANALYSIS_SLOT_FREE;
		if (!entry.handle_fd.compare_exchange_strong(
			    expected, ANALYSIS_SLOT_BUSY))
			continue;
		entry.prog = prog;
		entry.cookie = cookie;
		entry.kind = kind;
		entry.handle_fd.store(handle_fd);
		return 0;
	}
	delete prog;
	return -ENOSPC;
}

bool is_sys_enter_bpf_perf_event(int perf_fd) noexcept
{
	const auto *handler = std::get_if<bpftime::bpf_perf_event_handler>(
		&bpftime::shm_holder.global_shared_memory.get_handler(perf_fd));
	const auto *tp = handler == nullptr ? nullptr :
		std::get_if<bpftime::tracepoint_perf_event_data>(
			&handler->data);
	return tp != nullptr &&
	       tp->tracepoint_id == SYS_ENTER_BPF_SYNTHETIC_ID;
}

// Runs one attached analysis program with the context the kernel tracepoint
// builds for the bpf(cmd, attr, size) call being emulated.
void run_analysis_program(const analysis_attach_entry &entry, int cmd,
			  const union bpf_attr *attr, size_t size) noexcept
{
	const bpftime::bpftime_prog &prog = *entry.prog;
	bpftime::current_thread_bpf_cookie = entry.cookie;
	uint64_t retval = 0;
	if (entry.kind == analysis_event_kind::sys_enter_bpf_tracepoint) {
		tracepoint_sys_enter_context tp{};
		// common_pid is the kernel task pid, i.e. the calling thread id.
		tp.common_pid = static_cast<int>(static_cast<uint32_t>(
			bpftime_get_current_pid_tgid(0, 0, 0, 0, 0)));
		tp.syscall_id = __NR_bpf;
		tp.args[0] = static_cast<unsigned long>(cmd);
		tp.args[1] = reinterpret_cast<uintptr_t>(attr);
		tp.args[2] = size;
		(void)prog.bpftime_prog_exec(&tp, sizeof(tp), &retval);
	} else {
		raw_tracepoint_context raw{ {
			bpftime::SYNTHETIC_TASK_STACK_ADDR + bpftime::SYNTHETIC_PTREGS_OFFSET, __NR_bpf } };
		(void)prog.bpftime_prog_exec(&raw, sizeof(raw), &retval);
	}
	bpftime::current_thread_bpf_cookie.reset();
}

void fire_analysis_tracepoints(int cmd, const union bpf_attr *attr,
			       size_t size) noexcept
{
	for (auto &entry : analysis_attaches) {
		if (entry.handle_fd.load(std::memory_order_relaxed) < 0)
			continue;
		// Pin, then recheck: a closer that retired the handle either
		// sees this pin and waits, or this load sees the retirement.
		entry.users.fetch_add(1);
		if (entry.handle_fd.load() >= 0)
			run_analysis_program(entry, cmd, attr, size);
		entry.users.fetch_sub(1);
	}
}
} // namespace
#else
static inline void fire_analysis_tracepoints(int, const union bpf_attr *,
					     size_t) noexcept
{
}
static inline void forget_analysis_attach(int) noexcept {}
#endif
bool syscall_context::mock_enabled_for_current_thread() const noexcept
{
	return mock_disable_depth == 0 &&
	       enable_mock.load(std::memory_order_relaxed);
}
bool syscall_context::mock_active_for_current_thread() const noexcept
{
	return mock_enabled_for_current_thread() &&
	       !initializing_cuda.load(std::memory_order_acquire) &&
	       enable_mock_after_initialized.load(std::memory_order_relaxed);
}

syscall_context::syscall_context()
{
	original_functions_resolved_ = init_original_functions();
	if (!original_functions_resolved_)
		return;
	enable_mock.store(false, std::memory_order_relaxed);
	const char *logger_target = getenv("BPFTIME_LOG_OUTPUT");
	bpftime_set_logger(logger_target == nullptr ? DEFAULT_LOGGER_OUTPUT_PATH :
						     logger_target);
	SPDLOG_DEBUG("Resolved original libc function pointers");
	// FIXME: merge this into the runtime config
	load_config_from_env();
	auto runtime_config = bpftime::construct_runtime_config_from_env();
	SPDLOG_INFO("Init bpftime syscall mocking..");
	SPDLOG_INFO("The log will be written to: {}",
		    runtime_config.get_logger_output_path());
	enable_mock.store(true, std::memory_order_relaxed);
}

syscall_context::~syscall_context() = default;

void syscall_context::release_owned_map_fd(int fd)
{
	bpftime_local_epoll_on_fd_close(fd);
	bpftime_close(fd);
	(void)orig_close_fn(fd);
}

static bool is_map_in_map_type(bpftime::bpf_map_type type)
{
	return type == bpftime::bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS ||
	       type == bpftime::bpf_map_type::BPF_MAP_TYPE_HASH_OF_MAPS;
}

// On the last outer fd close, walk the outer map's entries and release each
// owned inner fd outside map_in_map_mutex so seccomp close cannot deadlock.
void syscall_context::release_map_in_map_refs(int outer_fd)
{
	const auto *mgr = bpftime::shm_holder.global_shared_memory.get_manager();
	if (!mgr || !mgr->is_allocated(outer_fd))
		return;
	const auto *h = std::get_if<bpftime::bpf_map_handler>(
		&mgr->get_handler(outer_fd));
	if (!h || !is_map_in_map_type(h->type) ||
	    h->shared_map_refcount() != 1 || h->get_key_size() > 256)
		return;
	uint8_t cur[256], next[256];
	const void *prev = nullptr;
	for (;;) {
		int owned_fd = -1;
		{
			std::lock_guard lock(map_in_map_mutex);
			if (bpftime_map_get_next_key(outer_fd, prev, next) != 0)
				break;
			if (const auto *slot = static_cast<const int *>(
				    bpftime_map_lookup_elem(outer_fd, next)))
				owned_fd = *slot;
			std::memcpy(cur, next, h->get_key_size());
			prev = cur;
		}
		if (owned_fd > 0)
			release_owned_map_fd(owned_fd);
	}
}

// Callers must zero errno beforehand so legacy -1 + errno backends remain
// distinguishable from converted backends returning -EPERM (-1).
static inline long finish_map_syscall(long rc) noexcept
{
	if (rc >= 0)
		return rc;
	if (rc < -1)
		errno = static_cast<int>(-rc);
	else if (errno == 0)
		errno = EPERM;
	return -1;
}

static inline const void *lookup_map_for_syscall(int fd,
						 const void *key) noexcept
{
	errno = 0;
	auto &shm = bpftime::shm_holder.global_shared_memory;
	if (!shm.is_map_fd(fd)) {
		errno = ENOENT;
		return nullptr;
	}
	auto *handler =
		std::get_if<bpftime::bpf_map_handler>(&shm.get_handler(fd));
	if (!handler) {
		errno = ENOENT;
		return nullptr;
	}
	int err = 0;
	const void *value_ptr = handler->map_lookup_elem(key, true, &err);
	if (value_ptr == nullptr) {
		if (err < 0)
			errno = -err;
		else if (errno == 0)
			errno = ENOENT;
	}
	return value_ptr;
}

long syscall_context::handle_map_update(int fd, const void *key,
					const void *value, uint64_t flags)
{
	bpftime::bpf_map_attr attr;
	bpftime::bpf_map_type type;
	if (bpftime_map_get_info(fd, &attr, nullptr, &type) < 0 ||
	    !is_map_in_map_type(type)) {
		errno = 0;
		return finish_map_syscall(
			bpftime_map_update_elem(fd, key, value, flags));
	}
	if (attr.flags & BPF_F_RDONLY) {
		errno = EPERM;
		return -1;
	}
	// The kernel checks fd-array flags before resolving the inner map fd.
	if (type == bpftime::bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS &&
	    flags) {
		errno = EINVAL;
		return -1;
	}

	const int inner_fd = *static_cast<const int *>(value);
	if (!bpftime_is_map_fd(inner_fd)) {
		errno = EBADF;
		return -1;
	}
	const int owned_fd = bpftime_maps_dup(inner_fd, -1);
	if (owned_fd < 0)
		return -1;
	int replaced_fd = -1;
	long result;
	{
		std::lock_guard lock(map_in_map_mutex);
		if (const auto *slot = static_cast<const int *>(
			    bpftime_map_lookup_elem(fd, key)))
			replaced_fd = *slot;
		errno = 0;
		result = bpftime_map_update_elem(fd, key, &owned_fd, flags);
	}
	if (result < 0) {
		release_owned_map_fd(owned_fd);
		return finish_map_syscall(result);
	}
	if (replaced_fd > 0)
		release_owned_map_fd(replaced_fd);
	return 0;
}

long syscall_context::handle_map_delete(int fd, const void *key)
{
	bpftime::bpf_map_attr attr;
	bpftime::bpf_map_type type;
	if (bpftime_map_get_info(fd, &attr, nullptr, &type) < 0 ||
	    !is_map_in_map_type(type)) {
		errno = 0;
		return finish_map_syscall(bpftime_map_delete_elem(fd, key));
	}

	int removed_fd = -1;
	long result;
	{
		std::lock_guard lock(map_in_map_mutex);
		if (const auto *slot = static_cast<const int *>(
			    bpftime_map_lookup_elem(fd, key)))
			removed_fd = *slot;
		errno = 0;
		result = bpftime_map_delete_elem(fd, key);
	}
	if (result < 0)
		return finish_map_syscall(result);
	if (removed_fd > 0)
		release_owned_map_fd(removed_fd);
	return 0;
}

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
bool syscall_context::initialize_cuda()
{
	SPDLOG_INFO("Initializing CUDA at syscall-server side");
	initializing_cuda.store(true, std::memory_order_release);
	struct cuda_init_guard {
		std::atomic<bool> &flag;
		~cuda_init_guard()
		{
			flag.store(false, std::memory_order_release);
		}
	} guard{ initializing_cuda };
	if (auto err = cuInit(0); err != CUDA_SUCCESS) {
		SPDLOG_ERROR(
			"Unable to initialize CUDA from syscall server side: {}",
			(int)err);
		return false;
	}
	SPDLOG_INFO("CUDA initialized at syscall-server side");
	return true;
}
#endif

bool syscall_context::try_startup()
{
	++mock_disable_depth;
	struct mock_disable_guard {
		~mock_disable_guard()
		{
			--mock_disable_depth;
		}
	} guard;
	if (start_up(*this) != 0) {
		enable_mock_after_initialized.store(false,
						    std::memory_order_relaxed);
		return false;
	}
	return true;
}

int syscall_context::handle_close(int fd)
{
	forget_analysis_attach(fd);
	if (!mock_active_for_current_thread())
		return orig_close_fn(fd);
	if (!try_startup())
		return orig_close_fn(fd);
	if (fd >= 0 && static_cast<size_t>(fd) < MAX_MAX_FD_COUNT) {
		auto &w = deferred_map_closes[static_cast<size_t>(fd) >> 6];
		const uint64_t bit = uint64_t{ 1 } << (fd & 63);
		if (w.load(std::memory_order_acquire) & bit)
			return errno = EBADF, -1;
		if (bpftime_is_map_referenced_by_prog(fd)) {
			bpftime_local_epoll_on_fd_close(fd);
			if (w.fetch_or(bit) & bit)
				return errno = EBADF, -1;
			std::atomic_thread_fence(std::memory_order_seq_cst);
			if (bpftime_is_map_referenced_by_prog(fd) ||
			    !(w.fetch_and(~bit) & bit))
				return 0;
		}
	}
	const bool closing_prog = bpftime_is_prog_fd(fd);
	release_map_in_map_refs(fd);
	bpftime_local_epoll_on_fd_close(fd);
	bpftime_close(fd);
	int result = orig_close_fn(fd);
	if (!closing_prog)
		return result;
	std::atomic_thread_fence(std::memory_order_seq_cst);
	for (size_t i = 0; i < deferred_map_closes.size(); ++i)
		for (uint64_t b = deferred_map_closes[i].load(
			     std::memory_order_relaxed);
		     b; b &= b - 1) {
			const int m = int((i << 6) | std::countr_zero(b));
			const uint64_t bit = uint64_t{ 1 } << (m & 63);
			if (!bpftime_is_map_referenced_by_prog(m) &&
			    (deferred_map_closes[i].fetch_and(~bit) & bit)) {
				release_map_in_map_refs(m);
				release_owned_map_fd(m);
			}
		}
	return result;
}

int syscall_context::openat_with_map_files_fallback(
	int fd, const char *file, int oflag, unsigned short mode)
{
	int ret = orig_openat_fn(fd, file, oflag, mode);
	if (ret < 0 && (errno == EPERM || errno == EACCES) &&
	    rootless::is_map_files_path(file))
		return rootless::open_map_files(file, oflag, (mode_t)mode);
	return ret;
}

int syscall_context::open_with_map_files_fallback(
	const char *file, int oflag, unsigned short mode)
{
	int ret = orig_open_fn(file, oflag, mode);
	if (ret < 0 && (errno == EPERM || errno == EACCES) &&
	    rootless::is_map_files_path(file))
		return rootless::open_map_files(file, oflag, (mode_t)mode);
	return ret;
}

FILE *syscall_context::fopen_with_map_files_fallback(const char *pathname,
						      const char *flags)
{
	FILE *ret = orig_fopen_fn(pathname, flags);
	if (ret == nullptr && (errno == EPERM || errno == EACCES) &&
	    rootless::is_map_files_path(pathname))
		return rootless::fopen_map_files(pathname, flags);
	return ret;
}

int syscall_context::handle_openat(int fd, const char *file, int oflag,
				   unsigned short mode)
{
	if (!mock_active_for_current_thread())
		return openat_with_map_files_fallback(fd, file, oflag, mode);
	if (!try_startup())
		return openat_with_map_files_fallback(fd, file, oflag, mode);
	auto path = resolve_filename_and_fd_to_full_path(fd, file);
	if (!path) {
		SPDLOG_WARN("Failed to resolve fd={}/file=`{}`", fd, file);
		return openat_with_map_files_fallback(fd, file, oflag, mode);
	}
	// Synthetic files are cached real files on disk: open the materialized
	// host path directly, so every later read/pread/mmap/stat uses the
	// ordinary kernel file path with no per-open temp fd allocation.
	if (auto real_path = resolve_redirected_path(
		    *path, (oflag & (O_ACCMODE | O_TRUNC | O_CREAT)) != 0); real_path) {
		SPDLOG_DEBUG("Redirecting openat {} -> {}", file,
			     *real_path);
		return orig_openat_fn(AT_FDCWD, real_path->c_str(), oflag,
				      mode);
	}
	return openat_with_map_files_fallback(fd, file, oflag, mode);
}

int syscall_context::handle_open(const char *file, int oflag,
				 unsigned short mode)
{
	if (!mock_active_for_current_thread())
		return open_with_map_files_fallback(file, oflag, mode);
	SPDLOG_DEBUG("Calling mocked open");
	if (!try_startup())
		return open_with_map_files_fallback(file, oflag, mode);
	if (auto real_path = resolve_redirected_path(
		    std::filesystem::path(file),
		    (oflag & (O_ACCMODE | O_TRUNC | O_CREAT)) != 0);
	    real_path) {
		SPDLOG_DEBUG("Redirecting open {} -> {}", file, *real_path);
		return orig_open_fn(real_path->c_str(), oflag, mode);
	}
	return open_with_map_files_fallback(file, oflag, mode);
}
int syscall_context::create_kernel_bpf_map(int map_fd, int bpftime_map_type)
{
	bpf_map_info info = {};
	uint32_t info_len = sizeof(info);
	int res = get_bpf_obj_info_by_fd(map_fd, &info, &info_len,
					 orig_syscall_fn);
	if (res < 0) {
		SPDLOG_ERROR("Failed to get map info for fd {}", map_fd);
		return -1;
	}
	bpftime::bpf_map_attr attr;
	attr.type = bpftime_map_type;

	attr.key_size = info.key_size;
	attr.value_size = info.value_size;
	attr.max_ents = info.max_entries;
	attr.flags = info.map_flags;
	attr.kernel_bpf_map_id = info.id;
	attr.btf_id = info.btf_id;
	attr.btf_key_type_id = info.btf_key_type_id;
	attr.btf_value_type_id = info.btf_value_type_id;
	attr.btf_vmlinux_value_type_id = info.btf_vmlinux_value_type_id;
	attr.ifindex = info.ifindex;

	if (bpftime_is_map_fd(info.id)) {
		// check whether the map is exist
		SPDLOG_INFO("map {} already exists", info.id);
		return 0;
	}

	res = bpftime_maps_create(info.id, info.name, attr);
	if (res < 0) {
		SPDLOG_ERROR("Failed to create map for id {}", info.id);
		return -1;
	}
	SPDLOG_INFO("create map in kernel id {}", info.id);
	return map_fd;
}

int syscall_context::create_kernel_bpf_prog_in_userspace(int cmd,
							 union bpf_attr *attr,
							 size_t size)
{
	std::regex pattern(by_pass_kernel_verifier_pattern);
	int res = 0;
	if (!by_pass_kernel_verifier_pattern.empty() &&
	    std::regex_match(attr->prog_name, pattern)) {
		SPDLOG_INFO("By pass kernel verifier for program {}",
			    attr->prog_name);
		struct bpf_insn trival_prog_insns[] = {
			BPF_MOV64_IMM(BPF_REG_0, 0),
			BPF_EXIT_INSN(),
		};
		union bpf_attr new_attr = *attr;
		new_attr.insns = (uint64_t)(uintptr_t)trival_prog_insns;
		new_attr.insn_cnt = 2;
		new_attr.func_info_rec_size = 0;
		new_attr.func_info_cnt = 0;
		new_attr.func_info = 0;
		new_attr.line_info_rec_size = 0;
		new_attr.line_info_cnt = 0;
		new_attr.line_info = 0;
		res = orig_syscall_fn(__NR_bpf, (long)cmd,
				      (long)(uintptr_t)&new_attr, (long)size);
	} else {
		res = orig_syscall_fn(__NR_bpf, (long)cmd,
				      (long)(uintptr_t)attr, (long)size);
	}
	if (res < 0) {
		SPDLOG_ERROR("Failed to load program `{}`", attr->prog_name);
		return res;
	}
	int id = res;
	std::vector<ebpf_inst> insns;
	insns.resize(attr->insn_cnt);
	insns.assign((ebpf_inst *)(uintptr_t)attr->insns,
		     (ebpf_inst *)(uintptr_t)attr->insns + attr->insn_cnt);
	for (size_t i = 0; i < attr->insn_cnt; i++) {
		const struct ebpf_inst inst = insns[i];
		bool store = false;

		switch (inst.code) {
		case EBPF_OP_LDDW:
			if (inst.src_reg == 1 || inst.src_reg == 2) {
				bpf_map_info info = {};
				uint32_t info_len = sizeof(info);
				int res =
					get_bpf_obj_info_by_fd(inst.imm, &info,
							       &info_len,
							       orig_syscall_fn);
				if (res < 0) {
					SPDLOG_ERROR(
						"Failed to get map info for id {}",
						info.id);
					return -1;
				}
				SPDLOG_DEBUG(
					"relocate bpf prog insns for id {} in {}, "
					"lddw imm {} to map id {}",
					id, i, inst.imm, info.id);
				insns[i].imm = info.id;
			}
			break;
		case EBPF_OP_CALL:
			SPDLOG_DEBUG(
				"relocate bpf prog insns for id {} in {}, call imm {}",
				id, i, inst.imm);
			break;
		default:
			break;
		}
	}
	id = bpftime_progs_create(id /* let the shm alloc fd for us */,
				  insns.data(), (size_t)attr->insn_cnt,
				  attr->prog_name, attr->prog_type);
	SPDLOG_DEBUG("Loaded program `{}` id={}", attr->prog_name, id);
	return id;
}

#if __linux__
long syscall_context::handle_prlimit64(pid_t pid, unsigned int resource,
				     const void *new_limit,
				     void *old_limit) noexcept
{
	long result = orig_syscall_fn(__NR_prlimit64, (long)pid, (long)resource,
				     (long)new_limit, (long)old_limit, 0L, 0L);
	if (result != -1 || errno != EPERM || resource != RLIMIT_MEMLOCK ||
	    new_limit == nullptr || !mock_active_for_current_thread() ||
	    run_with_kernel || (pid != 0 && pid != getpid()))
		return result;

	// Userspace BPF maps consume SHM, not kernel locked memory. A denied
	// setup raise can succeed logically without changing the host limit.
	// Let the kernel validate/copy old_limit, including EFAULT and aliasing.
	return orig_syscall_fn(__NR_prlimit64, (long)pid, (long)resource,
			       0L, (long)old_limit, 0L, 0L);
}
#endif

long syscall_context::handle_sysbpf(int cmd, union bpf_attr *attr, size_t size)
{
	if (!mock_active_for_current_thread()) {
		return orig_syscall_fn(__NR_bpf, (long)cmd,
				       (long)(uintptr_t)attr, (long)size);
	}
	if (!try_startup())
		return orig_syscall_fn(__NR_bpf, (long)cmd,
				       (long)(uintptr_t)attr, (long)size);
	errno = 0;
	// The kernel copies min(size, sizeof(*attr)) bytes of the user pointer
	// into a zeroed bpf_attr, so a NULL pointer faults only for a non-zero
	// size and is otherwise the all-zero request. cilium/ebpf's
	// ProbeBPFSyscall() issues bpf(0, NULL, 0) at startup.
	union bpf_attr zero_attr;
	if (attr == nullptr) {
		if (size != 0) {
			errno = EFAULT;
			return -1;
		}
		memset(&zero_attr, 0, sizeof(zero_attr));
		attr = &zero_attr;
	}
	char *errmsg;
	switch (cmd) {
	case 36: // BPF_TOKEN_CREATE, absent from the bundled Linux UAPI headers.
		SPDLOG_DEBUG("Rejecting unsupported BPF_TOKEN_CREATE");
		errno = EINVAL;
		return -1;
	case BPF_BTF_LOAD: {
		int fd = reserve_handle_fd(true);
		SPDLOG_DEBUG("Created BTF handle {}", fd);
		return fd;
	}
	case BPF_MAP_CREATE: {
		if (run_with_kernel) {
			uint32_t translated_map_type =
				bpftime_translate_shared_map_type_to_kernel_map_type(
					attr->map_type);
			SPDLOG_INFO(
				"Creating kernel map type={}, name={}, key_size={}, value_size={}, translated_map_type={}",
				attr->map_type, attr->map_name, attr->key_size,
				attr->value_size, translated_map_type);
			auto new_attr = *attr;
			new_attr.map_type = translated_map_type;
			int fd = orig_syscall_fn(__NR_bpf, (long)cmd,
						 (long)(uintptr_t)&new_attr,
						 (long)size);
			if (fd < 0) {
				SPDLOG_ERROR(
					"Unable to create kernel eBPF map: {}",
					errno);
			}
			SPDLOG_INFO("Created kernel map finished, fd={}", fd);
			uint32_t bpftime_map_type;
			if (translated_map_type == attr->map_type) {
				// Marks a kernel-user shared map, the
				// corresponding bpftime map type should be
				// added by KERNEL_USER_MAP_OFFSET
				bpftime_map_type =
					attr->map_type + KERNEL_USER_MAP_OFFSET;

			} else {
				// Marks a kernel-gpu shared map, the
				// corresponding bpftime map type should be the
				// map type before translating
				bpftime_map_type = attr->map_type;
			}
			return create_kernel_bpf_map(fd, bpftime_map_type);
		}
		if (attr->map_type == BPF_MAP_TYPE_UNSPEC) {
			errno = EINVAL;
			return -1;
		}
		SPDLOG_DEBUG(
			"Creating map type={}, name={}, key_size={}, value_size={}",
			attr->map_type, attr->map_name, attr->key_size,
			attr->value_size);
		std::vector<int> occupied_fds;
		auto close_occupied_fds = [&]() {
			for (int fd : occupied_fds)
				orig_close_fn(fd);
		};
		for (;;) {
			int reserved_fd = reserve_handle_fd(true);
			if (reserved_fd < 0) {
				close_occupied_fds();
				return -1;
			}
			int id = bpftime_maps_create(
				reserved_fd, attr->map_name,
				bpftime::bpf_map_attr{
					(int)attr->map_type,
					attr->key_size,
					attr->value_size,
					attr->max_entries,
					attr->map_flags,
					attr->map_ifindex,
					attr->btf_vmlinux_value_type_id,
					attr->btf_fd,
					attr->btf_key_type_id,
					attr->btf_value_type_id,
					attr->map_extra,
				});
			SPDLOG_DEBUG(
				"Created map {}, type={}, name={}, key_size={}, value_size={}",
				id, attr->map_type, attr->map_name,
				attr->key_size, attr->value_size);
			if (id >= 0) {
				// The map keeps the reserved real fd, so the
				// program sees a kernel fd number.
				close_occupied_fds();
				return id;
			}
			// Internal failures return a negative errno as the
			// value, not through errno (e.g. -EEXIST when the shm
			// slot is still occupied, -ENOSPC when the fd is out
			// of the shared table's range). Only -EEXIST is worth
			// another reservation; everything else goes back to
			// the caller as the syscall ABI convention.
			if (id == -EEXIST) {
				occupied_fds.push_back(reserved_fd);
				continue;
			}
			orig_close_fn(reserved_fd);
			close_occupied_fds();
			errno = -id;
			return -1;
		}
	}
	case BPF_MAP_LOOKUP_ELEM: {
		SPDLOG_DEBUG("Looking up map {}, key={:x}", attr->map_fd,
			     (uintptr_t)attr->key);
		if (run_with_kernel) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}

		// Note that bpftime_map_lookup_elem is adapted as a bpf helper,
		// meaning that it will *return* the address of the matched
		// value. But here the syscall has a different interface. Here
		// we should write the bytes of the matched value to the pointer
		// that user gave us. So here needs a memcpy to achive such
		// thing.
		// The backend sets a specific errno (ENOENT for an absent key,
		// EPERM for a write-only map's fd read, EINVAL for a null key).
		// Only default to ENOENT when it left errno untouched, which the
		// handle_sysbpf prologue's `errno = 0` exposes.
		if (bpftime::shm_holder.global_shared_memory
			    .has_async_tail_call_ring()) {
			bpftime::get_software_perf_sampler()
				.drain_async_tail_calls();
		}
		auto value_ptr = lookup_map_for_syscall(
			attr->map_fd, (const void *)(uintptr_t)attr->key);
		if (value_ptr == nullptr)
			return -1;
		// Fire attached sys_enter analysis bytecode before copying the
		// value out. Only lookups fire, as the replaced map completion
		// did: the analysis request/response round trip needs no other
		// command, and firing on every bpf() would re-run it needlessly.
		fire_analysis_tracepoints(cmd, attr, size);
		memcpy((void *)(uintptr_t)attr->value, value_ptr,
		       bpftime_map_value_size_from_syscall(attr->map_fd));
		return 0;
	}
	case BPF_MAP_UPDATE_ELEM: {
		SPDLOG_DEBUG("Updating map {}, key={:x}, value={:x}, flags={}",
			     attr->map_fd, (uintptr_t)attr->key,
			     (uintptr_t)attr->value, attr->flags);
		if (run_with_kernel) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}
		return handle_map_update(attr->map_fd,
					 (const void *)(uintptr_t)attr->key,
					 (const void *)(uintptr_t)attr->value,
					 (uint64_t)attr->flags);
	}
	case BPF_MAP_DELETE_ELEM: {
		SPDLOG_DEBUG("Deleting map {}, key={:x}", attr->map_fd,
			     (uintptr_t)attr->key);
		if (run_with_kernel) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}
		return handle_map_delete(
			attr->map_fd, (const void *)(uintptr_t)attr->key);
	}
	case BPF_MAP_LOOKUP_AND_DELETE_ELEM: {
		SPDLOG_DEBUG("Lookup and delete map {}, key={:x}, value={:x}",
			     attr->map_fd, (uintptr_t)attr->key,
			     (uintptr_t)attr->value);
		if (run_with_kernel) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}
		if (bpftime::shm_holder.global_shared_memory
			    .has_async_tail_call_ring()) {
			bpftime::get_software_perf_sampler()
				.drain_async_tail_calls();
		}
		// Keyed for the hash map types (the kernel reads attr->key for
		// those), keyless for queue/stack where it is a pop.
		errno = 0;
		return finish_map_syscall(bpftime_map_lookup_and_delete_elem(
			attr->map_fd, (const void *)(uintptr_t)attr->key,
			(void *)(uintptr_t)attr->value));
	}
	case BPF_MAP_LOOKUP_BATCH:
	case BPF_MAP_UPDATE_BATCH:
	case BPF_MAP_DELETE_BATCH:
	case BPF_MAP_LOOKUP_AND_DELETE_BATCH: {
		if (run_with_kernel) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}
		// The kernel's contract: batch.count reports how many elements
		// were processed, update/delete batch stops at the first
		// failing element, and a drain that runs out of elements before
		// count fails with ENOENT. A drain starts from the first key
		// still present, since every key it took is deleted: the
		// position lives in the map itself and in_batch/out_batch stay
		// unused.
		auto &batch = attr->batch;
		bpftime::bpf_map_attr map_attr{};
		if (bpftime_map_get_info(batch.map_fd, &map_attr, nullptr,
					 nullptr) < 0)
			return -1;
		const size_t key_size = map_attr.key_size;
		const size_t value_size =
			bpftime_map_value_size_from_syscall(batch.map_fd);
		auto *keys = (char *)(uintptr_t)batch.keys;
		auto *values = (char *)(uintptr_t)batch.values;
		const uint32_t want = batch.count;
		const bool needs_values = cmd != BPF_MAP_DELETE_BATCH;
		if (want > 0 && (!keys || (needs_values && !values))) {
			errno = EFAULT;
			return -1;
		}
		if (cmd == BPF_MAP_LOOKUP_BATCH) {
			// generic_map_lookup_batch() accepts only BPF_F_LOCK in
			// elem_flags; bpftime has no spin-lock maps, so any
			// nonzero value is invalid.
			if (batch.elem_flags != 0) {
				errno = EINVAL;
				return -1;
			}
			if (want == 0)
				return 0;
			// A NULL in_batch starts at the first key. The last key
			// served goes back through out_batch so the next call
			// resumes at the following key; reaching the end still
			// returns the partial batch in count plus ENOENT. As in
			// the kernel, an element deleted between get_next_key and
			// its lookup is retried from the same key up to three
			// times (MAP_LOOKUP_RETRIES) before failing with EINTR,
			// any other lookup error leaves count at 0, and a NULL
			// out_batch fails with EFAULT.
			const char *in = batch.in_batch
				? (const char *)(uintptr_t)batch.in_batch :
					 nullptr;
			batch.count = 0;
			uint32_t got = 0;
			int retry = 3, end_errno = 0;
			while (got < want) {
				const char *prev =
					got ? keys + (got - 1) * key_size : in;
				char *key = keys + got * key_size;
				errno = 0;
				int next_rc = bpftime_map_get_next_key(
					batch.map_fd, prev, key);
				if (next_rc != 0) {
					(void)finish_map_syscall(next_rc);
					end_errno = errno ? errno : ENOENT;
					break;
				}
				const void *value =
					lookup_map_for_syscall(batch.map_fd,
							       key);
				if (value == nullptr) {
					if (errno != 0 && errno != ENOENT)
						return -1;
					if (retry-- > 0)
						continue;
					end_errno = EINTR;
					break;
				}
				memcpy(values + got * value_size, value,
				       value_size);
				got++;
				retry = 3;
			}
			batch.count = got;
			if (got) {
				if (!batch.out_batch) {
					errno = EFAULT;
					return -1;
				}
				memcpy((void *)(uintptr_t)batch.out_batch,
				       keys + (got - 1) * key_size, key_size);
			}
			if (end_errno) {
				errno = end_errno;
				return -1;
			}
			return 0;
		}
		uint32_t done = 0;
		if (cmd == BPF_MAP_UPDATE_BATCH) {
			for (; done < want; done++) {
				if (handle_map_update(batch.map_fd,
						      keys + done * key_size,
						      values + done * value_size,
						      batch.elem_flags) < 0)
					break;
			}
			batch.count = done;
			return done == want ? 0 : -1;
		}
		if (cmd == BPF_MAP_DELETE_BATCH) {
			// Like the update batch, the kernel's generic delete
			// batch checks only elem_flags.
			if (batch.elem_flags != 0) {
				errno = EINVAL;
				return -1;
			}
			for (; done < want; done++) {
				if (handle_map_delete(batch.map_fd,
						      keys + done * key_size) <
				    0)
					break;
			}
			batch.count = done;
			return done == want ? 0 : -1;
		}
		// The kernel's hash drain rejects batch.flags; its generic
		// update batch above leaves it unchecked.
		if (batch.flags != 0) {
			errno = EINVAL;
			return -1;
		}
		// Walk up to count keys into the caller's buffer, then take
		// each value out; a key removed in between is skipped.
		uint32_t walked = 0;
		const char *prev = nullptr;
		for (; walked < want; walked++) {
			char *key = keys + walked * key_size;
			if (bpftime_map_get_next_key(batch.map_fd, prev, key) != 0)
				break;
			prev = key;
		}
		for (uint32_t i = 0; i < walked; i++) {
			char *key = keys + i * key_size;
			errno = 0;
			long lad_rc = bpftime_map_lookup_and_delete_elem(
				batch.map_fd, key, values + done * value_size);
			if (lad_rc != 0) {
				(void)finish_map_syscall(lad_rc);
				// The kernel's syscall drain stops at the
				// first element the map cannot serve (for
				// example ENOTSUP on ARRAY) and reports it;
				// only ENOENT, an element removed in between,
				// is skipped.
				if (errno != ENOENT) {
					batch.count = 0;
					return -1;
				}
				continue;
			}
			if (i != done)
				memcpy(keys + done * key_size, key, key_size);
			done++;
		}
		batch.count = done;
		if (walked < want) {
			errno = ENOENT;
			return -1;
		}
		return 0;
	}
	case BPF_MAP_GET_NEXT_KEY: {
		SPDLOG_DEBUG("Getting next key for map {}, key={:x}",
			     attr->map_fd, (uintptr_t)attr->key);
		if (run_with_kernel) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}
		if (bpftime::shm_holder.global_shared_memory
			    .has_async_tail_call_ring()) {
			bpftime::get_software_perf_sampler()
				.drain_async_tail_calls();
		}
		errno = 0;
		return finish_map_syscall(bpftime_map_get_next_key(
			attr->map_fd, (const void *)(uintptr_t)attr->key,
			(void *)(uintptr_t)attr->next_key));
	}
	case BPF_PROG_LOAD:
		// Load a program?
		{
			SPDLOG_DEBUG(
				"Loading program `{}` license `{}` prog_type `{}` attach_type {} map_type {}",
				attr->prog_name,
				(const char *)(uintptr_t)attr->license,
				attr->prog_type, attr->attach_type,
				attr->map_type);
			if (run_with_kernel) {
				return create_kernel_bpf_prog_in_userspace(
					cmd, attr, size);
			}
			if (reject_unsupported_program_helpers(attr))
				return -1;
			// tracepoint -> BPF_PROG_TYPE_TRACEPOINT
			// libbpf kprobe/uprobe/uretprobe/usdt (and GPU
			// probes) -> BPF_PROG_TYPE_KPROBE, pt_regs context
			// older uprobe loaders -> BPF_PROG_TYPE_SOCKET_FILTER
			std::optional<std::string> simple_section_name;
			if (attr->prog_type == BPF_PROG_TYPE_TRACEPOINT) {
				simple_section_name = "tracepoint";
			} else if (attr->prog_type == BPF_PROG_TYPE_KPROBE) {
				simple_section_name = "kprobe/";
			} else if (attr->prog_type ==
				   BPF_PROG_TYPE_SOCKET_FILTER) {
				simple_section_name = "uprobe";
			}
#ifdef ENABLE_BPFTIME_VERIFIER
			auto verifier_mode =
				bpftime_get_runtime_config().verifier_mode;
			// Only do verification for tracepoint/kprobe/uprobe
			if (simple_section_name.has_value() &&
			    verifier_mode != BPFTIME_NO_VERIFY) {
				SPDLOG_DEBUG("Verifying program {}",
					     attr->prog_name);
				auto result = verifier::verify_ebpf_program(
					(uint64_t *)(uintptr_t)attr->insns,
					(size_t)attr->insn_cnt,
					*simple_section_name);
				if (result.has_value()) {
					auto message = fmt_lib::format(
						"{}{}",
						*result,
						format_verifier_program_dump(
							(uint64_t *)(uintptr_t)
								attr->insns,
							(size_t)attr->insn_cnt));
					if (verifier_mode ==
					    BPFTIME_VERIFIER_STRICT) {
						SPDLOG_ERROR(
							"Failed to verify program `{}`: {}\n"
							"Hint: Set BPFTIME_VERIFIER_LEVEL=WARNING to treat verification failures as warnings, "
							"or BPFTIME_VERIFIER_LEVEL=NO_VERIFY to disable verification. "
							"Alternatively, set BPFTIME_RUN_WITH_KERNEL=1 to use the kernel verifier.",
							attr->prog_name,
							message);
						errno = EINVAL;
						return -1;
					} else {
						// WARNING mode: log warning but continue
						SPDLOG_WARN(
							"Userspace verifier warning for program `{}`: {}\n"
							"The program will still be loaded. "
							"Set BPFTIME_VERIFIER_LEVEL=STRICT to treat this as an error, "
							"or BPFTIME_VERIFIER_LEVEL=NO_VERIFY to disable verification. "
							"Alternatively, set BPFTIME_RUN_WITH_KERNEL=1 to use the kernel verifier.",
							attr->prog_name,
							message);
					}
				}
			}
#endif
			int reserved_fd = reserve_handle_fd(true);
			if (reserved_fd < 0)
				return -1;
			int id = bpftime_progs_create(
				reserved_fd,
				(ebpf_inst *)(uintptr_t)attr->insns,
				(size_t)attr->insn_cnt, attr->prog_name,
				attr->prog_type);
			SPDLOG_DEBUG("Loaded program `{}` id={}",
				     attr->prog_name, id);
			if (id < 0)
				orig_close_fn(reserved_fd);
			return id;
		}
	case BPF_LINK_CREATE: {
		auto prog_fd = attr->link_create.prog_fd;
		auto target_fd = attr->link_create.target_fd;
		auto attach_type = attr->link_create.attach_type;
		int target_fd_for_log = target_fd == static_cast<uint32_t>(-1) ?
						-1 :
						static_cast<int>(target_fd);
		SPDLOG_DEBUG("Creating link {} -> {}, attach type {}", prog_fd,
			     target_fd_for_log, attach_type);
		if (run_with_kernel && !bpftime_is_perf_event_fd(target_fd)) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}
		int reserved_fd = reserve_handle_fd(true);
		if (reserved_fd < 0)
			return -1;
		int id = bpftime_link_create(
			reserved_fd,
			(bpf_link_create_args *)&attr->link_create);
		SPDLOG_DEBUG("Created link {}", id);
		if (id < 0 && bpftime_is_prog_fd(prog_fd) &&
		    bpftime_is_perf_event_fd(target_fd) &&
		    attach_type == BPF_PERF_EVENT) {
			orig_close_fn(reserved_fd);
			auto cookie = attr->link_create.perf_event.bpf_cookie;
			SPDLOG_DEBUG(
				"Attaching perf event {} to prog {}, with bpf cookie {:x}",
				target_fd, prog_fd, cookie);
				id = bpftime_attach_perf_to_bpf_with_cookie(target_fd, prog_fd, cookie);
		} else if (id < 0) {
			orig_close_fn(reserved_fd);
		}
		// Register under the fd returned to the caller: the fallback
		// path closed reserved_fd and created the link under a new id.
		if (id >= 0 && is_sys_enter_bpf_perf_event(target_fd)) {
			int err = register_analysis_attach(
				id, prog_fd,
				attr->link_create.perf_event.bpf_cookie,
				analysis_event_kind::sys_enter_bpf_tracepoint);
			if (err < 0) {
				handle_close(id); errno = -err; return -1;
			}
		}
		return id;
	}
	case BPF_RAW_TRACEPOINT_OPEN: {
		// Kernel mode keeps using the kernel's raw tracepoint
		// implementation; the emulation only serves userspace mode.
		if (run_with_kernel)
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		const int prog_fd = static_cast<int>(attr->raw_tracepoint.prog_fd);
		if (!bpftime_is_prog_fd(prog_fd)) { errno = EBADF; return -1; }
		const char *name = reinterpret_cast<const char *>(attr->raw_tracepoint.name);
		if (attr->raw_tracepoint.name < 4096) { errno = EFAULT; return -1; }
		if (strcmp(name, "sys_enter") != 0)
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		// Regular-file backing: fstat() reports S_ISREG, unlike a kernel bpf fd.
		int fd = create_unlinked_mock_fd(true);
		if (fd < 0)
			return -1;
		if (int err = register_analysis_attach(
			    fd, prog_fd, attr->raw_tracepoint.cookie,
			    analysis_event_kind::sys_enter_raw_tracepoint);
		    err < 0) {
			orig_close_fn(fd); errno = -err; return -1;
		}
		return fd;
	}
	case BPF_MAP_FREEZE: {
		if (run_with_kernel) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}
		SPDLOG_DEBUG(
			"Calling bpf map freeze, but we didn't implement this");
		return 0;
	}
	case BPF_OBJ_GET_INFO_BY_FD: {
		if (run_with_kernel) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}
		SPDLOG_DEBUG("Getting info by fd");
		if (bpftime_is_map_fd(attr->info.bpf_fd)) {
			bpftime::bpf_map_attr map_attr;
			const char *map_name;
			bpftime::bpf_map_type map_type;
			int res = bpftime_map_get_info(attr->info.bpf_fd,
						       &map_attr, &map_name,
						       &map_type);
			if (res < 0) {
				// bpftime_map_get_info already set errno (ENOENT);
				// don't overwrite it with the -1 return value.
				return -1;
			}
			auto ptr = (bpf_map_info *)((uintptr_t)attr->info.info);
			ptr->btf_id = map_attr.btf_id;
			ptr->btf_key_type_id = map_attr.btf_key_type_id;
			ptr->btf_value_type_id = map_attr.btf_value_type_id;
			ptr->type = (int)map_type;
			ptr->value_size = map_attr.value_size;
			ptr->btf_vmlinux_value_type_id =
				map_attr.btf_vmlinux_value_type_id;
			ptr->key_size = map_attr.key_size;
			ptr->id = attr->info.bpf_fd;
			ptr->ifindex = map_attr.ifindex;
			ptr->map_extra = map_attr.map_extra;
			// TODO: handle the rest info
			ptr->max_entries = map_attr.max_ents;
			ptr->map_flags = map_attr.flags;
			strncpy(ptr->name, map_name, sizeof(ptr->name) - 1);
		} else if (bpftime_is_prog_fd(attr->info.bpf_fd)) {
			auto ptr =
				(bpf_prog_info *)((uintptr_t)attr->info.info);
			ptr->id = attr->info.bpf_fd;
			// TODO: handle the rest info
			return 0;
		}
		return 0;
	}
	case BPF_PROG_TEST_RUN: {
		// Run a bpftime program in this process, as the kernel runs a
		// program on a copy of ctx_in (or data_in without a context).
		// The buffer the program ran on is copied back to the matching
		// output buffer (data_out or ctx_out). Flags are not supported.
		int prog_fd = (int)attr->test.prog_fd;
		if (!bpftime_is_prog_fd(prog_fd))
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr, (long)size);
		const bool use_ctx = attr->test.ctx_size_in != 0;
		// Only the buffer the program runs on has an output; a data
		// program has no separate context to return, and the reverse.
		if (attr->test.flags ||
		    (use_ctx ? attr->test.data_out : attr->test.ctx_out)) {
			errno = EINVAL;
			return -1;
		}
		const auto *in = (const uint8_t *)(uintptr_t)(
			use_ctx ? attr->test.ctx_in : attr->test.data_in);
		const size_t in_size = use_ctx ? attr->test.ctx_size_in :
						 attr->test.data_size_in;
		if (in == nullptr && in_size != 0) {
			errno = EFAULT;
			return -1;
		}
		std::vector<uint8_t> mem(in, in + in_size);
		const auto *handler =
			std::get_if<bpftime::bpf_prog_handler>(
				&bpftime::shm_holder.global_shared_memory
					 .get_handler(prog_fd));
		if (handler == nullptr) {
			errno = EINVAL;
			return -1;
		}
		bpftime::bpftime_prog prog(handler->insns.data(),
					   handler->insns.size(),
					   handler->name.c_str());
		prog.set_prog_fd(prog_fd);
		if (bpftime::load_prog_and_helpers(
			    &prog, bpftime::bpftime_get_runtime_config()) < 0) {
			errno = EINVAL;
			return -1;
		}
		const uint32_t repeat = attr->test.repeat ? attr->test.repeat : 1;
		uint64_t retval = 0;
		// One outer exec around the loop, like the kernel's
		// migrate_disable(): every run shares one CPU slot and runs
		// here, never offloaded by an async entry rule.
		struct exec_guard {
			const bool outermost = bpftime_enter_bpf_exec();
			~exec_guard()
			{
				if (outermost)
					bpftime_leave_bpf_exec();
			}
		};
		int err = 0;
		uint64_t ns = 0;
		{
			exec_guard guard;
			bpftime::scoped_test_run_prog_cache tail_call_cache;
			const auto start = std::chrono::steady_clock::now();
			for (uint32_t i = 0; i < repeat && err >= 0; i++)
				err = prog.bpftime_prog_exec(
					mem.data(), mem.size(), &retval);
			ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
				     std::chrono::steady_clock::now() - start)
				     .count() /
			     repeat;
		}
		if (err < 0) {
			errno = EINVAL;
			return -1;
		}
		attr->test.retval = (uint32_t)retval;
		attr->test.duration = (uint32_t)std::min<uint64_t>(ns, UINT32_MAX);
		size_t copied = mem.size();
		if (use_ctx) {
			// bpf_ctx_finish(): without ctx_out nothing is written;
			// otherwise copy what fits in ctx_size_out, report the
			// full size, and fail with ENOSPC when it is short.
			auto *out = (uint8_t *)(uintptr_t)attr->test.ctx_out;
			if (out == nullptr)
				return 0;
			copied = std::min<size_t>(copied,
						  attr->test.ctx_size_out);
			memcpy(out, mem.data(), copied);
			attr->test.ctx_size_out = (uint32_t)mem.size();
		} else {
			// bpf_test_finish(): a zero data_size_out is unbounded;
			// a short buffer gets what fits and the call fails with
			// ENOSPC.
			if (attr->test.data_size_out != 0 &&
			    copied > attr->test.data_size_out)
				copied = attr->test.data_size_out;
			if (attr->test.data_out != 0)
				memcpy((void *)(uintptr_t)attr->test.data_out,
				       mem.data(), copied);
			attr->test.data_size_out = (uint32_t)mem.size();
		}
		if (copied < mem.size()) {
			errno = ENOSPC;
			return -1;
		}
		return 0;
	}
	case BPF_PROG_ATTACH: {
		auto prog_fd = attr->attach_bpf_fd;
		auto target_fd = attr->target_fd;
		SPDLOG_DEBUG("BPF_PROG_ATTACH {} -> {}", prog_fd, target_fd);
		if (run_with_kernel && !bpftime_is_perf_event_fd(target_fd)) {
			return orig_syscall_fn(__NR_bpf, (long)cmd,
					       (long)(uintptr_t)attr,
					       (long)size);
		}
		int id = bpftime_attach_perf_to_bpf(target_fd, prog_fd);
		SPDLOG_DEBUG("Created attach {}", id);
		return id;
	}
	default:
		return orig_syscall_fn(__NR_bpf, (long)cmd,
				       (long)(uintptr_t)attr, (long)size);
	};
	return 0;
}
int syscall_context::handle_perfevent(perf_event_attr *attr, pid_t pid, int cpu,
				      int group_fd, unsigned long flags)
{
	if (!mock_active_for_current_thread())
		return orig_syscall_fn(__NR_perf_event_open,
				       (uint64_t)(uintptr_t)attr, (uint64_t)pid,
				       (uint64_t)cpu, (uint64_t)group_fd,
				       (uint64_t)flags);
	if (!try_startup())
		return orig_syscall_fn(__NR_perf_event_open,
				       (uint64_t)(uintptr_t)attr, (uint64_t)pid,
				       (uint64_t)cpu, (uint64_t)group_fd,
				       (uint64_t)flags);
	if ((int)attr->type == determine_uprobe_perf_type()) {
		if (run_with_kernel) {
			SPDLOG_INFO(
				"Calling original perf event open at uprobe creation");
			return orig_syscall_fn(__NR_perf_event_open,
					       (uint64_t)(uintptr_t)attr,
					       (uint64_t)pid, (uint64_t)cpu,
					       (uint64_t)group_fd,
					       (uint64_t)flags);
		}
		// NO legacy bpf types
		bool retprobe =
			attr->config & (1 << determine_uprobe_retprobe_bit());
		size_t ref_ctr_off =
			attr->config >> PERF_UPROBE_REF_CTR_OFFSET_SHIFT;
		auto name = resolve_uprobe_map_file(
			(const char *)(uintptr_t)attr->config1);
		uint64_t offset = attr->config2;
		SPDLOG_DEBUG(
			"Creating uprobe name {} offset {} retprobe {} ref_ctr_off {} attr->config={:x}",
			name, offset, retprobe, ref_ctr_off, attr->config);
		int id = bpftime_uprobe_create(
			-1 /* let the shm alloc fd for us */, pid, name.c_str(), offset,
			retprobe, ref_ctr_off);
		// std::cout << "Created uprobe " << id << std::endl;
		SPDLOG_DEBUG("Created uprobe {}", id);
		return id;
	} else if ((int)attr->type == determine_kprobe_perf_type()) {
		bool is_ret_probe =
			attr->config & (1 << determine_kprobe_retprobe_bit());
		size_t ref_ctr_off =
			attr->config >> PERF_UPROBE_REF_CTR_OFFSET_SHIFT;
		std::string name = (const char *)(uintptr_t)attr->config1;
		uint64_t addr = attr->config2;
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
		if (name.starts_with("rocm__")) {
			auto new_name = name.substr(6);
			return bpftime_rocm_attach_create(-1, new_name.c_str(),
							  is_ret_probe);
		}
#endif
		SPDLOG_DEBUG(
			"Creating kprobe func_name={} addr={} retprobe={} ref_ctr_off={} attr->config={:x}",
			name, addr, is_ret_probe, ref_ctr_off, attr->config);
		int new_fd = -1;
		std::string new_probe_name = name;
		// When running with kernel, probe names started with `cuda_` will be treated as cuda probe
		if (name.starts_with("cuda_") && run_with_kernel) {
			auto new_attr = *attr;
			new_attr.config1 = (uintptr_t)"do_exit";
			new_attr.config2 = 0;
			new_fd = orig_syscall_fn(__NR_perf_event_open,
						 (uint64_t)(uintptr_t)&new_attr,
						 (uint64_t)pid, (uint64_t)cpu,
						 (uint64_t)group_fd,
						 (uint64_t)flags);
			if (new_fd < 0) {
				SPDLOG_ERROR(
					"Unable to bypass kprobe as gpu probe: unable to call perf_event_open: {}",
					errno);
				return -1;
			} else {
				SPDLOG_INFO(
					"Bypass kprobe as gpu probe, got perf event fd {}",
					new_fd);
			}
			// Strip the prefix `cuda_`
			new_probe_name = name.substr(5);
		} else if (run_with_kernel) {
			SPDLOG_INFO(
				"Calling original perf event open at kprobe creation");
			return orig_syscall_fn(__NR_perf_event_open,
					       (uint64_t)(uintptr_t)attr,
					       (uint64_t)pid, (uint64_t)cpu,
					       (uint64_t)group_fd,
					       (uint64_t)flags);
		}
		int id = bpftime_kprobe_create(new_fd, new_probe_name.c_str(),
					       addr, is_ret_probe, ref_ctr_off);
		SPDLOG_DEBUG("Created kprobe {}", id);
		return id;
	} else if ((int)attr->type ==
		   (int)bpf_event_type::PERF_TYPE_TRACEPOINT) {
		if (run_with_kernel) {
			return orig_syscall_fn(__NR_perf_event_open,
					       (uint64_t)(uintptr_t)attr,
					       (uint64_t)pid, (uint64_t)cpu,
					       (uint64_t)group_fd,
					       (uint64_t)flags);
		}
		SPDLOG_DEBUG("Detected tracepoint perf event creation");
		int fd = bpftime_tracepoint_create(
			-1 /* let the shm alloc fd for us */, pid,
			(int32_t)attr->config);
		SPDLOG_DEBUG("Created tracepoint perf event with fd {}", fd);
		return fd;
	} else if ((int)attr->type == (int)bpf_event_type::PERF_TYPE_SOFTWARE &&
		   (attr->config == PERF_COUNT_SW_BPF_OUTPUT ||
		    attr->config == PERF_COUNT_SW_CPU_CLOCK ||
		    attr->config == PERF_COUNT_SW_TASK_CLOCK)) {
		SPDLOG_DEBUG("Detected software perf event creation");
		int reserved_fd = orig_syscall_fn(
			__NR_eventfd2, 0, EFD_CLOEXEC | EFD_NONBLOCK);
		if (reserved_fd < 0)
			return reserved_fd;
		int fd = bpftime_add_software_perf_event_at(
			reserved_fd, cpu, attr->sample_type, attr->config);
		if (fd < 0) {
			orig_close_fn(reserved_fd);
		} else {
			const uint64_t rate = attr->freq ? attr->sample_freq :
							   attr->sample_period;
			(void)bpftime_configure_software_perf_event(
				fd, rate, attr->freq != 0, pid,
				attr->disabled == 0);
			if (attr->config == PERF_COUNT_SW_CPU_CLOCK ||
			    attr->config == PERF_COUNT_SW_TASK_CLOCK) {
				has_software_perf_clock_events_.store(
					true, std::memory_order_release);
			}
		}
		SPDLOG_DEBUG("Created software perf event with fd {}", fd);
		return fd;
	} else if ((int)attr->type == (int)bpf_event_type::BPF_TYPE_UREPLACE) {
		SPDLOG_DEBUG("Detected BPF_TYPE_UREPLACE");
		const char *name = (const char *)(uintptr_t)attr->config1;
		uint64_t offset = attr->config2;
		int fd = bpftime_add_ureplace_or_override(
			-1 /* let the shm alloc fd for us */, pid, name, offset,
			true);
		SPDLOG_DEBUG("Created ureplace with fd {}", fd);
		return fd;
	} else if ((int)attr->type ==
		   (int)bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE) {
		SPDLOG_DEBUG("Detected BPF_TYPE_UPROBE_OVERRIDE");
		const char *name = (const char *)(uintptr_t)attr->config1;
		uint64_t offset = attr->config2;
		int fd = bpftime_add_ureplace_or_override(
			-1 /* let the shm alloc fd for us */, pid, name, offset,
			false);
		SPDLOG_DEBUG("Created ufilter with fd {}", fd);
		return fd;
	}
	SPDLOG_INFO("Calling original perf event open");
	return orig_syscall_fn(__NR_perf_event_open, (uint64_t)(uintptr_t)attr,
			       (uint64_t)pid, (uint64_t)cpu, (uint64_t)group_fd,
			       (uint64_t)flags);
}

void *syscall_context::handle_mmap(void *addr, size_t length, int prot,
				   int flags, int fd, off64_t offset)
{
	if (!mock_enabled_for_current_thread() || run_with_kernel ||
	    initializing_cuda.load(std::memory_order_acquire) ||
	    !enable_mock_after_initialized.load(std::memory_order_relaxed))
		return orig_mmap_fn(addr, length, prot, flags, fd, offset);
	if (!try_startup())
		return orig_mmap_fn(addr, length, prot, flags, fd, offset);
	SPDLOG_DEBUG("Called normal mmap");
	return handle_mmap64(addr, length, prot, flags, fd, offset);
}

void *syscall_context::handle_mmap64(void *addr, size_t length, int prot,
				     int flags, int fd, off64_t offset)
{
	if (!mock_enabled_for_current_thread() || run_with_kernel ||
	    initializing_cuda.load(std::memory_order_acquire) ||
	    !enable_mock_after_initialized.load(std::memory_order_relaxed))
		return orig_mmap64_fn(addr, length, prot, flags, fd, offset);
	if (!try_startup())
		return orig_mmap64_fn(addr, length, prot, flags, fd, offset);
	SPDLOG_DEBUG("Calling mocked mmap64");
	if (fd != -1 && bpftime_is_ringbuf_map(fd)) {
		SPDLOG_DEBUG("Entering mmap64 handling for ringbuf fd: {}", fd);
		if (prot == (PROT_WRITE | PROT_READ)) {
			if (auto ptr = bpftime_get_ringbuf_consumer_page(fd);
			    ptr != nullptr) {
				SPDLOG_DEBUG(
					"Mapping consumer page {} to ringbuf fd {}",
					ptr, fd);
				return ptr;
			}
		} else if (prot == (PROT_READ)) {
			if (auto ptr = bpftime_get_ringbuf_producer_page(fd);
			    ptr != nullptr) {
				SPDLOG_DEBUG(
					"Mapping producer page {} to ringbuf fd {}",
					ptr, fd);

				return ptr;
			}
		}
	} else if (fd != -1 && bpftime_is_array_map(fd)) {
		SPDLOG_DEBUG("Entering mmap64 which handled array map");
		if (auto val = bpftime_get_array_map_raw_data(fd);
		    val != nullptr) {
			return val;
		}
	} else if (fd != -1 && bpftime_is_software_perf_event(fd)) {
		SPDLOG_DEBUG(
			"Entering mocked mmap64: software perf event handler");
		int err = 0;
		if (auto ptr = bpftime_get_software_perf_event_raw_buffer(
			    fd, length, &err);
		    ptr != nullptr) {
			return ptr;
		}
		errno = err != 0 ? -err : ENOMEM;
		return MAP_FAILED;
	}
	SPDLOG_DEBUG(
		"Calling original mmap64: addr={}, length={}, prot={}, flags={}, fd={}, offset={}",
		addr, length, prot, flags, fd, offset);
	// Drop the previous extra orig_mmap64_fn() call here: its result was
	// assigned to an unused local, leaking the mapping on every ordinary
	// (non-mocked) mmap and re-entering the syscall interceptor. Under
	// ASan that nested interposition crashes (nested SEGV) on e.g. openEuler;
	// the single passthrough call below is the correct behavior.
	// Mocked BPF handle fds (backed by /dev/null) never reach this
	// passthrough: every mmap-able handle kind is intercepted above.
	// If one ever did, a writable MAP_SHARED mapping would fail with
	// EPERM on /dev/null where an old temp file succeeded; no
	// supported handle kind allows that path.
	return orig_mmap64_fn(addr, length, prot, flags, fd, offset);
}

int syscall_context::handle_ioctl(int fd, unsigned long req, unsigned long data)
{
	bool cuda_initializing =
		initializing_cuda.load(std::memory_order_acquire);
	bool mock_enabled = mock_enabled_for_current_thread();
	if (!mock_enabled || cuda_initializing ||
	    !enable_mock_after_initialized.load(std::memory_order_relaxed)) {
		SPDLOG_DEBUG(
			"Calling original ioctl, enable_lock={}, initializing_cuda={}",
			mock_enabled, cuda_initializing);
		return orig_ioctl_fn(fd, req, data);
	}
	SPDLOG_DEBUG("Calling mocked ioctl..");
	if (!try_startup())
		return orig_ioctl_fn(fd, req, data);
	int res;
	if (req == PERF_EVENT_IOC_ENABLE) {
		SPDLOG_DEBUG("Enabling perf event {}", fd);
		if (run_with_kernel && !bpftime_is_perf_event_fd(fd)) {
			SPDLOG_DEBUG(
				"Calling original ioctl at PERF_EVENT_IOC_ENABLE");
			return orig_ioctl_fn(fd, req, data);
		}
		res = bpftime_perf_event_enable(fd);
		if (res >= 0)
			return res;
		SPDLOG_WARN(
			"Failed to call mocked ioctl PERF_EVENT_IOC_ENABLE: {}",
			res);
	} else if (req == PERF_EVENT_IOC_DISABLE) {
		SPDLOG_DEBUG("Disabling perf event {}", fd);
		if (run_with_kernel && !bpftime_is_perf_event_fd(fd)) {
			SPDLOG_DEBUG(
				"Calling original ioctl at PERF_EVENT_IOC_DISABLE");
			return orig_ioctl_fn(fd, req, data);
		}
		res = bpftime_perf_event_disable(fd);
		if (res >= 0)
			return res;
		SPDLOG_WARN(
			"Failed to call mocked ioctl PERF_EVENT_IOC_DISABLE: {}",
			res);
	} else if (req == PERF_EVENT_IOC_SET_BPF) {
		SPDLOG_DEBUG("Setting bpf for perf event {} and bpf {}", fd,
			     data);
		if (run_with_kernel && !bpftime_is_perf_event_fd(fd)) {
			SPDLOG_DEBUG(
				"Calling original ioctl at PERF_EVENT_IOC_SET_BPF");
			return orig_ioctl_fn(fd, req, data);
		}
		// Reserve a table slot first so a full-table failure installs
		// nothing, matching the kernel ioctl's all-or-nothing attach.
		if (is_sys_enter_bpf_perf_event(fd) &&
		    !has_free_analysis_slot()) {
			errno = ENOSPC;
			return -1;
		}
		res = bpftime_attach_perf_to_bpf(fd, data);
		if (res >= 0) {
			int err = is_sys_enter_bpf_perf_event(fd) ?
					  register_analysis_attach(
						  fd, static_cast<int>(data), 0,
						  analysis_event_kind::
							  sys_enter_bpf_tracepoint) :
					  0;
			if (err < 0) {
				errno = -err; return -1;
			}
			return bpftime_is_software_perf_event(fd) ? 0 : res;
		}
		SPDLOG_WARN(
			"Failed to call mocked ioctl PERF_EVENT_IOC_SET_BPF: {}",
			res);
	} else if (req == PERF_EVENT_IOC_ID &&
		   bpftime_is_software_perf_event(fd)) {
		if (data == 0) {
			errno = EFAULT;
			return -1;
		}
		*reinterpret_cast<uint64_t *>(data) = static_cast<uint64_t>(fd);
		return 0;
	}
	SPDLOG_DEBUG("Calling original ioctl: {} {} {}", fd, req, data);
	return orig_ioctl_fn(fd, req, data);
}

int syscall_context::handle_epoll_create1(int flags)
{
	if (!mock_enabled_for_current_thread() || run_with_kernel ||
	    initializing_cuda.load(std::memory_order_acquire) ||
	    !enable_mock_after_initialized.load(std::memory_order_relaxed))
		return orig_epoll_create1_fn(flags);
	if (!try_startup())
		return orig_epoll_create1_fn(flags);
	int fd = orig_epoll_create1_fn(flags);
	if (fd < 0)
		return fd;
	if (bpftime_epoll_create_at(fd) < 0) {
		orig_close_fn(fd);
		return -1;
	}
	return fd;
}

int syscall_context::handle_epoll_ctl(int epfd, int op, int fd,
				      epoll_event *evt)
{
	if (!mock_enabled_for_current_thread() || run_with_kernel ||
	    !enable_mock_after_initialized.load(std::memory_order_relaxed))
		return orig_epoll_ctl_fn(epfd, op, fd, evt);
	if (!try_startup())
		return orig_epoll_ctl_fn(epfd, op, fd, evt);
	if (op == EPOLL_CTL_ADD) {
		if (bpftime_is_ringbuf_map(fd)) {
			int err = bpftime_add_ringbuf_fd_to_epoll(fd, epfd,
								  evt->data);
			if (err == 0) {
				return err;
			}
		} else if (bpftime_is_software_perf_event(fd)) {
			int err = bpftime_add_software_perf_event_fd_to_epoll(
				fd, epfd, evt->data);
			if (err == 0)
				return err;

		} else {
			SPDLOG_DEBUG(
				"Unsupported map fd for mocked epoll_ctl: {}, call the original one..",
				fd);
		}
	}

	return orig_epoll_ctl_fn(epfd, op, fd, evt);
}

int syscall_context::handle_epoll_wait(int epfd, epoll_event *evt,
				       int maxevents, int timeout)
{
	if (!mock_enabled_for_current_thread() || run_with_kernel ||
	    initializing_cuda.load(std::memory_order_acquire) ||
	    !enable_mock_after_initialized.load(std::memory_order_relaxed))
		return orig_epoll_wait_fn(epfd, evt, maxevents, timeout);
	if (!try_startup())
		return orig_epoll_wait_fn(epfd, evt, maxevents, timeout);
	if (bpftime_is_epoll_handler(epfd)) {
		// Keep SIGINT/SIGTERM blocked for the whole emulated wait.
		// bpftime_epoll_wait consumes a pending one and reports EINTR, but
		// one delivered between its calls (or after its last sleep) would
		// run the host handler while the caller still gets 0, and a host
		// that leaves its poll loop only on EINTR (bpftrace 0.14) would
		// then wait forever. A non-blocking poll never reports EINTR, as
		// in the kernel, so it leaves the mask alone.
		struct stop_signal_block {
			bool active;
			sigset_t host_mask;
			explicit stop_signal_block(bool block) : active(block)
			{
				if (!active)
					return;
				sigset_t stop;
				sigemptyset(&stop);
				sigaddset(&stop, SIGINT);
				sigaddset(&stop, SIGTERM);
				pthread_sigmask(SIG_BLOCK, &stop, &host_mask);
			}
			~stop_signal_block()
			{
				if (!active)
					return;
				pthread_sigmask(SIG_SETMASK, &host_mask, nullptr);
			}
		} block_stop_signals(timeout != 0);
		using namespace std::chrono;
		auto start = steady_clock::now();
		for (;;) {
			if (has_software_perf_clock_events_.load(
				    std::memory_order_acquire)) {
				bpftime::get_software_perf_sampler().poll();
			} else if (bpftime::shm_holder.global_shared_memory
					   .has_async_tail_call_ring()) {
				bpftime::get_software_perf_sampler()
					.drain_async_tail_calls();
			}
			int kernel_result =
				orig_epoll_wait_fn(epfd, evt, maxevents, 0);
			if (kernel_result != 0)
				return kernel_result;
			if (timeout == 0) {
				// Userspace sources (ringbuf, software perf events) live
				// only in shared memory, not in the kernel epfd. A
				// non-blocking poll must still consult the userspace epoll
				// once, otherwise those events are invisible to
				// timeout==0 consumers (including epoll_pwait callers).
				return bpftime_epoll_wait(epfd, evt, maxevents, 0);
			}
			int userspace_timeout = 1;
			if (timeout > 0) {
				auto elapsed = duration_cast<milliseconds>(
					steady_clock::now() - start);
				int remaining = timeout - (int)elapsed.count();
				// A last non-blocking pass reports a stop signal
				// that arrived after the final sleep as EINTR.
				if (remaining <= 0)
					return bpftime_epoll_wait(epfd, evt,
								  maxevents, 0);
				userspace_timeout = std::min(remaining, 1);
			}
			int userspace_result = bpftime_epoll_wait(
				epfd, evt, maxevents, userspace_timeout);
			if (userspace_result != 0)
				return userspace_result;
		}
	}
	return orig_epoll_wait_fn(epfd, evt, maxevents, timeout);
}

static bool is_interior_shm_mapping(void *addr, size_t size) noexcept
{
	if (addr == nullptr || size == 0 || !bpftime_global_shm_is_initialized())
		return false;
	const auto &shm = bpftime::shm_holder.global_shared_memory;
	// SHM_NO_CREATE leaves the segment default-constructed: it has no
	// header, so mapped_region() would dereference a null pointer.
	if (shm.get_open_type() == bpftime::shm_open_type::SHM_NO_CREATE)
		return false;
	const auto [base_ptr, seg_size] = shm.mapped_region();
	if (base_ptr == nullptr || seg_size == 0)
		return false;
	const auto a = reinterpret_cast<uintptr_t>(addr);
	const auto base = reinterpret_cast<uintptr_t>(base_ptr);
	// Every mocked mmap (ringbuf consumer/producer pages, array map data,
	// software perf event buffer) returns an interior address inside the
	// shared-memory segment. The segment's own destructor unmaps starting
	// at base itself, which must pass through to orig_munmap_fn.
	return a > base && (a - base) < seg_size;
}

int syscall_context::handle_munmap(void *addr, size_t size)
{
	if (is_interior_shm_mapping(addr, size)) {
		SPDLOG_DEBUG(
			"Handling munmap of mocked shm addr: {:x}, size {}",
			(uintptr_t)addr, size);
		return 0;
	}
	return orig_munmap_fn(addr, size);
}

FILE *syscall_context::handle_fopen(const char *pathname, const char *flags)
{
	if (!mock_active_for_current_thread())
		return fopen_with_map_files_fallback(pathname, flags);
	SPDLOG_DEBUG("Calling mocked fopen");
	if (!try_startup())
		return fopen_with_map_files_fallback(pathname, flags);
	if (auto real_path =
		    resolve_redirected_path(
		    std::filesystem::path(pathname),
		    flags != nullptr && strpbrk(flags, "wa+") != nullptr);
	    real_path) {
		SPDLOG_DEBUG("Redirecting fopen {} -> {}", pathname,
			     *real_path);
		// A genuine host FILE*: fileno/fseek/fread/fstat all work
		// natively, including caller-supplied flags such as "re".
		return orig_fopen_fn(real_path->c_str(), flags);
	}
	return fopen_with_map_files_fallback(pathname, flags);
}

int syscall_context::handle_dup3(int oldfd, int newfd, int flags)
{
	SPDLOG_DEBUG("Calling mocked dup3 {}, {}", oldfd, newfd);
	if (!mock_enabled_for_current_thread() || run_with_kernel ||
	    initializing_cuda.load(std::memory_order_acquire) ||
	    !enable_mock_after_initialized.load(std::memory_order_relaxed))
		return orig_syscall_fn(__NR_dup3, (long)oldfd, (long)newfd,
				       (long)flags);
	if (!try_startup())
		return orig_syscall_fn(__NR_dup3, (long)oldfd, (long)newfd,
				       (long)flags);
	if (bpftime_is_map_fd(oldfd)) {
		if (newfd >= 0 && oldfd != newfd)
			bpftime_local_epoll_on_fd_close(newfd);
		return bpftime_maps_dup(oldfd, newfd);
	}
	int rc = orig_syscall_fn(__NR_dup3, (long)oldfd, (long)newfd,
				 (long)flags);
	if (rc >= 0 && newfd >= 0 && oldfd != newfd)
		bpftime_local_epoll_on_fd_close(newfd);
	return rc;
}

long syscall_context::handle_fcntl(int fd, int cmd, unsigned long arg)
{
	if (!mock_enabled_for_current_thread() ||
	    initializing_cuda.load(std::memory_order_acquire) ||
	    !enable_mock_after_initialized.load(std::memory_order_relaxed) ||
	    (cmd != F_DUPFD && cmd != F_DUPFD_CLOEXEC) ||
	    !bpftime_is_map_fd(fd)) {
		return orig_syscall_fn(__NR_fcntl, fd, cmd, arg);
	}
	if (!try_startup())
		return orig_syscall_fn(__NR_fcntl, fd, cmd, arg);
	for (;;) {
		int newfd = (int)orig_syscall_fn(__NR_fcntl, fd, cmd, arg);
		if (newfd < 0)
			return newfd;
		if (bpftime_maps_dup(fd, newfd) >= 0)
			return newfd;
		bool retry = (errno == EEXIST && newfd != INT_MAX);
		orig_close_fn(newfd);
		if (!retry)
			return -1;
		arg = static_cast<unsigned long>(newfd + 1);
	}
}

int syscall_context::handle_memfd_create(const char *name, int flags)
{
	SPDLOG_DEBUG("Calling mocked memfd_create {}, {}", name, flags);
	if (!mock_active_for_current_thread()) {
		SPDLOG_DEBUG("Calling original memfd_create");
		return orig_syscall_fn(__NR_memfd_create, (long)name,
				       (long)flags);
	}
	if (!try_startup())
		return orig_syscall_fn(__NR_memfd_create, (long)name,
				       (long)flags);
#if defined(__linux__) && defined(__NR_memfd_create)
	// Back the mocked fd with a real kernel memfd so that ftruncate,
	// write, read and MAP_SHARED mmap keep their native semantics.
	int fd = (int)orig_syscall_fn(__NR_memfd_create, (long)name,
				      (long)flags);
	if (fd < 0)
		return fd;
	if (fd <= 2) {
		// Standard descriptors 0-2 must stay usable; relocate the
		// memfd above them, preserving the CLOEXEC semantics.
		int moved = (int)orig_syscall_fn(
			__NR_fcntl, fd,
			(flags & MFD_CLOEXEC) ? F_DUPFD_CLOEXEC : F_DUPFD, 3);
		orig_close_fn(fd);
		if (moved < 0)
			return moved;
		fd = moved;
	}
	return fd;
#else
	errno = ENOSYS;
	return -1;
#endif
}

#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
int syscall_context::poll_gpu_ringbuf_map(int mapfd, void *ctx,

					  void (*fn)(const void *, uint64_t,
						     void *))
{
	return bpftime_poll_gpu_ringbuf_map(mapfd, ctx, fn);
}
#endif
