/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_prog.hpp"
#include "bpftime_shm.hpp"
#include "base_attach_impl.hpp"
#include "handler/map_handler.hpp"
#include <ebpf-vm.h>
#include "handler/handler_manager.hpp"
#include "handler/link_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "bpftime_flat_shm.hpp"
#include "spdlog/spdlog.h"
#include <bpftime_shm_internal.hpp>
#ifdef ENABLE_BPFTIME_VERIFIER
#include <bpftime-verifier.hpp>
#endif
#include <cerrno>
#include <cctype>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#if __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <bpf_attach_ctx.hpp>
namespace bpftime
{
void stop_cuda_watcher_before_shm_unmap();
} // namespace bpftime
#endif
#endif
#include <unistd.h>
#include <variant>
#include <sys/mman.h>

static std::atomic<bool> global_shm_initialized{ false };
static std::atomic<uint64_t> next_shm_generation{ 0 };
static std::optional<bpftime::runtime_config> uninitialized_shm_config;

extern "C" void bpftime_initialize_global_shm(bpftime::shm_open_type type)
{
	using namespace bpftime;
	reload_agent_bootstrap_config_from_env();
	uninitialized_shm_config.reset();
	// Use placement new, which will not allocate memory, but just
	// call the constructor
	new (&shm_holder.global_shared_memory) bpftime_shm(type);
	global_shm_initialized.store(true, std::memory_order_release);
	SPDLOG_INFO("Global shm initialized");
}

extern "C" void bpftime_destroy_global_shm()
{
	using namespace bpftime;
	if (global_shm_initialized.load(std::memory_order_acquire)) {
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		stop_cuda_watcher_before_shm_unmap();
#endif
		// SPDLOG_INFO("Global shm destructed");
		shm_holder.global_shared_memory.~bpftime_shm();
		// Make this idempotent: clear the flag so a later explicit call
		// or the __destruct_shm static destructor does not destroy the
		// already-destroyed object a second time.
		global_shm_initialized.store(false, std::memory_order_release);
		// Why not spdlog? because global variables that spdlog used
		// were already destroyed..
#ifdef DEBUG
		fprintf(stderr, "INFO [%d]: Global shm destructed\n",
			(int)getpid());
#endif
	}
}

extern "C" bool bpftime_global_shm_is_initialized()
{
	return global_shm_initialized.load(std::memory_order_acquire);
}

extern "C" void bpftime_remove_global_shm()
{
	using namespace bpftime;
	// Remove both segments of the session: the Boost managed segment and
	// the single flat POSIX data segment holding ring/perf buffers.
	flat_shm_unlink_base(get_global_shm_name());
	if (boost::interprocess::shared_memory_object::remove(
		    get_global_shm_name()) != false) {
		SPDLOG_INFO("Global shm removed");
	}
}

// Run after default-priority C++ destructors and their atexit callbacks, which
// still need the mapping to remove live syscall-server and agent records.
static __attribute__((destructor(101))) void __destruct_shm()
{
	// If the global shm was never successfully initialized (e.g. a process
	// that links the runtime but never created/opened shm, or whose
	// bpftime_shm constructor threw on the expected "shm not ready yet"
	// path), the object is uninitialized — touching it (get_open_type /
	// remove_pid_from_alive_agent_set) would read garbage and can crash on
	// exit. Bail out before any access.
	if (!global_shm_initialized.load(std::memory_order_acquire))
		return;
	// This usually indicates that the living shared memory object is used
	// by an agent instance
	if (bpftime::shm_holder.global_shared_memory.get_open_type() ==
	    bpftime::shm_open_type::SHM_OPEN_ONLY) {
		bpftime::attach::process_attach_callbacks_suppressed.store(
			true, std::memory_order_seq_cst);
		// Try our best to remove the current pid from alive agent's set
		int self_pid = getpid();
		// It doesn't matter if the current pid is not in the set
		bpftime::shm_holder.global_shared_memory
			.remove_pid_from_alive_agent_set(self_pid);
		return;
	}

	bpftime_destroy_global_shm();
}
// Optional companion predicate implemented by the local epoll code at global
// scope. The weak reference keeps standalone libruntime free of any link
// dependency on the syscall-server: the symbol is null when local_epoll is
// not linked, and standalone slot allocation is then a plain handler-table
// scan. When present, standalone allocation skips live epoll numbers so a
// handler slot is never handed out on top of a local epoll.
#if defined(__APPLE__)
// Mach-O has no weak undefined references: a plain weak declaration stays a
// hard undefined symbol and the Darwin link fails when local_epoll is not
// linked in. Ship a weak fallback definition instead; a strong definition
// from a linked local epoll companion overrides it, keeping the same
// semantics as the ELF weak reference below.
__attribute__((weak)) int bpftime_is_epoll_handler(int fd)
{
	return 0;
}
#define BPFTIME_HAS_WEAK_EPOLL_PREDICATE 1
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((weak)) int bpftime_is_epoll_handler(int fd);
#define BPFTIME_HAS_WEAK_EPOLL_PREDICATE 1
#endif

namespace bpftime
{

bpftime_shm_holder shm_holder;

static handle_fd_reserve_hook handle_fd_reserve = nullptr;
static handle_fd_release_hook handle_fd_release = nullptr;

void set_handle_fd_reserve_hook(handle_fd_reserve_hook hook)
{
	handle_fd_reserve = hook;
}

void set_handle_fd_release_hook(handle_fd_release_hook hook)
{
	handle_fd_release = hook;
}

shm_lifecycle_lock::shm_lifecycle_lock(const char *shm_name,
				       bool shared_non_blocking) noexcept
{
#if __linux__
	// Build the lock path in a fixed stack buffer: sanitize the shm
	// name in place so the constructor never heap-allocates or throws.
	char lock_path[256];
	constexpr char prefix[] = "/tmp/bpftime-shm-";
	constexpr char suffix[] = ".lock";
	const size_t prefix_len = sizeof(prefix) - 1;
	const size_t suffix_len = sizeof(suffix) - 1;
	size_t pos = prefix_len;
	memcpy(lock_path, prefix, prefix_len);
	bool has_name = false;
	if (shm_name != nullptr) {
		for (const char *p = shm_name;
		     *p != '\0' && pos < sizeof(lock_path) - suffix_len - 1;
		     ++p) {
			const unsigned char ch = (unsigned char)*p;
			lock_path[pos++] =
				(std::isalnum(ch) || ch == '_' ||
				 ch == '-' || ch == '.') ?
					static_cast<char>(ch) :
					'_';
			has_name = true;
		}
	}
	if (!has_name) {
		memcpy(lock_path + pos, "default", sizeof("default"));
		pos += sizeof("default") - 1;
	}
	memcpy(lock_path + pos, suffix, suffix_len + 1);
	lock_fd = open(lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0666);
	if (lock_fd < 0)
		return;
	(void)fchmod(lock_fd, 0666);
	// Preload readers use LOCK_SH|LOCK_NB so concurrent agents do
	// not contend while failing open if a server holds LOCK_EX.
	const int op =
		shared_non_blocking ? (LOCK_SH | LOCK_NB) : LOCK_EX;
	while (flock(lock_fd, op) != 0) {
		if (errno != EINTR) {
			close(lock_fd);
			lock_fd = -1;
			return;
		}
	}
#else
	(void)shm_name;
	(void)shared_non_blocking;
	lock_fd = 0;
#endif
}

shm_lifecycle_lock::~shm_lifecycle_lock()
{
#if __linux__
	if (lock_fd >= 0) {
		(void)flock(lock_fd, LOCK_UN);
		close(lock_fd);
	}
#endif
}

const bpf_map_handler *bpftime_shm::try_get_map_handler(int fd) const
{
	if (!is_map_fd(fd)) {
		errno = ENOENT;
		return nullptr;
	}
	return std::get_if<bpftime::bpf_map_handler>(&manager->get_handler(fd));
}

uint32_t bpftime_shm::bpf_map_value_size(int fd) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ? handler->get_userspace_value_size() : 0;
}

const void *bpftime_shm::bpf_map_lookup_elem(int fd, const void *key,
					     bool from_syscall) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ? handler->map_lookup_elem(key, from_syscall) : nullptr;
}

const void *bpftime_shm::bpf_map_lookup_percpu_elem(int fd, const void *key,
						    uint32_t cpu) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ? handler->map_lookup_percpu_elem(key, cpu) : nullptr;
}

long bpftime_shm::bpf_map_update_elem(int fd, const void *key,
				      const void *value, uint64_t flags,
				      bool from_syscall) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ? handler->map_update_elem(key, value, flags,
						  from_syscall) :
			 -1;
}

long bpftime_shm::bpf_delete_elem(int fd, const void *key,
				  bool from_syscall) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ? handler->map_delete_elem(key, from_syscall) : -1;
}

long bpftime_shm::bpf_map_push_elem(int fd, const void *value, uint64_t flags,
				    bool from_syscall) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ? handler->map_push_elem(value, flags, from_syscall) : -1;
}

long bpftime_shm::bpf_map_pop_elem(int fd, void *value, bool from_syscall) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ? handler->map_pop_elem(value, from_syscall) : -1;
}

long bpftime_shm::bpf_map_lookup_and_delete_elem(int fd, const void *key,
						 void *value,
						 bool from_syscall) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ?
		       handler->map_lookup_and_delete_elem(key, value,
							   from_syscall) :
		       -1;
}

long bpftime_shm::bpf_map_peek_elem(int fd, void *value,
				    bool from_syscall) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ? handler->map_peek_elem(value, from_syscall) : -1;
}

int bpftime_shm::bpf_map_get_next_key(int fd, const void *key, void *next_key,
				      bool from_syscall) const
{
	auto *handler = try_get_map_handler(fd);
	return handler ?
		       handler->bpf_map_get_next_key(key, next_key,
						     from_syscall) :
		       -1;
}

// -1 when the name fits inline; otherwise a pool slot or negative errno.
int bpftime_shm::reserve_long_name(const char *name, std::size_t inline_cap)
{
	return shm_name_length(name) < inline_cap ? -1 :
		manager->store_long_name(name);
}

#ifdef BPFTIME_ENABLE_ROCM_ATTACH
int bpftime_shm::add_rocm_attach(std::optional<int> fd, const char *func_name,
				 bool retprobe)
{
	std::string attach_string =
		std::string("rocm:") + (retprobe ? "exit:" : "entry:") +
		func_name;
	int long_name_idx =
		reserve_long_name(attach_string.c_str(),
				  BPFTIME_ATTACH_ARG_LEN);
	if (long_name_idx < -1)
		return long_name_idx;
	int rc = install_new_handler(fd.value_or(-1), [&](int slot) {
		SPDLOG_INFO(
			"Set fd {} to rocm attach (custom attach), func_name={}, ret_probe={}",
			slot, func_name, retprobe);
		return manager->set_handler(
			slot,
			bpftime::bpf_perf_event_handler(
				1018, attach_string.c_str(), segment,
				long_name_idx),
			segment);
	});
	if (rc < 0)
		manager->release_long_name(long_name_idx);
	return rc;
}
#endif
int bpftime_shm::add_kprobe(std::optional<int> fd, const char *func_name,
			    uint64_t addr, bool retprobe, size_t ref_ctr_off)
{
	int long_name_idx =
		reserve_long_name(func_name, BPFTIME_FUNC_NAME_LEN);
	if (long_name_idx < -1)
		return long_name_idx;
	int rc = install_new_handler(fd.value_or(-1), [&](int slot) {
		SPDLOG_DEBUG(
			"Set fd {} to kprobe, func_name={},addr={:x},retprobe={},ref_ctr_off={}",
			slot, func_name, addr, retprobe, ref_ctr_off);
		return manager->set_handler(
			slot,
			bpftime::bpf_perf_event_handler(retprobe, addr,
							func_name, ref_ctr_off,
							segment,
							long_name_idx),
			segment);
	});
	if (rc < 0)
		manager->release_long_name(long_name_idx);
	return rc;
}
int bpftime_shm::add_uprobe(int fd, int pid, const char *name, uint64_t offset,
			    bool retprobe, size_t ref_ctr_off)
{
	if (shm_name_length(name) >= BPFTIME_MODULE_NAME_LEN)
		return -ENAMETOOLONG;
	// if fd is negative, we need to create a new fd for allocating
	return install_new_handler(fd, [&](int slot) {
		SPDLOG_DEBUG("Set fd {} to uprobe, pid={}, name={}, offset={}",
			     slot, pid, name, offset);
		return manager->set_handler(
			slot,
			bpftime::bpf_perf_event_handler{ retprobe, offset, pid,
							 name, ref_ctr_off,
							 segment },
			segment);
	});
}

int bpftime_shm::add_uprobe_override(int fd, int pid, const char *name,
				     uint64_t offset, bool is_replace)
{
	if (shm_name_length(name) >= BPFTIME_MODULE_NAME_LEN)
		return -ENAMETOOLONG;
	// if fd is negative, we need to create a new fd for allocating
	return install_new_handler(fd, [&](int slot) {
		SPDLOG_DEBUG("Set fd {} to ureplace, pid={}, name={}, offset={}",
			     slot, pid, name, offset);
		if (is_replace) {
			return manager->set_handler(
				slot,
				bpf_perf_event_handler(
					bpf_event_type::BPF_TYPE_UREPLACE,
					offset, pid, name, segment, true),
				segment);
		}
		return manager->set_handler(
			slot,
			bpf_perf_event_handler(
				bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE,
				offset, pid, name, segment, true),
			segment);
	});
}

int bpftime_shm::add_tracepoint(int fd, int pid, int32_t tracepoint_id)
{
	return install_new_handler(fd, [&](int slot) {
		return manager->set_handler(
			slot,
			bpftime::bpf_perf_event_handler(pid, tracepoint_id,
							segment),
			segment);
	});
}

int bpftime_shm::add_software_perf_event(int cpu, int32_t sample_type,
					 int64_t config)
{
	return add_software_perf_event(-1, cpu, sample_type, config);
}

int bpftime_shm::add_software_perf_event(int fd, int cpu, int32_t sample_type,
					 int64_t config)
{
	return install_new_handler(fd, [&](int slot) {
		return manager->set_handler(
			slot,
			bpftime::bpf_perf_event_handler(cpu, sample_type,
							config, segment),
			segment);
	});
}

int bpftime_shm::configure_software_perf_event(int fd,
					       uint64_t sample_period_or_freq,
					       bool is_freq, int target_pid,
					       bool initially_enabled)
{
	if (!manager || !is_software_perf_event_handler_fd(fd))
		return -EINVAL;
	auto *handler =
		std::get_if<bpf_perf_event_handler>(&manager->get_handler(fd));
	auto *sw = handler ? handler->try_get_software_perf_data() : nullptr;
	if (!sw)
		return -EINVAL;
	sw->sample_period_or_freq = sample_period_or_freq;
	sw->is_freq = is_freq;
	sw->target_pid = target_pid;
	if (initially_enabled)
		handler->enable();
	else
		handler->disable();
	return 0;
}

int bpftime_shm::attach_perf_to_bpf(int fd, int perf_fd, int bpf_fd,
				    std::optional<uint64_t> cookie)
{
	if (!is_perf_fd(perf_fd)) {
		SPDLOG_ERROR("Fd {} is not a perf fd", perf_fd);
		return -ENOENT;
	}
	if (!is_prog_fd(bpf_fd)) {
		SPDLOG_ERROR("Fd {} is not a prog fd", bpf_fd);
		return -ENOENT;
	}
	SPDLOG_DEBUG("Attaching prog fd {} to perf fd {}, cookie={}",
		     bpf_fd, perf_fd, cookie.has_value());
	return install_new_handler(fd, [&](int slot) {
		return manager->set_handler(slot,
					    bpf_link_handler(bpf_fd, perf_fd,
							     cookie),
					    segment);
	});
}

int bpftime_shm::perf_event_enable(int fd) const
{
	if (!is_perf_fd(fd)) {
		errno = ENOENT;
		return -1;
	}
	auto *handler = std::get_if<bpftime::bpf_perf_event_handler>(
		&manager->get_handler(fd));
	return handler ? handler->enable() : -1;
}

int bpftime_shm::perf_event_disable(int fd) const
{
	if (!is_perf_fd(fd)) {
		errno = ENOENT;
		return -1;
	}
	auto *handler = std::get_if<bpftime::bpf_perf_event_handler>(
		&manager->get_handler(fd));
	return handler ? handler->disable() : -1;
}

const handler_variant &bpftime_shm::get_handler(int fd) const
{
	return manager->get_handler(fd);
}
software_perf_event_data *
bpftime_shm::try_get_software_perf_data(int fd) const
{
	if (!is_software_perf_event_handler_fd(fd))
		return nullptr;
	const auto *handler =
		std::get_if<bpf_perf_event_handler>(&manager->get_handler(fd));
	return handler ? handler->try_get_software_perf_data() : nullptr;
}

const bpf_map_handler *
bpftime_shm::find_map_handler(int fd, bpf_map_type type) const
{
	if (!is_map_fd(fd))
		return nullptr;
	const auto *h = std::get_if<bpf_map_handler>(&manager->get_handler(fd));
	return (h && h->type == type) ? h : nullptr;
}

bool bpftime_shm::is_stack_trace_map_fd(int fd) const
{
	return find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_STACK_TRACE) != nullptr;
}
std::optional<stack_trace_map_impl *>
bpftime_shm::try_get_stack_trace_impl(int fd) const
{
	if (auto *h = find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_STACK_TRACE))
		return h->try_get_stack_trace_map_impl();
	SPDLOG_ERROR("Expected fd {} to be an stack trace map fd", fd);
	return {};
}

bool bpftime_shm::is_map_fd(int fd) const
{
	return manager != nullptr && fd >= 0 &&
	       (std::size_t)fd < manager->size() &&
	       std::holds_alternative<bpftime::bpf_map_handler>(
		       manager->get_handler(fd));
}
bool bpftime_shm::is_ringbuf_map_fd(int fd) const
{
	return find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_RINGBUF) != nullptr;
}
bool bpftime_shm::is_shared_perf_event_array_map_fd(int fd) const
{
	return find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY) != nullptr;
}
bool bpftime_shm::is_array_map_fd(int fd) const
{
	return find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_ARRAY) != nullptr;
}
bool bpftime_shm::is_prog_array_map_fd(int fd) const
{
	return find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY) != nullptr;
}
std::optional<ringbuf_map_impl *>
bpftime_shm::try_get_ringbuf_map_impl(int fd) const
{
	if (auto *h = find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_RINGBUF))
		return h->try_get_ringbuf_map_impl();
	SPDLOG_ERROR("Expected fd {} to be an ringbuf map fd", fd);
	return {};
}
std::optional<array_map_impl *>
bpftime_shm::try_get_array_map_impl(int fd) const
{
	if (auto *h = find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_ARRAY))
		return h->try_get_array_map_impl();
	SPDLOG_ERROR("Expected fd {} to be an array map fd", fd);
	return {};
}
bool bpftime_shm::is_prog_fd(int fd) const
{
	if (manager == nullptr || fd < 0 ||
	    (std::size_t)fd >= manager->size()) {
		return false;
	}
	const auto &handler = manager->get_handler(fd);
	return std::holds_alternative<bpftime::bpf_prog_handler>(handler);
}

// Derive program-held map references from the LDDW pseudo map instructions
// (BPF_LD|BPF_IMM|BPF_DW opcode 0x18, src BPF_PSEUDO_MAP_FD=1 or
// BPF_PSEUDO_MAP_VALUE=2, map fd in imm) already persisted in each loaded
// program's shm instruction stream. Only called inside the syscall server
// from syscall_context::handle_close().
bool bpftime_shm::is_map_referenced_by_prog(int fd) const
{
	if (manager == nullptr || !is_map_fd(fd))
		return false;
	constexpr std::uint8_t lddw_opcode = 0x18;
	for (std::size_t i = 0, n = manager->size(); i < n; i++) {
		if (!manager->is_allocated((int)i))
			continue;
		const auto *prog = std::get_if<bpftime::bpf_prog_handler>(
			&manager->get_handler((int)i));
		if (prog == nullptr)
			continue;
		for (std::size_t j = 0; j < prog->insns.size();) {
			auto insn = prog->insns[j++];
			if (insn.code != lddw_opcode)
				continue;
			if ((insn.src_reg == 1 || insn.src_reg == 2) &&
			    insn.imm == fd)
				return true;
			j++; // LDDW occupies a second slot
		}
	}
	return false;
}

bool bpftime_shm::is_perf_fd(int fd) const
{
	if (manager == nullptr || fd < 0 ||
	    (std::size_t)fd >= manager->size()) {
		return false;
	}
	const auto &handler = manager->get_handler(fd);
	return std::holds_alternative<bpftime::bpf_perf_event_handler>(handler);
}

int bpftime_shm::allocate_unused_slot()
{
	if (!manager)
		return -1;
	// Syscall-server mode: the kernel chooses the number while reserving
	// a real descriptor, so automatic allocation can never hand it to
	// another host fd. Explicit dup2/dup3 replacement and syscalls that
	// bypass the server follow normal OS fd replacement semantics. A slot
	// another process still occupies in the shared table is skipped by
	// raising the reservation floor and trying again.
	if (handle_fd_reserve != nullptr) {
		int min_fd = 3;
		for (;;) {
			int fd = handle_fd_reserve(min_fd);
			if (fd < 0)
				return -1;
			if (static_cast<std::size_t>(fd) >= manager->size()) {
				handle_fd_release(fd);
				SPDLOG_ERROR(
					"No free handler slot in shared memory");
				return -ENOSPC;
			}
			if (!manager->is_allocated(fd))
				return fd;
			handle_fd_release(fd);
			min_fd = fd + 1;
		}
	}
	// Standalone mode: a pure shared-memory index, high end downward and
	// never 0..2, without touching the OS descriptor table. A local epoll
	// occupies no handler-table slot, so skip its numbers through the
	// optional weak predicate when the epoll companion is linked.
	for (std::size_t i = manager->size(); i-- > 3;) {
		int slot = static_cast<int>(i);
		if (manager->is_allocated(slot))
			continue;
#ifdef BPFTIME_HAS_WEAK_EPOLL_PREDICATE
		if (bpftime_is_epoll_handler != nullptr &&
		    bpftime_is_epoll_handler(slot))
			continue;
#endif
		return slot;
	}
	SPDLOG_ERROR("No free handler slot in shared memory");
	return -ENOSPC;
}

void bpftime_shm::release_unused_slot(int fd)
{
	if (handle_fd_release != nullptr)
		handle_fd_release(fd);
}

// handle bpf commands to load a bpf program
int bpftime_shm::add_bpf_prog(int fd, const ebpf_inst *insn, size_t insn_cnt,
			      const char *prog_name, int prog_type)
{
	if (shm_name_length(prog_name) >= BPFTIME_HANDLER_NAME_LEN)
		return -ENAMETOOLONG;
	// if fd is negative, we need to create a new fd for allocating
	return install_new_handler(fd, [&](int slot) {
		SPDLOG_DEBUG(
			"Set handler fd {} to bpf_prog_handler, name {}, prog_type {}, insn_cnt {}",
			slot, prog_name, prog_type, insn_cnt);
		return manager->set_handler(
			slot,
			bpftime::bpf_prog_handler(segment, insn, insn_cnt,
						  prog_name, prog_type),
			segment);
	});
}

// add a bpf link fd
int bpftime_shm::add_bpf_link(int fd, struct bpf_link_create_args *args)
{
	if (!args) {
		errno = EINVAL;
		return -1;
	}
	// Validate before allocating a slot so error paths never reserve a
	// handler that the caller cannot use.
	if (!is_prog_fd(args->prog_fd)) {
		errno = EBADF;
		return -1;
	}
	// For perf-event links (uprobe/kprobe/tracepoint) the target must be a
	// valid perf-event handler fd, matching the kernel's BPF_LINK_CREATE
	// validation. Without this a stale/non-perf target_fd would be silently
	// accepted.
	if (args->attach_type == BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE &&
	    !is_perf_event_handler_fd(args->target_fd)) {
		// libbpf and cilium/ebpf probe perf-link support with
		// target_fd=-1 and target_fd=0 respectively; both expect
		// EBADF, so those expected probes stay at debug level.
		if (args->target_fd == static_cast<uint32_t>(-1) ||
		    args->target_fd == 0) {
			SPDLOG_DEBUG(
				"add_bpf_link: rejecting expected perf-link probe with target_fd {}",
				static_cast<int>(args->target_fd));
		} else {
			SPDLOG_ERROR(
				"add_bpf_link: target_fd {} is not a perf-event handler for BPF_PERF_EVENT link",
				static_cast<int>(args->target_fd));
		}
		errno = EBADF;
		return -1;
	}
	return install_new_handler(fd, [&](int slot) {
		return manager->set_handler(slot,
					    bpftime::bpf_link_handler(*args),
					    segment);
	});
}

void bpftime_shm::close_fd(int fd)
{
	if (manager)
		manager->clear_id_at(fd, segment);
	// In syscall-server mode this closes the real descriptor backing
	// the slot; standalone it is a no-op.
	if (handle_fd_release != nullptr)
		handle_fd_release(fd);
}

bool bpftime_shm::is_exist_fake_fd(int fd) const
{
	if (manager == nullptr || fd < 0 ||
	    (std::size_t)fd >= manager->size()) {
		return false;
	}
	return manager->is_allocated(fd);
}

void bpftime_shm::init_async_tail_call(bool find_or_create)
{
	const auto &cfg = get_runtime_config();
	if (!vcpu_locks || cfg.async_tail_call_rules[0] == '\0')
		return;
	bpftime_async_tail_call_ring::rule tmp[bpftime_async_tail_call_ring::MAX_RULES];
	if (bpftime_async_tail_call_ring::parse_rules(
		    cfg.async_tail_call_rules, tmp,
		    bpftime_async_tail_call_ring::MAX_RULES) == 0)
		return;
	uint32_t cap = 16;
	while ((cap << 1) <= std::min(cfg.async_tail_call_queue_size,
				      bpftime_async_tail_call_ring::MAX_CAPACITY))
		cap <<= 1;
	async_tail_call_ring =
		find_or_create ?
			shm_find_or_construct<bpftime_async_tail_call_ring>(
				segment, "bpftime_async_tail_call_ring",
				segment, vcpu_locks->ncpu, cap,
				cfg.async_tail_call_stack_size,
				cfg.async_tail_call_rules) :
			shm_construct<bpftime_async_tail_call_ring>(
				segment, "bpftime_async_tail_call_ring",
				segment, vcpu_locks->ncpu, cap,
				cfg.async_tail_call_stack_size,
				cfg.async_tail_call_rules);
	SPDLOG_INFO("Async exec enabled: rules='{}' ({}), queue={}, stack={}B, real_ncpu={}",
		    cfg.async_tail_call_rules, async_tail_call_ring->rule_count,
		    async_tail_call_ring->capacity,
		    async_tail_call_ring->max_stack_bytes, vcpu_locks->ncpu);
}

uint8_t bpftime_shm::compute_prog_async_flags(
	const bpftime_prog &prog) const noexcept
{
	if (!manager || !async_tail_call_ring)
		return 0;
	const size_t n = manager->size();
	const int self_fd = prog.get_prog_fd();
	if (self_fd < 0 || static_cast<size_t>(self_fd) >= n ||
	    !manager->is_allocated(self_fd))
		return 0;
	const auto *self_h =
		std::get_if<bpf_prog_handler>(&manager->get_handler(self_fd));
	if (self_h == nullptr)
		return 0;
	const uint8_t bits = prog.get_async_audit_bits();
	const bool self_ok = (bits & ASYNC_AUDIT_ELIGIBLE) != 0;
	bool chain_ok = true, has_tc_match = false;
	if (bits & ASYNC_AUDIT_TAIL_CALL) {
		int wl[16];
		size_t head = 0, tail = 0;
		auto scan_insns = [&](const ebpf_inst *ins, size_t cnt) {
			for (size_t k = 0; k < cnt; ++k) {
				if (ins[k].code != 0x18)
					continue;
				const int fd = ins[k].src_reg == 1 ? ins[k].imm : -1;
				++k;
				if (fd < 0 || static_cast<size_t>(fd) >= n ||
				    !manager->is_allocated(fd))
					continue;
				const auto &h = manager->get_handler(fd);
				const auto *mh = std::get_if<bpf_map_handler>(&h);
				if (mh == nullptr || !mh->try_get_prog_array_impl())
					continue;
				bool seen = false;
				for (size_t i = 0; i < tail; ++i)
					seen |= (wl[i] == fd);
				if (!seen) {
					if (tail < 16)
						wl[tail++] = fd;
					else
						chain_ok = false;
				}
			}
		};
		scan_insns(self_h->insns.data(), self_h->insns.size());
		if (tail == 0)
			chain_ok = false;
		while (head < tail && chain_ok) {
			auto *map_h = std::get_if<bpf_map_handler>(
				&manager->get_handler(wl[head++]));
			const auto *pa =
				map_h ? map_h->try_get_prog_array_impl() :
					nullptr;
			if (!pa)
				continue;
			for (size_t idx = 0; idx < pa->prog_entry_count();
			     ++idx) {
				const int32_t e = pa->prog_entry_at(idx);
				if (e == array_map_impl::INVALID_ENTRY)
					continue;
				const int pfd =
					array_map_impl::is_userspace_prog_fd_entry(e) ?
						array_map_impl::decode_userspace_prog_fd(e) :
						-1;
				if (pfd < 0 || static_cast<size_t>(pfd) >= n ||
				    !manager->is_allocated(pfd)) {
					chain_ok = false;
					break;
				}
				const auto *ph = std::get_if<bpf_prog_handler>(
					&manager->get_handler(pfd));
				if (ph == nullptr) {
					chain_ok = false;
					break;
				}
				const uint8_t eb = bpftime_audit_async_insns(
					ph->insns.data(), ph->insns.size());
				if (!(eb & ASYNC_AUDIT_ELIGIBLE)) {
					chain_ok = false;
					break;
				}
				if (async_tail_call_ring->match_rule_mask(
					    ph->name, static_cast<int32_t>(idx)) != 0)
					has_tc_match = true;
				if (eb & ASYNC_AUDIT_TAIL_CALL)
					scan_insns(ph->insns.data(), ph->insns.size());
			}
		}
	}
	uint8_t flags = (self_ok && chain_ok ? ASYNC_FLAG_CHAIN_OK : 0) |
			(chain_ok && has_tc_match ? ASYNC_FLAG_TAIL_CALL : 0);
	if ((flags & ASYNC_FLAG_CHAIN_OK) &&
	    async_tail_call_ring->matches_entry(prog.prog_name()))
		flags |= ASYNC_FLAG_ENTRY;
	if ((bits & ASYNC_AUDIT_NEEDS_STACK) &&
	    (self_h->type == bpf_prog_type::BPF_PROG_TYPE_KPROBE ||
	     self_h->type == bpf_prog_type::BPF_PROG_TYPE_PERF_EVENT))
		flags |= ASYNC_FLAG_STACK_SNAP;
	return flags;
}

bpftime_shm::bpftime_shm(const char *shm_name, shm_open_type type)
	: open_type(type)
{
	// Warm the possible-CPU cache once outside BPF hot paths.
	(void)bpftime_possible_cpus();
	// Get the config from env because the shared memory is not initialized
	auto config = construct_runtime_config_from_env();
	size_t memory_size = config.shm_memory_size;
	size_t max_fd_count = config.max_fd_count;
	// Seed the process-local fallback so get_runtime_config() never
	// dereferences an empty optional when no shared config exists.
	local_runtime_config.emplace(config);
	bpftime_set_probe_read_window_config(config);
	if (type == shm_open_type::SHM_OPEN_ONLY) {
		SPDLOG_DEBUG("start: bpftime_shm for client setup");
		// open the shm
		segment = boost::interprocess::managed_shared_memory(
			boost::interprocess::open_only, shm_name);
		// The syscall server constructs these named objects once under
		// exclusive shm_lifecycle_lock, and the agent opens the segment
		// only under LOCK_SH | LOCK_NB, so for the agent the named index
		// is static. find_no_lock reads it without Boost's non-robust
		// segment_manager mutex.
		auto *seg_mgr = segment.get_segment_manager();
		manager = seg_mgr->find_no_lock<bpftime::handler_manager>(
					 bpftime::DEFAULT_GLOBAL_HANDLER_NAME)
				  .first;
		if (manager && !manager->abi_valid()) {
			SPDLOG_ERROR("incompatible shm layout, failing open");
			manager = nullptr;
			return;
		}
		runtime_config =
			seg_mgr->find_no_lock<struct runtime_config>(
				       bpftime::DEFAULT_AGENT_CONFIG_NAME)
				.first;
		injected_pids =
			seg_mgr->find_no_lock<alive_agent_pids>(
				       bpftime::DEFAULT_ALIVE_AGENT_PIDS_NAME)
				.first;
		alive_syscall_server_pids =
			seg_mgr->find_no_lock<alive_syscall_server_pid_set>(
				       bpftime::DEFAULT_ALIVE_SYSCALL_SERVER_PIDS_NAME)
				.first;
		if (injected_pids == nullptr ||
		    alive_syscall_server_pids == nullptr) {
			SPDLOG_WARN(
				"PID bookkeeping objects missing from shared memory; "
				"the segment likely uses an incompatible older layout, "
				"so alive-PID tracking is disabled for this process");
		}
		epoch_state = seg_mgr->find_no_lock<bpftime_global_epoch_state>(
					     "bpftime_global_epoch_state")
				      .first;
		vcpu_locks = seg_mgr->find_no_lock<bpftime_vcpu_locks>(
					    "bpftime_vcpu_locks")
				     .first;
		if (vcpu_locks == nullptr) {
			SPDLOG_WARN(
				"vCPU slots missing from shared memory; the segment "
				"likely uses an older layout, so BPF programs see "
				"the real CPU");
		}
		async_tail_call_ring =
			seg_mgr->find_no_lock<bpftime_async_tail_call_ring>(
				       "bpftime_async_tail_call_ring")
				.first;
		SPDLOG_DEBUG("done: bpftime_shm for client setup");
	} else if (type == shm_open_type::SHM_CREATE_OR_OPEN ||
		   type == shm_open_type::SHM_CREATE_ONLY) {
		SPDLOG_DEBUG(
			"start: bpftime_shm for create or open setup for memory size {}",
			memory_size);
		if (type == shm_open_type::SHM_CREATE_ONLY) {
			segment = boost::interprocess::managed_shared_memory(
				boost::interprocess::create_only, shm_name,
				memory_size << 20);
		} else {
			segment = boost::interprocess::managed_shared_memory(
				boost::interprocess::open_or_create, shm_name,
				memory_size << 20);
		}

		manager = shm_find_or_construct<bpftime::handler_manager>(
			segment, bpftime::DEFAULT_GLOBAL_HANDLER_NAME, segment,
			max_fd_count);
		SPDLOG_DEBUG("done: bpftime_shm for server setup: manager");

		runtime_config = shm_find_or_construct<struct runtime_config>(
			segment, bpftime::DEFAULT_AGENT_CONFIG_NAME, config);

		injected_pids = shm_find_or_construct<alive_agent_pids>(
			segment, bpftime::DEFAULT_ALIVE_AGENT_PIDS_NAME);
		alive_syscall_server_pids =
			shm_find_or_construct<alive_syscall_server_pid_set>(
				segment,
				bpftime::DEFAULT_ALIVE_SYSCALL_SERVER_PIDS_NAME);
		epoch_state =
			shm_find_or_construct<bpftime_global_epoch_state>(
				segment, "bpftime_global_epoch_state");
		vcpu_locks = shm_find_or_construct<bpftime_vcpu_locks>(
			segment, "bpftime_vcpu_locks");
		init_async_tail_call(true);
		SPDLOG_DEBUG("done: bpftime_shm for open_or_create setup");
	} else if (type == shm_open_type::SHM_REMOVE_AND_CREATE) {
		SPDLOG_DEBUG(
			"start: bpftime_shm for server setup for memory size {}",
			memory_size);
		boost::interprocess::shared_memory_object::remove(shm_name);
		// create the shm
		SPDLOG_DEBUG(
			"done: bpftime_shm for server setup: remove installed segment");
		segment = boost::interprocess::managed_shared_memory(
			boost::interprocess::create_only,
			// Allocate 20M bytes of memory by default
			shm_name, memory_size << 20);
		SPDLOG_DEBUG("done: bpftime_shm for server setup: segment");

		manager = shm_construct<bpftime::handler_manager>(
			segment, bpftime::DEFAULT_GLOBAL_HANDLER_NAME, segment,
			max_fd_count);
		SPDLOG_DEBUG("done: bpftime_shm for server setup: manager");

		runtime_config = shm_construct<struct runtime_config>(
			segment, bpftime::DEFAULT_AGENT_CONFIG_NAME, config);
		SPDLOG_DEBUG(
			"done: bpftime_shm for server setup: runtime_config");

		injected_pids = shm_construct<alive_agent_pids>(
			segment, bpftime::DEFAULT_ALIVE_AGENT_PIDS_NAME);
		alive_syscall_server_pids =
			shm_construct<alive_syscall_server_pid_set>(
				segment,
				bpftime::DEFAULT_ALIVE_SYSCALL_SERVER_PIDS_NAME);
		epoch_state = shm_construct<bpftime_global_epoch_state>(
			segment, "bpftime_global_epoch_state");
		vcpu_locks = shm_construct<bpftime_vcpu_locks>(
			segment, "bpftime_vcpu_locks");
		init_async_tail_call(false);
		SPDLOG_DEBUG("done: bpftime_shm for server setup.");
	} else if (type == shm_open_type::SHM_NO_CREATE) {
		// not create any shm
		SPDLOG_WARN(
			"NOT creating global shm. This is only for testing purpose.");
		return;
	}
	// Best-effort map of the session's flat POSIX data segment. The segment
	// is created lazily on the first ring/perf buffer allocation, so a
	// session that never creates one leaves no extra /dev/shm file. A miss
	// here is retried from the cold attach scan and from every allocator.
	(void)flat_shm_attach(shm_name, 0, true, nullptr);
	shm_generation =
		next_shm_generation.fetch_add(1, std::memory_order_relaxed) + 1;
	bpftime_set_probe_read_window_config(get_runtime_config());
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	if (open_type == shm_open_type::SHM_OPEN_ONLY) {
		// Register the whole shm segment for device mapping: map values
		// returned by host-side lookups live in this segment and need a
		// device-visible alias. The helper mailbox is per-process pinned
		// memory owned by CUDAContext, not part of the segment.
		register_cuda_host_memory();
	}
#endif

}

int bpftime_shm::report_shm_exhaustion(int fd)
{
	// Slot rollback for map_init() exhaustion happens inside
	// handler_manager::set_handler() where slot ownership is known.
	// Construction-time failures never touch the slot, so do not call
	// clear_id_at() here (which could destroy an existing handler at fd).
	SPDLOG_ERROR("bpftime shared memory exhausted while creating a "
		     "handler at fd {}: increase BPFTIME_SHM_MEMORY_MB "
		     "before starting the syscall server (the segment "
		     "cannot grow while other processes have it mapped), "
		     "then retry",
		     fd);
	return -ENOMEM;
}

std::uint64_t bpftime_shm::read_epoch_seq() const noexcept
{
	if (!epoch_state)
		return BPFTIME_EPOCH_SEQ_MISSING;
	return __atomic_load_n(&epoch_state->epoch_seq, __ATOMIC_ACQUIRE);
}

std::uint64_t bpftime_shm::begin_new_session()
{
	if (!epoch_state) {
		SPDLOG_WARN("begin_new_session: epoch_state missing");
		reset_server_state();
		return 0;
	}
	// Advance session counter before clearing handlers so lock-free readers
	// (such as dlopen attach pre-checks) immediately observe a session change;
	// shm_lifecycle_lock serializes full initialization and handler attach.
	std::uint64_t seq =
		__atomic_add_fetch(&epoch_state->epoch_seq, 1, __ATOMIC_ACQ_REL);
	reset_server_state();
	return seq;
}

bpftime_shm::bpftime_shm(bpftime::shm_open_type type)
	: bpftime_shm(bpftime::get_global_shm_name(), type)
{
	SPDLOG_INFO("Global shm constructed. shm_open_type {} for {}",
		    (int)type, bpftime::get_global_shm_name());
}
int bpftime_shm::translate_shared_map_type_to_kernel_map_type(int type)
{
	if (type ==
	    (int)bpf_map_type::BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP) {
		return (int)bpf_map_type::BPF_MAP_TYPE_ARRAY;
	} else {
		return type;
	}
}
int bpftime_shm::add_bpf_map(int fd, const char *name,
			     bpftime::bpf_map_attr attr)
{
	if (shm_name_length(name) >= BPFTIME_HANDLER_NAME_LEN)
		return -ENAMETOOLONG;
	// if fd is negative, we need to create a new fd for allocating
	if (!manager)
		return -1;
	return install_new_handler(fd, [&](int slot) {
#ifdef ENABLE_BPFTIME_VERIFIER
		auto helpers = verifier::get_map_descriptors();
		helpers[slot] = verifier::BpftimeMapDescriptor{
			.original_fd = slot,
			.type = static_cast<uint32_t>(attr.type),
			.key_size = attr.key_size,
			.value_size = attr.value_size,
			.max_entries = attr.max_ents,
			.inner_map_fd = static_cast<unsigned int>(-1)
		};
		verifier::set_map_descriptors(helpers);
#endif
		if (!std::holds_alternative<unused_handler>(
			    manager->get_handler(slot))) {
			SPDLOG_DEBUG(
				"Creating map handler at {}, which must destroy the existing handler");
			manager->clear_id_at(slot, segment);
		}
		return manager->set_handler(
			slot, bpftime::bpf_map_handler(slot, name, segment,
						       attr),
			segment);
	});
}

int bpftime_shm::dup_bpf_map(int oldfd, int newfd)
{
	// dup3(oldfd, oldfd, ...) must fail with EINVAL (dup3(2)); a
	// negative newfd allocates a fresh slot and never collides.
	if (newfd >= 0 && oldfd == newfd) {
		errno = EINVAL;
		return -1;
	}
	if (!is_map_fd(oldfd)) {
		SPDLOG_ERROR("Expected {} to be a map fd", oldfd);
		errno = EBADF;
		return -1;
	}
	if (newfd < 0) {
		// Release the fresh slot's claim if the dup fails below.
		if ((newfd = allocate_unused_slot()) < 0)
			return newfd;
		const int rc = dup_bpf_map(oldfd, newfd);
		if (rc < 0)
			release_unused_slot(newfd);
		return rc;
	}
	if (!manager) {
		return -1;
	}
#ifdef ENABLE_BPFTIME_VERIFIER
	// libbpf creates a map and then dup3()s it onto a reserved fd; the
	// program refers to the new fd, so the verifier must know it too.
	{
		auto descriptors = verifier::get_map_descriptors();
		if (auto itr = descriptors.find(oldfd);
		    itr != descriptors.end()) {
			auto descriptor = itr->second;
			descriptor.original_fd = newfd;
			descriptors[newfd] = descriptor;
			verifier::set_map_descriptors(descriptors);
		}
	}
#endif

	auto *handler_ptr =
		std::get_if<bpftime::bpf_map_handler>(&manager->get_handler(oldfd));
	if (!handler_ptr)
		return -1;
	auto &handler = *handler_ptr;
	// A dup(2)'d fd references the same underlying map and keeps the source
	// name on the sharing path. A "dup_" prefix that would overflow the
	// inline buffer falls back to that name instead of being rejected.
	std::string fallback_name = std::string("dup_") + handler.name;
	if (shm_name_length(fallback_name.c_str()) >= BPFTIME_HANDLER_NAME_LEN)
		fallback_name = handler.name;
	// Destroy old handler
	auto &old_handler = manager->get_handler(newfd);
	if (!std::holds_alternative<unused_handler>(old_handler)) {
		SPDLOG_DEBUG("Dup to fd {}, destroying old handler", newfd);

		manager->clear_id_at(newfd, segment);
	}

	if (handler.can_share_map_impl()) {
		bpftime::bpf_map_handler dup_handler(newfd, handler.name,
						     segment, handler.attr);
		dup_handler.share_map_impl_from(handler);
		handler.inc_map_refcount();
		return set_handler_or_enomem(newfd, [&]() {
			return manager->set_handler(newfd, std::move(dup_handler),
						    segment);
		});
	}

	// Fallback: create an independent map if the source map doesn't support
	// sharing (e.g. legacy shm objects).
	return set_handler_or_enomem(newfd, [&]() {
		return manager->set_handler(
			newfd,
			bpftime::bpf_map_handler(newfd, fallback_name.c_str(),
						 segment, handler.attr),
			segment);
	});
}

const handler_manager *bpftime_shm::get_manager() const
{
	return manager;
}

bool bpftime_shm::is_perf_event_handler_fd(int fd) const
{
	if (manager == nullptr || fd < 0 ||
	    (std::size_t)fd >= manager->size()) {
		return false;
	}
	auto &handler = get_handler(fd);
	return std::holds_alternative<bpf_perf_event_handler>(handler);
}

bool bpftime_shm::is_software_perf_event_handler_fd(int fd) const
{
	if (!is_perf_event_handler_fd(fd))
		return false;
	const auto *hd = std::get_if<bpf_perf_event_handler>(&get_handler(fd));
	return hd && hd->type == (int)bpf_event_type::PERF_TYPE_SOFTWARE;
}

// local agent config can be used for test or local process

void bpftime_shm::set_runtime_config(struct runtime_config &&config)
{
	bpftime_set_probe_read_window_config(config);
	if (runtime_config == nullptr) {
		SPDLOG_INFO(
			"global runtime_config is nullptr, set current process config");
		local_runtime_config.emplace(std::move(config));
		return;
	}

	runtime_config->~runtime_config();
	std::construct_at(runtime_config, std::move(config));
}

const struct runtime_config &bpftime_shm::get_runtime_config()
{
	if (runtime_config == nullptr) {
		SPDLOG_DEBUG("use current process config");
		return *local_runtime_config;
	}
	return *runtime_config;
}

const bpftime::runtime_config &bpftime_get_runtime_config()
{
	if (!global_shm_initialized.load(std::memory_order_acquire)) {
		if (!uninitialized_shm_config.has_value())
			uninitialized_shm_config.emplace(
				bpftime::construct_runtime_config_from_env());
		return *uninitialized_shm_config;
	}
	return shm_holder.global_shared_memory.get_runtime_config();
}

void bpftime_set_runtime_config(bpftime::runtime_config &&cfg)
{
	if (!global_shm_initialized.load(std::memory_order_acquire)) {
		uninitialized_shm_config.emplace(std::move(cfg));
		return;
	}
	shm_holder.global_shared_memory.set_runtime_config(std::move(cfg));
}

std::optional<void *>
bpftime_shm::get_software_perf_event_raw_buffer(int fd, size_t buffer_sz,
						int *err_out) const
{
	if (!is_software_perf_event_handler_fd(fd)) {
		SPDLOG_ERROR("Expected {} to be an perf event fd", fd);
		if (err_out)
			*err_out = -EINVAL;
		return nullptr;
	}
	const auto *handler =
		std::get_if<bpf_perf_event_handler>(&get_handler(fd));
	return handler ?
		       handler->try_get_software_perf_data_raw_buffer(buffer_sz,
									err_out) :
		       nullptr;
}
int bpftime_shm::add_custom_perf_event(int type, const char *attach_argument)
{
	int long_name_idx =
		reserve_long_name(attach_argument, BPFTIME_ATTACH_ARG_LEN);
	if (long_name_idx < -1)
		return long_name_idx;
	int rc = install_new_handler(-1, [&](int slot) {
		return manager->set_handler(
			slot,
			bpf_perf_event_handler(type, attach_argument, segment,
					       long_name_idx),
			segment);
	});
	if (rc < 0) {
		manager->release_long_name(long_name_idx);
		return rc;
	}
	return rc;
}
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
bool bpftime_shm::register_cuda_host_memory()
{
	if (open_type != shm_open_type::SHM_OPEN_ONLY) {
		SPDLOG_WARN("Only agent side can register cuda host memory");
		return false;
	}

	const auto prefault_range = [](void *addr, std::size_t size) {
		constexpr std::size_t kPageSize = 4096;
		volatile unsigned char sink = 0;
		auto *p = static_cast<volatile unsigned char *>(addr);
		for (std::size_t i = 0; i < size; i += kPageSize) {
			sink ^= p[i];
		}
	};

	// Ensure we can map host memory into device address space
	cudaError_t flag_err = cudaSetDeviceFlags(cudaDeviceMapHost);
	if (flag_err != cudaSuccess &&
	    flag_err != cudaErrorSetOnActiveProcess) {
		SPDLOG_WARN("cudaSetDeviceFlags(cudaDeviceMapHost) failed: {}",
			    cudaGetErrorString(flag_err));
	}
	if (flag_err == cudaErrorSetOnActiveProcess) {
		// Clear the sticky error
		cudaGetLastError();
	}

	// 1. Get the base address and size of the Boost.Interprocess segment
	void *base_addr = segment.get_address(); // Starting address
	std::size_t seg_size = segment.get_size(); // Total bytes in segment
	prefault_range(base_addr, seg_size);

	// 2. Register with CUDA
	cudaError_t err = cudaHostRegister(
		base_addr, seg_size,
		cudaHostRegisterMapped | cudaHostRegisterPortable);
	if (err != cudaSuccess) {
		SPDLOG_ERROR("cudaHostRegister() failed: {}",
			     cudaGetErrorString(err));
		return false;
	}

	SPDLOG_INFO("Registered shared memory with CUDA: addr={} size={}",
		    base_addr, seg_size);
	cuda_host_memory_registered = true;
	return true;
}

uintptr_t bpftime_shm::get_cuda_segment_device_base()
{
	if (cuda_segment_device_base.has_value())
		return *cuda_segment_device_base;

	uintptr_t result = 0;
	if (cuda_host_memory_registered && segment.get_address() != nullptr) {
		void *device_ptr = nullptr;
		cudaError_t err = cudaHostGetDevicePointer(
			&device_ptr, segment.get_address(), 0);
		if (err == cudaSuccess) {
			result = reinterpret_cast<uintptr_t>(device_ptr);
		} else {
			cudaGetLastError();
			SPDLOG_WARN(
				"cudaHostGetDevicePointer() for shm segment failed: {}",
				cudaGetErrorString(err));
		}
	}
	cuda_segment_device_base = result;
	return result;
}
#endif
bpftime::bpftime_shm::~bpftime_shm()
{
	// Late host closes (including logger files) use native syscalls after
	// the fake kernel's shared memory is released.
	set_enable_mock(false);
	// The segment goes away with this object; clear every segment-backed
	// pointer so a destroyed union member never leaves dangling addresses.
	local_runtime_config.reset();
	shm_generation = 0;
	manager = nullptr;
	runtime_config = nullptr;
	injected_pids = nullptr;
	alive_syscall_server_pids = nullptr;
	epoch_state = nullptr;
	vcpu_locks = nullptr;
	async_tail_call_ring = nullptr;
	if (open_type == shm_open_type::SHM_NO_CREATE) {
		return; // Nothing to do
	}

	void *base_addr = segment.get_address();
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	if (!cuda_host_memory_registered) {
		return;
	}
	cuda_host_memory_registered = false;
	cudaError_t err = cudaHostUnregister(base_addr);
	// Use fprintf here to avoid spdlog de-initialized issues
	if (err != cudaSuccess) {
		// Suppress noisy teardown errors which are benign during
		// shutdown
		if (err == cudaErrorCudartUnloading ||
		    err == cudaErrorInvalidValue ||
		    err == cudaErrorInsufficientDriver) {
			return;
		}
		fprintf(stderr, "cudaHostUnregister() failed: %s\n",
			cudaGetErrorString(err));
		return;
	}
	fprintf(stderr, "bpftime_shm: Unregistered host memory from CUDA\n");
#endif
}

bool bpftime_shm::add_pid_into_alive_agent_set(int pid)
{
	if (injected_pids == nullptr) {
		return true;
	}
	return injected_pids->insert(pid);
}
bool bpftime_shm::remove_pid_from_alive_agent_set(int pid)
{
	if (injected_pids == nullptr) {
		return true;
	}
	injected_pids->remove(pid);
	return true;
}
bool bpftime_shm::iterate_all_pids_in_alive_agent_set(
	std::function<void(int)> &&cb)
{
	if (injected_pids == nullptr) {
		return true;
	}
	injected_pids->iterate(cb);
	return true;
}

bool bpftime_shm::add_pid_into_alive_syscall_server_set(int pid)
{
	if (alive_syscall_server_pids == nullptr) {
		return true;
	}
	return alive_syscall_server_pids->insert(pid);
}

bool bpftime_shm::remove_pid_from_alive_syscall_server_set(int pid)
{
	if (alive_syscall_server_pids == nullptr) {
		return true;
	}
	alive_syscall_server_pids->remove(pid);
	return true;
}

bool bpftime_shm::iterate_all_pids_in_alive_syscall_server_set(
	std::function<void(int)> &&cb)
{
	if (alive_syscall_server_pids == nullptr) {
		return true;
	}
	alive_syscall_server_pids->iterate(cb);
	return true;
}

void bpftime_shm::reset_server_state()
{
	shm_generation =
		next_shm_generation.fetch_add(1, std::memory_order_relaxed) + 1;
	if (manager == nullptr) {
		return;
	}
	manager->clear_all(segment);
}
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
int bpftime_shm::poll_gpu_ringbuf_map(
	int mapfd, const std::function<void(const void *, uint64_t)> &fn)
{
	if (!is_map_fd(mapfd)) {
		SPDLOG_ERROR("Expected {} to be a mapfd", mapfd);
		return -1;
	}
	auto *map_handler =
		std::get_if<bpf_map_handler>(&manager->get_handler(mapfd));
	auto impl_opt = map_handler ? map_handler->try_get_nv_gpu_ringbuf_map_impl() :
				      std::nullopt;
	if (!impl_opt) {
		SPDLOG_ERROR(
			"Failed to get nv_gpu_ringbuf_map_impl for mapfd {}",
			mapfd);
		return -1;
	}
	auto &impl = *impl_opt;
	return impl->drain_data(fn);
}
#endif
} // namespace bpftime
