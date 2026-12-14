/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_prog.hpp"
#include "bpftime_shm.hpp"
#include "base_attach_impl.hpp"
#include "handler/map_handler.hpp"
#include "handler/memfd_handler.hpp"
#include <ebpf-vm.h>
#include "handler/epoll_handler.hpp"
#include "handler/handler_manager.hpp"
#include "handler/link_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "spdlog/spdlog.h"
#include <bpftime_shm_internal.hpp>
#ifdef ENABLE_BPFTIME_VERIFIER
#include <bpftime-verifier.hpp>
#endif
#include <cerrno>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#if __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/epoll.h>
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
#elif __APPLE__
#include "bpftime_epoll.h"
#endif
#include <unistd.h>
#include <variant>
#include <sys/mman.h>
#include <signal.h>

static bool global_shm_initialized = false;
static std::optional<bpftime::runtime_config> uninitialized_shm_config;

extern "C" void bpftime_initialize_global_shm(bpftime::shm_open_type type)
{
	using namespace bpftime;
	reload_agent_bootstrap_config_from_env();
	uninitialized_shm_config.reset();
	// Use placement new, which will not allocate memory, but just
	// call the constructor
	new (&shm_holder.global_shared_memory) bpftime_shm(type);
	global_shm_initialized = true;
	SPDLOG_INFO("Global shm initialized");
}

extern "C" int bpftime_protect_open_write_window()
{
#if BPFTIME_ENABLE_MPK
	if (global_shm_initialized)
		return bpftime::shm_holder.global_shared_memory
			.open_mpk_write_window();
#endif
	return -1;
}
extern "C" void bpftime_protect_restore(int saved)
{
#if BPFTIME_ENABLE_MPK
	if (global_shm_initialized)
		bpftime::shm_holder.global_shared_memory.restore_mpk_rights(
			saved);
#else
	(void)saved;
#endif
}

extern "C" void bpftime_destroy_global_shm()
{
	using namespace bpftime;
	if (global_shm_initialized) {
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
		stop_cuda_watcher_before_shm_unmap();
#endif
		// SPDLOG_INFO("Global shm destructed");
		shm_holder.global_shared_memory.~bpftime_shm();
		// Make this idempotent: clear the flag so a later explicit call
		// or the __destruct_shm static destructor does not destroy the
		// already-destroyed object a second time.
		global_shm_initialized = false;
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
	return global_shm_initialized;
}

extern "C" void bpftime_remove_global_shm()
{
	using namespace bpftime;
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
	if (!global_shm_initialized)
		return;
	// This usually indicates that the living shared memory object is used
	// by an agent instance
	if (bpftime::shm_holder.global_shared_memory.get_open_type() ==
	    bpftime::shm_open_type::SHM_OPEN_ONLY) {
		const int saved_errno = errno;
		bpftime::attach::process_attach_callbacks_suppressed.store(
			true, std::memory_order_seq_cst);
		// Leave the alive agent set and reclaim the segment when this
		// was its last participant.
		bpftime::shm_holder.global_shared_memory
			.leave_and_try_cleanup(false);
		errno = saved_errno;
		return;
	}

	bpftime_destroy_global_shm();
}

namespace bpftime
{

bpftime_shm_holder shm_holder;

shm_write_window_guard::shm_write_window_guard()
	: saved_rights(bpftime_protect_open_write_window()) {}
shm_write_window_guard::shm_write_window_guard(const bpftime_shm &shm) {
#if BPFTIME_ENABLE_MPK
	saved_rights = shm.open_mpk_write_window();
	instance = &shm;
#else
	(void)shm;
#endif
}
shm_write_window_guard::~shm_write_window_guard() {
#if BPFTIME_ENABLE_MPK
	if (instance != nullptr) instance->restore_mpk_rights(saved_rights);
	else
#endif
		bpftime_protect_restore(saved_rights);
}
shm_lifecycle_lock::shm_lifecycle_lock(const char *shm_name,
				       bool shared_non_blocking) noexcept
	: shm_lifecycle_lock(shm_name, shared_non_blocking ? mode::try_shared :
							     mode::exclusive)
{
}

shm_lifecycle_lock::shm_lifecycle_lock(const char *shm_name,
				       mode lock_mode) noexcept
{
#if __linux__
	try {
		std::string sanitized;
		for (const unsigned char ch :
		     std::string(shm_name == nullptr ? "" : shm_name)) {
			if (std::isalnum(ch) || ch == '_' || ch == '-' ||
			    ch == '.') {
				sanitized.push_back(static_cast<char>(ch));
			} else {
				sanitized.push_back('_');
			}
		}
		if (sanitized.empty()) {
			sanitized = "default";
		}
		std::string lock_path =
			"/tmp/bpftime-shm-" + sanitized + ".lock";
		lock_fd = open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC,
			       0666);
		if (lock_fd < 0) {
			return;
		}
		(void)fchmod(lock_fd, 0666);
		// Preload readers use LOCK_SH|LOCK_NB so concurrent agents do
		// not contend while failing open if a server holds LOCK_EX.
		// Agent exit cleanup uses LOCK_EX|LOCK_NB for the same reason.
		const int op = lock_mode == mode::try_shared ?
				       (LOCK_SH | LOCK_NB) :
			       lock_mode == mode::try_exclusive ?
				       (LOCK_EX | LOCK_NB) :
				       LOCK_EX;
		while (flock(lock_fd, op) != 0) {
			if (errno != EINTR) {
				close(lock_fd);
				lock_fd = -1;
				return;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
	} catch (...) {
		if (lock_fd >= 0) {
			close(lock_fd);
			lock_fd = -1;
		}
	}
#else
	(void)shm_name;
	(void)lock_mode;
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
	return &std::get<bpftime::bpf_map_handler>(manager->get_handler(fd));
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

#ifdef BPFTIME_ENABLE_ROCM_ATTACH
int bpftime_shm::add_rocm_attach(std::optional<int> fd, const char *func_name,
				 bool retprobe)
{
	int new_fd = fd.has_value() ? *fd : open_fake_fd();
	SPDLOG_INFO(
		"Set fd {} to rocm attach (custom attach), func_name={}, ret_probe={}",
		new_fd, func_name, retprobe);

	std::string attach_string = "rocm:";
	if (retprobe)
		attach_string += "exit:";
	else
		attach_string += "entry:";
	attach_string += func_name;
	return manager->set_handler(
		new_fd,
		bpftime::bpf_perf_event_handler(1018, attach_string.c_str(),
						segment),
		segment);
}
#endif
int bpftime_shm::add_kprobe(std::optional<int> fd, const char *func_name,
			    uint64_t addr, bool retprobe, size_t ref_ctr_off)
{
	shm_write_window_guard shm_window(*this);
	int new_fd = fd.has_value() ? *fd : open_fake_fd();
	SPDLOG_DEBUG(
		"Set fd {} to kprobe, func_name={},addr={:x},retprobe={},ref_ctr_off={}",
		new_fd, func_name, addr, retprobe, ref_ctr_off);

	return set_handler_or_enomem(new_fd, [&]() {
		return manager->set_handler(
			new_fd,
			bpftime::bpf_perf_event_handler(retprobe, addr, func_name,
							ref_ctr_off, segment),
			segment);
	});
}
int bpftime_shm::add_uprobe(int fd, int pid, const char *name, uint64_t offset,
			    bool retprobe, size_t ref_ctr_off)
{
	shm_write_window_guard shm_window(*this);
	if (fd < 0) {
		// if fd is negative, we need to create a new fd for allocating
		fd = open_fake_fd();
	}
	SPDLOG_DEBUG("Set fd {} to uprobe, pid={}, name={}, offset={}", fd, pid,
		     name, offset);
	return set_handler_or_enomem(fd, [&]() {
		return manager->set_handler(
			fd,
			bpftime::bpf_perf_event_handler{ retprobe, offset, pid, name,
							 ref_ctr_off, segment },
			segment);
	});
}

int bpftime_shm::add_uprobe_override(int fd, int pid, const char *name,
				     uint64_t offset, bool is_replace)
{
	shm_write_window_guard shm_window(*this);
	if (fd < 0) {
		// if fd is negative, we need to create a new fd for allocating
		fd = open_fake_fd();
	}
	SPDLOG_DEBUG("Set fd {} to ureplace, pid={}, name={}, offset={}", fd,
		     pid, name, offset);
	if (is_replace) {
		return set_handler_or_enomem(fd, [&]() {
			return manager->set_handler(
				fd,
				bpf_perf_event_handler(
					bpf_event_type::BPF_TYPE_UREPLACE, offset,
					pid, name, segment, true),
				segment);
		});
	} else {
		return set_handler_or_enomem(fd, [&]() {
			return manager->set_handler(
				fd,
				bpf_perf_event_handler(
					bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE,
					offset, pid, name, segment, true),
				segment);
		});
	}
}

int bpftime_shm::add_tracepoint(int fd, int pid, int32_t tracepoint_id)
{
	shm_write_window_guard shm_window(*this);
	if (fd < 0) {
		// if fd is negative, we need to create a new fd for allocating
		fd = open_fake_fd();
	}
	return set_handler_or_enomem(fd, [&]() {
		return manager->set_handler(
			fd,
			bpftime::bpf_perf_event_handler(pid, tracepoint_id, segment),
			segment);
	});
}

int bpftime_shm::add_software_perf_event(int cpu, int32_t sample_type,
					 int64_t config)
{
	return add_software_perf_event(open_fake_fd(), cpu, sample_type,
				       config);
}

int bpftime_shm::add_software_perf_event(int fd, int cpu, int32_t sample_type,
					 int64_t config)
{
	shm_write_window_guard shm_window(*this);
	return set_handler_or_enomem(fd, [&]() {
		return manager->set_handler(fd,
					    bpftime::bpf_perf_event_handler(
						    cpu, sample_type, config, segment),
					    segment);
	});
}

int bpftime_shm::configure_software_perf_event(int fd,
					       uint64_t sample_period_or_freq,
					       bool is_freq, int target_pid,
					       bool initially_enabled)
{
	shm_write_window_guard shm_window(*this);
	if (!manager || !is_software_perf_event_handler_fd(fd))
		return -EINVAL;
	auto &handler =
		std::get<bpf_perf_event_handler>(manager->get_handler(fd));
	auto &sw = std::get<software_perf_event_shared_ptr>(handler.data);
	if (!sw)
		return -EINVAL;
	sw->sample_period_or_freq = sample_period_or_freq;
	sw->is_freq = is_freq;
	sw->target_pid = target_pid;
	if (initially_enabled)
		handler.enable();
	else
		handler.disable();
	return 0;
}

int bpftime_shm::attach_perf_to_bpf(int perf_fd, int bpf_fd,
				    std::optional<uint64_t> cookie)
{
	if (!is_perf_fd(perf_fd)) {
		SPDLOG_ERROR("Fd {} is not a perf fd", perf_fd);
		errno = ENOENT;
		return -1;
	}
	return add_bpf_prog_attach_target(perf_fd, bpf_fd, cookie);
}

int bpftime_shm::add_bpf_prog_attach_target(int perf_fd, int bpf_fd,
					    std::optional<uint64_t> cookie)
{
	shm_write_window_guard shm_window(*this);
	SPDLOG_DEBUG("Try attaching prog fd {} to perf fd {}, with cookie = {}",
		     bpf_fd, perf_fd, cookie.has_value());
	if (cookie) {
		SPDLOG_DEBUG("With cookie: {}", *cookie);
	}

	if (!is_prog_fd(bpf_fd)) {
		SPDLOG_ERROR("Fd {} is not a prog fd", bpf_fd);
		errno = ENOENT;
		return -1;
	}
	int next_id = open_fake_fd();
	if (next_id < 0) {
		SPDLOG_ERROR("Unable to find an available id: {}", next_id);
		return -ENOSPC;
	}
	return set_handler_or_enomem(next_id, [&]() {
		return manager->set_handler(next_id, bpf_link_handler(bpf_fd, perf_fd,
									cookie),
					    segment);
	});
}

int bpftime_shm::perf_event_enable(int fd) const
{
	shm_write_window_guard shm_window(*this);
	if (!is_perf_fd(fd)) {
		errno = ENOENT;
		return -1;
	}
	auto &handler = std::get<bpftime::bpf_perf_event_handler>(
		manager->get_handler(fd));
	return handler.enable();
}

int bpftime_shm::perf_event_disable(int fd) const
{
	shm_write_window_guard shm_window(*this);
	if (!is_perf_fd(fd)) {
		errno = ENOENT;
		return -1;
	}
	auto &handler = std::get<bpftime::bpf_perf_event_handler>(
		manager->get_handler(fd));
	return handler.disable();
}

int bpftime_shm::add_software_perf_event_to_epoll(int swpe_fd, int epoll_fd,
						  epoll_data_t extra_data)
{
	shm_write_window_guard shm_window(*this);
	if (!is_epoll_fd(epoll_fd)) {
		SPDLOG_ERROR("Fd {} is expected to be an epoll fd", epoll_fd);
		errno = EINVAL;
		return -1;
	}
	auto &epoll_inst =
		std::get<epoll_handler>(manager->get_handler(epoll_fd));
	if (!is_software_perf_event_handler_fd(swpe_fd)) {
		SPDLOG_ERROR(
			"Fd {} is expected to be an software perf event handler",
			swpe_fd);
		errno = EINVAL;
		return -1;
	}
	auto &perf_handler =
		std::get<bpf_perf_event_handler>(manager->get_handler(swpe_fd));
	if (perf_handler.type != (int)bpf_event_type::PERF_TYPE_SOFTWARE) {
		SPDLOG_ERROR(
			"Expected perf fd {} to be a software perf event instance",
			swpe_fd);
		errno = EINVAL;
		return -1;
	}
	if (auto ptr = perf_handler.try_get_software_perf_data_weak_ptr();
	    ptr.has_value()) {
		epoll_inst.files.emplace_back(ptr.value(), extra_data);
		return 0;
	} else {
		SPDLOG_ERROR(
			"Expected perf handler {} to have software perf event data",
			swpe_fd);
		errno = EINVAL;
		return -1;
	}
}
int bpftime_shm::add_ringbuf_to_epoll(int ringbuf_fd, int epoll_fd,
				      epoll_data_t extra_data)
{
	shm_write_window_guard shm_window(*this);
	if (!is_epoll_fd(epoll_fd)) {
		SPDLOG_ERROR("Fd {} is expected to be an epoll fd", epoll_fd);
		errno = EINVAL;
		return -1;
	}
	auto &epoll_inst =
		std::get<epoll_handler>(manager->get_handler(epoll_fd));

	if (!is_map_fd(ringbuf_fd)) {
		SPDLOG_ERROR("Fd {} is expected to be an map fd", ringbuf_fd);
		errno = EINVAL;
		return -1;
	}
	auto &map_inst =
		std::get<bpf_map_handler>(manager->get_handler(ringbuf_fd));

	auto ringbuf_map_impl = map_inst.try_get_ringbuf_map_impl();
	if (auto val = ringbuf_map_impl.value_or(nullptr)) {
		epoll_inst.files.emplace_back(val->create_impl_weak_ptr(),
					      extra_data);
		SPDLOG_DEBUG("Ringbuf {} added to epoll {}", ringbuf_fd,
			     epoll_fd);
		return 0;
	} else {
		errno = EINVAL;
		SPDLOG_ERROR("Map fd {} is expected to be an ringbuf map",
			     ringbuf_fd);
		return -1;
	}
}
int bpftime_shm::epoll_create()
{
	int fd = open_fake_fd();
	if (fd < 0)
		return fd;
	if (epoll_create_at(fd) < 0) {
		int saved_errno = errno;
		close(fd);
		errno = saved_errno;
		return -1;
	}
	return fd;
}

int bpftime_shm::epoll_create_at(int fd)
{
	shm_write_window_guard shm_window(*this);
	if (manager->is_allocated(fd)) {
		SPDLOG_ERROR(
			"Creating epoll instance, but fd {} is already occupied",
			fd);
		errno = EEXIST;
		return -1;
	}
	fd = set_handler_or_enomem(fd, [&]() {
		return manager->set_handler(fd, bpftime::epoll_handler(segment),
					    segment);
	});
	SPDLOG_DEBUG("Epoll instance created: fd={}", fd);
	return fd;
}

const handler_variant &bpftime_shm::get_handler(int fd) const
{
	return manager->get_handler(fd);
}
bool bpftime_shm::is_epoll_fd(int fd) const
{
	if (manager == nullptr || fd < 0 ||
	    (std::size_t)fd >= manager->size()) {
		SPDLOG_ERROR("Invalid fd: {}", fd);
		return false;
	}
	const auto &handler = manager->get_handler(fd);
	return std::holds_alternative<bpftime::epoll_handler>(handler);
}

bool bpftime_shm::is_stack_trace_map_fd(int fd) const
{
	if (!is_map_fd(fd))
		return false;
	auto &map_impl = std::get<bpf_map_handler>(manager->get_handler(fd));
	return map_impl.type == bpf_map_type::BPF_MAP_TYPE_STACK_TRACE;
}
std::optional<stack_trace_map_impl *>
bpftime_shm::try_get_stack_trace_impl(int fd) const
{
	if (!is_stack_trace_map_fd(fd)) {
		SPDLOG_ERROR("Expected fd {} to be an stack trace map fd", fd);
		return {};
	}
	auto &map_handler = std::get<bpf_map_handler>(manager->get_handler(fd));
	return map_handler.try_get_stack_trace_map_impl();
}

bool bpftime_shm::is_map_fd(int fd) const
{
	if (manager == nullptr || fd < 0 ||
	    (std::size_t)fd >= manager->size()) {
		return false;
	}
	const auto &handler = manager->get_handler(fd);
	return std::holds_alternative<bpftime::bpf_map_handler>(handler);
}
bool bpftime_shm::is_ringbuf_map_fd(int fd) const
{
	if (!is_map_fd(fd))
		return false;
	auto &map_impl = std::get<bpf_map_handler>(manager->get_handler(fd));
	return map_impl.type == bpf_map_type::BPF_MAP_TYPE_RINGBUF;
}
bool bpftime_shm::is_shared_perf_event_array_map_fd(int fd) const
{
	if (!is_map_fd(fd))
		return false;
	auto &map_impl = std::get<bpf_map_handler>(manager->get_handler(fd));
	return map_impl.type ==
	       bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY;
}
bool bpftime_shm::is_array_map_fd(int fd) const
{
	if (!is_map_fd(fd))
		return false;
	auto &map_impl = std::get<bpf_map_handler>(manager->get_handler(fd));
	return map_impl.type == bpf_map_type::BPF_MAP_TYPE_ARRAY;
}

bool bpftime_shm::is_prog_array_map_fd(int fd) const
{
	if (!is_map_fd(fd))
		return false;
	auto &map_impl = std::get<bpf_map_handler>(manager->get_handler(fd));
	return map_impl.type == bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY;
}
std::optional<ringbuf_map_impl *>
bpftime_shm::try_get_ringbuf_map_impl(int fd) const
{
	if (!is_ringbuf_map_fd(fd)) {
		SPDLOG_ERROR("Expected fd {} to be an ringbuf map fd", fd);
		return {};
	}
	auto &map_handler = std::get<bpf_map_handler>(manager->get_handler(fd));
	return map_handler.try_get_ringbuf_map_impl();
}

std::optional<array_map_impl *>
bpftime_shm::try_get_array_map_impl(int fd) const
{
	if (!is_array_map_fd(fd)) {
		SPDLOG_ERROR("Expected fd {} to be an array map fd", fd);
		return {};
	}
	auto &map_handler = std::get<bpf_map_handler>(manager->get_handler(fd));
	return map_handler.try_get_array_map_impl();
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
// program's shm instruction stream. BPF/close emulation is serialized by
// the syscall server dispatch lock, and agent processes only read the
// table; the epoch seqlock additionally rejects scans spanning a session
// reset (clear_all). After three unstable or missing epoch reads the map
// stays reserved rather than being released while state is changing.
bool bpftime_shm::is_map_referenced_by_prog(int fd) const
{
	if (manager == nullptr || !is_map_fd(fd))
		return false;
	constexpr std::uint8_t lddw_opcode = 0x18;
	for (int attempt = 0; attempt < 3; attempt++) {
		auto before = read_stable_epoch_seq();
		if (before == BPFTIME_EPOCH_SEQ_UNSTABLE ||
		    before == BPFTIME_EPOCH_SEQ_MISSING) {
			usleep(50000);
			continue;
		}
		bool found = false;
		for (std::size_t i = 0, n = manager->size(); i < n && !found;
		     i++) {
			if (!manager->is_allocated((int)i))
				continue;
			const auto *prog =
				std::get_if<bpftime::bpf_prog_handler>(
					&manager->get_handler((int)i));
			if (prog == nullptr)
				continue;
			for (std::size_t j = 0; j < prog->insns.size();) {
				auto insn = prog->insns[j++];
				if (insn.code != lddw_opcode)
					continue;
				if ((insn.src_reg == 1 || insn.src_reg == 2) &&
				    insn.imm == fd) {
					found = true;
					break;
				}
				j++; // LDDW occupies a second slot
			}
		}
		auto after = read_stable_epoch_seq();
		if (after != BPFTIME_EPOCH_SEQ_UNSTABLE &&
		    after != BPFTIME_EPOCH_SEQ_MISSING && after == before)
			return found;
		usleep(50000);
	}
	return true;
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

int bpftime_shm::open_fake_fd()
{
	int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
	if (fd >= 0 && fd <= 2) {
		// A handle must never occupy stdin/stdout/stderr, even if
		// one of them was closed and open() reused the number. Move
		// the descriptor above fd 2 atomically and release the low
		// descriptor instead of leaking it like the old dup() loop.
		int duped = fcntl(fd, F_DUPFD_CLOEXEC, 3);
		int saved_errno = errno;
		// Slots below 3 are never allocated in the handler table, so
		// the interposed close() on this low fd cannot disturb an
		// existing mocked handler.
		close(fd);
		if (duped < 0) {
			errno = saved_errno;
			return -saved_errno;
		}
		fd = duped;
	}
	if (fd < 0) {
		// open/fcntl failed; errno is already set by libc.
		return -errno;
	}
	if ((std::size_t)fd >= manager->size()) {
		SPDLOG_ERROR("open_fake_fd: fd {} exceeds handler pool size {}", fd, manager->size());
		close(fd);
		return -ENOSPC;
	}
	return fd;
}

// handle bpf commands to load a bpf program
int bpftime_shm::add_bpf_prog(int fd, const ebpf_inst *insn, size_t insn_cnt,
			      const char *prog_name, int prog_type)
{
	shm_write_window_guard shm_window(*this);
	if (fd < 0) {
		// if fd is negative, we need to create a new fd for allocating
		fd = open_fake_fd();
	}
	SPDLOG_DEBUG(
		"Set handler fd {} to bpf_prog_handler, name {}, prog_type {}, insn_cnt {}",
		fd, prog_name, prog_type, insn_cnt);
	return set_handler_or_enomem(fd, [&]() {
		return manager->set_handler(
			fd,
			bpftime::bpf_prog_handler(segment, insn, insn_cnt, prog_name,
						  prog_type),
			segment);
	});
}

// add a bpf link fd
int bpftime_shm::add_bpf_link(int fd, struct bpf_link_create_args *args)
{
	shm_write_window_guard shm_window(*this);
	if (!args) {
		errno = EINVAL;
		return -1;
	}
	// Validate before allocating an fd so error paths don't leak the fd that
	// open_fake_fd() would otherwise create.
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
	if (fd < 0) {
		// if fd is negative, we need to create a new fd for allocating
		fd = open_fake_fd();
	}
	return set_handler_or_enomem(fd, [&]() {
		return manager->set_handler(fd, bpftime::bpf_link_handler(*args),
					    segment);
	});
}

void bpftime_shm::close_fd(int fd)
{
	if (manager) {
		manager->clear_id_at(fd, segment);
	}
}

#if BPFTIME_ENABLE_MPK
int bpftime_shm::open_mpk_write_window() const
{
	if (manager == nullptr || !is_mpk_init) {
		return -1;
	}
	int saved = pkey_get(pkey);
	if (saved > 0 && pkey_set(pkey, 0) == -1) {
		SPDLOG_ERROR("pkey_set write window failed");
	}
	return saved;
}

void bpftime_shm::restore_mpk_rights(int saved) const
{
	if (saved <= 0 || manager == nullptr || !is_mpk_init) {
		return;
	}
	if (pkey_set(pkey, saved) == -1) {
		SPDLOG_ERROR("pkey_set restore failed");
	}
}
#endif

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
	    !manager->is_allocated(self_fd) ||
	    !std::holds_alternative<bpf_prog_handler>(
		    manager->get_handler(self_fd)))
		return 0;
	const auto &self_h =
		std::get<bpf_prog_handler>(manager->get_handler(self_fd));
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
				if (!std::holds_alternative<bpf_map_handler>(h) ||
				    !std::get<bpf_map_handler>(h).try_get_prog_array_impl())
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
		scan_insns(self_h.insns.data(), self_h.insns.size());
		if (tail == 0)
			chain_ok = false;
		while (head < tail && chain_ok) {
			const auto *pa = std::get<bpf_map_handler>(
						 manager->get_handler(wl[head++]))
						 .try_get_prog_array_impl();
			if (!pa)
				continue;
			const auto &ents = pa->entries();
			for (size_t idx = 0; idx < ents.size(); ++idx) {
				const int32_t e = ents[idx];
				if (e == prog_array_map_impl::INVALID_ENTRY)
					continue;
				const int pfd =
					prog_array_map_impl::is_userspace_prog_fd_entry(e) ?
						prog_array_map_impl::decode_userspace_prog_fd(e) : -1;
				if (pfd < 0 || static_cast<size_t>(pfd) >= n ||
				    !manager->is_allocated(pfd) ||
				    !std::holds_alternative<bpf_prog_handler>(
					    manager->get_handler(pfd))) {
					chain_ok = false;
					break;
				}
				const auto &ph = std::get<bpf_prog_handler>(
					manager->get_handler(pfd));
				const uint8_t eb = bpftime_audit_async_insns(
					ph.insns.data(), ph.insns.size());
				if (!(eb & ASYNC_AUDIT_ELIGIBLE)) {
					chain_ok = false;
					break;
				}
				if (async_tail_call_ring->match_rule_mask(
					    ph.name.c_str(), static_cast<int32_t>(idx)) != 0)
					has_tc_match = true;
				if (eb & ASYNC_AUDIT_TAIL_CALL)
					scan_insns(ph.insns.data(), ph.insns.size());
			}
		}
	}
	uint8_t flags = (self_ok && chain_ok ? ASYNC_FLAG_CHAIN_OK : 0) |
			(chain_ok && has_tc_match ? ASYNC_FLAG_TAIL_CALL : 0);
	if ((flags & ASYNC_FLAG_CHAIN_OK) &&
	    async_tail_call_ring->matches_entry(prog.prog_name()))
		flags |= ASYNC_FLAG_ENTRY;
	if ((bits & ASYNC_AUDIT_NEEDS_STACK) &&
	    (self_h.type == bpf_prog_type::BPF_PROG_TYPE_KPROBE ||
	     self_h.type == bpf_prog_type::BPF_PROG_TYPE_PERF_EVENT))
		flags |= ASYNC_FLAG_STACK_SNAP;
	return flags;
}

bpftime_shm::bpftime_shm(const char *shm_name, shm_open_type type,
		       [[maybe_unused]] bool initialize_cuda)
	: open_type(type), segment_name(shm_name)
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
	bpftime_set_probe_read_window_config(get_runtime_config());
	cleanup_state = segment.get_segment_manager()
				->find_no_lock<shm_cleanup_state>(
					"bpftime_shm_cleanup_state_v1")
				.first;
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	if (initialize_cuda && open_type == shm_open_type::SHM_OPEN_ONLY) {
		// Register the whole shm segment for device mapping: map values
		// returned by host-side lookups live in this segment and need a
		// device-visible alias. The helper mailbox is per-process pinned
		// memory owned by CUDAContext, not part of the segment. Lifecycle
		// inspection (initialize_cuda == false) must not initialize GPU
		// resources.
		register_cuda_host_memory();
	}
#endif

#if BPFTIME_ENABLE_MPK
	// init mpk key
	pkey = pkey_alloc(0, PKEY_DISABLE_WRITE);
	if (pkey == -1) {
		SPDLOG_ERROR("pkey_alloc failed");
		return;
	}

	// protect shm segment
	if (pkey_mprotect(segment.get_address(), segment.get_size(),
			  PROT_READ | PROT_WRITE, pkey) == -1) {
		SPDLOG_ERROR("pkey_mprotect failed");
		return;
	}
	is_mpk_init = true;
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

std::uint64_t bpftime_shm::read_stable_epoch_seq(int max_tries) const
{
	if (!epoch_state)
		return BPFTIME_EPOCH_SEQ_MISSING;
	for (int i = 0; i < max_tries; i++) {
		std::uint64_t a = __atomic_load_n(&epoch_state->epoch_seq,
						  __ATOMIC_ACQUIRE);
		if (a & 1U) {
			// Writer in progress.
			if (i + 1 < max_tries)
				usleep(1000);
			continue;
		}
		std::uint64_t b = __atomic_load_n(&epoch_state->epoch_seq,
						  __ATOMIC_ACQUIRE);
		if (a == b)
			return a;
	}
	return BPFTIME_EPOCH_SEQ_UNSTABLE;
}

std::uint64_t bpftime_shm::begin_new_session()
{
	shm_write_window_guard shm_window(*this);
	if (!epoch_state) {
		SPDLOG_WARN("begin_new_session: epoch_state missing");
		reset_server_state();
		return 0;
	}
	// Mark updating (odd).
	__atomic_add_fetch(&epoch_state->epoch_seq, 1, __ATOMIC_ACQ_REL);
	reset_server_state();
	// Mark stable (even).
	std::uint64_t seq = __atomic_add_fetch(&epoch_state->epoch_seq, 1,
					       __ATOMIC_ACQ_REL);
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
	shm_write_window_guard shm_window(*this);
	bool fd_self_allocated = false;
	if (fd < 0) {
		// if fd is negative, we need to create a new fd for allocating
		fd = open_fake_fd();
		fd_self_allocated = true;
		if (fd < 0)
			return fd;
	}
	if (!manager) {
		return -1;
	}
#ifdef ENABLE_BPFTIME_VERIFIER
	auto helpers = verifier::get_map_descriptors();
	helpers[fd] = verifier::BpftimeMapDescriptor{
		.original_fd = fd,
		.type = static_cast<uint32_t>(attr.type),
		.key_size = attr.key_size,
		.value_size = attr.value_size,
		.max_entries = attr.max_ents,
		.inner_map_fd = static_cast<unsigned int>(-1)
	};
	verifier::set_map_descriptors(helpers);
#endif
	int rc = set_handler_or_enomem(fd, [&]() {
		if (!std::holds_alternative<unused_handler>(manager->get_handler(fd))) {
			SPDLOG_DEBUG(
				"Creating map handler at {}, which must destroy the existing handler");
			manager->clear_id_at(fd, segment);
		}
		return manager->set_handler(
			fd, bpftime::bpf_map_handler(fd, name, segment, attr), segment);
	});
	if (rc < 0 && fd_self_allocated) {
		// set_handler already rolled back the handler slot; close the OS
		// fd allocated in this call so failed creates do not leak fds.
		close(fd);
	}
	return rc;
}

int bpftime_shm::dup_bpf_map(int oldfd, int newfd)
{
	shm_write_window_guard shm_window(*this);
	// dup3(oldfd, oldfd, ...) must fail with EINVAL (dup3(2)). Without this
	// guard the source slot would be treated as the slot to replace,
	// freeing the live map through map_free() and then rebuilding a
	// handler from the just-cleared state. Negative newfd means "allocate
	// a fresh slot" and never collides.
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
		// if fd is negative, we need to create a new fd for allocating
		newfd = open_fake_fd();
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

	// Get the original map handler
	auto &handler =
		std::get<bpftime::bpf_map_handler>(manager->get_handler(oldfd));
	// A dup(2)'d fd should reference the same underlying map. Keep the same
	// map name when possible so we can share the same container in shm.
	std::string shared_name = handler.name.c_str();
	std::string fallback_name = std::string("dup_") + handler.name.c_str();
	// Destroy old handler
	auto &old_handler = manager->get_handler(newfd);
	if (!std::holds_alternative<unused_handler>(old_handler)) {
		SPDLOG_DEBUG("Dup to fd {}, destroying old handler", newfd);

		manager->clear_id_at(newfd, segment);
	}

	if (handler.can_share_map_impl()) {
		bpftime::bpf_map_handler dup_handler(newfd, shared_name.c_str(),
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
	const auto &hd = std::get<bpf_perf_event_handler>(get_handler(fd));
	return hd.type == (int)bpf_event_type::PERF_TYPE_SOFTWARE;
}

// local agent config can be used for test or local process

void bpftime_shm::set_runtime_config(struct runtime_config &&config)
{
	bpftime_set_probe_read_window_config(config);
	shm_write_window_guard shm_window(*this);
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
	if (!global_shm_initialized) {
		if (!uninitialized_shm_config.has_value())
			uninitialized_shm_config.emplace(
				bpftime::construct_runtime_config_from_env());
		return *uninitialized_shm_config;
	}
	return shm_holder.global_shared_memory.get_runtime_config();
}

void bpftime_set_runtime_config(bpftime::runtime_config &&cfg)
{
	if (!global_shm_initialized) {
		uninitialized_shm_config.emplace(std::move(cfg));
		return;
	}
	shm_holder.global_shared_memory.set_runtime_config(std::move(cfg));
}

std::optional<void *>
bpftime_shm::get_software_perf_event_raw_buffer(int fd, size_t buffer_sz) const
{
	shm_write_window_guard shm_window(*this);
	if (!is_software_perf_event_handler_fd(fd)) {
		SPDLOG_ERROR("Expected {} to be an perf event fd", fd);
		errno = EINVAL;
		return nullptr;
	}
	const auto &handler = std::get<bpf_perf_event_handler>(get_handler(fd));
	return handler.try_get_software_perf_data_raw_buffer(buffer_sz);
}
int bpftime_shm::add_custom_perf_event(int type, const char *attach_argument)
{
	shm_write_window_guard shm_window(*this);
	int fd = open_fake_fd();
	if (fd < 0) {
		SPDLOG_ERROR("Unable to allocate id for custom perf event: {}",
			     errno);
		return fd;
	}
	int rc = set_handler_or_enomem(fd, [&]() {
		return manager->set_handler(
			fd, bpf_perf_event_handler(type, attach_argument, segment),
			segment);
	});
	if (rc < 0) {
		close(fd);
		return rc;
	}
	return fd;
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
	cudaError_t err =
		cudaHostRegister(base_addr, seg_size, cudaHostRegisterMapped);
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
	try {
		set_enable_mock(false);
	} catch (...) {
	}
	// The segment goes away with this object; clear every segment-backed
	// pointer so a destroyed union member never leaves dangling addresses.
	local_runtime_config.reset();
	manager = nullptr;
	runtime_config = nullptr;
	injected_pids = nullptr;
	alive_syscall_server_pids = nullptr;
	epoch_state = nullptr;
	vcpu_locks = nullptr;
	async_tail_call_ring = nullptr;
#if BPFTIME_ENABLE_MPK
	is_mpk_init = false;
	pkey = 0;
#endif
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

void bpftime_shm::enable_automatic_cleanup()
{
	cleanup_state = segment.construct<shm_cleanup_state>(
		"bpftime_shm_cleanup_state_v1")(shm_cleanup_state{
		static_cast<std::uint64_t>(
			std::chrono::steady_clock::now().time_since_epoch().count()) ^
		static_cast<std::uint64_t>(getpid())});
}

void bpftime_shm::disable_automatic_cleanup() noexcept
{
	if (cleanup_state)
		__atomic_store_n(&cleanup_state->disabled, 1, __ATOMIC_RELEASE);
}

bool bpftime_shm::try_remove_unused_shm() noexcept
{
	try {
		if (!cleanup_state ||
		    __atomic_load_n(&cleanup_state->disabled, __ATOMIC_ACQUIRE) ||
		    !injected_pids || !alive_syscall_server_pids)
			return false;
		// The PID tables are lock-free; the lifecycle lock held by every
		// caller keeps participants from registering during the check.
		bool any_alive = false;
		auto check_alive = [&](int pid) {
			if (kill(pid, 0) == 0 || errno != ESRCH)
				any_alive = true;
		};
		injected_pids->iterate(check_alive);
		alive_syscall_server_pids->iterate(check_alive);
		if (any_alive)
			return false;
		// An explicit unlink/recreate may have replaced the name meanwhile.
		boost::interprocess::managed_shared_memory named_segment(
			boost::interprocess::open_only, segment_name.c_str());
		auto *named_state =
			named_segment.get_segment_manager()
				->find_no_lock<shm_cleanup_state>(
					"bpftime_shm_cleanup_state_v1")
				.first;
		if (!named_state || named_state->generation != cleanup_state->generation ||
		    __atomic_load_n(&cleanup_state->disabled, __ATOMIC_ACQUIRE))
			return false;
		return boost::interprocess::shared_memory_object::remove(
			segment_name.c_str());
	} catch (...) {
		return false;
	}
}

void bpftime_shm::leave_and_try_cleanup(bool server) noexcept
{
	try {
		// The PID tables are lock-free, so leaving needs no lock.
		if (server)
			remove_pid_from_alive_syscall_server_set(getpid());
		else
			remove_pid_from_alive_agent_set(getpid());
		// An agent runs this inside the host's exit, where bpftime never
		// waits: it only tries the lock. A holder is a live participant
		// that checks again itself, and anything left behind is reclaimed
		// by the next server start.
		shm_lifecycle_lock lock(segment_name.c_str(),
					server ? shm_lifecycle_lock::mode::exclusive :
						 shm_lifecycle_lock::mode::try_exclusive);
		if (lock.owns_lock())
			try_remove_unused_shm();
	} catch (...) {
		disable_automatic_cleanup();
	}
}

bool bpftime_shm::add_pid_into_alive_agent_set(int pid)
{
	shm_write_window_guard shm_window(*this);
	if (injected_pids == nullptr) {
		return true;
	}
	if (!injected_pids->insert(pid)) {
		disable_automatic_cleanup();
		return false;
	}
	return true;
}
bool bpftime_shm::remove_pid_from_alive_agent_set(int pid)
{
	shm_write_window_guard shm_window(*this);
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
	shm_write_window_guard shm_window(*this);
	if (alive_syscall_server_pids == nullptr) {
		return true;
	}
	if (!alive_syscall_server_pids->insert(pid)) {
		disable_automatic_cleanup();
		return false;
	}
	return true;
}

bool bpftime_shm::remove_pid_from_alive_syscall_server_set(int pid)
{
	shm_write_window_guard shm_window(*this);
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
	auto &map_handler =
		std::get<bpf_map_handler>(manager->get_handler(mapfd));

	auto impl_opt = map_handler.try_get_nv_gpu_ringbuf_map_impl();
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
int bpftime_shm::add_memfd_handler(const char *name, int flags)
{
	shm_write_window_guard shm_window(*this);
	int fd = open_fake_fd();
	fd = set_handler_or_enomem(fd, [&]() {
		return manager->set_handler(fd, memfd_handler(name, flags, segment),
					    segment);
	});
	SPDLOG_DEBUG("Created memfd handler at {}, name {}, flags {}", fd, name,
		     flags);
	return fd;
}

int bpftime_shm::add_memfd_handler_at_fd(int fd, const char *name, int flags)
{
	if (fd < 0 || (std::size_t)fd >= manager->size())
		return -ENOSPC;
	int rc = set_handler_or_enomem(fd, [&]() {
		return manager->set_handler(fd, memfd_handler(name, flags, segment),
					    segment);
	});
	if (rc >= 0)
		SPDLOG_DEBUG(
			"Created memfd handler at {}, name {}, flags {}",
			fd, name, flags);
	return rc;
}
} // namespace bpftime
