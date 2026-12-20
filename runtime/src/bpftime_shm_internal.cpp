/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_prog.hpp"
#include "base_attach_impl.hpp"
#include "spdlog/spdlog.h"
#include <bpftime_shm_internal.hpp>
#include <bpftime_gpu_hooks.hpp>
#ifdef ENABLE_BPFTIME_VERIFIER
#include <bpftime-verifier.hpp>
#endif
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstring>
#include <cstdint>
#include <memory>
#include <string>
#include <system_error>
#if __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#endif
#include <unistd.h>
#include <variant>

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
	if (!bpftime_global_shm_is_initialized())
		return;
	// Stop the NVIDIA watcher before unmapping (no-op on CPU builds).
	bpftime_gpu_before_shm_unmap();
	shm_holder.global_shared_memory.~bpftime_shm();
	// A later explicit call or __destruct_shm must skip destruction.
	global_shm_initialized.store(false, std::memory_order_release);
}

extern "C" bool bpftime_global_shm_is_initialized()
{
	return global_shm_initialized.load(std::memory_order_acquire);
}

extern "C" void bpftime_remove_global_shm()
{
	using namespace bpftime;
	if (managed_shared_memory::remove(get_global_shm_name()) != false) {
		SPDLOG_INFO("Global shm removed");
	}
}

// Run after default-priority C++ destructors and their atexit callbacks, which
// still need the mapping to remove live syscall-server and agent records.
static __attribute__((destructor(101))) void __destruct_shm()
{
	using namespace bpftime;
	// Never access the union member if initialization failed or the
	// mapping was already destroyed.
	if (!bpftime_global_shm_is_initialized())
		return;
	auto &shm = shm_holder.global_shared_memory;
	if (shm.get_open_type() == shm_open_type::SHM_OPEN_ONLY) {
		attach::process_attach_callbacks_suppressed.store(
			true, std::memory_order_seq_cst);
		shm.remove_pid_from_alive_agent_set(getpid());
	} else {
		bpftime_destroy_global_shm();
	}
}

// Standalone builds have no local epoll companion. Mach-O needs a weak
// definition for the strong companion to override, ELF allows a null symbol.
#if defined(__APPLE__)
__attribute__((weak)) int bpftime_is_epoll_handler(int)
{
	return 0;
}
#else
__attribute__((weak)) int bpftime_is_epoll_handler(int);
#endif

namespace bpftime
{

bpftime_shm_holder shm_holder;

// Nested map and array constructors rely on unwinding to release partial
// allocations. Keep this legacy failure path out of the public header.
void segment_header::allocation_failed()
{
	throw std::bad_alloc();
}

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

template <typename T> const T *bpftime_shm::live_handler(int fd) const
{
	return is_exist_fake_fd(fd) ? find_handler<T>(fd) : nullptr;
}

// fd >= 0 uses the reserved slot; fd < 0 allocates one. Standalone
// creation is single-threaded, so -EEXIST is never retried.
template <typename Make>
int bpftime_shm::install_new_handler(int fd, Make &&make)
{
	if (!manager)
		return -1;
	const bool allocated = fd < 0;
	if (allocated && (fd = allocate_unused_slot()) < 0)
		return fd;
	// Contain segment exhaustion during construction and map_init().
	int rc;
	bool exhausted = false;
	try {
		rc = make(fd);
	} catch (const std::bad_alloc &) {
		// set_handler owns map_init rollback. Construction never
		// owns an existing slot. Never grow a mapped segment:
		// other processes would retain smaller mappings.
		rc = -ENOMEM;
		exhausted = true;
	}
	if (exhausted)
		SPDLOG_ERROR("bpftime shared memory exhausted while creating a "
			     "handler at fd {}: increase "
			     "BPFTIME_SHM_MEMORY_MB before starting the "
			     "syscall server",
			     fd);
	if (rc < 0 && allocated)
		release_unused_slot(fd);
	return rc;
}

// Construct only after reserving a slot, inside the allocation failure guard.
template <typename T> int bpftime_shm::install(int fd, auto &&...args)
{
	return install_new_handler(fd, [&](int slot) {
		return manager->set_handler(slot, T(args...), segment);
	});
}

using enum bpf_event_type;

bpf_perf_event_handler::bpf_perf_event_handler(int type, const char *arg,
					       int slot)
	: type(type), data(custom_perf_event_data{ .long_name_idx = slot })
{
	if (slot < 0)
		shm_copy_name(std::get_if<custom_perf_event_data>(&data)
				      ->attach_argument,
			      arg);
}

bpf_perf_event_handler::bpf_perf_event_handler(bpf_event_type type,
					       uint64_t offset, int pid,
					       const char *module,
					       managed_shared_memory &,
					       bool active, size_t ref_ctr_off,
					       int slot)
	: type(int(type)), enabled(active),
	  data(uprobe_perf_event_data{ offset, pid, slot, ref_ctr_off })
{
	if (slot < 0)
		shm_copy_name(
			std::get_if<uprobe_perf_event_data>(&data)->_module_name,
			module);
}

bpf_perf_event_handler::bpf_perf_event_handler(bool retprobe, uint64_t offset,
					       int pid, const char *module,
					       size_t ref_ctr_off,
					       managed_shared_memory &mem, int slot)
	: bpf_perf_event_handler(retprobe ? BPF_TYPE_URETPROBE :
					    BPF_TYPE_UPROBE,
				 offset, pid, module, mem, false, ref_ctr_off, slot)
{
	SPDLOG_INFO(
		"Created uprobe/uretprobe perf event handler, module name {}, offset {:x}",
		module, offset);
}

bpf_perf_event_handler::bpf_perf_event_handler(bool retprobe, uint64_t addr,
					       const char *name,
					       size_t ref_ctr_off, int slot)
	: type(int(retprobe ? BPF_TYPE_KRETPROBE : BPF_TYPE_KPROBE)),
	  data(kprobe_perf_event_data{ {}, addr, ref_ctr_off, slot })
{
	if (slot < 0)
		shm_copy_name(
			std::get_if<kprobe_perf_event_data>(&data)->func_name,
			name);
}

bpf_perf_event_handler::bpf_perf_event_handler(int pid, int32_t id,
					       managed_shared_memory &)
	: type(int(PERF_TYPE_TRACEPOINT)),
	  data(tracepoint_perf_event_data{ pid, id })
{
}

bpf_perf_event_handler::bpf_perf_event_handler(int cpu, int32_t sample_type,
					       int64_t config,
					       managed_shared_memory &mem)
	: type(int(PERF_TYPE_SOFTWARE)),
	  data(std::in_place_type<software_events>, 1,
	       mem.get_segment_manager(), cpu, config, sample_type, mem)
{
}

// Only the segment owner and the native perf header need C++ types.
// Publish the relative pointer last so owner death never exposes a partial
// ring.
extern "C" void *bpftime_host_perf_alloc(void *buffer, size_t capacity) noexcept
{
	auto &b = *static_cast<software_perf_event_buffer *>(buffer);
	const size_t size = b.pagesize + capacity;
	auto *raw = b.seg_mgr ? b.seg_mgr->allocate_aligned(size, b.pagesize,
							    std::nothrow) :
				nullptr;
	if (!raw)
		return nullptr;
	std::memset(raw, 0, size);
	auto *header = static_cast<perf_event_mmap_page *>(raw);
	header->data_offset = b.pagesize;
	header->data_size = capacity;
	b.buf_size = size;
	b.buf_ptr = static_cast<uint8_t *>(raw);
	return raw;
}

void *software_perf_event_buffer::ensure_mmap_buffer(size_t size, int *err)
{
	return bpftime_rs_perf_mapping(this, pagesize, size, buf_ptr.get(),
				       buf_size, err);
}

void *software_perf_event_data::ensure_mmap_buffer(size_t buffer_size,
						   int *err_out)
{
	if (buffer_ready.load(std::memory_order_acquire))
		return consumer_buffer.ensure_mmap_buffer(buffer_size, err_out);
	robust_shm_lock_guard guard(write_lock, "perf-event buffer init");
	if (!guard.owns_lock()) {
		if (err_out)
			*err_out = -EBUSY;
		return nullptr;
	}
	void *raw = consumer_buffer.ensure_mmap_buffer(buffer_size, err_out);
	if (raw)
		buffer_ready.store(true, std::memory_order_release);
	return raw;
}

bool software_perf_event_data::has_data() const
{
	if (!buffer_ready.load(std::memory_order_acquire))
		return false;
	const auto &h = consumer_buffer.get_header_ref();
	return bpftime_rs_perf_ring_has_data(&h.data_head, &h.data_tail);
}

int software_perf_event_data::output_data(const void *buf, size_t size)
{
	auto capacity = mmap_size();
	int rc = bpftime_rs_perf_admit(size, capacity);
	if (rc <= 0)
		return rc;
	auto &h = consumer_buffer.get_header_ref();
	// Absorb brief appends without waiting on a stopped owner.
	robust_shm_trylock_guard guard(write_lock, 128);
	return bpftime_rs_perf_ring_output(
		&h.data_head, &h.data_tail,
		consumer_buffer.buf_ptr.get() + pagesize, capacity,
		&lost_records, guard.owns_lock(), buf, size);
}

int bpftime_shm::install_named_event(int fd, const char *name, size_t inline_cap,
				     auto &&...args)
{
	// -1 denotes an inline name. The handler owns the spill slot on success.
	if (!manager)
		return -1;
	int idx = shm_name_length(name) < inline_cap ?
			  -1 : manager->store_long_name(name);
	if (idx < -1)
		return idx;
	int rc = install<bpf_perf_event_handler>(fd, args..., idx);
	if (rc < 0)
		manager->release_long_name(idx);
	return rc;
}

} // namespace bpftime

using namespace bpftime;

int bpftime_add_custom_perf_event(int type, const char *attach_argument)
{
	return shm_holder.global_shared_memory.install_named_event(
		-1, attach_argument, BPFTIME_ATTACH_ARG_LEN, type,
		attach_argument);
}

#ifdef BPFTIME_ENABLE_ROCM_ATTACH
int bpftime_rocm_attach_create(int fd, const char *func_name, bool retprobe)
{
	std::string attach_string =
		std::string("rocm:") + (retprobe ? "exit:" : "entry:") +
		func_name;
	const char *name = attach_string.c_str();
	return shm_holder.global_shared_memory.install_named_event(
		fd, name, BPFTIME_ATTACH_ARG_LEN, 1018, name);
}
#endif

int bpftime_shm::add_kprobe(int fd, const char *func_name, uint64_t addr,
			    bool retprobe, size_t ref_ctr_off)
{
	return install_named_event(fd, func_name, BPFTIME_FUNC_NAME_LEN,
				   retprobe, addr, func_name, ref_ctr_off);
}

int bpftime_shm::add_uprobe(int fd, int pid, const char *name, uint64_t offset,
			    bool retprobe, size_t ref_ctr_off)
{
	if (!bpftime_rs_uprobe_offset_valid(offset))
		return -EINVAL;
	return install_named_event(fd, name, BPFTIME_MODULE_NAME_LEN, retprobe,
				   offset, pid, name, ref_ctr_off, segment);
}

int bpftime_add_ureplace_or_override(int fd, int pid, const char *name,
				     uint64_t offset, bool is_replace)
{
	if (!bpftime_rs_uprobe_offset_valid(offset))
		return -EINVAL;
	auto type = is_replace ? bpf_event_type::BPF_TYPE_UREPLACE :
				 bpf_event_type::BPF_TYPE_UPROBE_OVERRIDE;
	auto &shm = shm_holder.global_shared_memory;
	return shm.install_named_event(fd, name, BPFTIME_MODULE_NAME_LEN, type,
				       offset, pid, name, shm.segment, true,
				       size_t{ 0 });
}

int bpftime_tracepoint_create(int fd, int pid, int32_t tracepoint_id)
{
	auto &shm = shm_holder.global_shared_memory;
	return shm.install<bpf_perf_event_handler>(fd, pid, tracepoint_id,
						   shm.segment);
}

int bpftime_add_software_perf_event_at(int fd, int cpu, int32_t sample_type,
				       int64_t config)
{
	auto &shm = shm_holder.global_shared_memory;
	return shm.install<bpf_perf_event_handler>(fd, cpu, sample_type, config,
						   shm.segment);
}

int bpftime_configure_software_perf_event(int fd,
					  uint64_t sample_period_or_freq,
					  bool is_freq, int target_pid,
					  bool initially_enabled)
{
	auto *handler = shm_holder.global_shared_memory.software_event(fd);
	auto *sw = handler ? handler->try_get_software_perf_data() : nullptr;
	if (!sw)
		return -EINVAL;
	sw->sample_period_or_freq = sample_period_or_freq;
	sw->is_freq = is_freq;
	sw->target_pid = target_pid;
	return handler->enable(initially_enabled);
}

int bpftime_shm::attach_perf_to_bpf(int fd, int perf_fd, int bpf_fd,
				    std::optional<uint64_t> cookie,
				    int ioctl_owner_pid)
{
	if (!find_handler<bpf_perf_event_handler>(perf_fd) ||
	    !find_handler<bpf_prog_handler>(bpf_fd))
		return -ENOENT;
	return install<bpf_link_handler>(fd, bpf_fd, perf_fd, cookie,
				 ioctl_owner_pid);
}

int bpftime_shm::set_perf_event_enabled(int fd, bool enabled) const
{
	if (auto *event = find_handler<bpf_perf_event_handler>(fd))
		return event->enable(enabled);
	return -ENOENT;
}

software_perf_event_data *
bpftime_shm::try_get_software_perf_data(int fd) const
{
	auto *handler = software_event(fd);
	return handler ? handler->try_get_software_perf_data() : nullptr;
}

const bpf_map_handler *
bpftime_shm::find_map_handler(int fd, bpf_map_type type) const
{
	const auto *h = find_handler<bpf_map_handler>(fd);
	return (h && h->type == type) ? h : nullptr;
}

bool bpftime_shm::is_map_fd(int fd) const
{
	return find_handler<bpf_map_handler>(fd) != nullptr;
}

ringbuf_map_impl *bpftime_shm::try_get_ringbuf_map_impl(int fd) const
{
	auto *map = find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_RINGBUF);
	return map ? static_cast<ringbuf_map_impl *>(map->get_map_impl_raw()) :
		     nullptr;
}

// Called under the syscall server's deferred map close lock. Only inspect
// programs published in the handler table.
int bpftime_is_map_referenced_by_prog(int fd)
{
	auto &shm = shm_holder.global_shared_memory;
	if (!shm.is_map_fd(fd))
		return false;
	const auto *mgr = shm.get_manager();
	for (int i = mgr->next_live(); i >= 0; i = mgr->next_live(i + 1)) {
		auto *prog = shm.find_handler<bpf_prog_handler>(i);
		if (prog && bpftime_rs_references_map(prog->insns.data(),
						      prog->insns.size(), fd))
			return true;
	}
	return false;
}

int bpftime_shm::allocate_unused_slot()
{
	if (!manager)
		return -1;
	if (handle_fd_reserve) {
		// Skip slots still occupied by another process.
		for (int floor = 3;;) {
			int fd = handle_fd_reserve(floor);
			if (fd < 0)
				return -1;
			if (size_t(fd) >= manager->size()) {
				handle_fd_release(fd);
				break;
			}
			if (!manager->is_allocated(fd))
				return fd;
			handle_fd_release(fd);
			floor = fd + 1;
		}
	} else {
		// Standalone epolls occupy no SHM slot.
		int limit = manager->size();
		while ((limit = manager->standalone_slot(limit)) >= 0)
			if (!bpftime_is_epoll_handler ||
			    !bpftime_is_epoll_handler(limit))
				return limit;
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
	if (!bpftime_rs_prog_span_valid(insn, insn_cnt))
		return -EINVAL;
	if (shm_name_length(prog_name) >= BPFTIME_HANDLER_NAME_LEN)
		return -ENAMETOOLONG;
	return install_new_handler(fd, [&](int slot) {
		if (insn_cnt > segment.get_size() / sizeof(ebpf_inst))
			return -ENOMEM;
		return manager->set_handler(
			slot,
			bpf_prog_handler(segment, insn, insn_cnt, prog_name,
					 prog_type),
			segment);
	});
}

int bpftime_link_create(int fd, struct bpf_link_create_args *args)
{
	auto &shm = shm_holder.global_shared_memory;
	// Validate before reserving a slot. Other attach types may carry an
	// ifindex instead of a perf fd. libbpf and cilium probe with -1 and 0.
	const bool perf =
		args && args->attach_type == BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	if (!args || !bpftime_rs_link_valid(args->prog_fd,
					    perf ? args->target_fd : 0, perf)) {
		errno = args ? EBADF : EINVAL;
		return -1;
	}
	return shm.install<bpf_link_handler>(fd, *args);
}

void bpftime_shm::close_fd(int fd)
{
	if (manager)
		manager->clear_id_at(fd, segment, handle_fd_release);
	// In syscall-server mode this closes the real descriptor backing
	// the slot; standalone it is a no-op.
	release_unused_slot(fd);
}

bool bpftime_shm::is_exist_fake_fd(int fd) const
{
	return manager && manager->is_allocated(fd);
}

void bpftime_shm::init_async_tail_call()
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
		shm_find_or_construct<bpftime_async_tail_call_ring>(
			segment, "bpftime_async_tail_call_ring_v2", segment,
			vcpu_locks->ncpu, cap, cfg.async_tail_call_stack_size,
			cfg.async_tail_call_rules);
	SPDLOG_INFO("Async exec enabled: rules='{}' ({}), queue={}, stack={}B, real_ncpu={}",
		    cfg.async_tail_call_rules, async_tail_call_ring->rule_count,
		    async_tail_call_ring->capacity,
		    async_tail_call_ring->max_stack_bytes, vcpu_locks->ncpu);
}

uint8_t bpftime_shm::compute_prog_async_flags(
	const bpftime_prog &prog) const noexcept
{
	if (!async_tail_call_ring)
		return 0;
	auto *self_h = live_handler<bpf_prog_handler>(prog.get_prog_fd());
	if (!self_h)
		return 0;
	const uint8_t bits = prog.get_async_audit_bits();
	const bool self_ok = (bits & ASYNC_AUDIT_ELIGIBLE) != 0;
	bool chain_ok = true, has_tc_match = false;
	if (bits & ASYNC_AUDIT_TAIL_CALL) {
		int wl[16];
		size_t head = 0, tail = 0;
		auto scan_insns = [&](const auto &ins) {
			for (size_t k = 0; k < ins.size(); ++k) {
				if (ins[k].code != 0x18)
					continue;
				const int fd = ins[k].src_reg == 1 ? ins[k].imm : -1;
				++k;
				auto *map = live_handler<bpf_map_handler>(fd);
				if (!map || !map->try_get_prog_array_impl() ||
				    std::find(wl, wl + tail, fd) != wl + tail)
					continue;
				if (tail == std::size(wl)) {
					chain_ok = false;
					return;
				}
				wl[tail++] = fd;
			}
		};
		scan_insns(self_h->insns);
		chain_ok = chain_ok && tail != 0;
		while (head < tail && chain_ok) {
			auto *map = find_handler<bpf_map_handler>(wl[head++]);
			auto *pa = map ? map->try_get_prog_array_impl() : nullptr;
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
				auto *ph = live_handler<bpf_prog_handler>(pfd);
				const uint8_t eb = ph ? bpftime_audit_async_insns(
					ph->insns.data(), ph->insns.size()) : 0;
				if (!(eb & ASYNC_AUDIT_ELIGIBLE)) {
					chain_ok = false;
					break;
				}
				if (async_tail_call_ring->match_rule_mask(
					    ph->name, static_cast<int32_t>(idx)) != 0)
					has_tc_match = true;
				if (eb & ASYNC_AUDIT_TAIL_CALL)
					scan_insns(ph->insns);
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
	if (type == shm_open_type::SHM_NO_CREATE)
		return;
	if (type == shm_open_type::SHM_REMOVE_AND_CREATE)
		managed_shared_memory::remove(shm_name);
	const bool client = type == shm_open_type::SHM_OPEN_ONLY;
	segment = managed_shared_memory(
		client					  ? open_only :
		type == shm_open_type::SHM_CREATE_OR_OPEN ? open_or_create :
							    create_only,
		shm_name, memory_size << 20);
	// Existing startup callers catch open failures before using the holder.
	if (int rc = segment.error()) {
		if (rc > 0)
			throw std::system_error(rc, std::generic_category(),
						"shm_open");
		throw std::runtime_error(rc == -1 ? "unavailable shared memory" :
						    "incompatible shared memory");
	}

	std::unique_ptr<const char, decltype(&managed_shared_memory::remove)>
		rollback(segment.created() ? shm_name : nullptr,
			 managed_shared_memory::remove);
	// Clients only read published roots, even if the allocator owner died.
	auto root = [&]<shm_safe_type T>(T *&p, const char *name,
					 auto &&...args) {
		p = client ? segment.find<T>(name).first :
			     shm_find_or_construct<T>(segment, name, args...);
	};
	root(manager, DEFAULT_GLOBAL_HANDLER_NAME, segment, max_fd_count);
	if (!manager || !manager->abi_valid()) {
		SPDLOG_ERROR("incompatible shm layout, failing open");
		manager = nullptr;
		return;
	}
	root(runtime_config, DEFAULT_AGENT_CONFIG_NAME, config);
	root(injected_pids, DEFAULT_ALIVE_AGENT_PIDS_NAME);
	root(alive_syscall_server_pids, DEFAULT_ALIVE_SYSCALL_SERVER_PIDS_NAME);
	root(epoch_state, "bpftime_global_epoch_state");
	root(vcpu_locks, "bpftime_vcpu_locks");
	if (client) {
		async_tail_call_ring =
			segment.find<bpftime_async_tail_call_ring>(
				       "bpftime_async_tail_call_ring_v2")
				.first;
	} else {
		init_async_tail_call();
	}
	rollback.release();
	shm_generation =
		next_shm_generation.fetch_add(1, std::memory_order_relaxed) + 1;
	bpftime_set_probe_read_window_config(get_runtime_config());
	if (open_type == shm_open_type::SHM_OPEN_ONLY) {
		// Register the whole shm segment for device mapping: map values
		// returned by host-side lookups live in this segment and need a
		// device-visible alias. The GPU attach backend owns the actual
		// CUDA registration; the weak fallback is a no-op on CPU builds.
		bpftime_gpu_register_host_memory(segment.get_address(),
						 segment.get_size());
	}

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

void bpftime_shm::clear_map_slot(int slot)
{
	if (!std::holds_alternative<unused_handler>(manager->get_handler(slot)))
		manager->clear_id_at(slot, segment);
}

int bpftime_shm::add_bpf_map(int fd, const char *name,
			     bpftime::bpf_map_attr attr)
{
	if (shm_name_length(name) >= BPFTIME_HANDLER_NAME_LEN)
		return -ENAMETOOLONG;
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
		clear_map_slot(slot);
		return manager->set_handler(
			slot, bpf_map_handler(slot, name, segment, attr), segment);
	});
}

int bpftime_maps_dup(int oldfd, int newfd)
{
	auto &shm = shm_holder.global_shared_memory;
	auto validate = [&](int target) {
		const bool same = target >= 0 && target == oldfd;
		auto *map = same ? nullptr :
				   shm.find_handler<bpf_map_handler>(oldfd);
		if (!map)
			errno = same ? EINVAL : EBADF;
		return map;
	};
	auto *source = validate(newfd);
	if (!source)
		return -1;
	return shm.install_new_handler(newfd, [&](int slot) {
		// An automatic reservation can race a close or reuse of oldfd.
		if (newfd < 0)
			source = validate(slot);
		if (!source)
			return -1;
#ifdef ENABLE_BPFTIME_VERIFIER
		// libbpf uses dup3 to move maps onto fds known to the verifier.
		auto descriptors = verifier::get_map_descriptors();
		if (auto it = descriptors.find(oldfd); it != descriptors.end()) {
			auto descriptor = it->second;
			descriptor.original_fd = slot;
			descriptors[slot] = descriptor;
			verifier::set_map_descriptors(descriptors);
		}
#endif
		// Shared maps keep their name. Only independent legacy copies
		// use a dup_ prefix, and only when it fits inline.
		shm.clear_map_slot(slot);
		bpf_map_handler copy(slot, source->name, shm.segment,
				     source->attr);
		if (source->can_share_map_impl()) {
			copy.share_map_impl_from(*source);
			source->inc_map_refcount();
		} else if (size_t len = shm_name_length(copy.name);
			   len + 4 < sizeof(copy.name)) {
			std::memmove(copy.name + 4, copy.name, len + 1);
			std::memcpy(copy.name, "dup_", 4);
		}
		return shm.manager->set_handler(slot, std::move(copy),
						shm.segment);
	});
}

const bpf_perf_event_handler *bpftime_shm::software_event(int fd) const
{
	auto *event = find_handler<bpf_perf_event_handler>(fd);
	return event && event->type == (int)bpf_event_type::PERF_TYPE_SOFTWARE ?
		       event : nullptr;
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

namespace bpftime
{

const bpftime::runtime_config &bpftime_get_runtime_config()
{
	if (!bpftime_global_shm_is_initialized()) {
		if (!uninitialized_shm_config.has_value())
			uninitialized_shm_config.emplace(
				bpftime::construct_runtime_config_from_env());
		return *uninitialized_shm_config;
	}
	return shm_holder.global_shared_memory.get_runtime_config();
}

void bpftime_set_runtime_config(bpftime::runtime_config &&cfg)
{
	if (!bpftime_global_shm_is_initialized()) {
		uninitialized_shm_config.emplace(std::move(cfg));
		return;
	}
	shm_holder.global_shared_memory.set_runtime_config(std::move(cfg));
}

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
	// Only the GPU backend registers the segment for device access.
	if (open_type != shm_open_type::SHM_NO_CREATE)
		bpftime_gpu_unregister_host_memory(segment.get_address());
}

bool bpftime_shm::add_pid_into_alive_agent_set(int pid)
{
	return !injected_pids || injected_pids->insert(pid);
}

bool bpftime_shm::remove_pid_from_alive_agent_set(int pid)
{
	if (injected_pids)
		injected_pids->remove(pid);
	return true;
}

bool bpftime_shm::iterate_all_pids_in_alive_agent_set(
	std::function<void(int)> &&cb)
{
	if (injected_pids)
		injected_pids->iterate(cb);
	return true;
}

bool bpftime_shm::add_pid_into_alive_syscall_server_set(int pid)
{
	return !alive_syscall_server_pids || alive_syscall_server_pids->insert(pid);
}

bool bpftime_shm::remove_pid_from_alive_syscall_server_set(int pid)
{
	if (alive_syscall_server_pids)
		alive_syscall_server_pids->remove(pid);
	return true;
}

bool bpftime_shm::iterate_all_pids_in_alive_syscall_server_set(
	std::function<void(int)> &&cb)
{
	if (alive_syscall_server_pids)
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

// Typed segment operations contain allocation failures before returning to
// Rust.
struct map_binding {
	const bpf_map_handler &map;
	managed_shared_memory &mem;
	void *raw;
	const MapPlan &p;
	template <class T, class... Args> int storage(Args &&...args)
	{
		if (raw)
			mem.destroy_ptr(static_cast<T *>(raw));
		else {
			auto *ptr =
				shm_construct<T>(mem, anonymous_instance,
						 std::forward<Args>(args)...);
			if constexpr (std::is_same_v<T, array_map_impl> ||
				      std::is_same_v<T, hash_map_impl>)
				map.data = ptr->data;
			map.install_external_map_impl(ptr, mem);
		}
		return 0;
	}
};
extern "C" {
#define MAP_STORAGE(name, T, ...)                                              \
	int bpftime_host_##name(map_binding &b)                                \
	try {                                                                  \
		return b.storage<T>(__VA_ARGS__);                              \
	} catch (const std::bad_alloc &) {                                     \
		return -ENOMEM;                                                \
	}
MAP_STORAGE(array, array_map_impl, b.mem, b.p)
MAP_STORAGE(hash, hash_map_impl, b.mem, b.p)
MAP_STORAGE(queue, queue_stack_map_data, b.mem, b.p)
MAP_STORAGE(ring, ringbuf_map_impl, b.p.entries, b.mem)
MAP_STORAGE(bloom, bloom_filter_map_data, b.mem, b.p.size, b.p.entries,
	    b.p.hashes, BloomHashAlgorithm::JHASH)
MAP_STORAGE(trace, stack_trace_map_data, b.mem, b.p.key, b.p.size, b.p.entries)
MAP_STORAGE(trie, lpm_trie_storage, shm_init_ctx(b.mem), b.p.key, b.p.size,
	    b.p.entries)
#undef MAP_STORAGE
int bpftime_host_kernel(map_binding &b)
try {
	if (b.raw) {
		bpftime_kernel_user_map_free(b.p.ty, b.raw, b.mem);
		return 0;
	}
	int rc = 0;
	auto *ptr = bpftime_kernel_user_map_alloc(b.p.id, b.map.name,
						  b.map.attr, b.mem, &rc);
	if (ptr)
		b.map.install_external_map_impl(ptr, b.mem);
	return ptr ? 0 : rc;
} catch (const std::bad_alloc &) {
	return -ENOMEM;
}
int bpftime_host_gpu(map_binding &b)
try {
	return bpftime_gpu_map_alloc(b.p.id, b.map.name, &b.map.attr);
} catch (const std::bad_alloc &) {
	return -ENOMEM;
}
int bpftime_host_extension(map_binding &b, const bpftime_map_ops *ops)
try {
	return ops->alloc_map(b.p.id, b.map.name, b.map.attr);
} catch (const std::bad_alloc &) {
	return -ENOMEM;
}
bool bpftime_host_extensions_enabled()
{
	return bpftime_get_runtime_config().allow_non_buildin_map_types;
}
void bpftime_host_detach(map_binding &b, map_refs *last)
{
	b.mem.destroy_ptr(last);
	b.map.map_impl_ptr = nullptr;
	b.map.map_refcnt_ptr = nullptr;
	b.map.data = nullptr;
}
}
#ifdef BPFTIME_BUILD_WITH_LIBBPF
static constexpr bool with_libbpf = true;
#else
static constexpr bool with_libbpf = false;
#endif
int bpf_map_handler::map_init(managed_shared_memory &mem)
{
	map_binding b{ *this, mem, map_impl_ptr.get(), plan };
	return bpftime_rs_map_init(&b, &plan, b.raw, id, int(type),
				   attr.key_size, attr.value_size,
				   attr.max_ents, attr.flags, attr.map_extra,
				   getpagesize(), with_libbpf);
}
void bpf_map_handler::map_free(managed_shared_memory &mem) const
{
	map_binding b{ *this, mem, map_impl_ptr.get(), plan };
	bpftime_rs_map_free(&b, &plan, b.raw, map_refcnt_ptr.get());
}
int bpftime_register_map_ops(int type, bpftime_map_ops *ops)
{
	return bpftime_rs_register_map_ops(type, ops);
}
void bpf_map_handler::install_external_map_impl(
	void *raw, managed_shared_memory &mem) const
{
	map_impl_ptr = raw;
	if (!map_refcnt_ptr)
		map_refcnt_ptr =
			shm_construct<map_refs>(mem, anonymous_instance);
}
extern "C" {
int32_t *bpftime_host_fd_slot()
{
	static thread_local int32_t slot;
	return &slot;
}
void *bpftime_host_pool(lpm_trie_storage *s)
{
	return s->pool.data();
}
StackTraceMap bpftime_host_trace_view(stack_trace_map_data *s)
{
	return s->view();
}
BloomFilter bpftime_host_bloom_view(bloom_filter_map_data *b)
{
	return { b->_value_size,
		 b->_nr_hashes,
		 b->_hash_seed,
		 b->_bit_array_mask,
		 1,
		 b->bit_array.data() };
}
QueueStackMap bpftime_host_queue_view(queue_stack_map_data *q, bool stack)
{
	return { uint8_t(stack), q->_value_size, q->_max_entries,
		 q->data.data(), &q->state };
}
bpftime_shm_lock_t *bpftime_host_hash_locks(hash_map_impl *h)
{
	return h->locks;
}
bpftime_shm_lock_t *bpftime_host_queue_lock(queue_stack_map_data *q)
{
	return &q->lock;
}
bpftime_shm_lock_t *bpftime_host_trie_lock(lpm_trie_storage *s)
{
	return &s->write_lock;
}

void *bpftime_host_kernel_lookup(int type, void *raw, const void *key)
{
	return bpftime_kernel_user_map_lookup(type, raw, key);
}
long bpftime_host_kernel_update(int type, void *raw, const void *k,
				const void *v, uint64_t f)
{
	return bpftime_kernel_user_map_update(type, raw, k, v, f);
}
long bpftime_host_kernel_delete(int type, void *raw, const void *k)
{
	return bpftime_kernel_user_map_delete(type, raw, k);
}
int bpftime_host_kernel_next(int type, void *raw, const void *k, void *v)
{
	return bpftime_kernel_user_map_next_key(type, raw, k, v);
}
}
} // namespace bpftime
// Keep the original C++ registration symbol for existing clients.
extern "C" int bpftime_register_map_ops(int type, bpftime::bpftime_map_ops *ops)
{
	return bpftime::bpftime_register_map_ops(type, ops);
}
