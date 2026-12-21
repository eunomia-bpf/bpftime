/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_SHM_INTERNAL
#define _BPFTIME_SHM_INTERNAL
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <bpftime_gpu_hooks.hpp>
#include <unistd.h>
#include "bpftime_shm.hpp"
#include <handler/handler_manager.hpp>
#include <optional>
#include <cstdint>

#ifdef __APPLE__
int bpftime_is_epoll_handler(int);
#else
__attribute__((weak)) int bpftime_is_epoll_handler(int);
#endif

namespace bpftime
{
// A process-local reference for asynchronous consumers. Copies retain the
// existing SHM count directly, without allocating a separate control block.
template <class T> class retained_map {
	T *ptr;
	map_refs *refs;
	managed_shared_memory *mem;

    public:
	retained_map(const bpf_map_handler *map, managed_shared_memory &m)
		: ptr(nullptr), refs(nullptr), mem(&m)
	{
		if (map && map->can_share_map_impl()) {
			ptr = static_cast<T *>(map->get_map_impl_raw());
			refs = map->map_refcnt_ptr.get();
			map->inc_map_refcount();
		}
	}
	retained_map(const retained_map &o)
		: ptr(o.ptr), refs(o.refs), mem(o.mem)
	{
		if (ptr)
			bpftime_rs_map_refs(refs, true);
	}
	retained_map &operator=(const retained_map &) = delete;
	~retained_map()
	{
		reset();
	}
	void reset()
	{
		if (ptr && bpftime_global_shm_is_initialized() &&
		    bpftime_rs_map_release(refs)) {
			mem->destroy_ptr(ptr);
			mem->destroy_ptr(refs);
		}
		ptr = nullptr;
	}
	explicit operator bool() const
	{
		return ptr;
	}
	T *get() const
	{
		return ptr;
	}
	T *operator->() const
	{
		return ptr;
	}
};

class shm_lifecycle_lock {
    public:
	explicit shm_lifecycle_lock(const char *shm_name,
				    bool shared_non_blocking = false) noexcept
		: lock_fd(bpftime_rs_lifecycle_lock(shm_name,
						    shared_non_blocking))
	{
	}
	~shm_lifecycle_lock()
	{
		bpftime_rs_lifecycle_unlock(lock_fd);
	}
	bool owns_lock() const noexcept
	{
		return lock_fd >= 0;
	}

	shm_lifecycle_lock(const shm_lifecycle_lock &) = delete;
	shm_lifecycle_lock &operator=(const shm_lifecycle_lock &) = delete;

    private:
	int lock_fd = -1;
};

static constexpr std::uint64_t BPFTIME_EPOCH_SEQ_MISSING = UINT64_MAX - 1;

// Shared-memory global tracing session counter.
// Monotonically incremented by begin_new_session() under shm_lifecycle_lock.
struct bpftime_global_epoch_state {
	std::uint64_t epoch_seq = 0;
};

static constexpr int BPFTIME_MAX_CPU_COUNT = 1024;

struct bpftime_vcpu_locks {
	// One slot per possible CPU.
	uint32_t ncpu = bpftime_possible_cpus();
	robust_shm_recovering_mutex locks[BPFTIME_MAX_CPU_COUNT];
};

// Bounded per-slot robust-mutex ring for opt-in out-of-process async BPF
// execution (BPFTIME_ASYNC_EXEC). Constructed in SHM only when configured,
// leaving bpftime_vcpu_locks and the default-OFF path untouched. Slot i is
// paired 1:1 with overflow per-CPU column (real_ncpu + i).
class bpftime_prog;

struct bpftime_async_tail_call_ring {
	static constexpr uint32_t MAX_RULES = 16;
	static constexpr uint32_t MAX_CAPACITY = 512;
	static constexpr uint32_t MAX_CTX_BYTES = 320;

	using rule = AsyncRule;
	static constexpr auto &parse_rules = bpftime_rs_rules;

	struct slot_t {
		robust_shm_recovering_mutex lock;
		std::atomic<uint8_t> ready{ 0 };
		std::atomic<uint8_t> executing{ 0 };
		uint8_t tail_call_depth = 0;
		uint8_t has_cookie = 0;
		int32_t target_prog_fd = -1;
		int32_t pid = 0;
		int32_t tid = 0;
		uint32_t ctx_len = 0;
		uint32_t stack_len = 0;
		char comm[16]{};
		uint64_t fsbase = 0;
		uint64_t stack_rsp = 0;
		uint64_t ktime_ns = 0;
		uint64_t attach_cookie = 0;
		uint64_t func_ip = 0;
		uint8_t ctx_buf[MAX_CTX_BYTES]{};
	};

	uint32_t real_ncpu = 0, capacity = 0, mask = 0, max_stack_bytes = 0,
		 rule_count = 0;
	rule rules[MAX_RULES]{};
	std::atomic<uint64_t> prog_array_gen{ 1 };
	std::atomic<uint32_t> prod_seed{ 0 };
	std::atomic<uint64_t> enqueued{ 0 }, consumed{ 0 }, sync_fallbacks{ 0 },
		dead_skipped{ 0 };
	slot_t slots[MAX_CAPACITY];
	bytes_vec stack_storage;

	bpftime_async_tail_call_ring(managed_shared_memory &mem, uint32_t rncpu,
				     uint32_t cap, uint32_t stack_bytes,
				     const char *spec)
		: real_ncpu(rncpu), capacity(cap), mask(cap - 1),
		  max_stack_bytes(stack_bytes),
		  stack_storage(mem.get_segment_manager())
	{
		rule_count = parse_rules(spec, rules, MAX_RULES);
		if (max_stack_bytes > 0)
			stack_storage.resize(size_t(capacity) * max_stack_bytes);
	}

	uint8_t *stack_buf(uint32_t idx) noexcept
	{
		return max_stack_bytes ?
			       stack_storage.data() + size_t(idx) * max_stack_bytes :
			       nullptr;
	}

	void unlock_slot(int idx) noexcept
	{
		if (idx >= 0 && static_cast<uint32_t>(idx) < capacity)
			slots[idx].lock.unlock();
	}
};

// Fixed-capacity, lock-free PID table stored directly in shared memory.
// Slot value 0 means empty. Every operation is atomic: no heap/SHM
// allocation and no interprocess lock, so a process killed mid-operation
// can never block the other processes attached to the same segment.
template <std::size_t Capacity> struct atomic_pid_set {
	static_assert(std::atomic<std::int32_t>::is_always_lock_free,
		      "PID slots need lock-free atomics in shared memory");
	static_assert(sizeof(std::atomic<int32_t>) == sizeof(int32_t));
	std::atomic<std::int32_t> slots[Capacity]{};

	bool insert(int pid) noexcept
	{
		return bpftime_rs_pid_update(slots, Capacity, pid, true);
	}

	bool remove(int pid) noexcept
	{
		return bpftime_rs_pid_update(slots, Capacity, pid, false);
	}

	template <typename Callback> void iterate(Callback &&callback) const
	{
		for (auto &slot : slots) {
			auto pid = slot.load(std::memory_order_acquire);
			if (pid != 0)
				callback(static_cast<int>(pid));
		}
	}
};

using alive_agent_pids = atomic_pid_set<4096>;
using alive_syscall_server_pid_set = atomic_pid_set<64>;

// The server reserves cloexec descriptors at or above min_fd. Without these
// hooks the runtime only consumes shared table slots.
using handle_fd_reserve_hook = int (*)(int min_fd);
void set_handle_fd_reserve_hook(handle_fd_reserve_hook hook);
using handle_fd_release_hook = void (*)(int fd);
void set_handle_fd_release_hook(handle_fd_release_hook hook);

inline handle_fd_reserve_hook reserve_fd;
inline handle_fd_release_hook release_fd;

// global bpftime share memory
class bpftime_shm {
	friend class shm_json_import;
	std::atomic<bool> *mock_flag = nullptr;

	shm_open_type open_type = shm_open_type::SHM_NO_CREATE;
	managed_shared_memory segment;
	handler_manager *manager = nullptr;
	struct runtime_config *runtime_config = nullptr;
	alive_agent_pids *injected_pids = nullptr;
	alive_syscall_server_pid_set *alive_syscall_server_pids = nullptr;
	bpftime_global_epoch_state *epoch_state = nullptr;
	bpftime_vcpu_locks *vcpu_locks = nullptr;
	bpftime_async_tail_call_ring *async_tail_call_ring = nullptr;

	// local agent config can be used for test or local process
	std::optional<struct runtime_config> local_runtime_config;
	uint64_t shm_generation = 0;

    public:
	std::pair<void *, size_t> mapped_region() const
	{
		return { segment.get_address(), segment.get_size() };
	}
	retained_map<array_map_impl> retain_array_map(int fd)
	{
		return { find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_ARRAY),
			 segment };
	}
	retained_map<hash_map_impl> retain_hash_map(int fd)
	{
		return { find_map_handler(fd, bpf_map_type::BPF_MAP_TYPE_HASH),
			 segment };
	}
	// True when the fully-contained [addr, addr+size) range lies inside the
	// mapped SHM segment. Backends with runtime memory safety checks
	// (uBPF) use this to admit BPF map/context accesses that the kernel
	// verifier would normally allow. Includes an overflow guard.
	bool is_within_shm_segment(uint64_t addr, uint64_t size) const
	{
		const auto base = get_segment_base();
		const auto length = get_segment_size();
		return size == 0 || (addr >= base && size <= length &&
				     addr - base <= length - size);
	}
	void set_enable_mock(bool flag)
	{
		if (mock_flag)
			mock_flag->store(flag, std::memory_order_relaxed);
	}
	// Register the atomic flag toggled by set_enable_mock().
	void set_mock_flag(std::atomic<bool> *flag)
	{
		mock_flag = flag;
	}
	const struct runtime_config &get_runtime_config()
	{
		if (runtime_config)
			return *runtime_config;
		if (!local_runtime_config)
			local_runtime_config =
				construct_runtime_config_from_env();
		return *local_runtime_config;
	}
	void set_runtime_config(struct runtime_config &&cfg)
	{
		bpftime_set_probe_read_window_config(cfg);
		if (runtime_config)
			*runtime_config = cfg;
		else
			local_runtime_config = cfg;
	}
	bool add_pid_into_alive_agent_set(int pid)
	{
		return !injected_pids || injected_pids->insert(pid);
	}
	bool remove_pid_from_alive_agent_set(int pid)
	{
		if (injected_pids)
			injected_pids->remove(pid);
		return true;
	}
	template <class Fn>
	bool iterate_all_pids_in_alive_agent_set(Fn &&fn) const
	{
		if (injected_pids)
			injected_pids->iterate(fn);
		return true;
	}
	bool add_pid_into_alive_syscall_server_set(int pid)
	{
		return !alive_syscall_server_pids ||
		       alive_syscall_server_pids->insert(pid);
	}
	bool remove_pid_from_alive_syscall_server_set(int pid)
	{
		if (alive_syscall_server_pids)
			alive_syscall_server_pids->remove(pid);
		return true;
	}
	template <class Fn>
	bool iterate_all_pids_in_alive_syscall_server_set(Fn &&fn) const
	{
		if (alive_syscall_server_pids)
			alive_syscall_server_pids->iterate(fn);
		return true;
	}

	void reset_server_state()
	{
		shm_generation = bpftime_rs_generation();
		if (manager)
			manager->clear_all(segment);
	}
	uint64_t begin_new_session()
	{
		auto seq = bpftime_rs_epoch(
			epoch_state ? &epoch_state->epoch_seq : nullptr, true);
		reset_server_state();
		return seq;
	}
	uint64_t read_epoch_seq() const noexcept
	{
		return bpftime_rs_epoch(
			epoch_state ? &epoch_state->epoch_seq : nullptr, false);
	}
	bool has_vcpu_locks() const noexcept
	{
		return vcpu_locks != nullptr;
	}
	int vcpu_slot_count() const noexcept
	{
		if (!vcpu_locks || vcpu_locks->ncpu == 0)
			return 0;
		return static_cast<int>(vcpu_locks->ncpu) +
		       (async_tail_call_ring ?
				static_cast<int>(async_tail_call_ring->capacity) : 0);
	}
	bool has_async_tail_call_ring() const noexcept { return async_tail_call_ring != nullptr; }
	bpftime_async_tail_call_ring *get_async_tail_call_ring() noexcept
	{
		return async_tail_call_ring;
	}
	// The CPU's own slot first; if a preempted holder still has it, the
	// next free slot after it, which belongs to another CPU.
	int try_lease_vcpu(int cpu) noexcept
	{
		auto *v = vcpu_locks;
		return v ? bpftime_shm_lock_try_lease_slot(v->locks, v->ncpu,
							   cpu) :
			   -1;
	}
	void release_vcpu(int vcpu) noexcept
	{
		if (auto *v = vcpu_locks)
			bpftime_shm_lock_release_slot(v->locks, v->ncpu, vcpu);
	}

	const handler_variant &get_handler(int fd) const
	{
		return manager->get_handler(fd);
	}
	uint64_t local_generation() const noexcept
	{
		return shm_generation;
	}

	bool is_map_fd(int fd) const
	{
		return try_get_map_handler(fd) != nullptr;
	}

	template <typename T> const T *find_handler(int fd) const
	{
		return manager ? std::get_if<T>(manager->lookup(fd)) : nullptr;
	}

	const bpf_map_handler *find_map_handler(int fd, bpf_map_type type) const
	{
		auto *map = try_get_map_handler(fd);
		return map && map->type == type ? map : nullptr;
	}
	const bpf_map_handler *try_get_map_handler(int fd) const
	{
		return find_handler<bpf_map_handler>(fd);
	}

	const void *bpf_map_lookup_elem(int fd, const void *key,
					bool from_syscall) const
	{
		auto *map = try_get_map_handler(fd);
		return map ? map->map_lookup_elem(key, from_syscall) : nullptr;
	}

	long bpf_map_update_elem(int fd, const void *key, const void *value,
				 uint64_t flags, bool from_syscall) const
	{
		auto *map = try_get_map_handler(fd);
		return map ? map->map_update_elem(key, value, flags,
						  from_syscall) :
			     -ENOENT;
	}

	int allocate_unused_slot()
	{
		return manager ? bpftime_rs_allocate(manager->occupancy(),
						     manager->size(),
						     reserve_fd, release_fd,
						     bpftime_is_epoll_handler) :
				 -1;
	}
	void release_unused_slot(int fd)
	{
		if (release_fd)
			release_fd(fd);
	}
	ringbuf_map_impl *try_get_ringbuf_map_impl(int fd) const;

	// handle bpf commands to load a bpf program
	int add_bpf_prog(int fd, const ebpf_inst *code, size_t n,
			 const char *name, int type)
	{
		return bpftime_rs_add_prog(this, fd, code, n, name, type);
	}
	int add_bpf_map(int fd, const char *name, bpf_map_attr attr)
	{
		return bpftime_rs_add_map(this, fd, name, &attr);
	}
	int add_uprobe(int fd, int pid, const char *name, uint64_t offset,
		       bool ret, size_t ref)
	{
		return bpftime_rs_probe(this, fd, pid, name, offset,
					ret ? 7 : 6, ref);
	}
	int add_kprobe(int fd, const char *name, uint64_t addr, bool ret,
		       size_t ref)
	{
		return bpftime_rs_probe(this, fd, 0, name, addr, ret ? 9 : 8,
					ref);
	}
	software_perf_event_data *try_get_software_perf_data(int fd) const
	{
		auto *event = find_handler<bpf_perf_event_handler>(fd);
		return event ? event->try_get_software_perf_data() : nullptr;
	}
	void close_fd(int fd)
	{
		if (manager)
			manager->clear_id_at(fd, segment, release_fd);
		release_unused_slot(fd);
	}
	handler_manager *get_manager()
	{
		return manager;
	}
	bool is_exist_fake_fd(int fd) const
	{
		return manager && manager->is_allocated(fd);
	}

	bpftime_shm() = default;
	// initialize the shared memory with a given name
	bpftime_shm(const char *name, shm_open_type type) noexcept
		: open_type(type),
		  local_runtime_config(construct_runtime_config_from_env())
	{
		(void)bpftime_possible_cpus();
		shm_generation = bpftime_rs_session(
			&segment.mapping, int(type), name,
			&*local_runtime_config, sizeof(segment_header),
			[](void *p) {
				std::construct_at(
					static_cast<segment_header *>(p));
			},
			this, bind_root);
		if (!shm_generation)
			manager = nullptr;
		bpftime_set_probe_read_window_config(get_runtime_config());
		if (shm_generation && type == shm_open_type::SHM_OPEN_ONLY)
			bpftime_gpu_register_host_memory(segment.get_address(),
							 segment.get_size());
	}

	const handler_manager *get_manager() const { return manager; }

	bpftime::shm_open_type get_open_type() const
	{
		return open_type;
	}
	uintptr_t get_segment_base() const
	{
		return reinterpret_cast<uintptr_t>(segment.get_address());
	}
	std::size_t get_segment_size() const
	{
		return segment.get_size();
	}
	managed_shared_memory &get_managed_segment()
	{
		return segment;
	}
	~bpftime_shm()
	{
		set_enable_mock(false);
		if (segment.get_address())
			bpftime_gpu_unregister_host_memory(
				segment.get_address());
	}

    private:
	// Placement construction depends on the native mutex and variant ABI.
	static void *bind_root(void *p, uint32_t id, bool client,
			       uint32_t capacity) noexcept
	try {
		auto &s = *static_cast<bpftime_shm *>(p);
		auto &mem = s.segment;
		auto bind = [&]<shm_safe_type T>(T *&dst, const char *name,
						 auto &&...args) {
			return dst = client ?
					     mem.find<T>(name).first :
					     shm_find_or_construct<T>(mem, name,
								      args...);
		};
		auto &cfg = s.get_runtime_config();
		switch (id) {
		case 0:
			return bind(s.manager, DEFAULT_GLOBAL_HANDLER_NAME, mem,
				    cfg.max_fd_count) &&
					       s.manager->abi_valid() ?
				       s.manager :
				       nullptr;
		case 1:
			return bind(s.runtime_config, DEFAULT_AGENT_CONFIG_NAME,
				    cfg);
		case 2:
			return bind(s.injected_pids,
				    DEFAULT_ALIVE_AGENT_PIDS_NAME);
		case 3:
			return bind(s.alive_syscall_server_pids,
				    DEFAULT_ALIVE_SYSCALL_SERVER_PIDS_NAME);
		case 4:
			return bind(s.epoch_state,
				    "bpftime_global_epoch_state");
		case 5:
			return bind(s.vcpu_locks, "bpftime_vcpu_locks");
		default:
			return bind(s.async_tail_call_ring,
				    "bpftime_async_tail_call_ring_v2", mem,
				    s.vcpu_locks ? s.vcpu_locks->ncpu : 0,
				    capacity, cfg.async_tail_call_stack_size,
				    cfg.async_tail_call_rules);
		}
	} catch (...) {
		return nullptr;
	}
};

// memory region for maps and prog info
// Use union so that the destructor of bpftime_shm won't be called automatically
union bpftime_shm_holder {
	bpftime_shm global_shared_memory;
	constexpr bpftime_shm_holder() : global_shared_memory()
	{
	}
	~bpftime_shm_holder()
	{
	}
};

extern bpftime_shm_holder shm_holder;

} // namespace bpftime

#endif
