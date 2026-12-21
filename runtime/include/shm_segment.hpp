// SPDX-License-Identifier: MIT
#pragma once
#include "robust_shm_mutex.hpp"
#include <bpftime_runtime_rs.h>
#include <atomic>
#include <memory>
#include <new>
#include <utility>

namespace bpftime
{
enum segment_mode { create_only, open_or_create, open_only, open_read_only };
inline constexpr const char *anonymous_instance = nullptr;

// Layout 2 starts with these three words and the native mutex. The root
// table follows at sizeof(segment_header), independent of the mutex ABI.
struct segment_header {
	std::atomic<uint64_t> magic;
	size_t size;
	std::atomic<size_t> available;
	robust_shm_recovering_mutex lock;
	static ShmAllocation &prefix(void *p)
	{
		return static_cast<ShmAllocation *>(p)[-1];
	}
	void *allocate_aligned(size_t bytes, size_t alignment,
			       const std::nothrow_t &) noexcept
	{
		robust_shm_lock_guard guard(lock);
		if (!guard.owns_lock())
			return nullptr;
		return bpftime_rs_shm_alloc(this, sizeof(*this), bytes,
					    alignment);
	}
	[[noreturn]] static void allocation_failed();
	void *allocate(size_t bytes, size_t alignment = alignof(max_align_t))
	{
		if (auto p = allocate_aligned(bytes, alignment, std::nothrow))
			return p;
		allocation_failed();
	}
	void deallocate(void *p) noexcept
	{
		if (!p)
			return;
		robust_shm_lock_guard guard(lock);
		if (guard.owns_lock())
			bpftime_rs_shm_free(this, sizeof(*this), p);
	}
	template <class T> void destroy_ptr(T *p)
	{
		if (p) {
			std::destroy_n(p, prefix(p).count);
			deallocate(p);
		}
	}
	template <class T, class... Args>
	T *make(size_t n, const char *name, Args &&...args)
	{
		if (!n || n > SIZE_MAX / sizeof(T))
			allocation_failed();
		auto *p = static_cast<T *>(allocate(n * sizeof(T), alignof(T)));
		auto cleanup = [this](T *ptr) { destroy_ptr(ptr); };
		std::unique_ptr<T, decltype(cleanup)> rollback(p, cleanup);
		auto &count = prefix(p).count;
		for (; count < n; ++count)
			std::construct_at(p + count,
					  std::forward<Args>(args)...);
		if (!name)
			return rollback.release();
		robust_shm_lock_guard guard(lock);
		if (!guard.owns_lock())
			allocation_failed();
		int rc = bpftime_rs_shm_publish(this, sizeof(*this), name, p);
		if (rc < 0)
			allocation_failed();
		return rc ? rollback.release() : nullptr;
	}
};

class managed_shared_memory {
	friend class bpftime_shm;
	static constexpr size_t head = sizeof(segment_header);
	ShmMapping mapping{};
	int open_error = 0;
	template <class T> struct builder {
		managed_shared_memory &mem;
		const char *name;
		bool reuse;
		size_t n = 1;
		builder &operator[](size_t count)
		{
			n = count;
			return *this;
		}
		template <class... Args> T *operator()(Args &&...args)
		{
			if (reuse && name) {
				if (auto p = mem.find<T>(name).first)
					return p;
			}
			auto *manager = mem.get_segment_manager();
			if (!manager)
				return nullptr;
			auto *p = manager->template make<T>(
				n, name, std::forward<Args>(args)...);
			if (!p && reuse)
				p = mem.find<T>(name).first;
			return p;
		}
	};

    public:
	using segment_manager = segment_header;
	managed_shared_memory() = default;
	managed_shared_memory(segment_mode mode, const char *name,
			      size_t bytes = 0) noexcept
	{
		auto init = [](void *p) { new (p) segment_header{}; };
		open_error = bpftime_rs_shm_open(&mapping, mode, name, bytes,
						 head, init);
	}
	int error() const noexcept { return open_error; }
	managed_shared_memory(const managed_shared_memory &) = delete;
	managed_shared_memory &operator=(managed_shared_memory &&other) noexcept
	{
		std::swap(mapping, other.mapping);
		std::swap(open_error, other.open_error);
		return *this;
	}
	~managed_shared_memory()
	{
		bpftime_rs_shm_close(&mapping);
	}
	static constexpr auto &remove = bpftime_rs_shm_remove;
	static constexpr auto &exists = bpftime_rs_shm_exists;
	segment_header *get_segment_manager() const
	{
		if (mapping.readonly)
			return nullptr;
		return static_cast<segment_header *>(mapping.base);
	}
	void *get_address() const
	{
		return mapping.base;
	}
	bool created() const
	{
		return mapping.owner;
	}
	size_t get_size() const
	{
		return mapping.len;
	}
	size_t get_free_memory() const
	{
		auto *h = static_cast<segment_header *>(mapping.base);
		return h ? h->available.load() : 0;
	}
	size_t get_num_named_objects() const
	{
		return bpftime_rs_shm_count(mapping.base, head);
	}
	void *allocate(size_t bytes)
	{
		return allocate_aligned(bytes, alignof(max_align_t));
	}
	void *allocate_aligned(size_t bytes, size_t alignment)
	{
		auto *manager = get_segment_manager();
		return manager ? manager->allocate_aligned(bytes, alignment,
							    std::nothrow) :
				 nullptr;
	}
	void deallocate(void *p)
	{
		if (auto *manager = get_segment_manager())
			manager->deallocate(p);
	}
	template <class T> builder<T> construct(const char *name)
	{
		return { *this, name, false };
	}
	template <class T> builder<T> find_or_construct(const char *name)
	{
		return { *this, name, true };
	}
	template <class T> std::pair<T *, size_t> find(const char *name) const
	{
		auto *p = static_cast<T *>(bpftime_rs_shm_find(
			&mapping, head, name, sizeof(T), alignof(T)));
		return { p, p ? segment_header::prefix(p).count : 0 };
	}
	template <class T> void destroy_ptr(T *p)
	{
		if (auto *manager = get_segment_manager())
			manager->destroy_ptr(p);
	}
	template <class T> bool destroy(const char *name)
	{
		if (!get_segment_manager())
			return false;
		auto p = find<T>(name).first;
		destroy_ptr(p);
		return p != nullptr;
	}
};
} // namespace bpftime
