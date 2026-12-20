// SPDX-License-Identifier: MIT
#pragma once
#include "robust_shm_mutex.hpp"
#include <bit>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

namespace bpftime
{
enum segment_mode { create_only, open_or_create, open_only, open_read_only };
inline constexpr const char *anonymous_instance = nullptr;

// Only this header and relative offsets live in the mapping. Named roots
// are published once at setup. Their lifetime is protected by the session.
struct segment_header {
	std::atomic<uint64_t> magic;
	size_t size;
	std::atomic<size_t> available;
	robust_shm_recovering_mutex lock;
	struct root {
		std::atomic<size_t> offset;
		char name[64];
	} roots[16];
	struct allocation {
		size_t start, count, slot;
	};
	static allocation &prefix(void *p)
	{
		return static_cast<allocation *>(p)[-1];
	}
	void *allocate_aligned(size_t bytes, size_t alignment,
			       const std::nothrow_t &) noexcept;
	void *allocate(size_t bytes, size_t alignment = alignof(max_align_t));
	void deallocate(void *p) noexcept;
	bool publish(const char *name, void *p);
	[[noreturn]] static void exhausted();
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
			exhausted();
		auto *p = static_cast<T *>(allocate(n * sizeof(T), alignof(T)));
		auto cleanup = [this](T *ptr) { destroy_ptr(ptr); };
		std::unique_ptr<T, decltype(cleanup)> rollback(p, cleanup);
		auto &count = prefix(p).count;
		for (; count < n; ++count)
			std::construct_at(p + count,
					  std::forward<Args>(args)...);
		return !name || publish(name, p) ? rollback.release() : nullptr;
	}
};

class managed_shared_memory {
	segment_header *header = nullptr;
	size_t length = 0;
	bool readonly = false, owner = false;
	void writable() const;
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
			mem.writable();
			auto *p = mem.header->make<T>(
				n, name, std::forward<Args>(args)...);
			if (!p && reuse)
				p = mem.find<T>(name).first;
			if (!p)
				throw std::runtime_error(
					"duplicate segment object");
			return p;
		}
	};

    public:
	using segment_manager = segment_header;
	managed_shared_memory() = default;
	managed_shared_memory(segment_mode mode, const char *name,
			      size_t bytes = 0);
	managed_shared_memory(const managed_shared_memory &) = delete;
	managed_shared_memory &operator=(managed_shared_memory &&other) noexcept
	{
		std::swap(header, other.header);
		std::swap(length, other.length);
		std::swap(readonly, other.readonly);
		std::swap(owner, other.owner);
		return *this;
	}
	~managed_shared_memory();
	static bool remove(const char *name);
	static bool exists(const char *name) noexcept;
	segment_header *get_segment_manager() const
	{
		writable();
		return header;
	}
	void *get_address() const
	{
		return header;
	}
	bool created() const
	{
		return owner;
	}
	size_t get_size() const
	{
		return length;
	}
	size_t get_free_memory() const
	{
		return header ? header->available.load() : 0;
	}
	size_t get_num_named_objects() const;
	void *allocate(size_t bytes)
	{
		return allocate_aligned(bytes, alignof(max_align_t));
	}
	void *allocate_aligned(size_t bytes, size_t alignment)
	{
		writable();
		return header->allocate(bytes, alignment);
	}
	void deallocate(void *p)
	{
		writable();
		header->deallocate(p);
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
		if (!header || !name)
			return {};
		for (auto &r : header->roots) {
			size_t off = r.offset.load(std::memory_order_acquire);
			if (off >= sizeof(segment_header) +
					    sizeof(segment_header::allocation) &&
			    off <= length && !(off % alignof(size_t)) &&
			    !(off % alignof(T)) && sizeof(T) <= length - off &&
			    !strncmp(name, r.name, sizeof(r.name))) {
				auto *p = reinterpret_cast<T *>(
					uintptr_t(header) + off);
				auto count = header->prefix(p).count;
				if (count &&
				    count <= (length - off) / sizeof(T))
					return { p, count };
			}
		}
		return {};
	}
	template <class T> void destroy_ptr(T *p)
	{
		writable();
		header->destroy_ptr(p);
	}
	template <class T> bool destroy(const char *name)
	{
		auto p = find<T>(name).first;
		destroy_ptr(p);
		return p != nullptr;
	}
};
} // namespace bpftime
