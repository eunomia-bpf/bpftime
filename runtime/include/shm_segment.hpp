// SPDX-License-Identifier: MIT
#pragma once
#include "robust_shm_mutex.hpp"
#include <bpftime_runtime_rs.h>
#include <memory>

namespace bpftime
{
enum segment_mode { create_only, open_or_create, open_only, open_read_only };
inline constexpr const char *anonymous_instance = nullptr;

struct segment_header {
	std::atomic<uint64_t> magic;
	size_t size;
	std::atomic<size_t> available;
	robust_shm_recovering_mutex lock;
	alignas(size_t) unsigned char roots[16][72];

	[[noreturn]] static void fail(const char *msg = nullptr);
	void *allocate_aligned(size_t n, size_t a, const std::nothrow_t &) noexcept
	{
		robust_shm_lock_guard g(lock);
		return g.owns_lock() ?
			bpftime_rs_alloc(this, size, sizeof(*this), n, a) :
			nullptr;
	}
	void *allocate(size_t n, size_t a = alignof(max_align_t))
	{
		if (auto p = allocate_aligned(n, a, std::nothrow))
			return p;
		fail();
	}
	void deallocate(void *p) noexcept
	{
		if (!p)
			return;
		robust_shm_lock_guard g(lock);
		if (g.owns_lock())
			bpftime_rs_free(this, size, sizeof(*this),
					uintptr_t(p) - uintptr_t(this));
	}
	static size_t &count(void *p)
	{
		return *reinterpret_cast<size_t *>(uintptr_t(p) - 16);
	}
	template <class T> void destroy_ptr(T *p)
	{
		if (p) {
			std::destroy_n(p, count(p));
			deallocate(p);
		}
	}
	template <class T, class... A>
	T *make(size_t n, const char *name, A &&...args)
	{
		if (n > SIZE_MAX / sizeof(T))
			fail();
		auto p = static_cast<T *>(allocate(n * sizeof(T), alignof(T)));
		auto drop = [this](T *q) { destroy_ptr(q); };
		std::unique_ptr<T, decltype(drop)> guard(p, drop);
		auto &i = count(p);
		for (i = 0; i < n; ++i)
			std::construct_at(p + i, std::forward<A>(args)...);
		if (name) {
			robust_shm_lock_guard g(lock);
			auto off = uintptr_t(p) - uintptr_t(this);
			if (!g.owns_lock())
				fail();
			auto root = bpftime_rs_root(this, size, sizeof(*this),
						    name, off);
			if (!root)
				fail();
			if (root != off)
				return nullptr;
		}
		return guard.release();
	}
};

class managed_shared_memory {
	using H = segment_header;
	struct {
		H *ptr;
		size_t len;
		bool ro, owner;
	} m{};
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
		template <class... A> T *operator()(A &&...args)
		{
			auto p = reuse ? mem.find<T>(name).first : nullptr;
			if (!p)
				p = mem.get_segment_manager()->template make<T>(
					n, name, std::forward<A>(args)...);
			if (!p && reuse)
				p = mem.find<T>(name).first;
			if (!p)
				H::fail("duplicate segment object");
			return p;
		}
	};

    public:
	using segment_manager = H;
	managed_shared_memory() = default;
	managed_shared_memory(segment_mode, const char *, size_t = 0);
	managed_shared_memory &operator=(managed_shared_memory &&other) noexcept
	{
		std::swap(m, other.m);
		return *this;
	}
	~managed_shared_memory();
	static bool remove(const char *);
	static bool exists(const char *) noexcept;
	H *get_segment_manager() const
	{
		if (!m.ptr || m.ro)
			H::fail("no writable segment");
		return m.ptr;
	}
	void *get_address() const { return m.ptr; }
	bool created() const { return m.owner; }
	size_t get_size() const { return m.len; }
	size_t get_free_memory() const { return m.ptr ? m.ptr->available.load() : 0; }
	size_t get_num_named_objects() const
	{
		return bpftime_rs_named(m.ptr, m.len, sizeof(H));
	}
	void *allocate(size_t n) { return get_segment_manager()->allocate(n); }
	void *allocate_aligned(size_t n, size_t a)
	{
		return get_segment_manager()->allocate(n, a);
	}
	void deallocate(void *p) { get_segment_manager()->deallocate(p); }
	template <class T> builder<T> construct(const char *s)
	{
		return { *this, s, false };
	}
	template <class T> builder<T> find_or_construct(const char *s)
	{
		return { *this, s, true };
	}
	template <class T> std::pair<T *, size_t> find(const char *s) const
	{
		auto off = bpftime_rs_root(m.ptr, m.len, sizeof(H), s, 0);
		if (off < sizeof(H) + 32 || off >= m.len || off % 8 ||
		    off % alignof(T))
			return {};
		auto p = reinterpret_cast<T *>(uintptr_t(m.ptr) + off);
		auto n = H::count(p);
		if (!n || n > (m.len - off) / sizeof(T))
			return {};
		return { p, n };
	}
	template <class T> void destroy_ptr(T *p)
	{
		get_segment_manager()->destroy_ptr(p);
	}
	template <class T> bool destroy(const char *s)
	{
		auto p = find<T>(s).first;
		destroy_ptr(p);
		return p != nullptr;
	}
};
} // namespace bpftime
