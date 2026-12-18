/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_FLAT_SHM_HPP
#define _BPFTIME_FLAT_SHM_HPP

#include "robust_shm_mutex.hpp"
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <new>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <utility>

namespace bpftime
{

struct create_only_t {};
struct open_or_create_t {};
struct open_only_t {};
struct anonymous_instance_t {};

inline constexpr create_only_t create_only{};
inline constexpr open_or_create_t open_or_create{};
inline constexpr open_only_t open_only{};
inline constexpr anonymous_instance_t anonymous_instance{};

namespace detail
{
struct shm_errno_guard {
	int saved;
	shm_errno_guard() noexcept : saved(errno) {}
	~shm_errno_guard() { errno = saved; }
};

inline bool &flat_shm_oom_slot() noexcept
{
	static thread_local bool failed = false;
	return failed;
}

inline constexpr size_t shm_align_up(size_t v, size_t a) noexcept
{
	return (v + (a - 1)) & ~(a - 1);
}

inline constexpr size_t shm_align_down(size_t v, size_t a) noexcept
{
	return v & ~(a - 1);
}

inline bool format_shm_path(const char *name, char *out, size_t out_sz) noexcept
{
	if (!name || !*name)
		return false;
	while (*name == '/')
		++name;
	if (!*name)
		return false;
	const size_t nlen = std::strlen(name);
#ifdef __APPLE__
	// Darwin shm_open enforces a 31-byte PSHMNAMLEN limit and hides entries
	// from the filesystem; use a deterministic file under /tmp/bpftime_shm.
	static constexpr const char kPrefix[] = "/tmp/bpftime_shm/";
	constexpr size_t plen = sizeof(kPrefix) - 1;
	if (plen + nlen + 1 > out_sz)
		return false;
	std::memcpy(out, kPrefix, plen);
	for (size_t i = 0; i < nlen; ++i)
		out[plen + i] = (name[i] == '/') ? '_' : name[i];
	out[plen + nlen] = '\0';
#else
	if (1 + nlen + 1 > out_sz)
		return false;
	out[0] = '/';
	for (size_t i = 0; i < nlen; ++i)
		out[1 + i] = (name[i] == '/') ? '_' : name[i];
	out[1 + nlen] = '\0';
#endif
	return true;
}

inline int open_shm_fd(const char *path, int flags, mode_t mode) noexcept
{
#ifdef __APPLE__
	if (flags & O_CREAT)
		::mkdir("/tmp/bpftime_shm", 0777);
	return ::open(path, flags, mode);
#else
	return ::shm_open(path, flags, mode);
#endif
}

inline bool unlink_shm_path(const char *path) noexcept
{
#ifdef __APPLE__
	return ::unlink(path) == 0;
#else
	return ::shm_unlink(path) == 0;
#endif
}
} // namespace detail

inline void flat_shm_clear_oom() noexcept { detail::flat_shm_oom_slot() = false; }
inline void flat_shm_mark_oom() noexcept { detail::flat_shm_oom_slot() = true; }
inline bool flat_shm_has_oom() noexcept { return detail::flat_shm_oom_slot(); }
inline bool flat_shm_consume_oom() noexcept
{
	const bool v = detail::flat_shm_oom_slot();
	detail::flat_shm_oom_slot() = false;
	return v;
}

inline size_t shm_page_size() noexcept
{
	static std::atomic<size_t> cached{ 0 };
	size_t p = cached.load(std::memory_order_relaxed);
	if (p == 0) {
		detail::shm_errno_guard eg;
		long r = ::sysconf(_SC_PAGESIZE);
		p = (r > 0 && (static_cast<size_t>(r) & (static_cast<size_t>(r) - 1)) == 0) ?
			    static_cast<size_t>(r) :
			    4096;
		cached.store(p, std::memory_order_relaxed);
	}
	return p;
}

inline bool shm_remove_segment(const char *name) noexcept
{
	detail::shm_errno_guard eg;
	char path[256];
	if (!detail::format_shm_path(name, path, sizeof(path)))
		return false;
	return detail::unlink_shm_path(path);
}

inline bool shm_segment_exists(const char *name) noexcept
{
	detail::shm_errno_guard eg;
	char path[256];
	if (!detail::format_shm_path(name, path, sizeof(path)))
		return false;
	struct stat st {};
#ifdef __APPLE__
	return ::stat(path, &st) == 0;
#else
	char full[280];
	static constexpr const char kDevShm[] = "/dev/shm";
	constexpr size_t dlen = sizeof(kDevShm) - 1;
	const size_t plen = std::strlen(path);
	if (dlen + plen + 1 > sizeof(full))
		return false;
	std::memcpy(full, kDevShm, dlen);
	std::memcpy(full + dlen, path, plen + 1);
	return ::stat(full, &st) == 0;
#endif
}

struct shared_memory_object {
	static bool remove(const char *name) noexcept
	{
		return shm_remove_segment(name);
	}
};

// Position-independent pointer stored inside shared memory. Stores the signed
// byte delta from `this` to the target so every process maps the same object
// regardless of ASLR base address.
template <typename T> class shm_offset_ptr {
	static constexpr int64_t kNull = std::numeric_limits<int64_t>::min();
	int64_t rel_ = kNull;

	void set_raw(const void *p) noexcept
	{
		if (!p) {
			rel_ = kNull;
			return;
		}
		rel_ = static_cast<int64_t>(reinterpret_cast<intptr_t>(p) -
					    reinterpret_cast<intptr_t>(this));
	}

    public:
	using element_type = T;

	shm_offset_ptr() noexcept = default;
	shm_offset_ptr(std::nullptr_t) noexcept {}
	shm_offset_ptr(T *p) noexcept { set_raw(p); }
	shm_offset_ptr(const shm_offset_ptr &o) noexcept { set_raw(o.get()); }

	template <typename U,
		  typename = std::enable_if_t<std::is_convertible_v<U *, T *>>>
	shm_offset_ptr(const shm_offset_ptr<U> &o) noexcept
	{
		set_raw(o.get());
	}

	shm_offset_ptr &operator=(std::nullptr_t) noexcept
	{
		rel_ = kNull;
		return *this;
	}
	shm_offset_ptr &operator=(T *p) noexcept
	{
		set_raw(p);
		return *this;
	}
	shm_offset_ptr &operator=(const shm_offset_ptr &o) noexcept
	{
		if (this != &o)
			set_raw(o.get());
		return *this;
	}

	T *get() const noexcept
	{
		if (rel_ == kNull)
			return nullptr;
		return reinterpret_cast<T *>(
			reinterpret_cast<intptr_t>(this) +
			static_cast<intptr_t>(rel_));
	}

	explicit operator bool() const noexcept { return rel_ != kNull; }
	bool operator!() const noexcept { return rel_ == kNull; }
	bool operator==(std::nullptr_t) const noexcept { return rel_ == kNull; }
	bool operator!=(std::nullptr_t) const noexcept { return rel_ != kNull; }
	bool operator==(const shm_offset_ptr &o) const noexcept { return get() == o.get(); }
	bool operator!=(const shm_offset_ptr &o) const noexcept { return get() != o.get(); }

	template <typename U = T,
		  typename = std::enable_if_t<!std::is_void_v<U>>>
	U &operator*() const noexcept { return *get(); }
	template <typename U = T,
		  typename = std::enable_if_t<!std::is_void_v<U>>>
	U *operator->() const noexcept { return get(); }
	template <typename U = T,
		  typename = std::enable_if_t<!std::is_void_v<U>>>
	U &operator[](ptrdiff_t idx) const noexcept { return get()[idx]; }
};

// Flat shared-memory segment header & coalescing allocator at offset 0 of
// every mapped segment. All internal allocations serialize on a process-shared
// self-healing mutex with crash-consistent free-list store ordering; named
// lookups (`find_no_lock`) are lock-free.
struct alignas(16) flat_shm_header {
	static constexpr uint64_t kMagic = 0x4250465453484D31ULL; // "BPFTSHM1"
	static constexpr uint32_t kVersion = 1;
	static constexpr size_t kMaxNamed = 32;
	static constexpr size_t kMaxNameLen = 64;

	struct alignas(16) block_hdr {
		std::atomic<uint64_t> size_and_flags; // bit 0 = 1 allocated, 0 free
		std::atomic<uint64_t> next_free; // byte offset from segment base (0 = end)
	};
	static_assert(sizeof(block_hdr) == 16);
	static_assert(std::atomic<uint64_t>::is_always_lock_free);

	struct named_entry {
		std::atomic<uint64_t> offset{ 0 };
		char name[kMaxNameLen]{};
	};

	uint64_t magic = 0;
	uint32_t version = 0;
	std::atomic<uint32_t> ready{ 0 };
	uint64_t segment_size = 0;
	uint64_t heap_start = 0;
	std::atomic<uint64_t> free_head{ 0 };
	mutable robust_shm_recovering_mutex alloc_mutex;
	named_entry named[kMaxNamed];

	uint8_t *base_ptr() noexcept { return reinterpret_cast<uint8_t *>(this); }
	const uint8_t *base_ptr() const noexcept
	{
		return reinterpret_cast<const uint8_t *>(this);
	}
	block_hdr *block_at(uint64_t off) noexcept
	{
		return reinterpret_cast<block_hdr *>(base_ptr() + off);
	}
	const block_hdr *block_at(uint64_t off) const noexcept
	{
		return reinterpret_cast<const block_hdr *>(base_ptr() + off);
	}

	void init(uint64_t total_size) noexcept
	{
		magic = kMagic;
		version = kVersion;
		segment_size = detail::shm_align_down(total_size, 16);
		heap_start = detail::shm_align_up(sizeof(flat_shm_header), 16);
		if (segment_size > heap_start + sizeof(block_hdr)) {
			block_hdr *b =
				::new (base_ptr() + heap_start) block_hdr();
			b->size_and_flags.store(segment_size - heap_start,
						std::memory_order_relaxed);
			b->next_free.store(0, std::memory_order_relaxed);
			free_head.store(heap_start, std::memory_order_release);
		} else {
			free_head.store(0, std::memory_order_release);
		}
		ready.store(1, std::memory_order_release);
	}

	size_t get_free_memory() const noexcept
	{
		if (!alloc_mutex.lock_and_recover())
			return 0;
		size_t avail = 0;
		for (uint64_t cur = free_head.load(std::memory_order_acquire);
		     cur != 0;) {
			const block_hdr *b = block_at(cur);
			avail += static_cast<size_t>(
				b->size_and_flags.load(
					std::memory_order_acquire) &
				~1ULL);
			cur = b->next_free.load(std::memory_order_acquire);
		}
		alloc_mutex.unlock();
		return avail;
	}

	template <typename F> bool atomic_func(F &&fn) noexcept
	{
		if (!alloc_mutex.lock_and_recover())
			return false;
		fn();
		alloc_mutex.unlock();
		return true;
	}

	void *allocate_aligned(size_t bytes, size_t align) noexcept
	{
		if (align < 16)
			align = 16;
		if ((align & (align - 1)) != 0 || bytes > segment_size) {
			flat_shm_mark_oom();
			return nullptr;
		}
		const size_t payload =
			detail::shm_align_up(bytes == 0 ? 16 : bytes, 16);
		if (payload < bytes || payload > segment_size - sizeof(block_hdr)) {
			flat_shm_mark_oom();
			return nullptr;
		}
		size_t alloc_total = sizeof(block_hdr) + payload;

		if (!alloc_mutex.lock_and_recover()) {
			flat_shm_mark_oom();
			return nullptr;
		}
		uint64_t prev_off = 0;
		uint64_t cur_off = free_head.load(std::memory_order_acquire);
		while (cur_off != 0) {
			block_hdr *cur = block_at(cur_off);
			const uint64_t cur_size =
				cur->size_and_flags.load(
					std::memory_order_acquire) &
				~1ULL;
			const uint64_t cur_end = cur_off + cur_size;
			const uint64_t pay_off = detail::shm_align_up(
				cur_off + sizeof(block_hdr), align);
			if (pay_off < cur_off + sizeof(block_hdr) ||
			    pay_off > cur_end || payload > cur_end - pay_off) {
				prev_off = cur_off;
				cur_off = cur->next_free.load(
					std::memory_order_acquire);
				continue;
			}
			const uint64_t hdr_off = pay_off - sizeof(block_hdr);
			const uint64_t prefix_size = hdr_off - cur_off;
			uint64_t alloc_end = hdr_off + alloc_total;
			uint64_t suffix_size = cur_end - alloc_end;
			if (suffix_size < 32) {
				alloc_total += suffix_size;
				alloc_end = cur_end;
				suffix_size = 0;
			}
			const uint64_t old_next =
				cur->next_free.load(std::memory_order_acquire);
			// Crash-consistent update order behind a recovering
			// mutex (any mid-operation SIGKILL leaks at most the
			// in-flight bytes and never leaves overlapping blocks):
			// 1. Initialize unreachable suffix header first.
			if (suffix_size > 0) {
				block_hdr *suf =
					::new (base_ptr() + alloc_end) block_hdr();
				suf->size_and_flags.store(
					suffix_size, std::memory_order_relaxed);
				suf->next_free.store(old_next,
						     std::memory_order_relaxed);
			}
			// 2. Publish free-list split/unlink: shrink prefix
			//    before linking suffix so cur never overlaps suf;
			//    or replace cur with suffix/old_next in one store.
			if (prefix_size > 0) {
				cur->size_and_flags.store(
					prefix_size, std::memory_order_release);
				if (suffix_size > 0) {
					cur->next_free.store(
						alloc_end,
						std::memory_order_release);
				}
			} else {
				std::atomic<uint64_t> *pred_link =
					prev_off == 0 ?
						&free_head :
						&block_at(prev_off)->next_free;
				pred_link->store(
					suffix_size > 0 ? alloc_end : old_next,
					std::memory_order_release);
			}
			// 3. Mark the now-unlinked allocated header with
			//    release stores so neither store hoists above step 2.
			std::atomic_signal_fence(std::memory_order_acq_rel);
			block_hdr *ah =
				prefix_size > 0 ?
					::new (base_ptr() + hdr_off) block_hdr() :
					cur;
			ah->size_and_flags.store(alloc_total | 1ULL,
						 std::memory_order_release);
			ah->next_free.store(0, std::memory_order_release);
			alloc_mutex.unlock();
			return base_ptr() + pay_off;
		}
		alloc_mutex.unlock();
		flat_shm_mark_oom();
		return nullptr;
	}

	void *allocate(size_t bytes) noexcept
	{
		return allocate_aligned(bytes, 16);
	}

	void deallocate(void *ptr) noexcept
	{
		if (!ptr)
			return;
		const auto *p = static_cast<const uint8_t *>(ptr);
		const uint8_t *base = base_ptr();
		if (p < base + heap_start + sizeof(block_hdr) ||
		    p >= base + segment_size)
			return;
		const uint64_t blk_off =
			static_cast<uint64_t>(p - base) - sizeof(block_hdr);
		if ((blk_off & 15ULL) != 0)
			return;
		if (!alloc_mutex.lock_and_recover())
			return;
		block_hdr *blk = block_at(blk_off);
		const uint64_t raw_hdr =
			blk->size_and_flags.load(std::memory_order_acquire);
		if ((raw_hdr & 1ULL) == 0) {
			alloc_mutex.unlock();
			return;
		}
		const uint64_t blk_size = raw_hdr & ~1ULL;
		if (blk_size < sizeof(block_hdr) || (blk_size & 15ULL) != 0 ||
		    blk_size > segment_size - blk_off) {
			alloc_mutex.unlock();
			return;
		}

		uint64_t prev_off = 0;
		uint64_t cur_off = free_head.load(std::memory_order_acquire);
		while (cur_off != 0 && cur_off < blk_off) {
			prev_off = cur_off;
			cur_off = block_at(cur_off)->next_free.load(
				std::memory_order_acquire);
		}
		block_hdr *prev = prev_off ? block_at(prev_off) : nullptr;
		const uint64_t prev_size =
			prev ? (prev->size_and_flags.load(
					std::memory_order_acquire) &
				~1ULL) :
			       0;
		if ((prev && prev_off + prev_size > blk_off) ||
		    (cur_off != 0 && blk_off + blk_size > cur_off)) {
			alloc_mutex.unlock();
			return;
		}
		const bool merge_prev =
			prev && (prev_off + prev_size == blk_off);
		const bool merge_next =
			(cur_off != 0) && (blk_off + blk_size == cur_off);
		uint64_t merged_size = blk_size;
		uint64_t merged_next = cur_off;
		if (merge_next) {
			block_hdr *cur = block_at(cur_off);
			merged_size += (cur->size_and_flags.load(
						std::memory_order_acquire) &
					~1ULL);
			merged_next =
				cur->next_free.load(std::memory_order_acquire);
		}

		// Crash-consistent insertion/coalescing order:
		if (merge_prev) {
			// Unlink cur before expanding prev so a SIGKILL in
			// between leaks blk+cur instead of leaving prev
			// overlapping a still-linked cur.
			blk->size_and_flags.store(0, std::memory_order_relaxed);
			if (merge_next) {
				prev->next_free.store(
					merged_next, std::memory_order_release);
			}
			prev->size_and_flags.store(prev_size + merged_size,
						   std::memory_order_release);
		} else {
			// Prepare unreachable blk without mutating cur, then
			// atomically link blk (replacing cur if merge_next).
			blk->size_and_flags.store(merged_size,
						  std::memory_order_relaxed);
			blk->next_free.store(merged_next,
					     std::memory_order_relaxed);
			std::atomic<uint64_t> *pred_link =
				prev ? &prev->next_free : &free_head;
			pred_link->store(blk_off, std::memory_order_release);
		}
		alloc_mutex.unlock();
	}

	size_t get_num_named_objects() const noexcept
	{
		size_t count = 0;
		for (size_t i = 0; i < kMaxNamed; ++i) {
			if (named[i].offset.load(std::memory_order_acquire) != 0)
				++count;
		}
		return count;
	}

	// Lock-free lookup of root named objects (named slots are only mutated
	// during server session setup/teardown).
	template <typename T>
	std::pair<T *, size_t> find_no_lock(const char *name) const noexcept
	{
		if (!name || !*name)
			return { nullptr, 0 };
		for (size_t i = 0; i < kMaxNamed; ++i) {
			const uint64_t off =
				named[i].offset.load(std::memory_order_acquire);
			if (off != 0 &&
			    std::strncmp(named[i].name, name, kMaxNameLen) == 0) {
				return { reinterpret_cast<T *>(
						 const_cast<uint8_t *>(base_ptr()) +
						 off),
					 1 };
			}
		}
		return { nullptr, 0 };
	}

	// Returns true if registered, or sets *existing_out when already present.
	bool register_named(const char *name, void *ptr,
			    void **existing_out = nullptr) noexcept
	{
		if (existing_out)
			*existing_out = nullptr;
		if (!name || !*name || !ptr)
			return false;
		const size_t nlen = std::strlen(name);
		if (nlen >= kMaxNameLen)
			return false;
		const uint64_t off = static_cast<uint64_t>(
			static_cast<uint8_t *>(ptr) - base_ptr());
		if (!alloc_mutex.lock_and_recover())
			return false;
		size_t free_idx = kMaxNamed;
		for (size_t i = 0; i < kMaxNamed; ++i) {
			const uint64_t cur =
				named[i].offset.load(std::memory_order_relaxed);
			if (cur != 0) {
				if (std::strncmp(named[i].name, name,
						 kMaxNameLen) == 0) {
					if (existing_out)
						*existing_out = base_ptr() + cur;
					alloc_mutex.unlock();
					return false;
				}
			} else if (free_idx == kMaxNamed) {
				free_idx = i;
			}
		}
		if (free_idx == kMaxNamed) {
			alloc_mutex.unlock();
			flat_shm_mark_oom();
			return false;
		}
		std::memcpy(named[free_idx].name, name, nlen + 1);
		named[free_idx].offset.store(off, std::memory_order_release);
		alloc_mutex.unlock();
		return true;
	}

	void unregister_ptr(void *ptr) noexcept
	{
		if (!ptr)
			return;
		const auto *p = static_cast<const uint8_t *>(ptr);
		const uint8_t *base = base_ptr();
		if (p < base + heap_start || p >= base + segment_size)
			return;
		const uint64_t off = static_cast<uint64_t>(p - base);
		bool found = false;
		for (size_t i = 0; i < kMaxNamed; ++i) {
			if (named[i].offset.load(std::memory_order_acquire) == off) {
				found = true;
				break;
			}
		}
		if (!found || !alloc_mutex.lock_and_recover())
			return;
		for (size_t i = 0; i < kMaxNamed; ++i) {
			if (named[i].offset.load(std::memory_order_relaxed) == off) {
				named[i].offset.store(
					0, std::memory_order_release);
				named[i].name[0] = '\0';
				break;
			}
		}
		alloc_mutex.unlock();
	}

	template <typename T> void destroy_ptr(T *ptr) noexcept
	{
		if (!ptr)
			return;
		unregister_ptr(ptr);
		ptr->~T();
		deallocate(ptr);
	}
};

// Position-independent owning vector backed by flat_shm_header.
// Never throws; OOM marks the thread-local OOM flag and returns false.
template <typename T, bool PageAligned = false> class shm_vector {
	shm_offset_ptr<flat_shm_header> hdr_;
	shm_offset_ptr<T> data_;
	size_t size_ = 0;
	size_t cap_ = 0;

	static size_t alloc_align() noexcept
	{
		if constexpr (PageAligned)
			return shm_page_size();
		else
			return alignof(T) < 16 ? 16 : alignof(T);
	}

	void destroy_range(T *p, size_t n) noexcept
	{
		if constexpr (!std::is_trivially_destructible_v<T>) {
			for (size_t i = n; i > 0; --i)
				p[i - 1].~T();
		}
	}

	bool grow_to(size_t new_cap) noexcept
	{
		flat_shm_header *h = hdr_.get();
		if (!h || new_cap > std::numeric_limits<size_t>::max() / sizeof(T)) {
			flat_shm_mark_oom();
			return false;
		}
		void *raw = h->allocate_aligned(new_cap * sizeof(T), alloc_align());
		if (!raw)
			return false;
		T *np = static_cast<T *>(raw);
		T *op = data_.get();
		if (op && size_ > 0) {
			if constexpr (std::is_trivially_copyable_v<T>) {
				std::memcpy(np, op, size_ * sizeof(T));
			} else {
				for (size_t i = 0; i < size_; ++i) {
					::new (np + i) T(std::move(op[i]));
					op[i].~T();
				}
			}
		}
		// Publish populated buffer before updating data_/cap_ and
		// freeing op so a crash in between only leaks one block instead
		// of leaving data_ pointing at freed memory or oversizing cap_.
		std::atomic_thread_fence(std::memory_order_release);
		data_ = np;
		std::atomic_thread_fence(std::memory_order_release);
		cap_ = new_cap;
		std::atomic_thread_fence(std::memory_order_release);
		if (op)
			h->deallocate(op);
		return true;
	}

	int prepare_resize(size_t n) noexcept
	{
		if (n == size_)
			return 0;
		if (n < size_) {
			if (T *p = data_.get())
				destroy_range(p + n, size_ - n);
			size_ = n;
			return 0;
		}
		return (n > cap_ && !grow_to(n)) ? -1 : 1;
	}

    public:
	using value_type = T;
	using size_type = size_t;

	explicit shm_vector(flat_shm_header *hdr) noexcept : hdr_(hdr) {}
	shm_vector(size_t count, flat_shm_header *hdr) noexcept : hdr_(hdr)
	{
		if (count > 0)
			(void)resize(count);
	}
	shm_vector(size_t count, const T &val, flat_shm_header *hdr) noexcept
		: hdr_(hdr)
	{
		if (count > 0)
			(void)resize(count, val);
	}

	shm_vector(const shm_vector &) = delete;
	shm_vector &operator=(const shm_vector &) = delete;

	shm_vector(shm_vector &&o) noexcept
		: hdr_(o.hdr_.get()), data_(o.data_.get()), size_(o.size_),
		  cap_(o.cap_)
	{
		o.data_ = nullptr;
		o.size_ = 0;
		o.cap_ = 0;
	}

	shm_vector &operator=(shm_vector &&o) noexcept
	{
		if (this == &o)
			return *this;
		reset();
		hdr_ = o.hdr_.get();
		data_ = o.data_.get();
		size_ = o.size_;
		cap_ = o.cap_;
		o.data_ = nullptr;
		o.size_ = 0;
		o.cap_ = 0;
		return *this;
	}

	~shm_vector() { reset(); }

	void reset() noexcept
	{
		T *p = data_.get();
		const size_t n = size_;
		if (p)
			destroy_range(p, n);
		data_ = nullptr;
		size_ = 0;
		cap_ = 0;
		std::atomic_thread_fence(std::memory_order_release);
		if (p) {
			if (flat_shm_header *h = hdr_.get())
				h->deallocate(p);
		}
	}

	bool resize(size_t n) noexcept
	{
		const int st = prepare_resize(n);
		if (st <= 0)
			return st == 0;
		T *p = data_.get();
		if constexpr (std::is_trivially_default_constructible_v<T> &&
			      std::is_trivially_copyable_v<T>) {
			std::memset(p + size_, 0, (n - size_) * sizeof(T));
		} else {
			for (size_t i = size_; i < n; ++i)
				::new (p + i) T();
		}
		size_ = n;
		return true;
	}

	bool resize(size_t n, const T &val) noexcept
	{
		const int st = prepare_resize(n);
		if (st <= 0)
			return st == 0;
		T *p = data_.get();
		for (size_t i = size_; i < n; ++i)
			::new (p + i) T(val);
		size_ = n;
		return true;
	}

	bool assign(const T *first, const T *last) noexcept
	{
		const size_t n =
			(first && last && last >= first) ?
				static_cast<size_t>(last - first) :
				0;
		if (T *p = data_.get())
			destroy_range(p, size_);
		size_ = 0;
		if (n == 0)
			return true;
		if (n > cap_ && !grow_to(n))
			return false;
		T *p = data_.get();
		if constexpr (std::is_trivially_copyable_v<T>) {
			std::memcpy(p, first, n * sizeof(T));
		} else {
			for (size_t i = 0; i < n; ++i)
				::new (p + i) T(first[i]);
		}
		size_ = n;
		return true;
	}

	T *data() noexcept { return data_.get(); }
	const T *data() const noexcept { return data_.get(); }
	size_t size() const noexcept { return size_; }
	bool empty() const noexcept { return size_ == 0; }
	T &operator[](size_t i) noexcept { return data_.get()[i]; }
	const T &operator[](size_t i) const noexcept { return data_.get()[i]; }
	T &at(size_t i) noexcept { return data_.get()[i]; }
	const T &at(size_t i) const noexcept { return data_.get()[i]; }
	T *begin() noexcept { return data_.get(); }
	T *end() noexcept { return data_.get() + size_; }
	const T *begin() const noexcept { return data_.get(); }
	const T *end() const noexcept { return data_.get() + size_; }
};

// Position-independent NUL-terminated string backed by shm_vector<char>.
class shm_string {
	shm_vector<char> buf_;

    public:
	explicit shm_string(flat_shm_header *hdr) noexcept : buf_(hdr) {}
	shm_string(const char *s, flat_shm_header *hdr) noexcept : buf_(hdr)
	{
		if (s)
			(void)assign(s, std::strlen(s));
	}
	shm_string(std::string_view sv, flat_shm_header *hdr) noexcept
		: buf_(hdr)
	{
		(void)assign(sv.data(), sv.size());
	}

	shm_string(const shm_string &) = delete;
	shm_string &operator=(const shm_string &) = delete;
	shm_string(shm_string &&) noexcept = default;
	shm_string &operator=(shm_string &&) noexcept = default;

	bool assign(const char *s, size_t n) noexcept
	{
		if (n == 0) {
			if (char *p = buf_.data())
				p[0] = '\0';
			return buf_.resize(0);
		}
		if (!buf_.resize(n + 1))
			return false;
		char *p = buf_.data();
		if (!p)
			return false;
		std::memcpy(p, s, n);
		p[n] = '\0';
		return true;
	}

	const char *c_str() const noexcept
	{
		const char *p = buf_.data();
		return (p && !buf_.empty()) ? p : "";
	}
	const char *data() const noexcept { return c_str(); }
	size_t size() const noexcept
	{
		return buf_.empty() ? 0 : buf_.size() - 1;
	}
	bool empty() const noexcept { return size() == 0; }
	operator std::string_view() const noexcept
	{
		return std::string_view(c_str(), size());
	}
	bool operator==(std::string_view sv) const noexcept
	{
		return std::string_view(c_str(), size()) == sv;
	}
};

inline std::string_view format_as(const shm_string &s) noexcept
{
	return static_cast<std::string_view>(s);
}

// Position-independent unique pointer owning an object allocated in SHM.
template <typename T> class shm_unique_ptr {
	shm_offset_ptr<flat_shm_header> hdr_;
	shm_offset_ptr<T> ptr_;

    public:
	shm_unique_ptr() noexcept = default;
	shm_unique_ptr(std::nullptr_t) noexcept {}
	shm_unique_ptr(T *ptr, flat_shm_header *hdr) noexcept
		: hdr_(hdr), ptr_(ptr)
	{
	}

	shm_unique_ptr(const shm_unique_ptr &) = delete;
	shm_unique_ptr &operator=(const shm_unique_ptr &) = delete;

	shm_unique_ptr(shm_unique_ptr &&o) noexcept
		: hdr_(o.hdr_.get()), ptr_(o.ptr_.get())
	{
		o.ptr_ = nullptr;
	}
	shm_unique_ptr &operator=(shm_unique_ptr &&o) noexcept
	{
		if (this != &o) {
			reset();
			hdr_ = o.hdr_.get();
			ptr_ = o.ptr_.get();
			o.ptr_ = nullptr;
		}
		return *this;
	}

	~shm_unique_ptr() { reset(); }

	void reset(T *p = nullptr) noexcept
	{
		T *old = ptr_.get();
		ptr_ = p;
		std::atomic_thread_fence(std::memory_order_release);
		if (old) {
			if (flat_shm_header *h = hdr_.get())
				h->destroy_ptr(old);
		}
	}

	T *get() const noexcept { return ptr_.get(); }
	T &operator*() const noexcept { return *ptr_.get(); }
	T *operator->() const noexcept { return ptr_.get(); }
	explicit operator bool() const noexcept { return static_cast<bool>(ptr_); }
};

template <typename T> struct shm_construct_proxy {
	flat_shm_header *hdr;
	const char *name;
	bool find_first;

	template <typename... Args> T *operator()(Args &&...args) const noexcept
	{
		if (!hdr) {
			flat_shm_mark_oom();
			return nullptr;
		}
		if (find_first && name) {
			if (auto ex = hdr->find_no_lock<T>(name); ex.first)
				return ex.first;
		}
		const size_t align = alignof(T) < 16 ? 16 : alignof(T);
		void *raw = hdr->allocate_aligned(sizeof(T), align);
		if (!raw)
			return nullptr;
		const bool prev_oom = flat_shm_has_oom();
		flat_shm_clear_oom();
		T *obj = ::new (raw) T(std::forward<Args>(args)...);
		if (flat_shm_consume_oom()) {
			obj->~T();
			hdr->deallocate(raw);
			flat_shm_mark_oom();
			return nullptr;
		}
		if (prev_oom)
			flat_shm_mark_oom();
		if (name) {
			void *existing = nullptr;
			if (!hdr->register_named(name, obj, &existing)) {
				obj->~T();
				hdr->deallocate(raw);
				if (find_first && existing)
					return static_cast<T *>(existing);
				return nullptr;
			}
		}
		return obj;
	}
};

// Direct POSIX shared-memory segment replacing boost::interprocess::managed_shared_memory.
// Reports open/create/allocation failures via ok() / error() / OOM flag instead
// of Boost exceptions.
class managed_shared_memory {
	void *addr_ = nullptr;
	size_t size_ = 0;
	int err_ = 0;

	static int open_fd_create(const char *path, size_t size, int &fd_out) noexcept
	{
		if (size < sizeof(flat_shm_header) + 64)
			return -EINVAL;
		int fd = detail::open_shm_fd(
			path, O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0666);
		if (fd < 0)
			return -errno;
		if (::ftruncate(fd, static_cast<off_t>(size)) != 0) {
			const int e = errno;
			::close(fd);
			detail::unlink_shm_path(path);
			return -e;
		}
		fd_out = fd;
		return 0;
	}

	static int open_fd_existing(const char *path, int &fd_out,
				    size_t &size_out) noexcept
	{
		int fd = detail::open_shm_fd(path, O_RDWR | O_CLOEXEC, 0);
		if (fd < 0)
			return -errno;
		struct stat st {};
		for (int i = 0; i < 500; ++i) {
			if (::fstat(fd, &st) != 0) {
				const int e = errno;
				::close(fd);
				return -e;
			}
			if (static_cast<size_t>(st.st_size) >=
			    sizeof(flat_shm_header))
				break;
			::usleep(100);
		}
		if (static_cast<size_t>(st.st_size) < sizeof(flat_shm_header)) {
			::close(fd);
			return -EINVAL;
		}
		fd_out = fd;
		size_out = static_cast<size_t>(st.st_size);
		return 0;
	}

	void init_create(const char *name, size_t size) noexcept
	{
		detail::shm_errno_guard eg;
		char path[256];
		if (!detail::format_shm_path(name, path, sizeof(path))) {
			err_ = -EINVAL;
			return;
		}
		int fd = -1;
		int rc = open_fd_create(path, size, fd);
		if (rc < 0) {
			err_ = rc;
			return;
		}
		void *p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE,
				 MAP_SHARED, fd, 0);
		const int map_err = errno;
		::close(fd);
		if (p == MAP_FAILED) {
			detail::unlink_shm_path(path);
			err_ = -map_err;
			return;
		}
		addr_ = p;
		size_ = size;
		auto *hdr = ::new (addr_) flat_shm_header();
		hdr->init(size_);
		err_ = 0;
	}

	void init_open(const char *name) noexcept
	{
		detail::shm_errno_guard eg;
		char path[256];
		if (!detail::format_shm_path(name, path, sizeof(path))) {
			err_ = -EINVAL;
			return;
		}
		int fd = -1;
		size_t sz = 0;
		int rc = open_fd_existing(path, fd, sz);
		if (rc < 0) {
			err_ = rc;
			return;
		}
		void *p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE,
				 MAP_SHARED, fd, 0);
		const int map_err = errno;
		::close(fd);
		if (p == MAP_FAILED) {
			err_ = -map_err;
			return;
		}
		auto *hdr = static_cast<flat_shm_header *>(p);
		for (int i = 0; i < 500; ++i) {
			if (hdr->ready.load(std::memory_order_acquire) == 1)
				break;
			::usleep(100);
		}
		if (hdr->ready.load(std::memory_order_acquire) != 1 ||
		    hdr->magic != flat_shm_header::kMagic ||
		    hdr->version != flat_shm_header::kVersion ||
		    hdr->segment_size > sz) {
			::munmap(p, sz);
			err_ = -EINVAL;
			return;
		}
		addr_ = p;
		size_ = sz;
		err_ = 0;
	}

    public:
	using segment_manager = flat_shm_header;

	managed_shared_memory() noexcept = default;
	managed_shared_memory(create_only_t, const char *name,
			      size_t size) noexcept
	{
		init_create(name, size);
	}
	managed_shared_memory(open_only_t, const char *name) noexcept
	{
		init_open(name);
	}
	managed_shared_memory(open_or_create_t, const char *name,
			      size_t size) noexcept
	{
		init_create(name, size);
		if (err_ == -EEXIST) {
			err_ = 0;
			init_open(name);
		}
	}

	managed_shared_memory(const managed_shared_memory &) = delete;
	managed_shared_memory &operator=(const managed_shared_memory &) = delete;

	managed_shared_memory(managed_shared_memory &&o) noexcept
		: addr_(o.addr_), size_(o.size_), err_(o.err_)
	{
		o.addr_ = nullptr;
		o.size_ = 0;
		o.err_ = 0;
	}
	managed_shared_memory &operator=(managed_shared_memory &&o) noexcept
	{
		if (this != &o) {
			close_mapping();
			addr_ = o.addr_;
			size_ = o.size_;
			err_ = o.err_;
			o.addr_ = nullptr;
			o.size_ = 0;
			o.err_ = 0;
		}
		return *this;
	}

	~managed_shared_memory() { close_mapping(); }

	void close_mapping() noexcept
	{
		if (addr_) {
			detail::shm_errno_guard eg;
			::munmap(addr_, size_);
			addr_ = nullptr;
			size_ = 0;
		}
	}

	bool ok() const noexcept { return addr_ != nullptr && err_ == 0; }
	int error() const noexcept { return err_; }

	void *get_address() const noexcept { return addr_; }
	size_t get_size() const noexcept { return size_; }
	size_t get_free_memory() const noexcept
	{
		auto *h = get_segment_manager();
		return h ? h->get_free_memory() : 0;
	}
	size_t get_num_named_objects() const noexcept
	{
		auto *h = get_segment_manager();
		return h ? h->get_num_named_objects() : 0;
	}

	segment_manager *get_segment_manager() const noexcept
	{
		return static_cast<segment_manager *>(addr_);
	}

	void *allocate(size_t bytes) noexcept
	{
		auto *h = get_segment_manager();
		if (!h) {
			flat_shm_mark_oom();
			return nullptr;
		}
		return h->allocate(bytes);
	}
	void deallocate(void *ptr) noexcept
	{
		if (auto *h = get_segment_manager())
			h->deallocate(ptr);
	}

	template <typename T>
	shm_construct_proxy<T> construct(const char *name) noexcept
	{
		return { get_segment_manager(), name, false };
	}
	template <typename T>
	shm_construct_proxy<T> construct(anonymous_instance_t) noexcept
	{
		return { get_segment_manager(), nullptr, false };
	}
	template <typename T>
	shm_construct_proxy<T> find_or_construct(const char *name) noexcept
	{
		return { get_segment_manager(), name, true };
	}
	template <typename T>
	std::pair<T *, size_t> find(const char *name) const noexcept
	{
		auto *h = get_segment_manager();
		return h ? h->find_no_lock<T>(name) : std::pair<T *, size_t>{ nullptr, 0 };
	}
	template <typename T> void destroy_ptr(T *ptr) noexcept
	{
		if (auto *h = get_segment_manager())
			h->destroy_ptr(ptr);
	}
};

} // namespace bpftime

#endif // _BPFTIME_FLAT_SHM_HPP
