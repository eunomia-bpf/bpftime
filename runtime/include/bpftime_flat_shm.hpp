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

inline constexpr struct create_only_t {
} create_only{};
inline constexpr struct open_or_create_t {
} open_or_create{};
inline constexpr struct open_only_t {
} open_only{};
inline constexpr struct anonymous_instance_t {
} anonymous_instance{};

namespace detail
{

inline bool &flat_shm_oom_slot() noexcept
{
	static thread_local bool failed = false;
	return failed;
}

inline constexpr size_t shm_align_up(size_t v, size_t a) noexcept
{
	return (v + (a - 1)) & ~(a - 1);
}

#ifdef __APPLE__
// Avoid Darwin's 31-byte PSHMNAMLEN limit on shm_open.
inline constexpr std::string_view kShmPrefix = "/tmp/bpftime_shm/";
inline int open_shm_fd(const char *p, int flags, mode_t mode) noexcept
{
	if (flags & O_CREAT)
		::mkdir("/tmp/bpftime_shm", 0777);
	return ::open(p, flags, mode);
}
inline bool unlink_shm_path(const char *p) noexcept
{
	return ::unlink(p) == 0;
}
inline bool stat_shm_path(const char *p) noexcept
{
	struct stat st {};
	return ::stat(p, &st) == 0;
}
#else
inline constexpr std::string_view kShmPrefix = "/";
inline int open_shm_fd(const char *p, int flags, mode_t mode) noexcept
{
	return ::shm_open(p, flags, mode);
}
inline bool unlink_shm_path(const char *p) noexcept
{
	return ::shm_unlink(p) == 0;
}
inline bool stat_shm_path(const char *p) noexcept
{
	char full[280] = "/dev/shm";
	const size_t plen = std::strlen(p);
	if (8 + plen + 1 > sizeof(full))
		return false;
	std::memcpy(full + 8, p, plen + 1);
	struct stat st {};
	return ::stat(full, &st) == 0;
}
#endif

inline bool format_shm_path(const char *name, char *out, size_t out_sz) noexcept
{
	if (!name)
		return false;
	while (*name == '/')
		++name;
	if (!*name)
		return false;
	const size_t nlen = std::strlen(name);
	if (kShmPrefix.size() + nlen + 1 > out_sz)
		return false;
	std::memcpy(out, kShmPrefix.data(), kShmPrefix.size());
	for (size_t i = 0; i < nlen; ++i)
		out[kShmPrefix.size() + i] = (name[i] == '/') ? '_' : name[i];
	out[kShmPrefix.size() + nlen] = '\0';
	return true;
}
} // namespace detail

inline void flat_shm_clear_oom() noexcept
{
	detail::flat_shm_oom_slot() = false;
}
inline void flat_shm_mark_oom() noexcept
{
	detail::flat_shm_oom_slot() = true;
}
inline bool flat_shm_has_oom() noexcept
{
	return detail::flat_shm_oom_slot();
}
inline bool flat_shm_consume_oom() noexcept
{
	return std::exchange(detail::flat_shm_oom_slot(), false);
}

inline size_t shm_page_size() noexcept
{
	static std::atomic<size_t> cached{ 0 };
	if (size_t p = cached.load(std::memory_order_relaxed))
		return p;
	long r = ::sysconf(_SC_PAGESIZE);
	size_t p = (r > 0 && (size_t(r) & (size_t(r) - 1)) == 0) ? size_t(r) :
								   4096;
	cached.store(p, std::memory_order_relaxed);
	return p;
}

inline bool shm_remove_segment(const char *name) noexcept
{
	char path[256];
	return detail::format_shm_path(name, path, sizeof(path)) &&
	       detail::unlink_shm_path(path);
}

inline bool shm_segment_exists(const char *name) noexcept
{
	char path[256];
	return detail::format_shm_path(name, path, sizeof(path)) &&
	       detail::stat_shm_path(path);
}

struct shared_memory_object {
	static bool remove(const char *name) noexcept
	{
		return shm_remove_segment(name);
	}
};

// ASLR-safe relative pointer stored inside shared memory (signed delta from
// `this`).
template <typename T> class shm_offset_ptr {
	static constexpr int64_t kNull = std::numeric_limits<int64_t>::min();
	int64_t rel_ = kNull;

	void set(const void *p) noexcept
	{
		rel_ = p ? static_cast<int64_t>(
				   reinterpret_cast<intptr_t>(p) -
				   reinterpret_cast<intptr_t>(this)) :
			   kNull;
	}

    public:
	shm_offset_ptr(T *p = nullptr) noexcept
	{
		set(p);
	}
	shm_offset_ptr(const shm_offset_ptr &o) noexcept
	{
		set(o.get());
	}
	shm_offset_ptr &operator=(T *p) noexcept
	{
		set(p);
		return *this;
	}
	shm_offset_ptr &operator=(const shm_offset_ptr &o) noexcept
	{
		set(o.get());
		return *this;
	}

	T *get() const noexcept
	{
		return rel_ == kNull ?
			       nullptr :
			       reinterpret_cast<T *>(
				       reinterpret_cast<intptr_t>(this) +
				       static_cast<intptr_t>(rel_));
	}
	explicit operator bool() const noexcept
	{
		return rel_ != kNull;
	}
	template <typename U = T,
		  typename = std::enable_if_t<!std::is_void_v<U>>>
	U *operator->() const noexcept
	{
		return get();
	}
};

// Segment header & crash-consistent coalescing allocator at offset 0 of every
// mapped segment. Allocations serialize on a self-healing robust mutex with
// release-ordered free-list updates; root lookups (`find_no_lock`) are
// lock-free.
struct alignas(16) flat_shm_header {
	static constexpr uint64_t kMagic = 0x4250465453484D31ULL; // "BPFTSHM1"
	static constexpr uint32_t kVersion = 1;
	static constexpr size_t kMaxNamed = 32, kMaxNameLen = 64;
	static constexpr auto kAcq = std::memory_order_acquire;
	static constexpr auto kRel = std::memory_order_release;
	static constexpr auto kRlx = std::memory_order_relaxed;

	struct alignas(16) block_hdr {
		std::atomic<uint64_t> size_and_flags; // bit 0 = 1 allocated, 0
						      // free
		std::atomic<uint64_t> next_free; // byte offset from segment
						 // base (0 = end)
	};
	static_assert(sizeof(block_hdr) == 16 &&
		      std::atomic<uint64_t>::is_always_lock_free);

	struct named_entry {
		std::atomic<uint64_t> offset{ 0 };
		char name[kMaxNameLen]{};
	};

	uint64_t magic = 0;
	uint32_t version = 0;
	std::atomic<uint32_t> ready{ 0 };
	uint64_t segment_size = 0, heap_start = 0;
	std::atomic<uint64_t> free_head{ 0 };
	mutable robust_shm_recovering_mutex alloc_mutex;
	named_entry named[kMaxNamed];

	uint8_t *base_ptr() noexcept
	{
		return reinterpret_cast<uint8_t *>(this);
	}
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
		segment_size = total_size & ~15ULL;
		heap_start = detail::shm_align_up(sizeof(flat_shm_header), 16);
		if (segment_size > heap_start + sizeof(block_hdr)) {
			auto *b = ::new (base_ptr() + heap_start) block_hdr();
			b->size_and_flags.store(segment_size - heap_start,
						kRlx);
			b->next_free.store(0, kRlx);
			free_head.store(heap_start, kRel);
		} else {
			free_head.store(0, kRel);
		}
		ready.store(1, kRel);
	}

	size_t get_free_memory() const noexcept
	{
		robust_shm_lock_guard g(alloc_mutex);
		size_t avail = 0;
		if (g.owns_lock())
			for (uint64_t cur = free_head.load(kAcq); cur;
			     cur = block_at(cur)->next_free.load(kAcq))
				avail += static_cast<size_t>(
					block_at(cur)->size_and_flags.load(
						kAcq) &
					~1ULL);
		return avail;
	}

	template <typename F> bool atomic_func(F &&fn) noexcept
	{
		robust_shm_lock_guard g(alloc_mutex);
		if (g.owns_lock())
			fn();
		return g.owns_lock();
	}

	void *allocate_aligned(size_t bytes, size_t align = 16) noexcept
	{
		if (align < 16)
			align = 16;
		const size_t payload =
			detail::shm_align_up(bytes ? bytes : 16, 16);
		if ((align & (align - 1)) != 0 ||
		    segment_size <= sizeof(block_hdr) || bytes > segment_size ||
		    payload < bytes ||
		    payload > segment_size - sizeof(block_hdr))
			return flat_shm_mark_oom(), nullptr;
		robust_shm_lock_guard g(alloc_mutex);
		if (!g.owns_lock())
			return flat_shm_mark_oom(), nullptr;
		size_t alloc_total = sizeof(block_hdr) + payload;
		for (uint64_t prev_off = 0, cur_off = free_head.load(kAcq);
		     cur_off;) {
			block_hdr *cur = block_at(cur_off);
			const uint64_t cur_end =
				cur_off +
				(cur->size_and_flags.load(kAcq) & ~1ULL);
			const uint64_t old_next = cur->next_free.load(kAcq);
			const uint64_t pay_off = detail::shm_align_up(
				cur_off + sizeof(block_hdr), align);
			if (pay_off < cur_off + sizeof(block_hdr) ||
			    pay_off > cur_end || payload > cur_end - pay_off) {
				prev_off = cur_off;
				cur_off = old_next;
				continue;
			}
			const uint64_t hdr_off = pay_off - sizeof(block_hdr),
				       prefix = hdr_off - cur_off;
			uint64_t alloc_end = hdr_off + alloc_total,
				 suffix = cur_end - alloc_end;
			if (suffix < 32) {
				alloc_total += suffix;
				alloc_end = cur_end;
				suffix = 0;
			}
			// Crash-consistent split/unlink (SIGKILL can only leak,
			// never overlap):
			// 1. Initialize unreachable suffix header first.
			if (suffix) {
				auto *suf = ::new (base_ptr() + alloc_end)
					block_hdr();
				suf->size_and_flags.store(suffix, kRlx);
				suf->next_free.store(old_next, kRlx);
			}
			// 2. Shrink prefix before linking suffix, or replace
			// cur in one store.
			if (prefix) {
				cur->size_and_flags.store(prefix, kRel);
				if (suffix)
					cur->next_free.store(alloc_end, kRel);
			} else {
				(prev_off ? block_at(prev_off)->next_free :
					    free_head)
					.store(suffix ? alloc_end : old_next,
					       kRel);
			}
			// 3. Mark unlinked allocated header (release prevents
			// hoisting above step 2).
			std::atomic_signal_fence(std::memory_order_acq_rel);
			block_hdr *ah = prefix ? ::new (base_ptr() + hdr_off)
							 block_hdr() :
						 cur;
			ah->size_and_flags.store(alloc_total | 1ULL, kRel);
			ah->next_free.store(0, kRel);
			return base_ptr() + pay_off;
		}
		return flat_shm_mark_oom(), nullptr;
	}

	void deallocate(void *ptr) noexcept
	{
		const auto *p = static_cast<const uint8_t *>(ptr);
		if (!p || p < base_ptr() + heap_start + sizeof(block_hdr) ||
		    p >= base_ptr() + segment_size)
			return;
		const uint64_t blk_off = static_cast<uint64_t>(p - base_ptr()) -
					 sizeof(block_hdr);
		if ((blk_off & 15ULL) != 0)
			return;
		robust_shm_lock_guard g(alloc_mutex);
		if (!g.owns_lock())
			return;
		block_hdr *blk = block_at(blk_off);
		const uint64_t raw_hdr = blk->size_and_flags.load(kAcq),
			       blk_size = raw_hdr & ~1ULL;
		if ((raw_hdr & 1ULL) == 0 || blk_size < sizeof(block_hdr) ||
		    (blk_size & 15ULL) != 0 ||
		    blk_size > segment_size - blk_off)
			return;
		uint64_t prev_off = 0, cur_off = free_head.load(kAcq);
		while (cur_off && cur_off < blk_off) {
			prev_off = cur_off;
			cur_off = block_at(cur_off)->next_free.load(kAcq);
		}
		block_hdr *prev = prev_off ? block_at(prev_off) : nullptr;
		const uint64_t prev_size =
			prev ? (prev->size_and_flags.load(kAcq) & ~1ULL) : 0;
		if ((prev && prev_off + prev_size > blk_off) ||
		    (cur_off && blk_off + blk_size > cur_off))
			return;
		const bool merge_prev = prev && prev_off + prev_size == blk_off;
		const bool merge_next =
			cur_off && blk_off + blk_size == cur_off;
		uint64_t merged_size = blk_size, merged_next = cur_off;
		if (merge_next) {
			block_hdr *cur = block_at(cur_off);
			merged_size += cur->size_and_flags.load(kAcq) & ~1ULL;
			merged_next = cur->next_free.load(kAcq);
		}
		// Crash-consistent coalesce: unlink next before expanding prev,
		// or prepare unreachable blk before single release publish.
		if (merge_prev) {
			blk->size_and_flags.store(0, kRlx);
			if (merge_next)
				prev->next_free.store(merged_next, kRel);
			prev->size_and_flags.store(prev_size + merged_size,
						   kRel);
		} else {
			blk->size_and_flags.store(merged_size, kRlx);
			blk->next_free.store(merged_next, kRlx);
			(prev ? prev->next_free : free_head)
				.store(blk_off, kRel);
		}
	}

	size_t get_num_named_objects() const noexcept
	{
		size_t n = 0;
		for (const auto &e : named)
			n += e.offset.load(kAcq) != 0;
		return n;
	}

	// Lock-free root lookup (named slots only mutate during server
	// setup/teardown).
	template <typename T>
	std::pair<T *, size_t> find_no_lock(const char *name) const noexcept
	{
		if (!name || !*name)
			return { nullptr, 0 };
		for (const auto &e : named) {
			const uint64_t off = e.offset.load(kAcq);
			if (off && std::strncmp(e.name, name, kMaxNameLen) == 0)
				return { reinterpret_cast<T *>(
						 const_cast<uint8_t *>(
							 base_ptr()) +
						 off),
					 1 };
		}
		return { nullptr, 0 };
	}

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
		robust_shm_lock_guard g(alloc_mutex);
		if (!g.owns_lock())
			return false;
		named_entry *free_slot = nullptr;
		for (auto &e : named) {
			if (const uint64_t cur = e.offset.load(kRlx)) {
				if (std::strncmp(e.name, name, kMaxNameLen) ==
				    0) {
					if (existing_out)
						*existing_out =
							base_ptr() + cur;
					return false;
				}
			} else if (!free_slot) {
				free_slot = &e;
			}
		}
		if (!free_slot)
			return flat_shm_mark_oom(), false;
		std::memcpy(free_slot->name, name, nlen + 1);
		free_slot->offset.store(
			static_cast<uint64_t>(static_cast<uint8_t *>(ptr) -
					      base_ptr()),
			kRel);
		return true;
	}

	void unregister_ptr(void *ptr) noexcept
	{
		const auto *p = static_cast<const uint8_t *>(ptr);
		if (p < base_ptr() + heap_start ||
		    p >= base_ptr() + segment_size)
			return;
		const uint64_t off = static_cast<uint64_t>(p - base_ptr());
		bool found = false;
		for (const auto &e : named)
			if (e.offset.load(kAcq) == off) {
				found = true;
				break;
			}
		if (!found)
			return;
		robust_shm_lock_guard g(alloc_mutex);
		if (!g.owns_lock())
			return;
		for (auto &e : named)
			if (e.offset.load(kRlx) == off) {
				e.offset.store(0, kRel);
				e.name[0] = '\0';
				break;
			}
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

// Position-independent owning vector backed by flat_shm_header (non-throwing).
template <typename T, bool PageAligned = false> class shm_vector {
	shm_offset_ptr<flat_shm_header> hdr_;
	shm_offset_ptr<T> data_;
	size_t size_ = 0, cap_ = 0;

	bool grow_to(size_t new_cap) noexcept
	{
		flat_shm_header *h = hdr_.get();
		if (!h ||
		    new_cap > std::numeric_limits<size_t>::max() / sizeof(T))
			return flat_shm_mark_oom(), false;
		void *raw = h->allocate_aligned(
			new_cap * sizeof(T),
			PageAligned ? shm_page_size() :
				      (alignof(T) < 16 ? 16 : alignof(T)));
		if (!raw)
			return false;
		T *np = static_cast<T *>(raw), *op = data_.get();
		if (op && size_ > 0) {
			if constexpr (std::is_trivially_copyable_v<T>)
				std::memcpy(np, op, size_ * sizeof(T));
			else
				for (size_t i = 0; i < size_; ++i) {
					::new (np + i) T(std::move(op[i]));
					op[i].~T();
				}
		}
		// Publish populated buffer before updating data_/cap_ and
		// freeing op.
		std::atomic_thread_fence(std::memory_order_release);
		data_ = np;
		std::atomic_thread_fence(std::memory_order_release);
		cap_ = new_cap;
		std::atomic_thread_fence(std::memory_order_release);
		if (op)
			h->deallocate(op);
		return true;
	}

    public:
	explicit shm_vector(flat_shm_header *hdr) noexcept : hdr_(hdr)
	{
	}
	shm_vector(size_t n, flat_shm_header *hdr) noexcept : hdr_(hdr)
	{
		if (n)
			(void)resize(n);
	}
	shm_vector(size_t n, const T &val, flat_shm_header *hdr) noexcept
		: hdr_(hdr)
	{
		if (n)
			(void)resize(n, val);
	}
	shm_vector(const shm_vector &) = delete;
	shm_vector &operator=(const shm_vector &) = delete;
	shm_vector(shm_vector &&o) noexcept
		: hdr_(o.hdr_.get()), data_(o.data_.get()),
		  size_(std::exchange(o.size_, 0)),
		  cap_(std::exchange(o.cap_, 0))
	{
		o.data_ = nullptr;
	}
	shm_vector &operator=(shm_vector &&o) noexcept
	{
		if (this != &o) {
			reset();
			hdr_ = o.hdr_.get();
			data_ = o.data_.get();
			o.data_ = nullptr;
			size_ = std::exchange(o.size_, 0);
			cap_ = std::exchange(o.cap_, 0);
		}
		return *this;
	}
	~shm_vector()
	{
		reset();
	}

	void reset() noexcept
	{
		T *p = data_.get();
		(void)resize(0);
		data_ = nullptr;
		cap_ = 0;
		std::atomic_thread_fence(std::memory_order_release);
		if (p)
			if (flat_shm_header *h = hdr_.get())
				h->deallocate(p);
	}

	template <typename... V> bool resize(size_t n, const V &...val) noexcept
	{
		static_assert(sizeof...(V) <= 1);
		if (n <= size_) {
			if constexpr (!std::is_trivially_destructible_v<T>)
				if (T *p = data_.get())
					for (size_t i = size_; i > n; --i)
						p[i - 1].~T();
			size_ = n;
			return true;
		}
		if (n > cap_ && !grow_to(n))
			return false;
		T *p = data_.get();
		if constexpr (sizeof...(V) == 0 &&
			      std::is_trivially_default_constructible_v<T> &&
			      std::is_trivially_copyable_v<T>)
			std::memset(p + size_, 0, (n - size_) * sizeof(T));
		else
			for (size_t i = size_; i < n; ++i)
				::new (p + i) T(val...);
		size_ = n;
		return true;
	}

	T *data() noexcept
	{
		return data_.get();
	}
	const T *data() const noexcept
	{
		return data_.get();
	}
	size_t size() const noexcept
	{
		return size_;
	}
	bool empty() const noexcept
	{
		return size_ == 0;
	}
	T &operator[](size_t i) noexcept
	{
		return data_.get()[i];
	}
	const T &operator[](size_t i) const noexcept
	{
		return data_.get()[i];
	}
	T *begin() noexcept
	{
		return data();
	}
	T *end() noexcept
	{
		return data() + size_;
	}
	const T *begin() const noexcept
	{
		return data();
	}
	const T *end() const noexcept
	{
		return data() + size_;
	}
};

// Position-independent NUL-terminated string backed by shm_vector<char>.
class shm_string {
	shm_vector<char> buf_;

    public:
	shm_string(const char *s, flat_shm_header *hdr) noexcept : buf_(hdr)
	{
		if (s && *s)
			if (const size_t n = std::strlen(s); buf_.resize(n + 1))
				std::memcpy(buf_.data(), s, n + 1);
	}
	shm_string(const shm_string &) = delete;
	shm_string &operator=(const shm_string &) = delete;
	shm_string(shm_string &&) noexcept = default;
	shm_string &operator=(shm_string &&) noexcept = default;

	const char *c_str() const noexcept
	{
		return buf_.empty() ? "" : buf_.data();
	}
	const char *data() const noexcept
	{
		return c_str();
	}
	size_t size() const noexcept
	{
		return buf_.empty() ? 0 : buf_.size() - 1;
	}
	bool empty() const noexcept
	{
		return size() == 0;
	}
	operator std::string_view() const noexcept
	{
		return { c_str(), size() };
	}
	bool operator==(std::string_view sv) const noexcept
	{
		return std::string_view(*this) == sv;
	}
};

inline std::string_view format_as(const shm_string &s) noexcept
{
	return s;
}

// Position-independent unique pointer owning an object allocated in SHM.
template <typename T> class shm_unique_ptr {
	shm_offset_ptr<flat_shm_header> hdr_;
	shm_offset_ptr<T> ptr_;

    public:
	shm_unique_ptr(T *ptr = nullptr,
		       flat_shm_header *hdr = nullptr) noexcept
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
	~shm_unique_ptr()
	{
		reset();
	}

	void reset() noexcept
	{
		T *old = ptr_.get();
		ptr_ = nullptr;
		std::atomic_thread_fence(std::memory_order_release);
		if (old)
			if (flat_shm_header *h = hdr_.get())
				h->destroy_ptr(old);
	}
	T *get() const noexcept
	{
		return ptr_.get();
	}
};

template <typename T> struct shm_construct_proxy {
	flat_shm_header *hdr;
	const char *name;
	bool find_first;

	template <typename... Args> T *operator()(Args &&...args) const noexcept
	{
		if (!hdr)
			return flat_shm_mark_oom(), nullptr;
		if (find_first && name)
			if (auto ex = hdr->find_no_lock<T>(name); ex.first)
				return ex.first;
		void *raw = hdr->allocate_aligned(
			sizeof(T), alignof(T) < 16 ? 16 : alignof(T));
		if (!raw)
			return nullptr;
		const bool prev_oom = flat_shm_consume_oom();
		T *obj = ::new (raw) T(std::forward<Args>(args)...);
		if (flat_shm_consume_oom()) {
			obj->~T();
			hdr->deallocate(raw);
			return flat_shm_mark_oom(), nullptr;
		}
		if (prev_oom)
			flat_shm_mark_oom();
		if (name) {
			void *existing = nullptr;
			if (!hdr->register_named(name, obj, &existing)) {
				obj->~T();
				hdr->deallocate(raw);
				return (find_first && existing) ?
					       static_cast<T *>(existing) :
					       nullptr;
			}
		}
		return obj;
	}
};

// Direct POSIX shared-memory segment replacing
// boost::interprocess::managed_shared_memory.
class managed_shared_memory {
	void *addr_ = nullptr;
	size_t size_ = 0;
	int err_ = 0;

	void init(const char *name, size_t size, bool create) noexcept
	{
		char path[256];
		if (!detail::format_shm_path(name, path, sizeof(path)) ||
		    (create && size < sizeof(flat_shm_header) + 64))
			return (void)(err_ = -EINVAL);
		int fd = detail::open_shm_fd(path,
					     (create ? (O_CREAT | O_EXCL) : 0) |
						     O_RDWR | O_CLOEXEC,
					     create ? 0666 : 0);
		if (fd < 0)
			return (void)(err_ = -errno);
		auto fail = [&](int e, bool unlink = false) {
			if (fd >= 0)
				::close(fd);
			if (unlink)
				detail::unlink_shm_path(path);
			err_ = e;
		};
		if (create) {
			if (::ftruncate(fd, static_cast<off_t>(size)) != 0)
				return fail(-errno, true);
		} else {
			struct stat st {};
			for (int i = 0; i < 500; ++i) {
				if (::fstat(fd, &st) != 0)
					return fail(-errno);
				if (static_cast<size_t>(st.st_size) >=
				    sizeof(flat_shm_header))
					break;
				::usleep(100);
			}
			if (static_cast<size_t>(st.st_size) <
			    sizeof(flat_shm_header))
				return fail(-EINVAL);
			size = static_cast<size_t>(st.st_size);
		}
		void *p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE,
				 MAP_SHARED, fd, 0);
		const int map_err = errno;
		::close(fd);
		fd = -1;
		if (p == MAP_FAILED)
			return fail(-map_err, create);
		if (create) {
			(::new (p) flat_shm_header())->init(size);
		} else {
			auto *hdr = static_cast<flat_shm_header *>(p);
			for (int i = 0;
			     i < 500 &&
			     hdr->ready.load(flat_shm_header::kAcq) != 1;
			     ++i)
				::usleep(100);
			if (hdr->ready.load(flat_shm_header::kAcq) != 1 ||
			    hdr->magic != flat_shm_header::kMagic ||
			    hdr->version != flat_shm_header::kVersion ||
			    hdr->segment_size > size) {
				::munmap(p, size);
				return fail(-EINVAL);
			}
		}
		addr_ = p;
		size_ = size;
		err_ = 0;
	}

    public:
	using segment_manager = flat_shm_header;

	managed_shared_memory() noexcept = default;
	managed_shared_memory(create_only_t, const char *name,
			      size_t size) noexcept
	{
		init(name, size, true);
	}
	managed_shared_memory(open_only_t, const char *name) noexcept
	{
		init(name, 0, false);
	}
	managed_shared_memory(open_or_create_t, const char *name,
			      size_t size) noexcept
	{
		init(name, size, true);
		if (err_ == -EEXIST) {
			err_ = 0;
			init(name, 0, false);
		}
	}
	managed_shared_memory(const managed_shared_memory &) = delete;
	managed_shared_memory &
	operator=(const managed_shared_memory &) = delete;
	managed_shared_memory(managed_shared_memory &&o) noexcept
		: addr_(std::exchange(o.addr_, nullptr)),
		  size_(std::exchange(o.size_, 0)),
		  err_(std::exchange(o.err_, 0))
	{
	}
	managed_shared_memory &operator=(managed_shared_memory &&o) noexcept
	{
		if (this != &o) {
			close_mapping();
			addr_ = std::exchange(o.addr_, nullptr);
			size_ = std::exchange(o.size_, 0);
			err_ = std::exchange(o.err_, 0);
		}
		return *this;
	}
	~managed_shared_memory()
	{
		close_mapping();
	}

	void close_mapping() noexcept
	{
		if (!addr_)
			return;
		::munmap(addr_, size_);
		addr_ = nullptr;
		size_ = 0;
	}

	bool ok() const noexcept
	{
		return addr_ != nullptr && err_ == 0;
	}
	int error() const noexcept
	{
		return err_;
	}
	void *get_address() const noexcept
	{
		return addr_;
	}
	size_t get_size() const noexcept
	{
		return size_;
	}
	segment_manager *get_segment_manager() const noexcept
	{
		return static_cast<segment_manager *>(addr_);
	}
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
	void *allocate(size_t bytes) noexcept
	{
		auto *h = get_segment_manager();
		return h ? h->allocate_aligned(bytes) :
			   (flat_shm_mark_oom(), nullptr);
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
		return h ? h->find_no_lock<T>(name) :
			   std::pair<T *, size_t>{ nullptr, 0 };
	}
	template <typename T> void destroy_ptr(T *ptr) noexcept
	{
		if (auto *h = get_segment_manager())
			h->destroy_ptr(ptr);
	}
};

} // namespace bpftime

#endif // _BPFTIME_FLAT_SHM_HPP
