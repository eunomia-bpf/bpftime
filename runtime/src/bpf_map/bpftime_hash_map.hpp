#ifndef BPFTIME_HASH_MAP_HPP
#define BPFTIME_HASH_MAP_HPP

#include "map_common_def.hpp"
#include "robust_shm_mutex.hpp"
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>

namespace bpftime
{

// A precise alias instead of a using-directive: pulling every
// boost::interprocess name (notably its mode_t enum) into namespace bpftime
// makes unqualified references ambiguous in TUs with `using namespace
// bpftime` once this header is reached through the public map facade.
using managed_shared_memory = boost::interprocess::managed_shared_memory;

class bpftime_hasher {
    private:
	static inline bool is_prime(size_t n)
	{
		if (n <= 1)
			return false;
		if (n <= 3)
			return true;
		if (n % 2 == 0 || n % 3 == 0)
			return false;
		for (size_t i = 5; i * i <= n; i += 6) {
			if (n % i == 0 || n % (i + 2) == 0)
				return false;
		}
		return true;
	}

    public:
	static inline size_t next_prime(size_t n)
	{
		while (!is_prime(n))
			++n;
		return n;
	}

	// Bucket counts round up to a power of two so bucket lookup is a mask
	// instead of a hardware integer divide on the map hot path.
	static inline size_t next_pow2(size_t n) noexcept
	{
		if (n <= 1)
			return 1;
		constexpr size_t max_pow2 = size_t(1)
					    << (sizeof(size_t) * 8 - 1);
		if (n >= max_pow2)
			return max_pow2;
		size_t p = 1;
		while (p < n)
			p <<= 1;
		return p;
	}

	// SplitMix64 finalizer: full avalanche, so the low bits stay well
	// mixed under a power-of-two bucket mask.
	static inline uint64_t mix64(uint64_t x) noexcept
	{
		x += 0x9e3779b97f4a7c15ULL;
		x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
		x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
		return x ^ (x >> 31);
	}

	template <bool Atomic = false>
	static inline uint64_t load_word(const uint8_t *p, size_t n) noexcept
	{
		uint64_t word = 0;
		if constexpr (Atomic) {
			if (n == 8 && (reinterpret_cast<uintptr_t>(p) & 7U) == 0)
				return __atomic_load_n(
					reinterpret_cast<const uint64_t *>(p),
					__ATOMIC_RELAXED);
			uint8_t chunk[8] = {};
			for (size_t j = 0; j < n; ++j)
				chunk[j] = __atomic_load_n(p + j,
							   __ATOMIC_RELAXED);
			std::memcpy(&word, chunk, 8);
		} else {
			std::memcpy(&word, p, n);
		}
		return word;
	}

	// Word-at-a-time key hash (host-endian, in-memory only — not persisted
	// across endianness). memcpy loads are unaligned-safe and free of
	// strict-aliasing UB; a zero-padded tail keeps short keys distinct.
	// Atomic=true streams relaxed atomic loads without allocating a buffer.
	template <bool Atomic = false>
	static size_t hash_func(const void *key, size_t key_size) noexcept
	{
		const auto *bytes = static_cast<const uint8_t *>(key);
		uint64_t h = 0x9e3779b97f4a7c15ULL ^ uint64_t(key_size);
		size_t off = 0;
		for (; off + 8 <= key_size; off += 8)
			h = mix64(h ^ load_word<Atomic>(bytes + off, 8));
		if (off < key_size)
			h = mix64(h ^ load_word<Atomic>(bytes + off,
							key_size - off));
		return static_cast<size_t>(h);
	}
};

// Preallocated hash policies for HASH, PERCPU_HASH and common LRU (modeled
// on kernel/bpf/hashtab.c): O(1) slot free-list reuse with zero tombstones,
// lock-free lookup/iteration, and 64-way striped robust_shm_mutex writes.
template <bool Lru> class basic_bpftime_hash_map {
    public:
	static constexpr size_t NUM_LOCK_STRIPES = 64;

    private:
	static constexpr uint32_t SLOT_FREE = 0, SLOT_FILLED = 1,
				  SLOT_WRITING = 2, END_IDX = UINT32_MAX;
	static constexpr uint64_t FLAG_ANY = 0, FLAG_NOEXIST = 1,
				  FLAG_EXIST = 2, TAG_INC = 1ULL << 32,
				  TAG_MASK = ~0xFFFFFFFFULL;
	struct bucket_hdr { uint32_t head_idx, del_gen; };
	struct slot_hdr { uint32_t state, next_idx; };
	static constexpr size_t align8(size_t n) noexcept { return (n + 7U) & ~size_t(7U); }

	size_t _key_size, _value_size, _slots_offset, _val_offset, _elem_stride;
	size_t _num_buckets, _max_element_count;
	std::atomic<size_t> _count, _alloc_cursor;
	std::atomic<uint64_t> _free_head;
	// One-store publish/unlink: a dead writer leaves chains intact, so recover.
	mutable robust_shm_recovering_mutex _stripes[NUM_LOCK_STRIPES];
	bytes_vec data_buffer;

	// Optional LRU CLOCK metadata following the fixed slot pool, keeping
	// the existing (N + 1) * uint64_t SHM layout unchanged: slot 0 is the
	// shared CLOCK hand and slots [1..N] hold per-slot ref flags (0/1).
	uint64_t *lru_data() const noexcept
	{
		return reinterpret_cast<uint64_t *>(raw(
			_slots_offset + _max_element_count * _elem_stride));
	}
	void touch(size_t idx) const noexcept
	{
		if constexpr (Lru) {
			uint64_t *r = lru_data() + 1 + idx;
			if (!__atomic_load_n(r, __ATOMIC_RELAXED))
				__atomic_store_n(r, uint64_t(1),
						 __ATOMIC_RELAXED);
		}
	}

	uint8_t *raw(size_t off) const noexcept
	{
		return const_cast<uint8_t *>(data_buffer.data()) + off;
	}
	bucket_hdr *bucket(size_t b) const noexcept
	{
		return reinterpret_cast<bucket_hdr *>(raw(b * sizeof(bucket_hdr)));
	}
	size_t bucket_index(const void *key) const noexcept
	{
		return bpftime_hasher::hash_func(key, _key_size) &
		       (_num_buckets - 1);
	}
	slot_hdr *slot(size_t i) const noexcept
	{
		return reinterpret_cast<slot_hdr *>(
			raw(_slots_offset + i * _elem_stride));
	}
	uint32_t load_state(size_t i) const noexcept
	{
		return __atomic_load_n(&slot(i)->state, __ATOMIC_ACQUIRE);
	}
	void store_state(size_t i, uint32_t s) noexcept
	{
		__atomic_store_n(&slot(i)->state, s, __ATOMIC_RELEASE);
	}

	static bool bytes_equal_atomic(const void *a, const void *b,
				       size_t len) noexcept
	{
		const auto *pa = static_cast<const uint8_t *>(a);
		const auto *pb = static_cast<const uint8_t *>(b);
		for (size_t i = 0; i < len; ++i)
			if (__atomic_load_n(&pa[i], __ATOMIC_RELAXED) != pb[i])
				return false;
		return true;
	}

	static void bytes_write_atomic(void *dst, const void *src,
				       size_t len) noexcept
	{
		auto *d = static_cast<uint8_t *>(dst);
		const auto *s = static_cast<const uint8_t *>(src);
		size_t i = 0;
		for (; ((uintptr_t)d & 7U) == 0 && i + 8 <= len; i += 8) {
			uint64_t v = 0;
			if (s != nullptr)
				std::memcpy(&v, s + i, 8);
			__atomic_store_n(reinterpret_cast<uint64_t *>(d + i), v,
					 __ATOMIC_RELAXED);
		}
		// One store for an aligned 4-byte tail (HASH_OF_MAPS inner ids),
		// so a lock-free reader never sees it half-written.
		if (((uintptr_t)(d + i) & 3U) == 0 && i + 4 <= len) {
			uint32_t v = 0;
			if (s != nullptr)
				std::memcpy(&v, s + i, 4);
			__atomic_store_n(reinterpret_cast<uint32_t *>(d + i), v,
					 __ATOMIC_RELAXED);
			i += 4;
		}
		for (; i < len; ++i)
			__atomic_store_n(&d[i], s ? s[i] : uint8_t(0),
					 __ATOMIC_RELAXED);
	}

	static void bytes_read_atomic(void *dst, const void *src,
				      size_t len) noexcept
	{
		auto *d = static_cast<uint8_t *>(dst);
		const auto *s = static_cast<const uint8_t *>(src);
		// One load pairs with the single aligned 4-byte store above.
		if (len == 4 && ((uintptr_t)s & 3U) == 0) {
			const uint32_t v = __atomic_load_n(
				reinterpret_cast<const uint32_t *>(s),
				__ATOMIC_RELAXED);
			std::memcpy(d, &v, 4);
			return;
		}
		for (size_t i = 0; i < len; ++i)
			d[i] = __atomic_load_n(&s[i], __ATOMIC_RELAXED);
	}

	uint32_t alloc_slot(uint32_t &gen) noexcept
	{
		size_t cur = _alloc_cursor.load(std::memory_order_acquire);
		while (cur < _max_element_count) {
			if (_alloc_cursor.compare_exchange_weak(
				    cur, cur + 1, std::memory_order_acq_rel,
				    std::memory_order_acquire)) {
				gen = 1U;
				store_state(cur, (gen << 2) | SLOT_WRITING);
				return static_cast<uint32_t>(cur);
			}
		}
		uint64_t head = _free_head.load(std::memory_order_acquire);
		while (uint32_t(head) != END_IDX) {
			const uint32_t idx = uint32_t(head);
			const uint32_t nxt = __atomic_load_n(
				&slot(idx)->next_idx, __ATOMIC_RELAXED);
			const uint64_t next_head =
				((head & TAG_MASK) + TAG_INC) | nxt;
			if (_free_head.compare_exchange_weak(
				    head, next_head, std::memory_order_acq_rel,
				    std::memory_order_acquire)) {
				gen = (load_state(idx) >> 2) + 1U;
				store_state(idx, (gen << 2) | SLOT_WRITING);
				return idx;
			}
		}
		return END_IDX;
	}

	void free_slot(uint32_t idx) noexcept
	{
		uint64_t head = _free_head.load(std::memory_order_relaxed);
		for (;;) {
			__atomic_store_n(&slot(idx)->next_idx, uint32_t(head),
					 __ATOMIC_RELEASE);
			const uint64_t next_head =
				((head & TAG_MASK) + TAG_INC) | idx;
			if (_free_head.compare_exchange_weak(
				    head, next_head, std::memory_order_release,
				    std::memory_order_relaxed))
				return;
		}
	}

	// Called while the existing bucket stripe is held.
	long unlink_slot(size_t b, uint32_t prev, uint32_t idx, void *value_out,
			 size_t copy_bytes = 0)
	{
		auto *bh = bucket(b);
		const uint32_t next = __atomic_load_n(&slot(idx)->next_idx,
						    __ATOMIC_RELAXED);
		if (value_out) {
			if (copy_bytes == 0 || copy_bytes > _value_size)
				copy_bytes = _value_size;
			bytes_read_atomic(value_out, get_value(idx),
					  copy_bytes);
		}
		__atomic_store_n(prev == END_IDX ? &bh->head_idx :
				 &slot(prev)->next_idx, next, __ATOMIC_RELEASE);
		__atomic_store_n(&bh->del_gen,
			__atomic_load_n(&bh->del_gen, __ATOMIC_RELAXED) + 1U,
			__ATOMIC_RELEASE);
		store_state(idx, (((load_state(idx) >> 2) + 1U) << 2) | SLOT_FREE);
		free_slot(idx);
		_count.fetch_sub(1, std::memory_order_acq_rel);
		return 0L;
	}

	// 1-bit CLOCK from lru_data()[0]: a cold slot (0) on a filled entry is
	// the immediate victim (O(1) under steady streaming); a hot slot (1)
	// earns one second chance. Bounded at two revolutions; one revolution
	// without a filled slot returns ENOMEM (dead-writer leaked pool).
	long evict_oldest(bool blocking)
	{
		const size_t n = _max_element_count;
		if (n == 0)
			return -ENOMEM;
		uint64_t *meta = lru_data();
		uint64_t *refs = meta + 1;
		const uint64_t start =
			__atomic_fetch_add(meta, 1, __ATOMIC_RELAXED);
		uint32_t victim = END_IDX, generation = 0;
		bool saw_filled = false;
		for (size_t scanned = 0, i = start % n; scanned < 2 * n;
		     ++scanned, i = (i + 1 == n ? 0 : i + 1)) {
			// The second revolution takes the first filled slot
			// whatever its flag, so lookups that re-set flags
			// during the sweep cannot make a full-map insert fail.
			if (scanned >= n ||
			    !__atomic_load_n(refs + i, __ATOMIC_RELAXED)) {
				uint32_t state = load_state(i);
				if ((state & 3U) == SLOT_FILLED) {
					victim = i;
					generation = state;
					if (scanned > 0)
						__atomic_store_n(meta,
							start + scanned + 1,
							__ATOMIC_RELAXED);
					break;
				}
			} else {
				__atomic_store_n(refs + i, uint64_t(0),
						 __ATOMIC_RELAXED);
				if (!saw_filled &&
				    (load_state(i) & 3U) == SLOT_FILLED)
					saw_filled = true;
			}
			if (scanned + 1 == n && !saw_filled)
				break;
		}
		if (victim == END_IDX)
			return -ENOMEM;
		// Keys may be concurrently reused; atomic reads plus the generation
		// check under the victim stripe keep unlinking on the right bucket.
		// Stream relaxed atomic loads word by word so concurrent slot reuse
		// cannot race and large keys never heap-allocate on the hot path.
		const size_t b = bpftime_hasher::hash_func<true>(
			get_key(victim), _key_size) & (_num_buckets - 1);
		return with_robust_shm_lock(true, blocking,
			_stripes[b % NUM_LOCK_STRIPES], [&]() -> long {
				if (load_state(victim) != generation)
					return -EAGAIN;
				uint32_t prev = END_IDX;
				for (uint32_t i = __atomic_load_n(&bucket(b)->head_idx,
					__ATOMIC_RELAXED); i != END_IDX;
					prev = i, i = slot(i)->next_idx) {
					if (i == victim)
						return unlink_slot(b, prev, i, nullptr);
				}
				return -EAGAIN;
			}, "bpftime_hash_map_lru");
	}

	// value_out, when set, receives the value read before the slot state is
	// rechecked, so a concurrent delete and slot reuse restarts the walk.
	size_t find_slot(const void *key,
			 void *value_out = nullptr) const noexcept
	{
		if (_max_element_count == 0)
			return END_IDX;
		const auto *bh = bucket(bucket_index(key));
		for (;;) {
			const uint32_t d1 =
				__atomic_load_n(&bh->del_gen, __ATOMIC_ACQUIRE);
			uint32_t idx = __atomic_load_n(&bh->head_idx,
						       __ATOMIC_ACQUIRE);
			size_t steps = 0;
			bool restart = false;
			while (idx != END_IDX && idx < _max_element_count &&
			       steps++ < _max_element_count) {
				const uint32_t s1 = load_state(idx);
				if ((s1 & 3U) != SLOT_FILLED) {
					restart = true;
					break;
				}
				const bool eq = bytes_equal_atomic(
					get_key(idx), key, _key_size);
				if (eq && value_out != nullptr)
					bytes_read_atomic(value_out,
							  get_value(idx),
							  _value_size);
				const uint32_t nxt = __atomic_load_n(
					&slot(idx)->next_idx, __ATOMIC_ACQUIRE);
				std::atomic_thread_fence(
					std::memory_order_acquire);
				if (s1 != __atomic_load_n(&slot(idx)->state,
							  __ATOMIC_RELAXED)) {
					restart = true;
					break;
				}
				if (eq)
					return idx;
				idx = nxt;
			}
			std::atomic_thread_fence(std::memory_order_acquire);
			if (!restart &&
			    d1 == __atomic_load_n(&bh->del_gen,
						  __ATOMIC_RELAXED))
				return END_IDX;
		}
	}

    public:
	basic_bpftime_hash_map(managed_shared_memory &memory, size_t num_buckets,
			 size_t key_size, size_t value_size)
		: _key_size(key_size), _value_size(value_size),
		  _slots_offset(bpftime_hasher::next_pow2(num_buckets) *
				sizeof(bucket_hdr)),
		  _val_offset(sizeof(slot_hdr) + align8(key_size)),
		  _elem_stride(_val_offset + align8(value_size)),
		  _num_buckets(bpftime_hasher::next_pow2(num_buckets)),
		  _max_element_count(num_buckets), _count(0), _alloc_cursor(0),
		  _free_head(END_IDX), data_buffer(memory.get_segment_manager())
	{
		data_buffer.resize(
			_slots_offset + _max_element_count * _elem_stride +
			(Lru ? (num_buckets + 1) * sizeof(uint64_t) : 0), 0);
		for (size_t b = 0; b < _num_buckets; ++b)
			bucket(b)->head_idx = END_IDX;
	}

	void *get_key(size_t i) const noexcept { return slot(i) + 1; }
	void *get_value(size_t i) const noexcept
	{
		return raw(_slots_offset + i * _elem_stride + _val_offset);
	}
	void *elem_lookup(const void *key, bool mark_used = false) const noexcept
	{
		if (key == nullptr)
			return nullptr;
		const size_t idx = find_slot(key);
		if (idx < _max_element_count && mark_used)
			touch(idx);
		return idx < _max_element_count ? get_value(idx) : nullptr;
	}
	bool elem_lookup_copy(const void *key, void *value_out) const noexcept
	{
		return key != nullptr &&
		       find_slot(key, value_out) < _max_element_count;
	}

    private:
	long upsert_once(const void *key, const void *value, uint64_t flags,
		    bool blocking, size_t slice_offset, size_t slice_size)
	{
		if (key == nullptr || value == nullptr)
			return -EINVAL;
		const size_t b = bucket_index(key);
		return with_robust_shm_lock(
			true, blocking, _stripes[b % NUM_LOCK_STRIPES],
			[&]() -> long {
				auto *bh = bucket(b);
				const uint32_t head = __atomic_load_n(
					&bh->head_idx, __ATOMIC_RELAXED);
				for (uint32_t idx = head;
				     idx != END_IDX && idx < _max_element_count;
				     idx = __atomic_load_n(&slot(idx)->next_idx,
							   __ATOMIC_RELAXED)) {
					if (!bytes_equal_atomic(get_key(idx),
								key, _key_size))
						continue;
					if (flags == FLAG_NOEXIST)
						return -EEXIST;
					bytes_write_atomic(
						static_cast<uint8_t *>(
							get_value(idx)) +
							slice_offset,
						value, slice_size);
					if constexpr (Lru)
						touch(idx);
					return 0L;
				}
				if (flags == FLAG_EXIST)
					return -ENOENT;
				size_t cur =
					_count.load(std::memory_order_acquire);
				for (;;) {
					if (cur >= _max_element_count)
						return -E2BIG;
					if (_count.compare_exchange_weak(
						    cur, cur + 1,
						    std::memory_order_acq_rel,
						    std::memory_order_acquire))
						break;
				}
				uint32_t gen = 0;
				const uint32_t claim = alloc_slot(gen);
				if (claim == END_IDX) {
					_count.fetch_sub(
						1, std::memory_order_acq_rel);
					return -E2BIG;
				}
				auto *vp =
					static_cast<uint8_t *>(get_value(claim));
				if (slice_size < _value_size)
					bytes_write_atomic(vp, nullptr,
							   _value_size);
				bytes_write_atomic(get_key(claim), key,
						   _key_size);
				bytes_write_atomic(vp + slice_offset, value,
						   slice_size);
				__atomic_store_n(&slot(claim)->next_idx, head,
						 __ATOMIC_RELAXED);
				if constexpr (Lru)
					__atomic_store_n(lru_data() + 1 + claim,
							 uint64_t(0),
							 __ATOMIC_RELAXED);
				store_state(claim,
					    ((gen + 1U) << 2) | SLOT_FILLED);
				__atomic_store_n(&bh->head_idx, claim,
						 __ATOMIC_RELEASE);
				return 0L;
			},
			"bpftime_hash_map");
	}

    public:
	long upsert(const void *key, const void *value, uint64_t flags,
		    bool blocking, size_t slice_offset, size_t slice_size)
	{
		if constexpr (!Lru)
			return upsert_once(key, value, flags, blocking,
						  slice_offset, slice_size);
		// Release the inserter stripe before acquiring an eviction stripe.
		for (unsigned attempt = 0;; ++attempt) {
			long result = upsert_once(key, value, flags, blocking,
						  slice_offset, slice_size);
			if (result != -E2BIG)
				return result;
			if (!blocking && attempt == 3)
				return -ENOMEM;
			long evict_rc = evict_oldest(blocking);
			if (evict_rc < 0 && evict_rc != -EAGAIN)
				return evict_rc;
		}
	}

	long erase(const void *key, void *value_out, bool blocking,
		   size_t copy_bytes = 0)
	{
		if (key == nullptr)
			return -ENOENT;
		const size_t b = bucket_index(key);
		return with_robust_shm_lock(
			true, blocking, _stripes[b % NUM_LOCK_STRIPES],
			[&]() -> long {
				auto *bh = bucket(b);
				uint32_t prev = END_IDX;
				for (uint32_t idx = __atomic_load_n(
					     &bh->head_idx, __ATOMIC_RELAXED);
				     idx != END_IDX && idx < _max_element_count;
				     prev = idx,
					      idx = __atomic_load_n(
						      &slot(idx)->next_idx,
						      __ATOMIC_RELAXED)) {
					if (!bytes_equal_atomic(get_key(idx),
								key, _key_size))
						continue;
					return unlink_slot(b, prev, idx,
							   value_out,
							   copy_bytes);
				}
				return -ENOENT;
			},
			"bpftime_hash_map");
	}

	int map_get_next_key(const void *key, void *next_key) const noexcept
	{
		if (next_key == nullptr)
			return -EINVAL;
		uint8_t buf[256];
		void *out = _key_size <= sizeof(buf) ? buf : next_key;
		const size_t found = key ? find_slot(key) : END_IDX;
		for (size_t i = found < _max_element_count ? found + 1 : 0;
		     i < _max_element_count; ++i) {
			for (uint32_t s1 = load_state(i);
			     (s1 & 3U) == SLOT_FILLED; s1 = load_state(i)) {
				bytes_read_atomic(out, get_key(i), _key_size);
				std::atomic_thread_fence(
					std::memory_order_acquire);
				if (s1 != __atomic_load_n(&slot(i)->state,
							  __ATOMIC_RELAXED))
					continue;
				if (key && out != key &&
				    std::memcmp(out, key, _key_size) == 0)
					break;
				if (out != next_key)
					std::memcpy(next_key, out, _key_size);
				return 0;
			}
		}
		return -ENOENT;
	}

	bool elem_update(const void *k, const void *v)
	{
		return upsert(k, v, FLAG_ANY, true, 0, _value_size) == 0;
	}
	bool elem_delete(const void *k) { return erase(k, nullptr, true) == 0; }
	size_t get_elem_count() const noexcept
	{
		return _count.load(std::memory_order_acquire);
	}
};

using bpftime_hash_map = basic_bpftime_hash_map<false>;

} // namespace bpftime

#endif // BPFTIME_HASH_MAP_HPP
