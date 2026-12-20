#include "nv_gpu_shared_hash_map.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include <bpftime_runtime_rs.h>
#include "cuda.h"
#include "linux/bpf.h"
#include "spdlog/spdlog.h"
#include <cerrno>
#include <cstdint>
#include <unistd.h>

using namespace bpftime;

nv_gpu_shared_hash_map_impl::nv_gpu_shared_hash_map_impl(
	bpftime::managed_shared_memory &memory, uint64_t max_entries,
	uint64_t key_size, uint64_t value_size)
	: array_map(memory, value_size, max_entries, nv_gpu_array_mode::shared),
	  _key_size(key_size),
	  _num_buckets(bpftime_rs_hash_next_prime(max_entries)),
	  key_buffer(memory.get_segment_manager())
{
	key_buffer.resize((key_size + 1) * _num_buckets);
	SPDLOG_INFO(
		"Initializing map type of BPF_MAP_TYPE_GPU_HASH_MAP (device), key_size={}, value_size={}, max_entries={}, num_buckets={}",
		key_size, value_size, max_entries, _num_buckets);
}

// The handler lock serializes probes. A dead owner cannot leave a
// separate count out of sync with the published occupancy byte.
size_t nv_gpu_shared_hash_map_impl::probe(const void *key)
{
	const size_t start =
		bpftime_rs_hash_hash(key, _key_size) % _num_buckets;
	size_t i = start;
	do {
		if (!occupied(i) || !std::memcmp(bucket(i) + 1, key, _key_size))
			return i;
		i = (i + 1) % _num_buckets;
	} while (i != start);
	return _num_buckets;
}

void *nv_gpu_shared_hash_map_impl::elem_lookup(const void *key)
{
	auto i = probe(key);
	return occupied(i) ? array_map.elem_lookup(&i) : nullptr;
}

long nv_gpu_shared_hash_map_impl::elem_update(const void *key,
					      const void *value, uint64_t flags)
{
	if (!check_update_flags(flags))
		return -EINVAL;
	auto i = probe(key);
	if (i == _num_buckets)
		return -ENOSPC;
	if (occupied(i))
		return array_map.elem_update(&i, value, flags);
	std::memcpy(bucket(i) + 1, key, _key_size);
	long rc = array_map.elem_update(&i, value, flags);
	if (!rc)
		__atomic_store_n(bucket(i), 1, __ATOMIC_RELEASE);
	return rc;
}

long nv_gpu_shared_hash_map_impl::elem_delete(const void *key)
{
	auto i = probe(key);
	if (!occupied(i))
		return -ENOENT;
	__atomic_store_n(bucket(i), 0, __ATOMIC_RELEASE);
	return 0;
}

int nv_gpu_shared_hash_map_impl::map_get_next_key(const void *key,
						  void *next_key)
{
	if (!next_key)
		return -EINVAL;
	size_t i = key ? probe(key) : _num_buckets;
	for (i = occupied(i) ? i + 1 : 0; i < _num_buckets; ++i) {
		if (occupied(i)) {
			std::memcpy(next_key, bucket(i) + 1, _key_size);
			return 0;
		}
	}
	return -ENOENT;
}

nv_gpu_shared_hash_map_impl::~nv_gpu_shared_hash_map_impl() = default;

CUdeviceptr
nv_gpu_shared_hash_map_impl::try_initialize_for_agent_and_get_mapped_address()
{
	return array_map.try_initialize_for_agent_and_get_mapped_address();
}
