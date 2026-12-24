// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>
#include "rocm_channel_abi.hpp"
using namespace bpftime::attach;

// The IR linker calls each helper with five eBPF registers.
using bpf_reg = unsigned long long;

// Resolved to the owning channel's device address by the IR linker.
extern "C" __device__ bpf_reg bpftime_rocm_channel_address();

static __device__ bpf_reg map_call(unsigned op, bpf_reg map, bpf_reg key,
				   bpf_reg value = 0, bpf_reg flags = 0)
{
	constexpr int scope = __HIP_MEMORY_SCOPE_SYSTEM;
	auto load = [](uint32_t &word) {
		return __hip_atomic_load(&word, __ATOMIC_ACQUIRE, scope);
	};
	auto store = [](uint32_t &word, uint32_t v) {
		__hip_atomic_store(&word, v, __ATOMIC_RELEASE, scope);
	};

	auto *channel = reinterpret_cast<rocm_channel_data *>(
		bpftime_rocm_channel_address());
	const bpf_reg failure = op == 1 ? 0 : bpf_reg(-110); // ETIMEDOUT
	if (!channel || load(channel->stopped))
		return failure;
	if (!map || map > load(channel->map_count) || !key ||
	    (op == 2 && !value))
		return op == 1 ? 0 : bpf_reg(-22);

	const unsigned slot = map - 1;
	const uint64_t start = wall_clock64();
	auto expired = [&]() {
		if (load(channel->stopped))
			return true;
		if (uint64_t(wall_clock64()) - start < channel->timeout_ticks)
			return false;
		// Poison the entire channel. A late CPU response must never
		// race with a new request reusing this slot.
		store(channel->stopped, 1);
		return true;
	};
	for (;;) {
		if (expired())
			return failure;
		uint32_t expected = 0;
		if (__hip_atomic_compare_exchange_strong(
			    &channel->lock, &expected, 1, __ATOMIC_ACQUIRE,
			    __ATOMIC_RELAXED, scope))
			break;
		__builtin_amdgcn_s_sleep(1);
	}

	channel->operation = op;
	channel->map = slot;
	channel->key = *reinterpret_cast<const uint32_t *>(key);
	channel->flags = flags;
	if (op == 2)
		for (unsigned i = 0; i < channel->value_sizes[slot]; ++i)
			channel->value[i] =
				reinterpret_cast<const uint8_t *>(value)[i];
	store(channel->state, rocm_request);
	while (load(channel->state) != rocm_response) {
		if (expired())
			return failure;
		__builtin_amdgcn_s_sleep(1);
	}
	const auto result = channel->result;
	store(channel->state, rocm_idle);
	store(channel->lock, 0);
	return result;
}

extern "C" {
[[gnu::used]] __device__ bpf_reg _bpf_helper_ext_0001(bpf_reg map, bpf_reg key,
						      bpf_reg, bpf_reg, bpf_reg)
{
	return map_call(1, map, key);
}

[[gnu::used]] __device__ bpf_reg _bpf_helper_ext_0002(bpf_reg map, bpf_reg key,
						      bpf_reg value,
						      bpf_reg flags, bpf_reg)
{
	return map_call(2, map, key, value, flags);
}

[[gnu::used]] __device__ bpf_reg _bpf_helper_ext_0003(bpf_reg map, bpf_reg key,
						      bpf_reg, bpf_reg, bpf_reg)
{
	return map_call(3, map, key);
}

// Retain this definition during device-only compilation. The IR linker
// externalizes it before resolving the eBPF helper declaration.
[[gnu::used]] __device__ bpf_reg _bpf_helper_ext_0506(bpf_reg str, bpf_reg,
						      bpf_reg, bpf_reg, bpf_reg)
{
	return printf("%s\n", reinterpret_cast<const char *>(str));
}
}
