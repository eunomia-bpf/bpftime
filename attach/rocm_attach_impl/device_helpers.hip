// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>
#include "rocm_channel_abi.hpp"
using namespace bpftime::attach;

// The IR linker calls each helper with five eBPF registers.
using reg = unsigned long long;

// Resolved to the owning channel's device address by the IR linker.
extern "C" __device__ reg bpftime_rocm_channel_address();

static __device__ reg map_call(unsigned op, reg map, reg key, reg value = 0, reg flags = 0)
{
	constexpr int scope = __HIP_MEMORY_SCOPE_SYSTEM;
	auto load = [](uint32_t &word) { return __hip_atomic_load(&word, __ATOMIC_ACQUIRE, scope); };
	auto store = [](uint32_t &word, uint32_t v) {
		__hip_atomic_store(&word, v, __ATOMIC_RELEASE, scope);
	};

	auto *c = reinterpret_cast<rocm_channel_data *>(bpftime_rocm_channel_address());
	const reg failure = op == 1 ? 0 : reg(-110); // ETIMEDOUT
	if (!c || load(c->stopped))
		return failure;
	if (!map || map > load(c->map_count) || !key || (op == 2 && !value))
		return op == 1 ? 0 : reg(-22);

	const unsigned slot = map - 1;
	const uint64_t start = wall_clock64();
	auto expired = [&]() {
		if (load(c->stopped))
			return true;
		if (uint64_t(wall_clock64()) - start < c->timeout_ticks)
			return false;
		// Poison the entire channel. A late CPU response must never
		// race with a new request reusing this slot.
		store(c->stopped, 1);
		return true;
	};
	for (;;) {
		if (expired())
			return failure;
		uint32_t expected = 0;
		if (__hip_atomic_compare_exchange_strong(&c->lock, &expected, 1, __ATOMIC_ACQUIRE,
							 __ATOMIC_RELAXED, scope))
			break;
		__builtin_amdgcn_s_sleep(1);
	}

	c->operation = op;
	c->map = slot;
	c->key = *reinterpret_cast<const uint32_t *>(key);
	c->flags = flags;
	if (op == 2)
		for (unsigned i = 0; i < c->value_sizes[slot]; ++i)
			c->value[i] = reinterpret_cast<const uint8_t *>(value)[i];
	store(c->state, rocm_request);
	while (load(c->state) != rocm_response) {
		if (expired())
			return failure;
		__builtin_amdgcn_s_sleep(1);
	}
	const auto result = c->result;
	store(c->state, rocm_idle);
	store(c->lock, 0);
	return result;
}

extern "C" {
__device__ __attribute__((used)) reg _bpf_helper_ext_0001(reg map, reg key, reg, reg, reg)
{
	return map_call(1, map, key);
}

__device__ __attribute__((used)) reg _bpf_helper_ext_0002(reg map, reg key, reg value, reg flags, reg)
{
	return map_call(2, map, key, value, flags);
}

__device__ __attribute__((used)) reg _bpf_helper_ext_0003(reg map, reg key, reg, reg, reg)
{
	return map_call(3, map, key);
}

// Retain this definition during device-only compilation. The IR linker
// externalizes it before resolving the eBPF helper declaration.
__device__ __attribute__((used)) reg _bpf_helper_ext_0506(reg str, reg, reg, reg, reg)
{
	return printf("%s\n", reinterpret_cast<const char *>(str));
}
}
