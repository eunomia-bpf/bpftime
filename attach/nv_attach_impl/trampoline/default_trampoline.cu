#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

// Match MAX in src/mailbox.rs and regenerate trampoline_ptx.h after layout changes.
static constexpr int GPU_HELPER_MAX_BUF = 1 << 20;

enum HelperOperation {
	MAP_LOOKUP = 1,
	MAP_UPDATE = 2,
	MAP_DELETE = 3,
	TRACE_PRINTK = 6,
	GET_CURRENT_PID_TGID = 14,
	PUTS = 501
};

union HelperCallRequest {
	struct {
		char key[GPU_HELPER_MAX_BUF];
		char value[GPU_HELPER_MAX_BUF];
		uint64_t flags;
	} map;

	struct {
		char fmt[1000];
		int fmt_size;
		unsigned long arg1, arg2, arg3;
	} trace_printk;
	char puts[10000];
};

struct CommSharedMem {
	volatile int flag1;
	volatile int flag2;
	int comm_lock;
	volatile int request_id;
	volatile long map_id;
	HelperCallRequest req;
	// Lookup addresses and PID/TGID both occupy the entire response word.
	uint64_t resp;
};

// Every module receives the same constData. Only threads on the same
// device contend for this word. The host zeroes it before publication.
static_assert(offsetof(CommSharedMem, comm_lock) == 8);
static_assert(offsetof(CommSharedMem, req) == 24);
static_assert(offsetof(CommSharedMem, resp) == 2097184);
static_assert(sizeof(HelperCallRequest) == 2 * (1 << 20) + sizeof(uint64_t),
	      "HelperCallRequest size changed: update the host struct's "
	      "MAX and regenerate trampoline_ptx.h");

// IPC-based GPU maps (for x86 with CUDA IPC support)
const int BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP = 1502;
const int BPF_MAP_TYPE_GPU_ARRAY_MAP = 1503; // non-per-thread, single-copy
					     // shared array
const int BPF_MAP_TYPE_GPU_RINGBUF_MAP = 1527;
const int BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP = 1504;

// HOST-based GPU maps (for Tegra/platforms without CUDA IPC)
const int BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP = 1512;
const int BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP = 1513;

struct MapBasicInfo {
	bool enabled;
	int key_size;
	int value_size;
	int max_entries;
	int map_type;
	void *extra_buffer;
	uint64_t max_thread_count;
};

__constant__ uintptr_t constData;
__constant__ MapBasicInfo map_info[1024];

// The five arguments always use the eBPF helper calling convention.
#define HELPER(id, a, b, c, d, e)                                             \
	extern "C" __noinline__ __device__ uint64_t _bpf_helper_ext_##id(     \
		uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e)

// All threads share the single request buffer in CommSharedMem. Write the
// caller's payload inside the critical section that hands it to the host.
// Writing it before taking the lock lets another lane overwrite it.
static __device__ __noinline__ uint64_t
make_helper_call(HelperOperation op, uint64_t a = 0, uint64_t b = 0,
		 uint64_t c = 0, uint64_t d = 0, uint64_t e = 0)
{
	CommSharedMem *g_data = (CommSharedMem *)constData;
	int lane_id = threadIdx.x & 31;
	uint64_t result = 0;

	// Serialize participating lanes so the lock holder always makes
	// progress on devices that execute a warp in lockstep.
	for (int active_lane = 0; active_lane < 32; active_lane++) {
		unsigned int active_mask = __activemask();

		if (lane_id == active_lane && (active_mask & (1u << active_lane))) {
			while (atomicCAS(&g_data->comm_lock, 0, 1) != 0) {
			}

			// CUDA's legacy atomics are relaxed. Order the payload
			// after acquisition and the response read before release.
			__threadfence();
			auto &req = g_data->req;

			// Map requests share the key prefix, including deletion.
			const bool map_request = op == MAP_LOOKUP ||
				op == MAP_DELETE || op == MAP_UPDATE;
			if (map_request) {
				memcpy(req.map.key, (const void *)b,
				       map_info[a].key_size);
				if (op == MAP_UPDATE) {
					memcpy(req.map.value, (const void *)c,
					       map_info[a].value_size);
					req.map.flags = d;
				}
			} else if (op == TRACE_PRINTK) {
				memcpy(req.trace_printk.fmt, (const void *)a, b);
				req.trace_printk.fmt_size = b;
				req.trace_printk.arg1 = c;
				req.trace_printk.arg2 = d;
				req.trace_printk.arg3 = e;
			} else if (op == PUTS) {
				auto *src = (const char *)a;
				auto *dst = req.puts;
				while ((*dst++ = *src++)) {
				}
			}
			// GET_CURRENT_PID_TGID needs no payload.

			g_data->request_id = (int)op;
			g_data->map_id = map_request ? a : 0;

			// Publish the payload before the request flag. The volatile
			// response flag must be read from memory on every iteration.
			__threadfence_system();
			g_data->flag1 = 1;
			do {
				__threadfence_system();
			} while (!g_data->flag2);
			g_data->flag2 = 0;
			__threadfence_system();

			// Status helpers return a signed int in the low half. Preserve
			// its sign extension to the eBPF return register.
			result = g_data->resp;
			if (op != MAP_LOOKUP && op != GET_CURRENT_PID_TGID)
				result = (int32_t)result;

			__threadfence();
			atomicExch(&g_data->comm_lock, 0);
		}

		__syncwarp(active_mask);
	}

	return result;
}

__device__ uint64_t getGlobalThreadId()
{
	auto x = blockIdx.x * blockDim.x + threadIdx.x;
	auto y = blockIdx.y * blockDim.y + threadIdx.y;
	uint64_t z = blockIdx.z * blockDim.z + threadIdx.z;
	return ((z * gridDim.y * blockDim.y + y) * gridDim.x * blockDim.x) + x;
}

// Return the element address for a GPU array map, or nullptr if out of bounds.
// Sets is_array when the map uses the device-side array fast path so OOB calls
// fail closed instead of falling through to the host mailbox.
static __device__ __forceinline__ void *
array_value(uint64_t map, uint64_t key, bool &is_array)
{
	const auto &info = map_info[map];
	const bool per_thread =
		info.map_type == BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP ||
		info.map_type == BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP;
	is_array = per_thread ||
		   info.map_type == BPF_MAP_TYPE_GPU_ARRAY_MAP ||
		   info.map_type == BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP ||
		   info.map_type == BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP;
	if (!is_array || !info.extra_buffer || info.max_entries <= 0 || !key)
		return nullptr;
	const uint32_t idx = *(const uint32_t *)key;
	if (idx >= (uint32_t)info.max_entries)
		return nullptr;
	uint64_t slot = idx;
	if (per_thread) {
		const auto tid = getGlobalThreadId();
		if (tid >= info.max_thread_count)
			return nullptr;
		slot = slot * info.max_thread_count + tid;
	}
	return (char *)info.extra_buffer + slot * info.value_size;
}

HELPER(0001, map, key, , , )
{
	if (map >= 1024)
		return 0;
	bool is_array = false;
	auto *value = array_value(map, key, is_array);
	if (is_array) {
		if (!value)
			return 0;
		if (map_info[map].map_type == BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP ||
		    map_info[map].map_type == BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP)
			__threadfence_system();
		return (uintptr_t)value;
	}
	return make_helper_call(MAP_LOOKUP, map, key);
}

HELPER(0002, map, key, value, flags, )
{
	if (map >= 1024)
		return (uint64_t)-7;
	bool is_array = false;
	auto *dst = array_value(map, key, is_array);
	if (is_array) {
		if (!dst)
			return (uint64_t)-7;
		memcpy(dst, (const void *)value, map_info[map].value_size);
		if (map_info[map].map_type != BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP)
			__threadfence_system();
		return 0;
	}
	return make_helper_call(MAP_UPDATE, map, key, value, flags);
}

// Helpers without an array fast path forward the same register tuple.
#define MAILBOX_HELPER(id, op)                                                \
	HELPER(id, a, b, c, d, e)                                            \
	{                                                                     \
		return make_helper_call(op, a, b, c, d, e);                  \
	}

MAILBOX_HELPER(0003, MAP_DELETE)
MAILBOX_HELPER(0006, TRACE_PRINTK)
MAILBOX_HELPER(0014, GET_CURRENT_PID_TGID)
MAILBOX_HELPER(0501, PUTS)
#undef MAILBOX_HELPER

struct ringbuf_header {
	uint64_t head;
	uint64_t tail;
	int dirty;
};

// perf event output
HELPER(0025, ctx, map, flags, data, data_size)
{
	if (map >= 1024)
		return 1;
	const auto &map_info = ::map_info[map];
	if (map_info.map_type != BPF_MAP_TYPE_GPU_RINGBUF_MAP)
		return 1;
	auto tid = getGlobalThreadId();
	if (!map_info.extra_buffer || map_info.max_entries <= 0 ||
	    map_info.value_size <= 0 || tid >= map_info.max_thread_count ||
	    data_size > (uint64_t)map_info.value_size)
		return 1;

	// Each record holds a byte count followed by up to value_size bytes.
	const auto stride = sizeof(uint64_t) + map_info.value_size;
	// Match the host's 8-byte alignment for each thread's atomic header.
	auto bytes = sizeof(ringbuf_header) + map_info.max_entries * stride;
	bytes = (bytes + 7) & ~size_t{ 7 };
	auto base = (char *)map_info.extra_buffer + tid * bytes;
	auto header = (ringbuf_header *)base;

	// Buffer is full
	if (header->tail - header->head >= (uint64_t)map_info.max_entries)
		return 2;

	// Keep the host reader off this ring while the new tail points at
	// an incomplete record, including when the tail wraps to slot zero.
	header->dirty = 1;
	auto tail = __atomic_fetch_add(&header->tail, 1, __ATOMIC_SEQ_CST);
	auto buffer = base + sizeof(*header) + (tail % map_info.max_entries) * stride;

	*(uint64_t *)buffer = data_size;
	memcpy(buffer + sizeof(uint64_t), (const void *)data, data_size);

	header->dirty = 0;
	return 0;
}

#define DIM_HELPER(id, dim)                                                   \
	HELPER(id, x, y, z, , )                                               \
	{                                                                     \
		*(uint64_t *)x = dim.x;                                       \
		*(uint64_t *)y = dim.y;                                       \
		*(uint64_t *)z = dim.z;                                       \
		return 0;                                                     \
	}

// get block idx
DIM_HELPER(0503, blockIdx)

// get block dim
DIM_HELPER(0504, blockDim)

// get threadIdx
DIM_HELPER(0505, threadIdx)

// get grid dim
DIM_HELPER(0508, gridDim)
#undef DIM_HELPER

#define REGISTER_HELPER(id, reg, type, width, constraint)                      \
	HELPER(id, , , , , )                                                  \
	{                                                                     \
		type value;                                                   \
		asm volatile("mov." width " %0, %%" #reg ";" : constraint(value)); \
		return value;                                                 \
	}

// Read the global timer in nanoseconds.
REGISTER_HELPER(0502, globaltimer, uint64_t, "u64", "=l")

// get sm id
REGISTER_HELPER(0509, smid, uint32_t, "u32", "=r")

// get warp id
REGISTER_HELPER(0510, warpid, uint32_t, "u32", "=r")

// get lane id
REGISTER_HELPER(0511, laneid, uint32_t, "u32", "=r")
#undef REGISTER_HELPER

HELPER(0506, , , , , )
{
	asm("membar.sys;\n\t");
	return 0;
}

HELPER(0507, , , , , )
{
	asm("exit;\n\t");
	return 0;
}

#undef HELPER

#ifndef __CUDA_ARCH__
#include "../trampoline_ptx.h"
#include <cuda.h>
#include <chrono>
#include <cstring>
#include <string>

// Launch the actual bundled trampoline twice, in independent modules.
// A zero-sized key lets helper 3 send just the module's map id.
int main()
{
#define CHECK(call) do { if ((call) != 0) return 1; } while (0)
	CHECK(cudaFree(nullptr));
	CommSharedMem *host = nullptr;
	CHECK(cudaHostAlloc(&host, sizeof(*host), cudaHostAllocMapped));
	std::memset(host, 0, sizeof(*host));
	void *device = nullptr;
	CHECK(cudaHostGetDevicePointer(&device, host, 0));
	const std::string ptx = std::string(TRAMPOLINE_PTX) + R"(
.visible .global .align 8 .u64 reply;
.visible .entry probe(.param .u64 id) {
	.reg .b64 %map, %zero, %result;
	ld.param.u64 %map, [id];
	mov.u64 %zero, 0;
	call (%result), _bpf_helper_ext_0003, (%map, %zero, %zero, %zero, %zero);
	st.global.u64 [reply], %result;
	ret;
}
)";
	CUmodule modules[2];
	CUstream streams[2];
	CUfunction probes[2];
	for (int i = 0; i < 2; ++i) {
		CHECK(cuModuleLoadData(&modules[i], ptx.c_str()));
		CUdeviceptr data;
		CHECK(cuModuleGetGlobal(&data, nullptr, modules[i], "constData"));
		CHECK(cuMemcpyHtoD(data, &device, sizeof(device)));
		CHECK(cuModuleGetFunction(&probes[i], modules[i], "probe"));
		CHECK(cuStreamCreate(&streams[i], CU_STREAM_NON_BLOCKING));
	}
	for (uint64_t i = 0; i < 2; ++i) {
		void *args[] = { &i };
		CHECK(cuLaunchKernel(probes[i], 1, 1, 1, 1, 1, 1, 0,
				     streams[i], args, nullptr));
	}
	using namespace std::chrono;
	auto deadline = steady_clock::now() + seconds(5);
	unsigned seen = 0;
	for (int i = 0; i < 2; ++i) {
		while (!__atomic_load_n(&host->flag1, __ATOMIC_ACQUIRE))
			if (steady_clock::now() > deadline)
				return 1;
		auto id = host->map_id;
		if (__atomic_load_n(&host->comm_lock, __ATOMIC_RELAXED) != 1 ||
		    host->request_id != 3 || id < 0 || id > 1)
			return 1;
		seen |= 1u << id;
		host->flag1 = 0;
		host->resp = id + 1;
		__atomic_store_n(&host->flag2, 1, __ATOMIC_RELEASE);
	}
	for (int i = 0; i < 2; ++i) {
		while (cuStreamQuery(streams[i]) == CUDA_ERROR_NOT_READY)
			if (steady_clock::now() > deadline)
				return 1;
		CHECK(cuStreamSynchronize(streams[i]));
		CUdeviceptr reply;
		uint64_t result = 0;
		CHECK(cuModuleGetGlobal(&reply, nullptr, modules[i], "reply"));
		CHECK(cuMemcpyDtoH(&result, reply, sizeof(result)));
		if (result != uint64_t(i + 1))
			return 1;
		CHECK(cuStreamDestroy(streams[i]));
		CHECK(cuModuleUnload(modules[i]));
	}
	bool ok = seen == 3 && !host->comm_lock && !host->flag2;
	CHECK(cudaFreeHost(host));
	return ok ? 0 : 1;
}
#endif
