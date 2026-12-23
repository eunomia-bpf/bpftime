#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

// Match MAX in src/mailbox.rs and regenerate trampoline_ptx.h after layout changes.
static constexpr int GPU_HELPER_MAX_BUF = 1 << 20;

enum class HelperOperation {
	MAP_LOOKUP = 1,
	MAP_UPDATE = 2,
	MAP_DELETE = 3,
	MAP_GET_NEXT_KEY = 4,
	TRACE_PRINTK = 6,
	GET_CURRENT_PID_TGID = 14,
	PUTS = 501
};

union HelperCallRequest {
	struct {
		char key[GPU_HELPER_MAX_BUF];
	} map_lookup;
	struct {
		char key[GPU_HELPER_MAX_BUF];
		char value[GPU_HELPER_MAX_BUF];
		uint64_t flags;
	} map_update;
	struct {
		char key[GPU_HELPER_MAX_BUF];
	} map_delete;

	struct {
		char fmt[1000];
		int fmt_size;
		unsigned long arg1, arg2, arg3;
	} trace_printk;
	struct {
		char data[10000];
	} puts;
	struct {
	} get_tid_pgid;
};

union HelperCallResponse {
	struct {
		int result;
	} map_update, map_delete, trace_printk, puts;
	struct {
		uintptr_t value;
	} map_lookup;
	struct {
		uint64_t result;
	} get_tid_pgid;
};
struct CommSharedMem {
	volatile int flag1;
	volatile int flag2;
	int comm_lock;
	volatile int request_id;
	volatile long map_id;
	HelperCallRequest req;
	HelperCallResponse resp;
	uint64_t time_sum[8];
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
__device__ __forceinline__ uint64_t read_globaltimer()
{
	uint64_t timestamp;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timestamp));
	return timestamp;
}

__constant__ uintptr_t constData;
__constant__ MapBasicInfo map_info[1024];
// All threads share the single request buffer in CommSharedMem, so the caller's
// payload is written by fill_request inside the critical section that hands it
// to the host; writing it before taking the lock lets a concurrent caller
// overwrite it.
template <typename FillRequest>
__device__ HelperCallResponse make_helper_call(long map_id, int req_id,
					       FillRequest fill_request)
{
	CommSharedMem *g_data = (CommSharedMem *)constData;
	int lane_id = threadIdx.x & 31;
	HelperCallResponse my_resp = {};

	for (int active_lane = 0; active_lane < 32; active_lane++) {
		unsigned int active_mask = __activemask();
		bool lane_is_active = (active_mask >> active_lane) & 1;

		if (lane_is_active && lane_id == active_lane) {
			while (atomicCAS(&g_data->comm_lock, 0, 1) != 0) {
			}
			// CUDA's legacy atomics are relaxed. Order the payload
			// after acquisition and the response read before release.
			__threadfence();
			fill_request(g_data->req);

			int val;
			g_data->request_id = req_id;
			g_data->map_id = map_id;

			asm volatile(".reg .pred p0;\n\t"
					"membar.sys;\n\t"
					"st.global.u32 [%1], 1;\n\t"
					"spin_wait:\n\t"
					"membar.sys;\n\t"
					// volatile will force the read from memory, not cache
					"ld.volatile.global.u32 %0, [%2];\n\t"
					"setp.eq.u32 p0, %0, 0;\n\t"
					"@p0 bra spin_wait;\n\t"
					"st.global.u32 [%2], 0;\n\t"
					"membar.sys;\n\t"
					: "=r"(val)
					: "l"(&g_data->flag1),
					"l"(&g_data->flag2)
					: "memory");

			my_resp = g_data->resp;

			__threadfence();
			atomicExch(&g_data->comm_lock, 0);
		}

		__syncwarp(active_mask);
	}

	return my_resp;
}
static __device__ void simple_memcpy(void *dst, const void *src, int sz)
{
	for (int i = 0; i < sz; i++)
		((char *)dst)[i] = ((const char *)src)[i];
}

__device__ uint64_t getGlobalThreadId()
{
	int x = blockIdx.x * blockDim.x + threadIdx.x;
	int y = blockIdx.y * blockDim.y + threadIdx.y;
	int z = blockIdx.z * blockDim.z + threadIdx.z;
	int width = gridDim.x * blockDim.x;
	int height = gridDim.y * blockDim.y;
	return ((uint64_t)z * width * height) + (y * width) + x;
}
__device__ void *array_map_offset(uint64_t idx, const MapBasicInfo &info,
				  uint64_t map)
{
	if (info.max_thread_count <= getGlobalThreadId()) {
		printf("WARNING: getGlobalThreadId(%lu) exceeds max_thread_count (%lu) of map %lu, please set BPFTIME_MAP_GPU_THREAD_COUNT at syscall-server side\n",
		       getGlobalThreadId(), info.max_thread_count, map);
	}
	return (void *)((uintptr_t)info.extra_buffer +
			idx * info.max_thread_count * info.value_size +
			getGlobalThreadId() * info.value_size);
}

static __device__ __forceinline__ void *
array_value(const MapBasicInfo &info, uint64_t map, uint64_t key)
{
	switch (info.map_type) {
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
		return array_map_offset(*(const uint32_t *)key, info, map);
	case BPF_MAP_TYPE_GPU_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return (char *)info.extra_buffer +
		       (uint64_t)*(const uint32_t *)key * info.value_size;
	default:
		return nullptr;
	}
}

extern "C" __noinline__ __device__ uint64_t _bpf_helper_ext_0001(
	uint64_t map, uint64_t key, uint64_t a, uint64_t b, uint64_t c)
{
	const auto &map_info = ::map_info[map];
	if (auto *value = array_value(map_info, map, key)) {
		if (map_info.map_type == BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP ||
		    map_info.map_type == BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP)
			__threadfence_system();
		return (uintptr_t)value;
	}
	HelperCallResponse resp = make_helper_call(
		(long)map, (int)HelperOperation::MAP_LOOKUP,
		[&](HelperCallRequest &req) {
			simple_memcpy(&req.map_lookup.key,
				      (void *)(uintptr_t)key,
				      map_info.key_size);
		});

	return (uintptr_t)resp.map_lookup.value;
}

extern "C" __noinline__ __device__ uint64_t _bpf_helper_ext_0002(
	uint64_t map, uint64_t key, uint64_t value, uint64_t flags, uint64_t a)
{
	const auto &map_info = ::map_info[map];
	if (auto *dst = array_value(map_info, map, key)) {
		simple_memcpy(dst, (const void *)value, map_info.value_size);
		if (map_info.map_type != BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP)
			__threadfence_system();
		return 0;
	}
	HelperCallResponse resp = make_helper_call(
		(long)map, (int)HelperOperation::MAP_UPDATE,
		[&](HelperCallRequest &req) {
			simple_memcpy(&req.map_update.key,
				      (void *)(uintptr_t)key,
				      map_info.key_size);
			simple_memcpy(&req.map_update.value,
				      (void *)(uintptr_t)value,
				      map_info.value_size);
			req.map_update.flags = (uintptr_t)flags;
		});
	return resp.map_update.result;
}

extern "C" __noinline__ __device__ uint64_t _bpf_helper_ext_0003(
	uint64_t map, uint64_t key, uint64_t a, uint64_t b, uint64_t c)
{
	const auto &map_info = ::map_info[map];
	HelperCallResponse resp = make_helper_call(
		(long)map, (int)HelperOperation::MAP_DELETE,
		[&](HelperCallRequest &req) {
			simple_memcpy(&req.map_delete.key,
				      (void *)(uintptr_t)key,
				      map_info.key_size);
		});
	return resp.map_delete.result;
}

extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0006(uint64_t fmt, uint64_t fmt_size, uint64_t arg1,
		     uint64_t arg2, uint64_t arg3)
{
	HelperCallResponse resp = make_helper_call(
		0, (int)HelperOperation::TRACE_PRINTK,
		[&](HelperCallRequest &req) {
			char *out = (char *)req.trace_printk.fmt;
			char *in = (char *)(uintptr_t)fmt;
			for (auto i = 0; i < fmt_size; i++) {
				out[i] = in[i];
			}
			req.trace_printk.fmt_size = fmt_size;
			req.trace_printk.arg1 = arg1;
			req.trace_printk.arg2 = arg2;
			req.trace_printk.arg3 = arg3;
		});
	return resp.trace_printk.result;
}

extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0014(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	HelperCallResponse resp =
		make_helper_call(0, (int)HelperOperation::GET_CURRENT_PID_TGID,
				 [](HelperCallRequest &) {});
	return resp.get_tid_pgid.result;
}
struct ringbuf_header {
	uint64_t head;
	uint64_t tail;
	int dirty;
};

// perf event output
extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0025(uint64_t ctx, uint64_t map, uint64_t flags, uint64_t data,
		     uint64_t data_size)
{
	const auto &map_info = ::map_info[map];
	if (map_info.map_type == BPF_MAP_TYPE_GPU_RINGBUF_MAP) {
		auto tid = getGlobalThreadId();
		if (tid >= map_info.max_thread_count) {
			// Avoid OOB writes if the map was sized for fewer
			// threads than the current kernel launch.
			return 1;
		}
		// printf("Starting perf output, value size=%d, max entries =
		// %d\n",
		//        map_info.value_size, map_info.max_entries);
		auto entry_size = sizeof(ringbuf_header) +
				  map_info.max_entries * (sizeof(uint64_t) +
							  map_info.value_size);
		// Match the host's 8-byte alignment for each thread's atomic header.
		entry_size = (entry_size + 7) & ~size_t{ 7 };
		auto header =
			(ringbuf_header *)(uintptr_t)(tid * entry_size +
						      (char *)map_info
							      .extra_buffer);
		// printf("header->head=%lu, header->tail=%lu\n", header->head,
		//        header->tail);
		if (header->tail - header->head == map_info.max_entries) {
			// Buffer is full
			// printf("Buffer is full\n");
			return 2;
		}
		header->dirty = 1;
		auto tail_to_put =
			__atomic_fetch_add(&header->tail, 1, __ATOMIC_SEQ_CST);
		auto real_tail = tail_to_put % map_info.max_entries;
		// printf("real tail=%lu\n", real_tail);
		auto buffer =
			((char *)header) + sizeof(ringbuf_header) +
			real_tail * (sizeof(uint64_t) + map_info.value_size);
		// printf("before wrtting size to %lx, of %lu\n",
		//        (uintptr_t)buffer, data_size);
		*(uint64_t *)(uintptr_t)buffer = data_size;
		// printf("before copying..\n");
		simple_memcpy(buffer + sizeof(uint64_t),
			      (void *)(uintptr_t)data, data_size);
		// printf("data copied\n");
		header->dirty = 0;
		// printf("Generated %d bytes of data\n", (int)data_size);
		return 0;

	} else {
		printf("Calling bpf_perf_event_output on unsupported map!");
		return 1;
	}
}

extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0501(uint64_t data, uint64_t, uint64_t, uint64_t, uint64_t)
{
	HelperCallResponse resp = make_helper_call(
		0, (int)HelperOperation::PUTS, [&](HelperCallRequest &req) {
			const char *input = (const char *)data;
			int idx = 0;
			while (input[idx]) {
				req.puts.data[idx] = input[idx];
				idx++;
			}
			req.puts.data[idx] = 0;
		});
	return resp.puts.result;
}

extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0502(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	return read_globaltimer();
}

extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0503(uint64_t x, uint64_t y, uint64_t z, uint64_t, uint64_t)
{
	// get block idx
	*(uint64_t *)(uintptr_t)x = blockIdx.x;
	*(uint64_t *)(uintptr_t)y = blockIdx.y;
	*(uint64_t *)(uintptr_t)z = blockIdx.z;

	return 0;
}
extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0504(uint64_t x, uint64_t y, uint64_t z, uint64_t, uint64_t)
{
	// get block dim
	*(uint64_t *)(uintptr_t)x = blockDim.x;
	*(uint64_t *)(uintptr_t)y = blockDim.y;
	*(uint64_t *)(uintptr_t)z = blockDim.z;

	return 0;
}
extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0505(uint64_t x, uint64_t y, uint64_t z, uint64_t, uint64_t)
{
	// get threadIdx
	*(uint64_t *)(uintptr_t)x = threadIdx.x;
	*(uint64_t *)(uintptr_t)y = threadIdx.y;
	*(uint64_t *)(uintptr_t)z = threadIdx.z;

	return 0;
}
extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0506(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	asm("membar.sys;\n\t");
	return 0;
}
extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0507(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	asm("exit;\n\t");
	return 0;
}
extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0508(uint64_t x, uint64_t y, uint64_t z, uint64_t, uint64_t)
{
	// get grid dim
	*(uint64_t *)(uintptr_t)x = gridDim.x;
	*(uint64_t *)(uintptr_t)y = gridDim.y;
	*(uint64_t *)(uintptr_t)z = gridDim.z;

	return 0;
}

extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0509(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
    // get sm id
    uint32_t sm_id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_id));
    return (uint64_t)sm_id;
}

extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0510(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
    // get warp id
    uint32_t warp_id;
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(warp_id));
    return (uint64_t)warp_id;
}

extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0511(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
    // get lane id
    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane_id));
    return (uint64_t)lane_id;
}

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
		host->resp.map_delete.result = id + 1;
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
