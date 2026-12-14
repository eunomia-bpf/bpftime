#include <__clang_cuda_builtin_vars.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <iostream>
#include <iterator>
#include <ostream>
#include <stdio.h>
#include <string>
#include <thread>
#include <vector>

/* clang++-17 -S ./default_trampoline.cu -Wall --cuda-gpu-arch=sm_60 -O2
 * -L/usr/local/cuda/lib64/ -lcudart*/
// This layout-affecting constant must match BPFTIME_GPU_HELPER_MAX_BUF in
// runtime/include/bpf_attach_ctx.hpp, and `trampoline_ptx.h` must be
// regenerated whenever it changes: the host side allocates CommSharedMem from
// the hpp and the device side writes into the same bytes using the offsets
// compiled from this file.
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
/**
 * 我们在这块结构体里放两个标志位和一个简单的参数字段
 * - flag1: device -> host 的信号，“我有请求要处理”
 * - flag2: host   -> device 的信号，“我处理完了”
 * - paramA: 设备端写入的参数，让主机端使用
 */
struct CommSharedMem {
	volatile int flag1;
	volatile int flag2;
	int occupy_flag;
	volatile int request_id;
	volatile long map_id;
	HelperCallRequest req;
	HelperCallResponse resp;
	uint64_t time_sum[8];
};

// The host side allocates and zeroes the same bytes from the struct declared in
// runtime/include/bpf_attach_ctx.hpp. A difference here is silent: the device
// would read and write the wrong offsets in a buffer the host allocated one
// size smaller or larger. Keep the two in step, and regenerate
// `trampoline_ptx.h` (make -C attach/nv_attach_impl/trampoline) when either
// changes.
static_assert(sizeof(HelperCallRequest) == 2 * (1 << 20) + sizeof(uint64_t),
	      "HelperCallRequest size changed: update the host struct's "
	      "BPFTIME_GPU_HELPER_MAX_BUF and regenerate trampoline_ptx.h");

const int BPF_MAP_TYPE_GPU_HASH_MAP = 1501; // non-per-thread, single-copy shared hashmap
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
__device__ int __bpftime_comm_lock = 0;
extern "C" __device__ void spin_lock(volatile int *lock)
{
	while (atomicCAS((int *)lock, 0, 1) == 1) {
	}
	// printf("lock acquired by %d\n", threadIdx.x + blockIdx.x *
	// blockDim.x);
}

extern "C" __device__ void spin_unlock(int *lock)
{
	atomicExch(lock, 0);
	// printf("lock released by %d\n", threadIdx.x + blockIdx.x *
	// blockDim.x);
}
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
			spin_lock(&__bpftime_comm_lock);
			// Once latched, the host may still be reading the request
			// that timed out, so req is left untouched; the latch test
			// below then returns the local fallback.
			if (*(volatile int *)&g_data->occupy_flag == 0)
				fill_request(g_data->req);

			const unsigned long long timeout_resp =
				(req_id == (int)HelperOperation::MAP_LOOKUP) ?
					0ULL :
					~0ULL;
			unsigned long long raw_resp = timeout_resp;

			// Bound the host-response poll to 1,000,000 iterations so an
			// unanswered request (exited host, rejected map_id, GPU reset)
			// returns a local fallback (nullptr for lookup, -1 for integer
			// helpers) and latches occupy_flag instead of hanging the SM or
			// letting a later call consume a delayed in-flight host reply.
			asm volatile("{ .reg .pred p0, p1, p_cont, p_poison; \n\t"
				     "  .reg .b32 t, f2, occ;                \n\t"
				     "  ld.global.u32 occ, [%3];             \n\t"
				     "  setp.ne.u32 p_poison, occ, 0;        \n\t"
				     "  @p_poison mov.b64 %0, %5;            \n\t"
				     "  @p_poison bra spin_done;             \n\t"
				     "  st.volatile.u32 [%6], %8;             \n\t"
				     "  st.volatile.u64 [%7], %9;             \n\t"
				     "  membar.sys;                          \n\t"
				     "  st.global.u32 [%1], 1;               \n\t"
				     "  mov.u32 t, 0;                        \n\t"
				     "  spin_wait:                           \n\t"
				     "  membar.sys;                          \n\t"
				     "  ld.volatile.global.u32 f2, [%2];     \n\t"
				     "  setp.eq.u32 p0, f2, 0;               \n\t"
				     "  add.u32 t, t, 1;                     \n\t"
				     "  setp.lt.u32 p1, t, 1000000;          \n\t"
				     "  and.pred p_cont, p0, p1;             \n\t"
				     "  @p_cont bra spin_wait;               \n\t"
				     "  membar.sys;                          \n\t"
				     "  @!p0 ld.global.u64 %0, [%4];         \n\t"
				     "  @!p0 st.global.u32 [%2], 0;          \n\t"
				     "  @p0 mov.b64 %0, %5;                  \n\t"
				     "  @p0 st.global.u32 [%3], 1;           \n\t"
				     "  @p0 st.global.u32 [%1], 0;           \n\t"
				     "  membar.sys;                          \n\t"
				     "  spin_done: }                         \n\t"
				     : "=&l"(raw_resp)
				     : "l"(&g_data->flag1),
				       "l"(&g_data->flag2),
				       "l"(&g_data->occupy_flag),
				       "l"(&g_data->resp),
				       "l"(timeout_resp),
				       "l"(&g_data->request_id),
				       "l"(&g_data->map_id),
				       "r"(req_id),
				       "l"(map_id)
				     : "memory");

			__builtin_memcpy(&my_resp, &raw_resp, sizeof(my_resp));

			spin_unlock(&__bpftime_comm_lock);
		}

		__syncwarp(active_mask);
	}

	return my_resp;
}
extern "C" __device__ inline void simple_memcpy(void *dst, void *src, int sz)
{
	for (int i = 0; i < sz; i++)
		((char *)dst)[i] = ((char *)src)[i];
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

extern "C" __noinline__ __device__ uint64_t _bpf_helper_ext_0001(
	uint64_t map, uint64_t key, uint64_t a, uint64_t b, uint64_t c)
{
	const auto &map_info = ::map_info[map];
	// IPC-based per-thread array map
	if (map_info.map_type == BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP) {
		auto real_key = *(uint32_t *)(uintptr_t)key;
		auto offset = array_map_offset(real_key, map_info, map);
		return (uint64_t)offset;
	}
	// Fast-path for non-per-thread GPU array map: single shared copy on
	// device-visible UVA
	if (map_info.map_type == BPF_MAP_TYPE_GPU_ARRAY_MAP ||
	    map_info.map_type == BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP) {
		auto real_key = *(uint32_t *)(uintptr_t)key;
		auto base = (char *)map_info.extra_buffer;
		// printf("real_key=%u, base=%lx, value_size=%lu, mapfd=%d\n",real_key,(uintptr_t)base,(unsigned long)map_info.value_size,(int)map);
		return (uint64_t)(uintptr_t)(base +
					     (uint64_t)real_key *
						     map_info.value_size);
	}
	// HOST-based per-thread array map (for Tegra)
	if (map_info.map_type == BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP) {
		auto real_key = *(uint32_t *)(uintptr_t)key;
		auto offset = array_map_offset(real_key, map_info, map);
		asm("membar.sys;"); // Ensure CPU writes are visible to GPU
		return (uint64_t)offset;
	}
	// HOST-based non-per-thread GPU array map (for Tegra)
	if (map_info.map_type == BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP) {
		auto real_key = *(uint32_t *)(uintptr_t)key;
		auto base = (char *)map_info.extra_buffer;
		asm("membar.sys;"); // Ensure CPU writes are visible to GPU
		return (uint64_t)(uintptr_t)(base + (uint64_t)real_key * map_info.value_size);
	}
	// printf("helper1 map %ld keysize=%d valuesize=%d\n", map,
	//        map_info.key_size, map_info.value_size);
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
	// IPC-based per-thread array map
	if (map_info.map_type == BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP) {
		auto real_key = *(uint32_t *)(uintptr_t)key;
		auto offset = array_map_offset(real_key, map_info, map);
		simple_memcpy(offset, (void *)(uintptr_t)value,
			      map_info.value_size);
		return 0;
	}
	// Fast-path for non-per-thread GPU array map: memcpy overwrite, system
	// fence for visibility
	if (map_info.map_type == BPF_MAP_TYPE_GPU_ARRAY_MAP ||
	    map_info.map_type == BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP) {
		auto real_key = *(uint32_t *)(uintptr_t)key;
		auto base = (char *)map_info.extra_buffer;
		auto dst =
			(void *)(uintptr_t)(base + (uint64_t)real_key *
							   map_info.value_size);
		simple_memcpy(dst, (void *)(uintptr_t)value,
			      map_info.value_size);
		asm("membar.sys;                      \n\t");
		return 0;
	}
	// HOST-based per-thread array map (for Tegra)
	if (map_info.map_type == BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP) {
		auto real_key = *(uint32_t *)(uintptr_t)key;
		auto offset = array_map_offset(real_key, map_info, map);
		simple_memcpy(offset, (void *)(uintptr_t)value,
			      map_info.value_size);
		asm("membar.sys;"); // Ensure GPU writes are visible to CPU
		return 0;
	}
	// HOST-based non-per-thread GPU array map (for Tegra)
	if (map_info.map_type == BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP) {
		auto real_key = *(uint32_t *)(uintptr_t)key;
		auto base = (char *)map_info.extra_buffer;
		auto dst = (void *)(uintptr_t)(base + (uint64_t)real_key * map_info.value_size);
		simple_memcpy(dst, (void *)(uintptr_t)value, map_info.value_size);
		asm("membar.sys;"); // Ensure GPU writes are visible to CPU
		return 0;
	}
	// printf("helper2 map %ld keysize=%d
	// valuesize=%d\n",map,map_info.key_size,map_info.value_size);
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
	// printf("helper3 map %ld keysize=%d
	// valuesize=%d\n",map,map_info.key_size,map_info.value_size);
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
	// printf("Calling 0006 fmt %s\n",(char*)fmt);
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
	asm("membar.sys;                      \n\t");
	return 0;
}
extern "C" __noinline__ __device__ uint64_t
_bpf_helper_ext_0507(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)
{
	asm("exit;                      \n\t");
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

extern "C" __global__ void bpf_main(void *mem, size_t sz)
{
	printf("kernel function entered, mem=%lx, memsz=%ld\n", (uintptr_t)mem,
	       sz);
	char buf[16] = "aaa";
	printf("setup function, const data=%lx\n", constData);
	auto result = _bpf_helper_ext_0001(1ull << 32, (uintptr_t)buf, 0, 0, 0);
	_bpf_helper_ext_0002(1ull << 32, (uintptr_t)buf, (uintptr_t)buf, 0, 0);
	_bpf_helper_ext_0003(1ull << 32, (uintptr_t)buf, 0, 0, 0);
	const char msg[] = "Message from bpf: %d, %lx";
	_bpf_helper_ext_0006((uint64_t)(uintptr_t)msg, sizeof(msg), 10, 20, 0);

	printf("call done\n");
	printf("got response %d at %d\n", *(int *)result,
	       threadIdx.x + blockIdx.x * blockDim.x);
	*(int *)mem = 123;
}

static std::atomic<bool> should_exit;
void signal_handler(int)
{
	should_exit.store(true);
}
int main()
{
	signal(SIGINT, signal_handler);

	// 1. 先在主机上分配一块普通内存
	CommSharedMem *hostMem = (CommSharedMem *)malloc(sizeof(CommSharedMem));
	if (!hostMem) {
		std::cerr << "Failed to allocate hostMem\n";
		return -1;
	}

	// 2. 注册成 pinned memory (可被GPU直接访问)
	cudaError_t err = cudaHostRegister(hostMem, sizeof(CommSharedMem),
					   cudaHostRegisterMapped);
	if (err != cudaSuccess) {
		std::cerr
			<< "cudaHostRegister error: " << cudaGetErrorString(err)
			<< "\n";
		free(hostMem);
		return -1;
	}

	// 3. 获取对应的设备指针(这样DeviceKernel就能直接访问这个地址)
	CommSharedMem *devPtr = nullptr;
	err = cudaHostGetDevicePointer((void **)&devPtr, (void *)hostMem, 0);
	if (err != cudaSuccess) {
		std::cerr << "cudaHostGetDevicePointer error: "
			  << cudaGetErrorString(err) << "\n";
		cudaHostUnregister(hostMem);
		free(hostMem);
		return -1;
	}
	printf("dev ptr should be %lx, host ptr is %lx\n", (uintptr_t)devPtr,
	       (uintptr_t)hostMem);
	err = cudaMemcpyToSymbol(constData, &devPtr, sizeof(CommSharedMem *));
	if (err != cudaSuccess) {
		std::cerr << "cudaMemcpyToSymbol error: "
			  << cudaGetErrorString(err) << "\n";
		cudaHostUnregister(hostMem);
		free(hostMem);
		return -1;
	}
	int buf = 11223344;
	err = cudaHostRegister((void *)&buf, sizeof(buf),
			       cudaHostRegisterMapped);
	if (err != cudaSuccess) {
		std::cerr << "cudaHostRegister(2) error: "
			  << cudaGetErrorString(err) << " " << err << "\n";
		cudaHostUnregister(hostMem);
		free(hostMem);
		return -1;
	}
	char *devPtrStr = nullptr;
	err = cudaHostGetDevicePointer((void **)&devPtrStr, (void *)&buf, 0);
	if (err != cudaSuccess) {
		std::cerr << "cudaHostGetDevicePointer(2) error: "
			  << cudaGetErrorString(err) << "\n";
		cudaHostUnregister(hostMem);
		free(hostMem);
		return -1;
	}
	// 初始化标志位
	memset(hostMem, 0, sizeof(*hostMem));
	// 4. 启动一个线程, 模拟host侧的处理逻辑
	std::thread hostThread([&]() {
		std::cout << "[Host Thread] Start waiting...\n";

		// 这里简单用轮询，检测到flag1=1就处理
		while (!should_exit.load()) {
			if (hostMem->flag1 == 1) {
				// 清掉flag1防止重复处理
				hostMem->flag1 = 0;
				// 假设处理数据 paramA
				std::cout
					<< "[Host Thread] Got request: req_id="
					<< hostMem->request_id
					<< ", handling...\n";
				if (hostMem->request_id == 1) {
					std::cout << "call map_lookup="
						  << hostMem->req.map_lookup.key
						  << std::endl;
					// strcpy(hostMem->resp.map_lookup.value,
					//        "your value");
					hostMem->resp.map_lookup.value =
						reinterpret_cast<uintptr_t>(
							devPtrStr);
				}
				// std::atomic_thread_fence(std::memory_order_seq_cst);

				// 处理完后, 把 flag2=1, 让设备端退出自旋
				hostMem->flag2 = 1;

				// 在实际开发中，可以加个内存栅栏，比如：
				std::atomic_thread_fence(
					std::memory_order_seq_cst);

				// 处理一次就退出本线程循环
				// break;
				std::cout << "handle done, timesum = "
					  << hostMem->time_sum[1] << std::endl;
			}

			// 为了演示，这里短暂休眠，避免100%占用CPU
			std::this_thread::sleep_for(
				std::chrono::milliseconds(10));
		}

		std::cout << "[Host Thread] Done.\n";
	});
	std::vector<MapBasicInfo> local_map_info(256);

	local_map_info[1].enabled = true;
	local_map_info[1].key_size = 16;
	local_map_info[1].value_size = 16;
	cudaMemcpyToSymbol(map_info, local_map_info.data(),
			   sizeof(MapBasicInfo) * local_map_info.size());
	// 5. 启动核函数 (只发1个block,1个thread做演示)
	bpf_main<<<1, 1>>>(hostMem, sizeof(*hostMem));

	// 等待核函数执行完毕
	cudaDeviceSynchronize();

	// 等待host线程结束
	hostThread.join();

	// 6. 收尾：解绑 pinned memory 并释放
	cudaHostUnregister(hostMem);
	free(hostMem);

	std::cout << "All done.\n";
	return 0;
}
