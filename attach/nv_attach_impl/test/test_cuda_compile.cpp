#include "bpf_attach_ctx.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "cuda_helper_abi.hpp"
#include "catch2/catch_test_macros.hpp"
#include <bpftime_prog.hpp>
#include <bpftime_shm.hpp>
#include <cuda.h>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <thread>

static_assert(bpftime::shm_safe_type<bpftime::cuda::HelperCallRequest>);
static_assert(bpftime::shm_safe_type<bpftime::cuda::HelperCallResponse>);
static_assert(bpftime::shm_safe_type<bpftime::cuda::CommSharedMem>);
using namespace bpftime;

/*
 * test_prog is the bytecode of:
 *
 * static void *(* const bpf_map_lookup_elem)(void *map, const void *key) =
 *	(void *) 1;
 *
 * int my_main(char* mem, unsigned long len) {
 *     int buf[4]={111,0,0,0};
 *     int* value = bpf_map_lookup_elem((void*)1,buf);
 *     ((int*)mem)[0] = *value;
 *     return 0;
 * }
 */
static const struct ebpf_inst test_prog[] = {
	// r6 = r1
	{ EBPF_OP_MOV64_REG, 6, 1, 0, 0 },
	// r1 = 111
	{ EBPF_OP_MOV64_IMM, 1, 0, 0, 111 },
	// *(u32 *)(r10 - 16) = r1
	{ EBPF_OP_STXW, 10, 1, -16, 0 },
	// r1 = 0
	{ EBPF_OP_MOV64_IMM, 1, 0, 0, 0 },
	// *(u32 *)(r10 - 4) = r1
	{ EBPF_OP_STXW, 10, 1, -4, 0 },
	// *(u32 *)(r10 - 8) = r1
	{ EBPF_OP_STXW, 10, 1, -8, 0 },
	// *(u32 *)(r10 - 12) = r1
	{ EBPF_OP_STXW, 10, 1, -12, 0 },
	// r2 = r10
	{ EBPF_OP_MOV64_REG, 2, 10, 0, 0 },
	// r2 += -16
	{ EBPF_OP_ADD64_IMM, 2, 0, 0, -16 },
	// r1 = 1
	{ EBPF_OP_MOV64_IMM, 1, 0, 0, 1 },
	// CALL 1
	{ EBPF_OP_CALL, 0, 0, 0, 1 },
	// r1 = *(u32 *)(r0 + 0)
	{ EBPF_OP_LDXW, 1, 0, 0, 0 },
	// *(u32 *)(r6 + 0) = r1
	{ EBPF_OP_STXW, 6, 1, 0, 0 },
	// r0 = 0
	{ EBPF_OP_MOV64_IMM, 0, 0, 0, 0 },
	// EXIT
	{ EBPF_OP_EXIT, 0, 0, 0, 0 }

};

static uint64_t placeholder_helper(uint64_t, uint64_t, uint64_t, uint64_t,
				   uint64_t) noexcept
{
	return 0;
}

TEST_CASE("Test cuda compile")
{
	bpftime_prog prog(test_prog, std::size(test_prog),
			  "test_cuda_prog__cuda");
	prog.bpftime_prog_register_raw_helper(
		bpftime_helper_info{ .index = 1,
				     .name = "bpf_map_lookup",
				     .fn = &placeholder_helper });
	REQUIRE(prog.bpftime_prog_load(true) == 0);
}

TEST_CASE("CUDA watcher stops before shared-memory teardown")
{
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	bpf_attach_ctx ctx;
	auto *comm = static_cast<cuda::CommSharedMem *>(
		ctx.get_gpu_comm_shared_mem_ptr());
	REQUIRE(comm != nullptr);
	comm->request_id = -1;
	comm->flag2 = 0;
	comm->flag1 = 1;
	for (int attempt = 0; attempt < 100 && comm->flag2 != 1; attempt++)
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	REQUIRE(comm->flag2 == 1);

	bpftime_destroy_global_shm();
	std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

TEST_CASE("GPU maps share one CUDA context instead of creating one per map")
{
	const std::string shm_name =
		"bpftime_cuda_ctx_ut_" + std::to_string(getpid());
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(), 1) == 0);
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	REQUIRE(cuInit(0) == CUDA_SUCCESS);
	bpf_map_attr attr;
	attr.type = (int)bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP;
	attr.key_size = 4;
	attr.value_size = 8;
	attr.max_ents = 16;
	// The first GPU map creates bpftime's context; later maps must reuse it.
	REQUIRE(bpftime_maps_create(-1, "gpu_ctx_0", attr) >= 0);
	size_t free_before = 0, free_after = 0, total = 0;
	REQUIRE(cuMemGetInfo(&free_before, &total) == CUDA_SUCCESS);
	for (int i = 1; i <= 4; i++)
		REQUIRE(bpftime_maps_create(
				-1, ("gpu_ctx_" + std::to_string(i)).c_str(),
				attr) >= 0);
	REQUIRE(cuMemGetInfo(&free_after, &total) == CUDA_SUCCESS);
	bpftime_destroy_global_shm();
	bpftime_rs_shm_remove(shm_name.c_str());
	unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	// A CUDA context costs on the order of 100 MiB of device memory; four
	// tiny maps allocate a few MiB at most.
	CHECK((long long)free_before - (long long)free_after < 32LL << 20);
}

TEST_CASE("Closing a GPU array map releases its device buffer")
{
	REQUIRE(cuInit(0) == CUDA_SUCCESS);
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	bpf_map_attr attr;
	attr.type = (int)bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP;
	attr.key_size = sizeof(uint32_t);
	attr.value_size = 1 << 20;
	attr.max_ents = 256; // 256 MiB device buffer
	auto free_device_bytes = [] {
		size_t free_bytes = 0, total = 0;
		REQUIRE(cuMemGetInfo(&free_bytes, &total) == CUDA_SUCCESS);
		return free_bytes;
	};
	int fd = bpftime_maps_create(-1, "gpu_free", attr);
	REQUIRE(fd >= 0);
	const size_t with_map = free_device_bytes();
	bpftime_close(fd);
	CHECK(free_device_bytes() >= with_map + (128u << 20));
	bpftime_destroy_global_shm();
}
