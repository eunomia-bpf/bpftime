#include "bpftime_gpu_hooks.hpp"
#include "nv_bridge.hpp"
#include "ptx_compiler/ptx_compiler.hpp"
#include "ptx_pass_config.h"
#include "base_attach_impl.hpp"
#include "bpftime_shm.h"
#include <ebpf_inst.h>
#include "cuda_helper_abi.hpp"
#include "test.hpp"
#include <cuda.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <thread>
#include <type_traits>

static_assert(std::is_trivially_copyable_v<bpftime::cuda::HelperCallRequest>);
static_assert(std::is_trivially_copyable_v<bpftime::cuda::HelperCallResponse>);
static_assert(std::is_trivially_copyable_v<bpftime::cuda::CommSharedMem>);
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
static struct ebpf_inst test_prog[] = {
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
	ProgState prog{};
	prog.name = "test_cuda_prog__cuda";
	prog.data = test_prog;
	prog.count = std::size(test_prog);
	prog.cuda = true;
	auto *vm = bpftime_config()->vm_name;
	bpftime_rs_prog_init(&prog, vm);
	int rc = bpftime_rs_register(&prog, 1, "bpf_map_lookup",
				     reinterpret_cast<void *>(&placeholder_helper));
	if (rc == 0)
		rc = bpftime_rs_load(&prog, false, vm);
	bpftime_rs_prog_unload(&prog, true);
	REQUIRE(rc == 0);
}

TEST_CASE("Bundled PTX compiler recovers after invalid input")
{
	void *handle = nullptr;
	auto api = load_nv_attach_impl_ptx_compiler(
		DEFAULT_PTX_COMPILER_SHARED_LIB, handle);
	REQUIRE(api);
	std::unique_ptr<void, int (*)(void *)> library(handle, dlclose);
	std::unique_ptr<nv_attach_impl_ptx_compiler, decltype(api->destroy)>
		compiler(api->create(), api->destroy);
	REQUIRE(compiler);
	const char *args[] = { "--gpu-name=sm_75" };
	const char *ptx = ".version 7.0\n.target sm_75\n.address_size 64\n"
			  ".visible .entry probe() { ret; }\n";
	for (auto source : { ptx, "invalid", ptx }) {
		auto rc = api->compile(compiler.get(), source, args, 1);
		uint8_t *data;
		size_t size;
		REQUIRE(api->get_compiled_program(compiler.get(), &data, &size) == 0);
		if (source == ptx) {
			REQUIRE(rc == 0);
			REQUIRE(size >= 4);
			REQUIRE(std::memcmp(data, "\177ELF", 4) == 0);
			REQUIRE_FALSE(*api->get_error_log(compiler.get()));
		} else {
			REQUIRE(rc != 0);
			REQUIRE(size == 0);
			REQUIRE(*api->get_error_log(compiler.get()));
		}
	}
}

TEST_CASE("CUDA watcher stops before shared-memory teardown")
{
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	std::unique_ptr<void, decltype(&bpftime_gpu_destroy_attach_state)> ctx(
		bpftime_gpu_create_attach_state(),
		bpftime_gpu_destroy_attach_state);
	REQUIRE(ctx != nullptr);
	bpftime_gpu_start_watcher(ctx.get());
	auto *comm = static_cast<cuda::CommSharedMem *>(
		bpftime_gpu_comm_shared_mem(ctx.get()));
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
	bpf_map_attr attr{ .gpu_thread_count = 1024 };
	attr.type = (int)bpftime::BPF_MAP_TYPE_GPU_ARRAY_MAP;
	attr.key_size = 4;
	attr.value_size = 8;
	attr.max_ents = 16;
	// Reusing the source fd must leave a duplicated device allocation live.
	REQUIRE(bpftime_maps_create(7, "gpu_original", attr) == 7);
	uint32_t key = 0;
	uint64_t value = 42;
	REQUIRE(bpftime_map_update_elem(7, &key, &value, 0) == 0);
	REQUIRE(bpftime_maps_dup(7, 8) == 8);
	bpftime_close(7);
	REQUIRE(bpftime_maps_create(7, "gpu_new", attr) == 7);
	auto *old = static_cast<const uint64_t *>(
		bpftime_map_lookup_elem(8, &key));
	REQUIRE(old != nullptr);
	REQUIRE(*old == value);
	bpftime_close(7);
	bpftime_close(8);
	// The first GPU map creates bpftime's context; later maps must reuse
	// it.
	int fds[5];
	fds[0] = bpftime_maps_create(-1, "gpu_ctx_0", attr);
	REQUIRE(fds[0] >= 0);
	size_t free_before = 0, free_after = 0, total = 0;
	REQUIRE(cuMemGetInfo(&free_before, &total) == CUDA_SUCCESS);
	for (int i = 1; i <= 4; i++) {
		fds[i] = bpftime_maps_create(
			-1, ("gpu_ctx_" + std::to_string(i)).c_str(), attr);
		REQUIRE(fds[i] >= 0);
	}
	REQUIRE(cuMemGetInfo(&free_after, &total) == CUDA_SUCCESS);
	for (int fd : fds)
		bpftime_close(fd);
	bpftime_destroy_global_shm();
	bpftime_rs_shm_remove(shm_name.c_str());
	unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	// A CUDA context costs on the order of 100 MiB of device memory; four
	// tiny maps allocate a few MiB at most.
	REQUIRE((long long)free_before - (long long)free_after < 32LL << 20);
}

TEST_CASE("Closing a GPU array map releases its device buffer")
{
	REQUIRE(cuInit(0) == CUDA_SUCCESS);
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	bpf_map_attr attr{ .gpu_thread_count = 1024 };
	attr.type = (int)bpftime::BPF_MAP_TYPE_GPU_ARRAY_MAP;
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
	REQUIRE(free_device_bytes() >= with_map + (128u << 20));
	bpftime_destroy_global_shm();
}

TEST_CASE("GPU host arrays stay in shared state across reopen and slot reuse")
{
	const auto name = "bpftime_gpu_host_" + std::to_string(getpid());
	REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0);
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	REQUIRE(bpftime_global_shm_is_initialized());
	// Ignore unrelated sessions sharing the same /dev/shm namespace.
	auto objects = [&] {
		size_t count = 0;
		for (const auto &file :
		     std::filesystem::directory_iterator("/dev/shm"))
			if (file.path().filename().string().starts_with(name))
				++count;
		return count;
	};
	const auto baseline = objects();
	REQUIRE(baseline > 0);
	REQUIRE(baseline <= 2);
	bpf_map_attr attr{ .gpu_thread_count = 1024 };
	attr.type = int(bpftime::BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP);
	attr.key_size = attr.value_size = sizeof(uint32_t);
	attr.max_ents = UINT32_MAX;
	REQUIRE(bpftime_maps_create(7, "too_large", attr) < 0);
	REQUIRE(bpftime_map_storage(7) == nullptr);
	REQUIRE(objects() == baseline);
	attr.max_ents = 2;
	uint32_t key = 1, value = 42;
	for (int i = 0; i < 2; ++i) {
		// Reuse the slot for a per-thread array. A requested zero
		// threads becomes one in the constructed map.
		if (i == 1) {
			attr.type = int(
				bpftime::BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP);
			attr.gpu_thread_count = 0;
		}
		REQUIRE(bpftime_maps_create(7, "gpu_host", attr) == 7);
		REQUIRE(bpftime_map_value_size_from_syscall(7) ==
			sizeof(value));
		REQUIRE(objects() == baseline);
		REQUIRE(bpftime_in_shm(bpftime_map_storage(7)));
		auto *v = static_cast<const uint32_t *>(
			bpftime_map_lookup_elem(7, &key));
		REQUIRE(v != nullptr);
		REQUIRE(bpftime_in_shm(const_cast<uint32_t *>(v)));
		REQUIRE(*v == 0);
		REQUIRE(bpftime_map_update_elem(7, &key, &value, 0) == 0);
		REQUIRE(*v == value);
		// Reopen at a different address, without using a device.
		size_t bytes;
		auto *base = bpftime_state_mapping(&bytes);
		REQUIRE(base != nullptr);
		auto pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			bpftime_destroy_global_shm();
			if (mmap(base, 1, PROT_NONE,
				 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) != base)
				_exit(1);
			bpftime_initialize_global_shm(
				shm_open_type::SHM_OPEN_ONLY);
			auto *readback = static_cast<const uint32_t *>(
				bpftime_map_lookup_elem(7, &key));
			if (!readback || *readback != value ||
			    bpftime_state_mapping(&bytes) == base)
				_exit(2);
			++value;
			_exit(bpftime_map_update_elem(7, &key, &value, 0) == 0 ?
				      0 :
				      3);
		}
		int status;
		REQUIRE(waitpid(pid, &status, 0) == pid);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
		REQUIRE(*v == value + 1);
		REQUIRE(bpftime_maps_dup(7, 8) == 8);
		REQUIRE(bpftime_map_storage(8) == bpftime_map_storage(7));
		bpftime_close(7);
		REQUIRE(bpftime_map_lookup_elem(8, &key) == v);
		bpftime_close(8);
		REQUIRE(bpftime_map_storage(7) == nullptr);
		REQUIRE(objects() == baseline);
	}
	bpftime_destroy_global_shm();
	bpftime_rs_shm_remove(name.c_str());
	REQUIRE(objects() == 0);
	unsetenv("BPFTIME_GLOBAL_SHM_NAME");
}

namespace bpftime
{
void nv_create_map_basic_info(int, std::vector<attach::MapBasicInfo> *);
}

TEST_CASE("GPU duplicate keeps an imported view until final close")
{
	const bool importer = getenv("BPFTIME_TEST_IMPORT") != nullptr;
	const std::string name =
		"bpftime_cuda_dup_" + std::to_string(getpid());
	if (!importer)
		REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", name.c_str(), 1) == 0);
	bpftime_initialize_global_shm(importer ? shm_open_type::SHM_OPEN_ONLY :
					       shm_open_type::SHM_REMOVE_AND_CREATE);
	REQUIRE(cuInit(0) == CUDA_SUCCESS);
	CUcontext primary = nullptr;
	if (importer) {
		REQUIRE(cuDevicePrimaryCtxRetain(&primary, 0) == CUDA_SUCCESS);
		REQUIRE(cuCtxSetCurrent(primary) == CUDA_SUCCESS);
	} else {
		bpf_map_attr attr{};
		attr.type = (int)bpftime::BPF_MAP_TYPE_GPU_ARRAY_MAP;
		attr.key_size = 4;
		attr.value_size = 8;
		attr.max_ents = 16;
		REQUIRE(bpftime_maps_create(7, "gpu_dup", attr) == 7);
	}
	std::vector<bpftime::attach::MapBasicInfo> info;
	bpftime::nv_create_map_basic_info(8, &info);
	const auto ptr = reinterpret_cast<CUdeviceptr>(info.at(7).extra_buffer);
	CUcontext ctx = nullptr;
	auto live = [&] {
		return cuPointerGetAttribute(&ctx, CU_POINTER_ATTRIBUTE_CONTEXT,
					     ptr) == CUDA_SUCCESS;
	};
	REQUIRE(live());
	if (importer) {
		REQUIRE(bpftime_maps_dup(7, 8) == 8);
		bpftime_close(7);
		// Check the original address before any lookup can reopen it.
		REQUIRE(live());
		bpftime_close(8);
		REQUIRE_FALSE(live());
		REQUIRE(cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS);
		return;
	}
	// Start with a fresh driver context in the importing process.
	REQUIRE(setenv("BPFTIME_TEST_IMPORT", "1", 1) == 0);
	auto child = fork();
	if (!child) {
		execl("/proc/self/exe", "gpu-test",
		      "GPU duplicate keeps an imported view until final close",
		      (char *)nullptr);
		_exit(127);
	}
	unsetenv("BPFTIME_TEST_IMPORT");
	REQUIRE(child > 0);
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(status == 0);
	// The importer closed the last descriptor. The creator drops its
	// allocation at session teardown without touching the freed slab.
	REQUIRE(live());
	bpftime_gpu_before_shm_unmap();
	REQUIRE_FALSE(live());
	bpftime_destroy_global_shm();
	bpftime_rs_shm_remove(name.c_str());
	unsetenv("BPFTIME_GLOBAL_SHM_NAME");
}

TEST_CASE("A retired GPU array drops its cached address on next access")
{
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	REQUIRE(cuInit(0) == CUDA_SUCCESS);
	CUcontext ctx = nullptr;
	REQUIRE(cuDevicePrimaryCtxRetain(&ctx, 0) == CUDA_SUCCESS);
	REQUIRE(cuCtxPushCurrent(ctx) == CUDA_SUCCESS);
	{
		bpf_map_attr attr{};
		attr.type = BPF_MAP_TYPE_GPU_ARRAY_MAP;
		attr.key_size = sizeof(uint32_t);
		attr.value_size = 8;
		attr.max_ents = 1;
		REQUIRE(bpftime_maps_create(7, "retire", attr) == 7);
		auto *map = bpftime_map_storage(7);
		REQUIRE(map != nullptr);
		auto ptr = nv_address(map, false);
		REQUIRE(ptr != 0);
		nv_release(map, true);
		REQUIRE(nv_address(map, false) == 0);
		CUcontext owner = nullptr;
		REQUIRE(cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT,
					      ptr) != CUDA_SUCCESS);
		REQUIRE(nv_address(map, false) == 0);
		bpftime_close(7);
	}
	REQUIRE(cuCtxPopCurrent(&ctx) == CUDA_SUCCESS);
	REQUIRE(cuDevicePrimaryCtxRelease(0) == CUDA_SUCCESS);
	bpftime_destroy_global_shm();
}
