#ifndef BPFTIME_EXAMPLE_GPU_VEC_ADD_COMMON_CUH
#define BPFTIME_EXAMPLE_GPU_VEC_ADD_COMMON_CUH

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <ostream>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <unistd.h>
#include <vector>

/*
nvcc -x cu -cuda vectorAdd.cu -o vectorAdd.cpp
python filter_hashtag.py
g++ vectorAdd-new.cpp -Wall -L /usr/local/cuda-12.6/lib64 -lcudart -o vectorAdd -g
 */

#ifndef BPFTIME_VEC_ADD_EXPLICIT_N
__constant__ int d_N;

// A simple vector addition kernel
// This kernel is instrumented by bpftime in scheduling examples to collect sm/warp/lane mapping
__global__ void vectorAdd(const float *A, const float *B, float *C)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
#ifdef BPFTIME_VEC_ADD_GRID_STRIDE
	// Grid-stride loop to handle cases where total threads < N
	while (idx < d_N) {
		C[idx] = A[idx] + B[idx];
		idx += blockDim.x * gridDim.x; // Grid stride
	}
#else
	if (idx < d_N) {
		C[idx] = A[idx] + B[idx];
	}
#endif
}
#endif

static inline void bpftime_vec_add_init_and_alloc(int h_N, size_t *bytes_out,
						  std::vector<float> *h_A,
						  std::vector<float> *h_B,
						  std::vector<float> *h_C,
						  float **d_A, float **d_B,
						  float **d_C)
{
	size_t bytes = static_cast<size_t>(h_N) * sizeof(float);
	*bytes_out = bytes;
	h_A->resize(h_N);
	h_B->resize(h_N);
	h_C->resize(h_N);
	for (int i = 0; i < h_N; ++i) {
		(*h_A)[i] = float(i);
		(*h_B)[i] = float(2 * i);
	}
	cudaMalloc(d_A, bytes);
	cudaMalloc(d_B, bytes);
	cudaMalloc(d_C, bytes);
	cudaMemcpy(*d_A, h_A->data(), bytes, cudaMemcpyHostToDevice);
	cudaMemcpy(*d_B, h_B->data(), bytes, cudaMemcpyHostToDevice);
}

#ifndef BPFTIME_VEC_ADD_EXPLICIT_N
template <typename LaunchFn, typename PrintFn>
static inline int bpftime_vec_add_run_loop(int h_N, bool print_pid,
					   LaunchFn launch, PrintFn print_check)
{
	if (print_pid)
		printf("Launch Vector Addition with Pid %d\n", getpid());

	cudaMemcpyToSymbol(d_N, &h_N, sizeof(h_N));

	size_t bytes = 0;
	std::vector<float> h_A, h_B, h_C;
	float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
	bpftime_vec_add_init_and_alloc(h_N, &bytes, &h_A, &h_B, &h_C,
				       &d_A, &d_B, &d_C);

	// Run the kernel in an infinite loop
	while (true) {
		cudaMemset(d_C, 0, bytes);
		launch(d_A, d_B, d_C);
		cudaDeviceSynchronize();
		cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost);
		print_check(h_C);
		sleep(1);
	}

	// Note: This code will never reach cleanup due to infinite loop
	cudaFree(d_A);
	cudaFree(d_B);
	cudaFree(d_C);
	return 0;
}
#endif

static inline void bpftime_vec_add_print_01(const std::vector<float> &h_C)
{
	std::cout << "C[0] = " << h_C[0] << " (expected 0)\n";
	std::cout << "C[1] = " << h_C[1] << " (expected 3)\n";
}

static inline void bpftime_vec_add_print_012(const std::vector<float> &h_C)
{
	bpftime_vec_add_print_01(h_C);
	std::cout << "C[2] = " << h_C[2] << " (expected 6)\n";
}

template <typename LaunchFn>
static inline int bpftime_vec_add_run_scheduling(int argc, char *argv[],
						 bool copy_d_n,
						 LaunchFn launch)
{
	int num_blocks = 4;
	int threads_per_block = 64;
	if (argc >= 2)
		num_blocks = atoi(argv[1]);
	if (argc >= 3)
		threads_per_block = atoi(argv[2]);

	printf("SM/Warp/Lane Mapping Test\n");
	printf("=========================\n");
	printf("Blocks: %d, Threads per block: %d\n", num_blocks, threads_per_block);
	printf("Total threads: %d\n", num_blocks * threads_per_block);
	printf("Warps per block: %d\n", (threads_per_block + 31) / 32);
	printf("\n");

	cudaDeviceProp prop;
	cudaGetDeviceProperties(&prop, 0);
	printf("GPU: %s\n", prop.name);
	printf("SMs: %d\n", prop.multiProcessorCount);
	printf("Max threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
	printf("Warp size: %d\n", prop.warpSize);
	printf("\n");

	const int h_N = num_blocks * threads_per_block;
	(void)copy_d_n;
#ifndef BPFTIME_VEC_ADD_EXPLICIT_N
	if (copy_d_n)
		cudaMemcpyToSymbol(d_N, &h_N, sizeof(h_N));
#endif

	size_t bytes = 0;
	std::vector<float> h_A, h_B, h_C;
	float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
	bpftime_vec_add_init_and_alloc(h_N, &bytes, &h_A, &h_B, &h_C,
				       &d_A, &d_B, &d_C);

	printf("Starting kernel loop (Ctrl+C to stop)...\n\n");

	int iteration = 0;
	while (true) {
		cudaMemset(d_C, 0, bytes);
		launch(num_blocks, threads_per_block, d_A, d_B, d_C, h_N);
		cudaDeviceSynchronize();

		cudaError_t err = cudaGetLastError();
		if (err != cudaSuccess) {
			fprintf(stderr, "CUDA error: %s\n",
				cudaGetErrorString(err));
			break;
		}

		cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost);

		iteration++;
		printf("\rIteration %d: C[0]=%.0f, C[1]=%.0f (expected 0, 3)",
		       iteration, h_C[0], h_C[1]);
		fflush(stdout);
		sleep(2);
	}

	cudaFree(d_A);
	cudaFree(d_B);
	cudaFree(d_C);
	return 0;
}

#endif /* BPFTIME_EXAMPLE_GPU_VEC_ADD_COMMON_CUH */
