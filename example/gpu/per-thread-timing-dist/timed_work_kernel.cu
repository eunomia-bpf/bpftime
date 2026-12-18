#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <unistd.h>

extern "C" __global__ void timed_work_kernel(int base_iters)
{
	unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
	int iters = base_iters * ((tid % 5) + 1);
	volatile float acc = 0.0f;
	for (int i = 0; i < iters; ++i)
		acc += 1.0f;
	if (acc == -1.0f)
		printf("%f\n", acc);
}

int main()
{
	const int blocks = 4, threads = 64, base_iters = 100000;
	printf("Launching timed_work_kernel (%dx%d threads, Ctrl+C to stop)\n",
	       blocks, threads);
	while (true) {
		timed_work_kernel<<<blocks, threads>>>(base_iters);
		cudaError_t err = cudaGetLastError();
		if (err == cudaSuccess)
			err = cudaDeviceSynchronize();
		if (err != cudaSuccess) {
			fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
			return EXIT_FAILURE;
		}
		sleep(1);
	}
}
