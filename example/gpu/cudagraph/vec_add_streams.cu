// Launches vectorAdd from several CUDA streams of one process at once, so
// the probe's helper calls from concurrent launches overlap (#1120).
// Usage: vec_add_streams [streams] [launches_per_stream]
#include <cuda_runtime.h>
#include <time.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                     \
	do {                                                                 \
		cudaError_t err__ = (call);                                  \
		if (err__ != cudaSuccess) {                                  \
			fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, \
				__LINE__, cudaGetErrorString(err__));        \
			exit(1);                                             \
		}                                                            \
	} while (0)

__global__ void vectorAdd(const float *A, const float *B, float *C)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	C[idx] = A[idx] + B[idx];
}

int main(int argc, char **argv)
{
	const int nstreams = argc > 1 ? atoi(argv[1]) : 4;
	const int per_stream = argc > 2 ? atoi(argv[2]) : 50;
	if (nstreams < 1 || nstreams > 64 || per_stream < 1) {
		fprintf(stderr, "usage: %s [streams 1-64] [launches]\n", argv[0]);
		return 1;
	}
	const int n = 32;
	float *d_A, *d_B, *d_C;
	CUDA_CHECK(cudaMalloc(&d_A, n * sizeof(float)));
	CUDA_CHECK(cudaMalloc(&d_B, n * sizeof(float)));
	CUDA_CHECK(cudaMalloc(&d_C, n * sizeof(float)));
	cudaStream_t streams[64];
	for (int i = 0; i < nstreams; i++)
		CUDA_CHECK(cudaStreamCreate(&streams[i]));
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	for (int j = 0; j < per_stream; j++)
		for (int i = 0; i < nstreams; i++)
			vectorAdd<<<1, n, 0, streams[i]>>>(d_A, d_B, d_C);
	CUDA_CHECK(cudaGetLastError());
	for (int i = 0; i < nstreams; i++)
		CUDA_CHECK(cudaStreamSynchronize(streams[i]));
	clock_gettime(CLOCK_MONOTONIC, &t1);
	printf("streams=%d per_stream=%d total_launched=%d elapsed_us=%ld\n",
	       nstreams, per_stream, nstreams * per_stream,
	       (t1.tv_sec - t0.tv_sec) * 1000000L +
		       (t1.tv_nsec - t0.tv_nsec) / 1000);
	fflush(stdout);
	// Stay alive long enough for cuda_probe's once-a-second print to
	// show the final count.
	sleep(3);
	for (int i = 0; i < nstreams; i++)
		CUDA_CHECK(cudaStreamDestroy(streams[i]));
	CUDA_CHECK(cudaFree(d_A));
	CUDA_CHECK(cudaFree(d_B));
	CUDA_CHECK(cudaFree(d_C));
	return 0;
}
