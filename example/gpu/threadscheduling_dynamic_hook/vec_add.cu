#define BPFTIME_VEC_ADD_EXPLICIT_N
#ifdef __linux__
#include <sys/prctl.h>
#include <linux/prctl.h>
#endif
#include "../gpu_vec_add_common.cuh"

// A simple vector addition kernel
// This kernel is instrumented by bpftime to collect sm/warp/lane mapping
__global__
void vectorAdd(const float *A, const float *B, float *C, int N)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < N) {
		C[idx] = A[idx] + B[idx];
	}
}

static void maybe_allow_ptrace_for_dynamic_attach()
{
#ifdef __linux__
	const char *env = getenv("BPFTIME_ALLOW_PTRACE");
	if (env == nullptr || env[0] == '\0')
		return;
	if (prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY) != 0) {
		perror("prctl(PR_SET_PTRACER)");
	}
#endif
}

int main(int argc, char *argv[])
{
	maybe_allow_ptrace_for_dynamic_attach();
	return bpftime_vec_add_run_scheduling(
		argc, argv, false,
		[](int num_blocks, int threads_per_block,
		   const float *d_A, const float *d_B, float *d_C, int h_N) {
			vectorAdd<<<num_blocks, threads_per_block>>>(
				d_A, d_B, d_C, h_N);
		});
}
