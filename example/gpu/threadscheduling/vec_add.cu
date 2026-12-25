// vectorAdd is instrumented by bpftime to collect sm/warp/lane mapping.
#include "../gpu_vec_add_common.cuh"

int main(int argc, char *argv[])
{
	return bpftime_vec_add_run_scheduling(
		argc, argv, true,
		[](int num_blocks, int threads_per_block,
		   const float *d_A, const float *d_B, float *d_C, int) {
			vectorAdd<<<num_blocks, threads_per_block>>>(
				d_A, d_B, d_C);
		});
}
