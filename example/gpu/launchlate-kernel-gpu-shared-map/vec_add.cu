#include "../gpu_vec_add_common.cuh"

int main()
{
	return bpftime_vec_add_run_loop(
		1 << 20, false,
		[](const float *d_A, const float *d_B, float *d_C) {
			vectorAdd<<<1, 10>>>(d_A, d_B, d_C);
		},
		bpftime_vec_add_print_01);
}
