#include "../gpu_vec_add_common.cuh"

constexpr int BLOCK_SIZE = 10;

int main()
{
	return bpftime_vec_add_run_loop(
		BLOCK_SIZE, false,
		[](const float *d_A, const float *d_B, float *d_C) {
			vectorAdd<<<BLOCK_SIZE, 1>>>(d_A, d_B, d_C);
		},
		[](const std::vector<float> &h_C) {
			std::cout << "C[1] = " << h_C[1] << " (expected 0)\n";
			std::cout << "C[7] = " << h_C[7] << " (expected 21)\n";
		});
}
