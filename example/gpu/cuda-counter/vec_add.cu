#include "../gpu_vec_add_common.cuh"

__device__ int counter;

__global__ void test_kernel_2()
{
	printf("qwq\n");
	counter++;
}

int main()
{
	int i = 233;
	cudaMemcpyToSymbol(counter, &i, sizeof(i));
	return bpftime_vec_add_run_loop(
		1 << 20, false,
		[&i](const float *d_A, const float *d_B, float *d_C) {
			test_kernel_2<<<1, 1>>>();
			i++;
			int h_counter = 0;
			cudaMemcpyFromSymbol(&h_counter, counter,
					     sizeof(h_counter));
			std::cout << "counter = " << h_counter
				  << " (expected " << i << ")\n";
			vectorAdd<<<1, 10>>>(d_A, d_B, d_C);
		},
		bpftime_vec_add_print_01);
}
