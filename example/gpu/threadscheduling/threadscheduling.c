// SM/Warp/Lane Mapping - Userspace Loader
// Displays GPU thread-to-hardware mapping information
#include <dlfcn.h>
#include "./.output/threadscheduling.skel.h"
#include "../gpu_threadscheduling_common.h"

/* Number of SMs the device physically has, or a negative value when the CUDA
 * driver cannot be reached. The kernel-side histogram only ever records SMs
 * that ran at least one sampled thread, so the observed id range cannot stand
 * in for the device width: a single-SM run would otherwise look perfect.
 * Resolved through dlopen so this loader keeps working without CUDA. */
static int query_physical_sm_count(void)
{
	static int cached = -2;
	if (cached != -2)
		return cached;
	cached = -1;

	void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
	if (!lib)
		lib = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
	if (!lib)
		return cached;

	typedef int (*cu_init_fn)(unsigned int);
	typedef int (*cu_device_get_fn)(int *, int);
	typedef int (*cu_device_get_attr_fn)(int *, int, int);
	cu_init_fn cu_init = (cu_init_fn)dlsym(lib, "cuInit");
	cu_device_get_fn cu_device_get =
		(cu_device_get_fn)dlsym(lib, "cuDeviceGet");
	cu_device_get_attr_fn cu_device_get_attr =
		(cu_device_get_attr_fn)dlsym(lib, "cuDeviceGetAttribute");

	/* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CUDA_SUCCESS == 0. */
	const int cuda_success = 0;
	const int attr_sm_count = 16;
	int device = 0;
	int count = 0;

	if (cu_init && cu_device_get && cu_device_get_attr &&
	    cu_init(0) == cuda_success && cu_device_get(&device, 0) == cuda_success &&
	    cu_device_get_attr(&count, attr_sm_count, device) == cuda_success &&
	    count > 0)
		cached = count;

	dlclose(lib);
	return cached;
}

BPFTIME_THREADSCHEDULING_MAIN(query_physical_sm_count(), 0)
