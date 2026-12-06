// T6 victim: mimics QEMU's  void virtio_blk_rw_complete(void *opaque, int ret)
// Calls it periodically with ret = 0 and reports how many calls saw ret != 0.
#include <stdio.h>
#include <unistd.h>

static int calls, errors;

__attribute__((noinline)) void virtio_blk_rw_complete(void *opaque, int ret)
{
	calls++;
	if (ret != 0)
		errors++;
	printf("[victim] call #%d opaque=%p ret=%d  (errors so far: %d)\n",
	       calls, opaque, ret, errors);
	fflush(stdout);
}

int main(void)
{
	int dummy_req = 42;
	for (;;) {
		virtio_blk_rw_complete(&dummy_req, 0);
		usleep(500 * 1000);
	}
	return 0;
}
