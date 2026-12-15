// Archived OSDI '25 paper prototype helpers moved out of core runtime/extension/.
// These single-ring liburing helpers back the Redis durability-tuning paper
// experiments in this directory (helper IDs 1006..1010). Reference copy only:
// no build compiles this file and current bpftime does not register these
// helpers. To run the benchmark, build the runtime from commit 9b10f4c with
// -DBPFTIME_ENABLE_IOURING_EXT=1 (see README.md).
#if defined(__linux__)
#include <cstddef>
#include <cstdint>
#include "liburing.h"

#define EXTENDED_UFUNC_IOURING_INIT 1006
#define EXTENDED_UFUNC_IOURING_SUBMIT_WRITE 1007
#define EXTENDED_UFUNC_IOURING_SUBMIT_FSYNC 1008
#define EXTENDED_UFUNC_IOURING_WAIT_AND_SEEN 1009
#define EXTENDED_UFUNC_IOURING_SUBMIT 1010

namespace bpftime
{
static struct io_uring ring;

static int submit_io_uring_write(struct io_uring *r, int fd, char *buf,
				 size_t size)
{
	struct io_uring_sqe *sqe = io_uring_get_sqe(r);
	if (!sqe)
		return 1;
	io_uring_prep_write(sqe, fd, buf, size, -1);
	sqe->user_data = 1;
	return 0;
}

static int submit_io_uring_fsync(struct io_uring *r, int fd)
{
	struct io_uring_sqe *sqe = io_uring_get_sqe(r);
	if (!sqe)
		return 1;
	io_uring_prep_fsync(sqe, fd, IORING_FSYNC_DATASYNC);
	sqe->user_data = 2;
	return 0;
}

static int io_uring_init(struct io_uring *r)
{
	return io_uring_queue_init(1024, r, IORING_SETUP_SINGLE_ISSUER) ? 1 : 0;
}

static int io_uring_wait_and_seen(struct io_uring *r, struct io_uring_cqe *cqe)
{
	int ret = io_uring_wait_cqe(r, &cqe);
	if (ret < 0)
		return ret;
	io_uring_cqe_seen(r, cqe);
	return 0;
}

uint64_t io_uring_init_global(void) noexcept { return io_uring_init(&ring); }
uint64_t bpftime_io_uring_submit_write(int fd, char *buf, size_t size) noexcept
{
	return submit_io_uring_write(&ring, fd, buf, size);
}
uint64_t bpftime_io_uring_submit_fsync(int fd) noexcept
{
	return submit_io_uring_fsync(&ring, fd);
}
uint64_t bpftime_io_uring_wait_and_seen(void) noexcept
{
	struct io_uring_cqe *cqe = nullptr;
	return io_uring_wait_and_seen(&ring, cqe);
}
uint64_t bpftime_io_uring_submit(void) noexcept { return io_uring_submit(&ring); }
} // namespace bpftime
#endif
