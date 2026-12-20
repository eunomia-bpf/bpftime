// SPDX-License-Identifier: MIT
#include "shm_segment.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <system_error>
#include <unistd.h>

namespace bpftime
{
void segment_header::fail(const char *msg)
{
	if (msg)
		throw std::runtime_error(msg);
	throw std::bad_alloc();
}
managed_shared_memory::managed_shared_memory(segment_mode mode, const char *name,
					     size_t bytes)
{
	constexpr uint64_t magic = 0x42504654494d4501; // BPFTIME, layout 1
	auto &[h, len, ro, owner] = m;
	ro = mode == open_read_only;
	owner = mode == create_only || mode == open_or_create;
	int flags = O_CLOEXEC | (ro ? O_RDONLY : O_RDWR);
	int fd = bpftime_rs_shm_file(name,
				     flags | (owner ? O_CREAT | O_EXCL : 0));
	if (fd == -1 && mode == open_or_create && errno == EEXIST) {
		owner = false;
		fd = bpftime_rs_shm_file(name, flags);
	}
	if (fd < 0)
		throw std::system_error(fd == -1 ? errno : -fd,
					std::generic_category(), "shm_open");
	h = static_cast<H *>(bpftime_rs_shm_map(
		fd, owner ? bytes : 0, sizeof(H) + 8,
		ro ? PROT_READ : PROT_READ | PROT_WRITE, &len));
	if (!h) {
		if (owner)
			remove(name);
		H::fail("unavailable shared memory");
	}
	if (owner) {
		new (h) H{};
		h->size = len;
		h->available = (len - sizeof(H)) & ~size_t(7);
		new (h + 1) std::atomic<size_t>(h->available.load());
		h->magic = magic;
	} else if (h->magic != magic || h->size != len) {
		munmap(h, len);
		H::fail("incompatible shared memory");
	}
}
managed_shared_memory::~managed_shared_memory()
{
	if (m.ptr)
		munmap(m.ptr, m.len);
}
bool managed_shared_memory::remove(const char *s)
{
	return !bpftime_rs_shm_file(s, -1);
}
bool managed_shared_memory::exists(const char *s) noexcept
{
	int fd = bpftime_rs_shm_file(s, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return false;
	close(fd);
	return true;
}
} // namespace bpftime
