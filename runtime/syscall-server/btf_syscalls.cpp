/* SPDX-License-Identifier: MIT */
#include "syscall_context.hpp"
#if defined(__linux__)
#include "bpftime_shm_internal.hpp"
#include <linux/bpf.h>
#include <linux/btf.h>
#include <sys/uio.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <algorithm>
#include <cstring>
#include <vector>

using namespace bpftime;

bool syscall_context::copy_btf_memory(void *local, uint64_t remote, size_t size,
				      bool output)
{
	if (!size)
		return true;
	iovec source{ local, size },
		target{ reinterpret_cast<void *>(remote), size };
	long count = orig_syscall_fn(output ? SYS_process_vm_writev :
					      SYS_process_vm_readv,
				     getpid(), &source, 1UL, &target, 1UL, 0UL);
	if (count == static_cast<long>(size))
		return true;
	errno = EFAULT;
	return false;
}

int syscall_context::btf_id_from_fd(int fd)
{
	shm_write_window_guard window(shm_holder.global_shared_memory);
	auto data = shm_holder.global_shared_memory.get_btf(fd);
	if (data)
		return data->id;
	errno = orig_syscall_fn(SYS_fcntl, fd, F_GETFD) < 0 ? EBADF : EINVAL;
	return -1;
}

long syscall_context::handle_btf_load(const union bpf_attr *attr)
{
	if (attr->btf_flags & ~BPF_F_TOKEN_FD) {
		errno = EINVAL;
		return -1;
	}
	if (attr->btf_flags & BPF_F_TOKEN_FD)
		return orig_syscall_fn(SYS_bpf, BPF_BTF_LOAD, attr,
				       sizeof(*attr));
	if (attr->btf_size > 16 * 1024 * 1024) {
		errno = E2BIG;
		return -1;
	}
	std::vector<uint8_t> bytes(attr->btf_size);
	if (!copy_btf_memory(bytes.data(), attr->btf, bytes.size(), false))
		return -1;
	btf_header header{};
	if (bytes.size() < sizeof(header)) {
		errno = EINVAL;
		return -1;
	}
	memcpy(&header, bytes.data(), sizeof(header));
	if (header.magic != BTF_MAGIC || header.hdr_len < sizeof(header) ||
	    header.hdr_len > bytes.size()) {
		errno = EINVAL;
		return -1;
	}
	if (header.version != BTF_VERSION || header.flags) {
		errno = EOPNOTSUPP;
		return -1;
	}
	if (std::any_of(bytes.begin() + sizeof(header),
			bytes.begin() + header.hdr_len,
			[](uint8_t value) { return value != 0; })) {
		errno = E2BIG;
		return -1;
	}
	uint64_t type_end = uint64_t(header.type_off) + header.type_len;
	uint64_t str_end = uint64_t(header.str_off) + header.str_len;
	if (!header.type_len || (header.type_len & 3) ||
	    (header.type_off & 3) || header.type_off != 0 ||
	    type_end != header.str_off ||
	    str_end != bytes.size() - header.hdr_len || !header.str_len ||
	    bytes[header.hdr_len + header.str_off] || bytes.back()) {
		errno = EINVAL;
		return -1;
	}
	int fd = reserve_handle_fd(true);
	if (fd < 0)
		return -1;
	try {
		int result = shm_holder.global_shared_memory.add_btf(
			fd, bytes.data(), bytes.size());
		if (result >= 0)
			return result;
		errno = -result;
	} catch (const std::bad_alloc &) {
		errno = ENOMEM;
	} catch (const boost::interprocess::bad_alloc &) {
		errno = ENOMEM;
	}
	int error = errno;
	orig_close_fn(fd);
	errno = error;
	return -1;
}

int syscall_context::create_btf_alias(uint32_t id, int fd)
{
	shm_write_window_guard window(shm_holder.global_shared_memory);
	auto &shm = shm_holder.global_shared_memory;
	auto data = shm.find_btf(id);
	if (!data) {
		errno = ENOENT;
		return -1;
	}
	bool reserved = fd < 0;
	if (reserved)
		fd = reserve_handle_fd(true);
	if (fd < 0)
		return -1;
	int result = shm.add_btf_alias(fd, std::move(data));
	if (result >= 0)
		return result;
	if (reserved)
		orig_close_fn(fd);
	errno = -result;
	return -1;
}

long syscall_context::handle_btf_info(const union bpf_attr *attr)
{
	shm_write_window_guard window(shm_holder.global_shared_memory);
	auto data = shm_holder.global_shared_memory.get_btf(attr->info.bpf_fd);
	if (!data) {
		errno = EBADF;
		return -1;
	}
	bpf_btf_info info{};
	size_t count = std::min<size_t>(attr->info.info_len, sizeof(info));
	if (!copy_btf_memory(&info, attr->info.info, count, false))
		return -1;
	size_t bytes = std::min<size_t>(info.btf_size, data->bytes.size());
	if (!copy_btf_memory(data->bytes.data(), info.btf, bytes, true))
		return -1;
	if (bool(info.name) != bool(info.name_len)) {
		errno = EINVAL;
		return -1;
	}
	if (info.name) {
		char empty = 0;
		if (!copy_btf_memory(&empty, info.name, 1, true))
			return -1;
	}
	info.btf_size = data->bytes.size();
	info.id = data->id;
	info.name_len = 0;
	info.kernel_btf = 0;
	if (!copy_btf_memory(&info, attr->info.info, count, true))
		return -1;
	uint32_t size = count;
	return copy_btf_memory(&size,
			       reinterpret_cast<uint64_t>(&attr->info.info_len),
			       sizeof(size), true) ?
		       0 :
		       -1;
}
#endif
