// SPDX-License-Identifier: MIT
#include "shm_segment.hpp"
#include <bpftime_runtime_rs.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/mman.h>
#include <system_error>
#include <unistd.h>

namespace bpftime
{
using span_word = std::atomic<size_t>;
static constexpr uint64_t magic = 0x42504654494d4501; // BPFTIME, layout 1
static span_word &span_at(segment_header *h, size_t off)
{
	return *reinterpret_cast<span_word *>(uintptr_t(h) + off);
}
// POSIX names include the slash. Leave room for a full NAME_MAX component.
using name_buffer = char[NAME_MAX + 2];
static const char *posix_name(const char *name, name_buffer &buf)
{
	if (!name || !*name)
		return nullptr;
	if (*name == '/')
		return name;
	size_t n = strnlen(name, NAME_MAX + 1);
	if (n > NAME_MAX)
		return nullptr;
	buf[0] = '/';
	memcpy(buf + 1, name, n + 1);
	return buf;
}
managed_shared_memory::managed_shared_memory(segment_mode mode,
					     const char *name, size_t bytes)
	: readonly(mode == open_read_only)
{
	name_buffer buf;
	name = posix_name(name, buf);
	bool create = mode == create_only || mode == open_or_create;
	int fd = -1;
	if (name && create) {
		fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC,
			      0600);
		if (fd < 0 && mode == open_or_create && errno == EEXIST)
			create = false;
	}
	if (name && !create)
		fd = shm_open(name, (readonly ? O_RDONLY : O_RDWR) | O_CLOEXEC,
			      0);
	if (fd < 0)
		throw std::system_error(name ? errno : EINVAL,
					std::generic_category(), "shm_open");
	constexpr size_t min = sizeof(segment_header) + sizeof(span_word);
	header = static_cast<segment_header *>(bpftime_rs_shm_map(
		fd, create ? bytes : 0, min,
		readonly ? PROT_READ : PROT_READ | PROT_WRITE, &length));
	if (!header) {
		if (create)
			remove(name);
		throw std::runtime_error("unavailable shared memory");
	}
	if (create) {
		owner = true;
		new (header) segment_header{};
		header->size = length;
		size_t space = (length - sizeof(*header)) & ~size_t(7);
		header->available.store(space);
		new (header + 1) span_word(space);
		header->magic.store(magic, std::memory_order_release);
	} else if (header->magic.load(std::memory_order_acquire) != magic ||
		   header->size != length) {
		munmap(header, length);
		throw std::runtime_error("incompatible shared memory");
	}
}
managed_shared_memory::~managed_shared_memory()
{
	if (header)
		munmap(header, length);
}
bool managed_shared_memory::remove(const char *name)
{
	name_buffer buf;
	name = posix_name(name, buf);
	return name && shm_unlink(name) == 0;
}
bool managed_shared_memory::exists(const char *name) noexcept
{
	name_buffer buf;
	name = posix_name(name, buf);
	int fd = name ? shm_open(name, O_RDONLY | O_CLOEXEC, 0) : -1;
	if (fd < 0)
		return false;
	close(fd);
	return true;
}
segment_header *managed_shared_memory::get_segment_manager() const
{
	if (!header || readonly)
		throw std::runtime_error("no writable segment");
	return header;
}
void segment_header::duplicate()
{
	throw std::runtime_error("duplicate segment object");
}
void segment_header::exhausted()
{
	throw std::bad_alloc();
}
void *segment_header::allocate(size_t bytes, size_t alignment)
{
	auto p = allocate_aligned(bytes, alignment, std::nothrow);
	if (!p)
		exhausted();
	return p;
}

// Each span includes its own length word. Bit zero marks an allocation.
// Merge free neighbours before splitting, publish the tail first, and
// release with one atomic store so owner death never breaks the chain.
void *segment_header::allocate_aligned(size_t bytes, size_t alignment,
				       const std::nothrow_t &) noexcept
{
	robust_shm_lock_guard guard(lock);
	if (!guard.owns_lock() || !bytes || bytes > size ||
	    !std::has_single_bit(alignment) || alignment > size)
		return nullptr;
	for (size_t i = sizeof(*this); i + 8 <= size;) {
		auto &word = span_at(this, i);
		size_t span = word.load();
		if (span < 8 || (span & 6) || (span & ~size_t(1)) > size - i)
			return nullptr;
		if (span & 1) {
			i += span - 1;
			continue;
		}
		while (i + span + 8 <= size) {
			size_t next = span_at(this, i + span).load();
			if ((next & 7) || next < 8 || next > size - i - span)
				break;
			span += next;
		}
		word.store(span);
		size_t start = i + 8 + sizeof(allocation);
		size_t offset =
			start + ((-uintptr_t(this) - start) & (alignment - 1));
		if (offset <= i + span && bytes <= i + span - offset) {
			size_t used = (offset + bytes + 7 - i) & ~size_t(7);
			if (used > available.load())
				return nullptr;
			if (used < span)
				new (reinterpret_cast<void *>(uintptr_t(this) +
							      i + used))
					span_word(span - used);
			word.store(used | 1);
			available.fetch_sub(used);
			void *p = reinterpret_cast<void *>(uintptr_t(this) +
							   offset);
			new (static_cast<allocation *>(p) - 1)
				allocation{ i, 0, 0 };
			return p;
		}
		i += span;
	}
	return nullptr;
}
void segment_header::deallocate(void *p) noexcept
{
	if (!p)
		return;
	robust_shm_lock_guard guard(lock);
	if (!guard.owns_lock())
		return;
	auto [start, count, slot] = prefix(p);
	if (slot > std::size(roots) || start < sizeof(*this) ||
	    start > size - 8 || (start & 7))
		return;
	auto &word = span_at(this, start);
	size_t span = word.load();
	if (!(span & 1) || span < 9 || (span & 6) || span - 1 > size - start ||
	    available.load() > size - (span - 1))
		return;
	if (slot)
		roots[slot - 1].offset.store(0);
	word.store(span - 1);
	available.fetch_add(span - 1);
}
bool segment_header::publish(const char *name, void *p)
{
	robust_shm_lock_guard guard(lock);
	if (!guard.owns_lock() || strlen(name) >= sizeof(roots[0].name))
		exhausted();
	root *free = nullptr;
	for (auto &r : roots) {
		if (!r.offset.load())
			free = &r;
		else if (!strncmp(r.name, name, sizeof(r.name)))
			return false;
	}
	if (!free)
		exhausted();
	strcpy(free->name, name);
	prefix(p).slot = free - roots + 1;
	free->offset.store(uintptr_t(p) - uintptr_t(this),
			   std::memory_order_release);
	return true;
}
size_t managed_shared_memory::get_num_named_objects() const
{
	if (!header)
		return 0;
	size_t count = 0;
	for (auto &r : header->roots)
		count += r.offset.load() != 0;
	return count;
}
} // namespace bpftime
