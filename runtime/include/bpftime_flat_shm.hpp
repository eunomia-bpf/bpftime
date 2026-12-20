/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_FLAT_SHM_HPP
#define BPFTIME_FLAT_SHM_HPP

// NCCL-style single big flat POSIX shared-memory data segment.
//
// One session owns exactly one data segment ("<shm_name>_data") created with
// shm_open + ftruncate and mapped once per process for the whole session
// lifetime. Ring buffers and software perf event buffers live at plain
// page-aligned byte offsets inside it, so every hot-path access is one
// base-plus-offset addition: no lookup table, no offset pointer, no refcount,
// and no per-object munmap that could fault a concurrent reader. Allocation
// and recycling run only on cold setup/teardown paths.
#include "robust_shm_mutex.hpp"
#include <atomic>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/file.h>
#endif

namespace bpftime
{

constexpr uint32_t BPFTIME_FLAT_SHM_MAGIC = 0x54464c42U; // "BLFT"
constexpr uint32_t BPFTIME_FLAT_SHM_LAYOUT_VERSION = 1U;
constexpr uint64_t BPFTIME_FLAT_SHM_HEADER_SIZE = 4096U;
// Bounded recycle log: a destroyed buffer returns its range here. The cap is
// fixed on purpose: a session that recycles more buffers than this in parallel
// simply keeps the oldest ranges mapped until the whole segment is removed.
constexpr size_t BPFTIME_FLAT_SHM_FREE_CAP = 64U;
// Longest managed-segment name accepted, so "/<name>_data" plus NUL always
// fits the POSIX shm name limit (NAME_MAX on Linux, 31 chars on Darwin).
constexpr size_t BPFTIME_FLAT_SHM_NAME_CAP = 256U;

struct flat_shm_free_block {
	// Offset from the segment base. Zero marks an unused freelist slot,
	// because real allocations always start past the header page.
	uint64_t offset = 0;
	uint64_t size = 0;
};

// Segment header at offset 0, constructed once by the creating process right
// after ftruncate. Every field is POD or a process-shared robust mutex, so the
// layout is trivially shared by every mapper.
struct flat_shm_header {
	uint32_t magic = 0;
	uint32_t layout_version = 0;
	uint64_t total_size = 0;
	// Serializes bump/freelist updates only; reserve/submit/output hot
	// paths never take it. A holder killed while holding it is recovered
	// through EOWNERDEAD without poisoning the segment.
	robust_shm_recovering_mutex alloc_lock;
	std::atomic<uint64_t> bump_offset{ 0 };
	flat_shm_free_block free_blocks[BPFTIME_FLAT_SHM_FREE_CAP];
};

static_assert(sizeof(flat_shm_header) <= BPFTIME_FLAT_SHM_HEADER_SIZE);

// Process-local mapping state. Plain POD with no destructor, so process exit
// releases the mapping without an __cxa_atexit heap destructor on the
// LD_PRELOAD hot path. At most one session segment is mapped per process.
struct flat_shm_process_mapping {
	void *base = nullptr;
	size_t size = 0;
	// Managed-segment name (without the leading '/' and "_data" suffix).
	char name[BPFTIME_FLAT_SHM_NAME_CAP] = {};
};

inline flat_shm_process_mapping g_flat_shm;

// Build the POSIX name of the data segment derived from a managed segment:
// "bpftime_maps_shm" -> "/bpftime_maps_shm_data".
inline int flat_shm_build_name(char *out, size_t cap,
			       const char *base_name) noexcept
{
	if (out == nullptr || base_name == nullptr || cap < 2)
		return -22; // -EINVAL without touching errno
	const int n = snprintf(out, cap, "/%s_data", base_name);
	return (n < 0 || static_cast<size_t>(n) >= cap) ? -36 /*ENAMETOOLONG*/ :
							  0;
}

// Map the session data segment. When allow_missing is false (server/cold
// allocation paths), a missing segment is created with create_size bytes.
// When true (agent attach), a missing segment leaves the process unmapped and
// returns -2 (ENOENT) so a later cold scan can retry. Idempotent: repeat calls
// for the same name return the cached mapping without a syscall.
inline int flat_shm_attach(const char *base_name, size_t create_size,
			   bool allow_missing, void **base_out) noexcept
{
	if (base_name == nullptr || base_name[0] == '\0')
		return -22;
	if (g_flat_shm.base != nullptr &&
	    strncmp(g_flat_shm.name, base_name, BPFTIME_FLAT_SHM_NAME_CAP) ==
		    0) {
		if (base_out)
			*base_out = g_flat_shm.base;
		return 0;
	}

	char posix_name[BPFTIME_FLAT_SHM_NAME_CAP + 8];
	int rc = flat_shm_build_name(posix_name, sizeof(posix_name), base_name);
	if (rc != 0)
		return rc;

	bool initialize = false;
	int fd = -1;
	if (allow_missing) {
		// Agent attach: never create; a missing segment is a cold miss.
		fd = shm_open(posix_name, O_RDWR | O_CLOEXEC, 0666);
		if (fd < 0)
			return -2; // -ENOENT
	} else {
		// Server/cold allocation: try the exclusive create first so the
		// common first-creation path issues no failing syscall and
		// never disturbs the caller's errno. On EEXIST a peer won the
		// creation race, so open the segment it initialized.
		fd = shm_open(posix_name, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC,
			      0666);
		if (fd >= 0) {
			initialize = true;
		} else if (errno == EEXIST) {
			fd = shm_open(posix_name, O_RDWR | O_CLOEXEC, 0666);
		}
		if (fd < 0)
			return -2;
	}

	struct stat st{};
	if (initialize) {
		if (create_size <= BPFTIME_FLAT_SHM_HEADER_SIZE ||
		    ftruncate(fd, static_cast<off_t>(create_size)) != 0) {
			close(fd);
			return -12; // -ENOMEM
		}
		st.st_size = static_cast<off_t>(create_size);
	} else if (fstat(fd, &st) != 0 || st.st_size <= 0) {
		close(fd);
		return -22;
	}

	void *mapped = mmap(nullptr, static_cast<size_t>(st.st_size),
			    PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd); // the mapping survives; no descriptor is held for the
		   // session
	if (mapped == MAP_FAILED)
		return -12;

	if (initialize) {
		// Zero-filled by ftruncate; construct the header in place.
		auto *hdr = new (mapped) flat_shm_header();
		hdr->magic = BPFTIME_FLAT_SHM_MAGIC;
		hdr->layout_version = BPFTIME_FLAT_SHM_LAYOUT_VERSION;
		hdr->total_size = static_cast<uint64_t>(st.st_size);
		hdr->bump_offset.store(BPFTIME_FLAT_SHM_HEADER_SIZE,
				       std::memory_order_release);
	} else {
		const auto *hdr = static_cast<const flat_shm_header *>(mapped);
		if (hdr->magic != BPFTIME_FLAT_SHM_MAGIC ||
		    hdr->layout_version != BPFTIME_FLAT_SHM_LAYOUT_VERSION) {
			munmap(mapped, static_cast<size_t>(st.st_size));
			return -22;
		}
	}

	if (g_flat_shm.base != nullptr)
		munmap(g_flat_shm.base, g_flat_shm.size);
	g_flat_shm.base = mapped;
	g_flat_shm.size = static_cast<size_t>(st.st_size);
	strncpy(g_flat_shm.name, base_name, BPFTIME_FLAT_SHM_NAME_CAP - 1);
	g_flat_shm.name[BPFTIME_FLAT_SHM_NAME_CAP - 1] = '\0';
	if (base_out)
		*base_out = mapped;
	return 0;
}

// Process-local base of the currently mapped data segment, or nullptr when
// this process has not attached yet. Hot-path callers use it for one
// base-plus-offset addition; a null means cold attach has not run.
inline void *flat_shm_base() noexcept
{
	return g_flat_shm.base;
}

inline bool flat_shm_contains(const void *addr) noexcept
{
	if (addr == nullptr || g_flat_shm.base == nullptr)
		return false;
	const auto a = reinterpret_cast<uintptr_t>(addr);
	const auto base = reinterpret_cast<uintptr_t>(g_flat_shm.base);
	return a >= base && a < base + g_flat_shm.size;
}

// Allocate a page-aligned range from the session data segment. Runs on cold
// map/perf setup paths, never on event callbacks. Returns nullptr and a
// negative code in err_out on failure.
inline void *flat_shm_alloc(const char *base_name, size_t create_size,
			    size_t bytes, int *err_out) noexcept
{
	void *base = nullptr;
	int rc = flat_shm_attach(base_name, create_size, false, &base);
	if (rc != 0) {
		if (err_out)
			*err_out = rc;
		return nullptr;
	}
	const size_t page = static_cast<size_t>(getpagesize());
	const size_t want = (bytes + page - 1) & ~(page - 1);
	auto *hdr = static_cast<flat_shm_header *>(base);

	robust_shm_lock_guard guard(hdr->alloc_lock, "flat shm alloc");
	if (!guard.owns_lock()) {
		if (err_out)
			*err_out = -16; // -EBUSY
		return nullptr;
	}

	// Best-fit reuse keeps small freed ranges available for small buffers.
	size_t chosen = BPFTIME_FLAT_SHM_FREE_CAP;
	for (size_t i = 0; i < BPFTIME_FLAT_SHM_FREE_CAP; ++i) {
		const auto &block = hdr->free_blocks[i];
		if (block.offset != 0 && block.size >= want &&
		    (chosen == BPFTIME_FLAT_SHM_FREE_CAP ||
		     block.size < hdr->free_blocks[chosen].size))
			chosen = i;
	}
	if (chosen != BPFTIME_FLAT_SHM_FREE_CAP) {
		const auto block = hdr->free_blocks[chosen];
		hdr->free_blocks[chosen] = {};
		// Split the tail into another freelist slot when worth keeping.
		if (block.size - want >= page) {
			for (auto &slot : hdr->free_blocks) {
				if (slot.offset == 0) {
					slot.offset = block.offset + want;
					slot.size = block.size - want;
					break;
				}
			}
		}
		return static_cast<uint8_t *>(base) + block.offset;
	}

	const uint64_t off = hdr->bump_offset.load(std::memory_order_acquire);
	if (off + want > hdr->total_size) {
		if (err_out)
			*err_out = -12; // -ENOSPC
		return nullptr;
	}
	hdr->bump_offset.store(off + want, std::memory_order_release);
	return static_cast<uint8_t *>(base) + off;
}

// Return a range to the fixed freelist of the segment this process has
// mapped. No-op when the process never attached (session teardown removes the
// whole segment anyway) or when the freelist is full. Freed memory is zeroed
// before reuse is possible.
inline void flat_shm_free_attached(uint64_t offset, size_t bytes) noexcept
{
	if (offset == 0 || bytes == 0 || g_flat_shm.base == nullptr)
		return;
	auto *hdr = static_cast<flat_shm_header *>(g_flat_shm.base);
	robust_shm_lock_guard guard(hdr->alloc_lock, "flat shm free");
	if (!guard.owns_lock())
		return;
	memset(static_cast<uint8_t *>(g_flat_shm.base) + offset, 0, bytes);
	for (auto &slot : hdr->free_blocks) {
		if (slot.offset == 0) {
			slot.offset = offset;
			slot.size = bytes;
			return;
		}
	}
}

// Remove the data segment derived from a managed segment name. Safe to call
// from session teardown and test cleaners; a missing name is not an error.
inline void flat_shm_unlink_base(const char *base_name) noexcept
{
	if (base_name == nullptr || base_name[0] == '\0')
		return;
	char posix_name[BPFTIME_FLAT_SHM_NAME_CAP + 8];
	if (flat_shm_build_name(posix_name, sizeof(posix_name), base_name) != 0)
		return;
	(void)shm_unlink(posix_name);
}

} // namespace bpftime

#endif
