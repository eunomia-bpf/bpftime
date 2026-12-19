/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#ifndef BPFTIME_SHM_REGION_HPP
#define BPFTIME_SHM_REGION_HPP

// NCCL-style per-object flat POSIX shared memory: one named region per
// ring/perf object (shm_open + ftruncate + mmap at offset 0), with no
// allocator, offset pointer or third-party dependency. Open/map run only on
// cold setup paths; shm_region_lookup() is the sole hot-path entry and is a
// pure process-local table read with no syscall.
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <dirent.h>
#endif

namespace bpftime
{

// Longest region name including NUL; "/bpft_<8 hex>_<kind>_<id>" also fits
// Darwin's 31-byte PSHMNAMLEN.
constexpr size_t SHM_REGION_NAME_CAP = 32;
constexpr size_t SHM_REGION_TABLE_SLOTS = 1024;

// Open-addressing tombstone: address 1 is never a real mapping owner, so a
// deleted slot carries this value and lookups probe past it.
inline constexpr uintptr_t kTombstoneOwner = 1;

inline size_t shm_region_home_index(const void *owner) noexcept
{
	return (reinterpret_cast<uintptr_t>(owner) >> 4) &
	       (SHM_REGION_TABLE_SLOTS - 1);
}

inline uint32_t shm_region_fnv1a(const char *s) noexcept
{
	uint32_t h = 2166136261u;
	for (const char *p = s ? s : ""; *p; ++p)
		h = (h ^ static_cast<uint8_t>(*p)) * 16777619u;
	return h;
}

// Deterministic per-object name, so every process maps the same segment
// without any handshake.
inline int shm_region_build_name(char *out, size_t cap, const char *base,
				 const char *kind, uint32_t id) noexcept
{
	const int n = snprintf(out, cap, "/bpft_%08x_%s_%u",
			       shm_region_fnv1a(base), kind,
			       static_cast<unsigned>(id));
	return (n < 0 || static_cast<size_t>(n) >= cap) ? -ENAMETOOLONG : 0;
}

// Process-local fixed zero-heap mapping table. Writes occur only on cold
// setup/teardown paths serialized by the caller. A slot is empty,
// tombstoned on close (lookups probe past it and stop only at an empty
// slot), or filled; owner is stored last with release, so an acquire reader
// that sees owner also sees stamp/base/size. No lock, seqlock or CAS.
struct shm_region_entry {
	std::atomic<const void *> owner{ nullptr };
	uint64_t stamp = 0;
	void *base = nullptr;
	size_t size = 0;
};

inline shm_region_entry g_shm_region_table[SHM_REGION_TABLE_SLOTS];

// Hot path: pure table read, never a syscall. nullptr means this process has
// no mapping for the creation; the caller drops the event.
inline void *shm_region_lookup(const void *owner, uint64_t stamp) noexcept
{
	if (stamp == 0)
		return nullptr;
	size_t idx = shm_region_home_index(owner);
	for (size_t probe = 0; probe < SHM_REGION_TABLE_SLOTS; ++probe) {
		const auto &e = g_shm_region_table[idx];
		const void *o = e.owner.load(std::memory_order_acquire);
		if (o == nullptr)
			return nullptr;
		if (o == owner && e.stamp == stamp)
			return e.base;
		idx = (idx + 1) & (SHM_REGION_TABLE_SLOTS - 1);
	}
	return nullptr;
}

// Cold path: publish an already-mapped segment for owner. A duplicate for
// the same creation is unmapped and the existing mapping returned; a
// recreated object at the same address replaces its stale entry in place.
// The first empty or tombstoned slot on the chain is reused, so a deleted
// slot is recycled without duplicating the owner key.
inline void *shm_region_publish(const void *owner, uint64_t stamp, void *base,
				size_t size) noexcept
{
	size_t idx = shm_region_home_index(owner);
	size_t slot = SHM_REGION_TABLE_SLOTS;
	for (size_t probe = 0; probe < SHM_REGION_TABLE_SLOTS; ++probe) {
		auto &e = g_shm_region_table[idx];
		const void *o = e.owner.load(std::memory_order_acquire);
		if (o == owner) {
			if (e.stamp == stamp) {
				(void)munmap(base, size);
				return e.base;
			}
			(void)munmap(e.base, e.size);
			e.stamp = stamp;
			e.base = base;
			e.size = size;
			e.owner.store(owner, std::memory_order_release);
			return base;
		}
		if (slot == SHM_REGION_TABLE_SLOTS &&
		    (o == nullptr ||
		     reinterpret_cast<uintptr_t>(o) == kTombstoneOwner))
			slot = idx;
		if (o == nullptr)
			break;
		idx = (idx + 1) & (SHM_REGION_TABLE_SLOTS - 1);
	}
	if (slot == SHM_REGION_TABLE_SLOTS) {
		(void)munmap(base, size);
		return nullptr;
	}
	auto &e = g_shm_region_table[slot];
	e.stamp = stamp;
	e.base = base;
	e.size = size;
	e.owner.store(owner, std::memory_order_release);
	return base;
}

// Cold path. create=true: make a zero-filled segment (a stale crashed-holder
// object is unlinked and recreated) and store its inode in *stamp.
// create=false: open the creation named by *stamp, rejecting any recreated or
// shrunk file. The mapping is published for owner. errno is read only.
inline void *shm_region_attach(const void *owner, const char *name,
			       size_t size, bool create, uint64_t *stamp,
			       int *err) noexcept
{
	int fd = shm_open(name, create ? (O_RDWR | O_CREAT | O_EXCL |
					  O_CLOEXEC) :
					 (O_RDWR | O_CLOEXEC),
			  0600);
	if (fd < 0 && create && errno == EEXIST &&
	    (shm_unlink(name) == 0 || errno == ENOENT))
		fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC,
			      0600);
	struct stat st;
	bool ok = false;
	if (fd >= 0) {
		ok = create ? (ftruncate(fd, static_cast<off_t>(size)) == 0 &&
			       fstat(fd, &st) == 0) :
			      (fstat(fd, &st) == 0 &&
			       static_cast<uint64_t>(st.st_ino) == *stamp &&
			       st.st_size >= static_cast<off_t>(size));
	}
	void *base = MAP_FAILED;
	if (ok)
		base = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED,
			    fd, 0);
	if (fd >= 0)
		close(fd);
	if (base == MAP_FAILED) {
		*err = -errno;
		if (create)
			(void)shm_unlink(name);
		return nullptr;
	}
	const uint64_t use_stamp = static_cast<uint64_t>(st.st_ino);
	if (shm_region_publish(owner, use_stamp, base, size) == nullptr) {
		*err = -ENOMEM;
		if (create)
			(void)shm_unlink(name);
		return nullptr;
	}
	if (create)
		*stamp = use_stamp;
	*err = 0;
	return base;
}

// Cold teardown: drop the process-local mapping of owner and unlink name.
// The slot is tombstoned rather than cleared to empty, so a colliding live
// entry's probe chain stays intact and its events keep resolving.
inline void shm_region_close(const void *owner, const char *name) noexcept
{
	for (auto &e : g_shm_region_table) {
		if (e.owner.load(std::memory_order_acquire) != owner)
			continue;
		void *base = e.base;
		size_t size = e.size;
		e.stamp = 0;
		e.base = nullptr;
		e.size = 0;
		e.owner.store(reinterpret_cast<const void *>(kTombstoneOwner),
			      std::memory_order_release);
		(void)munmap(base, size);
		break;
	}
	if (name != nullptr && name[0] != '\0')
		(void)shm_unlink(name);
}

// True when [addr, addr + len) lies inside a mapped region, so syscall
// emulation swallows interior munmap calls.
inline bool shm_region_contains(const void *addr, size_t len) noexcept
{
	const auto a = reinterpret_cast<uintptr_t>(addr);
	for (const auto &e : g_shm_region_table) {
		const void *o = e.owner.load(std::memory_order_acquire);
		if (o == nullptr ||
		    reinterpret_cast<uintptr_t>(o) == kTombstoneOwner)
			continue;
		const auto base = reinterpret_cast<uintptr_t>(e.base);
		if (a >= base && a + len <= base + e.size)
			return true;
	}
	return false;
}

#if defined(__linux__)
// Best-effort unlink of every /dev/shm region of one session's base name.
inline void shm_region_sweep_base(const char *base) noexcept
{
	DIR *dir = opendir("/dev/shm");
	if (dir == nullptr)
		return;
	char prefix[SHM_REGION_NAME_CAP];
	if (snprintf(prefix, sizeof(prefix), "bpft_%08x_",
		     shm_region_fnv1a(base)) <= 0) {
		(void)closedir(dir);
		return;
	}
	const size_t prefix_len = strlen(prefix);
	while (dirent *entry = readdir(dir)) {
		if (strncmp(entry->d_name, prefix, prefix_len) != 0)
			continue;
		char named[SHM_REGION_NAME_CAP];
		const int n = snprintf(named, sizeof(named), "/%s",
				       entry->d_name);
		if (n > 0 && static_cast<size_t>(n) < sizeof(named))
			(void)shm_unlink(named);
	}
	(void)closedir(dir);
}
#else
inline void shm_region_sweep_base(const char *) noexcept
{
}
#endif

} // namespace bpftime

#endif // BPFTIME_SHM_REGION_HPP
