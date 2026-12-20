/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _PERF_EVENT_HANDLER
#define _PERF_EVENT_HANDLER
#include "spdlog/spdlog.h"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <boost/interprocess/smart_ptr/unique_ptr.hpp>
#if __linux__
#include "linux/perf_event.h"
#endif
#include "bpftime_flat_shm.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include <variant>

namespace bpftime
{


struct perf_sample_raw {
	struct perf_event_header header;
	uint32_t size;
	char data[];
};

struct perf_sample_lost {
	struct perf_event_header header;
	uint64_t id;
	uint64_t lost;
	uint64_t sample_id;
};

/*
Implementation on the perf event ring buffer

There are two pointers, data_head and data_tail. Where data_head indicates the
position the next output should be laid at, and data_tail points to the position
the next input should read

	    data_tail               data_head
	    ^                       ^
	    |                       |
+-------+-------+-------+-------+--------+
| empty | data1 | data2 | data3 | unused |
+-------+-------+-------+-------+--------+
0                                        buf_len
When the emitter (the side that produce data) wants to output something:
- check if data_head meets data_tail under the modular of buffer length
- If not reached, put an instance of perf_sample_raw at data_head, fill it with
corresponding data, then fill the data to output. Note that the data may be cut
into two pieces, one of which will be laid at the tail, and another will be laid
at the head, if the remaining buffer space at the tail is not enough
- Add data_head with the corresponding size. modular with buf_len
*/

struct software_perf_event_buffer {
	int pagesize;
	// Managed-segment name the single flat data segment is derived from,
	// and that segment's creation size. Both are POD so the buffer object
	// can itself live inside the managed segment without a host pointer.
	char data_shm_name[BPFTIME_FLAT_SHM_NAME_CAP] = {};
	size_t data_shm_size = 0;
	// Page-aligned offset of [perf_event_mmap_page][power-of-two data ring]
	// inside the flat data segment. Zero means no ring is allocated yet.
	uint64_t buf_offset = 0;
	size_t buf_size = 0;

	software_perf_event_buffer(int pagesize, const char *shm_name,
				   size_t shm_size);
	~software_perf_event_buffer();
	software_perf_event_buffer(const software_perf_event_buffer &) = delete;
	software_perf_event_buffer &
	operator=(const software_perf_event_buffer &) = delete;
	// Cold path: map the flat data segment in a process that only opened
	// the managed segment. Missing segment is reported, not created.
	int attach_flat() noexcept;
	void *ensure_mmap_buffer(size_t buffer_size, int *err_out = nullptr);
	perf_event_mmap_page &get_header_ref()
	{
		return *reinterpret_cast<perf_event_mmap_page *>(buf_ptr());
	}
	const perf_event_mmap_page &get_header_ref_const() const
	{
		return *reinterpret_cast<const perf_event_mmap_page *>(
			buf_ptr());
	}
	int output_data(const void *buf, size_t size, bool *dropped = nullptr);
	bool append_lost_record(uint64_t lost);
	size_t mmap_size() const
	{
		const size_t page_size = static_cast<size_t>(pagesize);
		return buf_size > page_size ? buf_size - page_size : 0;
	}
	bool has_data() const;

	// Process-local address of the ring, or nullptr when this process has
	// not attached the flat data segment yet. One base-plus-offset add.
	uint8_t *buf_ptr() const noexcept
	{
		if (buf_offset == 0)
			return nullptr;
		auto *base = static_cast<uint8_t *>(flat_shm_base());
		return base != nullptr ? base + buf_offset : nullptr;
	}

    private:
	bool append_record_parts(const void *first, size_t first_size,
				 const void *second, size_t second_size,
				 size_t padding_size = 0);
	void write_wrapped(uint8_t *base, uint64_t offset, const void *src,
			   size_t size);
};

struct software_perf_event_data {
	int cpu;
	// Field `config` of perf_event_attr
	int64_t config;
	// Field `sample_type` of perf_event_attr
	int32_t sample_type;
	// Sampling configuration from perf_event_attr (period in ns or frequency in Hz)
	uint64_t sample_period_or_freq = 0;
	bool is_freq = false;
	int target_pid = -1;
	int pagesize;
	software_perf_event_buffer consumer_buffer;
	// Published once with release semantics after the flat segment ring is
	// allocated; once true, the ring never relocates, so has_data()/
	// mmap_size() and post-init ensure_mmap_buffer() stay lock-free.
	std::atomic<bool> buffer_ready{ false };
	std::atomic<uint64_t> lost_records{ 0 };
	// Self-healing lock serializing first-time ring allocation and
	// concurrent producer appends.
	mutable robust_shm_recovering_mutex write_lock;
	software_perf_event_data(
		int cpu, int64_t config, int32_t sample_type,
		boost::interprocess::managed_shared_memory &memory,
		const char *shm_name);
	~software_perf_event_data();
	int attach_flat() noexcept { return consumer_buffer.attach_flat(); }
	void *ensure_mmap_buffer(size_t buffer_size, int *err_out = nullptr);
	perf_event_mmap_page &get_header_ref();
	const perf_event_mmap_page &get_header_ref_const() const;
	int output_data(const void *buf, size_t size);
	size_t mmap_size() const;
	bool has_data() const;
	uint64_t pending_lost_records() const noexcept
	{
		return lost_records.load(std::memory_order_relaxed);
	}
};

using software_perf_event_unique_ptr = boost::interprocess::managed_unique_ptr<
	software_perf_event_data,
	boost::interprocess::managed_shared_memory>::type;

struct uprobe_perf_event_data {
	uint64_t offset;
	int pid;
	size_t ref_ctr_off;
	char _module_name[BPFTIME_MODULE_NAME_LEN];
};

struct kprobe_perf_event_data {
	// -1: inline func_name; otherwise a long-name pool slot.
	char func_name[BPFTIME_FUNC_NAME_LEN] = {};
	uint64_t addr;
	size_t ref_ctr_off;
	int32_t long_name_idx = -1;
};
struct tracepoint_perf_event_data {
	int pid;
	// Tracepoint id at /sys/kernel/tracing/events/syscalls/*/id, used to
	// indicate which syscall to trace
	int32_t tracepoint_id = -1;
};

struct custom_perf_event_data {
	// Same inline/pool split as kprobe_perf_event_data.
	char attach_argument[BPFTIME_ATTACH_ARG_LEN] = {};
	int32_t long_name_idx = -1;
};

using perf_event_data_variant =
	std::variant<uprobe_perf_event_data, tracepoint_perf_event_data,
		     software_perf_event_unique_ptr, custom_perf_event_data,
		     kprobe_perf_event_data>;

// perf event handler
struct bpf_perf_event_handler {
	// It's an integer, since we can have custom perf event types
	int type;
	mutable bool enabled = false;
	bool is_enabled() const noexcept
	{
		return std::atomic_ref<bool>(enabled).load(
			std::memory_order_acquire);
	}
	int enable() const
	{
		std::atomic_ref<bool>(enabled).store(true,
						     std::memory_order_release);
		return 0;
	}
	int disable() const
	{
		std::atomic_ref<bool>(enabled).store(false,
						     std::memory_order_release);
		return 0;
	}

	perf_event_data_variant data;
	software_perf_event_data *try_get_software_perf_data() const;

	std::optional<void *>
	try_get_software_perf_data_raw_buffer(size_t buffer_size,
					      int *err_out = nullptr) const;

	// attach to replace or filter self define types
	bpf_perf_event_handler(bpf_event_type type, uint64_t offset, int pid,
			       const char *module_name,
			       boost::interprocess::managed_shared_memory &mem,
			       bool default_enabled = false);

	// create uprobe/uretprobe  with new perf event attr
	bpf_perf_event_handler(bool is_retprobe, uint64_t offset, int pid,
			       const char *module_name, size_t ref_ctr_off,
			       boost::interprocess::managed_shared_memory &mem);

	// create kprobe/kretprobe
	bpf_perf_event_handler(bool is_retprobe, uint64_t addr,
			       const char *func_name, size_t ref_ctr_off,
			       boost::interprocess::managed_shared_memory &mem,
			       int long_name_idx = -1);
	// create tracepoint
	bpf_perf_event_handler(int pid, int32_t tracepoint_id,
			       boost::interprocess::managed_shared_memory &mem);
	// create software perf event
	bpf_perf_event_handler(int cpu, int32_t sample_type, int64_t config,
			       boost::interprocess::managed_shared_memory &mem);
	// Create custom type perf event
	bpf_perf_event_handler(int type, const char *attach_arg,
			       boost::interprocess::managed_shared_memory &mem,
			       int long_name_idx = -1);
};

} // namespace bpftime

#endif
