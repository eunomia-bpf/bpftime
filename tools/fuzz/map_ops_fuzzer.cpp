/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 *
 * libFuzzer target for the userspace map backends. The input selects a map
 * shape (type, key/value size, capacity, creation flags) and then a sequence
 * of operations that is dispatched through bpf_map_handler, the layer shared
 * by the BPF helpers (from_syscall=false) and the intercepted bpf() syscall
 * (from_syscall=true). Map attributes are kept inside the ranges the kernel
 * accepts at BPF_MAP_CREATE, so a finding is a backend bug rather than a
 * missing create-time check.
 *
 * The same entry point is replayed with fixed inputs by the runtime unit
 * tests, so the harness keeps building and running without a fuzzing
 * toolchain.
 */
#include "bpftime_config.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_shm.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <linux/bpf.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <variant>
#include <vector>

namespace
{

constexpr int map_fd = 1;
constexpr size_t max_ops_per_input = 256;
constexpr size_t fuzz_shm_size = 64 << 20;

// Reads the input front to back; bytes past the end read as zero so every
// input, including the empty one, maps to a well-defined operation list.
class input_reader {
    public:
	input_reader(const uint8_t *data, size_t size) : data(data), size(size)
	{
	}
	bool empty() const
	{
		return pos >= size;
	}
	uint8_t byte()
	{
		return pos < size ? data[pos++] : 0;
	}
	void fill(uint8_t *dst, size_t len)
	{
		size_t avail = std::min(len, size - pos);
		if (avail != 0)
			memcpy(dst, data + pos, avail);
		memset(dst + avail, 0, len - avail);
		pos += avail;
	}

    private:
	const uint8_t *data;
	size_t size;
	size_t pos = 0;
};

// linux/bpf.h declares a global enum bpf_map_type, so the bpftime one is
// always qualified.
using map_type = bpftime::bpf_map_type;

enum class key_kind { var_key, u32_key, no_key };

struct map_shape {
	map_type type;
	// Array-style maps index by a u32 key; queue/stack maps have no key.
	key_kind key;
	bool lookup_and_delete;
};

constexpr map_shape map_shapes[] = {
	{ map_type::BPF_MAP_TYPE_HASH, key_kind::var_key, true },
	{ map_type::BPF_MAP_TYPE_ARRAY, key_kind::u32_key, false },
	{ map_type::BPF_MAP_TYPE_PERCPU_HASH, key_kind::var_key, true },
	{ map_type::BPF_MAP_TYPE_PERCPU_ARRAY, key_kind::u32_key, false },
	{ map_type::BPF_MAP_TYPE_LRU_HASH, key_kind::var_key, true },
	{ map_type::BPF_MAP_TYPE_QUEUE, key_kind::no_key, true },
	{ map_type::BPF_MAP_TYPE_STACK, key_kind::no_key, true },
};

constexpr uint64_t map_create_flags[] = { 0, BPF_F_RDONLY, BPF_F_WRONLY };

// One shared-memory segment per process, removed again at exit so repeated
// runs leave no /dev/shm residue.
struct fuzz_env {
	std::string name;
	fuzz_env()
		: name("bpftime_map_ops_fuzz_" + std::to_string(getpid()))
	{
		bpftime_rs_shm_remove(name.c_str());
		setenv("BPFTIME_GLOBAL_SHM_NAME",name.c_str(),1);
        bpftime_initialize_global_shm(bpftime::shm_open_type::SHM_CREATE_ONLY);
	}
	// Every input releases its map before returning, so only the segment
	// itself is left. Nothing here logs: spdlog may already be torn down
	// when static destructors run.
	~fuzz_env()
	{
		bpftime_destroy_global_shm();
		bpftime_rs_shm_remove(name.c_str());
	}
};

fuzz_env &get_env()
{
	static fuzz_env env;
	return env;
}

void run_keyed_op(int map, const map_shape &shape,
		  uint8_t op, input_reader &in, std::vector<uint8_t> &key,
		  std::vector<uint8_t> &next_key, std::vector<uint8_t> &value,
		  uint32_t value_size)
{
	const bool from_syscall = (op & 0x80) != 0;
	// 0..2 are BPF_ANY/BPF_NOEXIST/BPF_EXIST, 3 must be rejected.
	const uint64_t update_flags = (op >> 4) & 0x3;
	in.fill(key.data(), key.size());
	switch (op & 0x7) {
	case 0:
		in.fill(value.data(), value.size());
		bpftime_map_update_elem_with_origin(map, key.data(), value.data(), update_flags, from_syscall);
		break;
	case 1:
		if (const void *found =
			    bpftime_map_lookup_elem_with_origin(map, key.data(), from_syscall)) {
			// Touch the returned slot so a sanitizer sees an
			// undersized or stale value.
			memcpy(value.data(), found, value_size);
		}
		break;
	case 2:
		bpftime_map_delete_elem_with_origin(map, key.data(), from_syscall);
		break;
	case 3:
		bpftime_map_apply(map,4,key.data(),next_key.data(),0,from_syscall);
		break;
	case 4:
		bpftime_map_apply(map,4,nullptr,next_key.data(),0,from_syscall);
		break;
	case 5:
		if (shape.lookup_and_delete)
			bpftime_map_apply(map,3,key.data(),value.data(),0,from_syscall);
		break;
	default:
		break;
	}
}

void run_keyless_op(int map, uint8_t op, input_reader &in,
		    std::vector<uint8_t> &value)
{
	const bool from_syscall = (op & 0x80) != 0;
	const uint64_t push_flags = (op >> 4) & 0x3;
	switch (op & 0x3) {
	case 0:
		in.fill(value.data(), value.size());
		bpftime_map_apply(map,5,nullptr,value.data(),push_flags,from_syscall);
		break;
	case 1:
		bpftime_map_apply(map,7,nullptr,value.data(),0,from_syscall);
		break;
	case 2:
		bpftime_map_apply(map,6,nullptr,value.data(),0,from_syscall);
		break;
	default:
		bpftime_map_apply(map,3,nullptr,value.data(),0,from_syscall);
		break;
	}
}

// Bytes consumed per update/push value by the last input. The replay unit
// test compares it with the layout it encoded, so both sides cannot drift
// apart on per-CPU maps.
size_t last_value_buffer_size = 0;

} // namespace

size_t bpftime_map_ops_fuzzer_last_value_buffer_size();
size_t bpftime_map_ops_fuzzer_last_value_buffer_size()
{
	return last_value_buffer_size;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	auto &env = get_env();
	input_reader in(data, size);
	last_value_buffer_size = 0;

	const auto &shape =
		map_shapes[in.byte() % (sizeof(map_shapes) / sizeof(map_shapes[0]))];
	uint32_t key_size = 1 + in.byte() % 64;
	const uint32_t value_size = 1 + in.byte() % 256;
	const uint32_t max_entries = 1 + in.byte() % 64;
	const uint64_t create_flags =
		map_create_flags[in.byte() % (sizeof(map_create_flags) /
					      sizeof(map_create_flags[0]))];
	if (shape.key == key_kind::u32_key)
		key_size = sizeof(uint32_t);
	else if (shape.key == key_kind::no_key)
		key_size = 0;

	if(bpftime_maps_create(map_fd,"fuzz_map",{.type=int(shape.type),.key_size=key_size,.value_size=value_size,.max_ents=max_entries,.flags=create_flags})!=map_fd)return 0;
    // Per-CPU maps exchange all CPU slots on the syscall path, so size the
	// value buffer for the larger of the two layouts.
	std::vector<uint8_t> key(std::max<uint32_t>(key_size, 1));
	std::vector<uint8_t> next_key(key.size());
	std::vector<uint8_t> value(std::max(bpftime_map_value_size_from_syscall(map_fd),
					    value_size));
	last_value_buffer_size = value.size();

	for (size_t i = 0; i < max_ops_per_input && !in.empty(); i++) {
		const uint8_t op = in.byte();
		if (shape.key == key_kind::no_key)
			run_keyless_op(map_fd, op, in, value);
		else
			run_keyed_op(map_fd, shape, op, in, key, next_key, value,
				     value_size);
	}

	bpftime_close(map_fd);
	return 0;
}
