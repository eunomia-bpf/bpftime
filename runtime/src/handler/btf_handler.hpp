/* SPDX-License-Identifier: MIT */
#ifndef BPFTIME_BTF_HANDLER_HPP
#define BPFTIME_BTF_HANDLER_HPP
#include "bpftime_shm_safe.hpp"
#include <boost/interprocess/containers/vector.hpp>
#include <boost/interprocess/smart_ptr/shared_ptr.hpp>
#include <cstdint>

namespace bpftime
{
struct bpf_btf_data {
	uint32_t id;
	boost::interprocess::vector<
		uint8_t,
		boost::interprocess::allocator<
			uint8_t, boost::interprocess::managed_shared_memory::
					 segment_manager>>
		bytes;
	bpf_btf_data(const shm_init_ctx &ctx, uint32_t id, const void *data,
		     size_t size)
		: id(id), bytes(ctx.allocator<uint8_t>())
	{
		if (size) {
			auto *begin = static_cast<const uint8_t *>(data);
			bytes.assign(begin, begin + size);
		}
	}
};
using btf_shared_ptr = boost::interprocess::managed_shared_ptr<
	bpf_btf_data,
	boost::interprocess::managed_shared_memory::segment_manager>::type;
struct bpf_btf_handler {
	btf_shared_ptr data;
};
static_assert(shm_safe_type<bpf_btf_data>);
static_assert(shm_safe_type<bpf_btf_handler>);
} // namespace bpftime
#endif
