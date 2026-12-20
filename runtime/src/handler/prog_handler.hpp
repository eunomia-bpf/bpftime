#ifndef _PROG_HANDLER_HPP
#define _PROG_HANDLER_HPP
#include "bpftime_shm_safe.hpp"
#include <ebpf-vm.h>
#include <bpftime_runtime_rs.h>
#include "bpftime_shm.hpp"

namespace bpftime
{

// Tracing programs may depend on the kernel version being traced.
struct bpf_prog_handler {
	bpf_prog_type type;
	bpf_prog_handler(managed_shared_memory &mem, const ebpf_inst *src,
			 size_t count, const char *prog_name, int prog_type)
		: type(static_cast<bpf_prog_type>(prog_type)),
		  insns(count, mem.get_segment_manager()),
		  aot_insns(mem.get_segment_manager())
	{
		bpftime_rs_prog_copy(insns.data(), src, count);
		shm_copy_name(name, prog_name);
	}

	shm_array<ebpf_inst> insns;
	shm_array<uint8_t> aot_insns;
	char name[BPFTIME_HANDLER_NAME_LEN] = {};
};

} // namespace bpftime

#endif
