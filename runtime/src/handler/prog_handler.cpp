/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <handler/prog_handler.hpp>
namespace bpftime
{
bpf_prog_handler::bpf_prog_handler(managed_shared_memory &mem,
				   const struct ebpf_inst *insn,
				   size_t insn_cnt, const char *prog_name,
				   int prog_type)
	: type(static_cast<bpf_prog_type>(prog_type)),
	  insns(insn_cnt, mem.get_segment_manager()),
	  aot_insns(mem.get_segment_manager())
{
	if (insn_cnt != 0)
		std::memcpy(insns.data(), insn, insn_cnt * sizeof(*insn));
	shm_copy_name(this->name, prog_name);
}
} // namespace bpftime
