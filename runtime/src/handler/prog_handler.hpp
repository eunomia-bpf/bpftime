#ifndef _PROG_HANDLER_HPP
#define _PROG_HANDLER_HPP
#include "bpftime_shm_safe.hpp"
#include <ebpf-vm.h>
#include "bpftime_shm.hpp"

namespace bpftime
{

// bpf progs handler
// in share memory. This is only a simple data struct to store the
// bpf program data.
class bpf_prog_handler {
    public:
	/* Note that tracing related programs such as
	 * BPF_PROG_TYPE_{KPROBE,TRACEPOINT,PERF_EVENT,RAW_TRACEPOINT}
	 * are not subject to a stable API since kernel internal data
	 * structures can change from release to release and may
	 * therefore break existing tracing BPF programs. Tracing BPF
	 * programs correspond to /a/ specific kernel which is to be
	 * analyzed, and not /a/ specific kernel /and/ all future ones.
	 */
	bpf_prog_type type;

	bpf_prog_handler(managed_shared_memory &mem,
			 const struct ebpf_inst *insn, size_t insn_cnt,
			 const char *prog_name, int prog_type);

	shm_array<ebpf_inst> insns;
	shm_array<uint8_t> aot_insns;
	char name[BPFTIME_HANDLER_NAME_LEN] = {};
};

} // namespace bpftime

#endif
