#ifndef _PROG_HANDLER_HPP
#define _PROG_HANDLER_HPP
#include <ebpf-vm.h>
#include "bpftime_shm.hpp"
#include <utility>
#include <optional>

namespace bpftime
{


using cookie_fd_pair = std::pair<int, std::optional<uint64_t> >;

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
	bpf_prog_handler(const bpf_prog_handler &) = delete;
	bpf_prog_handler(bpf_prog_handler &&) noexcept = default;
	bpf_prog_handler &operator=(const bpf_prog_handler &) = delete;
	bpf_prog_handler &operator=(bpf_prog_handler &&) noexcept = default;

	using inst_vector = shm_vector<ebpf_inst>;
	using aot_inst_vector = shm_vector<uint8_t>;
	inst_vector insns;
	aot_inst_vector aot_insns;

	shm_string name;
};

} // namespace bpftime

#endif
