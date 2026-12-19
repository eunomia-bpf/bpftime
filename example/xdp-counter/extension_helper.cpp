// Reference copy of the userspace function (ufunc) helper group from the
// former runtime/extension/ directory. No build target compiles this file:
// the runtime registers the same two helpers (IDs 1000 and 1001) directly in
// bpftime_helper_group::get_ufunc_helper_group() in runtime/src/bpf_helper.cpp.
// It is kept next to the userspace XDP example to document the experimental
// extension helper layout for userspace XDP programs.
#include "bpftime_helper_group.hpp"
#include "bpftime_internal.h"

namespace bpftime
{

const bpftime_helper_group &get_extension_helper_group()
{
	static const bpftime_helper_info extension_helpers[] = {
		{ UFUNC_HELPER_ID_FIND_ID, "__ebpf_call_find_ufunc_id",
		  __ebpf_call_find_ufunc_id },
		{ UFUNC_HELPER_ID_DISPATCHER, "__ebpf_call_ufunc_dispatcher",
		  __ebpf_call_ufunc_dispatcher },
	};
	static const bpftime_helper_group extension_group(extension_helpers);
	return extension_group;
}

} // namespace bpftime
