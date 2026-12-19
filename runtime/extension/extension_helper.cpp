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
