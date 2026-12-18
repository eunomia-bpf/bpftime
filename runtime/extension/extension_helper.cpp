#include "bpftime_helper_group.hpp"
#include "bpftime_internal.h"

namespace bpftime
{

const bpftime_helper_group &get_extension_helper_group()
{
	static const bpftime_helper_group extension_group = { {
		{ UFUNC_HELPER_ID_FIND_ID,
		  bpftime_helper_info{
			  .index = UFUNC_HELPER_ID_FIND_ID,
			  .name = "__ebpf_call_find_ufunc_id",
			  .fn = __ebpf_call_find_ufunc_id,
		  } },
		{ UFUNC_HELPER_ID_DISPATCHER,
		  bpftime_helper_info{
			  .index = UFUNC_HELPER_ID_DISPATCHER,
			  .name = "__ebpf_call_ufunc_dispatcher",
			  .fn = __ebpf_call_ufunc_dispatcher,
		  } },
	} };
	return extension_group;
}

} // namespace bpftime
