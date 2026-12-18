#include "frida_attach_entry.hpp"
#include "frida_attach_utils.hpp"
#include "frida_uprobe_attach_impl.hpp"
#include <cerrno>
#include <variant>
using namespace bpftime::attach;
int frida_attach_entry::get_type() const
{
	if (const auto *direct = std::get_if<callback_variant>(&callback))
		return from_cb_idx_to_attach_type(direct->index());
	if (const auto *args = std::get_if<ebpf_callback_args>(&callback))
		return args->attach_type;
	return -EINVAL;
}
