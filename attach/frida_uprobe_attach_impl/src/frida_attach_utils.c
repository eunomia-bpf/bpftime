#include "frida_attach_utils.hpp"
#include <errno.h>
#include <frida-gum.h>

uint64_t bpftime_get_func_ret(uint64_t ctx G_GNUC_UNUSED, uint64_t *value,
			      uint64_t r3 G_GNUC_UNUSED,
			      uint64_t r4 G_GNUC_UNUSED,
			      uint64_t r5 G_GNUC_UNUSED)
{
	GumInvocationContext *inv = gum_interceptor_get_current_invocation();
	if (!inv)
		return -EOPNOTSUPP;
	*value = (uintptr_t)gum_invocation_context_get_return_value(inv);
	return 0;
}

uint64_t bpftime_get_func_arg(uint64_t ctx G_GNUC_UNUSED, uint32_t n,
			      uint64_t *value, uint64_t r4 G_GNUC_UNUSED,
			      uint64_t r5 G_GNUC_UNUSED)
{
	GumInvocationContext *inv = gum_interceptor_get_current_invocation();
	if (!inv)
		return -EINVAL;
	*value = (uintptr_t)gum_cpu_context_get_nth_argument(inv->cpu_context,
							     n);
	return 0;
}

uint64_t bpftime_get_retval(uint64_t ctx G_GNUC_UNUSED,
			    uint64_t r2 G_GNUC_UNUSED,
			    uint64_t r3 G_GNUC_UNUSED,
			    uint64_t r4 G_GNUC_UNUSED,
			    uint64_t r5 G_GNUC_UNUSED)
{
	GumInvocationContext *inv = gum_interceptor_get_current_invocation();
	if (!inv)
		return -EOPNOTSUPP;
	return (uintptr_t)gum_invocation_context_get_return_value(inv);
}
