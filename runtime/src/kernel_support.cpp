/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_kernel_support.hpp"

namespace bpftime
{
namespace
{
kernel_support_hooks g_kernel_support_hooks;
}

void bpftime_set_kernel_support_hooks(const kernel_support_hooks *hooks)
{
	g_kernel_support_hooks =
		hooks != nullptr ? *hooks : kernel_support_hooks{};
}

const kernel_support_hooks &bpftime_get_kernel_support_hooks() noexcept
{
	return g_kernel_support_hooks;
}

} // namespace bpftime
