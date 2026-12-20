// SPDX-License-Identifier: MIT
#pragma once
#include "frida_entry.h"
#include "frida_uprobe_attach_impl.hpp"
#include <vector>

namespace bpftime::attach
{
struct frida_attach_impl::target {
	frida_entry gum{};
	std::vector<attachment *> callbacks;

	~target()
	{
		frida_detach(&gum);
	}

	int install(int type);
	template <int type>
	static void on_probe(GumInvocationContext *ctx, gpointer data);
	static void *override_handler();
};
} // namespace bpftime::attach
