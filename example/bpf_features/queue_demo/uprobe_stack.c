// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
#include "uprobe_stack.skel.h"
#include "uprobe_queue_stack_common.h"

BPFTIME_QUEUE_STACK_MAIN(
	uprobe_stack_bpf, events_stack, true, "Stack", "stack",
	"Note: Stack is LIFO (Last In First Out), newest events pop first")
