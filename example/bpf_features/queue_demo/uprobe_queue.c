// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
#include "uprobe_queue.skel.h"
#include "uprobe_queue_stack_common.h"

BPFTIME_QUEUE_STACK_MAIN(uprobe_queue_bpf, events_queue, false, "Queue",
			 "queue", "")
