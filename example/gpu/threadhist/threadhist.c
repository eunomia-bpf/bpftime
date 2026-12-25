// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#include "./.output/threadhist.skel.h"
#include "../gpu_threadhist_common.h"

/* Print the histogram periodically (README contract: the userspace program
 * reads counters and displays them while running). Keeping the in-loop print
 * matters under a SIGKILL-based timeout, where a post-loop print would never
 * execute and produce no "Thread" output. */
BPFTIME_THREADHIST_MAIN(2)
