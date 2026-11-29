// SPDX-License-Identifier: MIT
#pragma once
#include <sys/types.h>

// Releases the launcher's admission pipe, services native software-clock
// samples in this parent process, and returns waitpid's child status.
int wait_with_software_perf_sampling(pid_t child, int admission_fd);
