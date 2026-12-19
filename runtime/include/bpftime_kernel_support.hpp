/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_KERNEL_SUPPORT_HPP
#define BPFTIME_KERNEL_SUPPORT_HPP

#include <cstdint>

namespace bpftime
{

// Layout slots of the synthetic task_struct built by bpf_get_current_task.
// Negative pid/tgid/tpbase offsets mean "unknown, leave the field unset".
struct kernel_task_layout {
	unsigned long task_size = 0;
	long tpbase_offset = -1;
	long pid_offset = -1;
	long tgid_offset = -1;
};

// libbpf-backed helpers that the core runtime cannot link itself. Every slot
// stays null in a libbpf-free build; the single library in
// attach/kernel_user_map_impl fills them once through an explicit call.
struct kernel_support_hooks {
	// Run BPF_PROG_TEST_RUN against a kernel program fd with the
	// runtime-prepared entry context; the program return value is written
	// to *retval. Returns 0 or a negative errno.
	long (*prog_test_run)(int prog_fd, const void *ctx_in,
			      unsigned long ctx_size,
			      unsigned long *retval) = nullptr;
	// Resolve task_struct layout from kernel BTF; leave fields at their
	// "unknown" defaults when BTF is unavailable.
	void (*resolve_task_layout)(kernel_task_layout *out) = nullptr;
};

// Install the libbpf-backed hooks. Passing nullptr clears them. Called once
// per process from the explicit kernel-user map initializer.
void bpftime_set_kernel_support_hooks(const kernel_support_hooks *hooks);

// Active hooks; never null, every slot may be null.
const kernel_support_hooks &bpftime_get_kernel_support_hooks() noexcept;

} // namespace bpftime

// Single explicit registration entry point implemented by
// attach/kernel_user_map_impl. It registers the kernel-user map ops and
// installs the libbpf-backed support hooks. Defined only in
// BPFTIME_BUILD_WITH_LIBBPF builds, so callers must guard the reference.
extern "C" void bpftime_kernel_user_map_initialize(void);

#endif // BPFTIME_KERNEL_SUPPORT_HPP
