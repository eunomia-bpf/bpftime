/* SPDX-License-Identifier: MIT
 *
 * Darwin compatibility shim for the Linux uapi <linux/bpf.h> constants.
 *
 * Only the macOS and runtime_library examples add this private include
 * directory. They create an array map and load a kprobe program through
 * the generated runtime API. Linux uses its genuine kernel header.
 *
 * Keep the explicit UAPI values even when earlier enum members are absent.
 * Map flags, perf ring layouts and epoll declarations are unnecessary here.
 */
#ifndef BPFTIME_COMPAT_DARWIN_LINUX_BPF_H
#define BPFTIME_COMPAT_DARWIN_LINUX_BPF_H

enum bpf_prog_type { BPF_PROG_TYPE_KPROBE = 2 };
enum bpf_map_type { BPF_MAP_TYPE_ARRAY = 2 };

#endif /* BPFTIME_COMPAT_DARWIN_LINUX_BPF_H */
