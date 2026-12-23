# Syscall Trace Attach Implementation

This component provides a mechanism for attaching eBPF programs to system calls in userspace with bpftime.

## Overview

The syscall trace attach implementation allows intercepting and monitoring system calls by attaching eBPF programs to:
- Specific syscall entry points (e.g., entering `read`, `write`)
- Specific syscall exit points (e.g., exiting `read`, `write`)
- All syscall entries (global enter hook)
- All syscall exits (global exit hook)

## Core Components

The `#![no_std]` Rust code in `src/syscall_table.rs` resolves probe
names and tracepoint IDs using the generated syscall list, tracefs and the
shared rootless ID convention. `syscall_trace.rs` owns callback selection,
register contexts and return overrides. `syscall_ffi.rs` connects it to the
existing C++ callbacks and thread-local state.

Each instance has 1,024 preallocated callback slots covering 512 syscall
numbers plus global and scheduler events. Attachment returns `-ENOSPC` if
all slots are in use. Detach restores publication and returns `-EBUSY` while a reader is pinned,
and removes the ID once idle so the owner can reclaim its callback storage
safely. Keep the instance alive until dispatchers have returned.

## How It Works

1. **Syscall Mapping**: System calls are mapped from their IDs to names and tracepoints using `/sys/kernel/tracing/events/syscalls/*`
2. **Attachment**: `bpftime_trace_register` registers the callbacks for attaching and detaching programs at syscall entry and exit
3. **Dispatch**: When a syscall is intercepted, the implementation dispatches the call to the appropriate registered callbacks
4. **Callbacks**: Registered callbacks receive context information including syscall arguments and can optionally override return values

## Integration with Text Segment Transformer

This implementation is designed to work with the Text Segment Transformer, which modifies the executable code of a process to intercept syscalls at runtime.

The syscall tracing implementation receives syscall events from the transformer and dispatches them to the registered eBPF programs. 