import BpftimeRuntime.Scalar

namespace bpftime_runtime

/-- [core::sync::atomic::Ordering]
    Source: '/rustc/library/core/src/sync/atomic.rs', lines 465:0-465:17
    Name pattern: [core::sync::atomic::Ordering]
    Visibility: public -/
inductive core.sync.atomic.Ordering where
| Relaxed : core.sync.atomic.Ordering
| Release : core.sync.atomic.Ordering
| Acquire : core.sync.atomic.Ordering
| AcqRel : core.sync.atomic.Ordering
| SeqCst : core.sync.atomic.Ordering

/-- [bpftime_vm::patch::Insn]
    Source: 'vm/vm-core/src/patch.rs', lines 15:0-15:15
    Name pattern: [bpftime_vm::patch::Insn]
    Visibility: public -/
structure bpftime_vm.patch.Insn where
  code : Std.U8
  regs : Std.U8
  off : Std.I16
  imm : Std.I32

/-- [bpftime_runtime::map::MapAttr]
    Source: 'runtime/src/lib.rs', lines 119:8-119:49; this code is generated from a macro invocation at: 'runtime/src/map/mod.rs', lines 63:0-67:25
    Visibility: public -/
structure map.MapAttr where
  ty : Std.I32
  key_size : Std.U32
  value_size : Std.U32
  max_ents : Std.U32
  flags : Std.U64
  ifindex : Std.U32
  btf_vmlinux_value_type_id : Std.U32
  btf_id : Std.U32
  btf_key_type_id : Std.U32
  btf_value_type_id : Std.U32
  map_extra : Std.U64
  kernel_bpf_map_id : Std.U32
  gpu_thread_count : Std.U64

/-- [bpftime_runtime::shm::handler_manager::Handler]
    Source: 'runtime/src/lib.rs', lines 119:8-119:49; this code is generated from a macro invocation at: 'runtime/src/shm/handler_manager.rs', lines 25:0-29:12
    Visibility: public -/
structure shm.handler_manager.Handler where
  kind : Std.I32
  ty : Std.I32
  id : Std.I32
  owner : Std.I32
  value : Std.U64
  aux : Std.Usize
  offset : Std.Usize
  len : Std.Usize
  spill : Std.I32
  enabled : core.sync.atomic.Atomic Bool (core.sync.atomic.private.Align1
    Std.U8)
  custom : Bool
  has_cookie : Bool
  «name» : Array (Array Std.I8 24) 3
  aot_len : Std.U64
  attr : map.MapAttr

/-- [bpftime_runtime::map::MapPlan]
    Source: 'runtime/src/lib.rs', lines 119:8-119:49; this code is generated from a macro invocation at: 'runtime/src/map/mod.rs', lines 68:0-71:25
    Visibility: public -/
structure map.MapPlan where
  ty : Std.I32
  id : Std.I32
  key : Std.U32
  size : Std.U32
  entries : Std.U32
  flags : Std.U64
  bytes : Std.Usize
  backend : Std.I32
  ncpu : Std.U32
  slots : Std.U32
  lru : Bool
  hashes : Std.U8

/-- [bpftime_runtime::sys::lock::RawLock]
    Source: 'runtime/src/sys/lock.rs', lines 10:0-13:1
    Visibility: public -/
structure sys.lock.RawLock where
  mutex : core.cell.UnsafeCell (Array Std.U64 5)
  state : core.sync.atomic.Atomic Std.U32 (core.sync.atomic.private.Align4
    Std.U32)

/-- [bpftime_runtime::shm::lock::try_lease_slot::{closure#1}]
    Source: 'runtime/src/shm/lock.rs', lines 85:20-85:32 -/
@[reducible]
def shm.lock.try_lease_slot.closure_1 := Unit

/-- [bpftime_runtime::shm::lock::try_lease_slot::{closure}]
    Source: 'runtime/src/shm/lock.rs', lines 81:25-81:84 -/
@[reducible]
def shm.lock.try_lease_slot.closure := Slice sys.lock.RawLock

/-- [bpftime_runtime::shm::ring::scan::{closure}]
    Source: 'runtime/src/shm/ring.rs', lines 26:21-26:65 -/
def shm.ring.scan.closure := Std.Usize × Std.Usize

/-- [bpftime_runtime::shm::ring::Ring]
    Source: 'runtime/src/shm/ring.rs', lines 80:0-80:30 -/
@[reducible]
def shm.ring.Ring := Std.Usize

/-- [bpftime_runtime::shm::segment::Slab]
    Source: 'runtime/src/lib.rs', lines 119:8-119:49; this code is generated from a macro invocation at: 'runtime/src/shm/segment.rs', lines 91:0-93:12
    Visibility: public -/
structure shm.segment.Slab where
  refs : core.sync.atomic.Atomic Std.U32 (core.sync.atomic.private.Align4
    Std.U32)
  seed : Std.U32
  state : core.sync.atomic.Atomic Std.U64 (core.sync.atomic.private.Align8
    Std.U64)
  offset : Std.Usize
  locks : Std.Usize
  plan : map.MapPlan

instance : Layout shm.segment.Slab := ⟨88⟩
instance : Layout sys.lock.RawLock := ⟨48⟩
instance : Layout bpftime_vm.patch.Insn := ⟨8⟩

end bpftime_runtime
