import BpftimeRuntime.External

set_option linter.unusedVariables false
open bpftime_runtime
local infixl:65 " +? " => Usize.checked_add
local infixl:65 " -? " => Usize.checked_sub
local infixl:70 " *? " => Usize.checked_mul
local infixl:75 " <<? " => Usize.shl
local infixl:75 " >>? " => Usize.shr
local prefix:75 "-. " => I64.neg

namespace bpftime_runtime

/-- [bpftime_runtime::attach::UPROBE_TYPES]
    Source: 'runtime/src/attach.rs', lines 243:0-243:54
    Visibility: public -/
def attach.UPROBE_TYPES : Array Std.I32 4 :=
  Array.make 4 [ 6, 7, 1008, 1009 ]

/-- [bpftime_runtime::attach::owner::uprobe_pid]:
    Source: 'runtime/src/attach/owner.rs', lines 66:0-69:1 -/
def attach.owner.uprobe_pid
  (ev : shm.handler_manager.Handler) : RustM Std.I32 := do
  let s ← lift (Array.to_slice attach.UPROBE_TYPES)
  let b ← core.slice.Slice.contains core.cmp.PartialEqI32 s ev.ty
  if b
  then if ev.id <= 0
       then ok 0
       else ok ev.id
  else ok 0

/-- [bpftime_runtime::attach::generation_busy]:
    Source: 'runtime/src/attach.rs', lines 171:0-173:1 -/
def attach.generation_busy
  (old : Std.U64) (gen : Std.U64) (exclusive : Bool) : RustM Bool := do
  let i ← old >>? 32
  if i = gen
  then
    if exclusive
    then let i1 ← lift (UScalar.cast .U32 old)
         ok (i1 != 0)
    else ok true
  else ok false

/-- [bpftime_runtime::ffi::link_fits]:
    Source: 'runtime/src/ffi.rs', lines 31:0-33:1 -/
def ffi.link_fits (fd : Std.I32) (ticket : Std.U64) : RustM Bool := do
  let i ← lift (IScalar.hcast .U32 fd)
  if i <= 65535
  then let i1 ← 1 <<? 48
       ok (ticket < i1)
  else ok false

/-- [bpftime_runtime::helper::valid_buffer]:
    Source: 'runtime/src/helper/mod.rs', lines 208:0-210:1
    Visibility: public -/
def helper.valid_buffer (addr : Std.U64) (len : Std.U64) : RustM Bool := do
  if len = 0
  then ok true
  else
    if addr != 0
    then
      let i ← lift (IScalar.hcast .U64 core.num.Isize.MAX)
      if len <= i
      then
        let o ← lift (U64.checked_add addr len)
        ok (core.option.Option.is_some o)
      else ok false
    else ok false

/-- [bpftime_runtime::map::dispatch::stride]:
    Source: 'runtime/src/map/dispatch.rs', lines 48:0-50:1 -/
def map.dispatch.stride (size : Std.U32) : RustM Std.Usize := do
  let i ← lift (UScalar.cast .Usize size)
  core.num.Usize.next_multiple_of i 8

/-- [bpftime_runtime::map::dispatch::{bpftime_runtime::map::MapPlan}::width]:
    Source: 'runtime/src/map/dispatch.rs', lines 123:4-127:5 -/
def map.dispatch.MapPlan.width
  (self : map.MapPlan) (slots : Std.U32) : RustM Std.Usize := do
  if slots = 0
  then ok (UScalar.cast .Usize self.size)
  else
    let i ← map.dispatch.stride self.size
    let i1 ← lift (UScalar.cast .Usize slots)
    i *? i1

/-- [bpftime_runtime::prog::instruction_bytes]:
    Source: 'runtime/src/prog/mod.rs', lines 8:0-12:1 -/
def prog.instruction_bytes
  (addr : Std.Usize) (count : Std.Usize) : RustM (Option Std.Usize) := do
  let i ← core.mem.size_of bpftime_vm.patch.Insn
  let o ← lift (Usize.checked_mul count i)
  let cf ← core.option.Option.Insts.CoreOpsTry_traitTry.branch o
  match cf with
  | core.ops.control_flow.ControlFlow.Continue val =>
    let o1 ← lift (Usize.checked_add addr val)
    let cf1 ← core.option.Option.Insts.CoreOpsTry_traitTry.branch o1
    match cf1 with
    | core.ops.control_flow.ControlFlow.Continue _ =>
      let b ←
        if addr != 0
        then
          do
          let i1 ← lift (IScalar.hcast .Usize core.num.Isize.MAX)
          ok (decide (val <= i1))
        else ok false
      core.bool.Bool.then_some b val
    | core.ops.control_flow.ControlFlow.Break residual =>
      core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual
        Std.Usize residual
  | core.ops.control_flow.ControlFlow.Break residual =>
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual
      Std.Usize residual

/-- [bpftime_runtime::shm::hash::STRIPES]
    Source: 'runtime/src/shm/hash.rs', lines 13:0-13:37 -/
def shm.hash.STRIPES : Std.Usize := 64

/-- [bpftime_runtime::shm::lock::DEFAULT_TRYLOCK_ATTEMPTS]
    Source: 'runtime/src/shm/lock.rs', lines 6:0-6:45
    Visibility: public -/
def shm.lock.DEFAULT_TRYLOCK_ATTEMPTS : Std.U32 := 16

/-- [bpftime_runtime::shm::lock::MAX_TRYLOCK_ATTEMPTS]
    Source: 'runtime/src/shm/lock.rs', lines 7:0-7:45
    Visibility: public -/
def shm.lock.MAX_TRYLOCK_ATTEMPTS : Std.U32 := 65536

/-- [bpftime_runtime::shm::lock::{impl core::ops::function::FnOnce<(&'_0 bpftime_runtime::sys::lock::RawLock,), bool> for bool}::call_once]:
    Source: 'runtime/src/shm/lock.rs', lines 20:0-22:1
    Visibility: public -/
def Bool.Insts.CoreOpsFunctionFnOnceTupleShared0RawLockBool.call_once
  (b : Bool) (rl : sys.lock.RawLock) : RustM Bool := do
  shm.lock.bpftime_shm_lock_try_acquire rl

/-- Trait implementation: [bpftime_runtime::shm::lock::{impl core::ops::function::FnOnce<(&'_0 bpftime_runtime::sys::lock::RawLock,), bool> for bool}]
    Source: 'runtime/src/shm/lock.rs', lines 20:0-22:1 -/
@[reducible]
def Bool.Insts.CoreOpsFunctionFnOnceTupleShared0RawLockBool :
  core.ops.function.FnOnce Bool sys.lock.RawLock Bool := {
  call_once :=
    Bool.Insts.CoreOpsFunctionFnOnceTupleShared0RawLockBool.call_once
}

/-- [bpftime_runtime::shm::lock::try_lease_slot::{impl core::ops::function::FnOnce<(usize,), i32> for bpftime_runtime::shm::lock::try_lease_slot::{closure#1}<'_0>}::call_once]:
    Source: 'runtime/src/shm/lock.rs', lines 94:20-94:32 -/
def
  shm.lock.try_lease_slot.closure_1.Insts.CoreOpsFunctionFnOnceTupleUsizeI32.call_once
  (c : shm.lock.try_lease_slot.closure_1) (tupled_args : Std.Usize) :
  RustM Std.I32
  := do
  ok (UScalar.hcast .I32 tupled_args)

/-- Trait implementation: [bpftime_runtime::shm::lock::try_lease_slot::{impl core::ops::function::FnOnce<(usize,), i32> for bpftime_runtime::shm::lock::try_lease_slot::{closure#1}<'_0>}]
    Source: 'runtime/src/shm/lock.rs', lines 94:20-94:32 -/
@[reducible]
def shm.lock.try_lease_slot.closure_1.Insts.CoreOpsFunctionFnOnceTupleUsizeI32
  : core.ops.function.FnOnce shm.lock.try_lease_slot.closure_1 Std.Usize
  Std.I32 := {
  call_once :=
    shm.lock.try_lease_slot.closure_1.Insts.CoreOpsFunctionFnOnceTupleUsizeI32.call_once
}

/-- [bpftime_runtime::shm::lock::try_lease_slot::{impl core::ops::function::FnMut<(&'_2 usize,), bool> for bpftime_runtime::shm::lock::try_lease_slot::{closure}<'_0, '_1>}::call_mut]:
    Source: 'runtime/src/shm/lock.rs', lines 90:25-90:84 -/
def
  shm.lock.try_lease_slot.closure.Insts.CoreOpsFunctionFnMutTupleShared2UsizeBool.call_mut
  (c : shm.lock.try_lease_slot.closure) (tupled_args : Std.Usize) :
  RustM (Bool × shm.lock.try_lease_slot.closure)
  := do
  let o ←
    core.slice.Slice.get (core.slice.index.SliceIndexUsizeSlice
      sys.lock.RawLock) c tupled_args
  let b ←
    core.option.Option.is_some_and
      Bool.Insts.CoreOpsFunctionFnOnceTupleShared0RawLockBool o false
  ok (b, c)

/-- [bpftime_runtime::shm::lock::try_lease_slot::{impl core::ops::function::FnOnce<(&'_2 usize,), bool> for bpftime_runtime::shm::lock::try_lease_slot::{closure}<'_0, '_1>}::call_once]:
    Source: 'runtime/src/shm/lock.rs', lines 90:25-90:84 -/
def
  shm.lock.try_lease_slot.closure.Insts.CoreOpsFunctionFnOnceTupleShared2UsizeBool.call_once
  (c : shm.lock.try_lease_slot.closure) (i : Std.Usize) : RustM Bool := do
  let (b, _) ←
    shm.lock.try_lease_slot.closure.Insts.CoreOpsFunctionFnMutTupleShared2UsizeBool.call_mut
      c i
  ok b

/-- Trait implementation: [bpftime_runtime::shm::lock::try_lease_slot::{impl core::ops::function::FnOnce<(&'_2 usize,), bool> for bpftime_runtime::shm::lock::try_lease_slot::{closure}<'_0, '_1>}]
    Source: 'runtime/src/shm/lock.rs', lines 90:25-90:84 -/
@[reducible]
def
  shm.lock.try_lease_slot.closure.Insts.CoreOpsFunctionFnOnceTupleShared2UsizeBool
  : core.ops.function.FnOnce shm.lock.try_lease_slot.closure Std.Usize Bool
  := {
  call_once :=
    shm.lock.try_lease_slot.closure.Insts.CoreOpsFunctionFnOnceTupleShared2UsizeBool.call_once
}

/-- Trait implementation: [bpftime_runtime::shm::lock::try_lease_slot::{impl core::ops::function::FnMut<(&'_2 usize,), bool> for bpftime_runtime::shm::lock::try_lease_slot::{closure}<'_0, '_1>}]
    Source: 'runtime/src/shm/lock.rs', lines 90:25-90:84 -/
@[reducible]
def
  shm.lock.try_lease_slot.closure.Insts.CoreOpsFunctionFnMutTupleShared2UsizeBool
  : core.ops.function.FnMut shm.lock.try_lease_slot.closure Std.Usize Bool := {
  FnOnceInst :=
    shm.lock.try_lease_slot.closure.Insts.CoreOpsFunctionFnOnceTupleShared2UsizeBool
  call_mut :=
    shm.lock.try_lease_slot.closure.Insts.CoreOpsFunctionFnMutTupleShared2UsizeBool.call_mut
}

/-- [bpftime_runtime::shm::lock::try_lease_slot]:
    Source: 'runtime/src/shm/lock.rs', lines 87:0-95:1
    Visibility: public -/
def shm.lock.try_lease_slot
  (slots : Slice sys.lock.RawLock) (preferred : Std.I32) : RustM Std.I32 := do
  let i ← lift (core.cmp.impls.OrdI32.max preferred 0)
  let i1 ← lift (IScalar.hcast .Usize i)
  let i2 := Slice.len slots
  let o ← lift (Usize.checked_rem i1 i2)
  match o with
  | none => ok (-1)
  | some v =>
    let i3 := Slice.len slots
    let scan ←
      core.iter.traits.iterator.Iterator.chain.default
        (core.iter.traits.iterator.IteratorRange core.iter.range.StepUsize)
        (core.iter.traits.collect.IntoIterator.Blanket
        (core.iter.traits.iterator.IteratorRange core.iter.range.StepUsize))
        { start := v, «end» := i3 } { start := 0, «end» := v }
    let (slot, scan1) ←
      core.iter.adapters.chain.Chain.Insts.CoreIterTraitsIteratorIterator.find
        (core.iter.traits.iterator.IteratorRange core.iter.range.StepUsize)
        (core.iter.traits.iterator.IteratorRange core.iter.range.StepUsize)
        shm.lock.try_lease_slot.closure.Insts.CoreOpsFunctionFnMutTupleShared2UsizeBool
        scan slots
    let b := core.option.Option.is_none slot
    let _ ← if b
              then do
                   shm.lock.skipped
                   ok scan1
              else ok scan1
    core.option.Option.map_or
      shm.lock.try_lease_slot.closure_1.Insts.CoreOpsFunctionFnOnceTupleUsizeI32
      slot (-1) ()

/-- [bpftime_runtime::shm::ring::DISCARD]
    Source: 'runtime/src/shm/ring.rs', lines 22:0-22:40 -/
def shm.ring.DISCARD : RustM Std.U32 := 1 <<? 30

/-- [bpftime_runtime::shm::ring::HEADER]
    Source: 'runtime/src/shm/ring.rs', lines 23:0-23:35 -/
def shm.ring.HEADER : Std.Usize := 8

/-- [bpftime_runtime::sys::abi::E2BIG]
    Source: 'sys_abi.rs', lines 16:0-16:25
    Visibility: public -/
def sys.abi.E2BIG : Std.I64 := 7

/-- [bpftime_runtime::sys::align_up]:
    Source: 'runtime/src/sys/mod.rs', lines 60:0-62:1
    Visibility: public -/
def sys.align_up
  (n : Std.Usize) (align : Std.Usize) : RustM (Option Std.Usize) := do
  core.num.Usize.checked_next_multiple_of n align

/-- [bpftime_runtime::shm::ring::{bpftime_runtime::shm::ring::Ring}::record_size]:
    Source: 'runtime/src/shm/ring.rs', lines 94:4-96:5
    Visibility: public -/
def shm.ring.Ring.record_size
  (header : Std.Usize) (payload : Std.Usize) : RustM (Option Std.Usize) := do
  let o ← lift (Usize.checked_add header payload)
  let cf ← core.option.Option.Insts.CoreOpsTry_traitTry.branch o
  match cf with
  | core.ops.control_flow.ControlFlow.Continue val => sys.align_up val 8
  | core.ops.control_flow.ControlFlow.Break residual =>
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual
      Std.Usize residual

/-- [bpftime_runtime::shm::ring::record_size]:
    Source: 'runtime/src/shm/ring.rs', lines 24:0-27:1 -/
def shm.ring.record_size
  (size : Std.Usize) : RustM (core.result.Result Std.Usize Std.I64) := do
  let i ← shm.ring.DISCARD
  let i1 ← lift (UScalar.cast .Usize i)
  if size >= i1
  then let i2 ← -. sys.abi.E2BIG
       ok (core.result.Result.Err i2)
  else
    let o ← shm.ring.Ring.record_size shm.ring.HEADER size
    let i2 ← -. sys.abi.E2BIG
    core.option.Option.ok_or o i2

/-- [bpftime_runtime::shm::ring::scan::{impl core::ops::function::FnMut<(usize,), (usize, bool)> for bpftime_runtime::shm::ring::scan::{closure}}::call_mut]:
    Source: 'runtime/src/shm/ring.rs', lines 30:21-30:65 -/
def
  shm.ring.scan.closure.Insts.CoreOpsFunctionFnMutTupleUsizePairUsizeBool.call_mut
  (c : shm.ring.scan.closure) (tupled_args : Std.Usize) :
  RustM ((Std.Usize × Bool) × shm.ring.scan.closure)
  := do
  let (i, i1) := c
  let i2 ← i +? tupled_args
  let i3 ← i1 -? 1
  let i4 ← lift (i2 &&& i3)
  ok ((i4, tupled_args >= i1), c)

/-- [bpftime_runtime::shm::ring::scan::{impl core::ops::function::FnOnce<(usize,), (usize, bool)> for bpftime_runtime::shm::ring::scan::{closure}}::call_once]:
    Source: 'runtime/src/shm/ring.rs', lines 30:21-30:65 -/
def
  shm.ring.scan.closure.Insts.CoreOpsFunctionFnOnceTupleUsizePairUsizeBool.call_once
  (c : shm.ring.scan.closure) (i : Std.Usize) : RustM (Std.Usize × Bool) := do
  let (p, _) ←
    shm.ring.scan.closure.Insts.CoreOpsFunctionFnMutTupleUsizePairUsizeBool.call_mut
      c i
  ok p

/-- Trait implementation: [bpftime_runtime::shm::ring::scan::{impl core::ops::function::FnOnce<(usize,), (usize, bool)> for bpftime_runtime::shm::ring::scan::{closure}}]
    Source: 'runtime/src/shm/ring.rs', lines 30:21-30:65 -/
@[reducible]
def shm.ring.scan.closure.Insts.CoreOpsFunctionFnOnceTupleUsizePairUsizeBool :
  core.ops.function.FnOnce shm.ring.scan.closure Std.Usize (Std.Usize × Bool)
  := {
  call_once :=
    shm.ring.scan.closure.Insts.CoreOpsFunctionFnOnceTupleUsizePairUsizeBool.call_once
}

/-- Trait implementation: [bpftime_runtime::shm::ring::scan::{impl core::ops::function::FnMut<(usize,), (usize, bool)> for bpftime_runtime::shm::ring::scan::{closure}}]
    Source: 'runtime/src/shm/ring.rs', lines 30:21-30:65 -/
@[reducible]
def shm.ring.scan.closure.Insts.CoreOpsFunctionFnMutTupleUsizePairUsizeBool :
  core.ops.function.FnMut shm.ring.scan.closure Std.Usize (Std.Usize × Bool)
  := {
  FnOnceInst :=
    shm.ring.scan.closure.Insts.CoreOpsFunctionFnOnceTupleUsizePairUsizeBool
  call_mut :=
    shm.ring.scan.closure.Insts.CoreOpsFunctionFnMutTupleUsizePairUsizeBool.call_mut
}

/-- [bpftime_runtime::shm::ring::scan]:
    Source: 'runtime/src/shm/ring.rs', lines 29:0-31:1 -/
def shm.ring.scan
  (start : Std.Usize) (cap : Std.Usize) :
  RustM (core.iter.adapters.map.Map (core.ops.range.Range Std.Usize)
    shm.ring.scan.closure)
  := do
  let i ← 2 *? cap
  core.iter.traits.iterator.Iterator.map.default
    (core.iter.traits.iterator.IteratorRange core.iter.range.StepUsize)
    shm.ring.scan.closure.Insts.CoreOpsFunctionFnMutTupleUsizePairUsizeBool
    { start := 0, «end» := i } (start, cap)

/-- [bpftime_runtime::shm::ring::{bpftime_runtime::shm::ring::Ring}::new]:
    Source: 'runtime/src/shm/ring.rs', lines 91:4-93:5
    Visibility: public -/
def shm.ring.Ring.new (cap : Std.Usize) : RustM (Option shm.ring.Ring) := do
  let b ← core.num.Usize.is_power_of_two cap
  core.bool.Bool.then_some b cap

/-- [bpftime_runtime::shm::ring::{bpftime_runtime::shm::ring::Ring}::span]:
    Source: 'runtime/src/shm/ring.rs', lines 97:4-100:5
    Visibility: public -/
def shm.ring.Ring.span
  (self : shm.ring.Ring) (pos : Std.U64) : RustM (Std.Usize × Std.Usize) := do
  let i ← lift (UScalar.cast .Usize pos)
  let i1 ← self -? 1
  let offset ← lift (i &&& i1)
  let i2 ← self -? offset
  ok (offset, i2)

/-- [bpftime_runtime::sys::abi::ENOSPC]
    Source: 'sys_abi.rs', lines 23:0-23:27
    Visibility: public -/
def sys.abi.ENOSPC : Std.I64 := 28

/-- [bpftime_runtime::sys::abi::EINVAL]
    Source: 'sys_abi.rs', lines 22:0-22:27
    Visibility: public -/
def sys.abi.EINVAL : Std.I64 := 22

/-- [bpftime_runtime::shm::ring::{bpftime_runtime::shm::ring::Ring}::end]:
    Source: 'runtime/src/shm/ring.rs', lines 102:4-107:5
    Visibility: public -/
def shm.ring.Ring.end
  (self : shm.ring.Ring) (head : Std.U64) (tail : Std.U64) (bytes : Std.Usize)
  (slack : Std.Usize) :
  RustM (core.result.Result Std.U64 Std.I64)
  := do
  let i ← lift (UScalar.cast .U64 bytes)
  let o ← lift (U64.checked_add head i)
  let i1 ← -. sys.abi.EINVAL
  let r ← core.option.Option.ok_or o i1
  let cf ← core.result.Result.Insts.CoreOpsTry.branch r
  match cf with
  | core.ops.control_flow.ControlFlow.Continue val =>
    if tail > head
    then ok (core.result.Result.Err i1)
    else
      let i2 ← val -? tail
      let i3 ← self -? slack
      let i4 ← lift (UScalar.cast .U64 i3)
      if i2 > i4
      then let i5 ← -. sys.abi.ENOSPC
           ok (core.result.Result.Err i5)
      else ok (core.result.Result.Ok val)
  | core.ops.control_flow.ControlFlow.Break residual =>
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
      Std.U64 (core.convert.FromSame Std.I64) residual

/-- [bpftime_runtime::shm::ring::query]:
    Source: 'runtime/src/shm/ring.rs', lines 118:0-127:1
    Visibility: public -/
def shm.ring.query
  (tail : core.sync.atomic.Atomic Std.U64 (core.sync.atomic.private.Align8
  Std.U64))
  (head : core.sync.atomic.Atomic Std.U64 (core.sync.atomic.private.Align8
  Std.U64)) (capacity : Std.U32) (flags : Std.U64) :
  RustM Std.U64
  := do
  let consumed ←
    core.sync.atomic.AtomicU64Align8U64.load tail
      core.sync.atomic.Ordering.Acquire
  match flags with
  | 0 =>
    let i ←
      core.sync.atomic.AtomicU64Align8U64.load head
        core.sync.atomic.Ordering.Acquire
    ok (core.num.U64.wrapping_sub i consumed)
  | 1 => ok (UScalar.cast .U64 capacity)
  | 2 => ok consumed
  | 3 =>
    core.sync.atomic.AtomicU64Align8U64.load head
      core.sync.atomic.Ordering.Acquire
  | _ => ok 0

/-- [bpftime_runtime::shm::segment::{bpftime_runtime::shm::segment::Slab}::valid]:
    Source: 'runtime/src/shm/segment.rs', lines 94:4-99:5 -/
def shm.segment.Slab.valid
  (self : shm.segment.Slab) (len : Std.Usize) : RustM (Option Unit) := do
  let i ← lift (self.offset &&& 7)
  let bad ←
    if i != 0
    then ok true
    else ok (self.locks > shm.hash.STRIPES)
  if bad
  then ok none
  else
    let i1 ← core.mem.size_of shm.segment.Slab
    let i2 ← core.mem.size_of sys.lock.RawLock
    let o ← lift (Usize.checked_mul self.locks i2)
    let cf ← core.option.Option.Insts.CoreOpsTry_traitTry.branch o
    match cf with
    | core.ops.control_flow.ControlFlow.Continue val =>
      let o1 ← lift (Usize.checked_add i1 val)
      let cf1 ← core.option.Option.Insts.CoreOpsTry_traitTry.branch o1
      match cf1 with
      | core.ops.control_flow.ControlFlow.Continue val1 =>
        if self.offset >= val1
        then
          let o2 ← lift (Usize.checked_sub len self.offset)
          let cf2 ← core.option.Option.Insts.CoreOpsTry_traitTry.branch o2
          match cf2 with
          | core.ops.control_flow.ControlFlow.Continue val2 =>
            core.bool.Bool.then_some (self.plan.bytes <= val2) ()
          | core.ops.control_flow.ControlFlow.Break residual =>
            core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual
              Unit residual
        else core.bool.Bool.then_some false ()
      | core.ops.control_flow.ControlFlow.Break residual =>
        core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual
          Unit residual
    | core.ops.control_flow.ControlFlow.Break residual =>
      core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual
        Unit residual

end bpftime_runtime
