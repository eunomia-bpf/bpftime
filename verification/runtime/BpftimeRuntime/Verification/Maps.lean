import BpftimeRuntime.Verification.ProofObligations
import BpftimeRuntime.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_runtime Flat
set_option linter.concreteInstances false

namespace Maps
open map dispatch

theorem family_numbers :
    HASH.val = 1 ∧ ARRAY.val = 2 ∧ LRU_PERCPU_HASH.val = 10 ∧ QUEUE.val = 22 ∧
    BLOOM_FILTER.val = 30 ∧ KERNEL_USER_ARRAY.val = 1002 ∧ DEVICE_MAP.val = 1501 ∧
    MAP_TYPE_MAX.val = 2048 ∧ EXTENSION = MAP_TYPE_MAX := by
  unfold HASH ARRAY LRU_PERCPU_HASH QUEUE BLOOM_FILTER KERNEL_USER_ARRAY DEVICE_MAP EXTENSION MAP_TYPE_MAX
  repeat' constructor

theorem access_flags :
    FD_ACCESS = RDONLY ||| WRONLY ∧ FD_ACCESS.val = 24 ∧ PROG_ACCESS.val = 384 ∧
    NUMA.val = 4 ∧ NO_PREALLOC.val = 1 ∧ NO_COMMON_LRU.val = 2 ∧ ZERO_SEED.val = 64 := by
  unfold FD_ACCESS RDONLY WRONLY PROG_ACCESS NUMA NO_PREALLOC NO_COMMON_LRU ZERO_SEED
  repeat' constructor

theorem conflicting_access (allowed : U64) :
    plan.closure.Insts.CoreOpsFunctionFnTupleU64Bool.call FD_ACCESS allowed = ok true := by
  simp [plan.closure.Insts.CoreOpsFunctionFnTupleU64Bool.call, lift]

theorem default_slots (p) (h : map.MapPlan.Insts.CoreDefaultDefault.default = ok p) :
    p.slots = 0#u32 ∧ p.ncpu = 0#u32 := by
  simp [map.MapPlan.Insts.CoreDefaultDefault.default,core.I32.Insts.CoreDefaultDefault.default,
    core.U32.Insts.CoreDefaultDefault.default,core.U64.Insts.CoreDefaultDefault.default,
    core.Usize.Insts.CoreDefaultDefault.default,core.Bool.Insts.CoreDefaultDefault.default,
    core.U8.Insts.CoreDefaultDefault.default] at h
  subst p
  exact ⟨rfl,rfl⟩

set_option maxHeartbeats 4000000 in
theorem lru_conflict [Platform] [Handles] [Calls] (attr : map.MapAttr) (page id cpus slots n)
    (hc : Calls.bpftime_possible_cpus = ok cpus)
    (hs : Calls.bpftime_vcpu_slot_count = ok slots)
    (hm : Platform.maxSlots (IScalar.hcast .U32 slots) (IScalar.hcast .U32 cpus) = ok n) :
    plan {attr with ty := 10#i32, flags := FD_ACCESS} page id = ok (.Err (-22)#i32) := by
  have neg : -. 22#i64 = ok (-22)#i64 := by rfl
  simp [plan, LRU_PERCPU_HASH, map.MapPlan.Insts.CoreDefaultDefault.default,
    core.I32.Insts.CoreDefaultDefault.default,core.U32.Insts.CoreDefaultDefault.default,
    core.U64.Insts.CoreDefaultDefault.default,core.Usize.Insts.CoreDefaultDefault.default,
    core.Bool.Insts.CoreDefaultDefault.default,core.U8.Insts.CoreDefaultDefault.default,
    lift,hc,hs,hm,conflicting_access,sys.EINVAL,neg]
  split_ifs <;> simp <;> split <;> simp <;> split <;> simp <;> rfl

theorem plain_width (p : map.MapPlan) :
    dispatch.MapPlan.width p 0#u32 = ok (UScalar.cast .Usize p.size) := rfl

theorem hash_needs_no_flat_bytes [Platform] (p : map.MapPlan) (page) :
    dispatch.MapPlan.finish {p with backend := 1#i32} page =
      ok (.Ok {p with backend := 1#i32, bytes := 0#usize}) := by
  simp [dispatch.MapPlan.finish,lift]
  rfl

theorem stride_aligned (size n) (h : stride size = ok n) :
    n.val % 8 = 0 := by
  simp [stride,lift,bpftime_runtime.core.num.Usize.next_multiple_of] at h
  obtain ⟨r, hr, h⟩ := bind_ok_inv h
  have rem := UScalar.rem_spec (UScalar.cast .Usize size) (y := 8#usize) (by simp)
  rw [hr] at rem
  simp at rem
  split at h
  · cases ok_injective h
    simp; omega
  · obtain ⟨d,hd,h⟩ := bind_ok_inv h
    have diff := sub_value hd
    simp at diff
    have sum := UScalar.add_equiv (UScalar.cast .Usize size) d
    rw [h] at sum
    simp at sum
    omega

theorem aligned_size (n : U32) (r : U32) (h : n % 8#u32 = ok r) :
    bpftime_runtime.core.num.U32.is_multiple_of n 8#u32 = ok true ↔ r = 0#u32 := by
  simp [bpftime_runtime.core.num.U32.is_multiple_of,h]
  split <;> simp_all
  contradiction

theorem prog_empty : array.prog_entry (-1)#i32 = ok (-1)#i32 := by
  simp [array.prog_entry,core.num.I32.wrapping_sub]
  rfl

theorem ordinary_size (size cpus threads) :
    value_size 2#i32 size cpus threads = ok (.Ok size) := rfl

open value_size.closure.Insts
theorem conversion_call :
    (CoreOpsFunctionFnOnceTupleU64OptionU32).call_once =
    CoreOpsFunctionFnOnceTupleU64OptionU32.call_once := rfl

theorem conversion_limit (x : U64) (h : x > UScalar.cast .U64 core.num.U32.MAX) :
    CoreOpsFunctionFnOnceTupleU64OptionU32.call_once () x = ok .None := by
  simp [CoreOpsFunctionFnOnceTupleU64OptionU32.call_once,
    core.U32.Insts.CoreConvertTryFromU64TryFromIntError.try_from, lift, core.result.Result.ok] at *
  simp [h]

theorem bloom_rounding [Platform] (entries hashes n)
    (h : bloom_filter.bits_needed entries hashes = ok n) :
    ∃ q cap sz, 1#u64 <<< 31#i32 = ok cap ∧ Platform.clamp q 64#u64 cap = ok sz ∧
      Platform.nextPower sz = ok n := by
  unfold bloom_filter.bits_needed at h
  iterate 5 step_ok h
  obtain ⟨_,hc,h⟩ := bind_ok_inv h
  obtain ⟨_,hs,h⟩ := bind_ok_inv h
  exact ⟨_,_,_,hc,hs,h⟩

open shm.segment.bit.closure.Insts
theorem bit_is_binary (index byte n)
    (h : CoreOpsFunctionFnOnceTupleShared1U8Usize.call_once index byte = ok n) : n.val ≤ 1 := by
  unfold CoreOpsFunctionFnOnceTupleShared1U8Usize.call_once at h
  iterate 3 step_ok h
  simp [lift] at h
  subst n
  rw [UScalar.cast_val_eq, UScalar.val_and]
  exact le_trans (Nat.mod_le _ _) Nat.and_le_right

theorem bit_missing (data index q) (h : index / 8#usize = ok q)
    (hg : core.slice.Slice.get (core.Usize.Insts.CoreSliceIndexSliceIndexSliceT U8) data q = ok .None) :
    shm.segment.bit data index = ok 0#usize := by
  simp [shm.segment.bit,h,hg,core.option.Option.map_or]

theorem sample_record (layout size sample) (h : perf.sample layout size = ok sample) :
    ∃ payload, sample = ((perf.PERF_RECORD_SAMPLE,0#u16,size),payload) := by
  unfold perf.sample at h
  iterate 4 step_ok h
  exact ⟨_,(ok_injective h).symm⟩

theorem lost_record (size count) :
    perf.lost size count = ok ((perf.PERF_RECORD_LOST,0#u16,size),0#u64,count,0#u64) := rfl

theorem combine_zero (value) :
    stack_trace.combine 0#u64 value = core.num.U64.wrapping_add value 11400714819323198485#u64 := by
  have a : 0#u64 <<< 6#i32 = ok 0#u64 := by rfl
  have b : 0#u64 >>> 2#i32 = ok 0#u64 := by rfl
  have z (x : U64) : Aeneas.Std.U64.wrapping_add x 0#u64 = x := by
    cases x
    simp [Aeneas.Std.U64.wrapping_add,UScalar.wrapping_add]
  simp [stack_trace.combine,a,b,core.num.U64.wrapping_add,rust_primitives.arithmetic.wrapping_add_u64,z]
  apply UScalar.eq_of_val_eq
  rw [UScalar.val_xor]
  exact Nat.zero_xor _

theorem zero_pid (tid) : helper.pair 0#u32 tid = ok (UScalar.cast .U64 tid) := by
  have z : UScalar.cast .U64 0#u32 <<< 32#i32 = ok 0#u64 := by rfl
  simp [helper.pair,core.U64.Insts.CoreConvertFromU32.from,z]

theorem invalid_descriptor (x e)
    (h : core.I32.Insts.CoreConvertTryFromU64TryFromIntError.try_from x = ok (.Err e)) :
    helper.algorithms.map_fd x = ok (-1)#i32 := by
  simp [helper.algorithms.map_fd,h,core.result.Result.unwrap_or]

end Maps
