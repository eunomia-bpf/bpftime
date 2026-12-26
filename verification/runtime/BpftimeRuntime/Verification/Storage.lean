import BpftimeRuntime.Extraction.Funs
import BpftimeRuntime.Verification.ProofObligations
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_runtime Flat
set_option linter.concreteInstances false

namespace Storage
open shm

theorem api_codes :
    btf.ITER_TASK.val = 20 ∧ sys.EBADF.val = 9 ∧ sys.EINVAL.val = 22 ∧
    sys.ENOTSUP.val = 95 ∧ sys.ENAMETOOLONG.val = 36 ∧ sys.EBUSY.val = 16 ∧
    sys.E2BIG.val = 7 ∧ sys.ENOSPC.val = 28 ∧ sys.EOPNOTSUPP.val = 95 := by
  unfold btf.ITER_TASK sys.EBADF sys.EINVAL sys.ENOTSUP sys.ENAMETOOLONG sys.EBUSY
    sys.E2BIG sys.ENOSPC sys.EOPNOTSUPP
  repeat' constructor

theorem generation_mask :
    handler_manager.STATE.val = 7 ∧ handler_manager.GENERATION = ok 4294967288#u64 := by
  unfold handler_manager.GENERATION handler_manager.STATE core.num.U32.MAX
  exact ⟨rfl,by simp [lift]; rfl⟩

theorem hash_masks :
    hash.BANK = ok 256#u32 ∧ hash.GENERATION = ok 512#u32 ∧
    hash.TOUCHED = ok 2147483648#u32 ∧ hash.STRIPES.val = 64 ∧
    map.ringbuf.DISCARD = ok 1073741824#u32 := by
  have b : hash.BANK = ok 256#u32 := by unfold hash.BANK; rfl
  unfold hash.GENERATION hash.TOUCHED hash.STRIPES map.ringbuf.DISCARD
  exact ⟨b, by rw [b]; simp; rfl, rfl,rfl,rfl⟩

theorem record_low (i off word) (h : hash.record i off = ok word) :
    (UScalar.cast .U64 off).val ≤ word.val := by
  unfold hash.record at h
  iterate 3 step_ok h
  simp [lift] at h
  subst word
  rw [UScalar.val_or]
  exact Nat.right_le_or

theorem same_stripe (state a b) (h : a % hash.STRIPES = (b % hash.STRIPES : RustM Usize)) :
    hash.Slot.next_tag state a = hash.Slot.next_tag state b := by
  unfold hash.Slot.next_tag
  rw [h]

theorem mix_final (x v) (h : sys.os.mix x = ok v) :
    ∃ w s : U64, w >>> 31#i32 = ok s ∧ v = w ^^^ s := by
  unfold sys.os.mix at h
  iterate 5 step_ok h
  obtain ⟨w,_,h⟩ := bind_ok_inv h
  obtain ⟨s,hs,h⟩ := bind_ok_inv h
  exact ⟨w,s,hs,(ok_injective h).symm⟩

theorem layout_steps (header word entry n size : Usize)
    (h : segment.layout (ok header) (ok word) (ok entry) n = ok size) :
    ∃ stride payload : Usize, word + entry = ok stride ∧ n * stride = ok payload ∧
      header + payload = ok size := by
  simp [segment.layout] at h
  obtain ⟨_,ha,h⟩ := bind_ok_inv h
  obtain ⟨_,hm,h⟩ := bind_ok_inv h
  exact ⟨_,_,ha,hm,h⟩

variable [Platform]

theorem query_positions (tail head cap t) (ht : Platform.load tail Platform.acquire = ok t) :
    ring.query tail head cap 1#u64 = ok (UScalar.cast .U64 cap) ∧
    ring.query tail head cap 2#u64 = ok t ∧
    ring.query tail head cap 3#u64 = Platform.load head Platform.acquire := by
  simp [ring.query,ht]
  exact ⟨rfl,rfl,rfl⟩

theorem query_available (tail head cap t h) (ht : Platform.load tail Platform.acquire = ok t)
    (hh : Platform.load head Platform.acquire = ok h) :
    ring.query tail head cap 0#u64 = core.num.U64.wrapping_sub h t := by
  simp [ring.query,ht,hh]
  rfl

theorem query_unknown (tail head cap f t) (ht : Platform.load tail Platform.acquire = ok t)
    (hf : 3 < f.val) : ring.query tail head cap f = ok 0#u64 := by
  simp [ring.query,ht]
  split <;> first | rfl | contradiction

theorem charge_skip (cell prev) (hs : lock.SHM_TRYLOCK_SKIPS = ok cell)
    (hf : Platform.fetchAdd cell 1#u64 Platform.relaxed = ok prev) :
    lock.skipped = ok () := by simp [lock.skipped,hs,hf]

variable [Handles] [Calls]

theorem lock_attempts (m) :
    lock.DEFAULT_TRYLOCK_ATTEMPTS.val = 16 ∧
    lock.RawLock.acquire m = lock.RawLock.acquire_with_retries m 16#u8 := by
  unfold lock.RawLock.acquire lock.DEFAULT_TRYLOCK_ATTEMPTS
  exact ⟨rfl,rfl⟩

theorem contention (m) :
    lock.RawLock.acquire_with_retries m 0#u8 = Calls.retry m 1#u8 .None := by
  simp [lock.RawLock.acquire_with_retries]

omit [Handles] [Calls] in
theorem bucket_bound (v : sys.shm.View hash.Map) (key n)
    (h : hash.ViewAMap.bucket_index v key = ok n) :
    n.val < (UScalar.cast .Usize v.1.num_buckets).val := by
  rcases v with ⟨m,ptr,len⟩
  unfold hash.ViewAMap.bucket_index at h
  simp [sys.shm.View.Insts.CoreOpsDerefDeref.deref,lift] at h
  obtain ⟨mask,hm,h⟩ := bind_ok_inv h
  cases ok_injective h
  have bound := sub_value hm
  rw [UScalar.val_and,← bound]
  simpa using Nat.lt_succ_of_le (Nat.and_le_right (n := (UScalar.cast .Usize key).val) (m := mask.val))

omit [Handles] [Calls] in
theorem slot_location (v : sys.shm.View hash.Map) (index delta)
    (hm : UScalar.cast .Usize index * v.1.elem_stride = ok delta) :
    hash.ViewAMap.slot_offset v index = v.1.slots_offset + delta := by
  rcases v with ⟨m,ptr,len⟩
  dsimp at hm
  simp [hash.ViewAMap.slot_offset,sys.shm.View.Insts.CoreOpsDerefDeref.deref,lift,hm]

omit [Handles] [Calls] in
theorem clear_touch (s : hash.Slot) (v) (h : Platform.load s.state Platform.acquire = ok v) :
    hash.Slot.load s = ok (v &&& ~~~2147483648#u32) ∧
    hash.Slot.store s v = Platform.store s.state (v &&& ~~~2147483648#u32) Platform.release := by
  have ht : hash.TOUCHED = ok 2147483648#u32 := by unfold hash.TOUCHED; rfl
  simp [hash.Slot.load,hash.Slot.store,ht,h,lift]

omit [Handles] [Calls] in
theorem power_fallback (n half limit) (hn : Platform.checkedPower n = ok .None)
    (hh : core.num.Usize.MAX / 2#usize = ok half) (hl : half + 1#usize = ok limit) :
    hash.next_pow2 n = ok limit := by
  simp [hash.next_pow2,hn,hh,hl,core.option.Option.unwrap_or]

omit [Platform] [Handles] [Calls] in
theorem release_cancelled {C : Type} (f : core.ops.function.FnOnce C I32 Unit) (idx c) :
    perf.finish f idx (-125)#i32 c = ok (-16)#i32 := by
  have cancel : -. sys.ECANCELED = ok (-125)#i32 := by unfold sys.ECANCELED; rfl
  have busy : -. sys.EBUSY = ok (-16)#i64 := by unfold sys.EBUSY; rfl
  simp [perf.finish,cancel,busy]
  rfl

omit [Platform] [Handles] [Calls] in
theorem task_layout : btf.FSBASE.val = 16 ∧ btf.TP_VALUE.val = 24 := by
  unfold btf.FSBASE btf.TP_VALUE
  simp

omit [Platform] [Handles] [Calls] in
theorem default_limits (c) (h : config.RuntimeConfig.Insts.CoreDefaultDefault.default = ok c) :
    c.jit_enabled = true ∧ c.probe_read_window_bytes = 512#u32 ∧ c.shm_memory_size = 50#i32 := by
  unfold config.RuntimeConfig.Insts.CoreDefaultDefault.default at h
  iterate 3 step_ok h
  cases ok_injective h
  exact ⟨rfl,rfl,rfl⟩

theorem overrides_preserve_limits (vm log c) (h : config.defaults vm log = ok c) :
    c.jit_enabled = true ∧ c.probe_read_window_bytes = 512#u32 ∧ c.shm_memory_size = 50#i32 := by
  unfold config.defaults at h
  obtain ⟨base,hb,h⟩ := bind_ok_inv h
  iterate 4 obtain ⟨⟨_,_⟩,_,h⟩ := bind_ok_inv h
  cases ok_injective h
  exact default_limits base hb

open pid_set.remove.closure.Insts
omit [Handles] [Calls] in
theorem keep_other_pid (pid slot old removed) (hl : Platform.load slot Platform.acquire = ok old)
    (hne : old ≠ pid) :
    CoreOpsFunctionFnMutPairBoolShared1AtomicI32Align4I32Bool.call_mut pid (removed,slot) =
      ok (removed,pid) ∧
    CoreOpsFunctionFnOncePairBoolShared1AtomicI32Align4I32Bool.call_once pid (removed,slot) =
      ok removed ∧
    (CoreOpsFunctionFnOncePairBoolShared1AtomicI32Align4I32Bool).call_once pid (removed,slot) =
      ok removed := by
  simp [CoreOpsFunctionFnOncePairBoolShared1AtomicI32Align4I32Bool.call_once,
    CoreOpsFunctionFnMutPairBoolShared1AtomicI32Align4I32Bool.call_mut,hl,hne]

omit [Handles] [Calls] in
theorem remove_initial (slots pid iter) (hi : core.slice.Slice.iter slots = ok iter) :
    pid_set.remove slots pid =
      Platform.fold CoreOpsFunctionFnMutPairBoolShared1AtomicI32Align4I32Bool iter false pid := by
  simp [pid_set.remove,hi]

theorem reject_nonpositive (slots pid) (hp : pid.val ≤ 0) :
    pid_set.add slots pid = ok false := by simp [pid_set.add,hp]

theorem add_first (slots pid) (hp : pid.val > 0) (hi : Calls.insert slots pid = ok true) :
    pid_set.add slots pid = ok true := by simp [pid_set.add,not_le.mpr hp,hi]

theorem scan_finished (iter rest)
    (hn : core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.next iter =
      ok (.None,rest)) :
    pid_set.add_loop.body iter = ok (.done ()) := by simp [pid_set.add_loop.body,hn]

theorem full_scan (slots pid iter) (hp : pid.val > 0)
    (hi : Calls.insert slots pid = ok false)
    (ht : core.SharedASlice.Insts.CoreIterTraitsCollectIntoIteratorSharedATIter.into_iter slots = ok iter) :
    pid_set.add slots pid = (do pid_set.add_loop iter; Calls.insert slots pid) := by
  simp [pid_set.add,not_le.mpr hp,hi,ht]

set_option maxRecDepth 4096 in
omit [Platform] [Handles] [Calls] in
theorem cursor_slots : ring.SLOTS.val = 128 ∧ ring.SHIFT = ok 4#u32 := by
  unfold ring.SHIFT ring.SLOTS core.num.Usize.trailing_zeros
  constructor
  · rfl
  · simp [UScalar.cast]
    rcases System.Platform.numBits_eq with h|h <;> rw [h] <;> rfl

omit [Platform] [Handles] [Calls] in
theorem position_aligned (cursor pos) (h : ring.position cursor = ok pos) : pos.val % 8 = 0 := by
  unfold ring.position at h
  iterate 2 step_ok h
  simp [lift] at h
  subst pos
  rw [UScalar.val_and, show (8 : Nat) = 2^3 by rfl, ← Nat.and_two_pow_sub_one_eq_mod, Nat.and_assoc]
  change _ &&& 0 = 0
  simp

end Storage
