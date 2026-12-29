import BpftimeRuntime.Extraction.Funs
namespace bpftime_runtime
open shm.lock

theorem probe_scope (ev : shm.handler_manager.Handler) :
    attach.owner.uprobe_pid ev = ok (if (ev.ty = 6 ∨ ev.ty = 7 ∨ ev.ty = 1008 ∨ ev.ty = 1009)
        ∧ 0 < ev.id then ev.id else 0) := by
  simp [attach.owner.uprobe_pid, attach.UPROBE_TYPES, Array.make, Array.to_slice, lift, ok,
    core.slice.Slice.contains, core.cmp.PartialEqI32]
  split <;> simp_all <;> split <;> simp_all <;> intro h; exact False.elim (Int.not_lt.mpr (by assumption) h)

theorem pin_generation (old gen : Nat) (exclusive : Bool) :
    attach.generation_busy old gen exclusive =
      ok (decide (old / 2^32 = gen ∧ (exclusive = false ∨ old % 2^32 ≠ 0))) := by
  cases exclusive <;> simp [attach.generation_busy, Usize.shr, ok, lift, UScalar.cast] <;> split <;> simp_all
  by_cases h : old % 4294967296 = 0 <;> simp [h]

theorem link_fields (fd : Int) (ticket : Nat) (lo : -(2^31) ≤ fd) (hi : fd < 2^31) :
    ffi.link_fits fd ticket = ok true ↔ 0 ≤ fd ∧ fd < 2^16 ∧ ticket < 2^48 := by
  simp [ffi.link_fits, Usize.shl, IScalar.hcast, lift, ok]
  split <;> simp_all
  · constructor
    · intro h; exact ⟨by omega, by omega, h⟩
    · exact fun h => h.2.2
  · intro h h'; omega

theorem valid_buffer_iff (addr len : Nat) :
    helper.valid_buffer addr len = ok true ↔
    len = 0 ∨ (addr ≠ 0 ∧ len < 2^63 ∧ addr + len < 2^64) := by
  simp [helper.valid_buffer, lift, ok, IScalar.hcast, core.num.Isize.MAX,
    U64.checked_add, Usize.checked_add, checked, core.option.Option.is_some]
  by_cases hz : len = 0 <;> simp [hz]
  by_cases ha : addr = 0 <;> simp [ha]
  split <;> simp_all
  · intro _; exact Nat.lt_succ_of_le (by assumption)
  · intro h; exact False.elim (Nat.not_lt.mpr (by assumption) h)

open try_lease_slot.closure.Insts try_lease_slot.closure_1.Insts
theorem lease_cast (i : Nat) (hi : i < 2^31) :
    CoreOpsFunctionFnOnceTupleUsizeI32.call_once () i = ok (Int.ofNat i) := by
  simp [CoreOpsFunctionFnOnceTupleUsizeI32.call_once, UScalar.hcast,
    Nat.mod_eq_of_lt (show i < 4294967296 by omega), show i < 2147483648 by omega]

theorem lease_acquire (tag : Bool) (slot : sys.lock.RawLock) :
    Bool.Insts.CoreOpsFunctionFnOnceTupleShared0RawLockBool.call_once tag slot =
      bpftime_shm_lock_try_acquire slot := rfl

theorem lease_probe (xs : List sys.lock.RawLock) (i : Nat) :
    let b := xs[i]?.any (·.mutex.acquired)
    CoreOpsFunctionFnMutTupleShared2UsizeBool.call_mut xs i = ok (b,xs) ∧
    CoreOpsFunctionFnOnceTupleShared2UsizeBool.call_once xs i = ok b := by
  simp [CoreOpsFunctionFnOnceTupleShared2UsizeBool.call_once,
    CoreOpsFunctionFnMutTupleShared2UsizeBool.call_mut, core.slice.Slice.get,
    core.option.Option.is_some_and, core.option.Option.map_or, ok]
  generalize hx : xs[i]? = x
  cases x <;> exact ⟨rfl, rfl⟩

theorem find_bound (xs : List sys.lock.RawLock) (r : List Nat) :
    ∃ slot rest, core.findStep CoreOpsFunctionFnMutTupleShared2UsizeBool xs r = ok (slot,rest) ∧
      ∀ i, slot = some i → i ∈ r := by
  induction r with
  | nil => exact ⟨none, [], rfl, by simp⟩
  | cons i r ih =>
    rw [core.findStep]
    simp only [CoreOpsFunctionFnMutTupleShared2UsizeBool, (lease_probe xs i).1, ok,
      bind, Option.bind]
    split
    · exact ⟨some i, r, rfl, by simp⟩
    · obtain ⟨slot,rest,h,m⟩ := ih
      exact ⟨slot,rest,h,fun j hj => List.mem_cons_of_mem _ (m j hj)⟩

theorem try_lease_slot_safe (xs : List sys.lock.RawLock) (preferred : Int)
    (bound : xs.length ≤ 2^31) :
    ∃ i : Int, try_lease_slot xs preferred = ok i ∧ (i = -1 ∨ 0 ≤ i ∧ i < xs.length) := by
  let start := IScalar.hcast .Usize (max preferred 0) % xs.length
  let order := List.range' start (xs.length - start) ++ List.range' 0 start
  by_cases e : xs.length = 0
  · exact ⟨-1, by simp [try_lease_slot, Slice.len, Usize.checked_rem, e, lift, ok], .inl rfl⟩
  have lt : start < xs.length := Nat.mod_lt _ (by omega)
  obtain ⟨slot,rest,h,m⟩ := find_bound xs order
  simp only [try_lease_slot, core.cmp.impls.OrdI32.max, Slice.len, Usize.checked_rem,
    e, ite_false, core.iter.traits.iterator.Iterator.chain.default,
    core.iter.adapters.chain.Chain.Insts.CoreIterTraitsIteratorIterator.find, ok, bind, Option.bind,
    Nat.sub_zero]
  unfold order start at h
  rw [h]
  cases slot with
  | none => exact ⟨-1,rfl,.inl rfl⟩
  | some i =>
    have mem := m i rfl
    simp [order, List.mem_range'] at mem
    have ilt : i < xs.length := by
      rcases mem with ⟨j, hj, eq⟩ | hr <;> omega
    exact ⟨Int.ofNat i, lease_cast i (by omega), .inr (by simpa using And.intro (Nat.zero_le i) ilt)⟩

theorem link_round_trip (fd : Int) (ticket : Nat) (lo : -(2^31) ≤ fd) (hi : fd < 2^31)
    (accept : ffi.link_fits fd ticket = ok true) :
    let raw := (ticket <<< 16) ||| fd.toNat
    raw < 2^64 ∧ (raw &&& 65535 : Nat) = fd.toNat ∧ raw >>> 16 = ticket := by
  obtain ⟨nonneg,bound,fit⟩ := (link_fields fd ticket lo hi).mp accept
  have small : fd.toNat < 2^16 := by omega
  refine ⟨Nat.or_lt_two_pow (by rw [Nat.shiftLeft_eq]; omega) (by omega), ?_, ?_⟩
  · change _ &&& (2^16 - 1) = _
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.or_mod_two_pow, Nat.mod_eq_of_lt small,
      Nat.shiftLeft_eq, Nat.mul_mod_left, Nat.zero_or]
  · rw [Nat.shiftRight_or_distrib, Nat.shiftLeft_shiftRight, Nat.shiftRight_eq_div_pow,
      Nat.div_eq_of_lt small, Nat.or_zero]

theorem empty_lease (preferred : Int) : try_lease_slot [] preferred = ok (-1) := by
  simp [try_lease_slot, Slice.len, Usize.checked_rem, lift, ok]

end bpftime_runtime
