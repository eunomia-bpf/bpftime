import BpftimeRuntime.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
open bpftime_runtime

namespace Flat
open shm.ring

theorem sub_value {ty} {x y z : UScalar ty} (h : x - y = ok z) :
    z.val + y.val = x.val := by
  change UScalar.sub x y = _ at h
  unfold UScalar.sub at h
  split at h
  · simp at h
  · obtain rfl := ok_injective h
    have := x.hBounds
    simp only [UScalar.val, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by unfold UScalar.val at *; omega)]
    unfold UScalar.val at *
    omega

private theorem sub_ok {ty} {x y : UScalar ty} (le : y.val ≤ x.val) :
    ∃ z, x - y = ok z ∧ z.val + y.val = x.val := by
  have h : x - y = ok (⟨BitVec.ofNat _ (x.val - y.val)⟩ : UScalar ty) := by
    change UScalar.sub x y = _
    rw [UScalar.sub, ite_eq_right (Nat.not_lt.mpr le)]
  exact ⟨_, h, sub_value h⟩

theorem add_value {ty} {x y z : UScalar ty}
    (h : (do let (v,b) ← ok (x.overflowing_add y)
             if b then ok core.option.Option.None else ok (core.option.Option.Some v)) = ok (.Some z)) :
    z.val = x.val + y.val := by
  have spec := UScalar.overflowing_add_eq x y
  dsimp only at spec
  simp [UScalar.overflowing_add] at h spec
  split at spec <;> grind

theorem sub_checked {ty} {x y z : UScalar ty}
    (h : (do let (v,b) ← ok (uoverflowing_sub x y)
             if b then ok core.option.Option.None else ok (core.option.Option.Some v)) = ok (.Some z)) :
    z.val + y.val = x.val := by
  simp [uoverflowing_sub] at h
  split at h
  · simp at h
  · simp at h
    subst z
    simp only [UScalar.val, BitVec.toNat_sub]
    have := x.hBounds
    have := y.hBounds
    unfold UScalar.val at *
    rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    omega

theorem multiple_bounds {n a out : Usize}
    (h : bpftime_runtime.core.num.Usize.checked_next_multiple_of n a = ok (.Some out)) :
    n.val ≤ out.val ∧ out.val < n.val + a.val ∧ out.val % a.val = 0 := by
  unfold bpftime_runtime.core.num.Usize.checked_next_multiple_of
    core.num.Usize.checked_rem at h
  split at h
  · simp at h
  rename_i nz
  have pos : a.val ≠ 0 := by
    intro z
    exact nz (UScalar.eq_of_val_eq (by simpa using z))
  obtain ⟨o, ho, h⟩ := bind_ok_inv h
  obtain ⟨r, hr, ho⟩ := bind_ok_inv ho
  cases ok_injective ho
  have rem := UScalar.rem_spec n pos
  rw [hr] at rem
  simp at rem
  have lt := Nat.mod_lt n.val (Nat.pos_of_ne_zero pos)
  simp at h
  split at h
  · simp at h
    subst out
    omega
  · obtain ⟨d, hd, h⟩ := bind_ok_inv h
    have diff := sub_value hd
    have sum := add_value (x := n) (y := d) h
    have ne : r.val ≠ 0 := by assumption
    refine ⟨by omega, by omega, ?_⟩
    rw [sum, Nat.add_mod, show n.val % a.val + d.val % a.val = a.val by
      rw [Nat.mod_eq_of_lt (show d.val < a.val by omega)]; omega, Nat.mod_self]

theorem align_bounds {n a out : Usize} (h : sys.align_up n a = ok (.Some out)) :
    n.val ≤ out.val ∧ out.val < n.val + a.val ∧ out.val % a.val = 0 :=
  multiple_bounds h

theorem contains_iff (base len addr size : Usize) :
    helper.contains base len addr size = ok true ↔
      base.val ≤ addr.val ∧ addr.val + size.val ≤ base.val + len.val := by
  simp [helper.contains]
  split
  · rename_i ge
    split
    · rename_i le
      obtain ⟨_, ha, va⟩ := sub_ok (x := addr) (y := base) ge
      obtain ⟨_, hl, vl⟩ := sub_ok (x := len) (y := size) le
      simp [ha, hl]
      omega
    · simp; omega
  · simp; omega

theorem buffer_end {addr len : U64} (h : helper.valid_buffer addr len = ok true) :
    addr.val + len.val < 2^64 := by
  simp [helper.valid_buffer, lift] at h
  by_cases empty : len.val = 0
  · have := addr.hBounds
    simp only [UScalarTy.numBits] at this
    omega
  specialize h empty
  split at h <;> [simp at h; skip]
  split at h <;> [skip; simp at h]
  obtain ⟨r, hr, h⟩ := bind_ok_inv h
  cases r with
  | none => simp [core.option.Option.is_some] at h
  | some v =>
    rw [← add_value (x := addr) (y := len) hr]
    exact v.hBounds

theorem gpu_types (t : I32) :
    map.dispatch.is_gpu t = ok true ↔
    (1501 ≤ t.val ∧ t.val ≤ 1504) ∨ (1512 ≤ t.val ∧ t.val ≤ 1513) ∨ t.val = 1527 := by
  simp [map.dispatch.is_gpu]
  split_ifs <;> try simp
  all_goals first | omega | split <;> simp_all
  all_goals first | exact Or.inr (Or.inr rfl) | assumption

private theorem then_some (b : Bool) (cap : Usize) :
    bpftime_runtime.core.bool.Bool.then_some b cap =
      if b then ok (.Some cap) else ok .None := by
  cases b <;> simp [bpftime_runtime.core.bool.Bool.then_some]

theorem ring_capacity {cap r : Usize} (h : Ring.new cap = ok (.Some r)) :
    r = cap ∧ 0 < cap.val ∧ cap.val &&& (cap.val - 1) = 0 := by
  simp [Ring.new, core.num.Usize.is_power_of_two, lift, then_some] at h
  split at h
  · simp at h
  · simp at h
    obtain ⟨m, hm, h⟩ := bind_ok_inv h
    have eq := sub_value hm
    simp at eq h
    split at h <;> simp_all
    rename_i zero
    have mask := congrArg UScalar.val zero
    simp [UScalar.val_and] at mask
    rw [show r.val - 1 = m.val by omega, mask]
    omega

theorem span_bounds {cap off left : Usize} {pos : U64}
    (h : Ring.span cap pos = ok (off, left)) :
    off.val < cap.val ∧ off.val + left.val = cap.val := by
  simp [Ring.span,lift] at h
  obtain ⟨mask, hm, h⟩ := bind_ok_inv h
  obtain ⟨_, hl, h⟩ := bind_ok_inv h
  cases ok_injective h
  have eq := sub_value hm
  simp at eq
  constructor
  · rw [UScalar.val_and]
    exact lt_of_le_of_lt Nat.and_le_right (by omega)
  · have := sub_value hl
    omega

theorem record_bounds {header bytes len : Usize}
    (h : Ring.record_size header bytes = ok (.Some len)) :
    header.val + bytes.val ≤ len.val ∧ len.val < header.val + bytes.val + 8 ∧ len.val % 8 = 0 := by
  unfold Ring.record_size at h
  obtain ⟨o, ho, h⟩ := bind_ok_inv h
  cases o with
  | none => simp [core.option.Option.Insts.CoreOpsTry_traitTry.branch,
      core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
      core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual,
      core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual] at h
  | some v =>
    have hv := add_value (x := header) (y := bytes) ho
    simp [core.option.Option.Insts.CoreOpsTry_traitTry.branch,
      core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch] at h
    have ha := align_bounds h
    simpa [hv] using ha

theorem ringbuf_bounds {bytes len : Usize}
    (h : map.ringbuf.record_size bytes = ok (.Ok len)) :
    map.ringbuf.HEADER.val + bytes.val ≤ len.val ∧ len.val % 8 = 0 := by
  unfold map.ringbuf.record_size at h
  obtain ⟨d, _, h⟩ := bind_ok_inv h
  simp [lift] at h
  split at h
  · step_ok h
    simp at h
  · obtain ⟨o, ho, h⟩ := bind_ok_inv h
    step_ok h
    cases o with
    | none => simp [core.option.Option.ok_or] at h
    | some v =>
      simp [core.option.Option.ok_or] at h
      subst v
      have r := record_bounds ho
      exact ⟨r.1, r.2.2⟩

theorem cast64 (x : Usize) : (UScalar.cast .U64 x).val = x.val := by
  rw [UScalar.cast_val_eq, Nat.mod_eq_of_lt]
  have b := x.hBounds
  simp only [UScalarTy.numBits] at b ⊢
  rcases System.Platform.numBits_eq with h | h <;> rw [h] at b <;> omega

-- The caller includes any padding in size. Both producer modes share the
-- same overflow check, cursor ordering and capacity test.
set_option maxHeartbeats 1200000 in
theorem end_result (cap size slack : Usize) (head tail : U64) (hs : slack.val ≤ cap.val) :
    let result := Ring.end cap head tail size slack
    if head.val + size.val ≥ 2^64 ∨ head.val < tail.val then result = ok (.Err (-22)#i64)
    else if head.val + size.val - tail.val > cap.val - slack.val then result = ok (.Err (-28)#i64)
    else ∃ r, result = ok (.Ok r) ∧ r.val = head.val + size.val := by
  obtain ⟨limit,hl,vl⟩ := sub_ok hs
  have invalid : -. sys.EINVAL = ok (-22)#i64 := by unfold sys.EINVAL; rfl
  have space : -. sys.ENOSPC = ok (-28)#i64 := by unfold sys.ENOSPC; rfl
  have add := UScalar.overflowing_add_eq head (UScalar.cast .U64 size)
  simp only [cast64, UScalar.max, UScalarTy.numBits] at add
  generalize e : UScalar.overflowing_add head (UScalar.cast .U64 size) = pair at add
  obtain ⟨v,b⟩ := pair
  dsimp only at add
  simp [Ring.end,lift,invalid,space,core.num.U64.checked_add,core.num.U64.overflowing_add,
    rust_primitives.arithmetic.overflowing_add_u64,e,core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry_traitTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultNeverE.from_residual,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from]
  split at add
  · simp [add.2]; omega
  · simp [add.2]
    split
    · simp_all; intro; omega
    · obtain ⟨used,hu,vu⟩ := sub_ok (x := v) (y := tail) (by omega)
      simp [hu,hl]
      split_ifs <;> simp_all <;> omega

theorem split_result (cap size : Usize) (head tail : U64) (pos : 0 < cap.val) :
    let result := Ring.end cap head tail size 1#usize
    if head.val + size.val ≥ 2^64 ∨ head.val < tail.val then result = ok (.Err (-22)#i64)
    else if head.val + size.val - tail.val > cap.val - 1 then result = ok (.Err (-28)#i64)
    else ∃ r, result = ok (.Ok r) ∧ r.val = head.val + size.val :=
  end_result cap size 1#usize head tail (by simp; omega)

theorem reserve_bounds {cap size slack : Usize} {head tail r : U64}
    (hs : slack.val ≤ cap.val) (h : Ring.end cap head tail size slack = ok (.Ok r)) :
    tail.val ≤ head.val ∧ r.val = head.val + size.val ∧ r.val + slack.val ≤ tail.val + cap.val ∧
    head.val + size.val < 2^64 := by
  have spec := end_result cap size slack head tail hs
  simp [h] at spec
  omega

theorem split_bounds {cap size : Usize} {head tail r : U64}
    (pos : 0 < cap.val) (h : Ring.end cap head tail size 1#usize = ok (.Ok r)) :
    size.val < cap.val ∧ head.val - tail.val ≤ cap.val - 1 - size.val ∧
    r.val = head.val + size.val ∧ head.val + size.val < 2^64 := by
  have := reserve_bounds (by simp; omega) h
  simp at this
  omega

-- Each caller supplies its observed tail. No bound on the sequence length.
theorem cursor_progress (cap : Usize) (head tail : Nat → U64)
    (size slack : Nat → Usize) (n : Nat)
    (steps : ∀ i < n, (slack i).val ≤ cap.val ∧
      Ring.end cap (head i) (tail i) (size i) (slack i) = ok (.Ok (head (i + 1)))) :
    (head n).val = (head 0).val + ((List.range n).map fun i => (size i).val).sum := by
  induction n with
  | zero => simp
  | succ n ih =>
    specialize ih (fun i hi => steps i (by omega))
    obtain ⟨hs,h⟩ := steps n (by omega)
    have := reserve_bounds hs h
    rw [List.range_succ, List.map_append, List.sum_append]
    simp only [List.map_singleton, List.sum_singleton]
    omega

theorem generation_clear {word gen : U64}
    (h : shm.handler_manager.next word = ok gen) :
    gen.val % 8 = 0 ∧ gen.val < 2^32 := by
  unfold shm.handler_manager.next at h
  step_ok h
  obtain ⟨v, _, h⟩ := bind_ok_inv h
  simp [shm.handler_manager.GENERATION, shm.handler_manager.STATE, lift] at h
  subst gen
  rw [UScalar.val_and, UScalar.val_and, core.num.U32.MAX]
  change (v.val &&& 4294967288) % 8 = 0 ∧ (v.val &&& 4294967288) < 2^32
  constructor
  · rw [show (8 : Nat) = 2^3 by rfl, ← Nat.and_two_pow_sub_one_eq_mod, Nat.and_assoc]
    change v.val &&& 0 = 0
    simp
  · exact lt_of_le_of_lt Nat.and_le_right (by omega)

theorem registration (safe : Bool) :
    prog.audit.registered safe = ok (if safe then 3#u8 else 1#u8) := by
  have zero : 0#u8 * 2#u8 = ok 0#u8 := by rfl
  have two : 1#u8 * 2#u8 = ok 2#u8 := by rfl
  cases safe <;> simp [prog.audit.registered, prog.audit.SIGNAL_SAFE, prog.audit.REGISTERED,
    core.U8.Insts.CoreConvertFromBool.from, zero, two]
  rfl

theorem logger_limit {n : Usize} (h : logger.MAX = ok n) : n.val + 16 = shm.ring.STRIDE.val := by
  unfold logger.MAX at h
  simpa using sub_value h
end Flat
