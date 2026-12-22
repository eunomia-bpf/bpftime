import InlineHookCore.Verification.Planning

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

private theorem page_power (p : Usize) (okp : layout.valid_page p = ok true)
    : p.val = 2 ^ p.val.log2 := by
  obtain ⟨lo,k,hk,band⟩ := page_mask _ okp
  have nz : p.val ≠ 0 := by omega
  have h : p.val &&& k.val = 0 := by
    change p.bv.toNat &&& k.bv.toNat = 0
    rw [← BitVec.toNat_and p.bv k.bv]
    exact congrArg UScalar.val band
  apply le_antisymm _ (Nat.log2_self_le nz)
  by_contra! gt
  have bit : k.val.testBit p.val.log2 = true :=
    Nat.testBit_of_two_pow_le_and_two_pow_add_one_gt (by omega)
      (lt_trans (by omega : k.val < p.val) Nat.lt_log2_self)
  have clash := congrArg (fun x : Nat => x.testBit p.val.log2) h
  simp [Nat.testBit_and,bit,Nat.testBit_log2 nz] at clash

private theorem page_floor (x m : Usize) (k : Nat) (hm : m.val + 1 = 2^k) :
    (x &&& ~~~m).val = x.val / 2^k * 2^k := by
  have lo : (x.bv &&& m.bv).toNat = x.val % 2^k := by
    rw [BitVec.toNat_and]
    change x.val &&& m.val = _
    rw [show m.val = 2^k - 1 by omega,Nat.and_two_pow_sub_one_eq_mod]
  have diff : x.bv - (x.bv &&& m.bv) = x.bv &&& ~~~m.bv := by
    have eq {w : Nat} (a b : BitVec w) : (a &&& ~~~b) + (a &&& b) = a := by
      rw [BitVec.add_eq_or_of_and_eq_zero]
      · apply BitVec.eq_of_getLsbD_eq
        intro i hi
        simp only [BitVec.getLsbD_or,BitVec.getLsbD_and,BitVec.getLsbD_not,hi,decide_true]
        cases a.getLsbD i <;> cases b.getLsbD i <;> rfl
      · apply BitVec.eq_of_getLsbD_eq
        intro i hi
        simp only [BitVec.getLsbD_and,BitVec.getLsbD_not,BitVec.getLsbD_zero,hi,decide_true]
        cases a.getLsbD i <;> cases b.getLsbD i <;> rfl
    exact (congrArg (fun a => a - (x.bv &&& m.bv)) (eq x.bv m.bv).symm).trans
      (BitVec.add_sub_cancel _ _)
  change (x.bv &&& ~~~m.bv).toNat = _
  rw [← diff,BitVec.toNat_sub_of_le (by
    rw [BitVec.le_def,lo]
    exact Nat.mod_le _ _),lo,Nat.mul_comm]
  have := Nat.mod_add_div x.val (2^k)
  change x.val - _ = _
  omega

def PageCover (atPC n p a b : Nat) : Prop :=
  p ∣ a ∧ p ∣ b ∧ a ≤ atPC ∧ atPC + n ≤ b

-- Inclusion in every other aligned cover also gives uniqueness by antisymmetry.
theorem minimal_pages (pc n p start len : Usize)
    (h : layout.pages pc n p = ok (.Ok (start,len))) :
    PageCover pc.val n.val p.val start.val (start.val + len.val) ∧
    ∀ a b, PageCover pc.val n.val p.val a b →
      a ≤ start.val ∧ start.val + len.val ≤ b := by
  obtain ⟨_,hp,m,r,hm,hr,hs,he⟩ := protection_span _ _ _ _ _ h
  have pos : 0 < p.val := by have := (page_mask _ hp).1; omega
  have floor (x : Usize) : (x &&& ~~~m).val = x.val / p.val * p.val := by
    rw [page_floor x m p.val.log2 (hm.trans (page_power _ hp)),← page_power p hp]
  have startEq := congrArg UScalar.val hs
  rw [floor] at startEq he
  rw [he,startEq]
  constructor
  · refine ⟨dvd_mul_left _ _,dvd_mul_left _ _,Nat.div_mul_le_self _ _,?_⟩
    have := Nat.mod_lt r.val pos
    have eq := Nat.mod_add_div r.val p.val
    rw [Nat.mul_comm] at eq
    omega
  rintro a b ⟨ha,hb,la,lb⟩
  constructor
  · exact (Nat.div_mul_cancel ha).symm.le.trans
      (Nat.mul_le_mul_right _ (Nat.div_le_div_right la))
  · apply le_trans _ (Nat.div_mul_cancel hb).le
    apply Nat.mul_le_mul_right
    apply Nat.le_of_lt_succ
    rw [Nat.div_lt_iff_lt_mul pos,Nat.succ_mul,Nat.div_mul_cancel hb]
    omega

theorem hole_aligned (lo hi pc page addr : Usize) (arm : Bool)
    (h : layout.hole lo hi pc page arm = ok (.Some addr)) :
    page.val ∣ addr.val := by
  simp only [layout.hole,lift,bind_ok] at h
  obtain ⟨b,hb,h⟩ := unbind h
  cases b
  case false => simp at h
  obtain ⟨m,hm,h⟩ := unbind h
  have hsub := value Usize.sub_spec hm
  have mask : m.val + 1 = 2 ^ page.val.log2 := by
    rw [← page_power page hb]
    scalar_tac
  have aligned (x : Usize) : page.val ∣ (x &&& ~~~m).val := by
    rw [page_floor x m _ mask,← page_power page hb]
    exact dvd_mul_left _ _
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨o,_,h⟩ := unbind h
  cases o <;> simp [core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual] at h
  obtain ⟨o,_,h⟩ := unbind h
  cases o <;> simp [core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual] at h
  split at h
  · simp at h
  obtain ⟨x,hx,h⟩ := unbind h
  obtain ⟨y,hy,h⟩ := unbind h
  obtain ⟨b,hr,h⟩ := unbind h
  cases b <;> simp at h
  subst addr
  unfold layout.larger at hx
  unfold layout.smaller at hy
  split at hx <;> split at hy <;> simp only [ok.injEq] at hx hy <;> subst_vars <;> apply aligned

end inline_hook_core
