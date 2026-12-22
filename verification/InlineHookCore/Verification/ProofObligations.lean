import InlineHookCore.Extraction
namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 2000000

theorem unbind {α β : Type} {m : RustM α} {f : α → RustM β} {y : β}
    (h : (m >>= f) = ok y) : ∃ x, m = ok x ∧ f x = ok y := by
  cases m using RustM.cases <;> simp_all

theorem value {α : Type} {m : RustM α} {x : α} {p q r}
    (s : WP.partialSpec m p q r) (h : m = ok x) : p x := by
  rwa [h, WP.partialSpec_ok] at s

theorem negation (x y : I128) (h : (-. x) = ok y) : y.val = -x.val := by
  change IScalar.tryMk .I128 (-x.val) = ok y at h
  have hs := IScalar.tryMkOpt_eq .I128 (-x.val)
  unfold IScalar.tryMk at h
  cases he : IScalar.tryMkOpt .I128 (-x.val) <;> simp [he, RustM.ofOption] at hs h
  subst y
  exact hs.1

theorem address (x : U64) : (UScalar.hcast .I128 x).val = x.val := by
  rw [UScalar.hcast_val_eq]
  have hx : x.val < 2^64 := x.hmax
  change Int.bmod _ (2^128) = _
  apply Int.bmod_eq_of_le <;> norm_num
  omega

theorem power (i : U32) (v : I128) (hi : i.val < 64)
    (h : (1#i128 <<< i) = ok v) : v.val = (2:ℤ) ^ i.val := by
  have hp := (value (IScalar.ShiftLeft_spec 1#i128 i) h).1
  change v.val = Int.bmod ((1:ℤ) <<< i.val) (2^128) at hp
  rw [Int.shiftLeft_eq, one_mul] at hp
  rw [hp]
  have hle : (2:ℤ)^i.val ≤ 2^63 := by exact pow_le_pow_right₀ (by decide) (by omega)
  have hpos : 0 < (2:ℤ)^i.val := by positivity
  apply Int.bmod_eq_of_le <;> norm_num <;> omega

theorem delta_sound (target next : U64) (bits : U32) (d : I64)
    (h : delta target next bits = ok (.Ok d)) :
    1 ≤ bits.val ∧ bits.val ≤ 64 ∧
    -(2:ℤ)^(bits.val-1) ≤ d.val ∧ d.val < 2^(bits.val-1) ∧
    (next.val : ℤ) + d.val = target.val := by
  unfold delta at h
  split at h
  · simp at h
  split at h
  · simp at h
  rename_i _ width
  have hi : bits.val ≤ 64 := by
    apply (UScalar.le_equiv bits 64#u32).mp
    exact le_of_not_gt width
  simp only [lift, bind_ok] at h
  obtain ⟨diff, hd, h⟩ := unbind h
  have hd' := value I128.sub_spec hd
  rw [address, address] at hd'
  obtain ⟨shift, hs, h⟩ := unbind h
  have hs' := value U32.sub_spec hs
  change shift.val = bits.val - 1 ∧ 1 ≤ bits.val at hs'
  obtain ⟨lim, hl, h⟩ := unbind h
  have hl' := power shift lim (by omega) hl
  rw [hs'.1] at hl'
  obtain ⟨lo, hn, h⟩ := unbind h
  have hn' := negation lim lo hn
  split at h
  · simp at h
  rename_i low
  rw [hl, bind_ok] at h
  split at h
  · simp at h
  rename_i high
  have low' := (IScalar.le_equiv lo diff).mp (le_of_not_gt low)
  have high' := (IScalar.lt_equiv diff lim).mp (lt_of_not_ge high)
  simp only [ok.injEq, core.result.Result.Ok.injEq] at h
  subst d
  have bound : (2:ℤ)^(bits.val-1) ≤ 2^63 := pow_le_pow_right₀ (by decide) (by omega)
  rw [IScalar.cast_val_eq]
  change 1 ≤ _ ∧ _ ∧ _ ≤ diff.val.bmod (2^64) ∧ _ ∧ _
  have exactCast : diff.val.bmod (2^64) = diff.val := by
    apply Int.bmod_eq_of_le <;> norm_num <;> omega
  simp only [show min IScalarTy.I64.numBits IScalarTy.I128.numBits = 64 from rfl, exactCast]
  omega

theorem reclaim_iff (s : lifecycle.State) (q : Bool) (n : Usize) :
    lifecycle.transition s (.Reclaim q n) = ok (.Ok .Reclaimed) ↔
      s = .Disabled ∧ q = true ∧ n = 0#usize := by
  cases s <;> cases q <;> simp [lifecycle.transition]
  split <;> simp_all
  scalar_tac

theorem validated_target (actual expected next : U64)
    (h : validator.check_target actual expected next = ok (.Ok ())) :
    actual = expected ∧ ∃ d : I64, -(2:ℤ)^31 ≤ d.val ∧ d.val < 2^31 ∧
      (next.val : ℤ) + d.val = expected.val := by
  unfold validator.check_target at h
  split at h
  · simp at h
  rename_i eq
  refine ⟨by exact UScalar.eq_of_val_eq (by simpa using eq), ?_⟩
  obtain ⟨r, hr, h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.is_err] at h
  | Ok d => exact ⟨d, (delta_sound _ _ _ _ hr).2.2⟩

theorem arm_validated (old new : U32) (pc dst : U64)
    (h : aarch64.validate old new pc dst = ok (.Ok ())) :
    (pc ||| dst) &&& 3#u64 = 0#u64 ∧
    aarch64.target old pc = aarch64.target new dst ∧
    ∃ mask : U32, (old &&& ~~~mask) = (new &&& ~~~mask) ∧
      ((old &&& 520093696#u32) = 268435456#u32 → mask = 1627389920#u32) ∧
      ((old &&& 520093696#u32) ≠ 268435456#u32 →
        (aarch64.class old = ok .None → mask = 0#u32) ∧
        ∀ m s b a, aarch64.class old = ok (.Some (m,s,b,a)) → mask = m) := by
  simp only [aarch64.validate, lift, bind_ok] at h
  split at h
  · simp at h
  rename_i ha
  split at h
  · simp at h
  split at h
  · simp at h
  obtain ⟨mask, hm, h⟩ := unbind h
  split at h
  · simp at h
  rename_i he
  refine ⟨by exact UScalar.eq_of_val_eq (by simpa using ha), ?_, mask, by exact UScalar.eq_of_val_eq (by simpa using he), ?_, ?_⟩
  · obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨y,hy,h⟩ := unbind h
    rw [hx,hy]
    cases x <;> cases y <;> simp [core.cmp.PartialEq.ne.default,
      core.option.Option.Insts.CoreCmpPartialEqOption.eq,
      core.U64.Insts.CoreCmpPartialEqU64] at h ⊢
    exact UScalar.eq_of_val_eq h
  · intro adr
    simpa [adr] using hm.symm
  · intro other
    rw [ite_eq_right other] at hm
    constructor
    · intro hc
      rw [hc] at hm
      simpa only [bind_ok, core.option.Option.map, core.option.Option.unwrap_or, ok.injEq] using hm.symm
    · intro m s b a hc
      rw [hc] at hm
      have call : aarch64.validate.closure.Insts.CoreOpsFunctionFnOnceTupleTupleU32U32U32U32U32.call_once
          () (m,s,b,a) = ok m := rfl
      simpa only [bind_ok, core.option.Option.map, core.option.Option.unwrap_or, ok.injEq,
        aarch64.validate.closure.Insts.CoreOpsFunctionFnOnceTupleTupleU32U32U32U32U32,
        call] using hm.symm

theorem stack_round_trip (n : Usize) (small : n.val < 64) :
    ∃ m : Usize, return_stack.reserve_next n = ok (.Some m) ∧
      m.val = n.val + 1 ∧ m.val ≤ 64 ∧ (m - 1#usize) = ok n := by
  unfold return_stack.reserve_next return_stack.CAPACITY
  have hh : n < 64#usize := (UScalar.lt_equiv ..).mpr small
  rw [ite_eq_left hh]
  have hh' : n.val + (1#usize).val ≤ Usize.max := by scalar_tac
  obtain ⟨r, hr, hv, _⟩ := WP.spec_imp_exists (Usize.add_bv_spec hh')
  refine ⟨r, by rw [hr,bind_ok], by scalar_tac, by scalar_tac, ?_⟩
  have pos : (1#usize).val ≤ r.val := by scalar_tac
  obtain ⟨k,hk,he,_⟩ := WP.spec_imp_exists (Usize.sub_bv_spec pos)
  rw [hk,ok.injEq]
  scalar_tac

theorem stack_full (n : Usize) (full : 64 ≤ n.val) :
    return_stack.reserve_next n = ok .None := by
  unfold return_stack.reserve_next return_stack.CAPACITY
  exact ite_eq_right (fun h => Nat.not_lt_of_ge full ((UScalar.lt_equiv ..).mp h))

theorem expansion (i : x86.Instruction) (short : i.width.val = 1) :
    (i.relative = .Jump → x86.expanded i = ok 5#usize) ∧
    (∀ c, i.relative = .Cond c → x86.expanded i = ok 6#usize) := by
  constructor
  · intro h
    simp [x86.expanded,h,short]
  · intro c h
    simp [x86.expanded,h,short]


theorem window_contents (bytes out : Slice U8) (start len : Usize)
    (h : window bytes start len = ok (.Ok out)) :
    start.val + len.val ≤ bytes.length ∧ out.length = len.val ∧
      out.val = (bytes.val.drop start.val).take len.val := by
  have hs := UScalar.overflowing_add_eq start len
  simp only [window, core.num.Usize.checked_add, core.num.Usize.overflowing_add,
    rust_primitives.arithmetic.overflowing_add_usize, bind_ok] at h
  generalize UScalar.overflowing_add start len = pair at hs h
  obtain ⟨last,flag⟩ := pair
  dsimp only at hs h
  split at hs
  · rw [hs.2] at h
    simp [core.option.Option.ok_or,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,core.convert.From.Blanket.from] at h
  rw [hs.2] at h
  simp [core.option.Option.ok_or,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,core.slice.Slice.get,core.ops.range.RangeUsize.Insts.CoreSliceIndexSliceIndexSliceSlice.get,rust_primitives.slice.slice_length] at h
  split at h
  · split at h
    · obtain ⟨s, hsub, h⟩ := unbind h
      obtain ⟨v, sub, eq⟩ := unbind hsub
      simp only [ok.injEq] at eq
      subst s
      simp at h
      subst v
      have hb := value (Slice.subslice_spec bytes ⟨start,last⟩) sub
      obtain ⟨he,_,hu,hl,_⟩ := hb
      change last.val ≤ bytes.length at hu
      change out.length = last.val - start.val at hl
      have : last.val = start.val + len.val := hs.1
      refine ⟨by omega,by omega,?_⟩
      change out.val = (bytes.val.drop start.val).take (last.val - start.val) at he
      rw [this,Nat.add_sub_cancel_left] at he
      exact he
    · simp at h
  · simp at h

theorem window_bounds (bytes out : Slice U8) (start len : Usize)
    (h : window bytes start len = ok (.Ok out)) :
    start.val + len.val ≤ bytes.length ∧ out.length = len.val := by
  obtain ⟨fits,size,_⟩ := window_contents bytes out start len h
  exact ⟨fits,size⟩

theorem validator_bounds (src : Slice U8) (pc dst : U64) (b : x86.Block)
    (h : validator.x86 src pc dst b = ok (.Ok ())) :
    0 < b.consumed.val ∧ b.consumed.val ≤ src.length ∧ 0 < b.len.val ∧ b.len.val ≤ 256 := by
  simp only [validator.x86,core.slice.Slice.len,rust_primitives.slice.slice_length,
    core.array.Array.as_slice, rust_primitives.slice.array_as_slice, bind_ok] at h
  iterate 4
    split at h
    · simp at h
  scalar_tac


theorem hotpatch_shape (before entry : Slice U8) (pc : U64)
    (h : hotpatch.validate before entry pc = ok (.Ok ())) :
    before.length = 5 ∧ pc &&& 1#u64 = 0#u64 ∧
    ∃ i, x86.decode entry = ok (.Ok i) ∧ i.len.val = 2 := by
  simp only [hotpatch.validate, core.slice.Slice.len, rust_primitives.slice.slice_length,
    lift, bind_ok] at h
  split at h
  · simp at h
  rename_i size
  obtain ⟨iter,_,h⟩ := unbind h
  obtain ⟨⟨all,_⟩,_,h⟩ := unbind h
  cases all
  · simp at h
  simp at h
  split at h
  · simp at h
  rename_i align
  refine ⟨by simpa using size, UScalar.eq_of_val_eq (by simpa using align), ?_⟩
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨_,_,h⟩ := unbind h
  split at h
  · simp at h
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok i =>
    refine ⟨i,hr,?_⟩
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
    exact h

theorem elf_read (b result : Slice U8) (base addr : U64) (n : Usize)
    (h : elf.segment b base addr n = ok (.Ok result)) :
    base.val ≤ addr.val ∧ result.length = n.val ∧
    ∃ off : Usize, off.val = addr.val - base.val ∧ off.val + n.val ≤ b.length ∧ window b off n = ok (.Ok result) := by
  have hs := UScalar.overflowing_sub_eq addr base
  simp only [elf.segment,core.num.U64.checked_sub,core.num.U64.overflowing_sub,
    rust_primitives.arithmetic.overflowing_sub_u64,bind_ok] at h
  change (let z := uoverflowing_sub addr base; if addr.val < base.val then z.fst.val + base.val = addr.val + UScalar.size .U64 ∧ z.snd = true else z.fst.val = addr.val - base.val ∧ z.snd = false) at hs
  generalize uoverflowing_sub addr base = pair at hs h
  obtain ⟨diff,flag⟩ := pair
  dsimp only at hs h
  split at hs
  · rw [hs.2] at h
    simp [core.option.Option.ok_or,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  rw [hs.2] at h
  simp [core.option.Option.ok_or,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
  simp only [core.Usize.Insts.CoreConvertTryFromU64TryFromIntError.try_from, lift, bind_ok] at h
  split_ifs at h <;>
    simp [core.result.Result.map_err,
      elf.segment.closure.Insts.CoreOpsFunctionFnOnceTupleTryFromIntErrorError.call_once,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  have bounds := window_bounds _ _ _ _ h
  refine ⟨by omega, bounds.2, _, ?_, bounds.1, h⟩
  rw [UScalar.cast_val_eq]
  rw [Nat.mod_eq_of_lt, hs.1]
  scalar_tac

theorem instruction_length (i j : x86.Instruction) (p imm available : Usize) (map : U8)
    (h : x86.finish i p imm map available = ok (.Ok j)) :
    j.len.val = p.val + imm.val ∧ 0 < j.len.val ∧ j.len.val ≤ 15 ∧ j.len ≤ available := by
  unfold x86.finish at h
  obtain ⟨⟨r,rel⟩,_,h⟩ := unbind h
  cases rel <;> simp at h
  case true =>
    obtain ⟨_,_,h⟩ := unbind h
    split at h
    case isFalse => simp at h
    obtain ⟨n,hn,h⟩ := unbind h
    have nv := value Usize.add_spec hn
    split_ifs at h <;> simp at h
    subst j
    scalar_tac
  case false =>
    obtain ⟨n,hn,h⟩ := unbind h
    have nv := value Usize.add_spec hn
    split_ifs at h <;> simp at h
    subst j
    scalar_tac

theorem checked_window {α : Type} {b : Slice U8} {start n : Usize}
    {k : Slice U8 → RustM (core.result.Result α Error)} {v : α}
    (h : (do
      let r ← window b start n
      let cf ← core.result.Result.Insts.CoreOpsTry_traitTry.branch r
      match cf with
      | .Continue s => k s
      | .Break residual =>
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResultNeverE.from_residual
          α (core.convert.From.Blanket Error) residual) = ok (.Ok v)) :
    start.val + n.val ≤ b.length ∧ ∃ s, window b start n = ok (.Ok s) ∧ k s = ok (.Ok v) := by
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok s =>
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
    exact ⟨(window_bounds _ _ _ _ hr).1,s,hr,h⟩

theorem checked_read {α : Type} {b : Slice U8} {start n : Usize}
    {k : Slice U8 → RustM (core.result.Result α Error)} {v : α}
    (h : (do
      let r ← window b start n
      let cf ← core.result.Result.Insts.CoreOpsTry_traitTry.branch r
      match cf with
      | .Continue s => k s
      | .Break residual =>
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResultNeverE.from_residual
          α (core.convert.From.Blanket Error) residual) = ok (.Ok v)) :
    start.val + n.val ≤ b.length ∧ ∃ s, k s = ok (.Ok v) := by
  obtain ⟨fits,s,_,hk⟩ := checked_window h
  exact ⟨fits,s,hk⟩

theorem thunk_bounds (machine : U16) (pc site dispatch target : U64) (b : Slice U8)
    (h : thunk.validate machine pc site dispatch target b = ok (.Ok ())) :
    (machine = 62#u16 ∧ 38 ≤ b.length) ∨ (machine = 183#u16 ∧ 80 ≤ b.length) := by
  unfold thunk.validate at h
  split at h
  · left
    refine ⟨by assumption, ?_⟩
    obtain ⟨_,_,h⟩ := checked_read h
    obtain ⟨_,_,h⟩ := unbind h
    split at h
    · simp at h
    obtain ⟨_,_,h⟩ := checked_read h
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨_,_,h⟩ := unbind h
    split at h
    · simp at h
    obtain ⟨_,_,h⟩ := checked_read h
    obtain ⟨_,_,h⟩ := unbind h
    split at h
    · simp at h
    exact (checked_read h).1
  · split at h
    · right
      refine ⟨by assumption, ?_⟩
      obtain ⟨_,_,h⟩ := checked_read h
      obtain ⟨_,_,h⟩ := unbind h
      split at h
      · simp at h
      iterate 2
        obtain ⟨_,_,h⟩ := checked_read h
        obtain ⟨_,_,h⟩ := unbind h
        obtain ⟨_,_,h⟩ := unbind h
        split at h
        · simp at h
      obtain ⟨_,_,h⟩ := checked_read h
      obtain ⟨_,_,h⟩ := unbind h
      split at h
      · simp at h
      exact (checked_read h).1
    · simp at h


theorem arm_relocation (old new : U32) (pc dst : U64)
    (h : aarch64.relocate old pc dst = ok (.Ok new)) :
    pc &&& 3#u64 = 0#u64 ∧ dst &&& 3#u64 = 0#u64 ∧
    (aarch64.target old pc = ok .None →
      old &&& 1056964608#u32 ≠ 134217728#u32 ∧ new = old) := by
  simp only [aarch64.relocate, lift, bind_ok] at h
  split at h
  · simp at h
  rename_i hp
  split at h
  · simp at h
  rename_i hd
  refine ⟨UScalar.eq_of_val_eq (by simpa using hp), UScalar.eq_of_val_eq (by simpa using hd), ?_⟩
  intro ht
  rw [ht, bind_ok] at h
  dsimp only at h
  split at h
  · simp at h
  rename_i hn
  split at h
  · simp at h
  simp only [ok.injEq, core.result.Result.Ok.injEq] at h
  exact ⟨hn,h.symm⟩

private theorem residual_fails {α : Type} {v : α}
    {r : core.result.Result core.convert.Infallible Error}
    (h : core.result.Result.Insts.CoreOpsTry_traitFromResidualResultNeverE.from_residual
      α (core.convert.From.Blanket Error) r = ok (.Ok v)) : False := by
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.panicking.internal.panic, core.convert.From.Blanket.from] at h

set_option maxRecDepth 8192 in
set_option maxHeartbeats 8000000 in
theorem decode_length (b : Slice U8) (i : x86.Instruction)
    (h : x86.decode b = ok (.Ok i)) :
    0 < i.len.val ∧ i.len.val ≤ 15 ∧ i.len.val ≤ b.length := by
  simp only [x86.decode, core.slice.Slice.len, rust_primitives.slice.slice_length,
    bind_ok] at h
  repeat' first
    | exact False.elim (residual_fails h)
    | obtain ⟨_,_,h⟩ := unbind h
    | split at h
    | simp only [ok.injEq, reduceCtorEq] at h
    | (conv at h => lhs; whnf)
      split at h
  all_goals
    rename_i ops _
    obtain ⟨_,(_|_),_⟩ := (ops : x86.Instruction × Bool × Usize)
  all_goals
    repeat' first
      | exact False.elim (residual_fails h)
      | have hl := (instruction_length _ _ _ _ _ _ h).2
        exact ⟨hl.1, hl.2.1, (UScalar.le_equiv ..).mp hl.2.2⟩
      | obtain ⟨_,_,h⟩ := unbind h
      | split at h

theorem relocation_capacity (src : Slice U8) (pc dst : U64) (minimum : Usize) (b : x86.Block)
    (nonzero : minimum ≠ 0#usize)
    (h : x86.relocate src pc dst minimum = ok (.Ok b)) :
    ∃ plan plan' n pos out, x86.layout src minimum plan = ok (.Ok (n,pos,out),plan') ∧
      out.val + 5 ≤ 256 := by
  unfold x86.relocate at h
  rw [ite_eq_right nonzero] at h
  obtain ⟨plan,_,h⟩ := unbind h
  obtain ⟨⟨r,plan'⟩,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok data =>
    obtain ⟨n,pos,out⟩ := data
    refine ⟨plan,plan',n,pos,out,hr,?_⟩
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
    obtain ⟨_,_,h⟩ := unbind h
    split at h
    · simp at h
    scalar_tac

private theorem masked_insert (x m v : U32) :
    ((x &&& ~~~m) ||| (v &&& m)) &&& ~~~m = x &&& ~~~m := by
  have eq (x m v : BitVec 32) :
      ((x &&& ~~~m) ||| (v &&& m)) &&& ~~~m = x &&& ~~~m := by
    simp [BitVec.and_or_distrib_right, BitVec.and_assoc]
  apply UScalar.eq_of_val_eq
  exact congrArg BitVec.toNat (eq x.bv m.bv v.bv)

theorem arm_scaled_relocation (old new m s b a : U32) (pc dst t : U64)
    (target : aarch64.target old pc = ok (.Some t))
    (scaled : old &&& 520093696#u32 ≠ 268435456#u32)
    (kind : aarch64.class old = ok (.Some (m,s,b,a)))
    (h : aarch64.relocate old pc dst = ok (.Ok new)) :
    new &&& ~~~m = old &&& ~~~m ∧
    ∃ d : I64, -(2:ℤ)^(b.val + a.val - 1) ≤ d.val ∧
      d.val < 2^(b.val + a.val - 1) ∧ (dst.val : ℤ) + d.val = t.val := by
  simp only [aarch64.relocate, lift, bind_ok, target, ite_eq_right scaled, kind,
    core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
  iterate 2
    split at h
    · simp at h
  obtain ⟨bits,hbits,h⟩ := unbind h
  have hb := value U32.add_spec hbits
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok d =>
    refine ⟨?_, d, ?_⟩
    · simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch, bind_ok] at h
      obtain ⟨_,_,h⟩ := unbind h
      obtain ⟨_,_,h⟩ := unbind h
      split at h
      · simp at h
      obtain ⟨_,_,h⟩ := unbind h
      obtain ⟨v,_,h⟩ := unbind h
      simp only [ok.injEq, core.result.Result.Ok.injEq] at h
      subst new
      exact masked_insert old m v
    · rw [← hb]
      exact (delta_sound _ _ _ _ hr).2.2

end inline_hook_core
