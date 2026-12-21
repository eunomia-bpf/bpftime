import InlineHookCore.Verification.ProofObligations
namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 2000000

theorem publish_only (s : lifecycle.State) :
    lifecycle.transition s .Publish = ok (.Ok .Enabled) ↔ s = .Prepared := by
  cases s <;> simp [lifecycle.transition]

theorem toggle_live (s : lifecycle.State) :
    (lifecycle.transition s .Enable = ok (.Ok .Enabled) ∧
     lifecycle.transition s .Disable = ok (.Ok .Disabled)) ↔
    s = .Enabled ∨ s = .Disabled := by
  cases s <;> simp [lifecycle.transition]

theorem reclaimed_terminal (e : lifecycle.Event) :
    lifecycle.transition .Reclaimed e = ok (.Err .Invalid) := by
  cases e <;> rfl

theorem duplicate_key (e : registry.Entry) (t g : Usize) :
    registry.conflicts e t g = ok true ↔
    e.site ≠ 0#usize ∧ (if g = 0#usize then e.target = t else e.got = g) := by
  unfold registry.conflicts
  split_ifs <;> simp_all

theorem fresh_ticket (i epoch id : Usize)
    (h : registry.ticket i epoch = ok (.Ok id)) :
    i.val < 64 ∧ id.val = epoch.val + 1 ∧ epoch.val < id.val := by
  unfold registry.ticket registry.CAPACITY at h
  split at h
  · simp at h
  split at h
  · simp at h
  obtain ⟨x,hx,h⟩ := unbind h
  have := value Usize.add_spec hx
  simp at h
  subst x
  scalar_tac

theorem full_registry (i e : Usize) (hi : 64 ≤ i.val) :
    registry.ticket i e = ok (.Err .Capacity) := by
  unfold registry.ticket registry.CAPACITY
  rw [ite_eq_left (by scalar_tac : i ≥ 64#usize)]

theorem exhausted_epoch (i : Usize) :
    registry.ticket i core.num.Usize.MAX = ok (.Err .Capacity) := by
  simp [registry.ticket]

theorem slot_bounds (p i a b : Usize)
    (h : layout.slot p i = ok (.Ok (a,b))) :
    i.val < 2 ∧ 4096 ≤ p.val ∧ a.val < b.val ∧ b.val ≤ p.val ∧
    ((i.val = 0 ∧ a.val = 0 ∧ b.val = 128) ∨
     (i.val = 1 ∧ a.val = 128 ∧ b.val = 512)) := by
  unfold layout.slot at h
  split_ifs at h <;> simp at h <;> obtain ⟨rfl,rfl⟩ := h <;> scalar_tac

theorem slots_disjoint (p i j a b c d : Usize)
    (h : layout.slot p i = ok (.Ok (a,b)))
    (k : layout.slot p j = ok (.Ok (c,d))) (lt : i.val < j.val) :
    b.val ≤ c.val := by
  have := slot_bounds _ _ _ _ h
  have := slot_bounds _ _ _ _ k
  omega

theorem page_mask (p : Usize) (h : layout.valid_page p = ok true) :
    4096 ≤ p.val ∧ ∃ m : Usize, m.val + 1 = p.val ∧ p &&& m = 0#usize := by
  unfold layout.valid_page at h
  split at h
  case isFalse => simp at h
  obtain ⟨m,hm,h⟩ := unbind h
  have := value Usize.sub_spec hm
  refine ⟨by scalar_tac, m, by scalar_tac, ?_⟩
  simpa [lift] using h

theorem backup_bounds (decoded needed pad n : Usize)
    (h : patch.length decoded needed pad = ok (.Ok n)) :
    0 < needed.val ∧ needed.val ≤ decoded.val ∧
    n.val = decoded.val + pad.val ∧ n.val ≤ 32 ∧
    (needed.val ≠ 5 → decoded.val = needed.val) := by
  unfold patch.length at h
  iterate 3
    split at h
    · simp at h
  obtain ⟨room,hr,h⟩ := unbind h
  have := value Usize.sub_spec hr
  split at h
  · simp at h
  split_ifs at h <;> try solve | simp at h
  all_goals
    obtain ⟨x,hx,h⟩ := unbind h
    have := value Usize.add_spec hx
    simp at h
    subst x
    scalar_tac

theorem exact_restore (original stub : Usize) :
    got.exchange original stub false = ok (original,stub) ∧
    got.exchange original stub true = ok (stub,original) := by
  exact ⟨rfl,rfl⟩

theorem checked_sum (a b c : U64)
    (h : core.num.U64.checked_add a b = ok (.Some c)) :
    c.val = a.val + b.val := by
  have hs := UScalar.overflowing_add_eq a b
  simp only [core.num.U64.checked_add, core.num.U64.overflowing_add,
    rust_primitives.arithmetic.overflowing_add_u64, bind_ok] at h
  generalize UScalar.overflowing_add a b = pair at hs h
  obtain ⟨last,flag⟩ := pair
  dsimp only at hs h
  split at hs
  · simp [hs.2] at h
  simp [hs.2] at h
  subst last
  exact hs.1

theorem biased_slot (base off p : U64)
    (h : got.slot base off = ok (.Ok p)) :
    p.val = base.val + off.val ∧ p &&& 7#u64 = 0#u64 := by
  unfold got.slot at h
  obtain ⟨x,hx,h⟩ := unbind h
  cases x <;> simp [core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from,lift] at h
  split at h <;> simp at h
  subst p
  exact ⟨checked_sum _ _ _ hx, UScalar.eq_of_val_eq (by simp_all)⟩

theorem slot_in_segment (a n p : U64) (h : got.contains a n p = ok true) :
    a.val ≤ p.val ∧ p.val + 8 ≤ a.val + n.val ∧ a.val + n.val < 2^64 := by
  unfold got.contains at h
  obtain ⟨x,hx,h⟩ := unbind h
  cases x with
  | none => simp at h
  | some z =>
    obtain ⟨y,hy,h⟩ := unbind h
    cases y with
    | none => simp at h
    | some last =>
      have hz := checked_sum _ _ _ hx
      have hl := checked_sum _ _ _ hy
      have hb : z.val < 2^64 := z.hmax
      dsimp only at h
      split at h <;> simp at h
      scalar_tac

theorem symbol_address (base idx count ptr : U64)
    (h : got.symbol base idx count = ok (.Ok ptr)) :
    idx.val < count.val ∧ ptr.val = base.val + idx.val * 24 := by
  unfold got.symbol at h
  split at h
  · simp at h
  obtain ⟨x,hx,h⟩ := unbind h
  cases x with
  | none => simp [core.option.Option.ok_or,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | some off =>
    simp only [core.num.U64.checked_mul, core.num.U64.overflowing_mul,
      rust_primitives.arithmetic.overflowing_mul_u64, uoverflowing_mul, bind_ok] at hx
    change (if decide (2^64 ≤ idx.val * 24) then ok none else ok (some (⟨BitVec.ofNat 64 (idx.val * 24)⟩ : U64))) = ok (some off) at hx
    split at hx
    · simp at hx
    rename_i small
    simp at hx
    subst off
    simp only [core.option.Option.ok_or,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
    obtain ⟨v,hv,h⟩ := unbind h
    cases v <;> simp at h
    subst ptr
    rw [checked_sum _ _ _ hv]
    constructor
    · scalar_tac
    · simp at small
      change base.val + (idx.val * 24) % 2^64 = _
      rw [Nat.mod_eq_of_lt small]

theorem symbol_window (s symName : Slice U8) (off : Usize)
    (h : got.matches s off symName = ok (.Ok true)) :
    ∃ n : Usize, ∃ bytes : Slice U8, off.val + n.val < s.length ∧
      window s off n = ok (.Ok bytes) ∧
      core.Slice.Insts.CoreCmpPartialEqSlice.eq core.U8.Insts.CoreCmpPartialEqU8 bytes symName = ok true := by
  simp only [got.matches,core.slice.Slice.len,rust_primitives.slice.slice_length,bind_ok] at h
  obtain ⟨z,_,h⟩ := unbind h
  split at h
  · simp at h
  obtain ⟨n,hn,h⟩ := unbind h
  have := value Usize.sub_spec hn
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok bytes =>
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
    obtain ⟨v,hv,h⟩ := unbind h
    simp at h
    subst v
    exact ⟨n,bytes,by scalar_tac,hr,hv⟩

theorem range_check (lo hi d : I128) :
    core.ops.range.Range.contains core.I128.Insts.CoreCmpPartialOrdI128
      core.I128.Insts.CoreCmpPartialOrdI128 core.I128.Insts.CoreCmpPartialOrdI128
      ⟨lo,hi⟩ d = ok true ↔ lo.val ≤ d.val ∧ d.val < hi.val := by
  simp only [core.ops.range.Range.contains,core.ops.range.bound_le,core.ops.range.bound_lt,
    core.I128.Insts.CoreCmpPartialOrdI128,core.mkIPartialOrd,bind_ok]
  cases h : compare lo.val d.val <;> cases k : compare d.val hi.val <;>
    simp [Int.compare_eq_lt,Int.compare_eq_gt] at h k ⊢ <;> omega

theorem exact_reach (pc dest : U64) (arm : Bool) :
    layout.reachable pc dest arm = ok true ↔
    if arm then (pc ||| dest) &&& 3#u64 = 0#u64 ∧
      -134217728 ≤ (dest.val : ℤ) - pc.val ∧ (dest.val : ℤ) - pc.val < 134217728
    else pc.val + 5 < 2^64 ∧ -2147483648 ≤ (dest.val : ℤ) - (pc.val + 5) ∧
      (dest.val : ℤ) - (pc.val + 5) < 2147483648 := by
  have hp : pc.val < 2^64 := pc.hmax
  have hd : dest.val < 2^64 := dest.hmax
  have bound : I128.min ≤ (UScalar.hcast .I128 dest).val - (UScalar.hcast .I128 pc).val ∧
      (UScalar.hcast .I128 dest).val - (UScalar.hcast .I128 pc).val ≤ I128.max := by
    rw [address,address]
    norm_num [I128.min, I128.max, I128.numBits]
    omega
  obtain ⟨d,he,hdiff⟩ := WP.spec_imp_exists (I128.sub_bv_spec bound.1 bound.2)
  have dv := value I128.sub_spec he
  rw [address,address] at dv
  simp only [layout.reachable, lift, bind_ok, he]
  cases arm
  · obtain ⟨m,hm,_,_⟩ := WP.spec_imp_exists (U64.sub_bv_spec (by decide : (5#u64).val ≤ core.num.U64.MAX.val))
    have mv := value U64.sub_spec hm
    have hmval : m.val = 18446744073709551610 := mv.1
    rw [hm,bind_ok]
    split_ifs <;> simp [range_check] <;> scalar_tac
  · split_ifs <;> simp [range_check] <;> scalar_tac

theorem mapping_accepts (s : Slice U8) (addr stop i lo hi perm j : Usize)
    (hr : maps.region s i = ok (.Some (lo,hi,perm),j))
    (h : maps.lookup_loop.body s addr stop i = ok (.done (.Ok perm))) :
    lo.val ≤ addr.val ∧ stop.val ≤ hi.val := by
  simp only [maps.lookup_loop.body,hr,bind_ok,core.option.Option.Some] at h
  simp at h
  split_ifs at h <;> simp at h
  omega

theorem scan_clean (r r' : registry.Registry) (t g free i idx : Usize)
    (h : registry.Registry.plan_loop r t g free i = ok (r',idx,false)) :
    r' = r ∧ ∀ (k : Usize) e, i.val ≤ k.val → k.val < 64 →
      Array.index_usize r.slots k = ok e → registry.conflicts e t g = ok false := by
  unfold registry.Registry.plan_loop at h
  unfold loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  simp only [registry.Registry.plan_loop.body,registry.CAPACITY] at hs
  split at hs
  case isFalse =>
    simp at hs
    subst step
    simp at h
    exact ⟨h.1.symm,by intros; scalar_tac⟩
  obtain ⟨e,he,hs⟩ := unbind hs
  obtain ⟨b,hb,hs⟩ := unbind hs
  cases b
  case true =>
    simp at hs
    subst step
    simp at h
  simp only [Bool.false_eq_true,ite_false] at hs
  obtain ⟨f,_,hs⟩ := unbind hs
  obtain ⟨n,hn,hs⟩ := unbind hs
  have hn' := value Usize.add_spec hn
  simp at hs
  subst step
  have ih := scan_clean r r' t g f n idx h
  refine ⟨ih.1,?_⟩
  intro k v le lt hk
  by_cases eq : i = k
  · subst k
    rw [he,ok.injEq] at hk
    subst v
    exact hb
  exact ih.2 k v (by scalar_tac) lt hk
termination_by 64 - i.val
decreasing_by scalar_tac

theorem plan_sound (r : registry.Registry) (t g idx id : Usize)
    (h : registry.Registry.plan r t g = ok (.Ok (idx,id))) :
    idx.val < 64 ∧ id.val = r.epoch.val + 1 ∧
    ∀ (k : Usize) e, k.val < 64 → Array.index_usize r.slots k = ok e →
      registry.conflicts e t g = ok false := by
  unfold registry.Registry.plan at h
  split at h
  · simp at h
  obtain ⟨⟨r',f,b⟩,hs,h⟩ := unbind h
  cases b
  case true => simp at h
  have pair := scan_clean _ _ _ _ _ _ _ hs
  have clean := pair.2
  obtain ⟨v,hv,h⟩ := unbind h
  rw [pair.1] at hv
  cases v with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok n =>
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
    obtain ⟨rfl,rfl⟩ := h
    have ht := fresh_ticket _ _ _ hv
    exact ⟨ht.1,ht.2.1,fun k e => clean k e (Nat.zero_le _)⟩

theorem reserve_epoch (r r' : registry.Registry) (site t g id : Usize)
    (h : registry.Registry.reserve r site t g = ok (.Ok id,r')) :
    r'.epoch = id ∧ id.val = r.epoch.val + 1 ∧
    ∀ (k : Usize) e, k.val < 64 → Array.index_usize r.slots k = ok e →
      registry.conflicts e t g = ok false := by
  unfold registry.Registry.reserve at h
  split at h
  · simp at h
  obtain ⟨v,hv,h⟩ := unbind h
  cases v with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok z =>
    obtain ⟨i,n⟩ := z
    have hs := plan_sound _ _ _ _ _ hv
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
    obtain ⟨⟨_,_⟩,_,h⟩ := unbind h
    obtain ⟨⟨o,_⟩,_,h⟩ := unbind h
    cases o <;> simp at h
    obtain ⟨rfl,rfl⟩ := h
    exact ⟨rfl,hs.2⟩

theorem release_epoch (r r' : registry.Registry) (id site : Usize)
    (h : registry.Registry.take r id = ok (.Ok site,r')) :
    r'.epoch = r.epoch ∧ ∃ i e, registry.Registry.find r id = ok (.Ok (i,e)) ∧ site = e.site := by
  unfold registry.Registry.take at h
  obtain ⟨v,hv,h⟩ := unbind h
  cases v with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok z =>
    obtain ⟨i,e⟩ := z
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
    obtain ⟨⟨_,_⟩,_,h⟩ := unbind h
    obtain ⟨⟨o,_⟩,_,h⟩ := unbind h
    cases o <;> simp at h
    obtain ⟨rfl,rfl⟩ := h
    exact ⟨rfl,i,e,hv,rfl⟩

theorem stale_rejected (r : registry.Registry) (id : Usize)
    (absent : registry.Registry.find r id = ok (.Err .Invalid)) :
    registry.Registry.take r id = ok (.Err .Invalid,r) := by
  simp [registry.Registry.take,absent,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from]

theorem x86_live (input before : Slice U8) (pc skip n : Usize)
    (empty : before.length = 0)
    (h : patch.minimum input before pc skip true = ok (.Ok n)) :
    n.val = 8 ∧ pc &&& 7#usize = 0#usize ∧
    ∃ i, x86.decode input = ok (.Ok i) ∧ i.len.val = 8 := by
  simp [patch.minimum,core.slice.Slice.len,rust_primitives.slice.slice_length,lift,empty] at h
  split at h
  case isFalse => simp at h
  obtain ⟨x,hx,h⟩ := unbind h
  cases x with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok i =>
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
    split at h <;> simp at h
    refine ⟨by scalar_tac,UScalar.eq_of_val_eq (by simp_all),i,hx,by scalar_tac⟩

set_option maxHeartbeats 6000000 in
theorem intel_backup (src pad body out : Slice U8) (target base : Usize) (live : Bool)
    (p : patch.Patch) (h : patch.intel src pad target live base body = ok (.Ok p,out)) :
    p.len.val ≤ 32 ∧ ∃ input pc dst b n,
      x86.relocate input pc dst n = ok (.Ok b) ∧ validator.x86 input pc dst b = ok (.Ok ()) ∧
      n.val ≤ b.consumed.val ∧ p.len.val = b.consumed.val + pad.length := by
  simp only [patch.intel,core.slice.Slice.len,rust_primitives.slice.slice_length,lift,bind_ok] at h
  obtain ⟨res,hskip,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i skip
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨res,hinput,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i input
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨res,hpc,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i pc
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨res,hn,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i n
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨res,hdst,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i dst
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨res,hb,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i b
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨res,hvalid,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i valid
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨res,hlen,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i len
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨res,haddr,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i addr
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨⟨_,_⟩,_,h⟩ := unbind h
  obtain ⟨⟨res,_⟩,hw,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i w
  simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
  obtain ⟨⟨_,_⟩,_,h⟩ := unbind h
  obtain ⟨res,hcopied,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i copied
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨⟨res,_⟩,hw2,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i w2
  simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
  obtain ⟨⟨res,_,_⟩,hemitted,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i emitted
  simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
  obtain ⟨reach,hr,h⟩ := unbind h
  cases reach
  case false => simp at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨res,hdiff,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i diff
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  simp at h
  obtain ⟨rfl,rfl⟩ := h
  have bounds := backup_bounds _ _ _ _ hlen
  exact ⟨bounds.2.2.2.1,_,_,_,_,_,hb,hvalid,bounds.2.1,bounds.2.2.1⟩

set_option maxHeartbeats 6000000 in
theorem arm_backup (words : Array U32 3#usize) (target base : Usize)
    (live : Bool) (body out : Slice U8) (p : patch.Patch)
    (h : patch.arm64 words target live base body = ok (.Ok p,out)) :
    p.len.val = 4 ∧ (UScalar.cast .U64 p.at) &&& 3#u64 = 0#u64 ∧
      aarch64.branch (UScalar.cast .U64 p.at) (UScalar.cast .U64 base) = ok (.Ok p.word) := by
  simp only [patch.arm64,lift,bind_ok] at h
  obtain ⟨res,hlanding,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i landing
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨res,haddr,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i addr
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨res,hold,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i old
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  split_ifs at h <;> try solve | simp at h
  all_goals
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨res,hnext,h⟩ := unbind h
    cases res
    case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    rename_i next
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨res,hdst,h⟩ := unbind h
    cases res
    case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    rename_i dst
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
    obtain ⟨⟨res,_⟩,hmoved,h⟩ := unbind h
    cases res
    case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    rename_i moved
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨⟨_,_⟩,_,h⟩ := unbind h
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨⟨res,_⟩,hsaved,h⟩ := unbind h
    cases res
    case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    rename_i saved
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
    obtain ⟨res,hword,h⟩ := unbind h
    cases res
    case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    rename_i word
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
    obtain ⟨res,hlen,h⟩ := unbind h
    cases res
    case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    rename_i len
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
    simp at h
    obtain ⟨rfl,rfl⟩ := h
    have b := backup_bounds _ _ _ _ hlen
    have align := (arm_relocation _ _ _ _ hword).2.1
    exact ⟨by dsimp; scalar_tac,align,hword⟩

theorem validated_entry (code out : Slice U8) (pc site dispatch target : U64) (machine : U16)
    (h : patch.entry code pc site dispatch machine target = ok (.Ok (),out)) :
    ∃ b, thunk.validate machine pc site dispatch target b = ok (.Ok ()) ∧
      ((machine = 62#u16 ∧ 38 ≤ b.length) ∨ (machine = 183#u16 ∧ 80 ≤ b.length)) := by
  unfold patch.entry at h
  obtain ⟨res,hbytes,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i bytes
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨⟨res,_⟩,hwritten,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i written
  simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
  obtain ⟨res,hvalid,h⟩ := unbind h
  cases res
  case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i valid
  simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
  exact ⟨_,hvalid,thunk_bounds _ _ _ _ _ _ hvalid⟩

theorem hole_reachable (lo hi pc page addr : Usize) (arm : Bool)
    (h : layout.hole lo hi pc page arm = ok (.Some addr)) :
    layout.valid_page page = ok true ∧
    layout.reachable (UScalar.cast .U64 pc) (UScalar.cast .U64 addr) arm = ok true := by
  simp only [layout.hole,lift,bind_ok] at h
  obtain ⟨b,hb,h⟩ := unbind h
  cases b
  case false => simp at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨o,_,h⟩ := unbind h
  cases o <;> simp [core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual] at h
  obtain ⟨o,_,h⟩ := unbind h
  cases o <;> simp [core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual] at h
  split at h
  · simp at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨b,hr,h⟩ := unbind h
  cases b <;> simp at h
  subst addr
  exact ⟨hb,hr⟩
theorem checked_size (a b c : Usize)
    (h : core.num.Usize.checked_add a b = ok (.Some c)) :
    c.val = a.val + b.val := by
  have hs := UScalar.overflowing_add_eq a b
  simp only [core.num.Usize.checked_add, core.num.Usize.overflowing_add,
    rust_primitives.arithmetic.overflowing_add_usize, bind_ok] at h
  generalize UScalar.overflowing_add a b = pair at hs h
  obtain ⟨last,flag⟩ := pair
  dsimp only at hs h
  split at hs
  · simp [hs.2] at h
  simp [hs.2] at h
  subst last
  exact hs.1


theorem protection_span (pc n page start len : Usize)
    (h : layout.pages pc n page = ok (.Ok (start,len))) :
    n.val > 0 ∧ layout.valid_page page = ok true ∧
    ∃ mask rounded : Usize, mask.val + 1 = page.val ∧
      rounded.val = pc.val + n.val + mask.val ∧
      start = pc &&& ~~~mask ∧ start.val + len.val = (rounded &&& ~~~mask).val := by
  simp only [layout.pages,lift,bind_ok] at h
  obtain ⟨b,hb,h⟩ := unbind h
  cases b
  case false => simp at h
  simp at h
  split at h
  · simp at h
  obtain ⟨m,hm,h⟩ := unbind h
  have mv := value Usize.sub_spec hm
  obtain ⟨o,ho,h⟩ := unbind h
  cases o with
  | none => simp [core.option.Option.and_then,core.option.Option.ok_or,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | some x =>
    have hx := checked_size _ _ _ ho
    simp only [core.option.Option.and_then,
      layout.pages.closure.Insts.CoreOpsFunctionFnOnceTupleUsizeOptionUsize.call_once] at h
    obtain ⟨o,ho,h⟩ := unbind h
    cases o with
    | none => simp [core.option.Option.ok_or,
        core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
        core.convert.From.Blanket.from] at h
    | some z =>
      have hz := checked_size _ _ _ ho
      simp only [core.option.Option.ok_or,
        core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok] at h
      obtain ⟨l,hl,h⟩ := unbind h
      have lv := value Usize.sub_spec hl
      simp at h
      obtain ⟨rfl,rfl⟩ := h
      exact ⟨by scalar_tac,hb,m,z,by scalar_tac,by omega,rfl,by omega⟩

theorem release_clears (r r' : registry.Registry) (id site : Usize)
    (h : registry.Registry.take r id = ok (.Ok site,r')) :
    ∃ (i : Usize) (e : registry.Entry), registry.Registry.find r id = ok (.Ok (i,e)) ∧ i.val < 64 ∧ r'.slots.val = r.slots.val.set i.val registry.EMPTY := by
  obtain ⟨_,i,e,hf,_⟩ := release_epoch _ _ _ _ h
  simp [registry.Registry.take,hf,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.array.Array.as_mut_slice,rust_primitives.slice.array_as_mut_slice,Array.to_slice_mut,
    core.slice.Slice.get_mut,core.Usize.Insts.CoreSliceIndexSliceIndexSliceT.get_mut,
    rust_primitives.slice.slice_length,rust_primitives.slice.slice_index_mut,Slice.index_mut_usize] at h
  split at h
  case isFalse => simp at h
  obtain ⟨pair,hpair,h⟩ := unbind h
  obtain ⟨pair',hpair',hpair⟩ := unbind hpair
  obtain ⟨_,_,hpair'⟩ := unbind hpair'
  simp at hpair'
  subst pair'
  simp at hpair
  subst pair
  simp at h
  obtain ⟨_,rfl⟩ := h
  exact ⟨i,e,hf,by scalar_tac,by simp [Array.from_slice]⟩

end inline_hook_core
