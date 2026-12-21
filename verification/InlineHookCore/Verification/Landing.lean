import InlineHookCore.Verification.Planning
namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
abbrev LandingIter := core.iter.adapters.enumerate.Enumerate (core.array.iter.IntoIter U32 3#usize)
private theorem same_value {α : Type} {x y : α} (h : ok x = ok y) : x = y := by
  simpa using h

private theorem next_word (it it' : LandingIter) (w : U32) (i : Usize)
    (h : core.iter.adapters.enumerate.Enumerate.Insts.CoreIterTraitsIteratorIteratorPairUsizeClause0_Item.next
      (core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator U32 3#usize) it = ok (.Some (i,w),it')) :
    it.iter.val = w :: it'.iter.val ∧ i = it.count ∧ it'.count.val = i.val+1 := by
  simp only [core.iter.adapters.enumerate.Enumerate.Insts.CoreIterTraitsIteratorIteratorPairUsizeClause0_Item.next,
    core.array.iter.IntoIter.Insts.CoreIterTraitsIteratorIterator.next,
    rust_primitives.sequence.seq_len,rust_primitives.sequence.seq_remove,bind_ok] at h
  split at h
  · simp at h
  split at h
  · obtain ⟨⟨o,t⟩,ho,h⟩ := unbind h
    rw [bind_ok] at ho
    have ho := same_value ho
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj ho
    obtain ⟨j,hj,h⟩ := unbind h
    have eq := value Usize.add_spec hj
    simp at h
    obtain ⟨rfl,rfl,rfl⟩ := h
    refine ⟨?_,rfl,by scalar_tac⟩
    have head (xs : List U32) (pos : 0 < xs.length) : xs = xs[0] :: xs.tail := by
      cases xs with
      | nil => simp at pos
      | cons => rfl
    simpa [Slice.from, Slice.val, Data.ListN.ListN.from_to_inverse] using head it.iter.val (by assumption)
  · simp at h

def BTI (w : U32) : Prop :=
  w = 3573752863#u32 ∨ w = 3573752927#u32 ∨ w = 3573752991#u32 ∨ w = 3573753055#u32

-- The index is relative to the head. A signed prefix rules out another PAC.
inductive Landing : List U32 → Bool → Nat → Bool → Prop where
  | stop {w tail signed} : ¬ BTI w → w ≠ 3573752639#u32 → w ≠ 3573752703#u32 →
      Landing (w :: tail) signed 0 signed
  | bti {w tail signed n pac} : BTI w → Landing tail signed n pac →
      Landing (w :: tail) signed (n+1) pac
  | sign {tail n pac} : Landing tail true n pac →
      Landing (3573752639#u32 :: tail) false (n+1) pac

private theorem landing_scan (it : LandingIter) (signed : Bool) (i : Usize) (pac : Bool)
    (h : aarch64.landing_loop it signed = ok (.Ok (i,pac))) :
    ∃ n, i.val = it.count.val + n ∧ Landing it.iter.val signed n pac := by
  unfold aarch64.landing_loop at h
  unfold loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  unfold aarch64.landing_loop.body at hs
  obtain ⟨⟨o,j⟩,ho,hs⟩ := unbind hs
  cases o with
  | none => simp at hs; subst step; simp at h
  | some pair =>
    obtain ⟨k,w⟩ := pair
    obtain ⟨hw,rfl,advance⟩ := next_word _ _ _ _ ho
    rw [hw]
    have shorter : j.iter.val.length < it.iter.val.length := by simp [hw]
    have go (b : Bool) (stepOk : step = ControlFlow.cont (j,b))
        (add : ∀ n, Landing j.iter.val b n pac → Landing (w :: j.iter.val) signed (n+1) pac) :
        ∃ n, i.val = it.count.val + n ∧ Landing (w :: j.iter.val) signed n pac := by
      subst step
      simp at h
      obtain ⟨n,hn,hl⟩ := landing_scan j b i pac h
      exact ⟨n+1,by omega,add n hl⟩
    change (match (generalizing := false) w with
      | 3573752863#uscalar => ok (.cont (j,signed))
      | 3573752927#uscalar => ok (.cont (j,signed))
      | 3573752991#uscalar => ok (.cont (j,signed))
      | 3573753055#uscalar => ok (.cont (j,signed))
      | 3573752639#uscalar => if signed then ok (.done (.Err Error.Unsupported)) else ok (.cont (j,true))
      | 3573752703#uscalar => ok (.done (.Err Error.Unsupported))
      | _ => ok (.done (.Ok (it.count,signed)))) = ok step at hs
    split at hs
    · exact go signed (by simpa using hs.symm) (fun _ => Landing.bti (by unfold BTI; exact .inl rfl))
    · exact go signed (by simpa using hs.symm) (fun _ => Landing.bti (by unfold BTI; exact .inr (.inl rfl)))
    · exact go signed (by simpa using hs.symm) (fun _ => Landing.bti (by unfold BTI; exact .inr (.inr (.inl rfl))))
    · exact go signed (by simpa using hs.symm) (fun _ => Landing.bti (by unfold BTI; exact .inr (.inr (.inr rfl))))
    · cases signed
      · exact go true (by simpa using hs.symm) (fun _ => Landing.sign)
      · simp at hs; subst step; simp at h
    · simp at hs; subst step; simp at h
    · simp at hs
      subst step
      simp at h
      obtain ⟨rfl,rfl⟩ := h
      exact ⟨0,rfl,Landing.stop (by simp [BTI]; grind) (by assumption) (by assumption)⟩
termination_by it.iter.val.length
decreasing_by exact shorter

theorem landing_selection (words : Array U32 3#usize) (i : Usize) (pac : Bool)
    (h : aarch64.landing words = ok (.Ok (i,pac))) :
    Landing words.val false i.val pac := by
  simp only [aarch64.landing,core.Array.Insts.CoreIterTraitsCollectIntoIteratorTIntoIter.into_iter,
    rust_primitives.sequence.seq_from_array,core.iter.traits.iterator.Iterator.enumerate.default,
    core.iter.adapters.enumerate.Enumerate.new,bind_ok] at h
  obtain ⟨it,hit,h⟩ := unbind h
  change (do let s ← ok words.to_slice; ok s : RustM (Slice U32)) = ok it at hit
  rw [bind_ok] at hit
  have hit := same_value hit
  subst it
  obtain ⟨n,hn,hs⟩ := landing_scan ⟨words.to_slice,0#usize⟩ false i pac h
  change i.val = 0 + n at hn
  rw [Nat.zero_add] at hn
  rw [hn]
  simpa [Array.to_slice] using hs
end inline_hook_core
