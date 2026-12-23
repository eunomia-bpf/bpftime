import InlineHookCore.Verification.Boundary

namespace Retention
open inline_hook_core CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

theorem drain (n d : Usize) (push : return_stack.reserve_step n = ok (.Some d)) :
    n.val < 22 ∧ d.val = n.val + 1 ∧ return_stack.release_step d = ok (.Some n) := by
  by_cases room : n.val < 22
  · obtain ⟨m,h,eq,b,sub⟩ := stack_round_trip n room
    rw [push] at h
    simp at h
    subst m
    have nz : d ≠ 0#usize := by scalar_tac
    have le : ¬d > 22#usize := by scalar_tac
    exact ⟨room,eq,by simp [return_stack.release_step,return_stack.CAPACITY,nz,le,sub]⟩
  · rw [stack_full n (by omega)] at push
    simp at *

theorem overflow_safe (n : Usize) (full : 22 ≤ n.val) :
    return_stack.reserve_step n = ok .None ∧ return_stack.release_step 0#usize = ok .None :=
  ⟨stack_full n full,by simp [return_stack.release_step]⟩

theorem return_sites_pinned (n : Usize) (pin : 0 < n.val) (r : registry.Registry)
    (id : Usize) :
    ¬ ∃ p next, lifecycle.toggle 2#usize .None n = ok (.Ok .Reclaimed) ∧
      r.take id = ok (.Ok p,next) := by
  rintro ⟨_,_,h,_⟩
  rw [busy_reclaim n (by scalar_tac)] at h
  simp at *

theorem reclaim_zero (n : Usize) (h : lifecycle.toggle 2#usize .None n = ok (.Ok .Reclaimed)) :
    n.val = 0 := by
  by_contra busy
  rw [busy_reclaim n (by scalar_tac)] at h
  simp at *

private theorem written {α : Type} {n : Usize} {a b : Array α n} {i : Usize} {v : α}
    (h : Array.update a i v = ok b) : Array.index_usize b i = ok v := by
  unfold Array.update at h
  split at h
  · simp at h
  simp at h
  subst b
  unfold Array.index_usize
  rename_i x e
  have lt : i.val < a.val.length := List.getElem?_eq_some_iff.mp (by simpa using e) |>.choose
  simp at lt
  simp [lt]

theorem saved_return (f g : return_stack.Frames) (i d : Usize) (site : U16)
    (sp pc carrier bias now : Usize) (push : return_stack.reserve_step i = ok (.Some d))
    (save : f.save i site sp pc carrier bias = ok (true,g)) :
    ∃ stored, g.top d now true true = ok (.Some (⟨site,sp,stored,carrier⟩,true)) ∧
      core.num.Usize.wrapping_add stored bias = ok pc := by
  obtain ⟨_,_,pop⟩ := drain i d push
  unfold return_stack.release_step at pop
  split at pop
  · simp at pop
  rename_i nz
  split at pop
  · simp at pop
  rename_i le
  obtain ⟨j,sub,eq⟩ := unbind pop
  simp at eq
  subst j
  unfold return_stack.Frames.save at save
  split at save
  · simp at save
  obtain ⟨stored,biasEq,save⟩ := unbind save
  obtain ⟨_,r,save⟩ := unbind save
  obtain ⟨_,c,save⟩ := unbind save
  obtain ⟨_,k,save⟩ := unbind save
  obtain ⟨_,s,save⟩ := unbind save
  simp at save
  subst g
  refine ⟨stored,?_,?_⟩
  · simp only [return_stack.Frames.top,ite_eq_right nz,ite_eq_right le,sub,bind_ok,
      written s,return_stack.action,ite_true,written k,written r,written c]
  · simp [core.num.Usize.wrapping_sub,rust_primitives.arithmetic.wrapping_sub_usize] at biasEq
    subst stored
    simp [core.num.Usize.wrapping_add,rust_primitives.arithmetic.wrapping_add_usize]
    ext
    simp
private theorem written_ne {α : Type} {n : Usize} {a b : Array α n} {i j : Usize} {v : α}
    (h : Array.update a j v = ok b) (ne : i ≠ j) :
    Array.index_usize b i = Array.index_usize a i := by
  unfold Array.update at h
  split at h
  · simp at h
  simp at h
  subst b
  unfold Array.index_usize
  have hne : j.val ≠ i.val := fun eq => ne (UScalar.eq_of_val_eq eq.symm)
  simp [List.getElem?_set_ne hne]

theorem pending_depth_spec (guard depth : Usize) :
    ∃ n, return_stack.pending_depth guard depth = ok n ∧ n.val ≤ 22 ∧
      (guard.val ≤ 1 → n.val = 0) ∧
      (depth.val = 0 ∨ 22 < depth.val → n.val = 0) ∧
      (guard = return_stack.ENTRY_GUARD → depth.val ≤ 22 → n.val = depth.val) ∧
      (1 < guard.val → guard ≠ return_stack.ENTRY_GUARD →
        0 < depth.val → depth.val ≤ 22 → n.val = depth.val - 1) := by
  unfold return_stack.pending_depth return_stack.CAPACITY
  by_cases hg1 : guard ≤ 1#usize
  · refine ⟨0#usize, by simp [hg1], by decide, ?_, ?_, ?_, ?_⟩
    · intro _; rfl
    · intro _; rfl
    · intro h _; subst h
      exfalso
      have hge : 1 < return_stack.ENTRY_GUARD.val := by
        unfold return_stack.ENTRY_GUARD core.num.Usize.MAX; scalar_tac
      scalar_tac
    · intro h _ _ _; scalar_tac
  · by_cases hd0 : depth = 0#usize
    · refine ⟨0#usize, by simp [hg1, hd0], by decide, ?_, ?_, ?_, ?_⟩ <;> scalar_tac
    · by_cases hcap : depth > 22#usize
      · refine ⟨0#usize, by simp [hg1, hd0, hcap], by decide, ?_, ?_, ?_, ?_⟩ <;> scalar_tac
      · by_cases he : guard = return_stack.ENTRY_GUARD
        · refine ⟨depth, by rw [ite_eq_right hg1, ite_eq_right hd0, ite_eq_right hcap, ite_eq_left he], by scalar_tac, ?_, ?_, ?_, ?_⟩
          · intro h; scalar_tac
          · intro h; rcases h with h | h <;> scalar_tac
          · intro _ _; rfl
          · intro _ hne _ _; exact absurd he hne
        · have pos : (1#usize).val ≤ depth.val := by scalar_tac
          obtain ⟨r, hr, hval, _⟩ := WP.spec_imp_exists (Usize.sub_bv_spec pos)
          refine ⟨r, by simp [hg1, hd0, hcap, he, hr], by scalar_tac, ?_, ?_, ?_, ?_⟩
          · intro h; scalar_tac
          · intro h; rcases h with h | h <;> scalar_tac
          · intro h _; exact absurd h he
          · intro _ _ _ _; exact hval

theorem peek_bounds (f : return_stack.Frames) (index limit min_sp : Usize)
    (matched : core.option.Option Usize)
    (oob : limit.val ≤ index.val ∨ 22 < limit.val) :
    f.peek index limit min_sp matched = ok .Stop := by
  unfold return_stack.Frames.peek return_stack.CAPACITY
  rcases oob with h | h
  · have hge : index ≥ limit := by scalar_tac
    simp [hge]
  · by_cases hge : index ≥ limit
    · simp [hge]
    · have hcap : limit > 22#usize := by scalar_tac
      simp [hge, hcap]

theorem peek_filters (f : return_stack.Frames) (index limit min_sp : Usize)
    (matched : core.option.Option Usize) (rec : return_stack.Record)
    (h : f.peek index limit min_sp matched = ok (.Frame rec)) :
    index.val < limit.val ∧ limit.val ≤ 22 ∧
      (matched = .None → min_sp.val ≤ rec.sp.val) ∧
      (∀ exact, matched = .Some exact → rec.sp = exact) := by
  unfold return_stack.Frames.peek return_stack.CAPACITY at h
  split at h
  · simp at h
  rename_i hlt
  split at h
  · simp at h
  rename_i hle
  obtain ⟨sp, _, h⟩ := unbind h
  cases matched with
  | none =>
    dsimp only at h
    split at h
    · simp at h
    rename_i hge
    obtain ⟨_, _, h⟩ := unbind h
    obtain ⟨_, _, h⟩ := unbind h
    obtain ⟨_, _, h⟩ := unbind h
    simp at h
    rcases h with rfl
    exact ⟨by scalar_tac, by scalar_tac, fun _ => by scalar_tac, fun _ h => by cases h⟩
  | some exact =>
    dsimp only at h
    split at h
    · simp at h
    rename_i heq
    obtain ⟨_, _, h⟩ := unbind h
    obtain ⟨_, _, h⟩ := unbind h
    obtain ⟨_, _, h⟩ := unbind h
    simp at h
    rcases h with rfl
    refine ⟨by scalar_tac, by scalar_tac, (fun h => by cases h), ?_⟩
    intro e he
    cases he
    scalar_tac

theorem peek_saved_return (f g : return_stack.Frames) (i limit min_sp : Usize)
    (site : U16) (sp pc carrier bias : Usize) (matched : core.option.Option Usize)
    (ilt : i.val < limit.val) (lle : limit.val ≤ 22)
    (ok_sp : (matched = .None ∧ min_sp.val ≤ sp.val) ∨ matched = .Some sp)
    (save : f.save i site sp pc carrier bias = ok (true, g)) :
    ∃ stored, g.peek i limit min_sp matched = ok (.Frame ⟨site, sp, stored, carrier⟩) ∧
      core.num.Usize.wrapping_add stored bias = ok pc := by
  unfold return_stack.Frames.save at save
  split at save
  · simp at save
  obtain ⟨stored, biasEq, save⟩ := unbind save
  obtain ⟨_, r, save⟩ := unbind save
  obtain ⟨_, c, save⟩ := unbind save
  obtain ⟨_, k, save⟩ := unbind save
  obtain ⟨_, s, save⟩ := unbind save
  simp at save
  subst g
  have hge : ¬i ≥ limit := by scalar_tac
  have hcap : ¬limit > return_stack.CAPACITY := by
    unfold return_stack.CAPACITY
    scalar_tac
  refine ⟨stored, ?_, ?_⟩
  · rcases ok_sp with ⟨rfl, hsp⟩ | rfl
    · have hlt : ¬sp < min_sp := by scalar_tac
      simp only [return_stack.Frames.peek, ite_eq_right hge, ite_eq_right hcap,
        written s, bind_ok, ite_eq_right hlt, written k, written r, written c]
    · simp only [return_stack.Frames.peek, ite_eq_right hge, ite_eq_right hcap,
        written s, bind_ok, bne_self_eq_false, Bool.false_eq_true, ite_false,
        written k, written r, written c]
  · simp [core.num.Usize.wrapping_sub, rust_primitives.arithmetic.wrapping_sub_usize] at biasEq
    subst stored
    simp [core.num.Usize.wrapping_add, rust_primitives.arithmetic.wrapping_add_usize]
    ext
    simp

theorem peek_preserved_after_save (f g : return_stack.Frames) (i j limit min_sp : Usize)
    (site : U16) (sp pc carrier bias : Usize) (matched : core.option.Option Usize)
    (ne : i ≠ j)
    (save : f.save j site sp pc carrier bias = ok (true, g)) :
    g.peek i limit min_sp matched = f.peek i limit min_sp matched := by
  unfold return_stack.Frames.save at save
  split at save
  · simp at save
  obtain ⟨_, _, save⟩ := unbind save
  obtain ⟨_, r, save⟩ := unbind save
  obtain ⟨_, c, save⟩ := unbind save
  obtain ⟨_, k, save⟩ := unbind save
  obtain ⟨_, s, save⟩ := unbind save
  simp at save
  subst g
  unfold return_stack.Frames.peek
  simp only [written_ne s ne, written_ne k ne, written_ne r ne, written_ne c ne]
theorem reserve_then_peek (f g : return_stack.Frames) (d next min_sp : Usize)
    (site : U16) (sp pc carrier bias : Usize)
    (push : return_stack.reserve_step d = ok (.Some next))
    (save : f.save d site sp pc carrier bias = ok (true, g))
    (ok_sp : min_sp.val ≤ sp.val) :
    return_stack.pending_depth 1#usize d = ok 0#usize ∧
    return_stack.pending_depth 1#usize next = ok 0#usize ∧
    return_stack.pending_depth return_stack.ENTRY_GUARD next = ok next ∧
    (∀ leave_guard : Usize, 1 < leave_guard.val → leave_guard ≠ return_stack.ENTRY_GUARD →
      return_stack.pending_depth leave_guard next = ok d) ∧
    ∃ stored, g.peek d next min_sp .None = ok (.Frame ⟨site, sp, stored, carrier⟩) ∧
      core.num.Usize.wrapping_add stored bias = ok pc := by
  obtain ⟨hd, hnext, _⟩ := drain d next push
  obtain ⟨n1, h1, _, hg1, _, _, _⟩ := pending_depth_spec 1#usize d
  obtain ⟨n2, h2, _, hg2, _, _, _⟩ := pending_depth_spec 1#usize next
  obtain ⟨n3, h3, _, _, _, he3, _⟩ := pending_depth_spec return_stack.ENTRY_GUARD next
  have hn1 : n1 = 0#usize := UScalar.eq_of_val_eq (hg1 (by decide))
  have hn2 : n2 = 0#usize := UScalar.eq_of_val_eq (hg2 (by decide))
  have hn3 : n3 = next := UScalar.eq_of_val_eq (he3 rfl (by omega))
  refine ⟨hn1 ▸ h1, hn2 ▸ h2, hn3 ▸ h3, ?_, ?_⟩
  · intro lg hlg hne
    obtain ⟨n4, h4, _, _, _, _, hl4⟩ := pending_depth_spec lg next
    have hn4 : n4 = d := UScalar.eq_of_val_eq (by
      have := hl4 hlg hne (by omega) (by omega)
      omega)
    exact hn4 ▸ h4
  · exact peek_saved_return f g d next min_sp site sp pc carrier bias .None
      (by omega) (by omega) (Or.inl ⟨rfl, ok_sp⟩) save
theorem owns_frame_spec (saved current : Usize) (tls_owns : Bool) :
    return_stack.owns_frame false true saved current tls_owns = ok tls_owns ∧
    return_stack.owns_frame false false saved current tls_owns = ok tls_owns ∧
    return_stack.owns_frame true true saved saved tls_owns = ok true ∧
    (saved ≠ current → return_stack.owns_frame true true saved current tls_owns = ok false) ∧
    return_stack.owns_frame true false saved current tls_owns = ok false ∧
    (∀ owns, return_stack.owns_frame true true saved saved tls_owns = ok owns →
      return_stack.action saved saved true owns = ok .Return) ∧
    (current < saved → ∀ owns, return_stack.owns_frame true false saved current tls_owns = ok owns →
      return_stack.action saved current false owns = ok .Keep) ∧
    (saved ≤ current → ∀ owns, return_stack.owns_frame true false saved current tls_owns = ok owns →
      return_stack.action saved current false owns = ok .Prune) := by
  refine ⟨rfl, rfl, by simp [return_stack.owns_frame], ?_, rfl, ?_, ?_, ?_⟩
  · intro hne
    simp [return_stack.owns_frame, hne]
  · intro owns ho
    simp [return_stack.owns_frame] at ho
    subst owns
    simp [return_stack.action]
  · intro hlt owns ho
    simp [return_stack.owns_frame] at ho
    subst owns
    have hnotlt : ¬saved < current := by scalar_tac
    have hneq : saved ≠ current := by scalar_tac
    simp [return_stack.action, return_stack.bypassed, hnotlt, hneq]
  · intro hle owns ho
    simp [return_stack.owns_frame] at ho
    subst owns
    by_cases hlt : saved < current
    · simp [return_stack.action, return_stack.bypassed, hlt]
    · have heq : saved = current := by scalar_tac
      simp [return_stack.action, return_stack.bypassed, heq]

theorem peek_top_saved (f g : return_stack.Frames) (i d : Usize) (site : U16)
    (sp pc carrier bias : Usize) (any_tls_owns : Bool)
    (push : return_stack.reserve_step i = ok (.Some d))
    (save : f.save i site sp pc carrier bias = ok (true, g)) :
    f.peek_top 0#usize = ok .None ∧
    g.peek_top d = ok (.Some (site, sp)) ∧
    return_stack.owns_frame true true sp sp any_tls_owns = ok true ∧
    ∃ stored, g.top d sp true true = ok (.Some (⟨site, sp, stored, carrier⟩, true)) ∧
      core.num.Usize.wrapping_add stored bias = ok pc := by
  obtain ⟨hi, hd, pop⟩ := drain i d push
  unfold return_stack.release_step at pop
  split at pop
  · simp at pop
  rename_i nz
  split at pop
  · simp at pop
  rename_i le
  obtain ⟨j, sub, eq⟩ := unbind pop
  simp at eq
  subst j
  have hsave := save
  unfold return_stack.Frames.save at save
  split at save
  · simp at save
  obtain ⟨_, _, save⟩ := unbind save
  obtain ⟨_, r, save⟩ := unbind save
  obtain ⟨_, c, save⟩ := unbind save
  obtain ⟨_, k, save⟩ := unbind save
  obtain ⟨_, s, save⟩ := unbind save
  simp at save
  subst g
  refine ⟨by simp [return_stack.Frames.peek_top], ?_, by simp [return_stack.owns_frame],
          saved_return f _ i d site sp pc carrier bias sp push hsave⟩
  simp only [return_stack.Frames.peek_top, ite_eq_right nz, ite_eq_right le, sub, bind_ok,
    written k, written s]

end Retention
