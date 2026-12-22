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
end Retention
