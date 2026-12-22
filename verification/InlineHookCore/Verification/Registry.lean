import InlineHookCore.Verification.Planning
namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM registry
set_option maxHeartbeats 2000000
private theorem find_loop_sound (r r' : Registry) (id i j : Usize)
    (h : r.find_loop id i = ok (r',j)) :
    r' = r ∧ (j.val < 1024 →
      ∃ e, Array.index_usize r.slots j = ok e ∧ e.generation = id) := by
  unfold Registry.find_loop at h
  unfold loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  simp only [Registry.find_loop.body,CAPACITY] at hs
  split at hs
  case isFalse =>
    simp at hs
    subst step
    simp at h
    obtain ⟨rfl,rfl⟩ := h
    exact ⟨rfl,by intros; scalar_tac⟩
  obtain ⟨e,he,hs⟩ := unbind hs
  split at hs
  · rename_i eq
    simp at hs
    subst step
    simp at h
    obtain ⟨rfl,rfl⟩ := h
    exact ⟨rfl,fun _ => ⟨e,he,eq⟩⟩
  obtain ⟨k,hk,hs⟩ := unbind hs
  have := value Usize.add_spec hk
  simp at hs
  subst step
  exact find_loop_sound r r' id k j h
termination_by 1024 - i.val
decreasing_by scalar_tac

theorem find_index (r : Registry) (id i : Usize) (e : Entry)
    (h : r.find id = ok (.Ok (i,e))) :
    id ≠ 0#usize ∧ i.val < 1024 ∧ ∃ f, Array.index_usize r.slots i = ok f ∧ f.generation = id := by
  unfold Registry.find at h
  split at h
  · simp at h
  rename_i nz
  obtain ⟨⟨other,j⟩,hj,rest⟩ := unbind h
  obtain ⟨rfl,good⟩ := find_loop_sound _ _ _ _ _ hj
  simp [core.array.Array.as_slice,rust_primitives.slice.array_as_slice,
    core.slice.Slice.get,core.Usize.Insts.CoreSliceIndexSliceIndexSliceT.get,
    rust_primitives.slice.slice_length] at rest
  split at rest
  · obtain ⟨v,hv,rest⟩ := unbind rest
    obtain ⟨x,_,hv⟩ := unbind hv
    simp at hv
    subst v
    simp [core.option.Option.ok_or,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at rest
    obtain ⟨rfl,rfl⟩ := rest
    exact ⟨nz,by scalar_tac,good (by scalar_tac)⟩
  · simp [core.option.Option.ok_or,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at rest

theorem find_generation (r : Registry) (id i : Usize) (e : Entry)
    (h : r.find id = ok (.Ok (i,e))) :
    id ≠ 0#usize ∧ ∃ f, r.slots.val[i.val]? = some f ∧ f.generation = id := by
  obtain ⟨nz,_,f,hf,eq⟩ := find_index _ _ _ _ h
  refine ⟨nz,f,?_,eq⟩
  unfold Array.index_usize at hf
  split at hf
  · simp at hf
  rename_i x hx
  simp at hf
  subst x
  exact hx

theorem reserve_update (r r' : Registry) (site t g id : Usize)
    (h : r.reserve site t g = ok (.Ok id,r')) :
    ∃ i : Usize, r'.slots.val = r.slots.val.set i.val ⟨site,t,g,id⟩ := by
  unfold Registry.reserve at h
  split at h
  · simp at h
  obtain ⟨v,hv,h⟩ := unbind h
  cases v with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok pair =>
    obtain ⟨i,n⟩ := pair
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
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
    obtain ⟨rfl,rfl⟩ := h
    exact ⟨i,by simp [Array.from_slice]⟩

-- Abstract only the serialization order. Each mutation is witnessed by the
-- extracted operation, including its returned registry and generation.
inductive RegistryOp where
  | reserve (site target got id : Usize)
  | remove (id site : Usize)
  | lookup (id : Usize)

inductive History : Registry → List RegistryOp → Registry → Prop where
  | start (r) : History r [] r
  | reserve {r ops a b site target got id} :
      History r ops a → a.reserve site target got = ok (.Ok id,b) →
      History r (.reserve site target got id :: ops) b
  | remove {r ops a b id site} :
      History r ops a → a.take id = ok (.Ok site,b) →
      History r (.remove id site :: ops) b
  | lookup {r ops a id} : History r ops a → History r (.lookup id :: ops) a

def Held (r : Registry) (k : Nat) (id : Usize) : Prop :=
  ∃ e, r.slots.val[k]? = some e ∧ e.generation = id

structure SafeSlots (r : Registry) (ops : List RegistryOp) : Prop where
  bound : ∀ k id, Held r k id → id.val ≤ r.epoch.val
  unique : ∀ k j id, id ≠ 0#usize → Held r k id → Held r j id → k = j
  retired : ∀ id site, RegistryOp.remove id site ∈ ops →
    id ≠ 0#usize ∧ id.val ≤ r.epoch.val ∧ ∀ k, ¬ Held r k id

private theorem updated {a b : Registry} {i k : Nat} {e : Entry} {id : Usize}
    (eq : b.slots.val = a.slots.val.set i e) (h : Held b k id) :
    (k = i ∧ e.generation = id) ∨ (k ≠ i ∧ Held a k id) := by
  obtain ⟨f,hf,gen⟩ := h
  rw [eq,List.getElem?_set] at hf
  split at hf
  · split at hf
    · simp at hf
      subst f
      exact .inl ⟨by omega,gen⟩
    · cases hf
  · exact .inr ⟨by omega,f,hf,gen⟩

theorem safe_history {r b : Registry} {ops : List RegistryOp}
    (empty : ∀ k id, Held r k id → id = 0#usize)
    (trace : History r ops b) : SafeSlots b ops := by
  induction trace with
  | start =>
    constructor
    · intro k id held
      rw [empty k id held]
      exact Nat.zero_le _
    · intro k j id nz hk
      exact (nz (empty k id hk)).elim
    · simp
  | lookup _ ih =>
    exact ⟨ih.bound,ih.unique,by simpa using ih.retired⟩
  | @reserve ops a b site target got fresh _ h ih =>
    obtain ⟨epoch,next,_⟩ := reserve_epoch _ _ _ _ _ _ h
    obtain ⟨i,eq⟩ := reserve_update _ _ _ _ _ _ h
    have classify (k id) (held : Held b k id) :
        (k = i.val ∧ fresh = id) ∨ (id.val ≤ a.epoch.val ∧ Held a k id) := by
      rcases updated eq held with new|old
      · exact .inl new
      · exact .inr ⟨ih.bound _ _ old.2,old.2⟩
    have newer := congrArg UScalar.val epoch
    constructor
    · intro k id hk
      rcases classify k id hk with ⟨_,rfl⟩|⟨le,_⟩ <;> omega
    · intro k j id nz hk hj
      rcases classify k id hk with ⟨hk',e⟩|⟨le,hk'⟩ <;>
        rcases classify j id hj with ⟨hj',f⟩|⟨le',hj'⟩
      · exact hk'.trans hj'.symm
      · subst id; omega
      · subst id; omega
      · exact ih.unique _ _ _ nz hk' hj'
    · intro id addr removed
      simp at removed
      obtain ⟨nonzero,le,no⟩ := ih.retired id addr removed
      refine ⟨nonzero,by omega,?_⟩
      intro k hk
      rcases classify k id hk with ⟨_,rfl⟩|old
      · omega
      · exact no k old.2
  | @remove ops a b gone site _ h ih =>
    have epoch := (release_epoch _ _ _ _ h).1
    obtain ⟨i,e,hf,_,eq⟩ := release_clears _ _ _ _ h
    obtain ⟨nz,found⟩ := find_generation _ _ _ _ hf
    have old (k id) (ne : id ≠ 0#usize) (held : Held b k id) :
        k ≠ i.val ∧ Held a k id := by
      rcases updated eq held with new|prev
      · exact (ne (by simpa [EMPTY] using new.2.symm)).elim
      · exact prev
    constructor
    · intro k id hk
      rw [epoch]
      by_cases z : id = 0#usize
      · rw [z]; exact Nat.zero_le _
      exact ih.bound _ _ (old k id z hk).2
    · intro k j id ne hk hj
      exact ih.unique k j id ne (old _ _ ne hk).2 (old _ _ ne hj).2
    · intro id addr removed
      rw [epoch]
      simp only [List.mem_cons,RegistryOp.remove.injEq] at removed
      rcases removed with ⟨rfl,rfl⟩|prev
      · refine ⟨nz,ih.bound _ _ found,?_⟩
        intro k hk
        obtain ⟨ne,live⟩ := old _ _ nz hk
        exact ne (ih.unique _ _ _ nz live found)
      · obtain ⟨nonzero,le,no⟩ := ih.retired id addr prev
        exact ⟨nonzero,le,fun k hk => no k (old _ _ nonzero hk).2⟩

theorem history_rejection {r b : Registry} {ops : List RegistryOp}
    (empty : ∀ k id, Held r k id → id = 0#usize) (trace : History r ops b) :
    (b.slots.val.filter (fun e => e.site != 0#usize)).length ≤ 1024 ∧
    (∀ id site, RegistryOp.remove id site ∈ ops →
      (∀ i e, b.find id ≠ ok (.Ok (i,e))) ∧
      (∀ addr next, b.take id ≠ ok (.Ok addr,next))) ∧
    (∀ (k : Usize) e target got, k.val < 1024 → Array.index_usize b.slots k = ok e →
      conflicts e target got = ok true →
      ∀ addr id next, b.reserve addr target got ≠ ok (.Ok id,next)) := by
  have safe := safe_history empty trace
  refine ⟨(List.length_filter_le _ _).trans (by simp),?_,?_⟩
  · intro id site removed
    have miss (i e) (h : b.find id = ok (.Ok (i,e))) : False :=
      (safe.retired id site removed).2.2 i.val (find_generation _ _ _ _ h).2
    refine ⟨miss,?_⟩
    intro addr next h
    obtain ⟨_,i,e,hf,_⟩ := release_epoch _ _ _ _ h
    exact miss i e hf
  · intro k e target got lt he conflict addr id next h
    have clean := (reserve_epoch _ _ _ _ _ _ h).2.2 k e lt he
    rw [conflict] at clean
    simp at clean

end inline_hook_core
