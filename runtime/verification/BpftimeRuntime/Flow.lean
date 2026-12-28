namespace Flow

structure Block where
  event : String
  next : List Nat
  operations : String

def closed (code : List Block) : Bool :=
  !code.isEmpty && code.all fun b => b.next.all (· < code.length)

structure Body where
  code : List Block
  valid : closed code = true

inductive Walk (f : Body) : Nat → List Nat → Nat → Prop
  | nil (i) : Walk f i [] i
  | step {i j k b trace} : f.code[i]? = some b → j ∈ b.next →
      Walk f j trace k → Walk f i (i :: trace) k

theorem in_bounds {f : Body} {i t k} (path : Walk f i t k)
    (start : i < f.code.length) : k < f.code.length := by
  induction path with
  | nil => exact start
  | step here edge _ ih =>
    have valid := f.valid
    simp only [closed, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at valid
    exact ih (valid.2 _ (List.mem_of_getElem? here) _ edge)
end Flow

namespace Flow

def event (f : Body) (pc : Nat) := (f.code[pc]?).map Block.event
def ops (f : Body) (pc : Nat) := (f.code[pc]?).map Block.operations

-- Every successor stays inside the region until the required block executes.
def cut (f : Body) (start target : Nat) (stop : List Nat) (region : List Nat) : Bool :=
  region.contains start && region.all fun i =>
    match f.code[i]? with
    | none => false
    | some b => i != target && (stop.contains i || b.next.all region.contains)

theorem cut_sound {f start target stop region}
    (cert : cut f start target stop region = true)
    {t} (path : Walk f start t target) : ∃ i ∈ t, i ∈ stop := by
  simp only [cut, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at cert
  obtain ⟨mem,rest⟩ := cert
  generalize eq : target = k at path
  induction path with
  | nil i =>
    subst i
    have h := rest _ mem
    cases hx : f.code[target]? <;> simp [hx] at h
  | @step i j k b t atBlock edge _ ih =>
    by_cases h : i ∈ stop
    · exact ⟨i, by simp, h⟩
    have c := rest i mem
    simp [atBlock,h] at c
    obtain ⟨n,hn,he⟩ := ih (c.2 _ edge) eq
    exact ⟨n, List.mem_cons_of_mem _ hn, he⟩

def Requires (f : Body) (start target : Nat) (effect : String)
    (prior : Nat) (guard : String) : Prop :=
  event f target = some effect ∧ event f prior = some guard ∧
  ∀ t, Walk f start t target → prior ∈ t

theorem requires_of_cut {f start target effect prior guard} (region : List Nat)
    (h : event f target = some effect ∧ event f prior = some guard ∧
      cut f start target [prior] region = true) :
    Requires f start target effect prior guard := by
  refine ⟨h.1,h.2.1,fun _ path => ?_⟩
  obtain ⟨_,mem,he⟩ := cut_sound h.2.2 path
  simpa [List.mem_singleton.mp he] using mem

def Excludes (f : Body) (start target : Nat) : Prop := ∀ t, ¬Walk f start t target

theorem excludes_walk {f start target} (region : List Nat)
    (h : cut f start target [] region = true) : Excludes f start target := by
  intro t path
  obtain ⟨_,_,he⟩ := cut_sound h path
  simp at he

end Flow
