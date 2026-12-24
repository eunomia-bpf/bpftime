-- A conservative intraprocedural semantics for Charon's unstructured MIR.
-- Every branch and unwind edge is possible. Operations include the original
-- operands, in evaluation order, so traces can be refined by value semantics.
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

inductive Walk (f : Body) : Nat → List Block → Nat → Prop where
  | nil (i) : Walk f i [] i
  | step {i j k b trace} : f.code[i]? = some b → j ∈ b.next →
      Walk f j trace k → Walk f i (b :: trace) k

theorem in_bounds (f : Body) {i trace k} (path : Walk f i trace k)
    (start : i < f.code.length) : k < f.code.length := by
  induction path with
  | nil => exact start
  | step atBlock edge _ ih =>
    have valid := f.valid
    simp only [closed, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at valid
    exact ih (valid.2 _ (List.mem_of_getElem? atBlock) _ edge)

-- A cut is closed under every successor up to the first required event.
def cut (f : Body) (required : String) (forbidden : Nat) (region : List Nat) : Bool :=
  region.contains 0 && region.all fun i =>
    match f.code[i]? with
    | none => false
    | some b => i != forbidden &&
        (b.event == required || b.next.all region.contains)

theorem precedes (f : Body) (required : String) (forbidden : Nat) (region : List Nat)
    (certificate : cut f required forbidden region = true)
    {trace} (path : Walk f 0 trace forbidden) : ∃ a ∈ trace, a.event = required := by
  simp only [cut, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at certificate
  suffices ∀ i, Walk f i trace forbidden → i ∈ region → ∃ a ∈ trace, a.event = required from
    this 0 path certificate.1
  clear path
  intro i walk
  generalize eq : forbidden = k at walk
  induction walk with
  | nil i =>
    intro mem
    have h := certificate.2 i mem
    subst i
    cases hx : f.code[forbidden]? <;> simp [hx] at h
  | @step i j k a t block edge _ ih =>
    intro mem
    by_cases found : a.event = required
    · exact ⟨a, by simp, found⟩
    have h := certificate.2 i mem
    simp [block, found] at h
    obtain ⟨x,hx,eq⟩ := ih eq (h.2 _ edge)
    exact ⟨x, List.mem_cons_of_mem _ hx, eq⟩

def Requires (f : Body) (pc : Nat) (event prerequisite : String) : Prop :=
  (f.code[pc]?).map Block.event = some event ∧
  ∀ trace, Walk f 0 trace pc → ∃ a ∈ trace, a.event = prerequisite

end Flow
