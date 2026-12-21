import Std

namespace Interleaving

-- A reserved but uninitialized slot already belongs to the interrupted call.
structure Thread where
  guard : Bool
  depth : Nat
  slots : Nat → Nat
  peers : Nat
  pc : Nat

def ForkClone (t : Thread) := {t with peers := 0}

def reserve (t : Thread) : Thread := {t with depth := t.depth+1}
def install (t : Thread) (v : Nat) : Thread :=
  {t with slots := fun i => if i+1 = t.depth then v else t.slots i}
def release (t : Thread) := {t with depth := t.depth-1}

def protects (a b : Thread) : Prop :=
  a.guard = b.guard ∧ a.depth = b.depth ∧ a.pc = b.pc ∧
  ∀ i, i < a.depth → a.slots i = b.slots i

-- Signal delivery stacks a fresh machine context. Normal signal return
-- restores the interrupted PC. No nonlocal exits are included.
inductive AsyncSignal : Thread → Thread → Prop
  | guarded (t) (h : t.guard = true) : AsyncSignal t t
  | full (t) (h : 64 ≤ t.depth) : AsyncSignal t t
  | clone (t) : AsyncSignal t (ForkClone t)
  | callback (t u : Thread) (free : t.guard = false)
      (nested : AsyncSignal {t with guard := true} u) :
      AsyncSignal t {u with guard := false}
  | frame (t u v : Thread) (word : Nat) (room : t.depth < 64)
      (before : AsyncSignal (reserve t) u)
      (after : AsyncSignal (install u word) v) : AsyncSignal t (release v)
  | uninterrupted (t) : AsyncSignal t t
  | seq {t u v} (first : AsyncSignal t u) (second : AsyncSignal u v) : AsyncSignal t v

theorem signal_safe {t u} (h : AsyncSignal t u) : protects t u := by
  induction h with
  | guarded | full | uninterrupted | clone => exact ⟨rfl,rfl,rfl,fun _ _ => rfl⟩
  | callback t u free _ ih => exact ⟨free,ih.2⟩
  | seq _ _ a b =>
    exact ⟨a.1.trans b.1,a.2.1.trans b.2.1,a.2.2.1.trans b.2.2.1,
      fun i hi => (a.2.2.2 i hi).trans (b.2.2.2 i (a.2.1 ▸ hi))⟩
  | frame t u v word room _ _ a b =>
    simp only [protects,reserve,install,release] at *
    obtain ⟨g,d,p,s⟩ := a
    obtain ⟨g',d',p',s'⟩ := b
    refine ⟨g.trans g',by omega,p.trans p',?_⟩
    intro i hi
    have e := s' i (by omega)
    rw [ite_eq_right (by omega : i+1 ≠ u.depth)] at e
    exact (s i (by omega)).trans e

-- The hot path neither consults peers nor waits for the guard to clear.
inductive Action where
  | enter | store (word : Nat) | pop | acquire | clear | advance
def step (t : Thread) (a : Action) :=
  let u := match a with
    | .enter => reserve t
    | .store w => install t w
    | .pop => release t
    | .acquire => {t with guard := true}
    | .clear => {t with guard := false}
    | .advance => t
  {u with pc := t.pc+1}

theorem clone_commutes (t : Thread) (actions : List Action) :
    actions.foldl step (ForkClone t) = ForkClone (actions.foldl step t) := by
  induction actions generalizing t with
  | nil => rfl
  | cons a l ih =>
    have e : step (ForkClone t) a = ForkClone (step t a) := by cases a <;> rfl
    simp only [List.foldl_cons,e,ih]

theorem progress_after_fork (t : Thread) (actions : List Action) :
    (actions.foldl step (ForkClone t)).pc = t.pc + actions.length := by
  induction actions generalizing t with
  | nil => rfl
  | cons a l ih =>
    have e : step (ForkClone t) a = ForkClone (step t a) := by cases a <;> rfl
    rw [List.foldl_cons,e,ih,List.length_cons]
    change t.pc+1+l.length = _
    omega

theorem arbitrary_cut (t : Thread) (prefixOps : List Action) (u : Thread)
    (h : AsyncSignal (prefixOps.foldl step t) u) :
    protects (prefixOps.foldl step t) u := signal_safe h
end Interleaving
