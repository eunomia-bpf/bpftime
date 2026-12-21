namespace Retention
-- A mathematical specification of the Rust retention and reservation boundary.
-- This file is not generated from Rust and does not prove assembly behavior.
inductive State where
  | prepared | enabled | disabled | reclaimed
  deriving DecidableEq

def reclaim (s : State) (quiescent : Bool) (active : Nat) : Option State :=
  match s, quiescent, active with
  | .disabled, true, 0 => some .reclaimed
  | _, _, _ => none

theorem reclaim_requires_quiescence (s : State) (q : Bool) (n : Nat)
    (h : reclaim s q n = some .reclaimed) :
    s = .disabled ∧ q = true ∧ n = 0 := by
  cases s <;> cases q <;> cases n <;> simp_all [reclaim]

def reserve (depth : Nat) : Option Nat :=
  if depth < 64 then some (depth + 1) else none

theorem reservation_round_trip (n : Nat) (h : n < 64) :
    (reserve n).map (fun d => d - 1) = some n := by
  simp [reserve, h]

theorem displacement_reconstructs (target next : Int) :
    next + (target - next) = target := by omega

inductive Stage where
  | beforeCount | active | afterCount
  deriving DecidableEq

def activeCount (threads : List Stage) := threads.count .active

-- The list includes every outstanding execution, including pending returns.
def safeToFree (sealed : Bool) (threads : List Stage) : Prop :=
  sealed = true ∧ ∀ t, t ∉ threads

theorem counter_hazard :
    ∃ threads, activeCount threads = 0 ∧ ¬safeToFree true threads := by
  exact ⟨[.beforeCount, .afterCount], by decide, fun h => h.2 .beforeCount (by simp)⟩

def quiescent (sealed : Bool) (threads : List Stage) :=
  sealed && threads.all (· == .active)

theorem safe_reclaim (sealed : Bool) (threads : List Stage)
    (hq : quiescent sealed threads = true) (hz : activeCount threads = 0) :
    reclaim .disabled (quiescent sealed threads) (activeCount threads) = some .reclaimed ∧
    safeToFree sealed threads := by
  refine ⟨by rw [hq, hz]; rfl, ?_⟩
  simp [quiescent] at hq
  refine ⟨hq.1, fun t ht => ?_⟩
  have eq := hq.2 t ht
  subst t
  exact (List.count_eq_zero.mp hz) ht

def push (f : α) (xs : List α) : Option (List α) :=
  if xs.length < 64 then some (f :: xs) else none

def pop : List α → Option (α × List α)
  | [] => none
  | f :: xs => some (f, xs)

theorem lifo (f : α) (xs ys : List α) (h : push f xs = some ys) :
    ys.length ≤ 64 ∧ pop ys = some (f, xs) := by
  unfold push at h
  split at h
  · cases h
    exact ⟨by simp; omega, rfl⟩
  · contradiction

theorem overflow (f : α) (xs : List α) (h : xs.length ≥ 64) : push f xs = none := by
  simp [push, Nat.not_lt.mpr h]

-- One TLS stack and the registry as observed by serialized control calls.
-- A release store replaces a callback. Each acquire samples one whole value.
abbrev Index := Fin 64
abbrev Callback := Option Nat
structure Slot where
  owner : Nat
  leave : Callback
  active : Nat
abbrev Table := Index → Slot
abbrev Frames := List (Index × Nat)

def update (t : Table) (i : Index) (slot : Slot) : Table :=
  fun j => if j = i then slot else t j

def setLeave (t : Table) (i : Index) (cb : Callback) :=
  update t i {t i with leave := cb}

def enter (t : Table) (i : Index) (fs : Frames) (link stub : Nat) :=
  match (t i).leave, push (i,link) fs with
  | some _, some next => (stub, next, update t i {t i with active := (t i).active + 1})
  | _, _ => (link, fs, t)

def resume (t : Table) (fs : Frames) :=
  (pop fs).map fun ((i,link),rest) =>
    (link, (t i).owner, (t i).leave, rest, update t i {t i with active := (t i).active - 1})

theorem entry_only (t : Table) (i : Index) (fs : Frames) (link stub : Nat)
    (off : (t i).leave = none) : enter t i fs link stub = (link, fs, t) := by
  simp [enter, off]

theorem upgrade (t : Table) (i : Index) (fs : Frames) (link stub cb : Nat)
    (room : fs.length < 64) :
    let u := setLeave t i (some cb)
    enter u i fs link stub =
      (stub, (i,link)::fs, update u i {u i with active := (u i).active + 1}) := by
  simp [enter, setLeave, update, push, room]

theorem return_after_update (t : Table) (i : Index) (fs : Frames) (link stub cb : Nat)
    (now : Callback) (room : fs.length < 64) :
    let (_,stack,u) := enter (setLeave t i (some cb)) i fs link stub
    resume (setLeave u i now) stack = some (link, (t i).owner, now, fs, setLeave t i now) := by
  rw [upgrade t i fs link stub cb room]
  simp [resume, pop, setLeave, update, funext_iff]
  intro j
  split <;> simp_all

theorem downgrade (t : Table) (i : Index) (fs : Frames) (link stub cb : Nat)
    (room : fs.length < 64) :
    let (_,stack,u) := enter (setLeave t i (some cb)) i fs link stub
    resume (setLeave u i none) stack = some (link, (t i).owner, none, fs, setLeave t i none) :=
  return_after_update t i fs link stub cb none room

inductive Control where
  | publish (i : Index) (cb : Callback)
  | reuse (i : Index) (state : State) (quiet : Bool) (newSlot : Slot)

def control (t : Table) : Control → Table
  | .publish i cb => setLeave t i cb
  | .reuse i state quiet slot =>
    if reclaim state quiet (t i).active = some .reclaimed then update t i slot else t

theorem return_sites_pinned (i : Index) (ops : List Control) (t : Table)
    (pin : 0 < (t i).active) :
    ((ops.foldl control t) i).owner = (t i).owner ∧
    ((ops.foldl control t) i).active = (t i).active := by
  induction ops generalizing t with
  | nil => exact ⟨rfl,rfl⟩
  | cons op ops ih =>
    have stable : (control t op i).owner = (t i).owner ∧
        (control t op i).active = (t i).active := by
      cases op with
      | publish j cb => by_cases h : i = j <;> simp [control,setLeave,update,h]
      | reuse j state quiet slot =>
        by_cases h : i = j
        · subst j
          have blocked : reclaim state quiet (t i).active ≠ some .reclaimed := by
            intro ok
            exact (Nat.ne_of_gt pin) (reclaim_requires_quiescence _ _ _ ok).2.2
          simp [control,blocked]
        · simp [control]
          split <;> simp [update,h]
    have rest := ih (control t op) (by rw [stable.2]; exact pin)
    exact ⟨rest.1.trans stable.1,rest.2.trans stable.2⟩
end Retention
