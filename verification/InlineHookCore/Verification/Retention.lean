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
