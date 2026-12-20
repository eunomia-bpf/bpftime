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
