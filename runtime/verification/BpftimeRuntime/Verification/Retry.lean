import BpftimeRuntime.Runtime
import BpftimeRuntime.Extraction.Funs

namespace Flow
open Flow.Runtime bpftime_runtime.shm.lock
set_option maxHeartbeats 1000000

-- A nonnegative potential pays for every step, including cleanup edges.
def pays (f : Body) (cost credit rank : Nat → Nat) : Bool :=
  (List.range f.code.length).all fun i =>
    match f.code[i]? with
    | none => false
    | some b => b.next.all fun j => cost i + rank j ≤ rank i + credit i

theorem account {f : Body} {cost credit rank : Nat → Nat}
    (cert : pays f cost credit rank = true)
    {total budget : List Nat → Nat}
    (empty : total [] = 0)
    (step : ∀ i t, total (i :: t) = total t + cost i)
    (pay : ∀ i t, budget (i :: t) = budget t + credit i)
    {i t k} (path : Walk f i t k) : total t ≤ rank i + budget t := by
  induction path with
  | nil => simp [empty]
  | @step i j k b t atBlock edge _ ih =>
    have valid : i < f.code.length := by
      apply Nat.lt_of_not_ge; intro h
      simp [List.getElem?_eq_none h] at atBlock
    have ok := List.all_eq_true.mp cert i (List.mem_range.mpr valid)
    simp [atBlock] at ok
    have bound := ok j edge
    rw [step,pay]
    omega

def visit (pc i : Nat) := if i == pc then 1 else 0

theorem charge {pc init : Nat} (region : List Nat)
    (cert : pays shm_lock_retry (visit pc) (visit init)
      (fun i => if region.contains i then 1 else 0) = true ∧ region.contains 0 = false)
    {t k} (p : Walk shm_lock_retry 0 t k) : t.count pc ≤ t.count init := by
  have h := account (total := List.count pc) (budget := List.count init) cert.1 rfl
    (fun _ _ => List.count_cons) (fun _ _ => List.count_cons) p
  simp only [cert.2] at h; simpa using h

def potential (i : Nat) : Nat :=
  [7,6,5,4,0,13,12,11,10,0,28,27,26,25,0,26,25,24,23,22,21,20,19,4,3,2,
   1,2,1,0,0,18,17,16,15,14,13,10,9,8,7,4,3,2,1,0,6,13,12,0,23,0,0,0,0][i]?.getD 0

theorem progress {t k} (p : Walk shm_lock_retry 0 t k) :
    t.length ≤ 7 + 55 * (t.count 4 + t.count 9 + t.count 49) := by
  apply account (cost := fun _ => 1) (rank := potential)
    (credit := fun i => 55 * (visit 4 i + visit 9 i + visit 49 i))
    (total := List.length) (budget := fun s => 55 * (s.count 4 + s.count 9 + s.count 49))
    _ rfl (fun _ _ => rfl) _ p
  · decide +kernel
  · intro i s
    simp only [List.count_cons, visit]
    omega

-- A range receives fresh fuel at construction. A successful next consumes
-- one unit. Early break, a failed next and any prefix are permitted.
inductive Iterates (init item limit : Nat) : Nat → List Nat → Prop
  | nil {fuel} : Iterates init item limit fuel []
  | reset {fuel t n} : init ≠ item → n ≤ limit → Iterates init item limit n t →
      Iterates init item limit fuel (init :: t)
  | yield {fuel t} : Iterates init item limit fuel t →
      Iterates init item limit (fuel+1) (item :: t)
  | other {fuel t i} : i ≠ item → Iterates init item limit fuel t →
      Iterates init item limit fuel (i :: t)

theorem range_bound {init item limit fuel t} (h : Iterates init item limit fuel t) :
    t.count item ≤ fuel + limit * t.count init := by
  induction h with
  | nil => simp
  | reset neq bound _ ih =>
    simp [neq, Nat.mul_add]
    omega
  | yield _ ih =>
    simp [List.count_cons, Nat.mul_add]
    omega
  | other neq _ ih =>
    simp [List.count_cons, neq, Nat.mul_add]
    omega

structure RangeSemantics (stripe : Bool) (n : Nat) (t : List Nat) : Prop where
  batches : Iterates 0 4 DEFAULT_TRYLOCK_ATTEMPTS 0 t
  attempts : Iterates 5 9 (if stripe then DEFAULT_TRYLOCK_ATTEMPTS else max n 1) 0 t
  delay : Iterates 17 49 (if stripe then 45 else 1) 0 t
  -- With no stripe both reads of generation are None. Block 46 is the unequal edge.
  stable : stripe = false → 46 ∉ t

theorem batch_bound {t k} (p : Walk shm_lock_retry 0 t k) :
    t.count 0 ≤ 1 ∧ t.count 4 ≤ 1 + t.count 46 := by
  constructor
  · exact account (total := List.count 0) (budget := fun _ => 0)
      (cost := visit 0) (credit := fun _ => 0) (rank := visit 0)
      (by decide +kernel) rfl (fun _ _ => List.count_cons) (fun _ _ => rfl) p
  · exact account (total := List.count 4) (budget := List.count 46)
      (cost := visit 4) (credit := visit 46) (rank := fun i => if i ≤ 4 then 1 else 0)
      (by decide +kernel) rfl (fun _ _ => List.count_cons) (fun _ _ => List.count_cons) p

theorem bounded_retry {t k} (stripe : Bool) (n : Nat) (byte : n < 256)
    (p : Walk shm_lock_retry 0 t k) (ranges : RangeSemantics stripe n t) :
    1 ≤ max n 1 ∧ max n 1 ≤ 255 ∧ DEFAULT_TRYLOCK_ATTEMPTS = 16 ∧
    t.count 21 ≤ (if stripe then 256 else max n 1) ∧ t.length ≤ 648567 := by
  have b := charge (pc := 5) (init := 4) [5] (by decide +kernel) p
  have d := charge (pc := 17) (init := 9) [10,11,12,13,15,16,17] (by decide +kernel) p
  have a := charge (pc := 21) (init := 9) [10,11,12,13,15,16,17,18,19,20,21,49,50]
    (by decide +kernel) p
  have l := progress p
  obtain ⟨entry,loop⟩ := batch_bound p
  have outer := range_bound ranges.batches
  have inner := range_bound ranges.attempts
  have spin := range_bound ranges.delay
  have stable := fun h => List.count_eq_zero.mpr (ranges.stable h)
  clear ranges
  refine ⟨by omega, by omega, rfl, ?_⟩
  cases stripe <;> simp [DEFAULT_TRYLOCK_ATTEMPTS] at *
  · have one := Nat.mul_le_mul_left (max n 1) (show t.count 5 ≤ 1 by omega)
    rw [Nat.mul_one] at one
    omega
  · omega

theorem stripe_delay_safe (i : Nat) (h : i < DEFAULT_TRYLOCK_ATTEMPTS) :
    i * 3 ≤ 45 ∧ i * 3 < 256 := by
  unfold DEFAULT_TRYLOCK_ATTEMPTS at h
  omega

theorem retry_exit {t} (p : Walk shm_lock_retry 0 t 45) :
    23 ∈ t ∨ 42 ∈ t := by
  have h := cut_sound (stop := [23,42]) (region := List.range 24 ++ List.range' 31 12 ++
    List.range' 46 9) (by decide +kernel) p
  obtain ⟨i, mem, h⟩ := h
  simp at h
  rcases h with rfl | rfl
  · exact Or.inl mem
  · exact Or.inr mem

theorem exhausted_busy {t} (p : Walk shm_lock_retry 0 t 45) (noGuard : 23 ∉ t) :
    42 ∈ t ∧ 44 ∈ t := by
  have skipped := (retry_exit p).resolve_left noGuard
  obtain ⟨i,mem,h⟩ := cut_sound (stop := [23,44])
    (region := List.range 24 ++ List.range' 31 14 ++ List.range' 46 9)
    (by decide +kernel) p
  simp at h
  rcases h with rfl | rfl
  · exact False.elim (noGuard mem)
  · exact ⟨skipped,mem⟩

-- Block 6 moves the guard into then_some. Rust drops that argument on
-- failure. The conditional drop of the moved local in block 7 does no work.
theorem owner_dead :
    ops sys_lock_take 3 = some "_7 = copy m; rc = pthread_mutex_trylock(move _7) -> bb4 (unwind: bb17);" ∧
    ops sys_lock_take 4 = some "_9 = copy rc; _8 = move _9 == read EOWNERDEAD; if move _8 -> bb5 else -> bb13;" ∧
    ops sys_lock_take 5 = some "// EOWNERDEAD transfers ownership. Drop the guard if recovery fails. _11 = &(*self); _12 = PhantomData {  }; guard = ShmLockGuard { _0: move _11, _1: move _12 }; _15 = copy m; _14 = pthread_mutex_consistent(move _15) -> bb6 (unwind: bb11);" ∧
    ops sys_lock_take 6 = some "_13 = move _14 == const 0i32; _16 = move guard; _0 = then_some<ShmLockGuard<'180>>[{built_in impl Sized for ShmLockGuard<'180>}, impl_Destruct_for_ShmLockGuard<'180>](move _13, move _16) -> bb7 (unwind: bb9);" ∧
    Requires sys_lock_take 0 6 "core::bool::then_some" 5 "sys::lock::pthread_mutex_consistent" ∧
    Requires sys_lock_take 5 16 "Return" 6 "core::bool::then_some" ∧
    ∀ {α : Type} (guard : α) (rc : Int),
      let result := bpftime_runtime.core.bool.Bool.then_some (decide (rc = 0)) guard
      (result = some (some guard) ↔ rc = 0) ∧ (result = some none ↔ rc ≠ 0) := by
  refine ⟨by decide +kernel,
    by decide +kernel,
    by decide +kernel,
    by decide +kernel,
    requires_of_cut [0, 1, 2, 3, 4, 5, 13, 14, 15, 16, 17] [1, 2, 3, 4, 5] (by decide +kernel),
    requires_of_cut [5, 6, 11, 12, 17] [6, 7, 8] (by decide +kernel), ?_⟩
  intro α guard rc
  by_cases h : rc = 0 <;> simp [bpftime_runtime.core.bool.Bool.then_some, bpftime_runtime.ok, h]

theorem reentry_exit {t} (p : Walk sys_lock_try_with 0 t 8) :
    2 ∈ t ∨ 5 ∈ t := by
  obtain ⟨i, mem, h⟩ := cut_sound (stop := [2,5]) (region := [0,1,2,4,5,11,12,13,14,15])
    (by decide +kernel) p
  simp at h
  rcases h with rfl | rfl
  · exact Or.inl mem
  · exact Or.inr mem
end Flow
