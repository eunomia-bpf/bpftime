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
  [4,3,2,1,0,5,3,2,1,0,9,8,7,6,5,4,3,1,5,5,4,3,2,1,0,17,16,15,5,4,3,2,3,2,1,1,
   14,13,12,11,10,2,9,8,7,6,5,4,3,2,1,1,2,1,2,1,1,1,1,1][i]?.getD 0

theorem progress {t k} (p : Walk shm_lock_retry 0 t k) :
    t.length ≤ potential 0 + 55 * (t.count 4 + t.count 9 + t.count 24) := by
  apply account (cost := fun _ => 1) (rank := potential)
    (credit := fun i => 55 * (visit 4 i + visit 9 i + visit 24 i))
    (total := List.length)
    (budget := fun s => 55 * (s.count 4 + s.count 9 + s.count 24))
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

structure RangeSemantics (batch : Nat) (t : List Nat) : Prop where
  batches : Iterates 2 4 (min (MAX_TRYLOCK_ATTEMPTS / batch) DEFAULT_TRYLOCK_ATTEMPTS) 0 t
  attempts : Iterates 7 9 batch 0 t
  delay : Iterates 22 24 45 0 t

theorem zero_entry_bound {t k} (p : Walk shm_lock_retry 0 t k) : t.count 0 ≤ 1 := by
  exact account (total := List.count 0) (budget := fun _ => 0)
    (cost := visit 0) (credit := fun _ => 0) (rank := visit 0)
    (by decide +kernel) rfl (fun _ _ => List.count_cons) (fun _ _ => rfl) p

theorem entry_bound {t k} (p : Walk shm_lock_retry 0 t k) :
    t.count 0 ≤ 1 ∧ t.count 2 ≤ 1 := by
  refine ⟨zero_entry_bound p, ?_⟩
  have charge := charge (pc := 2) (init := 0) [1,2] (by decide +kernel) p
  have first := zero_entry_bound p
  omega

theorem bounded_retry {t k} (batch : Nat) (_positive : 0 < batch) (_atMost : batch ≤ 65536)
    (p : Walk shm_lock_retry 0 t k) (ranges : RangeSemantics batch t) :
    batch * min (MAX_TRYLOCK_ATTEMPTS / batch) DEFAULT_TRYLOCK_ATTEMPTS ≤ 65536 ∧
    t.count 9 ≤ batch * min (MAX_TRYLOCK_ATTEMPTS / batch) DEFAULT_TRYLOCK_ATTEMPTS ∧
    t.length ≤ 165806964 := by
  have outer := range_bound ranges.batches
  have inner := range_bound ranges.attempts
  have spin := range_bound ranges.delay
  have setup := charge (pc := 7) (init := 4) [5,6,7] (by decide +kernel) p
  have delays := charge (pc := 22) (init := 9) (List.range' 10 13)
    (by decide +kernel) p
  have entries := entry_bound p
  have outerCount :
      t.count 4 ≤ min (MAX_TRYLOCK_ATTEMPTS / batch) DEFAULT_TRYLOCK_ATTEMPTS := by
    simp only [Nat.zero_add] at outer
    have product := Nat.mul_le_mul_left
      (min (MAX_TRYLOCK_ATTEMPTS / batch) DEFAULT_TRYLOCK_ATTEMPTS) entries.2
    simp only [Nat.mul_one] at product
    omega
  have setupCount : t.count 7 ≤ t.count 4 := setup
  have attemptCount :
      t.count 9 ≤ batch * min (MAX_TRYLOCK_ATTEMPTS / batch) DEFAULT_TRYLOCK_ATTEMPTS := by
    simp only [Nat.zero_add] at inner
    have batches := Nat.le_trans setupCount outerCount
    have product := Nat.mul_le_mul_left batch batches
    exact Nat.le_trans inner product
  have delayCount : t.count 22 ≤ t.count 9 := delays
  have spinCount : t.count 24 ≤ 45 * t.count 9 := by
    simp only [Nat.zero_add] at spin
    omega
  have product := Nat.mul_div_le MAX_TRYLOCK_ATTEMPTS batch
  have productBound :
      batch * min (MAX_TRYLOCK_ATTEMPTS / batch) DEFAULT_TRYLOCK_ATTEMPTS ≤ 65536 := by
    exact Nat.le_trans (Nat.mul_le_mul_left batch (Nat.min_le_left _ _)) product
  have length := progress p
  change t.length ≤ 4 + 55 * (t.count 4 + t.count 9 + t.count 24) at length
  have outerAtMostDefault := Nat.le_trans outerCount (Nat.min_le_right _ _)
  have outerSixteen : t.count 4 ≤ 16 := by
    unfold DEFAULT_TRYLOCK_ATTEMPTS at outerAtMostDefault
    exact outerAtMostDefault
  have attemptSixtyFourK := Nat.le_trans attemptCount productBound
  have spinSixtyFourK := Nat.le_trans spinCount (Nat.mul_le_mul_left 45 attemptSixtyFourK)
  have total : t.count 4 + t.count 9 + t.count 24 ≤ 16 + 65536 + 45 * 65536 := by
    omega
  constructor
  · exact productBound
  · constructor
    · exact attemptCount
    · omega

theorem stripe_delay_safe (attempt : Nat) (early : attempt < DEFAULT_TRYLOCK_ATTEMPTS) :
    attempt * 3 ≤ 45 ∧ attempt * 3 < 256 := by
  unfold DEFAULT_TRYLOCK_ATTEMPTS at early
  omega

theorem stripe_late_delay_safe (attempt : Nat) (_late : DEFAULT_TRYLOCK_ATTEMPTS ≤ attempt) :
    Nat.min attempt 1 ≤ 1 := by
  exact Nat.min_le_right attempt 1

theorem retry_exit {t} (p : Walk shm_lock_retry 0 t 50) :
    28 ∈ t ∨ 47 ∈ t := by
  have h := cut_sound (stop := [28,47])
    (region := List.range 29 ++ List.range' 36 12 ++ List.range' 51 9)
    (f := shm_lock_retry) (start := 0) (target := 50) (by decide +kernel) p
  obtain ⟨i, mem, h⟩ := h
  simp at h
  rcases h with rfl | rfl
  · exact Or.inl mem
  · exact Or.inr mem

theorem exhausted_busy {t} (p : Walk shm_lock_retry 0 t 50) (noGuard : 28 ∉ t) :
    47 ∈ t ∧ 49 ∈ t := by
  have skipped := (retry_exit p).resolve_left noGuard
  obtain ⟨i,mem,h⟩ := cut_sound (stop := [28,49])
    (region := List.range 29 ++ List.range' 36 14 ++ List.range' 51 9)
    (f := shm_lock_retry) (start := 0) (target := 50) (by decide +kernel) p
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
