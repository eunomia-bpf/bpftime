import InlineHookCore.Verification.WeakMemory
import InlineHookCore.Verification.Parsing

namespace inline_hook_core.Live
open CoreModels Aeneas WeakMemory
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 2000000

theorem counts (p u s b a : Usize) (accept : lifecycle.snapshot p u s b a = ok true) :
    p = u ∧ s = p ∧ b.val = p.val + 1 ∧ a = b := by
  unfold lifecycle.snapshot at accept
  split at accept
  case isFalse => simp at accept
  split at accept
  case isFalse => simp at accept
  obtain ⟨n,hn,accept⟩ := unbind accept
  have := value Usize.add_spec hn
  split at accept <;> simp_all

-- Each acknowledged handler pins one live sibling. The kernel count includes
-- the writer. The directory iterator need not be complete or duplicate free.
theorem complete (sys : SystemAssumptions) (h : Hook) (siblings : List ThreadId)
    (p u s b a : Usize) (accept : lifecycle.snapshot p u s b a = ok true)
    (kernel : ∀ t, t ∈ siblings ↔ sys.liveThread h.id.val t ∧ t ≠ 0)
    (reported : a.val = siblings.length + 1)
    (slots : u.val = h.savedPCs.length)
    (unique : (h.savedPCs.map Prod.fst).Nodup)
    (alive : ∀ t pc, (t,pc) ∈ h.savedPCs →
      t ∈ siblings ∧ sys.parkedPC h.id.val t = some pc)
    (multi : h.singleThread = false)
    (nonempty : h.allParked = true → p.val ≠ 0) :
    CompleteSnapshot sys h := by
  obtain ⟨rfl,_,eq,rfl⟩ := counts _ _ _ _ _ accept
  have sub : h.savedPCs.map Prod.fst ⊆ siblings := by
    intro t ht
    obtain ⟨⟨tid,pc⟩,mem,rfl⟩ := List.mem_map.mp ht
    exact (alive tid pc mem).1
  have perm := (unique.subperm sub).perm_of_length_le (by rw [List.length_map]; omega)
  refine ⟨unique, by simp [multi], ?_, fun t => perm.mem_iff.trans (kernel t),
    fun t pc mem => (alive t pc mem).2⟩
  intro parked empty
  exact nonempty parked (by simp [slots, empty])

theorem drain_iff (dead leaving clear : Bool) :
    lifecycle.drained dead leaving clear = ok true ↔
      dead = true ∨ (leaving = true ∧ clear = true) := by
  cases dead <;> cases leaving <;> cases clear <;> simp [lifecycle.drained]

-- A successful signal send adds a fresh owner. Failed delivery adds none.
-- A release may retire slots in any order and may stop partway through.
inductive Round : List Nat → List Nat → Prop where
  | empty : Round [] []
  | send {pending done t} : Round pending done → t ∉ pending → t ∉ done →
      Round (t :: pending) done
  | retire {pending done t dead leaving clear} :
      Round (t :: pending) done → lifecycle.drained dead leaving clear = ok true →
      Round pending (t :: done)

theorem exclusive {pending done : List Nat} (r : Round pending done) :
    pending.Nodup ∧ done.Nodup ∧ ∀ t ∈ pending, t ∉ done := by
  induction r with
  | empty => simp
  | send _ fresh unused ih =>
    refine ⟨List.nodup_cons.mpr ⟨fresh, ih.1⟩, ih.2.1, ?_⟩
    intro t mem
    rcases List.mem_cons.mp mem with rfl|mem
    · exact unused
    · exact ih.2.2 _ mem
  | retire _ _ ih =>
    obtain ⟨fresh, nodup⟩ := List.nodup_cons.mp ih.1
    refine ⟨nodup, List.nodup_cons.mpr ⟨ih.2.2 _ (by simp), ih.2.1⟩, ?_⟩
    intro t mem retired
    rcases List.mem_cons.mp retired with rfl|old
    · exact fresh mem
    · exact ih.2.2 _ (List.mem_cons_of_mem _ mem) old

abbrev Status := core.result.Result I32 I32

theorem unlock_iff (drained restored poison : Bool) (before after : Status)
    (out : lifecycle.finish (drained && restored) before = ok (poison, after)) :
    (poison = false ↔ drained = true ∧ restored = true) ∧
    (poison = false → after = before) := by
  cases drained <;> cases restored <;> cases before <;>
    simp [lifecycle.finish] at out ⊢ <;> (try split at out) <;> simp_all

theorem rx_precedence (rx : I32) (failed : rx ≠ 0#i32) (clean : Bool) :
    lifecycle.finish clean (.Ok rx) = ok (!clean, .Ok rx) := by
  cases clean <;> simp [lifecycle.finish]
  split
  · exact (failed rfl).elim
  · simp

theorem poisoned (e : I32) :
    lifecycle.finish false (.Err e) = ok (true, .Err ((-5)#i32)) ∧
    lifecycle.finish false (.Ok 0#i32) = ok (true, .Ok ((-5)#i32)) := by
  simp [lifecycle.finish, abi.EIO]
  split <;> simp_all
  contradiction

-- The modifier cannot grant execute to RW data. The temporary RWX exception
-- is confined to a live store. Reclamation and ordinary writes use RW.
theorem write_flags (live restore guarded : Bool) :
    (do let f ← abi.text_write live restore; abi.linux_flags f guarded) =
      ok (if live && !restore then if guarded then 23#usize else 7#usize else 3#usize) := by
  cases live <;> cases restore <;> cases guarded <;>
    simp [abi.text_write, abi.linux_flags, abi.RW, abi.RWX, abi.PROT_BTI]
  rfl

theorem rx_flags (guarded : Bool) :
    abi.linux_flags abi.RX guarded = ok (if guarded then 21#usize else 5#usize) ∧
    abi.linux_flags abi.READ guarded = ok 1#usize := by
  cases guarded <;> simp [abi.linux_flags, abi.RX, abi.READ, abi.PROT_BTI]
  rfl

theorem unique_status (first : core.option.Option (Slice U8)) (duplicate : Bool) (v : Slice U8) :
    maps.unique_field first duplicate = ok (.Ok v) ↔ first = .Some v ∧ duplicate = false := by
  cases first <;> cases duplicate <;> simp [maps.unique_field]

theorem vma_boundary (pending hit : Bool) :
    maps.next_vma pending hit =
      ok (if pending then .Err ((-95)#i32) else .Ok hit) := by
  cases pending <;> simp [maps.next_vma, abi.EOPNOTSUPP]

theorem exact_bti (t : Slice U8) (found : maps.bti_token t = ok true) :
    t.length = 2 ∧ Slice.index_usize t 0#usize = ok 98#u8 ∧
      Slice.index_usize t 1#usize = ok 116#u8 := by
  simp only [maps.bti_token, core.slice.Slice.len, rust_primitives.slice.slice_length,
    bind_ok] at found
  split at found
  case isFalse => simp at found
  obtain ⟨b,hb,found⟩ := unbind found
  split at found
  case isFalse => simp at found
  obtain ⟨c,hc,found⟩ := unbind found
  simp at found
  refine ⟨by scalar_tac, ?_, ?_⟩ <;> simp_all

-- The two iterator observations in status() suffice for any number of
-- matching lines, including duplicates with identical values.
def selectField : List (Slice U8) → RustM (core.result.Result (Slice U8) I32)
  | [] => maps.unique_field .None false
  | x :: xs => maps.unique_field (.Some x) (!xs.isEmpty)

theorem status_iff (fields : List (Slice U8)) (v : Slice U8) :
    selectField fields = ok (.Ok v) ↔ fields = [v] := by
  cases fields with
  | nil => simp [selectField, unique_status]
  | cons x xs => cases xs <;> simp [selectField, unique_status]

-- Project smaps to the records consumed by guarded(), dropping unrelated
-- metadata. A header's Boolean is the result of the address lookup.
inductive Line where
  | header (hit : Bool)
  | flags (tokens : List (Slice U8))

inductive Selected : Bool → List Line → List (Slice U8) → Prop where
  | found {xs rest} : Selected true (.flags xs :: rest) xs
  | skip {xs rest out} : Selected false rest out → Selected false (.flags xs :: rest) out
  | header {p hit next rest out} : maps.next_vma p hit = ok (.Ok next) →
      Selected next rest out → Selected p (.header hit :: rest) out

theorem local_flags {p lines tokens} (run : Selected p lines tokens) :
    if p then ∃ rest, lines = Line.flags tokens :: rest
    else ∃ pre rest, lines = pre ++ Line.header true :: Line.flags tokens :: rest := by
  induction run with
  | found => simp
  | @skip xs _ _ _ ih =>
    obtain ⟨pre,rest,eq⟩ := ih
    exact ⟨Line.flags xs :: pre,rest,by simp [eq]⟩
  | @header p hit next _ _ step _ ih =>
    cases p <;> simp [maps.next_vma] at step
    subst next
    cases hit
    · obtain ⟨pre,rest,eq⟩ := ih
      exact ⟨Line.header false :: pre,rest,by simp [eq]⟩
    · obtain ⟨rest,eq⟩ := ih
      exact ⟨[],rest,by simp [eq]⟩

-- Reuse requires a complete drain. The release loop may encounter an
-- arbitrary number of stale mask observations before retiring each slot.
structure Observation where
  dead : Bool
  leaving : Bool
  clear : Bool

def safe (o : Observation) : Prop :=
  o.dead = true ∨ (o.leaving = true ∧ o.clear = true)

inductive Drain : List (List Observation) → Prop where
  | empty : Drain []
  | retire {polls last rest} :
      lifecycle.drained last.dead last.leaving last.clear = ok true →
      Drain rest → Drain ((polls ++ [last]) :: rest)

theorem all_retired {slots} (run : Drain slots) :
    ∀ history ∈ slots, ∃ polls last, history = polls ++ [last] ∧ safe last := by
  induction run with
  | empty => simp
  | retire checked _ ih =>
    intro history mem
    rcases List.mem_cons.mp mem with rfl|tail
    · exact ⟨_,_,rfl,(drain_iff _ _ _).mp checked⟩
    · exact ih _ tail

end inline_hook_core.Live
