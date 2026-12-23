import Std

namespace ArmMemory
-- One publisher, one immutable site field and one observing reader.
-- External reads-from and from-read edges and barrier ordering contribute
-- to observed-before. A topological numbering witnesses acyclicity.
inductive Event where
  | init | stlr | ldar | readField
inductive Edge (seesRelease stale : Bool) : Event → Event → Prop
  | release : Edge seesRelease stale .init .stlr
  | rfe (h : seesRelease = true) : Edge seesRelease stale .stlr .ldar
  | acquire : Edge seesRelease stale .ldar .readField
  | fre (h : stale = true) : Edge seesRelease stale .readField .init

def Consistent (seen stale : Bool) :=
  ∃ rank : Event → Nat, ∀ a b, Edge seen stale a b → rank a < rank b

theorem publication (stale : Bool) (ok : Consistent true stale) : stale = false := by
  obtain ⟨rank,h⟩ := ok
  cases stale
  · rfl
  · have a := h _ _ .release
    have b := h _ _ (.rfe rfl)
    have c := h _ _ .acquire
    have d := h _ _ (.fre rfl)
    omega

abbrev Word := BitVec 32
def patchable (w : Word) :=
  w = 0xd503201f ∨ w &&& 0x7c000000 = 0x14000000 ∨ w &&& 0xffe0001f = 0xd4200000

inductive Maintenance where
  | store (w : Word) | dcCvau | dsbIsh | icIvau | isb | readerSync
structure Cache where
  data : Word
  pending : Word
  pou : Word
  invalidating : Bool
  valid : Bool
  fetched : Word

def step (s : Cache) : Maintenance → Cache
  | .store w => {s with data := w}
  | .dcCvau => {s with pending := s.data}
  | .dsbIsh => {s with pou := s.pending, valid := s.valid && !s.invalidating, invalidating := false}
  | .icIvau => {s with invalidating := true}
  | .isb => s -- writer-local
  | .readerSync => {s with fetched := if s.valid then s.fetched else s.pou, valid := true}

def publish (w : Word) : List Maintenance :=
  [.store w,.dcCvau,.dsbIsh,.icIvau,.dsbIsh,.isb]

def initial (old : Word) : Cache := ⟨old,old,old,false,true,old⟩

theorem synchronized_fetch (old new : Word) :
    (step ((publish new).foldl step (initial old)) .readerSync).fetched = new := rfl

theorem remote_without_sync (old new : Word) :
    ((publish new).foldl step (initial old)).fetched = old := rfl

def Intact (old new : Word) (c : Cache) :=
  (c.data = old ∨ c.data = new) ∧ (c.pending = old ∨ c.pending = new) ∧
  (c.pou = old ∨ c.pou = new) ∧ (c.fetched = old ∨ c.fetched = new)

-- A naturally aligned branch store is one atomic word event under CMODX.
-- Readers can synchronize at any cut, including before final completion.
theorem no_torn_fetch (old new : Word) (ops : List Maintenance)
    (stores : ∀ w, Maintenance.store w ∈ ops → w = old ∨ w = new) :
    Intact old new (ops.foldl step (initial old)) := by
  suffices ∀ c, Intact old new c → Intact old new (ops.foldl step c) by
    exact this _ (by simp [Intact,initial])
  induction ops with
  | nil => exact fun _ h => h
  | cons a l ih =>
    intro c h
    apply ih (fun w hw => stores w (List.mem_cons_of_mem _ hw))
    cases a <;> simp only [Intact,step] at *
    · exact ⟨stores _ (by simp),h.2⟩
    · exact ⟨h.1,h.1,h.2.2⟩
    · exact ⟨h.1,h.2.1,h.2.1,h.2.2.2⟩
    · exact h
    · exact h
    · split
      · exact h
      · exact ⟨h.1,h.2.1,h.2.2.1,h.2.2.1⟩

theorem cmodx (pc : BitVec 64) (old new : Word) (aligned : pc &&& 3 = 0)
    (before : patchable old) (after : patchable new) (ops : List Maintenance)
    (writes : ∀ w, Maintenance.store w ∈ ops → w = old ∨ w = new) :
    let observed := (ops.foldl step (initial old)).fetched
    pc.toNat % 4 = 0 ∧ patchable observed ∧ (observed = old ∨ observed = new) ∧
      (step ((publish new).foldl step (initial old)) .readerSync).fetched = new := by
  have atomic := (no_torn_fetch old new ops writes).2.2.2
  have mask : (pc &&& 3).toNat = pc.toNat % 4 := by
    rw [BitVec.toNat_and]
    exact Nat.and_two_pow_sub_one_eq_mod _ 2
  refine ⟨by rw [← mask,aligned]; rfl,?_,atomic,synchronized_fetch _ _⟩
  rcases atomic with a | b
  · exact a.symm ▸ before
  · exact b.symm ▸ after

theorem tls_bounds (i : Nat) (hi : i < 23) :
    16 + 8*i + 8 ≤ 200 ∧ 200+i < 223 ∧
    224 + 8*i + 8 ≤ 408 ∧ 408 + 8*i + 8 ≤ 592 := by omega

theorem tls_align (base : Nat) (h : base%8 = 0) :
    (base+8)%8 = 0 ∧ (base+16)%8 = 0 := by omega
end ArmMemory
