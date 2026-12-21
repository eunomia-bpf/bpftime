import Std

namespace Isa

abbrev Addr := BitVec 64
abbrev Byte := BitVec 8
abbrev Memory := Addr → Byte

def read (m : Memory) (p : Addr) : (n : Nat) → BitVec (n * 8)
  | 0 => 0
  | n+1 => ((m (p + BitVec.ofNat 64 n)) ++ read m p n).setWidth _

def write (m : Memory) (p : Addr) (n : Nat) (v : BitVec (n * 8)) : Memory :=
  fun a => if (a - p).toNat < n then v.extractLsb' ((a - p).toNat * 8) 8 else m a

theorem unchanged (m : Memory) (a p : Addr) (n : Nat) (v : BitVec (n*8))
    (h : n ≤ (a - p).toNat) : write m p n v a = m a := by
  exact ite_eq_right (Nat.not_lt.mpr h)

theorem roundtrip (m : Memory) (p v : Addr) : read (write m p 8 v) p 8 = v := by
  have cancel (x : Addr) : p + x - p = x := by bv_decide
  simp only [read, write, cancel]
  simp
  bv_decide

end Isa

-- Register provenance at an external ABI call. Distinct constructors keep
-- incoming registers, dispatcher results and undefined values separate.
namespace CallFrame
inductive Source where
  | g (i : Nat) | v (i : Nat) | destination | result | link | unknown | zero | caller | frame (p : Nat) | low (i : Nat)
  deriving DecidableEq

structure State where
  g : Nat → Source := Source.g
  v : Nat → Source := Source.v
  slots : Nat → Source × Nat := fun _ => (.unknown,0)
  sp : Nat := 256
  pc : Source := .unknown
  calls : List Nat := []
  valid : Bool := true

def set (f : Nat → Source) (n : Nat) (a : Source) := fun i => if i = n then a else f i

-- Every stack byte carries its register of origin and its lane. Overlap
-- or a partial reload loses provenance even if the first byte still matches.
abbrev Bytes (α : Type) := Nat → α × Nat
def store {α : Type} (m : Bytes α) (p n : Nat) (src : α) : Bytes α :=
  fun i => if p ≤ i && i < p+n then (src,i-p) else m i

def readAs {α : Type} [DecidableEq α] (missing : α) (m : Bytes α) (p n : Nat) : α :=
  let src := (m p).1
  if (List.range n).all fun j => decide (m (p+j) = (src,j)) then src else missing

def read := readAs Source.unknown

def initial (arm leave : Bool) : State :=
  if arm || leave then {} else {sp := 264, slots := store (fun _ => (.unknown,0)) 264 8 .caller}

def access (s : State) (load vec : Bool) (i p : Nat) : State :=
  let n := if vec then 16 else 8
  if load then
    if vec then {s with v := set s.v i (read s.slots p n)}
    else {s with g := set s.g i (read s.slots p n)}
  else {s with slots := store s.slots p n (if vec then s.v i else s.g i)}

def dispatch (s : State) (arm leave intOnly replace pending : Bool) : State :=
  let saved := if arm then List.range' 19 11 else [3,5,12,13,14,15]
  let frame := if arm then s.sp else if leave then 240 else 192
  let resultSlot := if arm || leave then frame else frame+48
  -- Saved link is the tenth word. On Arm the vector bank follows it.
  let entrySP := frame + 72 + (if arm then 8 else 0) + (if arm && !intOnly then 128 else 0)
  let returnSP := frame + (if arm then (if intOnly then 64 else 128) else 8)
  let spOk := if leave then returnSP == (if arm then 256 else 248)
              else entrySP == (if arm then 256 else 264)
  let site := if leave then Source.zero else .g (if arm then 16 else 11)
  let passed := s.g (if arm then 0 else 7)
  let ptr := s.g (if arm then 1 else 6)
  let args := if arm then List.range 8 else [7,6,2,1,8,9]
  let argsOk := leave || (List.range args.length).all fun i =>
    decide (read s.slots (frame+8*i) 8 = .g (args[i]?.getD 0))
  let linkOk := leave || decide (read s.slots (frame+72) 8 = (if arm then .g 30 else .caller))
  {s with
    valid := s.valid && spOk && argsOk && linkOk && decide (passed = site) && decide (ptr = .frame frame)
    g := fun i => if i = 0 then .destination else if saved.contains i then s.g i else .unknown
    v := fun i => if intOnly then s.v i else
      if arm && 8 ≤ i && i < 16 && decide (s.v i = .v i) then .low i else .unknown
    slots := if replace then store s.slots resultSlot 8 .result
             else if pending then store s.slots (frame+72) 8 .link else s.slots
    calls := s.sp :: s.calls}

def preserved (s : State) (arm leave intOnly replace pending : Bool) : Bool :=
  let live := if arm then List.range (if leave then 8 else 9) ++ List.range' 19 11
    else (if leave then [0,2] else [0,1,2,6,7,8,9,10]) ++ [3,5,12,13,14,15]
  let count := if intOnly then (if arm then 32 else 16) else if leave then (if arm then 4 else 2) else 8
  let bytes := if arm then (if leave then 64 else 80) else (if leave then 16 else 72)
  let start := if arm || leave then 256 else 264
  let frame := bytes + if intOnly then 0 else count * 16
  let returnPC := if arm then s.g 30 else read s.slots start 8
  s.valid && s.sp == start && s.calls == [start-frame] && (start-frame)%16 == 0 &&
    decide (s.pc = .destination) &&
    (leave || decide (returnPC = (if pending then .link else if arm then .g 30 else .caller))) &&
    live.all (fun i => decide (s.g i = (if i == 0 && replace then .result else .g i))) &&
    (List.range count).all (fun i => decide (s.v i = .v i)) &&
    (!arm || intOnly || (List.range' 8 8).all (fun i => decide (s.v i = .low i)))

theorem aligned (sp : Isa.Addr) (arm leave intOnly : Bool)
    (h : sp &&& 15 = if arm || leave then 0 else 8) :
    let vectors := if intOnly then 0 else if leave then (if arm then 64 else 32) else 128
    let general := if arm then (if leave then 64 else 80) else (if leave then 16 else 72)
    (sp - general - vectors) &&& 15 = 0 := by
  have mask (x : Isa.Addr) : (x &&& 15).toNat = x.toNat % 16 := by
    rw [BitVec.toNat_and]
    exact Nat.and_two_pow_sub_one_eq_mod _ 4
  have hs := congrArg BitVec.toNat h
  rw [mask] at hs
  apply BitVec.eq_of_toNat_eq
  rw [mask]
  have low (p q : Isa.Addr) : (p + q).toNat % 16 =
      (p.toNat % 16 + q.toNat % 16) % 16 := by
    rw [BitVec.toNat_add,Nat.mod_mod_of_dvd _ (by decide : 16 ∣ 2^64)]
    exact Nat.add_mod _ _ _
  simp only [BitVec.sub_eq_add_neg,low,hs]
  cases arm <;> cases leave <;> cases intOnly <;> decide +kernel

theorem byte_roundtrip {α : Type} [DecidableEq α] (missing : α) (m : Bytes α)
    (p n : Nat) (src : α) (positive : 0 < n) :
    readAs missing (store m p n src) p n = src := by
  have lane (j : Nat) (hj : j < n) : store m p n src (p+j) = (src,j) := by
    simp [store,hj]
  have head : store m p n src p = (src,0) := by simpa using lane 0 positive
  unfold readAs
  simp only [head]
  rw [ite_eq_left]
  rw [List.all_eq_true]
  intro i hi
  simp [lane i (List.mem_range.mp hi)]

theorem disjoint_byte {α : Type} (m : Bytes α) (p n i : Nat) (src : α)
    (outside : i < p ∨ p+n ≤ i) : store m p n src i = m i := by
  unfold store
  split
  · simp_all
    omega
  · rfl
end CallFrame
namespace Isa
theorem read_lane (m : Memory) (p : Addr) (n i : Nat) (lt : i < n*8) :
    (read m p n).getLsbD i = (m (p + BitVec.ofNat 64 (i/8))).getLsbD (i%8) := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [read,BitVec.getLsbD_setWidth,BitVec.getLsbD_append]
    simp only [lt,decide_true,Bool.true_and]
    split
    · exact ih (by omega)
    · rw [show i / 8 = n by omega,show i % 8 = i - n*8 by omega]

theorem read_after_write (m : Memory) (p : Addr) (n : Nat) (v : BitVec (n*8))
    (fits : n ≤ 2^64) : read (write m p n v) p n = v := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have cancel : p + BitVec.ofNat 64 (i/8) - p = BitVec.ofNat 64 (i/8) := by bv_decide
  rw [read_lane _ _ _ _ hi,write,cancel,BitVec.toNat_ofNat,Nat.mod_eq_of_lt (by omega),
      ite_eq_left (by omega),BitVec.getLsbD_extractLsb']
  simp [show i / 8 * 8 + i % 8 = i by omega,show i % 8 < 8 by omega]

theorem read_preserved (m m' : Memory) (p : Addr) (n : Nat)
    (same : ∀ i : Nat, i < n → m' (p + BitVec.ofNat 64 i) = m (p + BitVec.ofNat 64 i)) :
    read m' p n = read m p n := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [read_lane _ _ _ _ hi,read_lane _ _ _ _ hi,same _ (by omega)]

theorem saved_slice (m m' : Memory) (p : Addr) (n : Nat) (v : BitVec (n*8))
    (fits : n ≤ 2^64)
    (abi : ∀ i : Nat, i < n → m' (p + BitVec.ofNat 64 i) =
      write m p n v (p + BitVec.ofNat 64 i)) :
    read m' p n = v :=
  (read_preserved _ _ _ _ abi).trans (read_after_write m p n v fits)

end Isa
