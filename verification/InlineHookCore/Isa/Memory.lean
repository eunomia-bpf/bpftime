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
  | g (i : Nat) | v (i : Nat) | destination | result | link | unknown
  deriving DecidableEq

structure State where
  g : Nat → Source := Source.g
  v : Nat → Source := Source.v
  slots : Nat → Source := fun _ => .unknown
  sp : Nat := 256
  pc : Source := .unknown
  calls : List Nat := []
  valid : Bool := true

def set (f : Nat → Source) (n : Nat) (a : Source) := fun i => if i = n then a else f i

def access (s : State) (load vec : Bool) (i p : Nat) : State :=
  if load then
    if vec then {s with v := set s.v i (s.slots p)}
    else {s with g := set s.g i (s.slots p)}
  else {s with slots := set s.slots p (if vec then s.v i else s.g i)}

def dispatch (s : State) (arm intOnly replace : Bool) (resultSlot : Nat) : State :=
  let saved := if arm then List.range' 19 11 else [3,5,12,13,14,15]
  {s with
    g := fun i => if i = 0 then .destination else if saved.contains i then s.g i else .unknown
    v := if intOnly then s.v else fun _ => .unknown
    slots := if replace then set s.slots resultSlot .result else s.slots
    calls := s.sp :: s.calls}

def preserved (s : State) (arm leave intOnly replace : Bool) : Bool :=
  let live := if arm then List.range (if leave then 8 else 9) ++ (if leave then [] else [30]) ++
      List.range' 19 11
    else (if leave then [0,2] else [0,1,2,6,7,8,9,10]) ++ [3,5,12,13,14,15]
  let count := if intOnly then (if arm then 32 else 16) else if leave then (if arm then 4 else 2) else 8
  let bytes := if arm then (if leave then 64 else 80) else (if leave then 16 else 72)
  let start := if arm || leave then 256 else 264
  let frame := bytes + if intOnly then 0 else count * 16
  s.valid && s.sp == start && s.calls == [start-frame] && (start-frame)%16 == 0 &&
    decide (s.pc = .destination) &&
    live.all (fun i => decide (s.g i = (if i == 0 && replace then .result else .g i))) &&
    (List.range count).all (fun i => decide (s.v i = .v i))
end CallFrame
