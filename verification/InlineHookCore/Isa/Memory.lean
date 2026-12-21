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
