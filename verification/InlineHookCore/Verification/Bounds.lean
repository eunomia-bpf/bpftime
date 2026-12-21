import Std
namespace Bounds

-- Segment offsets after checked subtraction and checked addition.
def window (size start len : Nat) : Prop :=
  start + len < 2^64 ∧ start + len ≤ size

theorem segment (addr base size len k : Nat) (h : base ≤ addr)
    (fits : window size (addr - base) len) (byte : k < len) :
    addr + k - base < size ∧ addr + k - base < 2^64 := by
  unfold window at fits
  omega

theorem dynamicRecord (size i k : Nat) (record : i < size / 16)
    (cap : i < 4096) (field : k < 16) :
    16 * i + k < size ∧ 16 * i + k < 65536 := by omega

theorem relaRecord (size i k : Nat) (record : i < size / 24)
    (field : k < 24) : 24 * i + k < size := by omega

theorem symbolRecord (size base index k : Nat)
    (fits : window size (base + index * 24) 24) (field : k < 24) :
    base + index * 24 + k < size ∧ base + index * 24 + k < 2^64 := by
  unfold window at fits
  omega

theorem stringTail (size off endPos k : Nat) (nul : endPos < size - off)
    (field : k ≤ endPos) : off + k < size := by omega

theorem thunkSlots :
    window 80 16 8 ∧ window 80 30 8 ∧ 16 + 8 ≤ 30 ∧
    window 80 32 8 ∧ window 80 40 8 ∧ 32 + 8 ≤ 40 ∧
    40 + 8 ≤ 64 ∧ window 80 76 4 := by unfold window; decide

theorem literalTargets (pc : BitVec 64) :
    pc + 16 + (((0x58000090#32).extractLsb' 5 19).signExtend 64 <<< 2) = pc + 32 ∧
    pc + 20 + (((0x580000b1#32).extractLsb' 5 19).signExtend 64 <<< 2) = pc + 40 ∧
    pc + 24 + 6 + (0#32).signExtend 64 = pc + 30 := by
  simp only [BitVec.add_assoc]
  exact ⟨rfl, rfl, rfl⟩
