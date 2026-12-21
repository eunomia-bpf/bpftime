import Std

namespace Relocation

set_option maxHeartbeats 8000000
set_option maxRecDepth 4096
open BitVec
set_option linter.unusedSimpArgs false

-- Kernel reduction checks each bit position for arbitrary input words.
local macro "by_bits" : tactic => `(tactic| (
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  repeat
    cases i
    · simp only [getLsbD_shiftLeft, getLsbD_ushiftRight, getLsbD_signExtend, getLsbD_sshiftRight,
        getLsbD_append, msb_eq_getLsbD_last, getLsbD_extractLsb', getLsbD_or, getLsbD_and,
        getLsbD_not, getLsbD_setWidth]
      simp +decide [getLsbD_ofNat]
    rename_i i
    try (omega; done)))


abbrev Addr := BitVec 64
abbrev Word := BitVec 32

-- A representable signed displacement in units of 2^scale bytes.
def fits (d : Addr) (bits scale : Nat) : Prop :=
  ((d <<< (64 - bits - scale)).sshiftRight (64 - bits)) <<< scale = d

def insert (old : Word) (d : Addr) (mask : Word) (shift : Nat) : Word :=
  (old &&& ~~~mask) ||| ((((d >>> 2).setWidth 32) <<< shift) &&& mask)

def branchOffset (word : Word) (bits shift : Nat) : Addr :=
  ((word.extractLsb' shift bits).signExtend 64) <<< 2

theorem reconstruct (target dst displacement : Addr)
    (h : displacement = target - dst) : dst + displacement = target := by
  rw [h, BitVec.add_comm, BitVec.sub_add_cancel]

theorem imm26 (target dst : Addr) (old : Word) (h : fits (target - dst) 26 2) :
    let w := insert old (target - dst) 0x03ffffff 0
    dst + branchOffset w 26 0 = target ∧ w &&& 0xfc000000 = old &&& 0xfc000000 := by
  dsimp only
  constructor
  · apply reconstruct
    unfold fits at h
    unfold branchOffset insert
    exact Eq.trans (by by_bits) h
  · unfold insert
    by_bits

theorem imm19 (target dst : Addr) (old : Word) (h : fits (target - dst) 19 2) :
    let w := insert old (target - dst) 0x00ffffe0 5
    dst + branchOffset w 19 5 = target ∧ w &&& 0xff00001f = old &&& 0xff00001f := by
  dsimp only
  constructor
  · apply reconstruct
    unfold fits at h
    unfold branchOffset insert
    exact Eq.trans (by by_bits) h
  · unfold insert
    by_bits

theorem imm14 (target dst : Addr) (old : Word) (h : fits (target - dst) 14 2) :
    let w := insert old (target - dst) 0x0007ffe0 5
    dst + branchOffset w 14 5 = target ∧ w &&& 0xfff8001f = old &&& 0xfff8001f := by
  dsimp only
  constructor
  · apply reconstruct
    unfold fits at h
    unfold branchOffset insert
    exact Eq.trans (by by_bits) h
  · unfold insert
    by_bits

def pack21 (old : Word) (d : Addr) : Word :=
  let x := d.setWidth 32
  (old &&& 0x9f00001f) ||| ((x &&& 3) <<< 29) ||| (((x >>> 2) &&& 0x7ffff) <<< 5)

def unpack21 (w : Word) : Addr :=
  ((w.extractLsb' 5 19) ++ (w.extractLsb' 29 2)).signExtend 64

theorem imm21 (old : Word) (d : Addr) (h : fits d 21 0) :
    unpack21 (pack21 old d) = d ∧
    pack21 old d &&& 0x9f00001f = old &&& 0x9f00001f := by
  unfold fits at h
  unfold unpack21 pack21
  constructor
  · exact Eq.trans (by by_bits) h
  · by_bits

theorem adr (old : Word) (target dst : Addr) (h : fits (target - dst) 21 0) :
    dst + unpack21 (pack21 old (target - dst)) = target :=
  reconstruct _ _ _ (imm21 old _ h).1

theorem adrp (old : Word) (target dst : Addr)
    (aligned : target &&& 4095 = 0)
    (h : fits ((target >>> 12) - (dst >>> 12)) 21 0) :
    (dst &&& ~~~(4095 : Addr)) +
      (unpack21 (pack21 old ((target >>> 12) - (dst >>> 12))) <<< 12) = target := by
  rw [(imm21 old _ h).1]
  apply reconstruct
  rw [shiftLeft_eq_mul_twoPow, sub_eq_add_neg, add_mul, BitVec.neg_mul,
    mul_twoPow_eq_shiftLeft, mul_twoPow_eq_shiftLeft, shiftLeft_ushiftRight, shiftLeft_ushiftRight]
  have mask : allOnes 64 <<< 12 = ~~~(4095 : Addr) := by decide
  have clear : target &&& ~~~(4095 : Addr) = target := by
    calc
      _ = (target &&& 4095) ||| (target &&& ~~~4095) := by rw [aligned]; exact BitVec.zero_or.symm
      _ = target := by rw [← and_or_distrib_left, BitVec.or_not_self, BitVec.and_allOnes]
  rw [mask, clear, sub_eq_add_neg]

theorem rel32 (target next : Addr) (h : fits (target - next) 32 0) :
    next + ((target - next).setWidth 32).signExtend 64 = target := by
  apply reconstruct
  unfold fits at h
  exact Eq.trans (by by_bits) h

theorem rel8 (target next : Addr) (h : fits (target - next) 8 0) :
    next + ((target - next).setWidth 8).signExtend 64 = target := by
  apply reconstruct
  unfold fits at h
  exact Eq.trans (by by_bits) h

theorem expandShort (pc next : Addr) (imm : BitVec 8)
    (h : fits (pc + 2 + imm.signExtend 64 - next) 32 0) :
    next + ((pc + 2 + imm.signExtend 64 - next).setWidth 32).signExtend 64 =
      pc + 2 + imm.signExtend 64 := rel32 _ _ h

theorem hotpatch (pc : Addr) :
    let pair : BitVec 16 := 0xf9eb
    pair.extractLsb' 0 8 = 0xeb ∧
      pc + 2 + (pair.extractLsb' 8 8).signExtend 64 = pc - 5 := by
  refine ⟨rfl, ?_⟩
  rw [BitVec.add_assoc, BitVec.sub_eq_add_neg]
  rfl

theorem signed26 (x : Word) :
    ((((x &&& 67108863).zeroExtend 64) <<< 38).sshiftRight 38 <<< 2) =
      branchOffset x 26 0 := by unfold branchOffset; by_bits

theorem extend28 (x : Addr) : (x.setWidth 28).signExtend 64 = (x.signExtend 28).signExtend 64 := by
  by_bits

theorem scale28 (x : Addr) :
    ((x <<< (64 - 26 - 2)).sshiftRight (64 - 26)) <<< 2 =
      (x.setWidth 28).signExtend 64 &&& ~~~(3 : Addr) := by by_bits

theorem branch_field (w : Word) (p d : Addr) (h : fits d 26 2) :
    let z := (w &&& ~~~(67108863 : Word)) ||| (((d.sshiftRight 2).signExtend 32 <<< 0) &&& 67108863)
    p + branchOffset z 26 0 = p + d ∧ z &&& 0xfc000000 = w &&& 0xfc000000 := by
  dsimp only
  constructor
  · apply congrArg (fun x => p + x)
    unfold branchOffset
    unfold fits at h
    exact Eq.trans (by by_bits) h
  · by_bits

theorem signed19 (x : Word) :
    (((((x &&& 16777184) >>> 5).zeroExtend 64) <<< 45).sshiftRight 45 <<< 2) =
      branchOffset x 19 5 := by unfold branchOffset; by_bits

theorem extend21 (x : Addr) : (x.setWidth 21).signExtend 64 = (x.signExtend 21).signExtend 64 := by
  by_bits

theorem scale21 (x : Addr) :
    ((x <<< (64 - 19 - 2)).sshiftRight (64 - 19)) <<< 2 =
      (x.setWidth 21).signExtend 64 &&& ~~~(3 : Addr) := by by_bits

theorem field19 (w : Word) (p d : Addr) (h : fits d 19 2) :
    let z := (w &&& ~~~(16777184 : Word)) ||| (((d.sshiftRight 2).signExtend 32 <<< 5) &&& 16777184)
    p + branchOffset z 19 5 = p + d ∧ z &&& 0xff00001f = w &&& 0xff00001f := by
  dsimp only
  constructor
  · apply congrArg (fun x => p + x)
    unfold branchOffset
    unfold fits at h
    exact Eq.trans (by by_bits) h
  · by_bits

theorem signed14 (x : Word) :
    (((((x &&& 524256) >>> 5).zeroExtend 64) <<< 50).sshiftRight 50 <<< 2) =
      branchOffset x 14 5 := by unfold branchOffset; by_bits

theorem extend16 (x : Addr) : (x.setWidth 16).signExtend 64 = (x.signExtend 16).signExtend 64 := by
  by_bits

theorem scale16 (x : Addr) :
    ((x <<< (64 - 14 - 2)).sshiftRight (64 - 14)) <<< 2 =
      (x.setWidth 16).signExtend 64 &&& ~~~(3 : Addr) := by by_bits

theorem field14 (w : Word) (p d : Addr) (h : fits d 14 2) :
    let z := (w &&& ~~~(524256 : Word)) ||| (((d.sshiftRight 2).signExtend 32 <<< 5) &&& 524256)
    p + branchOffset z 14 5 = p + d ∧ z &&& 0xfff8001f = w &&& 0xfff8001f := by
  dsimp only
  constructor
  · apply congrArg (fun x => p + x)
    unfold branchOffset
    unfold fits at h
    exact Eq.trans (by by_bits) h
  · by_bits



theorem split_sign (x : Word) :
    ((((((x >>> 5) &&& 524287) <<< 2 ||| ((x >>> 29) &&& 3)).zeroExtend 64) <<< 43).sshiftRight 43) =
      unpack21 x := by unfold unpack21; by_bits

theorem address_field (w : Word) (d : Addr) :
    ((w &&& ~~~(0x60ffffe0 : Word)) ||| ((d.signExtend 32 &&& 3) <<< 29) |||
      (((d.signExtend 32 >>> 2) &&& 524287) <<< 5)) = pack21 w d := by
  unfold pack21
  by_bits

theorem extend_signed21 (x : Addr) :
    (x.signExtend 21).signExtend 64 = ((x <<< 43).sshiftRight 43) := by by_bits

theorem page_units (pc d : Addr) :
    (((pc &&& ~~~(4095 : Addr)) + (d <<< 12)) >>> 12) <<< 12 =
      (pc &&& ~~~(4095 : Addr)) + (d <<< 12) := by
  have align : (pc &&& ~~~(4095 : Addr)) = (pc >>> 12) <<< 12 := by by_bits
  have add (a b : Addr) : (a <<< 12) + (b <<< 12) = (a+b) <<< 12 := by
    simp only [BitVec.shiftLeft_eq_mul_twoPow,BitVec.add_mul]
  rw [align,add]
  generalize (pc >>> 12) + d = x
  by_bits

end Relocation
