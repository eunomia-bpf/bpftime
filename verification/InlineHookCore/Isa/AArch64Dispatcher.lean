import InlineHookCore.Isa.AArch64

namespace AArch64Dispatcher

-- BEGIN TEXT
def returnCode : List (BitVec 32) := [
  0xd50324df, 0xd10083ff, 0xa90047f0, 0xf9000bfe,
  0xaa1f03f0, 0x14000000]

def overrideCode : List (BitVec 32) := [
  0xd50324df, 0xa94047f0, 0x910083ff, 0xd65f03c0]

def entryCode : List (BitVec 32) := [
  0xd50324df, 0xd10c03ff, 0xa90007e0, 0xa9010fe2,
  0xa90217e4, 0xa9031fe6, 0xa90427e8, 0xa9052fea,
  0xa90637ec, 0xa9073fee, 0xa90847f0, 0xa9094ff2,
  0xa90a57f4, 0xa90b5ff6, 0xa90c67f8, 0xa90d6ffa,
  0xa90e77fc, 0xf9007bfe, 0xd53b4202, 0xf9007fe2,
  0xd53b4402, 0xb9031be2, 0xd53b4422, 0xb9031fe2,
  0xad0807e0, 0xad090fe2, 0xad0a17e4, 0xad0b1fe6,
  0xad0c27e8, 0xad0d2fea, 0xad0e37ec, 0xad0f3fee,
  0xad1047f0, 0xad114ff2, 0xad1257f4, 0xad135ff6,
  0xad1467f8, 0xad156ffa, 0xad1677fc, 0xad177ffe,
  0xaa1003e0, 0x910003e1, 0x94000000, 0xaa0003f0,
  0xad4807e0, 0xad490fe2, 0xad4a17e4, 0xad4b1fe6,
  0xad4c27e8, 0xad4d2fea, 0xad4e37ec, 0xad4f3fee,
  0xad5047f0, 0xad514ff2, 0xad5257f4, 0xad535ff6,
  0xad5467f8, 0xad556ffa, 0xad5677fc, 0xad577ffe,
  0xb9431be2, 0xd51b4402, 0xb9431fe2, 0xd51b4422,
  0xf9407fe2, 0xd51b4202, 0xa94007e0, 0xa9410fe2,
  0xa94217e4, 0xa9431fe6, 0xa94427e8, 0xa9452fea,
  0xa94637ec, 0xa9473fee, 0xa9494ff2, 0xa94a57f4,
  0xa94b5ff6, 0xa94c67f8, 0xa94d6ffa, 0xa94e77fc,
  0xf9407bfe, 0x910c03ff, 0xd61f0200]
-- END TEXT

open Isa AArch64
set_option maxRecDepth 8192
set_option maxHeartbeats 8000000

-- Each transfer is a byte offset and the register number in its bank.
def pairs (load vec : Bool) (indices : List Nat) : List Op :=
  indices.map fun i => .pair load vec (2*i) (2*i+1)
    (BitVec.ofNat 64 (if vec then 256+32*i else 16*i))

def save : List Op :=
  [.hint, .adjust (-768)] ++ pairs false false (List.range 15) ++
  [.single false true 30 240, .sys true 0xd51b4200 2, .single false true 2 248,
   .sys true 0xd51b4400 2, .single false false 2 792,
   .sys true 0xd51b4420 2, .single false false 2 796] ++
  pairs false true (List.range 16) ++ [.mov 0 16, .fromSP 1]

def restore : List Op :=
  [.mov 16 0] ++ pairs true true (List.range 16) ++
  [.single true false 2 792, .sys false 0xd51b4400 2,
   .single true false 2 796, .sys false 0xd51b4420 2,
   .single true true 2 248, .sys false 0xd51b4200 2] ++
  pairs true false ((List.range 15).erase 8) ++
  [.single true true 30 240, .adjust 768, .indirect 16]

theorem assembled_frame :
    entryCode.map decode = save ++ [.branch true] ++ restore := by decide +kernel

theorem assembled_return :
    returnCode.map decode = [.hint, .adjust (-32), .pair false false 16 17 0,
      .single false true 30 16, .mov 16 31, .branch false] := by decide +kernel

theorem assembled_override :
    overrideCode.map decode = [.hint,.pair true false 16 17 0,.adjust 32,.indirect 30] := by
  decide +kernel

def spDelta : Op → Addr
  | .adjust n => n
  | _ => 0

theorem align800 (p : Addr) (h : p &&& 15 = 0) :
    p + (-800) = p - 800 ∧ (p + (-800)) &&& 15 = 0 := by
  refine ⟨(BitVec.sub_eq_add_neg _ _).symm, ?_⟩
  have mask (x : Addr) : (x &&& 15).toNat = x.toNat % 16 := by
    rw [BitVec.toNat_and]
    exact Nat.and_two_pow_sub_one_eq_mod _ 4
  apply BitVec.eq_of_toNat_eq
  have h' := congrArg BitVec.toNat h
  rw [mask] at h' ⊢
  change p.toNat % 16 = 0 at h'
  rw [BitVec.toNat_add]
  change (p.toNat + 18446744073709550816) % 18446744073709551616 % 16 = 0
  omega

theorem call_alignment (sp : Addr) (aligned : sp &&& 15 = 0) :
    let ops := (returnCode.map decode).take 5 ++ (entryCode.map decode).take 42
    let atCall := sp + (ops.map spDelta).sum
    atCall = sp - 800 ∧ atCall &&& 15 = 0 := by
  rw [assembled_return, assembled_frame]
  have off : (([Op.hint,.adjust (-32),.pair false false 16 17 0,
      .single false true 30 16, .mov 16 31, .branch false].take 5 ++
      (save ++ [Op.branch true] ++ restore).take 42).map spDelta).sum = -800 := by decide +kernel
  simp only [off]
  exact align800 sp aligned

-- Symbolic register provenance. A call destroys every live register except SP.
-- Frame contents may be edited at x0 and x30 by the callback boundary.
inductive Cell where
  | g (i : Nat) | v (i : Nat) | nzcv | fpcr | fpsr | other
  deriving DecidableEq, Repr

structure Frame where
  live : Cell → Cell := id
  slot : Nat → Cell := fun _ => .other
  sp : Nat := 800

def move (f : Frame) (load : Bool) (r : Cell) (off : Nat) : Frame :=
  if load then {f with live := fun c => if c = r then f.slot off else f.live c}
  else {f with slot := fun i => if i = off then f.live r else f.slot i}

def trace (f : Frame) : Op → Frame
  | .pair load vec a b off =>
    let bank := if vec then Cell.v else Cell.g
    let p := f.sp + off.toNat
    move (move f load (bank a) p) load (bank b) (p + if vec then 16 else 8)
  | .single load _ r off => move f load (.g r) (f.sp + off.toNat)
  | .sys load code r =>
    let sys := if code == 0xd51b4200 then Cell.nzcv else if code == 0xd51b4400 then .fpcr else .fpsr
    let (d,s) := if load then (Cell.g r, sys) else (sys, Cell.g r)
    {f with live := fun c => if c = d then f.live s else f.live c}
  | .adjust n => {f with sp := (f.sp + n.toInt).toNat}
  | .mov d r => {f with live := fun c => if c = .g d then f.live (.g r) else f.live c}
  | .fromSP d => {f with live := fun c => if c = .g d then .other else f.live c}
  | .branch true => {f with live := fun _ => .other}
  | _ => f

def preserved (f : Frame) : Bool :=
  f.sp == 800 && (List.range 31).all (fun i => decide (f.live (.g i) = .g i)) &&
    (List.range 32).all (fun i => decide (f.live (.v i) = .v i)) &&
    [Cell.nzcv,.fpcr,.fpsr].all (fun c => decide (f.live c = c))

theorem frame_round_trip :
    preserved (((returnCode.map decode).take 4 ++ entryCode.map decode ++
      overrideCode.map decode).foldl trace {}) = true := by
  rw [assembled_return,assembled_frame,assembled_override]
  decide +kernel

end AArch64Dispatcher
