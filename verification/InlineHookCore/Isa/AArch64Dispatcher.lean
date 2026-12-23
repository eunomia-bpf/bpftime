import InlineHookCore.Isa.AArch64

namespace AArch64Dispatcher

-- BEGIN TEXT
def tls_addressCode : List (BitVec 32) := [
  0xd53bd040, 0x90000001, 0xf9400021, 0x8b010000,
  0xd65f03c0]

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
  0xaa0103f1, 0xad4807e0, 0xad490fe2, 0xad4a17e4,
  0xad4b1fe6, 0xad4c27e8, 0xad4d2fea, 0xad4e37ec,
  0xad4f3fee, 0xad5047f0, 0xad514ff2, 0xad5257f4,
  0xad535ff6, 0xad5467f8, 0xad556ffa, 0xad5677fc,
  0xad577ffe, 0xb9431be2, 0xd51b4402, 0xb9431fe2,
  0xd51b4422, 0xf9407fe2, 0xd51b4202, 0xa94007e0,
  0xa9410fe2, 0xa94217e4, 0xa9431fe6, 0xa94427e8,
  0xa9452fea, 0xa94637ec, 0xa9473fee, 0xa9494ff2,
  0xa94a57f4, 0xa94b5ff6, 0xa94c67f8, 0xa94d6ffa,
  0xa94e77fc, 0xf9407bfe, 0x910c03ff, 0xd61f0200]

def fast_overrideCode : List (BitVec 32) := [
  0xd50324df, 0xd65f03c0]

def fast_entryCode : List (BitVec 32) := [
  0xd50324df, 0xd10343ff, 0xa90007e0, 0xa9010fe2,
  0xa90217e4, 0xa9031fe6, 0xa9047be8, 0xad0287e0,
  0xad038fe2, 0xad0497e4, 0xad059fe6, 0xaa1003e0,
  0x910003e1, 0x94000000, 0xaa0003f0, 0xa94007e0,
  0xa9410fe2, 0xa94217e4, 0xa9431fe6, 0xa9447be8,
  0xad4287e0, 0xad438fe2, 0xad4497e4, 0xad459fe6,
  0x910343ff, 0xd61f0200]

def fast_returnCode : List (BitVec 32) := [
  0xd50324df, 0xd10203ff, 0xa90407e0, 0xa9050fe2,
  0xa90617e4, 0xa9071fe6, 0xad0007e0, 0xad010fe2,
  0xaa1f03e0, 0x910103e1, 0x94000000, 0xaa0003f0,
  0xa94407e0, 0xa9450fe2, 0xa94617e4, 0xa9471fe6,
  0xad4007e0, 0xad410fe2, 0x910203ff, 0xd61f0200]

def int_entryCode : List (BitVec 32) := [
  0xd50324df, 0xd10143ff, 0xa90007e0, 0xa9010fe2,
  0xa90217e4, 0xa9031fe6, 0xa9047be8, 0xaa1003e0,
  0x910003e1, 0x94000000, 0xaa0003f0, 0xa94007e0,
  0xa9410fe2, 0xa94217e4, 0xa9431fe6, 0xa9447be8,
  0x910143ff, 0xd61f0200]

def int_returnCode : List (BitVec 32) := [
  0xd50324df, 0xd10103ff, 0xa90007e0, 0xa9010fe2,
  0xa90217e4, 0xa9031fe6, 0xaa1f03e0, 0x910003e1,
  0x94000000, 0xaa0003f0, 0xa94007e0, 0xa9410fe2,
  0xa94217e4, 0xa9431fe6, 0x910103ff, 0xd61f0200]

def stack_returnCode : List (BitVec 32) := [
  0xd503201f, 0xd50324df, 0xa8c17bfd, 0xd10083ff,
  0xa90047f0, 0xf9000bfe, 0xd2800030, 0x14000000]

def stack_enterCode : List (BitVec 32) := [
  0xd50324df, 0xd10043ff, 0xf94013f0, 0xa9027bfd,
  0x910083fd, 0xaa1103fe, 0xf9400bf1, 0xf90003f1,
  0xf9400ff1, 0xf90007f1, 0xd61f0200]

def stack_fast_returnCode : List (BitVec 32) := [
  0xd503201f, 0xd50324df, 0xa8c17bfd, 0xd10243ff,
  0xa90407e0, 0xa9050fe2, 0xa90617e4, 0xa9071fe6,
  0xad0007e0, 0xad010fe2, 0xf90043fe, 0xd2800020,
  0x910103e1, 0x94000000, 0xf94043fe, 0xa94407e0,
  0xa9450fe2, 0xa94617e4, 0xa9471fe6, 0xad4007e0,
  0xad410fe2, 0x910243ff, 0xd65f03c0]

def stack_int_returnCode : List (BitVec 32) := [
  0xd503201f, 0xd50324df, 0xa8c17bfd, 0xd10143ff,
  0xa90007e0, 0xa9010fe2, 0xa90217e4, 0xa9031fe6,
  0xf90023fe, 0xd2800020, 0x910003e1, 0x94000000,
  0xf94023fe, 0xa94007e0, 0xa9410fe2, 0xa94217e4,
  0xa9431fe6, 0x910143ff, 0xd65f03c0]

def stack_fast_enterCode : List (BitVec 32) := [
  0xd50324df, 0xa9bf7bfd, 0x910003fd, 0xaa0903fe,
  0xd61f0220]

def bridgeCode : List (BitVec 32) := [
  0xd10083ff, 0xf90003fe, 0xaa1c03e2, 0xaa1d03e3,
  0x910023e4, 0x94000000, 0xaa0103fc, 0xa940a7f1,
  0xf94003fe, 0x910083ff, 0xd65f03c0]
-- END TEXT

-- BEGIN MACH
def darwinCode : List (BitVec 32) := [
  0x90000000, 0xf9400000, 0xf9400008, 0xd61f0100,
  0xd50324df, 0xd10083ff, 0xa90047f0, 0xf9000bfe,
  0xaa1f03f0, 0x14000000, 0xd50324df, 0xa94047f0,
  0x910083ff, 0xd65f03c0, 0xd50324df, 0xd10c03ff,
  0xa90007e0, 0xa9010fe2, 0xa90217e4, 0xa9031fe6,
  0xa90427e8, 0xa9052fea, 0xa90637ec, 0xa9073fee,
  0xa90847f0, 0xa9094ff2, 0xa90a57f4, 0xa90b5ff6,
  0xa90c67f8, 0xa90d6ffa, 0xa90e77fc, 0xf9007bfe,
  0xd53b4202, 0xf9007fe2, 0xd53b4402, 0xb9031be2,
  0xd53b4422, 0xb9031fe2, 0xad0807e0, 0xad090fe2,
  0xad0a17e4, 0xad0b1fe6, 0xad0c27e8, 0xad0d2fea,
  0xad0e37ec, 0xad0f3fee, 0xad1047f0, 0xad114ff2,
  0xad1257f4, 0xad135ff6, 0xad1467f8, 0xad156ffa,
  0xad1677fc, 0xad177ffe, 0xaa1003e0, 0x910003e1,
  0x94000000, 0xaa0003f0, 0xaa0103f1, 0xad4807e0,
  0xad490fe2, 0xad4a17e4, 0xad4b1fe6, 0xad4c27e8,
  0xad4d2fea, 0xad4e37ec, 0xad4f3fee, 0xad5047f0,
  0xad514ff2, 0xad5257f4, 0xad535ff6, 0xad5467f8,
  0xad556ffa, 0xad5677fc, 0xad577ffe, 0xb9431be2,
  0xd51b4402, 0xb9431fe2, 0xd51b4422, 0xf9407fe2,
  0xd51b4202, 0xa94007e0, 0xa9410fe2, 0xa94217e4,
  0xa9431fe6, 0xa94427e8, 0xa9452fea, 0xa94637ec,
  0xa9473fee, 0xf9404ff3, 0xa94a57f4, 0xa94b5ff6,
  0xa94c67f8, 0xa94d6ffa, 0xa94e77fc, 0xf9407bfe,
  0x910c03ff, 0xd61f0200, 0xd50324df, 0xd65f03c0,
  0xd50324df, 0xd10343ff, 0xa90007e0, 0xa9010fe2,
  0xa90217e4, 0xa9031fe6, 0xa9047be8, 0xad0287e0,
  0xad038fe2, 0xad0497e4, 0xad059fe6, 0xaa1003e0,
  0x910003e1, 0x94000000, 0xaa0003f0, 0xa94007e0,
  0xa9410fe2, 0xa94217e4, 0xa9431fe6, 0xa9447be8,
  0xad4287e0, 0xad438fe2, 0xad4497e4, 0xad459fe6,
  0x910343ff, 0xd61f0200, 0xd50324df, 0xd10203ff,
  0xa90407e0, 0xa9050fe2, 0xa90617e4, 0xa9071fe6,
  0xad0007e0, 0xad010fe2, 0xaa1f03e0, 0x910103e1,
  0x94000000, 0xaa0003f0, 0xa94407e0, 0xa9450fe2,
  0xa94617e4, 0xa9471fe6, 0xad4007e0, 0xad410fe2,
  0x910203ff, 0xd61f0200, 0xd50324df, 0xd10143ff,
  0xa90007e0, 0xa9010fe2, 0xa90217e4, 0xa9031fe6,
  0xa9047be8, 0xaa1003e0, 0x910003e1, 0x94000000,
  0xaa0003f0, 0xa94007e0, 0xa9410fe2, 0xa94217e4,
  0xa9431fe6, 0xa9447be8, 0x910143ff, 0xd61f0200,
  0xd50324df, 0xd10103ff, 0xa90007e0, 0xa9010fe2,
  0xa90217e4, 0xa9031fe6, 0xaa1f03e0, 0x910003e1,
  0x94000000, 0xaa0003f0, 0xa94007e0, 0xa9410fe2,
  0xa94217e4, 0xa9431fe6, 0x910103ff, 0xd61f0200,
  0xd503201f, 0xd50324df, 0xa8c17bfd, 0xd10083ff,
  0xa90047f0, 0xf9000bfe, 0xd2800030, 0x14000000,
  0xd50324df, 0xd10043ff, 0xf94013f0, 0xa9027bfd,
  0x910083fd, 0xaa1103fe, 0xf9400bf1, 0xf90003f1,
  0xf9400ff1, 0xf90007f1, 0xd61f0200, 0xd503201f,
  0xd50324df, 0xa8c17bfd, 0xd10243ff, 0xa90407e0,
  0xa9050fe2, 0xa90617e4, 0xa9071fe6, 0xad0007e0,
  0xad010fe2, 0xf90043fe, 0xd2800020, 0x910103e1,
  0x94000000, 0xf94043fe, 0xa94407e0, 0xa9450fe2,
  0xa94617e4, 0xa9471fe6, 0xad4007e0, 0xad410fe2,
  0x910243ff, 0xd65f03c0, 0xd503201f, 0xd50324df,
  0xa8c17bfd, 0xd10143ff, 0xa90007e0, 0xa9010fe2,
  0xa90217e4, 0xa9031fe6, 0xf90023fe, 0xd2800020,
  0x910003e1, 0x94000000, 0xf94023fe, 0xa94007e0,
  0xa9410fe2, 0xa94217e4, 0xa9431fe6, 0x910143ff,
  0xd65f03c0, 0xd50324df, 0xa9bf7bfd, 0x910003fd,
  0xaa0903fe, 0xd61f0220, 0xd10083ff, 0xf90003fe,
  0xaa1c03e2, 0xaa1d03e3, 0x910023e4, 0x94000000,
  0xaa0103fc, 0xa940a7f1, 0xf94003fe, 0x910083ff,
  0xd65f03c0]
-- END MACH

-- Object .tbss extent, alignment and __tls_get_addr references.
-- SP, CFA offset, RA, carrier, saved PC offset, predecessor offset, stub PC.
def unwindRow : List Nat := [31, 0, 30, 28, 0, 224, 4]
def darwinUnwindRow : List Nat := [31, 0, 30, 28, 0, 224, 4]
def stackUnwindRow : List Nat := [31, 16, 30, 29, 16, 8, 4]
def darwinStackUnwindRow : List Nat := [31, 16, 30, 29, 16, 8, 4]
def darwinCompactUnwindMode : Nat := 0x03000000
def tlsLayout : Nat × Nat × Nat := (592, 8, 0)

theorem pt_tls_bound :
    tlsLayout.1 = 16 + 22 * (2 + 8) + 4 + 2 * 22 * 8 ∧ tlsLayout.1 ≤ 592 ∧
    tlsLayout.2.1 = 2^3 ∧ tlsLayout.2.2 = 0 := by decide +kernel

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
  pairs false true (List.range 16) ++ [.mov 0 16, .fromSP 1 0]

def restore : List Op :=
  [.mov 16 0, .mov 17 1] ++ pairs true true (List.range 16) ++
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
  | g (i : Nat) | v (i : Nat) | nzcv | fpcr | fpsr | other | destination | replacement | caller | pending
  deriving DecidableEq, Repr

structure Frame where
  live : Cell → Cell := id
  slot : CallFrame.Bytes Cell := fun _ => (.other,0)
  sp : Nat := 800
  pc : Cell := .other

def move (f : Frame) (load : Bool) (r : Cell) (off n : Nat) : Frame :=
  if load then {f with live := fun c => if c = r then CallFrame.readAs .other f.slot off n else f.live c}
  else {f with slot := CallFrame.store f.slot off n (f.live r)}

def trace (f : Frame) : Op → Frame
  | .pair load vec a b off =>
    let bank := if vec then Cell.v else Cell.g
    let p := f.sp + off.toNat
    let n := if vec then 16 else 8
    move (move f load (bank a) p n) load (bank b) (p+n) n
  | .single load wide r off => move f load (.g r) (f.sp + off.toNat) (if wide then 8 else 4)
  | .sys load code r =>
    let sys := if code == 0xd51b4200 then Cell.nzcv else if code == 0xd51b4400 then .fpcr else .fpsr
    let (d,s) := if load then (Cell.g r, sys) else (sys, Cell.g r)
    {f with live := fun c => if c = d then f.live s else f.live c}
  | .adjust n => {f with sp := (f.sp + n.toInt).toNat}
  | .mov d r => {f with live := fun c => if c = .g d then f.live (.g r) else f.live c}
  | .fromSP d _ => {f with live := fun c => if c = .g d then .other else f.live c}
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

namespace AArch64Dispatcher
open Isa AArch64
set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

theorem helpers :
    tls_addressCode.map decode = [.sys true 0xd51bd040 0,.address 1,.tlsLoad 0,.tlsAdd,.indirect 30] ∧
    fast_overrideCode.map decode = [.hint,.indirect 30] := by decide +kernel

theorem tls_result (s : State) (page offset : Addr) :
    let a := execute s (.sys true 0xd51bd040 0) 0 0
    let b := execute a (.address 1) page 0
    let c := execute b (.tlsLoad offset) 0 0
    let r := execute (execute c .tlsAdd 0 0) (.indirect 30) 0 0
    r.x 0 = s.tpidr_el0 + read s.mem (page + offset) 8 ∧ r.pc = s.x 30 ∧ r.sp = s.sp :=
  ⟨rfl,rfl,rfl⟩

-- With IH_STACK_FRAME, ih_stack_enter / ih_stack_fast_enter lower SP by 16 bytes
-- before entering the target, so runtime PAC signing in ffi/rust/src/lib.rs
-- (`sign(stub, sp - 16)` gated on `s.pac` / `HWCAP_PACA`) matches the target's
-- `autiasp` modifier and `ih_stack_*_return` restores SP to `p`.
theorem stack_return_modifier (p : Addr) (intOnly : Bool) :
    (p - 16) + 16 = p ∧
    (p - 16) + 16 - 32 - 768 + 800 = p ∧
    (p - 16) + 16 - (if intOnly then 80 else 144) + (if intOnly then 80 else 144) = p := by
  cases intOnly <;> simp only [BitVec.sub_eq_add_neg, BitVec.add_assoc, ↓reduceIte, Bool.false_eq_true] <;>
    exact ⟨BitVec.add_zero p, BitVec.add_zero p, BitVec.add_zero p⟩

-- The same reconstructed SP is the PAC modifier for the saved caller LR.
theorem return_modifier (p : Addr) (intOnly : Bool) :
    p - 32 - 768 + 800 = p ∧
    p - (if intOnly then 64 else 128) + 64 + (if intOnly then 0 else 64) = p := by
  cases intOnly <;> simp only [BitVec.sub_eq_add_neg, BitVec.add_assoc, ↓reduceIte, Bool.false_eq_true] <;>
    exact ⟨BitVec.add_zero p, BitVec.add_zero p⟩

theorem override_exit (s : State) (fast : Bool) :
    let a := if fast then s else execute (execute s (.pair true false 16 17 0) 0 0) (.adjust 32) 0 0
    let r := execute a (.indirect 30) 0 0
    r.pc = s.x 30 ∧ r.x 0 = s.x 0 ∧ r.sp = s.sp + (if fast then 0 else 32) := by
  cases fast <;> simp [execute,reg,put]
  rfl

def quick (leave intOnly : Bool) :=
  if leave then (if intOnly then int_returnCode else fast_returnCode)
  else (if intOnly then int_entryCode else fast_entryCode)

def runOp (leave intOnly replace pending : Bool) (s : CallFrame.State) : Op → CallFrame.State
  | .hint => s
  | .adjust n => {s with sp := (s.sp + n.toInt).toNat}
  | .pair load vec a b off =>
    let p := s.sp + off.toNat
    let t := {s with valid := s.valid && !(intOnly && vec)}
    CallFrame.access (CallFrame.access t load vec a p) load vec b (p + if vec then 16 else 8)
  | .mov d r => {s with g := CallFrame.set s.g d (if r == 31 then .zero else s.g r)}
  | .fromSP d off => {s with g := CallFrame.set s.g d (.frame (s.sp + off.toNat))}
  | .branch true => CallFrame.dispatch s true leave intOnly replace pending
  | .indirect r => {s with pc := s.g r}
  | _ => {s with valid := false}

theorem quick_preservation (leave intOnly replace pending : Bool)
    (legal : (leave && (replace || pending)) = false) (allowed : (pending && replace) = false) :
    CallFrame.preserved (((quick leave intOnly).map decode).foldl (runOp leave intOnly replace pending) (CallFrame.initial true leave))
      true leave intOnly replace pending = true := by
  cases leave <;> cases intOnly <;> cases replace <;> cases pending <;> first | contradiction | decide +kernel

def intStep (call : State → State) (s : State) (op : Op) :=
  match op with
  | .branch true => call s
  | _ => execute s op 0 0

theorem int_vectors (call : State → State) (integer : ∀ s, (call s).q = s.q)
    (s : State) (leave : Bool) :
    (((quick leave true).map decode).foldl (intStep call) s).q = s.q := by
  cases leave
  · exact integer _
  · exact integer _
end AArch64Dispatcher

namespace AArch64Dispatcher
open Isa AArch64
set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

def fullStep (resume replace pending : Bool) (f : Frame) : Op → Frame
  | .branch true =>
    {f with live := fun c => if c = .g 0 then .destination else .other
            slot := if replace then CallFrame.store f.slot f.sp 8 .replacement
              else if resume then CallFrame.store f.slot (f.sp+240) 8 .caller
              else if pending then CallFrame.store f.slot (f.sp+240) 8 .pending
              else f.slot}
  | .indirect r => {f with pc := f.live (.g r)}
  | op => trace f op

theorem full_transfer (resume replace pending : Bool)
    (entryOnly : (resume && (replace || pending)) = false)
    (exclusive : (replace && pending) = false) :
    let step := fullStep resume replace pending
    let atTail := ((returnCode.map decode).take 4 ++ entryCode.map decode).foldl step {}
    let f := ((overrideCode.map decode).take (if resume || replace then 4 else 3)).foldl step atTail
    atTail.pc = .destination ∧ atTail.sp = 768 ∧
    f.pc = (if resume then .caller else if replace then .g 30 else .destination) ∧
    f.live (.g 0) = (if replace then .replacement else .g 0) ∧
    f.live (.g 30) = (if resume then .caller else if pending then .pending else .g 30) ∧
    preserved {f with live := fun c => if (c = Cell.g 0 ∨ c = Cell.g 30) then c else f.live c} = true := by
  rw [assembled_return,assembled_frame,assembled_override]
  cases resume <;> cases replace <;> cases pending <;> first | contradiction | decide +kernel
end AArch64Dispatcher

namespace AArch64Dispatcher
open Isa AArch64

-- Each word is read from the memory current at that instruction, so stores
-- overlapping a later instruction must also satisfy its byte equality.
def fetched (s : State) : List Word → Prop
  | [] => True
  | w :: ws => read s.mem s.pc 4 = w ∧ fetched (step s w) ws

theorem replay (s : State) (ws : List Word) (h : fetched s ws) :
    steps s ws.length = ws.foldl step s := by
  induction ws generalizing s with
  | nil => rfl
  | cons w ws ih =>
    obtain ⟨hw,hrest⟩ := h
    rw [List.length_cons,steps,hw,List.foldl_cons,ih _ hrest]

set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

theorem override_steps (s : State) (fast : Bool)
    (ready : s.fault = false)
    (load : fetched s (if fast then fast_overrideCode else overrideCode)) :
    let t := steps s (if fast then 2 else 4)
    t.pc = s.x 30 ∧ t.sp = s.sp + (if fast then 0 else 32) ∧
    t.x 0 = s.x 0 ∧ t.mem = s.mem ∧ t.q = s.q ∧ t.fault = false := by
  have bt : decode 0xd50324df = .hint := by decide +kernel
  have ld : decode 0xa94047f0 = .pair true false 16 17 0 := by decide +kernel
  have ad : decode 0x910083ff = .adjust 32 := by decide +kernel
  have rt : decode 0xd65f03c0 = .indirect 30 := by decide +kernel
  cases fast <;> erw [replay _ _ load] <;>
    simp only [overrideCode,fast_overrideCode,List.foldl_cons,List.foldl_nil,step,bt,ld,ad,rt,execute,ready,Bool.false_eq_true,ite_false,ite_true,put,reg] <;> simp

def quickCall (leave intOnly : Bool) : Nat :=
  if leave then (if intOnly then 8 else 10) else (if intOnly then 9 else 13)

-- The prefix contains only non-faulting frame operations.
def frameOp : Op → Bool
  | .hint | .adjust _ | .pair .. | .single .. | .fromSP .. | .mov .. | .sys .. => true
  | _ => false

private theorem frame_change (s : State) (op : Op) (dest next : Addr)
    (ok : frameOp op = true) (ready : s.fault = false) :
    let t := execute s op dest next
    t.sp = s.sp + spDelta op ∧ t.fault = false := by
  cases op <;> simp [frameOp] at ok
  all_goals simp [execute,spDelta,put,putQ,ready]
  all_goals repeat
    first | split | simp

theorem frame_steps (s : State) (ws : List Word) (ready : s.fault = false)
    (load : fetched s ws) (ops : (ws.map decode).all frameOp = true) :
    let t := steps s ws.length
    t.sp = s.sp + ((ws.map decode).map spDelta).sum ∧ t.fault = false := by
  induction ws generalizing s with
  | nil => simp [steps,ready]
  | cons w ws ih =>
    obtain ⟨hw,rest⟩ := load
    simp only [List.map_cons,List.all_cons,Bool.and_eq_true] at ops
    have head : (step s w).sp = s.sp + spDelta (decode w) ∧ (step s w).fault = false := by
      rw [step,ite_eq_right (by simp [ready])]
      exact frame_change _ _ _ _ ops.1 ready
    have tail := ih _ head.2 rest ops.2
    simp only [List.length_cons,steps,hw,List.map_cons,List.sum_cons,tail.1,tail.2,head.1,
      BitVec.add_assoc,and_self]

theorem quick_call_steps (s : State) (leave intOnly : Bool) (ready : s.fault = false)
    (aligned : s.sp &&& 15 = 0)
    (load : fetched s ((quick leave intOnly).take (quickCall leave intOnly))) :
    let t := steps s (quickCall leave intOnly)
    t.sp &&& 15 = 0 ∧ t.fault = false ∧
    (quick leave intOnly)[quickCall leave intOnly]? = some 0x94000000 := by
  have facts :
      let ws := (quick leave intOnly).take (quickCall leave intOnly)
      ws.length = quickCall leave intOnly ∧ (ws.map decode).all frameOp = true ∧
      ((ws.map decode).map spDelta).sum =
        -(if leave then 64 else 80) + -(if intOnly then 0 else if leave then 64 else 128) ∧
      (quick leave intOnly)[quickCall leave intOnly]? = some 0x94000000 := by
    cases leave <;> cases intOnly <;> decide +kernel
  obtain ⟨len,ops,delta,bl⟩ := facts
  have h := frame_steps s _ ready load ops
  rw [len,delta] at h
  refine ⟨?_,h.2,bl⟩
  rw [h.1,← BitVec.add_assoc]
  have align := CallFrame.aligned s.sp true leave intOnly aligned
  simpa only [ite_true,Bool.true_or,BitVec.sub_eq_add_neg] using align

end AArch64Dispatcher

namespace AArch64Dispatcher
open Isa AArch64

theorem full_call_steps (s : State) (ready : s.fault = false)
    (aligned : s.sp &&& 15 = 0) (load : fetched s (entryCode.take 42)) :
    let t := steps s 42
    t.sp = s.sp - 768 ∧ t.sp &&& 15 = 0 ∧ t.fault = false ∧
    entryCode[42]? = some 0x94000000 := by
  have facts : (entryCode.take 42).length = 42 ∧
      ((entryCode.take 42).map decode).all frameOp = true ∧
      (((entryCode.take 42).map decode).map spDelta).sum = -768 ∧
      entryCode[42]? = some 0x94000000 := by decide +kernel
  obtain ⟨len,ops,delta,bl⟩ := facts
  have h := frame_steps s _ ready load ops
  rw [len,delta] at h
  refine ⟨h.1.trans (BitVec.sub_eq_add_neg _ _).symm,?_,h.2,bl⟩
  rw [h.1]
  have mask (x : Addr) : (x &&& 15).toNat = x.toNat % 16 := by
    rw [BitVec.toNat_and]
    exact Nat.and_two_pow_sub_one_eq_mod _ 4
  apply BitVec.eq_of_toNat_eq
  have h' := congrArg BitVec.toNat aligned
  rw [mask] at h' ⊢
  change s.sp.toNat % 16 = 0 at h'
  rw [BitVec.toNat_add]
  change (s.sp.toNat + 18446744073709550848) % 18446744073709551616 % 16 = 0
  omega

def integerOp : Op → Bool
  | .hint | .adjust _ | .pair _ false .. | .mov .. | .fromSP .. | .indirect _ | .branch true => true
  | _ => false

private theorem banks (s : State) (op : Op) (dest next : Addr) (ok : integerOp op = true) :
    let t := execute s op dest next
    t.q = s.q ∧ t.fpcr = s.fpcr ∧ t.fpsr = s.fpsr := by
  cases op <;> try solve | rfl | exact ⟨rfl,rfl,rfl⟩ | cases ok
  case pair load vec a b off =>
    cases vec <;> cases load <;> first | exact ⟨rfl,rfl,rfl⟩ | cases ok
  case branch link => cases link <;> exact ⟨rfl,rfl,rfl⟩

theorem integer_steps (s : State) (ws : List Word)
    (load : fetched s ws) (ops : (ws.map decode).all integerOp = true) :
    let t := steps s ws.length
    t.q = s.q ∧ t.fpcr = s.fpcr ∧ t.fpsr = s.fpsr := by
  induction ws generalizing s with
  | nil => exact ⟨rfl,rfl,rfl⟩
  | cons w ws ih =>
    obtain ⟨hw,rest⟩ := load
    simp only [List.map_cons,List.all_cons,Bool.and_eq_true] at ops
    have head : (step s w).q = s.q ∧ (step s w).fpcr = s.fpcr ∧ (step s w).fpsr = s.fpsr := by
      rw [step]
      split
      · exact ⟨rfl,rfl,rfl⟩
      · exact banks _ _ _ _ ops.1
    have tail := ih _ rest ops.2
    simp only [List.length_cons,steps,hw,tail.1,tail.2.1,tail.2.2,head.1,head.2.1,head.2.2,and_self]

theorem integer_halves (s t : State) (leave : Bool)
    (pre : fetched s ((quick leave true).take (quickCall leave true)))
    (post : fetched t ((quick leave true).drop (quickCall leave true + 1))) :
    let before := steps s (quickCall leave true)
    let after := steps t (if leave then 7 else 8)
    before.q = s.q ∧ before.fpcr = s.fpcr ∧ before.fpsr = s.fpsr ∧
    after.q = t.q ∧ after.fpcr = t.fpcr ∧ after.fpsr = t.fpsr := by
  have a := integer_steps s _ pre (by cases leave <;> decide +kernel)
  have b := integer_steps t _ post (by cases leave <;> decide +kernel)
  cases leave <;> exact ⟨a.1,a.2.1,a.2.2,b⟩
end AArch64Dispatcher

namespace AArch64Dispatcher
open Isa AArch64

theorem fast_frame_pointer (s : State) :
    decode (bridgeCode[3]!) = .mov 3 29 ∧
    (execute s (.mov 3 29) 0 0).x 3 = s.x 29 := by
  constructor
  · decide +kernel
  · rfl

theorem fast_return_stack (s : State) :
    decode (fast_returnCode[9]!) = .fromSP 1 64 ∧
    (execute s (.fromSP 1 64) 0 0).x 1 + 64 = s.sp + 128 := by
  constructor
  · decide +kernel
  · change s.sp + 64 + 64 = s.sp + 128
    simp [BitVec.add_assoc]
end AArch64Dispatcher

namespace AArch64Dispatcher
open Isa AArch64
set_option maxHeartbeats 16000000
set_option maxRecDepth 8192

-- Verify ih_bridge instructions: 32-byte frame, carrier/fp/out forwarding, dispatch call,
-- carrier & stack-frame scratch load (x17, x9), and return.
theorem bridge_bytes :
    bridgeCode.length = 11 ∧
    bridgeCode.map decode =
      [.adjust (-32), .single false true 30 0, .mov 2 28, .mov 3 29, .fromSP 4 8,
       .branch true, .mov 28 1, .pair true false 17 9 8, .single true true 30 0,
       .adjust 32, .indirect 30] := by
  decide +kernel

-- Verify every IH_STACK_FRAME AArch64 stub: standard 16-byte CFA/FP/LR frame, zero x28 carrier
-- dependence, exact NOP+BTI prefix, and exact SP balance across all 3 ABI modes.
theorem stack_frame_stubs_decoded :
    stack_returnCode.length = 8 ∧
    stack_returnCode[2]! = 0xa8c17bfd ∧
    (stack_returnCode.take 2).map decode = [.hint, .hint] ∧
    (stack_returnCode.drop 3).map decode =
      [.adjust (-32), .pair false false 16 17 0, .single false true 30 16,
       .moveWide false 16 0 1, .branch false] ∧
    stack_enterCode.length = 11 ∧
    stack_enterCode.map decode =
      [.hint, .adjust (-16), .single true true 16 32, .pair false false 29 30 32,
       .fromSP 29 32, .mov 30 17, .single true true 17 16, .single false true 17 0,
       .single true true 17 24, .single false true 17 8, .indirect 16] ∧
    stack_fast_returnCode.length = 23 ∧
    stack_fast_returnCode[2]! = 0xa8c17bfd ∧
    (stack_fast_returnCode.take 2).map decode = [.hint, .hint] ∧
    (stack_fast_returnCode.drop 3).map decode =
      [.adjust (-144),
       .pair false false 0 1 64, .pair false false 2 3 80,
       .pair false false 4 5 96, .pair false false 6 7 112,
       .pair false true 0 1 0, .pair false true 2 3 32,
       .single false true 30 128, .moveWide false 0 0 1, .fromSP 1 64, .branch true,
       .single true true 30 128,
       .pair true false 0 1 64, .pair true false 2 3 80,
       .pair true false 4 5 96, .pair true false 6 7 112,
       .pair true true 0 1 0, .pair true true 2 3 32,
       .adjust 144, .indirect 30] ∧
    stack_int_returnCode.length = 19 ∧
    stack_int_returnCode[2]! = 0xa8c17bfd ∧
    (stack_int_returnCode.take 2).map decode = [.hint, .hint] ∧
    (stack_int_returnCode.drop 3).map decode =
      [.adjust (-80),
       .pair false false 0 1 0, .pair false false 2 3 16,
       .pair false false 4 5 32, .pair false false 6 7 48,
       .single false true 30 64, .moveWide false 0 0 1, .fromSP 1 0, .branch true,
       .single true true 30 64,
       .pair true false 0 1 0, .pair true false 2 3 16,
       .pair true false 4 5 32, .pair true false 6 7 48,
       .adjust 80, .indirect 30] ∧
    stack_fast_enterCode.length = 5 ∧
    stack_fast_enterCode[1]! = 0xa9bf7bfd ∧
    decode (stack_fast_enterCode[0]!) = .hint ∧
    (stack_fast_enterCode.drop 2).map decode = [.fromSP 29 0, .mov 30 9, .indirect 17] ∧
    stackUnwindRow = [31, 16, 30, 29, 16, 8, 4] ∧
    darwinStackUnwindRow = stackUnwindRow := by
  decide +kernel

-- Exact Mach-O __text decomposition for aarch64-apple-darwin:
--   - _ih_tls_address uses Mach-O TLVPPAGE/TLVPPAGEOFF indirect tail branch
--   - _ih_entry matches Linux entryCode word-for-word except index 75, where
--     `ldr x19, [sp, #152]` replaces `ldp x18, x19, [sp, #144]` so Darwin's
--     reserved platform register x18 is never modified.
--   - Every other stub is word-identical to Linux ELF.
def darwinTlsCode : List (BitVec 32) := darwinCode.take 4
def darwinEntryCode : List (BitVec 32) := (darwinCode.drop 14).take 84

theorem darwin_structure :
    darwinCode =
      darwinTlsCode ++ returnCode ++ overrideCode ++ darwinEntryCode ++
      fast_overrideCode ++ fast_entryCode ++ fast_returnCode ++
      int_entryCode ++ int_returnCode ++
      stack_returnCode ++ stack_enterCode ++
      stack_fast_returnCode ++ stack_int_returnCode ++
      stack_fast_enterCode ++ bridgeCode ∧
    darwinTlsCode = [0x90000000, 0xf9400000, 0xf9400008, 0xd61f0100] ∧
    decode (darwinTlsCode[0]!) = .address 0 ∧
    decode (darwinTlsCode[3]!) = .indirect 8 ∧
    darwinEntryCode.take 75 = entryCode.take 75 ∧
    darwinEntryCode[75]! = 0xf9404ff3 ∧
    decode (darwinEntryCode[75]!) = .single true true 19 152 ∧
    darwinEntryCode.drop 76 = entryCode.drop 76 ∧
    darwinUnwindRow = unwindRow ∧
    darwinStackUnwindRow = stackUnwindRow ∧
    darwinCompactUnwindMode = 0x03000000 := by
  decide +kernel

-- Darwin full-frame round-trip: preserves SP, every GPR x0..x30 (with x18 never overwritten
-- on restore), every SIMD vector q0..q31, NZCV, FPCR, and FPSR.
theorem darwin_frame_round_trip :
    let f := ((returnCode.map decode).take 4 ++ darwinEntryCode.map decode ++
      overrideCode.map decode).foldl trace {}
    f.sp = 800 ∧
    (List.range 31).all (fun i => i == 18 || decide (f.live (.g i) = .g i)) = true ∧
    (List.range 32).all (fun i => decide (f.live (.v i) = .v i)) = true ∧
    [Cell.nzcv, .fpcr, .fpsr].all (fun c => decide (f.live c = c)) = true := by
  decide +kernel

end AArch64Dispatcher
