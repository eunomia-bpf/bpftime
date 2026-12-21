import InlineHookCore.Isa.X86_64
import InlineHookCore.Isa.AArch64

/- Adapted from jyh/x86lean and leanprover/LNSym under Apache-2.0.
   Arm excerpts copyright (c) 2023, 2024 Amazon.com, Inc. or its affiliates.
   Authors include Shilpi Goel and Yan Peng. See verification/Apache-2.0.txt.
   The marked definitions omit comments and tactic registrations. The local
   adapters supply operands, memory, state access and error representation. -/
namespace PublicX86
open Isa X86_64
structure Flags where
  cf : Bool
  pf : Bool
  zf : Bool
  sf : Bool
  of : Bool
  af : Bool
-- upstream X86/Syntax.lean 1108 1131
inductive Cc where
  | o | no | b | ae | e | ne | be | a
  | s | ns | p | np | l | ge | le | g
  deriving DecidableEq, Repr, Inhabited, BEq

def Cc.eval : Cc → Flags → Bool
  | .o,  f => f.of
  | .no, f => !f.of
  | .b,  f => f.cf
  | .ae, f => !f.cf
  | .e,  f => f.zf
  | .ne, f => !f.zf
  | .be, f => f.cf || f.zf
  | .a,  f => !f.cf && !f.zf
  | .s,  f => f.sf
  | .ns, f => !f.sf
  | .p,  f => f.pf
  | .np, f => !f.pf
  | .l,  f => f.sf != f.of
  | .ge, f => f.sf == f.of
  | .le, f => f.zf || (f.sf != f.of)
  | .g,  f => !f.zf && (f.sf == f.of)
-- end upstream
-- upstream X86/Semantics.lean 140 142
def canonical (v : BitVec 64) : Bool :=
  (v >>> 47) == 0 || (v >>> 47) == 0x1FFFF
-- end upstream
inductive Size where
  | q
def Size.bytes (_ : Size) := 8
abbrev Val := Addr
abbrev Cpu := State
def Cpu.flags (s : Cpu) : Flags :=
  ⟨s.rflags.getLsbD 0,s.rflags.getLsbD 2,s.rflags.getLsbD 6,s.rflags.getLsbD 7,s.rflags.getLsbD 11,s.rflags.getLsbD 4⟩
structure Regs where
  get : Reg → Addr
def Cpu.regs (s : Cpu) : Regs := ⟨s.gpr⟩
def _root_.X86_64.Reg.rsp : Reg := 4
def Cpu.setRip (s : Cpu) (p : Addr) : Cpu := {s with rip := p}
inductive Stop where
  | illegalOperands (msg : String)
  | unimplemented (msg : String)
def Cpu.halt (s : Cpu) (_ : Stop) := {s with halted := true}
def Cpu.setReg (s : Cpu) (_ : Size) (r : Reg) (v : Addr) : Cpu := put s r v
def Cpu.readMem (s : Cpu) (_ : Size) (p : Addr) := read s.mem p 8
def Cpu.writeMem (s : Cpu) (_ : Size) (p v : Addr) : Cpu := {s with mem := write s.mem p 8 v}
structure Ea where
  disp : Addr
  base : Option Reg
def Ea.offset (a : Ea) (s : Cpu) (nr : Addr) :=
  (match a.base with | none => nr | some r => s.gpr r) + a.disp
inductive Operand where
  | reg (r : Reg)
  | mem (ea : Ea)
  | imm (v : Addr)
def wellFormed2 : Operand → Operand → Bool
  | .mem _, .mem _ => false
  | _, _ => true
def Cpu.readOperand (s : Cpu) (sz : Size) (nr : Addr) : Operand → Addr
  | .reg r => s.gpr r
  | .mem a => s.readMem sz (a.offset s nr)
  | .imm v => v
def Cpu.writeOperand (s : Cpu) (sz : Size) (nr : Addr) (op : Operand) (v : Addr) : Cpu :=
  match op with
  | .reg r => s.setReg sz r v
  | .mem a => s.writeMem sz (a.offset s nr) v
  | .imm _ => s.halt (.illegalOperands "immediate destination")
namespace Cpu
-- upstream X86/Semantics.lean 172 174
def setRipChecked (s : Cpu) (v : BitVec 64) : Cpu :=
  if canonical v then { s with rip := v }
  else s.halt (.unimplemented "non-canonical branch target (#GP(0) in hardware)")
-- end upstream
-- upstream X86/Semantics.lean 210 217
def push (s : Cpu) (sz : Size) (v : Val) : Cpu :=
  let sp := s.regs.get .rsp - BitVec.ofNat 64 sz.bytes
  (s.writeMem sz sp v).setReg .q .rsp sp

def popValue (s : Cpu) (sz : Size) : Val × Cpu :=
  let sp := s.regs.get .rsp
  let v := s.readMem sz sp
  (v, s.setReg .q .rsp (sp + BitVec.ofNat 64 sz.bytes))
-- end upstream
end Cpu
inductive Target where
  | rel (d : Addr)
  | indirect (o : Operand)
def Size.bits (_ : Size) := 64
namespace Value
def msb (_ : Size) (v : Val) := v.getLsbD 63
def isZero (_ : Size) (v : Val) := v == 0
def trunc (_ : Size) (v : Val) := v
def uval (_ : Size) (v : Val) := v.toNat
-- upstream X86/Value.lean 128 130
def parity8 (v : Val) : Bool :=
  !(v.getLsbD 0 ^^ v.getLsbD 1 ^^ v.getLsbD 2 ^^ v.getLsbD 3 ^^
    v.getLsbD 4 ^^ v.getLsbD 5 ^^ v.getLsbD 6 ^^ v.getLsbD 7)
-- end upstream
end Value
namespace Flags
-- upstream X86/Flags.lean 36 40
def fromResult (sz : Size) (res : Val) (f : Flags) : Flags :=
  { f with
    sf := Value.msb sz res
    zf := Value.isZero sz res
    pf := Value.parity8 res }
-- end upstream
-- upstream X86/Flags.lean 46 46
def auxCarry (a b res : Val) : Bool := (a ^^^ b ^^^ res).getLsbD 4
-- end upstream
-- upstream X86/Flags.lean 51 51
def addResult (sz : Size) (a b : Val) : Val := Value.trunc sz (a + b)
-- end upstream
-- upstream X86/Flags.lean 54 55
def addCF (sz : Size) (a b : Val) : Bool :=
  decide (2 ^ sz.bits ≤ Value.uval sz a + Value.uval sz b)
-- end upstream
-- upstream X86/Flags.lean 58 66
def addOF (sz : Size) (a b res : Val) : Bool :=
  (Value.msb sz a == Value.msb sz b) && (Value.msb sz res != Value.msb sz a)

def add (sz : Size) (a b : Val) (f : Flags) : Flags :=
  let res := addResult sz a b
  { fromResult sz res f with
    cf := addCF sz a b
    af := auxCarry a b res
    of := addOF sz a b res }
-- end upstream
-- upstream X86/Flags.lean 71 71
def subResult (sz : Size) (a b : Val) : Val := Value.trunc sz (a - b)
-- end upstream
-- upstream X86/Flags.lean 74 75
def subCF (sz : Size) (a b : Val) : Bool :=
  decide (Value.uval sz a < Value.uval sz b)
-- end upstream
-- upstream X86/Flags.lean 78 86
def subOF (sz : Size) (a b res : Val) : Bool :=
  (Value.msb sz a != Value.msb sz b) && (Value.msb sz res != Value.msb sz a)

def sub (sz : Size) (a b : Val) (f : Flags) : Flags :=
  let res := subResult sz a b
  { fromResult sz res f with
    cf := subCF sz a b
    af := auxCarry a b res
    of := subOF sz a b res }
-- end upstream
end Flags
def Cpu.setFlags (s : Cpu) (f : Flags) : Cpu :=
  let v := flag (flag (flag s.rflags 0 f.cf) 2 f.pf) 4 f.af
  {s with rflags := flag (flag (flag v 6 f.zf) 7 f.sf) 11 f.of}
inductive Bin where
  | add | sub
inductive Instr where
  | bin (k : Bin) (sz : Size) (dst src : Operand)
  | mov (sz : Size) (dst src : Operand)
  | lea (sz : Size) (dst : Reg) (ea : Ea)
  | push (sz : Size) (src : Operand)
  | pop (sz : Size) (dst : Operand)
  | jmp (t : Target)
  | jcc (c : Cc) (d : Addr)
  | nop (dst : Option Operand)
  | endbr64
  | ret
  | call (t : Target)
def eval (s : Cpu) (nr : Addr) : Instr → Cpu
-- upstream X86/Semantics.lean 4615 4619
  | .mov sz dst src =>
      if !wellFormed2 dst src then s.halt (.illegalOperands "mov: two memory operands")
      else
        let v := s.readOperand sz nr src
        (s.writeOperand sz nr dst v).setRip nr
-- end upstream
-- upstream X86/Semantics.lean 4622 4635
  | .bin k sz dst src =>
      if !wellFormed2 dst src then s.halt (.illegalOperands "two memory operands")
      else
        let a := s.readOperand sz nr dst
        let b := s.readOperand sz nr src
        match k with
        | .add =>
            let res := Flags.addResult sz a b
            let s := s.setFlags (Flags.add sz a b s.flags)
            (s.writeOperand sz nr dst res).setRip nr
        | .sub =>
            let res := Flags.subResult sz a b
            let s := s.setFlags (Flags.sub sz a b s.flags)
            (s.writeOperand sz nr dst res).setRip nr
-- end upstream
-- upstream X86/Semantics.lean 4809 4832
  | .lea sz dst ea =>
      ((s.setReg sz dst (ea.offset s nr)).setRip nr)

  | .push sz src =>
      let v := s.readOperand sz nr src
      (s.push sz v).setRip nr
  | .pop sz dst =>
      let (v, s) := s.popValue sz
      (s.writeOperand sz nr dst v).setRip nr

  | .jmp t =>
      match t with
      | .rel d => s.setRipChecked (nr + d)
      | .indirect o => s.setRipChecked (s.readOperand .q nr o)
  | .jcc c d =>
      if c.eval s.flags then s.setRipChecked (nr + d) else s.setRip nr
-- end upstream
-- upstream X86/Semantics.lean 4996 4996
  | .nop _ => s.setRip nr
-- end upstream
-- upstream X86/Semantics.lean 4998 4998
  | .endbr64 => s.setRip nr
-- end upstream
-- upstream X86/Semantics.lean 5014 5019
  | .ret =>
      let sp := s.regs.get .rsp
      let tgt := s.readMem .q sp
      if canonical tgt then
        { s.setReg .q .rsp (sp + 8) with rip := tgt }
      else s.halt (.unimplemented "non-canonical return address (#GP(0) in hardware)")
-- end upstream
-- upstream X86/Semantics.lean 5214 5229
  | .call t =>
      match t with
      | .rel d =>
          if canonical (nr + d) then (s.push .q nr).setRip (nr + d)
          else s.halt (.unimplemented "non-canonical branch target (#GP(0) in hardware)")
      | .indirect o =>
          let tgt := s.readOperand .q nr o
          if canonical tgt then (s.push .q nr).setRip tgt
          else s.halt (.unimplemented "non-canonical branch target (#GP(0) in hardware)")
-- end upstream
end PublicX86

namespace BitVec
def lsb (w : BitVec n) (i : Nat) := extractLsb' i 1 w
-- upstream Arm/BitVec.lean 306 311
abbrev partInstall (start len : Nat) (val : BitVec len) (x : BitVec n): BitVec n :=
  let mask := allOnes len
  let val_aligned := (zeroExtend n val) <<< start
  let mask_with_hole := ~~~ ((zeroExtend n mask) <<< start)
  let x_with_hole := x &&& mask_with_hole
  x_with_hole ||| val_aligned
-- end upstream
end BitVec
namespace PublicArm
open BitVec Isa AArch64
abbrev ArmState := State
inductive StateError where
  | Illegal (s : String)
  | Unimplemented (s : String)
  | Fault (s : String)
def write_err (_ : StateError) (s : ArmState) := {s with fault := true}
inductive PFlag where
  | N | Z | C | V
def read_flag (f : PFlag) (s : ArmState) :=
  lsb s.nzcv (match f with | .N => 31 | .Z => 30 | .C => 29 | .V => 28)
def read_pc := State.pc
def write_pc (p : Addr) (s : ArmState) := {s with pc := p}
abbrev R := BitVec 5
def read_gpr_zr (n : Nat) (r : R) (s : State) := (reg s r.toNat).setWidth n
def read_gpr (n : Nat) (r : R) (s : State) :=
  if r = 31 then s.sp.setWidth n else read_gpr_zr n r s
def write_gpr_zr (n : Nat) (r : R) (v : BitVec n) (s : State) := put s r.toNat (v.setWidth 64)
def write_gpr (n : Nat) (r : R) (v : BitVec n) (s : State) :=
  if r = 31 then {s with sp := v.setWidth 64} else write_gpr_zr n r v s
structure Cond_branch_imm_cls where
  imm19 : BitVec 19
  o0 : BitVec 1
  cond : BitVec 4
structure Uncond_branch_imm_cls where
  op : BitVec 1
  imm26 : BitVec 26
structure Uncond_branch_reg_cls where
  opc : BitVec 4
  op2 : R
  op3 : BitVec 6
  Rn : R
  op4 : R
  deriving Repr
structure Hints_cls where
  CRm : BitVec 4
  op2 : BitVec 3
  deriving Repr
instance : ToString Uncond_branch_reg_cls := ⟨reprStr⟩
instance : ToString Hints_cls := ⟨reprStr⟩
-- upstream Arm/Insts/BR/Cond_branch_imm.lean 19 57
def Cond_branch_imm_inst.branch_taken_pc
  (inst : Cond_branch_imm_cls) (pc : BitVec 64) : BitVec 64 :=
  let offset := signExtend 64 (inst.imm19 ++ 0b00#2)
  pc + offset

def Cond_branch_imm_inst.condition_holds
  (inst : Cond_branch_imm_cls) (s : ArmState) : Bool :=
  let Z := read_flag PFlag.Z s
  let C := read_flag PFlag.C s
  let N := read_flag PFlag.N s
  let V := read_flag PFlag.V s
  let result :=
    match (extractLsb' 1 3 inst.cond) with
    | 0b000#3 => Z = 1#1
    | 0b001#3 => C = 1#1
    | 0b010#3 => N = 1#1
    | 0b011#3 => V = 1#1
    | 0b100#3 => C = 1#1 ∧ Z = 0#1
    | 0b101#3 => N = V
    | 0b110#3 => N = V ∧ Z = 0#1
    | 0b111#3 => true
  let result :=
    if lsb inst.cond 0 = 1#1 ∧ inst.cond ≠ 0b1111#4
    then !result
    else result
  result

def exec_cond_branch_imm (inst : Cond_branch_imm_cls) (s : ArmState)
  : ArmState :=
  let orig_pc := read_pc s
  let next_pc := Cond_branch_imm_inst.branch_taken_pc inst orig_pc
  let s :=
    if Cond_branch_imm_inst.condition_holds inst s
    then write_pc next_pc s
    else write_pc (orig_pc + 4#64) s
  s
-- end upstream
-- upstream Arm/Insts/BR/Uncond_branch_imm.lean 19 35
def Uncond_branch_imm_inst.branch_taken_pc (inst : Uncond_branch_imm_cls) (pc : BitVec 64) : BitVec 64 :=
  let offset := signExtend 64 (inst.imm26 ++ 0b00#2)
  pc + offset

def exec_uncond_branch_imm (inst : Uncond_branch_imm_cls) (s : ArmState) : ArmState :=
    let orig_pc := read_pc s
    let next_pc := Uncond_branch_imm_inst.branch_taken_pc inst orig_pc
    let s := if inst.op = 0#1 then
               s
             else
               write_gpr 64 30#5 (orig_pc + 4#64) s
    let s := write_pc next_pc s
    s
-- end upstream
-- upstream Arm/Insts/BR/Uncond_branch_reg.lean 21 30
def exec_uncond_branch_reg (inst : Uncond_branch_reg_cls) (s : ArmState) : ArmState :=
    if not (inst.opc = 0b0010#4 ∧ inst.op2 = 0b11111#5 ∧
            inst.op3 = 0b000000#6 ∧ inst.op4 = 0b00000#5) then
       write_err (StateError.Unimplemented s!"Unsupported {inst} encountered!") s
    else
      let target := read_gpr 64 inst.Rn s
      let s := write_pc target s
      s
-- end upstream
-- upstream Arm/Insts/BR/Hints.lean 19 23
def exec_hints (inst : Hints_cls) (s : ArmState) : ArmState :=
  if inst.CRm = 0b0000#4 ∧ inst.op2 = 0b000#3 then
    write_pc ((read_pc s) + 4#64) s
  else
    write_err (StateError.Unimplemented s!"Unsupported {inst} encountered!") s
-- end upstream
structure PC_rel_addressing_cls where
  op : BitVec 1
  immlo : BitVec 2
  immhi : BitVec 19
  Rd : R
structure Move_wide_imm_cls where
  sf : BitVec 1
  opc : BitVec 2
  hw : BitVec 2
  imm16 : BitVec 16
  Rd : R
  deriving Repr
structure Add_sub_imm_cls where
  sf : BitVec 1
  op : BitVec 1
  S : BitVec 1
  sh : BitVec 1
  imm12 : BitVec 12
  Rn : R
  Rd : R
-- upstream Arm/Insts/DPI/PC_rel_addressing.lean 18 31
def exec_pc_rel_addressing (inst : PC_rel_addressing_cls) (s : ArmState) : ArmState :=
  let orig_pc := read_pc s
  let imm := if inst.op = 0#1 then
                signExtend 64 (inst.immhi ++ inst.immlo)
             else
                signExtend 64 (inst.immhi ++ inst.immlo ++ (BitVec.zero 12))
  let result := if inst.op = 0#1 then
                   orig_pc + imm
                else
                   (BitVec.partInstall 0 12 0#12 orig_pc) + imm
  let s := write_gpr_zr 64 inst.Rd result s
  let s := write_pc (orig_pc + 4#64) s
  s
-- end upstream
instance : ToString Move_wide_imm_cls := ⟨reprStr⟩
-- upstream Arm/Insts/DPI/Move_wide_imm.lean 17 33
def exec_move_wide_imm (inst : Move_wide_imm_cls) (s : ArmState) : ArmState :=
  if inst.opc = 0b01#2 then
    write_err (StateError.Illegal s!"Illegal {inst} encountered!") s
  else if inst.sf = 0#1 ∧ getLsbD inst.hw 1 then
    write_err (StateError.Illegal s!"Illegal {inst} encountered!") s
  else
    let datasize := 32 <<< inst.sf.toNat
    let pos := (inst.hw ++ 0b0000#4).toNat
    let result := if inst.opc = 0b11#2
                  then read_gpr_zr datasize inst.Rd s
                  else BitVec.zero datasize
    let result := partInstall pos 16 inst.imm16 result
    let result := if inst.opc = 0b00#2 then ~~~result else result
    let s := write_gpr_zr datasize inst.Rd result s
    let s := write_pc ((read_pc s) + 4#64) s
    s
-- end upstream
abbrev PState := BitVec 4
def make_pstate (n z c v : BitVec 1) : PState := n ++ z ++ c ++ v
def write_pstate (p : PState) (s : State) := {s with nzcv := p.zeroExtend 64 <<< 28}
-- upstream Arm/Insts/Common.lean 50 62
def AddWithCarry (x : BitVec n) (y : BitVec n) (carry_in : BitVec 1) :
  (BitVec n × PState) :=
  let carry_in_ext := zeroExtend (n + 1) carry_in
  let unsigned_sum :=
    (zeroExtend (n + 1) x) + (zeroExtend (n + 1) y) + carry_in_ext
  let signed_sum :=
    (signExtend (n + 1) x) + (signExtend (n + 1) y) + carry_in_ext
  let result := zeroExtend n unsigned_sum
  let N := lsb result (n - 1)
  let Z := if result = (BitVec.zero n) then 1#1 else 0#1
  let C := if zeroExtend (n + 1) result = unsigned_sum then 0#1 else 1#1
  let V := if signExtend (n + 1) result = signed_sum then 0#1 else 1#1
  (result, (make_pstate N Z C V))
-- end upstream
-- upstream Arm/Insts/DPI/Add_sub_imm.lean 17 45
def exec_add_sub_imm (inst : Add_sub_imm_cls) (s : ArmState) : ArmState :=
    let sub_op        := inst.op = 1#1
    let setflags      := inst.S = 1#1
    let datasize      := if inst.sf = 1#1 then 64 else 32
    let imm           := 0#52 ++ inst.imm12
    let imm           := if inst.sh = 0#1 then
                          imm
                        else
                          imm <<< 12
    let operand1      := read_gpr datasize inst.Rn s
    let carryInAndOperand2
                      := if sub_op then
                          (1#1, ~~~imm)
                        else
                          (0#1, imm)
    let carry := carryInAndOperand2.fst
    let operand2 := carryInAndOperand2.snd
    let operand2         := BitVec.zeroExtend datasize operand2
    let (result, pstate) := AddWithCarry operand1 operand2 carry
    let s'            := write_pc ((read_pc s) + 4#64) s
    let s'            := if setflags then write_pstate pstate s' else s'
    let s'            := if inst.Rd = 31#5 ∧ ¬ setflags
                         then write_gpr datasize inst.Rd result s'
                         else write_gpr_zr datasize inst.Rd result s'
    s'
-- end upstream
abbrev CheckSPAlignment (s : State) := s.sp &&& 15 = 0
def write_sfp (n : Nat) (r : R) (v : BitVec n) (s : State) := putQ s r.toNat (v.setWidth 128)
def ldst_read (vec : Bool) (n : Nat) (r : R) (s : State) :=
  if vec then (s.q (Fin.ofNat 32 r.toNat)).setWidth n else read_gpr_zr n r s
def ldst_write (vec : Bool) (n : Nat) (r : R) (v : BitVec n) (s : State) :=
  if vec then write_sfp n r v s else write_gpr_zr n r v s
def read_mem_bytes (n : Nat) (p : Addr) (s : State) := read s.mem p n
def write_mem_bytes (n : Nat) (p : Addr) (v : BitVec (n*8)) (s : State) :=
  {s with mem := write s.mem p n v}
-- upstream Arm/Insts/LDST/Reg_imm.lean 32 60
def reg_imm_operation (inst_str : String) (op : BitVec 1)
  (wback : Bool) (postindex : Bool) (SIMD? : Bool)
  (datasize : Nat) (regsize : Option Nat) (Rn : BitVec 5)
  (Rt : BitVec 5) (offset : BitVec 64) (s : ArmState)
  (H : 8 ∣ datasize) : ArmState :=
  let address := read_gpr 64 Rn s
  if Rn = 31#5 ∧ ¬(CheckSPAlignment s) then
      write_err (StateError.Fault s!"[Inst: {inst_str}] SP {address} is not aligned!") s
  else
    let address := if postindex then address else address + offset
    have h : datasize / 8 * 8 = datasize := by
      exact Nat.div_mul_cancel H
    let s :=
      match op with
      | 0#1 =>
        let data := ldst_read SIMD? datasize Rt s
        write_mem_bytes (datasize / 8) address (BitVec.cast h.symm data) s
      | _ =>
        let data := read_mem_bytes (datasize / 8) address s
        if SIMD? then write_sfp datasize Rt (BitVec.cast h data) s
        else write_gpr_zr regsize.get! Rt (zeroExtend regsize.get! data) s
    if wback then
      let address := if postindex then address + offset else address
      write_gpr 64 Rn address s
    else
      s
-- end upstream
-- upstream Arm/Insts/LDST/Reg_pair.lean 17 26
structure Reg_pair_cls where
  opc       : BitVec 2
  SIMD?     : Bool
  L?        : Bool
  wback     : Bool
  postindex : Bool
  imm7      : BitVec 7
  Rt2       : BitVec 5
  Rn        : BitVec 5
  Rt        : BitVec 5
-- end upstream
-- upstream Arm/Insts/LDST/Reg_pair.lean 41 80
def reg_pair_operation (inst : Reg_pair_cls) (inst_str : String) (signed : Bool)
  (datasize : Nat) (offset : BitVec 64) (s : ArmState)
  (H1 : 8 ∣ datasize): ArmState :=
  let address := read_gpr 64 inst.Rn s
  if inst.Rn = 31#5 ∧ ¬(CheckSPAlignment s) then
    write_err (StateError.Fault s!"[Inst: {inst_str}] SP {address} is not aligned!") s
  else
    let address := if inst.postindex then address else address + offset
    let s :=
      match inst.L? with
      | false =>
        have h1 : datasize / 8 * 8 = datasize := by
          exact Nat.div_mul_cancel H1
        have h2 : datasize + datasize = 2 * datasize := by
          simp +arith
        have h3 : datasize + datasize = 2 * (datasize / 8) * 8 := by
          rw [Nat.mul_assoc, h1, h2]
        let data1 := ldst_read inst.SIMD? datasize inst.Rt s
        let data2 := ldst_read inst.SIMD? datasize inst.Rt2 s
        let full_data := data2 ++ data1
        write_mem_bytes (2 * (datasize / 8)) address (BitVec.cast h3 full_data) s
      | _ =>
        let full_data := read_mem_bytes (2 * (datasize / 8)) address s
        let data1 := extractLsb' 0 datasize full_data
        let data2 := extractLsb' datasize datasize full_data
        if not inst.SIMD? ∧ signed then
          let s := write_gpr_zr 64 inst.Rt (signExtend 64 data1) s
          write_gpr_zr 64 inst.Rt2 (signExtend 64 data2) s
        else
          let s:= ldst_write inst.SIMD? datasize inst.Rt data1 s
          ldst_write inst.SIMD? datasize inst.Rt2 data2 s
    if inst.wback then
      let address := if inst.postindex then address + offset else address
      write_gpr 64 inst.Rn address s
    else
      s
-- end upstream
inductive LogicalShiftedRegType where
  | AND | BIC | ORR | ORN | EOR | EON | ANDS | BICS
def zero_flag_spec (x : BitVec n) : BitVec 1 := if x = 0 then 1 else 0
structure Logical_shifted_reg_cls where
  sf : BitVec 1
  opc : BitVec 2
  shift : BitVec 2
  N : BitVec 1
  Rm : R
  imm6 : BitVec 6
  Rn : R
  Rd : R
  deriving Repr
instance : ToString Logical_shifted_reg_cls := ⟨reprStr⟩
def decode_shift (a : BitVec 2) := a
def shift_reg (v : BitVec n) (k : BitVec 2) (d : BitVec 6) : BitVec n :=
  match k with
  | 0 => v <<< d.toNat
  | 1 => v >>> d.toNat
  | 2 => v.sshiftRight d.toNat
  | _ => v.rotateRight d.toNat
-- upstream Arm/Insts/DPR/Logical_shifted_reg.lean 17 70
def decode_op (opc : BitVec 2) (N : BitVec 1) : LogicalShiftedRegType :=
  match opc, N with
  | 0b00, 0b0 => LogicalShiftedRegType.AND
  | 0b00, 0b1 => LogicalShiftedRegType.BIC
  | 0b01, 0b0 => LogicalShiftedRegType.ORR
  | 0b01, 0b1 => LogicalShiftedRegType.ORN
  | 0b10, 0b0 => LogicalShiftedRegType.EOR
  | 0b10, 0b1 => LogicalShiftedRegType.EON
  | 0b11, 0b0 => LogicalShiftedRegType.ANDS
  | 0b11, 0b1 => LogicalShiftedRegType.BICS

def logical_shifted_reg_update_pstate (bv : BitVec n) : PState :=
  let N : BitVec 1 := BitVec.lsb bv (n-1)
  let Z := zero_flag_spec bv
  let C := 0#1
  let V := 0#1
  (make_pstate N Z C V)

def exec_logical_shifted_reg_op (op : LogicalShiftedRegType) (opd1 : BitVec n) (opd2 : BitVec n)
  : (BitVec n × Option PState) :=
  match op with
  | LogicalShiftedRegType.AND => (opd1 &&& opd2, none)
  | LogicalShiftedRegType.BIC => (opd1 &&& ~~~opd2, none)
  | LogicalShiftedRegType.ORR => (opd1 ||| opd2, none)
  | LogicalShiftedRegType.ORN => (opd1 ||| ~~~opd2, none)
  | LogicalShiftedRegType.EOR => (opd1 ^^^ opd2, none)
  | LogicalShiftedRegType.EON => (opd1 ^^^ ~~~opd2, none)
  | LogicalShiftedRegType.ANDS =>
    let result := opd1 &&& opd2
    (result, some (logical_shifted_reg_update_pstate result))
  | LogicalShiftedRegType.BICS =>
    let result := opd1 &&& ~~~opd2
    (result, some (logical_shifted_reg_update_pstate result))

def exec_logical_shifted_reg (inst : Logical_shifted_reg_cls) (s : ArmState) : ArmState :=
  if inst.sf = 0#1 ∧ inst.imm6 &&& 32 ≠ 0 then
    write_err (StateError.Illegal s!"Illegal {inst} encountered!") s
  else
    let datasize := 32 <<< inst.sf.toNat
    let operand1 := read_gpr_zr datasize inst.Rn s
    let operand2_unshifted := read_gpr_zr datasize inst.Rm s
    let shift_type := decode_shift inst.shift
    let operand2 := shift_reg operand2_unshifted shift_type inst.imm6
    let op := decode_op inst.opc inst.N
    let (result, maybe_pstate) := exec_logical_shifted_reg_op op operand1 operand2
    let s'            := write_pc ((read_pc s) + 4#64) s
    let s'            := match maybe_pstate with
                         | none => s'
                         | some pstate => write_pstate pstate s'
    let s'            := write_gpr_zr datasize inst.Rd result s'
    s'
-- end upstream
end PublicArm
