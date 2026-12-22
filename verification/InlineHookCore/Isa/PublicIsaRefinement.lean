import InlineHookCore.Isa.PublicRules
namespace PublicIsa
open Isa
namespace Intel
open X86_64 PublicX86

-- XCHG EAX,ECX is outside the common instruction subset.
theorem exchange_excluded (b : Bytes) (head : b 0 = 0x91) :
    decode b = (0,.invalid) := by
  simp [decode,head]

-- The instruction length and operands are supplied by the local decoder.
-- Public targets must pass the upstream 48-bit canonicality check.
def Agrees (op : Op) (inst : Instr) (s : Cpu) (next : Addr) :=
  execute s op next = eval s next inst

theorem step_agrees (s : Cpu) (b : Bytes) (n : Nat) (op : Op) (inst : Instr)
    (ready : s.halted = false ∧ s.fault = false) (decoded : decode b = (n,op))
    (sem : Agrees op inst s (s.rip + BitVec.ofNat 64 n)) :
    step s b = eval s (s.rip + BitVec.ofNat 64 n) inst := by
  rw [step,decoded,ready.1,ready.2]
  exact sem

theorem scalar (s : Cpu) (p v : Addr) (r t : Reg) (dst : Option Operand) :
    Agrees .nop (.nop dst) s p ∧
    Agrees (.mov r t) (.mov .q (.reg r) (.reg t)) s p ∧
    Agrees (.imm r v) (.mov .q (.reg r) (.imm v)) s p ∧
    Agrees (.push r) (.push .q (.reg r)) s p ∧
    Agrees (.pop r) (.pop .q (.reg r)) s p := by
  exact ⟨rfl,rfl,rfl,rfl,rfl⟩

theorem rip (s : Cpu) (p d : Addr) (r : Reg) :
    Agrees (.rip 0x8b r d true) (.mov .q (.reg r) (.mem ⟨d,none⟩)) s p ∧
    Agrees (.rip 0x89 r d true) (.mov .q (.mem ⟨d,none⟩) (.reg r)) s p ∧
    Agrees (.rip 0x8d r d true) (.lea .q r ⟨d,none⟩) s p := by
  have mask (x : Addr) : x &&& ~~~(0 : Addr) = x := BitVec.and_allOnes
  refine ⟨rfl,?_,?_⟩ <;> unfold Agrees <;> simp only [execute,ite_true,mask] <;> rfl

theorem transfer (s : Cpu) (p d : Addr) (valid : canonical (p+d)) :
    Agrees (.jump true false d) (.call (.rel d)) s p ∧
    Agrees (.jump false false d) (.jmp (.rel d)) s p := by
  simp only [Agrees,eval,Cpu.setRipChecked,valid,ite_true]
  exact ⟨rfl,rfl⟩

theorem indirect (s : Cpu) (p : Addr) (r : Reg) (valid : canonical (s.gpr r)) :
    Agrees (.indirectReg true r) (.call (.indirect (.reg r))) s p ∧
    Agrees (.indirectReg false r) (.jmp (.indirect (.reg r))) s p := by
  simp only [Agrees,eval,Cpu.readOperand,Cpu.setRipChecked,valid,ite_true]
  exact ⟨rfl,rfl⟩

theorem ret (s : Cpu) (p : Addr) (valid : canonical (read s.mem (s.gpr 4) 8)) :
    Agrees (.ret 0) .ret s p := by
  simp only [Agrees,eval,Cpu.readMem,Cpu.regs,Reg.rsp,valid,ite_true,execute,show s.gpr 4 + 8 + 0 = s.gpr 4 + 8 by simp]
  rfl

theorem codes (s : Cpu) (c : Cc) : condition s.rflags c.ctorIdx = c.eval s.flags := by
  cases c <;> simp [condition,Cc.ctorIdx,Cc.eval,Cpu.flags] <;>
    cases s.rflags[7] <;> cases s.rflags[11] <;> cases s.rflags[6] <;> cases s.rflags[0] <;> rfl

theorem jcc (s : Cpu) (p d : Addr) (c : Cc) (valid : canonical (p+d)) :
    Agrees (.jcc c.ctorIdx d) (.jcc c d) s p := by
  simp only [Agrees,execute,eval,codes,Cpu.setRipChecked,valid,ite_true]
  rfl
private theorem carry (a b : Addr) :
    decide ((a+b) < a) = decide (2^64 ≤ a.toNat+b.toNat) := by
  have ha := a.isLt
  have hb := b.isLt
  simp only [BitVec.lt_def,BitVec.toNat_add]
  by_cases h : a.toNat + b.toNat < 2^64
  · rw [Nat.mod_eq_of_lt h,decide_eq_false (by omega),decide_eq_false (by omega)]
  · rw [Nat.mod_eq_sub_mod (by omega),Nat.mod_eq_of_lt (by omega)]
    rw [decide_eq_true (by omega),decide_eq_true (by omega)]

private theorem parity (v : Addr) :
    (List.range 8).foldl (fun p i => p != v.getLsbD i) true = Value.parity8 v := by
  simp [List.range_succ,Value.parity8]

theorem arithmetic (s : Cpu) (p imm : Addr) (r : Reg) (sub : Bool) :
    Agrees (.arith sub r imm) (.bin (if sub then .sub else .add) .q (.reg r) (.imm imm)) s p := by
  have sign (a b : Bool) : ((a != b) == false) = (a == b) := by cases a <;> cases b <;> rfl
  cases sub <;>
    simp only [Agrees,execute,eval,Cpu.readOperand,Cpu.setFlags,wellFormed2,
      Flags.add,Flags.sub,Flags.addCF,Flags.addOF,Flags.subCF,Flags.subOF,Flags.auxCarry,
      Flags.addResult,Flags.subResult,Flags.fromResult,Value.msb,Value.uval,Value.isZero,
      Value.trunc,Size.bits,X86_64.flags,ite_true,Bool.false_eq_true,ite_false,
      Bool.not_true,Bool.not_false,Bool.true_and,parity,carry,sign,show 64 - 1 = (63 : Nat) by rfl] <;> rfl

theorem ripTransfer (s : Cpu) (p d : Addr) (valid : canonical (read s.mem (p+d) 8)) :
    Agrees (.jump true true d) (.call (.indirect (.mem ⟨d,none⟩))) s p ∧
    Agrees (.jump false true d) (.jmp (.indirect (.mem ⟨d,none⟩))) s p := by
  simp only [Agrees,eval,Cpu.readOperand,Cpu.readMem,Ea.offset,Cpu.setRipChecked,valid,ite_true]
  exact ⟨rfl,rfl⟩

theorem stack_sub_step (s : Cpu) (b : Bytes) (ready : s.halted = false ∧ s.fault = false)
    (a : b 0 = 0x48) (c : b 1 = 0x83) (d : b 2 = 0xec) :
    step s b = eval s (s.rip+4) (.bin .sub .q (.reg 4) (.imm ((b 3).signExtend 64))) :=
  step_agrees _ _ _ _ _ ready (stack_sub_decode b a c d)
    (arithmetic s (s.rip+4) _ 4 true)

theorem indirect_step (s : Cpu) (b : Bytes) (ready : s.halted = false ∧ s.fault = false)
    (a : b 0 = 0xff) (c : b 1 = 0xd0) (valid : canonical (s.gpr 0)) :
    step s b = eval s (s.rip+2) (.call (.indirect (.reg 0))) := by
  have decoded : decode b = (2,.indirectReg true 0) := by simp [decode,a,c] <;> rfl
  exact step_agrees _ _ _ _ _ ready decoded (indirect s (s.rip+2) 0 valid).1


-- Translation either constructs a public instruction with its proof or fails.
-- The caller supplies neither the local decode nor a semantic equivalence.
def translate (s : Cpu) (p : Addr) (n : Nat) :
    (op : Op) → Option {i : Instr // Agrees op i s p}
  | .nop => if n == 4 then some ⟨.endbr64,rfl⟩ else some ⟨.nop none,rfl⟩
  | .push r => some ⟨.push .q (.reg r),rfl⟩
  | .pop r => some ⟨.pop .q (.reg r),rfl⟩
  | .mov r t => some ⟨.mov .q (.reg r) (.reg t),rfl⟩
  | .imm r v => some ⟨.mov .q (.reg r) (.imm v),rfl⟩
  | .adjust d => some ⟨.lea .q 4 ⟨d,some 4⟩,rfl⟩
  | .arith sub r v => some ⟨_,arithmetic s p v r sub⟩
  | .rip 0x8b r d true => some ⟨_,(rip s p d r).1⟩
  | .rip 0x89 r d true => some ⟨_,(rip s p d r).2.1⟩
  | .rip 0x8d r d true => some ⟨_,(rip s p d r).2.2⟩
  | .jump true false d => if h : canonical (p+d) then some ⟨_,(transfer s p d h).1⟩ else none
  | .jump false false d => if h : canonical (p+d) then some ⟨_,(transfer s p d h).2⟩ else none
  | .jump true true d =>
    if h : canonical (read s.mem (p+d) 8) then some ⟨_,(ripTransfer s p d h).1⟩ else none
  | .jump false true d =>
    if h : canonical (read s.mem (p+d) 8) then some ⟨_,(ripTransfer s p d h).2⟩ else none
  | .indirectReg true r => if h : canonical (s.gpr r) then some ⟨_,(indirect s p r h).1⟩ else none
  | .indirectReg false r => if h : canonical (s.gpr r) then some ⟨_,(indirect s p r h).2⟩ else none
  | .ret 0 => if h : canonical (read s.mem (s.gpr 4) 8) then some ⟨_,ret s p h⟩ else none
  | .jcc k d =>
    let codes : List Cc := [.o,.no,.b,.ae,.e,.ne,.be,.a,.s,.ns,.p,.np,.l,.ge,.le,.g]
    let c := codes[k]?.getD .o
    if eq : k = c.ctorIdx then
      if h : canonical (p+d) then some ⟨.jcc c d,by rw [eq]; exact jcc s p d c h⟩ else none
    else none
  | _ => none

private def applyRule (s : Cpu) (n : Nat) (op : Op) : Option Cpu :=
  let p := s.rip + BitVec.ofNat 64 n
  if s.halted || s.fault || n == 0 then none
  else (translate s p n op).map fun i => eval s p i.val

def publicStep (s : Cpu) (b : Bytes) : Option Cpu :=
  let (n,op) := decode b
  applyRule s n op

theorem public_step (s t : Cpu) (b : Bytes) (ok : publicStep s b = some t) :
    0 < (decode b).1 ∧ step s b = t := by
  unfold publicStep at ok
  cases dec : decode b with
  | mk n op =>
    rw [dec] at ok
    change applyRule s n op = some t at ok
    unfold applyRule at ok
    split at ok
    · contradiction
    rename_i h
    simp at h
    cases ht : translate s (s.rip + BitVec.ofNat 64 n) n op with
    | none => simp [ht] at ok
    | some i =>
      simp [ht] at ok
      subst t
      exact ⟨Nat.pos_of_ne_zero h.2,step_agrees _ _ _ _ _ h.1 dec i.property⟩

def run (s : Cpu) : Nat → Option Cpu
  | 0 => some s
  | n+1 => (publicStep s fun i => s.mem (s.rip + BitVec.ofNat 64 i)).bind fun t => run t n

theorem stream (n : Nat) (s t : Cpu) (ok : run s n = some t) : steps s n = t := by
  induction n generalizing s with
  | zero => exact Option.some.inj ok
  | succ n ih =>
    obtain ⟨u,one,more⟩ := Option.bind_eq_some_iff.mp ok
    rw [steps,(public_step _ _ _ one).2]
    exact ih u more

-- Entry addresses are the ends of the five (fast path, three) instructions.
def entry (s : Cpu) (site : Addr) (fast : Bool) : Cpu :=
  let p := s.rip
  let t := eval s (p+4) .endbr64
  let u := if fast then t else
    eval (eval t (p+12) (.lea .q 4 ⟨-128,some 4⟩)) (p+14) (.push .q (.reg 11))
  let v := eval u (p + (if fast then 14 else 24)) (.mov .q (.reg 11) (.imm site))
  eval v (p + (if fast then 20 else 30)) (.jmp (.indirect (.mem ⟨0,none⟩)))

end Intel

namespace Arm
open PublicArm AArch64 BitVec

theorem step_agrees (s : State) (w : Word) (op : Op) (t : State)
    (ready : s.fault = false) (decoded : decode w = op)
    (sem : execute s op (target w s.pc) (s.pc+4) = t) : step s w = t := by
  rw [step,ready,decoded]
  exact sem

theorem nop (s : State) (d : Addr) :
    execute s .hint d (s.pc+4) = exec_hints ⟨0,0⟩ s := rfl

theorem ret (s : State) (r : R) (d p : Addr) (ordinary : r ≠ 31#5) :
    execute s (.indirect r.toNat) d p = exec_uncond_branch_reg ⟨2,31,0,r,0⟩ s := by
  simp [exec_uncond_branch_reg,read_gpr,ordinary,read_gpr_zr,execute,write_pc]

private theorem scaled (i : BitVec n) (k : Nat) (hn : 0 < n) :
    i.signExtend 64 <<< k = signExtend 64 (i ++ BitVec.zero k) := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  simp only [BitVec.getLsbD_shiftLeft,BitVec.getLsbD_signExtend,BitVec.getLsbD_append,
    BitVec.msb_eq_getLsbD_last]
  by_cases small : j < k
  · simp [small, show j < n+k by omega]
  · have step : n+k-1-k = n-1 := by omega
    by_cases lo : j < n+k
    · simp [small,lo,hj,show j-k < 64 by omega,show j-k < n by omega]
    · simp [small,lo,hj,show j-k < 64 by omega,show ¬ j-k < n by omega,show ¬n+k-1 < k by omega,step]

theorem branch (s : State) (i : BitVec 26) (link : Bool) :
    execute s (.branch link) (s.pc + (i.signExtend 64 <<< 2)) (s.pc+4) =
    exec_uncond_branch_imm ⟨ofBool link,i⟩ s := by
  have off : i.signExtend 64 <<< 2 = signExtend 64 (i ++ 0#2) := scaled i 2 (by decide)
  rw [off]
  cases link <;> rfl

theorem address (s : State) (r : R) (hi : BitVec 19) (lo : BitVec 2) (page : Bool) :
    let v := (hi ++ lo).signExtend 64
    let d := if page then (s.pc &&& ~~~(4095 : Addr)) + (v <<< 12) else s.pc + v
    execute s (.address r.toNat) d (s.pc+4) = exec_pc_rel_addressing ⟨ofBool page,lo,hi,r⟩ s := by
  have off : (hi ++ lo).signExtend 64 <<< 12 =
      signExtend 64 (hi ++ lo ++ BitVec.zero 12) := scaled (hi ++ lo) 12 (by decide)
  have mask : s.pc &&& ~~~(4095 : Addr) = partInstall 0 12 0#12 s.pc := by
    simp [partInstall]
    <;> rfl
  cases page
  · rfl
  · dsimp only
    rw [mask,off]
    rfl

theorem moveWide (s : State) (r : R) (hw : BitVec 2) (v : BitVec 16) (keep : Bool) (d : Addr) :
    execute s (.moveWide keep r.toNat hw v) d (s.pc+4) =
    exec_move_wide_imm ⟨1,if keep then 3 else 2,hw,v,r⟩ s := by
  cases keep <;> rfl

theorem stack (s : State) (i : BitVec 12) (sub : Bool) (d : Addr) :
    let v := i.zeroExtend 64
    execute s (.adjust (if sub then -v else v)) d (s.pc+4) =
    exec_add_sub_imm ⟨1,ofBool sub,0,0,i,31,31⟩ s := by
  have add : s.sp + i.zeroExtend 64 = (AddWithCarry s.sp (0#52 ++ i) 0).1 := by
    simp [AddWithCarry,BitVec.setWidth_add,BitVec.setWidth_eq]
    apply BitVec.eq_of_toNat_eq
    simp; omega
  have minus : s.sp + -i.zeroExtend 64 = (AddWithCarry s.sp (~~~(0#52 ++ i)) 1).1 := by
    simp [AddWithCarry,BitVec.setWidth_add,BitVec.setWidth_eq,BitVec.add_assoc,BitVec.neg_eq_not_add]
    apply BitVec.eq_of_toNat_eq
    simp; omega
  cases sub
  · simp only [execute,Bool.false_eq_true,ite_false,add]
    rfl
  · simp only [execute,ite_true,minus]
    rfl

theorem single (s : State) (r : R) (d off : Addr) (load : Bool)
    (aligned : CheckSPAlignment s) :
    execute s (.single load true r.toNat off) d (s.pc+4) =
    write_pc (s.pc+4) (reg_imm_operation "" (ofBool load) false false false 64
      (some 64) 31 r off s (by decide)) := by
  rw [reg_imm_operation, ite_eq_right (fun h => h.2 aligned)]
  cases load <;> rfl

set_option maxHeartbeats 1800000 in
theorem condition_eq (s : State) (i : BitVec 19) (c : BitVec 4) :
    AArch64.cond s.nzcv c.toNat = Cond_branch_imm_inst.condition_holds ⟨i,0,c⟩ s := by
  have bit (n : Nat) : lsb s.nzcv n = BitVec.ofBool (s.nzcv.getLsbD n) := by
    apply BitVec.eq_of_getLsbD_eq
    intro j hj
    have : j = 0 := by omega
    subst j
    simp [lsb]
  have cases16 : ∀ c : BitVec 4, c = 0#4 ∨ c = 1#4 ∨ c = 2#4 ∨ c = 3#4 ∨ c = 4#4 ∨ c = 5#4 ∨ c = 6#4 ∨ c = 7#4 ∨ c = 8#4 ∨ c = 9#4 ∨ c = 10#4 ∨ c = 11#4 ∨ c = 12#4 ∨ c = 13#4 ∨ c = 14#4 ∨ c = 15#4 := by decide
  rcases cases16 c with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    simp only [AArch64.cond,Cond_branch_imm_inst.condition_holds,read_flag,bit]
    simp [lsb]
    all_goals cases h0 : s.nzcv[28] <;> cases h1 : s.nzcv[29] <;> cases h2 : s.nzcv[30] <;> cases h3 : s.nzcv[31] <;> rfl

theorem bcond (s : State) (i : BitVec 19) (c : BitVec 4) :
    execute s (.cc c.toNat) (s.pc + (i.signExtend 64 <<< 2)) (s.pc+4) =
      exec_cond_branch_imm ⟨i,0,c⟩ s := by
  have off : i.signExtend 64 <<< 2 = signExtend 64 (i ++ 0#2) := scaled i 2 (by decide)
  simp only [execute,condition_eq s i c,off]
  rfl

private theorem read_pair (m : Memory) (p : Addr) :
    read m p 16 = read m (p+8) 8 ++ read m p 8 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [BitVec.getLsbD_append,read_lane _ _ _ _ hi]
  split
  · rw [read_lane _ _ _ _ (by omega)]
  · rw [read_lane _ _ _ _ (by omega),BitVec.add_assoc]
    have atByte : (8 : Addr) + BitVec.ofNat 64 ((i-8*8)/8) = BitVec.ofNat 64 (i/8) := by
      change BitVec.ofNat 64 8 + _ = _
      rw [← BitVec.ofNat_add,show 8 + (i-8*8)/8 = i/8 by omega]
    rw [atByte,show (i-8*8)%8 = i%8 by omega]

private theorem write_pair (m : Memory) (p a b : Addr) :
    write m p 16 (b ++ a) = write (write m p 8 a) (p+8) 8 b := by
  funext x
  have e : x - (p+8) = (x-p) - 8 := (BitVec.sub_sub _ _ _).symm
  have z : (x-(p+8)).toNat = ((2^64 - 8) + (x-p).toNat) % 2^64 := by
    rw [e,BitVec.toNat_sub]
    <;> rfl
  have bound := (x-p).isLt
  simp only [write]
  split
  · rename_i small
    split
    · rename_i upper
      rw [BitVec.extractLsb'_append_eq_of_le (by omega)]
      congr 1
      omega
    · rw [BitVec.extractLsb'_append_eq_of_add_le (by omega)]
      exact (ite_eq_left (by omega)).symm
  · rw [ite_eq_right (by omega),ite_eq_right (by omega)]

theorem pair (s : State) (r t : R) (d off : Addr) (load : Bool)
    (aligned : CheckSPAlignment s) :
    let pair : Reg_pair_cls := ⟨2,false,load,false,false,0,t,31,r⟩
    execute s (.pair load false r.toNat t.toNat off) d (s.pc+4) =
    write_pc (s.pc+4) (reg_pair_operation pair "" false 64 off s (by decide)) := by
  dsimp only
  rw [reg_pair_operation,ite_eq_right (fun h => h.2 aligned)]
  cases load
  · change _ = {s with pc := s.pc+4, mem := write s.mem (s.sp+off) 16 (reg s t.toNat ++ reg s r.toNat)}
    rw [write_pair]
    rfl
  · let v := read s.mem (s.sp+off) 16
    change _ = {put (put s r.toNat (v.extractLsb' 0 64)) t.toNat (v.extractLsb' 64 64)
      with pc := s.pc+4}
    unfold v
    rw [read_pair]
    have parts (a b : Addr) :
        (b ++ a).extractLsb' 0 64 = a ∧ (b ++ a).extractLsb' 64 64 = b := ⟨BitVec.extractLsb'_append_eq_right,BitVec.extractLsb'_append_eq_left⟩
    rw [(parts _ _).1,(parts _ _).2]
    rfl

theorem mov (s : State) (r t : R) (d : Addr) :
    execute s (.mov r.toNat t.toNat) d (s.pc+4) =
      exec_logical_shifted_reg ⟨1,1,0,0,t,0,31,r⟩ s := by
  change _ = {put s r.toNat ((0 : Addr) ||| (reg s t.toNat <<< (0 : Nat))) with pc := s.pc+4}
  simp
  rfl

theorem branch_step (s : State) (w : Word) (ready : s.fault = false)
    (code : w &&& 0x7c000000 == 0x14000000) :
    step s w = exec_uncond_branch_imm ⟨ofBool (w.getLsbD 31),w.extractLsb' 0 26⟩ s := by
  have other : (w &&& 0x1f000000 == 0x10000000) = false := by
    have h := congrArg (fun v : Word => v &&& 0x1c000000) (beq_iff_eq.mp code)
    simp only [BitVec.and_assoc] at h
    apply Bool.eq_false_iff.mpr
    intro bad
    have q := congrArg (fun v : Word => v &&& 0x1c000000) (beq_iff_eq.mp bad)
    simp only [BitVec.and_assoc] at q
    have abs : (0x14000000 : Word) = 0x10000000 := h.symm.trans q
    exact (by decide : (0x14000000 : Word) ≠ 0x10000000) abs
  rw [step,ite_eq_right (by simp [ready])]
  simp only [decode,code,ite_true,target,other,Bool.false_eq_true,ite_false]
  exact branch s _ _

-- The public revision implements only RET. BR has a different branch type.
theorem upstream_br_unimplemented (s : State) (r : R) :
    (exec_uncond_branch_reg ⟨0,31,0,r,0⟩ s).fault = true := rfl

-- Arm ARM BR Xn, projected to PC, GPRs, flags and flat memory.
-- BranchTo(X[n], BranchType_INDIR) does not write a link register.
def branchIndirect (s : State) (r : R) : State :=
  write_pc (read_gpr_zr 64 r s) s

theorem br_agrees (s : State) (r : R) (ready : s.fault = false) :
    step s (0xd61f0000 ||| (r.zeroExtend 32 <<< 5)) = branchIndirect s r := by
  have dec : ∀ n : R, decode (0xd61f0000 ||| (n.zeroExtend 32 <<< 5)) =
      .indirect n.toNat := by decide +kernel
  rw [step, ite_eq_right (by simp [ready]), dec]
  simp [execute, branchIndirect, write_pc, read_gpr_zr]

-- Read each field from the word. An unsupported form has no public execution.
private def check (s : State) (w : Word) (ready : s.fault = false)
    (op : Op) (dest : Addr) {t : State}
    (proof : execute s op dest (s.pc+4) = t) : Option {u : State // step s w = u} :=
  if h : decode w = op ∧ target w s.pc = dest then
    some ⟨t,step_agrees s w op t ready h.1 (h.2.symm ▸ proof)⟩
  else none

def publicStep (s : State) (w : Word) : Option {t : State // step s w = t} :=
  if ready : s.fault = false then
    let r := w.extractLsb' 0 5
    let rn := w.extractLsb' 5 5
    let hi := w.extractLsb' 5 19
    let lo := w.extractLsb' 29 2
    let p := target w s.pc
    let load := w.getLsbD 22
    let imm := w.extractLsb' 10 12
    let sub := w.getLsbD 30
    if b : w &&& 0x7c000000 == 0x14000000 then
      some ⟨_,branch_step s w ready b⟩
    else if br : w = 0xd61f0000 ||| (rn.zeroExtend 32 <<< 5) then
      some ⟨branchIndirect s rn, by exact (congrArg (step s) br).trans (br_agrees s rn ready)⟩
    else if w &&& 0xfffffc1f == 0xd65f0000 then
      if h : rn ≠ 31 then check s w ready _ _ (ret s rn p (s.pc+4) h) else none
    else if w == 0xd503201f then check s w ready _ _ (nop s p)
    else if w &&& 0xff000010 == 0x54000000 then
      check s w ready _ _ (bcond s hi (w.extractLsb' 0 4))
    else if w &&& 0x1f000000 == 0x10000000 then
      check s w ready _ _ (address s r hi lo (w.getLsbD 31))
    else if w &&& 0xdf800000 == 0xd2800000 then
      check s w ready _ _ (moveWide s r (w.extractLsb' 21 2) (w.extractLsb' 5 16) (w.getLsbD 29) p)
    else if w &&& 0xffe0ffe0 == 0xaa0003e0 then
      check s w ready _ _ (mov s r (w.extractLsb' 16 5) p)
    else if w &&& 0xbfc003ff == 0x910003ff then
      check s w ready _ _ (stack s imm sub p)
    else if h : CheckSPAlignment s then
      if w &&& 0xff8003e0 == 0xf90003e0 then
        check s w ready _ _ (single s r p (imm.zeroExtend 64 <<< 3) load h)
      else if w &&& 0xff8003e0 == 0xa90003e0 && (!load || r != w.extractLsb' 10 5) then
        check s w ready _ _ (pair s r (w.extractLsb' 10 5) p
          ((w.extractLsb' 15 7).signExtend 64 <<< 3) load h)
      else none
    else none
  else none

def run (s : State) : Nat → Option State
  | 0 => some s
  | n+1 => (publicStep s (read s.mem s.pc 4)).bind fun t => run t.val n

theorem stream (n : Nat) (s t : State) (ok : run s n = some t) : steps s n = t := by
  induction n generalizing s with
  | zero => exact Option.some.inj ok
  | succ n ih =>
    obtain ⟨u,_,more⟩ := Option.bind_eq_some_iff.mp ok
    rw [steps,u.property]
    exact ih u.val more

end Arm
end PublicIsa
