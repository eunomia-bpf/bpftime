import InlineHookCore.Isa.PublicRules
namespace PublicIsa
open Isa
namespace Intel
open X86_64 PublicX86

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

theorem scalar (s : Cpu) (p v : Addr) (r t : Reg) (len : Nat) :
    Agrees .nop (.nop len) s p ∧
    Agrees (.mov r t) (.mov .q (.reg r) (.reg t)) s p ∧
    Agrees (.imm r v) (.mov .q (.reg r) (.imm v)) s p ∧
    Agrees (.push r) (.push .q (.reg r)) s p ∧
    Agrees (.pop r) (.pop .q (.reg r)) s p := by
  exact ⟨rfl,rfl,rfl,rfl,rfl⟩

theorem rip (s : Cpu) (p d : Addr) (r : Reg) :
    Agrees (.rip 0x8b r d true) (.mov .q (.reg r) (.mem ⟨d⟩)) s p ∧
    Agrees (.rip 0x89 r d true) (.mov .q (.mem ⟨d⟩) (.reg r)) s p ∧
    Agrees (.rip 0x8d r d true) (.lea .q r ⟨d⟩) s p := by
  have mask (x : Addr) : x &&& ~~~(0 : Addr) = x := by bv_decide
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
  simp only [Agrees,eval,Cpu.readMem,Cpu.regs,Reg.rsp,valid,ite_true,execute,show s.gpr 4 + 8 + 0 = s.gpr 4 + 8 by bv_decide]
  rfl

theorem codes (s : Cpu) (c : Cc) : condition s.rflags c.ctorIdx = c.eval s.flags := by
  cases c <;> simp [condition,Cc.ctorIdx,Cc.eval,Cpu.flags] <;> bv_decide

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
    Agrees (.jump true true d) (.call (.indirect (.mem ⟨d⟩))) s p ∧
    Agrees (.jump false true d) (.jmp (.indirect (.mem ⟨d⟩))) s p := by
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
    execute s (.indirect r.toNat) d p = exec_uncond_branch_reg ⟨2,31,0,0,r⟩ s := by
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
    execute s (.address r.toNat) d (s.pc+4) = exec_pc_rel_addressing ⟨ofBool page,hi,lo,r⟩ s := by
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
    AArch64.cond s.nzcv c.toNat = Cond_branch_imm_inst.condition_holds ⟨i,c⟩ s := by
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
      exec_cond_branch_imm ⟨i,c⟩ s := by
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
      exec_logical_shifted_reg ⟨1,0,31,t,r,0,1,0⟩ s := by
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

theorem br_gap (s : State) (r : R) :
    (exec_uncond_branch_reg ⟨0,31,0,0,r⟩ s).fault = true := rfl
end Arm
end PublicIsa
