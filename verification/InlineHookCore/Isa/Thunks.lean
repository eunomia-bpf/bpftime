import InlineHookCore.Verification.Planning
import InlineHookCore.Isa.X86Dispatcher
import InlineHookCore.Isa.AArch64Dispatcher

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 3000000
set_option maxRecDepth 4096

theorem built_validated (machine : U16) (pc site dispatcher target : U64)
    (bytes : Array U8 80#usize)
    (h : thunk.build machine pc site dispatcher target = ok (.Ok bytes)) :
    ∃ s, core.array.Array.as_slice bytes = ok s ∧
      thunk.validate machine pc site dispatcher target s = ok (.Ok ()) := by
  unfold thunk.build at h
  obtain ⟨_,_,h⟩ := unbind h
  split at h
  · obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨r,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    subst bytes
    exact ⟨x,hx,hr⟩
  · obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨r,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨r,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    subst bytes
    exact ⟨x,hx,hr⟩
  · simp at h

def bytesAt {n : Usize} (a : Array U8 n) (off i : Nat) : Isa.Byte :=
  (a.val[off+i]?.getD 0#u8).bv

theorem intel_head :
    X86_64.decode (bytesAt thunk.X86 0) = (4,.nop) ∧
    X86_64.decode (bytesAt thunk.X86 4) = (8,.adjust (-128)) ∧
    X86_64.decode (bytesAt thunk.X86 12) = (2,.push 11) := by decide +kernel

def wordsAt {n : Usize} (a : Array U8 n) (off : Nat) : AArch64.Word :=
  let b := bytesAt a off
  b 3 ++ b 2 ++ b 1 ++ b 0

theorem arm_head :
    ((List.range 6).map fun i => AArch64.decode (wordsAt thunk.ARM (4*i))) =
      [.hint,.adjust (-32),.pair false false 16 17 0,.single false true 30 16,
       .literal false 1 16,.literal false 1 17] := by decide +kernel

theorem arm_transfer : AArch64.decode (wordsAt thunk.ARM 24) = .indirect 17 := by decide +kernel

theorem arm_tail :
    ((List.range 3).map fun i => AArch64.decode (wordsAt thunk.TAIL (4*i))) =
      [.hint,.pair true false 16 17 0,.adjust 32] := by decide +kernel

-- The instruction stream is separate from the stack. The two LDRs see
-- memory after saving the scratch registers and LR.
set_option maxHeartbeats 700000
set_option maxRecDepth 1200
def armEntry (s : AArch64.State) :=
  (List.range 7).foldl (fun t i => AArch64.step t (wordsAt thunk.ARM (4*i))) s

theorem arm_entry_execution (s : AArch64.State) (h : s.fault = false) :
    let t := armEntry s
    t.sp = s.sp - 32 ∧ t.x 16 = Isa.read t.mem (s.pc+32) 8 ∧
    t.x 17 = Isa.read t.mem (s.pc+40) 8 ∧ t.pc = t.x 17 := by
  have ds := arm_head
  simp only [show List.range 6 = [0,1,2,3,4,5] from by decide,List.map_cons,
    List.map_nil,List.cons.injEq] at ds
  obtain ⟨d0,d1,d2,d3,d4,d5,_⟩ := ds
  have d6 : AArch64.decode (wordsAt thunk.ARM (4*6)) = .indirect 17 := arm_transfer
  have t4 (p : Isa.Addr) : AArch64.target (wordsAt thunk.ARM (4*4)) p = p + 16 := by
    rw [show wordsAt thunk.ARM (4*4) = 0x58000090 from by decide +kernel]
    rfl
  have t5 (p : Isa.Addr) : AArch64.target (wordsAt thunk.ARM (4*5)) p = p + 20 := by
    rw [show wordsAt thunk.ARM (4*5) = 0x580000b1 from by decide +kernel]
    rfl
  simp only [armEntry,show List.range 7 = [0,1,2,3,4,5,6] from by decide,
    List.foldl_cons,List.foldl_nil,AArch64.step,h,ite_false,Bool.false_eq_true,
    d0,d1,d2,d3,d4,d5,d6,t4,t5,AArch64.execute,AArch64.put,AArch64.reg,
    BitVec.add_assoc,BitVec.sub_eq_add_neg]
  exact ⟨trivial,rfl,rfl,rfl⟩

def intelEntry (s : X86_64.State) :=
  [0,4,12].foldl (fun t off => X86_64.step t (bytesAt thunk.X86 off)) s

theorem intel_entry_execution (s : X86_64.State) (f : s.fault = false) (h : s.halted = false) :
    let t := intelEntry s
    t.gpr 4 = s.gpr 4 - 136 ∧ Isa.read t.mem (t.gpr 4) 8 = s.gpr 11 ∧
    t.rflags = s.rflags := by
  obtain ⟨a,b,c⟩ := intel_head
  simp only [intelEntry,List.foldl_cons,List.foldl_nil,X86_64.step,f,h,Bool.or_self,
    Bool.false_eq_true,ite_false,a,b,c,X86_64.execute,X86_64.push,X86_64.put]
  refine ⟨?_,Isa.roundtrip _ _ _,trivial⟩
  change s.gpr 4 + (-128) - 8 = s.gpr 4 - 136
  rw [BitVec.sub_eq_add_neg,BitVec.add_assoc, BitVec.sub_eq_add_neg]
  rfl
