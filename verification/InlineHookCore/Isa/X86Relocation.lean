import InlineHookCore.Isa.Thunks

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 1800000

theorem emitted_block (src : Slice U8) (pc dst : U64) (n k : Usize)
    (plan : Slice x86.Step) (before result : x86.Block)
    (h : x86.relocate_loop src pc dst n before plan k = ok (.Ok result)) :
    ∃ b i, x86.emit src pc dst b plan i = ok (.Ok (),result) := by
  unfold x86.relocate_loop at h
  unfold loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  unfold x86.relocate_loop.body at hs
  obtain ⟨o,_,hs⟩ := unbind hs
  cases o <;> simp [core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  · subst step; simp at h
  obtain ⟨⟨r,b⟩,hr,hs⟩ := unbind hs
  cases r with
  | Err =>
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at hs
    subst step
    simp at h
  | Ok u =>
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at hs
    obtain ⟨j,hj,hs⟩ := unbind hs
    have := value Usize.add_spec hj
    split at hs <;> simp at hs <;> subst step
    · simp at h
      subst b
      exact ⟨before,_,hr⟩
    · exact emitted_block src pc dst n j plan b result h
termination_by Usize.max - k.val
decreasing_by scalar_tac

theorem relocation_output (src : Slice U8) (pc dst : U64) (n : Usize) (out : x86.Block)
    (nz : n ≠ 0#usize) (h : x86.relocate src pc dst n = ok (.Ok out)) :
    ∃ b plan i, x86.emit src pc dst b plan i = ok (.Ok (),out) := by
  unfold x86.relocate at h
  rw [ite_eq_right nz] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨⟨r,plan⟩,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok data =>
    obtain ⟨n,pos,outlen⟩ := data
    simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
    obtain ⟨_,_,h⟩ := unbind h
    split at h
    · simp at h
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨o,_,h⟩ := unbind h
    cases o <;> simp [core.option.Option.ok_or,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨b,i,he⟩ := emitted_block _ _ _ _ _ _ _ _ h
    exact ⟨b,_,i,he⟩

theorem displacement_width (src : Slice U8) (pc t : U64) (i : x86.Instruction)
    (h : x86.target src pc i = ok (.Ok t)) : i.width.val = 1 ∨ i.width.val = 4 := by
  unfold x86.target at h
  iterate 2
    obtain ⟨o,_,h⟩ := unbind h
    cases o <;> simp [core.option.Option.ok_or,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  split at h <;> simp_all

theorem hotpatch_step (s : X86_64.State) (ready : !s.halted && !s.fault) :
    X86_64.step s (fun i => if i = 0 then 0xeb else 0xf9) =
      {s with rip := s.rip - 5} := by
  rw [X86_64.short_jump s _ ready (by decide +kernel)]
  exact congrArg (fun p => {s with rip := p}) (Relocation.hotpatch s.rip).2

-- Control transfers use the next address of each instruction, including
-- expansions of short jumps. The stack carries that address on CALL.
open Isa X86_64

theorem jump_destination (s : State) (src dst d e : Addr) (indirect : Bool)
    (eq : src + d = dst + e) :
    execute s (.jump false indirect d) src = execute s (.jump false indirect e) dst := by
  simp [execute,eq]

theorem call_relocation (s : State) (src dst d e : Addr) (indirect : Bool)
    (eq : src + d = dst + e) :
    let before := execute s (.jump true indirect d) src
    let after := execute s (.jump true indirect e) dst
    after.rip = before.rip ∧ after.gpr = before.gpr ∧
    Isa.read before.mem (before.gpr 4) 8 = src ∧ Isa.read after.mem (after.gpr 4) 8 = dst ∧
    after.mem = Isa.write s.mem (s.gpr 4 - 8) 8 dst := by
  simp only [execute,ite_true,push,put,BEq.rfl,Isa.roundtrip,eq,and_self]

theorem internal_jump (s : State) (fromNext toNext oldTarget newTarget : Addr) (c : Nat) :
    let src := execute s (.jcc c (oldTarget-fromNext)) fromNext
    let dst := execute s (.jcc c (newTarget-toNext)) toNext
    dst = {src with rip := if condition s.rflags c then newTarget else toNext} := by
  simp only [execute]
  split <;> simp

theorem continuation (s : State) (endPC resume : Addr) :
    execute s (.jump false false (resume-endPC)) endPC = {s with rip := resume} := by
  simp [execute]
