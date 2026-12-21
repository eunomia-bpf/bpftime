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

-- Each edge advances one whole instruction in both slices. The endpoint
-- must equal the old address exactly, even after a short-branch expansion.
inductive Remapped (src : Slice U8) (b : x86.Block) (pc dst old new : U64) :
    Usize → Usize → Prop where
  | stop {x y} :
      core.num.U64.wrapping_add pc (UScalar.cast .U64 x) = ok old →
      core.num.U64.wrapping_add dst (UScalar.cast .U64 y) = ok new →
      Remapped src b pc dst old new x y
  | advance {x y x' y' a z left right current} :
      core.num.U64.wrapping_add pc (UScalar.cast .U64 x) = ok current → current < old →
      core.slice.Slice.get
        (core.ops.range.RangeFromUsize.Insts.CoreSliceIndexSliceIndexSliceSlice U8)
        src { start := x } = ok (.Some left) →
      core.slice.Slice.get
        (core.ops.range.RangeUsize.Insts.CoreSliceIndexSliceIndexSliceSlice U8)
        b.bytes.to_slice { start := y, «end» := b.len } = ok (.Some right) →
      x86.decode left = ok (.Ok a) → x86.decode right = ok (.Ok z) →
      x'.val = x.val + a.len.val → y'.val = y.val + z.len.val →
      Remapped src b pc dst old new x' y' → Remapped src b pc dst old new x y

theorem remap_boundaries (src : Slice U8) (b : x86.Block) (pc dst old new : U64)
    (rip : Bool) (x y : Usize)
    (h : validator.remap_loop src b pc dst old rip x y = ok (.Ok new)) :
    rip = false ∧ Remapped src b pc dst old new x y := by
  unfold validator.remap_loop at h
  unfold loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  simp only [validator.remap_loop.body,lift,bind_ok,core.array.Array.as_slice,
    rust_primitives.slice.array_as_slice] at hs
  obtain ⟨current,hcur,hs⟩ := unbind hs
  split at hs
  case isFalse =>
    rw [hcur,bind_ok] at hs
    split at hs
    · simp at hs; subst step; simp at h
    rename_i eq
    have same : current = old := UScalar.eq_of_val_eq (by simpa using eq)
    cases rip
    case true => simp at hs; subst step; simp at h
    simp only [Bool.false_eq_true,ite_false] at hs
    obtain ⟨v,hv,hs⟩ := unbind hs
    simp at hs
    subst step
    simp at h
    subst v
    exact ⟨rfl,.stop (same ▸ hcur) hv⟩
  rename_i lt
  obtain ⟨left,hleft,hs⟩ := unbind hs
  cases left <;> simp [core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  · subst step; simp at h
  obtain ⟨instleft,hinstleft,hs⟩ := unbind hs
  cases instleft <;> simp [
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨x',hx,hs⟩ := unbind hs
  have eqx := value Usize.add_spec hx
  obtain ⟨right,hright,hs⟩ := unbind hs
  cases right <;> simp [
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  · subst step; simp at h
  obtain ⟨instright,hinstright,hs⟩ := unbind hs
  cases instright <;> simp [
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨y',hy,hs⟩ := unbind hs
  have eqy := value Usize.add_spec hy
  simp at hs
  subst step
  have size := decode_length _ _ hinstleft
  obtain ⟨no,tail⟩ := remap_boundaries src b pc dst old new rip x' y' h
  exact ⟨no,.advance hcur lt hleft hright hinstleft hinstright eqx eqy tail⟩
termination_by Usize.max - x.val
decreasing_by scalar_tac

theorem remap_checked (src : Slice U8) (b : x86.Block) (pc dst old new : U64)
    (rip : Bool) (h : validator.remap src b pc dst old rip = ok (.Ok new)) :
    rip = false ∧ Remapped src b pc dst old new 0#usize 0#usize :=
  remap_boundaries _ _ _ _ _ _ _ _ _ h
