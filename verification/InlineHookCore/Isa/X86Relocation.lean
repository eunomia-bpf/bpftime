import InlineHookCore.Isa.Thunks

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 1800000

-- ModRM.reg is 010 or 011, independent of the addressing mode and operand.
theorem reject_indirect_call (b : Slice U8) (p next os imm : Usize) (addr32 : Bool)
    (i : x86.Instruction) (m : U8)
    (read : x86.byte b p = ok (.Ok m, next)) (call : m &&& 48#u8 = 16#u8) :
    x86.addressing b p (0#u8, 255#u8) (os, addr32) i imm = ok (.Err .Unsupported, next) := by
  simp [x86.addressing, read, call, lift,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
  change UScalar.shiftRight_IScalar m (3#i32) >>= _ = _
  simp [UScalar.shiftRight_IScalar, UScalar.shiftRight, IScalar.toNat]

section
set_option maxHeartbeats 8000000
set_option maxRecDepth 8192

private theorem increment (p q : Usize) (succ : p.val + 1 = q.val) : (p + 1#usize) = ok q := by
  change UScalar.add _ _ = _
  simp [UScalar.add,UScalar.tryMk,UScalar.tryMkOpt,RustM.ofOption,succ,
    show q.val < 2^System.Platform.numBits by scalar_tac]
  exact UScalar.eq_of_val_eq (by simp)

private theorem readByte (xs : Slice U8) (p q : Usize) (x : U8)
    (fits : p.val < 15) (succ : p.val + 1 = q.val)
    (atPos : xs.val[p.val]? = some x) :
    x86.byte xs p = ok (.Ok x,q) := by
  have bound := List.getElem?_eq_some_iff.mp atPos
  have get : xs[p]? = some x := atPos
  have add := increment p q succ
  simp [x86.byte, fits, bound.choose, core.slice.Slice.get,core.Usize.Insts.CoreSliceIndexSliceIndexSliceT.get,
    rust_primitives.slice.slice_length,rust_primitives.slice.slice_index, Slice.index_usize, get, add,
    core.option.Option.ok_or,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]

-- Any suffix is allowed, including 90 and 0F 1F /0.
theorem reject_lock (s : Slice U8) (first : s.val[0]? = some 240#u8) :
    x86.decode s = ok (.Err .Unsupported) := by
  have b := readByte s 0#usize 1#usize 240#u8 (by simp) (by simp) (by simpa)
  have px : x86.prefixes s 0#usize = ok (.Err .Unsupported,1#usize) := by
    unfold x86.prefixes x86.prefixes_loop loop
    simp [x86.prefixes_loop.body,b,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
    split <;> first | contradiction | simp
  simp [x86.decode,px,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,core.convert.From.Blanket.from]

theorem reject_ff_call (s : Slice U8) (m : U8) (first : s.val[0]? = some 255#u8) (second : s.val[1]? = some m)
    (call : m &&& 48#u8 = 16#u8) : x86.decode s = ok (.Err .Unsupported) := by
  have b := readByte s 0#usize 1#usize 255#u8 (by simp) (by simp) (by simpa)
  have c := readByte s 1#usize 2#usize m (by simp) (by simp) (by simpa)
  have px : x86.prefixes s 0#usize = ok (.Ok (255#u8,false,false,false),1#usize) := by
    unfold x86.prefixes x86.prefixes_loop loop
    simp [x86.prefixes_loop.body,b,lift,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
    split <;> first | contradiction | simp
  have ops : x86.operands 255#u8 0#u8 4#usize false false false false =
      ok (.Ok (⟨0#usize,0#usize,0#usize,.None,false⟩,true,0#usize)) := by
    delta x86.operands
    simp
    repeat' first | contradiction | split | simp [x86.plain]
  simp [x86.decode,px,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
  split <;> try contradiction
  simp [ops,reject_indirect_call _ _ _ _ _ _ _ _ c call,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,core.convert.From.Blanket.from]

theorem reject_exchange (s : Slice U8) (first : s.val[0]? = some 145#u8) :
    x86.decode s = ok (.Err .Unsupported) := by
  have b := readByte s 0#usize 1#usize 145#u8 (by simp) (by simp) (by simpa)
  have px : x86.prefixes s 0#usize = ok (.Ok (145#u8,false,false,false),1#usize) := by
    unfold x86.prefixes x86.prefixes_loop loop
    simp [x86.prefixes_loop.body,b,lift,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
    split <;> first | contradiction | simp
  have ops : x86.operands 145#u8 0#u8 4#usize false false false false =
      ok (.Err .Unsupported) := by
    delta x86.operands
    simp
    repeat' first | contradiction | split | simp [x86.plain]
  simp [x86.decode,px,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
  split <;> try contradiction
  simp [ops,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from]

def nopInst : x86.Instruction := ⟨1#usize,0#usize,0#usize,.None,false⟩
theorem decode_nop (s : Slice U8) (first : s.val[0]? = some 144#u8) :
    x86.decode s = ok (.Ok nopInst) := by
  have b := readByte s 0#usize 1#usize 144#u8 (by simp) (by simp) (by simpa)
  have px : x86.prefixes s 0#usize = ok (.Ok (144#u8,false,false,false),1#usize) := by
    unfold x86.prefixes x86.prefixes_loop loop
    simp [x86.prefixes_loop.body,b,lift,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
    split <;> first | contradiction | simp
  have ops : x86.operands 144#u8 0#u8 4#usize false false false false =
      ok (.Ok (⟨0#usize,0#usize,0#usize,.None,false⟩,false,0#usize)) := by
    delta x86.operands
    simp
    repeat' first | contradiction | split | simp [x86.plain]
  simp [x86.decode,px,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
  split <;> try contradiction
  simp [ops,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.slice.Slice.len,rust_primitives.slice.slice_length,x86.finish]

  have add : (1#usize + 0#usize) = ok 1#usize := by
    change UScalar.add _ _ = _
    simp [UScalar.add,UScalar.tryMk,UScalar.tryMkOpt,RustM.ofOption, show 1 < 2^System.Platform.numBits by scalar_tac]
  obtain ⟨h,_⟩ := List.getElem?_eq_some_iff.mp first
  simp [nopInst,add,show ¬s.val.length < 1 by omega]

private theorem input_suffix (s : Slice U8) (p : Usize) (bound : p.val ≤ s.val.length) :
    ∃ t, core.slice.Slice.get (core.ops.range.RangeFromUsize.Insts.CoreSliceIndexSliceIndexSliceSlice U8)
        s { start := p } = ok (.Some t) ∧ t.val = s.val.drop p.val := by
  simp [core.slice.Slice.get,core.ops.range.RangeFromUsize.Insts.CoreSliceIndexSliceIndexSliceSlice.get,
    rust_primitives.slice.slice_length, bound,rust_primitives.slice.slice_slice,Slice.subslice,List.slice]

private theorem nop_next (s : Slice U8) (p q : Usize) (plan : Array x86.Step 32#usize)
    (small : p.val < 3) (succ : p.val + 1 = q.val)
    (head : s.val[p.val]? = some 144#u8) :
    ∃ plan', x86.layout_loop s 5#usize plan p p p = x86.layout_loop s 5#usize plan' q q q := by
  obtain ⟨lt,_⟩ := List.getElem?_eq_some_iff.mp head
  obtain ⟨t,get,drop⟩ := input_suffix s p (by omega)
  have dec := decode_nop t (by simp [drop,head])
  have add := increment p q succ
  refine ⟨plan.set p (p,p),?_⟩
  unfold x86.layout_loop
  rw [loop]
  simp [x86.layout_loop.body,show p ≠ 32#usize by scalar_tac,get,core.option.Option.ok_or,dec,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    x86.expanded,nopInst,add,Array.index_mut_usize,Array.index_usize,Array.getElem?_Usize_eq,
    List.getElem?_eq_getElem (show p.val < plan.val.length by scalar_tac),show ¬q.val ≥ 5 by omega]

-- The first three NOPs consume exactly three bytes. Layout must visit CALL.
theorem reject_call_window (pc dst : U64) (s : Slice U8)
    (win : s.val.take 5 = [144#u8,144#u8,144#u8,255#u8,208#u8]) :
    ∀ result, x86.relocate s pc dst 5#usize ≠ ok (.Ok result) := by
  have w : s.val = [144#u8,144#u8,144#u8,255#u8,208#u8] ++ s.val.drop 5 := by
    rw [← win, List.take_append_drop]
  have fail (plan : Array x86.Step 32#usize) :
      ∃ result, x86.layout s 5#usize plan = ok (.Err .Unsupported,result) := by
    obtain ⟨a,ha⟩ := nop_next s 0#usize 1#usize plan (by simp) (by simp) (by rw [w]; simp)
    obtain ⟨b,hb⟩ := nop_next s 1#usize 2#usize a (by simp) (by simp) (by rw [w]; simp)
    obtain ⟨c,hc⟩ := nop_next s 2#usize 3#usize b (by simp) (by simp) (by rw [w]; simp)
    unfold x86.layout
    rw [ha,hb,hc]
    obtain ⟨t,get,drop⟩ := input_suffix s 3#usize (by rw [w]; simp)
    rw [w] at drop
    have reject := reject_ff_call t 208#u8 (by simp [drop]) (by simp [drop]) (by decide +kernel)
    refine ⟨c,?_⟩
    unfold x86.layout_loop loop
    simp [x86.layout_loop.body,get,core.option.Option.ok_or,reject,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,core.convert.From.Blanket.from]
  intro result okResult
  obtain ⟨plan,plan',n,pos,out,good,_⟩ := relocation_capacity s pc dst 5#usize result (by simp) okResult
  obtain ⟨_,bad⟩ := fail plan
  rw [bad] at good
  simp at good

theorem reject_duplicate_operand_size (s : Slice U8)
    (first : s.val[0]? = some 102#u8) (second : s.val[1]? = some 102#u8) :
    x86.decode s = ok (.Err .Unsupported) := by
  have b := readByte s 0#usize 1#usize 102#u8 (by simp) (by simp) (by simpa)
  have c := readByte s 1#usize 2#usize 102#u8 (by simp) (by simp) (by simpa)
  have one : x86.prefixes_loop.body s 0#usize 0#u8 = ok (.cont (1#usize,4#u8)) := by
    simp [x86.prefixes_loop.body,b,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
    split <;> first | contradiction | simp [lift]
  have two : x86.prefixes_loop.body s 1#usize 4#u8 = ok (.done (.Err .Unsupported,2#usize)) := by
    simp [x86.prefixes_loop.body,c,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch]
    split <;> first | contradiction | simp [lift]
  have px : x86.prefixes s 0#usize = ok (.Err .Unsupported,2#usize) := by
    unfold x86.prefixes x86.prefixes_loop loop
    simp only [one,bind_ok]
    rw [loop]
    simp only [two,bind_ok]
  simp [x86.decode,px,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,core.convert.From.Blanket.from]

-- A rejected first instruction cannot be hidden by a longer requested window.
theorem reject_first (pc dst : U64) (s : Slice U8) (n : Usize) (nonzero : n ≠ 0#usize)
    (bad : x86.decode s = ok (.Err .Unsupported)) (out : x86.Block) :
    x86.relocate s pc dst n ≠ ok (.Ok out) := by
  intro good
  obtain ⟨plan,result,count,pos,len,layout,_⟩ := relocation_capacity _ _ _ _ _ nonzero good
  obtain ⟨t,get,drop⟩ := input_suffix s 0#usize (by simp)
  have same : t = s := by
    apply Slice.ext
    simpa using drop
  subst t
  unfold x86.layout x86.layout_loop loop at layout
  simp [x86.layout_loop.body,get,core.option.Option.ok_or,bad,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at layout

end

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

set_option maxHeartbeats 4000000
open core.Slice.Insts.CoreCmpPartialEqSlice in
theorem slice_compare (n : Usize) (s a : Slice U8)
    (i : Usize) (v : Bool)
    (h : eq_loop core.U8.Insts.CoreCmpPartialEqU8 ⟨i,n⟩ s a v = ok true) :
    v = true ∧ ∀ j : Nat, i.val ≤ j → j < n.val → s.val[j]? = a.val[j]? := by
  unfold eq_loop loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  unfold eq_loop.body at hs
  obtain ⟨⟨o,r⟩,hr,hs⟩ := unbind hs
  simp [core.ops.range.Range.Insts.CoreIterTraitsIteratorIterator.next,core.IteratorRange.next,
    core.Usize.Insts.CoreCmpPartialOrdUsize,
    core.Usize.Insts.CoreIterRangeStep.forward_checked,
    core.mkUPartialOrd,core.Usize.Insts.CoreCloneClone.clone,core.convert.TryFromUTInfallible.Blanket.try_from,core.convert.From.Blanket.from,core.num.Usize.checked_add,core.num.Usize.overflowing_add,rust_primitives.arithmetic.overflowing_add_usize] at hr
  by_cases il : i.val < n.val
  · rw [Nat.compare_eq_lt.mpr il] at hr
    have ha := UScalar.overflowing_add_eq i 1#usize
    generalize UScalar.overflowing_add i 1#usize = pair at ha hr
    obtain ⟨next,flag⟩ := pair
    dsimp only at ha
    split at ha <;> rw [ha.2] at hr <;> simp at hr
    obtain ⟨rfl,rfl⟩ := hr
    have hn : next.val = i.val + 1 := ha.1
    cases v
    · simp at hs
      subst step
      have := (slice_compare n s a next false h).1
      contradiction
    simp [core.U8.Insts.CoreCmpPartialEqU8,
      Slice.index_usize] at hs
    split at hs <;> simp at hs
    split at hs <;> simp at hs
    split at hs <;> simp at hs <;> subst step
    · refine ⟨rfl,fun j lo hi => ?_⟩
      by_cases e : i.val = j
      · subst j
        grind
      · exact (slice_compare n s a next true h).2 j (by omega) hi
    · have := (slice_compare n s a next false h).1
      contradiction
  · cases hc : compare i.val n.val <;> simp [hc] at hr
    · exact False.elim (il (Nat.compare_eq_lt.mp hc))
    all_goals
      obtain ⟨rfl,rfl⟩ := hr
      simp at hs
      subst step
      simp at h
      exact ⟨h,fun _ _ _ => by omega⟩
termination_by n.val - i.val
decreasing_by all_goals omega

theorem certified_stream (src : Slice U8) (pc dst : U64) (b : x86.Block)
    (h : validator.x86 src pc dst b = ok (.Ok ())) :
    validator.stream src pc dst b = ok (.Ok ()) ∧
    ∃ expected, x86.relocate src pc dst b.consumed = ok (.Ok expected) ∧
      expected.len = b.len ∧ expected.consumed = b.consumed ∧
      ∀ j : Nat, j < b.len.val → expected.bytes.val[j]? = b.bytes.val[j]? := by
  simp only [validator.x86,core.slice.Slice.len,rust_primitives.slice.slice_length,
    core.array.Array.as_slice,rust_primitives.slice.array_as_slice,lift,bind_ok] at h
  iterate 4
    split at h
    · simp at h
  iterate 2
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨_,_,h⟩ := unbind h
    split at h
    · simp at h
  obtain ⟨r,he,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i e
  iterate 2
    split at h
    case isFalse => simp at h
  rename_i len consumed
  obtain ⟨r,ha,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i a
  obtain ⟨r,hb,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  rename_i z
  obtain ⟨different,hd,h⟩ := unbind h
  cases different
  case true => simp at h
  refine ⟨h,e,he,UScalar.eq_of_val_eq (by simpa using len),
    UScalar.eq_of_val_eq (by simpa using consumed),?_⟩
  simp [core.Shared1A.Insts.CoreCmpPartialEqShared0B.ne,
    core.Slice.Insts.CoreCmpPartialEqSlice.ne,
    core.Slice.Insts.CoreCmpPartialEqSlice.eq,core.slice.Slice.len,rust_primitives.slice.slice_length] at hd
  have hw := window_contents _ _ _ _ ha
  have hz := window_contents _ _ _ _ hb
  have la : a.val.length = b.len.val := hw.2.1
  have lz : z.val.length = b.len.val := hz.2.1
  simp [la,lz] at hd
  obtain ⟨x,hx,hd⟩ := unbind hd
  cases x <;> simp at hd
  intro j hj
  have eq := (slice_compare _ _ _ _ _ hx).2 j (Nat.zero_le _) (by simpa [la] using hj)
  rw [hw.2.2,hz.2.2,List.getElem?_take_of_lt hj,List.getElem?_take_of_lt hj] at eq
  simpa using eq

theorem corruption_rejected (src : Slice U8) (pc dst : U64) (b expected : x86.Block)
    (built : x86.relocate src pc dst b.consumed = ok (.Ok expected))
    (bad : expected.len ≠ b.len ∨ expected.consumed ≠ b.consumed ∨
      ∃ i : Nat, i < b.len.val ∧ expected.bytes.val[i]? ≠ b.bytes.val[i]?) :
    validator.x86 src pc dst b ≠ ok (.Ok ()) := by
  intro accepted
  obtain ⟨_,e,h,hl,hc,bytes⟩ := certified_stream _ _ _ _ accepted
  rw [built] at h
  simp at h
  subst e
  rcases bad with l|c|⟨i,hi,diff⟩
  · exact l hl
  · exact c hc
  · exact diff (bytes i hi)

-- Fetch at any instruction boundary in the emitted block. Bytes beyond
-- its logical length belong to the enclosing page (including the tail).
def BlockLoaded (mem : Memory) (dst : Addr) (b : x86.Block) :=
  ∀ i : Nat, i < b.len.val → mem (dst + BitVec.ofNat 64 i) = (b.bytes.val[i]?.getD 0#u8).bv

def outputBytes (s : State) (b : x86.Block) (k : Nat) : Bytes :=
  fun i => if k+i < b.len.val then (b.bytes.val[k+i]?.getD 0#u8).bv
    else fetch s.mem s.rip i

theorem loaded_output (s : State) (dst : Addr) (b : x86.Block) (k : Nat)
    (base : s.rip = dst + BitVec.ofNat 64 k) (load : BlockLoaded s.mem dst b) :
    fetch s.mem s.rip = outputBytes s b k := by
  funext i
  unfold outputBytes
  split
  · unfold fetch
    rw [base,BitVec.add_assoc,← BitVec.ofNat_add,load _ ‹_›]
  · rfl

-- The installed copy is supplied to the validator. The decoder in the
-- conclusion sees bytes from the canonical emission, even for a short
-- branch whose encoding grew and moved all later instruction boundaries.
theorem validated_execution (src : Slice U8) (pc dst : U64) (b expected : x86.Block)
    (s : State) (k : Nat)
    (built : x86.relocate src pc dst b.consumed = ok (.Ok expected))
    (accepted : validator.x86 src pc dst b = ok (.Ok ()))
    (base : s.rip = dst.bv + BitVec.ofNat 64 k) (load : BlockLoaded s.mem dst.bv b)
    (ready : s.fault = false) (live : s.halted = false) :
    let ins := decode (outputBytes s expected k)
    steps s 1 = execute s ins.2 (s.rip + BitVec.ofNat 64 ins.1) := by
  obtain ⟨_,e,h,len,_,bytes⟩ := certified_stream _ _ _ _ accepted
  rw [built] at h
  simp at h
  subst e
  have loaded : BlockLoaded s.mem dst.bv expected := by
    intro i hi
    rw [len] at hi
    rw [load _ hi,bytes i hi]
  change step s (fetch s.mem s.rip) = _
  rw [loaded_output _ _ _ _ base loaded]
  unfold step
  simp only [ready,live,Bool.or_self,Bool.false_eq_true,ite_false]

-- Compare with the original transfer at its own next PC. For internal
-- branches the two destinations can differ by the relocation map.
theorem emitted_control (src : Slice U8) (pc dst : U64) (b e : x86.Block)
    (s : State) (k n : Nat) (op : Op)
    (built : x86.relocate src pc dst b.consumed = ok (.Ok e))
    (accepted : validator.x86 src pc dst b = ok (.Ok ()))
    (base : s.rip = dst.bv + BitVec.ofNat 64 k) (load : BlockLoaded s.mem dst.bv b)
    (ready : s.fault = false) (live : s.halted = false)
    (inst : decode (outputBytes s e k) = (n,op)) :
    let next := s.rip + BitVec.ofNat 64 n
    let out := steps s 1
    match op with
    | .jump true false d =>
      out.rip = next+d ∧ out.gpr 4 = s.gpr 4 - 8 ∧ read out.mem (out.gpr 4) 8 = next
    | .jump false false d => out = {s with rip := next+d}
    | .jcc c d => out = {s with rip := if condition s.rflags c then next+d else next}
    | .rip opcode r d wide =>
      ∀ oldNext oldDisp, oldNext + oldDisp = next + d →
        out = {execute s (.rip opcode r oldDisp wide) oldNext with rip := next}
    | .nop => out = {s with rip := next}
    | _ => out = execute s op next := by
  have eq := validated_execution _ _ _ _ _ _ _ built accepted base load ready live
  rw [inst] at eq
  dsimp only at eq ⊢
  rw [eq]
  cases op <;> try rfl
  case jump call indirect d =>
    cases call <;> cases indirect <;> try rfl
    exact ⟨rfl,call_link _ _ _ _⟩
  case jcc => simp only [execute]; split <;> rfl
  case rip => exact fun _ _ h => rip_equivalence _ _ _ _ _ _ _ _ h

theorem installed_hotpatch (s : State) (ready : !s.halted && !s.fault)
    (op : s.mem s.rip = 0xeb) (d : s.mem (s.rip+1) = 0xf9) :
    steps s 1 = {s with rip := s.rip - 5} := by
  change step s (fetch s.mem s.rip) = _
  rw [short_jump _ _ ready (by simp [decode,fetch,op])]
  have rel : fetch s.mem s.rip 1 = 0xf9 := d
  rw [rel]
  exact congrArg (fun p => {s with rip := p}) (Relocation.hotpatch s.rip).2

-- Decode the source separately. A boundary map can move an internal
-- target, but never the data address of a RIP-relative operand.
def rebaseOp (a z : Addr) (boundary : Addr → Addr) : Op → Op
  | .jump link false d => .jump link false (boundary (a+d) - z)
  | .jcc c d => .jcc c (boundary (a+d) - z)
  | .rip oc r d w => .rip oc r (a+d-z) w
  | op => op

def sequential : Op → Bool
  | .indirectReg .. | .jump .. | .jcc .. | .ret .. | .jump11 | .transfer | .invalid
  | .stosq | .movaps .. => false
  | _ => true

def withIP (s : State) (p : Addr) := {s with rip := p}

def SeqEffect (s v o : State) (a z : Addr) :=
  v = withIP o z ∧ v.fault = s.fault ∧ v.halted = s.halted ∧ o.rip = a

theorem sequential_effect (s : State) (old a z : Addr) (op : Op)
    (boundary : Addr → Addr) (ok : sequential op) :
    SeqEffect s (execute s (rebaseOp a z boundary op) z) (execute (withIP s old) op a) a z := by
  cases op
  case indirectReg | jump | jcc | ret | jump11 | transfer | invalid | stosq | movaps => cases ok
  all_goals unfold SeqEffect
  case save restore => cases restore <;> exact ⟨rfl,rfl,rfl,rfl⟩
  case rip oc r d w =>
    have add : z + (a+d-z) = a+d := by simp
    simp only [rebaseOp,execute,add,withIP]
    split
    · exact ⟨rfl,rfl,rfl,rfl⟩
    · exact ⟨rfl,rfl,rfl,rfl⟩
    · exact ⟨rfl,rfl,rfl,rfl⟩
    · split <;> exact ⟨rfl,rfl,rfl,rfl⟩
  all_goals exact ⟨rfl,rfl,rfl,rfl⟩

def sourceBytes (src : Slice U8) (i : Nat) : Bytes :=
  fun j => (src.val[i+j]?.getD 0#u8).bv

theorem exchange_excluded (src : Slice U8) (head : src.val[0]? = some 145#u8) :
    x86.decode src = ok (.Err .Unsupported) ∧ decode (sourceBytes src 0) = (0,.invalid) :=
  ⟨reject_exchange src head,PublicIsa.Intel.exchange_excluded _ (by simp [sourceBytes,head])⟩

theorem accepted_nop (src : Slice U8) (s : State)
    (head : src.val[0]? = some 144#u8) (ready : s.halted = false ∧ s.fault = false) :
    x86.decode src = ok (.Ok nopInst) ∧ decode (sourceBytes src 0) = (nopInst.len.val,.nop) ∧
    step s (sourceBytes src 0) = PublicX86.eval s (s.rip+1) (.nop none) := by
  have first : sourceBytes src 0 0 = 0x90 := by
    simp [sourceBytes,head]
  have dec : decode (sourceBytes src 0) = (1,.nop) := by simp [decode,first]
  exact ⟨decode_nop src head,by simpa [nopInst] using dec,
    PublicIsa.Intel.step_agrees _ _ _ _ _ ready dec rfl⟩

-- Compare each canonical output instruction with the source, using
-- their own lengths. Thus EB and 7x can grow to E9 and 0F 8x.
theorem paired_execution (src : Slice U8) (pc dst : U64) (b e : x86.Block)
    (s : State) (i k n m : Nat) (op : Op) (boundary : Addr → Addr)
    (built : x86.relocate src pc dst b.consumed = ok (.Ok e))
    (accepted : validator.x86 src pc dst b = ok (.Ok ()))
    (base : s.rip = dst.bv + BitVec.ofNat 64 k) (load : BlockLoaded s.mem dst.bv b)
    (ready : s.fault = false) (live : s.halted = false)
    (source : decode (sourceBytes src i) = (n,op))
    (pair : decode (outputBytes s e k) = (m,rebaseOp
      (pc.bv + BitVec.ofNat 64 (i+n)) (s.rip + BitVec.ofNat 64 m) boundary op)) :
    let a := pc.bv + BitVec.ofNat 64 (i+n)
    let z := s.rip + BitVec.ofNat 64 m
    let original := execute (withIP s (pc.bv + BitVec.ofNat 64 i)) (decode (sourceBytes src i)).2 a
    let out := steps s 1
    match (generalizing := false) op with
    | .jump true false _ =>
      out.rip = boundary original.rip ∧ out.gpr = original.gpr ∧
      read original.mem (original.gpr 4) 8 = a ∧ read out.mem (out.gpr 4) 8 = z ∧
      out.mem = Isa.write s.mem (s.gpr 4-8) 8 z
    | .jump false false _ => out = {original with rip := boundary original.rip}
    | .jcc c _ => out = {original with rip := if condition s.rflags c then boundary original.rip else z}
    | _ => sequential op → out = withIP original z ∧
      out.fault = false ∧ out.halted = false ∧ original.rip = a := by
  have eq := validated_execution _ _ _ _ _ _ _ built accepted base load ready live
  rw [pair] at eq
  dsimp only at eq ⊢
  rw [eq]
  rw [source]
  dsimp only
  have seq := sequential_effect s (pc.bv + BitVec.ofNat 64 i) (pc.bv + BitVec.ofNat 64 (i+n))
    (s.rip + BitVec.ofNat 64 m) op boundary
  simp only [SeqEffect,ready,live] at seq
  cases op
  all_goals try assumption
  case jump call indirect d =>
    cases indirect
    · cases call <;> simp [withIP,rebaseOp,execute,push,put,Isa.roundtrip]
    · cases call <;> assumption
  case jcc c d =>
    simp only [withIP,rebaseOp,execute]
    split <;> simp [*]

def advances (s : State) (op : Op) : Bool :=
  sequential op || match op with
    | .jcc c _ => !condition s.rflags c
    | _ => false

theorem advancing_effect (s : State) (old a z : Addr) (op : Op)
    (boundary : Addr → Addr) (ok : advances s op) :
    SeqEffect s (execute s (rebaseOp a z boundary op) z) (execute (withIP s old) op a) a z := by
  unfold advances at ok
  rcases Bool.or_eq_true_iff.mp ok with linear | branch
  · exact sequential_effect _ _ _ _ _ _ linear
  split at branch
  · simp only [Bool.not_eq_true'] at branch
    simp [SeqEffect,execute,rebaseOp,withIP,branch]
  · contradiction

-- A linear trace records only offsets and lengths, and reads all
-- instructions from the source slice or the installed image.
def sourceRun (src : Slice U8) (pc : U64) (s : State) (i : Nat) : Nat → State
  | 0 => withIP s (pc.bv + BitVec.ofNat 64 i)
  | fuel+1 =>
    let (n,op) := decode (sourceBytes src i)
    let t := execute (withIP s (pc.bv + BitVec.ofNat 64 i)) op
      (pc.bv + BitVec.ofNat 64 (i+n))
    sourceRun src pc t (i+n) fuel

def Straight (src : Slice U8) (pc dst : U64) (b e : x86.Block)
    (s : State) (i k : Nat) : Nat → Prop
  | 0 => i = b.consumed.val ∧ k = b.len.val
  | fuel+1 =>
    ∃ n m op, decode (sourceBytes src i) = (n,op) ∧ advances s op ∧
    BlockLoaded s.mem dst.bv b ∧
    decode (outputBytes s e k) = (m,rebaseOp (pc.bv + BitVec.ofNat 64 (i+n))
      (s.rip + BitVec.ofNat 64 m) id op) ∧
    Straight src pc dst b e (steps s 1) (i+n) (k+m) fuel

theorem source_ip (src : Slice U8) (pc : U64) (s : State) (i fuel : Nat) (p : Addr) :
    sourceRun src pc (withIP s p) i fuel = sourceRun src pc s i fuel := by
  cases fuel <;> rw [sourceRun,sourceRun] <;> rfl

theorem straight_steps (src : Slice U8) (pc dst : U64) (b e : x86.Block)
    (s : State) (i k fuel : Nat)
    (built : x86.relocate src pc dst b.consumed = ok (.Ok e))
    (accepted : validator.x86 src pc dst b = ok (.Ok ()))
    (base : s.rip = dst.bv + BitVec.ofNat 64 k)
    (ready : s.fault = false) (live : s.halted = false)
    (trace : Straight src pc dst b e s i k fuel) :
    let u := steps s fuel
    let v := sourceRun src pc s i fuel
    u = withIP v (dst.bv + BitVec.ofNat 64 b.len.val) ∧
    v.rip = pc.bv + BitVec.ofNat 64 b.consumed.val ∧ u.fault = false ∧ u.halted = false := by
  induction fuel generalizing s i k with
  | zero =>
    rw [Straight] at trace
    obtain ⟨rfl,rfl⟩ := trace
    rw [← base]
    exact ⟨rfl,rfl,ready,live⟩
  | succ fuel ih =>
    rw [Straight] at trace
    obtain ⟨n,m,op,source,linear,load,pair,more⟩ := trace
    have eq := validated_execution _ _ _ _ _ _ _ built accepted base load ready live
    rw [pair] at eq
    obtain ⟨same,safe,running,_⟩ := advancing_effect s (pc.bv + BitVec.ofNat 64 i)
      (pc.bv + BitVec.ofNat 64 (i+n)) (s.rip + BitVec.ofNat 64 m) op id linear
    dsimp only at eq
    have p : (steps s 1).rip = dst.bv + BitVec.ofNat 64 (k+m) := by
      rw [eq,same]; simp [withIP,base,BitVec.ofNat_add,BitVec.add_assoc]
    have h := ih (steps s 1) (i+n) (k+m) p (by rw [eq,safe,ready]) (by rw [eq,running,live]) more
    dsimp only at h ⊢
    rw [sourceRun,source]
    rw [eq,same,source_ip] at h
    rw [← same,← eq] at h
    exact h

open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

-- The actual emitted live patch covers one instruction, so no later
-- instruction boundary can lie inside its modified byte interval.
theorem live_instruction_nonoverlap (src pad body out : Slice U8) (target base : Usize)
    (p : patch.Patch) (empty : pad.length = 0)
    (plan : patch.intel src pad target true base body = ok (.Ok p,out)) :
    ∃ skip input i, patch.landing src = ok (.Ok skip) ∧
      window src skip 28#usize = ok (.Ok input) ∧ x86.decode input = ok (.Ok i) ∧
      p.len = i.len ∧ 5 ≤ p.len.val ∧ p.len.val ≤ 8 ∧
      (p.at &&& 7#usize).val + p.len.val ≤ 8 ∧
      ∀ next : Nat, next = 0 ∨ i.len.val ≤ next → next < p.len.val → next = 0 := by
  obtain ⟨skip,input,i,landing,bytes,decoded,_,size,lo,hi,fit⟩ :=
    (intel_summary _ _ _ _ _ _ _ _ plan).2 rfl empty
  refine ⟨skip,input,i,landing,bytes,decoded,size,lo,hi,fit,?_⟩
  intro next boundary inside
  rw [size] at inside
  omega
