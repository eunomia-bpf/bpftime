import InlineHookCore.Isa.Thunks
namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 5000000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

theorem mode_valid (flags m : U64) (h : thunk.mode flags = ok (.Ok m)) :
    flags ≤ 31#u64 ∧ m = flags &&& 24#u64 ∧ m ≠ 24#u64 := by
  simp only [thunk.mode,lift,bind_ok] at h
  split_ifs at h <;> simp_all
  subst m
  simp_all

theorem nop_classes : x86.plain 144#u8 = ok true ∧ x86.extended 31#u8 = ok true ∧
    patch.branch_class 3573751839#u32 = ok false ∧ patch.branch_class 335544320#u32 = ok true :=
  by
    refine ⟨?_,?_,?_,?_⟩
    · simp [x86.plain]
      repeat' first | contradiction | split | simp
    · simp [x86.extended]
    all_goals simp [patch.branch_class,lift]

theorem permission_extent (b : Slice U8) (pos v : Usize)
    (h : maps.permissions b pos = ok (.Some v)) :
    pos.val + 3 ≤ b.length := by
  unfold maps.permissions at h
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.ok,core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
      core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual] at h
  | Ok s => exact (window_bounds _ _ _ _ hr).1

theorem end_hex (b : Slice U8) (i : Usize) (sep : U8) (h : b.length ≤ i.val) :
    maps.hex b i sep = ok (.None,i) := by
  change b.val.length ≤ i.val at h
  unfold maps.hex maps.hex_loop loop
  simp [maps.hex_loop.body,core.slice.Slice.len,rust_primitives.slice.slice_length,Nat.not_lt.mpr h]

theorem first_boundary (steps : Slice x86.Step) (offset : U64) (x y : Usize)
    (iter next : core.slice.iter.Iter x86.Step)
    (start : core.SharedASlice.Insts.CoreIterTraitsCollectIntoIteratorSharedATIter.into_iter steps = ok iter)
    (first : core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.next iter =
      ok (.Some (x,y),next)) (eq : UScalar.cast .U64 x = offset) :
    x86.boundary steps offset = ok (.Ok y) := by
  simp only [x86.boundary,start,bind_ok,x86.boundary_loop]
  unfold loop
  simp [x86.boundary_loop.body, first, lift, eq]

theorem remap_start (src : Slice U8) (b : x86.Block) (pc dst : U64) (rip : Bool) :
    validator.remap src b pc dst pc rip =
    ok (if rip then .Err .Validation else .Ok dst) := by
  unfold validator.remap validator.remap_loop loop
  have add0 (x : U64) : core.num.U64.wrapping_add x (UScalar.cast .U64 0#usize) = ok x := by
    simp [core.num.U64.wrapping_add,rust_primitives.arithmetic.wrapping_add_u64]
    ext
    simp
  cases rip <;> simp [validator.remap_loop.body,lift,add0]

theorem widening (src : Slice U8) (b : x86.Block) (s d : Usize) (a z : x86.Instruction)
    (h : validator.compare src b s d a z = ok (.Ok ())) (diff : a.width ≠ z.width) :
    a.width = 1#usize ∧ z.width = 4#usize := by
  unfold validator.compare at h
  rw [ite_eq_right diff] at h
  split at h
  · simp at h
  split at h
  · simp at h
  constructor <;> scalar_tac

theorem fast_machine (machine : U16) (pc site dispatch target : U64)
    (bytes : Array U8 80#usize)
    (h : thunk.fast machine pc site dispatch target = ok (.Ok bytes)) :
    machine = 62#u16 ∨ machine = 183#u16 := by
  unfold thunk.fast at h
  obtain ⟨_,_,h⟩ := unbind h
  split at h
  · exact Or.inl rfl
  · exact Or.inr rfl
  · simp at h

theorem intel_continuation_room (code out : Slice U8)
    (h : patch.continuation code = ok (.Ok (),out)) :
    128 ≤ out.length := by
  unfold patch.continuation at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨⟨r,x⟩,_,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  obtain ⟨r,hr,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  have hw := window_bounds _ _ _ _ hr
  obtain ⟨_,_,h⟩ := unbind h
  split at h <;> simp_all

theorem validated_instructions (pc site dispatch target : U64) (b : Slice U8)
    (h : thunk.validate 62#u16 pc site dispatch target b = ok (.Ok ())) :
    thunk.instructions b = ok (.Ok ()) := by
  unfold thunk.validate at h
  rw [ite_eq_left rfl] at h
  obtain ⟨_,_,w0,h⟩ := checked_window h
  obtain ⟨_,e0,h⟩ := unbind h
  split at h
  · simp at h
  have m0 := built_matches w0 e0 (by assumption)
  obtain ⟨_,_,w1,h⟩ := checked_window h
  obtain ⟨x,hx,h⟩ := unbind h
  obtain ⟨_,e1,h⟩ := unbind h
  split at h
  · simp at h
  have m1 := built_matches w1 e1 (by assumption)
  obtain ⟨_,_,w2,h⟩ := checked_window h
  obtain ⟨_,e2,h⟩ := unbind h
  split at h
  · simp at h
  have m2 := built_matches w2 e2 (by assumption)
  obtain ⟨_,_,w3,h⟩ := checked_window h
  obtain ⟨y,hy,h⟩ := unbind h
  obtain ⟨_,e3,h⟩ := unbind h
  split at h
  · simp at h
  obtain ⟨r,hr,h⟩ := unbind h
  cases r <;> simp_all [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from]

theorem intel_tail_offset (src body out : Slice U8) (pc : Usize) (dst tail resume : U64)
    (d : I32) (b after : x86.Block)
    (h : patch.finish src pc dst b body (tail,resume,d) = ok (.Ok (),after,out)) :
    ∃ i : Usize, i.val = 4 + b.len.val ∧
      ∃ v tmp, write body i v = ok (.Ok (),tmp) := by
  unfold patch.finish at h
  obtain ⟨i,hi,h⟩ := unbind h
  obtain ⟨v,_,h⟩ := unbind h
  obtain ⟨⟨r,tmp⟩,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  | Ok u =>
    have := value Usize.add_spec hi
    exact ⟨i,by scalar_tac,v,tmp,hr⟩

theorem arm_tail_branch (w : U32) (dst next : U64) (body out : Slice U8)
    (h : patch.emit_word w dst next body = ok (.Ok (),out)) :
    ∃ t jump, core.num.U64.checked_add dst 4#u64 = ok (.Some t) ∧
      aarch64.branch t next = ok (.Ok jump) := by
  unfold patch.emit_word at h
  obtain ⟨o,ho,h⟩ := unbind h
  cases o <;> simp [core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨⟨r,_⟩,_,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  obtain ⟨r,hr,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  exact ⟨_,_,ho,hr⟩

-- The planner reads a 32-byte window, but the probe is only 16 bytes.
-- These are the canonical one-byte NOP and A64 hint sequences.
def intelProbe (landing : Bool) : List Isa.Byte :=
  if landing then [0xf3,0x0f,0x1e,0xfa] ++ List.replicate 12 0x90
  else List.replicate 16 0x90

def armProbe (landing : Bool) : List AArch64.Word :=
  (if landing then 0xd50324df else 0xd503201f) :: List.replicate 3 0xd503201f

def intelRun (s : X86_64.State) (b : List Isa.Byte) :=
  (X86Dispatcher.scan b 16).foldl (fun t op =>
    X86_64.execute t op.2 (t.rip + BitVec.ofNat 64 op.1)) s

def armRun (s : AArch64.State) (b : List AArch64.Word) :=
  b.foldl AArch64.step s

theorem probe_lengths (landing : Bool) :
    let x := if landing then 4 else 0
    (intelProbe landing).length = 16 ∧ (armProbe landing).length * 4 = 16 ∧
    x+5 < 16 ∧ x+4 < 16 ∧
    X86Dispatcher.scan (intelProbe landing) 16 =
      (if landing then [(4,X86_64.Op.nop)] else []) ++ List.replicate (16-x) (1,.nop) ∧
    (armProbe landing).map AArch64.decode = List.replicate 4 .hint := by
  cases landing <;> decide +kernel

theorem intel_unhooked (s : X86_64.State) (landing : Bool) :
    intelRun s (intelProbe landing) = {s with rip := s.rip+16} := by
  unfold intelRun
  rw [(probe_lengths landing).2.2.2.2.1]
  cases landing <;> simp [List.replicate_succ,X86_64.execute,BitVec.add_assoc]

theorem arm_unhooked (s : AArch64.State) (landing : Bool) (ready : s.fault = false) :
    armRun s (armProbe landing) = {s with pc := s.pc+16} := by
  have a : AArch64.decode 0xd50324df = .hint := by decide +kernel
  have b : AArch64.decode 0xd503201f = .hint := by decide +kernel
  cases landing <;> simp only [armRun,armProbe,ite_true,Bool.false_eq_true,ite_false,
    List.replicate_succ,List.replicate_zero,List.foldl_cons,List.foldl_nil,AArch64.step,
    ready,a,b,AArch64.execute,BitVec.add_assoc] <;> rfl

theorem intel_probe_resume (s : X86_64.State) (landing : Bool) (next : Isa.Addr) :
    let stop := if landing then 9 else 5
    let back := X86_64.execute s (.jump false false (s.rip+stop-next)) next
    intelRun back ((intelProbe landing).drop stop.toNat) = {s with rip := s.rip+16} := by
  cases landing
  · have dec : X86Dispatcher.scan ((intelProbe false).drop 5) 16 =
        List.replicate 11 (1,.nop) := by decide +kernel
    simp [intelRun,dec,List.replicate_succ,X86_64.execute,BitVec.add_assoc]
  · have dec : X86Dispatcher.scan ((intelProbe true).drop 9) 16 =
        List.replicate 7 (1,.nop) := by decide +kernel
    simp [intelRun,dec,List.replicate_succ,X86_64.execute,BitVec.add_assoc]

theorem arm_probe_resume (s : AArch64.State) (landing : Bool) (ready : s.fault = false) :
    let stop : Nat := if landing then 2 else 1
    let back := AArch64.execute s (.branch false) (s.pc + BitVec.ofNat 64 (4*stop)) 0
    armRun back ((armProbe landing).drop stop) = {s with pc := s.pc+16} := by
  have a : AArch64.decode 0xd503201f = .hint := by decide +kernel
  cases landing <;> simp only [armRun,armProbe,ite_true,Bool.false_eq_true,ite_false,
    List.replicate_succ,List.replicate_zero,List.drop_succ_cons,List.drop_zero,List.foldl_cons,
    List.foldl_nil,AArch64.step,ready,a,AArch64.execute,BitVec.add_assoc] <;> rfl

-- Single-byte NOP sleds use the quiescent policy on Intel. In particular,
-- none may be advertised as an atomic eight-byte live window.
theorem intel_probe_policy (input pad : Slice U8) (pc skip : Usize) (i : x86.Instruction)
    (empty : pad.length = 0) (decoded : x86.decode input = ok (.Ok i)) (one : i.len.val = 1) :
    patch.minimum input pad pc skip false = ok (.Ok 5#usize) ∧
    ∀ n, patch.minimum input pad pc skip true ≠ ok (.Ok n) := by
  constructor
  · simp [patch.minimum,core.slice.Slice.len,rust_primitives.slice.slice_length,empty]
  intro n h
  obtain ⟨lo,_,_,j,hj,len⟩ := x86_live _ _ _ _ _ empty h
  rw [decoded] at hj
  simp at hj
  subst j
  have := congrArg (fun x : Usize => x.val) len
  omega

theorem intel_probe_window (src pad body out : Slice U8) (target base : Usize)
    (p : patch.Patch) (empty : pad.length = 0)
    (plan : patch.intel src pad target false base body = ok (.Ok p,out))
    (landing : p.at.val = target.val ∨ p.at.val = target.val + 4) :
    ∃ input pc dst n b,
      x86.relocate input pc dst n = ok (.Ok b) ∧ validator.x86 input pc dst b = ok (.Ok ()) ∧
      p.len.val = b.consumed.val ∧
      (b.consumed.val ≤ 11 → p.at.val + p.len.val < target.val + 16) := by
  obtain ⟨_,input,pc,dst,b,n,hr,hv,_,hp⟩ := intel_backup _ _ _ _ _ _ _ _ plan
  exact ⟨input,pc,dst,n,b,hr,hv,by omega,by omega⟩

theorem arm_probe_window (words : Array U32 3#usize) (target base : Usize)
    (body out : Slice U8) (p : patch.Patch)
    (plan : patch.arm64 words target true base body = ok (.Ok p,out))
    (landing : p.at.val = target.val ∨ p.at.val = target.val + 4) :
    p.at.val + p.len.val < target.val + 16 ∧
    aarch64.branch (UScalar.cast .U64 p.at) (UScalar.cast .U64 base) = ok (.Ok p.word) := by
  obtain ⟨len,_,h⟩ := arm_backup _ _ _ _ _ _ _ plan
  exact ⟨by omega,h⟩
