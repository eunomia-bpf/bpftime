import InlineHookCore.Isa.X86Relocation
import InlineHookCore.Isa.ArmRelocation

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

set_option maxHeartbeats 2000000

-- B and BL retain their opcode through the extracted relocation, so the
-- public rule applies to both words, including the emitted return branch.
theorem public_relocated_branch (w z : U32) (pc dst : U64) (s : AArch64.State)
    (ready : s.fault = false) (kind : w &&& 2080374784#u32 = 335544320#u32)
    (built : aarch64.relocate w pc dst = ok (.Ok z)) :
    let upstream (v : U32) (p : U64) := PublicArm.exec_uncond_branch_imm
      ⟨BitVec.ofBool (v.bv.getLsbD 31),v.bv.extractLsb' 0 26⟩ {s with pc := p.bv}
    AArch64.step {s with pc := pc.bv} w.bv = upstream w pc ∧
      AArch64.step {s with pc := dst.bv} z.bv = upstream z dst := by
  have src : w.bv &&& 0x7c000000 = 0x14000000 := congrArg UScalar.bv kind
  have dstKind := (submask _ _ _ 0x7c000000 (relocate_branch w z pc dst kind built).2
    (by decide)).trans src
  exact ⟨PublicIsa.Arm.branch_step _ _ ready (beq_iff_eq.mpr src),
         PublicIsa.Arm.branch_step _ _ ready (beq_iff_eq.mpr dstKind)⟩

theorem intel_public_jump (s : X86_64.State) (b : X86_64.Bytes)
    (ready : s.halted = false ∧ s.fault = false) (opcode : b 0 = 0xe9)
    (valid : PublicX86.canonical (s.rip + 5 + X86_64.dword b 1)) :
    X86_64.step s b = PublicX86.eval s (s.rip+5) (.jmp (.rel (X86_64.dword b 1))) := by
  have dec : X86_64.decode b = (5,.jump false false (X86_64.dword b 1)) := by
    simp [X86_64.decode,opcode]
  exact PublicIsa.Intel.step_agrees _ _ _ _ _ ready dec
    (PublicIsa.Intel.transfer s (s.rip+5) _ valid).2

-- A linked branch lands at the base of the extracted thunk. Fetch both
-- from a single memory, including the literal addresses inside the thunk.
theorem arm_patch_step (s : AArch64.State) (atPC base : U64) (word : U32)
    (ready : s.fault = false) (pc : s.pc = atPC.bv)
    (branch : aarch64.branch atPC base = ok (.Ok word))
    (load : Isa.read s.mem s.pc 4 = word.bv) :
    AArch64.step s (Isa.read s.mem s.pc 4) = {s with pc := base.bv} := by
  rw [load]
  have h := extracted_continuation s _ _ _ ready branch
  rw [← pc] at h
  exact h

theorem arm_full_entry (s : AArch64.State) (atPC base site dispatch target : U64)
    (word : U32) (bytes : Array U8 80#usize)
    (ready : s.fault = false) (pc : s.pc = atPC.bv)
    (branch : aarch64.branch atPC base = ok (.Ok word))
    (load : Isa.read s.mem s.pc 4 = word.bv)
    (built : thunk.build 183#u16 base site dispatch target = ok (.Ok bytes))
    (image : Loaded s.mem base.bv bytes.to_slice)
    (pair : Loaded (savedPair s) base.bv bytes.to_slice)
    (link : Loaded (savedLink s) base.bv bytes.to_slice) :
    let t := AArch64.steps s 8
    t.pc = dispatch.bv ∧ t.x 16 = site.bv ∧ t.x 17 = dispatch.bv ∧
    t.sp = s.sp - 32 ∧ t.mem = savedLink s ∧ t.fault = false := by
  rw [AArch64.steps,arm_patch_step s atPC base word ready pc branch load]
  exact arm_built_steps _ _ _ _ _ _ built ready rfl image pair link

theorem arm_fast_entry (s : AArch64.State) (atPC base site dispatch target : U64)
    (word : U32) (bytes : Array U8 80#usize)
    (ready : s.fault = false) (pc : s.pc = atPC.bv)
    (branch : aarch64.branch atPC base = ok (.Ok word))
    (load : Isa.read s.mem s.pc 4 = word.bv)
    (built : thunk.fast 183#u16 base site dispatch target = ok (.Ok bytes))
    (image : Loaded s.mem base.bv bytes.to_slice) :
    let t := AArch64.steps s 5
    t.pc = dispatch.bv ∧ t.x 16 = site.bv ∧ t.x 17 = dispatch.bv ∧
    t.sp = s.sp ∧ t.mem = s.mem ∧ t.fault = false := by
  rw [AArch64.steps,arm_patch_step s atPC base word ready pc branch load]
  exact fast_arm_steps _ _ _ _ _ _ built ready rfl image

-- rel32 is sign-extended relative to the end of the five-byte patch.
theorem intel_patch_step (s : X86_64.State) (base : U64)
    (ready : s.fault = false) (running : s.halted = false)
    (op : fetch s.mem s.rip 0 = 0xe9)
    (rel : s.rip + 5 + X86_64.dword (fetch s.mem s.rip) 1 = base.bv) :
    X86_64.step s (fetch s.mem s.rip) = {s with rip := base.bv} := by
  have dec : X86_64.decode (fetch s.mem s.rip) =
      (5,.jump false false (X86_64.dword (fetch s.mem s.rip) 1)) := by
    simp [X86_64.decode,op]
  simp only [X86_64.step,dec,ready,running,Bool.or_self,Bool.false_eq_true,ite_false,
    X86_64.execute]
  rw [← rel]
  rfl

theorem intel_full_entry (s : X86_64.State) (base site dispatch target : U64)
    (bytes : Array U8 80#usize) (ready : s.fault = false) (running : s.halted = false)
    (op : fetch s.mem s.rip 0 = 0xe9)
    (rel : s.rip + 5 + X86_64.dword (fetch s.mem s.rip) 1 = base.bv)
    (built : thunk.build 62#u16 base site dispatch target = ok (.Ok bytes))
    (image : Loaded s.mem base.bv bytes.to_slice)
    (saved : Loaded (Isa.write s.mem (s.gpr 4 - 136) 8 (s.gpr 11)) base.bv bytes.to_slice) :
    let t := X86_64.steps s 6
    t.rip = dispatch.bv ∧ t.gpr 11 = site.bv ∧ t.gpr 4 = s.gpr 4 - 136 ∧
    Isa.read t.mem (t.gpr 4) 8 = s.gpr 11 ∧ t.rflags = s.rflags ∧ t.fault = false := by
  erw [X86_64.steps,intel_patch_step s base ready running op rel]
  exact (intel_built_steps {s with rip := base.bv} _ _ _ _ _ built ready running rfl image saved).1

theorem intel_fast_entry (s : X86_64.State) (base site dispatch target : U64)
    (bytes : Array U8 80#usize) (ready : s.fault = false) (running : s.halted = false)
    (op : fetch s.mem s.rip 0 = 0xe9)
    (rel : s.rip + 5 + X86_64.dword (fetch s.mem s.rip) 1 = base.bv)
    (built : thunk.fast 62#u16 base site dispatch target = ok (.Ok bytes))
    (image : Loaded s.mem base.bv bytes.to_slice) :
    let t := X86_64.steps s 4
    t.rip = dispatch.bv ∧ t.gpr 11 = site.bv ∧ t.gpr 4 = s.gpr 4 ∧
    t.mem = s.mem ∧ t.rflags = s.rflags ∧ t.fault = false := by
  erw [X86_64.steps,intel_patch_step s base ready running op rel]
  exact (fast_intel_steps {s with rip := base.bv} _ _ _ _ _ built ready running rfl image).1

end inline_hook_core

namespace AArch64Dispatcher
open Isa AArch64
set_option maxHeartbeats 6000000
set_option maxRecDepth 8192

-- Suffixes reload registers from the callback frame, keeping the destination
-- in X16 until the final BR. No store in the suffix can change that frame.
def reloadOp : Op → Bool
  | .pair true true .. => true
  | .pair true false a b _ => a != 16 && b != 16
  | .single true _ r _ => r != 16
  | .mov d _ => d != 16
  | .sys false .. | .adjust _ => true
  | _ => false

private theorem reload_one (s : State) (op : Op) (dest next : Addr)
    (ok : reloadOp op) :
    let t := execute s op dest next
    t.x 16 = s.x 16 ∧ t.sp = s.sp + spDelta op ∧ t.mem = s.mem ∧ t.fault = s.fault := by
  cases op <;> simp [reloadOp] at ok
  case pair ld vec a b off =>
    cases ld <;> cases vec <;> simp at ok
    · simp [execute,put,spDelta,Ne.symm ok.1,Ne.symm ok.2]
    · simp [execute,putQ,spDelta]
  case single ld wide r off =>
    cases ld <;> simp at ok
    simp [execute,put,spDelta,Ne.symm ok]
  case sys ld code r =>
    cases ld <;> simp at ok
    simp [execute,spDelta]
    split <;> simp
  case mov d _ => simp [execute,put,spDelta,Ne.symm ok]
  case adjust => simp [execute,spDelta]

theorem reload_steps (s : State) (ws : List Word)
    (ready : s.fault = false) (load : fetched s (ws ++ [0xd61f0200]))
    (valid : (ws.map decode).all reloadOp) :
    let t := steps s (ws.length + 1)
    t.pc = s.x 16 ∧ t.sp = s.sp + ((ws.map decode).map spDelta).sum ∧
    t.mem = s.mem ∧ t.fault = false := by
  induction ws generalizing s with
  | nil =>
    have dec : decode 0xd61f0200 = .indirect 16 := by decide +kernel
    simp only [steps,List.length_nil,load.1,step,dec,execute,ready,Bool.false_eq_true,ite_false]
    simp [reg]
  | cons w ws ih =>
    obtain ⟨hw,tail⟩ := load
    simp only [List.map_cons,List.all_cons,Bool.and_eq_true] at valid
    have one := reload_one s _ (target w s.pc) (s.pc + 4) valid.1
    have eq : step s w = execute s (decode w) (target w s.pc) (s.pc+4) := by simp [step,ready]
    rw [← eq] at one
    obtain ⟨x,sp,mem,f⟩ := one
    have rest := ih _ (f.trans ready) tail valid.2
    simp only [List.length_cons,steps,hw,List.map_cons,List.sum_cons] at rest ⊢
    rw [rest.1,rest.2.1,rest.2.2.1,rest.2.2.2,x,sp,mem,BitVec.add_assoc]
    exact ⟨rfl,rfl,rfl,rfl⟩

def armCode (full leave intOnly : Bool) :=
  if full then entryCode else quick leave intOnly

def callIndex (full leave intOnly : Bool) :=
  if full then 42 else quickCall leave intOnly

def armFrame (full leave intOnly : Bool) : Addr :=
  if full then 768 else if leave then (if intOnly then 64 else 128)
  else if intOnly then 80 else 208

theorem dispatch_steps (s t : State) (full leave intOnly : Bool) (bl : Word)
    (ready : s.fault = false)
    (pre : fetched s ((armCode full leave intOnly).take (callIndex full leave intOnly)))
    (call : read (steps s (callIndex full leave intOnly)).mem
      (steps s (callIndex full leave intOnly)).pc 4 = bl)
    (link : decode bl = .branch true)
    (returned : t.fault = false)
    (abi : t.sp = (steps s (callIndex full leave intOnly + 1)).sp)
    (post : fetched t ((armCode full leave intOnly).drop (callIndex full leave intOnly + 1))) :
    let a := steps s (callIndex full leave intOnly)
    let c := steps s (callIndex full leave intOnly + 1)
    let b := steps t ((armCode full leave intOnly).drop (callIndex full leave intOnly + 1)).length
    c.pc = target bl a.pc ∧ c.x 30 = a.pc + 4 ∧ c.sp = s.sp - armFrame full leave intOnly ∧
    b.pc = t.x 0 ∧ b.sp = s.sp ∧ b.mem = t.mem ∧ b.fault = false := by
  let code := armCode full leave intOnly
  let i := callIndex full leave intOnly
  let ws := ((code.drop (i+2)).dropLast)
  have facts :
      (code.take i).length = i ∧ ((code.take i).map decode).all frameOp ∧
      (((code.take i).map decode).map spDelta).sum = -armFrame full leave intOnly ∧
      code.drop (i+1) = 0xaa0003f0 :: (ws ++ [0xd61f0200]) ∧
      (ws.map decode).all reloadOp ∧ ((ws.map decode).map spDelta).sum = armFrame full leave intOnly := by
    unfold ws code i
    cases full <;> cases leave <;> cases intOnly <;> decide +kernel
  obtain ⟨len,ops,sub,shape,valid,add⟩ := facts
  have a := frame_steps s _ ready pre ops
  rw [len,sub,← BitVec.sub_eq_add_neg] at a
  have advance (u : State) (n : Nat) :
      steps u (n+1) = step (steps u n) (read (steps u n).mem (steps u n).pc 4) := by
    induction n generalizing u with
    | zero => rfl
    | succ n ih => exact ih _
  have callee := advance s i
  rw [call,step,link,ite_eq_right (by simp [a.2])] at callee
  rw [callee] at abi
  dsimp only [execute,put,ite_true] at abi
  rw [a.1] at abi
  dsimp only
  rw [callee]
  refine ⟨rfl,rfl,a.1,?_⟩
  rw [shape] at post ⊢
  obtain ⟨mov,post⟩ := post
  have dec : decode 0xaa0003f0 = .mov 16 0 := by decide +kernel
  have fired : step t 0xaa0003f0 = put {t with pc := t.pc + 4} 16 (t.x 0) := by
    rw [step,dec,ite_eq_right (by simp [returned])]
    rfl
  have rst := reload_steps (step t 0xaa0003f0) ws (by rw [fired]; exact returned) post valid
  rw [add] at rst
  rw [List.length_cons,steps,mov,List.length_append,List.length_singleton]
  rw [rst.1,rst.2.1,rst.2.2.1,rst.2.2.2]
  rw [fired]
  simp [put,abi]

end AArch64Dispatcher

namespace X86Dispatcher
open Isa X86_64
set_option maxHeartbeats 6000000
set_option maxRecDepth 8192
abbrev Trace := List (Nat × Op)
def tick (s : State) (i : Nat × Op) :=
  if s.halted || s.fault then s else execute s i.2 (s.rip + BitVec.ofNat 64 i.1)

theorem replay (s : State) (code : Trace) (load : fetched s code) :
    steps s code.length = code.foldl tick s := by
  induction code generalizing s with
  | nil => rfl
  | cons i code ih =>
    obtain ⟨dec,rest⟩ := load
    rw [List.length_cons,steps,List.foldl_cons,ih _ rest]
    simp only [step,dec,tick]

def fastCall (leave intOnly : Bool) : Nat :=
  intCall leave + if intOnly then 0 else if leave then 3 else 9

-- Alignment is tested at each MOVAPS against the actual stack address.
def alignedAt (sp : Addr) : Op → Prop
  | .movaps _ _ off => (sp + off) &&& 15 = 0
  | _ => True

def alignedTrace (sp : Addr) : Trace → Prop
  | [] => True
  | (_,op)::rest =>
    alignedAt sp op ∧ alignedTrace (sp + deltaSP op) rest

def quickOp (after : Bool) : Op → Bool
  | .nop | .adjust _ | .movaps .. | .push _ => true
  | .mov d _ | .imm d _ | .pop d => d != 4 && (!after || d != 11)
  | _ => false

private theorem quick_one (s : State) (op : Op) (after : Bool) (next : Addr)
    (ok : quickOp after op)
    (aligned : alignedAt (s.gpr 4) op) :
    let t := execute s op next
    t.gpr 4 = s.gpr 4 + deltaSP op ∧ t.fault = s.fault ∧ t.halted = s.halted ∧
    (after = true → t.gpr 11 = s.gpr 11) := by
  cases op <;> simp [quickOp] at ok
  case movaps load r off =>
    change (s.gpr 4 + off) &&& 15 = 0 at aligned
    cases load <;> simp only [execute,aligned,putXmm,deltaSP] <;> simp
  all_goals
    cases after <;> simp_all [execute,deltaSP,push,put,BitVec.sub_eq_add_neg] <;> grind

theorem quick_stack (s : State) (code : Trace) (after : Bool)
    (ready : s.fault = false) (live : s.halted = false) (load : fetched s code)
    (ok : (code.map Prod.snd).all (quickOp after)) (aligned : alignedTrace (s.gpr 4) code) :
    let t := steps s code.length
    t.gpr 4 = s.gpr 4 + ((code.map Prod.snd).map deltaSP).sum ∧ t.fault = false ∧
    t.halted = false ∧ (after = true → t.gpr 11 = s.gpr 11) := by
  induction code generalizing s with
  | nil => simp [steps,ready,live]
  | cons pair code ih =>
    obtain ⟨n,op⟩ := pair
    obtain ⟨dec,rest⟩ := load
    obtain ⟨al,aligned⟩ := aligned
    simp only [List.map_cons,List.all_cons,Bool.and_eq_true] at ok
    obtain ⟨sp,f,l,r⟩ := quick_one s op after (s.rip + BitVec.ofNat 64 n) ok.1 al
    simp only [step,dec,ready,live,Bool.or_self,Bool.false_eq_true,ite_false] at rest
    rw [← sp] at aligned
    obtain ⟨st,ft,lt,rt⟩ := ih _ (f.trans ready) (l.trans live) rest ok.2 aligned
    simp only [List.length_cons,steps,step,dec,ready,live,Bool.or_self,Bool.false_eq_true,
      ite_false,List.map_cons,List.sum_cons,st,sp,BitVec.add_assoc,ft,lt,true_and]
    exact fun h => (rt h).trans (r h)

def prefixOps (leave intOnly : Bool) : Trace :=
  (scan (quick leave intOnly) 64).take (fastCall leave intOnly)
def reloadOps (leave intOnly : Bool) : Trace :=
  ((scan (quick leave intOnly) 64).drop (fastCall leave intOnly + 2)).dropLast

theorem quick_shape (leave intOnly : Bool) :
    let ops := scan (quick leave intOnly) 64
    let a := prefixOps leave intOnly
    let b := reloadOps leave intOnly
    ops = a ++ [(5,.jump true false 0),(3,.mov 11 0)] ++ b ++ [(4,.jump11)] ∧
    (a.map Prod.snd).all (quickOp false) ∧ (b.map Prod.snd).all (quickOp true) ∧
    ((a.map Prod.snd).map deltaSP).sum + ((b.map Prod.snd).map deltaSP).sum = 0 := by
  cases leave <;> cases intOnly <;> decide +kernel

theorem append_steps (s : State) (n k : Nat) : steps s (n+k) = steps (steps s n) k := by
  induction n generalizing s with
  | zero => simp [steps]
  | succ n ih => rw [Nat.succ_add]; exact ih (step s fun j => s.mem (s.rip + BitVec.ofNat 64 j))

theorem split_fetch (s : State) (a b : Trace) (h : fetched s (a ++ b)) :
    fetched s a ∧ fetched (steps s a.length) b := by
  induction a generalizing s with
  | nil => exact ⟨trivial,h⟩
  | cons i a ih =>
    obtain ⟨head,rest⟩ := h
    obtain ⟨u,v⟩ := ih _ rest
    exact ⟨⟨head,u⟩,v⟩

theorem dispatch_steps (s t : State) (leave intOnly : Bool) (disp : Addr)
    (ready : s.fault = false) (live : s.halted = false)
    (pre : fetched s (prefixOps leave intOnly ++ [(5,.jump true false disp)]))
    (before : alignedTrace (s.gpr 4) (prefixOps leave intOnly))
    (returned : t.fault = false) (running : t.halted = false)
    (abi : t.gpr 4 = (steps s (prefixOps leave intOnly).length).gpr 4)
    (post : fetched t ((3,.mov 11 0) :: (reloadOps leave intOnly ++ [(4,.jump11)])))
    (after : alignedTrace (t.gpr 4) (reloadOps leave intOnly)) :
    let a := steps s (prefixOps leave intOnly).length
    let c := steps s ((prefixOps leave intOnly).length + 1)
    let b := steps t (1 + ((reloadOps leave intOnly).length + 1))
    c.rip = a.rip + 5 + disp ∧ read c.mem (c.gpr 4) 8 = a.rip + 5 ∧
    b.rip = t.gpr 0 ∧ b.gpr 4 = s.gpr 4 ∧ b.fault = false := by
  obtain ⟨_,okA,okB,delta⟩ := quick_shape leave intOnly
  obtain ⟨p,call⟩ := split_fetch _ _ _ pre
  obtain ⟨sp,f,l,_⟩ := quick_stack s _ false ready live p okA before
  obtain ⟨mov,post⟩ := post
  let u := put {t with rip := t.rip + 3} 11 (t.gpr 0)
  have first : steps t 1 = u := by simp [steps,step,mov,execute,returned,running,u]
  change fetched (steps t 1) _ at post
  rw [first] at post
  obtain ⟨body,jump⟩ := split_fetch _ _ _ post
  obtain ⟨sp',f',l',dest⟩ := quick_stack u _ true returned running body okB after
  have eq : (steps u (reloadOps leave intOnly).length).gpr 4 = s.gpr 4 := by
    rw [sp',show u.gpr 4 = t.gpr 4 from rfl,abi,sp,BitVec.add_assoc,delta]; simp
  dsimp only
  rw [append_steps s,append_steps t,first,append_steps u]
  simp only [steps,step,call.1,jump.1,f,l,f',l',Bool.or_self,Bool.false_eq_true,
    ite_false,execute,ite_true,push,put,BEq.rfl,roundtrip,eq,dest rfl]
  repeat' constructor

end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64
set_option maxHeartbeats 6000000
set_option maxRecDepth 8192

def exitOps (leave : Bool) : Trace :=
  epilogue.take 17 ++ if leave then epilogue.drop 20 else (epilogue.drop 17).take 3

def popOp : Op → Bool
  | .pop r => r != 4
  | .testSite => true
  | _ => false

private theorem pop_one (s : State) (op : Op) (next : Addr) (ok : popOp op) :
    let t := execute s op next
    t.gpr 4 = s.gpr 4 + deltaSP op ∧ t.mem = s.mem ∧
    t.fault = s.fault ∧ t.halted = s.halted := by
  cases op <;> simp [popOp] at ok
  case pop r => simp [execute,put,deltaSP,Ne.symm ok]
  case testSite => simp [execute,deltaSP]

private theorem pop_run (s : State) (code : Trace)
    (ready : s.fault = false) (live : s.halted = false)
    (ok : (code.map Prod.snd).all popOp) :
    let t := code.foldl tick s
    t.gpr 4 = s.gpr 4 + ((code.map Prod.snd).map deltaSP).sum ∧
    t.mem = s.mem ∧ t.fault = false ∧ t.halted = false := by
  induction code generalizing s with
  | nil => simp [ready,live]
  | cons pair code ih =>
    obtain ⟨n,op⟩ := pair
    simp only [List.map_cons,List.all_cons,Bool.and_eq_true] at ok
    obtain ⟨sp,m,f,l⟩ := pop_one s op (s.rip + BitVec.ofNat 64 n) ok.1
    obtain ⟨st,mt,ft,lt⟩ := ih _ (f.trans ready) (l.trans live) ok.2
    simp only [List.foldl_cons,tick,ready,live,Bool.or_self,Bool.false_eq_true,
      ite_false,List.map_cons,List.sum_cons,st,sp,BitVec.add_assoc,ft,lt,mt,m,and_self]

def finishOps (leave : Bool) : Trace :=
  [(1,.pop 0),(2,.jcc 4 10),(1,.popf),(4,.reload)] ++
  (if leave then [(5,.adjust (-128)),(3,.ret 256)] else [(5,.transfer)])

private theorem last_run (s : State) (leave : Bool)
    (ready : s.fault = false) (live : s.halted = false) :
    let t := (finishOps leave).foldl tick s
    t.rip = read s.mem (s.gpr 4 - 112) 8 ∧
    t.gpr 4 = s.gpr 4 + (if leave then 152 else 16) ∧
    t.gpr 0 = read s.mem (s.gpr 4) 8 ∧
    t.mem = s.mem ∧ t.fault = false ∧ t.halted = false := by
  by_cases flags : condition s.rflags 4 = true <;> cases leave <;> simp only [finishOps,List.cons_append,List.nil_append,List.foldl_cons,
    List.foldl_nil,tick,ready,live,Bool.or_self,Bool.false_eq_true,ite_false,ite_true,
    execute,put,flags,BEq.rfl]
  all_goals simp [BitVec.add_assoc,BitVec.sub_eq_add_neg]

theorem exit_steps (s : State) (leave : Bool)
    (ready : s.fault = false) (live : s.halted = false)
    (load : fetched s (exitOps leave)) :
    let t := steps s (exitOps leave).length
    t.rip = read s.mem (s.gpr 5 - 8) 8 ∧
    t.gpr 4 = s.gpr 5 + (if leave then 256 else 120) ∧
    t.gpr 0 = read s.mem (s.gpr 5 + 104) 8 ∧
    t.mem = s.mem ∧ t.fault = false ∧ t.halted = false := by
  let mid := (epilogue.drop 1).take 14
  have ops : exitOps leave = (3,.mov 4 5) :: (mid ++ finishOps leave) := by
    unfold mid
    cases leave <;> decide +kernel
  let a := tick s (3,.mov 4 5)
  have m := pop_run a mid (by simp [a,tick,ready,live,execute,put])
    (by simp [a,tick,ready,live,execute,put]) (by unfold mid; decide +kernel)
  have d : ((mid.map Prod.snd).map deltaSP).sum = 104 := by unfold mid; decide +kernel
  have sp : a.gpr 4 = s.gpr 5 := by simp [a,tick,ready,live,execute,put]
  have mem : a.mem = s.mem := by simp [a,tick,ready,live,execute,put]
  rw [d,sp,mem] at m
  have e := last_run _ leave m.2.2.1 m.2.2.2
  rw [replay _ _ load,ops,List.foldl_cons,List.foldl_append]
  rw [m.1,m.2.1] at e
  cases leave <;> simpa [BitVec.add_assoc,BitVec.sub_eq_add_neg] using e

end X86Dispatcher

namespace X86Dispatcher
open Isa X86_64
set_option maxHeartbeats 5000000
set_option maxRecDepth 8192

-- Displacements of the TLS offset, save mask and callback are linker inputs.
def fullPrefix (tls mask : Addr) (fx : Bool) : Trace :=
  prologue.take 19 ++ [(7,.rip 3 12 tls true)] ++ prologue.drop 20 ++
  dispatch.take 10 ++ [(6,.rip 139 0 mask false)] ++ (dispatch.drop 11).take 2 ++
  (if fx then (dispatch.drop 16).take 1 else (dispatch.drop 13).take 3) ++
  (dispatch.drop 17).take 2

def fullReload (mask : Addr) (fx : Bool) : Trace :=
  [(6,.rip 139 0 mask false),(2,.testMask),(2,.jcc 4 9)] ++
  (if fx then (dispatch.drop 27).take 1 else (dispatch.drop 24).take 3)

theorem full_shape (fx : Bool) :
    fullPrefix 0 0 fx =
      prologue ++ dispatch.take 13 ++
      (if fx then (dispatch.drop 16).take 1 else (dispatch.drop 13).take 3) ++
      (dispatch.drop 17).take 2 ∧ dispatch[19]? = some (5,.jump true false 0) ∧
    (4,Op.destination) :: (fullReload 0 fx ++ [(8,.guardSet false),(2,.jump false false 8)]) =
      (dispatch.drop 20).take 4 ++
      (if fx then (dispatch.drop 27).take 1 else (dispatch.drop 24).take 3) ++ dispatch.drop 28 := by
  cases fx <;> decide +kernel

def stableOp : Op → Bool
  | .rip op r _ wide => op == 139 && r == 0 && !wide
  | .testMask | .jcc .. | .clearDX | .save true | .jump false false _ => true
  | _ => false

private theorem stable_one (s : State) (op : Op) (next : Addr)
    (ok : stableOp op) :
    let t := execute s op next
    t.gpr 5 = s.gpr 5 ∧ t.gpr 14 = s.gpr 14 ∧ t.mem = s.mem ∧
    t.fault = s.fault ∧ t.halted = s.halted := by
  cases op <;> simp [stableOp] at ok
  case rip opcode r off wide =>
    obtain ⟨rfl,rfl,rfl⟩ := ok
    exact ⟨rfl,rfl,rfl,rfl,rfl⟩
  case save b => cases b <;> first | contradiction | exact ⟨rfl,rfl,rfl,rfl,rfl⟩
  case jump c i d =>
    cases c <;> cases i <;> first | contradiction | exact ⟨rfl,rfl,rfl,rfl,rfl⟩
  case jcc => simp only [execute]; split <;> exact ⟨rfl,rfl,rfl,rfl,rfl⟩
  all_goals exact ⟨rfl,rfl,rfl,rfl,rfl⟩

private theorem stable_run (s : State) (code : Trace) (ok : (code.map Prod.snd).all stableOp) :
    let t := code.foldl tick s
    t.gpr 5 = s.gpr 5 ∧ t.gpr 14 = s.gpr 14 ∧ t.mem = s.mem ∧
    t.fault = s.fault ∧ t.halted = s.halted := by
  induction code generalizing s with
  | nil => exact ⟨rfl,rfl,rfl,rfl,rfl⟩
  | cons i code ih =>
    simp only [List.map_cons,List.all_cons,Bool.and_eq_true] at ok
    rw [List.foldl_cons,tick]
    split
    · exact ih s ok.2
    obtain ⟨a,b,c,d,e⟩ := stable_one s _ (s.rip + BitVec.ofNat 64 i.1) ok.1
    obtain ⟨u,v,w,x,y⟩ := ih (execute s i.2 (s.rip + BitVec.ofNat 64 i.1)) ok.2
    exact ⟨u.trans a,v.trans b,w.trans c,x.trans d,y.trans e⟩

theorem full_dispatch_steps (s t : State) (leave fx : Bool) (tls mask mask' disp : Addr)
    (pre : fetched s (fullPrefix tls mask fx ++ [(5,.jump true false disp)]))
    (ready : (steps s (fullPrefix tls mask fx).length).fault = false)
    (live : (steps s (fullPrefix tls mask fx).length).halted = false)
    (returned : t.fault = false) (running : t.halted = false)
    (abi : t.gpr 5 = (steps s (fullPrefix tls mask fx).length).gpr 5)
    (apart : ∀ i : Nat, i < 8 → 1 ≤ (t.gpr 5 - 8 + BitVec.ofNat 64 i - (t.gpr 14+236)).toNat)
    (post : fetched t (((4,.destination) :: (fullReload mask' fx ++
      [(8,.guardSet false),(2,.jump false false 8)])) ++ exitOps leave)) :
    let a := steps s (fullPrefix tls mask fx).length
    let c := steps s ((fullPrefix tls mask fx).length + 1)
    let b := steps t (((4,Op.destination) :: (fullReload mask' fx ++
      [(8,.guardSet false),(2,.jump false false 8)])).length + (exitOps leave).length)
    c.rip = a.rip + 5 + disp ∧ read c.mem (c.gpr 4) 8 = a.rip + 5 ∧
    b.rip = t.gpr 0 ∧ b.gpr 4 = a.gpr 5 + (if leave then 256 else 120) ∧
    b.fault = false ∧ b.halted = false := by
  obtain ⟨_,call⟩ := split_fetch _ _ _ pre
  obtain ⟨body,rest⟩ := split_fetch _ _ _ post
  let d := tick t (4,.destination)
  let u := (fullReload mask' fx).foldl tick d
  have ok : ((fullReload mask' fx).map Prod.snd).all stableOp := by
    cases fx <;> rfl
  obtain ⟨a,b,m,f,l⟩ := stable_run d _ ok
  have h : d = {t with rip := t.rip + 4, mem := write t.mem (t.gpr 5-8) 8 (t.gpr 0)} := by
    simp [d,tick,execute,running,returned]
  let z := tick (tick u (8,.guardSet false)) (2,.jump false false 8)
  have hz : steps t ((4,Op.destination) :: (fullReload mask' fx ++
      [(8,.guardSet false),(2,.jump false false 8)])).length = z := by
    rw [replay _ _ body,List.foldl_cons,List.foldl_append]
    rfl
  rw [hz] at rest
  have uf : u.fault = false := f.trans (by rw [h]; exact returned)
  have ul : u.halted = false := l.trans (by rw [h]; exact running)
  have zf : z.fault = false := by simp [z,tick,uf,ul,execute]
  have zl : z.halted = false := by simp [z,tick,uf,ul,execute]
  have za : z.gpr 5 = t.gpr 5 := by
    simp [z,tick,uf,ul,execute]
    exact a.trans (by rw [h])
  have zm : z.mem = write (write t.mem (t.gpr 5 - 8) 8 (t.gpr 0)) (t.gpr 14 + 236) 1 0 := by
    have ub : u.gpr 14 = t.gpr 14 := b.trans (by rw [h])
    have um : u.mem = write t.mem (t.gpr 5-8) 8 (t.gpr 0) := m.trans (by rw [h])
    simp [z,tick,uf,ul,execute,ub,um]
  have dst : read z.mem (z.gpr 5 - 8) 8 = t.gpr 0 := by
    rw [zm,za]
    generalize hm : write t.mem (t.gpr 5 - 8) 8 (t.gpr 0) = mem
    have eq : read (write mem (t.gpr 14 + 236) 1 0) (t.gpr 5 - 8) 8 =
        read mem (t.gpr 5 - 8) 8 := by
      simp only [Isa.read,unchanged _ _ _ _ _ (apart 0 (by decide)),
        unchanged _ _ _ _ _ (apart 1 (by decide)),unchanged _ _ _ _ _ (apart 2 (by decide)),
        unchanged _ _ _ _ _ (apart 3 (by decide)),unchanged _ _ _ _ _ (apart 4 (by decide)),
        unchanged _ _ _ _ _ (apart 5 (by decide)),unchanged _ _ _ _ _ (apart 6 (by decide)),
        unchanged _ _ _ _ _ (apart 7 (by decide))]
    rw [eq,← hm,roundtrip]
  obtain ⟨pc,sp,_,_,bf,bl⟩ := exit_steps z leave zf zl rest
  dsimp only
  rw [append_steps s,append_steps t,hz,pc,dst,sp,za,abi,bf,bl]
  simp only [steps,step,call.1,ready,live,Bool.or_self,Bool.false_eq_true,ite_false,
    execute,ite_true,push,put,BEq.rfl,roundtrip]
  repeat' constructor

end X86Dispatcher

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM Isa AArch64Dispatcher
set_option maxHeartbeats 4000000
set_option maxRecDepth 8192

section Arm
open AArch64

theorem arm_return_stub (s : State) (branch : Word)
    (ready : s.fault = false) (jump : decode branch = .branch false)
    (load : fetched s (returnCode.take 5 ++ [branch])) :
    let t := steps s 6
    t.pc = target branch (s.pc + 20) ∧ t.sp = s.sp - 32 ∧
    t.x 16 = 0 ∧ t.mem = savedLink s ∧ t.fault = false := by
  have shape : returnCode.take 5 = [0xd50324df,0xd10083ff,0xa90047f0,0xf9000bfe,0xaa1f03f0] :=
    by decide +kernel
  rw [shape] at load
  have a : decode 0xd50324df = .hint := by decide +kernel
  have b : decode 0xd10083ff = .adjust (-32) := by decide +kernel
  have c : decode 0xa90047f0 = .pair false false 16 17 0 := by decide +kernel
  have d : decode 0xf9000bfe = .single false true 30 16 := by decide +kernel
  have e : decode 0xaa1f03f0 = .mov 16 31 := by decide +kernel
  erw [replay _ _ load]
  simp only [List.cons_append,List.nil_append,List.foldl_cons,List.foldl_nil,
    step,a,b,c,d,e,jump,execute,ready,Bool.false_eq_true,ite_false,ite_true,put]
  simp [reg,savedLink,savedPair,BitVec.add_assoc,BitVec.sub_eq_add_neg]

def armTail (full : Bool) (w : Word) : List Word :=
  if full then [0xd50324df,0xa94047f0,0x910083ff,w] else [0xd50324df,w]

theorem arm_tail_steps (s : State) (full : Bool) (w : Word)
    (ready : s.fault = false) (branch : decode w = .branch false)
    (load : fetched s (armTail full w)) :
    let t := steps s (armTail full w).length
    t.pc = target w (s.pc + if full then 12 else 4) ∧
    t.sp = s.sp + (if full then 32 else 0) ∧ t.x 0 = s.x 0 ∧
    t.mem = s.mem ∧ t.fault = false := by
  have a : decode 0xd50324df = .hint := by decide +kernel
  have b : decode 0xa94047f0 = .pair true false 16 17 0 := by decide +kernel
  have c : decode 0x910083ff = .adjust 32 := by decide +kernel
  rw [replay _ _ load]
  cases full <;> simp only [armTail,List.foldl_cons,List.foldl_nil,step,a,b,c,branch,execute,
    ready,Bool.false_eq_true,ite_false,ite_true,put] <;> simp [BitVec.add_assoc]

def armStart (full : Bool) := if full then 8 else 5
def armAfter (t : State) (full intOnly : Bool) :=
  steps t ((armCode full false intOnly).drop (callIndex full false intOnly + 1)).length

structure ArmPath (s t : State) (full intOnly : Bool) (pc base site dispatcher dst : U64)
    (patchWord : U32) (bytes : Array U8 80#usize) (bl : Word) : Prop where
  ready : s.fault = false
  start : s.pc = pc.bv
  patch : aarch64.branch pc base = ok (.Ok patchWord)
  text : Isa.read s.mem s.pc 4 = patchWord.bv
  built : (if full then thunk.build else thunk.fast) 183#u16 base site dispatcher dst = ok (.Ok bytes)
  image : Loaded s.mem base.bv bytes.to_slice
  spills : full = true → Loaded (savedPair s) base.bv bytes.to_slice ∧
    Loaded (savedLink s) base.bv bytes.to_slice
  pre : fetched (steps s (armStart full))
    ((armCode full false intOnly).take (callIndex full false intOnly))
  call : let a := steps (steps s (armStart full)) (callIndex full false intOnly)
         Isa.read a.mem a.pc 4 = bl
  link : decode bl = .branch true
  returned : t.fault = false
  abi : let a := steps (steps s (armStart full)) (callIndex full false intOnly)
        let c := steps (steps s (armStart full)) (callIndex full false intOnly + 1)
        t.sp = c.sp ∧ t.pc = a.pc + 4
  post : fetched t ((armCode full false intOnly).drop (callIndex full false intOnly + 1))

theorem arm_dispatch_path {s t : State} {full intOnly : Bool} {pc base site dispatcher dst : U64}
    {w : U32} {bytes : Array U8 80#usize} {bl : Word}
    (h : ArmPath s t full intOnly pc base site dispatcher dst w bytes bl) :
    let u := steps s (armStart full)
    let a := steps u (callIndex full false intOnly)
    let c := steps u (callIndex full false intOnly + 1)
    let b := armAfter t full intOnly
    u.pc = dispatcher.bv ∧ u.x 16 = site.bv ∧ c.pc = target bl a.pc ∧
    c.x 30 = t.pc ∧ b.pc = t.x 0 ∧ b.sp = s.sp - (if full then 32 else 0) ∧
    b.mem = t.mem ∧ b.fault = false := by
  have entry :
      let u := steps s (armStart full)
      u.pc = dispatcher.bv ∧ u.x 16 = site.bv ∧ u.sp = s.sp - (if full then 32 else 0) ∧
        u.fault = false := by
    cases full
    · obtain ⟨p,x,_,sp,_,f⟩ := arm_fast_entry s pc base site dispatcher dst w bytes
        h.ready h.start h.patch h.text h.built h.image
      exact ⟨p,x,by simpa [armStart] using sp,f⟩
    · obtain ⟨p,x,_,sp,_,f⟩ := arm_full_entry s pc base site dispatcher dst w bytes
        h.ready h.start h.patch h.text h.built h.image (h.spills rfl).1 (h.spills rfl).2
      exact ⟨p,x,sp,f⟩
  obtain ⟨p,x,sp,f⟩ := entry
  obtain ⟨cp,lr,_,bp,bs,bm,bf⟩ := dispatch_steps _ t full false intOnly bl f
    h.pre h.call h.link h.returned h.abi.1 h.post
  exact ⟨p,x,cp,lr.trans h.abi.2.symm,bp,bs.trans sp,bm,bf⟩

theorem arm_body_path {s t : State} {full intOnly : Bool} {pc base site dispatcher dst : U64}
    {w : U32} {bytes : Array U8 80#usize} {bl : Word}
    (h : ArmPath s t full intOnly pc base site dispatcher dst w bytes bl)
    (branch : Word) (dest : t.x 0 = base.bv + 64)
    (op : decode branch = .branch false)
    (rel : target branch (base.bv + 64 + if full then 12 else 4) = dst.bv)
    (tail : fetched (armAfter t full intOnly) (armTail full branch)) :
    let u := steps (armAfter t full intOnly) (armTail full branch).length
    u.pc = dst.bv ∧ u.sp = s.sp ∧ u.mem = t.mem ∧ u.fault = false := by
  obtain ⟨_,_,_,_,p,sp,m,f⟩ := arm_dispatch_path h
  obtain ⟨a,b,_,c,d⟩ := arm_tail_steps _ _ _ f op tail
  rw [p,dest,rel] at a
  rw [sp,BitVec.sub_add_cancel] at b
  exact ⟨a,b,c.trans m,d⟩

theorem arm_override_path {s t : State} {full intOnly : Bool} {pc base site dispatcher dst : U64}
    {w : U32} {bytes : Array U8 80#usize} {bl : Word}
    (h : ArmPath s t full intOnly pc base site dispatcher dst w bytes bl)
    (stub : fetched (armAfter t full intOnly) (if !full then fast_overrideCode else overrideCode)) :
    let b := armAfter t full intOnly
    let u := steps b (if !full then 2 else 4)
    u.pc = b.x 30 ∧ u.x 0 = b.x 0 ∧ u.sp = s.sp ∧ u.fault = false := by
  obtain ⟨_,_,_,_,_,sp,_,f⟩ := arm_dispatch_path h
  obtain ⟨a,b,c,_,_,d⟩ := override_steps _ (!full) f stub
  rw [sp] at b
  exact ⟨a,c,by cases full <;> simpa using b,d⟩

end Arm
end inline_hook_core

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM Isa X86_64 X86Dispatcher
set_option maxHeartbeats 5000000
set_option maxRecDepth 8192

theorem intel_return_stub (s : State) (disp : Addr)
    (ready : s.fault = false) (live : s.halted = false)
    (load : fetched s ((scan returnCode 6).take 4 ++ [(5,.jump false false disp)])) :
    let t := steps s 5
    t.rip = s.rip + 23 + disp ∧ t.gpr 4 = s.gpr 4 - 136 ∧
    t.gpr 11 = 0 ∧ t.fault = false ∧ t.halted = false := by
  rw [return_bytes] at load
  erw [replay _ _ load]
  simp [tick,execute,put,push,ready,live,BitVec.add_assoc,BitVec.sub_eq_add_neg]

def intelTail (full : Bool) : Trace :=
  if full then [(4,.nop),(8,.adjust 136),(4,.nop)] else [(4,.nop)]

theorem intel_tail_steps (s : State) (full : Bool)
    (ready : s.fault = false) (live : s.halted = false) (load : fetched s (intelTail full)) :
    let t := steps s (intelTail full).length
    t.rip = s.rip + (if full then 16 else 4) ∧ t.gpr 4 = s.gpr 4 + (if full then 136 else 0) ∧
    t.mem = s.mem ∧ t.fault = false ∧ t.halted = false := by
  rw [replay _ _ load]
  cases full <;> simp [intelTail,tick,execute,put,ready,live,BitVec.add_assoc]

def intelStart (full : Bool) := if full then 6 else 4

-- The two constructors split at the actual CALL. t is the ABI return
-- state. The full frame pointer identifies the bottom of the GPR area.
inductive IntelCall (u t : State) : Bool → Bool → Nat → Prop where
  | quick {intOnly disp}
    (live : u.halted = false)
    (pre : fetched u (prefixOps false intOnly ++ [(5,.jump true false disp)]))
    (before : alignedTrace (u.gpr 4) (prefixOps false intOnly))
    (returned : t.fault = false) (running : t.halted = false)
    (abi : t.gpr 4 = (steps u (prefixOps false intOnly).length).gpr 4)
    (link : t.rip = (steps u (prefixOps false intOnly).length).rip + 5)
    (post : fetched t ((3,.mov 11 0) :: (reloadOps false intOnly ++ [(4,.jump11)])))
    (after : alignedTrace (t.gpr 4) (reloadOps false intOnly)) :
    IntelCall u t false intOnly (1 + ((reloadOps false intOnly).length + 1))
  | full {fx tls mask mask' disp}
    (pre : fetched u (fullPrefix tls mask fx ++ [(5,.jump true false disp)]))
    (ready : (steps u (fullPrefix tls mask fx).length).fault = false)
    (live : (steps u (fullPrefix tls mask fx).length).halted = false)
    (returned : t.fault = false) (running : t.halted = false)
    (abi : t.gpr 5 = (steps u (fullPrefix tls mask fx).length).gpr 5)
    (frame : t.gpr 5 = u.gpr 4 - 120)
    (link : t.rip = (steps u (fullPrefix tls mask fx).length).rip + 5)
    (apart : ∀ i : Nat, i < 8 → 1 ≤ (t.gpr 5 - 8 + BitVec.ofNat 64 i - (t.gpr 14+236)).toNat)
    (post : fetched t (((4,.destination) :: (fullReload mask' fx ++
      [(8,.guardSet false),(2,.jump false false 8)])) ++ exitOps false)) :
    IntelCall u t true false (((4,Op.destination) :: (fullReload mask' fx ++
      [(8,.guardSet false),(2,.jump false false 8)])).length + (exitOps false).length)

structure IntelPath (s t : State) (full intOnly : Bool) (k : Nat)
    (base site dispatcher dst : U64) (bytes : Array U8 80#usize) : Prop where
  ready : s.fault = false
  live : s.halted = false
  opcode : fetch s.mem s.rip 0 = 0xe9
  rel : s.rip + 5 + dword (fetch s.mem s.rip) 1 = base.bv
  built : (if full then thunk.build else thunk.fast) 62#u16 base site dispatcher dst = ok (.Ok bytes)
  image : Loaded s.mem base.bv bytes.to_slice
  spill : full = true → Loaded (Isa.write s.mem (s.gpr 4 - 136) 8 (s.gpr 11)) base.bv bytes.to_slice
  call : IntelCall (steps s (intelStart full)) t full intOnly k

variable {s t : State} {full intOnly : Bool} {k : Nat}
    {base site dispatcher dst : U64} {bytes : Array U8 80#usize}

theorem intel_dispatch_path (h : IntelPath s t full intOnly k base site dispatcher dst bytes) :
    let u := steps s (intelStart full)
    let b := steps t k
    u.rip = dispatcher.bv ∧ u.gpr 11 = site.bv ∧ b.rip = t.gpr 0 ∧
    b.gpr 4 = s.gpr 4 - (if full then 136 else 0) ∧ b.fault = false := by
  have entry :
      let u := steps s (intelStart full)
      u.rip = dispatcher.bv ∧ u.gpr 11 = site.bv ∧
      u.gpr 4 = s.gpr 4 - (if full then 136 else 0) ∧ u.fault = false := by
    cases full
    · obtain ⟨p,x,sp,_,_,f⟩ := intel_fast_entry s base site dispatcher dst bytes
        h.ready h.live h.opcode h.rel h.built h.image
      exact ⟨p,x,by simpa [intelStart] using sp,f⟩
    · obtain ⟨p,x,sp,_,_,f⟩ := intel_full_entry s base site dispatcher dst bytes
        h.ready h.live h.opcode h.rel h.built h.image (h.spill rfl)
      exact ⟨p,x,sp,f⟩
  obtain ⟨p,x,sp,f⟩ := entry
  refine ⟨p,x,?_⟩
  have call := h.call
  generalize steps s (intelStart full) = u at call sp f
  cases call with
  | quick live pre before returned running abi link post after =>
    obtain ⟨_,_,bp,bs,bf⟩ := dispatch_steps u t false _ _ f live pre before returned running abi post after
    exact ⟨bp,bs.trans sp,bf⟩
  | full pre ready live returned running abi frame link apart post =>
    obtain ⟨_,_,bp,bs,bf,_⟩ := full_dispatch_steps u t false _ _ _ _ _ pre ready live
      returned running abi apart post
    rw [← abi,frame,sp] at bs
    exact ⟨bp,by simpa using bs,bf⟩

theorem intel_body_path (h : IntelPath s t full intOnly k base site dispatcher dst bytes)
    (live : (steps t k).halted = false)
    (dest : t.gpr 0 = base.bv + (if full then 116 else 128))
    (tail : fetched (steps t k) (intelTail full)) :
    let u := steps (steps t k) (intelTail full).length
    u.rip = base.bv + 132 ∧ u.gpr 4 = s.gpr 4 ∧ u.fault = false ∧ u.halted = false := by
  obtain ⟨_,_,p,sp,f⟩ := intel_dispatch_path h
  obtain ⟨a,b,_,c,d⟩ := intel_tail_steps _ _ f live tail
  rw [p,dest,BitVec.add_assoc] at a
  rw [sp,BitVec.sub_add_cancel] at b
  exact ⟨by cases full <;> exact a,b,c,d⟩

theorem intel_override_path (h : IntelPath s t full intOnly k base site dispatcher dst bytes)
    (live : (steps t k).halted = false)
    (stub : imageAt (steps t k) (if !full then fast_overrideCode else overrideCode)) :
    let b := steps t k
    let u := steps b (if !full then 2 else 3)
    u.rip = Isa.read b.mem (s.gpr 4) 8 ∧ u.gpr 0 = b.gpr 0 ∧
    u.gpr 4 = s.gpr 4 + 8 ∧ u.fault = false := by
  obtain ⟨_,_,_,sp,f⟩ := intel_dispatch_path h
  obtain ⟨a,b,c,_,_,_,d⟩ := override_steps _ (!full) f live stub
  have eq : (steps t k).gpr 4 + (if !full then 0 else 136) = s.gpr 4 := by
    rw [sp]; cases full <;> simp
  rw [eq] at a b
  exact ⟨a,c,b,d⟩

end inline_hook_core

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM Isa
set_option maxHeartbeats 5000000
set_option maxRecDepth 8192

section Intel
open X86_64 X86Dispatcher

def intelBody (t : State) (k : Nat) (full : Bool) := steps (steps t k) (intelTail full).length

theorem intel_end_to_end {s t : State} {full intOnly : Bool} {k : Nat}
    {base site dispatcher dst : U64} {bytes : Array U8 80#usize}
    (h : IntelPath s t full intOnly k base site dispatcher dst bytes)
    (live : (steps t k).halted = false)
    (dest : t.gpr 0 = base.bv + (if full then 116 else 128))
    (tail : fetched (steps t k) (intelTail full))
    (src : Slice U8) (b e : x86.Block)
    (layout : dst.bv = base.bv + 132)
    (built : x86.relocate src ⟨s.rip⟩ dst b.consumed = ok (.Ok e))
    (checked : validator.x86 src ⟨s.rip⟩ dst b = ok (.Ok ()))
    (load : BlockLoaded (intelBody t k full).mem dst.bv b) :
    let u := intelBody t k full
    let v := steps u 1
    let ins := decode (outputBytes u e 0)
    let next := dst.bv + BitVec.ofNat 64 ins.1
    u.rip = dst.bv ∧ u.gpr 4 = s.gpr 4 ∧
    (match ins.2 with
    | .jump true false d =>
      v.rip = next+d ∧ read v.mem (v.gpr 4) 8 = next ∧ v.gpr 4 = s.gpr 4 - 8
    | .jump false false d => v.rip = next+d
    | .jcc c d => v.rip = if condition u.rflags c then next+d else next
    | .nop => v = {u with rip := next}
    | _ => v = execute u ins.2 next) := by
  obtain ⟨p,sp,f,l⟩ := intel_body_path h live dest tail
  have entry : (intelBody t k full).rip = dst.bv := p.trans layout.symm
  have eq := validated_execution _ _ _ _ _ (intelBody t k full) 0 built checked
    (by simpa using entry) load f l
  rw [entry] at eq
  refine ⟨entry,sp,?_⟩
  generalize decode (outputBytes (intelBody t k full) e 0) = ins at eq ⊢
  obtain ⟨n,op⟩ := ins
  dsimp only at eq ⊢
  rw [eq]
  cases op <;> try rfl
  case jump call indirect d =>
    cases call <;> cases indirect <;> try rfl
    exact ⟨rfl,(call_link _ _ _ _).2,congrArg (fun p => p - 8) sp⟩
  case jcc => simp only [execute]; split <;> rfl

theorem intel_fallthrough (u : State) (pc : U64) (b : x86.Block) (n : Nat)
    (ready : (steps u n).fault = false) (live : (steps u n).halted = false)
    (jump : fetch (steps u n).mem (steps u n).rip 0 = 0xe9)
    (rel : (steps u n).rip + 5 + dword (fetch (steps u n).mem (steps u n).rip) 1 =
      pc.bv + BitVec.ofNat 64 b.consumed.val) :
    steps u (n+1) = {steps u n with rip := pc.bv + BitVec.ofNat 64 b.consumed.val} := by
  rw [append_steps]
  let z : U64 := ⟨pc.bv + BitVec.ofNat 64 b.consumed.val⟩
  exact intel_patch_step _ z ready live jump rel

theorem intel_nops (u : State) (n : Nat) (ready : u.fault = false)
    (live : u.halted = false) (load : fetched u (List.replicate n (1,.nop))) :
    steps u n = {u with rip := u.rip + BitVec.ofNat 64 n} := by
  induction n generalizing u with
  | zero => simp [steps]
  | succ n ih =>
    rw [List.replicate_succ] at load
    obtain ⟨dec,rest⟩ := load
    simp only [step,dec,ready,live,Bool.or_self,Bool.false_eq_true,ite_false,execute] at rest
    rw [steps]
    simp only [step,dec,ready,live,Bool.or_self,Bool.false_eq_true,ite_false,execute]
    rw [ih {u with rip := u.rip + BitVec.ofNat 64 1, fault := false, halted := false} rfl rfl rest]
    simp [Nat.add_comm n 1,BitVec.ofNat_add,BitVec.add_assoc]
end Intel

section Arm
open AArch64 AArch64Dispatcher

def armBody (t : State) (full intOnly : Bool) (branch : Word) :=
  steps (armAfter t full intOnly) (armTail full branch).length

theorem arm_end_to_end {s t : State} {full intOnly : Bool}
    {pc base site dispatcher dst : U64} {w : U32} {bytes : Array U8 80#usize} {bl : Word}
    (h : ArmPath s t full intOnly pc base site dispatcher dst w bytes bl)
    (branch : Word) (dest : t.x 0 = base.bv + 64)
    (op : decode branch = .branch false)
    (rel : target branch (base.bv + 64 + if full then 12 else 4) = dst.bv)
    (tail : fetched (armAfter t full intOnly) (armTail full branch))
    (old new : U32) (built : aarch64.relocate old pc dst = ok (.Ok new))
    (load : Isa.read (armBody t full intOnly branch).mem dst.bv 4 = new.bv) :
    let u := armBody t full intOnly branch
    let v := steps u 1
    let original := step {u with pc := pc.bv} old.bv
    u.pc = dst.bv ∧ u.sp = s.sp ∧
    (old &&& 2080374784#u32 = 335544320#u32 →
      original.pc = pc.bv + Relocation.branchOffset old.bv 26 0 ∧
      v = if old.bv.getLsbD 31 then put original 30 (dst.bv+4) else original) ∧
    (aarch64.target old pc = ok .None → v = step u old.bv) ∧
    (∀ c, aarch64.class old = ok (.Some (16777184#u32,5#u32,19#u32,2#u32)) →
      old &&& 520093696#u32 ≠ 268435456#u32 → is19 old.bv →
      decode19 (old.bv &&& 0xff00001f) = .cc c →
      v.pc = if cond u.nzcv c then pc.bv + Relocation.branchOffset old.bv 19 5 else dst.bv+4) := by
  obtain ⟨p,sp,_,f⟩ := arm_body_path h branch dest op rel tail
  let u := armBody t full intOnly branch
  have pu : u.pc = dst.bv := p
  have one : steps u 1 = step {u with pc := dst.bv} new.bv := by
    rw [steps,steps,pu,load,← pu]
  refine ⟨p,sp,fun kind => ?_,fun plain => ?_,fun c kind na group cc => ?_⟩
  · rw [one]
    exact relocated_branch_step _ _ _ _ u f kind built
  · rw [one,(arm_relocation _ _ _ _ built).2.2 plain |>.2,← pu]
  · rw [one,(step19 _ _ _ _ u kind na group built f).2,cc]
    simp only [execute]
    split <;> rfl

theorem arm_fallthrough (u : State) (pc dst resume tail : U64) (word : U32)
    (next : resume.bv = pc.bv + 4) (layout : tail.bv = dst.bv + 4)
    (ready : (steps u 1).fault = false) (falls : (steps u 1).pc = dst.bv + 4)
    (rel : aarch64.branch tail resume = ok (.Ok word))
    (fetch : Isa.read (steps u 1).mem tail.bv 4 = word.bv) :
    steps u 2 = {steps u 1 with pc := pc.bv + 4} := by
  have eq := extracted_continuation (steps u 1) tail resume word ready rel
  rw [← falls.trans layout.symm] at eq
  change step (steps u 1) (Isa.read (steps u 1).mem (steps u 1).pc 4) = _
  rw [falls,← layout,fetch,← next]
  exact eq

theorem arm_nops (u : State) (n : Nat) (ready : u.fault = false)
    (load : fetched u (List.replicate n 0xd503201f)) :
    steps u n = {u with pc := u.pc + BitVec.ofNat 64 (4*n)} := by
  induction n generalizing u with
  | zero => simp [steps]
  | succ n ih =>
    rw [List.replicate_succ] at load
    obtain ⟨hw,rest⟩ := load
    have nop : step u 0xd503201f = {u with pc := u.pc+4} := by
      rw [step,ite_eq_right (by simp [ready]),show decode 0xd503201f = .hint by decide +kernel]
      rfl
    rw [nop] at rest
    rw [steps,hw,nop,ih {u with pc := u.pc+4} ready rest]
    simp [Nat.mul_succ,BitVec.ofNat_add,BitVec.add_assoc,BitVec.add_comm]
end Arm
end inline_hook_core

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM Isa

-- A five-byte patch can cover the first five single-byte NOPs. Execution
-- of the other eleven takes place in the original image.
set_option maxHeartbeats 4000000
theorem intel_probe16 (u : X86_64.State) (pc : U64)
    (ready : u.fault = false) (live : u.halted = false)
    (front : X86Dispatcher.fetched u (List.replicate 5 (1,.nop)))
    (jump : fetch u.mem (u.rip + 5) 0 = 0xe9)
    (rel : u.rip + 5 + 5 + X86_64.dword (fetch u.mem (u.rip+5)) 1 = pc.bv + 5)
    (rest : X86Dispatcher.fetched {u with rip := pc.bv+5} (List.replicate 11 (1,.nop))) :
    X86_64.steps u 17 = {u with rip := pc.bv + 16} := by
  have a := intel_nops u 5 ready live front
  let next : U64 := ⟨(pc.bv : Addr) + (5 : Addr)⟩
  have b := intel_patch_step {u with rip := u.rip + 5} next ready live jump rel
  have c := intel_nops {u with rip := pc.bv + 5} 11 ready live rest
  rw [show 17 = 5 + 12 by rfl,X86Dispatcher.append_steps,a,X86_64.steps]
  erw [b,c]
  simp [BitVec.add_assoc]

-- A64 patches one four-byte instruction. The three trailing hints stay in place.
theorem arm_probe16 (u : AArch64.State) (pc dst tail resume : U64) (z w : U32)
    (start : u.pc = dst.bv) (ready : u.fault = false)
    (built : aarch64.relocate 3573751839#u32 pc dst = ok (.Ok z))
    (load : Isa.read u.mem dst.bv 4 = z.bv)
    (next : resume.bv = pc.bv + 4) (layout : tail.bv = dst.bv + 4)
    (rel : aarch64.branch tail resume = ok (.Ok w))
    (fetch : Isa.read u.mem tail.bv 4 = w.bv)
    (rest : AArch64Dispatcher.fetched {u with pc := pc.bv+4} (List.replicate 3 0xd503201f)) :
    AArch64.steps u 5 = {u with pc := pc.bv + 16} := by
  have plain : aarch64.target 3573751839#u32 pc = ok .None := by
    simp [aarch64.target,aarch64.class,lift,core.option.Option.map]
  have same := ((arm_relocation _ _ _ _ built).2.2 plain).2
  have d : AArch64.decode (3573751839#u32).bv = .hint := by decide +kernel
  have a : AArch64.steps u 1 = {u with pc := dst.bv+4} := by
    rw [AArch64.steps,AArch64.steps,start,load,same,AArch64.step,d,
      ite_eq_right (by simp [ready])]
    simp [AArch64.execute,start]
  have b := arm_fallthrough u pc dst resume tail w next layout (by rw [a]; exact ready)
    (by rw [a]) rel (by rw [a]; exact fetch)
  have c := arm_nops {u with pc := pc.bv + 4} 3 ready rest
  change AArch64.steps (AArch64.steps u 2) 3 = _
  rw [b,a,c]
  simp [BitVec.add_assoc]
end inline_hook_core

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM Isa
set_option maxHeartbeats 4000000

section Arm
open AArch64 AArch64Dispatcher

def armSequential : Op → Bool
  | .pair .. | .single .. | .adjust .. | .mov .. | .moveWide .. | .fromSP .. | .sys ..
  | .tlsLoad .. | .tlsAdd | .hint | .pac => true
  | _ => false

def withPC (s : State) (p : Addr) := {s with pc := p}

def ArmEffect (u v o : State) (b d : Addr) :=
  v.pc = b ∧ v.fault = u.fault ∧ withPC v d = o

private theorem plain_arm_effect (u : State) (a b c d : Addr) (op : Op)
    (ok : armSequential op) :
    ArmEffect u (execute u op a b) (execute (withPC u (d-4)) op c d) b d := by
  cases op
  case branch | cc | cb | tb | address | literal | indirect | invalid => cases ok
  case pair l v a b o => cases l <;> cases v <;> exact ⟨rfl,rfl,rfl⟩
  case single l w a o => cases l <;> cases w <;> exact ⟨rfl,rfl,rfl⟩
  case sys l code r =>
    cases l
    · simp only [ArmEffect,withPC,execute,Bool.false_eq_true,ite_false]
      split <;> exact ⟨rfl,rfl,rfl⟩
    · exact ⟨rfl,rfl,rfl⟩
  all_goals exact ⟨rfl,rfl,rfl⟩

theorem arm_resume {s t : State} {full intOnly : Bool}
    {pc base site dispatcher dst : U64} {w : U32} {bytes : Array U8 80#usize} {bl : Word}
    (h : ArmPath s t full intOnly pc base site dispatcher dst w bytes bl)
    (branch : Word) (dest : t.x 0 = base.bv + 64)
    (op : decode branch = .branch false)
    (rel : target branch (base.bv + 64 + if full then 12 else 4) = dst.bv)
    (tail : fetched (armAfter t full intOnly) (armTail full branch))
    (old new : U32) (built : aarch64.relocate old pc dst = ok (.Ok new))
    (load : Isa.read (armBody t full intOnly branch).mem dst.bv 4 = new.bv)
    (plain : aarch64.target old pc = ok .None) (linear : armSequential (decode old.bv))
    (resume atTail : U64) (j : U32)
    (next : resume.bv = pc.bv + 4) (layout : atTail.bv = dst.bv + 4)
    (jump : aarch64.branch atTail resume = ok (.Ok j))
    (image : Isa.read (steps (armBody t full intOnly branch) 1).mem atTail.bv 4 = j.bv) :
    let u := armBody t full intOnly branch
    u.pc = dst.bv ∧ u.sp = s.sp ∧ (steps u 2).pc = pc.bv+4 ∧
    steps u 2 = step {u with pc := pc.bv} old.bv := by
  obtain ⟨p,sp,_,f⟩ := arm_body_path h branch dest op rel tail
  let u := armBody t full intOnly branch
  have pu : u.pc = dst.bv := p
  have fu : u.fault = false := f
  have copy : steps u 1 = execute u (decode old.bv) (target old.bv u.pc) (u.pc+4) := by
    rw [steps,steps,pu,load,((arm_relocation _ _ _ _ built).2.2 plain).2,← pu,
      step,ite_eq_right (by simp [fu])]
  obtain ⟨advance,safe,eq⟩ := plain_arm_effect u (target old.bv u.pc) (u.pc+4)
    (target old.bv pc.bv) (pc.bv+4) _ linear
  have jmp := arm_fallthrough u pc dst resume atTail j next layout
    (by rw [copy,safe,fu]) (by rw [copy,advance,pu]) jump image
  refine ⟨pu,sp,by rw [jmp],?_⟩
  rw [jmp,copy]
  change withPC (execute u (decode old.bv) (target old.bv u.pc) (u.pc+4)) (pc.bv+4) = _
  rw [eq,step]
  simp only [withPC,BitVec.add_sub_cancel,fu]
  simp [u] at fu ⊢
  simp [fu]
theorem arm_probe_path {s t : State} {full intOnly : Bool}
    {pc base site dispatcher dst : U64} {w : U32} {bytes : Array U8 80#usize} {bl : Word}
    (h : ArmPath s t full intOnly pc base site dispatcher dst w bytes bl)
    (branch : Word) (dest : t.x 0 = base.bv + 64)
    (op : decode branch = .branch false)
    (rel : target branch (base.bv + 64 + if full then 12 else 4) = dst.bv)
    (tail : fetched (armAfter t full intOnly) (armTail full branch))
    (z j : U32) (resume atTail : U64)
    (built : aarch64.relocate 3573751839#u32 pc dst = ok (.Ok z))
    (load : Isa.read (armBody t full intOnly branch).mem dst.bv 4 = z.bv)
    (next : resume.bv = pc.bv + 4) (layout : atTail.bv = dst.bv + 4)
    (jump : aarch64.branch atTail resume = ok (.Ok j))
    (image : Isa.read (armBody t full intOnly branch).mem atTail.bv 4 = j.bv)
    (rest : fetched {armBody t full intOnly branch with pc := pc.bv+4}
      (List.replicate 3 0xd503201f)) :
    let u := armBody t full intOnly branch
    u.pc = dst.bv ∧ u.sp = s.sp ∧ steps u 5 = {u with pc := pc.bv + 16} := by
  obtain ⟨p,sp,_,f⟩ := arm_body_path h branch dest op rel tail
  exact ⟨p,sp,arm_probe16 _ pc dst atTail resume z j p f built load next layout jump image rest⟩

theorem arm_conditional_path {s t : State} {full intOnly : Bool}
    {pc base site dispatcher dst : U64} {w : U32} {bytes : Array U8 80#usize} {bl : Word}
    (h : ArmPath s t full intOnly pc base site dispatcher dst w bytes bl)
    (branch : Word) (dest : t.x 0 = base.bv + 64)
    (op : decode branch = .branch false)
    (rel : target branch (base.bv + 64 + if full then 12 else 4) = dst.bv)
    (tail : fetched (armAfter t full intOnly) (armTail full branch))
    (old new : U32) (built : aarch64.relocate old pc dst = ok (.Ok new))
    (load : Isa.read (armBody t full intOnly branch).mem dst.bv 4 = new.bv)
    (c : Nat) (kind : aarch64.class old = ok (.Some (16777184#u32,5#u32,19#u32,2#u32)))
    (na : old &&& 520093696#u32 ≠ 268435456#u32) (group : is19 old.bv)
    (cc : decode19 (old.bv &&& 0xff00001f) = .cc c)
    (resume atTail : U64) (j : U32)
    (next : resume.bv = pc.bv + 4) (layout : atTail.bv = dst.bv + 4)
    (jump : aarch64.branch atTail resume = ok (.Ok j))
    (image : Isa.read (armBody t full intOnly branch).mem atTail.bv 4 = j.bv) :
    let u := armBody t full intOnly branch
    u.pc = dst.bv ∧ u.sp = s.sp ∧
    steps u (if cond u.nzcv c then 1 else 2) = step {u with pc := pc.bv} old.bv := by
  obtain ⟨p,sp,_,f⟩ := arm_body_path h branch dest op rel tail
  let u := armBody t full intOnly branch
  have pu : u.pc = dst.bv := p
  obtain ⟨orig,out⟩ := step19 _ _ _ _ u kind na group built f
  rw [cc] at orig out
  have one : steps u 1 = step {u with pc := dst.bv} new.bv := by
    rw [steps,steps,pu,load,← pu]
  refine ⟨pu,sp,?_⟩
  change steps u (if cond u.nzcv c then 1 else 2) = step {u with pc := pc.bv} old.bv
  rw [orig]
  split
  · rename_i taken
    rw [one,out]
    simp [execute,taken]
  · rename_i skip
    have fall : steps u 1 = {u with pc := dst.bv + 4} := by rw [one,out]; simp [execute,skip]
    rw [arm_fallthrough u pc dst resume atTail j next layout
      (by rw [fall]; exact f) (by rw [fall]) jump (by rw [fall]; exact image),fall]
    simp [execute,skip]

end Arm
end inline_hook_core

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM Isa
set_option maxHeartbeats 4000000
set_option maxRecDepth 8192

section Intel
open X86_64 X86Dispatcher

variable {s t : State} {full intOnly : Bool} {k : Nat}
    {base site dispatcher dst : U64} {bytes : Array U8 80#usize}

theorem intel_resume
    (h : IntelPath s t full intOnly k base site dispatcher dst bytes)
    (live : (steps t k).halted = false)
    (dest : t.gpr 0 = base.bv + (if full then 116 else 128))
    (tail : fetched (steps t k) (intelTail full))
    (src : Slice U8) (b e : x86.Block) (fuel : Nat)
    (layout : dst.bv = base.bv + 132)
    (built : x86.relocate src ⟨s.rip⟩ dst b.consumed = ok (.Ok e))
    (checked : validator.x86 src ⟨s.rip⟩ dst b = ok (.Ok ()))
    (trace : Straight src ⟨s.rip⟩ dst b e (intelBody t k full) 0 0 fuel)
    (jump : fetch (steps (intelBody t k full) fuel).mem (dst.bv + BitVec.ofNat 64 b.len.val) 0 = 0xe9)
    (rel : let p := dst.bv + BitVec.ofNat 64 b.len.val
           p + 5 + dword (fetch (steps (intelBody t k full) fuel).mem p) 1 =
             s.rip + BitVec.ofNat 64 b.consumed.val) :
    let u := intelBody t k full
    u.rip = dst.bv ∧ u.gpr 4 = s.gpr 4 ∧
    (steps u (fuel+1)).rip = s.rip + BitVec.ofNat 64 b.consumed.val ∧
    steps u (fuel+1) = sourceRun src ⟨s.rip⟩ u 0 fuel := by
  obtain ⟨p,sp,f,l⟩ := intel_body_path h live dest tail
  have entry : (intelBody t k full).rip = dst.bv := p.trans layout.symm
  obtain ⟨eq,pc,safe,running⟩ := straight_steps src ⟨s.rip⟩ dst b e (intelBody t k full)
    0 0 fuel built checked (by simpa using entry) f l trace
  have endPC := congrArg State.rip eq
  have jmp := intel_fallthrough _ ⟨s.rip⟩ b fuel safe running
    (by rw [endPC]; exact jump) (by rw [endPC]; exact rel)
  refine ⟨entry,sp,by rw [jmp],?_⟩
  rw [jmp,eq,← pc]
  rfl
theorem intel_probe_path
    (h : IntelPath s t full intOnly k base site dispatcher dst bytes)
    (live : (steps t k).halted = false)
    (dest : t.gpr 0 = base.bv + (if full then 116 else 128))
    (tail : fetched (steps t k) (intelTail full))
    (front : fetched (intelBody t k full) (List.replicate 5 (1,.nop)))
    (jump : fetch (intelBody t k full).mem ((intelBody t k full).rip+5) 0 = 0xe9)
    (rel : let u := intelBody t k full
           u.rip + 5 + 5 + dword (fetch u.mem (u.rip+5)) 1 = s.rip + 5)
    (rest : fetched {intelBody t k full with rip := s.rip+5} (List.replicate 11 (1,.nop))) :
    let u := intelBody t k full
    u.rip = base.bv + 132 ∧ u.gpr 4 = s.gpr 4 ∧ steps u 17 = {u with rip := s.rip + 16} := by
  obtain ⟨p,sp,f,l⟩ := intel_body_path h live dest tail
  exact ⟨p,sp,intel_probe16 _ ⟨s.rip⟩ f l front jump rel rest⟩

theorem intel_transfer_path
    (h : IntelPath s t full intOnly k base site dispatcher dst bytes)
    (live : (steps t k).halted = false)
    (dest : t.gpr 0 = base.bv + (if full then 116 else 128))
    (tail : fetched (steps t k) (intelTail full))
    (src : Slice U8) (b e : x86.Block) (n m : Nat) (link : Bool) (d : Addr)
    (layout : dst.bv = base.bv + 132)
    (built : x86.relocate src ⟨s.rip⟩ dst b.consumed = ok (.Ok e))
    (checked : validator.x86 src ⟨s.rip⟩ dst b = ok (.Ok ()))
    (load : BlockLoaded (intelBody t k full).mem dst.bv b)
    (source : decode (sourceBytes src 0) = (n,.jump link false d))
    (pair : decode (outputBytes (intelBody t k full) e 0) =
      (m,rebaseOp (s.rip + BitVec.ofNat 64 n) (dst.bv + BitVec.ofNat 64 m) id (.jump link false d))) :
    let u := intelBody t k full
    let v := steps u 1
    let a := s.rip + BitVec.ofNat 64 n
    let z := dst.bv + BitVec.ofNat 64 m
    u.rip = dst.bv ∧ u.gpr 4 = s.gpr 4 ∧ v.rip = a+d ∧
    (link = true → v.gpr 4 = s.gpr 4-8 ∧ read v.mem (v.gpr 4) 8 = z ∧
      read (execute u (.jump true false d) a).mem (s.gpr 4-8) 8 = a) := by
  obtain ⟨p,sp,f,l⟩ := intel_body_path h live dest tail
  have entry : (intelBody t k full).rip = dst.bv := p.trans layout.symm
  have stack : (intelBody t k full).gpr 4 = s.gpr 4 := sp
  have eq := paired_execution src ⟨s.rip⟩ dst b e (intelBody t k full) 0 0 n m
    (.jump link false d) id built checked (by simpa using entry) load f l source
    (by rw [entry,Nat.zero_add]; exact pair)
  refine ⟨entry,stack,?_⟩
  cases link
  · simp only [source,Nat.zero_add] at eq
    exact ⟨congrArg State.rip eq,fun impossible => by cases impossible⟩
  · simp only [source,entry,Nat.zero_add] at eq
    obtain ⟨target,regs,_,pushed,_⟩ := eq
    refine ⟨target,fun _ => ⟨?_,pushed,?_⟩⟩
    · rw [regs,← stack]; rfl
    · rw [← stack]; exact (call_link _ _ _ _).2

end Intel
end inline_hook_core
