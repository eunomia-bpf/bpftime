import InlineHookCore.Verification.WeakMemory
import InlineHookCore.Verification.Registry
import InlineHookCore.Verification.Pages
import InlineHookCore.Verification.Landing
import InlineHookCore.Isa.EndToEnd
import InlineHookCore.Isa.PublicIsaRefinement

namespace Installation
open Isa
-- Projection onto pre-existing host code or data. Fresh allocations, the
-- out-parameter and permissions are separate from this byte projection.
structure Window where
  start : Addr
  len : Nat
  bytes : BitVec (len * 8)
  fits : start.toNat + len ≤ 2^64

inductive Outcome where
  | rejected
  | installed (w : Window)
  | recovery (w : Window)

def applyTo (m : Memory) : Outcome → Memory
  | .rejected => m
  | .installed w | .recovery w => write m w.start w.len w.bytes

theorem footprint (m : Memory) (w : Window) (x : Addr)
    (outside : x.toNat < w.start.toNat ∨ w.start.toNat+w.len ≤ x.toNat) :
    applyTo m (.installed w) x = m x ∧ applyTo m (.recovery w) x = m x := by
  have fit := w.fits
  have a := w.start.isLt
  have b := x.isLt
  have h : w.len ≤ (x-w.start).toNat := by
    rw [BitVec.toNat_sub]
    omega
  exact ⟨unchanged _ _ _ _ _ h,unchanged _ _ _ _ _ h⟩

-- A negative result after the commit point cannot be classified as rejection.
def finish (plan : Option Window) (writable restored : Bool) : Outcome :=
  match plan with
  | none => .rejected
  | some w => if writable then (if restored then .installed w else .recovery w) else .rejected

theorem rejected (m : Memory) (plan : Option Window) (writable restored : Bool)
    (failed : plan = none ∨ writable = false) :
    applyTo m (finish plan writable restored) = m := by
  rcases failed with h | h
  · subst plan; rfl
  · subst writable; cases plan <;> rfl

-- Fresh trampoline mappings only. Live target pages can require RWX.
inductive Action where
  | allocate | fill | seal | fetch | unmap
structure Page where
  w : Bool := false
  x : Bool := false
  bytes : Memory
def change (data : Memory) (p : Page) : Action → Page
  | .allocate => ⟨true,false,p.bytes⟩
  | .fill => if p.w then {p with bytes := data} else p
  | .seal => ⟨false,true,p.bytes⟩
  | .fetch => p
  | .unmap => ⟨false,false,p.bytes⟩

theorem wx (m data : Memory) (ops : List Action) :
    let p := ops.foldl (change data) ⟨false,false,m⟩
    p.x = true → p.w = false ∧ change data p .fill = p := by
  have safe (p : Page) (h : p.x = true → p.w = false) :
      let q := ops.foldl (change data) p
      q.x = true → q.w = false := by
    induction ops generalizing p with
    | nil => exact h
    | cons op ops ih =>
      apply ih
      cases op <;> simp [change] <;> try exact h
      split <;> exact h
  intro p x
  have w : p.w = false := safe _ (by simp) x
  exact ⟨w,by simp [change,w]⟩

def allowed (shadow : Bool) (cb : Retention.Callback) := !shadow || cb.isNone
theorem shadow_stack (cb : Nat) : allowed true (some cb) = false := rfl
end Installation

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

theorem duplicate_refused (r : registry.Registry) (t g k : Usize) (e : registry.Entry)
    (bound : k.val < 64) (occupied : Array.index_usize r.slots k = ok e)
    (conflict : registry.conflicts e t g = ok true) (idx id : Usize) :
    registry.Registry.plan r t g ≠ ok (.Ok (idx,id)) := by
  intro success
  have h := (plan_sound _ _ _ _ _ success).2.2 k e bound occupied
  rw [conflict] at h
  simp at h

open Isa X86_64

-- Includes the complete non-control, non-RIP sequential class of the
-- interpreter. Equal raw windows do not imply membership in this class.
def plainCopy (op : Op) : Bool :=
  match op with
  | .rip .. => false
  | _ => sequential op

theorem verbatim (s : State) (dst : Addr) (b : Bytes) (n : Nat) (op : Op)
    (decodeOK : decode b = (n,op)) (plain : plainCopy op)
    (ready : s.halted = false) (safe : s.fault = false) :
    let t := step s b
    step {s with rip := dst} b = {t with rip := dst + BitVec.ofNat 64 n} ∧
      t.rip = s.rip + BitVec.ofNat 64 n := by
  have linear : sequential op := by
    cases op <;> first | exact plain | cases plain
  let a := s.rip + BitVec.ofNat 64 n
  let z := dst + BitVec.ofNat 64 n
  have same : rebaseOp a z id op = op := by
    cases op <;> first | rfl | cases plain
  have h := sequential_effect (withIP s dst) s.rip a z op id linear
  rw [same] at h
  have running : (s.halted || s.fault) = false := by simp [ready,safe]
  simp only [step,decodeOK,running,Bool.false_eq_true,ite_false]
  exact ⟨h.1,h.2.2.2⟩

-- FF D0 uses no explicit PC-relative operand but the pushed link is observable.
theorem copied_call_differs (s : State) (a z : Addr) (different : a ≠ z) :
    (execute s (.indirectReg true 0) a).mem ≠ (execute s (.indirectReg true 0) z).mem := by
  intro eq
  have h := congrArg (fun m => Isa.read m (s.gpr 4 - 8) 8) eq
  simp only [execute,ite_true,push,put,Isa.roundtrip] at h
  exact different h

end inline_hook_core

open inline_hook_core
-- Each field retains the complete quantified statement, including all
-- execution, mapping, initial-state and callback premises.
structure NonDestruction : Prop where
  rejected : type_of% Installation.rejected
  footprint : type_of% Installation.footprint
  wx : type_of% Installation.wx
  pages : type_of% minimal_pages
  intelPlan : type_of% intel_backup
  armPlan : type_of% arm_backup
  liveWindow : type_of% x86_live
  pad : type_of% hotpatch_shape
  landing : type_of% landing_selection
  shadow : type_of% Installation.shadow_stack
  entryOnly : type_of% Retention.entry_only
  intelResume : type_of% (@intel_resume)
  armResume : type_of% (@arm_resume)
  intelFrame : type_of% X86Dispatcher.frame_round_trip
  armFrame : type_of% AArch64Dispatcher.frame_round_trip
  intelFast : type_of% X86Dispatcher.quick_preservation
  armFast : type_of% AArch64Dispatcher.quick_preservation
  intelAlignment : type_of% X86Dispatcher.call_alignment
  armAlignment : type_of% AArch64Dispatcher.call_alignment
  publication : type_of% (@WeakMemory.publication)
  armOrder : type_of% (@WeakMemory.arm_publication)
  callbacks : type_of% (@WeakMemory.switch_value)
  live : type_of% (@WeakMemory.live_target)
  maintained : type_of% (@WeakMemory.maintained_target)
  observed : type_of% (@WeakMemory.observed_return)
  atomicCount : type_of% (@WeakMemory.adjacent)
  copy : type_of% verbatim
  drain : type_of% WeakMemory.drain
  overflow : type_of% WeakMemory.overflow_safe
  signal : type_of% (@WeakMemory.nested)
  fork : type_of% Interleaving.clone_commutes
  reclaim : type_of% reclaim_iff
  duplicate : type_of% duplicate_refused
  registryHistory : type_of% (@history_rejection)
  corrupt : type_of% corruption_rejected
  xstep : type_of% PublicIsa.Intel.step_agrees
  xarith : type_of% PublicIsa.Intel.arithmetic
  xscalar : type_of% PublicIsa.Intel.scalar
  xrip : type_of% PublicIsa.Intel.rip
  xbranch : type_of% PublicIsa.Intel.transfer
  xindirect : type_of% PublicIsa.Intel.indirect
  xripControl : type_of% PublicIsa.Intel.ripTransfer
  xstackStep : type_of% PublicIsa.Intel.stack_sub_step
  xindirectStep : type_of% PublicIsa.Intel.indirect_step
  xret : type_of% PublicIsa.Intel.ret
  xcc : type_of% PublicIsa.Intel.jcc
  astep : type_of% PublicIsa.Arm.step_agrees
  abranchStep : type_of% PublicIsa.Arm.branch_step
  abranch : type_of% PublicIsa.Arm.branch
  acc : type_of% PublicIsa.Arm.bcond
  aret : type_of% PublicIsa.Arm.ret
  anop : type_of% PublicIsa.Arm.nop
  aaddress : type_of% PublicIsa.Arm.address
  amove : type_of% PublicIsa.Arm.mov
  awide : type_of% PublicIsa.Arm.moveWide
  astack : type_of% PublicIsa.Arm.stack
  asingle : type_of% PublicIsa.Arm.single
  apair : type_of% PublicIsa.Arm.pair

theorem universal_non_destruction : NonDestruction where
  rejected := Installation.rejected
  footprint := Installation.footprint
  wx := Installation.wx
  pages := minimal_pages
  intelPlan := intel_backup
  armPlan := arm_backup
  liveWindow := x86_live
  pad := hotpatch_shape
  landing := landing_selection
  shadow := Installation.shadow_stack
  entryOnly := Retention.entry_only
  intelResume := (@intel_resume)
  armResume := (@arm_resume)
  intelFrame := X86Dispatcher.frame_round_trip
  armFrame := AArch64Dispatcher.frame_round_trip
  intelFast := X86Dispatcher.quick_preservation
  armFast := AArch64Dispatcher.quick_preservation
  intelAlignment := X86Dispatcher.call_alignment
  armAlignment := AArch64Dispatcher.call_alignment
  publication := (@WeakMemory.publication)
  armOrder := (@WeakMemory.arm_publication)
  callbacks := (@WeakMemory.switch_value)
  live := (@WeakMemory.live_target)
  maintained := (@WeakMemory.maintained_target)
  observed := (@WeakMemory.observed_return)
  atomicCount := (@WeakMemory.adjacent)
  copy := verbatim
  drain := WeakMemory.drain
  overflow := WeakMemory.overflow_safe
  signal := (@WeakMemory.nested)
  fork := Interleaving.clone_commutes
  reclaim := reclaim_iff
  duplicate := duplicate_refused
  registryHistory := (@history_rejection)
  corrupt := corruption_rejected
  xstep := PublicIsa.Intel.step_agrees
  xarith := PublicIsa.Intel.arithmetic
  xscalar := PublicIsa.Intel.scalar
  xrip := PublicIsa.Intel.rip
  xbranch := PublicIsa.Intel.transfer
  xindirect := PublicIsa.Intel.indirect
  xripControl := PublicIsa.Intel.ripTransfer
  xstackStep := PublicIsa.Intel.stack_sub_step
  xindirectStep := PublicIsa.Intel.indirect_step
  xret := PublicIsa.Intel.ret
  xcc := PublicIsa.Intel.jcc
  astep := PublicIsa.Arm.step_agrees
  abranchStep := PublicIsa.Arm.branch_step
  abranch := PublicIsa.Arm.branch
  acc := PublicIsa.Arm.bcond
  aret := PublicIsa.Arm.ret
  anop := PublicIsa.Arm.nop
  aaddress := PublicIsa.Arm.address
  amove := PublicIsa.Arm.mov
  awide := PublicIsa.Arm.moveWide
  astack := PublicIsa.Arm.stack
  asingle := PublicIsa.Arm.single
  apair := PublicIsa.Arm.pair
