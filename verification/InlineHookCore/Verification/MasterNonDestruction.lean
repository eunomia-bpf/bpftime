import InlineHookCore.Verification.Probes
import InlineHookCore.Verification.Boundary
import InlineHookCore.Verification.WeakMemory
import InlineHookCore.Verification.Registry
import InlineHookCore.Verification.Pages
import InlineHookCore.Verification.Landing
import InlineHookCore.Isa.EndToEnd
import InlineHookCore.Isa.PublicIsaRefinement

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

theorem duplicate_refused (r : registry.Registry) (t g k : Usize) (e : registry.Entry)
    (bound : k.val < 1024) (occupied : Array.index_usize r.slots k = ok e)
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

open inline_hook_core CoreModels Aeneas Isa WeakMemory
open Aeneas.Std hiding namespace core alloc
open RustM

namespace Installation

def Exact (m m' : Memory) (w : PatchWindow) (data : BitVec (w.len * 8)) :=
  Isa.read m' w.start w.len = data ∧
  ∀ x : Addr, x.toNat < w.start.toNat ∨ w.start.toNat+w.len ≤ x.toNat → m' x = m x

theorem footprint (m : Memory) (w : PatchWindow) (data : BitVec (w.len * 8)) :
    Exact m (Isa.write m w.start w.len data) w data := by
  have fit := w.fits
  refine ⟨read_after_write _ _ _ _ (by omega),?_⟩
  intro x outside
  apply unchanged
  have a := w.start.isLt
  have b := x.isLt
  rw [BitVec.toNat_sub]
  omega

def Permissions (h : Hook) (restore : Bool) :=
  abi.RW &&& 4#usize = 0#usize ∧ abi.RX &&& 2#usize = 0#usize ∧
  (h.got = 0#usize → abi.text_write h.plan.live restore =
    ok (if h.plan.live then 7#usize else 3#usize))

theorem permissions (h : Hook) (restore : Bool) : Permissions h restore := by
  obtain ⟨a,b,c⟩ := text_wx h.plan.live restore
  exact ⟨b,c,fun _ => a⟩

theorem shadow_gate {sys : SystemAssumptions} {h cb} (check : Allowed sys h cb) :
    sys.shadow h.id.val → cb = 0 := by
  intro active
  rcases check with off|accepted
  · exact off
  obtain ⟨rc,bit⟩ := sys.kernel _ active
  rw [rc,shadow_status _ bit] at accepted
  simp at accepted

theorem window_bound {sys : SystemAssumptions} {h : Hook} (build : Built sys h) : h.window.len ≤ 32 := by
  cases build with
  | intel _ _ _ _ _ _ _ emit _ len _ _ => rw [len]; exact (intel_backup _ _ _ _ _ _ _ _ emit).1
  | arm _ _ _ _ _ _ emit _ len _ => rw [len,(arm_backup _ _ _ _ _ _ _ emit).1]; decide
  | slot _ _ len => rw [len]; decide

-- Both architectures need exclusion and a masked writer for the fallback.
def LiveSafe (sys : SystemAssumptions) (h : Hook) :=
  h.got = 0#usize → h.plan.live = true → h.quiescentLive = true →
    (h.singleThread = true ∨ h.allParked = true) ∧ h.signalsMasked = true ∧
    CompleteSnapshot sys h ∧
    (∀ t, sys.liveThread h.id.val t → t ≠ 0 →
      ∃ pc, (t,pc) ∈ h.savedPCs ∧ sys.parkedPC h.id.val t = some pc ∧
        (pc.val < h.window.start.toNat ∨ h.window.start.toNat + h.window.len ≤ pc.val)) ∧
    sys.noForeignExecutor h ∧ sys.noSuspendedPatchPC h

theorem live_safe {sys : SystemAssumptions} {h : Hook} (build : Built sys h)
    (quietCaller : h.quiescentLive = true → sys.noForeignExecutor h ∧ sys.noSuspendedPatchPC h) :
    LiveSafe sys h := by
  intro text live quiet
  have checked : QuietWindow sys h := by
    cases build with
    | intel _ _ _ _ _ _ _ _ _ _ q _ => exact q
    | arm _ _ _ _ _ _ _ _ _ q => exact q
    | slot nonzero _ _ => exact False.elim (nonzero text)
  obtain ⟨gate, snapshot, pcs⟩ := checked quiet
  have accepted := (live_quiescence _ _ _).mp gate
  simp [live] at accepted
  refine ⟨accepted.1, accepted.2, snapshot, ?_, quietCaller quiet⟩
  intro t alive sibling
  obtain ⟨_,_,_,coverage,saved⟩ := snapshot
  obtain ⟨⟨tid,pc⟩, mem, eq⟩ := List.mem_map.mp ((coverage t).mpr ⟨alive,sibling⟩)
  change tid = t at eq
  subst tid
  refine ⟨pc, mem, saved t pc mem, ?_⟩
  obtain ⟨lo,hi,start,stop,outside⟩ := pcs t pc mem
  simpa [start,stop] using (pc_outside _ _ _).mp outside

-- The actual emitted atomic window contains one decoded instruction and fits
-- a qword. Its containing store preserves every neighboring byte.
def AtomicSafe (h : Hook) :=
  h.arm = false → h.got = 0#usize → h.plan.live = true →
  h.plan.hotpatch = false → h.quiescentLive = false →
  ∃ atPC : Usize, h.window.start.toNat = atPC.val ∧
  5 ≤ h.window.len ∧ h.window.len ≤ 8 ∧
  (atPC &&& 7#usize).val + h.window.len ≤ 8 ∧
  (∃ src skip input i, patch.landing src = ok (.Ok skip) ∧
    window src skip 28#usize = ok (.Ok input) ∧ x86.decode input = ok (.Ok i) ∧
    i.len.val = h.window.len) ∧
  ∀ (orig out : U64) (rel : U32) (shift len : Usize),
    shift = atPC &&& 7#usize → len.val = h.window.len →
    patch.atomic_qword orig shift len rel = ok (.Ok out) →
    ∀ j : Nat, j < 8 → j < shift.val ∨ shift.val + len.val ≤ j →
      out.bv.extractLsb' (8*j) 8 = orig.bv.extractLsb' (8*j) 8

theorem atomic_safe {sys : SystemAssumptions} {h : Hook} (build : Built sys h) : AtomicSafe h := by
  intro intel text live hot quiet
  cases build with
  | intel src pad body out p arch got emit atPC len checked padding =>
    have empty : pad.length = 0 := by simpa [hot] using padding
    have plan : patch.intel src pad h.target true h.code body = ok (.Ok p,out) := by
      simpa [live,quiet] using emit
    obtain ⟨skip,input,i,landing,bytes,decoded,_,size,lo,hi,fit⟩ :=
      (intel_summary _ _ _ _ _ _ _ _ plan).2 rfl empty
    refine ⟨p.at,atPC,by simpa [len] using lo,by simpa [len] using hi,?_,?_,?_⟩
    · simpa [len] using fit
    · exact ⟨src,skip,input,i,landing,bytes,decoded,by simp [len,size]⟩
    · intro orig result rel shift length _ _ written j bound outside
      exact AtomicQword.atomic_untouched_byte orig result rel shift length written j bound outside
  | arm _ _ _ _ arch _ _ _ _ _ => simp_all
  | slot nonzero _ _ => exact False.elim (nonzero text)

-- Locate the actual write and last maintenance instruction in the
-- execution log, allowing an arbitrary prefix and suffix.
def Maintenance (l : Log) (h : Hook) (c : Cell) (a n value : Nat) :=
  let ops := flush 0 c a (a+n) h.platform
  Maintained 0 c a (a+n) ops h.platform ∧
  ∃ pre post : Log, l = pre ++ [⟨0,.write,c,value⟩] ++ ops ++ post ∧
    (graph l).icache (pre.length+1,c) (pre.length+1+ops.length,c)

theorem maintenance {l : Log} (order : FetchOrder (graph l)) (h : Hook) (c : Cell)
    (a n value : Nat) (pre post : Log)
    (eq : l = pre ++ [⟨0,.write,c,value⟩] ++ flush 0 c a (a+n) h.platform ++ post) :
    Maintenance l h c a n value := by
  refine ⟨order.coverage _ _ _ _ _,pre,post,eq,?_⟩
  have last : ∃ (es : Log) (k : Kind) (v : Nat),
      flush 0 c a (a+n) h.platform = es ++ [⟨0,k,c,v⟩] ∧
      (k = .isb ∨ k = .cpuid ∨ k = .invalidate) := by
    cases h.platform with
    | linuxIntel => exact ⟨[⟨0,.mfence,c,0⟩],_,_,rfl,.inr (.inl rfl)⟩
    | darwin => exact ⟨[],_,_,rfl,.inr (.inr rfl)⟩
    | linuxArm ctr d i stride dp ip =>
      refine ⟨(lines a (a+n) d.val dp).map (fun q => ⟨0,.dcCvau,c,q⟩) ++
        [⟨0,.dsbIsh,c,0⟩] ++ (lines a (a+n) i.val ip).map (fun q => ⟨0,.icIvau,c,q⟩) ++
        [⟨0,.dsbIsh,c,0⟩],.isb,0,?_,.inl rfl⟩
      simp [flush,List.append_assoc]
  obtain ⟨es,k,v,fin,kind⟩ := last
  rw [fin] at eq ⊢
  let prior := pre ++ [Event.mk 0 .write c value] ++ es
  have loc : event l (prior.length+1,c) = ⟨0,k,c,v⟩ := by
    have e : l = prior ++ ⟨0,k,c,v⟩ :: post := by simp [eq,prior,List.append_assoc]
    simp [e,event]
  have lt : pre.length + 1 < prior.length+1 := by simp [prior]
  rw [show pre.length+1+(es ++ [Event.mk 0 k c v]).length = prior.length+1 by
    simp [prior,Nat.add_assoc]; omega]
  refine ⟨lt,(prior.length+1,c),lt,le_rfl,?_⟩
  rw [loc]
  exact kind

def WindowSafe (sys : SystemAssumptions) (h : Hook) :=
  h.window.start.toNat + h.window.len < 2^UScalarTy.Usize.numBits ∧
  ∀ pc, OS.Active sys.execLo sys.execHi pc →
    ¬ OS.pageSpan h.window.start.toNat h.window.len h.page pc

theorem window_safe {sys h} (gate : WindowGate sys h) : WindowSafe sys h := by
  obtain ⟨x,n,page,hx,hn,hp,passed⟩ := gate
  unfold WindowSafe
  rw [←hx,←hn,←hp]
  exact OS.page_disjoint passed

def Installed (sys : SystemAssumptions) (s u : World) (h : Hook) (cb : Nat) (restored : Bool) :=
  Exact s.mem u.mem h.window h.window.bytes ∧
  Isa.read s.mem h.window.start h.window.len = h.window.saved ∧ h.window.len ≤ 32 ∧
  lifecycle.permitted (h.flags &&& 7#u64) (decide (h.got ≠ 0#usize)) h.arm = ok true ∧
  lifecycle.published true restored = ok (.Some (if restored then .Enabled else .Disabled)) ∧
  (sys.shadow h.id.val → cb = 0) ∧ Permissions h false ∧
  Maintenance u.log h .code h.code.val h.page h.code.val ∧
  (h.got = 0#usize → Maintenance u.log h .text h.window.start.toNat h.window.len h.window.bytes.toNat) ∧
  h.idx.val < 1024 ∧ h.id.val = s.reg.epoch.val+1 ∧
  (∀ (k : Usize) e, k.val < 1024 → Array.index_usize s.reg.slots k = ok e →
    registry.conflicts e h.target h.got = ok false) ∧
  (∃ i : Usize, u.reg.slots.val = s.reg.slots.val.set i.val ⟨h.ptr,h.target,h.got,h.id⟩) ∧
  current u.log .site = h.ptr.val ∧ current u.log .metadata = h.target.val ∧ LiveSafe sys h ∧ AtomicSafe h ∧ WindowSafe sys h

def SavedLink (pc : Usize) (q : Saved pc) :=
  q.n.val < 22 ∧ q.d.val = q.n.val + 1 ∧
  return_stack.release_step q.d = ok (.Some q.n) ∧
  q.after.saving = q.before.saving ∧
  192 + 2*q.n.val < return_stack.SAVE_GUARD.val ∧ 416 + 8*q.n.val + 8 ≤ return_stack.TLS_SIZE.val ∧
  ∀ now, ∃ stored,
    q.after.top q.d now true true = ok (.Some (⟨q.site,q.sp,stored,q.carrier⟩,true)) ∧
    core.num.Usize.wrapping_add stored q.bias = ok pc

theorem saved_link (pc : Usize) (q : Saved pc) : SavedLink pc q := by
  obtain ⟨small,inc,pop⟩ := Retention.drain _ _ q.push
  have bound := save_bounds _ _ _ _ _ _ _ _ q.saved
  refine ⟨small,inc,pop,bound.2,?_,?_,fun now =>
    Retention.saved_return _ _ _ _ _ _ _ _ _ now q.push q.saved⟩
  all_goals simp [return_stack.SAVE_GUARD,return_stack.TLS_SIZE]; omega

open X86Dispatcher in
def IntelFrame (sp : Addr) :=
  (2767 ≤ sp.toNat → saveBase sp &&& 15 = 0) ∧
  tlsLayout.1 = return_stack.TLS_SIZE.val ∧
  (∀ busy fx resume, restored ((route busy fx resume).foldl trace {}) = true) ∧
  ∀ leave intOnly replace pending, (leave && (replace || pending)) = false →
    (pending && replace) = false →
    let ops := scan (quick leave intOnly) 64
    CallFrame.preserved ((ops.map Prod.snd).foldl (runOp leave intOnly replace pending)
      (CallFrame.initial false leave)) false leave intOnly replace pending = true

open AArch64Dispatcher in
def ArmFrame (sp : Addr) :=
  (sp &&& 15 = 0 → (sp - 800) &&& 15 = 0) ∧
  tlsLayout.1 = return_stack.TLS_SIZE.val ∧
  preserved (((returnCode.map AArch64.decode).take 4 ++ entryCode.map AArch64.decode ++
    overrideCode.map AArch64.decode).foldl trace {}) = true ∧
  ∀ leave intOnly replace pending, (leave && (replace || pending)) = false →
    (pending && replace) = false →
    CallFrame.preserved (((quick leave intOnly).map AArch64.decode).foldl
      (runOp leave intOnly replace pending) (CallFrame.initial true leave))
      true leave intOnly replace pending = true

theorem intel_frame (sp : Addr) : IntelFrame sp := by
  refine ⟨?_,by simp [X86Dispatcher.tlsLayout,return_stack.TLS_SIZE],X86Dispatcher.frame_round_trip,fun a b c d e f =>
    (X86Dispatcher.quick_preservation a b c d e f).2⟩
  intro room
  obtain ⟨eq,_,aligned,_⟩ := X86Dispatcher.call_alignment sp room
  rwa [←eq]

theorem arm_frame (sp : Addr) : ArmFrame sp := by
  refine ⟨?_,by simp [AArch64Dispatcher.tlsLayout,return_stack.TLS_SIZE],AArch64Dispatcher.frame_round_trip,AArch64Dispatcher.quick_preservation⟩
  intro aligned
  obtain ⟨eq,ok⟩ := AArch64Dispatcher.call_alignment sp aligned
  rwa [←eq]

end Installation

open Installation

-- Read events in an emitted block keep their source through every suffix.
theorem sample (l pre post : Log) (e : Event) :
    (graph (l ++ (pre ++ e::post))).input (l.length+pre.length+1,e.loc) =
      replay e.loc (current l e.loc) pre := by
  rw [← List.append_assoc,← List.length_append,observed,append_current]

def SafeStep (sys : SystemAssumptions) (s u : World) : Action → Prop
  | .install h cb restored => Installed sys s u h cb restored
  | .rejected written restored => written = false ∧ u.mem = s.mem ∧ u.live = s.live ∧
      lifecycle.published written restored = ok .None
  | .toggle h cb => (sys.shadow h.id.val → cb = 0) ∧ current u.log .leave = cb ∧
      u.pins = s.pins
  | .enable => current u.log .enabled = 1 ∧ u.live = s.live ∧ u.pins = s.pins
  | .disable => current u.log .enabled = 2 ∧ u.live = s.live ∧ u.pins = s.pins
  | .enter t v g => v = 1#usize ∧ g = 0#usize ∧ current u.log (.guard t) = 1 ∧
      current u.log .active = current s.log .active + 1
  | .callback t _ => u.mem = s.mem ∧ current s.log (.guard t) = 1 ∧
      ∀ v : Usize, return_stack.enter v 1#usize ≠ ok true
  | .reserve pc q => SavedLink pc q ∧ u.pins.length = s.pins.length
  | .overflow n => return_stack.reserve_step n = ok .None ∧ u.pins = s.pins
  | .leave p q =>
      u.mem = s.mem ∧ SavedLink p.link q ∧ p ∈ s.pins ∧ s.live ≠ none ∧
      (graph u.log).input (s.log.length+3,.site) = p.ptr.val ∧
      (graph u.log).input (s.log.length+4,.metadata) = current s.log .metadata ∧
      (graph u.log).input (s.log.length+5,.leave) = current s.log .leave ∧
      current u.log .active + 1 = current s.log .active
  | .finish => current u.log .active + 1 = current s.log .active
  | .reclaim h n =>
      (∃ w, sw (graph u.log) w (s.log.length+2,.active) ∧ (graph u.log).val w = 0) ∧
      n.val = 0 ∧ s.pins = [] ∧ sys.outsideCount h.id.val = 0 ∧ u.live = none ∧
      Exact s.mem u.mem h.window h.window.saved ∧ Permissions h true ∧ WindowSafe sys h ∧
      (h.got = 0#usize → Maintenance u.log h .text h.window.start.toNat h.window.len h.window.saved.toNat)
  | .signal a b => Interleaving.protects a b ∧ u.pins = s.pins
  | .fork a => u.pins = s.pins ∧ ∀ ops : List Interleaving.Action,
      ops.foldl Interleaving.step (Interleaving.ForkClone a) =
        Interleaving.ForkClone (ops.foldl Interleaving.step a)
  | .intel x y n => x.mem = s.mem ∧ X86_64.steps x n = y ∧ IntelFrame (x.gpr 4)
  | .arm x y n => x.mem = s.mem ∧ AArch64.steps x n = y ∧ ArmFrame x.sp
  | .lookup m dynamic sought => u.mem = s.mem ∧ ∀ slot,
      (elf.loaded.Image.find m dynamic sought = ok (.Ok slot) → Found m dynamic sought slot) ∧
      (¬ Found m dynamic sought slot → elf.loaded.Image.find m dynamic sought ≠ ok (.Ok slot))

set_option maxHeartbeats 3000000 in
theorem safe_step {sys xs s a u} (run : Trace sys xs s) (op : Step sys s a u) :
    SafeStep sys s u a := by
  have inv := return_sites_pinned run
  have next := step_pinned inv op
  have visible := switch_visibility (Trace.next run op)
  have cache := (trace_to_graph (Trace.next run op)).2.2.2.2.2
  cases op with
  | attach h cb restored r free ptr plan build check quietCaller slot reserve backup gate =>
    obtain ⟨idx,id,unique⟩ := plan_sound _ _ _ _ _ slot
    obtain ⟨site,metadata,_⟩ := next.2.1 h rfl
    refine ⟨footprint _ _ _,backup,window_bound build,plan_allowed _ _ _ _ _ plan,?_,
      shadow_gate check,permissions _ _,?_,?_,idx,id,unique,reserve_update _ _ _ _ _ _ reserve,site,metadata,live_safe build quietCaller,atomic_safe build,window_safe gate⟩
    · cases restored <;> simp [lifecycle.published]
    · apply maintenance cache _ _ _ _ _
        (s.log ++ [⟨0,.write,.metadata,h.target.val⟩,⟨0,.stlr,.leave,cb⟩,⟨0,.stlr,.active,0⟩])
        ([⟨0,.stlr,.site,h.ptr.val⟩] ++ (if h.got = 0#usize then [] else [⟨0,.stlr,.enabled,1⟩]) ++
          WeakMemory.change h false ++ [⟨0,.stlr,.enabled,if restored then 1 else 2⟩])
      simp [World.emit,publish,List.append_assoc]
    · intro got
      apply maintenance cache _ _ _ _ _
        (s.log ++ [⟨0,.write,.metadata,h.target.val⟩,⟨0,.stlr,.leave,cb⟩,⟨0,.stlr,.active,0⟩,
          ⟨0,.write,.code,h.code.val⟩] ++ flush 0 .code h.code.val (h.code.val+h.page) h.platform ++
          [⟨0,.stlr,.site,h.ptr.val⟩]) [⟨0,.stlr,.enabled,if restored then 1 else 2⟩]
      simp [World.emit,publish,WeakMemory.change,got,List.append_assoc]
  | reject w written restored result =>
    have noWrite : written = false := by
      cases written <;> cases restored <;> simp_all [lifecycle.published]
    exact ⟨noWrite,by simp [noWrite],rfl,result⟩
  | switch h cb _ check =>
    exact ⟨shadow_gate check,by simp [World.emit,commit,Writes],rfl⟩
  | toggle_disable | toggle_enable =>
    exact ⟨by simp [World.emit,append_current,replay,Writes],rfl,rfl⟩
  | dispatch_enter p h v g live owner fresh en guard restart accept =>
    obtain ⟨state,free⟩ := (no_reentry _ _).mp accept
    refine ⟨state,free,?_,?_⟩ <;> simp [World.emit,append_current,replay,Writes]
  | invoke_callback p cb _ _ guard contract =>
    refine ⟨sys.abi _ _ _ contract,guard,?_⟩
    intro v yes
    have bad := ((no_reentry _ _).mp yes).2
    simp at bad
  | save p xs ys q pending pins =>
    exact ⟨saved_link _ _,by simp [pins]⟩
  | overflow p n held depth full => exact ⟨(Retention.overflow_safe n full).1,rfl⟩
  | finish p xs ys pins =>
    unfold SafeStep
    rw [next.1,inv.1,pins]
    simp [Nat.add_assoc]
  | dispatch_leave p xs ys q pins _ _ _ contract =>
    have hold : p ∈ s.pins := by simp [pins]
    obtain ⟨site,live⟩ := inv.2.2 p hold
    let pre : Log := [⟨p.tid,.rmw,.guard p.tid,1⟩,⟨p.tid,.ldar,.depth p.tid,0⟩]
    let acq : Event := ⟨p.tid,.ldar,.site,0⟩
    let rd : Event := ⟨p.tid,.read,.metadata,0⟩
    let cb : Event := ⟨p.tid,.ldar,.leave,0⟩
    let tail : Log := [⟨p.tid,.invoke,.leave,current s.log .leave⟩,⟨p.tid,.rmw,.depth p.tid,q.n.val⟩,
      ⟨p.tid,.rmw,.active,current s.log .active-1⟩,⟨p.tid,.stlr,.guard p.tid,0⟩]
    refine ⟨?_,saved_link _ _,hold,live,?_,?_,?_,?_⟩
    · by_cases off : current s.log .leave = 0
      · exact ite_eq_left off
      · exact (ite_eq_right off).trans (sys.abi _ _ _ (contract off))
    · exact (sample s.log pre (rd::cb::tail) acq).trans site.symm
    · exact sample s.log (pre++[acq]) (cb::tail) rd
    · exact sample s.log (pre++[acq,rd]) tail cb
    · rw [next.1,inv.1,pins]
      simp [Nat.add_assoc]
  | reclaim_quiescent h n r live quiet disabled count check _ gate =>
    have zero := Retention.reclaim_zero n check
    refine ⟨?_,zero,inv.drained count check,sys.caller _ quiet,rfl,
      footprint _ _ _,permissions _ _,window_safe gate,?_⟩
    · obtain ⟨w,sync,val,_⟩ := visible (s.log.length+2,.active) (.inr (.inr (.inr rfl)))
        (by simp [graph,World.emit,event])
      refine ⟨w,sync,val.symm.trans ?_⟩
      exact (sample s.log [⟨0,.ldar,.enabled,0⟩] (WeakMemory.change h true ++ [⟨0,.stlr,.enabled,3⟩])
        ⟨0,.ldar,.active,0⟩).trans (count.symm.trans zero)
    · intro got
      apply maintenance cache _ _ _ _ _
        (s.log ++ [⟨0,.ldar,.enabled,0⟩,⟨0,.ldar,.active,0⟩]) [⟨0,.stlr,.enabled,3⟩]
      simp [World.emit,WeakMemory.change,got,List.append_assoc]
  | async_signal _ a b _ _ signal => exact ⟨Interleaving.signal_safe signal,rfl⟩
  | fork_clone t a => exact ⟨rfl,Interleaving.clone_commutes a⟩
  | intel h t n x u _ _ sync mem exec =>
    exact ⟨mem.trans (sys.cpu _ _ _ sync),PublicIsa.Intel.stream n x u exec,intel_frame _⟩
  | arm h t n x u _ _ sync mem exec =>
    exact ⟨mem.trans (sys.cpu _ _ _ sync),PublicIsa.Arm.stream n x u exec,arm_frame _⟩
  | lookup m dynamic sought =>
    exact ⟨rfl,fun _ => ⟨loaded_find _ _ _ _,fun no yes => no (loaded_find _ _ _ _ yes)⟩⟩

def BoundaryGuarantees : Prop :=
  OS.ResourceABI ∧
  (∀ {h : OS.Host} {s : OS.State}, OS.Live h s → ∀ a : Usize,
    abi.slot_write (s.perm a.val) = ok (.Ok false) → ¬ OS.Active h.lo h.hi a.val) ∧
  (∀ {host s u}, OS.Live host s → Relation.ReflTransGen (OS.Step host) s u →
    OS.Live host u ∧ (u.saved = none → u.mask = host.mask) ∧
    (u.temporary = none → u.files = host.files)) ∧
  (∀ {x n f lo hi page p}, abi.VerifiedProtect.new x n f lo hi page = ok (.Some p) →
    OS.SafePlan x n f lo hi page p) ∧
  (∀ {h : OS.Host} {s : OS.State} {a p},
    abi.VerifiedProtect.new a 8#usize abi.READ h.lo h.hi h.page = ok (.Some p) →
    (OS.applyPlan s p).perm a.val = abi.READ) ∧
  (∀ {fd : Nat}, abi.STDIO_FD_END.val.toNat ≤ fd → 3 ≤ fd) ∧
  (X86Dispatcher.darwinUnwindRow = [7, 0, 16, 15, 0, 224, 4] ∧
   X86Dispatcher.darwinCompactUnwindMode = 0x04000000 ∧
   AArch64Dispatcher.darwinUnwindRow = [31, 0, 30, 28, 0, 224, 4] ∧
   AArch64Dispatcher.darwinCompactUnwindMode = 0x03000000) ∧
  (∀ flags observed rollback, abi.revert flags observed = ok (.Some rollback) →
   flags ≠ observed ∧ (rollback = abi.RX ∨ rollback = abi.READ) ∧ rollback &&& 2#usize = 0#usize) ∧
  (X86Dispatcher.return_offsetCode.length = 29 ∧ AArch64Dispatcher.bridgeCode.length = 11) ∧
  (AArch64Dispatcher.darwinEntryCode.take 75 = AArch64Dispatcher.entryCode.take 75 ∧
   AArch64Dispatcher.darwinEntryCode[75]! = 0xf9404ff3) ∧
  (X86Dispatcher.darwinEntryCode.take 32 = X86Dispatcher.entryCode.take 32 ∧
   X86Dispatcher.darwinEntryCode.drop 47 = X86Dispatcher.entryCode.drop 48) ∧
  (X86Dispatcher.stackUnwindRow = [7, 16, 16, 6, 16, 8, 4] ∧
   X86Dispatcher.darwinStackUnwindRow = [7, 16, 16, 6, 16, 8, 4] ∧
   AArch64Dispatcher.stackUnwindRow = [31, 16, 30, 29, 16, 8, 4] ∧
   AArch64Dispatcher.darwinStackUnwindRow = [31, 16, 30, 29, 16, 8, 4]) ∧
  (X86Dispatcher.stack_enterCode.length = 17 ∧ AArch64Dispatcher.stack_enterCode.length = 11) ∧
  (∀ s : Usize, abi.is_return s = ok true ↔ s.val ≤ 1) ∧
  (∀ arm entry vec, abi.fast_sp_offset arm entry vec true = ok (if arm then 80#usize else 24#usize)) ∧
  (∀ flags m, thunk.mode flags = ok (.Ok m) →
    flags ≤ 63#u64 ∧ m = flags &&& 24#u64 ∧ m ≠ 24#u64) ∧
  (∀ pc flags got arm p, lifecycle.plan pc flags got arm = ok (.Ok p) →
    p.stack_frame = (flags &&& lifecycle.IH_STACK_FRAME != 0#u64)) ∧
  (∀ (p : Isa.Addr) (intOnly : Bool),
    (p - 16) + 16 = p ∧
    (p - 16) + 16 - 32 - 768 + 800 = p ∧
    (p - 16) + 16 - (if intOnly then 80 else 144) + (if intOnly then 80 else 144) = p) ∧
  (∀ sp tls_owns, return_stack.owns_frame true true sp sp tls_owns = ok true) ∧
  (∀ (f g : return_stack.Frames) i d site sp pc carrier bias,
    return_stack.reserve_step i = ok (.Some d) →
    f.save i site sp pc carrier bias = ok (true, g) →
    g.peek_top d = ok (.Some (site, sp))) ∧
  (∀ b lo hi perms, maps.parse_line b = ok (.Some (lo, hi, perms)) ↔
    ∃ next, maps.region b 0#usize = ok (.Some (lo, hi, perms), next)) ∧
  (∀ line line1 used used1 trunc trunc1 nl part, used.val ≤ 512 →
    maps.push_line line used trunc part = ok (nl, line1, used1, trunc1) →
    used1.val = Nat.min 512 (used.val + (part.length - if nl then 1 else 0)) ∧
      used1.val ≤ 512 ∧ used.val ≤ used1.val ∧ (trunc = true → trunc1 = true) ∧
      (used.val + (part.length - if nl then 1 else 0) > 512 → trunc1 = true) ∧
      (nl = true ↔ ∃ k : Usize, k.val + 1 = part.length ∧ Slice.index_usize part k = ok 10#u8)) ∧
  (∀ cov stop a z perms want r,
    maps.cover cov stop a z perms want = ok r →
    cov.val ≤ r.val ∧
      (cov.val ≤ stop.val → r.val ≤ stop.val) ∧
      (cov.val < r.val ↔ cov.val < stop.val ∧ perms = want ∧ a.val ≤ cov.val ∧ cov.val < z.val) ∧
      (cov.val < r.val → r.val = Nat.min z.val stop.val))

theorem boundary_guarantees : BoundaryGuarantees := by
  refine ⟨OS.resource_abi, @OS.exchange_disjoint, @OS.boundary_trace, @OS.verified_protect, @OS.relro_restored, @OS.read_safe,
    darwin_unwind_contract, darwin_protect_rollback,
    ⟨X86Dispatcher.edge_stubs_decoded.2.2.2.2.2.1, AArch64Dispatcher.bridge_bytes.1⟩,
    ⟨AArch64Dispatcher.darwin_structure.2.2.2.2.1, AArch64Dispatcher.darwin_structure.2.2.2.2.2.1⟩,
    ⟨X86Dispatcher.darwin_structure.2.2.1, X86Dispatcher.darwin_structure.2.2.2.2.1⟩,
    stack_frame_unwind_contract,
    ⟨X86Dispatcher.stack_frame_stubs_decoded.2.2.2.2.2.2.1,
     AArch64Dispatcher.stack_frame_stubs_decoded.2.2.2.2.1⟩,
    fun s => (stack_return_sentinels s).2.2.2.2.1,
    fun arm entry vec => (fast_sp_offset_spec arm entry vec).1,
    fun flags m h => mode_valid flags m h,
    fun pc flags got arm p h => plan_stack_frame pc flags got arm p h,
    fun p intOnly => AArch64Dispatcher.stack_return_modifier p intOnly,
    fun sp tls_owns => (Retention.owns_frame_spec sp sp tls_owns).2.2.1,
    fun f g i d site sp pc carrier bias push save =>
      (Retention.peek_top_saved f g i d site sp pc carrier bias false push save).2.1,
    parse_line_spec,
    push_line_spec, cover_spec⟩

def NonDestruction (sys : SystemAssumptions) (xs : WeakMemory.History) (s : World) :=
  Pinned s ∧ Visible s.log ∧ RC11 (graph s.log) ∧ ArmOrder (graph s.log) ∧
  FetchOrder (graph s.log) ∧ BoundaryGuarantees ∧
  ∀ b a u, (b,a,u) ∈ xs → Pinned b ∧ SafeStep sys b u a ∧ Pinned u ∧ Visible u.log

theorem universal_non_destruction (sys : SystemAssumptions) {xs s} (run : Trace sys xs s) :
    NonDestruction sys xs s := by
  obtain ⟨pins,vis,coh,rc,arm,fetch⟩ := trace_to_graph run
  refine ⟨pins,vis,rc,arm,fetch,boundary_guarantees,?_⟩
  clear pins vis coh rc arm fetch
  induction run with
  | start => simp
  | next past op ih =>
    intro b a u mem
    rcases List.mem_cons.mp mem with eq|prior
    · cases eq
      exact ⟨return_sites_pinned past,safe_step past op,return_sites_pinned (.next past op),
        switch_visibility (.next past op)⟩
    exact ih b a u prior
