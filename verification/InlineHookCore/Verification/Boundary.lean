import InlineHookCore.Verification.Registry
import InlineHookCore.Verification.Parsing
import InlineHookCore.Isa.X86Dispatcher
import InlineHookCore.Isa.AArch64Dispatcher

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 4000000
set_option maxRecDepth 8192

theorem strict_prune (old now : Usize) (carrier : Bool) (below : old < now) :
    return_stack.bypassed old now carrier = ok true ∧
    return_stack.action old now false carrier = ok .Prune := by
  simp [return_stack.action,return_stack.bypassed,below]

theorem same_stack_tail (sp : Usize) :
    return_stack.action sp sp false true = ok .Keep ∧
    return_stack.action sp sp false false = ok .Prune := by
  simp [return_stack.action,return_stack.bypassed]

theorem return_owner (sp current : Usize) :
    return_stack.action sp current true true = ok .Return ∧
    return_stack.action sp current true false = ok .Prune := by
  simp [return_stack.action]

theorem no_reentry (state guard : Usize) :
    return_stack.enter state guard = ok true ↔ state = 1#usize ∧ guard = 0#usize := by
  simp [return_stack.enter]
  split <;> simp_all

theorem save_bounds (f g : return_stack.Frames) (i : Usize) (site : U16) (sp pc carrier bias : Usize)
    (h : f.save i site sp pc carrier bias = ok (true,g)) : i.val < 22 ∧ g.saving = f.saving := by
  unfold return_stack.Frames.save at h
  split at h
  · simp at h
  rename_i hi
  simp [return_stack.CAPACITY] at hi
  iterate 5
    obtain ⟨_,_,h⟩ := unbind h
  simp at h
  subst g
  exact ⟨hi,rfl⟩

theorem top_bounds (f : return_stack.Frames) (depth sp : Usize) (ret owner : Bool)
    (r : return_stack.Record) (resume : Bool)
    (h : f.top depth sp ret owner = ok (.Some (r,resume))) :
    depth ≠ 0#usize ∧ depth.val ≤ 22 := by
  unfold return_stack.Frames.top at h
  split at h
  · simp at h
  split at h
  · simp at h
  simp_all [return_stack.CAPACITY]

theorem cfi_layout (i : Nat) (hi : i < 22) (pc : BitVec 64) :
    return_stack.SAVE_GUARD.val = 236 ∧ return_stack.PREVIOUS.val = 224 ∧
    return_stack.TLS_SIZE.val = 592 ∧ abi.RETURN_PC.val = 4 ∧
    X86Dispatcher.unwindRow = [7,0,16,15,0,224,4] ∧
    AArch64Dispatcher.unwindRow = [31,0,30,28,0,224,4] ∧
    16 + 8*i + 8 ≤ 192 ∧ 192+2*i < 236 ∧ 16+8*i+224 = 240+8*i ∧
    240+8*i+8 ≤ 416 ∧ 416+8*i+8 ≤ 592 ∧ pc - 1 + 1 = pc := by
  simp [return_stack.SAVE_GUARD,return_stack.PREVIOUS,return_stack.TLS_SIZE,
    abi.RETURN_PC,X86Dispatcher.unwindRow,AArch64Dispatcher.unwindRow]
  omega

theorem fast_frame_bounds (arm entry vec : Bool) :
    ∃ args result sp, abi.fast_frame arm entry vec = ok (args,result,sp) ∧
      args.val ≤ 8 ∧ result.val < 8 ∧ (entry → 8 * (abi.FAST_LINK.val + 1) ≤ sp.val + 8) := by
  cases arm <;> cases entry <;> cases vec <;> simp [abi.fast_frame,abi.FAST_LINK]

theorem intel_snapshot (c d : abi.Context) (r : Array U64 16#usize) (sp : U64)
    (h : abi.intel_context c r sp false = ok d) :
    d.sp = sp ∧ d.overridden = c.overridden ∧ d.override_value = c.override_value := by
  unfold abi.intel_context at h
  iterate 16
    obtain ⟨_,_,h⟩ := unbind h
  simp only [Bool.false_eq_true, ite_false, bind_ok] at h
  obtain ⟨⟨_,_⟩,_,h⟩ := unbind h
  iterate 2
    obtain ⟨_,_,h⟩ := unbind h
  simp at h
  subst d
  exact ⟨rfl,rfl,rfl⟩

theorem select_modes (a b c : Usize) :
    abi.select 0#u64 a b c = ok a ∧ abi.select 8#u64 a b c = ok b ∧
    abi.select 16#u64 a b c = ok c := by
  exact ⟨rfl,rfl,rfl⟩

theorem xsave_policy (ecx xcr : U32) :
    (abi.osxsave ecx = ok true ↔ ecx &&& 134217728#u32 ≠ 0#u32) ∧
    abi.xsave_mask ecx xcr =
      ok (if ecx &&& 134217728#u32 = 0#u32 then 0#u32 else xcr &&& 231#u32) := by
  simp [abi.osxsave,abi.xsave_mask,lift]
  split_ifs <;> simp_all

theorem shadow_status (status : Usize) (enabled : status &&& 1#usize ≠ 0#usize) :
    abi.check_leave 0#isize status = ok (.Err (-95)#i32) := by
  simp only [abi.check_leave,lift,bind_ok]
  split_ifs <;> simp_all

theorem shadow_error (rc : Isize) (status : Usize) (neg : rc < 0#isize)
    (a : rc ≠ (-22)#isize) (b : rc ≠ (-38)#isize) :
    abi.check_leave rc status = ok (.Err (IScalar.cast .I32 rc)) := by
  simp [abi.check_leave,neg,ne_of_lt neg,a,b,lift]

theorem linux_abi (pathArg : Usize) :
    abi.INTEL_NR.val = [9#usize,10#usize,11#usize,257#usize,0#usize,3#usize] ∧
    abi.ARM_NR.val = [222#usize,226#usize,215#usize,56#usize,63#usize,57#usize] ∧
    abi.INTEL_ARGS.val = [5#usize,4#usize,1#usize,10#usize,8#usize,9#usize] ∧
    abi.ARM_ARGS.val = [0#usize,1#usize,2#usize,3#usize,4#usize,5#usize] ∧
    abi.open_args pathArg = ok (Array.make 6#usize
      [IScalar.hcast .Usize (-100)#isize,pathArg,524288#usize,0#usize,0#usize,0#usize]) := by
  simp [abi.INTEL_NR,abi.ARM_NR,abi.INTEL_ARGS,abi.ARM_ARGS,abi.open_args,abi.AT_FDCWD,
    abi.CLOEXEC,Array.make]

theorem cache_stride (data inst : Usize) (ctr : Usize)
    (h : abi.cache_lines ctr = ok (data,inst)) :
    ∃ a b : Usize, (4#usize <<< a) = ok data ∧ (4#usize <<< b) = ok inst := by
  simp only [abi.cache_lines,lift,bind_ok] at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨_,ha,h⟩ := unbind h
  obtain ⟨_,hb,h⟩ := unbind h
  simp at h
  obtain ⟨rfl,rfl⟩ := h
  exact ⟨_,_,ha,hb⟩

theorem read_bounds (off cap : Usize) (rc : Isize) (all : Bool) (n : Usize)
    (h : abi.read_step off cap rc all = ok (.Done n)) : n.val ≤ cap.val := by
  simp only [abi.read_step,lift,bind_ok] at h
  split at h
  · simp at h
  obtain ⟨o,_,h⟩ := unbind h
  cases o <;> simp at h
  split_ifs at h <;> simp_all

theorem mapping_exact (p hint : Usize) (h : abi.accepted_address p hint true = ok true) :
    p ≠ 0#usize ∧ p = hint := by
  simp [abi.accepted_address] at h
  split at h <;> simp_all

theorem signal_contract (set old : Usize) :
    abi.INTEL_SIGPROCMASK.val = 14 ∧ abi.ARM_SIGPROCMASK.val = 135 ∧
    abi.SIG_BLOCK.val = 0 ∧ abi.SIG_SETMASK.val = 2 ∧ abi.SIGSET_SIZE.val = 8 ∧
    abi.ALL_SIGNALS.val = 18446744073709551615 ∧
    abi.signal_args abi.SIG_BLOCK set old =
      ok (Array.make 6#usize [0#usize,set,old,8#usize,0#usize,0#usize]) ∧
    abi.signal_args abi.SIG_SETMASK set 0#usize =
      ok (Array.make 6#usize [2#usize,set,0#usize,8#usize,0#usize,0#usize]) := by
  simp [abi.INTEL_SIGPROCMASK,abi.ARM_SIGPROCMASK,abi.SIG_BLOCK,abi.SIG_SETMASK,
    abi.SIGSET_SIZE,abi.ALL_SIGNALS,core.num.U64.MAX,abi.signal_args]
  decide +kernel

theorem map_private : abi.map_flags true = ok 1048610#usize ∧ abi.map_flags false = ok 34#usize := by
  simp [abi.map_flags]

theorem text_wx (live restore : Bool) :
    abi.text_write live restore = ok (if live && !restore then 7#usize else 3#usize) ∧
    abi.RW &&& 4#usize = 0#usize ∧ abi.RX &&& 2#usize = 0#usize := by
  cases live <;> cases restore <;> simp [abi.text_write,abi.RWX,abi.RW,abi.RX] <;> decide +kernel

theorem relro (p : Usize) (change : Bool) (h : abi.slot_write p = ok (.Ok change)) :
    (p.val = 1 ∧ change = true) ∨ (p.val = 3 ∧ change = false) := by
  unfold abi.slot_write at h
  split at h <;> simp_all

theorem mach_copy :
    abi.mach_protection 3#usize true = ok 19#usize ∧
    abi.mach_protection 5#usize true = ok 5#usize ∧
    abi.mach_protection 7#usize true = ok 23#usize := by
  simp [abi.mach_protection,lift,abi.VM_PROT_COPY]
  decide +kernel

theorem mach_restore (p observed : Usize) :
    abi.revert p observed = ok .None ↔ p = observed := by
  unfold abi.revert
  split_ifs <;> simp_all

theorem slot_aligned (p : Usize) :
    got.valid_slot p = ok true ↔ p ≠ 0#usize ∧ p &&& 7#usize = 0#usize := by
  simp [got.valid_slot,lift]
  split <;> simp_all

theorem exact_module (base : Usize) (pathArg requested : Slice U8) :
    got.module_matches base pathArg requested = ok true ↔ base ≠ 0#usize ∧
      core.Slice.Insts.CoreCmpPartialEqSlice.eq core.U8.Insts.CoreCmpPartialEqU8
        pathArg requested = ok true := by
  unfold got.module_matches
  split <;> simp_all

theorem header_limit (base off p : Usize) (n : U16)
    (h : got.header_address base off n = ok (.Some p)) :
    n ≠ 0#u16 ∧ n.val ≤ 32 ∧ off.val ≥ 64 ∧ off &&& 7#usize = 0#usize := by
  simp only [got.header_address,lift,bind_ok] at h
  iterate 4
    split at h
    · simp at h
  simp_all [got.HEADER_SIZE]
  apply UScalar.eq_of_val_eq
  simp_all

theorem loader_fuel (i : Nat) (h : i < got.WALK_LIMIT.val) :
    got.WALK_LIMIT.val - (i+1) < got.WALK_LIMIT.val - i ∧ i < 1024 ∧
    got.PHDR_LIMIT.val = 32 ∧ got.DARWIN_FIND = (-95)#i32 := by
  simp [got.WALK_LIMIT,got.PHDR_LIMIT,got.DARWIN_FIND] at *
  omega

theorem retry_relro (fromV toV : Usize) (ne : toV ≠ fromV) (rc : I32) :
    got.slot_action toV fromV toV true = ok .RestoreOnly ∧
    got.exchange_result true rc = ok (.Ok rc) := by
  simp [got.slot_action,got.exchange_result,ne]

theorem recover_once (restored : Bool) :
    lifecycle.published false restored = ok .None ∧
    lifecycle.published true false = ok (.Some .Disabled) ∧
    lifecycle.toggle 2#usize .None 0#usize = ok (.Ok .Reclaimed) := by
  simp [lifecycle.published,lifecycle.toggle,lifecycle.decode,lifecycle.transition]

theorem busy_reclaim (active : Usize) (busy : active ≠ 0#usize) :
    lifecycle.toggle 2#usize .None active = ok (.Err (-16)#i32) := by
  simp [lifecycle.toggle,lifecycle.decode,lifecycle.transition]
  split <;> simp_all

theorem got_modes (arm : Bool) :
    lifecycle.permitted 1#u64 true arm = ok false ∧
    lifecycle.permitted 2#u64 true arm = ok true ∧
    lifecycle.permitted 6#u64 true arm = ok false := by
  exact ⟨rfl,rfl,rfl⟩

theorem plan_allowed (pc : Usize) (flags : U64) (got arm : Bool) (p : lifecycle.Plan)
    (h : lifecycle.plan pc flags got arm = ok (.Ok p)) :
    lifecycle.permitted (flags &&& 7#u64) got arm = ok true := by
  unfold lifecycle.plan at h
  obtain ⟨r,_,h⟩ := unbind h
  cases r <;> simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from,lift,bind_ok] at h
  case Err => simp at h
  obtain ⟨b,hb,h⟩ := unbind h
  cases b <;> simp_all

theorem small_page_rejected (p : patch.Page) (b src : Slice U8) (short : b.val.length < 4096) :
    patch.synthesize p b src = ok (.Err .Capacity,b) := by
  simp [patch.synthesize,layout.slot,core.slice.Slice.len,rust_primitives.slice.slice_length,
    short,core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from]

theorem ranked_hole (a : Array Usize 64#usize) (n pc p lo hi v : Usize) (arm : Bool)
    (h : layout.hole lo hi pc p arm = ok (.Some v)) :
    layout.candidate a n pc p arm lo hi = maps.rank a n pc v ∧
    layout.reachable (UScalar.cast .U64 pc) (UScalar.cast .U64 v) arm = ok true := by
  exact ⟨by simp [layout.candidate,h], (hole_reachable _ _ _ _ _ _ h).2⟩

theorem search_window (pc : Usize) (arm : Bool) :
    layout.search pc arm = (do
      let range ← if arm then 1#usize <<< 27#i32 else 1#usize <<< 31#i32
      let low ← core.num.Usize.saturating_sub pc range
      let high ← core.num.Usize.saturating_add pc range
      ok (low,high)) := by
  cases arm <;> simp [layout.search]


-- After either rollback or successful quiescent recovery, the removed
-- generation cannot remain in any slot, even after later reservations.
open registry in
theorem no_leaked_generation {r a b : Registry} {ops : List RegistryOp}
    (empty : ∀ k id, Held r k id → id = 0#usize)
    (history : History r ops a) (id ptr : Usize)
    (released : a.take id = ok (.Ok ptr,b)) : ∀ k, ¬ Held b k id := by
  have safe := safe_history empty (History.remove history released)
  exact (safe.retired id ptr (by simp)).2.2

theorem context_offsets :
    abi.ARM_LINK.val * 8 + 8 ≤ abi.FRAME_ARM.val ∧
    abi.ARM_CARRIER.val < 31 ∧ abi.X86_CARRIER.val < 16 ∧
    abi.X86_RESULT.val < 16 ∧ abi.FRAME_X86.val = 256 ∧ abi.FRAME_ARM.val = 800 := by
  simp [abi.ARM_LINK,abi.ARM_CARRIER,abi.X86_CARRIER,abi.X86_RESULT,abi.FRAME_X86,abi.FRAME_ARM]

-- Effects of a raw syscall on the host address space. The operating system
-- may change arbitrary bytes inside the requested output or mapping. The
-- adapter must supply ranges disjoint from allocator state and errno.
structure SysEffect where
  writes : Nat → Prop
  output : Nat → Nat

noncomputable def perform (mem : Nat → Nat) (op : SysEffect) (addr : Nat) : Nat :=
  open Classical in if op.writes addr then op.output addr else mem addr

theorem host_unchanged (mem : Nat → Nat) (trace : List SysEffect)
    (errno : Nat) (heap : Nat → Prop)
    (disjoint : ∀ op ∈ trace, ∀ addr, addr = errno ∨ heap addr → ¬op.writes addr) :
    ∀ addr, addr = errno ∨ heap addr → trace.foldl perform mem addr = mem addr := by
  intro addr protectedAddr
  induction trace generalizing mem with
  | nil => rfl
  | cons op rest ih =>
    rw [List.foldl_cons,ih _ (fun x hx => disjoint x (List.mem_cons_of_mem _ hx))]
    exact ite_eq_right (disjoint op (by simp) addr protectedAddr)

-- Each discarded frame consumes one reservation. Even a run of nonlocal
-- exits never requires more than the original depth in cleanup steps.
inductive Pruned (now : Usize) : List Usize → List Usize → Nat → Prop where
  | stop (xs) : Pruned now xs xs 0
  | pop {sp xs ys n} (action : return_stack.action sp now false false = ok .Prune)
      (rest : Pruned now xs ys n) : Pruned now (sp :: xs) ys (n+1)

theorem prune_prefix (now : Usize) (dead live : List Usize)
    (below : ∀ x ∈ dead, x < now) :
    Pruned now (dead ++ live) live dead.length := by
  induction dead with
  | nil => exact .stop _
  | cons x xs ih =>
    exact .pop (strict_prune x now false (below x (by simp))).2
      (ih (fun a ha => below a (List.mem_cons_of_mem _ ha)))

end inline_hook_core

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

theorem cfi_bias (offset : Usize) (pc : BitVec 64) :
    return_stack.bias offset = ok (if offset = 0#usize then 0#usize else 1#usize) ∧
    X86Dispatcher.ordinaryRow = [7,0,16,15,0,224,0] ∧
    pc - (if offset = 0#usize then 0 else 1) + (if offset = 0#usize then 0 else 1) = pc := by
  unfold return_stack.bias
  split_ifs <;> simp [X86Dispatcher.ordinaryRow]

theorem loader_stop (hs : Slice elf.Phdr) (base i : Usize) (slot : U64)
    (limit : 32 ≤ i.val) :
    elf.loaded_slot_loop.body hs base slot i = ok (.done .None) := by
  simp [elf.loaded_slot_loop.body,core.slice.Slice.len,rust_primitives.slice.slice_length,got.PHDR_LIMIT,Nat.not_lt.mpr limit]

theorem loader_first (hs : Slice elf.Phdr) (base : Usize) (slot : U64) (p : elf.Phdr)
    (nonempty : 0 < hs.val.length) (first : Slice.index_usize hs 0#usize = ok p)
    (readable : p.readable_slot base slot = ok true) :
    elf.loaded_slot hs base slot = ok (.Some (UScalar.cast .Usize slot)) := by
  unfold elf.loaded_slot elf.loaded_slot_loop loop
  simp [elf.loaded_slot_loop.body,core.slice.Slice.len,rust_primitives.slice.slice_length,
    nonempty,got.PHDR_LIMIT,first,readable,lift]

end inline_hook_core

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

theorem fast_gpr_indices : abi.fast_gpr false = ok (6#usize,7#usize) ∧
    abi.fast_gpr true = ok (29#usize,31#usize) := ⟨rfl,rfl⟩
end inline_hook_core

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

theorem signal_architecture : abi.sigprocmask false = ok 14#usize ∧
    abi.sigprocmask true = ok 135#usize := by
  simp [abi.sigprocmask,abi.INTEL_SIGPROCMASK,abi.ARM_SIGPROCMASK]

theorem replacement_restores (p : patch.Patch) (arm : Bool) :
    patch.replacement p true arm = ok p.saved := by simp [patch.replacement]

theorem qword_publication (p : patch.Patch) (orig : U64) :
    patch.qword p orig false = patch.atomic_qword orig (p.at &&& 7#usize) p.len p.word := by
  simp [patch.qword,lift]
end inline_hook_core
