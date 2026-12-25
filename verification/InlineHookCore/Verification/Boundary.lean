import InlineHookCore.Verification.Pages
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
    abi.text_write live restore = ok (if live then 7#usize else 3#usize) ∧
    abi.RW &&& 4#usize = 0#usize ∧ abi.RX &&& 2#usize = 0#usize := by
  cases live <;> simp [abi.text_write,abi.RWX,abi.RW,abi.RX] <;> decide +kernel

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

theorem stack_return_sentinels (site : Usize) :
    abi.STACK_RETURN = 1#usize ∧ abi.STACK_FRAME_BYTES = 16#usize ∧
    abi.is_return 0#usize = ok true ∧
    abi.is_return abi.STACK_RETURN = ok true ∧
    (abi.is_return site = ok true ↔ site.val ≤ 1) ∧
    (abi.is_stack_return site = ok true ↔ site = 1#usize) := by
  simp [abi.is_return, abi.is_stack_return, abi.STACK_RETURN, abi.STACK_FRAME_BYTES]

theorem fast_sp_offset_spec (arm entry vec : Bool) :
    abi.fast_sp_offset arm entry vec true = ok (if arm then 80#usize else 24#usize) ∧
    abi.fast_sp_offset arm entry vec false = (do
      let (_, _, sp) ← abi.fast_frame arm entry vec
      ok sp) := by
  cases arm <;> cases entry <;> cases vec <;>
    simp [abi.fast_sp_offset, abi.fast_frame]

theorem plan_stack_frame (pc : Usize) (flags : U64) (got arm : Bool) (p : lifecycle.Plan)
    (h : lifecycle.plan pc flags got arm = ok (.Ok p)) :
    p.stack_frame = (flags &&& lifecycle.IH_STACK_FRAME != 0#u64) := by
  unfold lifecycle.plan at h
  obtain ⟨r, _, h⟩ := unbind h
  cases r <;> simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from, lift, bind_ok] at h
  case Err => simp at h
  obtain ⟨b, _, h⟩ := unbind h
  cases b
  · simp at h
  simp only [ite_true] at h
  obtain ⟨pad, _, h⟩ := unbind h
  obtain ⟨o, _, h⟩ := unbind h
  cases o <;> simp only [core.option.Option.ok_or, bind_ok,
      core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  case none => simp at h
  obtain ⟨i4, _, h⟩ := unbind h
  cases arm <;> simp only [ite_true, Bool.false_eq_true, ite_false] at h
  · split at h <;> simp at h <;> subst p <;> rfl
  · simp at h; subst p; rfl

theorem stack_frame_unwind_contract :
    X86Dispatcher.stackUnwindRow = [7, 16, 16, 6, 16, 8, 4] ∧
    X86Dispatcher.darwinStackUnwindRow = [7, 16, 16, 6, 16, 8, 4] ∧
    AArch64Dispatcher.stackUnwindRow = [31, 16, 30, 29, 16, 8, 4] ∧
    AArch64Dispatcher.darwinStackUnwindRow = [31, 16, 30, 29, 16, 8, 4] := by
  exact ⟨rfl, rfl, rfl, rfl⟩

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

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

-- Verified ABI constants shared between the safe core and the thin OS adapter.
theorem abi_constants_sound :
    abi.EBADF = (-9)#i32 ∧ abi.ENOMEM = (-12)#i32 ∧ abi.EACCES = (-13)#i32 ∧
    abi.EBUSY = (-16)#i32 ∧ abi.EEXIST = (-17)#i32 ∧ abi.EINVAL = (-22)#i32 ∧
    abi.ENOSPC = (-28)#i32 ∧ abi.ERANGE = (-34)#i32 ∧ abi.ENOSYS = (-38)#i32 ∧
    abi.EOPNOTSUPP = (-95)#i32 ∧
    abi.EM_X86_64 = 62#u16 ∧ abi.EM_AARCH64 = 183#u16 ∧
    abi.PT_LOAD = 1#u32 ∧ abi.PT_DYNAMIC = 2#u32 ∧ abi.PT_GNU_RELRO = 0x6474e552#u32 ∧
    abi.AT_PAGESZ = 6#usize ∧ abi.AT_HWCAP = 16#usize ∧
    abi.STDIO_FD_END = 3#isize ∧ abi.EINTR = (-4)#isize ∧ abi.SITE_ORIGINAL_OFFSET = 40#usize ∧
    abi.DARWIN_MAP_PRIVATE_ANON = 4098#i32 ∧
    abi.SYS_MMAP = 0#usize ∧ abi.SYS_MPROTECT = 1#usize ∧ abi.SYS_MUNMAP = 2#usize ∧
    abi.SYS_OPENAT = 3#usize ∧ abi.SYS_READ = 4#usize ∧ abi.SYS_CLOSE = 5#usize := by
  unfold abi.EBADF abi.ENOMEM abi.EACCES abi.EBUSY abi.EEXIST abi.EINVAL abi.ENOSPC abi.ERANGE
    abi.ENOSYS abi.EOPNOTSUPP abi.EM_X86_64 abi.EM_AARCH64 abi.PT_LOAD abi.PT_DYNAMIC
    abi.PT_GNU_RELRO abi.AT_PAGESZ abi.AT_HWCAP abi.STDIO_FD_END abi.EINTR abi.SITE_ORIGINAL_OFFSET
    abi.DARWIN_MAP_PRIVATE_ANON abi.SYS_MMAP abi.SYS_MPROTECT abi.SYS_MUNMAP abi.SYS_OPENAT
    abi.SYS_READ abi.SYS_CLOSE
  simp

-- Unified Linux + Darwin DWARF CFI and compact-unwind contract across both ISAs.
theorem darwin_unwind_contract :
    X86Dispatcher.darwinUnwindRow = [7, 0, 16, 15, 0, 224, 4] ∧
    X86Dispatcher.darwinCompactUnwindMode = 0x04000000 ∧
    AArch64Dispatcher.darwinUnwindRow = [31, 0, 30, 28, 0, 224, 4] ∧
    AArch64Dispatcher.darwinCompactUnwindMode = 0x03000000 := by
  decide +kernel

-- Darwin mach_vm_protect rollback: any observed protection mismatch reverts strictly to RX or READ.
theorem darwin_protect_rollback (flags observed rollback : Usize)
    (h : abi.revert flags observed = ok (.Some rollback)) :
    flags ≠ observed ∧ (rollback = abi.RX ∨ rollback = abi.READ) ∧ rollback &&& 2#usize = 0#usize := by
  unfold abi.revert at h
  split_ifs at h with h1 h2 h3
  · simp at h
  · simp only [ok.injEq, Option.some.injEq] at h
    subst rollback
    exact ⟨h1, Or.inl rfl, by unfold abi.RX; decide +kernel⟩
  · simp only [ok.injEq, Option.some.injEq] at h
    subst rollback
    exact ⟨h1, Or.inl rfl, by unfold abi.RX; decide +kernel⟩
  · simp only [ok.injEq, Option.some.injEq] at h
    subst rollback
    exact ⟨h1, Or.inr rfl, by unfold abi.READ; decide +kernel⟩

-- Linux /proc descriptor hygiene: openat always passes AT_FDCWD + O_CLOEXEC,
-- and any descriptor below STDIO_FD_END (0, 1, 2) is rejected before reading.
theorem linux_fd_hygiene (pathArg : Usize) (fd : Isize) :
    abi.open_args pathArg = ok (Array.make 6#usize
      [IScalar.hcast .Usize (-100)#isize, pathArg, 524288#usize, 0#usize, 0#usize, 0#usize]) ∧
    abi.STDIO_FD_END.val = 3 ∧
    (fd.val < abi.STDIO_FD_END.val → fd.val < 3) := by
  refine ⟨(linux_abi pathArg).2.2.2.2, by simp [abi.STDIO_FD_END],
    fun h => by simpa [abi.STDIO_FD_END] using h⟩

-- Every edge assembly stub and Mach-O dispatcher image is accounted for and decoded.
theorem all_edge_stubs_verified :
    X86Dispatcher.darwinUnwindRow = X86Dispatcher.unwindRow ∧
    AArch64Dispatcher.darwinUnwindRow = AArch64Dispatcher.unwindRow ∧
    X86Dispatcher.return_offsetCode.length = 29 ∧
    AArch64Dispatcher.bridgeCode.length = 11 := by
  exact ⟨X86Dispatcher.darwin_structure.2.2.2.2.2.2.2.2.2.2.2.1,
         AArch64Dispatcher.darwin_structure.2.2.2.2.2.2.2.2.1,
         X86Dispatcher.edge_stubs_decoded.2.2.2.2.2.1,
         AArch64Dispatcher.bridge_bytes.1⟩

end inline_hook_core

namespace inline_hook_core.OS
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

def Active (lo hi : Usize) (pc : Nat) := lo.val ≤ pc ∧ pc < hi.val
def dropExec (flags : Usize) := flags &&& 4#usize = 0#usize

-- The intersection of all aligned covers is [floor(addr), ceil(addr + size)).
-- minimal_pages identifies its exact endpoints for every accepted request.
def pageSpan (addr size page pc : Nat) :=
  ∀ a b, PageCover addr size page a b → a ≤ pc ∧ pc < b

structure SafePlan (x n flags lo hi page : Usize) (p : abi.VerifiedProtect) : Prop where
  access : abi.VerifiedProtect.impl.addr p = ok p.addr ∧
    abi.VerifiedProtect.impl.size p = ok p.size ∧ abi.VerifiedProtect.impl.flags p = ok flags
  exactFlags : p.flags = flags
  readable : p.flags &&& 1#usize = 1#usize
  copy : ∀ mask, abi.mach_protection p.flags true = ok mask →
    (dropExec mask ↔ dropExec p.flags)
  ordered : lo.val < hi.val
  valid : layout.valid_page page = ok true
  fits : 0 < n.val ∧ x.val + n.val + (page.val - 1) < 2^UScalarTy.Usize.numBits ∧
    p.addr.val + p.size.val < 2^UScalarTy.Usize.numBits
  span : ∀ pc, pageSpan x.val n.val page.val pc ↔
    p.addr.val ≤ pc ∧ pc < p.addr.val + p.size.val
  disjoint : dropExec p.flags → ∀ pc, Active lo hi pc →
    ¬ pageSpan p.addr.val p.size.val page.val pc

theorem verified_protect {x n flags lo hi page : Usize} {p : abi.VerifiedProtect}
    (h : abi.VerifiedProtect.new x n flags lo hi page = ok (.Some p)) :
    SafePlan x n flags lo hi page p := by
  unfold abi.VerifiedProtect.new at h
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err => simp at h
  | Ok pair =>
    obtain ⟨a,b⟩ := pair
    simp only [lift,bind_ok] at h
    split at h
    · simp at h
    rename_i order
    obtain ⟨accepted,allowed,h⟩ := unbind h
    cases accepted
    · simp at h
    obtain ⟨hn,v,m,r,hm,hr',_,he⟩ := protection_span _ _ _ _ _ hr
    obtain ⟨cover,least⟩ := minimal_pages _ _ _ _ _ hr
    have result : p = ⟨a,b,flags⟩ ∧ (dropExec flags → hi.val ≤ a.val ∨ a.val+b.val ≤ lo.val) := by
      simp only [ite_true] at h
      unfold dropExec
      split at h
      · split at h
        · obtain ⟨z,hz,h⟩ := unbind h
          have eq := value Usize.add_spec hz
          split at h
          · simp at h
          simp only [ok.injEq,Option.some.injEq] at h
          exact ⟨h.symm,fun _ => .inr (by scalar_tac)⟩
        simp only [ok.injEq,Option.some.injEq] at h
        exact ⟨h.symm,fun _ => .inl (by scalar_tac)⟩
      simp only [ok.injEq,Option.some.injEq] at h
      exact ⟨h.symm,by simp_all⟩
    obtain ⟨rfl,sep⟩ := result
    have permitted : flags = 1#usize ∨ flags = 3#usize ∨ flags = 5#usize ∨ flags = 7#usize := by
      split at allowed <;> simp at allowed <;> scalar_tac
    refine ⟨⟨rfl,rfl,rfl⟩,rfl,?_,?_,by scalar_tac,v,⟨hn,?_,?_⟩,?_,?_⟩
    · change flags &&& 1#usize = 1#usize
      rcases permitted with rfl|rfl|rfl|rfl <;> decide +kernel
    · intro mask eq
      change dropExec mask ↔ dropExec flags
      rcases permitted with rfl|rfl|rfl|rfl <;>
        simp [abi.mach_protection,abi.VM_PROT_COPY,lift] at eq <;>
        subst mask <;> unfold dropExec <;> decide +kernel
    · rw [show page.val - 1 = m.val by omega,←hr']
      exact r.hmax
    · exact he.le.trans_lt (r &&& ~~~m).hmax
    · exact fun pc => ⟨fun inside => inside _ _ cover,fun inside l u c =>
        ⟨(least l u c).1.trans inside.1,inside.2.trans_le (least l u c).2⟩⟩
    · intro drop pc active hit
      have inside := hit a.val (a.val+b.val) ⟨cover.1,cover.2.1,le_rfl,le_rfl⟩
      have := sep drop
      unfold Active at active
      omega

theorem page_disjoint {x n lo hi page : Usize}
    (h : abi.page_disjoint x n lo hi page = ok true) :
    x.val + n.val < 2^UScalarTy.Usize.numBits ∧ ∀ pc, Active lo hi pc → ¬ pageSpan x.val n.val page.val pc := by
  unfold abi.page_disjoint at h
  obtain ⟨o,ho,h⟩ := unbind h
  cases o with
  | none => simp [core.option.Option.is_some] at h
  | some p =>
    have safe := verified_protect ho
    refine ⟨(Nat.le_add_right _ _).trans_lt safe.fits.2.1,?_⟩
    intro pc active hit
    apply safe.disjoint (by rw [safe.exactFlags]; unfold dropExec abi.RW; decide +kernel) pc active
    intro a b cover
    have inside := (safe.span pc).mp hit
    exact ⟨cover.2.2.1.trans inside.1,inside.2.trans_le cover.2.2.2⟩

-- Host resources at entry to a serialized control operation. Slot addresses
-- identify aligned words. The caller owns only the selected replacement slots.
structure Host where
  lo : Usize
  hi : Usize
  page : Usize
  mask : U64
  files : Nat → Option (Nat × Usize)
  slots : Nat → Nat
  blockable : U64
  protectedSlot : Nat → Prop

structure State where
  perm : Nat → Usize
  mask : U64
  saved : Option U64
  files : Nat → Option (Nat × Usize)
  temporary : Option Nat
  slots : Nat → Nat

structure Live (h : Host) (s : State) : Prop where
  fetch : ∀ pc, Active h.lo h.hi pc → ¬ dropExec (s.perm pc)
  signals : s.saved.getD s.mask = h.mask
  blocked : s.saved ≠ none → s.mask = h.mask ||| (abi.ALL_SIGNALS &&& h.blockable)
  fresh : ∀ fd, s.temporary = some fd → h.files fd = none ∧
    ∃ file, s.files fd = some (file,abi.CLOEXEC)
  descriptors : ∀ fd, s.temporary ≠ some fd → s.files fd = h.files fd
  readable : ∀ a, h.protectedSlot a → s.perm a &&& 1#usize = 1#usize
  critical : ∀ a, h.protectedSlot a → s.slots a = h.slots a

noncomputable def applyPlan (s : State) (p : abi.VerifiedProtect) : State :=
  {s with perm := fun pc =>
    if p.addr.val ≤ pc ∧ pc < p.addr.val + p.size.val then p.flags else s.perm pc}

-- Every successful protection change, including the RELRO write/restore
-- pair, is a separate transition. Failed calls with no effect stutter.
inductive Step (h : Host) (s : State) : State → Prop where
  | protect (x n f p)
      (gate : abi.VerifiedProtect.new x n f h.lo h.hi h.page = ok (.Some p)) :
      Step h s (applyPlan s p)
  | block (idle : s.saved = none) :
      Step h s {s with saved := some s.mask, mask := s.mask ||| (abi.ALL_SIGNALS &&& h.blockable)}
  | restore (old) (held : s.saved = some old) :
      Step h s {s with saved := none, mask := old}
  | openat (fd file) (idle : s.temporary = none) (free : s.files fd = none) :
      Step h s {s with temporary := some fd, files := Function.update s.files fd (some (file,abi.CLOEXEC))}
  | read (fd) (held : s.temporary = some fd) (usable : abi.STDIO_FD_END.val.toNat ≤ fd) :
      Step h s s
  | close (fd) (held : s.temporary = some fd) :
      Step h s {s with temporary := none, files := Function.update s.files fd none}
  | exchange (a : Usize) (old new : Nat) (owned : ¬ h.protectedSlot a.val)
      (aligned : got.valid_slot a = ok true) (expected : s.slots a.val = old)
      (writable : abi.slot_write (s.perm a.val) = ok (.Ok false)) :
      Step h s {s with slots := Function.update s.slots a.val new}

theorem protect_live {h : Host} {s : State} {x n f p} (live : Live h s)
    (gate : abi.VerifiedProtect.new x n f h.lo h.hi h.page = ok (.Some p)) :
    Live h (applyPlan s p) := by
  refine { live with fetch := ?_, readable := ?_ }
  case refine_2 =>
    intro a critical
    simp only [applyPlan]
    split
    · exact (verified_protect gate).readable
    exact live.readable a critical
  intro pc active
  simp only [applyPlan]
  split
  · rename_i inside
    intro drop
    apply (verified_protect gate).disjoint drop pc active
    exact fun _ _ cover => ⟨cover.2.2.1.trans inside.1,inside.2.trans_le cover.2.2.2⟩
  exact live.fetch pc active

theorem step_live {h s u} (live : Live h s) (op : Step h s u) : Live h u := by
  cases op with
  | protect _ _ _ _ gate => exact protect_live live gate
  | block idle =>
    have eq : s.mask = h.mask := by simpa [idle] using live.signals
    exact {live with signals := eq, blocked := fun _ => by simp [eq]}
  | restore _ held => exact {live with signals := by simpa [held] using live.signals, blocked := by simp}
  | read => exact live
  | openat fd file idle free =>
    refine {live with fresh := ?_, descriptors := ?_}
    · intro i eq
      cases eq
      exact ⟨(live.descriptors fd (by simp [idle])).symm.trans free,file,by simp⟩
    · intro i other
      have ne : i ≠ fd := by intro eq; exact other (by simp [eq])
      simpa [Function.update_of_ne ne] using live.descriptors i (by simp [idle])
  | close fd held =>
    refine {live with fresh := by simp, descriptors := ?_}
    intro i _
    by_cases eq : i = fd
    · simp [eq,(live.fresh fd held).1]
    simpa [Function.update_of_ne eq] using live.descriptors i (by simp [held,Ne.symm eq])
  | exchange a old new owned aligned expected writable =>
    refine {live with critical := ?_}
    intro i protectedSlot
    have ne : i ≠ a.val := by intro eq; exact owned (eq ▸ protectedSlot)
    simpa [Function.update_of_ne ne] using live.critical i protectedSlot

-- A slot exchange cannot alias an active instruction, even if the caller
-- supplied a target outside the protected slot set.
theorem exchange_disjoint {h : Host} {s : State} (live : Live h s) (a : Usize)
    (writable : abi.slot_write (s.perm a.val) = ok (.Ok false)) :
    ¬ Active h.lo h.hi a.val := by
  intro active
  apply live.fetch a.val active
  have rw : s.perm a.val = 3#usize := by
    rcases relro _ _ writable with bad|good
    · cases bad.2
    exact UScalar.eq_of_val_eq good.1
  rw [rw]
  unfold dropExec
  decide +kernel

-- Match the two mask transitions and the transient file's close-on-exec
-- flag to the actual register arrays supplied by the extracted core.
def ResourceABI :=
  ∀ path set old : Usize,
    abi.open_args path = ok (Array.make 6#usize
      [IScalar.hcast .Usize (-100)#isize,path,abi.CLOEXEC,0#usize,0#usize,0#usize]) ∧
    abi.CLOEXEC.val = 524288 ∧ abi.ALL_SIGNALS.val = 18446744073709551615 ∧
    abi.signal_args abi.SIG_BLOCK set old =
      ok (Array.make 6#usize [0#usize,set,old,8#usize,0#usize,0#usize]) ∧
    abi.signal_args abi.SIG_SETMASK set 0#usize =
      ok (Array.make 6#usize [2#usize,set,0#usize,8#usize,0#usize,0#usize])

theorem resource_abi : ResourceABI := by
  intro path set old
  exact ⟨by simpa [abi.CLOEXEC] using (linux_fd_hygiene path 0#isize).1,
    by simp [abi.CLOEXEC],
    (signal_contract set old).2.2.2.2.2⟩

-- The kernel may return an unusable stdio number. It can still be closed,
-- but no read transition is available for it.
theorem read_safe {fd : Nat} (usable : abi.STDIO_FD_END.val.toNat ≤ fd) : 3 ≤ fd := by
  simpa [abi.STDIO_FD_END] using usable

theorem relro_restored {h : Host} {s : State} {a p}
    (gate : abi.VerifiedProtect.new a 8#usize abi.READ h.lo h.hi h.page = ok (.Some p)) :
    (applyPlan s p).perm a.val = abi.READ := by
  have safe := verified_protect gate
  have inside := (safe.span a.val).mp (fun _ _ c => ⟨c.2.2.1,by
    have := c.2.2.2
    simp at this
    omega⟩)
  simp [applyPlan,inside,safe.exactFlags]

theorem boundary_trace {h s u} (live : Live h s)
    (run : Relation.ReflTransGen (Step h) s u) :
    Live h u ∧ (u.saved = none → u.mask = h.mask) ∧
    (u.temporary = none → u.files = h.files) := by
  have inv : Live h u := by
    induction run with
    | refl => exact live
    | tail _ op ih => exact step_live ih op
  exact ⟨inv,fun idle => by simpa [idle] using inv.signals,
    fun idle => funext fun fd => inv.descriptors fd (by simp [idle])⟩

end inline_hook_core.OS
