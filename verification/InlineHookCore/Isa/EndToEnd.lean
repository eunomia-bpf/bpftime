import InlineHookCore.Isa.X86Relocation
import InlineHookCore.Isa.ArmRelocation

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM

set_option maxHeartbeats 2000000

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
  exact intel_built_steps _ _ _ _ _ _ built ready running rfl image saved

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
  exact fast_intel_steps _ _ _ _ _ _ built ready running rfl image

end inline_hook_core
