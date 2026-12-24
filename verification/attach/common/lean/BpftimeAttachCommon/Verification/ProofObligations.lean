import BpftimeAttachCommon.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_attach_common
set_option linter.concreteInstances false

namespace BpftimeAttachCommon

open Flat

theorem read_only (m : Aeneas.Std.Array U8 4#usize)
    (hr : m.index_usize 0#usize = ok 114#u8)
    (hw : m.index_usize 1#usize = ok 45#u8)
    (hx : m.index_usize 2#usize = ok 45#u8) :
    maps.prot m = ok 1#i32 := by
  have a : 0#i32 <<< 1#i32 = ok 0#i32 := by rfl
  have b : 0#i32 <<< 2#i32 = ok 0#i32 := by rfl
  simp [maps.prot, hr, hw, hx, core.I32.Insts.CoreConvertFromBool.from, lift, a, b]
  rfl

theorem disabled (label) : device_program label false false = ok (false, false) := by simp [device_program]

theorem program_offsets [Platform] (p hdr) (h : elf.program p = ok hdr) :
    ∃ s, core.array.Array.as_slice p = ok s ∧
      elf.word s 8#usize 8#usize = ok hdr.offset ∧
      elf.word s 32#usize 8#usize = ok hdr.filesz ∧
      elf.word s 40#usize 8#usize = ok hdr.memsz := by
  unfold elf.program at h
  obtain ⟨s, hs, h⟩ := bind_ok_inv h
  iterate 2 step_ok h
  obtain ⟨_, ho, h⟩ := bind_ok_inv h
  step_ok h
  obtain ⟨_, hf, h⟩ := bind_ok_inv h
  obtain ⟨_, hm, h⟩ := bind_ok_inv h
  cases ok_injective h
  exact ⟨s,hs,ho,hf,hm⟩

theorem displacement_widths (base) :
    displacement 0#u8 5#u8 = ok 4#usize ∧ displacement 1#u8 base = ok 1#usize ∧
    displacement 2#u8 base = ok 4#usize ∧ displacement 3#u8 base = ok 0#usize :=
  ⟨rfl,rfl,rfl,rfl⟩

theorem missing_operand (code i)
    (hg : core.slice.Slice.get (core.Usize.Insts.CoreSliceIndexSliceIndexSliceT U8) code i = ok .None) :
    modrm_end code i = ok .None := by
  rw [modrm_end,hg]
  option_steps

theorem checked_end (n len : Usize) :
    bpftime_attach_common.core.bool.Bool.then_some (n ≤ len) n =
      if n ≤ len then ok (.Some n) else ok .None := by
  by_cases h : n ≤ len <;> simp [bpftime_attach_common.core.bool.Bool.then_some,h]

theorem error_codes : sys.EINVAL.val = 22 ∧ sys.ENOENT.val = 2 := by
  unfold sys.EINVAL sys.ENOENT
  exact ⟨rfl,rfl⟩

end BpftimeAttachCommon
