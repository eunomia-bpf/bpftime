import BpftimeFrida.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_frida
set_option linter.concreteInstances false

namespace BpftimeFrida

theorem hook_codes : entry.LEAVE.val = 7 ∧ OVERRIDE.val = 1008 ∧ entry.ENOMEM.val = -12 := by
  unfold entry.LEAVE OVERRIDE entry.ENOMEM
  exact ⟨rfl, rfl, rfl⟩

theorem program_counter (cpu regs) (h : entry.registers cpu = ok regs) :
    cpu.index_usize 0#usize = regs.index_usize 16#usize := by
  unfold entry.registers at h
  obtain ⟨ip,hi,h⟩ := Flat.bind_ok_inv h
  iterate 16 step_ok h
  cases ok_injective h
  rw [hi]
  rfl

end BpftimeFrida
