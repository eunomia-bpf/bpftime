import BpftimeTrap.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_trap
set_option linter.concreteInstances false

namespace BpftimeTrap

open arch Flat
set_option maxHeartbeats 4000000

theorem return_index : isa.RETVAL.val = 10 := by unfold isa.RETVAL; rfl

theorem return_register (r) :
    arch.retval r = r.index_usize 10#usize := by unfold arch.retval isa.RETVAL; rfl

theorem snapshot_ax (r s) (h : isa.snapshot r = ok s) :
    ∃ ax, r.index_usize 13#usize = ok ax ∧ arch.retval s = ok ax := by
  unfold isa.snapshot at h
  iterate 13 step_ok h
  obtain ⟨ax,ha,h⟩ := bind_ok_inv h
  iterate 6 step_ok h
  simp [lift] at h
  subst s
  refine ⟨ax,ha,?_⟩
  rw [return_register]
  rfl

theorem pushes (word bytes op) (hb : core.num.U32.to_le_bytes word = ok bytes)
    (ho : bytes.index_usize 0#usize = ok op) (lo : 80 ≤ op.val) (hi : op.val ≤ 87) :
    isa.decode word = ok (.Some (1#usize, false)) := by
  have a : 0#usize + 1#usize = ok 1#usize := by
    change UScalar.tryMk .Usize (0 + 1) = _
    have nz : System.Platform.numBits ≠ 0 := by have := System.Platform.numBits_eq; omega
    simp [UScalar.tryMk, UScalar.tryMkOpt, UScalar.check_bounds,nz]
  have noRex : ¬ op.val ≤ 79 := by omega
  simp [isa.decode, hb, ho, noRex, core.Usize.Insts.CoreConvertFromBool.from, lo, hi, a]

end BpftimeTrap
