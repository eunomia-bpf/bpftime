import Bpftimetool.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftimetool
set_option linter.concreteInstances false

namespace Bpftimetool

theorem perf_kinds (t : I32) (h : shm_json.perf_type t = ok .None) :
    t.val ≠ 1 ∧ t.val ≠ 2 ∧ t.val ≠ 6 ∧ t.val ≠ 7 ∧
    t.val ≠ 1008 ∧ t.val ≠ 1009 ∧ t.val ≠ 8 ∧ t.val ≠ 9 := by
  unfold shm_json.perf_type at h
  split at h <;> simp_all
  exact ⟨by assumption,by assumption,by assumption,by assumption,by assumption,by assumption,by assumption,by assumption⟩

end Bpftimetool
