import BpftimeBpfIter.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_bpf_iter
set_option linter.concreteInstances false

namespace BpftimeBpfIter

theorem program_sentinel : linux.registry.PROGRAM.val = -2147483648 := by
  unfold linux.registry.PROGRAM core.num.I32.MIN
  rfl

theorem same_slot [Platform] [bpftime_runtime.Handles] (a b : Usize) (s : linux.registry.Slot) :
    linux.registry.Lease.program (a, s) = linux.registry.Lease.program (b, s) := rfl

end BpftimeBpfIter
