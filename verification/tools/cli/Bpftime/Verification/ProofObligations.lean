import Bpftime.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime
set_option linter.concreteInstances false

namespace Bpftime

theorem interrupt_flag [Platform] (signal : I32) (cell)
    (h : trace.linux.INTERRUPTED = ok cell) :
    trace.linux.interrupt signal = Platform.store cell true Platform.relaxed := by
  rw [trace.linux.interrupt, h]
  simp

end Bpftime
