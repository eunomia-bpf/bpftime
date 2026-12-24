import BpftimeObject.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_object
set_option linter.concreteInstances false

namespace BpftimeObject

variable [Platform] [Calls]

theorem open_path (p : ConstRawPtr I8) (q b) (hc : Platform.castMut p = ok q)
    (h : Platform.isNull q = ok b) :
    bpftime_object_open p = if b then ok .None else Calls.bpf_object__open p := by
  cases b <;> simp [bpftime_object_open, hc, core.ptr.non_null.NonNull.new, h] <;> option_steps

theorem close_result (obj) : bpftime_object_close obj = Calls.bpf_object__close obj := rfl

end BpftimeObject
