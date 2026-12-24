import BpftimeNvAttachImpl.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_nv_attach_impl
set_option linter.concreteInstances false

namespace BpftimeNvAttachImpl

theorem unavailable_code [Platform] (p label out) :
    runtime.unavailable p label out = ok (-19)#i32 := rfl

end BpftimeNvAttachImpl
