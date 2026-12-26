import BpftimeBuild.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_build
set_option linter.concreteInstances false

namespace BpftimeBuild

theorem output_directory [Platform] (os : Platform.OsString)
    (h : Platform.varOs (Platform.shared Platform.asOs) (toStr "OUT_DIR") = ok (.Some os)) :
    native.out = Platform.path.from os := by
  rw [native.out, h]
  simp [core.option.Option.unwrap, core.convert.Into.Blanket.into]

end BpftimeBuild
