import BpftimeRuntime.Extraction.Funs
import BpftimeKernelUserMap.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_kernel_user_map
set_option linter.concreteInstances false

namespace BpftimeKernelUserMap

theorem first (ty count) : maps.next_index ty count .None = ok (.Ok 0#u32) := rfl

theorem perf_invalid (n i : U32) (h : i ≥ n) :
    maps.next_index maps.PERF n (.Some i) = ok (.Err (-22)#i32) := by
  have neg : -. 22#i32 = ok (-22)#i32 := by rfl
  simp [maps.next_index, h, bpftime_attach_common.sys.EINVAL, neg]

theorem absent_successor (i : U32) :
    bpftime_kernel_user_map.core.bool.Bool.then_some false i = ok .None := by
  simp [bpftime_kernel_user_map.core.bool.Bool.then_some]

open maps.layout.closure.Insts
variable [Platform] [Calls] [bpftime_runtime.Handles] [bpftime_runtime.Calls]

omit [Platform] [bpftime_runtime.Handles] [bpftime_runtime.Calls] in
theorem possible_cpus :
    CoreOpsFunctionFnOnceTupleI32.call_once () () = Calls.libbpf_num_possible_cpus ∧
    CoreOpsFunctionFnOnceTupleI32.call_once () () = (CoreOpsFunctionFnOnceTupleI32).call_once () () :=
  ⟨rfl,rfl⟩

theorem same_stride (a : bpftime_runtime.map.MapAttr) (width copies cpus)
    (ht : a.ty = maps.PERCPU)
    (h : maps.layout a = ok (width,copies,cpus)) :
    ∃ n, bpftime_runtime.map.dispatch.stride a.value_size = ok n ∧
      core.num.Usize.saturating_mul n (IScalar.hcast .Usize cpus) = ok width := by
  have ne : maps.PERCPU ≠ maps.ARRAY := by
    unfold maps.PERCPU maps.ARRAY
    intro bad
    contradiction
  simp [maps.layout,ht,ne,lift] at h
  iterate 2 step_ok h
  obtain ⟨n,hn,h⟩ := Flat.bind_ok_inv h
  obtain ⟨_,hw,h⟩ := Flat.bind_ok_inv h
  peel_ok h
  cases ok_injective h
  exact ⟨n,hn,hw⟩

end BpftimeKernelUserMap
