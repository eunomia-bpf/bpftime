import BpftimeAgent.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_agent
set_option linter.concreteInstances false

namespace BpftimeAgent

variable [Platform]

theorem same_process (pid : I32) (cell) (h : OWNER = ok cell)
    (read : Platform.load cell Platform.acquire = ok pid) : child pid = ok false := by
  simp [child, h, read]

theorem idle_child (pid owner : I32) (p s) (hp : OWNER = ok p) (hs : STATE = ok s)
    (ho : Platform.load p Platform.acquire = ok owner)
    (hi : Platform.load s Platform.acquire = ok IDLE) : child pid = ok false := by
  simp [child, hp, hs, ho, hi]

open loader.bpftime_agent_main.closure.Insts
open loader.bpftime_agent_main.closure.closure.Insts

theorem argument (data) (h : Platform.isNull data = ok true) :
    CoreOpsFunctionFnOnceTupleOptionShared1CStr.call_once data () = ok .None ∧
    (CoreOpsFunctionFnOnceTupleShared3CStr).call_once data () = Platform.fromPtr data ∧
    CoreOpsFunctionFnOnceTupleShared3CStr.call_once data () = Platform.fromPtr data := by
  simp [CoreOpsFunctionFnOnceTupleOptionShared1CStr.call_once,h,core.bool.Bool.then]
  rfl

theorem residency [Calls] (data old cell) (started : Bool)
    (hc : loader.bpftime_agent_injected = ok cell)
    (hs : Platform.store cell true Platform.release = ok ())
    (hr : Calls.start_agent CoreOpsFunctionFnOnceTupleOptionShared1CStr data = ok started) :
    loader.bpftime_agent_main data old = ok (if started then 1#i32 else 0#i32) := by
  rw [loader.bpftime_agent_main, hc]
  cases started <;> simp [hs, hr, core.convert.Into.Blanket.into, core.I32.Insts.CoreConvertFromBool.from]

end BpftimeAgent
