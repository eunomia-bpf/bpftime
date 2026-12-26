import BpftimeHost.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_host
set_option linter.concreteInstances false

namespace BpftimeHost

theorem reject_kind [Platform] {T : Type} (test : core.ops.function.Fn T Platform.CStr Bool)
    (cfg : protocol.Config) (k : I32) (hit : T) (h : cfg.kind ≠ k) :
    protocol.Config.matches test cfg k hit = ok false := by
  rw [protocol.Config.matches, ite_eq_right h]

open protocol.Config.matches
theorem match_predicates [Platform] {T : Type} (test : core.ops.function.Fn T Platform.CStr Bool)
    (hit : T) (word str b) (hs : Platform.cstr word = ok str) (hb : test.call hit str = ok b) :
    closure.Insts.CoreOpsFunctionFnMutTupleShared1CStringBool.call_mut test hit word = ok (b,hit) ∧
    closure_1.Insts.CoreOpsFunctionFnMutTupleShared1CStringBool.call_mut test hit word = ok (b,hit) ∧
    closure.Insts.CoreOpsFunctionFnOnceTupleShared1CStringBool.call_once test hit word = ok b ∧
    closure_1.Insts.CoreOpsFunctionFnOnceTupleShared1CStringBool.call_once test hit word = ok b ∧
    (closure.Insts.CoreOpsFunctionFnOnceTupleShared1CStringBool test).call_once hit word = ok b ∧
    (closure_1.Insts.CoreOpsFunctionFnOnceTupleShared1CStringBool test).call_once hit word = ok b := by
  simp [closure.Insts.CoreOpsFunctionFnOnceTupleShared1CStringBool.call_once,
    closure_1.Insts.CoreOpsFunctionFnOnceTupleShared1CStringBool.call_once,
    closure.Insts.CoreOpsFunctionFnMutTupleShared1CStringBool.call_mut,
    closure_1.Insts.CoreOpsFunctionFnMutTupleShared1CStringBool.call_mut,hs,hb]

end BpftimeHost
