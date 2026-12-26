import BpftimeRuntime.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_runtime prog.audit
set_option linter.concreteInstances false

namespace Admission
variable [Platform] {T : Type} (it : core.iter.traits.exact_size.ExactSizeIterator T bpftime_vm.patch.Insn)

omit [Platform] in
theorem masks :
    inspect.ELIGIBLE.val = 1 ∧ inspect.TAIL_CALL.val = 2 ∧ inspect.NEEDS_STACK.val = 4 := by
  unfold inspect.ELIGIBLE inspect.TAIL_CALL inspect.NEEDS_STACK
  exact ⟨rfl,rfl,rfl⟩

open inspect.closure.Insts opcodes.closure.Insts
local notation "borrowInsn" => Platform.keyBorrow bpftime_vm.patch.Insn
local notation "selectCall" => CoreOpsFunctionFnTupleU8Bool it
local notation "nextCall" => CoreOpsFunctionFnMutTupleOptionPairUsizeT
  borrowInsn it.iteratorIteratorInst selectCall

omit [Platform] in
theorem call_codes (code : U8) :
    CoreOpsFunctionFnTupleU8Bool.call it () code = ok true ↔
      code.val = 133 ∨ code.val = 141 := by
  unfold CoreOpsFunctionFnTupleU8Bool.call
  split <;> simp_all
  · exact Or.inl rfl
  · exact Or.inr rfl
  · exact ⟨by assumption, by assumption⟩

omit [Platform] in
theorem select_indirect :
    (selectCall).call () 141#u8 = ok true ∧
    CoreOpsFunctionFnMutTupleU8Bool.call_mut it () 141#u8 = ok (true,()) ∧
    (CoreOpsFunctionFnMutTupleU8Bool it).call_mut () 141#u8 = ok (true,()) ∧
    CoreOpsFunctionFnOnceTupleU8Bool.call_once it () 141#u8 = ok true ∧
    (CoreOpsFunctionFnOnceTupleU8Bool it).call_once () 141#u8 = ok true := by
  have sel := (call_codes it 141#u8).mpr (Or.inr rfl)
  simp [CoreOpsFunctionFnOnceTupleU8Bool.call_once,CoreOpsFunctionFnMutTupleU8Bool.call_mut,
    sel]

theorem signal_start (words : T) (flags n e) (hl : it.len words = ok n) (hn : n ≠ 0#usize)
    (he : Platform.enumerate it.iteratorIteratorInst words = ok e) :
    opcodes borrowInsn it.iteratorIteratorInst selectCall words () = ok (e,()) ∧
    inspect it words flags true = inspect_loop it (e,()) flags true SIGNAL_SAFE n inspect.ELIGIBLE := by
  have hop : opcodes borrowInsn it.iteratorIteratorInst selectCall words () = ok (e,()) := by
    simp [opcodes,core.iter.traits.iterator.Iterator.enumerate,he,core.iter.sources.from_fn.from_fn]
    rfl
  exact ⟨hop, by simp [inspect,hl,hn,hop]; apply bind_tc_ok⟩

open core.iter.adapters.enumerate.Enumerate.Insts
-- A wide immediate consumes its payload without treating it as a second opcode.
theorem skip_payload (words pc rest after payload insn)
    (hn : CoreIterTraitsIteratorIteratorPairUsizeClause0_Item.next it.iteratorIteratorInst words =
      ok (.Some (pc,insn), rest)) (hb : (borrowInsn).borrow insn = ok insn) (hc : insn.code = 24#u8)
    (hp : CoreIterTraitsIteratorIteratorPairUsizeClause0_Item.next it.iteratorIteratorInst rest =
      ok (payload,after)) :
    CoreOpsFunctionFnMutTupleOptionPairUsizeT.call_mut_loop.body
      borrowInsn it.iteratorIteratorInst selectCall (words,()) = ok (.cont (after,())) := by
  have skip : CoreOpsFunctionFnTupleU8Bool.call it () 24#u8 = ok false := rfl
  simp [CoreOpsFunctionFnMutTupleOptionPairUsizeT.call_mut_loop.body,hn,hb,hc,hp,
    core.option.Option.Insts.CoreOpsTry_traitTry.branch,
    core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
    skip]

theorem next_result (words rest result)
    (h : CoreOpsFunctionFnMutTupleOptionPairUsizeT.call_mut_loop
      borrowInsn it.iteratorIteratorInst selectCall words = ok (result,rest,())) :
    CoreOpsFunctionFnMutTupleOptionPairUsizeT.call_mut
      borrowInsn it.iteratorIteratorInst selectCall words () = ok (result,(rest,())) ∧
    CoreOpsFunctionFnOnceTupleOptionPairUsizeT.call_once
      borrowInsn it.iteratorIteratorInst selectCall words () = ok result ∧
    (CoreOpsFunctionFnOnceTupleOptionPairUsizeT borrowInsn it.iteratorIteratorInst selectCall).call_once
      words () = ok result := by
  simp [CoreOpsFunctionFnOnceTupleOptionPairUsizeT.call_once,
    CoreOpsFunctionFnMutTupleOptionPairUsizeT.call_mut,h]
  exact ⟨rfl,rfl⟩

open core.iter.sources.from_fn.FromFn.Insts
theorem end_of_input (words rest flags signal required rejected bits)
    (he : CoreIterTraitsIteratorIterator.next nextCall words = ok (.None, rest)) :
    inspect_loop.body it flags signal required words rejected bits =
      ok (.done (rejected,bits)) := by
  simp [inspect_loop.body,he]

open ubpf_jit_safe.closure.Insts
variable (iter : core.iter.traits.iterator.Iterator T bpftime_vm.patch.Insn)
theorem jit_result (words rest b)
    (ha : Platform.all iter (CoreOpsFunctionFnMutTupleInsnBool iter) words () = ok (b,rest)) :
    ubpf_jit_safe iter words = ok b := by
  simp [ubpf_jit_safe,core.iter.traits.iterator.Iterator.all,ha]

omit [Platform] in
theorem single_result (insn b ctx)
    (hc : CoreOpsFunctionFnMutTupleInsnBool.call_mut iter () insn = ok (b,ctx)) :
    CoreOpsFunctionFnOnceTupleInsnBool.call_once iter () insn = ok b ∧
    (CoreOpsFunctionFnOnceTupleInsnBool iter).call_once () insn = ok b := by
  simp [CoreOpsFunctionFnOnceTupleInsnBool.call_once,hc]

theorem indirect_call (words rest flags required rejected bits pc earliest)
    (insn : bpftime_vm.patch.Insn) (hc : insn.code = 141#u8)
    (hn : CoreIterTraitsIteratorIterator.next nextCall words = ok (.Some (pc,insn), rest))
    (hm : Platform.minIndex rejected pc = ok earliest) :
    inspect_loop.body it flags true required words rejected bits = ok (.done (earliest,0#u8)) ∧
    inspect_loop.body it flags false required words rejected bits = ok (.done (rejected,0#u8)) := by
  simp [inspect_loop.body,hn,hc,hm]

omit [Platform] in
theorem backward_jump (insn : bpftime_vm.patch.Insn) (hop : insn.code = 6#u8) (h : insn.imm.val < 0) :
    CoreOpsFunctionFnMutTupleInsnBool.call_mut iter () insn = ok (false,()) := by
  simp [CoreOpsFunctionFnMutTupleInsnBool.call_mut,hop,not_le.mpr h]
  rfl

end Admission
