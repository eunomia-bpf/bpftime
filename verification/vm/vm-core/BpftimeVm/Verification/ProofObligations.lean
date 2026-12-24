import BpftimeVm.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_vm
set_option linter.concreteInstances false

namespace BpftimeVm

open patch Flat

theorem fields (op regs off imm) :
    insn op regs off imm = ok ⟨op, regs, off, imm⟩ := rfl

theorem source_nibble (i : Insn) (s : U8) (h : Insn.src i = ok s) :
    s.val < 16 := by
  unfold Insn.src at h
  obtain ⟨x, _, h⟩ := bind_ok_inv h
  cases ok_injective h
  rw [UScalar.val_and]
  exact lt_of_le_of_lt Nat.and_le_right (by simp)

theorem source_shift : SRC_SHIFT.val = 4 := by unfold SRC_SHIFT; rfl

theorem decode_opcode (op jt jf k bytes code regs i)
    (hb : core.num.U16.to_le_bytes op = ok bytes)
    (hc : bytes.index_usize 0#usize = ok code) (hr : bytes.index_usize 1#usize = ok regs)
    (h : Insn.classic op jt jf k = ok i) : i.code = code ∧ i.regs = regs := by
  simp [Insn.classic,hb,hc,hr,lift,insn] at h
  step_ok h
  cases ok_injective h
  exact ⟨rfl,rfl⟩

theorem classic_immediate (op jt jf k i) (h : Insn.classic op jt jf k = ok i) :
    i.imm = UScalar.hcast .I32 k := by
  unfold Insn.classic at h
  iterate 4 step_ok h
  simp [lift, insn] at h
  subst i
  rfl

variable [Platform]
open core.ops.range.RangeFromUsize.Insts

omit [Platform] in
theorem reject_invalid_header (valid : Bool) :
    check valid = (if valid then ok (.Some ()) else ok .None) ∧
    bpftime_vm.core.bool.Bool.then_some valid () = check valid := by
  cases valid <;> simp [check,bpftime_vm.core.bool.Bool.then_some]

theorem aot_chunk (n b off opt restore tail back chunk update)
    (hg : core.slice.Slice.get_mut (CoreSliceIndexSliceIndexSliceSlice U8) b {start := off} =
      ok (opt,restore))
    (hb : Platform.branchMut opt = ok (.Continue tail,back))
    (hc : Platform.firstChunkMut n tail = ok (chunk,update)) :
    aot.at n b off = ok (chunk,fun x => restore (back (.Continue (update x)))) := by
  simp [aot.at,hg,hb,hc]

theorem null_destroy [Handles] (vm) (h : Platform.isNull vm = ok true) :
    ubpf.ebpf_destroy vm = ok () := by simp [ubpf.ebpf_destroy,h]

end BpftimeVm
