import BpftimeSyscallTrace.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_syscall_trace
set_option linter.concreteInstances false

namespace BpftimeSyscallTrace

open syscall_table Flat

theorem encode_fields [Platform] (p : Probe) (n) (h : Probe.word p = ok n) :
    ∃ a b c d, Platform.fromBytes (Aeneas.Std.Array.make 8#usize
      [a,b,c,d,UScalar.cast_fromBool .U8 p.enter,p.event,p.abi,0#u8]) = ok n := by
  unfold Probe.word at h
  iterate 5 step_ok h
  simp [lift] at h
  exact ⟨_,_,_,_,h⟩

theorem decode_fields [Platform] (n p) (h : Probe.from_word n = ok p) :
    ∃ bytes, Platform.wordBytes n = ok bytes ∧
      bytes.index_usize 5#usize = ok p.event ∧ bytes.index_usize 6#usize = ok p.abi := by
  unfold Probe.from_word at h
  obtain ⟨bytes,hb,h⟩ := bind_ok_inv h
  iterate 5 step_ok h
  obtain ⟨_,he,h⟩ := bind_ok_inv h
  obtain ⟨_,ha,h⟩ := bind_ok_inv h
  step_ok h
  cases ok_injective h
  exact ⟨_,hb,he,ha⟩

end BpftimeSyscallTrace
