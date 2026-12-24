import BpftimeTextSegmentTransformer.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_text_segment_transformer
set_option linter.concreteInstances false

namespace BpftimeTextSegmentTransformer

theorem slot_bytes : trampoline.COUNT.val * x86_decode.SLOT.val = 8192 := by
  unfold trampoline.COUNT x86_decode.SLOT
  rfl

theorem publication [Platform] [Calls] (cell hook) (h : Calls.HOOK = ok cell) :
    transformer.get_call_hook = Platform.load cell Platform.acquire ∧
    transformer.set_call_hook hook = Platform.store cell hook Platform.release := by
  rw [transformer.get_call_hook, transformer.set_call_hook, h]
  simp

end BpftimeTextSegmentTransformer
