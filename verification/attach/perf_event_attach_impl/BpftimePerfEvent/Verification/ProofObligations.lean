import BpftimePerfEvent.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_perf_event
set_option linter.concreteInstances false

namespace BpftimePerfEvent

theorem rotate (cursor len start next : Usize) (nz : len.val ≠ 0)
    (h : linux.sample.advance cursor len = ok (start,next)) :
    start.val < len.val ∧ next.val < len.val := by
  unfold linux.sample.advance at h
  obtain ⟨_,hs,h⟩ := Flat.bind_ok_inv h
  obtain ⟨inc,_,h⟩ := Flat.bind_ok_inv h
  obtain ⟨_,hn,h⟩ := Flat.bind_ok_inv h
  cases ok_injective h
  have a := UScalar.rem_spec cursor nz
  rw [hs] at a
  have b := UScalar.rem_spec inc nz
  rw [hn] at b
  simp at a b
  constructor <;> apply lt_of_eq_of_lt (by first | exact a | exact b) <;>
    exact Nat.mod_lt _ (Nat.pos_of_ne_zero nz)

theorem ring_rounding [Platform] (sz stack page n)
    (h : linux.sample.min_ring_pages sz stack page = ok n) :
    ∃ q m : Usize, q + 1#usize = ok m ∧ Platform.nextPower m = ok n := by
  unfold linux.sample.min_ring_pages at h
  iterate 4 step_ok h
  obtain ⟨_,ha,h⟩ := Flat.bind_ok_inv h
  exact ⟨_,_,ha,h⟩

end BpftimePerfEvent
