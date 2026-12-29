import BpftimeRuntime.Extraction.Funs
namespace bpftime_runtime
open shm.ring core.result

theorem align_up_safe {n a v : Nat} (h : sys.align_up n a = ok (some v)) :
    0 < a ∧ n ≤ v ∧ v < n + a ∧ v % a = 0 ∧ v < 2^64 := by
  simp [sys.align_up, core.num.Usize.checked_next_multiple_of,
    core.num.Usize.next_multiple_of, checked, ok] at h
  obtain ⟨ha, hm, rfl⟩ := h
  unfold roundUp at *
  have d := Nat.div_add_mod (n + a - 1) a
  have m := Nat.mod_lt (n + a - 1) (show 0 < a by omega)
  rw [Nat.mul_comm a] at d
  exact ⟨by omega, by omega, by omega, Nat.mul_mod_left _ _, by omega⟩

theorem ring_new (cap : Nat) :
    Ring.new cap = ok (some cap) ↔ ∃ k : Nat, cap = 2^k := by
  simp [Ring.new, core.num.Usize.is_power_of_two, core.bool.Bool.then_some, ok]
  exact ⟨fun h => ⟨_, h⟩, by rintro ⟨k, rfl⟩; rw [Nat.log2_two_pow]⟩

theorem record_size_safe {h p v : Nat} (eq : Ring.record_size h p = ok (some v)) :
    h + p ≤ v ∧ v < h + p + 8 ∧ v % 8 = 0 ∧ v < 2^64 := by
  unfold Ring.record_size at eq
  cases he : Usize.checked_add h p with
  | none => rw [he] at eq; change some none = some (some v) at eq; simp at eq
  | some n =>
    rw [he] at eq
    have e := align_up_safe (n := n) (a := 8) eq
    simp [Usize.checked_add, checked] at he
    rw [he.2]; exact e.2

theorem large_record_rejected (p : Nat) (hp : 2^30 ≤ p) :
    shm.ring.record_size p = ok (.Err (-7)) := by
  change (if p ≥ 2^30 then some (Result.Err (-7 : Int)) else _) = _
  rw [ite_eq_left hp]

theorem span_safe (cap pos : Nat) (hc : 0 < cap) :
    ∃ off first : Nat, Ring.span cap pos = ok (off,first) ∧ off < cap ∧ off + first = cap := by
  let offset := pos % 18446744073709551616 &&& (cap - 1)
  have le : offset ≤ cap - 1 := Nat.and_le_right
  refine ⟨offset, cap - offset, ?_, by omega, by omega⟩
  simp [Ring.span, lift, UScalar.cast, Usize.checked_sub, show 1 ≤ cap from hc, ok,
    show offset ≤ cap by omega, offset]

theorem end_safe {cap head tail n slack v : Nat}
    (hn : n < 2^64) (h : Ring.end cap head tail n slack = ok (.Ok v)) :
    tail ≤ head ∧ v = head + n ∧ v < 2^64 ∧ slack ≤ cap ∧ v - tail ≤ cap - slack := by
  simp [Ring.end, UScalar.cast, I64.neg, sys.abi.EINVAL, sys.abi.ENOSPC,
    Nat.mod_eq_of_lt (show n < 18446744073709551616 from hn), lift, U64.checked_add, Usize.checked_add, checked,
    core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Usize.checked_sub,
    ok] at h
  have bound := Nat.mod_le (cap - slack) 18446744073709551616
  by_cases ha : head + n < 18446744073709551616 <;> simp [ha] at h
  by_cases ht : head < tail <;> simp [ht] at h
  have ht' : tail ≤ head + n := by omega
  simp [ht'] at h
  split at h <;> simp_all <;> try omega
  split at h <;> simp_all <;> omega

theorem slab_safe (s : shm.segment.Slab) (len : Nat)
    (h : s.valid len = ok (some ())) :
    s.offset &&& 7 = 0 ∧ s.locks ≤ shm.hash.STRIPES ∧
    88 + s.locks * 48 < 2^64 ∧ 88 + s.locks * 48 ≤ s.offset ∧
    s.offset + s.plan.bytes ≤ len := by
  simp [shm.segment.Slab.valid, core.mem.size_of, Usize.checked_mul, Usize.checked_add,
    checked, core.option.Option.Insts.CoreOpsTry_traitTry.branch, core.bool.Bool.then_some,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual,
    Usize.checked_sub, ok, lift, show Layout.bytes sys.lock.RawLock = 48 from rfl,
    show Layout.bytes shm.segment.Slab = 88 from rfl] at h
  by_cases hm : s.locks * 48 < 18446744073709551616 <;> simp [hm] at h
  by_cases ha : 88 + s.locks * 48 < 18446744073709551616 <;> simp [ha] at h
  by_cases hs : s.offset ≤ len <;> simp [hs] at h
  split at h <;> try simp at h
  split at h <;> try simp at h
  split at h <;> try simp at h
  exact ⟨by assumption, Nat.le_of_not_lt (by assumption), ha, by assumption, by simpa [Nat.add_sub_of_le hs] using Nat.add_le_add_left h s.offset⟩

-- The filter in Mapped::slab keeps exactly the view accepted by Slab::valid.
theorem slab_filter (view : Option shm.segment.Slab) (len : Nat) (s : shm.segment.Slab) :
    core.option.Option.filter
      ⟨fun n v => (v.valid n).map Option.isSome⟩ view len = ok (some s) ↔
    view = some s ∧ s.valid len = ok (some ()) := by
  cases view with
  | none => simp [core.option.Option.filter, ok]
  | some v =>
    cases h : v.valid len with
    | none => simp [core.option.Option.filter, h, ok]; rintro rfl; simp [h]
    | some result =>
      cases result <;> simp [core.option.Option.filter, core.bool.Bool.then_some, h, ok]
      · rintro rfl; simp [h]
      · rintro rfl; exact h

-- The ordering check is now directly in Ring.end, after checked addition.
theorem end_filter (cap head tail n slack : Nat) :
    Ring.end cap head tail n slack = ok (.Err (-22)) ↔
      head + n % 2^64 ≥ 2^64 ∨ head < tail := by
  simp [Ring.end, UScalar.cast, I64.neg, sys.abi.EINVAL, sys.abi.ENOSPC,
    lift, U64.checked_add, Usize.checked_add, checked, core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual,
    core.convert.FromSame, Usize.checked_sub, ok]
  by_cases fit : head + n % 18446744073709551616 < 18446744073709551616
  · simp [fit, Nat.not_le.mpr fit]
    by_cases order : head < tail
    · simp [order, Nat.not_le.mpr order]
    simp [order, Nat.le_of_not_lt order, show tail ≤ head + n % 18446744073709551616 by omega]
    by_cases space : slack ≤ cap <;> simp [space]
    split <;> simp
  · simp [fit, Nat.le_of_not_lt fit]

theorem instruction_extent (addr count bytes : Nat) :
    prog.instruction_bytes addr count = ok (some bytes) ↔
      addr ≠ 0 ∧ bytes = count * 8 ∧ bytes < 2^63 ∧ addr + bytes < 2^64 := by
  simp [prog.instruction_bytes, core.mem.size_of, show Layout.bytes bpftime_vm.patch.Insn = 8 from rfl,
    Usize.checked_mul, Usize.checked_add, checked, lift, ok, IScalar.hcast, core.num.Isize.MAX,
    core.option.Option.Insts.CoreOpsTry_traitTry.branch, core.bool.Bool.then_some,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual]
  by_cases mul : count * 8 < 18446744073709551616 <;> simp [mul] <;> try omega
  by_cases add : addr + count * 8 < 18446744073709551616 <;> simp [add] <;> try omega
  split <;> simp_all <;> try omega
  constructor
  · rintro ⟨le, rfl⟩
    exact ⟨rfl, by omega, add⟩
  · rintro ⟨rfl, lt, _⟩
    exact ⟨by omega, rfl⟩

theorem scan_range (start cap : Nat) (small : 2 * cap < 2^64) :
    scan start cap = ok (⟨0,2*cap⟩,(start,cap)) := by
  simp [scan, Usize.checked_mul, checked, small, core.iter.traits.iterator.Iterator.map.default]
  rfl

theorem scan_bounds (start cap i : Nat) (idx : i < 2*cap) (fit : start + 2*cap ≤ 2^64) :
    ∃ j : Nat, j < cap ∧
      scan.closure.Insts.CoreOpsFunctionFnMutTupleUsizePairUsizeBool.call_mut (start,cap) i =
        ok ((j, decide (cap ≤ i)),(start,cap)) ∧
      scan.closure.Insts.CoreOpsFunctionFnOnceTupleUsizePairUsizeBool.call_once (start,cap) i =
        ok (j, decide (cap ≤ i)) := by
  have le : (start + i) &&& (cap - 1) ≤ cap - 1 := Nat.and_le_right
  refine ⟨_, show (start+i) &&& (cap-1) < cap by omega, ?_⟩
  simp [scan.closure.Insts.CoreOpsFunctionFnMutTupleUsizePairUsizeBool.call_mut,
    scan.closure.Insts.CoreOpsFunctionFnOnceTupleUsizePairUsizeBool.call_once,
    Usize.checked_add, checked, Usize.checked_sub, show 1 ≤ cap by omega,
    show start + i < 18446744073709551616 by omega, lift, ok]
  rfl

theorem query_values (t h c : Nat) :
    query t h c 0 = ok (core.num.U64.wrapping_sub h t) ∧
    query t h c 1 = ok (c % 2^64) ∧ query t h c 2 = ok t ∧ query t h c 3 = ok h ∧
    ∀ n : Nat, query t h c (n+4) = ok 0 := by
  exact ⟨rfl, rfl, rfl, rfl, fun _ => rfl⟩

theorem stride_aligned (size : Nat) (hs : size < 2^32) :
    map.dispatch.stride size = ok (roundUp size 8) ∧
    size ≤ roundUp size 8 ∧ roundUp size 8 ≤ 2^32 ∧ roundUp size 8 % 8 = 0 := by
  have h : roundUp size 8 ≤ 2^32 := by unfold roundUp; omega
  simp [map.dispatch.stride, UScalar.cast, core.num.Usize.next_multiple_of, lift, ok,
    checked, Nat.mod_eq_of_lt (show size < 18446744073709551616 by omega),
    show roundUp size 8 < 18446744073709551616 by omega]
  unfold roundUp; omega

theorem map_width (p : map.MapPlan) (slots : Nat) (hs : p.size < 2^32)
    (hc : slots < 2^32) :
    let w := if slots = 0 then p.size else roundUp p.size 8 * slots
    map.dispatch.MapPlan.width p slots = ok w ∧ w < 2^64 ∧ (slots ≠ 0 → w % 8 = 0) := by
  have h := stride_aligned _ hs
  have m := Nat.mul_le_mul h.2.2.1 (show slots ≤ 2^32 - 1 by omega)
  by_cases e : slots = 0
  · simp [map.dispatch.MapPlan.width, e, ok, UScalar.cast]; exact Nat.lt_trans hs (by decide)
  · have le : roundUp p.size 8 * slots < 18446744073709551616 := by omega
    simp [map.dispatch.MapPlan.width, e, h.1, UScalar.cast, lift, ok, Usize.checked_mul,
      checked, Nat.mod_eq_of_lt (show slots < 18446744073709551616 by omega), le]
    rw [Nat.mul_mod, h.2.2.2]; simp

-- The array and queue cases in plan use count.checked_mul(width).
theorem plan_extent (p : map.MapPlan) (hs : p.size < 2^32) (hc : p.slots < 2^32)
    {w bytes : Nat} (width : map.dispatch.MapPlan.width p p.slots = ok w)
    (reserve : Usize.checked_mul p.entries w = some bytes) :
    bytes = p.entries * w ∧ bytes < 2^64 ∧
    (p.slots ≠ 0 → bytes % 8 = 0) ∧
    ∀ row : Nat, row < p.entries → row * w + w ≤ bytes := by
  have h := map_width p p.slots hs hc
  have aligned : p.slots ≠ 0 → w % 8 = 0 := by
    rw [Option.some.inj (width.symm.trans h.1)]
    exact h.2.2
  simp [Usize.checked_mul, checked] at reserve
  obtain ⟨limit,rfl⟩ := reserve
  refine ⟨rfl,limit,?_,?_⟩
  · intro ne
    rw [Nat.mul_mod, aligned ne]
    simp
  · intro row hr
    simpa [Nat.succ_mul] using Nat.mul_le_mul_right w (Nat.succ_le_of_lt hr)

-- The ring allocation has two copies of the page and data extent.
theorem ring_extent (page count : Nat) (hp : page ≤ 2^32) (hc : count < 2^32)
    (ha : page % 8 = 0) (hn : count % 8 = 0) :
    Usize.checked_add page count = some (page + count) ∧
    Usize.checked_mul 2 (page + count) = some (2 * (page + count)) ∧
    (2 * (page + count)) % 8 = 0 := by
  simp [Usize.checked_add, Usize.checked_mul, checked]
  omega

theorem record_payload {p v : Nat} (h : shm.ring.record_size p = ok (.Ok v)) :
    p < 2^30 ∧ 8 + p ≤ v ∧ v % 8 = 0 ∧ v < 2^64 := by
  by_cases big : 2^30 ≤ p
  · rw [large_record_rejected p big] at h
    simp [ok] at h
  · have hlt := Nat.lt_of_not_ge big
    change (if p ≥ 2^30 then some (Result.Err (-7 : Int))
      else (Ring.record_size 8 p).bind (fun o => core.option.Option.ok_or o (-7 : Int))) = _ at h
    rw [ite_eq_right big] at h
    cases e : Ring.record_size 8 p with
    | none => simp [e,ok] at h
    | some o =>
      cases o with
      | none => simp [e,core.option.Option.ok_or,ok] at h
      | some n =>
        simp [e,core.option.Option.ok_or,ok] at h
        subst n
        have spec := record_size_safe e
        exact ⟨hlt,spec.1,spec.2.2⟩
theorem query_available (t h c : Nat) (ordered : t ≤ h) (fits : h - t ≤ c) (hc : c < 2^32) :
    query t h c 0 = ok (h - t) ∧ h - t ≤ c := by
  refine ⟨?_, fits⟩
  rw [(query_values t h c).1]
  unfold core.num.U64.wrapping_sub
  have eq : h % 2^64 + 2^64 - t % 2^64 = h - t ∨
      h % 2^64 + 2^64 - t % 2^64 = h - t + 2^64 := by omega
  rcases eq with e | e <;> rw [e]
  · exact congrArg ok (Nat.mod_eq_of_lt (by omega))
  rw [Nat.add_mod_right,
    Nat.mod_eq_of_lt (show h - t < 2^64 by omega)]
end bpftime_runtime
