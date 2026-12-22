import InlineHookCore.Verification.Planning

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 2000000

theorem header_extent (h : Slice U8) (off : Usize) (n : U16)
    (okh : elf.headers h = ok (.Ok (off,n))) : 58 ≤ h.length := by
  unfold elf.headers at okh
  iterate 3
    obtain ⟨_,_,okh⟩ := unbind okh
  split at okh
  · simp at okh
  obtain ⟨_,_,okh⟩ := checked_read okh
  obtain ⟨_,_,okh⟩ := unbind okh
  split at okh
  · simp at okh
  exact (checked_read okh).1

theorem elf_word (b : Slice U8) (p : Usize) (v : U32)
    (h : elf.u32at b p = ok (.Ok v)) : p.val + 4 ≤ b.length := by
  unfold elf.u32at at h
  exact (checked_read h).1

theorem elf_doubleword (b : Slice U8) (p : Usize) (v : U64)
    (h : elf.u64at b p = ok (.Ok v)) : p.val + 8 ≤ b.length := by
  unfold elf.u64at at h
  exact (checked_read h).1

theorem metadata_policy (p : elf.Phdr) :
    elf.Phdr.metadata p = ok true ↔
    (p.kind = 1#u32 ∧ p.flags &&& 6#u32 = 4#u32) ∨ p.kind = 1685382482#u32 := by
  simp only [elf.Phdr.metadata, lift, bind_ok]
  split_ifs <;> simp_all

theorem readable_pointer (p : elf.Phdr) (base : Usize) (slot : U64)
    (h : elf.Phdr.readable_slot p base slot = ok true) :
    ∃ start : U64, start.val = (UScalar.cast .U64 base).val + p.vaddr.val ∧
      start.val ≤ slot.val ∧ slot.val + 8 ≤ start.val + p.memsz.val ∧ start.val + p.memsz.val < 2^64 := by
  simp only [elf.Phdr.readable_slot, lift, bind_ok] at h
  split at h
  · simp at h
  split at h
  · simp at h
  obtain ⟨x,hx,h⟩ := unbind h
  cases x with
  | none => simp at h
  | some a => exact ⟨a, checked_sum _ _ _ hx, slot_in_segment _ _ _ h⟩

theorem load_extent (p : elf.Phdr) (base ptr : Usize)
    (h : elf.Phdr.address p base = ok (.Some ptr)) :
    ptr.val = base.val + (UScalar.cast .Usize p.vaddr).val ∧
    ∃ last : Usize, last.val = ptr.val + (UScalar.cast .Usize p.memsz).val := by
  simp only [elf.Phdr.address, lift, bind_ok] at h
  obtain ⟨x,hx,h⟩ := unbind h
  cases x <;> simp [core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual] at h
  obtain ⟨y,hy,h⟩ := unbind h
  cases y <;> simp [core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual] at h
  subst ptr
  exact ⟨checked_size _ _ _ hx, _, checked_size _ _ _ hy⟩

theorem lookup_span (b : Slice U8) (addr len perm : Usize)
    (h : maps.lookup b addr len = ok (.Ok perm)) :
    ∃ stop : Usize, stop.val = addr.val + len.val ∧
      maps.lookup_loop 0#usize b addr stop = ok (.Ok perm) := by
  unfold maps.lookup at h
  obtain ⟨o,ho,h⟩ := unbind h
  cases o <;> simp [core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  exact ⟨_,checked_size _ _ _ ho,h⟩

theorem distance_exact (a b d : Usize) (h : maps.distance a b = ok d) :
    d.val = a.val - b.val + (b.val - a.val) := by
  unfold maps.distance at h
  split at h <;> have := value Usize.sub_spec h <;> omega

theorem raw_state (v : Usize) :
    lifecycle.decode v = (match v.val with
      | 0 => ok (.Ok .Prepared)
      | 1 => ok (.Ok .Enabled)
      | 2 => ok (.Ok .Disabled)
      | 3 => ok (.Ok .Reclaimed)
      | _ => ok (.Err .Invalid)) := by
  unfold lifecycle.decode
  split <;> split <;> simp_all

theorem pointer_relocations (m : U16) (k : U32) :
    elf.pointer_kind m k = ok true ↔
    (m.val = 62 ∧ (k.val = 6 ∨ k.val = 7)) ∨
    (m.val = 183 ∧ (k.val = 1025 ∨ k.val = 1026)) := by
  unfold elf.pointer_kind
  have h6 : (6#32#uscalar : U32).val = 6 := rfl
  have h7 : (7#32#uscalar : U32).val = 7 := rfl
  have h1025 : (1025#32#uscalar : U32).val = 1025 := rfl
  have h1026 : (1026#32#uscalar : U32).val = 1026 := rfl
  have h62 : (62#16#uscalar : U16).val = 62 := rfl
  have h183 : (183#16#uscalar : U16).val = 183 := rfl
  split <;> (try split) <;> simp_all

theorem rela_size (s : Usize) (h : elf.table_size s = ok true) :
    s.val % 24 = 0 ∧ s.val ≤ 25165824 := by
  unfold elf.table_size at h
  obtain ⟨r,hr,h⟩ := unbind h
  have := value (Usize.rem_spec s) hr
  split at h
  case isFalse => simp at h
  obtain ⟨c,hc,h⟩ := unbind h
  have := value Usize.mul_spec hc
  simp at h
  scalar_tac

theorem aux_pair (data : Slice Usize) (key res i : Usize)
    (h : layout.aux_loop data key i = ok (.Ok res)) :
    ∃ a b : Usize, i.val ≤ a.val ∧ b.val = a.val + 1 ∧
    Slice.index_usize data a = ok key ∧ Slice.index_usize data b = ok res := by
  unfold layout.aux_loop at h
  unfold loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  unfold layout.aux_loop.body at hs
  obtain ⟨b,hb,hs⟩ := unbind hs
  have := value Usize.add_spec hb
  obtain ⟨n,_,hs⟩ := unbind hs
  split at hs
  case isFalse => simp at hs; subst step; simp at h
  obtain ⟨k,hk,hs⟩ := unbind hs
  split at hs
  · obtain ⟨v,hv,hs⟩ := unbind hs
    simp at hs
    subst step
    simp at h
    subst v
    subst k
    exact ⟨i,b,by omega,by scalar_tac,hk,hv⟩
  obtain ⟨j,hj,hs⟩ := unbind hs
  have := value Usize.add_spec hj
  simp at hs
  subst step
  obtain ⟨a,b,ha,hb,hs⟩ := aux_pair data key res j h
  exact ⟨a,b,by scalar_tac,hb,hs⟩
termination_by Usize.max - i.val
decreasing_by scalar_tac

theorem aux_success (data : Slice Usize) (key res : Usize)
    (h : layout.aux data key = ok (.Ok res)) :
    ∃ a b : Usize, b.val = a.val + 1 ∧ Slice.index_usize data a = ok key ∧
      Slice.index_usize data b = ok res := by
  obtain ⟨a,b,_,hs⟩ := aux_pair _ _ _ 0#usize h
  exact ⟨a,b,hs⟩

theorem rank_capacity (out result : Array Usize 64#usize) (n pc v count : Usize)
    (bound : n.val ≤ 64) (h : maps.rank out n pc v = ok (count,result)) :
    count.val ≤ 64 := by
  unfold maps.rank at h
  obtain ⟨⟨a,j⟩,_,h⟩ := unbind h
  by_cases small : j.val < 64
  · simp [small] at h
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨_,_,h⟩ := unbind h
    obtain ⟨k,hk,h⟩ := unbind h
    simp at h
    unfold layout.smaller at hk
    split at hk <;> simp at hk <;> scalar_tac
  · simp [small] at h
    scalar_tac

theorem no_candidates (b : Slice U8) (pc page i : Usize) (arm : Bool)
    (h : maps.region b 0#usize = ok (.None,i)) :
    maps.candidates b pc page arm = (do
      let a ← core.array.repeat 64#usize core.Usize.Insts.CoreCloneClone 0#usize
      ok (a,0#usize)) := by
  unfold maps.candidates maps.candidates_loop
  unfold loop
  simp [maps.candidates_loop.body,h]

theorem indirect_extent (code out : Slice U8) (target : U64)
    (h : patch.indirect code target = ok (.Ok (), out)) : 14 ≤ out.length := by
  unfold patch.indirect at h
  obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨⟨r,_⟩,_,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  iterate 2
    obtain ⟨_,_,h⟩ := unbind h
  obtain ⟨⟨r,w⟩,_,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  obtain ⟨r,_,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  obtain ⟨_,_,h⟩ := unbind h
  split at h
  · simp at h
  obtain ⟨r,hr,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  obtain ⟨_,_,h⟩ := unbind h
  split at h <;> simp at h
  subst out
  exact (window_bounds _ _ _ _ hr).1

namespace ThreadStatus
open inline_hook_core CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 2000000

theorem white_done (s : Slice U8) (endPos i result : Usize)
    (h : maps.threads_value_loop.body s endPos i = ok (.done result)) : result = i := by
  simp only [maps.threads_value_loop.body,core.slice.Slice.len,
    rust_primitives.slice.slice_length,bind_ok] at h
  split at h
  · split at h
    · obtain ⟨v,_,h⟩ := unbind h
      split at h
      · obtain ⟨_,_,h⟩ := unbind h
        simp at h
      · split at h
        · obtain ⟨_,_,h⟩ := unbind h
          simp at h
        · simpa using h.symm
    · simpa using h.symm
  · simpa using h.symm

theorem white_step (s : Slice U8) (endPos i next : Usize)
    (h : maps.threads_value_loop.body s endPos i = ok (.cont next)) :
    next.val = i.val + 1 ∧
    (Slice.index_usize s i = ok 32#u8 ∨ Slice.index_usize s i = ok 9#u8) := by
  simp only [maps.threads_value_loop.body,core.slice.Slice.len,
    rust_primitives.slice.slice_length,bind_ok] at h
  split at h
  · split at h
    · obtain ⟨v,hv,h⟩ := unbind h
      split at h
      · obtain ⟨n,hn,h⟩ := unbind h
        have eq := value Usize.add_spec hn
        simp at h
        subst n
        exact ⟨by scalar_tac, .inl (by simp_all)⟩
      · split at h
        · obtain ⟨n,hn,h⟩ := unbind h
          have eq := value Usize.add_spec hn
          simp at h
          subst n
          exact ⟨by scalar_tac, .inr (by simp_all)⟩
        · simp at h
    · simp at h
  · simp at h

theorem white_span (s : Slice U8) (endPos i digit : Usize)
    (h : maps.threads_value_loop s endPos i = ok digit) :
    i.val ≤ digit.val ∧ ∀ k : Usize, i.val ≤ k.val → k.val < digit.val →
      Slice.index_usize s k = ok 32#u8 ∨ Slice.index_usize s k = ok 9#u8 := by
  unfold maps.threads_value_loop at h
  unfold loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  cases step with
  | done result =>
    have eq := white_done _ _ _ _ hs
    simp at h
    subst result
    subst digit
    exact ⟨le_refl _, by intros; omega⟩
  | cont next =>
    have advance := white_step _ _ _ _ hs
    have ih := white_span s endPos next digit h
    refine ⟨by omega,?_⟩
    intro k lo hi
    by_cases atI : k = i
    · simpa [atI] using advance.2
    exact ih.2 k (by scalar_tac) hi
termination_by Usize.max - i.val
decreasing_by scalar_tac

theorem value_sound (s : Slice U8) (start endPos : Usize)
    (h : maps.threads_value s start endPos = ok true) :
    ∃ digit after : Usize,
      start.val < digit.val ∧ digit.val < endPos.val ∧ endPos.val ≤ s.length ∧
      after.val = digit.val+1 ∧
      (∀ k : Usize, start.val ≤ k.val → k.val < digit.val →
        Slice.index_usize s k = ok 32#u8 ∨ Slice.index_usize s k = ok 9#u8) ∧
      Slice.index_usize s digit = ok 49#u8 ∧
      (endPos.val = after.val ∨
        (endPos.val = after.val+1 ∧ Slice.index_usize s after = ok 13#u8)) := by
  simp only [maps.threads_value,core.slice.Slice.len,
    rust_primitives.slice.slice_length,bind_ok] at h
  iterate 2
    split at h
    · simp at h
  obtain ⟨digit,hdigit,h⟩ := unbind h
  have spaces := white_span s endPos start digit hdigit
  iterate 3
    split at h
    · simp at h
  obtain ⟨v,hv,h⟩ := unbind h
  split at h
  · simp at h
  obtain ⟨after,hafter,h⟩ := unbind h
  have advance := value Usize.add_spec hafter
  obtain ⟨last,hlast,h⟩ := unbind h
  split at h
  case isFalse => simp at h
  have digitOk : Slice.index_usize s digit = ok 49#u8 := by
    have veq : v = 49#u8 := by scalar_tac
    simpa [veq] using hv
  refine ⟨digit,after,by scalar_tac,by scalar_tac,by scalar_tac,
    by scalar_tac,spaces.2,digitOk,?_⟩
  split at hlast
  · split at hlast
    · obtain ⟨cr,hcr,hlast⟩ := unbind hlast
      split at hlast
      · have tail := value Usize.add_spec hlast
        have crOk : Slice.index_usize s after = ok 13#u8 := by
          have ceq : cr = 13#u8 := by scalar_tac
          simpa [ceq] using hcr
        exact .inr ⟨by scalar_tac,crOk⟩
      · simp at hlast
        exact .inl (by scalar_tac)
    · simp at hlast
      exact .inl (by scalar_tac)
  · simp at hlast
    exact .inl (by scalar_tac)
end ThreadStatus

namespace ThreadStatus
open inline_hook_core CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 4000000

theorem line_end_sound (s : Slice U8) (endPos : Usize)
    (h : maps.line_end s endPos = ok true) :
    endPos.val = s.length ∨ Slice.index_usize s endPos = ok 10#u8 := by
  simp only [maps.line_end,core.slice.Slice.len,
    rust_primitives.slice.slice_length,bind_ok] at h
  split at h
  · exact .inl (by scalar_tac)
  · split at h
    · obtain ⟨v,hv,h⟩ := unbind h
      simp at h
      exact .inr (by simpa [h] using hv)
    · simp at h

def LineStart (s : Slice U8) (start : Usize) : Prop :=
  start = 0#usize ∨ ∃ previous : Usize,
    previous.val+1 = start.val ∧ Slice.index_usize s previous = ok 10#u8

def Field (s : Slice U8) : Prop :=
  ∃ start valueStart endPos : Usize,
    LineStart s start ∧ valueStart.val = start.val+8 ∧
    maps.threads_header s start = ok true ∧
    maps.threads_value s valueStart endPos = ok true ∧
    maps.line_end s endPos = ok true

theorem next_line (s : Slice U8) (endPos next : Usize)
    (line : maps.line_end s endPos = ok true)
    (notEOF : endPos.val ≠ s.length) (inc : next.val = endPos.val+1) :
    LineStart s next := by
  rcases line_end_sound _ _ line with eq|newline
  · contradiction
  exact .inr ⟨endPos,inc.symm,newline⟩

theorem scan_witness (s : Slice U8) (start endPos : Usize) (found : Bool)
    (line : LineStart s start) (prior : found = true → Field s)
    (run : maps.single_threaded_loop s start endPos found = ok true) : Field s := by
  unfold maps.single_threaded_loop at run
  unfold loop at run
  obtain ⟨step,hs,run⟩ := unbind run
  simp only [maps.single_threaded_loop.body,core.slice.Slice.len,
    rust_primitives.slice.slice_length,bind_ok] at hs
  split at hs
  case isFalse => simp at hs; subst step; simp at run
  obtain ⟨atEnd,hatEnd,hs⟩ := unbind hs
  cases atEnd
  case false =>
    simp only [Bool.false_eq_true,ite_false] at hs
    obtain ⟨next,hnext,hs⟩ := unbind hs
    have inc := value Usize.add_spec hnext
    simp at hs
    subst step
    exact scan_witness s start next found line prior run
  simp only [ite_true] at hs
  obtain ⟨span,hspan,hs⟩ := unbind hs
  split at hs
  · obtain ⟨header,hheader,hs⟩ := unbind hs
    cases header
    case true =>
      simp only [ite_true] at hs
      cases found
      case true => simp at hs; subst step; simp at run
      simp only [Bool.false_eq_true,ite_false] at hs
      obtain ⟨valueStart,hvalueStart,hs⟩ := unbind hs
      have inc := value Usize.add_spec hvalueStart
      obtain ⟨one,hone,hs⟩ := unbind hs
      cases one
      case false => simp at hs; subst step; simp at run
      simp only [ite_true] at hs
      have current : Field s := ⟨start,valueStart,endPos,line,by scalar_tac,hheader,hone,hatEnd⟩
      split at hs
      · exact current
      · obtain ⟨next,hnext,hs⟩ := unbind hs
        have incNext := value Usize.add_spec hnext
        simp at hs
        subst step
        exact scan_witness s next next true
          (next_line _ _ _ hatEnd (by scalar_tac) (by scalar_tac)) (fun _ => current) run
    simp only [Bool.false_eq_true,ite_false] at hs
    split at hs
    · simp at hs; subst step; simp at run
      exact prior run
    · obtain ⟨next,hnext,hs⟩ := unbind hs
      have inc := value Usize.add_spec hnext
      simp at hs
      subst step
      exact scan_witness s next next found
        (next_line _ _ _ hatEnd (by scalar_tac) (by scalar_tac)) prior run
  · split at hs
    · simp at hs; subst step; simp at run
      exact prior run
    · obtain ⟨next,hnext,hs⟩ := unbind hs
      have inc := value Usize.add_spec hnext
      simp at hs
      subst step
      exact scan_witness s next next found
        (next_line _ _ _ hatEnd (by scalar_tac) (by scalar_tac)) prior run
termination_by Usize.max - endPos.val
decreasing_by
  all_goals
    have bound := next.hmax
    scalar_tac

theorem single_threaded_witness (s : Slice U8) (h : maps.single_threaded s = ok true) : Field s := by
  exact scan_witness s 0#usize 0#usize false (.inl rfl) (by simp) h
end ThreadStatus


namespace ThreadStatus
open inline_hook_core CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 2000000

def header : Slice U8 := (Array.make 8#usize [84#u8,104#u8,114#u8,101#u8,97#u8,100#u8,115#u8,58#u8]).to_slice

theorem header_check (s : Slice U8) (start : Usize)
    (h : maps.threads_header s start = ok true) :
    ∃ bytes : Slice U8, window s start 8#usize = ok (.Ok bytes) ∧
      core.Slice.Insts.CoreCmpPartialEqSlice.eq core.U8.Insts.CoreCmpPartialEqU8 bytes header = ok true := by
  simp only [maps.threads_header,core.array.Array.as_slice,
    rust_primitives.slice.array_as_slice,bind_ok] at h
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err e => simp [core.result.Result.Insts.CoreCmpPartialEqResult.eq] at h
  | Ok bytes =>
    exact ⟨bytes,hr,h⟩


theorem iterator_some (r r' : core.ops.range.Range Usize) (i : Usize)
    (h : core.IteratorRange.next core.Usize.Insts.CoreIterRangeStep r = ok (.some i,r')) :
    i = r.start ∧ i.val < r.end.val ∧ r'.end = r.end ∧ r'.start.val = i.val+1 := by
  simp only [core.IteratorRange.next,
    core.Usize.Insts.CoreCmpPartialOrdUsize,core.mkUPartialOrd,
    core.Usize.Insts.CoreCloneClone.clone,bind_ok] at h
  cases hc : compare r.start.val r.end.val <;> simp only [hc] at h
  case lt =>
    simp only [core.Usize.Insts.CoreIterRangeStep.forward_checked,
      core.convert.TryFromUTInfallible.Blanket.try_from,core.convert.From.Blanket.from,
      bind_ok] at h
    obtain ⟨o,ho,h⟩ := unbind h
    cases o with
    | none => simp at h
    | some next =>
      simp at h
      obtain ⟨rfl,rfl⟩ := h
      exact ⟨rfl,by simpa [Nat.compare_eq_lt] using hc,rfl,by
        have := checked_size _ _ _ ho
        scalar_tac⟩
  case eq => simp at h
  case gt => simp at h

theorem iterator_none (r r' : core.ops.range.Range Usize)
    (h : core.IteratorRange.next core.Usize.Insts.CoreIterRangeStep r = ok (.none,r')) :
    r' = r ∧ r.end.val ≤ r.start.val := by
  simp only [core.IteratorRange.next,
    core.Usize.Insts.CoreCmpPartialOrdUsize,core.mkUPartialOrd,
    core.Usize.Insts.CoreCloneClone.clone,bind_ok] at h
  cases hc : compare r.start.val r.end.val <;> simp only [hc] at h
  case lt =>
    simp only [core.Usize.Insts.CoreIterRangeStep.forward_checked,
      core.convert.TryFromUTInfallible.Blanket.try_from,core.convert.From.Blanket.from,
      bind_ok] at h
    obtain ⟨o,_,h⟩ := unbind h
    cases o <;> simp at h
  case eq =>
    simp at h
    subst r'
    exact ⟨rfl,by simp at hc; omega⟩
  case gt =>
    simp at h
    subst r'
    exact ⟨rfl,by simp [Nat.compare_eq_gt] at hc; omega⟩

theorem eq_loop_sound (s t : Slice U8) (r : core.ops.range.Range Usize) (res : Bool)
    (h : core.Slice.Insts.CoreCmpPartialEqSlice.eq_loop core.U8.Insts.CoreCmpPartialEqU8 r s t res = ok true) :
    res = true ∧ ∀ k : Usize, r.start.val ≤ k.val → k.val < r.end.val →
      ∃ byte : U8, Slice.index_usize s k = ok byte ∧ Slice.index_usize t k = ok byte := by
  unfold core.Slice.Insts.CoreCmpPartialEqSlice.eq_loop at h
  unfold loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  simp only [core.Slice.Insts.CoreCmpPartialEqSlice.eq_loop.body] at hs
  obtain ⟨⟨o,next⟩,hn,hs⟩ := unbind hs
  cases o with
  | none =>
    have stop := iterator_none r next hn
    simp at hs
    subst step
    simp at h
    exact ⟨h,by intros; omega⟩
  | some i =>
    have advance := iterator_some r next i hn
    cases res
    case false =>
      simp at hs
      subst step
      have ih := eq_loop_sound s t next false h
      simp at ih
    simp only [ite_true] at hs
    obtain ⟨a,ha,hs⟩ := unbind hs
    obtain ⟨b,hb,hs⟩ := unbind hs
    simp only [core.U8.Insts.CoreCmpPartialEqU8,bind_ok] at hs
    split at hs
    · simp at hs
      subst step
      have ih := eq_loop_sound s t next true h
      refine ⟨rfl,?_⟩
      intro k lo hi
      by_cases atI : k = i
      · have ab : a = b := eq_of_beq (by assumption)
        exact ⟨a,by simpa [atI] using ha,by simpa [atI,ab] using hb⟩
      exact ih.2 k (by scalar_tac) (by scalar_tac)
    · simp at hs
      subst step
      have ih := eq_loop_sound s t next false h
      simp at ih
termination_by Usize.max - r.start.val
decreasing_by
  all_goals
    have bound := next.start.hmax
    scalar_tac

theorem slice_eq_bytewise (s t : Slice U8)
    (h : core.Slice.Insts.CoreCmpPartialEqSlice.eq core.U8.Insts.CoreCmpPartialEqU8 s t = ok true) :
    s.length = t.length ∧ ∀ k : Usize, k.val < s.length →
      Slice.index_usize s k = Slice.index_usize t k := by
  simp only [core.Slice.Insts.CoreCmpPartialEqSlice.eq,core.slice.Slice.len,
    rust_primitives.slice.slice_length,bind_ok] at h
  split at h
  · simp at h
  refine ⟨by scalar_tac,?_⟩
  intro k hk
  have common := (eq_loop_sound s t ⟨0#usize,s.len⟩ true h).2 k (by scalar_tac) hk
  obtain ⟨byte,left,right⟩ := common
  exact left.trans right.symm

theorem header_bytewise (s : Slice U8) (start : Usize)
    (h : maps.threads_header s start = ok true) :
    ∃ bytes : Slice U8, window s start 8#usize = ok (.Ok bytes) ∧
      bytes.length = 8 ∧ ∀ k : Usize, k.val < 8 →
        Slice.index_usize bytes k = Slice.index_usize header k := by
  obtain ⟨bytes,hw,he⟩ := header_check s start h
  have compared := slice_eq_bytewise bytes header he
  have size : header.length = 8 := by decide +kernel
  refine ⟨bytes,hw,by omega,?_⟩
  intro k hk
  exact compared.2 k (by omega)

theorem header_contents (s : Slice U8) (start : Usize)
    (h : maps.threads_header s start = ok true) :
    ∃ bytes : Slice U8, start.val+8 ≤ s.length ∧
      bytes.val = (s.val.drop start.val).take 8 ∧ bytes.length = 8 ∧
      ∀ k : Usize, k.val < 8 → Slice.index_usize bytes k = Slice.index_usize header k := by
  obtain ⟨bytes,hw,hl,he⟩ := header_bytewise s start h
  have contents := window_contents s bytes start 8#usize hw
  have eight : (8#usize).val = 8 := by scalar_tac
  rw [eight] at contents
  exact ⟨bytes,contents.1,contents.2.2,hl,he⟩
end ThreadStatus
