import InlineHookCore.Verification.Parsing

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM elf.loaded.Image
set_option maxHeartbeats 5000000
set_option maxRecDepth 8192
variable {N : Usize}

theorem part_bounds (m : elf.Image N) (i : Usize) (p : U64) (n : Usize) (b : Slice U8)
    (h : part m i p n = ok (.Ok b)) :
    ∃ s, Array.index_usize m.segments i = ok s ∧ s.address.val ≤ p.val ∧
      p.val - s.address.val + n.val ≤ s.bytes.length ∧ b.length = n.val := by
  unfold part at h
  obtain ⟨s,hs,h⟩ := unbind h
  obtain ⟨lo,len,off,ho,hi,_⟩ := elf_read _ _ _ _ _ h
  exact ⟨s,hs,lo,ho ▸ hi,len⟩

theorem read_segment (m : elf.Image N) (i : Usize) (p : U64) (n : Usize) (b : Slice U8)
    (h : read_loop m.base m.machine m.segments p n i = ok (.Ok b)) :
    ∃ j : Usize, j.val < N.val ∧ part m j p n = ok (.Ok b) := by
  unfold read_loop loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  unfold read_loop.body at hs
  split at hs
  · simp at hs; subst step; simp at h
  obtain ⟨r,hr,hs⟩ := unbind hs
  cases r with
  | Ok bytes =>
    simp at hs
    subst step
    simp at h
    subst bytes
    exact ⟨i,by scalar_tac,hr⟩
  | Err =>
    obtain ⟨j,hj,hs⟩ := unbind hs
    have := value Usize.add_spec hj
    simp at hs
    subst step
    exact read_segment m j p n b h
termination_by Usize.max - i.val
decreasing_by scalar_tac

theorem loaded_bounds (m : elf.Image N) (p : U64) (n : Usize) (b : Slice U8)
    (h : read m p n = ok (.Ok b)) :
    b.length = n.val ∧ ∃ (i : Usize) (s : elf.Segment), i.val < N.val ∧ Array.index_usize m.segments i = ok s ∧
      s.address.val ≤ p.val ∧ p.val - s.address.val + n.val ≤ s.bytes.length := by
  obtain ⟨i,hi,hr⟩ := read_segment m 0#usize p n b h
  obtain ⟨s,hs,lo,hi',len⟩ := part_bounds _ _ _ _ _ hr
  exact ⟨len,i,s,hi,hs,lo,hi'⟩

theorem resolved_pointer (m : elf.Image N) (p v : U64)
    (h : pointer m p = ok (.Ok v)) :
    (v = p ∧ ∃ b, read m p 1#usize = ok (.Ok b)) ∨ v.val = m.base.val + p.val := by
  unfold pointer at h
  obtain ⟨r,hr,h⟩ := unbind h
  cases r <;> simp [core.result.Result.is_ok] at h
  · exact Or.inl ⟨h.symm,_,hr⟩
  obtain ⟨o,ho,h⟩ := unbind h
  cases o <;> simp [core.option.Option.ok_or] at h
  subst v
  exact Or.inr (checked_sum _ _ _ ho)

def Resolution (m : elf.Image N) (sym limit : U64) (strings sought : Slice U8)
    (slot : U64) : Prop :=
  ∃ (idx atSym : U64) (record : Slice U8) (offset : Usize) (delta : U64),
    idx.val < limit.val ∧ atSym.val = sym.val + idx.val * 24 ∧
    read m atSym 24#usize = ok (.Ok record) ∧ record.length = 24 ∧
    offset.val < strings.length ∧ got.matches strings offset sought = ok (.Ok true) ∧
    slot.val = m.base.val + delta.val ∧ slot &&& 7#u64 = 0#u64

theorem search_hit (m : elf.Image N) (size : Usize) (strings sought : Slice U8)
    (sym limit : U64) (table : Slice U8) (i : Usize) (slot : U64)
    (h : search_loop m.base m.machine m.segments size strings sought sym limit table i =
      ok (.Ok (.Some slot))) :
    Resolution m sym limit strings sought slot := by
  unfold search_loop loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  simp only [search_loop.body,lift,bind_ok] at hs
  split at hs
  · simp at hs; subst step; simp at h
  obtain ⟨r,hw,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨r,hi,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨kind,_,hs⟩ := unbind hs
  split at hs
  case isFalse =>
    obtain ⟨j,hj,hs⟩ := unbind hs
    have := value Usize.add_spec hj
    simp at hs
    subst step
    exact search_hit m size strings sought sym limit table j slot h
  obtain ⟨idx,_,hs⟩ := unbind hs
  obtain ⟨r,hsym,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨r,hread,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨r,hoff,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨r,hmatch,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  split at hs
  case isFalse =>
    obtain ⟨j,hj,hs⟩ := unbind hs
    have := value Usize.add_spec hj
    simp at hs
    subst step
    exact search_hit m size strings sought sym limit table j slot h
  obtain ⟨r,hd,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨r,hslot,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  subst step
  simp at h
  subst slot
  obtain ⟨lt,eq⟩ := symbol_address _ _ _ _ hsym
  subst_vars
  obtain ⟨n,_,bounds,_⟩ := symbol_window _ _ _ hmatch
  exact ⟨idx,_,_,_,_,lt,eq,hread,(loaded_bounds m _ _ _ hread).1,
    by omega,hmatch,biased_slot _ _ _ hslot⟩
termination_by Usize.max - i.val
decreasing_by all_goals scalar_tac

theorem search_bounds (m : elf.Image N) (p : U64) (size : Usize)
    (sym limit : U64) (strings sought : Slice U8) (slot : U64)
    (h : search m p size (sym,limit,strings,sought) = ok (.Ok (.Some slot))) :
    size.val % 24 = 0 ∧ size.val ≤ 25165824 ∧ Resolution m sym limit strings sought slot := by
  simp only [search] at h
  split at h
  · simp at h
  obtain ⟨okSize,hsize,h⟩ := unbind h
  split at h
  case isFalse => simp at h
  subst okSize
  obtain ⟨r,hr,h⟩ := unbind h
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at h
  exact ⟨(rela_size _ hsize).1,(rela_size _ hsize).2,search_hit m _ _ _ _ _ _ _ _ h⟩


theorem lookup_bounds (m : elf.Image N) (sym strtab : U64) (strsz : Usize)
    (hash gnu rel jmp : U64) (js : Usize) (ra : U64) (rs : Usize) (sought : Slice U8)
    (slot : U64)
    (h : lookup m (sym,strtab,strsz,hash,gnu,rel) (jmp,js,ra,rs) sought = ok (.Ok slot)) :
    ∃ strings limit, read m strtab strsz = ok (.Ok strings) ∧
      Resolution m sym limit strings sought slot := by
  simp [lookup,lift] at h
  iterate 3
    split at h
    · simp at h
  split at h
  case isFalse => simp at h
  split at h
  case' isFalse =>
    obtain ⟨r,hh,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨r,hl,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  all_goals
    split at h
  all_goals
    try
      obtain ⟨r,hg,h⟩ := unbind h
      cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
        core.convert.From.Blanket.from] at h
      obtain ⟨r,hw,h⟩ := unbind h
      cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
        core.convert.From.Blanket.from] at h
      split at h
      · simp at h
      obtain ⟨r,hw2,h⟩ := unbind h
      cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
        core.convert.From.Blanket.from] at h
      split at h
      · simp at h
  all_goals
    obtain ⟨r,hstr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨r,hj,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    rename_i opt
    cases opt with
    | some x =>
      simp at h
      subst slot
      exact ⟨_,_,hstr,(search_bounds _ _ _ _ _ _ _ _ hj).2.2⟩
    | none =>
      obtain ⟨r,hra,h⟩ := unbind h
      cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
        core.convert.From.Blanket.from] at h
      rename_i o
      cases o <;> simp [core.option.Option.ok_or] at h
      subst slot
      exact ⟨_,_,hstr,(search_bounds _ _ _ _ _ _ _ _ hra).2.2⟩


private theorem size_limit (n : Usize) : n.val ≤ Usize.max := by scalar_tac

def Found (m : elf.Image N) (dynamic sought : Slice U8) (slot : U64) : Prop :=
  ∃ (pos : Usize) (d : Slice U8) (sym limit : U64) (strings : Slice U8),
    pos.val < 65536 ∧ pos.val + 16 ≤ dynamic.length ∧
    window dynamic pos 16#usize = ok (.Ok d) ∧ elf.u64at d 0#usize = ok (.Ok 0#u64) ∧
    Resolution m sym limit strings sought slot

set_option maxHeartbeats 12000000 in
theorem dynamic_stop (m : elf.Image N) (dynamic sought : Slice U8)
    (sym strtab : U64) (strsz : Usize) (ra : U64) (rs : Usize) (jmp : U64)
    (js : Usize) (hash gnu rel : U64) (pos : Usize) (slot : U64)
    (h : find_loop m.base m.machine m.segments dynamic sought sym strtab strsz
      ra rs jmp js hash gnu rel pos = ok (.Ok slot)) : Found m dynamic sought slot := by
  unfold find_loop loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  simp only [find_loop.body,lift,bind_ok] at hs
  obtain ⟨n,hn,hs⟩ := unbind hs
  have hn' := value Usize.mul_spec hn
  split at hs
  · simp at hs; subst step; simp at h
  obtain ⟨r,hw,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨r,hv,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  obtain ⟨r,ht,hs⟩ := unbind hs
  cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
    core.convert.From.Blanket.from] at hs
  case Err => subst step; simp at h
  split at hs
  · obtain ⟨r,hr,hs⟩ := unbind hs
    simp at hs
    subst step
    simp at h
    subst r
    obtain ⟨b,l,_,result⟩ := lookup_bounds m _ _ _ _ _ _ _ _ _ _ _ _ hr
    refine ⟨pos,_,sym,l,b,by scalar_tac,(window_bounds _ _ _ _ hw).1,hw,?_,result⟩
    exact ht
  all_goals
    try
      obtain ⟨r,hp,hs⟩ := unbind hs
      cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
        core.convert.From.Blanket.from] at hs
      case Err => subst step; simp at h
  all_goals
    try
      split at hs
      case isFalse => simp at hs; subst step; simp at h
  all_goals
    obtain ⟨next,he,hs⟩ := unbind hs
    have hnext := value Usize.add_spec he
    have lim : next.val ≤ Usize.max := by exact size_limit next
    change next.val = pos.val + 16 at hnext
    simp at hs
    subst step
    exact dynamic_stop m dynamic sought _ _ _ _ _ _ _ _ _ _ next slot h
termination_by Usize.max - pos.val
decreasing_by all_goals omega

theorem loaded_find (m : elf.Image N) (dynamic sought : Slice U8) (slot : U64)
    (h : elf.loaded.Image.find m dynamic sought = ok (.Ok slot)) :
    Found m dynamic sought slot :=
  dynamic_stop m dynamic sought _ _ _ _ _ _ _ _ _ _ _ slot h

end inline_hook_core
