import InlineHookCore.Isa.PublicIsaRefinement
import InlineHookCore.Verification.Planning
import InlineHookCore.Isa.X86Dispatcher
import InlineHookCore.Isa.AArch64Dispatcher

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 3000000
set_option maxRecDepth 4096

theorem built_validated (machine : U16) (pc site dispatcher target : U64)
    (bytes : Array U8 80#usize)
    (h : thunk.build machine pc site dispatcher target = ok (.Ok bytes)) :
    ∃ s, core.array.Array.as_slice bytes = ok s ∧
      thunk.validate machine pc site dispatcher target s = ok (.Ok ()) := by
  unfold thunk.build at h
  obtain ⟨_,_,h⟩ := unbind h
  split at h
  · obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨r,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    subst bytes
    exact ⟨x,hx,hr⟩
  · obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨r,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨r,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    subst bytes
    exact ⟨x,hx,hr⟩
  · simp at h

def bytesAt {n : Usize} (a : Array U8 n) (off i : Nat) : Isa.Byte :=
  (a.val[off+i]?.getD 0#u8).bv

theorem intel_head :
    X86_64.decode (bytesAt thunk.X86 0) = (4,.nop) ∧
    X86_64.decode (bytesAt thunk.X86 4) = (8,.adjust (-128)) ∧
    X86_64.decode (bytesAt thunk.X86 12) = (2,.push 11) := by decide +kernel

def wordsAt {n : Usize} (a : Array U8 n) (off : Nat) : AArch64.Word :=
  let b := bytesAt a off
  b 3 ++ b 2 ++ b 1 ++ b 0

theorem arm_head :
    ((List.range 6).map fun i => AArch64.decode (wordsAt thunk.ARM (4*i))) =
      [.hint,.adjust (-32),.pair false false 16 17 0,.single false true 30 16,
       .literal false 1 16,.literal false 1 17] := by decide +kernel

theorem arm_transfer : AArch64.decode (wordsAt thunk.ARM 24) = .indirect 17 := by decide +kernel

theorem arm_tail :
    ((List.range 3).map fun i => AArch64.decode (wordsAt thunk.TAIL (4*i))) =
      [.hint,.pair true false 16 17 0,.adjust 32] := by decide +kernel

-- The instruction stream is separate from the stack. The two LDRs see
-- memory after saving the scratch registers and LR.
set_option maxHeartbeats 700000
set_option maxRecDepth 1200
def armEntry (s : AArch64.State) :=
  (List.range 7).foldl (fun t i => AArch64.step t (wordsAt thunk.ARM (4*i))) s

theorem arm_entry_execution (s : AArch64.State) (h : s.fault = false) :
    let t := armEntry s
    t.sp = s.sp - 32 ∧ t.x 16 = Isa.read t.mem (s.pc+32) 8 ∧
    t.x 17 = Isa.read t.mem (s.pc+40) 8 ∧ t.pc = t.x 17 := by
  have ds := arm_head
  simp only [show List.range 6 = [0,1,2,3,4,5] from by decide,List.map_cons,
    List.map_nil,List.cons.injEq] at ds
  obtain ⟨d0,d1,d2,d3,d4,d5,_⟩ := ds
  have d6 : AArch64.decode (wordsAt thunk.ARM (4*6)) = .indirect 17 := arm_transfer
  have t4 (p : Isa.Addr) : AArch64.target (wordsAt thunk.ARM (4*4)) p = p + 16 := by
    rw [show wordsAt thunk.ARM (4*4) = 0x58000090 from by decide +kernel]
    rfl
  have t5 (p : Isa.Addr) : AArch64.target (wordsAt thunk.ARM (4*5)) p = p + 20 := by
    rw [show wordsAt thunk.ARM (4*5) = 0x580000b1 from by decide +kernel]
    rfl
  simp only [armEntry,show List.range 7 = [0,1,2,3,4,5,6] from by decide,
    List.foldl_cons,List.foldl_nil,AArch64.step,h,ite_false,Bool.false_eq_true,
    d0,d1,d2,d3,d4,d5,d6,t4,t5,AArch64.execute,AArch64.put,AArch64.reg,
    BitVec.add_assoc,BitVec.sub_eq_add_neg]
  exact ⟨trivial,rfl,rfl,rfl⟩

def intelEntry (s : X86_64.State) :=
  [0,4,12].foldl (fun t off => X86_64.step t (bytesAt thunk.X86 off)) s

theorem intel_entry_execution (s : X86_64.State) (f : s.fault = false) (h : s.halted = false) :
    let t := intelEntry s
    t.gpr 4 = s.gpr 4 - 136 ∧ Isa.read t.mem (t.gpr 4) 8 = s.gpr 11 ∧
    t.rflags = s.rflags := by
  obtain ⟨a,b,c⟩ := intel_head
  simp only [intelEntry,List.foldl_cons,List.foldl_nil,X86_64.step,f,h,Bool.or_self,
    Bool.false_eq_true,ite_false,a,b,c,X86_64.execute,X86_64.push,X86_64.put]
  refine ⟨?_,Isa.roundtrip _ _ _,trivial⟩
  change s.gpr 4 + (-128) - 8 = s.gpr 4 - 136
  rw [BitVec.sub_eq_add_neg,BitVec.add_assoc, BitVec.sub_eq_add_neg]
  rfl

-- Connect the byte comparison loop to the instructions fetched from the returned array.
set_option maxHeartbeats 3000000
set_option maxRecDepth 4096
open core.Slice.Insts.CoreCmpPartialEqArray
theorem built_compare {n : Usize} (s : Slice U8) (a : Array U8 n)
    (i : Usize) (v : Bool)
    (h : eq_loop core.U8.Insts.CoreCmpPartialEqU8 ⟨i,n⟩ s a v = ok true) :
    v = true ∧ ∀ j : Nat, i.val ≤ j → j < n.val → s.val[j]? = a.val[j]? := by
  unfold eq_loop loop at h
  obtain ⟨step,hs,h⟩ := unbind h
  unfold eq_loop.body at hs
  obtain ⟨⟨o,r⟩,hr,hs⟩ := unbind hs
  simp [core.ops.range.Range.Insts.CoreIterTraitsIteratorIterator.next,core.IteratorRange.next,
    core.Usize.Insts.CoreCmpPartialOrdUsize,
    core.Usize.Insts.CoreIterRangeStep.forward_checked,
    core.mkUPartialOrd,core.Usize.Insts.CoreCloneClone.clone,core.convert.TryFromUTInfallible.Blanket.try_from,core.convert.From.Blanket.from,core.num.Usize.checked_add,core.num.Usize.overflowing_add,rust_primitives.arithmetic.overflowing_add_usize] at hr
  by_cases il : i.val < n.val
  · rw [Nat.compare_eq_lt.mpr il] at hr
    have ha := UScalar.overflowing_add_eq i 1#usize
    generalize UScalar.overflowing_add i 1#usize = pair at ha hr
    obtain ⟨next,flag⟩ := pair
    dsimp only at ha
    split at ha <;> rw [ha.2] at hr <;> simp at hr
    obtain ⟨rfl,rfl⟩ := hr
    have hn : next.val = i.val + 1 := ha.1
    cases v
    · simp at hs
      subst step
      have := (built_compare s a next false h).1
      contradiction
    simp [core.U8.Insts.CoreCmpPartialEqU8,rust_primitives.slice.slice_index,
      rust_primitives.slice.array_index,Slice.index_usize] at hs
    split at hs <;> simp at hs
    split at hs <;> simp at hs
    split at hs <;> simp at hs <;> subst step
    · refine ⟨rfl,fun j lo hi => ?_⟩
      by_cases e : i.val = j
      · subst j
        grind
      · exact (built_compare s a next true h).2 j (by omega) hi
    · have := (built_compare s a next false h).1
      contradiction
  · cases hc : compare i.val n.val <;> simp [hc] at hr
    · exact False.elim (il (Nat.compare_eq_lt.mp hc))
    all_goals
      obtain ⟨rfl,rfl⟩ := hr
      simp at hs
      subst step
      simp at h
      exact ⟨h,fun _ _ _ => by omega⟩
termination_by n.val - i.val
decreasing_by all_goals omega

def Matches (b : Slice U8) (off : Usize) {n : Usize} (a : Array U8 n) :=
  ∀ j : Nat, j < n.val → b.val[off.val+j]? = a.val[j]?

theorem built_matches {b s : Slice U8} {off n : Usize} {a : Array U8 n} {v : Bool}
    (hw : window b off n = ok (.Ok s))
    (hc : core.Shared0Slice.Insts.CoreCmpPartialEqArray.ne core.U8.Insts.CoreCmpPartialEqU8 s a = ok v)
    (hv : ¬ v = true) : Matches b off a := by
  simp [core.Shared0Slice.Insts.CoreCmpPartialEqArray.ne,
    core.Shared0Slice.Insts.CoreCmpPartialEqArray.eq,core.Slice.Insts.CoreCmpPartialEqArray.eq,
    rust_primitives.slice.slice_length] at hc
  have hw' := window_contents _ _ _ _ hw
  rw [ite_eq_left (show s.val.length = n.val from hw'.2.1)] at hc
  obtain ⟨x,hx,hc⟩ := unbind hc
  cases x <;> simp at hc
  · contradiction
  intro j hj
  have he := (built_compare s a _ true hx).2 j (Nat.zero_le _) hj
  rw [hw'.2.2,List.getElem?_take_of_lt hj,List.getElem?_drop] at he
  exact he

theorem intel_layout (pc site dispatch target : U64) (b : Slice U8)
    (h : thunk.validate 62#u16 pc site dispatch target b = ok (.Ok ())) :
    ∃ x y, core.num.U64.to_le_bytes site = ok x ∧ core.num.U64.to_le_bytes dispatch = ok y ∧
      Matches b 0#usize thunk.X86 ∧ Matches b 16#usize x ∧
      Matches b 24#usize (Array.make 6#usize [255#u8,37#u8,0#u8,0#u8,0#u8,0#u8]) ∧
      Matches b 30#usize y := by
  unfold thunk.validate at h
  rw [ite_eq_left rfl] at h
  obtain ⟨_,_,w0,h⟩ := checked_window h
  obtain ⟨_,e0,h⟩ := unbind h
  split at h
  · simp at h
  have m0 := built_matches w0 e0 (by assumption)
  obtain ⟨_,_,w1,h⟩ := checked_window h
  obtain ⟨x,hx,h⟩ := unbind h
  obtain ⟨_,e1,h⟩ := unbind h
  split at h
  · simp at h
  have m1 := built_matches w1 e1 (by assumption)
  obtain ⟨_,_,w2,h⟩ := checked_window h
  obtain ⟨_,e2,h⟩ := unbind h
  split at h
  · simp at h
  have m2 := built_matches w2 e2 (by assumption)
  obtain ⟨_,_,w3,h⟩ := checked_window h
  obtain ⟨y,hy,h⟩ := unbind h
  obtain ⟨_,e3,h⟩ := unbind h
  split at h
  · simp at h
  exact ⟨x,y,hx,hy,m0,m1,m2,built_matches w3 e3 (by assumption)⟩

theorem arm_layout (pc site dispatch target : U64) (b : Slice U8)
    (h : thunk.validate 183#u16 pc site dispatch target b = ok (.Ok ())) :
    ∃ x y, core.num.U64.to_le_bytes site = ok x ∧ core.num.U64.to_le_bytes dispatch = ok y ∧
      Matches b 0#usize thunk.ARM ∧ Matches b 32#usize x ∧
      Matches b 40#usize y ∧ Matches b 64#usize thunk.TAIL := by
  unfold thunk.validate at h
  rw [ite_eq_right (by decide),ite_eq_left rfl] at h
  obtain ⟨_,_,w0,h⟩ := checked_window h
  obtain ⟨_,e0,h⟩ := unbind h
  split at h
  · simp at h
  have m0 := built_matches w0 e0 (by assumption)
  obtain ⟨_,_,w1,h⟩ := checked_window h
  obtain ⟨x,hx,h⟩ := unbind h
  obtain ⟨_,e1,h⟩ := unbind h
  split at h
  · simp at h
  have m1 := built_matches w1 e1 (by assumption)
  obtain ⟨_,_,w2,h⟩ := checked_window h
  obtain ⟨y,hy,h⟩ := unbind h
  obtain ⟨_,e2,h⟩ := unbind h
  split at h
  · simp at h
  have m2 := built_matches w2 e2 (by assumption)
  obtain ⟨_,_,w3,h⟩ := checked_window h
  obtain ⟨_,e3,h⟩ := unbind h
  split at h
  · simp at h
  exact ⟨x,y,hx,hy,m0,m1,m2,built_matches w3 e3 (by assumption)⟩

def byte64 (x : U64) (i : Nat) : U8 :=
  ⟨(x.bv >>> (i*8)).setWidth 8⟩

theorem built_encode (x : U64) (a : Array U8 8#usize) (h : core.num.U64.to_le_bytes x = ok a) :
    a.val =
      [byte64 x 0,byte64 x 1,byte64 x 2,byte64 x 3,byte64 x 4,byte64 x 5,byte64 x 6,byte64 x 7] := by
  have e := core.num.U64.to_le_bytes_spec x
  rw [h] at e
  unfold _root_.Std.Do.Triple at e
  simp [RustM.ok] at e
  rw [e]
  rw [Aeneas.Std.core.num.U64.to_le_bytes, Array.from_val]
  simp [BitVec.toLEBytes,byte64]
  repeat' constructor
  all_goals
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    change i < 8 at hi
    simp (disch := omega) [← Nat.add_assoc]

def Loaded (m : Isa.Memory) (p : Isa.Addr) (b : Slice U8) :=
  ∀ i : Nat, i < 80 → m (p + BitVec.ofNat 64 i) = (b.val[i]?.getD 0#u8).bv

theorem built_literal {p : Isa.Addr} {m : Isa.Memory} {b : Slice U8}
    {off : Usize} {x : U64} {a : Array U8 8#usize}
    (load : Loaded m p b) (fits : off.val + 8 ≤ 80)
    (matchBytes : Matches b off a) (h : core.num.U64.to_le_bytes x = ok a) :
    Isa.read m (p + BitVec.ofNat 64 off.val) 8 = x.bv := by
  have atByte (i : Nat) (hi : i < 8) :
      m (p + BitVec.ofNat 64 off.val + BitVec.ofNat 64 i) = (a.val[i]?.getD 0#u8).bv := by
    rw [BitVec.add_assoc,← BitVec.ofNat_add,load _ (by omega),matchBytes i hi]
  simp only [Isa.read,atByte 0 (by decide),atByte 1 (by decide),atByte 2 (by decide),
    atByte 3 (by decide),atByte 4 (by decide),atByte 5 (by decide),atByte 6 (by decide),
    atByte 7 (by decide),built_encode x a h]
  simp only [List.getElem?_cons_zero,List.getElem?_cons_succ,Option.getD_some,byte64]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change i < 64 at hi
  simp
  simp -index only [BitVec.getLsbD_append,BitVec.getLsbD_setWidth,BitVec.getLsbD_ushiftRight]
  split_ifs <;> simp (disch := omega) <;> omega

def fetch (m : Isa.Memory) (p : Isa.Addr) : X86_64.Bytes := fun i => m (p + BitVec.ofNat 64 i)

theorem built_fetch {p : Isa.Addr} {m : Isa.Memory} {b : Slice U8} {off n : Usize} {a : Array U8 n}
    (load : Loaded m p b) (fits : off.val + n.val ≤ 80)
    (matchBytes : Matches b off a) (i j : Nat) (lt : i + j < n.val) :
    fetch m (p + BitVec.ofNat 64 (off.val+i)) j = bytesAt a i j := by
  unfold fetch bytesAt
  rw [BitVec.add_assoc,← BitVec.ofNat_add,Nat.add_assoc,load _ (by omega),matchBytes _ lt]

theorem intel_decode_head {p : Isa.Addr} {m : Isa.Memory} {b : Slice U8}
    (load : Loaded m p b) (hm : Matches b 0#usize thunk.X86) :
    X86_64.decode (fetch m p) = (4,.nop) ∧
    X86_64.decode (fetch m (p+4)) = (8,.adjust (-128)) ∧
    X86_64.decode (fetch m (p+12)) = (2,.push 11) := by
  have f := built_fetch load (by decide) hm
  have f0 : ∀ j : Nat, 0+j < 16 → fetch m p j = bytesAt thunk.X86 0 j := by
    simpa using f 0
  have f4 : ∀ j : Nat, 4+j < 16 → fetch m (p+4) j = bytesAt thunk.X86 4 j := f 4
  have f12 : ∀ j : Nat, 12+j < 16 → fetch m (p+12) j = bytesAt thunk.X86 12 j := f 12
  refine ⟨?_,?_,?_⟩
  · have b0 : fetch m p 0 = 243 := (f0 0 (by decide)).trans (by decide +kernel)
    have b1 : fetch m p 1 = 15 := (f0 1 (by decide)).trans (by decide +kernel)
    have b2 : fetch m p 2 = 30 := (f0 2 (by decide)).trans (by decide +kernel)
    have b3 : fetch m p 3 = 250 := (f0 3 (by decide)).trans (by decide +kernel)
    simp [X86_64.decode,b0,b1,b2,b3]
  · have b0 : fetch m (p+4) 0 = 72 := (f4 0 (by decide)).trans (by decide +kernel)
    have b1 : fetch m (p+4) 1 = 141 := (f4 1 (by decide)).trans (by decide +kernel)
    have b2 : fetch m (p+4) 2 = 164 := (f4 2 (by decide)).trans (by decide +kernel)
    have b3 : fetch m (p+4) 3 = 36 := (f4 3 (by decide)).trans (by decide +kernel)
    have b4 : fetch m (p+4) 4 = 128 := (f4 4 (by decide)).trans (by decide +kernel)
    have b5 : fetch m (p+4) 5 = 255 := (f4 5 (by decide)).trans (by decide +kernel)
    have b6 : fetch m (p+4) 6 = 255 := (f4 6 (by decide)).trans (by decide +kernel)
    have b7 : fetch m (p+4) 7 = 255 := (f4 7 (by decide)).trans (by decide +kernel)
    simp at b0 b1 b2 b3 b4 b5 b6 b7
    simp [X86_64.decode,X86_64.dword,Nat.reduceAdd,b0,b1,b2,b3,b4,b5,b6,b7]
  · have b0 : fetch m (p+12) 0 = 65 := (f12 0 (by decide)).trans (by decide +kernel)
    have b1 : fetch m (p+12) 1 = 83 := (f12 1 (by decide)).trans (by decide +kernel)
    have b2 : fetch m (p+12) 2 = 73 := (f12 2 (by decide)).trans (by decide +kernel)
    simp at b0 b1 b2
    simp [X86_64.decode,b0,b1,b2]

theorem intel_transfer {p : Isa.Addr} {m : Isa.Memory} {b : Slice U8}
    {x : Array U8 8#usize} {site : U64} (load : Loaded m p b) (hm : Matches b 0#usize thunk.X86)
    (sit : Matches b 16#usize x) (hx : core.num.U64.to_le_bytes site = ok x)
    (jump : Matches b 24#usize (Array.make 6#usize [255#u8,37#u8,0#u8,0#u8,0#u8,0#u8])) :
    X86_64.decode (fetch m (p+14)) = (10,.imm 11 site.bv) ∧
    X86_64.decode (fetch m (p+24)) = (6,.jump false true 0) := by
  have b0 : fetch m (p+14) 0 = 73 := (built_fetch load (by decide) hm 14 0 (by decide)).trans (by decide +kernel)
  have b1 : fetch m (p+14) 1 = 187 := (built_fetch load (by decide) hm 14 1 (by decide)).trans (by decide +kernel)
  have j : ∀ k : Nat, k < 6 → fetch m (p+24) k = bytesAt
      (Array.make 6#usize [255#u8,37#u8,0#u8,0#u8,0#u8,0#u8]) 0 k :=
    fun k hk => built_fetch load (by decide) jump 0 k (by simpa using hk)
  constructor
  · have w := built_literal load (by decide) sit hx
    simp at b0 b1
    simp [X86_64.decode,b0,b1]
    change Isa.read m (p + 16) 8 = site.bv at w
    rw [← w]
    simp [X86_64.dword,fetch,Isa.read,BitVec.add_assoc]
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    change i < 64 at hi
    simp [BitVec.getLsbD_setWidth,BitVec.getLsbD_signExtend,BitVec.getLsbD_shiftLeft]
    simp -index only [BitVec.getLsbD_append]
    split_ifs <;> first | omega | simp (disch := omega) [*,Nat.sub_sub]
    all_goals omega
  · simp only [X86_64.decode,X86_64.dword,Nat.reduceAdd,j 0 (by decide),j 1 (by decide),
      j 2 (by decide),j 3 (by decide),j 4 (by decide),j 5 (by decide)]
    rfl

theorem intel_built_steps (s : X86_64.State) (pc site dispatch target : U64)
    (a : Array U8 80#usize)
    (h : thunk.build 62#u16 pc site dispatch target = ok (.Ok a))
    (f : s.fault = false) (r : s.halted = false) (atPC : s.rip = pc.bv)
    (load : Loaded s.mem pc.bv a.to_slice)
    (after : Loaded (Isa.write s.mem (s.gpr 4 - 136) 8 (s.gpr 11)) pc.bv a.to_slice) :
    let t := X86_64.steps s 5
    (t.rip = dispatch.bv ∧ t.gpr 11 = site.bv ∧ t.gpr 4 = s.gpr 4 - 136 ∧
    Isa.read t.mem (t.gpr 4) 8 = s.gpr 11 ∧ t.rflags = s.rflags ∧ t.fault = false) ∧
    (PublicX86.canonical dispatch.bv → t = PublicIsa.Intel.entry s site.bv false) := by
  rw [← atPC] at load after
  obtain ⟨b,hb,hv⟩ := built_validated _ _ _ _ _ _ h
  change ok a.to_slice = ok b at hb
  simp at hb
  subst b
  obtain ⟨x,y,hx,hy,m0,m1,m2,m3⟩ := intel_layout _ _ _ _ _ hv
  obtain ⟨d0,d1,d2⟩ := intel_decode_head load m0
  obtain ⟨d3,d4⟩ := intel_transfer after m0 m1 hx m2
  have dest := built_literal after (by decide) m3 hy
  have sp : s.gpr 4 + (-128) - 8 = s.gpr 4 - 136 := by
    simp only [BitVec.sub_eq_add_neg, BitVec.add_assoc]
    rfl
  unfold fetch at d0 d1 d2 d3 d4
  erw [X86_64.steps,X86_64.step,d0]
  simp only [r,f,Bool.or_self,Bool.false_eq_true,ite_false,X86_64.execute]
  erw [X86_64.steps,X86_64.step,d1]
  simp only [Bool.or_self,Bool.false_eq_true,ite_false,X86_64.execute]
  simp only [BitVec.add_assoc]
  erw [X86_64.steps,X86_64.step,d2]
  simp only [Bool.or_self,Bool.false_eq_true,ite_false,X86_64.execute,X86_64.push,
    X86_64.put,BitVec.add_assoc,BEq.rfl,ite_true,sp]
  erw [X86_64.steps,X86_64.step,d3]
  simp only [Bool.or_self,Bool.false_eq_true,ite_false,X86_64.execute,X86_64.put,BitVec.add_assoc]
  erw [X86_64.steps,X86_64.step,d4]
  simp only [Bool.or_self,Bool.false_eq_true,ite_false,X86_64.execute,BitVec.add_assoc]
  rw [X86_64.steps]
  refine ⟨⟨dest,rfl,rfl,Isa.roundtrip _ _ _,rfl,rfl⟩,?_⟩
  intro valid
  change Isa.read (Isa.write s.mem (s.gpr 4 - 136) 8 (s.gpr 11)) (s.rip+30) 8 = dispatch.bv at dest
  simp [BitVec.sub_eq_add_neg] at dest
  simp [PublicIsa.Intel.entry,PublicX86.eval,PublicX86.Cpu.setRipChecked,
    PublicX86.Cpu.readOperand,PublicX86.Cpu.readMem,PublicX86.Ea.offset,
    PublicX86.Cpu.setRip,PublicX86.wellFormed2,PublicX86.Cpu.writeOperand,
    PublicX86.Cpu.setReg,X86_64.put,valid,dest,f,r,PublicX86.Cpu.push,
    PublicX86.Cpu.regs,X86_64.Reg.rsp,PublicX86.Size.bytes,PublicX86.Cpu.writeMem,BitVec.sub_eq_add_neg,BitVec.add_assoc]

theorem arm_fetch {p : Isa.Addr} {m : Isa.Memory} {b : Slice U8}
    (load : Loaded m p b) (hm : Matches b 0#usize thunk.ARM)
    (i : Nat) (hi : i + 4 ≤ 32) :
    Isa.read m (p + BitVec.ofNat 64 i) 4 = wordsAt thunk.ARM i := by
  have f (j : Nat) (hj : j < 4) :
      m (p + BitVec.ofNat 64 i + BitVec.ofNat 64 j) = bytesAt thunk.ARM i j := by
    rw [BitVec.add_assoc,← BitVec.ofNat_add,load _ (by omega)]
    unfold bytesAt
    have he : b.val[i+j]? = thunk.ARM.val[i+j]? := by
      simpa using hm (i+j) (show i+j < 32 from by omega)
    rw [he]
  simp only [Isa.read,f 0 (by decide),f 1 (by decide),f 2 (by decide),f 3 (by decide)]
  unfold wordsAt
  simp
  rw [BitVec.append_assoc,BitVec.append_assoc]
  rfl

def savedPair (s : AArch64.State) :=
  Isa.write (Isa.write s.mem (s.sp - 32) 8 (s.x 16)) (s.sp - 32 + 8) 8 (s.x 17)

def savedLink (s : AArch64.State) :=
  Isa.write (savedPair s) (s.sp - 32 + 16) 8 (s.x 30)

theorem arm_built_steps (s : AArch64.State) (pc site dispatch target : U64)
    (a : Array U8 80#usize)
    (h : thunk.build 183#u16 pc site dispatch target = ok (.Ok a))
    (f : s.fault = false) (atPC : s.pc = pc.bv)
    (load : Loaded s.mem pc.bv a.to_slice)
    (pair : Loaded (savedPair s) pc.bv a.to_slice)
    (after : Loaded (savedLink s) pc.bv a.to_slice) :
    let t := AArch64.steps s 7
    t.pc = dispatch.bv ∧ t.x 16 = site.bv ∧ t.x 17 = dispatch.bv ∧
    t.sp = s.sp - 32 ∧ t.mem = savedLink s ∧ t.fault = false := by
  rw [← atPC] at load pair after
  obtain ⟨b,hb,hv⟩ := built_validated _ _ _ _ _ _ h
  change ok a.to_slice = ok b at hb
  simp at hb
  subst b
  obtain ⟨x,y,hx,hy,m0,m1,m2,_⟩ := arm_layout _ _ _ _ _ hv
  have siteRead := built_literal after (by decide) m1 hx
  have dest := built_literal after (by decide) m2 hy
  have ds := arm_head
  simp only [show List.range 6 = [0,1,2,3,4,5] from by decide,List.map_cons,
    List.map_nil,List.cons.injEq] at ds
  obtain ⟨d0,d1,d2,d3,d4,d5,_⟩ := ds
  have w0 := arm_fetch load m0 0 (by decide)
  simp at w0
  have t4 (p : Isa.Addr) : AArch64.target (wordsAt thunk.ARM 16) p = p + 16 := by
    rw [show wordsAt thunk.ARM 16 = 0x58000090 from by decide +kernel]
    rfl
  have t5 (p : Isa.Addr) : AArch64.target (wordsAt thunk.ARM 20) p = p + 20 := by
    rw [show wordsAt thunk.ARM 20 = 0x580000b1 from by decide +kernel]
    rfl
  have d6 := arm_transfer
  simp at d0 d1 d2 d3 d4 d5
  have w1 := arm_fetch load m0 4 (by decide)
  have w2 := arm_fetch load m0 8 (by decide)
  have w3 := arm_fetch pair m0 12 (by decide)
  have w4 := arm_fetch after m0 16 (by decide)
  have w5 := arm_fetch after m0 20 (by decide)
  have w6 := arm_fetch after m0 24 (by decide)
  simp [savedPair,savedLink,BitVec.sub_eq_add_neg,BitVec.add_assoc] at w1 w2 w3 w4 w5 w6 siteRead dest
  suffices ∀ P : AArch64.State → Prop,
      P {s with pc := dispatch.bv, sp := s.sp - 32, mem := savedLink s, x := (AArch64.put (AArch64.put s 16 site.bv) 17 dispatch.bv).x} → P (AArch64.steps s 7) from
    this (fun t => t.pc = dispatch.bv ∧ t.x 16 = site.bv ∧ t.x 17 = dispatch.bv ∧
      t.sp = s.sp - 32 ∧ t.mem = savedLink s ∧ t.fault = false) ⟨rfl,rfl,rfl,rfl,rfl,f⟩
  intro P hp
  rewrite [AArch64.steps,AArch64.step]
  simp
  rewrite [w0,d0]
  simp [f,AArch64.execute]
  rewrite [AArch64.steps,AArch64.step]
  simp [BitVec.add_assoc]
  rewrite [w1,d1]
  simp [AArch64.execute]
  rewrite [AArch64.steps,AArch64.step]
  simp [BitVec.add_assoc]
  rewrite [w2,d2]
  simp [AArch64.execute,AArch64.reg,BitVec.add_assoc]
  rewrite [AArch64.steps,AArch64.step]
  simp [BitVec.add_assoc]
  rewrite [w3,d3]
  simp [AArch64.execute,AArch64.reg,BitVec.add_assoc]
  rewrite [AArch64.steps,AArch64.step]
  simp [BitVec.add_assoc]
  rewrite [w4,d4]
  simp [t4,AArch64.execute,AArch64.put,BitVec.add_assoc]
  rewrite [AArch64.steps,AArch64.step]
  simp [BitVec.add_assoc]
  rewrite [w5,d5]
  simp [t5,AArch64.execute,AArch64.put,BitVec.add_assoc]
  rewrite [AArch64.steps,AArch64.step]
  simp [BitVec.add_assoc]
  rewrite [w6,d6]
  simp [AArch64.execute,AArch64.reg]
  simp [AArch64.steps,siteRead,dest]
  simpa [savedLink,savedPair,BitVec.sub_eq_add_neg,BitVec.add_assoc,AArch64.put,f] using hp

theorem fast_validated (machine : U16) (pc site dispatcher target : U64)
    (bytes : Array U8 80#usize)
    (h : thunk.fast machine pc site dispatcher target = ok (.Ok bytes)) :
    ∃ s, core.array.Array.as_slice bytes = ok s ∧
      thunk.check_fast machine pc site dispatcher target s = ok (.Ok ()) := by
  unfold thunk.fast at h
  obtain ⟨_,_,h⟩ := unbind h
  split at h
  · obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨r,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    subst bytes
    exact ⟨x,hx,hr⟩
  · obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨r,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨⟨r,y⟩,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    obtain ⟨x,hx,h⟩ := unbind h
    obtain ⟨r,hr,h⟩ := unbind h
    cases r <;> simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
    subst bytes
    exact ⟨x,hx,hr⟩
  · simp at h

theorem fast_intel_layout (pc site dispatch target : U64) (b : Slice U8)
    (h : thunk.check_fast 62#u16 pc site dispatch target b = ok (.Ok ())) :
    ∃ x y, core.num.U64.to_le_bytes site = ok x ∧ core.num.U64.to_le_bytes dispatch = ok y ∧
      Matches b 0#usize thunk.FAST_X ∧ Matches b 6#usize x ∧
      Matches b 14#usize (Array.make 6#usize [255#u8,37#u8,0#u8,0#u8,0#u8,0#u8]) ∧
      Matches b 20#usize y := by
  unfold thunk.check_fast at h
  rw [ite_eq_left rfl] at h
  obtain ⟨_,_,w0,h⟩ := checked_window h
  obtain ⟨_,e0,h⟩ := unbind h
  split at h
  · simp at h
  have m0 := built_matches w0 e0 (by assumption)
  obtain ⟨_,_,w1,h⟩ := checked_window h
  obtain ⟨x,hx,h⟩ := unbind h
  obtain ⟨_,e1,h⟩ := unbind h
  split at h
  · simp at h
  have m1 := built_matches w1 e1 (by assumption)
  obtain ⟨_,_,w2,h⟩ := checked_window h
  obtain ⟨_,e2,h⟩ := unbind h
  split at h
  · simp at h
  have m2 := built_matches w2 e2 (by assumption)
  obtain ⟨_,_,w3,h⟩ := checked_window h
  obtain ⟨y,hy,h⟩ := unbind h
  obtain ⟨_,e3,h⟩ := unbind h
  split at h
  · simp at h
  exact ⟨x,y,hx,hy,m0,m1,m2,built_matches w3 e3 (by assumption)⟩

theorem fast_arm_layout (pc site dispatch target : U64) (b : Slice U8)
    (h : thunk.check_fast 183#u16 pc site dispatch target b = ok (.Ok ())) :
    ∃ x y, core.num.U64.to_le_bytes site = ok x ∧ core.num.U64.to_le_bytes dispatch = ok y ∧
      Matches b 0#usize thunk.FAST_A ∧ Matches b 16#usize x ∧
      Matches b 24#usize y ∧ Matches b 64#usize (Array.make 4#usize [223#u8,36#u8,3#u8,213#u8]) := by
  unfold thunk.check_fast at h
  rw [ite_eq_right (by decide)] at h
  obtain ⟨_,_,w0,h⟩ := checked_window h
  obtain ⟨_,e0,h⟩ := unbind h
  split at h
  · simp at h
  have m0 := built_matches w0 e0 (by assumption)
  obtain ⟨_,_,w1,h⟩ := checked_window h
  obtain ⟨x,hx,h⟩ := unbind h
  obtain ⟨_,e1,h⟩ := unbind h
  split at h
  · simp at h
  have m1 := built_matches w1 e1 (by assumption)
  obtain ⟨_,_,w2,h⟩ := checked_window h
  obtain ⟨y,hy,h⟩ := unbind h
  obtain ⟨_,e2,h⟩ := unbind h
  split at h
  · simp at h
  have m2 := built_matches w2 e2 (by assumption)
  obtain ⟨_,_,w3,h⟩ := checked_window h
  obtain ⟨_,e3,h⟩ := unbind h
  split at h
  · simp at h
  exact ⟨x,y,hx,hy,m0,m1,m2,built_matches w3 e3 (by assumption)⟩

theorem fast_transfer {p : Isa.Addr} {m : Isa.Memory} {b : Slice U8}
    {x : Array U8 8#usize} {site : U64} (load : Loaded m p b) (hm : Matches b 0#usize thunk.FAST_X)
    (sit : Matches b 6#usize x) (hx : core.num.U64.to_le_bytes site = ok x)
    (jump : Matches b 14#usize (Array.make 6#usize [255#u8,37#u8,0#u8,0#u8,0#u8,0#u8])) :
    X86_64.decode (fetch m (p+4)) = (10,.imm 11 site.bv) ∧
    X86_64.decode (fetch m (p+14)) = (6,.jump false true 0) := by
  have b0 : fetch m (p+4) 0 = 73 := (built_fetch load (by decide) hm 4 0 (by decide)).trans (by decide +kernel)
  have b1 : fetch m (p+4) 1 = 187 := (built_fetch load (by decide) hm 4 1 (by decide)).trans (by decide +kernel)
  have j : ∀ k : Nat, k < 6 → fetch m (p+14) k = bytesAt
      (Array.make 6#usize [255#u8,37#u8,0#u8,0#u8,0#u8,0#u8]) 0 k :=
    fun k hk => built_fetch load (by decide) jump 0 k (by simpa using hk)
  constructor
  · have w := built_literal load (by decide) sit hx
    simp at b0 b1
    simp [X86_64.decode,b0,b1]
    change Isa.read m (p + 6) 8 = site.bv at w
    rw [← w]
    simp [X86_64.dword,fetch,Isa.read,BitVec.add_assoc]
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    change i < 64 at hi
    simp [BitVec.getLsbD_setWidth,BitVec.getLsbD_signExtend,BitVec.getLsbD_shiftLeft]
    simp -index only [BitVec.getLsbD_append]
    split_ifs <;> first | omega | simp (disch := omega) [*,Nat.sub_sub]
    all_goals omega
  · simp only [X86_64.decode,X86_64.dword,Nat.reduceAdd,j 0 (by decide),j 1 (by decide),
      j 2 (by decide),j 3 (by decide),j 4 (by decide),j 5 (by decide)]
    rfl

theorem fast_intel_steps (s : X86_64.State) (pc site dispatch target : U64)
    (a : Array U8 80#usize)
    (h : thunk.fast 62#u16 pc site dispatch target = ok (.Ok a))
    (f : s.fault = false) (r : s.halted = false) (atPC : s.rip = pc.bv)
    (load : Loaded s.mem pc.bv a.to_slice)
    :
    let t := X86_64.steps s 3
    (t.rip = dispatch.bv ∧ t.gpr 11 = site.bv ∧ t.gpr 4 = s.gpr 4 ∧
      t.mem = s.mem ∧ t.rflags = s.rflags ∧ t.fault = false) ∧
    (PublicX86.canonical dispatch.bv → t = PublicIsa.Intel.entry s site.bv true) := by
  rw [← atPC] at load
  obtain ⟨b,hb,hv⟩ := fast_validated _ _ _ _ _ _ h
  change ok a.to_slice = ok b at hb
  simp at hb
  subst b
  obtain ⟨x,y,hx,hy,m0,m1,m2,m3⟩ := fast_intel_layout _ _ _ _ _ hv
  have f0 := built_fetch load (by decide) m0 0
  simp at f0
  have d0 : X86_64.decode (fetch s.mem s.rip) = (4,.nop) := by
    have b0 : fetch s.mem s.rip 0 = 243 := (f0 0 (by decide)).trans (by decide +kernel)
    have b1 : fetch s.mem s.rip 1 = 15 := (f0 1 (by decide)).trans (by decide +kernel)
    have b2 : fetch s.mem s.rip 2 = 30 := (f0 2 (by decide)).trans (by decide +kernel)
    have b3 : fetch s.mem s.rip 3 = 250 := (f0 3 (by decide)).trans (by decide +kernel)
    simp [X86_64.decode,b0,b1,b2,b3]
  obtain ⟨d3,d4⟩ := fast_transfer load m0 m1 hx m2
  have dest := built_literal load (by decide) m3 hy
  unfold fetch at d0 d3 d4
  erw [X86_64.steps,X86_64.step,d0]
  simp only [r,f,Bool.or_self,Bool.false_eq_true,ite_false,X86_64.execute]
  erw [X86_64.steps,X86_64.step,d3]
  simp only [Bool.or_self,Bool.false_eq_true,ite_false,X86_64.execute,X86_64.put,BitVec.add_assoc]
  erw [X86_64.steps,X86_64.step,d4]
  simp only [Bool.or_self,Bool.false_eq_true,ite_false,X86_64.execute,BitVec.add_assoc]
  rw [X86_64.steps]
  refine ⟨⟨dest,rfl,rfl,rfl,rfl,rfl⟩,?_⟩
  intro valid
  change Isa.read s.mem (s.rip+20) 8 = dispatch.bv at dest
  simp at dest
  simp [PublicIsa.Intel.entry,PublicX86.eval,PublicX86.Cpu.setRipChecked,
    PublicX86.Cpu.readOperand,PublicX86.Cpu.readMem,PublicX86.Ea.offset,
    PublicX86.Cpu.setRip,PublicX86.wellFormed2,PublicX86.Cpu.writeOperand,
    PublicX86.Cpu.setReg,X86_64.put,valid,dest,f,r]

theorem fast_arm_fetch {p : Isa.Addr} {m : Isa.Memory} {b : Slice U8}
    (load : Loaded m p b) (hm : Matches b 0#usize thunk.FAST_A)
    (i : Nat) (hi : i + 4 ≤ 16) :
    Isa.read m (p + BitVec.ofNat 64 i) 4 = wordsAt thunk.FAST_A i := by
  have f (j : Nat) (hj : j < 4) :
      m (p + BitVec.ofNat 64 i + BitVec.ofNat 64 j) = bytesAt thunk.FAST_A i j := by
    rw [BitVec.add_assoc,← BitVec.ofNat_add,load _ (by omega)]
    unfold bytesAt
    have he : b.val[i+j]? = thunk.FAST_A.val[i+j]? := by
      simpa using hm (i+j) (show i+j < 16 from by omega)
    rw [he]
  simp only [Isa.read,f 0 (by decide),f 1 (by decide),f 2 (by decide),f 3 (by decide)]
  unfold wordsAt
  simp
  rw [BitVec.append_assoc,BitVec.append_assoc]
  rfl


theorem fast_arm_steps (s : AArch64.State) (pc site dispatch target : U64)
    (a : Array U8 80#usize)
    (h : thunk.fast 183#u16 pc site dispatch target = ok (.Ok a))
    (f : s.fault = false) (atPC : s.pc = pc.bv)
    (load : Loaded s.mem pc.bv a.to_slice) :
    let t := AArch64.steps s 4
    t.pc = dispatch.bv ∧ t.x 16 = site.bv ∧ t.x 17 = dispatch.bv ∧
    t.sp = s.sp ∧ t.mem = s.mem ∧ t.fault = false := by
  rw [← atPC] at load
  obtain ⟨b,hb,hv⟩ := fast_validated _ _ _ _ _ _ h
  change ok a.to_slice = ok b at hb
  simp at hb
  subst b
  obtain ⟨x,y,hx,hy,m0,m1,m2,_⟩ := fast_arm_layout _ _ _ _ _ hv
  have siteRead := built_literal load (by decide) m1 hx
  have dest := built_literal load (by decide) m2 hy
  have w0 := fast_arm_fetch load m0 0 (by decide)
  rw [show wordsAt thunk.FAST_A 0 = 0xd50324df from by decide +kernel] at w0
  have w1 := fast_arm_fetch load m0 4 (by decide)
  rw [show wordsAt thunk.FAST_A 4 = 0x58000070 from by decide +kernel] at w1
  have w2 := fast_arm_fetch load m0 8 (by decide)
  rw [show wordsAt thunk.FAST_A 8 = 0x58000091 from by decide +kernel] at w2
  have w3 := fast_arm_fetch load m0 12 (by decide)
  rw [show wordsAt thunk.FAST_A 12 = 0xd61f0220 from by decide +kernel] at w3
  simp at w0 w1 w2 w3 siteRead dest
  have d0 : AArch64.decode 0xd50324df = .hint := by decide +kernel
  have d1 : AArch64.decode 0x58000070 = .literal false 1 16 := by decide +kernel
  have d2 : AArch64.decode 0x58000091 = .literal false 1 17 := by decide +kernel
  have d3 : AArch64.decode 0xd61f0220 = .indirect 17 := by decide +kernel
  have t1 (p : Isa.Addr) : AArch64.target 0x58000070 p = p+12 := by rfl
  have t2 (p : Isa.Addr) : AArch64.target 0x58000091 p = p+16 := by rfl
  simp at d0 d1 d2 d3 t1 t2
  rewrite [AArch64.steps,AArch64.step]
  simp
  rewrite [w0,d0]
  simp [f,AArch64.execute]
  rewrite [AArch64.steps,AArch64.step]
  simp [BitVec.add_assoc]
  rewrite [w1,d1]
  simp [t1,AArch64.execute,AArch64.put,BitVec.add_assoc]
  rewrite [AArch64.steps,AArch64.step]
  simp [BitVec.add_assoc]
  rewrite [w2,d2]
  simp [t2,AArch64.execute,AArch64.put,BitVec.add_assoc]
  rewrite [AArch64.steps,AArch64.step]
  simp [BitVec.add_assoc]
  rewrite [w3,d3]
  simp [AArch64.execute,AArch64.reg]
  simp [AArch64.steps,siteRead,dest]
