import InlineHookCore.Isa.AArch64
import InlineHookCore.Verification.Planning

namespace inline_hook_core
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option maxHeartbeats 1500000
set_option maxRecDepth 2048
set_option linter.unusedSimpArgs false

theorem difference (t dst : U64) (bits : U32) (v : I64)
    (h : delta t dst bits = ok (.Ok v)) : dst.bv + v.bv = t.bv := by
  have eq := (delta_sound _ _ _ _ h).2.2.2.2
  change (dst.bv.toNat : ℤ) + v.bv.toInt = t.bv.toNat at eq
  have he := congrArg (BitVec.ofInt 64) eq
  rw [BitVec.ofInt_add, BitVec.ofInt_toInt, BitVec.ofInt_natCast, BitVec.ofInt_natCast,
    BitVec.ofNat_toNat, BitVec.ofNat_toNat] at he
  exact he

theorem extracted_signed (w : U32) :
    aarch64.signed w 26#u32 =
    ok ⟨((w.bv.zeroExtend 64) <<< 38).sshiftRight 38⟩ := by
  have a : (64#u32 - 26#u32) = ok 38#u32 := rfl
  have b (x : I64) : (x <<< 38#u32) = ok ⟨x.bv <<< 38⟩ := rfl
  have c (x : I64) : (x >>> 38#u32) = ok ⟨x.bv.sshiftRight 38⟩ := rfl
  simp only [aarch64.signed, lift, bind_ok, a,b,c]
  rfl

theorem branch_target (w : U32) (p : U64)
    (h : w &&& 2080374784#u32 = 335544320#u32)
    (hne : w &&& 520093696#u32 ≠ 268435456#u32) :
    aarch64.target w p = ok (.Some ⟨p.bv + Relocation.branchOffset w.bv 26 0⟩) := by
  have a (x : U32) : (x >>> 0#u32) = ok x := by
    change ok ((⟨x.bv >>> 0⟩ : U32)) = _
    simp
  have b (x : I64) : (x <<< 2#u32) = ok ⟨x.bv <<< 2⟩ := rfl
  have c (x y : U64) : core.num.U64.wrapping_add x y = ok ⟨x.bv + y.bv⟩ := rfl
  simp only [aarch64.target,lift,bind_ok,ite_eq_right hne,aarch64.class,ite_eq_left h,
    core.option.Option.map]
  change (do
    let r ← (do
      let m ← lift (w &&& 67108863#u32)
      let i ← m >>> 0#u32
      let j ← aarch64.signed i 26#u32
      let k ← j <<< 2#u32
      let l ← lift (IScalar.hcast .U64 k)
      core.num.U64.wrapping_add p l)
    ok (core.option.Option.Some r)) = _
  simp only [a,extracted_signed,b,c,lift]
  simp
  rw [← Relocation.signed26]
  rfl

theorem fit28 (d : I64) (lo : -(2:ℤ)^27 ≤ d.val) (hi : d.val < 2^27)
    (aligned : d.bv &&& 3 = 0) : Relocation.fits d.bv 26 2 := by
  let x : BitVec 64 := d.bv
  have bound : (x.setWidth 28).signExtend 64 = x := by
    have e : x.toInt.bmod (2^28) = x.toInt := by
      apply Int.bmod_eq_of_le <;> norm_num
      · exact lo
      · exact hi
    have e' : (x.signExtend 28).signExtend 64 = x := by
      apply BitVec.eq_of_toInt_eq
      rw [BitVec.toInt_signExtend_of_le (by decide),
        BitVec.toInt_signExtend_eq_toInt_bmod_of_le _ (by decide), e]
    exact Eq.trans (Relocation.extend28 x) e'
  change x &&& 3 = 0 at aligned
  change Relocation.fits x 26 2
  unfold Relocation.fits
  calc
    _ = (x.setWidth 28).signExtend 64 &&& ~~~(3 : BitVec 64) := Relocation.scale28 x
    _ = x := by
      rw [bound]
      exact Eq.trans (show x &&& ~~~(3 : BitVec 64) = (x &&& 3) ||| (x &&& ~~~(3 : BitVec 64)) by
        rw [aligned]; exact BitVec.zero_or.symm) (by rw [← BitVec.and_or_distrib_left,
          BitVec.or_not_self, BitVec.and_allOnes])

theorem relocate_branch (w z : U32) (p dst : U64)
    (kind : w &&& 2080374784#u32 = 335544320#u32)
    (h : aarch64.relocate w p dst = ok (.Ok z)) :
    dst.bv + Relocation.branchOffset z.bv 26 0 =
      p.bv + Relocation.branchOffset w.bv 26 0 ∧
    z.bv &&& 0xfc000000 = w.bv &&& 0xfc000000 := by
  have hne : w &&& 520093696#u32 ≠ 268435456#u32 := by
    intro h'
    have a := congrArg UScalar.bv kind
    have b := congrArg UScalar.bv h'
    change w.bv &&& 0x7c000000 = 0x14000000 at a
    change w.bv &&& 0x1f000000 = 0x10000000 at b
    have ha := congrArg (fun x : BitVec 32 => x.getLsbD 26) a
    have hb := congrArg (fun x : BitVec 32 => x.getLsbD 26) b
    simp only [BitVec.getLsbD_and] at ha hb
    change (w.bv.getLsbD 26 && true) = true at ha
    change (w.bv.getLsbD 26 && true) = false at hb
    rw [ha] at hb
    cases hb
  have ht := branch_target w p kind hne
  simp only [aarch64.relocate, lift, bind_ok, ht, ite_eq_right hne, aarch64.class,
    ite_eq_left kind, core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
  iterate 2
    split at h
    · simp at h
  have add : (26#u32 + 2#u32) = ok 28#u32 := rfl
  obtain ⟨bits,hb,h⟩ := unbind h
  change (26#u32 + 2#u32) = ok bits at hb
  rw [add,ok.injEq] at hb
  subst bits
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok v =>
    have a : (1#i64 <<< 2#u32) = ok 4#i64 := rfl
    have b : (4#i64 - 1#i64) = ok 3#i64 := rfl
    have c (x : I64) : (x >>> 2#u32) = ok ⟨x.bv.sshiftRight 2⟩ := rfl
    have d (x : U32) : (x <<< 0#u32) = ok ⟨x.bv <<< 0⟩ := rfl
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok,a,b,c,d] at h
    split at h
    · simp at h
    rename_i aligned
    have al : v &&& 3#i64 = 0#i64 := IScalar.eq_of_val_eq (by simpa using aligned)
    have hd := difference _ _ _ _ hr
    have lim := (delta_sound _ _ _ _ hr).2.2
    have fit := fit28 v lim.1 lim.2.1 (congrArg IScalar.bv al)
    simp only [ok.injEq,core.result.Result.Ok.injEq] at h
    subst z
    change dst.bv + v.bv = p.bv + Relocation.branchOffset w.bv 26 0 at hd
    rw [← hd]
    change dst.bv + Relocation.branchOffset ((w.bv &&& ~~~(67108863 : BitVec 32)) |||
      (((v.bv.sshiftRight 2).signExtend 32 <<< 0) &&& 67108863)) 26 0 = _ ∧ _
    change _ ∧ ((w.bv &&& ~~~(67108863 : BitVec 32)) ||| (((v.bv.sshiftRight 2).signExtend 32 <<< 0) &&& 67108863)) &&& 0xfc000000 = w.bv &&& 0xfc000000
    exact Relocation.branch_field w.bv dst.bv v.bv fit

theorem branch_decode (x : BitVec 32) (kind : x &&& 0x7c000000 = 0x14000000)
    (pc : Isa.Addr) :
    AArch64.decode x = .branch (x.getLsbD 31) ∧
    AArch64.target x pc = pc + Relocation.branchOffset x 26 0 := by
  have hn : x &&& 0x1f000000 ≠ 0x10000000 := by
    intro h'
    have a := congrArg (fun v : BitVec 32 => v.getLsbD 26) kind
    have b := congrArg (fun v : BitVec 32 => v.getLsbD 26) h'
    simp only [BitVec.getLsbD_and] at a b
    change (x.getLsbD 26 && true) = true at a
    change (x.getLsbD 26 && true) = false at b
    rw [a] at b
    cases b
  simp only [AArch64.decode, AArch64.target, beq_iff_eq,kind,hn,ite_false,ite_true,
    not_false_eq_true, and_self]

theorem relocated_branch_step (w z : U32) (p dst : U64) (s : AArch64.State)
    (ready : s.fault = false)
    (kind : w &&& 2080374784#u32 = 335544320#u32)
    (h : aarch64.relocate w p dst = ok (.Ok z)) :
    let src := AArch64.step {s with pc := p.bv} w.bv
    let out := AArch64.step {s with pc := dst.bv} z.bv
    src.pc = p.bv + Relocation.branchOffset w.bv 26 0 ∧
    out = (if w.bv.getLsbD 31 then AArch64.put src 30 (dst.bv+4) else src) := by
  obtain ⟨ht,hm⟩ := relocate_branch _ _ _ _ kind h
  have hw := congrArg UScalar.bv kind
  change w.bv &&& 0x7c000000 = 0x14000000 at hw
  have hz := congrArg (fun x : BitVec 32 => x &&& 0x7c000000) hm
  simp only [BitVec.and_assoc,show (0xfc000000 : BitVec 32) &&& 0x7c000000 = 0x7c000000 from by decide,hw] at hz
  have bit := congrArg (fun x : BitVec 32 => x.getLsbD 31) hm
  simp only [BitVec.getLsbD_and] at bit
  change (z.bv.getLsbD 31 && true) = (w.bv.getLsbD 31 && true) at bit
  simp only [Bool.and_true] at bit
  obtain ⟨da,ta⟩ := branch_decode _ hw p.bv
  obtain ⟨db,tb⟩ := branch_decode _ hz dst.bv
  simp only [AArch64.step,ready, Bool.false_eq_true,ite_false,da,db,ta,tb,ht,bit]
  cases e : w.bv.getLsbD 31
  · exact ⟨rfl,rfl⟩
  · refine ⟨rfl,?_⟩
    simp only [AArch64.execute,AArch64.put,ite_true]
    congr 1
    funext i
    split <;> rfl

theorem signed19 (w : U32) :
    aarch64.signed w 19#u32 =
    ok ⟨((w.bv.zeroExtend 64) <<< 45).sshiftRight 45⟩ := by
  have a : (64#u32 - 19#u32) = ok 45#u32 := rfl
  have b (x : I64) : (x <<< 45#u32) = ok ⟨x.bv <<< 45⟩ := rfl
  have c (x : I64) : (x >>> 45#u32) = ok ⟨x.bv.sshiftRight 45⟩ := rfl
  simp only [aarch64.signed, lift, bind_ok, a,b,c]
  rfl

theorem target19 (w : U32) (p : U64)
    (h : aarch64.class w = ok (.Some (16777184#u32,5#u32,19#u32,2#u32)))
    (hne : w &&& 520093696#u32 ≠ 268435456#u32) :
    aarch64.target w p = ok (.Some ⟨p.bv + Relocation.branchOffset w.bv 19 5⟩) := by
  have a (x : U32) : (x >>> 5#u32) = ok ⟨x.bv >>> 5⟩ := rfl
  have b (x : I64) : (x <<< 2#u32) = ok ⟨x.bv <<< 2⟩ := rfl
  have c (x y : U64) : core.num.U64.wrapping_add x y = ok ⟨x.bv + y.bv⟩ := rfl
  simp only [aarch64.target,lift,bind_ok,ite_eq_right hne,h,
    core.option.Option.map]
  change (do
    let r ← (do
      let m ← lift (w &&& 16777184#u32)
      let i ← m >>> 5#u32
      let j ← aarch64.signed i 19#u32
      let k ← j <<< 2#u32
      let l ← lift (IScalar.hcast .U64 k)
      core.num.U64.wrapping_add p l)
    ok (core.option.Option.Some r)) = _
  simp only [a,signed19,b,c,lift]
  simp
  rw [← Relocation.signed19]
  rfl

theorem fit21 (d : I64) (lo : -(2:ℤ)^20 ≤ d.val) (hi : d.val < 2^20)
    (aligned : d.bv &&& 3 = 0) : Relocation.fits d.bv 19 2 := by
  let x : BitVec 64 := d.bv
  have bound : (x.setWidth 21).signExtend 64 = x := by
    have e : x.toInt.bmod (2^21) = x.toInt := by
      apply Int.bmod_eq_of_le <;> norm_num
      · exact lo
      · exact hi
    have e' : (x.signExtend 21).signExtend 64 = x := by
      apply BitVec.eq_of_toInt_eq
      rw [BitVec.toInt_signExtend_of_le (by decide),
        BitVec.toInt_signExtend_eq_toInt_bmod_of_le _ (by decide), e]
    exact Eq.trans (Relocation.extend21 x) e'
  change x &&& 3 = 0 at aligned
  change Relocation.fits x 19 2
  unfold Relocation.fits
  calc
    _ = (x.setWidth 21).signExtend 64 &&& ~~~(3 : BitVec 64) := Relocation.scale21 x
    _ = x := by
      rw [bound]
      exact Eq.trans (show x &&& ~~~(3 : BitVec 64) = (x &&& 3) ||| (x &&& ~~~(3 : BitVec 64)) by
        rw [aligned]; exact BitVec.zero_or.symm) (by rw [← BitVec.and_or_distrib_left,
          BitVec.or_not_self, BitVec.and_allOnes])

theorem relocate19 (w z : U32) (p dst : U64)
    (kind : aarch64.class w = ok (.Some (16777184#u32,5#u32,19#u32,2#u32)))
    (hne : w &&& 520093696#u32 ≠ 268435456#u32)
    (h : aarch64.relocate w p dst = ok (.Ok z)) :
    dst.bv + Relocation.branchOffset z.bv 19 5 =
      p.bv + Relocation.branchOffset w.bv 19 5 ∧
    z.bv &&& 0xff00001f = w.bv &&& 0xff00001f := by
  have ht := target19 w p kind hne
  simp only [aarch64.relocate, lift, bind_ok, ht, ite_eq_right hne, kind, core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
  iterate 2
    split at h
    · simp at h
  have add : (19#u32 + 2#u32) = ok 21#u32 := rfl
  obtain ⟨bits,hb,h⟩ := unbind h
  change (19#u32 + 2#u32) = ok bits at hb
  rw [add,ok.injEq] at hb
  subst bits
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok v =>
    have a : (1#i64 <<< 2#u32) = ok 4#i64 := rfl
    have b : (4#i64 - 1#i64) = ok 3#i64 := rfl
    have c (x : I64) : (x >>> 2#u32) = ok ⟨x.bv.sshiftRight 2⟩ := rfl
    have d (x : U32) : (x <<< 5#u32) = ok ⟨x.bv <<< 5⟩ := rfl
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok,a,b,c,d] at h
    split at h
    · simp at h
    rename_i aligned
    have al : v &&& 3#i64 = 0#i64 := IScalar.eq_of_val_eq (by simpa using aligned)
    have hd := difference _ _ _ _ hr
    have lim := (delta_sound _ _ _ _ hr).2.2
    have fit := fit21 v lim.1 lim.2.1 (congrArg IScalar.bv al)
    simp only [ok.injEq,core.result.Result.Ok.injEq] at h
    subst z
    change dst.bv + v.bv = p.bv + Relocation.branchOffset w.bv 19 5 at hd
    rw [← hd]
    change dst.bv + Relocation.branchOffset ((w.bv &&& ~~~(16777184 : BitVec 32)) |||
      (((v.bv.sshiftRight 2).signExtend 32 <<< 5) &&& 16777184)) 19 5 = _ ∧ _
    change _ ∧ ((w.bv &&& ~~~(16777184 : BitVec 32)) ||| (((v.bv.sshiftRight 2).signExtend 32 <<< 5) &&& 16777184)) &&& 0xff00001f = w.bv &&& 0xff00001f
    exact Relocation.field19 w.bv dst.bv v.bv fit


theorem signed14 (w : U32) :
    aarch64.signed w 14#u32 =
    ok ⟨((w.bv.zeroExtend 64) <<< 50).sshiftRight 50⟩ := by
  have a : (64#u32 - 14#u32) = ok 50#u32 := rfl
  have b (x : I64) : (x <<< 50#u32) = ok ⟨x.bv <<< 50⟩ := rfl
  have c (x : I64) : (x >>> 50#u32) = ok ⟨x.bv.sshiftRight 50⟩ := rfl
  simp only [aarch64.signed, lift, bind_ok, a,b,c]
  rfl

theorem target14 (w : U32) (p : U64)
    (h : aarch64.class w = ok (.Some (524256#u32,5#u32,14#u32,2#u32)))
    (hne : w &&& 520093696#u32 ≠ 268435456#u32) :
    aarch64.target w p = ok (.Some ⟨p.bv + Relocation.branchOffset w.bv 14 5⟩) := by
  have a (x : U32) : (x >>> 5#u32) = ok ⟨x.bv >>> 5⟩ := rfl
  have b (x : I64) : (x <<< 2#u32) = ok ⟨x.bv <<< 2⟩ := rfl
  have c (x y : U64) : core.num.U64.wrapping_add x y = ok ⟨x.bv + y.bv⟩ := rfl
  simp only [aarch64.target,lift,bind_ok,ite_eq_right hne,h,
    core.option.Option.map]
  change (do
    let r ← (do
      let m ← lift (w &&& 524256#u32)
      let i ← m >>> 5#u32
      let j ← aarch64.signed i 14#u32
      let k ← j <<< 2#u32
      let l ← lift (IScalar.hcast .U64 k)
      core.num.U64.wrapping_add p l)
    ok (core.option.Option.Some r)) = _
  simp only [a,signed14,b,c,lift]
  simp
  rw [← Relocation.signed14]
  rfl

theorem fit16 (d : I64) (lo : -(2:ℤ)^15 ≤ d.val) (hi : d.val < 2^15)
    (aligned : d.bv &&& 3 = 0) : Relocation.fits d.bv 14 2 := by
  let x : BitVec 64 := d.bv
  have bound : (x.setWidth 16).signExtend 64 = x := by
    have e : x.toInt.bmod (2^16) = x.toInt := by
      apply Int.bmod_eq_of_le <;> norm_num
      · exact lo
      · exact hi
    have e' : (x.signExtend 16).signExtend 64 = x := by
      apply BitVec.eq_of_toInt_eq
      rw [BitVec.toInt_signExtend_of_le (by decide),
        BitVec.toInt_signExtend_eq_toInt_bmod_of_le _ (by decide), e]
    exact Eq.trans (Relocation.extend16 x) e'
  change x &&& 3 = 0 at aligned
  change Relocation.fits x 14 2
  unfold Relocation.fits
  calc
    _ = (x.setWidth 16).signExtend 64 &&& ~~~(3 : BitVec 64) := Relocation.scale16 x
    _ = x := by
      rw [bound]
      exact Eq.trans (show x &&& ~~~(3 : BitVec 64) = (x &&& 3) ||| (x &&& ~~~(3 : BitVec 64)) by
        rw [aligned]; exact BitVec.zero_or.symm) (by rw [← BitVec.and_or_distrib_left,
          BitVec.or_not_self, BitVec.and_allOnes])

theorem relocate14 (w z : U32) (p dst : U64)
    (kind : aarch64.class w = ok (.Some (524256#u32,5#u32,14#u32,2#u32)))
    (hne : w &&& 520093696#u32 ≠ 268435456#u32)
    (h : aarch64.relocate w p dst = ok (.Ok z)) :
    dst.bv + Relocation.branchOffset z.bv 14 5 =
      p.bv + Relocation.branchOffset w.bv 14 5 ∧
    z.bv &&& 0xfff8001f = w.bv &&& 0xfff8001f := by
  have ht := target14 w p kind hne
  simp only [aarch64.relocate, lift, bind_ok, ht, ite_eq_right hne, kind, core.option.Option.ok_or,
    core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch] at h
  iterate 2
    split at h
    · simp at h
  have add : (14#u32 + 2#u32) = ok 16#u32 := rfl
  obtain ⟨bits,hb,h⟩ := unbind h
  change (14#u32 + 2#u32) = ok bits at hb
  rw [add,ok.injEq] at hb
  subst bits
  obtain ⟨r,hr,h⟩ := unbind h
  cases r with
  | Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
      core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
      core.convert.From.Blanket.from] at h
  | Ok v =>
    have a : (1#i64 <<< 2#u32) = ok 4#i64 := rfl
    have b : (4#i64 - 1#i64) = ok 3#i64 := rfl
    have c (x : I64) : (x >>> 2#u32) = ok ⟨x.bv.sshiftRight 2⟩ := rfl
    have d (x : U32) : (x <<< 5#u32) = ok ⟨x.bv <<< 5⟩ := rfl
    simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,bind_ok,a,b,c,d] at h
    split at h
    · simp at h
    rename_i aligned
    have al : v &&& 3#i64 = 0#i64 := IScalar.eq_of_val_eq (by simpa using aligned)
    have hd := difference _ _ _ _ hr
    have lim := (delta_sound _ _ _ _ hr).2.2
    have fit := fit16 v lim.1 lim.2.1 (congrArg IScalar.bv al)
    simp only [ok.injEq,core.result.Result.Ok.injEq] at h
    subst z
    change dst.bv + v.bv = p.bv + Relocation.branchOffset w.bv 14 5 at hd
    rw [← hd]
    change dst.bv + Relocation.branchOffset ((w.bv &&& ~~~(524256 : BitVec 32)) |||
      (((v.bv.sshiftRight 2).signExtend 32 <<< 5) &&& 524256)) 14 5 = _ ∧ _
    change _ ∧ ((w.bv &&& ~~~(524256 : BitVec 32)) ||| (((v.bv.sshiftRight 2).signExtend 32 <<< 5) &&& 524256)) &&& 0xfff8001f = w.bv &&& 0xfff8001f
    exact Relocation.field14 w.bv dst.bv v.bv fit


theorem submask (w z mask m : BitVec 32) (same : z &&& mask = w &&& mask)
    (incl : mask &&& m = m) : z &&& m = w &&& m := by
  have h := congrArg (fun x => x &&& m) same
  simpa only [BitVec.and_assoc,incl] using h

theorem disjoint_masks {x a b m n : BitVec 32} (h : x &&& a = m)
    (diff : m &&& b ≠ n &&& a) : x &&& b ≠ n := by
  intro hn
  apply diff
  rw [← h, ← hn, BitVec.and_assoc, BitVec.and_assoc, BitVec.and_comm a b]

theorem not19_of_test (x : BitVec 32) (ht : x &&& 0x7e000000 = 0x36000000) :
    AArch64.is19 x = false := by
  have h1 : x &&& 0xff000000 ≠ 0x54000000 := disjoint_masks ht (by decide)
  have h2 : x &&& 0x7e000000 ≠ 0x34000000 := disjoint_masks ht (by decide)
  have h3 : x &&& 0x3b000000 ≠ 0x18000000 := disjoint_masks ht (by decide)
  simp only [AArch64.is19,Bool.or_eq_false_iff,beq_eq_false_iff_ne]
  exact ⟨⟨h1,h2⟩,h3⟩

theorem step19 (w z : U32) (p dst : U64) (s : AArch64.State)
    (kind : aarch64.class w = ok (.Some (16777184#u32,5#u32,19#u32,2#u32)))
    (hne : w &&& 520093696#u32 ≠ 268435456#u32)
    (form : AArch64.is19 w.bv = true)
    (h : aarch64.relocate w p dst = ok (.Ok z)) (ready : s.fault = false) :
    let op := AArch64.decode19 (w.bv &&& 0xff00001f)
    let dest := p.bv + Relocation.branchOffset w.bv 19 5
    AArch64.step {s with pc := p.bv} w.bv = AArch64.execute {s with pc := p.bv} op dest (p.bv+4) ∧
    AArch64.step {s with pc := dst.bv} z.bv = AArch64.execute {s with pc := dst.bv} op dest (dst.bv+4) := by
  obtain ⟨t,m⟩ := relocate19 w z p dst kind hne h
  have other : w.bv &&& 0x1f000000 ≠ 0x10000000 := fun e => hne (by
    apply UScalar.eq_of_val_eq
    exact congrArg BitVec.toNat e)
  have nb : w.bv &&& 0x7c000000 ≠ 0x14000000 := by
    intro e
    have k : w &&& 2080374784#u32 = 335544320#u32 := UScalar.eq_of_val_eq (congrArg BitVec.toNat e)
    simp only [aarch64.class, lift, bind_ok, ite_eq_left k] at kind
    simp at kind
  have hb := submask _ _ _ 0x7c000000 m (by decide)
  have ha := submask _ _ _ 0x1f000000 m (by decide)
  have hc := submask _ _ _ 0x7e000000 m (by decide)
  have hd := submask _ _ _ 0xff000000 m (by decide)
  have hl := submask _ _ _ 0x3b000000 m (by decide)
  have eq19 : AArch64.is19 z.bv = AArch64.is19 w.bv := by
    simp only [AArch64.is19, hc,hd,hl]
  have eq14 : AArch64.is14 z.bv = AArch64.is14 w.bv := by
    simp only [AArch64.is14, hc]
  have nt : w.bv &&& 0x7e000000 ≠ 0x36000000 := by
    intro bad
    rw [not19_of_test _ bad] at form
    cases form
  simp only [AArch64.step,ready,Bool.false_eq_true,AArch64.decode,AArch64.target,
    ha,hb,hc,eq19,eq14,form,m,beq_iff_eq,nb,other,nt,ite_false,ite_true,t,and_self]

theorem step14 (w z : U32) (p dst : U64) (s : AArch64.State)
    (kind : aarch64.class w = ok (.Some (524256#u32,5#u32,14#u32,2#u32)))
    (hne : w &&& 520093696#u32 ≠ 268435456#u32)
    (form : AArch64.is14 w.bv = true)
    (h : aarch64.relocate w p dst = ok (.Ok z)) (ready : s.fault = false) :
    let op := AArch64.decode14 (w.bv &&& 0xfff8001f)
    let dest := p.bv + Relocation.branchOffset w.bv 14 5
    AArch64.step {s with pc := p.bv} w.bv = AArch64.execute {s with pc := p.bv} op dest (p.bv+4) ∧
    AArch64.step {s with pc := dst.bv} z.bv = AArch64.execute {s with pc := dst.bv} op dest (dst.bv+4) := by
  obtain ⟨t,m⟩ := relocate14 w z p dst kind hne h
  have other : w.bv &&& 0x1f000000 ≠ 0x10000000 := fun e => hne (by
    apply UScalar.eq_of_val_eq
    exact congrArg BitVec.toNat e)
  have nb : w.bv &&& 0x7c000000 ≠ 0x14000000 := by
    intro e
    have k : w &&& 2080374784#u32 = 335544320#u32 := UScalar.eq_of_val_eq (congrArg BitVec.toNat e)
    simp only [aarch64.class, lift, bind_ok, ite_eq_left k] at kind
    simp at kind
  have hb := submask _ _ _ 0x7c000000 m (by decide)
  have ha := submask _ _ _ 0x1f000000 m (by decide)
  have hc := submask _ _ _ 0x7e000000 m (by decide)
  have hd := submask _ _ _ 0xff000000 m (by decide)
  have hl := submask _ _ _ 0x3b000000 m (by decide)
  have eq19 : AArch64.is19 z.bv = AArch64.is19 w.bv := by
    simp only [AArch64.is19, hc,hd,hl]
  have eq14 : AArch64.is14 z.bv = AArch64.is14 w.bv := by
    simp only [AArch64.is14, hc]
  have nt : w.bv &&& 0x7e000000 = 0x36000000 := by simpa [AArch64.is14] using form
  have not19 := not19_of_test _ nt
  simp only [AArch64.step,ready,Bool.false_eq_true,AArch64.decode,AArch64.target,
    ha,hb,hc,eq19,eq14,form,not19,m,beq_iff_eq,nb,other,nt,ite_false,ite_true,t,and_self]

set_option maxHeartbeats 260000
theorem signed21 (w : U32) :
    aarch64.signed w 21#u32 = ok ⟨((w.bv.zeroExtend 64) <<< 43).sshiftRight 43⟩ := by
  have a : (64#u32 - 21#u32) = ok 43#u32 := rfl
  have b (x : I64) : (x <<< 43#u32) = ok ⟨x.bv <<< 43⟩ := rfl
  have c (x : I64) : (x >>> 43#u32) = ok ⟨x.bv.sshiftRight 43⟩ := rfl
  simp only [aarch64.signed,lift,bind_ok,a,b,c]
  rfl

def adrTarget (w : U32) (p : U64) : Isa.Addr :=
  if w &&& 2147483648#u32 != 0#u32 then
    (p.bv &&& ~~~(4095 : Isa.Addr)) + (Relocation.unpack21 w.bv <<< 12)
  else p.bv + Relocation.unpack21 w.bv

theorem target21 (w : U32) (p : U64)
    (h : w &&& 520093696#u32 = 268435456#u32) :
    aarch64.target w p = ok (.Some ⟨adrTarget w p⟩) := by
  have a (x : U32) : (x >>> 5#i32) = ok ⟨x.bv >>> 5⟩ := rfl
  have b (x : U32) : (x <<< 2#i32) = ok ⟨x.bv <<< 2⟩ := rfl
  have c (x : U32) : (x >>> 29#i32) = ok ⟨x.bv >>> 29⟩ := rfl
  have d (x : I64) : (x <<< 12#i32) = ok ⟨x.bv <<< 12⟩ := rfl
  have e (x : I64) : (x <<< 0#i32) = ok ⟨x.bv <<< 0⟩ := rfl
  have f (x y : U64) : core.num.U64.wrapping_add x y = ok ⟨x.bv + y.bv⟩ := rfl
  have cast64 (x : I64) : U64.bv (IScalar.hcast .U64 x) = x.bv := BitVec.signExtend_eq x.bv
  simp only [aarch64.target,lift,bind_ok,ite_eq_left h,a,b,c,signed21,adrTarget]
  split <;> simp only [bind_ok,d,e,f] <;> rw [← Relocation.split_sign]
  all_goals
    simp only [cast64, U64.bv, I64.bv, U32.bv, UScalar.bv_and, UScalar.bv_or,UScalar.bv_not,BitVec.shiftLeft_zero]
    rfl

theorem delta21 (t d : U64) (v : I64) (h : delta t d 21#u32 = ok (.Ok v)) :
    Relocation.fits v.bv 21 0 ∧ d.bv + v.bv = t.bv := by
  refine ⟨?_, difference _ _ _ _ h⟩
  have b := (delta_sound _ _ _ _ h).2.2
  have e : v.bv.toInt.bmod (2^21) = v.bv.toInt := by
    apply Int.bmod_eq_of_le <;> norm_num
    · exact b.1
    · exact b.2.1
  unfold Relocation.fits
  simp only [BitVec.shiftLeft_zero]
  change (v.bv <<< 43).sshiftRight 43 = v.bv
  rw [← Relocation.extend_signed21]
  apply BitVec.eq_of_toInt_eq
  rw [BitVec.toInt_signExtend_of_le (by decide),
    BitVec.toInt_signExtend_eq_toInt_bmod_of_le _ (by decide),e]

theorem relocate_address (w z : U32) (pc dst : U64)
    (h : w &&& 520093696#u32 = 268435456#u32)
    (r : aarch64.relocate w pc dst = ok (.Ok z)) :
    z.bv &&& 0x9f00001f = w.bv &&& 0x9f00001f ∧
    adrTarget z dst = adrTarget w pc := by
  have a (x : U64) : (x >>> 12#i32) = ok ⟨x.bv >>> 12⟩ := rfl
  have b (x : U32) : (x <<< 29#i32) = ok ⟨x.bv <<< 29⟩ := rfl
  have c (x : U32) : (x >>> 2#i32) = ok ⟨x.bv >>> 2⟩ := rfl
  have d (x : U32) : (x <<< 5#i32) = ok ⟨x.bv <<< 5⟩ := rfl
  simp only [aarch64.relocate,lift,bind_ok,target21 w pc h,ite_eq_left h,a,b,c,d] at r
  iterate 2
    split at r
    · simp at r
  split at r
  all_goals
    rename_i page
    obtain ⟨u,hu,r⟩ := unbind r
    cases u
    case Err => simp [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResultInfallibleE.from_residual,
        core.convert.From.Blanket.from] at r
    case' Ok v =>
      obtain ⟨fit,eq⟩ := delta21 _ _ _ hu
      simp only [core.result.Result.Insts.CoreOpsTry_traitTryTResultInfallibleE.branch,
        bind_ok,ok.injEq,core.result.Result.Ok.injEq] at r
      have enc : z.bv = Relocation.pack21 w.bv v.bv := by
        rw [← r]
        exact Relocation.address_field _ _
      obtain ⟨t,m⟩ := Relocation.imm21 w.bv v.bv fit
      rw [← enc] at t m
      have pg : z &&& 2147483648#u32 = w &&& 2147483648#u32 :=
        UScalar.eq_of_val_eq (congrArg BitVec.toNat (submask _ _ _ 0x80000000 m (by decide)))
      refine ⟨m,?_⟩
      unfold adrTarget
      rw [pg,t]
  · simp only [ite_eq_left page]
    change (dst.bv >>> 12) + v.bv = adrTarget w pc >>> 12 at eq
    unfold adrTarget at eq
    rw [ite_eq_left page] at eq
    have shift := congrArg (fun x : Isa.Addr => x <<< 12) eq
    rw [BitVec.shiftLeft_eq_mul_twoPow,BitVec.add_mul,BitVec.mul_twoPow_eq_shiftLeft,BitVec.mul_twoPow_eq_shiftLeft] at shift
    rw [Relocation.page_units, BitVec.shiftLeft_ushiftRight] at shift
    exact shift
  · simp only [ite_eq_right page]
    unfold adrTarget at eq
    rw [ite_eq_right page] at eq
    exact eq

theorem address_decode (w : U32) (pc : U64) (h : w.bv &&& 0x1f000000 = 0x10000000) :
    AArch64.decode w.bv = .address (w.bv &&& 31).toNat ∧
    AArch64.target w.bv pc.bv = adrTarget w pc := by
  have h0 : w.bv &&& 0x7c000000 ≠ 0x14000000 := disjoint_masks h (by decide)
  have h1 : w.bv &&& 0xff000000 ≠ 0x54000000 := disjoint_masks h (by decide)
  have h2 : w.bv &&& 0x7e000000 ≠ 0x34000000 := disjoint_masks h (by decide)
  have h3 : w.bv &&& 0x3b000000 ≠ 0x18000000 := disjoint_masks h (by decide)
  have h4 : w.bv &&& 0x7e000000 ≠ 0x36000000 := disjoint_masks h (by decide)
  have page : (w.bv &&& 0x80000000 != 0) = (w &&& 2147483648#u32 != 0#u32) := by
    apply Bool.eq_iff_iff.mpr
    simp only [bne_iff_ne,ne_eq,UScalar.eq_equiv,← BitVec.toNat_inj]
    rfl
  simp only [AArch64.decode, AArch64.is19,AArch64.is14,AArch64.target,adrTarget,
    page,beq_iff_eq,h0,h1,h2,h3,h4,h,ite_false,ite_true, Bool.or_eq_true,
    false_or, and_self]

theorem address_step (w z : U32) (pc dst : U64) (s : AArch64.State)
    (ready : s.fault = false) (h : w &&& 520093696#u32 = 268435456#u32)
    (r : aarch64.relocate w pc dst = ok (.Ok z)) :
    AArch64.step {s with pc := dst.bv} z.bv =
    {AArch64.step {s with pc := pc.bv} w.bv with pc := dst.bv+4} := by
  obtain ⟨m,t⟩ := relocate_address _ _ _ _ h r
  have hw := congrArg UScalar.bv h
  change w.bv &&& 0x1f000000 = 0x10000000 at hw
  have hz := (submask _ _ _ 0x1f000000 m (by decide)).trans hw
  obtain ⟨da,ta⟩ := address_decode w pc hw
  obtain ⟨db,tb⟩ := address_decode z dst hz
  have reg := submask _ _ _ 31 m (by decide)
  simp only [AArch64.step, ready,Bool.false_eq_true,ite_false,da,ta,db,tb,reg,t]
  rfl

theorem landing_steps (s : AArch64.State) (ready : s.fault = false) :
    let a := AArch64.step s 0xd50324df
    a = {s with pc := s.pc+4} ∧
    AArch64.step a 0xd503233f =
      AArch64.put {s with pc := s.pc+8} 30 (s.signIA (s.x 30) s.sp) := by
  have bti : AArch64.decode 0xd50324df = .hint := by decide +kernel
  have pac : AArch64.decode 0xd503233f = .pac := by decide +kernel
  simp only [AArch64.step,ready,Bool.false_eq_true,ite_false,bti,pac,AArch64.execute,
    BitVec.add_assoc]
  exact ⟨trivial,rfl⟩

theorem extracted_continuation (s : AArch64.State) (pc dest : U64) (word : U32)
    (ready : s.fault = false) (h : aarch64.branch pc dest = ok (.Ok word)) :
    AArch64.step {s with pc := pc.bv} word.bv = {s with pc := dest.bv} := by
  unfold aarch64.branch at h
  have eq := (relocated_branch_step _ _ _ _ s ready (by rfl) h).2
  have dec : AArch64.decode 0x14000000 = .branch false := by decide +kernel
  have addr (p : Isa.Addr) : AArch64.target 0x14000000 p = p := by
    change p + 0 = p
    exact BitVec.add_zero p
  change AArch64.step {s with pc := pc.bv} word.bv =
    AArch64.step {s with pc := dest.bv} 0x14000000 at eq
  rw [eq,AArch64.step,ready,dec]
  simp [AArch64.execute,addr]
  exact addr _

-- Derive the relocation class from the input word. Only memory loading,
-- readiness and a successful extraction are supplied by the caller.
set_option maxHeartbeats 2000000 in
theorem arm_relocated_fetch (w z : U32) (p dst : U64) (s : AArch64.State)
    (ready : s.fault = false)
    (src : Isa.read s.mem p.bv 4 = w.bv) (out : Isa.read s.mem dst.bv 4 = z.bv)
    (h : aarch64.relocate w p dst = ok (.Ok z)) :
    let a := AArch64.steps {s with pc := p.bv} 1
    let b := AArch64.steps {s with pc := dst.bv} 1
    if w &&& 2080374784#u32 = 335544320#u32 then
      a.pc = p.bv + Relocation.branchOffset w.bv 26 0 ∧
      b = (if w.bv.getLsbD 31 then AArch64.put a 30 (dst.bv+4) else a)
    else if w &&& 520093696#u32 = 268435456#u32 then b = {a with pc := dst.bv+4}
    else if AArch64.is19 w.bv then
      let op := AArch64.decode19 (w.bv &&& 0xff00001f)
      let t := p.bv + Relocation.branchOffset w.bv 19 5
      a = AArch64.execute {s with pc := p.bv} op t (p.bv+4) ∧
      b = AArch64.execute {s with pc := dst.bv} op t (dst.bv+4)
    else if AArch64.is14 w.bv then
      let op := AArch64.decode14 (w.bv &&& 0xfff8001f)
      let t := p.bv + Relocation.branchOffset w.bv 14 5
      a = AArch64.execute {s with pc := p.bv} op t (p.bv+4) ∧
      b = AArch64.execute {s with pc := dst.bv} op t (dst.bv+4)
    else z = w ∧ b = AArch64.step {s with pc := dst.bv} w.bv := by
  simp only [AArch64.steps,src,out]
  split
  · exact relocated_branch_step _ _ _ _ s ready ‹_› h
  rename_i nb
  split
  · exact address_step _ _ _ _ s ready ‹_› h
  rename_i na
  have test19 : AArch64.is19 w.bv = true ↔
      w &&& 4278190080#u32 = 1409286144#u32 ∨ w &&& 2113929216#u32 = 872415232#u32 ∨
        w &&& 989855744#u32 = 402653184#u32 := by
    simp only [AArch64.is19,Bool.or_eq_true,beq_iff_eq,or_assoc]
    have eq (x y : U32) : x.bv = y.bv ↔ x = y := by
      exact ⟨fun e => UScalar.eq_of_val_eq (congrArg BitVec.toNat e),congrArg UScalar.bv⟩
    exact or_congr (eq _ _) (or_congr (eq _ _) (eq _ _))
  have test14 : AArch64.is14 w.bv = true ↔ w &&& 2113929216#u32 = 905969664#u32 := by
    simp only [AArch64.is14,beq_iff_eq]
    exact ⟨fun e => UScalar.eq_of_val_eq (congrArg BitVec.toNat e), fun e => congrArg UScalar.bv e⟩
  split
  · rename_i f
    apply step19 w z p dst s _ na f h ready
    simp only [aarch64.class,lift,bind_ok,ite_eq_right nb]
    rcases test19.mp f with e|e|e <;> simp [e]
  rename_i nf
  obtain ⟨nc,other⟩ := not_or.mp (mt test19.mpr nf)
  obtain ⟨nr,nl⟩ := not_or.mp other
  split
  · rename_i f
    apply step14 w z p dst s _ na f h ready
    simp only [aarch64.class,lift,bind_ok,nb,nc,nr,nl,ite_false]
    simp only [test14.mp f,ite_true]
  rename_i nt
  have none : aarch64.class w = ok .None := by
    simp only [aarch64.class,lift,bind_ok,nb,nc,nr,nl,mt test14.mpr nt,ite_false]
  have noTarget : aarch64.target w p = ok .None := by
    simp only [aarch64.target,lift,bind_ok,na,ite_false,none,core.option.Option.map]
  have same := ((arm_relocation _ _ _ _ h).2.2 noTarget).2
  exact ⟨same,by rw [same]⟩

-- Every UDF immediate has a zero high half. No PC-relative class can
-- consume it before the copy-path rejection.
theorem reject_udf (w : U32) (pc dst : U64) (udf : w &&& 4294901760#u32 = 0#u32)
    (aligned : pc &&& 3#u64 = 0#u64) (dest : dst &&& 3#u64 = 0#u64) :
    aarch64.relocate w pc dst = ok (.Err .Unsupported) := by
  have zero (m : U32) (incl : (0xffff0000 : BitVec 32) &&& m.bv = m.bv) :
      w &&& m = 0#u32 := by
    apply UScalar.eq_of_val_eq
    exact (congrArg BitVec.toNat (submask 0 w.bv 0xffff0000 m.bv (congrArg UScalar.bv udf) incl)).trans
      (by simp)
  simp [aarch64.relocate,aarch64.target,aarch64.class,lift,core.option.Option.map,
    aligned,dest,udf,zero 520093696#u32 (by decide),zero 2080374784#u32 (by decide),
    zero 4278190080#u32 (by decide),zero 2113929216#u32 (by decide),
    zero 989855744#u32 (by decide),zero 1056964608#u32 (by decide)]
