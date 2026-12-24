import BpftimeVerifier.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_verifier

theorem map_supported_iff (ty : U32) :
    bpftime_map_supported ty = ok true ↔ ty.val = 1 ∨ ty.val = 2 ∨ ty.val = 27 := by
  unfold bpftime_map_supported
  split <;> simp_all
  · exact Or.inl rfl
  · exact Or.inr (Or.inl rfl)
  · exact Or.inr (Or.inr rfl)
  · exact ⟨by assumption, by assumption, by assumption⟩

namespace Verifier
open Flat MapDescriptor.Insts
set_option linter.concreteInstances false

theorem descriptor (row d) (h : CoreConvertFromArrayU325.from row = ok d) :
    (∃ fd, row.index_usize 0#usize = ok fd ∧ d.fd = UScalar.hcast .I32 fd) ∧
    row.index_usize 1#usize = ok d.map_type ∧ row.index_usize 2#usize = ok d.key_size ∧
    row.index_usize 3#usize = ok d.value_size ∧ row.index_usize 4#usize = ok d.max_entries ∧
    d.inner_map_fd = core.num.U32.MAX := by
  unfold CoreConvertFromArrayU325.from at h
  obtain ⟨fd,h0,h⟩ := bind_ok_inv h
  obtain ⟨_,h1,h⟩ := bind_ok_inv h
  obtain ⟨_,h2,h⟩ := bind_ok_inv h
  obtain ⟨_,h3,h⟩ := bind_ok_inv h
  obtain ⟨_,h4,h⟩ := bind_ok_inv h
  simp [lift] at h
  subst d
  exact ⟨⟨fd,h0,rfl⟩,h1,h2,h3,h4,rfl⟩

theorem descriptor_eq (x y : MapDescriptor) :
    CoreCmpPartialEqMapDescriptor.eq x y = ok true ↔ x = y := by
  cases x; cases y
  simp [CoreCmpPartialEqMapDescriptor.eq]
  grind

theorem copies (x : MapDescriptor) (r : Return) (a : Argument) :
    CoreCloneClone.clone x = ok x ∧ Return.Insts.CoreCloneClone.clone r = ok r ∧
    Argument.Insts.CoreCloneClone.clone a = ok a := ⟨rfl,rfl,rfl⟩

-- The native verifier now chooses its defaults when no options are supplied.

variable [Platform]
open bpftime_helper_allowed.closure.Insts bpftime_helper_proto.closure.Insts

theorem membership (id tree) :
    CoreOpsFunctionFnOnceTupleShared1BTreeMapI32OptionPrototypeGlobalBool.call_once id tree =
      Platform.containsKey (Platform.keyBorrow I32) core.I32.Insts.CoreCmpOrd
        core.I32.Insts.CoreCmpOrd tree id := rfl

theorem missing_proto (id : I32) (out args tree ptr)
    (missing : Platform.get (Platform.keyBorrow I32) core.I32.Insts.CoreCmpOrd
      core.I32.Insts.CoreCmpOrd tree id = ok .None) (hn : Platform.null I8 = ok ptr) :
    CoreOpsFunctionFnOnceTupleShared5BTreeMapI32OptionPrototypeGlobalRawPtrConstI8.call_once
      (id,out,args) tree = ok (ptr,(id,out,args),(id,out,args)) := by
  simp [CoreOpsFunctionFnOnceTupleShared5BTreeMapI32OptionPrototypeGlobalRawPtrConstI8.call_once,missing,hn]
  rfl

theorem reported_error (out data len b msg)
    (h : bpftime_verifier_error out data len = ok (b,msg)) : b = false := by
  unfold bpftime_verifier_error at h
  obtain ⟨isNull,_,h⟩ := bind_ok_inv h
  split_ifs at h <;> peel_ok h <;> cases ok_injective h <;> rfl

theorem empty_diagnostic (out data b) (hn : Platform.isNull data = ok b) :
    bpftime_verifier_error out data 0#usize = ok (false,"") := by
  cases b <;> simp [bpftime_verifier_error,hn,alloc.string.String.clear] <;> rfl

variable [Calls]
theorem thread_lookup (id out args key ptr x y) (hk : Calls.HELPERS = ok key)
    (hb : Platform.borrow CoreOpsFunctionFnOnceTupleShared5BTreeMapI32OptionPrototypeGlobalRawPtrConstI8
      key (id,out,args) = ok (ptr,x,y)) :
    bpftime_helper_allowed id =
      Platform.borrow CoreOpsFunctionFnOnceTupleShared1BTreeMapI32OptionPrototypeGlobalBool key id ∧
    bpftime_helper_proto id out args = ok (ptr,x.2.1,y.2.2) := by
  rcases x with ⟨_,_,_⟩
  rcases y with ⟨_,_,_⟩
  simp [bpftime_helper_allowed,bpftime_helper_proto,hk,hb]
  rfl

omit [Platform] [Calls] in
theorem descriptor_traits :
    (CoreMarkerCopy).cloneCloneInst = CoreCloneClone ∧
    (CoreCmpEq).PartialEqInst = CoreCmpPartialEqMapDescriptor ∧
    CoreMarkerStructuralPartialEq = {} ∧
    (CoreConvertFromArrayU325).«from» = CoreConvertFromArrayU325.from ∧
    (Return.Insts.CoreMarkerCopy).cloneCloneInst = Return.Insts.CoreCloneClone ∧
    (Argument.Insts.CoreMarkerCopy).cloneCloneInst = Argument.Insts.CoreCloneClone :=
  ⟨rfl,rfl,rfl,rfl,rfl,rfl⟩

theorem formatter : (CoreFmtDebug).fmt = Calls.fmt := rfl

omit [Calls] in
theorem found_proto (id : I32) (out args tree) (p : Prototype) (str)
    (found : Platform.get (Platform.keyBorrow I32) core.I32.Insts.CoreCmpOrd
      core.I32.Insts.CoreCmpOrd tree id = ok (.Some (.Some p)))
    (hn : Platform.cstr p.name = ok str) (ptr) (hp : Platform.cptr str = ok ptr) :
    CoreOpsFunctionFnOnceTupleShared5BTreeMapI32OptionPrototypeGlobalRawPtrConstI8.call_once
      (id,out,args) tree = ok (ptr,(id,some p.result,args),(id,out,some p.args)) := by
  simp [CoreOpsFunctionFnOnceTupleShared5BTreeMapI32OptionPrototypeGlobalRawPtrConstI8.call_once,
    found,core.mem.maybe_uninit.MaybeUninit.write,hn,hp]
  rfl

theorem set_descriptors (maps key) (hk : Calls.MAPS = ok key)
    (hr : Platform.set key maps = ok ()) :
    set_maps maps = ok () := by simp [set_maps,hk,hr]

theorem set_registry {T I : Type}
    (it : core.iter.traits.collect.IntoIterator T (I32 × core.option.Option Prototype) I)
    (helpers key iter tree) (hk : Calls.HELPERS = ok key) (hi : it.into_iter helpers = ok iter)
    (hc : Platform.collect it.iteratorIteratorInst
      (Platform.treeFrom (core.option.Option Prototype) core.I32.Insts.CoreCmpOrd) iter = ok tree)
    (hr : Platform.set key tree = ok ()) :
    set_helpers it helpers = ok () := by
  simp [set_helpers,hk,hi,core.iter.traits.iterator.Iterator.collect,hc,hr]

theorem verify_slice (code label ptr n) (hp : Platform.slicePtr code = ok ptr)
    (hn : core.slice.Slice.len code = ok n) :
    verify code label = Calls.verify_raw ptr n label := by simp [verify,hp,hn]

end Verifier
