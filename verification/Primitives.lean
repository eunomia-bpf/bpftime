module
public import Aeneas
public import CoreModels
@[expose] public section
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM
set_option linter.concreteInstances false

-- Parameters only. No instances, laws or default implementations.
class Platform where
  Void : Type
  Atomic : Type → Type → Type
  Align1 : Type → Type
  Align4 : Type → Type
  Align8 : Type → Type
  Order : Type
  acquire : Order
  release : Order
  relaxed : Order
  newCell : {T A : Type} → T → RustM (Atomic T A)
  load : {T A : Type} → Atomic T A → Order → RustM T
  store : {T A : Type} → Atomic T A → T → Order → RustM Unit
  fetchAdd : {A : Type} → Atomic U64 A → U64 → Order → RustM U64
  null : (T : Type) → RustM (ConstRawPtr T)
  nullMut : (T : Type) → RustM (MutRawPtr T)
  isNull : {T : Type} → {m : Mutability} → RawPtr T m → RustM Bool
  castMut : {T : Type} → ConstRawPtr T → RustM (MutRawPtr T)
  castPtr : {T : Type} → (U : Type) → MutRawPtr T → RustM (MutRawPtr U)
  addPtr : {T : Type} → MutRawPtr T → Usize → RustM (MutRawPtr T)
  readPtr : {T : Type} → MutRawPtr T → RustM T
  fromRef : {T : Type} → T → RustM (ConstRawPtr T)
  asRef : {T : Type} → ConstRawPtr T → RustM (core.option.Option T)
  asMut : {T : Type} → MutRawPtr T → RustM (core.option.Option T × (core.option.Option T → MutRawPtr T))
  rawSlice : ConstRawPtr U8 → Usize → RustM (Slice U8)
  firstChunk : (n : Usize) → Slice U8 → RustM (core.option.Option (Aeneas.Std.Array U8 n))
  nextPower : {ty : UScalarTy} → UScalar ty → RustM (UScalar ty)
  checkedPower : Usize → RustM (core.option.Option Usize)
  clamp : U64 → U64 → U64 → RustM U64
  wordBytes : Usize → RustM (Aeneas.Std.Array U8 8#usize)
  fromBytes : Aeneas.Std.Array U8 8#usize → RustM Usize
  CString : Type
  CStr : Type
  cstr : CString → RustM CStr
  fromPtr : ConstRawPtr I8 → RustM CStr
  cptr : CStr → RustM (ConstRawPtr I8)
  Tree : Type → Type → Type → Type
  Cell : Type → Type
  Key : Type → Type
  borrow : {T C R : Type} → core.ops.function.FnOnce C T R → Key (Cell T) → C → RustM R
  set : {T : Type} → Key (Cell T) → T → RustM Unit
  slicePtr : {T : Type} → Slice T → RustM (ConstRawPtr T)
  treeFrom : (V : Type) → core.cmp.Ord I32 →
    core.iter.traits.collect.FromIterator (Tree I32 V alloc.alloc.Global) (I32 × V)
  collect : {T I B : Type} → core.iter.traits.iterator.Iterator T I →
    core.iter.traits.collect.FromIterator B I → T → RustM B
  containsKey : {V A B : Type} → B → core.cmp.Ord I32 → core.cmp.Ord I32 → Tree I32 V A → I32 → RustM Bool
  get : {V A B : Type} → B → core.cmp.Ord I32 → core.cmp.Ord I32 → Tree I32 V A → I32 → RustM (core.option.Option V)
  keyBorrow : (T : Type) → core.borrow.Borrow T T
  arrayCopy : (n : Usize) → core.marker.Copy U8 → core.marker.Copy (Aeneas.Std.Array U8 n)
  copied : {T : Type} → core.marker.Copy T → core.option.Option T → RustM (core.option.Option T)
  firstChunkMut : (n : Usize) → Slice U8 → RustM (core.option.Option (Aeneas.Std.Array U8 n) ×
    (core.option.Option (Aeneas.Std.Array U8 n) → Slice U8))
  branchMut : {T : Type} → core.option.Option T → RustM
    (core.ops.control_flow.ControlFlow (core.option.Option core.convert.Infallible) T ×
    (core.ops.control_flow.ControlFlow (core.option.Option core.convert.Infallible) T → core.option.Option T))
  residualMut : (T : Type) → core.option.Option core.convert.Infallible → RustM
    (core.option.Option T × (core.option.Option T → core.option.Option core.convert.Infallible))
  acqRel : Order
  exchange : {A : Type} → Atomic I32 A → I32 → I32 → Order → Order → RustM (core.result.Result I32 I32)
  fold : {T C : Type} → core.ops.function.FnMut C (Bool × T) Bool → core.slice.iter.Iter T → Bool → C → RustM Bool
  minIndex : Usize → Usize → RustM Usize
  maxSlots : U32 → U32 → RustM U32
  minCode : I32 → I32 → RustM I32
  maxCode : I32 → I32 → RustM I32
  enumerate : {T I : Type} → core.iter.traits.iterator.Iterator T I → T → RustM (core.iter.adapters.enumerate.Enumerate T)
  all : {T I C : Type} → core.iter.traits.iterator.Iterator T I → core.ops.function.FnMut C I Bool → T → C → RustM (Bool × T)
  any : {T C : Type} → core.ops.function.FnMut C T Bool → core.slice.iter.Iter T → C → RustM (Bool × core.slice.iter.Iter T)
  PathBuf : Type
  OsStr : Type
  OsString : Type
  asOs : core.convert.AsRef Str OsStr
  shared : core.convert.AsRef Str OsStr → core.convert.AsRef Str OsStr
  varOs : core.convert.AsRef Str OsStr → Str → RustM (core.option.Option OsString)
  path : core.convert.From PathBuf OsString
  Cow : Type
  lossy : Slice U8 → RustM Cow
  intoOwned : Unit → Cow → RustM String

namespace CoreModels.core
def Usize.Insts.CoreCmpOrd.max (x y : Usize) : RustM Usize := ok (Max.max x y)
def Usize.Insts.CoreCmpOrd.clamp (x lo hi : Usize) : RustM Usize := do
  if hi < lo then fail .panic else ok (min hi (Max.max x lo))
def num.Usize.trailing_zeros (n : Usize) : RustM U32 :=
  ok (UScalar.cast .U32 (⟨n.bv.ctz⟩ : Usize))

abbrev ptr.non_null.NonNull (T : Type) := MutRawPtr T
def ptr.non_null.NonNull.new [Platform] {T : Type} (p : MutRawPtr T) :
    RustM (option.Option (NonNull T)) := do
  let b ← Platform.isNull p
  if b then ok .None else ok (.Some p)

-- The call result and the borrowed value return together.
def option.Option.mapOrMut {C T R : Type} (f : ops.function.FnOnce C T (R × T))
    (v : option.Option T) (fallback : R) (c : C) : RustM (R × option.Option T) := do
  match v with
  | .None => ok (fallback, .None)
  | .Some x =>
    let (r, y) ← f.call_once c x
    ok (r, .Some y)


-- A closure iterator stores exactly its closure. Each step returns the new state.
namespace iter.sources.from_fn
abbrev FromFn (C : Type) := C
def from_fn {C T : Type} (_ : ops.function.FnMut C Unit (option.Option T)) (c : C) :
    RustM (FromFn C) := ok c
def FromFn.Insts.CoreIterTraitsIteratorIterator.next {C T : Type}
    (f : ops.function.FnMut C Unit (option.Option T)) (c : FromFn C) := f.call_mut c ()
end iter.sources.from_fn

def bool.Bool.then {C T : Type} (f : ops.function.FnOnce C Unit T) (b : Bool) (c : C) :
    RustM (option.Option T) := do
  if b then do let x ← f.call_once c ()
               ok (.Some x)
  else ok .None

namespace mem.maybe_uninit
abbrev MaybeUninit (T : Type) := Option T
def MaybeUninit.write {T : Type} (_ : MaybeUninit T) (value : T) :
    RustM (T × (T → MaybeUninit T)) := ok (value, some)
end mem.maybe_uninit
end CoreModels.core

def CoreModels.alloc.string.String.clear (_ : String) : RustM String := ok ""

namespace Bridge
scoped notation "std.thread.local.LocalKeyRefCell.set" => Platform.set
scoped notation "core.slice.Slice.as_ptr" => Platform.slicePtr
scoped notation "alloc.collections.btree.map.BTreeMapKVGlobal.Insts.CoreIterTraitsCollectFromIteratorPair" => Platform.treeFrom
scoped notation "core.Array.Insts.CoreMarkerCopy" => Platform.arrayCopy
scoped notation "core.slice.Slice.first_chunk_mut" => Platform.firstChunkMut
scoped notation "core.ptr.mut_ptr.RawPtrMutT.read" => Platform.readPtr
scoped notation "core.sync.atomic.Ordering.AcqRel" => Platform.acqRel
scoped notation "core.sync.atomic.AtomicI32Align4I32.compare_exchange" => Platform.exchange
scoped notation "core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.fold" => Platform.fold
scoped notation "core.sync.atomic.Atomic" => Platform.Atomic
scoped notation "core.sync.atomic.private.Align1" => Platform.Align1
scoped notation "core.sync.atomic.private.Align4" => Platform.Align4
scoped notation "core.sync.atomic.private.Align8" => Platform.Align8
scoped notation "core.sync.atomic.Ordering.Acquire" => Platform.acquire
scoped notation "core.sync.atomic.Ordering.Release" => Platform.release
scoped notation "core.sync.atomic.Ordering.Relaxed" => Platform.relaxed
scoped notation "core.sync.atomic.AtomicBoolAlign1U8.new" => Platform.newCell
scoped notation "core.sync.atomic.AtomicBoolAlign1U8.load" => Platform.load
scoped notation "core.sync.atomic.AtomicBoolAlign1U8.store" => Platform.store
scoped notation "core.sync.atomic.AtomicU8Align1U8.new" => Platform.newCell
scoped notation "core.sync.atomic.AtomicU8Align1U8.load" => Platform.load
scoped notation "core.sync.atomic.AtomicI32Align4I32.new" => Platform.newCell
scoped notation "core.sync.atomic.AtomicI32Align4I32.load" => Platform.load
scoped notation "core.sync.atomic.AtomicU32Align4U32.load" => Platform.load
scoped notation "core.sync.atomic.AtomicU32Align4U32.store" => Platform.store
scoped notation "core.sync.atomic.AtomicU64Align8U64.new" => Platform.newCell
scoped notation "core.sync.atomic.AtomicU64Align8U64.load" => Platform.load
scoped notation "core.sync.atomic.AtomicU64Align8U64.fetch_add" => Platform.fetchAdd
scoped notation "core.sync.atomic.AtomicRawPtrMutTAlign8RawPtrMutT.load" => Platform.load
scoped notation "core.sync.atomic.AtomicRawPtrMutTAlign8RawPtrMutT.store" => Platform.store
scoped notation "core.ffi.c_void" => Platform.Void
scoped notation "core.ptr.from_ref" => Platform.fromRef
scoped notation "core.ptr.null" => Platform.null
scoped notation "core.ptr.null_mut" => Platform.nullMut
scoped notation "core.slice.raw.from_raw_parts" => Platform.rawSlice
scoped notation "core.slice.Slice.first_chunk" => Platform.firstChunk
scoped notation "core.num.U64.next_power_of_two" => Platform.nextPower
scoped notation "core.num.Usize.next_power_of_two" => Platform.nextPower
scoped notation "core.num.Usize.checked_next_power_of_two" => Platform.checkedPower
scoped notation "core.U64.Insts.CoreCmpOrd.clamp" => Platform.clamp
scoped notation "core.num.Usize.to_ne_bytes" => Platform.wordBytes
scoped notation "core.num.Usize.from_ne_bytes" => Platform.fromBytes
scoped notation "alloc.ffi.c_str.CString" => Platform.CString
scoped notation "alloc.ffi.c_str.CString.Insts.CoreOpsDerefDerefCStr.deref" => Platform.cstr
scoped notation "core.ffi.c_str.CStr.from_ptr" => Platform.fromPtr
scoped notation "core.U8.Insts.CoreCmpOrd.max" => (fun (x y : U8) => ok (max x y))
scoped notation "core.ffi.c_str.CStr.as_ptr" => Platform.cptr
scoped notation "alloc.collections.btree.map.BTreeMap" => Platform.Tree
scoped notation "core.cell.RefCell" => Platform.Cell
scoped notation "std.thread.local.LocalKey" => Platform.Key
scoped notation "std.thread.local.LocalKeyRefCell.with_borrow" => Platform.borrow
scoped notation "alloc.collections.btree.map.BTreeMap.contains_key" => Platform.containsKey
scoped notation "alloc.collections.btree.map.BTreeMap.get" => Platform.get
scoped notation "alloc.string.String.from_utf8_lossy" => Platform.lossy
scoped notation "alloc.borrow.Cow.into_owned" => Platform.intoOwned
scoped notation "core.ptr.const_ptr.RawPtrConstT.is_null" => Platform.isNull
scoped notation "core.ptr.const_ptr.RawPtrConstT.cast_mut" => Platform.castMut
scoped notation "core.ptr.const_ptr.RawPtrConstT.as_ref" => Platform.asRef
scoped notation "core.ptr.mut_ptr.RawPtrMutT.is_null" => Platform.isNull
scoped notation "core.ptr.mut_ptr.RawPtrMutT.cast" => Platform.castPtr
scoped notation "core.ptr.mut_ptr.RawPtrMutT.add" => Platform.addPtr
scoped notation "core.ptr.mut_ptr.RawPtrMutT.read_unaligned" => Platform.readPtr
scoped notation "core.ptr.mut_ptr.RawPtrMutT.as_mut" => Platform.asMut
scoped notation "core.num.I16.from_ne_bytes" => CoreModels.core.num.I16.from_le_bytes
scoped notation "core.num.I32.from_ne_bytes" => CoreModels.core.num.I32.from_le_bytes
scoped notation "core.num.I32.to_ne_bytes" => CoreModels.core.num.I32.to_le_bytes
scoped notation "core.num.U16.to_ne_bytes" => CoreModels.core.num.U16.to_le_bytes
scoped notation "core.Shared0U8.Insts.CoreOpsBitShrUsizeU8.shr" => (fun (x : U8) (y : Usize) => x >>> y)
scoped notation "alloc.Str.Insts.AllocBorrowToOwnedString" => ()
scoped notation "core.borrow.Borrow.Blanket" => Platform.keyBorrow
scoped notation "core.option.OptionShared0T.copied" => Platform.copied
scoped notation "core.I32.Insts.CoreCmpOrd.min" => Platform.minCode
scoped notation "core.I32.Insts.CoreCmpOrd.max" => Platform.maxCode
scoped notation "core.U32.Insts.CoreCmpOrd.max" => Platform.maxSlots
scoped notation "core.Usize.Insts.CoreCmpOrd.min" => Platform.minIndex
scoped notation "core.ffi.c_str.CStr" => Platform.CStr
scoped notation "core.slice.iter.Iter.Insts.CoreIterTraitsIteratorIteratorSharedAT.any" => Platform.any
scoped notation "std.path.PathBuf" => Platform.PathBuf
scoped notation "std.env.var_os" => Platform.varOs
scoped notation "core.Shared0T.Insts.CoreConvertAsRef" => Platform.shared
scoped notation "std.Str.Insts.CoreConvertAsRefOsStr" => Platform.asOs
scoped notation "std.path.PathBuf.Insts.CoreConvertFromOsString" => Platform.path
end Bridge

abbrev CoreModels.core.iter.traits.iterator.Iterator.collect [Platform] {T I B : Type}
    (it : core.iter.traits.iterator.Iterator T I) := Platform.collect (B := B) it
abbrev CoreModels.core.iter.traits.iterator.Iterator.enumerate [Platform] {T I : Type}
    (it : core.iter.traits.iterator.Iterator T I) := Platform.enumerate it
abbrev CoreModels.core.iter.traits.iterator.Iterator.all [Platform] {T I : Type}
    (it : core.iter.traits.iterator.Iterator T I) {C : Type} := Platform.all (C := C) it

namespace Flat
theorem bind_ok_inv {α β : Type} {x : RustM α} {f : α → RustM β} {b : β}
    (h : (x >>= f) = ok b) : ∃ a, x = ok a ∧ f a = ok b := by
  cases x using RustM.cases with
  | ret a => exact ⟨a, rfl, by simpa using h⟩
  | _ => simp at h

end Flat

-- Discard intermediate values only while the hypothesis is a successful bind.
macro "step_ok " h:ident : tactic =>
  `(tactic| obtain ⟨_, _, $h⟩ := Flat.bind_ok_inv $h)

macro "peel_ok " h:ident : tactic =>
  `(tactic| repeat' step_ok $h)

-- Reduce the success and early-return arms of the option question-mark operator.
macro "option_steps" : tactic =>
  `(tactic| simp [core.option.Option.Insts.CoreOpsTry_traitTry.branch,
    core.option.Option.Insts.CoreOpsTry_traitTryTOptionInfallible.branch,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual,
    core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionInfallible.from_residual])
