-- LP64 interpretation of the scalar and iterator fragment used by this extraction.
-- A missing outer result denotes an arithmetic fault. Inner options are Rust values.
namespace bpftime_runtime

abbrev Std.Usize := Nat
abbrev Std.U64 := Nat
abbrev Std.U32 := Nat
abbrev Std.U8 := Nat
abbrev Std.I64 := Int
abbrev Std.I32 := Int
abbrev Std.I16 := Int
abbrev Std.I8 := Int
abbrev RustM := Option
abbrev ok {α : Type} (a : α) : RustM α := some a
abbrev lift {α : Type} (a : α) : RustM α := some a

inductive Width | Usize | U64 | U32
inductive SignedWidth | I32 | I64 | Isize
def UScalar.cast (w : Width) (n : Nat) :=
  match w with
  | .U32 => n % 2^32
  | .Usize | .U64 => n % 2^64
def UScalar.hcast (w : SignedWidth) (n : Nat) : Int :=
  let bits := match w with | .I32 => 32 | .I64 | .Isize => 64
  let v := n % 2^bits
  if v < 2^(bits - 1) then Int.ofNat v else Int.ofNat v - 2^bits
def IScalar.hcast (w : Width) (n : Int) : Nat :=
  (n % (if w matches .U32 then 2^32 else 2^64)).toNat
def core.num.Isize.MAX : Int := 2^63 - 1
def checked (n : Nat) := if n < 2^64 then some n else none
def Usize.shl (n k : Nat) := if k < 64 then ok ((n * 2^k) % 2^64) else none
def Usize.shr (n k : Nat) := if k < 64 then ok (n / 2^k) else none
def I64.neg (n : Int) := if n = -(2^63) then none else ok (-n)
def Usize.checked_add (x y : Nat) := checked (x+y)
abbrev U64.checked_add := Usize.checked_add
def Usize.checked_mul (x y : Nat) := checked (x*y)
def Usize.checked_sub (x y : Nat) := if y ≤ x then some (x-y) else none
def Usize.checked_rem (x y : Nat) := if y = 0 then none else some (x%y)
def core.num.U64.wrapping_sub (x y : Nat) := (x % 2^64 + 2^64 - y % 2^64) % 2^64
def roundUp (n a : Nat) := ((n + a - 1) / a) * a
def core.num.Usize.next_multiple_of (n a : Nat) :=
  if a = 0 then none else checked (roundUp n a)
def core.num.Usize.checked_next_multiple_of (n a : Nat) := ok (next_multiple_of n a)
def core.num.Usize.is_power_of_two (n : Nat) := ok (decide (n = 2 ^ n.log2))
def core.cmp.impls.OrdI32.max := Max.max (α := Int)
def core.cmp.PartialEqI32 := BEq.beq (α := Int)
abbrev Slice := List
abbrev Slice.len {α : Type} (xs : Slice α) := xs.length
abbrev Array (α : Type) (_ : Nat) := List α
def Array.make {α : Type} (_ : Nat) (xs : List α) := xs
def Array.to_slice {α : Type} (xs : List α) := xs
def core.slice.Slice.contains (eq : Int → Int → Bool) (xs : List Int) (n : Int) := ok (xs.any (eq n))
abbrev core.slice.index.SliceIndexUsizeSlice (α : Type) := α
def core.slice.Slice.get (α : Type) (xs : List α) (i : Nat) := ok xs[i]?
abbrev core.sync.atomic.private.Align1 (α : Type) := α
abbrev core.sync.atomic.private.Align4 (α : Type) := α
abbrev core.sync.atomic.private.Align8 (α : Type) := α
abbrev core.sync.atomic.Atomic (α _ : Type) := α
-- Each mutex is probed at most once in the chained scan. Its response is arbitrary.
structure core.cell.UnsafeCell (α : Type) where
  bytes : α
  acquired : Bool

namespace core
structure ops.function.FnOnce (C X Y : Type) where
  call_once : C → X → RustM Y
structure ops.function.FnMut (C X Y : Type) where
  FnOnceInst : ops.function.FnOnce C X Y
  call_mut : C → X → RustM (Y × C)

structure ops.range.Range (α : Type) where
  start : α
  «end» : α

abbrev iter.adapters.map.Map (R C : Type) := R × C
def iter.range.StepUsize := ()
def iter.traits.iterator.IteratorRange (_ : Unit) := ()
def iter.traits.collect.IntoIterator.Blanket (_ : Unit) := ()
def iter.traits.iterator.Iterator.map.default {C Y : Type} (_ : Unit)
    (_ : ops.function.FnMut C Nat Y) (r : ops.range.Range Nat) (c : C) := ok (r,c)
def iter.traits.iterator.Iterator.chain.default (_ _ : Unit) (r s : ops.range.Range Nat) :=
  ok (List.range' r.start (r.end - r.start) ++ List.range' s.start (s.end - s.start))

def findStep {C : Type} (f : ops.function.FnMut C Nat Bool) (c : C) :
    List Nat → RustM (Option Nat × List Nat)
  | [] => ok (none, [])
  | i :: is => do
    let (hit, c') ← f.call_mut c i
    if hit then ok (some i, is) else findStep f c' is

def iter.adapters.chain.Chain.Insts.CoreIterTraitsIteratorIterator.find {C : Type}
    (_ _ : Unit) (f : ops.function.FnMut C Nat Bool) (xs : List Nat) (c : C) := findStep f c xs

inductive result.Result (α ε : Type) | Ok (a : α) | Err (e : ε)
inductive ops.control_flow.ControlFlow (ε α : Type) | Continue (a : α) | Break (e : ε)
def bool.Bool.then_some {α : Type} (b : Bool) (x : α) := ok (if b then some x else none)
def option.Option.is_some {α : Type} (o : Option α) := o.isSome
def option.Option.is_none {α : Type} (o : Option α) := o.isNone
def option.Option.ok_or {α ε : Type} (x : Option α) (e : ε) : RustM (result.Result α ε) :=
  ok (match x with | some v => .Ok v | none => .Err e)
def option.Option.map_or {C X Y : Type} (f : ops.function.FnOnce C X Y)
    (x : Option X) (d : Y) (c : C) :=
  match x with | some a => f.call_once c a | none => ok d
def option.Option.is_some_and {C X : Type} (f : ops.function.FnOnce C X Bool)
    (x : Option X) (c : C) := option.Option.map_or f x false c
def option.Option.filter {C X : Type} (f : ops.function.FnOnce C X Bool)
    (x : Option X) (c : C) : RustM (Option X) := do
  let some v := x | return none
  bool.Bool.then_some (← f.call_once c v) v
def option.Option.Insts.CoreOpsTry_traitTry.branch {α : Type} (x : Option α) :
    RustM (ops.control_flow.ControlFlow Unit α) :=
  ok (match x with | some a => .Continue a | none => .Break ())
def option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual
    (α : Type) (_ : Unit) : RustM (Option α) := ok none
def result.Result.Insts.CoreOpsTry.branch {α ε : Type} (x : result.Result α ε) :
    RustM (ops.control_flow.ControlFlow ε α) :=
  ok (match x with | .Ok a => .Continue a | .Err e => .Break e)
def convert.FromSame (α : Type) := id (α := α)
def result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
    (α : Type) {ε : Type} (f : ε → ε) (e : ε) : RustM (result.Result α ε) :=
  ok (.Err (f e))
end core
class Layout (α : Type) where bytes : Nat
end bpftime_runtime
