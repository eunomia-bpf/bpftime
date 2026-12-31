import BpftimeRuntime.Runtime

namespace Flow
open Flow.Runtime
set_option maxHeartbeats 4000000
set_option maxRecDepth 4096

-- Block numbers refer to the extracted entry (zero) or the specified branch.
-- Each region is a certificate, checked again by the kernel.

-- On the direct 7 → 10 edge, ok is false and has not been reassigned.
def ok_respecting (t : List Nat) : Prop :=
  ∀ pre post, t ≠ pre ++ 7 :: 10 :: 11 :: post

theorem suffix_at {f i t k pc} (p : Walk f i t k) (h : pc ∈ t) :
    ∃ pre rest, t = pre ++ rest ∧ Walk f pc rest k := by
  induction p with
  | nil => simp at h
  | @step i j k b t here edge path ih =>
    rcases List.mem_cons.mp h with rfl | mem
    · exact ⟨[], _, rfl, .step here edge path⟩
    obtain ⟨pre, rest, rfl, tail⟩ := ih mem
    exact ⟨i :: pre, rest, rfl, tail⟩

theorem next_step {f i t k edges} (p : Walk f i t k) (ne : i ≠ k)
    (h : (f.code[i]?).map Block.next = some edges) :
    ∃ j rest, t = i :: rest ∧ j ∈ edges ∧ Walk f j rest k := by
  cases p with
  | nil => contradiction
  | step here edge path =>
    simp [here] at h
    subst edges
    exact ⟨_, _, rfl, edge, path⟩

theorem robust_before_init {t} (p : Walk sys_lock_init 0 t 12) (ok : ok_respecting t) :
    8 ∈ t := by
  have test : Requires sys_lock_init 0 12 "sys::lock::pthread_mutex_init" 7 "Switch" :=
    requires_of_cut [0,1,2,3,4,5,6,7,17,18,19,20] [1,3,4,5,6,7,8,9,10,11] (by decide +kernel)
  obtain ⟨pre, rest, rfl, path⟩ := suffix_at p (test.2.2.2 _ p)
  obtain ⟨j, rest, rfl, edge, path⟩ := next_step (edges := [8,10]) path (by decide) (by decide +kernel)
  simp at edge
  rcases edge with rfl | rfl
  · cases path
    simp
  obtain ⟨j, rest, rfl, edge, path⟩ := next_step (edges := [11,14]) path (by decide) (by decide +kernel)
  simp at edge
  rcases edge with rfl | rfl
  · cases path
    exact False.elim (ok pre _ rfl)
  obtain ⟨_, _, h⟩ := cut_sound (stop := []) (region := [14,15,16,17,18,19,20])
    (by decide +kernel) path
  simp at h

def LockOrder : Prop :=
  ops sys_abi_EOWNERDEAD 0 = some "_0 = const 130i32; return;" ∧
  Requires sys_lock_init 0 6 "sys::lock::pthread_mutexattr_setpshared" 4 "sys::lock::pthread_mutexattr_init" ∧
  Requires sys_lock_init 0 8 "sys::lock::pthread_mutexattr_setrobust" 6 "sys::lock::pthread_mutexattr_setpshared" ∧
  Requires sys_lock_init 0 12 "sys::lock::pthread_mutex_init" 10 "Switch" ∧
  Excludes sys_lock_init 14 12 "sys::lock::pthread_mutex_init" ∧
  ops sys_lock_init 14 = some "_22 = const false; goto bb15;" ∧
  (∀ t, Walk sys_lock_init 0 t 12 → ok_respecting t → 8 ∈ t) ∧
  ops sys_lock_init 6 = some "_18 = copy a; _17 = pthread_mutexattr_setpshared(move _18, read PTHREAD_PROCESS_SHARED) -> bb7 (unwind: bb20);" ∧
  ops sys_lock_init 7 = some "ok = move _17 == const 0i32; _19 = copy ok; if move _19 -> bb8 else -> bb10;" ∧
  ops sys_lock_init 8 = some "_21 = copy a; _20 = pthread_mutexattr_setrobust(move _21, read PTHREAD_MUTEX_ROBUST) -> bb9 (unwind: bb20);" ∧
  ops sys_lock_init 9 = some "ok = move _20 == const 0i32; goto bb10;" ∧
  ops sys_lock_init 10 = some "_23 = copy ok; if move _23 -> bb11 else -> bb14;" ∧
  Requires sys_lock_ready 0 1 "Return" 0 "core::sync::atomic::load" ∧
  ops sys_lock_ready 1 = some "_0 = move _2 == const 1u32; return;" ∧
  Requires sys_lock_take 0 3 "sys::lock::pthread_mutex_trylock" 0 "sys::lock::ready" ∧
  Requires sys_lock_take 0 3 "sys::lock::pthread_mutex_trylock" 2 "core::cell::get" ∧
  Requires sys_lock_take 0 5 "sys::lock::pthread_mutex_consistent" 3 "sys::lock::pthread_mutex_trylock" ∧
  Requires sys_lock_take 0 5 "sys::lock::pthread_mutex_consistent" 4 "Switch" ∧
  Excludes sys_lock_take 15 3 "sys::lock::pthread_mutex_trylock" ∧
  Excludes sys_lock_take 13 5 "sys::lock::pthread_mutex_consistent" ∧
  ops sys_lock_take 13 = some "_18 = copy rc; _17 = move _18 == const 0i32; _20 = &(*self); _19 = bpftime_runtime::sys::lock::{RawLock}::take::{closure} { _0: move _20 }; _0 = then<ShmLockGuard<'93>, bpftime_runtime::sys::lock::{RawLock}::take::{closure}<'94, '95, '96>>[{built_in impl Sized for ShmLockGuard<'93>}, {built_in impl Sized for bpftime_runtime::sys::lock::{RawLock}::take::{closure}<'94, '95, '96>}, {impl FnOnce<()> for bpftime_runtime::sys::lock::{RawLock}::take::{closure}<'_0, '_1, '_2>}<'94, '95, '96>, {built_in impl Destruct for bpftime_runtime::sys::lock::{RawLock}::take::{closure}<'94, '95, '96>}](move _17, move _19) -> bb14 (unwind: bb17);" ∧
  Excludes sys_lock_take 5 13 "core::bool::then" ∧
  ops sys_lock_take 5 = some "// EOWNERDEAD transfers ownership. Drop the guard if recovery fails. _11 = &(*self); _12 = PhantomData {  }; guard = ShmLockGuard { _0: move _11, _1: move _12 }; _15 = copy m; _14 = pthread_mutex_consistent(move _15) -> bb6 (unwind: bb11);" ∧
  ops sys_lock_take 1 = some "if move _2 -> bb2 else -> bb15;" ∧
  ops sys_lock_take 4 = some "_9 = copy rc; _8 = move _9 == read EOWNERDEAD; if move _8 -> bb5 else -> bb13;" ∧
  ops sys_lock_take 6 = some "_13 = move _14 == const 0i32; _16 = move guard; _0 = then_some<ShmLockGuard<'180>>[{built_in impl Sized for ShmLockGuard<'180>}, impl_Destruct_for_ShmLockGuard<'180>](move _13, move _16) -> bb7 (unwind: bb9);" ∧
  ops sys_lock_take 15 = some "_0 = Option::None {  }; goto bb16;" ∧
  Requires sys_lock_drop 0 1 "Return" 0 "sys::lock::release" ∧
  Requires sys_lock_release 0 2 "Return" 1 "sys::lock::pthread_mutex_unlock" ∧
  ops sys_lock_drop 0 = some "_2 = &(*(*self)._0); _0 = release<'12>(move _2) -> bb1 (unwind: bb2);" ∧
  ops sys_lock_release 0 = some "_4 = &(*self).mutex; _3 = core::cell::{UnsafeCell<T>[TraitClause0]}::get<'7, [u64; 5usize]>[{built_in impl MetaSized for [u64; 5usize]}](move _4) -> bb1 (unwind: bb3);" ∧
  ops sys_lock_release 1 = some "_2 = pthread_mutex_unlock(move _3) -> bb2 (unwind: bb3);" ∧
  Requires sys_lock_try_with 0 4 "Indirect" 0 "core::sync::atomic::swap" ∧
  Requires sys_lock_try_with 0 3 "Drop" 2 "Indirect" ∧
  Requires sys_lock_try_with 2 8 "Return" 3 "Drop" ∧
  ops sys_lock_try_with 3 = some "conditional_drop[{built_in impl Destruct for T1}::drop_glue<'9>] f -> bb8 (unwind: bb14);" ∧
  Requires sys_lock_try_with 4 8 "Return" 5 "core::sync::atomic::swap" ∧
  Excludes sys_lock_try_with 2 4 "Indirect" ∧
  Excludes sys_lock_try_with 4 2 "Indirect" ∧
  ops sys_lock_try_with 0 = some "_4 = &(*busy); _5 = core::sync::atomic::Ordering::Acquire {  }; _3 = core::sync::atomic::{Atomic<bool>[{built_in impl Sized for bool}, impl_AtomicPrimitive_for_bool]}::swap<'7>(move _4, const true, move _5) -> bb1 (unwind: bb13);" ∧
  ops sys_lock_try_with 1 = some "if move _3 -> bb2 else -> bb4;" ∧
  ops sys_lock_try_with 2 = some "_0 = TraitClause2::default() -> bb3 (unwind: bb13);" ∧
  ops sys_lock_try_with 4 = some "_7 = move f; _8 = (); result = TraitClause3::call_once(move _7, move _8) -> bb5 (unwind: bb11);" ∧
  ops sys_lock_try_with 5 = some "_10 = &(*busy); _11 = core::sync::atomic::Ordering::AcqRel {  }; _9 = core::sync::atomic::{Atomic<bool>[{built_in impl Sized for bool}, impl_AtomicPrimitive_for_bool]}::swap<'13>(move _10, const false, move _11) -> bb6 (unwind: bb9);" ∧
  Requires sys_lock_destroy 0 3 "sys::lock::pthread_mutex_destroy" 0 "sys::lock::ready" ∧
  Requires sys_lock_destroy 0 5 "core::sync::atomic::store" 3 "sys::lock::pthread_mutex_destroy" ∧
  Excludes sys_lock_destroy 8 3 "sys::lock::pthread_mutex_destroy" ∧
  ops sys_lock_destroy 8 = some "goto bb9;" ∧
  Excludes sys_lock_destroy 7 5 "core::sync::atomic::store" ∧
  ops sys_lock_destroy 7 = some "goto bb9;" ∧
  ops sys_lock_destroy 0 = some "_3 = &(*self); _2 = ready<'10>(move _3) -> bb1 (unwind: bb11);" ∧
  ops sys_lock_destroy 1 = some "if move _2 -> bb2 else -> bb8;" ∧
  ops sys_lock_destroy 2 = some "_7 = &(*self).mutex; _6 = core::cell::{UnsafeCell<T>[TraitClause0]}::get<'14, [u64; 5usize]>[{built_in impl MetaSized for [u64; 5usize]}](move _7) -> bb3 (unwind: bb11);" ∧
  ops sys_lock_destroy 3 = some "_5 = pthread_mutex_destroy(move _6) -> bb4 (unwind: bb11);" ∧
  ops sys_lock_destroy 4 = some "_4 = move _5 == const 0i32; if move _4 -> bb5 else -> bb7;" ∧
  ops sys_lock_destroy 5 = some "_9 = &(*self).state; _10 = core::sync::atomic::Ordering::Release {  }; _8 = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::store<'18>(move _9, const 0u32, move _10) -> bb6 (unwind: bb11);" ∧
  Requires sys_lock_lock 0 10 "core::sync::atomic::swap" 6 "core::sync::atomic::compare_exchange" ∧
  Requires sys_lock_lock 0 12 "sys::lock::wait_while" 10 "core::sync::atomic::swap" ∧
  Requires sys_lock_lock 0 16 "Return" 6 "core::sync::atomic::compare_exchange" ∧
  Excludes sys_lock_lock 15 10 "core::sync::atomic::swap" ∧
  ops sys_lock_lock 15 = some "goto bb16;" ∧
  Excludes sys_lock_lock 14 12 "sys::lock::wait_while" ∧
  ops sys_lock_lock 14 = some "goto bb16;" ∧
  ops sys_lock_lock 6 = some "_12 = &(*word); _13 = copy owner; _14 = core::sync::atomic::Ordering::Acquire {  }; _15 = core::sync::atomic::Ordering::Relaxed {  }; _11 = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::compare_exchange<'29>(move _12, const 0u32, move _13, move _14, move _15) -> bb7 (unwind: bb17);" ∧
  ops sys_lock_lock 7 = some "_10 = &_11; _9 = is_err<'35, u32, u32>[{built_in impl Sized for u32}, {built_in impl Sized for u32}](move _10) -> bb8 (unwind: bb17);" ∧
  ops sys_lock_lock 8 = some "if move _9 -> bb9 else -> bb15;" ∧
  ops sys_lock_lock 9 = some "_17 = copy owner; busy = move _17 | read WAITERS; goto bb10;" ∧
  ops sys_lock_lock 10 = some "_21 = &(*word); _22 = copy busy; _23 = core::sync::atomic::Ordering::Acquire {  }; _20 = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::swap<'40>(move _21, move _22, move _23) -> bb11 (unwind: bb17);" ∧
  ops sys_lock_lock 11 = some "_24 = ~(read WAITERS); _19 = move _20 & move _24; _25 = copy owner; _18 = move _19 == move _25; if move _18 -> bb12 else -> bb14;" ∧
  ops sys_lock_lock 12 = some "_27 = &(*word); _28 = copy busy; _26 = wait_while<'44>(move _27, move _28) -> bb13 (unwind: bb17);" ∧
  ops sys_lock_lock 16 = some "_29 = &(*word); _0 = WordGuard { _0: move _29 }; return;" ∧
  ops sys_lock_WAITERS 1 = some "_0 = const 1u32 wrap.<< const 31i32; return;" ∧
  Requires sys_lock_drop_2 0 3 "sys::lock::wake" 0 "core::sync::atomic::swap" ∧
  Requires sys_lock_drop_2 0 4 "Goto" 3 "sys::lock::wake" ∧
  Excludes sys_lock_drop_2 2 3 "sys::lock::wake" ∧
  ops sys_lock_drop_2 2 = some "_0 = (); goto bb5;" ∧
  ops sys_lock_drop_2 0 = some "_5 = &(*(*self)._0); _6 = core::sync::atomic::Ordering::Release {  }; _4 = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::swap<'13>(move _5, const 0u32, move _6) -> bb1 (unwind: bb6);" ∧
  ops sys_lock_drop_2 1 = some "_3 = move _4 & read WAITERS; _2 = move _3 == const 0u32; if move _2 -> bb2 else -> bb3;" ∧
  ops sys_lock_drop_2 3 = some "_8 = &(*(*self)._0); _7 = wake<'19>(move _8, const false) -> bb4 (unwind: bb6);" ∧
  Requires sys_lock_init_once 0 1 "Switch" 0 "core::sync::atomic::load" ∧
  Requires sys_lock_init_once 0 9 "Switch" 1 "Switch" ∧
  Requires sys_lock_init_once 0 19 "sys::lock::wait_while" 15 "Indirect" ∧
  Requires sys_lock_init_once 0 26 "Indirect" 11 "sys::lock::init_once::call" ∧
  Requires sys_lock_init_once 0 31 "core::sync::atomic::compare_exchange" 26 "Indirect" ∧
  Requires sys_lock_init_once 0 32 "sys::lock::wake" 31 "core::sync::atomic::compare_exchange" ∧
  Excludes sys_lock_init_once 5 9 "Switch" ∧
  Excludes sys_lock_init_once 17 19 "sys::lock::wait_while" ∧
  Excludes sys_lock_init_once 15 26 "Indirect" ∧
  ops sys_lock_init_once 10 = some "goto bb15;" ∧
  ops sys_lock_init_once 14 = some "goto bb15;" ∧
  Excludes sys_lock_init_once 26 19 "sys::lock::wait_while" ∧
  ops sys_lock_init_once 0 = some "// A child can take over an incomplete setup inherited across fork. _5 = &(*state); _6 = core::sync::atomic::Ordering::Acquire {  }; current = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::load<'34>(move _5, move _6) -> bb1 (unwind: bb42);" ∧
  ops sys_lock_init_once 1 = some "switch copy current -> 1u32: bb2, 2u32: bb2, otherwise: bb3;" ∧
  ops sys_lock_init_once 2 = some "_7 = const true; goto bb4;" ∧
  ops sys_lock_init_once 3 = some "_7 = const false; goto bb4;" ∧
  ops sys_lock_init_once 4 = some "if move _7 -> bb5 else -> bb6;" ∧
  ops sys_lock_init_once 5 = some "_8 = copy current; _0 = move _8 == const 2u32; goto bb22;" ∧
  ops sys_lock_init_once 9 = some "_14 = &(*state); _15 = &current; _16 = &busy; claim = bpftime_runtime::sys::lock::init_once::{closure} { _0: move _14, _1: move _15, _2: move _16 }; _18 = copy current; _19 = copy busy; _17 = move _18 == move _19; if move _17 -> bb10 else -> bb11;" ∧
  ops sys_lock_init_once 11 = some "_23 = &claim; _24 = (); _22 = {impl Fn<()> for bpftime_runtime::sys::lock::init_once::{closure}<'_0, '_1, '_2, '_3, T0, T1>[TraitClause0, TraitClause1, TraitClause2, TraitClause3]}::call<'55, '56, '57, '58, '76, T0, T1>[TraitClause0, TraitClause1, TraitClause2, TraitClause3](move _23, move _24) -> bb12 (unwind: bb42);" ∧
  ops sys_lock_init_once 12 = some "_21 = &_22; _20 = is_err<'80, u32, u32>[{built_in impl Sized for u32}, {built_in impl Sized for u32}](move _21) -> bb13 (unwind: bb42);" ∧
  ops sys_lock_init_once 13 = some "if move _20 -> bb14 else -> bb26;" ∧
  ops sys_lock_init_once 15 = some "// A recursive call from setup cannot wait on itself. _26 = move recursive; _27 = (); _25 = TraitClause2::call_once(move _26, move _27) -> bb16 (unwind: bb24);" ∧
  ops sys_lock_init_once 16 = some "if move _25 -> bb17 else -> bb18;" ∧
  ops sys_lock_init_once 17 = some "_0 = const false; goto bb21;" ∧
  ops sys_lock_init_once 19 = some "_29 = &(*state); _30 = copy busy; _28 = wait_while<'86>(move _29, move _30) -> bb20 (unwind: bb42);" ∧
  ops sys_lock_init_once 26 = some "_33 = move setup; _34 = (); _32 = TraitClause3::call_once(move _33, move _34) -> bb27 (unwind: bb40);" ∧
  ops sys_lock_init_once 27 = some "if move _32 -> bb28 else -> bb29;" ∧
  ops sys_lock_init_once 28 = some "result = const 2u32; goto bb31;" ∧
  ops sys_lock_init_once 30 = some "result = const 0u32; goto bb31;" ∧
  ops sys_lock_init_once 31 = some "_36 = &(*state); _37 = copy busy; _38 = copy result; _39 = core::sync::atomic::Ordering::Release {  }; _40 = core::sync::atomic::Ordering::Relaxed {  }; published = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::compare_exchange<'92>(move _36, move _37, move _38, move _39, move _40) -> bb32 (unwind: bb42);" ∧
  ops sys_lock_init_once 32 = some "_42 = &(*state); _41 = wake<'96>(move _42, const true) -> bb33 (unwind: bb42);" ∧
  ops sys_lock_init_once_call 0 = some "_3 = &(*(*_1)._0); _4 = copy (*(*_1)._1); _5 = copy (*(*_1)._2); _6 = core::sync::atomic::Ordering::AcqRel {  }; _7 = core::sync::atomic::Ordering::Acquire {  }; _0 = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::compare_exchange<'15>(move _3, move _4, move _5, move _6, move _7) -> bb1 (unwind: bb2);"

theorem lockOrder : LockOrder :=
  ⟨rfl,
   requires_of_cut [0, 1, 2, 3, 4, 19, 20] [1, 3, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 17, 18, 19, 20] [1, 3, 4, 5, 6, 7] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 18, 19, 20] [1, 3, 4, 5, 6, 7, 8, 9, 10, 11] (by decide +kernel),
   excludes_walk [14, 15, 16, 17, 18, 19, 20] (by decide +kernel),
   rfl,
   fun _ => robust_before_init,
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 15, 16, 17] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 15, 16, 17] [1, 2, 3, 4] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 15, 16, 17] [1, 2, 3, 4] (by decide +kernel),
   excludes_walk [15, 16] (by decide +kernel),
   excludes_walk [13, 14, 16, 17] (by decide +kernel),
   rfl,
   excludes_walk [5, 6, 7, 8, 9, 10, 11, 12, 16, 17] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 3] [1] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] [1, 2] (by decide +kernel),
   requires_of_cut [2, 3, 13, 14, 15] [3] (by decide +kernel),
   rfl,
   requires_of_cut [4, 5, 11, 12, 13, 14, 15] [5, 6, 7] (by decide +kernel),
   excludes_walk [2, 3, 8, 13, 14, 15] (by decide +kernel),
   excludes_walk [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 8, 9, 10, 11] [1, 2, 3, 4] (by decide +kernel),
   excludes_walk [8, 9, 10] (by decide +kernel),
   rfl,
   excludes_walk [7, 9, 10] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 17] [6, 7, 8, 9] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17] [6, 7, 8, 9, 10, 11] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 17] [6, 7, 8, 15] (by decide +kernel),
   excludes_walk [15, 16] (by decide +kernel),
   rfl,
   excludes_walk [14, 16] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 5, 6] [1, 3] (by decide +kernel),
   excludes_walk [2, 5] (by decide +kernel),
   rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 42, 43, 44, 45, 46] [1, 3, 4, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 22, 23, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46] [1, 3, 4, 6, 7, 8, 9, 10, 15, 16, 18] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 39, 42, 43, 44, 45, 46] [1, 3, 4, 6, 7, 8, 9, 11, 12, 13] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 39, 42, 43, 44, 45, 46] [1, 3, 4, 6, 7, 8, 9, 11, 12, 13, 26, 27, 28] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 39, 40, 41, 42, 43, 44, 45, 46] [1, 3, 4, 6, 7, 8, 9, 11, 12, 13, 26, 27, 28, 31] (by decide +kernel),
   excludes_walk [5, 22, 23, 39, 43, 44, 45] (by decide +kernel),
   excludes_walk [17, 21, 22, 23, 39, 43, 44, 45] (by decide +kernel),
   excludes_walk [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 39, 42, 43, 44, 45, 46] (by decide +kernel),
   rfl, rfl,
   excludes_walk [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl⟩

def RetryOrder : Prop :=
  ops sys_abi_EBUSY 0 = some "_0 = const 16i64; return;" ∧
  Requires shm_segment_vcpus 0 1 "core::slice::get" 0 "core::sync::atomic::load" ∧
  Requires shm_segment_vcpus 0 2 "core::option::unwrap_or_default" 1 "core::slice::get" ∧
  ops shm_segment_vcpus 0 = some "_5 = &(*self).vcpu; _4 = unsize_cast<&'21 [RawLock], 1024usize>(move _5); _9 = &(*self).cpus; _10 = core::sync::atomic::Ordering::Relaxed {  }; _8 = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::load<'25>(move _9, move _10) -> bb1 (unwind: bb4);" ∧
  ops shm_segment_vcpus 1 = some "_7 = cast<usize>(move _8); _6 = RangeTo { end: move _7 }; _3 = core::slice::{[T]}::get<'29, RawLock, RangeTo<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for RawLock}, {built_in impl Sized for RangeTo<usize>[{built_in impl Sized for usize}]}, impl_SliceIndex_slice_for_RangeTo_usize<RawLock>[{built_in impl Sized for RawLock}]](move _4, move _6) -> bb2 (unwind: bb4);" ∧
  Requires shm_lock_bpftime_shm_lock_try_acquire 0 2 "core::option::is_some" 0 "sys::lock::take" ∧
  Requires shm_lock_acquire 0 1 "Return" 0 "shm::lock::acquire_with_retries" ∧
  ops shm_lock_acquire 0 = some "_2 = &(*self); _0 = acquire_with_retries<'18>(move _2, read DEFAULT_TRYLOCK_ATTEMPTS) -> bb1 (unwind: bb2);" ∧
  Requires shm_lock_acquire_with_retries 0 1 "shm::lock::retry" 0 "core::cmp::impls::clamp" ∧
  ops shm_lock_acquire_with_retries 0 = some "_3 = &(*self); _5 = copy attempts; _4 = impl_Ord_for_u32::clamp(move _5, const 1u32, read MAX_TRYLOCK_ATTEMPTS) -> bb1 (unwind: bb3);" ∧
  ops shm_lock_acquire_with_retries 1 = some "_6 = Option::None {  }; _0 = retry<'40, '41>(move _3, move _4, move _6) -> bb2 (unwind: bb3);" ∧
  ops shm_lock_call_attempts 0 = some "_2 = copy from_syscall; if move _2 -> bb1 else -> bb2;" ∧
  ops shm_lock_call_attempts 1 = some "_0 = read MAX_TRYLOCK_ATTEMPTS; goto bb3;" ∧
  ops shm_lock_call_attempts 2 = some "_0 = read DEFAULT_TRYLOCK_ATTEMPTS; goto bb3;" ∧
  Requires shm_lock_acquire_for_call 0 1 "shm::lock::acquire_with_retries" 0 "shm::lock::call_attempts" ∧
  Requires shm_lock_acquire_for_call 0 2 "Return" 1 "shm::lock::acquire_with_retries" ∧
  ops shm_lock_acquire_for_call 0 = some "_3 = &(*self); _5 = copy from_syscall; _4 = call_attempts(move _5) -> bb1 (unwind: bb3);" ∧
  ops shm_lock_acquire_for_call 1 = some "_0 = acquire_with_retries<'18>(move _3, move _4) -> bb2 (unwind: bb3);" ∧
  Requires shm_lock_acquire_stripe 0 1 "shm::lock::retry" 0 "shm::lock::call_attempts" ∧
  Requires shm_lock_acquire_stripe 0 2 "Return" 1 "shm::lock::retry" ∧
  ops shm_lock_acquire_stripe 0 = some "_4 = &(*self); _6 = copy sys; _5 = call_attempts(move _6) -> bb1 (unwind: bb3);" ∧
  ops shm_lock_acquire_stripe 1 = some "_8 = &(*stripe); _7 = Option::Some { _0: move _8 }; _0 = retry<'42, '43>(move _4, move _5, move _7) -> bb2 (unwind: bb3);" ∧
  Requires shm_lock_retry 0 9 "core::iter::range::next" 4 "core::iter::range::next" ∧
  Requires shm_lock_retry 0 24 "core::iter::range::next" 9 "core::iter::range::next" ∧
  Requires shm_lock_retry 0 26 "sys::lock::take" 24 "core::iter::range::next" ∧
  Requires shm_lock_retry 0 49 "Goto" 47 "shm::lock::skipped" ∧
  Requires shm_lock_retry 47 50 "Return" 49 "Goto" ∧
  Requires shm_lock_retry 43 47 "shm::lock::skipped" 44 "core::option::eq" ∧
  Excludes shm_lock_retry 28 47 "shm::lock::skipped" ∧
  Excludes shm_lock_retry 47 26 "sys::lock::take" ∧
  ops shm_lock_retry 46 = some "goto bb47;" ∧
  ops shm_lock_retry 47 = some "_62 = skipped() -> bb48 (unwind: bb59);" ∧
  ops shm_lock_retry 0 = some "_5 = &stripe; generation = bpftime_runtime::shm::lock::{RawLock}::retry::{closure} { _0: move _5 }; _8 = copy attempts; _9 = copy _8 == const 0u32; assert assert(move _9 == false) (division_by_zero) -> bb1 (unwind: bb59);" ∧
  ops shm_lock_retry 1 = some "_7 = read MAX_TRYLOCK_ATTEMPTS ub./ move _8; batch_limit = impl_Ord_for_u32::min(move _7, read DEFAULT_TRYLOCK_ATTEMPTS) -> bb2 (unwind: bb59);" ∧
  ops shm_lock_retry 2 = some "_12 = copy batch_limit; _11 = Range { start: const 0u32, end: move _12 }; _10 = impl_IntoIterator_for_T::into_iter<Range<u32>[{built_in impl Sized for u32}]>[{built_in impl Sized for Range<u32>[{built_in impl Sized for u32}]}, impl_Iterator_for_Range<u32>[{built_in impl Sized for u32}, impl_Step_for_u32]](move _11) -> bb3 (unwind: bb59);" ∧
  ops shm_lock_retry 5 = some "_17 = @discriminant(_14); switch move _17 -> 0isize: bb47, 1isize: bb6, otherwise: bb58;" ∧
  ops shm_lock_retry 7 = some "_23 = copy attempts; _22 = Range { start: const 0u32, end: move _23 }; _21 = impl_IntoIterator_for_T::into_iter<Range<u32>[{built_in impl Sized for u32}]>[{built_in impl Sized for Range<u32>[{built_in impl Sized for u32}]}, impl_Iterator_for_Range<u32>[{built_in impl Sized for u32}, impl_Step_for_u32]](move _22) -> bb8 (unwind: bb59);" ∧
  ops shm_lock_retry 10 = some "_28 = @discriminant(_25); switch move _28 -> 0isize: bb43, 1isize: bb11, otherwise: bb57;" ∧
  ops shm_lock_retry 6 = some "_19 = &generation; _20 = (); before = {impl Fn<()> for bpftime_runtime::shm::lock::{RawLock}::retry::{closure}<'_0, '_1, '_2, '_3>}::call<'114, '115, '116, '117, '135>(move _19, move _20) -> bb7 (unwind: bb59);" ∧
  ops shm_lock_retry 11 = some "attempt = copy (_25 as variant Option::Some)._0; _32 = &stripe; _31 = is_some<'169, &'155 Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]>[{built_in impl Sized for &'155 Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}](move _32) -> bb12 (unwind: bb59);" ∧
  ops shm_lock_retry 12 = some "if move _31 -> bb13 else -> bb19;" ∧
  ops shm_lock_retry 14 = some "_35 = copy attempt; _36 = mul_with_overflow<u32>[{built_in impl Sized for u32}, impl_Copy_for_u32](copy _35, const 3u32) -> bb15 (unwind: bb17);" ∧
  ops shm_lock_retry 20 = some "_37 = copy attempt; delay = impl_Ord_for_u32::min(move _37, const 1u32) -> bb21 (unwind: bb59);" ∧
  ops shm_lock_retry 22 = some "_40 = copy delay; _39 = Range { start: const 0u32, end: move _40 }; _38 = impl_IntoIterator_for_T::into_iter<Range<u32>[{built_in impl Sized for u32}]>[{built_in impl Sized for Range<u32>[{built_in impl Sized for u32}]}, impl_Iterator_for_Range<u32>[{built_in impl Sized for u32}, impl_Step_for_u32]](move _39) -> bb23 (unwind: bb59);" ∧
  ops shm_lock_retry 25 = some "_45 = @discriminant(_42); switch move _45 -> 0isize: bb26, 1isize: bb54, otherwise: bb56;" ∧
  ops shm_lock_retry 27 = some "_49 = @discriminant(_47); switch move _49 -> 1isize: bb28, otherwise: bb36;" ∧
  ops shm_lock_retry 28 = some "guard = move (_47 as variant Option::Some)._0; _51 = move guard; _0 = Result::Ok { _0: move _51 }; conditional_drop[impl_Destruct_for_ShmLockGuard::drop_glue<'241, '242>] _51 -> bb29 (unwind: bb32);" ∧
  ops shm_lock_retry 45 = some "if move _56 -> bb46 else -> bb51;" ∧
  ops shm_lock_retry 37 = some "_53 = &stripe; _52 = is_none<'266, &'252 Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]>[{built_in impl Sized for &'252 Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}](move _53) -> bb38 (unwind: bb59);" ∧
  ops shm_lock_retry 38 = some "if move _52 -> bb39 else -> bb52;" ∧
  ops shm_lock_retry 39 = some "_55 = &(*self); _54 = ready<'318>(move _55) -> bb40 (unwind: bb59);" ∧
  ops shm_lock_retry 40 = some "if move _54 -> bb41 else -> bb42;" ∧
  ops shm_lock_retry 43 = some "_59 = &generation; _60 = (); _58 = {impl Fn<()> for bpftime_runtime::shm::lock::{RawLock}::retry::{closure}<'_0, '_1, '_2, '_3>}::call<'170, '171, '172, '173, '191>(move _59, move _60) -> bb44 (unwind: bb59);" ∧
  ops shm_lock_retry 44 = some "_57 = &_58; _61 = &before; _56 = impl_PartialEq_Option_for_Option::eq<'198, '199, u32>[{built_in impl Sized for u32}, impl_PartialEq_u32_for_u32](move _57, move _61) -> bb45 (unwind: bb59);" ∧
  ops shm_lock_retry 51 = some "goto bb4;" ∧
  ops shm_lock_retry 54 = some "_46 = spin_loop() -> bb55 (unwind: bb59);" ∧
  ops shm_lock_retry 49 = some "_64 = wrap.-(read bpftime_runtime::sys::abi::EBUSY); _63 = cast<i32>(move _64); _0 = Result::Err { _0: move _63 }; goto bb50;" ∧
  Requires shm_lock_skipped 0 1 "Return" 0 "core::sync::atomic::fetch_add" ∧
  ops shm_lock_skipped 0 = some "_3 = &SHM_TRYLOCK_SKIPS; _2 = &(*_3); _4 = core::sync::atomic::Ordering::Relaxed {  }; _1 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::fetch_add<'7>(move _2, const 1u64, move _4) -> bb1 (unwind: bb2);" ∧
  Requires shm_lock_try_lease_slot 0 7 "core::iter::adapters::chain::find" 2 "core::num::checked_rem" ∧
  Requires shm_lock_try_lease_slot 0 11 "Goto" 10 "shm::lock::skipped" ∧
  Requires shm_lock_try_lease_slot 10 13 "core::option::map_or" 11 "Goto" ∧
  Excludes shm_lock_try_lease_slot 12 10 "shm::lock::skipped" ∧
  ops shm_lock_try_lease_slot 12 = some "goto bb13;" ∧
  ops shm_lock_try_lease_slot 8 = some "_24 = &slot; _23 = is_none<'90, usize>[{built_in impl Sized for usize}](move _24) -> bb9 (unwind: bb17);" ∧
  ops shm_lock_try_lease_slot 10 = some "_25 = skipped() -> bb11 (unwind: bb17);" ∧
  ops shm_lock_try_lease_slot 11 = some "goto bb13;" ∧
  Excludes shm_lock_try_lease_slot 4 7 "core::iter::adapters::chain::find" ∧
  ops shm_lock_try_lease_slot 3 = some "_10 = @discriminant(_4); switch move _10 -> 0isize: bb4, 1isize: bb5, otherwise: bb16;" ∧
  ops shm_lock_try_lease_slot 4 = some "_0 = const -1i32; goto bb15;" ∧
  ops shm_lock_try_lease_slot 9 = some "if move _23 -> bb10 else -> bb12;" ∧
  Requires shm_lock_take_if 0 2 "sys::lock::take" 0 "Indirect" ∧
  Requires shm_lock_take_if 0 3 "core::option::filter" 2 "sys::lock::take" ∧
  Excludes shm_lock_take_if 7 2 "sys::lock::take" ∧
  ops shm_lock_take_if 7 = some "_0 = Option::None {  }; conditional_drop[{built_in impl Destruct for T0}::drop_glue<'42>] available -> bb8 (unwind: bb10);" ∧
  ops shm_lock_take_if 0 = some "_4 = &available; _5 = (); _3 = TraitClause1::call<'29>(move _4, move _5) -> bb1 (unwind: bb9);" ∧
  ops shm_lock_take_if 1 = some "if move _3 -> bb2 else -> bb7;" ∧
  ops shm_lock_take_if 2 = some "_7 = &(*self); _6 = bpftime_runtime::sys::lock::{RawLock}::take<'34>(move _7) -> bb3 (unwind: bb9);" ∧
  ops shm_lock_take_if 3 = some "_9 = &available; _8 = bpftime_runtime::shm::lock::{RawLock}::take_if::{closure} { _0: move _9 }; _0 = core::option::{Option<T>[TraitClause0]}::filter<ShmLockGuard<'101>, bpftime_runtime::shm::lock::{RawLock}::take_if::{closure}<'102, '101, '104, T0>[TraitClause0, TraitClause1]>[{built_in impl Sized for ShmLockGuard<'101>}, {built_in impl Sized for bpftime_runtime::shm::lock::{RawLock}::take_if::{closure}<'102, '101, '104, T0>[TraitClause0, TraitClause1]}, for<'_0_1> {impl FnOnce<(&'_3 ShmLockGuard<'_1>,)> for bpftime_runtime::shm::lock::{RawLock}::take_if::{closure}<'_0, '_1, '_2, T0>[TraitClause0, TraitClause1]}<'102, '101, '104, '120, T0>[TraitClause0, TraitClause1], {built_in impl Destruct for bpftime_runtime::shm::lock::{RawLock}::take_if::{closure}<'102, '101, '104, T0>[TraitClause0, TraitClause1]}, impl_Destruct_for_ShmLockGuard<'101>](move _6, move _8) -> bb4 (unwind: bb5);" ∧
  Requires shm_lock_take_if_call_once 0 1 "Return" 0 "Indirect" ∧
  ops shm_lock_take_if_call_once 0 = some "_3 = noretag move tupled_args._0; _4 = &(*_1._0); _5 = (); _0 = TraitClause1::call<'12>(move _4, move _5) -> bb1 (unwind: bb2);" ∧
  ops shm_lock_try_lease_slot_call_mut 1 = some "_0 = is_some_and<&'43 RawLock, for<'_0_1> bpftime_shm_lock_try_acquire<'_0_1>>[{built_in impl Sized for &'43 RawLock}, {built_in impl Sized for for<'_0_2> bpftime_shm_lock_try_acquire<'_0_2>}, {impl FnOnce<(&'_0 RawLock,)> for for<'_0_1> bpftime_shm_lock_try_acquire<'_0_1>}<'43>, {built_in impl Destruct for for<'_0_2> bpftime_shm_lock_try_acquire<'_0_2>}](move _5, const bpftime_shm_lock_try_acquire<'69>) -> bb2 (unwind: bb3);"

theorem retryOrder : RetryOrder :=
  ⟨rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 4] [1] (by decide +kernel),
   rfl,
   rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl, rfl,
   rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 3] [1] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 3] [1] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 59] [1, 2, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut (List.range 10 ++ [47, 48, 49, 50, 58, 59])
     [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 19, 20, 21, 22, 23] (by decide +kernel),
   requires_of_cut (List.range 25 ++ List.range' 43 11 ++ [56, 57, 58, 59])
     [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 19, 20, 21, 22, 23, 24, 25]
     (by decide +kernel),
   requires_of_cut (List.range 48 ++ [50] ++ List.range' 51 9)
     [1, 2, 3, 4, 5, 47, 48] (by decide +kernel),
   requires_of_cut [47, 48, 49, 59] [48, 49] (by decide +kernel),
   requires_of_cut [43, 44, 59] [44, 45, 46] (by decide +kernel),
   excludes_walk [28, 29, 30, 31, 32, 33, 34, 35, 50, 59] (by decide +kernel),
   excludes_walk [47, 48, 49, 50, 59] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   requires_of_cut [0, 1, 2, 17] [1, 2, 3, 5, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17] [1, 2, 3, 5, 6, 7, 8, 9, 10] (by decide +kernel),
   requires_of_cut [10, 11, 17] [11] (by decide +kernel),
   excludes_walk [12, 13, 14, 15, 17] (by decide +kernel),
   rfl, rfl, rfl, rfl,
   excludes_walk [4, 15] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 7, 8, 9, 10, 11] [1, 2] (by decide +kernel),
   excludes_walk [7, 8, 10] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   rfl⟩

def LeaseOrder : Prop :=
  Requires attach_owner_slots 0 4 "core::slice::raw::from_raw_parts" 0 "core::sync::atomic::load" ∧
  Requires attach_owner_slots 0 4 "core::slice::raw::from_raw_parts" 3 "core::sync::atomic::load" ∧
  Excludes attach_owner_slots 2 4 "core::slice::raw::from_raw_parts" ∧
  ops attach_owner_slots 2 = some "_17 = read bpftime_runtime::attach::owner::{Context}::slots::{promoted_const}<'20>; _9 = &(*_17); _8 = &(*_9); _0 = unsize_cast<&'22 [bpftime_runtime::attach::owner::Slot], 0usize>(move _8); // Either the writer or a reader lease pins this mapping. goto bb6;" ∧
  ops attach_owner_slots 1 = some "_7 = copy count; _6 = move _7 == const 0usize; if move _6 -> bb2 else -> bb3;" ∧
  Requires attach_acquire 0 12 "core::sync::atomic::compare_exchange" 8 "attach::generation_busy" ∧
  Excludes attach_acquire 3 12 "core::sync::atomic::compare_exchange" ∧
  ops attach_acquire 2 = some "if move _4 -> bb3 else -> bb4;" ∧
  ops attach_acquire 3 = some "_0 = const false; goto bb15;" ∧
  Excludes attach_acquire 10 12 "core::sync::atomic::compare_exchange" ∧
  ops attach_acquire 10 = some "_0 = const false; goto bb15;" ∧
  ops attach_acquire 8 = some "_17 = copy old; _18 = copy gen; _19 = copy exclusive; _16 = generation_busy(move _17, move _18, move _19) -> bb9 (unwind: bb16);" ∧
  ops attach_acquire 9 = some "if move _16 -> bb10 else -> bb11;" ∧
  ops attach_acquire 12 = some "_21 = move _22 wrap.<< const 32i32; next = move _21 | const 1u64; _27 = &(*self)._0; _28 = copy old; _29 = copy next; _30 = core::sync::atomic::Ordering::SeqCst {  }; _31 = core::sync::atomic::Ordering::Relaxed {  }; _26 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::compare_exchange<'32>(move _27, move _28, move _29, move _30, move _31) -> bb13 (unwind: bb16);" ∧
  Requires attach_pin 0 5 "Return" 0 "attach::acquire" ∧
  Requires attach_pin 0 4 "Goto" 3 "core::sync::atomic::fetch_add" ∧
  Requires attach_pin 3 5 "Return" 4 "Goto" ∧
  Excludes attach_pin 2 3 "core::sync::atomic::fetch_add" ∧
  ops attach_pin 2 = some "_0 = (); goto bb5;" ∧
  ops attach_pin 0 = some "_3 = &(*self); _2 = bpftime_runtime::attach::{ExecutionCount}::acquire<'8>(move _3, const false) -> bb1 (unwind: bb6);" ∧
  ops attach_pin 4 = some "_0 = (); goto bb5;" ∧
  ops attach_pin 1 = some "if move _2 -> bb2 else -> bb3;" ∧
  ops attach_pin 3 = some "_5 = &(*self)._0; _6 = core::sync::atomic::Ordering::SeqCst {  }; _4 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::fetch_add<'12>(move _5, const 1u64, move _6) -> bb4 (unwind: bb6);" ∧
  Requires attach_with_lease 0 1 "attach::scope" 0 "attach::pin" ∧
  Requires attach_scope 0 10 "Indirect" 3 "core::option::map_or" ∧
  Requires attach_scope 0 10 "Indirect" 4 "Switch" ∧
  Requires attach_scope 5 10 "Indirect" 8 "core::sync::atomic::store" ∧
  Requires attach_scope 10 13 "Return" 11 "Drop" ∧
  ops attach_scope 4 = some "_11 = &(*self); _12 = copy prev; _13 = copy head; frame = LeaseFrame { _0: move _11, _1: move _12, _2: move _13 }; _14 = @discriminant(head); switch move _14 -> 1isize: bb5, otherwise: bb10;" ∧
  ops attach_scope 5 = some "slot = copy (head as variant Option::Some)._0; _17 = &(*slot); _22 = &frame; _21 = &(*_22); _20 = from_ref<'366, LeaseFrame<'361>>(move _21) -> bb6 (unwind: bb15);" ∧
  ops attach_scope 6 = some "_19 = cast_mut<LeaseFrame<'373>>(move _20) -> bb7 (unwind: bb15);" ∧
  ops attach_scope 7 = some "_18 = core::ptr::mut_ptr::{*mut T}::cast<LeaseFrame<'383>, c_void>[{built_in impl Sized for c_void}](move _19) -> bb8 (unwind: bb15);" ∧
  ops attach_scope 8 = some "_23 = core::sync::atomic::Ordering::Release {  }; _16 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::store<'390, c_void>[{built_in impl Sized for c_void}](move _17, move _18, move _23) -> bb9 (unwind: bb15);" ∧
  ops attach_scope 10 = some "_24 = move run; _25 = (); _0 = TraitClause2::call_once(move _24, move _25) -> bb11 (unwind: bb14);" ∧
  ops attach_scope 11 = some "conditional_drop[impl_Destruct_for_LeaseFrame::drop_glue<'379, '380>] frame -> bb12 (unwind: bb18);" ∧
  Requires attach_drop 0 3 "core::sync::atomic::fetch_sub" 0 "Switch" ∧
  Requires attach_drop 1 3 "core::sync::atomic::fetch_sub" 1 "core::sync::atomic::store" ∧
  Requires attach_drop 0 4 "Return" 3 "core::sync::atomic::fetch_sub" ∧
  ops attach_drop 0 = some "_ = (*self)._2; _2 = @discriminant((*self)._2); switch move _2 -> 1isize: bb1, otherwise: bb3;" ∧
  ops attach_drop 1 = some "head = copy ((*self)._2 as variant Option::Some)._0; _5 = &(*head); _6 = copy (*self)._1; _7 = core::sync::atomic::Ordering::Release {  }; _4 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::store<'44, c_void>[{built_in impl Sized for c_void}](move _5, move _6, move _7) -> bb2 (unwind: bb5);" ∧
  ops attach_drop 3 = some "_9 = &(*(*self)._0)._0; _10 = core::sync::atomic::Ordering::AcqRel {  }; _8 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::fetch_sub<'51>(move _9, const 1u64, move _10) -> bb4 (unwind: bb5);" ∧
  Requires attach_owner_run_link 0 3 "attach::with_lease" 0 "core::sync::atomic::load" ∧
  Excludes attach_owner_run_link 2 3 "attach::with_lease" ∧
  ops attach_owner_run_link 1 = some "if move _4 -> bb2 else -> bb3;" ∧
  ops attach_owner_run_link 2 = some "_0 = Result::Err { _0: read MISSING }; goto bb5;" ∧
  Requires attach_owner_run_link_call_once 0 6 "core::sync::atomic::load" 1 "core::slice::get" ∧
  Requires attach_owner_run_link_call_once 0 12 "attach::owner::backend_by" 6 "core::sync::atomic::load" ∧
  Requires attach_owner_run_link_call_once 0 12 "attach::owner::backend_by" 7 "core::sync::atomic::load" ∧
  Requires attach_owner_run_link_call_once 0 12 "attach::owner::backend_by" 11 "Switch" ∧
  Requires attach_owner_run_link_call_once 0 16 "core::array::map" 12 "attach::owner::backend_by" ∧
  Requires attach_owner_run_link_call_once 0 51 "sys::task::with_window" 16 "core::array::map" ∧
  Requires attach_owner_run_link_call_once 0 51 "sys::task::with_window" 19 "attach::owner::wrong_pid" ∧
  Requires attach_owner_run_link_call_once 0 51 "sys::task::with_window" 31 "Switch" ∧
  Requires attach_owner_run_link_call_once 0 51 "sys::task::with_window" 32 "attach::owner::program" ∧
  Requires attach_owner_run_link_call_once 0 51 "sys::task::with_window" 36 "Switch" ∧
  Requires attach_owner_run_link_call_once 0 51 "sys::task::with_window" 50 "core::cell::replace" ∧
  Requires attach_owner_run_link_call_once 51 75 "Return" 52 "core::cell::set" ∧
  Excludes attach_owner_run_link_call_once 72 6 "core::sync::atomic::load" ∧
  ops attach_owner_run_link_call_once 4 = some "_13 = @discriminant(_4); switch move _13 -> 0isize: bb5, 1isize: bb72, otherwise: bb76;" ∧
  ops attach_owner_run_link_call_once 72 = some "residual_14 = copy (_4 as variant ControlFlow::Break)._0; _15 = copy residual_14; _0 = impl_FromResidual_Result_for_Result::from_residual<u64, i32, i32>[{built_in impl Sized for u64}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _15) -> bb73 (unwind: bb77);" ∧
  Excludes attach_owner_run_link_call_once 70 12 "attach::owner::backend_by" ∧
  ops attach_owner_run_link_call_once 5 = some "val_16 = copy (_4 as variant ControlFlow::Continue)._0; slot = copy val_16; _19 = const 4usize; _20 = copy _19 < const 5usize; assert assert(move _20 == true) (bounds_check) -> bb6 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 6 = some "_18 = &(*slot).link[copy _19]; _21 = core::sync::atomic::Ordering::Acquire {  }; meta = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::load<'334>(move _18, move _21) -> bb7 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 7 = some "_25 = &(*slot).ticket; _26 = core::sync::atomic::Ordering::Acquire {  }; _24 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::load<'341>(move _25, move _26) -> bb8 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 8 = some "_27 = copy (*_1._1); _23 = move _24 == move _27; if move _23 -> bb9 else -> bb10;" ∧
  ops attach_owner_run_link_call_once 9 = some "_29 = copy meta; _28 = move _29 & const 256u64; ready = move _28 != const 0u64; goto bb11;" ∧
  ops attach_owner_run_link_call_once 10 = some "ready = const false; goto bb11;" ∧
  ops attach_owner_run_link_call_once 11 = some "_30 = copy ready; if move _30 -> bb12 else -> bb70;" ∧
  ops attach_owner_run_link_call_once 70 = some "_0 = Result::Err { _0: read MISSING }; goto bb71;" ∧
  Excludes attach_owner_run_link_call_once 66 51 "sys::task::with_window" ∧
  ops attach_owner_run_link_call_once 15 = some "_36 = @discriminant(_32); switch move _36 -> 0isize: bb16, 1isize: bb66, otherwise: bb69;" ∧
  ops attach_owner_run_link_call_once 66 = some "residual_37 = copy (_32 as variant ControlFlow::Break)._0; _38 = copy residual_37; _0 = impl_FromResidual_Result_for_Result::from_residual<u64, i32, i32>[{built_in impl Sized for u64}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _38) -> bb67 (unwind: bb77);" ∧
  Excludes attach_owner_run_link_call_once 64 51 "sys::task::with_window" ∧
  Excludes attach_owner_run_link_call_once 60 51 "sys::task::with_window" ∧
  Excludes attach_owner_run_link_call_once 37 51 "sys::task::with_window" ∧
  Excludes attach_owner_run_link_call_once 57 51 "sys::task::with_window" ∧
  ops attach_owner_run_link_call_once 35 = some "_84 = @discriminant(_78); switch move _84 -> 0isize: bb36, 1isize: bb60, otherwise: bb63;" ∧
  ops attach_owner_run_link_call_once 60 = some "residual_85 = copy (_78 as variant ControlFlow::Break)._0; _86 = copy residual_85; _0 = impl_FromResidual_Result_for_Result::from_residual<u64, i32, i32>[{built_in impl Sized for u64}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _86) -> bb61 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 36 = some "val_87 = copy (_78 as variant ControlFlow::Continue)._0; prog = copy val_87; _89 = copy (*prog).ticket; _90 = copy prog_tk; _88 = move _89 != move _90; if move _88 -> bb37 else -> bb38;" ∧
  ops attach_owner_run_link_call_once 37 = some "_0 = Result::Err { _0: read MISSING }; goto bb62;" ∧
  ops attach_owner_run_link_call_once 43 = some "_105 = @discriminant(_99); switch move _105 -> 0isize: bb44, 1isize: bb57, otherwise: bb59;" ∧
  ops attach_owner_run_link_call_once 57 = some "residual_106 = copy (_99 as variant ControlFlow::Break)._0; _107 = copy residual_106; _0 = impl_FromResidual_Result_for_Result::from_residual<u64, i32, i32>[{built_in impl Sized for u64}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _107) -> bb58 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 16 = some "val_39 = copy (_32 as variant ControlFlow::Continue)._0; imp = copy val_39; _44 = [const 0usize, const 1usize, const 2usize]; _46 = &(*slot); _45 = bpftime_runtime::attach::owner::run_link::{closure}::{closure} { _0: move _46 }; _43 = core::array::{[T; N]}::map<usize, bpftime_runtime::attach::owner::run_link::{closure}::{closure}<'534, '535, '536, '537, '538>, u64, 3usize>[{built_in impl Sized for usize}, {built_in impl Sized for bpftime_runtime::attach::owner::run_link::{closure}::{closure}<'534, '535, '536, '537, '538>}, {built_in impl Sized for u64}, {impl FnMut<(usize,)> for bpftime_runtime::attach::owner::run_link::{closure}::{closure}<'_0, '_1, '_2, '_3, '_4>}<'534, '535, '536, '537, '538>, {built_in impl Destruct for bpftime_runtime::attach::owner::run_link::{closure}::{closure}<'534, '535, '536, '537, '538>}, {built_in impl Destruct for u64}, {built_in impl Destruct for usize}](move _44, move _45) -> bb17 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 17 = some "fds = copy _43[const 0usize]; prog_tk = copy _43[const 1usize]; ev_tk = copy _43[const 2usize]; _51 = copy fds; _50 = cast<i32>(move _51); _54 = copy fds; _55 = cast<u32>(const 32i32); _56 = move _55 < const 64u32; assert assert(move _56 == true) (overflow) -> bb18 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 18 = some "_53 = move _54 wrap.>> const 32i32; _52 = cast<i32>(move _53); _49 = (move _50, move _52); prog_fd = copy _49._0; ev_fd = copy _49._1; _61 = copy meta; _62 = cast<u32>(const 32i32); _63 = move _62 < const 64u32; assert assert(move _63 == true) (overflow) -> bb19 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 19 = some "_60 = move _61 wrap.>> const 32i32; _59 = cast<i32>(move _60); _58 = wrong_pid(move _59) -> bb20 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 20 = some "if move _58 -> bb21 else -> bb22;" ∧
  ops attach_owner_run_link_call_once 21 = some "ok = const false; goto bb24;" ∧
  ops attach_owner_run_link_call_once 22 = some "_64 = copy (*_1._1); _66 = copy (*_1._0); _65 = fd_ticket(move _66) -> bb23 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 23 = some "ok = move _64 == move _65; goto bb24;" ∧
  ops attach_owner_run_link_call_once 24 = some "_68 = copy ok; if move _68 -> bb25 else -> bb30;" ∧
  ops attach_owner_run_link_call_once 25 = some "_70 = copy prog_tk; _72 = copy prog_fd; _71 = fd_ticket(move _72) -> bb26 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 26 = some "_69 = move _70 == move _71; if move _69 -> bb27 else -> bb29;" ∧
  ops attach_owner_run_link_call_once 27 = some "_73 = copy ev_tk; _75 = copy ev_fd; _74 = fd_ticket(move _75) -> bb28 (unwind: bb77);" ∧
  ops attach_owner_run_link_call_once 28 = some "live = move _73 == move _74; goto bb31;" ∧
  ops attach_owner_run_link_call_once 29 = some "goto bb30;" ∧
  ops attach_owner_run_link_call_once 30 = some "live = const false; goto bb31;" ∧
  ops attach_owner_run_link_call_once 31 = some "_76 = copy live; if move _76 -> bb32 else -> bb64;" ∧
  ops attach_owner_run_link_call_once 64 = some "_0 = Result::Err { _0: read MISSING }; goto bb65;" ∧
  ops attach_owner_run_link_Closure_call_mut 0 = some "idx = noretag move tupled_args._0; _5 = copy idx; _6 = copy _5 < const 5usize; assert assert(move _6 == true) (bounds_check) -> bb1 (unwind: bb3);" ∧
  ops attach_owner_run_link_Closure_call_mut 1 = some "_4 = &(*(*_1)._0).link[copy _5]; _7 = core::sync::atomic::Ordering::Relaxed {  }; _0 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::load<'15>(move _4, move _7) -> bb2 (unwind: bb3);" ∧
  ops attach_owner_wrong_pid 0 = some "_3 = copy pid; _2 = move _3 > const 0i32; if move _2 -> bb1 else -> bb4;" ∧
  ops attach_owner_wrong_pid 1 = some "_4 = copy pid; _5 = local_pid() -> bb2 (unwind: bb3);" ∧
  ops attach_owner_wrong_pid 2 = some "_0 = move _4 != move _5; goto bb5;" ∧
  ops attach_owner_wrong_pid 4 = some "_0 = const false; goto bb5;" ∧
  Requires attach_owner_program 0 4 "core::sync::atomic::load" 1 "core::slice::get" ∧
  Requires attach_owner_program 0 5 "core::ptr::mut_ptr::as_ref" 4 "core::sync::atomic::load" ∧
  ops attach_owner_program 4 = some "val = copy (_6 as variant ControlFlow::Continue)._0; _5 = copy val; _4 = &(*_5).published; _17 = core::sync::atomic::Ordering::SeqCst {  }; ptr = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::load<'87, ProgState>[{built_in impl Sized for ProgState}](move _4, move _17) -> bb5 (unwind: bb11);" ∧
  ops attach_owner_program 5 = some "_18 = copy ptr; _0 = core::ptr::mut_ptr::{*mut T}::as_ref<'89, ProgState>(move _18) -> bb6 (unwind: bb11);" ∧
  Requires attach_owner_run_link_Closure_call_once_2 0 1 "Return" 0 "prog::vm::rs_exec"

theorem leaseOrder : LeaseOrder :=
  ⟨requires_of_cut [0] [1, 3] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 6, 7] [1, 3] (by decide +kernel),
   excludes_walk [2, 6] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16] [5, 6, 7, 8, 9, 11] (by decide +kernel),
   excludes_walk [3, 15] (by decide +kernel),
   rfl, rfl,
   excludes_walk [10, 15] (by decide +kernel),
   rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 5, 6] [1, 3] (by decide +kernel),
   requires_of_cut [3, 4, 6] [4] (by decide +kernel),
   excludes_walk [2, 5] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 18, 19, 20] [1, 2, 3, 4] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 18, 19, 20] [1, 2, 3, 4] (by decide +kernel),
   requires_of_cut [5, 6, 7, 8, 15, 16, 18, 19, 20] [6, 7, 8, 9] (by decide +kernel),
   requires_of_cut [10, 11, 14, 15, 16, 17, 18, 19, 20] [11, 12] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [1] [2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 5] [3] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   excludes_walk [2, 5] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 77] [1, 2, 3, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 70, 71, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77] [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50] (by decide +kernel),
   requires_of_cut [51, 52, 77] [52, 53, 54, 55] (by decide +kernel),
   excludes_walk [72, 73, 74, 75, 77] (by decide +kernel),
   rfl, rfl,
   excludes_walk [70, 71, 74, 75] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl,
   excludes_walk [66, 67, 68, 71, 74, 75, 77] (by decide +kernel),
   rfl, rfl,
   excludes_walk [64, 65, 68, 71, 74, 75] (by decide +kernel),
   excludes_walk [60, 61, 62, 65, 68, 71, 74, 75, 77] (by decide +kernel),
   excludes_walk [37, 62, 65, 68, 71, 74, 75] (by decide +kernel),
   excludes_walk [57, 58, 62, 65, 68, 71, 74, 75, 77] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl,
   rfl, rfl,
   rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 11] [1, 2, 3] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 7, 8, 9, 10, 11] [1, 2, 3, 4] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel)⟩

def TeardownOrder : Prop :=
  Requires attach_register_attach_locked 0 31 "core::mem::maybe_uninit::write" 0 "attach::owner::live" ∧
  Requires attach_register_attach_locked 0 31 "core::mem::maybe_uninit::write" 23 "Switch" ∧
  Requires attach_register_attach_locked 0 31 "core::mem::maybe_uninit::write" 29 "Assert" ∧
  Requires attach_register_attach_locked 0 34 "core::sync::atomic::store" 31 "core::mem::maybe_uninit::write" ∧
  Requires attach_register_attach_locked 0 58 "core::sync::atomic::store" 49 "core::slice::get" ∧
  Excludes attach_register_attach_locked 24 31 "core::mem::maybe_uninit::write" ∧
  ops attach_register_attach_locked 22 = some "_80 = copy idx; _84 = &bpftime_runtime::attach::owner::BACKENDS; _83 = &(*_84); _82 = unsize_cast<&'28810 [Bss<MaybeUninit<&'28811 (dyn Attach + '28812)>[{built_in impl Sized for &'28817 (dyn Attach + '28818)}]>[{built_in impl Sized for MaybeUninit<&'28835 (dyn Attach + '28836)>[{built_in impl Sized for &'28841 (dyn Attach + '28842)}]}]], 64usize>(move _83); _81 = core::slice::{[T]}::len<'30222, Bss<MaybeUninit<&'29516 (dyn Attach + '29517)>[{built_in impl Sized for &'29516 (dyn Attach + '29523)}]>[{built_in impl Sized for MaybeUninit<&'29516 (dyn Attach + '29541)>[{built_in impl Sized for &'29516 (dyn Attach + '29547)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'29516 (dyn Attach + '29613)>[{built_in impl Sized for &'29516 (dyn Attach + '29619)}]>[{built_in impl Sized for MaybeUninit<&'29516 (dyn Attach + '29637)>[{built_in impl Sized for &'29516 (dyn Attach + '29643)}]}]}](move _82) -> bb23 (unwind: bb67);" ∧
  ops attach_register_attach_locked 23 = some "_79 = move _80 >= move _81; if move _79 -> bb24 else -> bb25;" ∧
  ops attach_register_attach_locked 24 = some "_0 = read NOMEM; goto bb53;" ∧
  ops attach_register_attach_locked 29 = some "// WRITER initializes one unpublished slot. A single release publishes all aliases. _98 = &bpftime_runtime::attach::owner::BACKENDS; _99 = copy idx; _100 = copy _99 < const 64usize; assert assert(move _100 == true) (bounds_check) -> bb30 (unwind: bb67);" ∧
  ops attach_register_attach_locked 34 = some "_106 = move _108._0; _109 = core::sync::atomic::Ordering::Release {  }; _103 = core::sync::atomic::{Atomic<usize>[{built_in impl Sized for usize}, impl_AtomicPrimitive_for_usize]}::store<'31149>(move _104, move _106, move _109) -> bb35 (unwind: bb67);" ∧
  Excludes attach_register_attach_locked 51 58 "core::sync::atomic::store" ∧
  ops attach_register_attach_locked 50 = some "_63 = @discriminant(_55); switch move _63 -> 0isize: bb51, 1isize: bb55, otherwise: bb61;" ∧
  ops attach_register_attach_locked 51 = some "_0 = read NOMEM; goto bb52;" ∧
  Requires attach_attach 0 85 "core::sync::atomic::store" 1 "core::num::checked_add" ∧
  Requires attach_attach 0 85 "core::sync::atomic::store" 6 "attach::guard_local" ∧
  Requires attach_attach 0 85 "core::sync::atomic::store" 11 "attach::targets" ∧
  Requires attach_attach 14 85 "core::sync::atomic::store" 22 "core::ptr::non_null::as_ref" ∧
  Excludes attach_attach 77 85 "core::sync::atomic::store" ∧
  Requires attach_attach 77 116 "Return" 79 "Drop" ∧
  ops attach_attach 13 = some "_39 = @discriminant(_33); switch move _39 -> 0isize: bb14, 1isize: bb45, otherwise: bb100;" ∧
  ops attach_attach 76 = some "_108 = copy rc; _107 = move _108 < const 0i32; if move _107 -> bb77 else -> bb80;" ∧
  ops attach_attach 77 = some "_109 = copy rc; _0 = Result::Err { _0: move _109 }; conditional_drop[impl_Destruct_for_Option::drop_glue<'6050, DropGuard<NonNull<Target<T>[TraitClause0]>, fn(NonNull<Target<T>[TraitClause0]>)>[{built_in impl Sized for NonNull<Target<T>[TraitClause0]>}, {built_in impl Sized for fn(NonNull<Target<T>[TraitClause0]>)}, {impl FnOnce<(A,)> for fn(A) -> B}<NonNull<Target<T>[TraitClause0]>, ()>[{built_in impl Sized for NonNull<Target<T>[TraitClause0]>}, {built_in impl Sized for ()}]]>[{built_in impl Sized for DropGuard<NonNull<Target<T>[TraitClause0]>, fn(NonNull<Target<T>[TraitClause0]>)>[{built_in impl Sized for NonNull<Target<T>[TraitClause0]>}, {built_in impl Sized for fn(NonNull<Target<T>[TraitClause0]>)}, {impl FnOnce<(A,)> for fn(A) -> B}<NonNull<Target<T>[TraitClause0]>, ()>[{built_in impl Sized for NonNull<Target<T>[TraitClause0]>}, {built_in impl Sized for ()}]]}]] fresh -> bb78 (unwind: bb102);" ∧
  ops attach_attach 79 = some "conditional_drop[impl_Destruct_for_DropGuard::drop_glue<'5608, NonNull<Member>, fn(NonNull<Member>)>[{built_in impl Sized for NonNull<Member>}, {built_in impl Sized for fn(NonNull<Member>)}, {impl FnOnce<(A,)> for fn(A) -> B}<NonNull<Member>, ()>[{built_in impl Sized for NonNull<Member>}, {built_in impl Sized for ()}]]] mem -> bb107 (unwind: bb118);" ∧
  ops attach_attach 85 = some "_124 = core::sync::atomic::Ordering::Release {  }; _114 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::store<'6573, Member>[{built_in impl Sized for Member}](move _115, move _116, move _124) -> bb86 (unwind: bb98);" ∧
  Requires attach_guard_local 0 3 "core::mem::drop_guard::new" 0 "attach::local" ∧
  ops attach_guard_local 3 = some "val = copy (_4 as variant ControlFlow::Continue)._0; _3 = copy val; _12 = bpftime_runtime::attach::guard_local::{closure} {  }; _11 = fn_def_to_fn_ptr(const bpftime_runtime::attach::guard_local::{closure}::{as_fn}<T>[TraitClause0]); _2 = core::mem::drop_guard::{DropGuard<T, F>[TraitClause2, TraitClause0, TraitClause1]}::new<NonNull<T>, fn(NonNull<T>)>[{built_in impl Sized for fn(NonNull<T>)}, {impl FnOnce<(A,)> for fn(A) -> B}<NonNull<T>, ()>[{built_in impl Sized for NonNull<T>}, {built_in impl Sized for ()}], {built_in impl Sized for NonNull<T>}](move _3, move _11) -> bb4 (unwind: bb11);" ∧
  Requires attach_guard_local_call 0 1 "Return" 0 "attach::discard" ∧
  Requires attach_targets 0 2 "Return" 0 "attach::load_node" ∧
  Requires attach_targets_call_mut 0 1 "Return" 0 "attach::load_node" ∧
  Requires attach_load_node 0 2 "Return" 1 "core::ptr::mut_ptr::as_ref" ∧
  ops attach_busy 1 = some "_7 = copy word; _6 = cast<u32>(move _7); _5 = move _6 != const 0u32; if move _5 -> bb2 else -> bb5;" ∧
  ops attach_busy 2 = some "_10 = copy word; _11 = cast<u32>(const 32i32); _12 = move _11 < const 64u32; assert assert(move _12 == true) (overflow) -> bb3 (unwind: bb7);" ∧
  ops attach_busy 3 = some "_9 = move _10 wrap.>> const 32i32; _8 = cast<u32>(move _9); _15 = &PROCESS; _14 = &(*_15).fork_gen; _16 = core::sync::atomic::Ordering::Relaxed {  }; _13 = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::load<'16>(move _14, move _16) -> bb4 (unwind: bb7);" ∧
  ops attach_busy 4 = some "_0 = move _8 == move _13; goto bb6;" ∧
  ops attach_busy 5 = some "_0 = const false; goto bb6;" ∧
  Requires attach_owner_bind_link 0 10 "attach::owner::prepare" 6 "attach::owner::uprobe_pid" ∧
  Requires attach_owner_bind_link 0 10 "attach::owner::prepare" 7 "attach::owner::wrong_pid" ∧
  Requires attach_owner_bind_link 0 71 "core::sync::atomic::store" 36 "core::slice::get" ∧
  Requires attach_owner_bind_link 0 71 "core::sync::atomic::store" 48 "core::iter::traits::iterator::Iterator::zip" ∧
  Requires attach_owner_bind_link 0 69 "core::sync::atomic::store" 66 "Switch" ∧
  Requires attach_owner_bind_link 68 108 "Return" 69 "core::sync::atomic::store" ∧
  Excludes attach_owner_bind_link 9 71 "core::sync::atomic::store" ∧
  ops attach_owner_bind_link 8 = some "if move _29 -> bb9 else -> bb10;" ∧
  ops attach_owner_bind_link 9 = some "_31 = Owner::Empty { _0: const 0i32 }; _0 = Result::Ok { _0: move _31 }; goto bb99;" ∧
  Excludes attach_owner_bind_link 81 71 "core::sync::atomic::store" ∧
  ops attach_owner_bind_link 39 = some "_111 = @discriminant(_102); switch move _111 -> 0isize: bb40, 1isize: bb81, otherwise: bb85;" ∧
  ops attach_owner_bind_link 81 = some "residual_112 = copy (_102 as variant ControlFlow::Break)._0; _113 = copy residual_112; _0 = impl_FromResidual_Result_for_Result::from_residual<Owner, i32, i32>[{built_in impl Sized for Owner}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _113) -> bb82 (unwind: bb110);" ∧
  ops attach_owner_bind_link 40 = some "val_114 = copy (_102 as variant ControlFlow::Continue)._0; slot = copy val_114; _118 = copy (*info).ty; _117 = cast<u32>(move _118); _116 = cast<u64>(move _117); _122 = copy (*info).id; _121 = cast<u32>(move _122); _120 = cast<u64>(move _121); _123 = cast<u32>(const 32i32); _124 = move _123 < const 64u32; assert assert(move _124 == true) (overflow) -> bb41 (unwind: bb110);" ∧
  ops attach_owner_bind_link 41 = some "_119 = move _120 wrap.<< const 32i32; fds = move _116 | move _119; _129 = copy backend_idx; _128 = impl_From_u8_for_u64::from(move _129) -> bb42 (unwind: bb110);" ∧
  ops attach_owner_bind_link 46 = some "_131 = move _132 wrap.<< const 7i32; _126 = move _127 | move _131; tag = move _126 | const 256u64; _140 = copy target_pid; _139 = cast<u32>(move _140); _138 = cast<u64>(move _139); _141 = cast<u32>(const 32i32); _142 = move _141 < const 64u32; assert assert(move _142 == true) (overflow) -> bb47 (unwind: bb110);" ∧
  ops attach_owner_bind_link 47 = some "_137 = move _138 wrap.<< const 32i32; _143 = copy tag; meta = move _137 | move _143; // Store fields before publishing `meta` with Release so readers acquire consistent metadata. _148 = &(*slot).link; _147 = unsize_cast<&'448 [Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]], 5usize>(move _148); _146 = iter<'452, Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]>[{built_in impl Sized for Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}](move _147) -> bb48 (unwind: bb110);" ∧
  ops attach_owner_bind_link 48 = some "_150 = copy fds; _151 = copy prog._0; _152 = copy ev._0; _153 = copy (*info).value; _154 = copy meta; _149 = [move _150, move _151, move _152, move _153, move _154]; _145 = core::iter::traits::iterator::Iterator::zip<Iter<'464, Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]>[{built_in impl Sized for Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}], [u64; 5usize]>[impl_Iterator_for_Iter<'464, Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]>[{built_in impl Sized for Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}], {built_in impl Sized for [u64; 5usize]}, {built_in impl Sized for Iter<'464, Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]>[{built_in impl Sized for Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}]}, impl_IntoIterator_for_array<u64, 5usize>[{built_in impl Sized for u64}]](move _146, move _149) -> bb49 (unwind: bb110);" ∧
  ops attach_owner_bind_link 52 = some "_159 = @discriminant(_156); switch move _159 -> 0isize: bb53, 1isize: bb71, otherwise: bb73;" ∧
  ops attach_owner_bind_link 71 = some "dst = copy (_156 as variant Option::Some)._0._0; val_161 = copy (_156 as variant Option::Some)._0._1; _163 = &(*dst); _164 = copy val_161; _165 = core::sync::atomic::Ordering::Release {  }; _162 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::store<'790>(move _163, move _164, move _165) -> bb72 (unwind: bb74);" ∧
  ops attach_owner_bind_link 72 = some "goto bb51;" ∧
  Requires attach_owner_bind_link 55 59 "core::slice::raw::from_raw_parts" 56 "core::ptr::dangling" ∧
  Requires attach_owner_bind_link 55 59 "core::slice::raw::from_raw_parts" 57 "core::option::map_or" ∧
  Requires attach_owner_bind_link 55 61 "Indirect" 59 "core::slice::raw::from_raw_parts" ∧
  Excludes attach_owner_bind_link 63 59 "core::slice::raw::from_raw_parts" ∧
  ops attach_owner_bind_link 55 = some "// Failed attach retains no callback. Success transfers ownership to the slot. _168 = copy is_dev; if move _168 -> bb56 else -> bb63;" ∧
  ops attach_owner_bind_link 56 = some "_172 = copy (*prog_ref).data; _174 = dangling<u8>[{built_in impl Sized for u8}]() -> bb57 (unwind: bb110);" ∧
  ops attach_owner_bind_link 57 = some "_173 = (move _174, const 0usize); _176 = &(*prog_ref); _175 = bpftime_runtime::attach::owner::bind_link::{closure} { _0: move _176 }; _171 = map_or<NonNull<u8>, (*const u8, usize), bpftime_runtime::attach::owner::bind_link::{closure}<'883, '884, '885>>[{built_in impl Sized for NonNull<u8>}, {built_in impl Sized for (*const u8, usize)}, {built_in impl Sized for bpftime_runtime::attach::owner::bind_link::{closure}<'883, '884, '885>}, {impl FnOnce<(NonNull<u8>,)> for bpftime_runtime::attach::owner::bind_link::{closure}<'_0, '_1, '_2>}<'883, '884, '885>, {built_in impl Destruct for bpftime_runtime::attach::owner::bind_link::{closure}<'883, '884, '885>}, {built_in impl Destruct for (*const u8, usize)}](move _172, move _173, move _175) -> bb58 (unwind: bb110);" ∧
  ops attach_owner_bind_link 58 = some "data_raw = copy _171._0; count = copy _171._1; _179 = copy data_raw; _178 = core::ptr::const_ptr::{*const T}::cast<u8, [u8; 8usize]>[{built_in impl Sized for [u8; 8usize]}](move _179) -> bb59 (unwind: bb110);" ∧
  ops attach_owner_bind_link 59 = some "_180 = copy count; code = from_raw_parts<'1012, [u8; 8usize]>[{built_in impl Sized for [u8; 8usize]}](move _178, move _180) -> bb60 (unwind: bb110);" ∧
  ops attach_owner_bind_link 61 = some "_184 = &(*_185) with_metadata(read _185.metadata); _187 = &(*code) with_metadata(read code.metadata); _188 = copy ty; _211 = vtable_lookup<method_attach_device>(read _181.metadata); _167 = (read _211)<'1031, '1032, '1033, '1034>(move _181, move _182, move _183, move _184, move _187, move _188) -> bb62 (unwind: bb110);" ∧
  ops attach_owner_bind_link 63 = some "_189 = &(*imp) with_metadata(read imp.metadata); _190 = &two-phase-mut (*guard); _192 = copy fd; _193 = copy (*ticket); _191 = Callback::Link { _0: move _192, _1: move _193 }; _194 = copy data; _195 = copy ty; _210 = vtable_lookup<method_attach>(read _189.metadata); _167 = (read _210)<'839, '840>(move _189, move _190, move _191, move _194, move _195) -> bb64 (unwind: bb110);" ∧
  ops attach_owner_bind_link 65 = some "_196 = bpftime_runtime::attach::owner::bind_link::{closure#1} {  }; rc_166 = core::result::{Result<T, E>[TraitClause0, TraitClause1]}::unwrap_or_else<i32, i32, bpftime_runtime::attach::owner::bind_link::{closure#1}<'971, '972>>[{built_in impl Sized for i32}, {built_in impl Sized for i32}, {built_in impl Sized for bpftime_runtime::attach::owner::bind_link::{closure#1}<'971, '972>}, {impl FnOnce<(i32,)> for bpftime_runtime::attach::owner::bind_link::{closure#1}<'_0, '_1>}<'971, '972>, {built_in impl Destruct for bpftime_runtime::attach::owner::bind_link::{closure#1}<'971, '972>}](move _167, move _196) -> bb66 (unwind: bb110);" ∧
  Excludes attach_owner_bind_link 67 69 "core::sync::atomic::store" ∧
  ops attach_owner_bind_link 66 = some "_198 = copy rc_166; _197 = move _198 >= const 0i32; if move _197 -> bb67 else -> bb68;" ∧
  ops attach_owner_bind_link 67 = some "_201 = &(*imp) with_metadata(read imp.metadata); _200 = unsize_cast<&'1020 (dyn Attach + '1021),  at []>(move _201); _202 = copy rc_166; _199 = Owner::Link { _0: move _200, _1: move _202 }; _0 = Result::Ok { _0: move _199 }; goto bb83;" ∧
  ops attach_owner_bind_link 68 = some "_205 = const 4usize; _206 = copy _205 < const 5usize; assert assert(move _206 == true) (bounds_check) -> bb69 (unwind: bb110);" ∧
  ops attach_owner_bind_link 69 = some "_204 = &(*slot).link[copy _205]; _207 = core::sync::atomic::Ordering::SeqCst {  }; _203 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::store<'1037>(move _204, const 0u64, move _207) -> bb70 (unwind: bb110);" ∧
  ops attach_owner_bind_link 70 = some "_208 = copy rc_166; _0 = Result::Err { _0: move _208 }; goto bb108;" ∧
  ops attach_owner_bind_link 108 = some "return;" ∧
  Requires attach_owner_bind_link_call_once 0 1 "Return" 0 "core::ptr::non_null::as_ptr" ∧
  ops attach_owner_bind_link_call_once 0 = some "ptr = noretag move tupled_args._0; _6 = copy ptr; _5 = core::ptr::non_null::{NonNull<T>}::as_ptr<u8>(move _6) -> bb1 (unwind: bb2);" ∧
  ops attach_owner_bind_link_call_once 1 = some "_4 = cast<*const u8>(move _5); _7 = copy (*_1._0).count; _0 = (move _4, move _7); return;" ∧
  Requires attach_detach 0 9 "core::sync::atomic::swap" 4 "attach::busy" ∧
  Requires attach_detach 0 10 "attach::busy" 9 "core::sync::atomic::swap" ∧
  Requires attach_detach 0 24 "attach::discard" 10 "attach::busy" ∧
  Requires attach_detach 0 24 "attach::discard" 19 "Switch" ∧
  Requires attach_detach 0 24 "attach::discard" 22 "core::ptr::non_null::new" ∧
  Excludes attach_detach 6 9 "core::sync::atomic::swap" ∧
  ops attach_detach 5 = some "if move _18 -> bb6 else -> bb8;" ∧
  ops attach_detach 6 = some "_0 = read bpftime_runtime::attach::BUSY; // Withdraw before the final reader check. A racing reader either // pins the old list or sees the new successor. goto bb7;" ∧
  Excludes attach_detach 20 24 "attach::discard" ∧
  ops attach_detach 20 = some "_42 = &(*slot); _43 = copy ptr; _44 = core::sync::atomic::Ordering::Release {  }; _41 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::store<'2487, Member>[{built_in impl Sized for Member}](move _42, move _43, move _44) -> bb21 (unwind: bb34);" ∧
  ops attach_detach 11 = some "if move _27 -> bb12 else -> bb13;" ∧
  ops sys_abi_EBUSY 0 = some "_0 = const 16i64; return;" ∧
  ops attach_BUSY 0 = some "_2 = read bpftime_runtime::sys::abi::EBUSY == const -9223372036854775808i64; assert assert(move _2 == false) (overflow_neg) -> bb1 (unwind: bb2);" ∧
  ops attach_BUSY 1 = some "_1 = wrap.-(read bpftime_runtime::sys::abi::EBUSY); _0 = cast<i32>(move _1); return;" ∧
  ops attach_detach 12 = some "rc = read bpftime_runtime::attach::BUSY; goto bb19;" ∧
  ops attach_detach 19 = some "_40 = copy rc; _39 = move _40 < const 0i32; if move _39 -> bb20 else -> bb22;" ∧
  Requires attach_detach 0 20 "core::sync::atomic::store" 9 "core::sync::atomic::swap" ∧
  Requires attach_detach 19 21 "Goto" 20 "core::sync::atomic::store" ∧
  Requires attach_detach 20 28 "Return" 21 "Goto" ∧
  Excludes attach_detach 22 20 "core::sync::atomic::store" ∧
  ops attach_detach 22 = some "_46 = copy ptr; _45 = core::ptr::non_null::{NonNull<T>}::new<Member>(move _46) -> bb23 (unwind: bb34);" ∧
  ops attach_detach 23 = some "_47 = @discriminant(_45); switch move _47 -> 1isize: bb24, otherwise: bb26;" ∧
  ops attach_detach 24 = some "member = copy (_45 as variant Option::Some)._0; _50 = copy member; _49 = bpftime_runtime::attach::discard<Member>[{built_in impl Sized for Member}](move _50) -> bb25 (unwind: bb34);" ∧
  ops attach_detach 8 = some "_21 = &(*slot); _23 = &(*mem)._0; _24 = core::sync::atomic::Ordering::Relaxed {  }; _22 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::load<'2476, Member>[{built_in impl Sized for Member}](move _23, move _24) -> bb9 (unwind: bb34);" ∧
  ops attach_detach 9 = some "_25 = core::sync::atomic::Ordering::SeqCst {  }; ptr = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::swap<'2480, Member>[{built_in impl Sized for Member}](move _21, move _22, move _25) -> bb10 (unwind: bb34);" ∧
  ops attach_detach 21 = some "goto bb27;" ∧
  ops attach_detach 27 = some "_0 = copy rc; conditional_drop[{built_in impl Destruct for T1}::drop_glue<'7008>] disarm -> bb28 (unwind: bb35);" ∧
  Requires attach_reclaim_states_call_mut 0 7 "attach::with" 1 "core::ptr::mut_ptr::is_null" ∧
  Requires attach_reclaim_states_call_mut 0 4 "Goto" 3 "attach::busy" ∧
  Requires attach_reclaim_states_call_mut 3 7 "attach::with" 4 "Goto" ∧
  ops attach_reclaim_states_call_mut 2 = some "if move _6 -> bb3 else -> bb5;" ∧
  ops attach_reclaim_states_call_mut 3 = some "_11 = &(*node).calls._1; _10 = bpftime_runtime::attach::{ExecutionCount}::busy<'25>(move _11) -> bb4 (unwind: bb12);" ∧
  Excludes attach_reclaim_states_call_mut 9 7 "attach::with" ∧
  ops attach_reclaim_states_call_mut 9 = some "_13 = read bpftime_runtime::attach::BUSY; goto bb10;" ∧
  ops attach_reclaim_states_call_mut 4 = some "ok = ~(move _10); goto bb6;" ∧
  ops attach_reclaim_states_call_mut 5 = some "ok = const false; goto bb6;" ∧
  ops attach_reclaim_states_call_mut 6 = some "_12 = copy rc; _14 = copy ok; if move _14 -> bb7 else -> bb9;" ∧
  Requires attach_reclaim 0 1 "Return" 0 "attach::unlink_empty" ∧
  ops attach_reclaim 0 = some "_4 = &(*self); _5 = bpftime_runtime::attach::{Points<T>[TraitClause0]}::reclaim::{closure} {  }; _3 = unlink_empty<'70, T, bpftime_runtime::attach::{Points<T>[TraitClause0]}::reclaim::{closure}<'34, '35, T>[TraitClause0, TraitClause1]>[TraitClause0, TraitClause1, {built_in impl Sized for bpftime_runtime::attach::{Points<T>[TraitClause0]}::reclaim::{closure}<'34, '35, T>[TraitClause0, TraitClause1]}, {impl FnMut<(NonNull<Target<T>[TraitClause0]>,)> for bpftime_runtime::attach::{Points<T>[TraitClause0]}::reclaim::{closure}<'_0, '_1, T>[TraitClause0, TraitClause1]}<'34, '35, T>[TraitClause0, TraitClause1]](move _4, move _5) -> bb1 (unwind: bb2);" ∧
  Requires attach_unlink_empty 0 10 "Indirect" 4 "core::ptr::mut_ptr::is_null" ∧
  Requires attach_unlink_empty 0 10 "Indirect" 7 "core::sync::atomic::swap" ∧
  Requires attach_unlink_empty 0 10 "Indirect" 8 "core::ptr::non_null::new" ∧
  ops attach_unlink_empty 3 = some "node = copy (_4 as variant Option::Some)._0; _10 = &(*node).calls._0; _11 = core::sync::atomic::Ordering::Acquire {  }; _9 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::load<'43, Member>[{built_in impl Sized for Member}](move _10, move _11) -> bb4 (unwind: bb17);" ∧
  ops attach_unlink_empty 4 = some "_8 = core::ptr::mut_ptr::{*mut T}::is_null<Member>(move _9) -> bb5 (unwind: bb17);" ∧
  ops attach_unlink_empty 5 = some "if move _8 -> bb6 else -> bb13;" ∧
  ops attach_unlink_empty 6 = some "_16 = &(*slot); _18 = &(*node).next; _19 = core::sync::atomic::Ordering::Relaxed {  }; _17 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::load<'47, Target<T>[TraitClause0]>[{built_in impl Sized for Target<T>[TraitClause0]}](move _18, move _19) -> bb7 (unwind: bb17);" ∧
  ops attach_unlink_empty 7 = some "_20 = core::sync::atomic::Ordering::Relaxed {  }; _15 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::swap<'51, Target<T>[TraitClause0]>[{built_in impl Sized for Target<T>[TraitClause0]}](move _16, move _17, move _20) -> bb8 (unwind: bb17);" ∧
  ops attach_unlink_empty 8 = some "_14 = core::ptr::non_null::{NonNull<T>}::new<Target<T>[TraitClause0]>(move _15) -> bb9 (unwind: bb17);" ∧
  ops attach_unlink_empty 9 = some "_21 = @discriminant(_14); switch move _21 -> 1isize: bb10, otherwise: bb12;" ∧
  ops attach_unlink_empty 10 = some "target = copy (_14 as variant Option::Some)._0; _24 = &mut on_drop; _26 = copy target; _25 = (move _26,); _23 = TraitClause3::call_mut<'53>(move _24, move _25) -> bb11 (unwind: bb17);" ∧
  Requires attach_reclaim_call_mut 0 1 "Return" 0 "attach::discard" ∧
  Requires attach_owner_reset 0 47 "core::iter::traits::iterator::Iterator::for_each" 32 "attach::busy" ∧
  Requires attach_owner_reset 0 51 "core::iter::traits::iterator::Iterator::for_each" 32 "attach::busy" ∧
  Requires attach_owner_reset 0 56 "sys::linux::munmap" 32 "attach::busy" ∧
  Requires attach_owner_reset 0 56 "sys::linux::munmap" 51 "core::iter::traits::iterator::Iterator::for_each" ∧
  Requires attach_owner_reset 53 58 "Goto" 56 "sys::linux::munmap" ∧
  Excludes attach_owner_reset 34 47 "core::iter::traits::iterator::Iterator::for_each" ∧
  Excludes attach_owner_reset 34 51 "core::iter::traits::iterator::Iterator::for_each" ∧
  Excludes attach_owner_reset 34 56 "sys::linux::munmap" ∧
  ops attach_owner_reset 32 = some "_73 = &CTX; _72 = &(*_73).readers; _71 = bpftime_runtime::attach::{ExecutionCount}::busy<'377>(move _72) -> bb33 (unwind: bb60);" ∧
  ops attach_owner_reset 33 = some "if move _71 -> bb34 else -> bb40;" ∧
  ops attach_owner_reset 34 = some "_76 = &BACKEND_LEN; _75 = &(*_76); _78 = &backends; _77 = impl_ExactSizeIterator_for_Map::len<'9783, &'4658 (dyn Attach + '4659), Iter<'4660, Bss<MaybeUninit<&'4757 (dyn Attach + '4662)>[{built_in impl Sized for &'4757 (dyn Attach + '4668)}]>[{built_in impl Sized for MaybeUninit<&'4757 (dyn Attach + '4686)>[{built_in impl Sized for &'4757 (dyn Attach + '4692)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'4757 (dyn Attach + '4758)>[{built_in impl Sized for &'4757 (dyn Attach + '4764)}]>[{built_in impl Sized for MaybeUninit<&'4757 (dyn Attach + '4782)>[{built_in impl Sized for &'4757 (dyn Attach + '4788)}]}]}], bpftime_runtime::attach::owner::{Context}::backends::{closure}<'4789, '4790, '4791, '4792, '4793>>[{built_in impl Sized for Iter<'4660, Bss<MaybeUninit<&'4757 (dyn Attach + '5054)>[{built_in impl Sized for &'4757 (dyn Attach + '5060)}]>[{built_in impl Sized for MaybeUninit<&'4757 (dyn Attach + '5078)>[{built_in impl Sized for &'4757 (dyn Attach + '5084)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'4757 (dyn Attach + '5150)>[{built_in impl Sized for &'4757 (dyn Attach + '5156)}]>[{built_in impl Sized for MaybeUninit<&'4757 (dyn Attach + '5174)>[{built_in impl Sized for &'4757 (dyn Attach + '5180)}]}]}]}, {built_in impl Sized for bpftime_runtime::attach::owner::{Context}::backends::{closure}<'4789, '4790, '4791, '4792, '4793>}, impl_ExactSizeIterator_for_Iter<'4660, Bss<MaybeUninit<&'4757 (dyn Attach + '5198)>[{built_in impl Sized for &'4757 (dyn Attach + '5204)}]>[{built_in impl Sized for MaybeUninit<&'4757 (dyn Attach + '5222)>[{built_in impl Sized for &'4757 (dyn Attach + '5228)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'4757 (dyn Attach + '5294)>[{built_in impl Sized for &'4757 (dyn Attach + '5300)}]>[{built_in impl Sized for MaybeUninit<&'4757 (dyn Attach + '5318)>[{built_in impl Sized for &'4757 (dyn Attach + '5324)}]}]}], {impl FnMut<(&'_0 Bss<MaybeUninit<&'_1 (dyn Attach + '_2)>[{built_in impl Sized for &'_1 (dyn Attach + '_2)}]>[{built_in impl Sized for MaybeUninit<&'_1 (dyn Attach + '_2)>[{built_in impl Sized for &'_1 (dyn Attach + '_2)}]}],)> for bpftime_runtime::attach::owner::{Context}::backends::{closure}<'_0, '_1, '_2, '_3, '_4>}<'4789, '4790, '4791, '4792, '4793>, {built_in impl Sized for &'4658 (dyn Attach + '5502)}](move _78) -> bb35 (unwind: bb60);" ∧
  ops attach_owner_reset 38 = some "_0 = read bpftime_runtime::attach::BUSY; // Detach drains patched kernels before releasing their mailbox. goto bb39;" ∧
  ops attach_owner_reset 46 = some "_96 = copy stale; if move _96 -> bb49 else -> bb47;" ∧
  ops attach_owner_reset 47 = some "_98 = move backends; _100 = &uniq (*guard); _101 = &close; _99 = bpftime_runtime::attach::owner::reset::{closure#2} { _0: move _100, _1: move _101 }; _97 = core::iter::traits::iterator::Iterator::for_each<core::iter::adapters::map::Map<Iter<'14149, Bss<MaybeUninit<&'14246 (dyn Attach + '14151)>[{built_in impl Sized for &'14246 (dyn Attach + '14157)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14175)>[{built_in impl Sized for &'14246 (dyn Attach + '14181)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'14246 (dyn Attach + '14247)>[{built_in impl Sized for &'14246 (dyn Attach + '14253)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14271)>[{built_in impl Sized for &'14246 (dyn Attach + '14277)}]}]}], bpftime_runtime::attach::owner::{Context}::backends::{closure}<'14149, '14246, '14280, '14281, '14282>>[{built_in impl Sized for Iter<'14149, Bss<MaybeUninit<&'14246 (dyn Attach + '14151)>[{built_in impl Sized for &'14246 (dyn Attach + '14157)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14175)>[{built_in impl Sized for &'14246 (dyn Attach + '14181)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'14246 (dyn Attach + '14247)>[{built_in impl Sized for &'14246 (dyn Attach + '14253)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14271)>[{built_in impl Sized for &'14246 (dyn Attach + '14277)}]}]}]}, {built_in impl Sized for bpftime_runtime::attach::owner::{Context}::backends::{closure}<'14149, '14246, '14280, '14281, '14282>}], bpftime_runtime::attach::owner::reset::{closure#2}<'14142, '14147, '14144, '14145, '14146>>[impl_Iterator_for_Map<&'14147 (dyn Attach + '14148), Iter<'14149, Bss<MaybeUninit<&'14246 (dyn Attach + '14151)>[{built_in impl Sized for &'14246 (dyn Attach + '14157)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14175)>[{built_in impl Sized for &'14246 (dyn Attach + '14181)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'14246 (dyn Attach + '14247)>[{built_in impl Sized for &'14246 (dyn Attach + '14253)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14271)>[{built_in impl Sized for &'14246 (dyn Attach + '14277)}]}]}], bpftime_runtime::attach::owner::{Context}::backends::{closure}<'14149, '14246, '14280, '14281, '14282>>[{built_in impl Sized for Iter<'14149, Bss<MaybeUninit<&'14246 (dyn Attach + '14151)>[{built_in impl Sized for &'14246 (dyn Attach + '14157)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14175)>[{built_in impl Sized for &'14246 (dyn Attach + '14181)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'14246 (dyn Attach + '14247)>[{built_in impl Sized for &'14246 (dyn Attach + '14253)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14271)>[{built_in impl Sized for &'14246 (dyn Attach + '14277)}]}]}]}, {built_in impl Sized for bpftime_runtime::attach::owner::{Context}::backends::{closure}<'14149, '14246, '14280, '14281, '14282>}, impl_Iterator_for_Iter<'14149, Bss<MaybeUninit<&'14246 (dyn Attach + '14687)>[{built_in impl Sized for &'14246 (dyn Attach + '14693)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14711)>[{built_in impl Sized for &'14246 (dyn Attach + '14717)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'14246 (dyn Attach + '14783)>[{built_in impl Sized for &'14246 (dyn Attach + '14789)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14807)>[{built_in impl Sized for &'14246 (dyn Attach + '14813)}]}]}], {impl FnMut<(&'_0 Bss<MaybeUninit<&'_1 (dyn Attach + '_2)>[{built_in impl Sized for &'_1 (dyn Attach + '_2)}]>[{built_in impl Sized for MaybeUninit<&'_1 (dyn Attach + '_2)>[{built_in impl Sized for &'_1 (dyn Attach + '_2)}]}],)> for bpftime_runtime::attach::owner::{Context}::backends::{closure}<'_0, '_1, '_2, '_3, '_4>}<'14149, '14246, '14280, '14281, '14282>, {built_in impl Sized for &'14147 (dyn Attach + '14148)}], {built_in impl Sized for bpftime_runtime::attach::owner::reset::{closure#2}<'14142, '14147, '14144, '14145, '14146>}, {built_in impl Sized for core::iter::adapters::map::Map<Iter<'14149, Bss<MaybeUninit<&'14246 (dyn Attach + '14151)>[{built_in impl Sized for &'14246 (dyn Attach + '14157)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14175)>[{built_in impl Sized for &'14246 (dyn Attach + '14181)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'14246 (dyn Attach + '14247)>[{built_in impl Sized for &'14246 (dyn Attach + '14253)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14271)>[{built_in impl Sized for &'14246 (dyn Attach + '14277)}]}]}], bpftime_runtime::attach::owner::{Context}::backends::{closure}<'14149, '14246, '14280, '14281, '14282>>[{built_in impl Sized for Iter<'14149, Bss<MaybeUninit<&'14246 (dyn Attach + '14151)>[{built_in impl Sized for &'14246 (dyn Attach + '14157)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14175)>[{built_in impl Sized for &'14246 (dyn Attach + '14181)}]}]>[{built_in impl Sized for Bss<MaybeUninit<&'14246 (dyn Attach + '14247)>[{built_in impl Sized for &'14246 (dyn Attach + '14253)}]>[{built_in impl Sized for MaybeUninit<&'14246 (dyn Attach + '14271)>[{built_in impl Sized for &'14246 (dyn Attach + '14277)}]}]}]}, {built_in impl Sized for bpftime_runtime::attach::owner::{Context}::backends::{closure}<'14149, '14246, '14280, '14281, '14282>}]}, {impl FnMut<(&'_1 (dyn Attach + '_2),)> for bpftime_runtime::attach::owner::reset::{closure#2}<'_0, '_1, '_2, '_3, '_4>}<'14142, '14147, '14144, '14145, '14146>](move _98, move _99) -> bb48 (unwind: bb59);" ∧
  ops attach_owner_reset 51 = some "_102 = core::iter::traits::iterator::Iterator::for_each<Filter<Iter<'36024, bpftime_runtime::attach::owner::Slot>[{built_in impl Sized for bpftime_runtime::attach::owner::Slot}], bpftime_runtime::attach::owner::reset::{closure#1}<'36027>>[{built_in impl Sized for Iter<'36024, bpftime_runtime::attach::owner::Slot>[{built_in impl Sized for bpftime_runtime::attach::owner::Slot}]}, {built_in impl Sized for bpftime_runtime::attach::owner::reset::{closure#1}<'36027>}], for<'_0_1> bpftime_runtime::attach::owner::{bpftime_runtime::attach::owner::Slot}::clear<'_0_1>>[impl_Iterator_for_Filter<Iter<'36024, bpftime_runtime::attach::owner::Slot>[{built_in impl Sized for bpftime_runtime::attach::owner::Slot}], bpftime_runtime::attach::owner::reset::{closure#1}<'36027>>[{built_in impl Sized for bpftime_runtime::attach::owner::reset::{closure#1}<'36027>}, impl_Iterator_for_Iter<'36024, bpftime_runtime::attach::owner::Slot>[{built_in impl Sized for bpftime_runtime::attach::owner::Slot}], for<'_0_2> {impl FnMut<(&'_1 &'_2 bpftime_runtime::attach::owner::Slot,)> for bpftime_runtime::attach::owner::reset::{closure#1}<'_0>}<'36027, '36036, '36024>, {built_in impl Sized for Iter<'36024, bpftime_runtime::attach::owner::Slot>[{built_in impl Sized for bpftime_runtime::attach::owner::Slot}]}], {built_in impl Sized for for<'_0_2> bpftime_runtime::attach::owner::{bpftime_runtime::attach::owner::Slot}::clear<'_0_2>}, {built_in impl Sized for Filter<Iter<'36024, bpftime_runtime::attach::owner::Slot>[{built_in impl Sized for bpftime_runtime::attach::owner::Slot}], bpftime_runtime::attach::owner::reset::{closure#1}<'36027>>[{built_in impl Sized for Iter<'36024, bpftime_runtime::attach::owner::Slot>[{built_in impl Sized for bpftime_runtime::attach::owner::Slot}]}, {built_in impl Sized for bpftime_runtime::attach::owner::reset::{closure#1}<'36027>}]}, {impl FnMut<(&'_0 bpftime_runtime::attach::owner::Slot,)> for for<'_0_1> bpftime_runtime::attach::owner::{bpftime_runtime::attach::owner::Slot}::clear<'_0_1>}<'36024>](move _103, const bpftime_runtime::attach::owner::{bpftime_runtime::attach::owner::Slot}::clear<'36234>) -> bb52 (unwind: bb60);" ∧
  ops attach_owner_reset 52 = some "_107 = copy unmap; if move _107 -> bb53 else -> bb58;" ∧
  ops attach_owner_reset 56 = some "_108 = munmap(move _109, move _114) -> bb57 (unwind: bb60);" ∧
  Requires attach_owner_clear 0 4 "core::cell::replace" 1 "core::sync::atomic::store" ∧
  Requires attach_owner_clear 0 4 "core::cell::replace" 3 "core::cell::set" ∧
  ops attach_owner_clear 0 = some "_4 = const 4usize; _5 = copy _4 < const 5usize; assert assert(move _5 == true) (bounds_check) -> bb1 (unwind: bb15);" ∧
  ops attach_owner_clear 1 = some "_3 = &(*self).link[copy _4]; _6 = core::sync::atomic::Ordering::SeqCst {  }; _2 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::store<'19>(move _3, const 0u64, move _6) -> bb2 (unwind: bb15);" ∧
  ops attach_owner_clear 3 = some "// Detach or backend destruction has quiesced links. Programs // are unpublished and all readers have drained before reclamation. _11 = &(*self).reported; _10 = set<'26, i32>[{built_in impl Sized for i32}, {built_in impl Destruct for i32}](move _11, const 0i32) -> bb4 (unwind: bb15);"

theorem teardownOrder : TeardownOrder :=
  ⟨requires_of_cut [0] [1, 2, 3, 5, 6, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67] [1, 2, 3, 5, 6, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67] [1, 2, 3, 5, 6, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67] [1, 2, 3, 5, 6, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32, 33] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 52, 53, 54, 62, 63, 64, 65, 66, 67] [1, 2, 3, 5, 6, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 38, 39, 40, 42, 43, 44, 47, 48, 49, 50, 55, 56, 57] (by decide +kernel),
   excludes_walk [24, 53, 54, 66] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   excludes_walk [51, 52, 53, 54, 66] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 118, 119, 120] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 45, 46, 47, 48, 49, 50, 55, 56, 59, 60, 75, 76, 80, 81, 82, 83, 84] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 113, 114, 115, 116, 117, 118, 119, 120] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 45, 46, 47, 48, 49, 50, 55, 56, 59, 60, 75, 76, 80, 81, 82, 83, 84] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 45, 46, 47, 48, 49, 50, 55, 56, 59, 60, 75, 76, 80, 81, 82, 83, 84] (by decide +kernel),
   requires_of_cut [14, 15, 16, 17, 18, 19, 20, 21, 22, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 79, 101, 102, 103, 107, 115, 116, 118, 119, 120] [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 47, 48, 49, 50, 55, 56, 59, 60, 75, 76, 80, 81, 82, 83, 84] (by decide +kernel),
   excludes_walk [77, 78, 79, 102, 103, 107, 115, 116, 118, 119, 120] (by decide +kernel),
   requires_of_cut [77, 78, 79, 102, 103, 118, 119, 120] [78, 79, 107, 115] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 2] (by decide +kernel),
   rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 3] [1] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110] [1, 2, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110] [1, 2, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 84, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110] [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 29, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110] [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 29, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110] [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26, 27, 29, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 63, 64, 65, 66, 68] (by decide +kernel),
   requires_of_cut [68, 69, 110] [69, 70] (by decide +kernel),
   excludes_walk [9, 99, 107, 108] (by decide +kernel),
   rfl, rfl,
   excludes_walk [81, 82, 83, 84, 88, 89, 94, 98, 99, 107, 108, 110] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [55, 56, 63, 64, 65, 66, 67, 68, 69, 70, 83, 84, 88, 89, 94, 98, 99, 107, 108, 110] [56, 57, 58] (by decide +kernel),
   requires_of_cut [55, 56, 57, 63, 64, 65, 66, 67, 68, 69, 70, 83, 84, 88, 89, 94, 98, 99, 107, 108, 110] [56, 57, 58] (by decide +kernel),
   requires_of_cut [55, 56, 57, 58, 59, 63, 64, 65, 66, 67, 68, 69, 70, 83, 84, 88, 89, 94, 98, 99, 107, 108, 110] [56, 57, 58, 59, 60] (by decide +kernel),
   excludes_walk [63, 64, 65, 66, 67, 68, 69, 70, 83, 84, 88, 89, 94, 98, 99, 107, 108, 110] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   excludes_walk [67, 83, 84, 88, 89, 94, 98, 99, 107, 108] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 7, 28, 32, 33, 34, 35, 36] [1, 2, 4, 5, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 28, 32, 33, 34, 35, 36] [1, 2, 4, 5, 8, 9] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 28, 32, 33, 34, 35, 36] [1, 2, 4, 5, 8, 9, 10, 11, 12, 19, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 28, 29, 30, 31, 32, 33, 34, 35, 36] [1, 2, 4, 5, 8, 9, 10, 11, 12, 19, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36] [1, 2, 4, 5, 8, 9, 10, 11, 12, 19, 22, 23] (by decide +kernel),
   excludes_walk [6, 7, 28, 35] (by decide +kernel),
   rfl, rfl,
   excludes_walk [20, 21, 27, 28, 34, 35, 36] (by decide +kernel),
   rfl, rfl,
   rfl, rfl, rfl,
   rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 28, 32, 33, 34, 35, 36] [1, 2, 4, 5, 8, 9, 10, 11, 12, 19] (by decide +kernel),
   requires_of_cut [19, 20, 22, 23, 24, 25, 26, 27, 28, 34, 35, 36] [20] (by decide +kernel),
   requires_of_cut [20, 21, 34, 35, 36] [21, 27] (by decide +kernel),
   excludes_walk [22, 23, 24, 25, 26, 27, 28, 34, 35, 36] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   rfl,
   requires_of_cut [0, 1, 12] [1, 2, 5, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12] [1, 2, 3] (by decide +kernel),
   requires_of_cut [3, 4, 12] [4, 6] (by decide +kernel),
   rfl, rfl,
   excludes_walk [9, 10, 11, 12] (by decide +kernel),
   rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   requires_of_cut [0, 1, 2, 3, 4, 15, 16, 17, 18, 19] [1, 2, 3, 4, 5, 6, 7, 8, 9] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 18, 19] [1, 2, 3, 4, 5, 6, 7, 8, 9] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18, 19] [1, 2, 3, 4, 5, 6, 7, 8, 9] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 39, 60, 61, 62, 63, 64, 65, 66, 67, 68] [1, 4, 5, 6, 7, 8, 10, 13, 19, 20, 22, 23, 26, 29, 32, 33, 40, 43, 46] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 39, 60, 61, 62, 63, 64, 65, 66, 67, 68] [1, 4, 5, 6, 7, 8, 10, 13, 19, 20, 22, 23, 26, 29, 32, 33, 40, 43, 46, 49, 50] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 39, 60, 61, 62, 63, 64, 65, 66, 67, 68] [1, 4, 5, 6, 7, 8, 10, 13, 19, 20, 22, 23, 26, 29, 32, 33, 40, 43, 46, 49, 50, 51, 52, 53, 54, 55] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68] [1, 4, 5, 6, 7, 8, 10, 13, 19, 20, 22, 23, 26, 29, 32, 33, 40, 43, 46, 49, 50, 51, 52, 53, 54, 55] (by decide +kernel),
   requires_of_cut [53, 54, 55, 56, 60, 68] [54, 55, 56, 57] (by decide +kernel),
   excludes_walk [34, 35, 36, 37, 38, 39, 60, 64, 65, 68] (by decide +kernel),
   excludes_walk [34, 35, 36, 37, 38, 39, 60, 64, 65, 68] (by decide +kernel),
   excludes_walk [34, 35, 36, 37, 38, 39, 60, 64, 65, 68] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 15] [1, 2, 3] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 15] [1, 2, 3] (by decide +kernel),
   rfl, rfl, rfl⟩

def AllocationOrder : Prop :=
  Requires shm_segment_allocate 0 7 "shm::lock::acquire_with_retries" 0 "core::num::is_power_of_two" ∧
  Requires shm_segment_allocate 0 7 "shm::lock::acquire_with_retries" 2 "Switch" ∧
  Requires shm_segment_allocate 0 7 "shm::lock::acquire_with_retries" 4 "Switch" ∧
  Requires shm_segment_allocate 0 16 "core::sync::atomic::load" 7 "shm::lock::acquire_with_retries" ∧
  Requires shm_segment_allocate 0 26 "core::intrinsics::add_with_overflow" 17 "Switch" ∧
  Requires shm_segment_allocate 0 26 "core::intrinsics::add_with_overflow" 19 "Switch" ∧
  Requires shm_segment_allocate 0 26 "core::intrinsics::add_with_overflow" 21 "core::intrinsics::sub_with_overflow" ∧
  Requires shm_segment_allocate 0 26 "core::intrinsics::add_with_overflow" 23 "Switch" ∧
  Requires shm_segment_allocate 0 44 "Switch" 26 "core::intrinsics::add_with_overflow" ∧
  Requires shm_segment_allocate 0 62 "core::sync::atomic::store" 44 "Switch" ∧
  Requires shm_segment_allocate 45 62 "core::sync::atomic::store" 50 "core::sync::atomic::store" ∧
  Requires shm_segment_allocate 0 68 "core::sync::atomic::store" 62 "core::sync::atomic::store" ∧
  Requires shm_segment_allocate 0 69 "core::mem::drop" 68 "core::sync::atomic::store" ∧
  Requires shm_segment_allocate 0 70 "sys::shm::arena_slice" 69 "core::mem::drop" ∧
  Requires shm_segment_allocate 0 73 "sys::atomic::clear" 69 "core::mem::drop" ∧
  Requires shm_segment_allocate 0 73 "sys::atomic::clear" 70 "sys::shm::arena_slice" ∧
  Requires shm_segment_allocate 0 73 "sys::atomic::clear" 72 "Switch" ∧
  Requires shm_segment_allocate 0 74 "Goto" 73 "sys::atomic::clear" ∧
  Excludes shm_segment_allocate 75 73 "sys::atomic::clear" ∧
  Excludes shm_segment_allocate 119 7 "shm::lock::acquire_with_retries" ∧
  ops shm_segment_allocate 119 = some "goto bb120;" ∧
  Excludes shm_segment_allocate 3 7 "shm::lock::acquire_with_retries" ∧
  ops shm_segment_allocate 3 = some "goto bb120;" ∧
  Excludes shm_segment_allocate 5 7 "shm::lock::acquire_with_retries" ∧
  ops shm_segment_allocate 5 = some "goto bb120;" ∧
  Excludes shm_segment_allocate 18 44 "Switch" ∧
  ops shm_segment_allocate 18 = some "goto bb25;" ∧
  Excludes shm_segment_allocate 20 44 "Switch" ∧
  ops shm_segment_allocate 20 = some "goto bb25;" ∧
  Excludes shm_segment_allocate 24 44 "Switch" ∧
  ops shm_segment_allocate 24 = some "goto bb25;" ∧
  Excludes shm_segment_allocate 53 62 "core::sync::atomic::store" ∧
  ops shm_segment_allocate 47 = some "_97 = @discriminant(_93); switch move _97 -> 0isize: bb48, 1isize: bb53, otherwise: bb55;" ∧
  ops shm_segment_allocate 53 = some "residual_98 = copy (_93 as variant ControlFlow::Break)._0; _99 = copy residual_98; _0 = impl_FromResidual_Option_for_Option::from_residual<usize>[{built_in impl Sized for usize}](move _99) -> bb54 (unwind: bb106);" ∧
  Excludes shm_segment_allocate 56 50 "core::sync::atomic::store" ∧
  ops shm_segment_allocate 56 = some "goto bb57;" ∧
  ops shm_segment_allocate 1 = some "if move _5 -> bb2 else -> bb119;" ∧
  ops shm_segment_allocate 2 = some "_8 = copy align; _9 = copy size; _7 = move _8 > move _9; if move _7 -> bb3 else -> bb4;" ∧
  ops shm_segment_allocate 4 = some "_11 = copy bytes; _10 = move _11 == const 0usize; if move _10 -> bb5 else -> bb6;" ∧
  ops shm_segment_allocate 7 = some "_16 = &(*_17).lock; _15 = acquire_with_retries<'135>(move _16, read MAX_TRYLOCK_ATTEMPTS) -> bb8 (unwind: bb123);" ∧
  ops shm_segment_allocate 17 = some "value = cast<usize>(move _34); _38 = copy value; _39 = ~(const 1usize); span = move _38 & move _39; _41 = copy span; _40 = move _41 < const 8usize; if move _40 -> bb18 else -> bb19;" ∧
  ops shm_segment_allocate 19 = some "_44 = copy span; _43 = move _44 & const 7usize; _42 = move _43 != const 0usize; if move _42 -> bb20 else -> bb21;" ∧
  ops shm_segment_allocate 21 = some "_46 = copy span; _48 = copy size; _49 = copy end; _50 = sub_with_overflow<usize>[{built_in impl Sized for usize}, impl_Copy_for_usize](copy _48, copy _49) -> bb22 (unwind: bb103);" ∧
  ops shm_segment_allocate 23 = some "_47 = move _50._0; _45 = move _46 > move _47; if move _45 -> bb24 else -> bb26;" ∧
  ops shm_segment_allocate 44 = some "_88 = copy tail; _89 = copy end; _87 = move _88 < move _89; if move _87 -> bb45 else -> bb56;" ∧
  ops shm_segment_allocate 45 = some "_95 = &(*self); _96 = copy tail; _94 = bpftime_runtime::sys::shm::{Region<H, S, Q>[TraitClause0, TraitClause1, TraitClause2]}::word<'327, Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}](move _95, move _96) -> bb46 (unwind: bb106);" ∧
  ops shm_segment_allocate 50 = some "_102 = move _105._0; _101 = cast<u64>(move _102); _106 = core::sync::atomic::Ordering::Release {  }; _90 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::store<'377>(move _91, move _101, move _106) -> bb51 (unwind: bb106);" ∧
  ops shm_segment_allocate 57 = some "_112 = &(*self); _113 = copy start; _111 = bpftime_runtime::sys::shm::{Region<H, S, Q>[TraitClause0, TraitClause1, TraitClause2]}::word<'350, Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}](move _112, move _113) -> bb58 (unwind: bb106);" ∧
  ops shm_segment_allocate 62 = some "_120 = move _123._0; _119 = move _120 | const 1usize; _118 = cast<u64>(move _119); _124 = core::sync::atomic::Ordering::Release {  }; _107 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::store<'395>(move _108, move _118, move _124) -> bb63 (unwind: bb106);" ∧
  ops shm_segment_allocate 69 = some "_142 = move guard; _141 = core::mem::drop<ShmLockGuard<'440>>[{built_in impl Sized for ShmLockGuard<'440>}, impl_Destruct_for_ShmLockGuard<'440>](move _142) -> bb70 (unwind: bb78);" ∧
  ops shm_segment_allocate 70 = some "_147 = &(*self); _148 = copy off; _149 = copy bytes; _146 = arena_slice<'468, Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}](move _147, move _148, move _149) -> bb71 (unwind: bb106);" ∧
  ops shm_segment_allocate 71 = some "_145 = impl_Try_for_Option::branch<ShmSlice<'477>>[{built_in impl Sized for ShmSlice<'477>}](move _146) -> bb72 (unwind: bb106);" ∧
  ops shm_segment_allocate 72 = some "_150 = @discriminant(_145); switch move _150 -> 0isize: bb73, 1isize: bb75, otherwise: bb77;" ∧
  ops shm_segment_allocate 73 = some "val_153 = copy (_145 as variant ControlFlow::Continue)._0; _144 = copy val_153; _143 = bpftime_runtime::sys::atomic::{ShmSlice<'a>}::clear<'501>(move _144) -> bb74 (unwind: bb106);" ∧
  ops shm_segment_allocate 74 = some "_154 = copy off; _0 = Option::Some { _0: move _154 }; goto bb94;" ∧
  ops shm_segment_allocate 75 = some "residual_151 = copy (_145 as variant ControlFlow::Break)._0; _152 = copy residual_151; _0 = impl_FromResidual_Option_for_Option::from_residual<usize>[{built_in impl Sized for usize}](move _152) -> bb76 (unwind: bb106);" ∧
  Requires sys_shm_arena_slice 0 2 "sys::shm::span" 0 "Switch" ∧
  Requires sys_shm_arena_slice 0 6 "sys::atomic::new" 2 "sys::shm::span" ∧
  Requires sys_shm_arena_slice 0 6 "sys::atomic::new" 4 "Switch" ∧
  Excludes sys_shm_arena_slice 1 2 "sys::shm::span" ∧
  Excludes sys_shm_arena_slice 8 6 "sys::atomic::new" ∧
  ops sys_shm_arena_slice 0 = some "_5 = copy off; _6 = copy (*self).arena.start; _4 = move _5 < move _6; if move _4 -> bb1 else -> bb2;" ∧
  ops sys_shm_arena_slice 1 = some "_0 = Option::None {  }; goto bb10;" ∧
  ops sys_shm_arena_slice 2 = some "_10 = copy (*self).region.ptr; _11 = copy (*self).region.len; _12 = copy off; _13 = copy len; _9 = bpftime_runtime::sys::shm::span<u8>[{built_in impl Sized for u8}](move _10, move _11, move _12, move _13) -> bb3 (unwind: bb12);" ∧
  ops sys_shm_arena_slice 4 = some "_14 = @discriminant(_8); switch move _14 -> 0isize: bb5, 1isize: bb8, otherwise: bb11;" ∧
  ops sys_shm_arena_slice 5 = some "val = copy (_8 as variant ControlFlow::Continue)._0; ptr = copy val; _21 = copy ptr; _20 = core::ptr::non_null::{NonNull<T>}::as_ptr<u8>(move _21) -> bb6 (unwind: bb12);" ∧
  ops sys_shm_arena_slice 6 = some "_19 = cast<*const u8>(move _20); _22 = copy len; _18 = bpftime_runtime::sys::atomic::{ShmSlice<'a>}::new<'0>(move _19, move _22) -> bb7 (unwind: bb12);" ∧
  Requires sys_atomic_clear 0 1 "Return" 0 "sys::atomic::store_bytes" ∧
  ops sys_atomic_clear 0 = some "_3 = &(*self._0) with_metadata(read self._0.metadata); _4 = Option::None {  }; _2 = store_bytes<'30, '31>(move _3, move _4) -> bb1 (unwind: bb2);" ∧
  Requires sys_atomic_store_bytes 0 17 "core::sync::atomic::store" 16 "core::option::map_or" ∧
  Requires sys_atomic_store_bytes 0 39 "core::sync::atomic::store" 38 "core::option::map_or" ∧
  Requires sys_atomic_store_bytes 0 61 "core::sync::atomic::store" 60 "core::option::map_or" ∧
  Requires sys_atomic_store_bytes 0 84 "core::sync::atomic::store" 83 "core::option::map_or" ∧
  ops sys_atomic_store_bytes 0 = some "_4 = copy src; _6 = &(*dst) with_metadata(read dst.metadata); _5 = core::slice::{[T]}::len<'126, Atomic<u8>[{built_in impl Sized for u8}, impl_AtomicPrimitive_for_u8]>[{built_in impl Sized for Atomic<u8>[{built_in impl Sized for u8}, impl_AtomicPrimitive_for_u8]}](move _6) -> bb1 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 1 = some "_8 = &(*dst) with_metadata(read dst.metadata); _7 = bpftime_runtime::sys::atomic::store_bytes::{closure} { _0: move _8 }; len = map_or<&'194 [u8], usize, bpftime_runtime::sys::atomic::store_bytes::{closure}<'195, '196, '194, '198>>[{built_in impl Sized for &'194 [u8]}, {built_in impl Sized for usize}, {built_in impl Sized for bpftime_runtime::sys::atomic::store_bytes::{closure}<'195, '196, '194, '198>}, {impl FnOnce<(&'_2 [u8],)> for bpftime_runtime::sys::atomic::store_bytes::{closure}<'_0, '_1, '_2, '_3>}<'195, '196, '194, '198>, {built_in impl Destruct for bpftime_runtime::sys::atomic::store_bytes::{closure}<'195, '196, '194, '198>}, {built_in impl Destruct for usize}](move _4, move _5, move _7) -> bb2 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 15 = some "word_22 = &(*_23); _29 = copy src; _31 = &idx; _30 = bpftime_runtime::sys::atomic::store_bytes::{closure#1} { _0: move _31 }; val_28 = core::option::{Option<T>[TraitClause0]}::and_then<&'392 [u8], [u8; 8usize], bpftime_runtime::sys::atomic::store_bytes::{closure#1}<'393, '394, '392, '396>>[{built_in impl Sized for &'392 [u8]}, {built_in impl Sized for [u8; 8usize]}, {built_in impl Sized for bpftime_runtime::sys::atomic::store_bytes::{closure#1}<'393, '394, '392, '396>}, {impl FnOnce<(&'_2 [u8],)> for bpftime_runtime::sys::atomic::store_bytes::{closure#1}<'_0, '_1, '_2, '_3>}<'393, '394, '392, '396>, {built_in impl Destruct for bpftime_runtime::sys::atomic::store_bytes::{closure#1}<'393, '394, '392, '396>}](move _29, move _30) -> bb16 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 16 = some "_33 = &(*word_22); _35 = copy val_28; _34 = map_or<[u8; 8usize], u64, core::num::{u64}::from_ne_bytes>[{built_in impl Sized for [u8; 8usize]}, {built_in impl Sized for u64}, {built_in impl Sized for core::num::{u64}::from_ne_bytes}, {impl FnOnce<([u8; 8usize],)> for core::num::{u64}::from_ne_bytes}, {built_in impl Destruct for core::num::{u64}::from_ne_bytes}, {built_in impl Destruct for u64}](move _35, const 0u64, const core::num::{u64}::from_ne_bytes) -> bb17 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 17 = some "_36 = core::sync::atomic::Ordering::Relaxed {  }; _32 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::store<'494>(move _33, move _34, move _36) -> bb18 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 37 = some "word_50 = &(*_51); _57 = copy src; _59 = &idx; _58 = bpftime_runtime::sys::atomic::store_bytes::{closure#2} { _0: move _59 }; val_56 = core::option::{Option<T>[TraitClause0]}::and_then<&'584 [u8], [u8; 4usize], bpftime_runtime::sys::atomic::store_bytes::{closure#2}<'585, '586, '584, '588>>[{built_in impl Sized for &'584 [u8]}, {built_in impl Sized for [u8; 4usize]}, {built_in impl Sized for bpftime_runtime::sys::atomic::store_bytes::{closure#2}<'585, '586, '584, '588>}, {impl FnOnce<(&'_2 [u8],)> for bpftime_runtime::sys::atomic::store_bytes::{closure#2}<'_0, '_1, '_2, '_3>}<'585, '586, '584, '588>, {built_in impl Destruct for bpftime_runtime::sys::atomic::store_bytes::{closure#2}<'585, '586, '584, '588>}](move _57, move _58) -> bb38 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 38 = some "_61 = &(*word_50); _63 = copy val_56; _62 = map_or<[u8; 4usize], u32, core::num::{u32}::from_ne_bytes>[{built_in impl Sized for [u8; 4usize]}, {built_in impl Sized for u32}, {built_in impl Sized for core::num::{u32}::from_ne_bytes}, {impl FnOnce<([u8; 4usize],)> for core::num::{u32}::from_ne_bytes}, {built_in impl Destruct for core::num::{u32}::from_ne_bytes}, {built_in impl Destruct for u32}](move _63, const 0u32, const core::num::{u32}::from_ne_bytes) -> bb39 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 39 = some "_64 = core::sync::atomic::Ordering::Relaxed {  }; _60 = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::store<'686>(move _61, move _62, move _64) -> bb40 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 59 = some "word_78 = &(*_79); _85 = copy src; _87 = &idx; _86 = bpftime_runtime::sys::atomic::store_bytes::{closure#3} { _0: move _87 }; val_84 = core::option::{Option<T>[TraitClause0]}::and_then<&'779 [u8], [u8; 2usize], bpftime_runtime::sys::atomic::store_bytes::{closure#3}<'780, '781, '779, '783>>[{built_in impl Sized for &'779 [u8]}, {built_in impl Sized for [u8; 2usize]}, {built_in impl Sized for bpftime_runtime::sys::atomic::store_bytes::{closure#3}<'780, '781, '779, '783>}, {impl FnOnce<(&'_2 [u8],)> for bpftime_runtime::sys::atomic::store_bytes::{closure#3}<'_0, '_1, '_2, '_3>}<'780, '781, '779, '783>, {built_in impl Destruct for bpftime_runtime::sys::atomic::store_bytes::{closure#3}<'780, '781, '779, '783>}](move _85, move _86) -> bb60 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 60 = some "_89 = &(*word_78); _91 = copy val_84; _90 = map_or<[u8; 2usize], u16, core::num::{u16}::from_ne_bytes>[{built_in impl Sized for [u8; 2usize]}, {built_in impl Sized for u16}, {built_in impl Sized for core::num::{u16}::from_ne_bytes}, {impl FnOnce<([u8; 2usize],)> for core::num::{u16}::from_ne_bytes}, {built_in impl Destruct for core::num::{u16}::from_ne_bytes}, {built_in impl Destruct for u16}](move _91, const 0u16, const core::num::{u16}::from_ne_bytes) -> bb61 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 61 = some "_92 = core::sync::atomic::Ordering::Relaxed {  }; _88 = core::sync::atomic::{Atomic<u16>[{built_in impl Sized for u16}, impl_AtomicPrimitive_for_u16]}::store<'878>(move _89, move _90, move _92) -> bb62 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 82 = some "word_106 = &(*_107); _113 = copy src; _115 = &idx; _114 = bpftime_runtime::sys::atomic::store_bytes::{closure#4} { _0: move _115 }; val_112 = core::option::{Option<T>[TraitClause0]}::and_then<&'971 [u8], [u8; 1usize], bpftime_runtime::sys::atomic::store_bytes::{closure#4}<'972, '973, '971, '975>>[{built_in impl Sized for &'971 [u8]}, {built_in impl Sized for [u8; 1usize]}, {built_in impl Sized for bpftime_runtime::sys::atomic::store_bytes::{closure#4}<'972, '973, '971, '975>}, {impl FnOnce<(&'_2 [u8],)> for bpftime_runtime::sys::atomic::store_bytes::{closure#4}<'_0, '_1, '_2, '_3>}<'972, '973, '971, '975>, {built_in impl Destruct for bpftime_runtime::sys::atomic::store_bytes::{closure#4}<'972, '973, '971, '975>}](move _113, move _114) -> bb83 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 83 = some "_117 = &(*word_106); _119 = copy val_112; _118 = map_or<[u8; 1usize], u8, core::num::{u8}::from_ne_bytes>[{built_in impl Sized for [u8; 1usize]}, {built_in impl Sized for u8}, {built_in impl Sized for core::num::{u8}::from_ne_bytes}, {impl FnOnce<([u8; 1usize],)> for core::num::{u8}::from_ne_bytes}, {built_in impl Destruct for core::num::{u8}::from_ne_bytes}, {built_in impl Destruct for u8}](move _119, const 0u8, const core::num::{u8}::from_ne_bytes) -> bb84 (unwind: bb97);" ∧
  ops sys_atomic_store_bytes 84 = some "_120 = core::sync::atomic::Ordering::Relaxed {  }; _116 = core::sync::atomic::{Atomic<u8>[{built_in impl Sized for u8}, impl_AtomicPrimitive_for_u8]}::store<'1070>(move _117, move _118, move _120) -> bb85 (unwind: bb97);"

theorem allocationOrder : AllocationOrder :=
  ⟨requires_of_cut [0] [1, 2, 4, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 119, 120, 121, 122, 123] [1, 2, 4, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 119, 120, 121, 122, 123] [1, 2, 4, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 25, 99, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 25, 99, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 99, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 99, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61] (by decide +kernel),
   requires_of_cut [45, 46, 47, 48, 49, 50, 52, 53, 54, 55, 94, 98, 99, 106, 107, 111, 121, 122, 123] [46, 47, 48, 49, 50, 51, 57, 58, 59, 60, 61] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73] (by decide +kernel),
   excludes_walk [75, 76, 94, 98, 99, 106, 107, 111, 121, 122, 123] (by decide +kernel),
   excludes_walk [119, 120, 121, 122] (by decide +kernel),
   rfl,
   excludes_walk [3, 120, 121, 122] (by decide +kernel),
   rfl,
   excludes_walk [5, 120, 121, 122] (by decide +kernel),
   rfl,
   excludes_walk [18, 25, 99, 111, 121, 122, 123] (by decide +kernel),
   rfl,
   excludes_walk [20, 25, 99, 111, 121, 122, 123] (by decide +kernel),
   rfl,
   excludes_walk [24, 25, 99, 111, 121, 122, 123] (by decide +kernel),
   rfl,
   excludes_walk [53, 54, 94, 98, 99, 106, 107, 111, 121, 122, 123] (by decide +kernel),
   rfl, rfl,
   excludes_walk [56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 94, 98, 99, 106, 107, 111, 121, 122, 123] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 2, 10] [2, 3, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 10, 12] [2, 3, 4, 5] (by decide +kernel),
   excludes_walk [1, 10] (by decide +kernel),
   excludes_walk [8, 9, 10, 12] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97] [1, 2, 3, 4, 5, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97] [1, 2, 3, 4, 5, 24, 25, 26, 27, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 89, 90, 91, 92, 93, 94, 95, 96, 97] [1, 2, 3, 4, 5, 24, 25, 26, 27, 46, 47, 48, 49, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl,
   rfl⟩

def ViewOrder : Prop :=
  Requires shm_segment_slab 0 3 "sys::shm::from_region" 0 "sys::shm::payload" ∧
  Requires shm_segment_slab 0 4 "core::option::filter" 3 "sys::shm::from_region" ∧
  Excludes shm_segment_slab 6 4 "core::option::filter" ∧
  ops shm_segment_slab 0 = some "_6 = &(*self); _7 = copy (*ent).offset; _8 = copy (*ent).len; _5 = bpftime_runtime::sys::shm::{Region<H, S, Q>[TraitClause0, TraitClause1, TraitClause2]}::payload<'35, Header, Handler, AsyncRing, u8>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}, {built_in impl Sized for u8}](move _6, move _7, move _8) -> bb1 (unwind: bb10);" ∧
  ops shm_segment_slab 2 = some "_9 = @discriminant(_4); switch move _9 -> 0isize: bb3, 1isize: bb6, otherwise: bb9;" ∧
  ops shm_segment_slab 3 = some "val = copy (_4 as variant ControlFlow::Continue)._0; base = copy val; // Retain the allocation pointer. A pointer derived from &Slab cannot // address the aligned locks and payload that follow the header. _14 = copy base; _15 = copy (*ent).len; _13 = from_region<'1, Slab>[{built_in impl Sized for Slab}](move _14, move _15, const 0usize) -> bb4 (unwind: bb10);" ∧
  ops shm_segment_slab 4 = some "_17 = &(*ent); _16 = bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::slab::{closure} { _0: move _17 }; _0 = core::option::{Option<T>[TraitClause0]}::filter<View<'110, Slab>[{built_in impl Sized for Slab}], bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::slab::{closure}<'111, '112, '110, '114>>[{built_in impl Sized for View<'110, Slab>[{built_in impl Sized for Slab}]}, {built_in impl Sized for bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::slab::{closure}<'111, '112, '110, '114>}, for<'_0_1> {impl FnOnce<(&'_4 View<'_2, Slab>[{built_in impl Sized for Slab}],)> for bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::slab::{closure}<'_0, '_1, '_2, '_3>}<'111, '112, '110, '114, '134>, {built_in impl Destruct for bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::slab::{closure}<'111, '112, '110, '114>}, {built_in impl Destruct for View<'110, Slab>[{built_in impl Sized for Slab}]}](move _13, move _16) -> bb5 (unwind: bb10);" ∧
  ops shm_segment_slab 6 = some "residual = copy (_4 as variant ControlFlow::Break)._0; _11 = copy residual; _0 = impl_FromResidual_Option_for_Option::from_residual<View<'220, Slab>[{built_in impl Sized for Slab}]>[{built_in impl Sized for View<'220, Slab>[{built_in impl Sized for Slab}]}](move _11) -> bb7 (unwind: bb10);" ∧
  Requires sys_shm_from_region 0 3 "sys::shm::span" 0 "Switch" ∧
  Requires sys_shm_from_region 0 6 "core::ptr::non_null::as_ref" 3 "sys::shm::span" ∧
  Requires sys_shm_from_region 0 6 "core::ptr::non_null::as_ref" 5 "Switch" ∧
  Requires sys_shm_from_region 0 10 "Goto" 6 "core::ptr::non_null::as_ref" ∧
  Excludes sys_shm_from_region 1 3 "sys::shm::span" ∧
  Excludes sys_shm_from_region 12 6 "core::ptr::non_null::as_ref" ∧
  ops sys_shm_from_region 0 = some "set T: 'a; _5 = copy bytes; _6 = cast<usize>(read core::num::{isize}::MAX); _4 = move _5 > move _6; if move _4 -> bb1 else -> bb2;" ∧
  ops sys_shm_from_region 1 = some "_0 = Option::None {  }; goto bb14;" ∧
  ops sys_shm_from_region 2 = some "_10 = copy base; _11 = copy bytes; _12 = copy off; _13 = size_of<T>[TraitClause0]() -> bb3 (unwind: bb16);" ∧
  ops sys_shm_from_region 3 = some "_9 = bpftime_runtime::sys::shm::span<T>[TraitClause0](move _10, move _11, move _12, move _13) -> bb4 (unwind: bb16);" ∧
  ops sys_shm_from_region 5 = some "_14 = @discriminant(_8); switch move _14 -> 0isize: bb6, 1isize: bb12, otherwise: bb15;" ∧
  ops sys_shm_from_region 6 = some "val = copy (_8 as variant ControlFlow::Continue)._0; hdr = copy val; _21 = &hdr; _20 = core::ptr::non_null::{NonNull<T>}::as_ref<'27, '31, T>(move _21) -> bb7 (unwind: bb16);" ∧
  ops sys_shm_from_region 10 = some "_24 = move _27._0; _18 = View { _0: move _19, _1: move _22, _2: move _24 }; _0 = Option::Some { _0: move _18 }; goto bb14;" ∧
  ops sys_shm_from_region 12 = some "residual = copy (_8 as variant ControlFlow::Break)._0; _16 = copy residual; _0 = impl_FromResidual_Option_for_Option::from_residual<View<'40, T>[TraitClause0]>[{built_in impl Sized for View<'40, T>[TraitClause0]}](move _16) -> bb13 (unwind: bb16);" ∧
  Requires shm_segment_slab_call_once 0 1 "shm::segment::valid" 0 "sys::shm::deref" ∧
  Requires shm_segment_slab_call_once 0 2 "core::option::is_some" 1 "shm::segment::valid" ∧
  Requires shm_segment_slab_call_once 0 3 "Return" 2 "core::option::is_some" ∧
  ops shm_segment_slab_call_once 0 = some "view = noretag move tupled_args._0; _8 = &(*view); _7 = impl_Deref_for_View::deref<'19, '23, Slab>[{built_in impl Sized for Slab}](move _8) -> bb1 (unwind: bb4);" ∧
  ops shm_segment_slab_call_once 1 = some "_6 = &(*_7); _9 = copy (*_1._0).len; _5 = bpftime_runtime::shm::segment::{Slab}::valid<'29>(move _6, move _9) -> bb2 (unwind: bb4);" ∧
  ops shm_segment_slab_call_once 2 = some "_4 = &_5; _0 = is_some<'33, ()>[{built_in impl Sized for ()}](move _4) -> bb3 (unwind: bb4);" ∧
  Requires shm_segment_entry 0 1 "core::option::and_then" 0 "shm::handler_manager::handler" ∧
  Requires shm_segment_entry 0 2 "Return" 1 "core::option::and_then" ∧
  ops shm_segment_entry 0 = some "_4 = &(*self); _5 = copy fd; _3 = bpftime_runtime::shm::handler_manager::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::handler<'108>(move _4, move _5, const 1i32) -> bb1 (unwind: bb3);" ∧
  ops shm_segment_entry 1 = some "_7 = &(*self); _6 = bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::entry::{closure} { _0: move _7 }; _0 = core::option::{Option<T>[TraitClause0]}::and_then<&'249 Handler, (&'250 Handler, View<'251, Slab>[{built_in impl Sized for Slab}]), bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::entry::{closure}<'255, '249, '257, '258, '259>>[{built_in impl Sized for &'249 Handler}, {built_in impl Sized for (&'250 Handler, View<'251, Slab>[{built_in impl Sized for Slab}])}, {built_in impl Sized for bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::entry::{closure}<'255, '249, '257, '258, '259>}, {impl FnOnce<(&'_1 Handler,)> for bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::entry::{closure}<'_0, '_1, '_2, '_3, '_4>}<'255, '249, '257, '258, '259>, {built_in impl Destruct for bpftime_runtime::shm::segment::{Region<Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}]}::entry::{closure}<'255, '249, '257, '258, '259>}](move _3, move _6) -> bb2 (unwind: bb3);" ∧
  Requires shm_handler_manager_handler 0 3 "sys::shm::slot" 0 "shm::handler_manager::live" ∧
  Requires shm_handler_manager_handler 0 6 "core::cell::get" 5 "Switch" ∧
  Requires shm_handler_manager_handler 0 10 "core::bool::then_some" 6 "core::cell::get" ∧
  Excludes shm_handler_manager_handler 2 3 "sys::shm::slot" ∧
  Excludes shm_handler_manager_handler 12 6 "core::cell::get" ∧
  ops shm_handler_manager_handler 0 = some "_6 = &(*(*self).table) with_metadata(read (*self).table.metadata); _7 = copy fd; _5 = bpftime_runtime::shm::handler_manager::live<'49>(move _6, move _7) -> bb1 (unwind: bb16);" ∧
  ops shm_handler_manager_handler 1 = some "_4 = move _5 == const 0u64; if move _4 -> bb2 else -> bb3;" ∧
  ops shm_handler_manager_handler 2 = some "_0 = Option::None {  }; goto bb14;" ∧
  ops shm_handler_manager_handler 3 = some "// LIVE checks the index and publishes the initialized slot until close. _14 = &(*self); _15 = copy fd; _13 = bpftime_runtime::sys::shm::{Region<H, S, Q>[TraitClause0, TraitClause1, TraitClause2]}::slot<'60, Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}](move _14, move _15) -> bb4 (unwind: bb16);" ∧
  ops shm_handler_manager_handler 5 = some "_16 = @discriminant(_12); switch move _16 -> 0isize: bb6, 1isize: bb12, otherwise: bb15;" ∧
  ops shm_handler_manager_handler 6 = some "val = copy (_12 as variant ControlFlow::Continue)._0; _11 = copy val; _10 = &(*_11); _9 = core::cell::{UnsafeCell<T>[TraitClause0]}::get<'95, Handler>[{built_in impl MetaSized for Handler}](move _10) -> bb7 (unwind: bb16);" ∧
  ops shm_handler_manager_handler 7 = some "ent = &(*_9); _22 = copy kind; _21 = move _22 == const 0i32; if move _21 -> bb8 else -> bb9;" ∧
  ops shm_handler_manager_handler 8 = some "_20 = const true; goto bb10;" ∧
  ops shm_handler_manager_handler 9 = some "_23 = copy (*ent).kind; _24 = copy kind; _20 = move _23 == move _24; goto bb10;" ∧
  ops shm_handler_manager_handler 10 = some "_25 = &(*ent); _0 = then_some<&'130 Handler>[{built_in impl Sized for &'130 Handler}, {built_in impl Destruct for &'130 Handler}](move _20, move _25) -> bb11 (unwind: bb16);" ∧
  Requires shm_segment_entry_call_once 0 3 "Goto" 0 "shm::segment::slab" ∧
  Requires shm_segment_entry_call_once 0 3 "Goto" 2 "Switch" ∧
  Excludes shm_segment_entry_call_once 4 3 "Goto" ∧
  ops shm_segment_entry_call_once 0 = some "ent = noretag move tupled_args._0; _5 = copy ent; _9 = &(*_1._0); _10 = &(*ent); _8 = slab<'129, '130>(move _9, move _10) -> bb1 (unwind: bb8);" ∧
  ops shm_segment_entry_call_once 2 = some "_11 = @discriminant(_7); switch move _11 -> 0isize: bb3, 1isize: bb4, otherwise: bb7;" ∧
  ops shm_segment_entry_call_once 3 = some "val = move (_7 as variant ControlFlow::Continue)._0; _6 = move val; _4 = (move _5, move _6); _0 = Option::Some { _0: move _4 }; goto bb6;" ∧
  ops shm_segment_entry_call_once 4 = some "residual = copy (_7 as variant ControlFlow::Break)._0; _13 = copy residual; _0 = impl_FromResidual_Option_for_Option::from_residual<(&'275 Handler, View<'276, Slab>[{built_in impl Sized for Slab}])>[{built_in impl Sized for (&'275 Handler, View<'276, Slab>[{built_in impl Sized for Slab}])}](move _13) -> bb5 (unwind: bb8);" ∧
  Requires shm_hash_slot 0 3 "shm::hash::slot_offset" 1 "Switch" ∧
  Requires shm_hash_slot 0 4 "sys::shm::slice" 3 "shm::hash::slot_offset" ∧
  Excludes shm_hash_slot 2 4 "sys::shm::slice" ∧
  ops shm_hash_slot 2 = some "_0 = Option::None {  }; goto bb11;" ∧
  ops shm_hash_slot 1 = some "_5 = copy (*_6).max_elements; _3 = move _4 >= move _5; if move _3 -> bb2 else -> bb3;" ∧
  Requires shm_lpm_trie_node 0 9 "sys::shm::slice" 1 "Switch" ∧
  Requires shm_lpm_trie_node 0 12 "core::slice::first" 9 "sys::shm::slice" ∧
  Requires shm_lpm_trie_node 0 19 "sys::shm::slice" 12 "core::slice::first" ∧
  Requires shm_lpm_trie_node 0 22 "Goto" 19 "sys::shm::slice" ∧
  Excludes shm_lpm_trie_node 2 9 "sys::shm::slice" ∧
  ops shm_lpm_trie_node 2 = some "_0 = Option::None {  }; goto bb34;" ∧
  Excludes shm_lpm_trie_node 30 22 "Goto" ∧
  ops shm_lpm_trie_node 11 = some "_29 = @discriminant(_25); switch move _29 -> 0isize: bb12, 1isize: bb30, otherwise: bb35;" ∧
  ops shm_lpm_trie_node 30 = some "residual_30 = copy (_25 as variant ControlFlow::Break)._0; _31 = copy residual_30; _0 = impl_FromResidual_Option_for_Option::from_residual<(u32, &'380 NodeHdr, &'381 [Atomic<u8>[{built_in impl Sized for u8}, impl_AtomicPrimitive_for_u8]])>[{built_in impl Sized for (u32, &'380 NodeHdr, &'381 [Atomic<u8>[{built_in impl Sized for u8}, impl_AtomicPrimitive_for_u8]])}](move _31) -> bb31 (unwind: bb38);" ∧
  Excludes shm_lpm_trie_node 23 22 "Goto" ∧
  ops shm_lpm_trie_node 21 = some "_49 = @discriminant(_38); switch move _49 -> 0isize: bb22, 1isize: bb23, otherwise: bb25;" ∧
  ops shm_lpm_trie_node 23 = some "residual_50 = copy (_38 as variant ControlFlow::Break)._0; _51 = copy residual_50; _0 = impl_FromResidual_Option_for_Option::from_residual<(u32, &'659 NodeHdr, &'660 [Atomic<u8>[{built_in impl Sized for u8}, impl_AtomicPrimitive_for_u8]])>[{built_in impl Sized for (u32, &'659 NodeHdr, &'660 [Atomic<u8>[{built_in impl Sized for u8}, impl_AtomicPrimitive_for_u8]])}](move _51) -> bb24 (unwind: bb38);" ∧
  ops shm_lpm_trie_node 1 = some "_5 = copy (*_6).pool_size; _3 = move _4 >= move _5; if move _3 -> bb2 else -> bb3;" ∧
  Requires map_dispatch_plan 0 115 "core::num::checked_mul" 113 "map::dispatch::width" ∧
  Requires map_dispatch_plan 0 126 "core::num::checked_mul" 113 "map::dispatch::width" ∧
  Requires map_dispatch_plan 0 120 "Goto" 115 "core::num::checked_mul" ∧
  Requires map_dispatch_plan 0 130 "Goto" 126 "core::num::checked_mul" ∧
  Requires map_dispatch_plan 0 138 "core::intrinsics::mul_with_overflow" 136 "core::intrinsics::add_with_overflow" ∧
  Excludes map_dispatch_plan 121 156 "Goto" ∧
  ops map_dispatch_plan 119 = some "_166 = @discriminant(_158); switch move _166 -> 0isize: bb120, 1isize: bb121, otherwise: bb123;" ∧
  ops map_dispatch_plan 121 = some "residual_167 = copy (_158 as variant ControlFlow::Break)._0; _168 = copy residual_167; _0 = impl_FromResidual_Result_for_Result::from_residual<MapPlan, i32, i32>[{built_in impl Sized for MapPlan}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _168) -> bb122 (unwind: bb162);" ∧
  Excludes map_dispatch_plan 131 156 "Goto" ∧
  ops map_dispatch_plan 129 = some "_179 = @discriminant(_170); switch move _179 -> 0isize: bb130, 1isize: bb131, otherwise: bb134;" ∧
  ops map_dispatch_plan 131 = some "residual_180 = copy (_170 as variant ControlFlow::Break)._0; _181 = copy residual_180; _0 = impl_FromResidual_Result_for_Result::from_residual<MapPlan, i32, i32>[{built_in impl Sized for MapPlan}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _181) -> bb132 (unwind: bb162);" ∧
  Excludes map_dispatch_plan 96 113 "map::dispatch::width" ∧
  ops map_dispatch_plan 94 = some "if move _135 -> bb95 else -> bb96;" ∧
  ops map_dispatch_plan 96 = some "_137 = copy invalid; _0 = Result::Err { _0: move _137 }; goto bb159;" ∧
  ops map_dispatch_plan 93 = some "_92 = &shallow t_4; _136 = copy n; _135 = core::num::{u32}::is_power_of_two(move _136) -> bb94 (unwind: bb162);" ∧
  ops map_dispatch_plan 117 = some "_164 = wrap.-(read E2BIG); _163 = cast<i32>(move _164); _159 = ok_or<usize, i32>[{built_in impl Sized for usize}, {built_in impl Sized for i32}, {built_in impl Destruct for i32}](move _160, move _163) -> bb118 (unwind: bb162);" ∧
  ops map_dispatch_plan 118 = some "_158 = impl_Try_for_Result::branch<usize, i32>[{built_in impl Sized for usize}, {built_in impl Sized for i32}](move _159) -> bb119 (unwind: bb162);" ∧
  ops map_dispatch_plan 127 = some "_178 = copy invalid; _171 = ok_or<usize, i32>[{built_in impl Sized for usize}, {built_in impl Sized for i32}, {built_in impl Destruct for i32}](move _172, move _178) -> bb128 (unwind: bb162);" ∧
  ops map_dispatch_plan 128 = some "_170 = impl_Try_for_Result::branch<usize, i32>[{built_in impl Sized for usize}, {built_in impl Sized for i32}](move _171) -> bb129 (unwind: bb162);" ∧
  ops map_dispatch_plan 156 = some "plan.bytes = move _157; _203 = copy plan; _0 = Result::Ok { _0: move _203 }; goto bb161;" ∧
  ops map_dispatch_plan 114 = some "_151 = (move _152, move _154); count = copy _151._0; w = copy _151._1; _ = plan.backend; switch copy plan.backend -> 2i32: bb115, 22i32: bb115, 7i32: bb124, 27i32: bb136, 30i32: bb143, otherwise: bb155;" ∧
  ops map_dispatch_plan 115 = some "_161 = copy count; _162 = copy w; _160 = core::num::{usize}::checked_mul(move _161, move _162) -> bb116 (unwind: bb162);" ∧
  ops map_dispatch_plan 126 = some "_174 = move _177._0; _172 = core::num::{usize}::checked_mul(move _173, move _174) -> bb127 (unwind: bb162);" ∧
  ops map_dispatch_plan 136 = some "_184 = copy page; _185 = copy count; _186 = add_with_overflow<usize>[{built_in impl Sized for usize}, impl_Copy_for_usize](copy _184, copy _185) -> bb137 (unwind: bb142);" ∧
  ops map_dispatch_plan 138 = some "_183 = move _186._0; _187 = mul_with_overflow<usize>[{built_in impl Sized for usize}, impl_Copy_for_usize](const 2usize, copy _183) -> bb139 (unwind: bb141);"

theorem viewOrder : ViewOrder :=
  ⟨requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 6, 7, 8, 9, 10] [1, 2, 3] (by decide +kernel),
   excludes_walk [6, 7, 8, 10] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 14, 16] [2, 3, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 14, 16] [2, 3, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16] [2, 3, 4, 5, 6, 7, 8, 9] (by decide +kernel),
   excludes_walk [1, 14] (by decide +kernel),
   excludes_walk [12, 13, 14, 16] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 4] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 4] [1, 2] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 3] [1] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 14, 16] [1, 3, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 12, 13, 14, 15, 16] [1, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   excludes_walk [2, 14] (by decide +kernel),
   excludes_walk [12, 13, 14, 16] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 8] [1, 2] (by decide +kernel),
   excludes_walk [4, 5, 6, 8] (by decide +kernel),
   rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 13] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 11, 13] [1, 3] (by decide +kernel),
   excludes_walk [2, 11] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 38] [1, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 34, 36, 37, 38] [1, 3, 4, 5, 6, 7, 8, 9, 10, 11] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 30, 31, 32, 33, 34, 35, 36, 37, 38] [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38] [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] (by decide +kernel),
   excludes_walk [2, 34] (by decide +kernel),
   rfl,
   excludes_walk [30, 31, 32, 33, 34, 38] (by decide +kernel),
   rfl, rfl,
   excludes_walk [23, 24, 33, 34, 38] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 157, 158, 159, 160, 161, 162] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 157, 158, 159, 160, 161, 162] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114, 124, 125] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114, 115, 116, 117, 118, 119] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 133, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114, 124, 125, 126, 127, 128, 129] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114, 136, 137] (by decide +kernel),
   excludes_walk [121, 122, 133, 160, 161, 162] (by decide +kernel),
   rfl, rfl,
   excludes_walk [131, 132, 133, 160, 161, 162] (by decide +kernel),
   rfl, rfl,
   excludes_walk [96, 159, 160, 161] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

-- The failed perf check stores bad = true at 4. Block 8 reads that
-- same local, so the edge to 11 cannot follow 4 → 8 in an execution.
theorem program_before_link {t} (p : Walk shm_handler_manager_create_link 0 t 12)
    (bad : ∀ pre post, t ≠ pre ++ 4 :: 8 :: 11 :: post) :
    6 ∈ t ∧ 4 ∉ t := by
  have noFailure : 4 ∉ t := by
    intro h
    obtain ⟨pre, rest, rfl, path⟩ := suffix_at p h
    obtain ⟨j, rest, rfl, edge, path⟩ := next_step (edges := [8]) path (by decide) (by decide +kernel)
    simp at edge
    subst j
    obtain ⟨j, rest, rfl, edge, path⟩ := next_step (edges := [9,11]) path (by decide) (by decide +kernel)
    simp at edge
    rcases edge with rfl | rfl
    · obtain ⟨_, _, h⟩ := cut_sound (stop := []) (region := [9,10,14,15]) (by decide +kernel) path
      simp at h
    · cases path
      exact bad pre _ rfl
  obtain ⟨i, mem, hit⟩ := cut_sound (stop := [4,6]) (region := [0,1,2,3,4,5,6,15])
    (by decide +kernel) p
  simp at hit
  rcases hit with rfl | rfl
  · exact False.elim (noFailure mem)
  · exact ⟨mem, noFailure⟩

def BufferOrder : Prop :=
  Requires ffi_name_bytes 0 3 "core::ffi::c_str::from_ptr" 0 "core::ptr::const_ptr::is_null" ∧
  Excludes ffi_name_bytes 2 3 "core::ffi::c_str::from_ptr" ∧
  ops ffi_name_bytes 2 = some "_10 = read bpftime_runtime::ffi::name_bytes::{promoted_const}<'11>; _5 = &(*_10); _4 = &(*_5); _0 = unsize_cast<&'13 [u8], 0usize>(move _4); goto bb6;" ∧
  ops ffi_name_bytes 1 = some "if move _2 -> bb2 else -> bb3;" ∧
  Requires prog_instruction_bytes 0 4 "core::num::checked_add" 1 "core::num::checked_mul" ∧
  Requires prog_instruction_bytes 0 7 "Switch" 4 "core::num::checked_add" ∧
  Requires prog_instruction_bytes 0 10 "core::bool::then_some" 7 "Switch" ∧
  Excludes prog_instruction_bytes 15 10 "core::bool::then_some" ∧
  ops prog_instruction_bytes 0 = some "_6 = copy count; _7 = size_of<Insn>[{built_in impl Sized for Insn}]() -> bb1 (unwind: bb20);" ∧
  ops prog_instruction_bytes 1 = some "_5 = core::num::{usize}::checked_mul(move _6, move _7) -> bb2 (unwind: bb20);" ∧
  ops prog_instruction_bytes 3 = some "_8 = @discriminant(_4); switch move _8 -> 0isize: bb4, 1isize: bb15, otherwise: bb19;" ∧
  ops prog_instruction_bytes 4 = some "val_11 = copy (_4 as variant ControlFlow::Continue)._0; bytes = copy val_11; _15 = copy addr; _16 = copy bytes; _14 = core::num::{usize}::checked_add(move _15, move _16) -> bb5 (unwind: bb20);" ∧
  ops prog_instruction_bytes 15 = some "residual_9 = copy (_4 as variant ControlFlow::Break)._0; _10 = copy residual_9; _0 = impl_FromResidual_Option_for_Option::from_residual<usize>[{built_in impl Sized for usize}](move _10) -> bb16 (unwind: bb20);" ∧
  Excludes prog_instruction_bytes 12 10 "core::bool::then_some" ∧
  ops prog_instruction_bytes 6 = some "_17 = @discriminant(_13); switch move _17 -> 0isize: bb7, 1isize: bb12, otherwise: bb14;" ∧
  ops prog_instruction_bytes 12 = some "residual_18 = copy (_13 as variant ControlFlow::Break)._0; _19 = copy residual_18; _0 = impl_FromResidual_Option_for_Option::from_residual<usize>[{built_in impl Sized for usize}](move _19) -> bb13 (unwind: bb20);" ∧
  ops prog_instruction_bytes 7 = some "val_20 = copy (_13 as variant ControlFlow::Continue)._0; _12 = copy val_20; _23 = copy addr; _22 = move _23 != const 0usize; if move _22 -> bb8 else -> bb9;" ∧
  ops prog_instruction_bytes 8 = some "_24 = copy bytes; _25 = cast<usize>(read core::num::{isize}::MAX); _21 = move _24 <= move _25; goto bb10;" ∧
  ops prog_instruction_bytes 9 = some "_21 = const false; goto bb10;" ∧
  ops prog_instruction_bytes 10 = some "_26 = copy bytes; _0 = then_some<usize>[{built_in impl Sized for usize}, {built_in impl Destruct for usize}](move _21, move _26) -> bb11 (unwind: bb20);" ∧
  Requires ffi_bpftime_progs_create 0 6 "core::slice::raw::from_raw_parts" 0 "prog::instruction_bytes" ∧
  Requires ffi_bpftime_progs_create 0 6 "core::slice::raw::from_raw_parts" 3 "Switch" ∧
  Requires ffi_bpftime_progs_create 0 8 "shm::handler_manager::publish_program" 6 "core::slice::raw::from_raw_parts" ∧
  Requires ffi_bpftime_progs_create 0 8 "shm::handler_manager::publish_program" 7 "ffi::name_bytes" ∧
  Excludes ffi_bpftime_progs_create 2 6 "core::slice::raw::from_raw_parts" ∧
  Excludes ffi_bpftime_progs_create 4 6 "core::slice::raw::from_raw_parts" ∧
  ops ffi_bpftime_progs_create 0 = some "_9 = copy code; _8 = cast_expose<usize>(move _9); _10 = copy cnt; _7 = instruction_bytes(move _8, move _10) -> bb1 (unwind: bb12);" ∧
  ops ffi_bpftime_progs_create 1 = some "_11 = @discriminant(_7); switch move _11 -> 0isize: bb2, 1isize: bb3, otherwise: bb11;" ∧
  ops ffi_bpftime_progs_create 2 = some "_0 = read INVALID; goto bb5;" ∧
  ops ffi_bpftime_progs_create 3 = some "v = copy (_7 as variant Option::Some)._0; bytes = copy v; _14 = copy bytes; _13 = move _14 == const 0usize; if move _13 -> bb4 else -> bb6;" ∧
  ops ffi_bpftime_progs_create 4 = some "_0 = read INVALID; goto bb5;" ∧
  ops ffi_bpftime_progs_create 6 = some "_19 = copy code; _20 = copy bytes; _18 = from_raw_parts<'26, u8>[{built_in impl Sized for u8}](move _19, move _20) -> bb7 (unwind: bb12);" ∧
  ops ffi_bpftime_progs_create 8 = some "_17 = (move _18, move _21); insns = copy _17._0; title = copy _17._1; _23 = copy fd; _24 = &(*insns) with_metadata(read insns.metadata); _25 = &(*title) with_metadata(read title.metadata); _26 = copy ty; _30 = read bpftime_runtime::ffi::bpftime_progs_create::{promoted_const}; _29 = &(*_30); _28 = &(*_29); _27 = unsize_cast<&'45 [u8], 0usize>(move _28); _0 = publish_program<'55, '56, '57>(move _23, move _24, move _25, move _26, move _27) -> bb9 (unwind: bb12);" ∧
  Requires ffi_bpftime_link_create 0 1 "Return" 0 "shm::handler_manager::create_link" ∧
  ops ffi_bpftime_link_create 0 = some "_6 = copy fd; _7 = copy prog; _8 = copy target; _9 = copy ty; _10 = copy cookie; _0 = create_link(move _6, move _7, move _8, move _9, move _10) -> bb1 (unwind: bb2);" ∧
  Requires shm_handler_manager_create_link 0 3 "Goto" 1 "shm::handler_manager::is_perf_event" ∧
  Requires shm_handler_manager_create_link 1 12 "shm::handler_manager::link" 2 "Switch" ∧
  Requires shm_handler_manager_create_link 5 12 "shm::handler_manager::link" 6 "shm::handler_manager::is_program" ∧
  Requires shm_handler_manager_create_link 3 12 "shm::handler_manager::link" 6 "shm::handler_manager::is_program" ∧
  Requires shm_handler_manager_create_link 0 12 "shm::handler_manager::link" 8 "Switch" ∧
  Requires shm_handler_manager_create_link 0 12 "shm::handler_manager::link" 11 "core::bool::then_some" ∧
  Excludes shm_handler_manager_create_link 9 12 "shm::handler_manager::link" ∧
  ops shm_handler_manager_create_link 0 = some "_8 = copy ty; _7 = move _8 == const 41u32; if move _7 -> bb1 else -> bb5;" ∧
  ops shm_handler_manager_create_link 1 = some "_10 = copy target; _9 = is_perf_event(move _10) -> bb2 (unwind: bb15);" ∧
  ops shm_handler_manager_create_link 2 = some "if move _9 -> bb3 else -> bb4;" ∧
  ops shm_handler_manager_create_link 3 = some "goto bb6;" ∧
  ops shm_handler_manager_create_link 4 = some "bad = const true; goto bb8;" ∧
  ops shm_handler_manager_create_link 5 = some "goto bb6;" ∧
  ops shm_handler_manager_create_link 6 = some "_12 = copy prog; _11 = is_program(move _12) -> bb7 (unwind: bb15);" ∧
  ops shm_handler_manager_create_link 7 = some "bad = ~(move _11); goto bb8;" ∧
  ops shm_handler_manager_create_link 8 = some "_13 = copy bad; if move _13 -> bb9 else -> bb11;" ∧
  ops shm_handler_manager_create_link 10 = some "_0 = wrap.-(read EBADF); goto bb14;" ∧
  ops shm_handler_manager_create_link 11 = some "_15 = copy fd; _16 = copy prog; _17 = copy target; _20 = copy ty; _19 = move _20 == const 41u32; _21 = copy cookie; _18 = then_some<u64>[{built_in impl Sized for u64}, {built_in impl Destruct for u64}](move _19, move _21) -> bb12 (unwind: bb15);" ∧
  ops shm_handler_manager_create_link 12 = some "_0 = bpftime_runtime::shm::handler_manager::{Handler}::link(move _15, move _16, move _17, const 0i32, move _18) -> bb13 (unwind: bb15);" ∧
  Requires shm_handler_manager_insn_words 0 3 "sys::atomic::blocks" 0 "shm::handler_manager::insns" ∧
  Requires shm_handler_manager_insn_words 0 3 "sys::atomic::blocks" 2 "Switch" ∧
  Excludes shm_handler_manager_insn_words 7 3 "sys::atomic::blocks" ∧
  ops shm_handler_manager_insn_words 0 = some "_8 = &(*self); _7 = insns<'723>(move _8) -> bb1 (unwind: bb11);" ∧
  ops shm_handler_manager_insn_words 2 = some "_9 = @discriminant(_6); switch move _9 -> 0isize: bb3, 1isize: bb7, otherwise: bb10;" ∧
  ops shm_handler_manager_insn_words 3 = some "val = copy (_6 as variant ControlFlow::Continue)._0; _5 = &(*val) with_metadata(read val.metadata); _4 = &(*_5) with_metadata(read _5.metadata); _3 = Input::Shared { _0: move _4 }; blocks = blocks<'0, 8usize>(move _3) -> bb4 (unwind: bb11);" ∧
  ops shm_handler_manager_insn_words 4 = some "_14 = move blocks; _13 = core::iter::traits::iterator::Iterator::map<core::iter::adapters::map::Map<StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}], bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'902, '903, 8usize>>[{built_in impl Sized for StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}]}, {built_in impl Sized for bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'902, '903, 8usize>}], Insn, from_bytes>[impl_Iterator_for_Map<[u8; 8usize], StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}], bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'902, '903, 8usize>>[{built_in impl Sized for StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}]}, {built_in impl Sized for bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'902, '903, 8usize>}, impl_Iterator_for_StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}, impl_Iterator_for_Range<usize>[{built_in impl Sized for usize}, impl_Step_for_usize]], {impl FnMut<(usize,)> for bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'a, '_1, N>}<'902, '903, 8usize>, {built_in impl Sized for [u8; 8usize]}], {built_in impl Sized for Insn}, {built_in impl Sized for from_bytes}, {built_in impl Sized for core::iter::adapters::map::Map<StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}], bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'902, '903, 8usize>>[{built_in impl Sized for StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}]}, {built_in impl Sized for bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'902, '903, 8usize>}]}, {impl FnMut<([u8; 8usize],)> for from_bytes}](move _14, const from_bytes) -> bb5 (unwind: bb6);" ∧
  ops shm_handler_manager_insn_words 7 = some "residual = copy (_6 as variant ControlFlow::Break)._0; _11 = copy residual; _0 = impl_FromResidual_Option_for_Option::from_residual<core::iter::adapters::map::Map<core::iter::adapters::map::Map<StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}], bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'1604, '1605, 8usize>>[{built_in impl Sized for StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}]}, {built_in impl Sized for bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'1604, '1605, 8usize>}], from_bytes>[{built_in impl Sized for core::iter::adapters::map::Map<StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}], bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'1604, '1605, 8usize>>[{built_in impl Sized for StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}]}, {built_in impl Sized for bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'1604, '1605, 8usize>}]}, {built_in impl Sized for from_bytes}]>[{built_in impl Sized for core::iter::adapters::map::Map<core::iter::adapters::map::Map<StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}], bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'1604, '1605, 8usize>>[{built_in impl Sized for StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}]}, {built_in impl Sized for bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'1604, '1605, 8usize>}], from_bytes>[{built_in impl Sized for core::iter::adapters::map::Map<StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}], bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'1604, '1605, 8usize>>[{built_in impl Sized for StepBy<Range<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for Range<usize>[{built_in impl Sized for usize}]}]}, {built_in impl Sized for bpftime_runtime::sys::atomic::{Input<'a>}::blocks::{closure}<'1604, '1605, 8usize>}]}, {built_in impl Sized for from_bytes}]}](move _11) -> bb8 (unwind: bb11);" ∧
  Requires shm_handler_manager_object_slice 0 3 "sys::shm::arena_slice" 0 "shm::segment::mapped" ∧
  Requires shm_handler_manager_object_slice 0 3 "sys::shm::arena_slice" 2 "Switch" ∧
  Requires shm_handler_manager_object_slice 0 4 "Goto" 3 "sys::shm::arena_slice" ∧
  Excludes shm_handler_manager_object_slice 5 3 "sys::shm::arena_slice" ∧
  ops shm_handler_manager_object_slice 0 = some "_5 = mapped() -> bb1 (unwind: bb9);" ∧
  ops shm_handler_manager_object_slice 2 = some "_6 = @discriminant(_4); switch move _6 -> 0isize: bb3, 1isize: bb5, otherwise: bb8;" ∧
  ops shm_handler_manager_object_slice 3 = some "val = copy (_4 as variant ControlFlow::Continue)._0; _3 = copy val; _2 = &(*_3); _11 = copy (*handler).value; _10 = cast<usize>(move _11); _13 = copy (*handler).aot_len; _12 = cast<usize>(move _13); _0 = arena_slice<'74, Header, Handler, AsyncRing>[{built_in impl Sized for Header}, {built_in impl Sized for Handler}, {built_in impl Sized for AsyncRing}](move _2, move _10, move _12) -> bb4 (unwind: bb9);" ∧
  ops shm_handler_manager_object_slice 4 = some "goto bb7;" ∧
  ops shm_handler_manager_object_slice 5 = some "residual = copy (_4 as variant ControlFlow::Break)._0; _8 = copy residual; _0 = impl_FromResidual_Option_for_Option::from_residual<ShmSlice<'87>>[{built_in impl Sized for ShmSlice<'87>}](move _8) -> bb6 (unwind: bb9);" ∧
  Requires sys_shm_payload 0 4 "sys::shm::span" 2 "Switch" ∧
  Excludes sys_shm_payload 3 4 "sys::shm::span" ∧
  ops sys_shm_payload 0 = some "_5 = copy off; _7 = copy (*self).arena.start; _8 = add_with_overflow<usize>[{built_in impl Sized for usize}, impl_Copy_for_usize](copy _7, const 16usize) -> bb1 (unwind: bb8);" ∧
  ops sys_shm_payload 1 = some "assert assert(move _8._1 == false) (overflow) -> bb2 (unwind: bb7);" ∧
  ops sys_shm_payload 2 = some "_6 = move _8._0; _4 = move _5 < move _6; if move _4 -> bb3 else -> bb4;" ∧
  ops sys_shm_payload 3 = some "_0 = Option::None {  }; goto bb6;" ∧
  ops sys_shm_payload 4 = some "_9 = copy (*self).region.ptr; _10 = copy (*self).region.len; _11 = copy off; _12 = copy len; _0 = bpftime_runtime::sys::shm::span<T>[TraitClause3](move _9, move _10, move _11, move _12) -> bb5 (unwind: bb7);" ∧
  Requires sys_shm_map 0 30 "core::option::filter" 29 "core::ptr::non_null::new" ∧
  Requires sys_shm_map 0 31 "core::option::ok_or" 30 "core::option::filter" ∧
  Requires sys_shm_map 0 34 "Drop" 31 "core::option::ok_or" ∧
  Requires sys_shm_map 0 34 "Drop" 33 "Switch" ∧
  Excludes sys_shm_map 36 34 "Drop" ∧
  ops sys_shm_map 29 = some "raw = cast_with_exposed<*mut u8>(move _39); ok = bpftime_runtime::sys::shm::map::{closure} {  }; _75 = copy raw; _74 = core::ptr::non_null::{NonNull<T>}::new<u8>(move _75) -> bb30 (unwind: bb45);" ∧
  ops sys_shm_map 30 = some "_76 = copy ok; _73 = core::option::{Option<T>[TraitClause0]}::filter<NonNull<u8>, bpftime_runtime::sys::shm::map::{closure}>[{built_in impl Sized for NonNull<u8>}, {built_in impl Sized for bpftime_runtime::sys::shm::map::{closure}}, for<'_0_1> {impl FnOnce<(&'_0 NonNull<u8>,)> for bpftime_runtime::sys::shm::map::{closure}}<'9>, {built_in impl Destruct for bpftime_runtime::sys::shm::map::{closure}}, {built_in impl Destruct for NonNull<u8>}](move _74, move _76) -> bb31 (unwind: bb45);" ∧
  ops sys_shm_map 31 = some "_72 = ok_or<NonNull<u8>, i32>[{built_in impl Sized for NonNull<u8>}, {built_in impl Sized for i32}, {built_in impl Destruct for i32}](move _73, read MAP_FAILED) -> bb32 (unwind: bb45);" ∧
  ops sys_shm_map 32 = some "_71 = impl_Try_for_Result::branch<NonNull<u8>, i32>[{built_in impl Sized for NonNull<u8>}, {built_in impl Sized for i32}](move _72) -> bb33 (unwind: bb45);" ∧
  ops sys_shm_map 33 = some "_77 = @discriminant(_71); switch move _77 -> 0isize: bb34, 1isize: bb36, otherwise: bb39;" ∧
  ops sys_shm_map 34 = some "val_80 = copy (_71 as variant ControlFlow::Continue)._0; ptr = copy val_80; _82 = copy ptr; _83 = copy len; _84 = copy identity; _81 = Mapping { ptr: move _82, len: move _83, identity: move _84 }; _0 = Result::Ok { _0: move _81 }; conditional_drop[impl_Destruct_for_Mapping::drop_glue<'11>] _81 -> bb35 (unwind: bb45);" ∧
  ops sys_shm_map 36 = some "residual_78 = copy (_71 as variant ControlFlow::Break)._0; _79 = copy residual_78; _0 = impl_FromResidual_Result_for_Result::from_residual<Mapping, i32, i32>[{built_in impl Sized for Mapping}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _79) -> bb37 (unwind: bb45);" ∧
  Requires sys_shm_span 0 10 "core::ptr::mut_ptr::wrapping_add" 1 "Switch" ∧
  Requires sys_shm_span 0 10 "core::ptr::mut_ptr::wrapping_add" 3 "core::num::checked_sub" ∧
  Requires sys_shm_span 0 10 "core::ptr::mut_ptr::wrapping_add" 6 "Switch" ∧
  Requires sys_shm_span 0 10 "core::ptr::mut_ptr::wrapping_add" 9 "core::ptr::non_null::as_ptr" ∧
  Requires sys_shm_span 0 12 "core::ptr::mut_ptr::is_aligned" 11 "core::ptr::mut_ptr::cast" ∧
  Requires sys_shm_span 0 13 "core::bool::then" 12 "core::ptr::mut_ptr::is_aligned" ∧
  Requires sys_shm_span 0 14 "core::option::flatten" 13 "core::bool::then" ∧
  Excludes sys_shm_span 2 10 "core::ptr::mut_ptr::wrapping_add" ∧
  Excludes sys_shm_span 7 10 "core::ptr::mut_ptr::wrapping_add" ∧
  Excludes sys_shm_span 16 10 "core::ptr::mut_ptr::wrapping_add" ∧
  ops sys_shm_span 0 = some "_6 = copy len; _7 = size_of<T>[TraitClause0]() -> bb1 (unwind: bb21);" ∧
  ops sys_shm_span 1 = some "_5 = move _6 < move _7; if move _5 -> bb2 else -> bb3;" ∧
  ops sys_shm_span 3 = some "_9 = copy len; _13 = copy cap; _14 = copy off; _12 = core::num::{usize}::checked_sub(move _13, move _14) -> bb4 (unwind: bb21);" ∧
  ops sys_shm_span 5 = some "_15 = @discriminant(_11); switch move _15 -> 0isize: bb6, 1isize: bb16, otherwise: bb20;" ∧
  ops sys_shm_span 6 = some "val = copy (_11 as variant ControlFlow::Continue)._0; _10 = copy val; _8 = move _9 > move _10; if move _8 -> bb7 else -> bb9;" ∧
  ops sys_shm_span 8 = some "_0 = Option::None {  }; goto bb18;" ∧
  ops sys_shm_span 9 = some "_22 = copy base; _21 = core::ptr::non_null::{NonNull<T>}::as_ptr<u8>(move _22) -> bb10 (unwind: bb21);" ∧
  ops sys_shm_span 10 = some "_23 = copy off; _20 = core::ptr::mut_ptr::{*mut T}::wrapping_add<u8>[{built_in impl Sized for u8}](move _21, move _23) -> bb11 (unwind: bb21);" ∧
  ops sys_shm_span 11 = some "raw = core::ptr::mut_ptr::{*mut T}::cast<u8, T>[TraitClause0](move _20) -> bb12 (unwind: bb21);" ∧
  ops sys_shm_span 12 = some "_26 = copy raw; _25 = is_aligned<T>[TraitClause0](move _26) -> bb13 (unwind: bb21);" ∧
  ops sys_shm_span 13 = some "_28 = &raw; _27 = bpftime_runtime::sys::shm::span::{closure} { _0: move _28 }; _24 = then<Option<NonNull<T>>[{built_in impl Sized for NonNull<T>}], bpftime_runtime::sys::shm::span::{closure}<'18, T>[TraitClause0]>[{built_in impl Sized for Option<NonNull<T>>[{built_in impl Sized for NonNull<T>}]}, {built_in impl Sized for bpftime_runtime::sys::shm::span::{closure}<'18, T>[TraitClause0]}, {impl FnOnce<()> for bpftime_runtime::sys::shm::span::{closure}<'_0, T>[TraitClause0]}<'18, T>[TraitClause0], {built_in impl Destruct for bpftime_runtime::sys::shm::span::{closure}<'18, T>[TraitClause0]}](move _25, move _27) -> bb14 (unwind: bb21);" ∧
  ops sys_shm_span 14 = some "_0 = core::option::{Option<Option<T>[TraitClause0]>[{built_in impl Sized for Option<T>[TraitClause0]}]}::flatten<NonNull<T>>[{built_in impl Sized for NonNull<T>}](move _24) -> bb15 (unwind: bb21);" ∧
  ops sys_shm_span 16 = some "residual = copy (_11 as variant ControlFlow::Break)._0; _17 = copy residual; _0 = impl_FromResidual_Option_for_Option::from_residual<NonNull<T>>[{built_in impl Sized for NonNull<T>}](move _17) -> bb17 (unwind: bb21);" ∧
  Requires sys_shm_span_call_once 0 1 "Return" 0 "core::ptr::non_null::new" ∧
  ops sys_shm_span_call_once 0 = some "_3 = copy (*_1._0); _0 = core::ptr::non_null::{NonNull<T>}::new<T>(move _3) -> bb1 (unwind: bb2);"

theorem bufferOrder : BufferOrder :=
  ⟨requires_of_cut [0] [1] (by decide +kernel),
   excludes_walk [2, 6] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 20] [1, 2, 3] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 15, 16, 17, 18, 19, 20] [1, 2, 3, 4, 5, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 20] [1, 2, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   excludes_walk [15, 16, 17, 18, 20] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   excludes_walk [12, 13, 17, 18, 20] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 3] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 5, 10, 11, 12] [1, 3] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 10, 11, 12] [1, 3, 6, 7] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12] [1, 3, 6, 7] (by decide +kernel),
   excludes_walk [2, 5, 10] (by decide +kernel),
   excludes_walk [4, 5, 10] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   requires_of_cut [0, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] [1, 2] (by decide +kernel),
   requires_of_cut [1, 2, 15] [2, 4, 8, 11] (by decide +kernel),
   requires_of_cut [5, 6] [6, 7, 8, 11] (by decide +kernel),
   requires_of_cut [3, 6] [6, 7, 8, 11] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 15] [1, 2, 4, 8, 11] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15] [1, 2, 4, 8, 11] (by decide +kernel),
   excludes_walk [9, 10, 14, 15] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl,
   requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 11] [1, 2] (by decide +kernel),
   excludes_walk [7, 8, 9, 11] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 9] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 5, 6, 7, 8, 9] [1, 2, 3] (by decide +kernel),
   excludes_walk [5, 6, 7, 9] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 2, 7, 8] [1, 2] (by decide +kernel),
   excludes_walk [3, 6] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 38, 40, 41, 42, 43, 44, 45, 46, 47] [3, 11, 12, 13, 14, 15, 16, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 38, 40, 41, 42, 43, 44, 45, 46, 47] [3, 11, 12, 13, 14, 15, 16, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 38, 40, 41, 42, 43, 44, 45, 46, 47] [3, 11, 12, 13, 14, 15, 16, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 38, 40, 41, 42, 43, 44, 45, 46, 47] [3, 11, 12, 13, 14, 15, 16, 18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33] (by decide +kernel),
   excludes_walk [36, 37, 38, 42, 43, 45, 46, 47] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 21] [1, 3, 4, 5, 6, 9] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 8, 18, 19, 21] [1, 3, 4, 5, 6, 9] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 8, 16, 17, 18, 19, 20, 21] [1, 3, 4, 5, 6, 9] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 18, 19, 20, 21] [1, 3, 4, 5, 6, 9] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21] [1, 3, 4, 5, 6, 9, 10, 11] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 17, 18, 19, 20, 21] [1, 3, 4, 5, 6, 9, 10, 11, 12] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21] [1, 3, 4, 5, 6, 9, 10, 11, 12, 13] (by decide +kernel),
   excludes_walk [2, 8, 18, 19] (by decide +kernel),
   excludes_walk [7, 8, 18, 19] (by decide +kernel),
   excludes_walk [16, 17, 18, 19, 21] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl⟩

def DispatchOrder : Prop :=
  Requires ffi_bpftime_attach_ctx_register_ops 0 3 "core::slice::raw::from_raw_parts" 0 "core::option::filter" ∧
  Requires ffi_bpftime_attach_ctx_register_ops 0 3 "core::slice::raw::from_raw_parts" 1 "Switch" ∧
  Requires ffi_bpftime_attach_ctx_register_ops 0 4 "ffi::register_c_ops" 3 "core::slice::raw::from_raw_parts" ∧
  Excludes ffi_bpftime_attach_ctx_register_ops 2 3 "core::slice::raw::from_raw_parts" ∧
  ops ffi_bpftime_attach_ctx_register_ops 0 = some "_8 = copy ops_4; _10 = &types; _9 = bpftime_runtime::ffi::bpftime_attach_ctx_register_ops::{closure} { _0: move _10 }; _7 = core::option::{Option<T>[TraitClause0]}::filter<&'112 COps, bpftime_runtime::ffi::bpftime_attach_ctx_register_ops::{closure}<'113, '112, '115>>[{built_in impl Sized for &'112 COps}, {built_in impl Sized for bpftime_runtime::ffi::bpftime_attach_ctx_register_ops::{closure}<'113, '112, '115>}, for<'_0_1> {impl FnOnce<(&'_3 &'_1 COps,)> for bpftime_runtime::ffi::bpftime_attach_ctx_register_ops::{closure}<'_0, '_1, '_2>}<'113, '112, '115, '131>, {built_in impl Destruct for bpftime_runtime::ffi::bpftime_attach_ctx_register_ops::{closure}<'113, '112, '115>}, {built_in impl Destruct for &'112 COps}](move _8, move _9) -> bb1 (unwind: bb8);" ∧
  ops ffi_bpftime_attach_ctx_register_ops 1 = some "_11 = @discriminant(_7); switch move _11 -> 0isize: bb2, 1isize: bb3, otherwise: bb7;" ∧
  ops ffi_bpftime_attach_ctx_register_ops 2 = some "_0 = read INVALID; goto bb6;" ∧
  ops ffi_bpftime_attach_ctx_register_ops 3 = some "v = copy (_7 as variant Option::Some)._0; ops_6 = copy v; _13 = copy ctx; _16 = copy types; _17 = copy count; _15 = from_raw_parts<'206, i32>[{built_in impl Sized for i32}](move _16, move _17) -> bb4 (unwind: bb8);" ∧
  ops ffi_bpftime_attach_ctx_register_ops 4 = some "_14 = &(*_15) with_metadata(read _15.metadata); _18 = copy (*ops_6); _19 = copy obj; _0 = register_c_ops<'211>(move _13, move _14, move _18, move _19) -> bb5 (unwind: bb8);" ∧
  Requires ffi_bpftime_attach_ctx_register_ops_call_once 0 1 "Return" 0 "core::ptr::const_ptr::is_null" ∧
  ops ffi_bpftime_attach_ctx_register_ops_call_once 0 = some "_3 = noretag move tupled_args._0; _5 = copy (*_1._0); _4 = core::ptr::const_ptr::{*const T}::is_null<i32>(move _5) -> bb1 (unwind: bb2);" ∧
  ops ffi_bpftime_attach_ctx_register_ops_call_once 1 = some "_0 = ~(move _4); return;" ∧
  Requires ffi_bpftime_attach_ctx_init_from_handlers 0 3 "Goto" 1 "Switch" ∧
  Requires ffi_bpftime_attach_ctx_init_from_handlers 0 3 "Goto" 2 "core::cmp::impls::max" ∧
  Excludes ffi_bpftime_attach_ctx_init_from_handlers 4 3 "Goto" ∧
  ops ffi_bpftime_attach_ctx_init_from_handlers 0 = some "_4 = copy ctx; res = ctx_run(move _4, const 0i32, const -1i32) -> bb1 (unwind: bb6);" ∧
  ops ffi_bpftime_attach_ctx_init_from_handlers 1 = some "_5 = @discriminant(failed); switch move _5 -> 1isize: bb2, otherwise: bb4;" ∧
  ops ffi_bpftime_attach_ctx_init_from_handlers 2 = some "out = move (failed as variant Option::Some)._0; _8 = copy res; _7 = impl_Ord_for_i32::max(move _8, const 0i32) -> bb3 (unwind: bb6);" ∧
  ops ffi_bpftime_attach_ctx_init_from_handlers 3 = some "(*out) = move _7; goto bb4;" ∧
  ops ffi_bpftime_attach_ctx_init_from_handlers 4 = some "_9 = copy res; _0 = impl_Ord_for_i32::min(move _9, const 0i32) -> bb5 (unwind: bb6);" ∧
  Requires ffi_register_c_ops 0 19 "attach::owner::with_attach_writer" 0 "core::option::is_none" ∧
  Requires ffi_register_c_ops 0 19 "attach::owner::with_attach_writer" 9 "Switch" ∧
  Requires ffi_register_c_ops 0 19 "attach::owner::with_attach_writer" 10 "core::slice::is_empty" ∧
  Requires ffi_register_c_ops 0 19 "attach::owner::with_attach_writer" 15 "Switch" ∧
  Excludes ffi_register_c_ops 13 19 "attach::owner::with_attach_writer" ∧
  Excludes ffi_register_c_ops 16 19 "attach::owner::with_attach_writer" ∧
  ops ffi_register_c_ops 0 = some "_7 = &ops.attach; _6 = is_none<'29, unsafe extern \"C\" fn(*mut c_void, unsafe extern \"C\" fn(*mut c_void, *mut c_void, usize, *mut u64) -> i32, *mut c_void, *mut c_void, i32) -> i32>[{built_in impl Sized for unsafe extern \"C\" fn(*mut c_void, unsafe extern \"C\" fn(*mut c_void, *mut c_void, usize, *mut u64) -> i32, *mut c_void, *mut c_void, i32) -> i32}](move _7) -> bb1 (unwind: bb24);" ∧
  ops ffi_register_c_ops 1 = some "if move _6 -> bb2 else -> bb3;" ∧
  ops ffi_register_c_ops 2 = some "goto bb6;" ∧
  ops ffi_register_c_ops 3 = some "_9 = &ops.detach; _8 = is_none<'33, unsafe extern \"C\" fn(*mut c_void, i32) -> i32>[{built_in impl Sized for unsafe extern \"C\" fn(*mut c_void, i32) -> i32}](move _9) -> bb4 (unwind: bb24);" ∧
  ops ffi_register_c_ops 4 = some "if move _8 -> bb5 else -> bb7;" ∧
  ops ffi_register_c_ops 5 = some "goto bb6;" ∧
  ops ffi_register_c_ops 6 = some "bad = const true; goto bb9;" ∧
  ops ffi_register_c_ops 7 = some "_10 = &ops.parse; bad = is_none<'37, unsafe extern \"C\" fn(*mut c_void, *const i8, *mut *mut c_void) -> i32>[{built_in impl Sized for unsafe extern \"C\" fn(*mut c_void, *const i8, *mut *mut c_void) -> i32}](move _10) -> bb8 (unwind: bb24);" ∧
  ops ffi_register_c_ops 8 = some "goto bb9;" ∧
  ops ffi_register_c_ops 9 = some "_11 = copy bad; if move _11 -> bb13 else -> bb10;" ∧
  ops ffi_register_c_ops 10 = some "_13 = &(*types) with_metadata(read types.metadata); _12 = core::slice::{[T]}::is_empty<'41, i32>[{built_in impl Sized for i32}](move _13) -> bb11 (unwind: bb24);" ∧
  ops ffi_register_c_ops 11 = some "if move _12 -> bb12 else -> bb14;" ∧
  ops ffi_register_c_ops 12 = some "goto bb13;" ∧
  ops ffi_register_c_ops 13 = some "_0 = read INVALID; goto bb18;" ∧
  ops ffi_register_c_ops 14 = some "_16 = &(*types) with_metadata(read types.metadata); _15 = core::slice::{[T]}::len<'45, i32>[{built_in impl Sized for i32}](move _16) -> bb15 (unwind: bb24);" ∧
  ops ffi_register_c_ops 15 = some "_14 = move _15 > const 64usize; if move _14 -> bb16 else -> bb19;" ∧
  ops ffi_register_c_ops 16 = some "_18 = read bpftime_runtime::sys::abi::ENOMEM == const -9223372036854775808i64; assert assert(move _18 == false) (overflow_neg) -> bb17 (unwind: bb24);" ∧
  ops ffi_register_c_ops 17 = some "_17 = wrap.-(read bpftime_runtime::sys::abi::ENOMEM); _0 = cast<i32>(move _17); goto bb18;" ∧
  Requires ffi_attach 0 11 "Indirect" 1 "ffi::link_fits" ∧
  Requires ffi_attach 0 11 "Indirect" 3 "ffi::live" ∧
  Requires ffi_attach 0 11 "Indirect" 8 "core::option::ok_or" ∧
  Excludes ffi_attach 21 11 "Indirect" ∧
  ops ffi_attach 2 = some "if move _12 -> bb3 else -> bb21;" ∧
  ops ffi_attach 21 = some "_0 = Result::Err { _0: read INVALID }; goto bb22;" ∧
  Excludes ffi_attach 15 11 "Indirect" ∧
  ops ffi_attach 10 = some "_40 = @discriminant(_37); switch move _40 -> 0isize: bb11, 1isize: bb15, otherwise: bb17;" ∧
  ops ffi_attach 15 = some "residual_41 = copy (_37 as variant ControlFlow::Break)._0; _42 = copy residual_41; _0 = impl_FromResidual_Result_for_Result::from_residual<i32, i32, i32>[{built_in impl Sized for i32}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _42) -> bb16 (unwind: bb26);" ∧
  Excludes ffi_attach 18 11 "Indirect" ∧
  ops ffi_attach 6 = some "_22 = @discriminant(_18); switch move _22 -> 0isize: bb7, 1isize: bb18, otherwise: bb20;" ∧
  ops ffi_attach 18 = some "residual_23 = copy (_18 as variant ControlFlow::Break)._0; _24 = copy residual_23; _0 = impl_FromResidual_Result_for_Result::from_residual<i32, i32, i32>[{built_in impl Sized for i32}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _24) -> bb19 (unwind: bb26);" ∧
  Requires ffi_attach_dispatch 0 3 "core::ptr::mut_ptr::is_null" 0 "core::ptr::mut_ptr::as_mut" ∧
  Requires ffi_attach_dispatch 0 11 "core::slice::raw::from_raw_parts_mut" 3 "core::ptr::mut_ptr::is_null" ∧
  Requires ffi_attach_dispatch 0 11 "core::slice::raw::from_raw_parts_mut" 5 "core::intrinsics::mul_with_overflow" ∧
  Requires ffi_attach_dispatch 0 11 "core::slice::raw::from_raw_parts_mut" 7 "Switch" ∧
  Requires ffi_attach_dispatch 0 13 "attach::owner::run_link" 11 "core::slice::raw::from_raw_parts_mut" ∧
  Requires ffi_attach_dispatch 0 14 "core::result::map" 13 "attach::owner::run_link" ∧
  Excludes ffi_attach_dispatch 2 11 "core::slice::raw::from_raw_parts_mut" ∧
  Excludes ffi_attach_dispatch 2 13 "attach::owner::run_link" ∧
  Excludes ffi_attach_dispatch 8 9 "core::ptr::mut_ptr::cast" ∧
  Excludes ffi_attach_dispatch 9 8 "core::ptr::dangling_mut" ∧
  ops ffi_attach_dispatch 0 = some "_7 = copy out_4; _6 = core::ptr::mut_ptr::{*mut T}::as_mut<'25, u64>(move _7) -> bb1 (unwind: bb21);" ∧
  ops ffi_attach_dispatch 1 = some "_8 = @discriminant(_6); switch move _8 -> 0isize: bb2, 1isize: bb3, otherwise: bb20;" ∧
  ops ffi_attach_dispatch 2 = some "_0 = read INVALID; goto bb18;" ∧
  ops ffi_attach_dispatch 3 = some "v = move (_6 as variant Option::Some)._0; out_5 = move v; _14 = copy mem; _13 = core::ptr::mut_ptr::{*mut T}::is_null<c_void>(move _14) -> bb4 (unwind: bb21);" ∧
  ops ffi_attach_dispatch 4 = some "_12 = ~(move _13); _11 = impl_From_bool_for_usize::from(move _12) -> bb5 (unwind: bb21);" ∧
  ops ffi_attach_dispatch 5 = some "_15 = copy len; _16 = mul_with_overflow<usize>[{built_in impl Sized for usize}, impl_Copy_for_usize](copy _11, copy _15) -> bb6 (unwind: bb19);" ∧
  ops ffi_attach_dispatch 6 = some "assert assert(move _16._1 == false) (overflow) -> bb7 (unwind: bb21);" ∧
  ops ffi_attach_dispatch 7 = some "cnt = move _16._0; _19 = copy cnt; _18 = move _19 == const 0usize; if move _18 -> bb8 else -> bb9;" ∧
  ops ffi_attach_dispatch 8 = some "ptr = dangling_mut<u8>[{built_in impl Sized for u8}]() -> bb11 (unwind: bb21);" ∧
  ops ffi_attach_dispatch 9 = some "_20 = copy mem; ptr = core::ptr::mut_ptr::{*mut T}::cast<c_void, u8>[{built_in impl Sized for u8}](move _20) -> bb10 (unwind: bb21);" ∧
  ops ffi_attach_dispatch 14 = some "_42 = copy res; _44 = &uniq (*out_5); _43 = impl_Attach_for_CAttach::attach::dispatch::{closure} { _0: move _44 }; _41 = core::result::{Result<T, E>[TraitClause0, TraitClause1]}::map<u64, i32, (), impl_Attach_for_CAttach::attach::dispatch::{closure}<'55>>[{built_in impl Sized for u64}, {built_in impl Sized for i32}, {built_in impl Sized for ()}, {built_in impl Sized for impl_Attach_for_CAttach::attach::dispatch::{closure}<'55>}, {impl FnOnce<(u64,)> for impl_Attach_for_CAttach::attach::dispatch::{closure}<'_0>}<'55>, {built_in impl Destruct for impl_Attach_for_CAttach::attach::dispatch::{closure}<'55>}](move _42, move _43) -> bb15 (unwind: bb21);" ∧
  ops ffi_attach_dispatch 15 = some "_40 = err<(), i32>[{built_in impl Sized for ()}, {built_in impl Sized for i32}, {built_in impl Destruct for ()}, {built_in impl Destruct for i32}](move _41) -> bb16 (unwind: bb21);" ∧
  ops ffi_attach_dispatch 16 = some "_0 = core::option::{Option<T>[TraitClause0]}::unwrap_or<i32>[{built_in impl Sized for i32}, {built_in impl Destruct for i32}](move _40, const 0i32) -> bb17 (unwind: bb21);" ∧
  ops ffi_attach_dispatch_call_once 0 = some "val = noretag move tupled_args._0; _4 = copy val; (*_1._0) = move _4; _0 = (); return;" ∧
  Requires shm_handler_manager_handler_fields 0 1 "core::option::map" 0 "shm::handler_manager::get" ∧
  Requires map_dispatch_with_slab 0 3 "shm::segment::entry" 0 "shm::segment::mapped" ∧
  Requires map_dispatch_with_slab 0 4 "core::option::map" 3 "shm::segment::entry" ∧
  Excludes map_dispatch_with_slab 8 4 "core::option::map" ∧
  ops map_dispatch_with_slab 2 = some "_8 = @discriminant(_6); switch move _8 -> 0isize: bb3, 1isize: bb8, otherwise: bb11;" ∧
  ops map_dispatch_with_slab 8 = some "residual = copy (_6 as variant ControlFlow::Break)._0; _10 = copy residual; _0 = impl_FromResidual_Option_for_Option::from_residual<T>[TraitClause0](move _10) -> bb9 (unwind: bb12);" ∧
  ops ffi_bpftime_map_lookup_elem 0 = some "_4 = copy fd; _5 = copy key; _8 = const 0i32; _7 = &mut _8; _6 = &two-phase-mut (*_7); _3 = map_lookup<'6>(move _4, move _5, const -1i32, move _6) -> bb1 (unwind: bb2);" ∧
  Requires ffi_bpftime_map_update_elem 0 1 "map::dispatch::map_apply" 0 "core::ptr::const_ptr::cast_mut" ∧
  ops ffi_bpftime_map_update_elem 0 = some "_5 = copy fd; _6 = copy key; _8 = copy val; _7 = cast_mut<u8>(move _8) -> bb1 (unwind: bb3);" ∧
  ops ffi_bpftime_map_update_elem 1 = some "_9 = copy flags; _0 = map_apply(move _5, const 1u32, move _6, move _7, move _9, const true) -> bb2 (unwind: bb3);" ∧
  Requires map_dispatch_map_lookup 0 1 "core::option::unwrap_or_default" 0 "map::dispatch::with_slab" ∧
  Requires map_dispatch_map_apply 0 2 "core::option::unwrap_or" 0 "map::dispatch::with_slab" ∧
  ops map_dispatch_map_apply 2 = some "_16 = wrap.-(read bpftime_runtime::sys::abi::ENOENT); _0 = core::option::{Option<T>[TraitClause0]}::unwrap_or<i64>[{built_in impl Sized for i64}, {built_in impl Destruct for i64}](move _7, move _16) -> bb3 (unwind: bb4);" ∧
  Requires ffi_bpftime_get_array_map_raw_data 0 2 "core::option::unwrap_or_default" 0 "map::dispatch::with_slab" ∧
  Requires ffi_bpftime_get_array_map_raw_data 0 2 "core::option::unwrap_or_default" 1 "core::option::flatten" ∧
  ops ffi_bpftime_get_array_map_raw_data 0 = some "_4 = copy fd; _5 = bpftime_runtime::ffi::bpftime_get_array_map_raw_data::{closure} {  }; _3 = with_slab<Option<*mut u8>[{built_in impl Sized for *mut u8}], bpftime_runtime::ffi::bpftime_get_array_map_raw_data::{closure}>[{built_in impl Sized for Option<*mut u8>[{built_in impl Sized for *mut u8}]}, {built_in impl Sized for bpftime_runtime::ffi::bpftime_get_array_map_raw_data::{closure}}, for<'_0_1 where Slab: '_0_1> {impl FnOnce<(View<'_0, Slab>[{built_in impl Sized for Slab}],)> for bpftime_runtime::ffi::bpftime_get_array_map_raw_data::{closure}}<'1>](move _4, move _5) -> bb1 (unwind: bb4);" ∧
  Requires ffi_bpftime_get_array_map_raw_data_call_once 0 5 "core::bool::then" 1 "Switch" ∧
  Requires ffi_bpftime_get_array_map_raw_data_call_once 2 5 "core::bool::then" 3 "Goto" ∧
  Excludes ffi_bpftime_get_array_map_raw_data_call_once 4 3 "Goto" ∧
  ops ffi_bpftime_get_array_map_raw_data_call_once 1 = some "_6 = copy (*_7).plan.ty; _5 = move _6 == read ARRAY; if move _5 -> bb2 else -> bb4;" ∧
  ops ffi_bpftime_get_array_map_raw_data_call_once 3 = some "_9 = copy (*_10).plan.bytes; _4 = move _9 != const 0usize; goto bb5;" ∧
  ops ffi_bpftime_get_array_map_raw_data_call_once 4 = some "_4 = const false; goto bb5;" ∧
  ops ffi_bpftime_get_array_map_raw_data_call_once 5 = some "_13 = &slab; _12 = bpftime_runtime::ffi::bpftime_get_array_map_raw_data::{closure}::{closure} { _0: move _13 }; _0 = then<*mut u8, bpftime_runtime::ffi::bpftime_get_array_map_raw_data::{closure}::{closure}<'73, '74, '75>>[{built_in impl Sized for *mut u8}, {built_in impl Sized for bpftime_runtime::ffi::bpftime_get_array_map_raw_data::{closure}::{closure}<'73, '74, '75>}, {impl FnOnce<()> for bpftime_runtime::ffi::bpftime_get_array_map_raw_data::{closure}::{closure}<'_0, '_1, '_2>}<'73, '74, '75>, {built_in impl Destruct for bpftime_runtime::ffi::bpftime_get_array_map_raw_data::{closure}::{closure}<'73, '74, '75>}](move _4, move _12) -> bb6 (unwind: bb7);" ∧
  ops ffi_bpftime_get_array_map_raw_data_Closure_call_once 0 = some "_3 = &(*_1._0); _0 = bpftime_runtime::shm::segment::{View<'a, Slab>[{built_in impl Sized for Slab}]}::data<'13, '17>(move _3) -> bb1 (unwind: bb2);"

theorem dispatchOrder : DispatchOrder :=
  ⟨requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 8] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 6, 7, 8] [1, 3] (by decide +kernel),
   excludes_walk [2, 6] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 6] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 4, 5, 6] [1, 2] (by decide +kernel),
   excludes_walk [4, 5, 6] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 2, 6, 9, 10, 11, 14, 15] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 24] [1, 2, 6, 9, 10, 11, 14, 15] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 18, 23, 24] [1, 2, 6, 9, 10, 11, 14, 15] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 23, 24] [1, 2, 6, 9, 10, 11, 14, 15] (by decide +kernel),
   excludes_walk [13, 18, 23] (by decide +kernel),
   excludes_walk [16, 17, 18, 23, 24] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 23, 24, 25, 26] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 21, 22, 23, 24, 25, 26] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 19, 20, 21, 22, 23, 24, 25, 26] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] (by decide +kernel),
   excludes_walk [21, 22, 25] (by decide +kernel),
   rfl, rfl,
   excludes_walk [15, 16, 22, 25, 26] (by decide +kernel),
   rfl, rfl,
   excludes_walk [18, 19, 22, 25, 26] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 18, 20, 21] [1, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 18, 20, 21] [1, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 18, 19, 20, 21] [1, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19, 20, 21] [1, 3, 4, 5, 6, 7, 8, 11, 12] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 18, 19, 20, 21] [1, 3, 4, 5, 6, 7, 8, 11, 12, 13] (by decide +kernel),
   excludes_walk [2, 18] (by decide +kernel),
   excludes_walk [2, 18] (by decide +kernel),
   excludes_walk [8, 11, 12, 13, 14, 15, 16, 17, 18, 21] (by decide +kernel),
   excludes_walk [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14] [1, 2, 3] (by decide +kernel),
   excludes_walk [8, 9, 10, 12, 13, 14] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0] [1] (by decide +kernel),
   rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 4] [1] (by decide +kernel),
   rfl,
   requires_of_cut [0, 1, 7] [1, 4] (by decide +kernel),
   requires_of_cut [2, 3, 7] [3] (by decide +kernel),
   excludes_walk [4, 5, 6, 7] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl⟩

end Flow
