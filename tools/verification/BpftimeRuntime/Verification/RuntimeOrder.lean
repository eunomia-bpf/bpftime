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
  Requires shm_segment_vcpus 0 1 "core::option::unwrap_or_default" 0 "core::slice::get" ∧
  ops shm_segment_vcpus 0 = some "_5 = &(*self).vcpu; _4 = unsize_cast<&'19 [RawLock], 1024usize>(move _5); _8 = copy (*self).cpus; _7 = cast<usize>(move _8); _6 = RangeTo { end: move _7 }; _3 = core::slice::{[T]}::get<'23, RawLock, RangeTo<usize>[{built_in impl Sized for usize}]>[{built_in impl Sized for RawLock}, {built_in impl Sized for RangeTo<usize>[{built_in impl Sized for usize}]}, impl_SliceIndex_slice_for_RangeTo_usize<RawLock>[{built_in impl Sized for RawLock}]](move _4, move _6) -> bb1 (unwind: bb3);" ∧
  Requires shm_lock_bpftime_shm_lock_try_acquire 0 2 "core::option::is_some" 0 "sys::lock::take" ∧
  Requires shm_lock_acquire 0 1 "Return" 0 "shm::lock::acquire_with_retries" ∧
  ops shm_lock_acquire 0 = some "_2 = &(*self); _0 = acquire_with_retries<'18>(move _2, read DEFAULT_TRYLOCK_ATTEMPTS) -> bb1 (unwind: bb2);" ∧
  Requires shm_lock_acquire_with_retries 0 1 "shm::lock::retry" 0 "core::cmp::impls::max" ∧
  ops shm_lock_acquire_with_retries 0 = some "_3 = &(*self); _5 = copy attempts; _4 = impl_Ord_for_u8::max(move _5, const 1u8) -> bb1 (unwind: bb3);" ∧
  ops shm_lock_acquire_with_retries 1 = some "_6 = Option::None {  }; _0 = retry<'40, '41>(move _3, move _4, move _6) -> bb2 (unwind: bb3);" ∧
  Requires shm_lock_acquire_stripe 0 1 "Return" 0 "shm::lock::retry" ∧
  ops shm_lock_acquire_stripe 0 = some "_3 = &(*self); _5 = &(*generation); _4 = Option::Some { _0: move _5 }; _0 = retry<'42, '43>(move _3, read DEFAULT_TRYLOCK_ATTEMPTS, move _4) -> bb1 (unwind: bb2);" ∧
  Requires shm_lock_retry 0 7 "core::iter::range::next" 2 "core::iter::range::next" ∧
  Requires shm_lock_retry 0 19 "core::iter::range::next" 7 "core::iter::range::next" ∧
  Requires shm_lock_retry 0 21 "sys::lock::take" 19 "core::iter::range::next" ∧
  Requires shm_lock_retry 0 44 "Goto" 42 "shm::lock::skipped" ∧
  Requires shm_lock_retry 42 45 "Return" 44 "Goto" ∧
  Requires shm_lock_retry 38 42 "shm::lock::skipped" 39 "core::option::eq" ∧
  Excludes shm_lock_retry 23 42 "shm::lock::skipped" ∧
  Excludes shm_lock_retry 42 21 "sys::lock::take" ∧
  ops shm_lock_retry 41 = some "goto bb42;" ∧
  ops shm_lock_retry 42 = some "_55 = skipped() -> bb43 (unwind: bb54);" ∧
  ops shm_lock_retry 0 = some "_5 = &stripe; generation = bpftime_runtime::shm::lock::{RawLock}::retry::{closure} { _0: move _5 }; _7 = Range { start: const 0u8, end: read DEFAULT_TRYLOCK_ATTEMPTS }; _6 = impl_IntoIterator_for_T::into_iter<Range<u8>[{built_in impl Sized for u8}]>[{built_in impl Sized for Range<u8>[{built_in impl Sized for u8}]}, impl_Iterator_for_Range<u8>[{built_in impl Sized for u8}, impl_Step_for_u8]](move _7) -> bb1 (unwind: bb54);" ∧
  ops shm_lock_retry 3 = some "_12 = @discriminant(_9); switch move _12 -> 0isize: bb42, 1isize: bb4, otherwise: bb53;" ∧
  ops shm_lock_retry 5 = some "_18 = copy attempts; _17 = Range { start: const 0u8, end: move _18 }; _16 = impl_IntoIterator_for_T::into_iter<Range<u8>[{built_in impl Sized for u8}]>[{built_in impl Sized for Range<u8>[{built_in impl Sized for u8}]}, impl_Iterator_for_Range<u8>[{built_in impl Sized for u8}, impl_Step_for_u8]](move _17) -> bb6 (unwind: bb54);" ∧
  ops shm_lock_retry 8 = some "_23 = @discriminant(_20); switch move _23 -> 0isize: bb38, 1isize: bb9, otherwise: bb52;" ∧
  ops shm_lock_retry 4 = some "_14 = &generation; _15 = (); before = {impl Fn<()> for bpftime_runtime::shm::lock::{RawLock}::retry::{closure}<'_0, '_1, '_2, '_3>}::call<'114, '115, '116, '117, '135>(move _14, move _15) -> bb5 (unwind: bb54);" ∧
  ops shm_lock_retry 9 = some "i = copy (_20 as variant Option::Some)._0; _27 = &stripe; _26 = is_some<'169, &'155 Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]>[{built_in impl Sized for &'155 Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}](move _27) -> bb10 (unwind: bb54);" ∧
  ops shm_lock_retry 10 = some "if move _26 -> bb11 else -> bb15;" ∧
  ops shm_lock_retry 11 = some "_28 = copy i; _29 = mul_with_overflow<u8>[{built_in impl Sized for u8}, impl_Copy_for_u8](copy _28, const 3u8) -> bb12 (unwind: bb14);" ∧
  ops shm_lock_retry 15 = some "_30 = copy i; delay = impl_Ord_for_u8::min(move _30, const 1u8) -> bb16 (unwind: bb54);" ∧
  ops shm_lock_retry 17 = some "_33 = copy delay; _32 = Range { start: const 0u8, end: move _33 }; _31 = impl_IntoIterator_for_T::into_iter<Range<u8>[{built_in impl Sized for u8}]>[{built_in impl Sized for Range<u8>[{built_in impl Sized for u8}]}, impl_Iterator_for_Range<u8>[{built_in impl Sized for u8}, impl_Step_for_u8]](move _32) -> bb18 (unwind: bb54);" ∧
  ops shm_lock_retry 20 = some "_38 = @discriminant(_35); switch move _38 -> 0isize: bb21, 1isize: bb49, otherwise: bb51;" ∧
  ops shm_lock_retry 22 = some "_42 = @discriminant(_40); switch move _42 -> 1isize: bb23, otherwise: bb31;" ∧
  ops shm_lock_retry 23 = some "guard = move (_40 as variant Option::Some)._0; _44 = move guard; _0 = Result::Ok { _0: move _44 }; conditional_drop[impl_Destruct_for_ShmLockGuard::drop_glue<'241, '242>] _44 -> bb24 (unwind: bb27);" ∧
  ops shm_lock_retry 40 = some "if move _49 -> bb41 else -> bb46;" ∧
  ops shm_lock_retry 32 = some "_46 = &stripe; _45 = is_none<'266, &'252 Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]>[{built_in impl Sized for &'252 Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}](move _46) -> bb33 (unwind: bb54);" ∧
  ops shm_lock_retry 33 = some "if move _45 -> bb34 else -> bb47;" ∧
  ops shm_lock_retry 34 = some "_48 = &(*self); _47 = ready<'318>(move _48) -> bb35 (unwind: bb54);" ∧
  ops shm_lock_retry 35 = some "if move _47 -> bb36 else -> bb37;" ∧
  ops shm_lock_retry 38 = some "_52 = &generation; _53 = (); _51 = {impl Fn<()> for bpftime_runtime::shm::lock::{RawLock}::retry::{closure}<'_0, '_1, '_2, '_3>}::call<'170, '171, '172, '173, '191>(move _52, move _53) -> bb39 (unwind: bb54);" ∧
  ops shm_lock_retry 39 = some "_50 = &_51; _54 = &before; _49 = impl_PartialEq_Option_for_Option::eq<'198, '199, u32>[{built_in impl Sized for u32}, impl_PartialEq_u32_for_u32](move _50, move _54) -> bb40 (unwind: bb54);" ∧
  ops shm_lock_retry 46 = some "goto bb2;" ∧
  ops shm_lock_retry 49 = some "_39 = spin_loop() -> bb50 (unwind: bb54);" ∧
  ops shm_lock_retry 44 = some "_57 = wrap.-(read bpftime_runtime::sys::abi::EBUSY); _56 = cast<i32>(move _57); _0 = Result::Err { _0: move _56 }; goto bb45;" ∧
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
   rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   requires_of_cut [0, 1, 2, 54] [1, 2, 3, 4, 5, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 42, 43, 44, 45, 53, 54] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 18] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 38, 39, 40, 41, 42, 43, 44, 45, 46, 52, 53, 54] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 18, 19, 20] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54] [1, 2, 3, 42, 43] (by decide +kernel),
   requires_of_cut [42, 43, 44, 54] [43, 44] (by decide +kernel),
   requires_of_cut [38, 39, 54] [39, 40, 41] (by decide +kernel),
   excludes_walk [23, 24, 25, 26, 27, 28, 29, 30, 45, 54] (by decide +kernel),
   excludes_walk [42, 43, 44, 45, 54] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl,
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
  ops attach_owner_slots 2 = some "_15 = read bpftime_runtime::attach::owner::{Context}::slots::{promoted_const}<'17>; _8 = &(*_15); _7 = &(*_8); _0 = unsize_cast<&'19 [bpftime_runtime::attach::owner::Slot], 0usize>(move _7); // Either the writer or a reader lease pins this mapping. goto bb6;" ∧
  ops attach_owner_slots 1 = some "_6 = copy count; _5 = move _6 == const 0usize; if move _5 -> bb2 else -> bb3;" ∧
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
  Requires attach_scope 0 9 "Indirect" 3 "core::option::map_or" ∧
  Requires attach_scope 5 9 "Indirect" 7 "core::sync::atomic::store" ∧
  Requires attach_scope 9 12 "Return" 10 "Drop" ∧
  ops attach_scope 4 = some "_12 = copy head; frame = LeaseFrame { _0: move _7, _1: move _8, _2: move _12 }; _13 = @discriminant(head); switch move _13 -> 1isize: bb5, otherwise: bb9;" ∧
  ops attach_scope 9 = some "_21 = move f; _22 = (); _0 = TraitClause2::call_once(move _21, move _22) -> bb10 (unwind: bb13);" ∧
  ops attach_scope 10 = some "conditional_drop[impl_Destruct_for_LeaseFrame::drop_glue<'368, '369>] frame -> bb11 (unwind: bb17);" ∧
  Requires attach_drop 0 2 "Goto" 1 "core::sync::atomic::store" ∧
  Requires attach_drop 1 3 "core::sync::atomic::fetch_sub" 2 "Goto" ∧
  ops attach_drop 2 = some "goto bb3;" ∧
  Requires attach_drop 0 4 "Return" 3 "core::sync::atomic::fetch_sub" ∧
  ops attach_drop 0 = some "_ = (*self)._2; _2 = @discriminant((*self)._2); switch move _2 -> 1isize: bb1, otherwise: bb3;" ∧
  ops attach_drop 1 = some "head = copy ((*self)._2 as variant Option::Some)._0; _5 = &(*head); _6 = copy (*self)._1; _7 = core::sync::atomic::Ordering::Release {  }; _4 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::store<'44, c_void>[{built_in impl Sized for c_void}](move _5, move _6, move _7) -> bb2 (unwind: bb5);" ∧
  ops attach_drop 3 = some "_9 = &(*(*self)._0)._0; _10 = core::sync::atomic::Ordering::AcqRel {  }; _8 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::fetch_sub<'51>(move _9, const 1u64, move _10) -> bb4 (unwind: bb5);" ∧
  Requires attach_owner_run_link 0 3 "attach::with_lease" 0 "core::sync::atomic::load" ∧
  Excludes attach_owner_run_link 2 3 "attach::with_lease" ∧
  ops attach_owner_run_link 1 = some "if move _4 -> bb2 else -> bb3;" ∧
  ops attach_owner_run_link 2 = some "_0 = Result::Err { _0: read MISSING }; goto bb5;" ∧
  Requires attach_owner_run_link_call_once 0 8 "core::sync::atomic::load" 1 "core::slice::get" ∧
  Requires attach_owner_run_link_call_once 0 8 "core::sync::atomic::load" 5 "core::sync::atomic::load" ∧
  Requires attach_owner_run_link_call_once 0 13 "Switch" 9 "core::ptr::mut_ptr::as_ref" ∧
  Requires attach_owner_run_link_call_once 0 36 "helper::probe::with_window" 18 "core::slice::iter::all" ∧
  Requires attach_owner_run_link_call_once 0 36 "helper::probe::with_window" 35 "core::cell::replace" ∧
  Requires attach_owner_run_link_call_once 36 52 "Return" 37 "core::cell::set" ∧
  Excludes attach_owner_run_link_call_once 49 8 "core::sync::atomic::load" ∧
  ops attach_owner_run_link_call_once 4 = some "_13 = @discriminant(_4); switch move _13 -> 0isize: bb5, 1isize: bb49, otherwise: bb53;" ∧
  ops attach_owner_run_link_call_once 49 = some "residual_14 = copy (_4 as variant ControlFlow::Break)._0; _15 = copy residual_14; _0 = impl_FromResidual_Result_for_Result::from_residual<u64, i32, i32>[{built_in impl Sized for u64}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _15) -> bb50 (unwind: bb54);" ∧
  Excludes attach_owner_run_link_call_once 7 8 "core::sync::atomic::load" ∧
  ops attach_owner_run_link_call_once 7 = some "_0 = Result::Err { _0: read MISSING }; goto bb51;" ∧
  Excludes attach_owner_run_link_call_once 45 36 "helper::probe::with_window" ∧
  ops attach_owner_run_link_call_once 12 = some "_30 = @discriminant(_26); switch move _30 -> 0isize: bb13, 1isize: bb45, otherwise: bb48;" ∧
  ops attach_owner_run_link_call_once 45 = some "residual_31 = copy (_26 as variant ControlFlow::Break)._0; _32 = copy residual_31; _0 = impl_FromResidual_Result_for_Result::from_residual<u64, i32, i32>[{built_in impl Sized for u64}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _32) -> bb46 (unwind: bb54);" ∧
  Excludes attach_owner_run_link_call_once 21 36 "helper::probe::with_window" ∧
  Excludes attach_owner_run_link_call_once 41 36 "helper::probe::with_window" ∧
  ops attach_owner_run_link_call_once 27 = some "_62 = @discriminant(_56); switch move _62 -> 0isize: bb28, 1isize: bb41, otherwise: bb44;" ∧
  ops attach_owner_run_link_call_once 41 = some "residual_63 = copy (_56 as variant ControlFlow::Break)._0; _64 = copy residual_63; _0 = impl_FromResidual_Result_for_Result::from_residual<u64, i32, i32>[{built_in impl Sized for u64}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _64) -> bb42 (unwind: bb54);" ∧
  ops attach_owner_run_link_call_once 6 = some "_21 = copy (*_1._1); _17 = move _18 != move _21; if move _17 -> bb7 else -> bb8;" ∧
  ops attach_owner_run_link_call_once 13 = some "val_33 = copy (_26 as variant ControlFlow::Continue)._0; link = copy val_33; _36 = copy (*link).target_pid; _35 = move _36 > const 0i32; if move _35 -> bb14 else -> bb16;" ∧
  ops attach_owner_run_link_call_once 14 = some "_37 = copy (*link).target_pid; _38 = local_pid() -> bb15 (unwind: bb54);" ∧
  ops attach_owner_run_link_call_once 15 = some "wrong_pid = move _37 != move _38; goto bb17;" ∧
  ops attach_owner_run_link_call_once 17 = some "_44 = &(*link).bindings; _43 = unsize_cast<&'311 [(i32, u64)], 3usize>(move _44); _42 = iter<'315, (i32, u64)>[{built_in impl Sized for (i32, u64)}](move _43) -> bb18 (unwind: bb54);" ∧
  ops attach_owner_run_link_call_once 18 = some "_41 = &two-phase-mut _42; _45 = bpftime_runtime::attach::owner::run_link::{closure}::{closure} {  }; _40 = impl_Iterator_for_Iter::all<'387, '489, (i32, u64), bpftime_runtime::attach::owner::run_link::{closure}::{closure}<'388, '389, '390, '391, '387>>[{built_in impl Sized for (i32, u64)}, {built_in impl Sized for bpftime_runtime::attach::owner::run_link::{closure}::{closure}<'388, '389, '390, '391, '387>}, {built_in impl Sized for Iter<'387, (i32, u64)>[{built_in impl Sized for (i32, u64)}]}, {impl FnMut<(&'_4 (i32, u64),)> for bpftime_runtime::attach::owner::run_link::{closure}::{closure}<'_0, '_1, '_2, '_3, '_4>}<'388, '389, '390, '391, '387>](move _41, move _45) -> bb19 (unwind: bb54);" ∧
  ops attach_owner_run_link_Closure_call_mut 0 = some "_3 = noretag move tupled_args._0; id = copy (*_3)._0; tk = copy (*_3)._1; _6 = copy tk; _8 = copy id; _7 = fd_ticket(move _8) -> bb1 (unwind: bb2);" ∧
  ops attach_owner_run_link_Closure_call_mut 1 = some "_0 = move _6 == move _7; return;" ∧
  ops attach_owner_run_link_call_once 19 = some "stale = ~(move _40); _46 = copy wrong_pid; if move _46 -> bb21 else -> bb20;" ∧
  ops attach_owner_run_link_call_once 20 = some "_47 = copy stale; if move _47 -> bb21 else -> bb22;" ∧
  ops attach_owner_run_link_call_once 21 = some "_0 = Result::Err { _0: read MISSING }; goto bb43;" ∧
  Requires attach_owner_run_link_Closure_call_once 0 1 "Return" 0 "prog::vm::rs_exec"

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
   requires_of_cut [0, 1, 2, 3, 17, 18, 19] [1, 2, 3, 4] (by decide +kernel),
   requires_of_cut [5, 6, 7, 14, 15, 17, 18, 19] [6, 7, 8] (by decide +kernel),
   requires_of_cut [9, 10, 13, 14, 15, 16, 17, 18, 19] [10, 11] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0, 1, 3, 4, 5] [1] (by decide +kernel),
   requires_of_cut [1, 2, 5] [2] (by decide +kernel),
   rfl,
   requires_of_cut [0, 1, 2, 3, 5] [3] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   excludes_walk [2, 5] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 54] [1, 2, 3, 4, 5, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 49, 50, 51, 52, 53, 54] [1, 2, 3, 4, 5, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 49, 50, 51, 52, 53, 54] [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54] [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54] [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35] (by decide +kernel),
   requires_of_cut [36, 37, 54] [37, 38, 39, 40] (by decide +kernel),
   excludes_walk [49, 50, 51, 52, 54] (by decide +kernel),
   rfl, rfl,
   excludes_walk [7, 51, 52] (by decide +kernel),
   rfl,
   excludes_walk [45, 46, 47, 51, 52, 54] (by decide +kernel),
   rfl, rfl,
   excludes_walk [21, 43, 47, 51, 52] (by decide +kernel),
   excludes_walk [41, 42, 43, 47, 51, 52, 54] (by decide +kernel),
   rfl, rfl,
   rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel)⟩

def TeardownOrder : Prop :=
  Requires attach_owner_ops_register_attach_locked 0 31 "core::mem::maybe_uninit::write" 0 "attach::owner::live" ∧
  Requires attach_owner_ops_register_attach_locked 0 31 "core::mem::maybe_uninit::write" 24 "core::slice::get" ∧
  Requires attach_owner_ops_register_attach_locked 0 34 "core::sync::atomic::store" 31 "core::mem::maybe_uninit::write" ∧
  Requires attach_owner_ops_register_attach_locked 0 56 "core::sync::atomic::store" 50 "core::slice::get" ∧
  Excludes attach_owner_ops_register_attach_locked 26 31 "core::mem::maybe_uninit::write" ∧
  ops attach_owner_ops_register_attach_locked 25 = some "_74 = @discriminant(_69); switch move _74 -> 0isize: bb26, 1isize: bb27, otherwise: bb38;" ∧
  ops attach_owner_ops_register_attach_locked 26 = some "_0 = read NOMEM; // WRITER initializes one unpublished slot. A single release publishes all aliases. goto bb54;" ∧
  Excludes attach_owner_ops_register_attach_locked 52 56 "core::sync::atomic::store" ∧
  ops attach_owner_ops_register_attach_locked 51 = some "_60 = @discriminant(_52); switch move _60 -> 0isize: bb52, 1isize: bb56, otherwise: bb58;" ∧
  ops attach_owner_ops_register_attach_locked 52 = some "_0 = read NOMEM; goto bb53;" ∧
  Requires attach_attach 0 66 "core::sync::atomic::store" 1 "core::num::checked_add" ∧
  Requires attach_attach 0 66 "core::sync::atomic::store" 8 "attach::owner::local" ∧
  Requires attach_attach 0 66 "core::sync::atomic::store" 30 "core::ptr::non_null::as_ref" ∧
  Excludes attach_attach 62 66 "core::sync::atomic::store" ∧
  ops attach_attach 61 = some "_93 = copy rc; _92 = move _93 < const 0i32; if move _92 -> bb62 else -> bb65;" ∧
  ops attach_attach 62 = some "_95 = copy mem; _94 = bpftime_runtime::attach::discard<Member>[{built_in impl Sized for Member}](move _95) -> bb63 (unwind: bb84);" ∧
  ops attach_busy 1 = some "_7 = copy word; _6 = cast<u32>(move _7); _5 = move _6 != const 0u32; if move _5 -> bb2 else -> bb5;" ∧
  ops attach_busy 2 = some "_10 = copy word; _11 = cast<u32>(const 32i32); _12 = move _11 < const 64u32; assert assert(move _12 == true) (overflow) -> bb3 (unwind: bb7);" ∧
  ops attach_busy 3 = some "_9 = move _10 wrap.>> const 32i32; _8 = cast<u32>(move _9); _15 = &PROCESS; _14 = &(*_15).fork_gen; _16 = core::sync::atomic::Ordering::Relaxed {  }; _13 = core::sync::atomic::{Atomic<u32>[{built_in impl Sized for u32}, impl_AtomicPrimitive_for_u32]}::load<'16>(move _14, move _16) -> bb4 (unwind: bb7);" ∧
  ops attach_busy 4 = some "_0 = move _8 == move _13; goto bb6;" ∧
  ops attach_busy 5 = some "_0 = const false; goto bb6;" ∧
  Requires attach_owner_attach 0 13 "attach::owner::prepare" 6 "attach::owner::uprobe_pid" ∧
  Requires attach_owner_attach 0 45 "core::sync::atomic::store" 40 "core::slice::get" ∧
  Requires attach_owner_attach 0 59 "attach::busy" 58 "core::sync::atomic::store" ∧
  Requires attach_owner_attach 0 63 "attach::discard" 59 "attach::busy" ∧
  Excludes attach_owner_attach 12 45 "core::sync::atomic::store" ∧
  ops attach_owner_attach 11 = some "_35 = copy skip; if move _35 -> bb12 else -> bb13;" ∧
  ops attach_owner_attach 12 = some "_36 = Owner::Empty { _0: const 0i32 }; _0 = Result::Ok { _0: move _36 }; goto bb84;" ∧
  Excludes attach_owner_attach 66 45 "core::sync::atomic::store" ∧
  ops attach_owner_attach 43 = some "_129 = @discriminant(_121); switch move _129 -> 0isize: bb44, 1isize: bb66, otherwise: bb69;" ∧
  ops attach_owner_attach 66 = some "residual_130 = copy (_121 as variant ControlFlow::Break)._0; _131 = copy residual_130; _0 = impl_FromResidual_Result_for_Result::from_residual<Owner, i32, i32>[{built_in impl Sized for Owner}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _131) -> bb67 (unwind: bb95);" ∧
  Excludes attach_owner_attach 61 63 "attach::discard" ∧
  ops attach_owner_attach 60 = some "if move _171 -> bb61 else -> bb62;" ∧
  ops attach_owner_attach 61 = some "goto bb65;" ∧
  Requires attach_detach 0 9 "core::sync::atomic::swap" 4 "attach::busy" ∧
  Requires attach_detach 0 10 "attach::busy" 9 "core::sync::atomic::swap" ∧
  Requires attach_detach 0 23 "attach::discard" 10 "attach::busy" ∧
  Requires attach_detach 0 23 "attach::discard" 20 "Switch" ∧
  Excludes attach_detach 6 9 "core::sync::atomic::swap" ∧
  ops attach_detach 5 = some "if move _18 -> bb6 else -> bb8;" ∧
  ops attach_detach 6 = some "_0 = read bpftime_runtime::attach::BUSY; // Withdraw before the final reader check. A racing reader either // pins the old list or sees the new successor. goto bb7;" ∧
  Excludes attach_detach 21 23 "attach::discard" ∧
  ops attach_detach 21 = some "_42 = &(*slot); _43 = copy ptr; _44 = core::sync::atomic::Ordering::Release {  }; _41 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::store<'8203, Member>[{built_in impl Sized for Member}](move _42, move _43, move _44) -> bb22 (unwind: bb32);" ∧
  ops attach_detach 11 = some "if move _27 -> bb12 else -> bb13;" ∧
  ops sys_abi_EBUSY 0 = some "_0 = const 16i64; return;" ∧
  ops attach_BUSY 0 = some "_2 = read bpftime_runtime::sys::abi::EBUSY == const -9223372036854775808i64; assert assert(move _2 == false) (overflow_neg) -> bb1 (unwind: bb2);" ∧
  ops attach_BUSY 1 = some "_1 = wrap.-(read bpftime_runtime::sys::abi::EBUSY); _0 = cast<i32>(move _1); return;" ∧
  ops attach_detach 12 = some "rc = read bpftime_runtime::attach::BUSY; goto bb20;" ∧
  ops attach_detach 20 = some "_40 = copy rc; _39 = move _40 < const 0i32; if move _39 -> bb21 else -> bb23;" ∧
  Requires attach_detach 0 21 "core::sync::atomic::store" 9 "core::sync::atomic::swap" ∧
  Requires attach_detach 20 22 "Goto" 21 "core::sync::atomic::store" ∧
  Requires attach_detach 21 26 "Return" 22 "Goto" ∧
  Excludes attach_detach 23 21 "core::sync::atomic::store" ∧
  ops attach_detach 23 = some "_46 = copy ptr; _45 = bpftime_runtime::attach::discard<Member>[{built_in impl Sized for Member}](move _46) -> bb24 (unwind: bb32);" ∧
  ops attach_detach 8 = some "_21 = &(*slot); _23 = &(*mem)._0; _24 = core::sync::atomic::Ordering::Relaxed {  }; _22 = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::load<'2592, Member>[{built_in impl Sized for Member}](move _23, move _24) -> bb9 (unwind: bb32);" ∧
  ops attach_detach 9 = some "_25 = core::sync::atomic::Ordering::SeqCst {  }; ptr = core::sync::atomic::{Atomic<*mut T>[{built_in impl Sized for *mut T}, {impl AtomicPrimitive for *mut T}<T>[TraitClause0]]}::swap<'2596, Member>[{built_in impl Sized for Member}](move _21, move _22, move _25) -> bb10 (unwind: bb32);" ∧
  ops attach_detach 22 = some "goto bb25;" ∧
  ops attach_detach 25 = some "_0 = copy rc; conditional_drop[{built_in impl Destruct for T1}::drop_glue<'9347>] disarm -> bb26 (unwind: bb33);" ∧
  Requires attach_reclaim_states_call_mut 0 7 "attach::with" 1 "core::ptr::mut_ptr::is_null" ∧
  Requires attach_reclaim_states_call_mut 0 4 "Goto" 3 "attach::busy" ∧
  Requires attach_reclaim_states_call_mut 3 7 "attach::with" 4 "Goto" ∧
  ops attach_reclaim_states_call_mut 2 = some "if move _6 -> bb3 else -> bb5;" ∧
  ops attach_reclaim_states_call_mut 3 = some "_11 = &(*n).calls.active; _10 = bpftime_runtime::attach::{ExecutionCount}::busy<'25>(move _11) -> bb4 (unwind: bb12);" ∧
  Excludes attach_reclaim_states_call_mut 9 7 "attach::with" ∧
  ops attach_reclaim_states_call_mut 9 = some "_13 = read bpftime_runtime::attach::BUSY; goto bb10;" ∧
  ops attach_reclaim_states_call_mut 4 = some "ok = ~(move _10); goto bb6;" ∧
  ops attach_reclaim_states_call_mut 5 = some "ok = const false; goto bb6;" ∧
  ops attach_reclaim_states_call_mut 6 = some "_12 = copy rc; _14 = copy ok; if move _14 -> bb7 else -> bb9;" ∧
  Requires attach_reclaim 0 9 "attach::discard" 5 "core::ptr::mut_ptr::is_null" ∧
  Requires attach_reclaim 0 9 "attach::discard" 8 "core::cell::replace" ∧
  ops attach_reclaim 6 = some "if move _9 -> bb7 else -> bb11;" ∧
  Requires attach_owner_reset 0 36 "core::iter::traits::iterator::Iterator::for_each" 25 "attach::busy" ∧
  Requires attach_owner_reset 0 40 "core::iter::traits::iterator::Iterator::for_each" 25 "attach::busy" ∧
  Requires attach_owner_reset 0 41 "core::bool::then" 25 "attach::busy" ∧
  Excludes attach_owner_reset 27 40 "core::iter::traits::iterator::Iterator::for_each" ∧
  ops attach_owner_reset 27 = some "_68 = &CTX; _67 = &(*_68).len; _70 = &backends; _69 = impl_ExactSizeIterator_for_Map::len<'1830, &'1761 Backend, Iter<'1762, UnsafeCell<MaybeUninit<Backend>[{built_in impl Sized for Backend}]>[{built_in impl MetaSized for MaybeUninit<Backend>[{built_in impl Sized for Backend}]}]>[{built_in impl Sized for UnsafeCell<MaybeUninit<Backend>[{built_in impl Sized for Backend}]>[{built_in impl MetaSized for MaybeUninit<Backend>[{built_in impl Sized for Backend}]}]}], bpftime_runtime::attach::owner::{Context}::backends::{closure}<'1763, '1764>>[{built_in impl Sized for Iter<'1762, UnsafeCell<MaybeUninit<Backend>[{built_in impl Sized for Backend}]>[{built_in impl MetaSized for MaybeUninit<Backend>[{built_in impl Sized for Backend}]}]>[{built_in impl Sized for UnsafeCell<MaybeUninit<Backend>[{built_in impl Sized for Backend}]>[{built_in impl MetaSized for MaybeUninit<Backend>[{built_in impl Sized for Backend}]}]}]}, {built_in impl Sized for bpftime_runtime::attach::owner::{Context}::backends::{closure}<'1763, '1764>}, impl_ExactSizeIterator_for_Iter<'1762, UnsafeCell<MaybeUninit<Backend>[{built_in impl Sized for Backend}]>[{built_in impl MetaSized for MaybeUninit<Backend>[{built_in impl Sized for Backend}]}]>[{built_in impl Sized for UnsafeCell<MaybeUninit<Backend>[{built_in impl Sized for Backend}]>[{built_in impl MetaSized for MaybeUninit<Backend>[{built_in impl Sized for Backend}]}]}], {impl FnMut<(&'_0 UnsafeCell<MaybeUninit<Backend>[{built_in impl Sized for Backend}]>[{built_in impl MetaSized for MaybeUninit<Backend>[{built_in impl Sized for Backend}]}],)> for bpftime_runtime::attach::owner::{Context}::backends::{closure}<'_0, '_1>}<'1763, '1764>, {built_in impl Sized for &'1761 Backend}](move _70) -> bb28 (unwind: bb45);" ∧
  Excludes attach_owner_reset 27 41 "core::bool::then" ∧
  ops attach_owner_reset 26 = some "if move _63 -> bb27 else -> bb34;" ∧
  ops attach_owner_reset 31 = some "_0 = read bpftime_runtime::attach::BUSY; // Detach drains patched kernels before releasing their mailbox. goto bb32;" ∧
  Requires attach_owner_reset_call_once_4 0 4 "Return" 3 "sys::linux::munmap"

theorem teardownOrder : TeardownOrder :=
  ⟨requires_of_cut [0] [1, 2, 3, 5, 6, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65] [1, 2, 3, 5, 6, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65] [1, 2, 3, 5, 6, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30, 31, 32, 33] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 53, 54, 55, 59, 60, 61, 62, 63, 64, 65] [1, 2, 3, 5, 6, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 39, 40, 41, 43, 44, 45, 48, 49, 50, 51] (by decide +kernel),
   excludes_walk [26, 54, 55, 64] (by decide +kernel),
   rfl, rfl,
   excludes_walk [52, 53, 54, 55, 64] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 84, 85, 86] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 48, 49, 51, 60, 61, 65] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 78, 79, 80, 81, 82, 83, 84, 85, 86] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 48, 49, 51, 60, 61, 65] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 64, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 48, 49, 51, 60, 61, 65] (by decide +kernel),
   excludes_walk [62, 63, 64, 76, 81, 82, 84, 85, 86] (by decide +kernel),
   rfl, rfl,
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95] [1, 2, 3, 4, 5, 6, 7, 10, 11] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95] [1, 2, 3, 4, 5, 6, 7, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 28, 29, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95] [1, 2, 3, 4, 5, 6, 7, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 28, 29, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 52, 53, 54, 55, 57, 58] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95] [1, 2, 3, 4, 5, 6, 7, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 28, 29, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 52, 53, 54, 55, 57, 58, 59, 60, 62] (by decide +kernel),
   excludes_walk [12, 84, 92, 93] (by decide +kernel),
   rfl, rfl,
   excludes_walk [66, 67, 68, 72, 73, 74, 83, 84, 92, 93, 95] (by decide +kernel),
   rfl, rfl,
   excludes_walk [61, 65, 93] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 7, 26, 30, 31, 32, 33, 34] [1, 2, 4, 5, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 26, 30, 31, 32, 33, 34] [1, 2, 4, 5, 8, 9] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 26, 30, 31, 32, 33, 34] [1, 2, 4, 5, 8, 9, 10, 11, 12, 20] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 26, 27, 28, 29, 30, 31, 32, 33, 34] [1, 2, 4, 5, 8, 9, 10, 11, 12, 20] (by decide +kernel),
   excludes_walk [6, 7, 26, 33] (by decide +kernel),
   rfl, rfl,
   excludes_walk [21, 22, 25, 26, 32, 33, 34] (by decide +kernel),
   rfl, rfl, rfl,
   rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 26, 30, 31, 32, 33, 34] [1, 2, 4, 5, 8, 9, 10, 11, 12, 20] (by decide +kernel),
   requires_of_cut [20, 21, 23, 24, 25, 26, 32, 33, 34] [21] (by decide +kernel),
   requires_of_cut [21, 22, 32, 33, 34] [22, 25] (by decide +kernel),
   excludes_walk [23, 24, 25, 26, 32, 33, 34] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 12] [1, 2, 5, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12] [1, 2, 3] (by decide +kernel),
   requires_of_cut [3, 4, 12] [4, 6] (by decide +kernel),
   rfl, rfl,
   excludes_walk [9, 10, 11, 12] (by decide +kernel),
   rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 13, 14] [1, 2, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14] [1, 2, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 32, 33, 43, 45, 46] [1, 2, 3, 4, 5, 7, 9, 10, 16, 17, 19, 20, 23, 24, 25, 26, 34, 35] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 32, 33, 43, 45, 46] [1, 2, 3, 4, 5, 7, 9, 10, 16, 17, 19, 20, 23, 24, 25, 26, 34, 35, 38, 39] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 32, 33, 43, 45, 46] [1, 2, 3, 4, 5, 7, 9, 10, 16, 17, 19, 20, 23, 24, 25, 26, 34, 35, 38, 39, 40] (by decide +kernel),
   excludes_walk [27, 28, 29, 30, 31, 32, 33, 43, 45, 46] (by decide +kernel),
   rfl,
   excludes_walk [27, 28, 29, 30, 31, 32, 33, 43, 45, 46] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 5] [1, 2, 3] (by decide +kernel)⟩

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
  Requires shm_segment_allocate 0 71 "core::ptr::mut_ptr::write_bytes" 69 "core::mem::drop" ∧
  Excludes shm_segment_allocate 114 7 "shm::lock::acquire_with_retries" ∧
  ops shm_segment_allocate 114 = some "goto bb115;" ∧
  Excludes shm_segment_allocate 3 7 "shm::lock::acquire_with_retries" ∧
  ops shm_segment_allocate 3 = some "goto bb115;" ∧
  Excludes shm_segment_allocate 5 7 "shm::lock::acquire_with_retries" ∧
  ops shm_segment_allocate 5 = some "goto bb115;" ∧
  Excludes shm_segment_allocate 18 44 "Switch" ∧
  ops shm_segment_allocate 18 = some "goto bb25;" ∧
  Excludes shm_segment_allocate 20 44 "Switch" ∧
  ops shm_segment_allocate 20 = some "goto bb25;" ∧
  Excludes shm_segment_allocate 24 44 "Switch" ∧
  ops shm_segment_allocate 24 = some "goto bb25;" ∧
  Excludes shm_segment_allocate 53 62 "core::sync::atomic::store" ∧
  ops shm_segment_allocate 47 = some "_97 = @discriminant(_93); switch move _97 -> 0isize: bb48, 1isize: bb53, otherwise: bb55;" ∧
  ops shm_segment_allocate 53 = some "residual_98 = copy (_93 as variant ControlFlow::Break)._0; _99 = copy residual_98; _0 = impl_FromResidual_Option_for_Option::from_residual<usize>[{built_in impl Sized for usize}](move _99) -> bb54 (unwind: bb101);" ∧
  Excludes shm_segment_allocate 56 50 "core::sync::atomic::store" ∧
  ops shm_segment_allocate 56 = some "goto bb57;" ∧
  ops shm_segment_allocate 1 = some "if move _5 -> bb2 else -> bb114;" ∧
  ops shm_segment_allocate 2 = some "_8 = copy align; _9 = copy size; _7 = move _8 > move _9; if move _7 -> bb3 else -> bb4;" ∧
  ops shm_segment_allocate 4 = some "_11 = copy bytes; _10 = move _11 == const 0usize; if move _10 -> bb5 else -> bb6;" ∧
  ops shm_segment_allocate 7 = some "_16 = &(*_17).lock; _15 = acquire_with_retries<'110>(move _16, const 255u8) -> bb8 (unwind: bb118);" ∧
  ops shm_segment_allocate 17 = some "value = cast<usize>(move _34); _38 = copy value; _39 = ~(const 1usize); span = move _38 & move _39; _41 = copy span; _40 = move _41 < const 8usize; if move _40 -> bb18 else -> bb19;" ∧
  ops shm_segment_allocate 19 = some "_44 = copy span; _43 = move _44 & const 7usize; _42 = move _43 != const 0usize; if move _42 -> bb20 else -> bb21;" ∧
  ops shm_segment_allocate 21 = some "_46 = copy span; _48 = copy size; _49 = copy end; _50 = sub_with_overflow<usize>[{built_in impl Sized for usize}, impl_Copy_for_usize](copy _48, copy _49) -> bb22 (unwind: bb98);" ∧
  ops shm_segment_allocate 23 = some "_47 = move _50._0; _45 = move _46 > move _47; if move _45 -> bb24 else -> bb26;" ∧
  ops shm_segment_allocate 44 = some "_88 = copy tail; _89 = copy end; _87 = move _88 < move _89; if move _87 -> bb45 else -> bb56;" ∧
  ops shm_segment_allocate 45 = some "_95 = &(*self); _96 = copy tail; _94 = bpftime_runtime::sys::shm::{Mapped}::word<'302>(move _95, move _96) -> bb46 (unwind: bb101);" ∧
  ops shm_segment_allocate 50 = some "_102 = move _105._0; _101 = cast<u64>(move _102); _106 = core::sync::atomic::Ordering::Release {  }; _90 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::store<'352>(move _91, move _101, move _106) -> bb51 (unwind: bb101);" ∧
  ops shm_segment_allocate 57 = some "_112 = &(*self); _113 = copy start; _111 = bpftime_runtime::sys::shm::{Mapped}::word<'325>(move _112, move _113) -> bb58 (unwind: bb101);" ∧
  ops shm_segment_allocate 62 = some "_120 = move _123._0; _119 = move _120 | const 1usize; _118 = cast<u64>(move _119); _124 = core::sync::atomic::Ordering::Release {  }; _107 = core::sync::atomic::{Atomic<u64>[{built_in impl Sized for u64}, impl_AtomicPrimitive_for_u64]}::store<'370>(move _108, move _118, move _124) -> bb63 (unwind: bb101);" ∧
  ops shm_segment_allocate 69 = some "_142 = move guard; _141 = core::mem::drop<ShmLockGuard<'415>>[{built_in impl Sized for ShmLockGuard<'415>}, impl_Destruct_for_ShmLockGuard<'415>](move _142) -> bb70 (unwind: bb73);" ∧
  ops shm_segment_allocate 71 = some "_147 = copy bytes; _143 = write_bytes<u8>[{built_in impl Sized for u8}](move _144, const 0u8, move _147) -> bb72 (unwind: bb101);"

theorem allocationOrder : AllocationOrder :=
  ⟨requires_of_cut [0] [1, 2, 4, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 114, 115, 116, 117, 118] [1, 2, 4, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 114, 115, 116, 117, 118] [1, 2, 4, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 25, 94, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 25, 94, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 94, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 94, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61] (by decide +kernel),
   requires_of_cut [45, 46, 47, 48, 49, 50, 52, 53, 54, 55, 89, 93, 94, 101, 102, 106, 116, 117, 118] [46, 47, 48, 49, 50, 51, 57, 58, 59, 60, 61] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118] [1, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 22, 23, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70] (by decide +kernel),
   excludes_walk [114, 115, 116, 117] (by decide +kernel),
   rfl,
   excludes_walk [3, 115, 116, 117] (by decide +kernel),
   rfl,
   excludes_walk [5, 115, 116, 117] (by decide +kernel),
   rfl,
   excludes_walk [18, 25, 94, 106, 116, 117, 118] (by decide +kernel),
   rfl,
   excludes_walk [20, 25, 94, 106, 116, 117, 118] (by decide +kernel),
   rfl,
   excludes_walk [24, 25, 94, 106, 116, 117, 118] (by decide +kernel),
   rfl,
   excludes_walk [53, 54, 89, 93, 94, 101, 102, 106, 116, 117, 118] (by decide +kernel),
   rfl, rfl,
   excludes_walk [56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 89, 93, 94, 101, 102, 106, 116, 117, 118] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl, rfl, rfl, rfl,
   rfl⟩

def ViewOrder : Prop :=
  Requires shm_segment_slab 0 4 "sys::shm::from_region" 0 "sys::shm::payload" ∧
  Requires shm_segment_slab 0 8 "shm::segment::valid" 4 "sys::shm::from_region" ∧
  Requires shm_segment_slab 0 9 "core::option::map" 8 "shm::segment::valid" ∧
  Excludes shm_segment_slab 14 9 "core::option::map" ∧
  ops shm_segment_slab 2 = some "_9 = @discriminant(_4); switch move _9 -> 0isize: bb3, 1isize: bb14, otherwise: bb18;" ∧
  ops shm_segment_slab 14 = some "residual_10 = copy (_4 as variant ControlFlow::Break)._0; _11 = copy residual_10; _0 = impl_FromResidual_Option_for_Option::from_residual<View<'66, Slab>[{built_in impl Sized for Slab}]>[{built_in impl Sized for View<'66, Slab>[{built_in impl Sized for Slab}]}](move _11) -> bb15 (unwind: bb19);" ∧
  Excludes shm_segment_slab 11 9 "core::option::map" ∧
  ops shm_segment_slab 6 = some "_19 = @discriminant(_14); switch move _19 -> 0isize: bb7, 1isize: bb11, otherwise: bb13;" ∧
  ops shm_segment_slab 11 = some "residual_20 = copy (_14 as variant ControlFlow::Break)._0; _21 = copy residual_20; _0 = impl_FromResidual_Option_for_Option::from_residual<View<'118, Slab>[{built_in impl Sized for Slab}]>[{built_in impl Sized for View<'118, Slab>[{built_in impl Sized for Slab}]}](move _21) -> bb12 (unwind: bb19);" ∧
  ops shm_segment_slab 9 = some "_28 = bpftime_runtime::shm::segment::{Mapped}::slab::{closure} { _0: move m }; _0 = core::option::{Option<T>[TraitClause0]}::map<(), View<'194, Slab>[{built_in impl Sized for Slab}], bpftime_runtime::shm::segment::{Mapped}::slab::{closure}<'195, '196, '197, '198>>[{built_in impl Sized for ()}, {built_in impl Sized for View<'194, Slab>[{built_in impl Sized for Slab}]}, {built_in impl Sized for bpftime_runtime::shm::segment::{Mapped}::slab::{closure}<'195, '196, '197, '198>}, {impl FnOnce<((),)> for bpftime_runtime::shm::segment::{Mapped}::slab::{closure}<'_0, '_1, '_2, '_3>}<'195, '196, '197, '198>, {built_in impl Destruct for bpftime_runtime::shm::segment::{Mapped}::slab::{closure}<'195, '196, '197, '198>}](move _23, move _28) -> bb10 (unwind: bb19);" ∧
  Requires shm_segment_entry 0 3 "shm::segment::slab" 0 "shm::handler_manager::handler" ∧
  Requires shm_segment_entry 0 6 "Goto" 3 "shm::segment::slab" ∧
  Excludes shm_segment_entry 10 6 "Goto" ∧
  ops shm_segment_entry 2 = some "_8 = @discriminant(_4); switch move _8 -> 0isize: bb3, 1isize: bb10, otherwise: bb13;" ∧
  ops shm_segment_entry 10 = some "residual_9 = copy (_4 as variant ControlFlow::Break)._0; _10 = copy residual_9; _0 = impl_FromResidual_Option_for_Option::from_residual<(&'266 Handler, View<'267, Slab>[{built_in impl Sized for Slab}])>[{built_in impl Sized for (&'266 Handler, View<'267, Slab>[{built_in impl Sized for Slab}])}](move _10) -> bb11 (unwind: bb14);" ∧
  Excludes shm_segment_entry 7 6 "Goto" ∧
  ops shm_segment_entry 5 = some "_19 = @discriminant(_15); switch move _19 -> 0isize: bb6, 1isize: bb7, otherwise: bb9;" ∧
  ops shm_segment_entry 7 = some "residual_20 = copy (_15 as variant ControlFlow::Break)._0; _21 = copy residual_20; _0 = impl_FromResidual_Option_for_Option::from_residual<(&'410 Handler, View<'411, Slab>[{built_in impl Sized for Slab}])>[{built_in impl Sized for (&'410 Handler, View<'411, Slab>[{built_in impl Sized for Slab}])}](move _21) -> bb8 (unwind: bb14);" ∧
  ops shm_segment_entry 6 = some "val_22 = move (_15 as variant ControlFlow::Continue)._0; _14 = move val_22; _12 = (move _13, move _14); _0 = Option::Some { _0: move _12 }; goto bb12;" ∧
  Requires shm_hash_slot 0 3 "shm::hash::slot_offset" 1 "Switch" ∧
  Requires shm_hash_slot 0 4 "sys::shm::offset" 3 "shm::hash::slot_offset" ∧
  Excludes shm_hash_slot 2 4 "sys::shm::offset" ∧
  ops shm_hash_slot 2 = some "_0 = Option::None {  }; // All callers validate the aligned slot extent before walking the chain. goto bb7;" ∧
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
  Excludes map_dispatch_plan 121 151 "Goto" ∧
  ops map_dispatch_plan 119 = some "_166 = @discriminant(_158); switch move _166 -> 0isize: bb120, 1isize: bb121, otherwise: bb123;" ∧
  ops map_dispatch_plan 121 = some "residual_167 = copy (_158 as variant ControlFlow::Break)._0; _168 = copy residual_167; _0 = impl_FromResidual_Result_for_Result::from_residual<MapPlan, i32, i32>[{built_in impl Sized for MapPlan}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _168) -> bb122 (unwind: bb157);" ∧
  Excludes map_dispatch_plan 131 151 "Goto" ∧
  ops map_dispatch_plan 129 = some "_179 = @discriminant(_170); switch move _179 -> 0isize: bb130, 1isize: bb131, otherwise: bb134;" ∧
  ops map_dispatch_plan 131 = some "residual_180 = copy (_170 as variant ControlFlow::Break)._0; _181 = copy residual_180; _0 = impl_FromResidual_Result_for_Result::from_residual<MapPlan, i32, i32>[{built_in impl Sized for MapPlan}, {built_in impl Sized for i32}, {built_in impl Sized for i32}, impl_From_for_T<i32>[{built_in impl Sized for i32}]](move _181) -> bb132 (unwind: bb157);" ∧
  Excludes map_dispatch_plan 96 113 "map::dispatch::width" ∧
  ops map_dispatch_plan 94 = some "if move _135 -> bb95 else -> bb96;" ∧
  ops map_dispatch_plan 96 = some "_137 = copy invalid; _0 = Result::Err { _0: move _137 }; goto bb154;" ∧
  ops map_dispatch_plan 93 = some "_92 = &shallow t_4; _136 = copy n; _135 = core::num::{u32}::is_power_of_two(move _136) -> bb94 (unwind: bb157);" ∧
  ops map_dispatch_plan 117 = some "_164 = wrap.-(read E2BIG); _163 = cast<i32>(move _164); _159 = ok_or<usize, i32>[{built_in impl Sized for usize}, {built_in impl Sized for i32}, {built_in impl Destruct for i32}](move _160, move _163) -> bb118 (unwind: bb157);" ∧
  ops map_dispatch_plan 118 = some "_158 = impl_Try_for_Result::branch<usize, i32>[{built_in impl Sized for usize}, {built_in impl Sized for i32}](move _159) -> bb119 (unwind: bb157);" ∧
  ops map_dispatch_plan 127 = some "_178 = copy invalid; _171 = ok_or<usize, i32>[{built_in impl Sized for usize}, {built_in impl Sized for i32}, {built_in impl Destruct for i32}](move _172, move _178) -> bb128 (unwind: bb157);" ∧
  ops map_dispatch_plan 128 = some "_170 = impl_Try_for_Result::branch<usize, i32>[{built_in impl Sized for usize}, {built_in impl Sized for i32}](move _171) -> bb129 (unwind: bb157);" ∧
  ops map_dispatch_plan 151 = some "plan.bytes = move _157; _199 = copy plan; _0 = Result::Ok { _0: move _199 }; goto bb156;" ∧
  ops map_dispatch_plan 114 = some "_151 = (move _152, move _154); count = copy _151._0; w = copy _151._1; _ = plan.backend; switch copy plan.backend -> 2i32: bb115, 22i32: bb115, 7i32: bb124, 27i32: bb136, 30i32: bb143, otherwise: bb150;" ∧
  ops map_dispatch_plan 115 = some "_161 = copy count; _162 = copy w; _160 = core::num::{usize}::checked_mul(move _161, move _162) -> bb116 (unwind: bb157);" ∧
  ops map_dispatch_plan 126 = some "_174 = move _177._0; _172 = core::num::{usize}::checked_mul(move _173, move _174) -> bb127 (unwind: bb157);" ∧
  ops map_dispatch_plan 136 = some "_184 = copy page; _185 = copy count; _186 = add_with_overflow<usize>[{built_in impl Sized for usize}, impl_Copy_for_usize](copy _184, copy _185) -> bb137 (unwind: bb142);" ∧
  ops map_dispatch_plan 138 = some "_183 = move _186._0; _187 = mul_with_overflow<usize>[{built_in impl Sized for usize}, impl_Copy_for_usize](const 2usize, copy _183) -> bb139 (unwind: bb141);"

theorem viewOrder : ViewOrder :=
  ⟨requires_of_cut [0] [1, 2, 3] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 14, 15, 16, 17, 18, 19] [1, 2, 3, 4, 5, 6, 7] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19] [1, 2, 3, 4, 5, 6, 7, 8] (by decide +kernel),
   excludes_walk [14, 15, 16, 17, 19] (by decide +kernel),
   rfl, rfl,
   excludes_walk [11, 12, 16, 17, 19] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 10, 11, 12, 13, 14] [1, 2, 3, 4, 5] (by decide +kernel),
   excludes_walk [10, 11, 12, 14] (by decide +kernel),
   rfl, rfl,
   excludes_walk [7, 8, 12, 14] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0, 1, 8] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 7, 8] [1, 3] (by decide +kernel),
   excludes_walk [2, 7] (by decide +kernel),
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
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 152, 153, 154, 155, 156, 157] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 152, 153, 154, 155, 156, 157] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114, 124, 125] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114, 115, 116, 117, 118, 119] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 133, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114, 124, 125, 126, 127, 128, 129] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157] [1, 2, 4, 5, 7, 12, 13, 14, 16, 39, 40, 41, 42, 63, 113, 114, 136, 137] (by decide +kernel),
   excludes_walk [121, 122, 133, 155, 156, 157] (by decide +kernel),
   rfl, rfl,
   excludes_walk [131, 132, 133, 155, 156, 157] (by decide +kernel),
   rfl, rfl,
   excludes_walk [96, 154, 155, 156] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   rfl, rfl,
   rfl⟩

def BufferOrder : Prop :=
  Requires name_bytes 0 3 "core::ffi::c_str::from_ptr" 0 "core::ptr::const_ptr::is_null" ∧
  Excludes name_bytes 2 3 "core::ffi::c_str::from_ptr" ∧
  ops name_bytes 2 = some "_10 = read bpftime_runtime::name_bytes::{promoted_const}<'11>; _5 = &(*_10); _4 = &(*_5); _0 = unsize_cast<&'13 [u8], 0usize>(move _4); goto bb6;" ∧
  ops name_bytes 1 = some "if move _2 -> bb2 else -> bb3;" ∧
  Requires ffi_raw_mut 0 7 "core::slice::raw::from_raw_parts_mut" 0 "core::ptr::mut_ptr::is_null" ∧
  Requires ffi_raw_mut 0 7 "core::slice::raw::from_raw_parts_mut" 3 "Switch" ∧
  Excludes ffi_raw_mut 2 7 "core::slice::raw::from_raw_parts_mut" ∧
  ops ffi_raw_mut 2 = some "goto bb5;" ∧
  Excludes ffi_raw_mut 4 7 "core::slice::raw::from_raw_parts_mut" ∧
  ops ffi_raw_mut 4 = some "goto bb5;" ∧
  ops ffi_raw_mut 1 = some "if move _3 -> bb2 else -> bb3;" ∧
  ops ffi_raw_mut 3 = some "_6 = copy len; _5 = move _6 == const 0usize; if move _5 -> bb4 else -> bb6;" ∧
  Requires prog_instruction_bytes 0 4 "core::num::checked_add" 1 "core::num::checked_mul" ∧
  Requires prog_instruction_bytes 0 7 "core::ptr::const_ptr::is_null" 4 "core::num::checked_add" ∧
  Requires prog_instruction_bytes 0 11 "core::bool::then_some" 7 "core::ptr::const_ptr::is_null" ∧
  Excludes prog_instruction_bytes 16 11 "core::bool::then_some" ∧
  ops prog_instruction_bytes 3 = some "_8 = @discriminant(_4); switch move _8 -> 0isize: bb4, 1isize: bb16, otherwise: bb20;" ∧
  ops prog_instruction_bytes 16 = some "residual_9 = copy (_4 as variant ControlFlow::Break)._0; _10 = copy residual_9; _0 = impl_FromResidual_Option_for_Option::from_residual<usize>[{built_in impl Sized for usize}](move _10) -> bb17 (unwind: bb21);" ∧
  Excludes prog_instruction_bytes 13 11 "core::bool::then_some" ∧
  ops prog_instruction_bytes 6 = some "_18 = @discriminant(_13); switch move _18 -> 0isize: bb7, 1isize: bb13, otherwise: bb15;" ∧
  ops prog_instruction_bytes 13 = some "residual_19 = copy (_13 as variant ControlFlow::Break)._0; _20 = copy residual_19; _0 = impl_FromResidual_Option_for_Option::from_residual<usize>[{built_in impl Sized for usize}](move _20) -> bb14 (unwind: bb21);" ∧
  ops prog_instruction_bytes 8 = some "if move _23 -> bb9 else -> bb10;" ∧
  ops prog_instruction_bytes 9 = some "_22 = const false; goto bb11;" ∧
  ops prog_instruction_bytes 10 = some "_25 = copy bytes; _26 = cast<usize>(read core::num::{isize}::MAX); _22 = move _25 <= move _26; goto bb11;" ∧
  Requires ffi_bpftime_publish_prog 0 11 "core::slice::raw::from_raw_parts" 0 "prog::instruction_bytes" ∧
  Requires ffi_bpftime_publish_prog 0 11 "core::slice::raw::from_raw_parts" 3 "Switch" ∧
  Requires ffi_bpftime_publish_prog 0 9 "core::slice::raw::from_raw_parts" 5 "helper::valid_buffer" ∧
  Requires ffi_bpftime_publish_prog 0 11 "core::slice::raw::from_raw_parts" 5 "helper::valid_buffer" ∧
  Requires ffi_bpftime_publish_prog 0 13 "handler::table::publish_program" 11 "core::slice::raw::from_raw_parts" ∧
  Excludes ffi_bpftime_publish_prog 2 11 "core::slice::raw::from_raw_parts" ∧
  Excludes ffi_bpftime_publish_prog 4 11 "core::slice::raw::from_raw_parts" ∧
  ops ffi_bpftime_publish_prog 4 = some "goto bb16;" ∧
  Excludes ffi_bpftime_publish_prog 15 11 "core::slice::raw::from_raw_parts" ∧
  ops ffi_bpftime_publish_prog 15 = some "goto bb16;" ∧
  Excludes ffi_bpftime_publish_prog 8 9 "core::slice::raw::from_raw_parts" ∧
  ops ffi_bpftime_publish_prog 8 = some "_38 = read bpftime_runtime::ffi::bpftime_publish_prog::{promoted_const}; _25 = &(*_38); _24 = &(*_25); extra = unsize_cast<&'12 [u8], 0usize>(move _24); goto bb11;" ∧
  ops ffi_bpftime_publish_prog 1 = some "_12 = @discriminant(_9); switch move _12 -> 0isize: bb2, 1isize: bb3, otherwise: bb19;" ∧
  ops ffi_bpftime_publish_prog 2 = some "_0 = read INVALID; goto bb17;" ∧
  ops ffi_bpftime_publish_prog 3 = some "v = copy (_9 as variant Option::Some)._0; bytes = copy v; _15 = copy bytes; _14 = move _15 == const 0usize; if move _14 -> bb4 else -> bb5;" ∧
  ops ffi_bpftime_publish_prog 6 = some "if move _16 -> bb7 else -> bb15;" ∧
  ops ffi_bpftime_publish_prog 7 = some "_23 = copy len; _22 = move _23 == const 0usize; if move _22 -> bb8 else -> bb9;" ∧
  ops ffi_bpftime_publish_prog 16 = some "_0 = read INVALID; goto bb17;" ∧
  Requires ffi_bpftime_link_create 0 4 "core::ptr::mut_ptr::read_unaligned" 0 "core::ptr::mut_ptr::is_null" ∧
  Requires ffi_bpftime_link_create 0 8 "Goto" 6 "handler::table::is_perf_event" ∧
  Requires ffi_bpftime_link_create 6 14 "handler::table::link" 7 "Switch" ∧
  ops ffi_bpftime_link_create 5 = some "prog = copy _8[const 0usize]; target = copy _8[const 1usize]; ty = copy _8[const 2usize]; _12 = copy ty; _11 = move _12 == const 41u32; if move _11 -> bb6 else -> bb10;" ∧
  ops ffi_bpftime_link_create 6 = some "_15 = copy target; _14 = cast<i32>(move _15); _13 = is_perf_event(move _14) -> bb7 (unwind: bb20);" ∧
  Requires ffi_bpftime_link_create 0 14 "handler::table::link" 11 "handler::table::is_program" ∧
  Excludes ffi_bpftime_link_create 2 4 "core::ptr::mut_ptr::read_unaligned" ∧
  Excludes ffi_bpftime_link_create 9 14 "handler::table::link" ∧
  ops ffi_bpftime_link_create 9 = some "goto bb17;" ∧
  Excludes ffi_bpftime_link_create 16 14 "handler::table::link" ∧
  ops ffi_bpftime_link_create 16 = some "goto bb17;" ∧
  ops ffi_bpftime_link_create 1 = some "if move _3 -> bb2 else -> bb3;" ∧
  ops ffi_bpftime_link_create 2 = some "_0 = read INVALID; goto bb19;" ∧
  ops ffi_bpftime_link_create 7 = some "if move _13 -> bb8 else -> bb9;" ∧
  ops ffi_bpftime_link_create 12 = some "if move _16 -> bb13 else -> bb16;" ∧
  ops ffi_bpftime_link_create 18 = some "_0 = wrap.-(read EBADF); goto bb19;" ∧
  Requires ffi_bpftime_rs_load 0 3 "core::ptr::mut_ptr::is_aligned" 0 "core::ptr::mut_ptr::is_null" ∧
  Requires ffi_bpftime_rs_load 0 6 "Goto" 3 "core::ptr::mut_ptr::is_aligned" ∧
  Requires ffi_bpftime_rs_load 0 7 "Goto" 3 "core::ptr::mut_ptr::is_aligned" ∧
  Requires ffi_bpftime_rs_load 0 12 "prog::vm::load_prog" 5 "Switch" ∧
  Excludes ffi_bpftime_rs_load 2 5 "Switch" ∧
  ops ffi_bpftime_rs_load 2 = some "goto bb15;" ∧
  Excludes ffi_bpftime_rs_load 14 5 "Switch" ∧
  ops ffi_bpftime_rs_load 14 = some "goto bb15;" ∧
  ops ffi_bpftime_rs_load 1 = some "if move _4 -> bb2 else -> bb3;" ∧
  ops ffi_bpftime_rs_load 4 = some "if move _6 -> bb5 else -> bb14;" ∧
  ops ffi_bpftime_rs_load 6 = some "_10 = &(*prog); tgt = Result::Err { _0: move _10 }; goto bb8;" ∧
  ops ffi_bpftime_rs_load 7 = some "_12 = &mut (*prog); _11 = &two-phase-mut (*_12); tgt = Result::Ok { _0: move _11 }; goto bb8;" ∧
  ops ffi_bpftime_rs_load 15 = some "_0 = read INVALID; goto bb16;" ∧
  Requires ffi_bpftime_rs_exec 0 7 "core::ptr::mut_ptr::as_mut" 0 "core::ptr::const_ptr::as_ref" ∧
  Requires ffi_bpftime_rs_exec 0 11 "ffi::raw_mut" 7 "core::ptr::mut_ptr::as_mut" ∧
  Requires ffi_bpftime_rs_exec 0 12 "prog::vm::rs_exec" 11 "ffi::raw_mut" ∧
  Excludes ffi_bpftime_rs_exec 2 12 "prog::vm::rs_exec" ∧
  Excludes ffi_bpftime_rs_exec 9 12 "prog::vm::rs_exec" ∧
  ops ffi_bpftime_rs_exec 1 = some "_10 = @discriminant(_8); switch move _10 -> 0isize: bb2, 1isize: bb3, otherwise: bb16;" ∧
  ops ffi_bpftime_rs_exec 2 = some "_0 = read INVALID; goto bb10;" ∧
  ops ffi_bpftime_rs_exec 5 = some "_14 = wrap.-(read ENOTSUP); err = cast<i32>(move _14); goto bb7;" ∧
  ops ffi_bpftime_rs_exec 6 = some "err = read INVALID; goto bb7;" ∧
  ops ffi_bpftime_rs_exec 8 = some "_19 = @discriminant(_17); switch move _19 -> 0isize: bb9, 1isize: bb11, otherwise: bb15;" ∧
  ops ffi_bpftime_rs_exec 9 = some "_0 = copy err; goto bb10;" ∧
  Requires ffi_bpftime_rs_prog_init 0 1 "core::option::filter" 0 "core::ptr::mut_ptr::as_mut" ∧
  Requires ffi_bpftime_rs_prog_init 0 9 "prog::vm::init_vm" 1 "core::option::filter" ∧
  Excludes ffi_bpftime_rs_prog_init 3 9 "prog::vm::init_vm" ∧
  ops ffi_bpftime_rs_prog_init 2 = some "_8 = @discriminant(_4); switch move _8 -> 0isize: bb3, 1isize: bb4, otherwise: bb12;" ∧
  ops ffi_bpftime_rs_prog_init 3 = some "_0 = (); goto bb11;" ∧
  Requires ffi_bpftime_rs_prog_unload 0 1 "core::option::map_or" 0 "core::ptr::mut_ptr::as_mut" ∧
  ops ffi_bpftime_rs_prog_unload 1 = some "_6 = &destroy; _5 = bpftime_runtime::ffi::bpftime_rs_prog_unload::{closure} { _0: move _6 }; _0 = map_or<&'60 mut ProgState, i32, bpftime_runtime::ffi::bpftime_rs_prog_unload::{closure}<'60, '62>>[{built_in impl Sized for &'60 mut ProgState}, {built_in impl Sized for i32}, {built_in impl Sized for bpftime_runtime::ffi::bpftime_rs_prog_unload::{closure}<'60, '62>}, {impl FnOnce<(&'_0 mut ProgState,)> for bpftime_runtime::ffi::bpftime_rs_prog_unload::{closure}<'_0, '_1>}<'60, '62>, {built_in impl Destruct for bpftime_runtime::ffi::bpftime_rs_prog_unload::{closure}<'60, '62>}, {built_in impl Destruct for i32}](move _3, read INVALID, move _5) -> bb2 (unwind: bb3);" ∧
  Requires ffi_bpftime_load_program 0 1 "core::option::map_or" 0 "core::ptr::mut_ptr::as_mut" ∧
  ops ffi_bpftime_load_program 1 = some "_0 = map_or<&'33 mut ProgState, i32, for<'_0_1> load_program<'_0_1>>[{built_in impl Sized for &'33 mut ProgState}, {built_in impl Sized for i32}, {built_in impl Sized for for<'_0_2> load_program<'_0_2>}, {impl FnOnce<(&'_0 mut ProgState,)> for for<'_0_1> load_program<'_0_1>}<'33>, {built_in impl Destruct for for<'_0_2> load_program<'_0_2>}, {built_in impl Destruct for i32}](move _2, read INVALID, const load_program<'59>) -> bb2 (unwind: bb3);"

theorem bufferOrder : BufferOrder :=
  ⟨requires_of_cut [0] [1] (by decide +kernel),
   excludes_walk [2, 6] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [1, 3, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 5, 9, 10] [1, 3, 6] (by decide +kernel),
   excludes_walk [2, 5, 9] (by decide +kernel),
   rfl,
   excludes_walk [4, 5, 9] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0, 1, 21] [1, 2, 3] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 16, 17, 18, 19, 20, 21] [1, 2, 3, 4, 5, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 18, 19, 20, 21] [1, 2, 3, 4, 5, 6, 7, 8, 9] (by decide +kernel),
   excludes_walk [16, 17, 18, 19, 21] (by decide +kernel),
   rfl, rfl,
   excludes_walk [13, 14, 18, 19, 21] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 3, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 17, 18, 19, 20] [1, 3, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 16, 17, 18, 19, 20] [1, 3, 5, 6, 7] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 16, 17, 18, 19, 20] [1, 3, 5, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20] [1, 3, 5, 6, 7, 8, 11, 12] (by decide +kernel),
   excludes_walk [2, 17, 18] (by decide +kernel),
   excludes_walk [4, 16, 17, 18] (by decide +kernel),
   rfl,
   excludes_walk [15, 16, 17, 18] (by decide +kernel),
   rfl,
   excludes_walk [8, 11, 12, 13, 14, 18, 20] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 3] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] [1, 3, 4, 5, 6, 7] (by decide +kernel),
   requires_of_cut [6, 7, 20] [7, 8, 11, 12, 13] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 18, 19, 20] [1, 3, 4, 5, 10, 11, 12, 13] (by decide +kernel),
   excludes_walk [2, 19] (by decide +kernel),
   excludes_walk [9, 17, 18, 19, 20] (by decide +kernel),
   rfl,
   excludes_walk [16, 17, 18, 19, 20] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 15, 16, 17] [1, 3, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 15, 16, 17] [1, 3, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 14, 15, 16, 17] [1, 3, 4, 5, 6, 8, 9] (by decide +kernel),
   excludes_walk [2, 15, 16] (by decide +kernel),
   rfl,
   excludes_walk [14, 15, 16] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [1, 3, 6] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 10, 14, 16, 17] [1, 3, 6, 7, 8] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17] [1, 3, 6, 7, 8, 11] (by decide +kernel),
   excludes_walk [2, 10, 14] (by decide +kernel),
   excludes_walk [9, 10, 14] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0, 1, 13] [1, 2, 4, 5, 6, 7, 8] (by decide +kernel),
   excludes_walk [3, 11] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl,
   requires_of_cut [0] [] (by decide +kernel),
   rfl⟩

def DispatchOrder : Prop :=
  Requires ffi_bpftime_attach_ctx_register_ops 0 8 "core::slice::raw::from_raw_parts" 1 "core::ptr::mut_ptr::as_ref" ∧
  Requires ffi_bpftime_attach_ctx_register_ops 0 8 "core::slice::raw::from_raw_parts" 4 "core::ptr::const_ptr::is_null" ∧
  Requires ffi_bpftime_attach_ctx_register_ops 0 9 "ffi::register_c_ops" 8 "core::slice::raw::from_raw_parts" ∧
  Excludes ffi_bpftime_attach_ctx_register_ops 3 8 "core::slice::raw::from_raw_parts" ∧
  Excludes ffi_bpftime_attach_ctx_register_ops 6 8 "core::slice::raw::from_raw_parts" ∧
  ops ffi_bpftime_attach_ctx_register_ops 2 = some "_10 = @discriminant(_7); switch move _10 -> 0isize: bb3, 1isize: bb4, otherwise: bb12;" ∧
  ops ffi_bpftime_attach_ctx_register_ops 3 = some "_0 = read INVALID; goto bb7;" ∧
  ops ffi_bpftime_attach_ctx_register_ops 5 = some "if move _12 -> bb6 else -> bb8;" ∧
  ops ffi_bpftime_attach_ctx_register_ops 6 = some "_0 = read INVALID; goto bb7;" ∧
  Requires ffi_bpftime_attach_ctx_init_from_handlers 0 4 "Goto" 1 "core::ptr::mut_ptr::as_mut" ∧
  Excludes ffi_bpftime_attach_ctx_init_from_handlers 5 4 "Goto" ∧
  ops ffi_bpftime_attach_ctx_init_from_handlers 2 = some "_7 = @discriminant(_5); switch move _7 -> 1isize: bb3, otherwise: bb5;" ∧
  ops ffi_bpftime_attach_ctx_init_from_handlers 4 = some "(*out) = move _9; goto bb5;" ∧
  ops ffi_bpftime_attach_ctx_init_from_handlers 5 = some "_11 = copy res; _0 = impl_Ord_for_i32::min(move _11, const 0i32) -> bb6 (unwind: bb7);" ∧
  Requires ffi_register_c_ops 0 22 "attach::owner::with_attach_writer" 1 "core::ptr::mut_ptr::is_null" ∧
  Requires ffi_register_c_ops 0 22 "attach::owner::with_attach_writer" 13 "core::slice::is_empty" ∧
  Requires ffi_register_c_ops 0 22 "attach::owner::with_attach_writer" 18 "Switch" ∧
  Excludes ffi_register_c_ops 16 22 "attach::owner::with_attach_writer" ∧
  ops ffi_register_c_ops 15 = some "goto bb16;" ∧
  Excludes ffi_register_c_ops 19 22 "attach::owner::with_attach_writer" ∧
  ops ffi_register_c_ops 19 = some "_23 = read bpftime_runtime::sys::abi::ENOMEM == const -9223372036854775808i64; assert assert(move _23 == false) (overflow_neg) -> bb20 (unwind: bb30);" ∧
  Excludes ffi_register_c_ops 27 22 "attach::owner::with_attach_writer" ∧
  ops ffi_register_c_ops 0 = some "_5 = copy ops.signal; if move _5 -> bb27 else -> bb1;" ∧
  ops ffi_register_c_ops 26 = some "goto bb27;" ∧
  ops ffi_register_c_ops 27 = some "_9 = read ENOTSUP == const -9223372036854775808i64; assert assert(move _9 == false) (overflow_neg) -> bb28 (unwind: bb30);" ∧
  ops ffi_register_c_ops 12 = some "_16 = copy bad; if move _16 -> bb16 else -> bb13;" ∧
  ops ffi_register_c_ops 14 = some "if move _17 -> bb15 else -> bb17;" ∧
  ops ffi_register_c_ops 16 = some "_0 = read INVALID; goto bb21;" ∧
  ops ffi_register_c_ops 18 = some "_19 = move _20 > const 64usize; if move _19 -> bb19 else -> bb22;" ∧
  ops ffi_register_c_ops 20 = some "_22 = wrap.-(read bpftime_runtime::sys::abi::ENOMEM); _0 = cast<i32>(move _22); goto bb21;" ∧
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
  Requires ffi_attach_dispatch 0 3 "ffi::raw_mut" 0 "core::ptr::mut_ptr::as_mut" ∧
  Requires ffi_attach_dispatch 0 5 "attach::owner::run_link" 3 "ffi::raw_mut" ∧
  Excludes ffi_attach_dispatch 2 5 "attach::owner::run_link" ∧
  ops ffi_attach_dispatch 1 = some "_8 = @discriminant(_6); switch move _8 -> 0isize: bb2, 1isize: bb3, otherwise: bb11;" ∧
  ops ffi_attach_dispatch 2 = some "_0 = read INVALID; goto bb10;" ∧
  Requires ffi_bpftime_handler 0 2 "core::option::unwrap_or" 0 "handler::table::handler_fields" ∧
  Requires ffi_bpftime_handler 0 2 "core::option::unwrap_or" 1 "core::ptr::null" ∧
  Requires ffi_bpftime_handler_data 0 2 "core::option::unwrap_or" 0 "handler::table::handler_fields" ∧
  Requires ffi_bpftime_handler_data 0 2 "core::option::unwrap_or" 1 "core::ptr::null_mut" ∧
  Requires handler_table_handler_fields 0 1 "core::option::map" 0 "handler::table::get" ∧
  Requires map_dispatch_with_slab 0 3 "shm::segment::entry" 0 "sys::shm::mapped" ∧
  Requires map_dispatch_with_slab 0 4 "core::option::map" 3 "shm::segment::entry" ∧
  Excludes map_dispatch_with_slab 8 4 "core::option::map" ∧
  ops map_dispatch_with_slab 2 = some "_8 = @discriminant(_6); switch move _8 -> 0isize: bb3, 1isize: bb8, otherwise: bb11;" ∧
  ops map_dispatch_with_slab 8 = some "residual = copy (_6 as variant ControlFlow::Break)._0; _10 = copy residual; _0 = impl_FromResidual_Option_for_Option::from_residual<T>[TraitClause0](move _10) -> bb9 (unwind: bb12);" ∧
  Requires map_dispatch_lookup 0 1 "core::option::unwrap_or_default" 0 "map::dispatch::with_slab" ∧
  Requires map_dispatch_apply 0 2 "core::option::unwrap_or" 0 "map::dispatch::with_slab" ∧
  ops map_dispatch_apply 2 = some "_23 = wrap.-(read bpftime_runtime::sys::abi::ENOENT); _0 = core::option::{Option<T>[TraitClause0]}::unwrap_or<i64>[{built_in impl Sized for i64}, {built_in impl Destruct for i64}](move _12, move _23) -> bb3 (unwind: bb4);" ∧
  Requires ffi_bpftime_get_array_map_raw_data 0 2 "core::option::unwrap_or_default" 0 "map::dispatch::with_slab"

theorem dispatchOrder : DispatchOrder :=
  ⟨requires_of_cut [0, 1, 13] [1, 2, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 7, 11, 12, 13] [1, 2, 4, 5] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13] [1, 2, 4, 5, 8] (by decide +kernel),
   excludes_walk [3, 7, 11] (by decide +kernel),
   excludes_walk [6, 7, 11] (by decide +kernel),
   rfl, rfl, rfl, rfl,
   requires_of_cut [0, 1, 7] [1, 2, 3] (by decide +kernel),
   excludes_walk [5, 6, 7] (by decide +kernel),
   rfl, rfl, rfl,
   requires_of_cut [0, 1, 27, 28, 29, 30] [1, 2, 3, 4, 5, 9, 12, 13, 14, 17, 18] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 21, 26, 27, 28, 29, 30] [1, 2, 3, 4, 5, 9, 12, 13, 14, 17, 18] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 26, 27, 28, 29, 30] [1, 2, 3, 4, 5, 9, 12, 13, 14, 17, 18] (by decide +kernel),
   excludes_walk [16, 21, 29] (by decide +kernel),
   rfl,
   excludes_walk [19, 20, 21, 29, 30] (by decide +kernel),
   rfl,
   excludes_walk [27, 28, 29, 30] (by decide +kernel),
   rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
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
   requires_of_cut [0, 1, 2, 3, 10, 11, 12] [1, 3, 4] (by decide +kernel),
   excludes_walk [2, 10] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 4] [1] (by decide +kernel),
   requires_of_cut [0] [1] (by decide +kernel),
   requires_of_cut [0, 1, 4] [1] (by decide +kernel),
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0] [1, 2] (by decide +kernel),
   requires_of_cut [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14] [1, 2, 3] (by decide +kernel),
   excludes_walk [8, 9, 10, 12, 13, 14] (by decide +kernel),
   rfl, rfl,
   requires_of_cut [0] [] (by decide +kernel),
   requires_of_cut [0] [1] (by decide +kernel),
   rfl,
   requires_of_cut [0] [1] (by decide +kernel)⟩

end Flow
