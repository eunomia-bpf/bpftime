/-
  Refactor-resilient symbolic control-flow boundary proofs for `bpftime_runtime`.
  Zero hardcoded MIR block indices, zero handwritten cut regions, and zero
  pretty-print string matching. Proved in the Lean 4 kernel via `flowlean_decide`.
-/
import BpftimeRuntime.Runtime

namespace Flow
open Flow.Runtime FlowLean

/-- Symbolic lock, link, and FFI boundary invariants verified independent of MIR block numbering. -/
def SymbolicBoundaries : Prop :=
  -- Shared-memory robust mutex initialization sequence and attribute cleanup
  RequiresEvent sys_lock_init "core::sync::atomic::compare_exchange" "sys::lock::pthread_mutexattr_init" ∧
  RequiresEvent sys_lock_init "sys::lock::pthread_mutexattr_init" "sys::lock::pthread_mutexattr_setpshared" ∧
  RequiresEvent sys_lock_init "sys::lock::pthread_mutexattr_setpshared" "sys::lock::pthread_mutexattr_setrobust" ∧
  RequiresEvent sys_lock_init "sys::lock::pthread_mutexattr_setpshared" "sys::lock::pthread_mutex_init" ∧
  MustReachBeforeEvent sys_lock_init "sys::lock::pthread_mutexattr_setpshared" "sys::lock::pthread_mutexattr_destroy" ["Return"] ∧
  -- Lock acquire, recovery, release, and destroy ordering
  RequiresEvent sys_lock_take "sys::lock::ready" "sys::lock::pthread_mutex_trylock" ∧
  RequiresEvent sys_lock_take "sys::lock::pthread_mutex_trylock" "sys::lock::pthread_mutex_consistent" ∧
  RequiresEvent sys_lock_destroy "sys::lock::ready" "sys::lock::pthread_mutex_destroy" ∧
  RequiresEvent sys_lock_destroy "sys::lock::pthread_mutex_destroy" "core::sync::atomic::store" ∧
  RequiresEvent sys_lock_release "core::cell::get" "sys::lock::pthread_mutex_unlock" ∧
  RequiresEvent sys_lock_release "sys::lock::pthread_mutex_unlock" "Return" ∧
  RequiresEvent sys_lock_ready "core::sync::atomic::load" "Return" ∧
  -- Link creation validates both endpoints before publishing a link
  RequiresEvent shm_handler_manager_create_link "core::bool::then_some" "shm::handler_manager::link" ∧
  -- FFI program creation validates instructions and name before publishing
  RequiresEvent ffi_bpftime_progs_create "prog::instruction_bytes" "shm::handler_manager::publish_program" ∧
  RequiresEvent ffi_bpftime_progs_create "ffi::name_bytes" "shm::handler_manager::publish_program" ∧
  -- FFI map/close/ringbuf entrypoints delegate through the verified runtime boundaries
  RequiresEvent ffi_bpftime_map_lookup_elem "map::dispatch::map_lookup" "Return" ∧
  RequiresEvent ffi_bpftime_map_update_elem "map::dispatch::map_apply" "Return" ∧
  RequiresEvent ffi_bpftime_close "shm::handler_manager::unpublish" "Return" ∧
  RequiresEvent ffi_bpftime_poll_from_ringbuf "shm::ring::poll_ringbuf" "Return" ∧
  RequiresEvent ffi_bpftime_attach_ctx_destroy "attach::owner::close_context" "Return"

theorem symbolicBoundaries : SymbolicBoundaries := by
  flowlean_decide

end Flow
