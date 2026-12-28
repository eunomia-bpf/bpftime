import BpftimeRuntime.Runtime

namespace Flow
open Flow.Runtime
set_option maxHeartbeats 4000000

-- Exhaustive direct targets for the C exports, including MIR terminators.
-- Indirect calls and explicit termination are absent. The three arithmetic
-- assertions are accounted for separately below.
def direct : List String := [
  "Assert", "Goto", "Return",
  "Switch", "UndefinedBehavior", "UnwindResume",
  "attach::owner::close_context", "attach::owner::create_context", "attach::owner::ctx_run",
  "config::defaults", "core::bool::then", "core::cmp::impls::max",
  "core::cmp::impls::min", "core::intrinsics::add_with_overflow", "core::option::filter",
  "core::option::flatten", "core::option::map_or", "core::option::unwrap_or",
  "core::option::unwrap_or_default", "core::ptr::const_ptr::as_ref", "core::ptr::const_ptr::cast_mut",
  "core::ptr::const_ptr::is_null", "core::ptr::mut_ptr::as_mut", "core::ptr::mut_ptr::as_ref",
  "core::ptr::mut_ptr::cast", "core::ptr::mut_ptr::is_aligned", "core::ptr::mut_ptr::is_null",
  "core::ptr::mut_ptr::read_unaligned", "core::ptr::null", "core::ptr::null_mut",
  "core::result::is_ok_and", "core::result::unwrap_or", "core::slice::raw::from_raw_parts",
  "core::sync::atomic::load", "ffi::bpftime_map_update_elem_with_origin", "ffi::bpftime_publish_prog",
  "ffi::bpftime_rs_shm_remove", "ffi::raw_mut", "ffi::register_c_ops",
  "handler::ring::poll_ringbuf", "handler::table::aot", "handler::table::attach_link",
  "handler::table::config_ptr", "handler::table::create_map", "handler::table::detach_global_shm",
  "handler::table::event", "handler::table::handler_fields", "handler::table::initialize_global_shm",
  "handler::table::is_perf_event", "handler::table::is_program", "handler::table::link",
  "handler::table::open_shm", "handler::table::probe_event", "handler::table::publish_program",
  "handler::table::shm_name", "handler::table::unpublish", "helper::valid_buffer",
  "map::dispatch::apply", "map::dispatch::lookup", "map::dispatch::map_value_size",
  "map::dispatch::with_slab", "name_bytes", "prog::instruction_bytes",
  "prog::vm::init_vm", "prog::vm::load_prog", "prog::vm::rs_exec",
  "shm::session::path", "shm::session::shm_status"]

theorem export_targets :
    exports.length = 41 ∧ ∀ f ∈ exports, ∀ b ∈ f.code, b.event ∈ direct := by
  have h : exports.all (fun f => f.code.all fun b => direct.contains b.event) = true := by
    decide +kernel
  exact ⟨by decide +kernel, by simpa [List.all_eq_true] using h⟩

def assertions := exports.flatMap fun f =>
  (f.code.filter fun b => b.event == "Assert").map Block.operations

theorem export_arithmetic :
    assertions = [
      "_19 = read EBADF == const -2147483648i32; assert assert(move _19 == false) (overflow_neg) -> bb18 (unwind: bb20);",
      "assert assert(move _16._1 == false) (overflow) -> bb3 (unwind: bb6);",
      "_15 = read ENOTSUP == const -9223372036854775808i64; assert assert(move _15 == false) (overflow_neg) -> bb5 (unwind: bb17);"] ∧
    ops sys_abi_EBADF 0 = some "_0 = const 9i32; return;" ∧
    ops sys_abi_ENOTSUP 0 = some "_0 = const 95i64; return;" ∧
    ops sys_abi_EINVAL 0 = some "_0 = const 22i64; return;" ∧
    ops INVALID 1 = some "_1 = wrap.-(read bpftime_runtime::sys::abi::EINVAL); _0 = cast<i32>(move _1); return;" ∧
    ops ffi_bpftime_uprobe_create 1 = some "_9 = &(*_10) with_metadata(read _10.metadata); _12 = copy value; _15 = copy ret; _14 = cast<i32>(move _15); _16 = add_with_overflow<i32>[{built_in impl Sized for i32}, impl_Copy_for_i32](const 6i32, copy _14) -> bb2 (unwind: bb5);" ∧
    (9 : Int) ≠ -(2^31) ∧ (95 : Int) ≠ -(2^63) ∧
    ∀ ret : Bool, (6 : Nat) + ret.toNat < 2^31 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, fun ret => ?_⟩ <;> first | decide +kernel | cases ret <;> decide

-- The failure block assigns the result exactly once. Each following
-- block is an unconditional jump with no side effects up to return.
def exits (f : Body) (pc : Nat) (assign : String) : List Nat → Bool
  | [] =>
    match f.code[pc]? with
    | some b => b.event == "Return" && b.next.isEmpty && b.operations == "return;"
    | _ => false
  | j :: js =>
    match f.code[pc]? with
    | some b => b.event == "Goto" && b.next == [j] &&
        b.operations == assign ++ s!"goto bb{j};" && exits f j "" js
    | _ => false

theorem exit_path {f pc assign js} (h : exits f pc assign js = true) :
    ∃ t k, Walk f pc t k ∧ event f k = some "Return" ∧
      ∀ i ∈ t, event f i = some "Goto" := by
  induction js generalizing pc assign with
  | nil =>
    refine ⟨[],pc,.nil pc,?_,by simp⟩
    cases eq : f.code[pc]? <;> simp [exits,eq] at h
    simp [event,eq,h.1.1]
  | cons j js ih =>
    cases eq : f.code[pc]? <;> simp [exits,eq] at h
    obtain ⟨⟨⟨tag,edge⟩,_⟩,next⟩ := h
    obtain ⟨t,k,p,ret,all⟩ := ih next
    exact ⟨pc :: t,k,.step eq (by simp [edge]) p,ret,by simp [event,eq,tag] at *; exact all⟩

theorem rejected_inputs :
    exits ffi_bpftime_publish_prog 2 "_0 = read INVALID; " [17,18] ∧
    exits ffi_bpftime_publish_prog 16 "_0 = read INVALID; " [17,18] ∧
    exits ffi_bpftime_link_create 2 "_0 = read INVALID; " [19] ∧
    exits ffi_bpftime_link_create 18 "_0 = wrap.-(read EBADF); " [19] ∧
    exits ffi_bpftime_rs_load 15 "_0 = read INVALID; " [16] ∧
    exits ffi_bpftime_rs_exec 2 "_0 = read INVALID; " [10,14] ∧
    exits ffi_bpftime_rs_exec 9 "_0 = copy err; " [10,14] ∧
    exits ffi_bpftime_attach_ctx_register_ops 3 "_0 = read INVALID; " [7,11] ∧
    exits ffi_bpftime_attach_ctx_register_ops 6 "_0 = read INVALID; " [7,11] ∧
    exits ffi_attach_dispatch 2 "_0 = read INVALID; " [10] ∧
    exits ffi_register_c_ops 16 "_0 = read INVALID; " [21,29] := by decide +kernel

theorem rejected_links :
    exits attach_owner_run_link 2 "_0 = Result::Err { _0: read MISSING }; " [5] ∧
    exits attach_owner_run_link_call_once 70 "_0 = Result::Err { _0: read MISSING }; " [71,74,75] ∧
    exits attach_owner_run_link_call_once 64 "_0 = Result::Err { _0: read MISSING }; " [65,68,71,74,75] ∧
    exits attach_owner_run_link_call_once 37 "_0 = Result::Err { _0: read MISSING }; " [62,65,68,71,74,75] ∧
    ops MISSING 1 = some "_1 = wrap.-(read bpftime_runtime::sys::abi::ENOENT); _0 = cast<i32>(move _1); return;" ∧
    ops sys_abi_ENOENT 0 = some "_0 = const 2i64; return;" := by decide +kernel

theorem failed_locks :
    exits sys_lock_take 15 "_0 = Option::None {  }; " [16] ∧
    exits shm_lock_try_lease_slot 4 "_0 = const -1i32; " [15] ∧
    exits shm_lock_retry 44
      "_57 = wrap.-(read bpftime_runtime::sys::abi::EBUSY); _56 = cast<i32>(move _57); _0 = Result::Err { _0: move _56 }; " [45] := by
  decide +kernel
theorem link_encoding :
    ops ffi_attach 1 = some "fd = copy (cb as variant Callback::Link)._0; tkt = copy (cb as variant Callback::Link)._1; _13 = copy fd; _14 = copy tkt; _12 = link_fits(move _13, move _14) -> bb2 (unwind: bb26);" ∧
    ops ffi_attach 7 = some "val_25 = copy (_18 as variant ControlFlow::Continue)._0; _17 = copy val_25; ops = copy _17._0; obj = copy _17._1; _30 = copy tkt; _31 = cast<u32>(const 16i32); _32 = move _31 < const 64u32; assert assert(move _32 == true) (overflow) -> bb8 (unwind: bb26);" ∧
    ops ffi_attach 8 = some "_29 = move _30 wrap.<< const 16i32; _34 = copy fd; _33 = cast<u64>(move _34); _28 = move _29 | move _33; _27 = cast<usize>(move _28); data = cast_with_exposed<*mut c_void>(move _27); _39 = copy ops.attach; _38 = ok_or<unsafe extern \"C\" fn(*mut c_void, unsafe extern \"C\" fn(*mut c_void, *mut c_void, usize, *mut u64) -> i32, *mut c_void, *mut c_void, i32) -> i32, i32>[{built_in impl Sized for unsafe extern \"C\" fn(*mut c_void, unsafe extern \"C\" fn(*mut c_void, *mut c_void, usize, *mut u64) -> i32, *mut c_void, *mut c_void, i32) -> i32}, {built_in impl Sized for i32}, {built_in impl Destruct for i32}](move _39, read MISSING) -> bb9 (unwind: bb26);" ∧
    ops ffi_attach 11 = some "val_43 = copy (_37 as variant ControlFlow::Continue)._0; _36 = copy val_43; _44 = copy obj; _45 = fn_def_to_fn_ptr(const impl_Attach_for_CAttach::attach::dispatch); _46 = copy data; _48 = copy event; _47 = cast_with_exposed<*mut c_void>(move _48); _49 = copy ty; rc = (move _36)(move _44, move _45, move _46, move _47, move _49) -> bb12 (unwind: bb26);" ∧
    ops ffi_attach_dispatch 3 = some "v = move (_6 as variant Option::Some)._0; out_5 = move v; _15 = copy data; _14 = cast_expose<usize>(move _15); _13 = cast<u64>(move _14); _18 = copy mem; _19 = copy len; _17 = raw_mut<'33, u8>[{built_in impl Sized for u8}](move _18, move _19) -> bb4 (unwind: bb12);" ∧
    ops ffi_attach_dispatch 4 = some "_16 = &mut (*_17) with_metadata(read _17.metadata); _12 = (move _13, move _16); raw = copy _12._0; slice = move _12._1; _23 = copy raw; _22 = move _23 & const 65535u64; _21 = cast<i32>(move _22); _25 = copy raw; _26 = cast<u32>(const 16i32); _27 = move _26 < const 64u32; assert assert(move _27 == true) (overflow) -> bb5 (unwind: bb12);" ∧
    ops ffi_attach_dispatch 5 = some "_24 = move _25 wrap.>> const 16i32; _28 = &two-phase-mut (*slice) with_metadata(read slice.metadata); res = run_link<'40>(move _21, move _24, move _28) -> bb6 (unwind: bb12);" := by
  decide +kernel
end Flow
