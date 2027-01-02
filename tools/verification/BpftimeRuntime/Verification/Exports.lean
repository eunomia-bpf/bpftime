import BpftimeRuntime.Runtime

namespace Flow
open Flow.Runtime FlowLean
set_option maxHeartbeats 4000000

-- Exhaustive direct targets for the C exports, including MIR terminators.
-- The only direct arithmetic assertion is the Boolean uprobe offset.
def direct : List String := [
  "Assert", "Goto", "Return",
  "Switch", "UndefinedBehavior", "UnwindResume",
  "attach::owner::close_context", "attach::owner::create_context", "attach::owner::ctx_run",
  "core::cmp::impls::max", "core::cmp::impls::min", "core::intrinsics::add_with_overflow",
  "core::option::filter", "core::option::flatten", "core::option::unwrap_or_default",
  "core::ptr::const_ptr::cast_mut", "core::slice::raw::from_raw_parts", "ffi::register_c_ops",
  "map::dispatch::map_apply", "map::dispatch::map_lookup", "map::dispatch::with_slab",
  "ffi::name_bytes", "prog::instruction_bytes",
  "shm::handler_manager::attach_link", "shm::handler_manager::create_link",
  "shm::handler_manager::create_map", "shm::handler_manager::event",
  "shm::handler_manager::probe_event", "shm::handler_manager::publish_program",
  "shm::handler_manager::unpublish", "shm::ring::poll_ringbuf",
  "shm::session::detach_global_shm", "shm::session::initialize_global_shm",
  "shm::session::is_shm_initialized", "shm::session::remove_global_shm", "shm::session::shm_status"]

-- Bind each symbol to its own block events, including the cleanup blocks.
def exportEvents : List (Body × List String) := [
    (ffi_bpftime_rs_shm_status, ["ffi::name_bytes", "shm::session::shm_status", "Return", "UnwindResume"]),
    (ffi_bpftime_global_shm_is_initialized, ["shm::session::is_shm_initialized", "Return", "UnwindResume"]),
    (ffi_bpftime_initialize_global_shm, ["shm::session::initialize_global_shm", "Return", "UnwindResume"]),
    (ffi_bpftime_destroy_global_shm, ["shm::session::detach_global_shm", "Return", "UnwindResume"]),
    (ffi_bpftime_remove_global_shm, ["shm::session::remove_global_shm", "Return", "UnwindResume"]),
    (ffi_bpftime_progs_create,
      ["prog::instruction_bytes", "Switch", "Goto", "Switch", "Goto", "Goto", "core::slice::raw::from_raw_parts",
       "ffi::name_bytes", "shm::handler_manager::publish_program",
       "Goto", "Return", "UndefinedBehavior", "UnwindResume"]),
    (ffi_bpftime_link_create, ["shm::handler_manager::create_link", "Return", "UnwindResume"]),
    (ffi_bpftime_attach_perf_to_bpf, ["shm::handler_manager::attach_link", "Return", "UnwindResume"]),
    (ffi_bpftime_uprobe_create,
      ["ffi::name_bytes", "core::intrinsics::add_with_overflow", "Assert", "shm::handler_manager::probe_event", "Return", "UndefinedBehavior", "UnwindResume"]),
    (ffi_bpftime_add_custom_perf_event, ["ffi::name_bytes", "shm::handler_manager::event", "Return", "UnwindResume"]),
    (ffi_bpftime_map_lookup_elem, ["map::dispatch::map_lookup", "Return", "UnwindResume"]),
    (ffi_bpftime_map_update_elem,
      ["core::ptr::const_ptr::cast_mut", "map::dispatch::map_apply", "Return", "UnwindResume"]),
    (ffi_bpftime_close, ["shm::handler_manager::unpublish", "Return", "UnwindResume"]),
    (ffi_bpftime_poll_from_ringbuf, ["shm::ring::poll_ringbuf", "Return", "UnwindResume"]),
    (ffi_bpftime_attach_ctx_register_ops,
      ["core::option::filter", "Switch", "Goto", "core::slice::raw::from_raw_parts",
       "ffi::register_c_ops", "Goto", "Return", "UndefinedBehavior", "UnwindResume"]),
    (ffi_bpftime_attach_ctx_init_from_handlers,
      ["attach::owner::ctx_run", "Switch", "core::cmp::impls::max", "Goto", "core::cmp::impls::min", "Return", "UnwindResume"]),
    (ffi_bpftime_attach_ctx_detach_all, ["attach::owner::ctx_run", "Return", "UnwindResume"]),
    (ffi_bpftime_attach_ctx_destroy, ["attach::owner::close_context", "Return", "UnwindResume"]),
    (ffi_bpftime_attach_ctx_create, ["attach::owner::create_context", "Return", "UnwindResume"]),
    (ffi_bpftime_maps_create, ["ffi::name_bytes", "shm::handler_manager::create_map", "Return", "UnwindResume"]),
    (ffi_bpftime_get_array_map_raw_data,
      ["map::dispatch::with_slab", "core::option::flatten", "core::option::unwrap_or_default", "Return", "UnwindResume"])]

theorem export_targets :
    exports.length = 21 ∧
    exports.map (fun f => (f, f.code.map Block.event)) = exportEvents ∧
    ∀ f ∈ exports, ∀ b ∈ f.code, b.event ∈ direct := by
  have h : exports.all (fun f => f.code.all fun b => direct.contains b.event) = true := by
    decide +kernel
  exact ⟨by decide +kernel, rfl, by simpa [List.all_eq_true] using h⟩

def assertions := exports.flatMap fun f =>
  (f.code.filter fun b => b.event == "Assert").map Block.operations

theorem export_arithmetic :
    assertions = ["assert assert(move _16._1 == false) (overflow) -> bb3 (unwind: bb6);"] ∧
    ops ffi_bpftime_uprobe_create 1 = some "_9 = &(*_10) with_metadata(read _10.metadata); _12 = copy value; _15 = copy ret; _14 = cast<i32>(move _15); _16 = add_with_overflow<i32>[{built_in impl Sized for i32}, impl_Copy_for_i32](const 6i32, copy _14) -> bb2 (unwind: bb5);" ∧
    ops shm_handler_manager_create_link 9 = some "_14 = read EBADF == const -2147483648i32; assert assert(move _14 == false) (overflow_neg) -> bb10 (unwind: bb15);" ∧
    ops ffi_attach 23 = some "_8 = read ENOTSUP == const -9223372036854775808i64; assert assert(move _8 == false) (overflow_neg) -> bb24 (unwind: bb26);" ∧
    ops ffi_attach 24 = some "_7 = wrap.-(read ENOTSUP); _6 = cast<i32>(move _7); _0 = Result::Err { _0: move _6 }; goto bb25;" ∧
    ops sys_abi_EBADF 0 = some "_0 = const 9i32; return;" ∧
    ops sys_abi_ENOTSUP 0 = some "_0 = const 95i64; return;" ∧
    ops sys_abi_EINVAL 0 = some "_0 = const 22i64; return;" ∧
    ops INVALID 1 = some "_1 = wrap.-(read bpftime_runtime::sys::abi::EINVAL); _0 = cast<i32>(move _1); return;" ∧
    (9 : Int) ≠ -(2^31) ∧ (95 : Int) ≠ -(2^63) ∧
    ∀ ret : Bool, (6 : Nat) + ret.toNat < 2^31 := by
  refine ⟨?_, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by decide, by decide, ?_⟩
  · decide +kernel
  · intro ret; cases ret <;> decide

-- A null input forces an empty slice. The Boolean multiplier cannot
-- overflow usize, including when the caller supplies the maximum length.
theorem dispatch_length (isNull : Bool) (len : Nat) (bound : len < 2^64) :
    let count := (!isNull).toNat * len
    count < 2^64 ∧ (count = 0 ↔ isNull = true ∨ len = 0) ∧
    (count ≠ 0 → isNull = false ∧ count = len) := by
  cases isNull <;> simp [bound]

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
    exits ffi_bpftime_progs_create 2 "_0 = read INVALID; " [5,10] ∧
    exits ffi_bpftime_progs_create 4 "_0 = read INVALID; " [5,10] ∧
    exits shm_handler_manager_create_link 10 "_0 = wrap.-(read EBADF); " [14] ∧
    exits ffi_bpftime_attach_ctx_register_ops 2 "_0 = read INVALID; " [6] ∧
    exits ffi_attach_dispatch 2 "_0 = read INVALID; " [18] ∧
    exits ffi_attach 21 "_0 = Result::Err { _0: read INVALID }; " [22,25] ∧
    exits ffi_register_c_ops 13 "_0 = read INVALID; " [18,23] ∧
    exits ffi_register_c_ops 17
      "_17 = wrap.-(read bpftime_runtime::sys::abi::ENOMEM); _0 = cast<i32>(move _17); " [18,23] ∧
    ops sys_abi_ENOMEM 0 = some "_0 = const 12i64; return;" := by decide +kernel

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
    exits shm_lock_retry 49
      "_64 = wrap.-(read bpftime_runtime::sys::abi::EBUSY); _63 = cast<i32>(move _64); _0 = Result::Err { _0: move _63 }; " [50] := by
  decide +kernel
theorem link_encoding :
    ops ffi_attach 1 = some "fd = copy (cb as variant Callback::Link)._0; tkt = copy (cb as variant Callback::Link)._1; _13 = copy fd; _14 = copy tkt; _12 = link_fits(move _13, move _14) -> bb2 (unwind: bb26);" ∧
    ops ffi_attach 7 = some "val_25 = copy (_18 as variant ControlFlow::Continue)._0; _17 = copy val_25; ops = copy _17._0; obj = copy _17._1; _30 = copy tkt; _31 = cast<u32>(const 16i32); _32 = move _31 < const 64u32; assert assert(move _32 == true) (overflow) -> bb8 (unwind: bb26);" ∧
    ops ffi_attach 8 = some "_29 = move _30 wrap.<< const 16i32; _34 = copy fd; _33 = cast<u64>(move _34); _28 = move _29 | move _33; _27 = cast<usize>(move _28); data = cast_with_exposed<*mut c_void>(move _27); _39 = copy ops.attach; _38 = ok_or<unsafe extern \"C\" fn(*mut c_void, unsafe extern \"C\" fn(*mut c_void, *mut c_void, usize, *mut u64) -> i32, *mut c_void, *mut c_void, i32) -> i32, i32>[{built_in impl Sized for unsafe extern \"C\" fn(*mut c_void, unsafe extern \"C\" fn(*mut c_void, *mut c_void, usize, *mut u64) -> i32, *mut c_void, *mut c_void, i32) -> i32}, {built_in impl Sized for i32}, {built_in impl Destruct for i32}](move _39, read MISSING) -> bb9 (unwind: bb26);" ∧
    ops ffi_attach 11 = some "val_43 = copy (_37 as variant ControlFlow::Continue)._0; _36 = copy val_43; _44 = copy obj; _45 = fn_def_to_fn_ptr(const dispatch); _46 = copy data; _48 = copy event; _47 = cast_with_exposed<*mut c_void>(move _48); _49 = copy ty; rc = (move _36)(move _44, move _45, move _46, move _47, move _49) -> bb12 (unwind: bb26);" ∧
    ops ffi_attach_dispatch 11 = some "_26 = copy data; _25 = cast_expose<usize>(move _26); _24 = cast<u64>(move _25); _29 = copy ptr; _30 = copy cnt; _28 = from_raw_parts_mut<'33, u8>[{built_in impl Sized for u8}](move _29, move _30) -> bb12 (unwind: bb21);" ∧
    ops ffi_attach_dispatch 12 = some "_27 = &mut (*_28) with_metadata(read _28.metadata); _23 = (move _24, move _27); raw = copy _23._0; slice = move _23._1; _34 = copy raw; _33 = move _34 & const 65535u64; _32 = cast<i32>(move _33); _36 = copy raw; _37 = cast<u32>(const 16i32); _38 = move _37 < const 64u32; assert assert(move _38 == true) (overflow) -> bb13 (unwind: bb21);" ∧
    ops ffi_attach_dispatch 13 = some "_35 = move _36 wrap.>> const 16i32; _39 = &two-phase-mut (*slice) with_metadata(read slice.metadata); res = run_link<'40>(move _32, move _35, move _39) -> bb14 (unwind: bb21);" := by
  decide +kernel
end Flow
