import BpftimeRuntime.Extraction.Funs
open CoreModels Aeneas
open Aeneas.Std hiding namespace core alloc
open RustM bpftime_runtime bpftime_runtime.ffi
set_option linter.concreteInstances false

namespace Boundary
variable [Platform] [Handles] [Calls]

theorem config_names (vm log v l) (hv : Calls.name_bytes vm = ok v)
    (hl : Calls.name_bytes log = ok l) :
    bpftime_rs_config_defaults vm log = config.defaults v l := by
  simp [bpftime_rs_config_defaults, hv, hl]

theorem shm_status (p s fd owned) (hn : Calls.name_bytes p = ok s)
    (ha : Calls.acquire s 2#i32 = ok (fd, owned)) :
    bpftime_rs_shm_status p = if fd < 0#i32 then ok fd else Calls.close fd := by
  simp [bpftime_rs_shm_status, hn, ha]

omit [Handles] [Calls] in
theorem initialized (cell) (h : shm.session.INITIALIZED = ok cell) :
    bpftime_global_shm_is_initialized = Platform.load cell Platform.acquire := by
  simp [bpftime_global_shm_is_initialized, h]

theorem init_result (mode result) (h : Calls.initialize_global_shm mode false = ok result) :
    bpftime_initialize_global_shm mode = ok () := by simp [bpftime_initialize_global_shm,h]

theorem detach_result (b) (h : Calls.detach_global_shm = ok b) :
    bpftime_destroy_global_shm = ok () := by simp [bpftime_destroy_global_shm,h]

theorem publish_no_aux (fd code len label ty p) (h : Platform.null U8 = ok p) :
    bpftime_progs_create fd code len label ty =
      Calls.bpftime_publish_prog fd code len label ty p 0#usize := by
  simp [bpftime_progs_create,h]

theorem null_link (fd args) (h : Platform.isNull args = ok true) :
    bpftime_link_create fd args = INVALID := by simp [bpftime_link_create,h]

theorem attach_defaults (perf program) :
    bpftime_attach_perf_to_bpf perf program =
      Calls.attach_link (-1)#i32 perf program .None 0#i32 := rfl

theorem event_kind (fd pid label value ret aux) :
    bpftime_uprobe_create fd pid label value ret aux =
      Calls.probe_event fd pid label value (if ret then 7#i32 else 6#i32) aux := by
  have a : 6#i32 + IScalar.cast_fromBool .I32 true = ok 7#i32 := by rfl
  have b : 6#i32 + IScalar.cast_fromBool .I32 false = ok 6#i32 := by rfl
  cases ret <;> simp [bpftime_uprobe_create,lift,a,b]

theorem custom_event (ty label bytes) (h : Calls.name_bytes label = ok bytes) :
    bpftime_add_custom_perf_event ty label = Calls.event (-1)#i32 ty bytes .None := by
  simp [bpftime_add_custom_perf_event,h]

theorem lookup_origin (fd k sys) :
    bpftime_map_lookup_elem fd k = bpftime_map_lookup_elem_with_origin fd k true ∧
    bpftime_map_lookup_elem_with_origin fd k sys = Calls.lookup fd k sys := ⟨rfl,rfl⟩

theorem update_origin (fd k v f sys p) (h : Platform.castMut v = ok p) :
    bpftime_map_update_elem fd k v f = bpftime_map_update_elem_with_origin fd k v f true ∧
    bpftime_map_update_elem_with_origin fd k v f sys = bpftime_map_apply fd 1#u32 k p f sys := by
  exact ⟨rfl,by simp [bpftime_map_update_elem_with_origin, bpftime_map_apply,h]⟩

theorem delete_origin (fd k sys p) (h : Platform.nullMut U8 = ok p) :
    bpftime_map_delete_elem_with_origin fd k sys = bpftime_map_apply fd 2#u32 k p 0#u64 sys := by
  simp [bpftime_map_delete_elem_with_origin,bpftime_map_apply,h]

theorem apply_args (fd op k v f sys) :
    bpftime_map_apply fd op k v f sys = Calls.apply fd op k v f sys := rfl

theorem config_result : bpftime_config = Calls.config_ptr := rfl

theorem open_error (e p) (h : Calls.open_shm = ok (.Err e)) (hn : Platform.null I8 = ok p) :
    bpftime_shm_open = ok p := by simp [bpftime_shm_open,h,hn,core.result.Result.unwrap_or]

theorem aot_result (fd src len) : bpftime_aot fd src len = Calls.aot fd src len := rfl

theorem close_owner (fd) : bpftime_close fd = Calls.unpublish fd true .None := rfl

theorem absent_program (p : MutRawPtr Handles.ProgState) (back backend destroy)
    (h : Platform.asMut p = ok (.None,back)) :
    bpftime_rs_prog_init p backend = ok () ∧
    bpftime_rs_prog_unload p destroy = INVALID ∧ bpftime_load_program p = INVALID := by
  simp [bpftime_rs_prog_init,bpftime_rs_prog_unload,bpftime_load_program,h,core.option.Option.mapOrMut,INVALID,sys.EINVAL]

theorem program_updates (state destroy) :
    bpftime_load_program.closure.Insts.CoreOpsFunctionFnOnceTupleMut0ProgStateI32.call_once
      () state = Calls.load_program state ∧
    bpftime_rs_prog_unload.closure.Insts.CoreOpsFunctionFnOnceTupleMut0ProgStateI32.call_once
      destroy state = Calls.rs_prog_unload state destroy ∧
    (bpftime_load_program.closure.Insts.CoreOpsFunctionFnOnceTupleMut0ProgStateI32).call_once
      () state = Calls.load_program state ∧
    (bpftime_rs_prog_unload.closure.Insts.CoreOpsFunctionFnOnceTupleMut0ProgStateI32).call_once
      destroy state = Calls.rs_prog_unload state destroy := ⟨rfl,rfl,rfl,rfl⟩

theorem load_args (p signal backend) :
    bpftime_rs_load p signal backend = Calls.rs_load p signal backend := rfl

theorem exec_missing_program (p ctx len out signal link) (h : Platform.asRef p = ok .None) :
    bpftime_rs_exec p ctx len out signal link = INVALID := by simp [bpftime_rs_exec,h]

theorem exec_missing_output (p ctx len out signal link v back)
    (hp : Platform.asRef p = ok (.Some v)) (ho : Platform.asMut out = ok (.None,back)) :
    bpftime_rs_exec p ctx len out signal link =
      if signal then ok (-95)#i32 else INVALID := by
  have neg : -. 95#i64 = ok (-95)#i64 := by rfl
  cases signal <;> simp [bpftime_rs_exec,hp,ho,sys.ENOTSUP,neg]
  rfl

theorem init_without_counter (ctx failed back r) (hr : Calls.ctx_run ctx 0#i32 (-1)#i32 = ok r)
    (hf : Platform.asMut failed = ok (.None,back)) :
    bpftime_attach_ctx_init_from_handlers ctx failed = Platform.minCode r 0#i32 := by
  simp [bpftime_attach_ctx_init_from_handlers,hr,hf]

theorem context_actions (ctx action fd) :
    bpftime_ctx_run ctx action fd = Calls.ctx_run ctx action fd ∧
    bpftime_attach_ctx_attach_uninstantiated ctx = bpftime_ctx_run ctx 1#i32 (-1)#i32 ∧
    bpftime_attach_ctx_detach_all ctx = bpftime_ctx_run ctx 4#i32 (-1)#i32 ∧
    bpftime_attach_ctx_destroy_all ctx = bpftime_ctx_run ctx 5#i32 (-1)#i32 :=
  ⟨rfl,rfl,rfl,rfl⟩

theorem context_lifetime (ctx r) (h : Calls.close_context ctx = ok r) :
    bpftime_attach_ctx_create = Calls.create_context ∧
    bpftime_attach_ctx_destroy ctx = ok r ∧ bpftime_ctx_destroy ctx = ok () := by
  exact ⟨rfl,h,by simp [bpftime_ctx_destroy,h]⟩

theorem reject_long_map_name (fd label attr bytes n) (h : Calls.name_bytes label = ok bytes)
    (hl : core.slice.Slice.len bytes = ok n) (long : n ≥ 40#usize) :
    bpftime_maps_create fd label attr = -. sys.ENAMETOOLONG := by
  simp [bpftime_maps_create,h,hl]
  intro small
  simp at long
  omega

theorem map_size_error (fd e) (h : Calls.map_value_size fd = ok (.Err e)) :
    bpftime_map_value_size_from_syscall fd = ok 0#u32 := by
  simp [bpftime_map_value_size_from_syscall,h,core.result.Result.unwrap_or]

theorem raw_array (fd) : bpftime_get_array_map_raw_data fd = Calls.array_data fd := rfl

open helper.adapters

theorem map_registers (m k v f x) :
    map_update_elem m k v f x = Calls.map_op 1#u32 m k v f ∧
    map_delete_elem m k v f x = Calls.map_op 2#u32 m k 0#u64 0#u64 ∧
    map_push_elem m v f k x = Calls.map_op 5#u32 m v v f ∧
    map_peek_elem m v k f x = Calls.map_op 6#u32 m v v 0#u64 ∧
    map_pop_elem m v k f x = Calls.map_op 7#u32 m v v 0#u64 :=
  ⟨rfl,rfl,rfl,rfl,rfl⟩

theorem ring_registers (data b c d e) :
    ringbuf_submit data b c d e = Calls.commit data 0#i32 ∧
    ringbuf_discard data b c d e = Calls.commit data 1#i32 := ⟨rfl,rfl⟩

theorem no_callback (a b c d e) (hi : Calls.callback true = ok .None)
    (hc : Calls.callback false = ok .None) :
    get_func_ip a b c d e = ok 0#u64 ∧ get_attach_cookie a b c d e = ok 0#u64 := by
  simp [get_func_ip,get_attach_cookie,hi,hc,core.option.Option.unwrap_or]

theorem event_registers (a b c d e) :
    set_retval a b c d e = Calls.override_value 0#u64 a ∧
    get_current_pid_tgid a b c d e = helper.adapters.identity ∧
    helper.adapters.identity = Calls.pid_tgid true := ⟨rfl,rfl,rfl⟩

theorem sampled_clocks (a b c d e) :
    sys.os.MONOTONIC.val = 1 ∧
    ktime_get_ns a b c d e = Calls.sample_clock 1#i32 ∧
    ktime_get_coarse_ns a b c d e = Calls.sample_clock 6#i32 ∧
    ktime_get_tai_ns a b c d e = helper.adapters.clock 11#i32 := by
  unfold ktime_get_ns sys.os.MONOTONIC
  exact ⟨rfl,rfl,rfl,rfl⟩

theorem clock_error (id) (h : Calls.clock id = ok .None) :
    helper.adapters.clock id = ok 0#u64 := by
  simp [helper.adapters.clock,h,core.option.Option.unwrap_or]

theorem formatting (dst size fmt data len x y)
    (ht : Calls.format_output 0#u64 size fmt data len true = ok x)
    (hs : Calls.format_output dst size fmt data len false = ok y) :
    trace_vprintk fmt size data len = ok (IScalar.hcast .U64 x) ∧
    snprintf dst size fmt data len = ok (IScalar.hcast .U64 y) := by
  simp [trace_vprintk,snprintf,ht,hs]

theorem read_result (dst n src d e rc)
    (hr : Calls.probe (UScalar.cast .Usize dst) (UScalar.cast .Usize n)
      (UScalar.cast .Usize src) = ok rc) :
    probe_read dst n src d e = ok (IScalar.hcast .U64 rc) ∧
    bpf_probe_read_str (UScalar.cast .Usize dst) (UScalar.cast .Usize n) src d e =
      Calls.probe_string (UScalar.cast .Usize dst) (UScalar.cast .Usize n)
        (UScalar.cast .Usize src) false := by
  simp [probe_read,bpf_probe_read_str,lift,hr]

theorem missing_handler (fd kind) (hk : Calls.get fd kind = ok .None)
    (hn : Calls.get fd 0#i32 = ok .None) :
    bpftime_handler fd kind = Platform.null handler.table.Handler ∧
    bpftime_handler_name fd = Platform.null I8 ∧ bpftime_handler_data fd kind = Platform.nullMut U8 := by
  simp [bpftime_handler,bpftime_handler_name,bpftime_handler_data,hk,hn]

theorem handler_fields (fd h) (hg : Calls.get fd 0#i32 = ok (.Some h)) :
    bpftime_handler fd 0#i32 = Platform.fromRef h ∧
    bpftime_handler_name fd = Calls.label h ∧ bpftime_handler_data fd 0#i32 = Calls.data h := by
  simp [bpftime_handler,bpftime_handler_name,bpftime_handler_data,hg]

theorem remove_named (p b) (hp : Calls.shm_name = ok p) (hr : Calls.bpftime_rs_shm_remove p = ok b) :
    bpftime_remove_global_shm = ok () := by simp [bpftime_remove_global_shm,hp,hr]

open bpftime_link_create.closure.Insts
omit [Calls] [Handles] in
theorem cookie_offset (args p q) (hc : Platform.castPtr U64 args = ok p)
    (ha : Platform.addPtr p 2#usize = ok q) :
    CoreOpsFunctionFnOnceTupleU64.call_once args () = Platform.readPtr q ∧
    CoreOpsFunctionFnOnceTupleU64.call_once args () = (CoreOpsFunctionFnOnceTupleU64).call_once args () := by
  constructor
  · simp [CoreOpsFunctionFnOnceTupleU64.call_once,hc,ha]
  · rfl

omit [Platform] [Calls] [Handles] in
theorem valid_format (n r : U64) (h : n % 8#u64 = ok r) :
    valid_args n = ok true ↔ n.val ≤ 96 ∧ r = 0#u64 := by
  simp [valid_args,bpftime_runtime.core.num.U64.is_multiple_of,h]
  split_ifs <;> simp_all
  split <;> simp_all
  contradiction

end Boundary
