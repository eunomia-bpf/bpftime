import InlineHookCore.Runtime

namespace Flow.Runtime
set_option maxHeartbeats 4000000

-- Each program counter identifies the call site, including cases with
-- multiple atomic stores. Lean checks the separating region against every
-- edge. Back edges and early exits need no unrolling.

theorem probe_before_signal :
    Requires os_quiesce_invite 17 "verihook::os::quiesce::signal" "verihook::os::quiesce::blocked" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 29, 30, 31, 32, 33, 34, 35]
  · decide +kernel

theorem publish_slot_before_send :
    Requires os_quiesce_invite 17 "verihook::os::quiesce::signal" "core::sync::atomic::store" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
  · decide +kernel

theorem save_pc_before_sleep :
    Requires os_quiesce_park 12 "verihook::os::quiesce::futex" "core::sync::atomic::store" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 18]
  · decide +kernel

theorem scan_before_snapshot :
    Requires os_quiesce_park_all 19 "verihook::engine::lifecycle::snapshot" "verihook::os::with_proc" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 69, 70, 71, 72, 73, 74, 75]
  · decide +kernel

theorem snapshot_before_pc_check :
    Requires os_quiesce_park_all 26 "core::slice::iter::all" "verihook::engine::lifecycle::snapshot" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75]
  · decide +kernel

theorem park_before_commit :
    Requires os_quiesce_settle 29 "core::result::and_then" "verihook::os::quiesce::park_all" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 27, 32, 33, 34]
  · decide +kernel

theorem drain_before_retry_pause :
    Requires os_quiesce_settle 22 "verihook::os::quiesce::pause" "verihook::os::quiesce::release" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 27, 29, 30, 31, 32, 33, 34]
  · decide +kernel

theorem check_before_recycle :
    Requires os_quiesce_release 27 "core::sync::atomic::store" "verihook::engine::lifecycle::drained" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 36, 37, 38, 39, 40, 41, 42]
  · decide +kernel

theorem release_before_restore :
    Requires os_quiesce_finish 3 "verihook::os::quiesce::action" "verihook::os::quiesce::release" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0]
  · decide +kernel

theorem cleanup_before_unlock :
    Requires os_quiesce_finish 11 "core::sync::atomic::store" "verihook::engine::lifecycle::finish" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 13]
  · decide +kernel

theorem unique_before_parse :
    Requires os_quiesce_status 8 "verihook::os::quiesce::number" "verihook::engine::maps::unique_field" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 13, 14, 15, 16, 17]
  · decide +kernel

theorem range_before_flags :
    Requires os_guarded 15 "verihook::engine::maps::next_vma" "verihook::engine::maps::lookup" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 21, 23, 24, 25, 26, 27]
  · decide +kernel

theorem header_before_visit :
    Requires got_find 25 "verihook::got::visit" "verihook::engine::got::header_address" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 31, 32, 33, 34, 35, 36, 37, 38, 39]
  · decide +kernel

theorem guard_before_callback :
    Requires route 37 "Indirect" "core::sync::atomic::swap" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 55]
  · decide +kernel

theorem mach_query_before_rollback :
    Requires os_protect 21 "verihook::engine::abi::revert" "verihook::os::perms" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 28, 30, 31]
  · decide +kernel

theorem reserve_before_change :
    Requires attach 33 "verihook::change" "verihook::engine::registry::reserve" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72]
  · decide +kernel

theorem preflight_before_guard :
    Requires patch_text 37 "verihook::with_signal_guard" "verihook::protection" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0]
  · decide +kernel

theorem validate_before_protect :
    Requires commit_text 7 "verihook::os::protect" "verihook::engine::abi::text_write" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0]
  · decide +kernel

theorem protect_before_atomic :
    Requires commit_text 12 "core::sync::atomic::store" "verihook::os::protect" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55]
  · decide +kernel

theorem protect_before_copy :
    Requires commit_text 39 "core::ptr::write_volatile" "verihook::os::protect" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55]
  · decide +kernel

theorem flush_before_rx :
    Requires commit_text 34 "verihook::os::protect" "verihook::os::flush" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55]
  · decide +kernel

theorem linux_flags_before_address :
    Requires os_syscall 5 "verihook::engine::abi::addr" "verihook::engine::abi::linux_flags" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
  · decide +kernel

theorem reserve_before_change_2 :
    Requires attach_2 33 "verihook::change" "verihook::engine::registry::reserve" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72]
  · decide +kernel

theorem preflight_before_guard_2 :
    Requires patch_text_2 37 "verihook::with_signal_guard" "verihook::protection" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0]
  · decide +kernel

theorem validate_before_protect_2 :
    Requires commit_text_2 10 "verihook::os::protect" "verihook::engine::abi::text_write" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 57, 58, 59, 60, 61, 62]
  · decide +kernel

theorem protect_before_atomic_2 :
    Requires commit_text_2 15 "core::sync::atomic::store" "verihook::os::protect" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62]
  · decide +kernel

theorem protect_before_copy_2 :
    Requires commit_text_2 42 "core::ptr::write_volatile" "verihook::os::protect" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62]
  · decide +kernel

theorem flush_before_rx_2 :
    Requires commit_text_2 37 "verihook::os::protect" "verihook::os::flush" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62]
  · decide +kernel

theorem linux_flags_before_address_2 :
    Requires os_syscall_2 5 "verihook::engine::abi::addr" "verihook::engine::abi::linux_flags" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
  · decide +kernel

-- Linux target coverage shares the same control-flow bodies.
theorem guard_before_callback_linux :
    Requires route_2 37 "Indirect" "core::sync::atomic::store" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55]
  · decide +kernel

theorem header_before_visit_arm :
    Requires got_find_2 25 "verihook::got::visit" "verihook::engine::got::header_address" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 31, 32, 33, 34, 35, 36, 37, 38, 39]
  · decide +kernel

theorem install_query_before_reinstall :
    Requires os_quiesce_install 19 "core::result::map_err" "verihook::os::quiesce::action" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 35, 37, 38]
  · decide +kernel

theorem install_query_before_reinstall_2 :
    Requires os_quiesce_install_2 19 "core::result::map_err" "verihook::os::quiesce::action" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 35, 37, 38]
  · decide +kernel

theorem install_action_after_probe :
    Requires os_quiesce_install 13 "verihook::os::quiesce::action" "core::iter::adapters::rev::next" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 38]
  · decide +kernel

theorem open_before_close :
    Requires os_with_proc 8 "verihook::os::sys" "verihook::engine::abi::open_args" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 17, 18, 19]
  · decide +kernel

theorem open_before_read :
    Requires os_with_proc 6 "Indirect" "verihook::engine::abi::open_args" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 17, 18, 19]
  · decide +kernel

theorem read_before_push :
    Requires os_each_line_read 42 "verihook::engine::maps::push_line" "Indirect" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1]
  · decide +kernel

theorem prefix_before_single_threaded :
    Requires os_single_threaded_call_mut 5 "verihook::engine::maps::single_threaded" "core::slice::starts_with" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0]
  · decide +kernel

theorem take_before_release :
    Requires toggle_2 22 "verihook::release" "verihook::engine::registry::take" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]
  · decide +kernel

theorem take_before_release_darwin :
    Requires toggle 22 "verihook::release" "verihook::engine::registry::take" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]
  · decide +kernel

theorem lifecycle_toggle_before_change :
    Requires toggle_2 10 "verihook::change" "verihook::engine::lifecycle::toggle" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 42, 43, 44, 45, 46, 47]
  · decide +kernel

theorem lock_before_install :
    Requires os_quiesce_with_quiesced_threads 15 "verihook::os::quiesce::install" "core::sync::atomic::swap" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]
  · decide +kernel

theorem finish_before_fallback :
    Requires os_quiesce_with_quiesced_threads 36 "core::intrinsics::sub_with_overflow" "verihook::os::quiesce::finish" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63]
  · decide +kernel

theorem push_before_visit :
    Requires os_each_line_read 48 "Indirect" "verihook::engine::maps::push_line" := by
  refine ⟨by decide +kernel, fun _ path => precedes _ _ _ ?_ ?_ path⟩
  · exact [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80]
  · decide +kernel

end Flow.Runtime
