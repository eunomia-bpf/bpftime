import BpftimeRuntime.Verification.RuntimeOrder
import BpftimeRuntime.Verification.SymbolicOrder
import BpftimeRuntime.Verification.Memory
import BpftimeRuntime.Verification.Values
import BpftimeRuntime.Verification.Retry
import BpftimeRuntime.Verification.Exports

open Flow bpftime_runtime

-- Retain the quantifiers and side conditions of each constituent result.
structure LockSafety : Prop where
  raw : LockOrder
  policy : RetryOrder
  bounded : type_of% @bounded_retry
  delay : type_of% stripe_delay_safe
  lateDelay : type_of% stripe_late_delay_safe
  exhausted : type_of% @exhausted_busy
  recovery : type_of% @owner_dead
  errors : type_of% failed_locks
  nested : type_of% @reentry_exit
  empty : type_of% empty_lease
  lease : type_of% try_lease_slot_safe

structure AttachSafety : Prop where
  scope : type_of% probe_scope
  generation : type_of% pin_generation
  pin : LeaseOrder
  teardown : TeardownOrder
  rejected : type_of% rejected_links

structure MemorySafety : Prop where
  slab : type_of% slab_safe
  filter : type_of% slab_filter
  alignment : type_of% @align_up_safe
  capacity : type_of% ring_new
  record : type_of% @record_size_safe
  payload : type_of% @record_payload
  discard : type_of% large_record_rejected
  span : type_of% span_safe
  reservation : type_of% @end_safe
  rejection : type_of% end_filter
  instructions : type_of% instruction_extent
  scan : type_of% scan_range
  index : type_of% scan_bounds
  query : type_of% query_values
  available : type_of% query_available
  stride : type_of% stride_aligned
  width : type_of% map_width
  extent : type_of% @plan_extent
  ringBytes : type_of% ring_extent
  allocation : AllocationOrder
  views : ViewOrder

structure FFISafety : Prop where
  buffer : type_of% valid_buffer_iff
  link : type_of% link_fields
  roundTrip : type_of% link_round_trip
  encoding : type_of% link_encoding
  exports : type_of% export_targets
  arithmetic : type_of% export_arithmetic
  length : type_of% dispatch_length
  program : type_of% @program_before_link
  rejected : type_of% rejected_inputs
  exits : type_of% @exit_path
  validation : BufferOrder
  dispatch : DispatchOrder

structure SafetyBoundaries : Prop where
  locks : LockSafety
  attach : AttachSafety
  memory : MemorySafety
  ffi : FFISafety
  symbolic : SymbolicBoundaries

theorem bpftime_safety_boundaries : SafetyBoundaries :=
  ⟨⟨lockOrder, retryOrder, @bounded_retry, stripe_delay_safe, stripe_late_delay_safe,
    @exhausted_busy, @owner_dead, failed_locks, @reentry_exit, empty_lease,
    try_lease_slot_safe⟩,
   ⟨probe_scope, pin_generation, leaseOrder, teardownOrder, rejected_links⟩,
   ⟨slab_safe, slab_filter, @align_up_safe, ring_new, @record_size_safe, @record_payload, large_record_rejected,
    span_safe, @end_safe, end_filter, instruction_extent, scan_range, scan_bounds, query_values,
    query_available, stride_aligned, map_width, @plan_extent, ring_extent, allocationOrder, viewOrder⟩,
   ⟨valid_buffer_iff, link_fields, link_round_trip, link_encoding, export_targets, export_arithmetic,
    dispatch_length, @program_before_link, rejected_inputs, @exit_path, bufferOrder, dispatchOrder⟩,
   symbolicBoundaries⟩
