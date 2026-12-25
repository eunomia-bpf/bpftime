import InlineHookCore.Verification.RuntimeOrder
import InlineHookCore.Verification.Quiesce
import InlineHookCore.Verification.Boundary
import InlineHookCore.Verification.MasterNonDestruction
import InlineHookCore.Verification.Loaded
import InlineHookCore.Verification.Registry
import InlineHookCore.Isa.EndToEnd
import InlineHookCore.Verification.Landing
import InlineHookCore.Verification.Pages
import InlineHookCore.Verification.ArmMemoryModel
import InlineHookCore.Verification.Interleaving
import InlineHookCore.Verification.Probes
import InlineHookCore.Isa.X86Relocation
import InlineHookCore.Isa.Thunks
import InlineHookCore.Isa.X86Dispatcher
import InlineHookCore.Isa.ArmRelocation
import InlineHookCore.Isa.Check
import InlineHookCore.Isa.AArch64Dispatcher
import InlineHookCore.Extraction
import InlineHookCore.Verification.Parsing
import InlineHookCore.Verification.ProofObligations
import InlineHookCore.Verification.Planning
import InlineHookCore.Verification.Bounds
import InlineHookCore.Verification.Relocation
import InlineHookCore.Verification.Retention
import InlineHookCore.Extraction.FunsExternal_Template
import InlineHookCore.Extraction.TypesExternal_Template
import Lean

#print axioms universal_non_destruction

-- Exercise the trace-indexed interface, including every intermediate step.
example (sys : WeakMemory.SystemAssumptions) {xs s b a u}
    (run : WeakMemory.Trace sys xs s) (mem : (b,a,u) ∈ xs) :
    WeakMemory.Pinned b ∧ SafeStep sys b u a ∧ WeakMemory.Pinned u ∧ WeakMemory.Visible u.log :=
  (universal_non_destruction sys run).2.2.2.2.2.2 b a u mem

open Lean in
run_cmd do
  let env ← getEnv
  let mut seen : NameSet := {}
  let mut pending := #[``universal_non_destruction]
  while !pending.isEmpty do
    let n := pending.back!
    pending := pending.pop
    if seen.contains n then continue
    seen := seen.insert n
    let some info := env.find? n | continue
    if let some v := info.value? (allowOpaque := true) then
      for c in v.getUsedConstants do
        if c == ``safe_step || c == ``boundary_guarantees || c == ``universal_non_destruction ||
            #[`WeakMemory,`Installation,`Retention,`inline_hook_core,`PublicIsa,
              `AArch64Dispatcher,`X86Dispatcher,`AtomicQword].any (·.isPrefixOf c) then
          pending := pending.push c
  for n in #[``safe_step,``WeakMemory.trace_to_graph,``WeakMemory.step_pinned,
      ``WeakMemory.switch_visibility,``WeakMemory.covers,``Retention.saved_return,
      ``Installation.maintenance,``Installation.footprint,``Installation.atomic_safe,
      ``AtomicQword.atomic_qword_result,``inline_hook_core.intel_summary,``Installation.shadow_gate,``inline_hook_core.loaded_find,
      ``PublicIsa.Intel.stream,``PublicIsa.Arm.stream,``inline_hook_core.plan_sound,
      ``X86Dispatcher.frame_round_trip,``AArch64Dispatcher.frame_round_trip,
      ``X86Dispatcher.edge_stubs_decoded,``X86Dispatcher.darwin_structure,
      ``AArch64Dispatcher.bridge_bytes,``AArch64Dispatcher.darwin_structure,
      ``Installation.window_safe,``inline_hook_core.OS.page_disjoint,
      ``inline_hook_core.OS.verified_protect,``inline_hook_core.OS.protect_live,
      ``inline_hook_core.OS.boundary_trace,``inline_hook_core.OS.step_live,
      ``inline_hook_core.OS.resource_abi,``inline_hook_core.OS.exchange_disjoint,
      ``inline_hook_core.signal_contract,``inline_hook_core.linux_fd_hygiene,
      ``inline_hook_core.OS.relro_restored,``inline_hook_core.OS.read_safe,
      ``inline_hook_core.darwin_unwind_contract,``inline_hook_core.darwin_protect_rollback,
      ``inline_hook_core.stack_frame_unwind_contract,``inline_hook_core.stack_return_sentinels,
      ``inline_hook_core.fast_sp_offset_spec,``inline_hook_core.plan_stack_frame,
      ``Retention.owns_frame_spec,``Retention.peek_top_saved,
      ``inline_hook_core.mode_valid,``AArch64Dispatcher.stack_return_modifier,
      ``X86Dispatcher.stack_frame_stubs_decoded,``AArch64Dispatcher.stack_frame_stubs_decoded,
      ``inline_hook_core.parse_line_spec,``inline_hook_core.push_line_spec] do
    unless seen.contains n do throwError "Missing trace proof dependency {n}"

open Lean in
run_cmd do
  let env ← getEnv
  let mut count : Nat := 0
  let mut functions : NameSet := {}
  let mut mentioned : NameSet := {}
  let mut deps : NameMap (Array Name) := {}
  for mod in env.header.moduleNames, data in env.header.moduleData do
    unless (`InlineHookCore).isPrefixOf mod do continue
    for n in data.constNames do
      let some info := env.find? n | throwError "missing {n}"
      count := count + 1
      for a in ← collectAxioms n do
        unless #[``propext, ``Classical.choice, ``Quot.sound].contains a do
          throwError "{n} depends on {a}"
      if mod == `InlineHookCore.Extraction.Funs then
        if let .defnInfo d := info then
          deps := deps.insert n d.value.getUsedConstants
          if (`inline_hook_core).isPrefixOf n && d.type.isForall &&
              !n.isInternal && !n.toString.contains "Insts" &&
              !n.toString.contains "_loop" && !n.toString.contains ".match_" then
            functions := functions.insert n
      else if info.isTheorem then
        for c in info.type.getUsedConstants do mentioned := mentioned.insert c
  let mut reachable := mentioned
  for _ in [:deps.size] do
    let before := reachable.size
    for n in reachable do
      for c in (deps.getD n #[]) do reachable := reachable.insert c
    if before == reachable.size then break
  let indirect := functions.toArray.filter fun n => !mentioned.contains n
  let missing := functions.toArray.filter fun n => !reachable.contains n
  logInfo m!"Audited {count} declarations. Extraction: {functions.size - indirect.size}/{functions.size} named in theorem statements, {functions.size - missing.size}/{functions.size} reachable. Missing: {missing}. No direct reference: {indirect}"
  unless functions.size ≥ 128 && missing.isEmpty && indirect.isEmpty do
    throwError "Extracted function coverage decreased"
