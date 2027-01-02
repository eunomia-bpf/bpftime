import BpftimeRuntime.Verification.MasterSafety
import Lean

#print axioms bpftime_safety_boundaries
#print axioms Flow.bounded_retry
#print axioms bpftime_runtime.try_lease_slot_safe
#print axioms Flow.leaseOrder
#print axioms bpftime_runtime.slab_safe
#print axioms bpftime_runtime.end_safe
#print axioms Flow.allocationOrder
#print axioms Flow.dispatchOrder
#print axioms Flow.symbolicBoundaries

open Lean in
run_cmd do
  let env ← getEnv
  let mut declarations : Nat := 0
  let mut theorems : Nat := 0
  let mut functions : NameSet := {}
  let mut bodies : NameMap (Array Name) := {}
  let mut covered : NameSet := {}
  for mod in env.header.moduleNames, data in env.header.moduleData do
    unless (`BpftimeRuntime).isPrefixOf mod do continue
    let orders ← IO.mkRef (0 : Nat)
    let exclusions ← IO.mkRef (0 : Nat)
    let operands ← IO.mkRef (0 : Nat)
    for name in data.constNames do
      let some info := env.find? name | throwError "missing declaration {name}"
      declarations := declarations + 1
      match info with
      | .axiomInfo _ => throwError "forbidden axiom declaration {name}"
      | .opaqueInfo _ => throwError "forbidden opaque declaration {name}"
      | _ => pure ()
      for a in ← collectAxioms name do
        unless #[``propext, ``Classical.choice, ``Quot.sound].contains a do
          throwError "{name} depends on {a}"
      -- Count the propositions in the order definitions and theorem statements.
      -- robust_before_init also proves a local Requires before splitting paths.
      if (`BpftimeRuntime.Verification).isPrefixOf mod && name.getPrefix == `Flow then
        let prop := match info with
          | .defnInfo d => d.value
          | .thmInfo t => if name == ``Flow.robust_before_init then t.value else t.type
          | _ => info.type
        prop.forEach fun e => do
          if e.isAppOfArity ``Flow.Requires 6 || e.isAppOfArity ``FlowLean.RequiresEvent 3 || e.isAppOfArity ``FlowLean.MustReachBeforeEvent 4 then orders.modify (· + 1)
          if e.isAppOfArity ``Flow.Excludes 4 || e.isAppOfArity ``FlowLean.ExcludesEvent 2 then exclusions.modify (· + 1)
          if e.isAppOfArity ``Flow.ops 2 then operands.modify (· + 1)
      if mod == `BpftimeRuntime.Extraction.Funs then
        if let .defnInfo d := info then
          if !name.isInternal && (`bpftime_runtime).isPrefixOf name then
            bodies := bodies.insert name d.value.getUsedConstants
            if d.type.isForall && !name.toString.contains ".match_" then
              functions := functions.insert name
      -- Count standalone theorem statements only. Automatically generated
      -- equation lemmas and structure projections cannot establish coverage.
      if (`BpftimeRuntime.Verification).isPrefixOf mod && info.isTheorem &&
          #[`Flow, `bpftime_runtime, Name.anonymous].contains name.getPrefix then
        theorems := theorems + 1
        for c in info.type.getUsedConstants do covered := covered.insert c
    if (← orders.get) + (← exclusions.get) + (← operands.get) > 0 then
      logInfo m!"{mod}: {← orders.get} ordering obligations, {← exclusions.get} exclusions, {← operands.get} operand equalities."
  let missing := functions.toArray.filter fun n => !covered.contains n
  -- Also check dependency reachability of constants and trait dictionaries.
  let mut reachable := covered
  for _ in [:bodies.size] do
    let before := reachable.size
    for name in reachable do
      for c in bodies.getD name #[] do reachable := reachable.insert c
    if before == reachable.size then break
  for (name, _) in bodies do
    unless reachable.contains name do throwError "Unreferenced extraction {name}"
  logInfo m!"{declarations} declarations audited, {theorems} verification theorems. Extracted functions named in theorem statements {functions.size - missing.size}/{functions.size}. Reachable definitions {bodies.size}."
  if functions.size < 23 || !missing.isEmpty then
    throwError "Missing coverage {missing}"
