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
