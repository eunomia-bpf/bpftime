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
  unless functions.size ≥ 127 && missing.isEmpty && indirect.isEmpty do
    throwError "Extracted function coverage decreased"
