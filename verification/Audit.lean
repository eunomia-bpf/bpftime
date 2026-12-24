import BpftimeRuntime
import BpftimeVerifier
import BpftimeVm
import BpftimeTrap
import BpftimeTextSegmentTransformer
import BpftimeAttachCommon
import BpftimeSyscallServerRs
import BpftimeNvAttachImpl
import BpftimeKernelUserMap
import BpftimePerfEvent
import Bpftimetool
import BpftimeObject
import BpftimeAgent
import Bpftime
import BpftimeSyscallTrace
import BpftimeStandalone
import BpftimeHost
import BpftimeBpfIter
import BpftimeBuild
import BpftimeFrida
import Primitives
import Lean

#print axioms Flat.cursor_progress
#print axioms Flat.split_result
#print axioms Flat.align_bounds
#print axioms map_supported_iff

-- Check the transitive dependencies of definitions as well as theorems.
open Lean in
run_cmd do
  let env ← getEnv
  let roots := env.header.imports.map fun i => i.module.getRoot
  let mut functions : NameSet := {}
  let mut mentioned : NameSet := {}
  let mut count : Nat := 0
  for mod in env.header.moduleNames, data in env.header.moduleData do
    unless roots.contains mod.getRoot do continue
    if #[`Init, `Std, `Lean, `Mathlib, `Aeneas, `CoreModels].contains mod.getRoot then continue
    for n in data.constNames do
      let some info := env.find? n | throwError "missing {n}"
      count := count + 1
      for a in ← collectAxioms n do
        unless #[``propext, ``Classical.choice, ``Quot.sound].contains a do
          throwError "{n} depends on {a}"
      if mod.toString.endsWith ".Extraction.Funs" then
        if let .defnInfo _ := info then
          -- Auxiliary declarations generated for the interface classes carry no Rust body.
          if !isClass env n.getPrefix && !isClass env n.getPrefix.getPrefix &&
              !env.isProjectionFn n && !n.isInternal && !(← Meta.isMatcher n) then
            functions := functions.insert n
      else if mod.toString.contains ".Verification." && info.isTheorem then
        for c in info.type.getUsedConstants do mentioned := mentioned.insert c
  let missing := functions.toArray.filter fun n => !mentioned.contains n
  unless !functions.isEmpty && missing.isEmpty do
    throwError "Missing direct theorems for {missing}"
  logInfo m!"Audited {count} declarations and {functions.size} extracted definitions."
