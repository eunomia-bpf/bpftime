"""Use the local LP64 interpretation for the emitted scalar notation."""
import json
import re
import sys
from pathlib import Path

def layout():
    crate = json.loads(Path(".lake/bpftime_runtime.llbc").read_text())["translated"]
    types = {"Slab": "shm.segment.Slab", "RawLock": "sys.lock.RawLock"}
    result = []
    for item in crate["type_decls"]:
        if not item or not item["item_meta"]["is_local"]:
            continue
        name = item["item_meta"]["name"][-1].get("Ident", [""])[0]
        if name not in types:
            continue
        [target] = item["layout"]
        if target["key"] != "x86_64-unknown-linux-gnu":
            raise ValueError(target["key"])
        size = target["value"]["size"]["chosen"]["Value"][1]
        n = size["Constant"]["Value"][1][0]["Integer"]["Unsigned"][1]
        result.append(f"instance : Layout {types.pop(name)} := ⟨{int(n)}⟩")
    if types:
        raise ValueError(types)
    return "\n".join(result)


for label, dep in [("Types", "Scalar"), ("Funs", "External")]:
    src = Path(".lake/values_out", label + ".lean").read_text()
    src = src[src.index("namespace bpftime_runtime"):]
    src = re.sub(r"target/[^']*/out/sys_abi.rs", "sys_abi.rs", src)
    src = re.sub(r"@\[(?:global_simps|discriminant)[^\]]*\]\s*", "", src)
    src = re.sub(r"#(?:usize|uscalar|[iu]\d+)\b", "", src)
    src = src.replace(" + ", " +? ").replace(" - ", " -? ").replace(" * ", " *? ")
    src = src.replace(" <<< ", " <<? ").replace(" >>> ", " >>? ")
    header = f"import BpftimeRuntime.{dep}\n\n"
    if label == "Types":
        src = src.replace("end bpftime_runtime", layout() + "\n\nend bpftime_runtime")
    if label == "Funs":
        header += """set_option linter.unusedVariables false
open bpftime_runtime
local infixl:65 " +? " => Usize.checked_add
local infixl:65 " -? " => Usize.checked_sub
local infixl:70 " *? " => Usize.checked_mul
local infixl:75 " <<? " => fun n k : Nat => ok (n * 2^k)
local infixl:75 " >>? " => fun n k : Nat => ok (n / 2^k)
local prefix:75 "-. " => fun n : Int => ok (-n)

"""
    Path(sys.argv[1], label + ".lean").write_text(header + src)
