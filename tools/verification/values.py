"""Use the local LP64 interpretation for the emitted scalar notation."""
import json
import re
import sys
from pathlib import Path


llbc = Path(".lake/bpftime_runtime.llbc")


def path(item):
    return "::".join(part.get("Ident", [""])[0] for part in item["item_meta"]["name"])


def check_arithmetic(dest, expr):
    if "UnaryOp" in expr:
        op, arg = expr["UnaryOp"]
        if "Neg" in op:
            [(kind, operand)] = arg.items()
            ty = operand["Untagged"][1] if kind == "Const" else operand["ty"]
            if ty != dest["ty"] or ty["Untagged"]["Scalar"]["Integer"].get("Signed") != "I64":
                raise ValueError((ty, op))
        return
    if "BinaryOp" not in expr:
        return
    op, lhs, rhs = expr["BinaryOp"]
    if not isinstance(op, dict) or not op.keys() & {"Add", "Sub", "Mul", "Shl", "Shr"}:
        return
    # The result type also determines the width of nonliteral operands.
    width = dest["ty"]["Untagged"]["Scalar"]["Integer"].get("Unsigned")
    literal_shift = width == "U32" and "Shl" in op and "Const" in lhs
    if width not in ("Usize", "U64") and not literal_shift:
        raise ValueError((width, op))
    if op.keys() & {"Shl", "Shr"} and "Const" not in rhs:
        raise ValueError(rhs)


def prepare():
    # The function item has no captures. Give its unused receiver a scalar
    # representation, retaining the original FnOnce implementation and call.
    items = set()

    def lower(obj):
        if "FnDef" in obj:
            fn = obj["FnDef"]
            items.add(fn.get("skip_binder", fn)["kind"]["Fun"])
            return {"Scalar": "Bool"} if "skip_binder" in fn else {"Bool": False}
        if "Assign" in obj:
            check_arithmetic(*obj["Assign"])
        return obj

    raw = json.loads(llbc.read_text(), object_hook=lower)
    if raw["has_errors"]:
        raise ValueError("incomplete translation")
    for i in items:
        if path(raw["translated"]["fun_decls"][i]) != "bpftime_runtime::shm::lock::bpftime_shm_lock_try_acquire":
            raise ValueError(f"unsupported function item {i}")
    llbc.write_text(json.dumps(raw))


def layout():
    crate = json.loads(llbc.read_text())["translated"]
    types = {"bpftime_vm::patch::Insn": "bpftime_vm.patch.Insn",
             "bpftime_runtime::shm::segment::Slab": "shm.segment.Slab",
             "bpftime_runtime::sys::lock::RawLock": "sys.lock.RawLock"}
    result = []
    for item in crate["type_decls"]:
        if not item:
            continue
        name = path(item)
        if not item["item_meta"]["is_local"] and name != "bpftime_vm::patch::Insn":
            continue
        if name not in types:
            continue
        [target] = item["layout"]
        if target["key"] != "x86_64-unknown-linux-gnu":
            raise ValueError(target["key"])
        size = target["value"]["size"]["chosen"]["Untagged"]
        n = size["Constant"]["Untagged"][0]["Integer"]["Unsigned"][1]
        result.append(f"instance : Layout {types.pop(name)} := ⟨{int(n)}⟩")
    if types:
        raise ValueError(types)
    return "\n".join(result)


def notation(line):
    if re.search(r" (?:\+|-|\*) ", line) and re.search(r"#(?:u(?:8|16|32)|i\d+)\b", line):
        raise ValueError(line)
    for shift in re.finditer(r"<<<|>>>", line):
        count = re.match(r" (\d+)#(?:[iu]\d+|usize)\b", line[shift.end():])
        if not count or int(count[1]) >= 64:
            raise ValueError(line)
        if "#u32" in line[:shift.start()]:
            lhs = re.search(r"\b(\d+)#u32 $", line[:shift.start()])
            if not lhs or int(count[1]) >= 32 or int(lhs[1]) << int(count[1]) >= 2**32:
                raise ValueError(line)
    line = re.sub(r"#(?:usize|uscalar|[iu]\d+)\b", "", line)
    # A comparison bound before then_some needs an explicit Boolean result.
    line = re.sub(r"ok \((\w+ <= \w+)\)", r"ok (decide (\1))", line)
    line = line.replace(" + ", " +? ").replace(" - ", " -? ").replace(" * ", " *? ")
    return line.replace(" <<< ", " <<? ").replace(" >>> ", " >>? ")


if sys.argv[1] == "--prepare":
    prepare()
    sys.exit()

for label, dep in [("Types", "Scalar"), ("Funs", "External")]:
    src = Path(".lake/values_out", label + ".lean").read_text()
    src = src[src.index("namespace bpftime_runtime"):]
    src = re.sub(r"target/[^']*/out/sys_abi.rs", "sys_abi.rs", src)
    src = re.sub(r"@\[(?:global_simps|discriminant|rust_type)[^\]]*\]\s*", "", src)
    parts = re.split(r"(/-.*?-/|--[^\n]*)", src, flags=re.S)
    src = "".join(part if i % 2 else "".join(map(notation, part.splitlines(True)))
                  for i, part in enumerate(parts))
    header = f"import BpftimeRuntime.{dep}\n\n"
    if label == "Types":
        src = src.replace("end bpftime_runtime", layout() + "\n\nend bpftime_runtime")
    if label == "Funs":
        header += """set_option linter.unusedVariables false
open bpftime_runtime
local infixl:65 " +? " => Usize.checked_add
local infixl:65 " -? " => Usize.checked_sub
local infixl:70 " *? " => Usize.checked_mul
local infixl:75 " <<? " => Usize.shl
local infixl:75 " >>? " => Usize.shr
local prefix:75 "-. " => I64.neg

"""
    Path(sys.argv[1], label + ".lean").write_text(header + src)
