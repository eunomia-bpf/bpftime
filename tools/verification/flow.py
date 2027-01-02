"""Render local unstructured bodies, including closures and cleanup edges."""
import json
from pathlib import Path
import re
import subprocess
import sys


def name(meta):
    parts = []
    for part in meta["name"]:
        key = part.get("Ident", part.get("Builtin"))
        if key and isinstance(key[0], str):
            parts.append(key[0] + (str(key[1]) if key[1] else ""))
    return "::".join(parts).removeprefix("bpftime_runtime::")


def terminator(term, names):
    if isinstance(term, str):
        return term, []
    [(kind, data)] = term.items()
    if kind == "Switch":
        return kind, data["branches"]
    if kind == "Goto":
        return kind, [data["target"]]
    if kind == "UnwindTerminate":
        return kind, []
    if kind == "InlineAsm":
        edges = [data["fallthrough"], *data["labels"], data["on_unwind"]]
    elif kind in ("Call", "Assert", "Drop"):
        edges = [data["target"], data["on_unwind"]]
        if kind == "Call":
            callee = data["call"]["func"].get("Regular", {}).get("kind", {})
            kind = names[callee["Fun"]] if "Fun" in callee else "Indirect"
    else:
        raise ValueError(term)
    return kind, [i for i in edges if i is not None]


def is_c_abi(abi):
    return abi == "C" or abi == {"C": {"unwind": False}}


assert not is_c_abi("RustCall")
assert not is_c_abi({"C": {"unwind": True}})


def graphs(charon):
    raw = json.loads(Path(".lake/runtime.ullbc").read_text())
    if raw["has_errors"]:
        raise ValueError("incomplete translation")
    crate = raw["translated"]
    names, local = {}, []
    for f in crate["fun_decls"]:
        if not f:
            continue
        meta = f["item_meta"]
        names[f["def_id"]] = name(meta)
        if meta["is_local"] and "Extern" not in f["body"]:
            if meta["has_errors"] or "Unstructured" not in f["body"]:
                raise ValueError(meta["name"])
            local.append(f)
    # Rust visibility also covers mangled APIs and callbacks. Check every
    # exported definition for an explicit external symbol, regardless of ABI.
    exported = {f["def_id"] for f in local if f["item_meta"]["attr_info"]["exported"]}
    print(f"{len(exported)} exported local definitions including mangled names")
    crate["ordered_decls"] = [{"Fun": {"NonRec": f["def_id"]}} for f in local]
    ordered = Path(".lake/ordered.ullbc")
    ordered.write_text(json.dumps(raw))
    text = subprocess.check_output([charon, "pretty-print", ordered], text=True)
    blocks = iter(re.findall(r"^    bb(\d+)(?: \(\w+\))?: \{\n(.*?)^    \}$",
                             text, re.M | re.S))
    seen = set()
    for f in local:
        meta = f["item_meta"]
        span = meta["span"]["Untagged"]["data"]
        src = crate["files"][span["file_id"]]["name"]["Local"]
        if src.startswith("target/"):
            src = Path(src).name
        base = name(meta).replace("::", "_")
        ident, n = base, 1
        while ident in seen:
            n += 1
            ident = f"{base}_{n}"
        seen.add(ident)
        visible = f["def_id"] in exported
        named = any({"NoMangle", "ExportName"}.intersection(a.get("Builtin", {}))
                    for a in meta["attr_info"]["attributes"])
        # Public FFI types also export Rust trait methods (COps::clone).
        # Keep their bodies, but require symbols only for the free functions.
        rust_method = f["signature"]["abi"] == "Rust" and any(
            "Trait" in part.get("Impl", {}) for part in meta["name"])
        export = named or (visible and src == "runtime/src/ffi.rs" and not rust_method)
        if export and (not visible or not named or src != "runtime/src/ffi.rs"
                       or not is_c_abi(f["signature"]["abi"])):
            raise ValueError(f"invalid C export {ident} in {src}")
        code = []
        for pc, block in enumerate(f["body"]["Unstructured"]["body"]):
            idx, ops = next(blocks)
            if pc != int(idx):
                raise ValueError((ident, pc, idx))
            event, edges = terminator(block["terminator"]["kind"], names)
            ops = " ".join(line.strip() for line in ops.splitlines()
                           if not line.strip().startswith(("storage_", "fake_read(")))
            term = ops.rsplit("; ", 1)[-1]
            printed = {int(n) for n in re.findall(r"bb(\d+)", term)}
            if printed != set(edges):
                raise ValueError((ident, pc, term, edges))
            code.append((event, edges, ops))
        yield ident, src, span["beg"]["line"], code, export
    if next(blocks, None) is not None:
        raise ValueError("extra blocks")


def quote(s):
    # Qualify the perf routine whose short Rust name is a Lean proof keyword.
    s = s.replace("shm::perf::admit", "shm_perf_admit").replace("= admit<", "= shm_perf_admit<")
    return json.dumps(s, ensure_ascii=False)


def generate(charon, output):
    bodies = list(graphs(charon))
    with open(output, "w") as out:
        print("import BpftimeRuntime.Flow\n\nnamespace Flow.Runtime",
              "set_option maxRecDepth 8192", "set_option maxHeartbeats 8000000",
              sep="\n", file=out)
        for ident, src, line, code, _ in bodies:
            print(f"\n-- {src}:{line}\ndef «{ident}» : Body := ⟨[", file=out)
            rows = [f"  ⟨{quote(event)}, {edges}, [], {quote(ops)}⟩" for event, edges, ops in code]
            print(",\n".join(rows) + "], by decide +kernel⟩", file=out)
        exports = [i for i, _, _, _, export in bodies if export]
        print("\ndef exports : List Body := [\n  " + ",\n  ".join(exports) + "]", file=out)
        print("\nend Flow.Runtime", file=out)
    print(f"{len(bodies)} local bodies, {sum(len(b[3]) for b in bodies)} blocks, {len(exports)} exports")


if __name__ == "__main__":
    generate(*sys.argv[1:])
