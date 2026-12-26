"""Bind missing operations as universally quantified inputs to generated code."""
import json
import os
import re
import subprocess
import tomllib
from pathlib import Path

root = Path("verification")
config = tomllib.loads(Path("hax.toml").read_text())
cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
aeneas = cache / "hax/tools/aeneas" / config["tools"]["aeneas"] / "aeneas"
libs = tomllib.loads((root / "lakefile.toml").read_text())["lean_lib"]
modules = {root / lib["srcDir"]: lib["name"] for lib in libs if "srcDir" in lib}


def emit_core(scenario, dest, module, llbc):
    # Include every specialization, including repeated method names.
    methods = {arg.split("::")[-1] for arg in scenario.get("charon-args", [])
               if arg.startswith("--include=core::")}
    if not methods:
        return
    data = json.loads(llbc.read_bytes())
    found = set()
    for fn in data["translated"]["fun_decls"]:
        if not fn:
            continue
        meta = fn["item_meta"]
        path = meta["name"]
        name = path[-1].get("Ident", [None])[0]
        if path[0] == {"Ident": ["core", 0]} and name in methods:
            if "Structured" not in fn["body"]:
                raise ValueError(f"{llbc}: missing library body for {path}")
            meta["is_local"] = True
            found.add(name)
    if methods != found:
        raise ValueError(f"{llbc}: missing {methods - found}")
    llbc.write_text(json.dumps(data))
    subprocess.run([aeneas, "-backend", "lean", "-core-models-lib", "-split-files",
                    "-specs", "hax", llbc, "-dest", dest, "-subdir",
                    f"{module}/Extraction", *scenario["aeneas-args"], "-no-progress-bar"],
                   check=True)


def parameters(folder, kind, text):
    # Convert the external interface, never the implementation, into inputs.
    # Lean rejects unresolved names and infers the instance arguments in use.
    template = folder / f"{kind}External_Template.lean"
    if not template.exists():
        return ""
    fields = []
    aliases = []
    cls = "Handles" if kind == "Types" else "Calls"
    for decl in template.read_text().split("\naxiom ")[1:]:
        name, signature = decl.split("\n\n")[0].strip().split(None, 1)
        if name not in text:
            continue
        field = name.split(".")[-1]
        signature = " ".join(signature.split())
        # CoreModels Debug expects the updated formatter without a back function.
        if name.endswith(".CoreFmtDebug.fmt"):
            signature = signature.removesuffix(" × (core.fmt.Formatter → core.fmt.Formatter))") + ")"
        fields.append(f"  {field} {signature}")
        aliases.append(f'local notation "{name}" => {cls}.{field}')
    if not fields:
        return ""
    return "\n".join([f"class {cls} where", *fields, f"variable [{cls}]", *aliases, ""])


metadata = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--no-deps", "--format-version=1", "--locked"]))
crates = {p["name"]: Path(p["manifest_path"]).parent for p in metadata["packages"]}
scenarios = config["scenario"].values()
destinations = {s["package"]: (crates[s["package"]] / s["output-dir"]).resolve().relative_to(Path.cwd())
                for s in scenarios}
packages = {name.replace("-", "_"): modules[dest] for name, dest in destinations.items()}
if set(destinations.values()) != set(modules) or set(destinations) != set(crates):
    raise ValueError("Cargo, hax and Lake must cover the same crates")
# An ignored crate can build locally while its import is missing from a checkout.
tracked = set(subprocess.check_output(["git", "ls-files", "--", root / "*.lean"],
                                      text=True).splitlines())
imports = (root / "Audit.lean").read_text().splitlines()
for lib in libs:
    source = root / lib.get("srcDir", ".") / f'{lib["name"]}.lean'
    if str(source) not in tracked:
        raise SystemExit(f"Untracked Lean library root: {source}")
    if lib["name"] != "Audit" and f'import {lib["name"]}' not in imports:
        raise ValueError(f'Missing Audit import for {lib["name"]}')

# Preserve any existing handwritten files outside the generated tree.
existing = {p for dest, module in modules.items()
            for p in (dest / module / "Assumptions").glob("*.lean")}


def emit(scenario):
    package = scenario["package"].replace("-", "_")
    dest = destinations[scenario["package"]]
    module = modules[dest]
    folder = dest / module / "Extraction"
    emit_core(scenario, dest, module, dest / "llbc" / f"{package}.llbc")
    funs = folder / "Funs.lean"
    code = funs.read_text()
    types = folder / "Types.lean"
    calls = parameters(folder, "Funs", code)
    handles = parameters(folder, "Types", calls + code)
    # Funs already re-exports its types. Drop the generated import wrapper
    # and omit Types only when the backend emitted an empty namespace.
    folder.with_suffix(".lean").unlink(missing_ok=True)
    sources = {}
    type_code = types.read_text() if types.exists() else ""
    if not type_code or type_code.rstrip().endswith(f"namespace {package}\n\nend {package}"):
        types.unlink(missing_ok=True)
        code = code.replace(f"public import {module}.Extraction.Types\n", "")
    else:
        sources[types] = type_code
    sources[funs] = code
    for path, text in sources.items():
        text = re.sub(r"^public import .*\.Extraction\.(Types|Funs)External\n", "", text, flags=re.M)
        imports = "public import Primitives\n"
        for other, other_module in packages.items():
            if other != package and other + "." in text:
                imports += f"public import {other_module}.Extraction.Funs\n"
        text = text.replace("@[expose] public section", imports + "@[expose] public section")
        prelude = "set_option linter.concreteInstances false\nopen scoped Bridge\nvariable [Platform]\n"
        if path == funs:
            # Mutable Try calls return a write-back function absent from CoreModels.
            text = re.sub(r"(let \(\w+, branch_back\) ←\s+)core.option.Option.Insts.CoreOpsTry_traitTry.branch\b",
                          r"\1Platform.branchMut", text)
            text = re.sub(r"(let \(\w+, _\) ←\s+)core.option.Option.Insts.CoreOpsTry_traitFromResidualOptionNever.from_residual\b",
                          r"\1Platform.residualMut", text)
            # Cross-crate constants were already evaluated in the defining module.
            text = re.sub(r"← (bpftime_attach_common\.sys\.(?:EINVAL|ENOENT))\n", r"← ok \1\n", text)
            # Captured mutable references add two write-backs to the closure
            # result. Keep the dictionary in sync with the extracted method.
            if package == "bpftime_verifier":
                text = text.replace("alloc.alloc.Global) (ConstRawPtr Std.I8) := {",
                    "alloc.alloc.Global) (ConstRawPtr Std.I8 × bpftime_helper_proto.closure × "
                    "bpftime_helper_proto.closure) := {")
            text = re.sub(r"prog\.vm\.ProgState\s+Std\.I32 := {",
                                "prog.vm.ProgState (Std.I32 × prog.vm.ProgState) := {", text)
            text = re.sub(r"(let \(\w+, _\) ←\s+)core.option.Option.map_or\b",
                          r"\1core.option.Option.mapOrMut", text)
            prelude += handles + calls
            # The backend erases the type of size_of. Keep each observation independent.
            for i in range(text.count("core.mem.size_of")):
                prelude += f"variable (layoutSize{i} : RustM Std.Usize)\n"
                text = text.replace("core.mem.size_of", f"layoutSize{i}", 1)
            # Annotate Boolean short-circuit joins before Lean infers Prop.
            text = re.sub(r"(let \w+)( ←\s+if [^\n]+?\s+then ok (?:false|true)\s+else ok \()", r"\1 : Bool\2", text)
        if "bpftime_runtime.sys.platform.bpftime_possible_cpus" in text:
            prelude += "variable [bpftime_runtime.Handles] [bpftime_runtime.Calls]\n"
            text = text.replace("bpftime_runtime.sys.platform.bpftime_possible_cpus",
                                "bpftime_runtime.Calls.bpftime_possible_cpus")
        if "bpftime_runtime.prog.vm.ProgState" in text:
            prelude += 'variable [bpftime_runtime.Handles]\nlocal notation "bpftime_runtime.prog.vm.ProgState" => bpftime_runtime.Handles.ProgState\n'
        key = f"namespace {package}\n"
        if key not in text:
            raise ValueError(f"unexpected namespace in {path}")
        text = text.replace(key, key + prelude)
        path.write_text("\n".join(line.rstrip() for line in text.splitlines()).rstrip() + "\n")
    for kind in ("Types", "Funs"):
        for suffix in ("External", "External_Template"):
            (folder / f"{kind}{suffix}.lean").unlink(missing_ok=True)
        seed = folder.parent / "Assumptions" / f"{kind}External.lean"
        if seed not in existing and seed.exists() and "-- Seeded by hax" in seed.read_text():
            seed.unlink()

if __name__ == "__main__":
    subprocess.run(["cargo", "hax", "extract", "--locked"], check=True)
    for scenario in scenarios:
        emit(scenario)
