"""Join source spans from the audited Lean extraction to each Cargo target."""
from collections import Counter
import json
import os
import re
from pathlib import Path
import subprocess
import tomllib

root = Path(__file__).resolve().parents[1]
os.chdir(root)
cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
config = tomllib.loads(Path("hax.toml").read_text())
charon = cache / "hax/tools/charon" / config["tools"]["charon"] / "charon"
scenarios = {s["package"]: s for s in config["scenario"].values()}
workspace = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--no-deps", "--format-version=1", "--locked"]))


def bodies(path, form):
    # Charon interns spans and types in separate tables. Only top-level
    # pointer arguments/results count, not pointers behind a struct or a ref.
    spans, pointers = {}, set()

    def index(obj):
        if isinstance(obj.get("Value"), list):
            i, value = obj["Value"]
            if isinstance(value, dict):
                if "RawPtr" in value:
                    pointers.add(i)
                if "generated_from_span" in value:
                    spans[i] = value["data"]
        return obj

    def raw(ty):
        if "Deduplicated" in ty:
            return ty["Deduplicated"] in pointers
        return "RawPtr" in (ty["Value"][1] if "Value" in ty else ty["Untagged"])

    data = json.loads(path.read_bytes(), object_hook=index)
    if data["has_errors"]:
        raise SystemExit(f"incomplete translation of {path}")
    crate = data["translated"]
    for f in crate["fun_decls"]:
        if not f or form not in f["body"]:
            continue
        meta = f["item_meta"]
        if not meta["is_local"] or meta["name"][0]["Ident"][0] != crate["crate_name"]:
            continue
        span = meta["span"]
        if "Deduplicated" in span:
            loc = spans[span["Deduplicated"]]
        else:
            loc = (span["Value"][1] if "Value" in span else span["Untagged"])["data"]
        file = crate["files"][loc["file_id"]]["name"]["Local"]
        start, end = loc["beg"], loc["end"]
        pos = f'{start["line"]}:{start["col"]}-{end["line"]}:{end["col"]}'
        name = "::".join(part["Ident"][0] for part in meta["name"] if "Ident" in part)
        sig = f["signature"]
        abi = isinstance(sig["abi"], dict) and "C" in sig["abi"]
        asm = form == "Unstructured" and any(
            "InlineAsm" in stmt["kind"]
            for block in f["body"][form]["body"] if block
            for stmt in [*block["statements"], block["terminator"]])
        ptr = any(map(raw, [*sig["inputs"], sig["output"]]))
        init = isinstance(f["src"], dict) and "GlobalInitializer" in f["src"]
        yield (file, pos, name, abi), (sig["is_unsafe"], ptr, asm), init


def selected(package):
    # A single Rust body can generate loops, closures and trait dictionaries.
    # Require a matching emitted source location and count the MIR body once.
    dest = (Path(package["manifest_path"]).parent / scenarios[package["name"]]["output-dir"]).resolve()
    lean = next(dest.glob("*/Extraction/Funs.lean")).read_text()
    path = dest / "llbc" / (package["name"].replace("-", "_") + ".llbc")
    locations = set(re.findall(r"'([^'\n]+)', lines (\d+:\d+-\d+:\d+)", lean))
    return Counter(key for key, _, _ in bodies(path, "Structured") if key[:2] in locations)


def extract(package, directory, target):
    kinds = target["kind"]
    binary = "bin" in kinds
    dest = Path("verification") / directory / "llbc"
    dest.mkdir(parents=True, exist_ok=True)
    name = target["name"]
    path = dest / f"{name}.{'bin' if binary else 'lib'}.ullbc"
    cmd = [charon, "cargo", "--ullbc", "--dest-file", path]
    if "cdylib" in kinds:
        cmd.append("--rustc-arg=-Zno-link")
    cmd += ["--", "--locked", "-p", package["name"]]
    subprocess.run(cmd + (["--bin", name] if binary else ["--lib"]), check=True)
    return bodies(path, "Unstructured")


def row(directory, n):
    return (f"| {directory} | {n['proved']}/{n['total']} | {n['abi_proved']}/{n['abi']} | "
            f"{n['unsafe']} | {n['raw']} | {n['asm']} | {n['other']} |")


def report():
    rows, inventory, total = [], [], Counter()
    for package in workspace["packages"]:
        directory = Path(package["manifest_path"]).parent.relative_to(root)
        emitted = selected(package)
        counts = Counter()
        for target in package["targets"]:
            kinds = target["kind"]
            if not set(kinds).intersection({"lib", "rlib", "staticlib", "cdylib", "bin"}):
                continue
            for key, flags, init in extract(package, directory, target):
                file, pos, name, abi = key
                unsafe, raw, asm = flags
                proved = emitted[key] > 0
                if proved:
                    emitted[key] -= 1
                counts.update(total=1, proved=proved, abi=abi, abi_proved=abi and proved)
                counts.update(initializers=init, covered_init=init and proved)
                if not proved:
                    counts.update(unsafe=unsafe, raw=raw, asm=asm, other=not (unsafe or raw or asm))
                if abi or any(flags):
                    bits = (abi, *flags, proved)
                    inventory.append(f"{file}:{pos}\t{name}\t" + "\t".join(str(int(x)) for x in bits))
        if +emitted:
            raise ValueError(f"missing from default targets: {+emitted}")
        rows.append(row(directory, counts))
        total.update(counts)
    print(f"Includes {total['covered_init']}/{total['initializers']} global initializers.")
    print("| Crate | Local | C ABI | Unsafe | Raw | Assembly | Other |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(*sorted(rows), row("**Total**", total), sep="\n")
    Path("verification/boundaries.tsv").write_text(
        "source\titem\tc_abi\tunsafe_fn\traw_signature\tinline_asm\tcovered\n" +
        "\n".join(sorted(inventory)) + "\n")


if __name__ == "__main__":
    report()
