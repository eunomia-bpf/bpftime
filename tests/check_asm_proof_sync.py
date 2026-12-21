"""Check dispatcher text and symbolic fixups using the production assembler."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

arch = sys.argv[1]
arm = arch == "aarch64"
assert arch in ("x86_64", "aarch64")
root = Path(__file__).resolve().parents[1]
module = "AArch64" if arm else "X86"
source = root / "ffi/src" / (arch + ".S")
proof = root / "verification/InlineHookCore/Isa" / (module + "Dispatcher.lean")
unit = 4 if arm else 1
with tempfile.TemporaryDirectory() as folder:
    obj = Path(folder) / "dispatcher.o"
    raw = obj.with_suffix(".bin")
    subprocess.run(["rustc", "--crate-type=lib", "--emit=obj", "--target",
                    arch + "-unknown-linux-gnu", "-o", obj, "-"], check=True,
                   input=f'#![no_std]\ncore::arch::global_asm!(include_str!("{source}"));',
                   text=True)
    tool = "aarch64-linux-gnu-" if arm else ""
    subprocess.run([tool + "objcopy", "-O", "binary", "-j", ".text", obj, raw], check=True)
    code = raw.read_bytes()
    symbols = subprocess.check_output([tool + "nm", "-n", obj], text=True)
    reloc = subprocess.check_output([tool + "readelf", "-Wr", obj], text=True)

addresses = {k: int(v, 16) for v, k in re.findall(r"^(\w+) T ih_(\w+)$", symbols, re.M)}
start = addresses["return"]
fixups = []
for section in reloc.split("Relocation section "):
    if not section.startswith("'.rela.text'"):
        continue
    for line in section.splitlines():
        parts = line.split()
        if len(parts) >= 5 and re.fullmatch("[0-9a-f]+", parts[0]):
            off = int(parts[0], 16)
            if off >= start:
                fixups.append((off - start, parts[2], " ".join(parts[4:])))
required = ([
    (20, "R_AARCH64_JUMP26", "ih_entry + 0"),
    (208, "R_AARCH64_CALL26", "ih_dispatch + 0"),
] if arm else [
    (19, "R_X86_64_PLT32", "ih_entry - 4"),
    (80, "R_X86_64_GOTTPOFF", "ih_tls - 4"),
    (117, "R_X86_64_PC32", "IH_XSAVE_MASK - 4"),
    (147, "R_X86_64_PLT32", "ih_dispatch - 4"),
    (157, "R_X86_64_PC32", "IH_XSAVE_MASK - 4"),
])
if fixups != required:
    sys.exit(f"unexpected symbolic references: {fixups}")
# RELA keeps addends outside .text. Compare even the unresolved immediates.
assert (len(code) - start) % unit == 0
tables = []
for name, end in [("return", addresses["override"]), ("override", addresses["entry"]),
                  ("entry", len(code))]:
    words = [int.from_bytes(code[i:i+unit], "little") for i in range(addresses[name], end, unit)]
    rows = [", ".join(f"0x{x:0{unit*2}x}" for x in words[i:i+16//unit])
            for i in range(0, len(words), 16//unit)]
    tables.append(f"def {name}Code : List (BitVec {unit*8}) := [\n  " + ",\n  ".join(rows) + "]")
expected = "\n\n".join(tables)
if proof.read_text().split("-- BEGIN TEXT\n")[1].split("\n-- END TEXT")[0] != expected:
    sys.exit(f"{proof.name} disagrees with assembled .text")
print(arch, len(code) - start, "bytes checked")
