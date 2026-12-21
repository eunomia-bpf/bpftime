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
    asm = obj.with_suffix(".s")
    subprocess.run(["cc", "-E", "-P", "-U__APPLE__", source, "-o", asm], check=True)
    subprocess.run(["rustc", "--crate-type=lib", "--emit=obj", "--target",
                    arch + "-unknown-linux-gnu", "-o", obj, "-"], check=True,
                   input=f'#![no_std]\ncore::arch::global_asm!(include_str!("{asm}"));',
                   text=True)
    tool = "aarch64-linux-gnu-" if arm else ""
    subprocess.run([tool + "objcopy", "-O", "binary", "-j", ".text", obj, raw], check=True)
    code = raw.read_bytes()
    symbols = subprocess.check_output([tool + "readelf", "-Ws", obj], text=True)
    reloc = subprocess.check_output([tool + "readelf", "-Wr", obj], text=True)
    sections = subprocess.check_output([tool + "readelf", "-WS", obj], text=True)

tls = 592 if arm else 593
tbss = re.search(r"\[\s*(\d+)\]\s+\.tbss\s+NOBITS\s+\w+\s+\w+\s+(\w+)\s+00\s+WAT\s+0\s+0\s+8\s*$", sections, re.M)
assert tbss and int(tbss[2], 16) == tls
assert re.search(rf"\s0+\s+{tls}\s+TLS\s+LOCAL\s+HIDDEN\s+{tbss[1]}\s+ih_tls$", symbols, re.M)
refs = symbols.count("__tls_get_addr")
assert refs == 0
assert f"def tlsLayout : Nat × Nat × Nat := ({tls}, 8, {refs})" in proof.read_text()
functions = sorted((int(off, 16), name) for off, name in re.findall(
    r"^\s*\d+:\s+(\w+)\s+\d+\s+FUNC\s+\w+\s+\w+\s+\d+\s+(\S+)", symbols, re.M))
names = ["tls_address", "return", "override", "entry", "fast_override",
         "fast_entry", "fast_return", "int_entry", "int_return"]
if [name for _, name in functions] != ["ih_" + n for n in names] or functions[0][0]:
    sys.exit(f"unaccounted assembly function: {functions}")
addresses = [offset for offset, _ in functions] + [len(code)]
fixups = []
for section in reloc.split("Relocation section "):
    if not section.startswith("'.rela.text'"):
        continue
    for line in section.splitlines():
        parts = line.split()
        if len(parts) >= 5 and re.fullmatch("[0-9a-f]+", parts[0]):
            off = int(parts[0], 16)
            fixups.append((off, parts[2], " ".join(parts[4:])))
required = ([
    (4, "R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21", "ih_tls + 0"),
    (8, "R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC", "ih_tls + 0"),
    (40, "R_AARCH64_JUMP26", "ih_entry + 0"),
    (228, "R_AARCH64_CALL26", "ih_dispatch + 0"),
    *((n, "R_AARCH64_CALL26", "ih_dispatch_fast + 0") for n in (452, 544, 620, 688)),
] if arm else [
    (12, "R_X86_64_GOTTPOFF", "ih_tls - 4"),
    (36, "R_X86_64_PLT32", "ih_entry - 4"),
    (97, "R_X86_64_GOTTPOFF", "ih_tls - 4"),
    (159, "R_X86_64_PC32", "IH_XSAVE_MASK - 4"),
    (188, "R_X86_64_PLT32", "ih_dispatch - 4"),
    (198, "R_X86_64_PC32", "IH_XSAVE_MASK - 4"),
    *((n, "R_X86_64_PLT32", "ih_dispatch_fast - 4") for n in (366, 474, 528, 575)),
])
if fixups != required:
    sys.exit(f"unexpected symbolic references: {fixups}")
# RELA keeps addends outside .text. Compare even the unresolved immediates.
assert len(code) % unit == 0
tables = []
for name, offset, end in zip(names, addresses, addresses[1:]):
    assert offset < end and offset % unit == end % unit == 0
    words = [int.from_bytes(code[i:i+unit], "little") for i in range(offset, end, unit)]
    rows = [", ".join(f"0x{x:0{unit*2}x}" for x in words[i:i+16//unit])
            for i in range(0, len(words), 16//unit)]
    tables.append(f"def {name}Code : List (BitVec {unit*8}) := [\n  " + ",\n  ".join(rows) + "]")
expected = "\n\n".join(tables)
if proof.read_text().split("-- BEGIN TEXT\n")[1].split("\n-- END TEXT")[0] != expected:
    sys.exit(f"{proof.name} disagrees with assembled .text")
print(arch, len(functions), "functions,", len(code), "text bytes,", tls, "TLS bytes checked")
