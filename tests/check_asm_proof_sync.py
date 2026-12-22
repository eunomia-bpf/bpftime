"""Check dispatcher text and symbolic fixups using the production assembler."""
import re
import subprocess
import sys
import struct
import tempfile
from pathlib import Path

arch = sys.argv[1]
arm = arch == "aarch64"
assert arch in ("x86_64", "aarch64")
root = Path(__file__).resolve().parents[1]
module = "AArch64" if arm else "X86"
source = root / "ffi/rust/src" / (arch + ".S")
proof = root / "verification/InlineHookCore/Isa" / (module + "Dispatcher.lean")
unit = 4 if arm else 1
tls = 592
tls_budget = 600
names = ["tls_address", "return", "override", "entry", "fast_override",
         "fast_entry", "fast_return", "int_entry", "int_return", "bridge"]


def table(name, code):
    assert len(code) % unit == 0
    words = [int.from_bytes(code[i:i+unit], "little") for i in range(0, len(code), unit)]
    rows = [", ".join(f"0x{x:0{unit*2}x}" for x in words[i:i+16//unit])
            for i in range(0, len(words), 16//unit)]
    return f"def {name}Code : List (BitVec {unit*8}) := [\n  " + ",\n  ".join(rows) + "]"


def compare(label, expected):
    left, right = f"-- BEGIN {label}\n", f"\n-- END {label}"
    if proof.read_text().split(left)[1].split(right)[0] != expected:
        sys.exit(f"{proof.name} disagrees with assembled {label}")


def darwin():
    with tempfile.TemporaryDirectory() as folder:
        obj = Path(folder) / "darwin.o"
        asm = obj.with_suffix(".s")
        text = subprocess.check_output(["cc", "-E", "-P", "-D__APPLE__", source], text=True)
        asm.write_text(text.format(dispatch="_ih_dispatch", fast_dispatch="_ih_dispatch_fast",
                                   mask="_IH_XSAVE_MASK"))
        subprocess.run(["rustc", "--crate-type=lib", "--emit=obj", "--target",
                        arch + "-apple-darwin", "-o", obj, "-"], check=True,
                       input=f'#![no_std]\ncore::arch::global_asm!(include_str!("{asm}"));',
                       text=True)
        data = obj.read_bytes()
    magic, cpu, _, kind, count = struct.unpack_from("<5I", data)
    assert (magic, cpu, kind) == (0xfeedfacf, 0x100000c if arm else 0x1000007, 1)
    pos = 32
    sections = {}
    for _ in range(count):
        cmd, size = struct.unpack_from("<II", data, pos)
        if cmd == 0x19:  # LC_SEGMENT_64
            n, = struct.unpack_from("<I", data, pos + 64)
            for i in range(n):
                name, length, offset, align = struct.unpack_from(
                    "<16s24xQII", data, pos + 72 + 80*i)
                sections[name.rstrip(b"\0")] = (length, offset, align)
        pos += size
    length, offset, _ = sections[b"__text"]
    if sections[b"__thread_bss"][0] > tls_budget:
        sys.exit(f"{arch} Mach-O __thread_bss exceeds {tls_budget} bytes")
    assert sections[b"__thread_bss"][::2] == (tls, 3)
    assert length and offset + length <= len(data)
    compare("MACH", table("darwin", data[offset:offset+length]))
    print(arch, "Mach-O", length, "text bytes and TLS checked")


# Bind the extracted syscall argument order to the inline-asm constraints.
linux = (source.parent / "linux.rs").read_text()
registers = ["x0", "x1", "x2", "x3", "x4", "x5"] if arm else [
    "rdi", "rsi", "rdx", "r10", "r8", "r9"]
number = 'in("x8") n' if arm else 'inlateout("rax") n => r'
start = linux.index('"svc 0"' if arm else '"syscall"')
block = linux[start:linux.index("options(nostack)", start)]
assert number in block
for i, reg in enumerate(registers):
    kind = "inlateout" if arm and i == 0 else "in"
    assert f'{kind}("{reg}") a[{i}]' in block
if not arm:
    assert block.count('lateout("rcx") _') == block.count('lateout("r11") _') == 1
    assert source.read_text().count("+223]") == 3

darwin()
if sys.platform == "darwin":
    sys.exit(0)

# Check the final DSO as well as the assembler object. Other objects can add TLS.
target = arch + "-unknown-linux-gnu"
subprocess.run(["cargo", "build", "--locked", "--release", "-p", "inline-hook",
                "--target", target], cwd=root, check=True)
lib = root / "target" / target / "release/libinline_hook.so"
headers = subprocess.check_output(["readelf", "-lW", lib], text=True)
memsz, = [int(line.split()[5], 16) for line in headers.splitlines()
          if line.lstrip().startswith("TLS ")]
if memsz > tls_budget:
    sys.exit(f"{arch} PT_TLS p_memsz {memsz} exceeds {tls_budget} bytes")
print(arch, "PT_TLS p_memsz", memsz)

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
    unwind = subprocess.check_output([tool + "readelf", "-wf", obj], text=True)
    symbols = subprocess.check_output([tool + "readelf", "-Ws", obj], text=True)
    reloc = subprocess.check_output([tool + "readelf", "-Wr", obj], text=True)
    sections = subprocess.check_output([tool + "readelf", "-WS", obj], text=True)


tbss = re.search(r"\[\s*(\d+)\]\s+\.tbss\s+NOBITS\s+\w+\s+\w+\s+(\w+)\s+00\s+WAT\s+0\s+0\s+8\s*$", sections, re.M)
assert tbss and int(tbss[2], 16) == tls
assert re.search(rf"\s0+\s+{tls}\s+TLS\s+LOCAL\s+HIDDEN\s+{tbss[1]}\s+ih_tls$", symbols, re.M)
refs = symbols.count("__tls_get_addr")
assert refs == 0
assert f"def tlsLayout : Nat × Nat × Nat := ({tls}, 8, {refs})" in proof.read_text()
functions = sorted((int(off, 16), name) for off, name in re.findall(
    r"^\s*\d+:\s+(\w+)\s+\d+\s+FUNC\s+\w+\s+\w+\s+\d+\s+(\S+)", symbols, re.M))

if not arm:
    for suffix in ("return", "fast_return", "int_return"):
        names.insert(names.index(suffix), "plain_" + suffix)
    names.append("return_offset")
    for symbol in ("_Unwind_RaiseException", "__libunwind_Unwind_RaiseException"):
        assert re.search(rf"WEAK\s+DEFAULT\s+UND {symbol}$", symbols, re.M)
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
    *((n, "R_AARCH64_CALL26", "ih_bridge + 0") for n in (452, 544, 620, 688)),
    (728, "R_AARCH64_CALL26", "ih_dispatch_fast + 0"),
] if arm else [
    (12, "R_X86_64_GOTTPOFF", "ih_tls - 4"),
    (40, "R_X86_64_PLT32", "ih_entry - 4"),
    (101, "R_X86_64_GOTTPOFF", "ih_tls - 4"),
    (163, "R_X86_64_PC32", "IH_XSAVE_MASK - 4"),
    (192, "R_X86_64_PLT32", "ih_dispatch - 4"),
    (202, "R_X86_64_PC32", "IH_XSAVE_MASK - 4"),
    *((n, "R_X86_64_PLT32", "ih_bridge - 4") for n in (370, 482, 536, 587)),
    (608, "R_X86_64_PLT32", "ih_dispatch_fast - 4"),
    (628, "R_X86_64_GOTPCREL", "__libunwind_Unwind_RaiseException - 4"),
    (640, "R_X86_64_GOTPCREL", "_Unwind_RaiseException - 4"),
])
if fixups != required:
    sys.exit(f"unexpected symbolic references: {fixups}")
# RELA keeps addends outside .text. Compare even the unresolved immediates.
assert len(code) % unit == 0
tables = []
for name, offset, end in zip(names, addresses, addresses[1:]):
    assert offset < end and offset % unit == end % unit == 0
    tables.append(table(name, code[offset:end]))
compare("TEXT", "\n\n".join(tables))

# Resolve CIE references by section offset, independent of FDE order.
cies = {}
frames = {}
for block in unwind.split("\n\n"):
    cie = re.search(r"^(\w+) .* CIE$", block, re.M)
    if cie:
        cies[int(cie[1], 16)] = re.search(r'Augmentation:\s+"([^"]+)"', block)[1]
    fde = re.search(r"FDE cie=(\w+) pc=(\w+)\.\.(\w+)", block)
    if fde:
        ref, start, end = (int(x, 16) for x in fde.groups())
        assert start not in frames
        frames[start] = (end, ref, block)

sp, ra, carrier = (31, 30, 28) if arm else (7, 16, 15)
assert len(frames) == len(names)
assert not re.search(rf"DW_CFA_undefined: r{ra}\b", unwind)
assert f"def unwindRow : List Nat := [{sp}, 0, {ra}, {carrier}, 0, 208, 4]" in proof.read_text()
for name, start, end in zip(names, addresses, addresses[1:]):
    limit, ref, block = frames[start]
    assert limit == end
    if name.endswith("return"):
        ordinary = name.startswith("plain_")
        assert ("S" in cies[ref]) != ordinary
        if ordinary:
            assert limit == start + 4 == addresses[names.index(name[6:])]
            assert "def ordinaryRow : List Nat := [7, 0, 16, 15, 0, 208, 0]" in proof.read_text()
        else:
            assert limit > start + 4
        row = block.split("DW_CFA_advance_loc")[0]
        assert re.search(rf"DW_CFA_def_cfa: r{sp} .*ofs 0\b", row), row
        for reg, disp in [(ra, 0), (carrier, 208)]:
            assert re.search(rf"DW_CFA_expression: r{reg} .*DW_OP_breg{carrier} .*: {disp}\)", row), row
        advance = re.search(r"DW_CFA_advance_loc: (\d+)", block)
        assert (not advance) if ordinary else (advance and int(advance[1]) > 4)
    else:
        assert "S" not in cies[ref]
print(arch, len(frames), "ELF FDEs,", len(code), "text bytes,", tls, "TLS bytes checked")
