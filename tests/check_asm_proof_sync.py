"""Check dispatcher text, TLS and ELF/Mach-O unwind metadata against Lean 4 proofs."""
import re
import struct
import subprocess
import sys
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
names = (
    ["tls_address", "return", "override", "entry", "fast_override",
     "fast_entry", "fast_return", "int_entry", "int_return",
     "stack_return", "stack_enter", "stack_fast_return", "stack_int_return",
     "stack_fast_enter", "bridge"]
    if arm else
    ["tls_address", "return", "override", "entry", "fast_override",
     "fast_entry", "fast_return", "int_entry", "int_return",
     "stack_return", "stack_enter", "stack_fast_return", "stack_fast_enter",
     "stack_int_return", "stack_int_enter", "bridge"]
)
return_names = {"return", "fast_return", "int_return"}
stack_return_names = {"stack_return", "stack_fast_return", "stack_int_return"}
sp_reg, fp_reg, ra_reg, carrier_reg = (31, 29, 30, 28) if arm else (7, 6, 16, 15)
darwin_cu_dwarf = 0x03000000 if arm else 0x04000000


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


def read_uleb(buf, pos):
    val = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7f) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def read_sleb(buf, pos):
    val = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7f) << shift
        shift += 7
        if (b & 0x80) == 0:
            if b & 0x40:
                val -= 1 << shift
            return val, pos


def parse_cfi_ops(buf, code_align, data_align=-8):
    """Parse DWARF CFI instructions into (def_cfa, offsets, exprs, any_expr, has_undefined, first_advance)."""
    pos = 0
    def_cfa = None
    offsets = {}
    exprs = {}
    any_expr = False
    has_undefined = False
    first_advance = None
    in_initial_row = True

    def note_advance(delta):
        nonlocal first_advance, in_initial_row
        if delta > 0:
            in_initial_row = False
            if first_advance is None:
                first_advance = delta

    while pos < len(buf):
        op = buf[pos]
        pos += 1
        hi = op & 0xc0
        if hi == 0x40:  # DW_CFA_advance_loc
            note_advance((op & 0x3f) * code_align)
        elif hi == 0x80:  # DW_CFA_offset
            reg = op & 0x3f
            fact, pos = read_uleb(buf, pos)
            if in_initial_row:
                offsets[reg] = fact * data_align
        elif hi == 0xc0:  # DW_CFA_restore
            pass
        elif op == 0x00:  # DW_CFA_nop
            pass
        elif op == 0x02:  # DW_CFA_advance_loc1
            note_advance(buf[pos] * code_align)
            pos += 1
        elif op == 0x03:  # DW_CFA_advance_loc2
            note_advance(struct.unpack_from("<H", buf, pos)[0] * code_align)
            pos += 2
        elif op == 0x04:  # DW_CFA_advance_loc4
            note_advance(struct.unpack_from("<I", buf, pos)[0] * code_align)
            pos += 4
        elif op == 0x05:  # DW_CFA_offset_extended
            reg, pos = read_uleb(buf, pos)
            fact, pos = read_uleb(buf, pos)
            if in_initial_row:
                offsets[reg] = fact * data_align
        elif op == 0x06:  # DW_CFA_restore_extended
            _, pos = read_uleb(buf, pos)
        elif op == 0x07:  # DW_CFA_undefined
            reg, pos = read_uleb(buf, pos)
            if reg == ra_reg:
                has_undefined = True
        elif op == 0x08:  # DW_CFA_same_value
            _, pos = read_uleb(buf, pos)
        elif op == 0x09:  # DW_CFA_register
            _, pos = read_uleb(buf, pos)
            _, pos = read_uleb(buf, pos)
        elif op in (0x0a, 0x0b):  # DW_CFA_remember_state / restore_state
            pass
        elif op == 0x0c:  # DW_CFA_def_cfa
            reg, pos = read_uleb(buf, pos)
            ofs, pos = read_uleb(buf, pos)
            if in_initial_row and def_cfa is None:
                def_cfa = (reg, ofs)
        elif op == 0x0d:  # DW_CFA_def_cfa_register
            _, pos = read_uleb(buf, pos)
        elif op == 0x0e:  # DW_CFA_def_cfa_offset
            _, pos = read_uleb(buf, pos)
        elif op == 0x10:  # DW_CFA_expression
            any_expr = True
            reg, pos = read_uleb(buf, pos)
            elen, pos = read_uleb(buf, pos)
            ebytes = buf[pos:pos + elen]
            pos += elen
            if in_initial_row:
                exprs[reg] = ebytes
        else:
            raise AssertionError(f"unsupported DWARF CFI opcode 0x{op:02x} at +{pos - 1}")
    return def_cfa, offsets, exprs, any_expr, has_undefined, first_advance


def check_macho_unwind(data, sections, symbols):
    """Verify Mach-O __TEXT,__eh_frame CIEs/FDEs and __LD,__compact_unwind DWARF fallback."""
    proof_text = proof.read_text()
    assert f"def darwinUnwindRow : List Nat := [{sp_reg}, 0, {ra_reg}, {carrier_reg}, 0, 224, 4]" in proof_text
    assert f"def darwinStackUnwindRow : List Nat := [{sp_reg}, 16, {ra_reg}, {fp_reg}, 16, 8, 4]" in proof_text
    assert f"def darwinCompactUnwindMode : Nat := 0x{darwin_cu_dwarf:08x}" in proof_text

    # Map symbol offsets in __text (section 1) to function names.
    fn_by_addr = {}
    addr_by_fn = {}
    for n_sect, n_value, sname in symbols:
        if n_sect == 1 and sname.startswith("_ih_"):
            short = sname[4:]
            fn_by_addr[n_value] = short
            addr_by_fn[short] = n_value
    assert set(addr_by_fn.keys()) == set(names), f"Mach-O symbols mismatch: {sorted(addr_by_fn)}"

    # 1. Verify __LD,__compact_unwind forces DWARF mode on every return probe.
    cu_addr, cu_len, cu_off, _, cu_reloff, cu_nreloc = sections[b"__compact_unwind"]
    assert cu_len % 32 == 0
    cu_modes = {}
    for i in range(0, cu_len, 32):
        fn_val, fn_size, enc, _, _ = struct.unpack_from("<QIIQQ", data, cu_off + i)
        if fn_val in fn_by_addr:
            cu_modes[fn_by_addr[fn_val]] = (enc, fn_size)
    for rname in return_names | stack_return_names:
        assert rname in cu_modes, f"missing __compact_unwind entry for {rname}"
        enc, fn_size = cu_modes[rname]
        assert enc == darwin_cu_dwarf, f"{arch} Mach-O {rname} compact unwind 0x{enc:08x} != 0x{darwin_cu_dwarf:08x}"
        assert fn_size > 4, f"{arch} Mach-O {rname} too short: {fn_size}"

    # 2. Parse every CIE and FDE in __TEXT,__eh_frame.
    eh_vmaddr, eh_len, eh_off, _, eh_reloff, eh_nreloc = sections[b"__eh_frame"]
    eh = data[eh_off:eh_off + eh_len]
    eh_reloc_sym = {}
    for i in range(eh_nreloc):
        r_addr, r_val = struct.unpack_from("<iI", data, eh_reloff + 8 * i)
        r_sym = r_val & 0xffffff
        r_ext = (r_val >> 27) & 1
        r_type = (r_val >> 28) & 0xf
        if r_ext and r_type == 0:  # ARM64_RELOC_UNSIGNED names the target function symbol
            eh_reloc_sym[r_addr] = symbols[r_sym][2]

    cies = {}
    fdes = {}
    pos = 0
    while pos + 4 <= len(eh):
        rec_len, = struct.unpack_from("<I", eh, pos)
        if rec_len == 0:
            break
        rec_end = pos + 4 + rec_len
        cie_id, = struct.unpack_from("<I", eh, pos + 4)
        if cie_id == 0:
            cur = pos + 8
            version = eh[cur]
            cur += 1
            assert version == 1
            aug_end = eh.index(0, cur)
            aug = eh[cur:aug_end].decode()
            cur = aug_end + 1
            code_align, cur = read_uleb(eh, cur)
            data_align, cur = read_sleb(eh, cur)
            ra, cur = read_uleb(eh, cur)
            assert ra == ra_reg
            if "z" in aug:
                alen, cur = read_uleb(eh, cur)
                cur += alen
            _, _, _, _, has_undef, _ = parse_cfi_ops(eh[cur:rec_end], code_align, data_align)
            assert not has_undef
            cies[pos] = (aug, code_align, data_align)
        else:
            cie_off = (pos + 4) - cie_id
            assert cie_off in cies, f"FDE @0x{pos:x} references unknown CIE @0x{cie_off:x}"
            aug, code_align, data_align = cies[cie_off]
            pc_field_off = pos + 8
            pc_begin_s, pc_range = struct.unpack_from("<qQ", eh, pc_field_off)
            if pc_field_off in eh_reloc_sym:
                sname = eh_reloc_sym[pc_field_off]
                assert sname.startswith("_ih_")
                fname = sname[4:]
            else:
                fn_addr = (eh_vmaddr + pc_field_off) + pc_begin_s
                assert fn_addr in fn_by_addr, f"FDE @0x{pos:x} resolved to unknown text addr 0x{fn_addr:x}"
                fname = fn_by_addr[fn_addr]
            cur = pos + 24
            if "z" in aug:
                alen, cur = read_uleb(eh, cur)
                cur += alen
            def_cfa, offsets, exprs, any_expr, has_undef, first_adv = parse_cfi_ops(
                eh[cur:rec_end], code_align, data_align
            )
            assert not has_undef, f"{arch} Mach-O {fname} emits forbidden DW_CFA_undefined for RA"
            assert fname not in fdes, f"duplicate Mach-O FDE for {fname}"
            fdes[fname] = (aug, pc_range, def_cfa, offsets, exprs, any_expr, first_adv)
        pos = rec_end

    # Verify every return probe FDE matches the Lean darwinUnwindRow / darwinStackUnwindRow contract.
    expected_ra_expr = bytes([0x70 + carrier_reg, 0x00])
    expected_carrier_expr = bytes([0x70 + carrier_reg, 0xe0, 0x01])
    for fname, (aug, pc_range, def_cfa, offsets, exprs, any_expr, first_adv) in fdes.items():
        if fname in return_names:
            assert "S" in aug, f"{arch} Mach-O {fname} missing signal-frame CIE 'S'"
            assert pc_range > 4, f"{arch} Mach-O {fname} pc_range {pc_range} <= 4"
            assert def_cfa == (sp_reg, 0), f"{arch} Mach-O {fname} def_cfa {def_cfa} != ({sp_reg}, 0)"
            assert exprs.get(ra_reg) == expected_ra_expr, f"{arch} Mach-O {fname} RA expr mismatch"
            assert exprs.get(carrier_reg) == expected_carrier_expr, f"{arch} Mach-O {fname} carrier expr mismatch"
            assert first_adv is not None and first_adv > 4, f"{arch} Mach-O {fname} first advance {first_adv} <= 4"
        elif fname in stack_return_names:
            assert "S" not in aug, f"{arch} Mach-O stack return {fname} must not have signal-frame CIE 'S'"
            assert not any_expr and not exprs, f"{arch} Mach-O stack return {fname} must not use DW_CFA_expression"
            assert pc_range > 4, f"{arch} Mach-O {fname} pc_range {pc_range} <= 4"
            assert def_cfa == (sp_reg, 16), f"{arch} Mach-O {fname} def_cfa {def_cfa} != ({sp_reg}, 16)"
            assert offsets.get(fp_reg) == -16, f"{arch} Mach-O {fname} FP offset {offsets.get(fp_reg)} != -16"
            if arm:
                assert offsets.get(ra_reg) == -8, f"{arch} Mach-O {fname} RA offset {offsets.get(ra_reg)} != -8"
            assert first_adv is not None and first_adv > 4, f"{arch} Mach-O {fname} first advance {first_adv} <= 4"
        else:
            assert "S" not in aug, f"{arch} Mach-O non-return {fname} has unexpected CIE 'S'"
    assert (return_names | stack_return_names).issubset(fdes.keys()), (
        f"missing Mach-O return FDEs: {(return_names | stack_return_names) - set(fdes)}"
    )
    return len(fdes)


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
    symbols = []
    for _ in range(count):
        cmd, size = struct.unpack_from("<II", data, pos)
        if cmd == 0x19:  # LC_SEGMENT_64
            n, = struct.unpack_from("<I", data, pos + 64)
            for i in range(n):
                name, vmaddr, length, offset, align, reloff, nreloc = struct.unpack_from(
                    "<16s16xQQIIII", data, pos + 72 + 80*i)
                sections[name.rstrip(b"\0")] = (vmaddr, length, offset, align, reloff, nreloc)
        elif cmd == 0x2:  # LC_SYMTAB
            symoff, nsyms, stroff, _ = struct.unpack_from("<4I", data, pos + 8)
            for i in range(nsyms):
                n_strx, _, n_sect, _, n_value = struct.unpack_from("<IBBHQ", data, symoff + 16*i)
                end = data.index(b"\0", stroff + n_strx)
                symbols.append((n_sect, n_value, data[stroff + n_strx:end].decode()))
        pos += size
    _, length, offset, _, _, _ = sections[b"__text"]
    _, tls_len, _, tls_align, _, _ = sections[b"__thread_bss"]
    if tls_len > tls_budget:
        sys.exit(f"{arch} Mach-O __thread_bss exceeds {tls_budget} bytes")
    assert (tls_len, tls_align) == (tls, 3)
    assert length and offset + length <= len(data)
    compare("MACH", table("darwin", data[offset:offset+length]))
    fde_count = check_macho_unwind(data, sections, symbols)
    print(arch, "Mach-O", length, "text bytes,", fde_count, "__eh_frame FDEs, __compact_unwind and TLS checked")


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
if memsz != tls:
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
    *((n, "R_AARCH64_CALL26", "ih_bridge + 0") for n in (456, 548, 624, 692)),
    (752, "R_AARCH64_JUMP26", "ih_entry + 0"),
    *((n, "R_AARCH64_CALL26", "ih_bridge + 0") for n in (852, 936)),
    (1008, "R_AARCH64_CALL26", "ih_dispatch_fast + 0"),
] if arm else [
    (12, "R_X86_64_GOTTPOFF", "ih_tls - 4"),
    (40, "R_X86_64_PLT32", "ih_entry - 4"),
    (101, "R_X86_64_GOTTPOFF", "ih_tls - 4"),
    (163, "R_X86_64_PC32", "IH_XSAVE_MASK - 4"),
    (192, "R_X86_64_PLT32", "ih_dispatch - 4"),
    (202, "R_X86_64_PC32", "IH_XSAVE_MASK - 4"),
    *((n, "R_X86_64_PLT32", "ih_bridge - 4") for n in (370, 482, 536, 587)),
    (624, "R_X86_64_PLT32", "ih_entry - 4"),
    *((n, "R_X86_64_PLT32", "ih_bridge - 4") for n in (689, 785)),
    (848, "R_X86_64_PLT32", "ih_dispatch_fast - 4"),
    (868, "R_X86_64_GOTPCREL", "__libunwind_Unwind_RaiseException - 4"),
    (880, "R_X86_64_GOTPCREL", "_Unwind_RaiseException - 4"),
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

assert len(frames) == len(names)
assert not re.search(rf"DW_CFA_undefined: r{ra_reg}\b", unwind)
assert f"def unwindRow : List Nat := [{sp_reg}, 0, {ra_reg}, {carrier_reg}, 0, 224, 4]" in proof.read_text()
assert f"def stackUnwindRow : List Nat := [{sp_reg}, 16, {ra_reg}, {fp_reg}, 16, 8, 4]" in proof.read_text()
for name, start, end in zip(names, addresses, addresses[1:]):
    limit, ref, block = frames[start]
    assert limit == end
    if name in stack_return_names:
        assert "S" not in cies[ref], f"{arch} ELF {name} must not use signal-frame CIE 'S'"
        assert "DW_CFA_expression" not in block, f"{arch} ELF {name} must not emit DW_CFA_expression"
        assert limit > start + 4
        row = block.split("DW_CFA_advance_loc")[0]
        assert re.search(rf"DW_CFA_def_cfa: r{sp_reg} .*ofs 16\b", row), row
        assert re.search(rf"DW_CFA_offset: r{fp_reg} .*at cfa-16\b", row), row
        if arm:
            assert re.search(rf"DW_CFA_offset: r{ra_reg} .*at cfa-8\b", row), row
        advance = re.search(r"DW_CFA_advance_loc: (\d+)", block)
        assert advance and int(advance[1]) > 4, block
    elif name.endswith("return"):
        ordinary = name.startswith("plain_")
        assert ("S" in cies[ref]) != ordinary
        if ordinary:
            assert limit == start + 4 == addresses[names.index(name[6:])]
            assert "def ordinaryRow : List Nat := [7, 0, 16, 15, 0, 224, 0]" in proof.read_text()
        else:
            assert limit > start + 4
        row = block.split("DW_CFA_advance_loc")[0]
        assert re.search(rf"DW_CFA_def_cfa: r{sp_reg} .*ofs 0\b", row), row
        for reg, disp in [(ra_reg, 0), (carrier_reg, 224)]:
            assert re.search(rf"DW_CFA_expression: r{reg} .*DW_OP_breg{carrier_reg} .*: {disp}\)", row), row
        advance = re.search(r"DW_CFA_advance_loc: (\d+)", block)
        assert (not advance) if ordinary else (advance and int(advance[1]) > 4)
    else:
        assert "S" not in cies[ref]
print(arch, len(frames), "ELF FDEs,", len(code), "text bytes,", tls, "TLS bytes checked")
