"""Run the very same linked .text in Lean and Linux/QEMU."""
import argparse
import json
import platform
import signal
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
X86 = """
.intel_syntax noprefix
.text
.global _start
_start:
 endbr64
 lea rsp,[rsp-128]
 push r11
 movabs r11,0x1234567876543210
 mov rax,[rip+val]
 add rax,[rip+val]
 cmp rax,[rip+val]
 jne good
 ud2
good:
 pushfq
 pop rcx
 push rcx
 popfq
 cld
 call subr
 jmp [rip+ptr]
subr:
 lea rcx,[rip+val]
 ret
ptr: .quad final
val: .quad 0x7fffffffffffffff
final:
 pop r11
 lea rsp,[rsp+128]
 push rcx
 push rax
 movaps xmm7,[rsp]
 lea rsp,[rsp-16]
 movaps [rsp],xmm7
 pop rax
 pop rcx
 lea rsp,[rsp+16]
 lea r11,[rip+observe]
 notrack jmp r11
observe:
 pushfq
 push r11
 push rcx
 push rax
 mov rsi,rsp
 mov edi,1
 mov edx,32
 mov eax,1
 syscall
 xor edi,edi
 mov eax,60
 syscall
"""
ARM = """
.text
.global _start
_start:
 hint #38
 sub sp,sp,#32
 stp x16,x17,[sp]
 str x30,[sp,#16]
 ldr x16,val
 ldr x17,ptr
 br x17
dest:
 mov x0,x16
 adr x1,val
 adrp x2,val
 ldrsw x3,val
 ldr q0,val
 prfm pldl1keep,val
 msr nzcv,x0
 b.eq next
 brk #0
next:
 cbz xzr,next2
 brk #1
next2:
 cbnz x0,next3
 brk #2
next3:
 tbz x0,#3,next4
 brk #3
next4:
 tbnz x0,#62,next5
 brk #4
next5:
 bl subr
 b tail
subr:
 mrs x4,fpcr
 msr fpcr,x4
 mrs x5,fpsr
 msr fpsr,x5
 ret
.balign 8
val: .quad 0x40000000c0000001, 0x12345678
ptr: .quad dest
tail:
 ldp x16,x17,[sp]
 add sp,sp,#32
 adrp x1,val
 ldr x1,[x1,:lo12:val]
 add x0,x0,x1
observe:
 sub sp,sp,#64
 stp x0,x1,[sp]
 stp x2,x3,[sp,#16]
 str x30,[sp,#32]
 str q0,[sp,#48]
 mrs x0,nzcv
 str x0,[sp,#40]
 mov x1,sp
 mov x0,#1
 mov x2,#64
 mov x8,#64
 svc #0
 mov x0,#0
 mov x8,#93
 svc #0
"""


def run(arch, asm, steps, fault=None):
    arm = arch == "aarch64"
    native = platform.machine() == arch
    tool = "" if native else arch + "-linux-gnu-"
    with tempfile.TemporaryDirectory() as folder:
        elf = Path(folder) / "case"
        image = elf.with_suffix(".bin")
        subprocess.run([tool + "gcc", "-nostdlib", "-static", "-Wl,-Ttext=0x400000",
                        "-Wl,--build-id=none", "-x", "assembler", "-o", elf, "-"],
                       input=asm + "\n", text=True, check=True)
        subprocess.run([tool + "objcopy", "-O", "binary", "-j", ".text", elf, image], check=True)
        symbols = subprocess.check_output([tool + "nm", elf], text=True)
        pc, = [int(line.split()[0], 16) for line in symbols.splitlines() if line.endswith(" observe")]
        cmd = ([] if native else ["qemu-" + arch]) + [elf]
        if fault is not None:
            proc = subprocess.run(cmd, cwd=folder, capture_output=True, timeout=10)
            actual = json.loads(subprocess.check_output(
                [ROOT / "verification/.lake/build/bin/isa-check", arch, image, str(steps)]))
            if proc.returncode != -fault or actual[-1] != 1 or actual[0] != pc:
                raise SystemExit(f"{arch}: unexpected fault {proc.returncode}, {actual}")
            return steps
        data = subprocess.check_output(cmd, timeout=10)
        if arm:
            a, b, c, d, lr, nzcv, lo, hi = struct.unpack("<8Q", data)
            expected = [pc, a, b, c, d, lr, lo + (hi << 64), nzcv, 65536, 0]
        else:
            a, c, r11, flags = struct.unpack("<4Q", data)
            expected = [pc, a, c, r11, flags & 0xcd5, 65536, 0]
        actual = json.loads(subprocess.check_output(
            [ROOT / "verification/.lake/build/bin/isa-check", arch, image, str(steps)]))
        if actual != expected:
            raise SystemExit(f"{arch}: Lean {actual}, observed {expected}")
        return steps


def intel_frame():
    # A private zero word supplies fs:0. The setup runs before the compared body.
    setup = """
.intel_syntax noprefix
.text
body:
"""
    init = """
.global _start
_start:
 mov eax,158
 mov edi,0x1002
 lea rsi,[rip+tls]
 syscall
 test eax,eax
 jnz fail
 jmp body
fail:
 ud2
tls: .quad 0
"""
    code = [
        "endbr64", "mov rax,qword ptr fs:0", "test eax,eax", "jne fail_local",
        "mov r12,qword ptr fs:0", "mov rbp,rsp", "sub rsp,2696", "and rsp,-64",
        "mov r12,rsp", "mov r14,r12", "lea rdi,[r12+512]", "xor eax,eax",
        "mov ecx,8", "cld", "rep stosq", "mov byte ptr [r14+236],0",
        "cmp byte ptr [r12+236],0", "jne fail_local", "mov byte ptr [r12+236],1",
        "cmp byte ptr [r12+236],0", "je fail_local", "mov byte ptr [r14+236],0",
        "movabs r13,1", "test r13,r13", "je fail_local", "xor edx,edx",
        "push rdx", "push rdx", "movabs rax,0x1122334455667788", "push rax", "push r13", "movaps xmm1,[rsp]",
        "fxsave64 [r12]", "movaps xmm1,[rsp+16]", "fxrstor64 [r12]",
        "movaps [rsp],xmm1", "pop rcx", "pop rax", "mov [rbp-8],rax",
        "mov rsp,rbp", "lea rsp,[rsp-8]", "mov r11,[rsp]", "lea rsp,[rsp+8]",
        "cmp rax,[rip+expected]", "jne fail_local", "lea r11,[rip+record]",
        "mov rax,[r11+40]", "lea rsp,[rsp-120]", "push rax", "lea rsp,[rsp+128]",
        "notrack jmp qword ptr [rsp-128]",
    ]
    return setup + "\n".join(code) + """
fail_local:
 ud2
expected: .quad 0x1122334455667788
record: .zero 40
 .quad observe
observe:""" + X86.split("observe:")[1] + init, len(code)


def bounds(width):
    return [-(1 << (width - 1)), -1, 0, 1, (1 << (width - 1)) - 1]


def intel_case(bits):
    # Force both Jcc widths. A wrong decision hits UD2 in one of the engines.
    cf, pf, zf, sf, of = [bool(bits & (1 << i)) for i in range(5)]
    flags = 2 | ((bits >> 5) << 4) | cf | pf << 2 | zf << 6 | sf << 7 | of << 11
    even = (of, cf, zf, cf or zf, sf, pf, sf != of, zf or sf != of)
    code = [f"movabs rax,{flags}", "push rax", "popfq"]
    count = len(code)
    for wide in (False, True):
        for c in range(16):
            take = even[c // 2] != bool(c % 2)
            # Conditional branch to trap on a false prediction. Otherwise
            # jump past the trap, checking the unconditional transfer too.
            op = f".byte 15,{128+c}\n.long 1f-.-4" if wide else f".byte {112+c},1f-.-1"
            code.extend([op, "ud2" if take else "jmp 2f", "1:", "nop" if take else "ud2", "2:"])
            count += 2
    # Untaken displacements can reach beyond the mapped text.
    skip = 5 if zf else 4
    for short, near in zip(bounds(8), bounds(32)):
        code.extend([f".byte {112+skip},{short}", f".byte 15,{128+skip}\n.long {near}"])
        count += 2
    # Observe the effective address without dereferencing outside the image.
    disp = bounds(32)[bits % 5]
    value = (0x8000000000000001 * (bits + 1)) % (1 << 64)
    tail = [f"movabs rax,{value}", "mov rcx,rax", "push rcx", "push rax",
            "movaps xmm0,[rsp]", "lea rsp,[rsp-16]", "movaps [rsp],xmm0",
            "pop rax", "pop rcx", "lea rsp,[rsp+16]", f"lea r11,[rip+{disp}]"]
    asm = X86.split(" endbr64")[0] + "\n".join(code + tail)
    return asm + "\nobserve:" + X86.split("observe:")[1], count + len(tail)


def arm_case(bits, variant):
    n, z, c, v = [bool(bits & (1 << i)) for i in (3, 2, 1, 0)]
    even = (z, c, n, v, c and not z, n == v, not z and n == v, True)
    code = ["mrs x5,tpidr_el0", "mov x6,sp", "ldr x0,flags", "msr nzcv,x0"]
    count = len(code)
    for cond in range(16):
        take = cond == 15 or even[cond // 2] != bool(cond % 2)
        code.extend([f".inst {0x54000040 | cond}", "brk #1" if take else "b 2f",
                     "nop" if take else "brk #2", "2:"])
        count += 2
    for d14, d19 in zip(bounds(14), bounds(19)):
        cc = 1 if z else 0
        code.extend([f".inst {0x54000000 | ((d19 & 0x7ffff) << 5) | cc}",
                     f".inst {0xb500001f | ((d19 & 0x7ffff) << 5)}",
                     f".inst {0xb700001f | ((d14 & 0x3fff) << 5)}"])
        count += 3
    # Across a page boundary, retain both forms of 21-bit address in x1/x2.
    imm = bounds(21)[(bits + variant) % 5] & 0x1fffff
    field = ((imm & 3) << 29) | ((imm >> 2) << 5)
    load = ["ldr w0,val", "ldr x0,val", "ldrsw x0,val"][variant % 3]
    vec = ["ldr s0,val", "ldr d0,val", "ldr q0,val"][variant // 3]
    tail = ["hint #25", "hint #34", "hint #36", "hint #38", load, vec, "sub sp,sp,#64", "stp q0,q0,[sp,#16]", "stp x0,x0,[sp]",
            "ldp x3,x4,[sp]", "ldp q1,q0,[sp,#16]", "str w3,[sp]", "ldr w4,[sp]",
            "add sp,sp,#64", "prfm pldl1keep,val",
            f".inst {0x10000001 | field}",
            f".inst {0x90000002 | field}", "adr x30,observe"]
    asm = ARM.split(" hint")[0] + "\n".join(code) + f"""
 b cross
 .balign 8
flags: .quad {bits << 28}
 .balign 4096
val: .quad {0x1234567880000000 + bits}, {variant + 1}
 .balign 4096
cross:
""" + "\n".join(tail)
    return asm + "\nobserve:" + ARM.split("observe:")[1], count + 1 + len(tail)


def arithmetic(op, wide, a, b):
    # Each observation follows the arithmetic instruction immediately.
    reg = "rax" if wide else "eax"
    operands = [reg, "[rip+val]"]
    if op == "reverse":
        operands.reverse()
        op = "cmp"
    body = [f"movabs rax,{a}", "movabs rcx,0", "movabs r11,0",
            f"{op} {','.join(operands)}"]
    return (X86.split(" endbr64")[0] + "\n".join(body) + "\nobserve:"
            + X86.split("observe:")[1] + f"\nval: .quad {b}\n", len(body))


def intel_memory(wide):
    reg = "rax" if wide else "eax"
    out = "ecx" if not wide else "rcx"
    # EB F9 jumps back five bytes before the nominal patch site.
    body = f"""
 jmp hot
pad:
 .byte 0xe9
 .long resume-.-4
hot:
 .byte 0xeb,0xf9
resume:
 .byte 0x66,0x90
 .byte 0x0f,0x1f,0x44,0x24,0
 movabs rax,0xf00d8000ffffffff
 mov [rip+slot],{reg}
 mov {out},[rip+slot]
 movabs r11,0
 lea rsp,[rsp-256]
 call fn
 jmp observe
fn:
 ret 256
observe:"""
    return (X86.split(" endbr64")[0] + body + X86.split("observe:")[1]
            + ".data\nslot: .quad 0\n", 13)


def faults(arch):
    if arch == "x86_64":
        return [(X86.split(" endbr64")[0] + "observe: ud2", 1, signal.SIGILL),
                (X86.split(" endbr64")[0] + "push rax\nobserve: movaps xmm0,[rsp]",
                 2, signal.SIGSEGV)]
    return [(ARM.split(" hint")[0] + "observe: .inst 0", 1, signal.SIGILL),
            (ARM.split(" hint")[0] + "observe: brk #0", 1, signal.SIGTRAP)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", nargs="*", help="defaults to both architectures")
    for arch in parser.parse_args().arch or ["x86_64", "aarch64"]:
        if arch == "x86_64":
            cases = [(X86, 29), intel_frame()] + [intel_case(i) for i in range(64)]
            for width in (32, 64):
                sign = 1 << (width - 1)
                for op in ("add", "cmp", "reverse"):
                    cases += [arithmetic(op, width == 64, a, b) for a, b in (
                        (0, 0), (0, 1), (15, 1), (16, 1), (sign - 1, 1),
                        (sign, 1), (sign, sign), (sign * 2 - 1, 1))]
            # Indirect CALL reads a linked absolute address from the text image.
            asm = X86.replace("call subr", "call [rip+callee]").replace(
                "ptr: .quad final", "callee: .quad subr\nptr: .quad final")
            cases.append((asm, 29))
            cases.extend(intel_memory(wide) for wide in (False, True))
        elif arch == "aarch64":
            cases = [(ARM, 31)] + [arm_case(i, j) for i in range(16) for j in range(9)]
        else:
            parser.error(f"unsupported architecture {arch}")
        cases.extend(faults(arch))
        steps = sum(run(arch, *case) for case in cases)
        if steps < 5000:
            raise SystemExit("insufficient execution coverage")
        print(arch, len(cases), "programs,", steps, "steps matched")
