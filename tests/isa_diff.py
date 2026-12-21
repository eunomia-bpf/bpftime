"""Run the very same linked .text in Lean and Linux/QEMU."""
import json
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


def run(arch, asm, steps):
    arm = arch == "aarch64"
    tool = "aarch64-linux-gnu-" if arm else ""
    with tempfile.TemporaryDirectory() as folder:
        elf = Path(folder) / "case"
        image = elf.with_suffix(".bin")
        subprocess.run([tool + "gcc", "-nostdlib", "-static", "-Wl,-Ttext=0x400000",
                        "-Wl,--build-id=none", "-x", "assembler", "-o", elf, "-"],
                       input=asm, text=True, check=True)
        subprocess.run([tool + "objcopy", "-O", "binary", "-j", ".text", elf, image], check=True)
        symbols = subprocess.check_output([tool + "nm", elf], text=True)
        pc, = [int(line.split()[0], 16) for line in symbols.splitlines() if line.endswith(" observe")]
        data = subprocess.check_output((["qemu-aarch64"] if arm else []) + [elf], timeout=10)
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
        print(arch, steps, "steps matched")


run("x86_64", X86, 29)
run("aarch64", ARM, 31)
