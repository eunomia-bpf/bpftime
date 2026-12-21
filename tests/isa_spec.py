"""Evaluate pinned upstream branch rules with Lean on a small state adapter."""
import hashlib
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
X86 = "jyh/x86lean/a27d5c2c185610c1b7aba965b9c9bb9c23b08512"
ARM = "leanprover/LNSym/9dbef107d4ffc5d1e9b0816c5b3f70d97c4de57e"


def source(path, digest, begin, end):
    data = subprocess.check_output(["curl", "-fsSL", "--retry", "3",
                                    f"https://raw.githubusercontent.com/{path}"])
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"unexpected source for {path}")
    text = data.decode()
    i = text.index(begin)
    return text[i:text.index(end, i)]


cc = source(f"{X86}/X86/Syntax.lean",
            "f27f5435456584c0ee4ac64c50bdc3794f95f93b1f525fd44affd11c7ea379ba",
            "inductive Cc where", "def Cc.mnemonic")
jcc = source(f"{X86}/X86/Semantics.lean",
             "386555ad0208ec7eb443221d4aaf6b5146d4bc4b41bef578f6933bb728262f78",
             "  | .jcc c d =>", "  -- JRCXZ")
branch = source(f"{ARM}/Arm/Insts/BR/Cond_branch_imm.lean",
                "3a9dc65d800cdb4a843fb60c86b908d773d98945e8b640936e1deec2bc681ebd",
                "def Cond_branch_imm_inst.branch_taken_pc", "end BR")
# The upstream versions use different Lean releases. Keep the executable
# expressions intact and supply only their scalar state accessors here.
program = """
import InlineHookCore.Isa.X86_64
import InlineHookCore.Isa.AArch64
open BitVec Isa
structure Flags where
  cf : Bool
  pf : Bool
  zf : Bool
  sf : Bool
  of : Bool
""" + cc + """
structure Cpu where
  flags : Flags
def Cpu.setRipChecked (_ : Cpu) (p : Addr) := p
def Cpu.setRip (_ : Cpu) (p : Addr) := p
inductive Inst where
  | jcc (c : Cc) (d : Addr)
def reference (s : Cpu) (nr : Addr) : Inst → Addr
""" + jcc + """
structure Cond_branch_imm_cls where
  imm19 : BitVec 19
  cond : BitVec 4
structure ArmState where
  pc : Addr
  flags : Addr
inductive PFlag where
  | N | Z | C | V
def read_flag (f : PFlag) (s : ArmState) : BitVec 1 :=
  extractLsb' (match f with | .N => 31 | .Z => 30 | .C => 29 | .V => 28) 1 s.flags
def read_pc := ArmState.pc
def write_pc (p : Addr) (s : ArmState) := {s with pc := p}
def lsb (w : BitVec 4) (n : Nat) := extractLsb' n 1 w
""" + branch.replace("@[state_simp_rules]", "") + """
def main : IO Unit := do
  let pc : Addr := 0x400000
  let codes : Array Cc := #[.o,.no,.b,.ae,.e,.ne,.be,.a,.s,.ns,.p,.np,.l,.ge,.le,.g]
  let mut count := 0
  for f in [:32] do
    let flags : Flags := ⟨f.testBit 0,f.testBit 1,f.testBit 2,f.testBit 3,f.testBit 4⟩
    let rf := [0,2,6,7,11].zipIdx.foldl (fun a (k,i) =>
      X86_64.flag a k (f.testBit i)) 2
    for c in [:16] do
      for wide in [false,true] do
        for d in (if wide then [0x80000000,0xffffffff,0,1,0x7fffffff] else [128,255,0,1,127]) do
          let n := if wide then 6 else 2
          let off := if wide then (BitVec.ofNat 32 d).signExtend 64 else (BitVec.ofNat 8 d).signExtend 64
          let bytes : X86_64.Bytes := fun i =>
            if i == 0 then BitVec.ofNat 8 (if wide then 15 else 112+c)
            else if wide && i == 1 then BitVec.ofNat 8 (128+c)
            else BitVec.ofNat 8 (d >>> (8*(i-(if wide then 2 else 1))))
          let expected := reference ⟨flags⟩ (pc + BitVec.ofNat 64 n) (.jcc codes[c]! off)
          let t := X86_64.step {rip := pc,rflags := rf} bytes
          unless X86_64.decode bytes == (n,.jcc c off) && t.rip == expected &&
              t.rflags == rf && !t.fault do
            throw (IO.userError s!"Jcc {f} {c} {d}")
          count := count + 1
  IO.println s!"x86lean Jcc: {count} vectors matched"
  count := 0
  for f in [:16] do
    let nzcv := BitVec.ofNat 64 (f <<< 28)
    for c in [:16] do
      for d in [0x40000,0x7ffff,0,1,0x3ffff] do
        let w := BitVec.ofNat 32 (0x54000000 + (d <<< 5) + c)
        let expected := exec_cond_branch_imm ⟨BitVec.ofNat 19 d,BitVec.ofNat 4 c⟩ ⟨pc,nzcv⟩
        let t := AArch64.step {pc,nzcv} w
        unless AArch64.decode w == .cc c && t.pc == expected.pc &&
            t.nzcv == expected.flags && !t.fault do
          throw (IO.userError s!"B.cond {f} {c} {d}")
        count := count + 1
  IO.println s!"LNSym B.cond: {count} vectors matched"
"""
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "Branches.lean"
    path.write_text(program)
    subprocess.run(["lake", "env", "lean", "--run", path], cwd=ROOT / "verification", check=True)
