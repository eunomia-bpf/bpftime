"""Compare the Lean clauses with pinned files, including every executable line."""
import hashlib
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "verification/InlineHookCore/Isa/PublicRules.lean"
PINS = {
    "X86": "jyh/x86lean/a27d5c2c185610c1b7aba965b9c9bb9c23b08512",
    "Arm": "leanprover/LNSym/9dbef107d4ffc5d1e9b0816c5b3f70d97c4de57e",
}
DIGESTS = {
    "X86/Syntax.lean": "f27f5435456584c0ee4ac64c50bdc3794f95f93b1f525fd44affd11c7ea379ba",
    "X86/Semantics.lean": "386555ad0208ec7eb443221d4aaf6b5146d4bc4b41bef578f6933bb728262f78",
    "X86/Value.lean": "8d364f1dc18eac5fc81ec9af634aac9ff743a657a0bd407f61817d0034ebdda7",
    "X86/Flags.lean": "dd407a225f7edb52973fc558088deb97de24165a1cff0f2a51076a5791fd6bf5",
    "Arm/BitVec.lean": "03d12ae0de3d8bfc638e5bb9cc3034164d4038edb05ee1d60829c4806145d731",
    "Arm/Insts/BR/Cond_branch_imm.lean": "3a9dc65d800cdb4a843fb60c86b908d773d98945e8b640936e1deec2bc681ebd",
    "Arm/Insts/BR/Uncond_branch_imm.lean": "e8b3fa7cdfb1f7e189adb958c378cee17308fdf98725d389af532736a5d71417",
    "Arm/Insts/BR/Uncond_branch_reg.lean": "2006b60ef61951beccfe2aca467f4ab1014a514987bb90b20a04e4c4d3a0d66a",
    "Arm/Insts/BR/Hints.lean": "d7947a037d7b9117072df8cd9498997b683ba25bbe6006f3460afad787277557",
    "Arm/Insts/DPI/PC_rel_addressing.lean": "c682dd64b34ab7508f97973dc2c8b1beee407411d2b6c0f02fdde4b17d1fa506",
    "Arm/Insts/DPI/Move_wide_imm.lean": "55fd3a07ee6a9c99becd6616a25f0a76e54ded81751722d1fad8f75dda397a08",
    "Arm/Insts/Common.lean": "fc139844dfaa9975588473d3dc57beab4cfc990dee9af8905643b4e6e90f0ab9",
    "Arm/Insts/DPI/Add_sub_imm.lean": "cf47fe57dab1fd5e907c2d06d644729b10abdc61ba2ed05f751c082632d3bfa4",
    "Arm/Insts/LDST/Reg_imm.lean": "661f9c17d53535bc06fb5029bda38aca71913be6421946c061c4bce617749b95",
    "Arm/Insts/LDST/Reg_pair.lean": "7b4b0ec221f9aca1732494339aa5a0ee75ccdfa5268049f3cb13bc29a527cdc1",
    "Arm/Insts/DPR/Logical_shifted_reg.lean": "6463946f97d8f5bc5fb0681b13542074b072733450efb94e4c16ea3194efbd5f",
}
BLOCK = re.compile(r"^-- upstream (\S+) (\d+) (\d+)\n(.*?)^-- end upstream$", re.M | re.S)


def extract(data, first, last):
    lines = data.decode().splitlines()[int(first)-1:int(last)]
    return "\n".join(line.split("--")[0].rstrip() for line in lines
                     if not line.lstrip().startswith(("--", "/--", "@[state_simp_rules]"))).rstrip() + "\n"


if __name__ == "__main__":
    text = PACKAGE.read_text()
    sources = {}
    for path, digest in DIGESTS.items():
        pin = PINS[path.split("/")[0]]
        url = f"https://raw.githubusercontent.com/{pin}/{path}"
        data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"source changed: {path}")
        sources[path] = data
    blocks = BLOCK.findall(text)
    if {b[0] for b in blocks} != set(DIGESTS):
        raise SystemExit("missing public ISA source")
    for path, first, last, body in blocks:
        if extract(sources[path], first, last) != body:
            raise SystemExit(f"changed public rule: {path}:{first}-{last}")
    print(f"{len(blocks)} Lean excerpts matched {len(sources)} pinned files")
