"""Report production size, safe-core share, unsafe boundary hygiene, and unsafe complexity."""

import re
import subprocess
from pathlib import Path


# Preserve quoted strings, including URLs. Count lines with code beside a comment,
# preprocessor directives, assembly labels and Rust attributes as source.
tokens = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)


def measure(*patterns):
    files = subprocess.check_output(["git", "ls-files", "-z", *patterns])
    physical = sloc = 0
    for name in files.decode().split("\0")[:-1]:
        source = Path(name).read_text()
        code = tokens.sub(strip_comment, source)
        lines = len(source.splitlines())
        count = sum(bool(line.strip()) for line in code.splitlines())
        print(f"{lines:8} {count:5}  {name}")
        physical += lines
        sloc += count
    return physical, sloc


def strip_comment(match):
    text = match.group()
    return "\n" * text.count("\n") if text.startswith("/") else text


def audit_unsafe_and_complexity():
    core_lib = Path("core/src/lib.rs").read_text()
    ffi_lib = Path("ffi/rust/src/lib.rs").read_text()
    if "#![forbid(unsafe_code)]" not in core_lib:
        raise SystemExit("core/src/lib.rs must declare #![forbid(unsafe_code)]")
    if "#![deny(unsafe_op_in_unsafe_fn)]" not in ffi_lib:
        raise SystemExit("ffi/rust/src/lib.rs must declare #![deny(unsafe_op_in_unsafe_fn)]")

    max_cc = 0
    max_fn = ""
    total_ufn = total_ublk = total_xmute = 0
    fn_re = re.compile(
        r"^[ \t]*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:extern\s+\"C\"\s+)?fn\s+(\w+)",
        re.M,
    )
    for path in sorted(Path("ffi/rust/src").glob("*.rs")):
        text = path.read_text()
        total_ufn += len(re.findall(r"\bunsafe\s+(?:extern\s+\"C\"\s+)?fn\b", text))
        total_ublk += len(re.findall(r"\bunsafe\s*\{", text))
        total_xmute += len(re.findall(r"\btransmute\b", text))
        matches = list(fn_re.finditer(text))
        for idx, m in enumerate(matches):
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            body = tokens.sub(strip_comment, text[m.start():end])
            cc = len(re.findall(r"\b(?:if|else if|for|while|loop|match)\b|&&|\|\||\?|=>", body)) + 1
            if cc > max_cc:
                max_cc = cc
                max_fn = f"{path}:{m.group(1)}"

    print(
        f"Unsafe boundary audit: forbid(unsafe_code) in core, "
        f"deny(unsafe_op_in_unsafe_fn) in ffi; "
        f"{total_ufn} unsafe fn, {total_ublk} explicit unsafe blocks, "
        f"{total_xmute} transmute, max ffi fn CC={max_cc} ({max_fn})"
    )
    if total_xmute > 1:
        raise SystemExit(f"Unexpected transmute growth in ffi: {total_xmute}")
    if max_cc > 16:
        raise SystemExit(f"FFI function complexity too high: {max_fn} CC={max_cc} > 16")


print("Physical  SLOC  File")
core_lines, core_sloc = measure("core/src/*.rs")
ffi_lines, ffi_sloc = measure("ffi/rust/src/*", "ffi/rust/build.rs")
header_lines, header_sloc = measure("include/inline_hook.h")
abi_lines, abi_sloc = ffi_lines + header_lines, ffi_sloc + header_sloc
lines = core_lines + abi_lines
sloc = core_sloc + abi_sloc
print(f"{lines:8} {sloc:5}  Total")
print(f"{core_lines:8} {core_sloc:5}  Safe core "
      f"({core_lines / lines:.2%} physical, {core_sloc / sloc:.2%} SLOC)")
print(f"{ffi_lines:8} {ffi_sloc:5}  Unverified FFI (including assembly and build script)")
audit_unsafe_and_complexity()
if sloc > 4000:
    raise SystemExit("Production exceeds 4,000 SLOC")
if ffi_sloc > 1600:
    raise SystemExit("Unverified FFI exceeds 1,600 SLOC")
if 100 * core_sloc < 59 * sloc:
    raise SystemExit("Safe core is below 59% of production SLOC")
