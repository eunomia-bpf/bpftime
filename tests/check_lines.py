"""Report physical lines and nonblank, noncomment lines in production sources."""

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
if sloc > 4000:
    raise SystemExit("Production exceeds 4,000 SLOC")
if ffi_sloc > 1350:
    raise SystemExit("Unverified FFI exceeds 1,350 SLOC")
if 100 * core_sloc < 60 * sloc:
    raise SystemExit("Safe core is below 60% of production SLOC")
