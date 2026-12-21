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
abi_lines, abi_sloc = measure("ffi/src/*", "ffi/build.rs", "include/inline_hook.h")
lines = core_lines + abi_lines
sloc = core_sloc + abi_sloc
print(f"{lines:8} {sloc:5}  Total")
print(f"{core_lines:8} {core_sloc:5}  Safe core "
      f"({core_lines / lines:.2%} physical, {core_sloc / sloc:.2%} SLOC)")
if sloc > 3000:
    raise SystemExit("Production exceeds 3,000 SLOC")
if 100 * core_lines < 54 * lines:
    raise SystemExit("Safe core is below 54% of production physical lines")
if 100 * core_sloc < 54 * sloc:
    raise SystemExit("Safe core is below 54% of production SLOC")
