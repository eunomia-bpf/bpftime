#!/usr/bin/env python3
"""Check the Lean sources, excluding the local build and extraction cache."""
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parent
forbidden = re.compile(r"\b(?:sorry|admit|axiom|opaque|native_decide|bv_decide)\b")
errors = 0
files = 0
for path in sorted(root.rglob("*.lean")):
    relative = path.relative_to(root)
    if relative.parts[0] == ".lake":
        continue
    files += 1
    for number, line in enumerate(path.read_text().splitlines(), 1):
        for match in forbidden.finditer(line):
            print(f"{relative}:{number}: {match[0]}", file=sys.stderr)
            errors += 1
print(f"{files} Lean files, {errors} forbidden tokens")
sys.exit(int(errors != 0 or files == 0))
