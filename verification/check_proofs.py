"""Audit all local Lean sources, including generated files and comments."""
import os
import re
from pathlib import Path

root = Path(__file__).resolve().parent
forbidden = re.compile(
    r"\b(sorry|axiom|admit|unsafe|partial|native_decide|implemented_by|extern|opaque|decide|bv_decide)\b"
)
count = 0
for folder, dirs, files in os.walk(root):
    if Path(folder) == root and ".lake" in dirs:
        dirs.remove(".lake")
    for name in files:
        if name.endswith(".lean"):
            path = Path(folder) / name
            for line, source in enumerate(path.read_text().splitlines(), 1):
                if match := forbidden.search(source):
                    raise SystemExit(f"{path}:{line}: forbidden token {match[0]}")
            count += 1
if not count:
    raise SystemExit("no Lean sources")
print(f"{count} Lean sources checked, zero forbidden tokens")
