"""Fail on forbidden tokens in the package, including generated Lean sources."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "verification"
FORBIDDEN = re.compile(r"\b(sorry|admit|axiom|opaque|(?:native|bv)_decide)\b")
TOKEN = re.compile(r"""--[^\n]*|/-|r(\#*)"(?s:.*?)"\1|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'|\u00ab[^\u00bb]*\u00bb""")
BLOCK = re.compile(r"/-|-/")


def check(path):
    text = path.read_text(encoding="utf-8")
    pos = depth = 0
    while pos < len(text):
        token = (BLOCK if depth else TOKEN).search(text, pos)
        end = token.start() if token else len(text)
        if not depth:
            # Check interpolated terms too. Quoted delimiters cannot start comments.
            if token and not token[0].startswith(("--", "/-")):
                end = token.end()
            bad = FORBIDDEN.search(text, pos, end)
            if bad:
                line = text.count("\n", 0, bad.start()) + 1
                raise SystemExit(f"{path}:{line}: forbidden token {bad.group()}")
        if not token:
            break
        if token[0] == "/-":
            depth += 1
        elif token[0] == "-/":
            depth -= 1
        pos = token.end()
    if depth:
        raise SystemExit(f"{path}: unterminated block comment")


if __name__ == "__main__":
    paths = []
    for folder, dirs, files in os.walk(ROOT):
        if Path(folder) == ROOT and ".lake" in dirs:
            dirs.remove(".lake")
        paths.extend(Path(folder) / f for f in files if f.endswith(".lean"))
    if not paths:
        raise SystemExit("no Lean sources")
    for path in paths:
        check(path)
    print(f"{len(paths)} Lean sources checked, zero forbidden tokens")
