#!/usr/bin/env python3
"""Repack a Rust staticlib keeping only objects reachable from the crate's
own objects.

`cargo build --crate-type=staticlib` bundles the whole compiler_builtins
rlib, including members the crate never references; some of them carry
undefined libc/abort symbols that would fail the nm gate even though the
final linker would never pull them. This script performs the same
reachability closure a linker does (undefined symbol -> member defining it),
starting from every member named after the crate, and writes a minimal
archive. Stdlib only; works on bitcode and native ELF objects alike.

Usage: prune_staticlib.py <input.a> <output.a> <crate-name>
"""
import os
import subprocess
import sys
import tempfile


def run(*args):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL).stdout


def symbols(obj):
    defined, undefined = set(), set()
    for line in run("nm", obj).splitlines():
        parts = line.split()
        if len(parts) == 2:
            kind, name = parts
        elif len(parts) == 3:
            _, kind, name = parts
        else:
            continue
        if kind == "U":
            undefined.add(name)
        else:
            defined.add(name)
    return defined, undefined


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: prune_staticlib.py <input.a> <output.a> <crate-name>")
    src, dst, crate = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
    with tempfile.TemporaryDirectory() as tmp:
        members = run("ar", "t", src).split()
        if not members:
            sys.exit("no archive members in " + src)
        subprocess.run(["ar", "x", src], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tables = {}
        for member in members:
            tables[member] = symbols(os.path.join(tmp, member))
        roots = [m for m in members if m.startswith(crate + "-")]
        if not roots:
            sys.exit("no crate objects named " + crate + "-* in " + src)
        kept, needed = set(roots), set()
        for root in roots:
            needed.update(tables[root][1])
        while needed:
            symbol = needed.pop()
            for member in members:
                defined, undefined = tables[member]
                if member not in kept and symbol in defined:
                    kept.add(member)
                    needed.update(undefined)
        if os.path.exists(dst):
            os.remove(dst)
        # GNU ar supports deterministic mode (-D); macOS ar does not.
        rc = subprocess.run(["ar", "rcsD", dst, *sorted(kept)], cwd=tmp)
        if rc.returncode != 0:
            subprocess.run(["ar", "rcs", dst, *sorted(kept)], cwd=tmp, check=True)
        print("pruned %s: %d/%d members kept" % (src, len(kept), len(members)))


if __name__ == "__main__":
    main()
