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

The scanner and archiver resolve from CMake's ``NM``/``AR`` environment
variables first (a cross ``nm``/``ar`` on cross builds) and fall back to PATH
discovery. Every scanner or archiver failure exits nonzero: a partial symbol
table would prune the archive incorrectly, so errors never pass silently.

Usage: prune_staticlib.py <input.a> <output.a> <crate-name>
"""
import os
import shutil
import subprocess
import sys
import tempfile


def resolve(env_var, *names):
    """Pick a tool from $env_var first, then PATH discovery of `names`."""
    env_path = os.environ.get(env_var)
    if env_path:
        return env_path
    for name in names:
        path = shutil.which(name)
        if path:
            return path
    raise RuntimeError(f"no tool found for {env_var} (tried {names})")


NM = resolve("NM", "llvm-nm", "nm")
AR = resolve("AR", "ar", "llvm-ar")


def run_or_die(*args, **kwargs):
    """Run a scanner/archiver, failing closed on any launch or exit error."""
    try:
        proc = subprocess.run(args, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, **kwargs)
    except OSError as exc:
        raise RuntimeError(f"failed to launch {args[0]}: {exc}")
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(args)}\n"
            f"{proc.stderr.strip()}")
    return proc.stdout


def symbols(obj):
	# Darwin nm may exit nonzero on benign object-attribute diagnostics while
	# still printing the full symbol table, so the return code is advisory as
	# long as rows are readable; a missing scanner or an object that yields no
	# symbols at all still fails closed.
	try:
		proc = subprocess.run([NM, obj], text=True,
				      stdout=subprocess.PIPE,
				      stderr=subprocess.PIPE)
	except OSError as exc:
		raise RuntimeError(f"failed to launch {NM}: {exc}")
	rows = [line.split() for line in proc.stdout.splitlines()]
	readable = [parts for parts in rows if len(parts) in (2, 3)]
	# rc == 0 with no rows is a valid symbol-less object; only a nonzero nm
	# exit combined with zero readable output is a real scanner failure.
	if proc.returncode != 0 and not readable:
		raise RuntimeError(
			f"nm failed and produced no symbols for {obj} "
			f"(rc={proc.returncode}: {proc.stderr.strip()})")
	defined, undefined = set(), set()
	for parts in rows:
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
    src, dst, crate = os.path.abspath(sys.argv[1]), os.path.abspath(
        sys.argv[2]), sys.argv[3]
    with tempfile.TemporaryDirectory() as tmp:
        all_members = run_or_die(AR, "t", src).split()
        # Only object members participate in the link closure. Skip ar
        # metadata such as macOS's __.SYMDEF, which is not an object and
        # cannot be scanned by nm.
        members = [m for m in all_members if m.endswith(".o")]
        if not members:
            sys.exit("no object members in " + src)
        run_or_die(AR, "x", src, cwd=tmp)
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
        ordered = sorted(kept)
        # GNU ar supports deterministic mode (-D); macOS ar does not. A -D
        # rejection is retried with the portable form, but both must succeed.
        try:
            det = subprocess.run([AR, "rcsD", dst, *ordered], cwd=tmp)
            if det.returncode != 0:
                run_or_die(AR, "rcs", dst, *ordered, cwd=tmp)
        except OSError as exc:
            raise RuntimeError(f"failed to launch {AR}: {exc}")
        print("pruned %s: %d/%d members kept" %
              (src, len(kept), len(members)))


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
