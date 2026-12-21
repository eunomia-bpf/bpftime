#!/usr/bin/env python3
"""Exercise bpftime-aot run with native objects and real input files."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


FIXTURE = """
#include <stddef.h>
#include <stdint.h>

uint64_t bpf_main(void *memory, size_t size)
{
#ifdef RETURN_NEGATIVE
    return UINT64_MAX;
#else
    const uint8_t *bytes = memory;
    if (size == 0)
        return 0;
    return ((uint64_t)size << 32) | bytes[0] |
           ((uint64_t)bytes[size - 1] << 8);
#endif
}
"""


def main():
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} BPFTIME_AOT CC")
    cli = str(Path(sys.argv[1]).resolve())
    compiler = sys.argv[2]
    env = dict(os.environ, BPFTIME_VM_NAME="llvm", SPDLOG_LEVEL="info")
    failures = 0
    for invalid in ("2junk", "abc", "2147483648", "0x10"):
        result = subprocess.run(
            [cli, "load", "missing.o", invalid], env=env,
            capture_output=True, text=True, timeout=10,
        )
        # Argument errors print usage before any object or shared memory access.
        if result.returncode != 1 or "Usage:" not in result.stderr:
            print(f"FAIL: load accepted invalid ID {invalid}", file=sys.stderr)
            failures += 1
    with tempfile.TemporaryDirectory(prefix="bpftime-aot-run-") as directory:
        work = Path(directory)
        tool = Path(cli).parents[1] / "bpftimetool" / "bpftimetool"
        isolated = dict(env, BPFTIME_GLOBAL_SHM_NAME=work.name)
        state = work / "program.json"
        state.write_text(json.dumps({"7": {
            "type": "bpf_prog_handler", "name": "sample",
            "attr": {"type": 1, "cnt": 2, "attach_fds": [],
                     "insns": "b7000000000000009500000000000000"},
        }}))
        try:
            subprocess.run([tool, "import", state], env=isolated, check=True)
            (work / "sample.o").symlink_to("/dev/full")
            for dest in (work / "missing", work):
                result = subprocess.run([cli, "compile", "-o", dest],
                                        env=isolated, timeout=30)
                if result.returncode != 1:
                    print(f"FAIL: expected write failure in {dest}", file=sys.stderr)
                    failures += 1
        finally:
            subprocess.run([tool, "remove"], env=isolated, check=True)

        source = work / "fixture.c"
        source.write_text(FIXTURE)
        for name, flags in (
            ("program", []),
            ("negative", ["-DRETURN_NEGATIVE"]),
            ("missing-entry", ["-Dbpf_main=wrong_entry"]),
        ):
            subprocess.run(
                [compiler, "-O2", "-fPIC", "-c", str(source),
                 "-o", str(work / f"{name}.o"), *flags],
                check=True, timeout=30,
            )
        (work / "short.bin").write_bytes(bytes([42, 0, 0, 0]))
        (work / "long.bin").write_bytes(bytes([17] + [0] * 62 + [34]))
        (work / "empty.bin").write_bytes(b"")
        (work / "malformed.o").write_bytes(b"not an ELF object\n")

        cases = (
            ("four-byte input", "program.o", "short.bin", 0, 17179869226),
            ("64-byte input", "program.o", "long.bin", 0, 274877915665),
            ("omitted input", "program.o", None, 0, 0),
            ("empty input", "program.o", "empty.bin", 0, 0),
            ("negative program result", "negative.o", None, 0,
             18446744073709551615),
            ("malformed object", "malformed.o", None, 1, None),
            ("missing entry point", "missing-entry.o", None, 1, None),
            ("missing object", "absent.o", None, 1, None),
            ("missing input", "program.o", "absent.bin", 1, None),
        )
        state = work / "programs.json"
        # Each program returns its own slot, making overwrites observable.
        state.write_text(json.dumps({
            str(fd): {"type": "bpf_prog_handler", "name": name,
                      "attr": {"type": 1, "cnt": 2, "attach_fds": [],
                               "insns": f"b7000000{fd:02x}0000009500000000000000"}}
            for fd, name in [(7, "same"), (9, "same"), (11, "")]
        }))
        try:
            subprocess.run([tool, "import", state], env=isolated, check=True)
            subprocess.run([cli, "compile", f"--output={work}"], env=isolated,
                           check=True, timeout=30)
            subprocess.run([cli, "load", work / "same-9.o", "7"], env=isolated,
                           check=True, timeout=30)
            loaded = subprocess.check_output(
                [tool, "run", "7", work / "empty.bin", "--type", "AOT"],
                env=isolated, text=True, timeout=30)
            if "Return value: 9" not in loaded.splitlines():
                raise RuntimeError(f"slot 7 did not execute the replacement: {loaded}")
        finally:
            subprocess.run([tool, "remove"], env=isolated, check=True)
        cases += (("first slot", "same.o", None, 0, 7),
                  ("duplicate name", "same-9.o", None, 0, 9),
                  ("unnamed slot", "prog-11.o", None, 0, 11))

        for name, obj, memory, status, value in cases:
            args = [cli, "run", str(work / obj)]
            if memory is not None:
                args.append(str(work / memory))
            result = subprocess.run(
                args, env=env, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, timeout=30,
            )
            expected = "" if value is None else f"Output: {value}\n"
            if result.returncode != status or result.stdout != expected:
                failures += 1
                print(f"FAIL: {name}: expected exit={status}, output={expected!r}, "
                      f"got exit={result.returncode}, output={result.stdout!r}",
                      file=sys.stderr)
                print(result.stdout, result.stderr, file=sys.stderr)
            else:
                print(f"PASS: {name}")
    return int(failures != 0)


if __name__ == "__main__":
    sys.exit(main())
