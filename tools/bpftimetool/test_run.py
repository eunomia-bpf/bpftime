#!/usr/bin/env python3
"""Exercise bpftimetool run arguments, execution, and JSON graph restore."""

import json
import os
from pathlib import Path
import struct
import sys
import tempfile

from test_load import MAP, run


# Increment the input counter and return it. The final result verifies that
# repeat controls actual executions, not just the printed configuration.
INSNS = b"".join(struct.pack("<BBhi", *insn) for insn in (
    (0x61, 0x10, 0, 0),  # r0 = *(u32 *)r1
    (0x07, 0x00, 0, 1),  # r0 += 1
    (0x63, 0x01, 0, 0),  # *(u32 *)r1 = r0
    (0x95, 0x00, 0, 0),  # exit
))
PROGRAM = {
    "type": "bpf_prog_handler",
    "name": "run_test_counter",
    "attr": {
        "type": 1, "cnt": 4, "insns": INSNS.hex(), "attach_fds": [],
    },
}
INVALID_PROGRAM = {
    "type": "bpf_prog_handler",
    "name": "run_test_invalid_opcode",
    "attr": {
        "type": 1, "cnt": 1, "insns": "ff00000000000000", "attach_fds": [],
    },
}


def check_json_round_trip(cli, env, data, shm_path):
    # Program fd 7 already exists. Load the target before linking, but put the
    # link at a lower fd so the exported JSON has a forward reference.
    records = {
        "8": MAP,
        "9": {
            "type": "bpf_perf_event_handler",
            "attr": {
                "type": 2, "pid": -1, "tracepoint_id": 1,
                "data_type": "tracepoint_perf_event_data",
            },
            "enabled": False,
        },
        "5": {
            "type": "bpf_link_handler",
            "attr": {"prog_fd": 7, "target_fd": 9},
        },
    }
    for fd, record in records.items():
        result = run(cli, env, "load", fd, json.dumps(record))
        assert result.returncode == 0, (fd, result.stdout)

    def export_and_check(path):
        result = run(cli, env, "export", str(path))
        assert result.returncode == 0, result.stdout
        state = json.loads(path.read_text())
        assert set(state) == {"7", *records}, sorted(state)
        for fd, record in records.items():
            assert state[fd] == record, (fd, state[fd])
        program = state["7"]
        for key in ("type", "name"):
            assert program[key] == PROGRAM[key], key
        # #1092 initializes the handler type, so the JSON round-trip must keep
        # it along with the instruction bytes.
        assert program["attr"]["type"] == PROGRAM["attr"]["type"], program["attr"]["type"]
        for key in ("cnt", "insns"):
            assert program["attr"][key] == PROGRAM["attr"][key], key

    original = data.with_name("original.json")
    export_and_check(original)
    result = run(cli, env, "remove")
    assert result.returncode == 0 and not shm_path.exists(), result.stdout
    result = run(cli, env, "import", str(original))
    assert result.returncode == 0, result.stdout
    export_and_check(data.with_name("restored.json"))

    # The restored program is executable, not just present in the export. No
    # probe is attached; run the same in-memory counter as the argument tests.
    result = run(cli, env, "run", "7", str(data), "repeat", "3")
    assert result.returncode == 0, result.stdout
    assert "Return value: 3\n" in result.stdout, result.stdout

    # remove --prog drops the program, its link and the perf event the link
    # attaches to; the map and the segment stay.
    for value in ("8", "99"):
        result = run(cli, env, "remove", "--prog", value)
        assert result.returncode == 1, result.stdout
        assert "is not a program id" in result.stdout, result.stdout
    result = run(cli, env, "remove", "--prog", "7")
    assert result.returncode == 0 and shm_path.exists(), result.stdout
    remaining = data.with_name("after-remove.json")
    result = run(cli, env, "export", str(remaining))
    assert result.returncode == 0, result.stdout
    assert set(json.loads(remaining.read_text())) == {"8"}, remaining.read_text()


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} BPFTIMETOOL")
    cli = str(Path(sys.argv[1]).resolve())
    shm_name = f"bpftime_run_test_{os.getpid()}"
    shm_path = Path("/dev/shm") / shm_name
    assert not shm_path.exists(), f"refusing to reuse {shm_path}"
    env = dict(os.environ, BPFTIME_GLOBAL_SHM_NAME=shm_name)

    with tempfile.TemporaryDirectory(prefix="bpftimetool-run-") as directory:
        data = Path(directory) / "input.bin"
        data.write_bytes(struct.pack("<I", 0))
        try:
            result = run(cli, env, "load", "7", json.dumps(PROGRAM))
            assert result.returncode == 0, result.stdout

            for args, status, message in (
                (("run", "7", "input", "--repeat=2", "--help"), 0, "Usage: run "),
                (("remove", "--prog=4", "--help"), 0, "Usage: remove "),
                (("run", "7", "input", "repeat", "--help"), 1, "Error: Too few arguments"),
                (("run", "-01.5", "input"), 1, "Error: invalid id '-01.5'"),
                (("remove", "--prog", "-.5"), 1, "Error: invalid prog '-.5'"),
                (("run", "-00", "input"), 1, "Error: Unknown argument: -00"),
                (("run", "7", "-x"), 1, "Error: Unknown argument: -x"),
                (("run", "7", "--", "--help"), 1, "Error: Unknown argument: --"),
            ):
                result = run(cli, env, *args)
                assert result.returncode == status, (args, result.stdout)
                assert result.stdout.startswith(message), (args, result.stdout)

            for value in ("0", "-0", "-1", "typo", "", " ", "\t", "+", "-",
                          "2x", "3 ", "2147483648",
                          "99999999999999999999999999999",
                          "-99999999999999999999999999999"):
                result = run(cli, env, "run", "7", str(data), "repeat", value)
                # Require a normal diagnostic exit, never a signal/crash.
                assert result.returncode == 1, (value, result.returncode, result.stdout)
                assert "invalid repeat" in result.stdout, (value, result.stdout)
                assert "Time taken:" not in result.stdout, result.stdout

            for options in (("repeat",), ("type",), ("--repeat",), ("--type",),
                            ("repeat", "2", "type"), ("repeat", "type", "JIT"),
                            ("--repeat", "--type", "JIT")):
                result = run(cli, env, "run", "7", str(data), *options)
                assert result.returncode == 1, (options, result.returncode, result.stdout)
                assert "Usage:" in result.stdout, result.stdout
                assert "Time taken:" not in result.stdout, result.stdout

            # Duplicate options (including legacy/canonical aliases) and
            # unknown arguments are rejected uniformly.
            for options in (("repeat", "2", "repeat", "3"),
                            ("repeat", "2", "--repeat", "3"),
                            ("type", "JIT", "type", "JIT"),
                            ("unknown", "3"), ("--unknown", "3"),
                            ("repeat", "3", "unknown", "JIT"),
                            ("type", "INVALID")):
                result = run(cli, env, "run", "7", str(data), *options)
                assert result.returncode == 1, (options, result.returncode, result.stdout)
                assert "Error:" in result.stdout, result.stdout

            for options, count in (((), 1), (("repeat", "1"), 1),
                                   (("repeat", "3"), 3),
                                   (("repeat", "+3"), 3),
                                   (("repeat", " 3"), 3),
                                   (("repeat", "003"), 3),
                                   (("type", "JIT"), 1),
                                   (("type", "JIT", "repeat", "3"), 3),
                                   (("--repeat", "3", "--type", "JIT"), 3),
                                   (("--repeat=3", "type", "JIT"), 3),
                                   (("type", "JIT", "--repeat=3"), 3),
                                   (("repeat", "3", "type", "JIT"), 3)):
                result = run(cli, env, "run", "7", str(data), *options)
                assert result.returncode == 0, (options, result.returncode, result.stdout)
                assert f"Repeat N: {count} with run type JIT" in result.stdout, result.stdout
                assert f"Return value: {count}\n" in result.stdout, result.stdout
                assert "Time taken:" in result.stdout, result.stdout
            for name in ("type", "repeat"):
                named_data = Path(directory) / name
                named_data.write_bytes(struct.pack("<I", 0))
                for prefix in ((), ("--repeat=3",), ("--repeat", "3")):
                    result = run(cli, env, "run", *prefix, "7", name, cwd=directory)
                    count = 3 if prefix else 1
                    assert result.returncode == 0, result.stdout
                    assert f"Return value: {count}\n" in result.stdout, result.stdout
                result = run(cli, env, "run", "7", "--repeat=3", name, cwd=directory)
                assert result.returncode == 0 and "Return value: 3\n" in result.stdout, result.stdout
            # A directory opens successfully with ifstream on Linux but
            # tellg() returns -1; reject it instead of crashing on resize.
            result = run(cli, env, "run", "7", directory)
            assert result.returncode == 1, (result.returncode, result.stdout)
            assert "is a directory" in result.stdout, result.stdout
            assert "Time taken:" not in result.stdout, result.stdout
            result = run(cli, env, "run", "7", str(data), "repeat", "3", "type", "INTERPRET")
            assert result.returncode == 0 and "Return value: 3\n" in result.stdout, result.stdout
            result = run(cli, env, "run", "7", str(data), "type", "AOT")
            assert result.returncode == 1 and "AOT instructions not found" in result.stdout, result.stdout
            check_json_round_trip(cli, env, data, shm_path)

            # An invalid opcode must fail load/exec instead of exiting 0
            # with a bogus "Return value:".
            result = run(cli, env, "load", "10", json.dumps(INVALID_PROGRAM))
            assert result.returncode == 0, result.stdout
            for run_type in ("INTERPRET", "JIT"):
                result = run(cli, env, "run", "10", str(data), "type", run_type)
                assert result.returncode == 1, (run_type, result.returncode, result.stdout)
                assert "Return value:" not in result.stdout, result.stdout
                assert "Time taken:" not in result.stdout, result.stdout

        finally:
            result = run(cli, env, "remove")
            assert result.returncode == 0, result.stdout
            assert not shm_path.exists(), f"leaked {shm_path}"
    print("PASS: bpftimetool run validation, execution and JSON graph round-trip")


if __name__ == "__main__":
    main()
