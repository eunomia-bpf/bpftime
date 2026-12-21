#!/usr/bin/env python3
"""Exercise bpftimetool load argument handling and JSON import."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


MAP = {
    "type": "bpf_map_handler",
    "name": "load_test_map",
    "attr": {
        "map_type": 2,
        "key_size": 4,
        "value_size": 8,
        "max_entries": 1,
        "flags": 0,
        "ifindex": 0,
        "btf_vmlinux_value_type_id": 0,
        "btf_id": 0,
        "btf_key_type_id": 0,
        "btf_value_type_id": 0,
        "map_extra": 0,
        "kernel_bpf_map_id": 0,
    },
}


def run(cli, env, *args, cwd=None):
    return subprocess.run(
        [cli, *args], env=env, cwd=cwd, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, timeout=30,
    )


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} BPFTIMETOOL")
    cli = str(Path(sys.argv[1]).resolve())
    shm_name = f"bpftime_load_test_{os.getpid()}"
    shm_path = Path("/dev/shm") / shm_name
    assert not shm_path.exists(), f"refusing to reuse {shm_path}"
    env = dict(os.environ, BPFTIME_GLOBAL_SHM_NAME=shm_name)
    payload = json.dumps(MAP)

    with tempfile.TemporaryDirectory(prefix="bpftimetool-load-") as directory:
        exported = Path(directory) / os.fsdecode(b"rt106-\xff.json")
        try:
            for args in (("load", "7"),
                         ("load", "7", payload, "extra")):
                result = run(cli, env, *args)
                assert result.returncode == 1, result.stdout
                assert "Usage:" in result.stdout, result.stdout
                assert not shm_path.exists(), f"created {shm_path}"

            # A malformed fd must be rejected instead of being silently
            # converted to fd 0, which would clobber unrelated state.
            for bad_fd in ("typo", "-1", "", "7x", "99999999999999999999"):
                result = run(cli, env, "load", bad_fd, payload)
                assert result.returncode == 1, (bad_fd, result.stdout)
                assert not shm_path.exists(), f"created {shm_path}"

            result = run(cli, env, "load", "7", payload)
            assert result.returncode == 0, result.stdout

            # An fd outside the handler table must fail, not report success.
            # Operation failures return the raw negative result, as the other
            # commands in this tool do. Require normal failure, never a signal.
            result = run(cli, env, "load", "6144", payload)
            assert result.returncode > 0, (result.returncode, result.stdout)

            # Preserve the exact filename bytes across export, removal and import.
            log = Path(directory) / "logs" / "export.log"
            info = b"[info] bpf_map_handler name=load_test_map found at 7\n"
            for output, level, expected in ((None, "info", b""),
                                            ("console", "info", info),
                                            ("console", "warn", b""),
                                            (str(log), "info", b"")):
                settings = dict(env, SPDLOG_LEVEL=level)
                settings.pop("BPFTIME_LOG_OUTPUT", None)
                if output is not None:
                    settings["BPFTIME_LOG_OUTPUT"] = output
                result = subprocess.run([cli, "export", os.fsencode(exported)],
                                        env=settings, capture_output=True, timeout=30)
                assert result.returncode == 0, result
                assert result.stdout == b"" and result.stderr == expected, result
            assert log.read_bytes() == info
            result = run(cli, env, "export", "-01.5", cwd=directory)
            assert result.returncode == 0 and (Path(directory) / "-01.5").read_bytes() == exported.read_bytes()
            state = json.loads(exported.read_text())
            assert sorted(state) == ["7"], sorted(state)
            handler = state["7"]
            assert handler["type"] == "bpf_map_handler", handler
            assert handler["name"] == "load_test_map", handler
            result = run(cli, env, "remove")
            assert result.returncode == 0 and not shm_path.exists(), result.stdout
            result = run(cli, env, "import", os.fsencode(exported))
            assert result.returncode == 0, result.stdout
            restored = Path(directory) / "restored.json"
            result = run(cli, env, "export", str(restored))
            assert result.returncode == 0, result.stdout
            assert json.loads(restored.read_text()) == state
        finally:
            result = run(cli, env, "remove")
            assert result.returncode == 0 and not shm_path.exists(), result.stdout
    print("PASS: bpftimetool load argument handling")


if __name__ == "__main__":
    main()
