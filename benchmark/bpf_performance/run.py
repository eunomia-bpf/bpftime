#!/usr/bin/env python3
"""Run microsoft/bpf_performance against bpftime and, optionally, the kernel.

Each test of bpf_performance's tests.yml runs in its own runner process, so
a test that bpftime cannot load or run is reported as skipped instead of
stopping the suite. The bpftime leg runs the runner under
LD_PRELOAD=libbpftime-syscall-server.so; its programs are loaded as
sockops instead of the Linux default XDP, because the runner asks for
BPF_F_TEST_XDP_LIVE_FRAMES on XDP programs and bpftime has no live-frame
mode. The program bodies are the same. The kernel leg (--kernel, needs
root) runs the unmodified test definition.

Prints a Markdown table (also appended to $GITHUB_STEP_SUMMARY, and written
to --markdown when given) and writes the raw numbers to --output as CSV.
"""
import argparse
import contextlib
import csv
import os
import platform
import re
import subprocess
import sys
import tempfile

import yaml


def remove_shm():
    # A missing segment means there is nothing left to clean up.
    with contextlib.suppress(FileNotFoundError):
        os.remove("/dev/shm/bpftime_bpf_performance")


def run_one(runner, test, env, args, workdir):
    with tempfile.NamedTemporaryFile(
        "w", suffix=".yml", dir=workdir, delete=False
    ) as f:
        yaml.safe_dump({"tests": [test]}, f)
        path = f.name
    cmd = [runner, "-i", path, "-c", str(args.iterations), "-p", str(args.cpus)]
    try:
        proc = subprocess.run(
            cmd, cwd=workdir, env=env, capture_output=True, text=True,
            timeout=args.timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "timeout"
    finally:
        os.unlink(path)
    rows = [l for l in proc.stdout.splitlines() if l and not l.startswith("Timestamp,")]
    if proc.returncode != 0 or not rows:
        err = (proc.stderr.strip().splitlines() or ["exit %d" % proc.returncode])[-1]
        return None, err[:160]
    # Timestamp,Test,Average Duration (ns),CPU 0 Duration (ns),...
    return int(rows[-1].split(",")[2]), ""


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bin-dir", required=True, help="bpf_performance build/bin")
    p.add_argument("--syscall-server", required=True, help="libbpftime-syscall-server.so")
    p.add_argument("--iterations", type=int, default=1000000)
    p.add_argument("--cpus", type=int, default=1)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--filter", default="", help="only tests whose name matches this regex")
    p.add_argument("--shm-mb", type=int, default=1024,
                   help="BPFTIME_SHM_MEMORY_MB; the large LPM and ring buffer tests need more than the default 50")
    p.add_argument("--kernel", action="store_true", help="also run on the kernel (root)")
    p.add_argument("--output", default="bpf_performance.csv")
    p.add_argument("--markdown", default="", help="also write the table to this file")
    args = p.parse_args()

    bin_dir = os.path.abspath(args.bin_dir)
    runner = os.path.join(bin_dir, "bpf_performance_runner")
    with open(os.path.join(bin_dir, "tests.yml")) as f:
        tests = yaml.safe_load(f)["tests"]
    tests = [t for t in tests if t.get("platform", "Linux") == "Linux"
             and re.search(args.filter, t["name"])]

    results = []
    for test in tests:
        name = test["name"]
        env = dict(os.environ)
        env.update(
            LD_PRELOAD=os.path.abspath(args.syscall_server),
            BPFTIME_GLOBAL_SHM_NAME="bpftime_bpf_performance",
            BPFTIME_SHM_MEMORY_MB=str(args.shm_mb),
            BPFTIME_LOG_OUTPUT=os.environ.get("BPFTIME_LOG_OUTPUT", "/dev/null"),
        )
        # Each test starts from an empty shared-memory segment.
        remove_shm()
        bpftime_ns, bpftime_err = run_one(
            runner, dict(test, program_type="sockops"), env, args, bin_dir)
        kernel_ns, kernel_err = (None, "not run")
        if args.kernel:
            kernel_ns, kernel_err = run_one(runner, test, dict(os.environ), args, bin_dir)
        results.append((name, kernel_ns, kernel_err, bpftime_ns, bpftime_err))
        print(f"{name}: kernel={kernel_ns} bpftime={bpftime_ns} {bpftime_err}",
              file=sys.stderr, flush=True)
    remove_shm()

    with open(args.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "kernel_ns", "kernel_error", "bpftime_ns", "bpftime_error"])
        w.writerows(results)

    lines = [
        f"### bpf_performance ({args.iterations} iterations, {args.cpus} CPU)",
        "",
        f"Kernel {platform.release()}, {platform.machine()}. Each number is the"
        " average duration of one run that `BPF_PROG_TEST_RUN` reports.",
        "",
        "| Test | kernel ns/run | bpftime ns/run | bpftime / kernel |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, k, kerr, b, berr in results:
        kcell = str(k) if k is not None else f"skipped ({kerr})"
        bcell = str(b) if b is not None else f"skipped ({berr})"
        ratio = f"{b / k:.2f}" if k and b is not None else "-"
        lines.append(f"| {name} | {kcell} | {bcell} | {ratio} |")
    ran = sum(1 for r in results if r[3] is not None)
    lines += ["", f"bpftime ran {ran} of {len(results)} tests; the rest are listed as skipped with the runner's error."]
    text = "\n".join(lines) + "\n"
    print(text)
    for path in (args.markdown, os.environ.get("GITHUB_STEP_SUMMARY")):
        if path:
            with open(path, "a" if path != args.markdown else "w") as f:
                f.write(text)
    # The job fails only when nothing ran under bpftime at all.
    return 0 if ran else 1


if __name__ == "__main__":
    sys.exit(main())
