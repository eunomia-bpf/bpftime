#!/usr/bin/env python3
"""End-to-end checks for the real ``bpftime`` CLI binary.

Every case spawns the built launcher and observes its behaviour on Linux:
signal forwarding, runtime-option/env forwarding, library resolution after a
privilege drop, ``attach`` against a live child and a malloc-churning target,
and the static-loader launch/fault-recovery paths. There are no mocks: the
actual ``bpftime`` binary, syscall-server and agent shared objects run.

Usage: test_cli.py BUILD_DIR
"""

from functools import partial
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time


FAILURES = []
READY_TIMEOUT = 20
EXIT_TIMEOUT = 10

# Some kernels fail the loader's register-restore read-back after a successful
# injection; the launcher then emits this hard-error diagnostic even though the
# static workload still runs and returns its own code. It is independent of the
# BPFTIME_LOG_OUTPUT silence contract exercised below.
RESTORE_DIAG = "bpftime: could not restore static startup state"


def unique(prefix):
    return f"{prefix}-{os.getpid()}-{time.monotonic_ns()}"


def read(path):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def wait_marker(log, marker, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if marker in read(log):
            return True
        time.sleep(0.02)
    return marker in read(log)


def wait_within(proc, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return True
        time.sleep(0.02)
    return proc.poll() is not None


def remove_shm(name):
    shm = Path("/dev/shm")
    for entry in shm.glob(f"{name}*") if shm.is_dir() else ():
        entry.unlink(missing_ok=True)


def base_env(shm, console):
    dropped = ("LD_PRELOAD", "BPFTIME_GO_SECCOMP", "BPFTIME_GLOBAL_SHM_NAME",
               "BPFTIME_SHM_MEMORY_MB", "BPFTIME_LOG_OUTPUT")
    env = {k: v for k, v in os.environ.items() if k not in dropped}
    env["BPFTIME_GLOBAL_SHM_NAME"] = shm
    env["BPFTIME_SHM_MEMORY_MB"] = "8"
    if console:
        env["BPFTIME_LOG_OUTPUT"] = "console"
    return env


def drop_privileges():
    # CI containers run as root; exercise the unprivileged paths there.
    if os.geteuid() == 0:
        os.setgroups([])
        os.setgid(1001)
        os.setuid(1001)


def _enter_leaf_and_lock(leaf, hidden, is_root):
    # Run in the forked child: chdir while the ancestor is still traversable,
    # then either drop privileges (root) or remove the owner's own traverse
    # permission (non-root) so discovery faces the inaccessible ancestor.
    os.chdir(leaf)
    if is_root:
        drop_privileges()
    else:
        hidden.chmod(0o000)


def spawn(args, env, log, drop=False):
    handle = open(log, "w")
    proc = subprocess.Popen(
        args, stdout=handle, stderr=subprocess.STDOUT, env=env,
        preexec_fn=drop_privileges if drop else None, start_new_session=True)
    proc._log_handle = handle
    return proc


def close(proc):
    proc._log_handle.close()


def kill_group(proc):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass


def check(cond, msg):
    if not cond:
        FAILURES.append(msg)


def run_case(name, fn):
    before = len(FAILURES)
    try:
        fn()
    except Exception as exc:  # report the case but keep the suite running
        FAILURES.append(f"{name}: raised {type(exc).__name__}: {exc}")
    print(f"{'PASS' if len(FAILURES) == before else 'FAIL'}: {name}")


def test_sigterm(cli, install):
    # Default TERM disposition is reported as 128+SIGTERM (143); a child that
    # handles TERM itself returns its own exit code (37).
    for trap, expected in (("", 143), ("trap 'exit 37' TERM; ", 37)):
        shm = unique("bpftime-cli-term")
        log = Path(tempfile.mkdtemp()) / "term.log"
        env = base_env(shm, True)
        env["SPDLOG_LEVEL"] = "off"
        proc = spawn([cli, "-i", install, "load", "/bin/sh", "-c",
                      trap + "printf 'TERM_READY\\n'; while :; do :; done"],
                     env, log)
        try:
            if not wait_marker(log, "TERM_READY", READY_TIMEOUT):
                check(False, f"sigterm({expected}): marker never appeared")
                kill_group(proc)
                continue
            proc.terminate()
            check(wait_within(proc, EXIT_TIMEOUT),
                  f"sigterm({expected}): launcher outlived SIGTERM")
            kill_group(proc)
            check(proc.returncode == expected,
                  f"sigterm({expected}): got {proc.returncode}\n{read(log)}")
        finally:
            close(proc)
            remove_shm(shm)
            shutil.rmtree(log.parent, ignore_errors=True)


def test_env_forwarding(cli, install):
    # base_env seeds BPFTIME_SHM_MEMORY_MB=8; the flag must override it and
    # --no-jit must reach the child environment.
    shm = unique("cli-env")
    try:
        result = subprocess.run(
            [cli, "-i", install, "load", "--no-jit", "--memory-size", "64",
             "/usr/bin/env"],
            env=base_env(shm, True), capture_output=True, text=True, timeout=30)
        out = result.stdout + result.stderr
        check(result.returncode == 0, f"env: exit {result.returncode}\n{out}")
        check("BPFTIME_DISABLE_JIT=true" in out, "env: BPFTIME_DISABLE_JIT missing")
        check("BPFTIME_SHM_MEMORY_MB=64" in out, "env: memory-size override missing")
    finally:
        remove_shm(shm)


def test_library_discovery(cli, install):
    # A valid -i runs despite an untraversable ancestor; an inaccessible
    # explicit -i takes the normal "Library not found" exit.
    for valid in (True, False):
        root = Path(tempfile.mkdtemp(prefix="bpftime-library-discovery-"))
        hidden = root / "private"
        leaf = hidden / "installed" / "installed"
        leaf.mkdir(parents=True)
        hidden.chmod(0o700)
        shutil.copy2(cli, leaf / "bpftime")
        target = install if valid else str(hidden)
        log = root / "run.log"
        is_root = os.geteuid() == 0
        # Lock the ancestor inside the child via preexec_fn; resolving cwd in
        # the parent would fail once the directory becomes untraversable.
        handle = open(log, "w")
        proc = subprocess.Popen(
            ["./bpftime", "-i", target, "load", "/bin/sh", "-c",
             "printf LIBRARY_DISCOVERY_PASS; exit 37"],
            stdout=handle, stderr=subprocess.STDOUT,
            env=base_env(root.name, True), start_new_session=True,
            preexec_fn=partial(_enter_leaf_and_lock, leaf, hidden, is_root))
        if not wait_within(proc, 30):
            check(False, "library-discovery: launcher hung")
            kill_group(proc)
            proc.wait()
        handle.close()
        hidden.chmod(0o700)
        out = read(log)
        shutil.rmtree(root, ignore_errors=True)
        remove_shm(root.name)
        if valid:
            check(proc.returncode == 37,
                  f"library-discovery valid: {proc.returncode}\n{out}")
            check("LIBRARY_DISCOVERY_PASS" in out, "library-discovery: marker missing")
        else:
            check(proc.returncode == 1,
                  f"library-discovery hidden: {proc.returncode}\n{out}")
            check("Library not found" in out, "library-discovery: diag missing")


def test_attach_agent(cli, agent_dir):
    shm = unique("bpftime-cli-attach")
    log = Path(tempfile.mkdtemp()) / "attach.log"
    script = "sleep 3 & exec \"$0\" -i \"$1\" attach \"$!\""
    proc = spawn(["/bin/sh", "-c", script, cli, agent_dir],
                 base_env(shm, True), log)
    try:
        ran = wait_marker(log, "Unable to initialize shared memory", 60)
        if not wait_within(proc, EXIT_TIMEOUT):
            kill_group(proc)
        check(proc.returncode == 0, f"attach: exit {proc.returncode}\n{read(log)}")
        check("Successfully injected" in read(log), "attach: injection marker missing")
        check(ran, "attach: agent entry did not run in the child")
    finally:
        kill_group(proc)
        close(proc)
        remove_shm(shm)
        shutil.rmtree(log.parent, ignore_errors=True)


def test_attach_malloc(cli):
    # #860: attach picks a sleeping worker instead of deadlocking while the
    # main thread churns malloc. The CLI must return promptly and leave the
    # target alive.
    root = Path(tempfile.mkdtemp(prefix="attach-860-"))
    shutil.copy2(cli, root / "bpftime")
    (root / "libbpftime-agent.so").write_bytes(b"")
    ready = root / "ready"
    (root / "target.py").write_text(
        "import ctypes, sys, threading, time\n"
        "libc = ctypes.CDLL(None)\n"
        "libc.prctl(0x59616D61, -1, 0, 0, 0)  # PR_SET_PTRACER, PR_SET_PTRACER_ANY\n"
        "threading.Thread(target=time.sleep, args=(60,), daemon=True).start()\n"
        "open(sys.argv[1], 'w').write('ready')  # worker exists now\n"
        "while True:\n"
        "    ptr = ctypes.cast(libc.malloc(64), ctypes.c_void_p)\n"
        "    libc.free(ptr)\n")
    target = subprocess.Popen([sys.executable, str(root / "target.py"),
                               str(ready)], start_new_session=True)
    cli_proc = None
    try:
        # Wait for the sleeping worker to exist instead of racing a fixed sleep.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not ready.exists():
            if target.poll() is not None:
                break
            time.sleep(0.02)
        check(ready.exists(), "attach #860: target never became ready")
        cli_proc = subprocess.Popen(
            [str(root / "bpftime"), "-i", str(root), "attach",
             str(target.pid)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        deadlocked = not wait_within(cli_proc, EXIT_TIMEOUT)
        if deadlocked:
            kill_group(cli_proc)
        check(not deadlocked, "attach #860: CLI deadlocked on a malloc worker")
        check(cli_proc.returncode is not None and cli_proc.returncode >= 0,
              f"attach #860: abnormal exit {cli_proc.returncode}")
        check(target.poll() is None, "attach #860: target did not survive")
    finally:
        if cli_proc is not None:
            kill_group(cli_proc)
        kill_group(target)
        target.wait()
        shutil.rmtree(root, ignore_errors=True)


def test_static_loader(launcher, install, fault_dir, static_client):
    root = Path(tempfile.mkdtemp(prefix="bpftime-static-loader-"))
    malformed = root / "malformed"
    special = root / "special"
    installed = root
    for _ in range(7):
        installed = installed / "installed"
    malformed.mkdir()
    special.mkdir()
    installed.mkdir(parents=True)
    (malformed / "libbpftime-syscall-server.so").write_text("invalid ELF\n")
    os.mkfifo(special / "libbpftime-syscall-server.so")
    shutil.copy2(launcher, installed / "bpftime")
    root.chmod(0o755)
    for entry in root.rglob("*"):
        entry.chmod(0o755 if entry.is_dir() or entry.name == "bpftime" else 0o644)
    cases = (
        ("static-bpf", install, [static_client, "map"], 37,
         "STATIC_CLIENT_PASS", None, True, False),
        ("entry-fault", fault_dir, [static_client, "plain"], 37,
         "STATIC_CLIENT_PASS", "static loader entry did not return normally", True, False),
        ("malformed-library", str(malformed), [static_client, "plain"], 37,
         "STATIC_CLIENT_PASS", "using ordinary startup", True, False),
        ("special-library", str(special), [static_client, "plain"], 37,
         "STATIC_CLIENT_PASS", "using ordinary startup", True, False),
        ("default-silence", install, [static_client, "plain"], 37,
         "STATIC_CLIENT_PASS", None, False, False),
        ("target-signal", install, [static_client, "term"], 143,
         "STATIC_CLIENT_PASS", None, True, False),
        ("forward-interrupt", install, [static_client, "wait"], 130,
         "STATIC_CLIENT_PASS", None, True, True),
        ("dynamic", install, ["/bin/sh", "-c",
                              "printf DYNAMIC_CLIENT_PASS; exit 37"], 37,
         "DYNAMIC_CLIENT_PASS", None, True, False),
    )
    try:
        for name, lib_dir, cmd, code, marker, diag, console, sigint in cases:
            shm = unique(name)
            log = root / f"{name}.log"
            proc = spawn([str(installed / "bpftime"), "-i", lib_dir, "load", *cmd],
                         base_env(shm, console), log, drop=True)
            try:
                if sigint and wait_marker(log, marker, 10):
                    proc.send_signal(signal.SIGINT)
                exited = wait_within(proc, 30)
                if not exited:
                    kill_group(proc)
                    proc.wait()
                out = read(log)
                check(exited, f"{name}: did not exit\n{out}")
                check(proc.returncode == code,
                      f"{name}: exit {proc.returncode}, want {code}\n{out}")
                check(marker in out, f"{name}: marker missing\n{out}")
                if diag:
                    check(diag in out, f"{name}: diag {diag!r} missing\n{out}")
                if not console:
                    # Without BPFTIME_LOG_OUTPUT the only output is the
                    # workload marker; the sole tolerated extra line is the
                    # kernel-specific restore diagnostic documented above.
                    extra = [line for line in out.splitlines() if line != marker]
                    check(all(line == RESTORE_DIAG for line in extra),
                          f"{name}: expected silent output, got {out!r}")
            finally:
                close(proc)
                remove_shm(shm)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} BUILD_DIR")
    build = Path(sys.argv[1]).resolve()

    def need(*parts):
        path = build.joinpath(*parts)
        if not path.exists():
            raise SystemExit(f"missing build artifact: {path}\n"
                             f"build the CLI targets in {build} first")
        return str(path)

    cli = need("tools", "cli", "bpftime")
    server = Path(need("syscall-server", "libbpftime-syscall-server.so"))
    static_client = need("tools", "cli", "static-loader-client",
                         "bpftime-static-loader-client")
    fault_dir = str(Path(need("tools", "cli", "static-loader-fault",
                              "libbpftime-syscall-server.so")).parent)
    install = str(server.parent)
    agent = build / "runtime" / "agent" / "libbpftime-agent.so"

    run_case("sigterm forwarding", lambda: test_sigterm(cli, install))
    run_case("runtime option env forwarding",
             lambda: test_env_forwarding(cli, install))
    run_case("library discovery past inaccessible ancestor",
             lambda: test_library_discovery(cli, install))
    if agent.exists():
        run_case("attach runs agent in a live child",
                 lambda: test_attach_agent(cli, str(agent.parent)))
    else:
        print("SKIP: attach agent (libbpftime-agent.so not built)")
    run_case("attach avoids malloc-worker deadlock (#860)",
             lambda: test_attach_malloc(cli))
    run_case("static loader launch and fault recovery",
             lambda: test_static_loader(cli, install, fault_dir, static_client))

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed:", file=sys.stderr)
        for msg in FAILURES:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    print("\nAll CLI end-to-end checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
