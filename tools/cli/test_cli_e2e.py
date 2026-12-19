#!/usr/bin/env python3
"""End-to-end tests for the real bpftime CLI (no mocks, no unit stubs).

Drives the compiled bpftime binary with the real libbpftime-syscall-server.so
and libbpftime-agent.so: SIGTERM forwarding and exit propagation on `load`,
library discovery past an untraversable ancestor, a real Frida
load -> attach -> detach round trip verified through the agent IPC socket,
and attach into a target whose main thread is inside malloc() (#860).

Usage: test_cli_e2e.py <bpftime> <libbpftime-syscall-server.so> <libbpftime-agent.so>
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

READY_TIMEOUT, EXIT_TIMEOUT = 20, 10


def make_env(**kw):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LD_PRELOAD", "BPFTIME_", "SPDLOG_"))}
    env.update(BPFTIME_SHM_MEMORY_MB="8", BPFTIME_LOG_OUTPUT="console", **kw)
    return env


def wait_until(pred, timeout=READY_TIMEOUT):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.1)
    return pred()


def remove_shm(name):
    Path(f"/dev/shm/{name}").unlink(missing_ok=True)


def test_sigterm_forwarding(cli, install):
    # Default TERM disposition reports 143; a child that traps TERM keeps 37.
    for trap, expected in (("", 143), ("trap 'exit 37' TERM; ", 37)):
        shm = f"bpftime-term-{os.getpid()}-{time.monotonic_ns()}"
        work = Path(tempfile.mkdtemp(prefix="bpftime-term-"))
        log = work / "run.log"
        cmd = [cli, "-i", install, "load", "/bin/sh", "-c",
               trap + "printf 'TERM_READY\\n'; while :; do :; done"]
        with open(log, "w") as fh:
            proc = subprocess.Popen(
                cmd, env=make_env(BPFTIME_GLOBAL_SHM_NAME=shm), stdout=fh,
                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            assert wait_until(lambda: "TERM_READY" in log.read_text(errors="ignore"))
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(EXIT_TIMEOUT) == expected, log.read_text(errors="ignore")
        finally:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait()
            remove_shm(shm)
            shutil.rmtree(work, ignore_errors=True)


def test_library_discovery(cli, server_lib):
    # Root bypasses chmod 000, so the child drops to the build owner; an
    # unprivileged child locks its own ancestor directly.
    st = os.stat(server_lib)
    drop = (st.st_uid or 65534, st.st_gid or 65534) if os.geteuid() == 0 else None
    root = Path(tempfile.mkdtemp(prefix="bpftime-discovery-"))
    hidden, leaf = root / "private", root / "private" / "installed" / "installed"
    leaf.mkdir(parents=True)
    hidden.chmod(0o700)
    copied = leaf / "bpftime"
    shutil.copy2(cli, copied)
    copied.chmod(0o755)
    log, shm = root / "run.log", f"bpftime-disc-{os.getpid()}-{time.monotonic_ns()}"

    def lock():
        if drop is not None:
            os.setgroups([])
            os.setgid(drop[1])
            os.setuid(drop[0])
        else:
            os.chmod(hidden, 0o000)

    def run_case(install):
        with open(log, "w") as fh:
            proc = subprocess.Popen(
                ["./bpftime", "-i", str(install), "load", "/bin/sh", "-c",
                 "printf LIBRARY_DISCOVERY_PASS; exit 37"],
                cwd=leaf, env=make_env(BPFTIME_GLOBAL_SHM_NAME=shm),
                stdout=fh, stderr=subprocess.STDOUT, preexec_fn=lock)
            return proc.wait(READY_TIMEOUT), log.read_text(errors="ignore")

    try:
        rc, out = run_case(server_lib.parent)
        assert rc == 37 and "LIBRARY_DISCOVERY_PASS" in out, out
        hidden.chmod(0o700)
        rc, out = run_case(hidden)
        assert rc == 1 and "Library not found" in out, out
    finally:
        hidden.chmod(0o700)
        shutil.rmtree(root, ignore_errors=True)
        remove_shm(shm)


def agent_socket_present(pid):
    try:
        return f"bpftime-agent-{pid}" in Path("/proc/net/unix").read_text(errors="ignore")
    except OSError:
        return False


def test_load_attach_detach(cli, install):
    shm = f"bpftime-attach-{os.getpid()}-{time.monotonic_ns()}"
    target_pid, env = None, make_env(BPFTIME_GLOBAL_SHM_NAME=shm)
    remove_shm(shm)
    # A plain sleep makes no interposed libc call, so the preloaded syscall
    # server would never start its shared-memory session. Opening /dev/null
    # inside the shell before exec triggers lazy startup; the loader's child
    # is the process the agent attaches to.
    loader = subprocess.Popen(
        [cli, "-i", install, "load", "/bin/sh", "-c",
         "read x < /dev/null; exec /bin/sleep 120"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def loader_child():
        for proc in Path("/proc").iterdir():
            if not proc.name.isdigit():
                continue
            try:
                if proc.joinpath("stat").read_text().split()[3] == str(loader.pid):
                    return int(proc.name)
            except (OSError, IndexError):
                # The process exited mid-scan or its stat line is short; skip it.
                pass
        return None

    try:
        # bpftime is the target's parent, allowing Frida ptrace under yama
        # scope 1 without CAP_SYS_PTRACE; the injected agent joins the
        # session the target's syscall server owns.
        assert wait_until(lambda: loader_child() is not None), loader.stdout.read()
        target_pid = loader_child()
        attached = subprocess.run([cli, "-i", install, "attach", str(target_pid)],
                                  env=env, capture_output=True,
                                  text=True, timeout=60)
        assert attached.returncode == 0, attached.stdout + attached.stderr
        assert wait_until(lambda: agent_socket_present(target_pid)), attached.stdout
        first = subprocess.run([cli, "-i", install, "detach"], env=env,
                               capture_output=True, text=True, timeout=30)
        second = subprocess.run([cli, "-i", install, "detach"], env=env,
                                capture_output=True, text=True, timeout=30)
        out = first.stdout + first.stderr + second.stdout + second.stderr
        assert first.returncode == 0 and second.returncode == 0, out
        # The first detach finds and removes the registered agent, emptying
        # the set.
        assert "No attached process found." not in first.stdout + first.stderr, out
        assert "No attached process found." in second.stdout + second.stderr, out
        os.kill(target_pid, 0)  # detach leaves the target running
    finally:
        if target_pid is not None:
            os.kill(target_pid, signal.SIGKILL)
        loader.terminate()
        try:
            loader.wait(EXIT_TIMEOUT)
        except subprocess.TimeoutExpired:
            loader.kill()
            loader.wait()
        remove_shm(shm)


MALLOC_CHURN = """
import ctypes, threading, time
ctypes.CDLL(None).prctl(0x59616d61, ctypes.c_ulong(-1), 0, 0, 0)
threading.Thread(target=time.sleep, args=(60,), daemon=True).start()
print("CHURN_READY", flush=True)
while True:
    bytearray(4096)
"""


def test_attach_during_malloc_churn(cli):
    # #860: attach picks the sleeping worker instead of deadlocking on a
    # main thread that is inside malloc(). An empty agent is enough: only
    # the injection itself has to return.
    root = Path(tempfile.mkdtemp(prefix="bpftime-attach-860-"))
    shutil.copy2(cli, root / "bpftime")
    (root / "libbpftime-agent.so").touch()
    target = subprocess.Popen([sys.executable, "-c", MALLOC_CHURN],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert target.stdout.readline().strip() == "CHURN_READY"
        time.sleep(0.2)
        subprocess.run([str(root / "bpftime"), "-i", str(root), "attach",
                        str(target.pid)], env=make_env(),
                       capture_output=True, timeout=EXIT_TIMEOUT)
        assert target.poll() is None, "attach killed the target"
    finally:
        target.kill()
        target.wait()
        shutil.rmtree(root, ignore_errors=True)


def main():
    if sys.platform != "linux":
        print("SKIP: bpftime CLI E2E tests run on Linux only")
        return 0
    if len(sys.argv) != 4:
        sys.exit("usage: test_cli_e2e.py <bpftime> "
                 "<libbpftime-syscall-server.so> <libbpftime-agent.so>")
    cli, server_lib, agent_lib = (Path(a).resolve() for a in sys.argv[1:4])
    for artifact in (cli, server_lib, agent_lib):
        if not artifact.is_file():
            sys.exit(f"missing required build artifact: {artifact}")
    checks = (
        ("load forwards SIGTERM and propagates exit status",
         lambda: test_sigterm_forwarding(cli, server_lib.parent)),
        ("library discovery tolerates an inaccessible ancestor",
         lambda: test_library_discovery(cli, server_lib)),
        ("load -> attach -> detach round trip",
         lambda: test_load_attach_detach(cli, server_lib.parent)),
        ("attach completes while the main thread churns malloc",
         lambda: test_attach_during_malloc_churn(cli)),
    )
    failures = 0
    for name, check in checks:
        print(f"[ RUN  ] {name}", flush=True)
        try:
            check()
        except Exception as exc:
            failures += 1
            print(f"[ FAIL ] {name}: {exc}", flush=True)
        else:
            print(f"[ PASS ] {name}", flush=True)
    if failures:
        sys.exit(f"{failures} CLI E2E check(s) failed")
    print("ALL CLI E2E CHECKS PASSED")
    return 0


if __name__ == "__main__":
    main()
