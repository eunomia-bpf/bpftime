#!/usr/bin/env python3
"""Build and run every example of one CI configuration in one job.

The examples workflow used to start one job per example and configuration,
about 144 per push, and each spent about two minutes on checkout, container
start, downloads and coverage around about 15 seconds of test. This runs
the examples one after another in the job of their configuration, reports
each in its own log group and in the job summary, and fails the job when
any example fails.

Environment: PRIVILEGED ("true" in the privileged configuration); the
prebuilt runtime is in ~/.bpftime and BPFTIME_VM_NAME is already set.
"""

import asyncio
import contextlib
import glob
import http.server
import os
import pty
import signal
import shlex
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import typing

SERVER_TIMEOUT = 30
AGENT_TIMEOUT = 30
EXAMPLE_TIMEOUT = 600
SERVER_START_SIGNAL = "bpftime-syscall-server started"
# How long to wait for a child that printed the expected output to exit on its
# own before deciding it is the usual long-lived victim.
EXIT_GRACE = 5
CLEANUP_TIMEOUT = 10
# The bashreadline example probes readline() in an interactive bash, which
# only calls readline() when its stdin is a terminal: the test runs the
# victim on a pseudo-terminal and types this line into it.
READLINE_INPUT = b": bpftime-readline-test\n"
READLINE_RETYPE = 3

# The 20 entries carried over out of the former matrix (which listed
# opensnoop twice under two names; it runs once here). Examples that
# trace syscalls, and the tail-call and malloc examples, need the privileged
# container (tracefs, BPF), as before.
EXAMPLES = [
    dict(name="statsnoop", path="tracing/statsnoop", executable="./statsnoop", victim="./victim", syscall_trace=True, expected="victim               0    0    /sys"),
    dict(name="malloc", path="malloc", executable="./malloc", victim="./victim", syscall_trace=False, expected="malloc calls: ", privileged=True),
    dict(name="minimal", path="minimal", executable="./uprobe", victim="./victim", syscall_trace=False, expected=""),
    dict(name="opensnoop", path="tracing/bcc-libbpf-tools", executable="stdbuf -oL ./opensnoop", victim="cat /etc/hostname", syscall_trace=True, expected="/etc/hostname", server_only=True),
    # sslsniff's victim is pointed at a localhost HTTPS server in main().
    dict(name="sslsniff", path="tracing/sslsniff", executable="./sslsniff", victim="", syscall_trace=False, expected="----- DATA -----"),
    dict(name="bashreadline", path="tracing/bcc-libbpf-tools", executable="stdbuf -oL ./bashreadline", victim="/bin/bash --norc --noprofile -i", syscall_trace=False, expected=": bpftime-readline-test", server_only=True),
    dict(name="gethostlatency", path="tracing/bcc-libbpf-tools", executable="stdbuf -oL ./gethostlatency", victim="getent ahosts localhost", syscall_trace=False, expected="localhost", server_only=True),
    dict(name="memleak", path="tracing/bcc-libbpf-tools", executable="stdbuf -oL ./memleak -p {victim_pid} 1", victim="getent ahosts localhost", syscall_trace=False, expected="allocations from stack", server_only=True,
         # memleak's preallocated maps (a 1M-entry allocs hash and a 10240 x 1016-byte
         # stack_traces map) need about 60 MiB, more than the 50 MiB default segment.
         env={"BPFTIME_SHM_MEMORY_MB": "256"}),
    dict(name="syscount", path="tracing/syscount", executable="./syscount", victim="/bin/bash", syscall_trace=False, expected="info"),
    dict(name="funclatency", path="tracing/funclatency", executable="./funclatency -i 1 ./victim:plus", victim="./victim", syscall_trace=False, expected="|*"),
    dict(name="mountsnoop", path="tracing/mountsnoop", executable="./mountsnoop", victim="./victim", syscall_trace=True, expected="mount("),
    dict(name="sigsnoop", path="tracing/bcc-libbpf-tools", executable="stdbuf -oL ./sigsnoop -k", victim="python3 -c __import__('os').kill(__import__('os').getpid(),0)", syscall_trace=True, expected="python3", server_only=True),
    dict(name="usm_file_deny", path="usm-file-deny", executable="./usm_file_deny", victim="./victim", syscall_trace=True, expected="/etc/passwd: EPERM, /proc/self/stat: ok"),
    dict(name="tailcall_minimal", path="bpf_features/tailcall_minimal", executable="./tailcall_minimal", victim="./victim", syscall_trace=False, expected="See /sys/kernel/debug/tracing/trace_pipe for output (5)", privileged=True),
    dict(name="usdt_minimal", path="minimal/usdt_minimal", executable="./usdt_minimal", victim="./victim", syscall_trace=False, expected="bpf:"),
    dict(name="get_stack_id_example", path="bpf_features/get_stack_id_example", executable="./get_stack_id_example", victim="./victim", syscall_trace=False, expected="Function: malloc enter"),
    dict(name="bloom_filter_demo", path="bpf_features/bloom_filter_demo", executable="./uprobe_bloom_filter", victim="./target", syscall_trace=False, expected="Bloom Filter Real-time Monitoring Statistics"),
    dict(name="lpm_trie_demo", path="bpf_features/lpm_trie_demo", executable="./file_access_monitor", victim="./file_access_target", syscall_trace=False, expected="All tests passed! bpftime LPM Trie working correctly"),
    dict(name="queue_demo", path="bpf_features/queue_demo", executable="./uprobe_queue", victim="./target", syscall_trace=False, expected="Queue status: non-empty"),
    dict(name="stack_demo", path="bpf_features/queue_demo", executable="./uprobe_stack", victim="./target", syscall_trace=False, expected="Starting to pop events from stack"),
]

INCLUDE = [
    "build/libbpf", "build/libbpf/bpf",
    "third_party/bpftool/build/usr/include", "third_party/bpftool/build/usr/include/bpf",
    "third_party/bpftool/build/include", "third_party/bpftool/build/include/bpf",
]


class _LocalHTTPSHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"ok\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def local_https_server():
    """Ephemeral localhost HTTPS server for the sslsniff example.

    An external site may answer with an HTTP error behind the CI proxy, so a
    self-signed localhost server provides deterministic TLS traffic.
    """
    tmp = tempfile.TemporaryDirectory()
    key = os.path.join(tmp.name, "key.pem")
    cert = os.path.join(tmp.name, "cert.pem")
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
         "-keyout", key, "-out", cert, "-days", "1", "-subj", "/CN=127.0.0.1"],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    server = http.server.HTTPServer(("127.0.0.1", 0), _LocalHTTPSHandler)
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, tmp


async def _pump(stream, stop, title, callbacks=(), errors=None):
    stop_task = asyncio.create_task(stop.wait())
    try:
        while not stop.is_set() and not stream.at_eof():
            read_task = asyncio.create_task(stream.readline())
            done, pending = await asyncio.wait((stop_task, read_task), return_when=asyncio.FIRST_COMPLETED)
            if read_task not in done:
                read_task.cancel()
                break
            line = read_task.result().decode(errors="replace")
            print(f"{title}:", line, end="")
            for evt, sig in callbacks:
                if sig in line:
                    evt.set()
                    print("Callback triggered")
            if errors is not None and "[error]" in line:
                errors.append(f"{title}: printed an error line: {line.strip()}")
    finally:
        stop_task.cancel()


async def _wait_exit(proc, grace):
    if proc is None:
        return None
    try:
        return await asyncio.wait_for(proc.wait(), grace)
    except asyncio.TimeoutError:
        return None


async def _terminate(proc, name):
    if proc is None or proc.returncode is not None:
        return
    for sig, msg in ((signal.SIGINT, "did not exit after SIGINT; sending SIGKILL"),
                     (signal.SIGKILL, "still did not exit after SIGKILL")):
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            return
        try:
            await asyncio.wait_for(proc.wait(), CLEANUP_TIMEOUT)
            return
        except asyncio.TimeoutError:
            print(f"{name}: {msg}")


async def _run_example(executable, victim, expected, cli, syscall_trace, cwd, env, server_only=False) -> bool:
    server = agent = server_out = agent_out = tty_master = None
    early_errors: typing.List[str] = []
    should_exit = asyncio.Event()
    failed = None
    bashreadline = "readline" in executable
    spawn_env = dict(env, SPDLOG_LEVEL="debug")

    async def body():
        nonlocal server, agent, server_out, agent_out, tty_master
        if "{victim_pid}" in executable:
            # Hold the real victim before exec so the collector can target its PID.
            library = os.path.join(os.path.dirname(cli.split()[0]), "libbpftime-agent.so")
            command = "read -r ready && exec env " + shlex.join(["LD_PRELOAD=" + library] + victim.split())
            agent = await asyncio.create_subprocess_exec(
                "/bin/sh", "-c", command, cwd=cwd, env=spawn_env,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT)
            print(f"Collector target PID: {agent.pid}", flush=True)
        command = executable.format(victim_pid=agent.pid) if agent else executable
        server = await asyncio.create_subprocess_exec(
            *f"{cli} load {command}".split(),
            cwd=cwd, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        started, matched = asyncio.Event(), asyncio.Event()
        server_out = asyncio.create_task(
            _pump(server.stdout, should_exit, "SERVER", ((started, SERVER_START_SIGNAL), (matched, expected))))
        await asyncio.wait_for(started.wait(), SERVER_TIMEOUT)
        await asyncio.sleep(10)
        print("Server started!")

        agent_stdin = None
        if bashreadline:
            tty_master, agent_stdin = pty.openpty()
        agent_cmd = f"{cli} start " + (f"-s {victim}" if syscall_trace else victim)
        try:
            if agent is None:
                agent = await asyncio.create_subprocess_exec(
                    *agent_cmd.split(), cwd=cwd, stdin=agent_stdin, env=spawn_env,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            else:
                agent.stdin.write(b"go\n")
                await agent.stdin.drain()
                agent.stdin.close()
        finally:
            if agent_stdin is not None:
                os.close(agent_stdin)
        # bash echoes the typed line on its own output, so for bashreadline
        # (and --server-only callers) only the probe's report on the server side counts.
        agent_out = asyncio.create_task(
            _pump(agent.stdout, should_exit, "AGENT",
                  () if (bashreadline or server_only) else ((matched, expected),), early_errors))
        if bashreadline:
            async def type_lines():
                while not matched.is_set():
                    os.write(tty_master, READLINE_INPUT)
                    await asyncio.sleep(READLINE_RETYPE)
            await asyncio.wait_for(type_lines(), AGENT_TIMEOUT)
        else:
            await asyncio.wait_for(matched.wait(), AGENT_TIMEOUT)

    try:
        await asyncio.wait_for(body(), EXAMPLE_TIMEOUT)
    except Exception as ex:
        failed = repr(ex)
    finally:
        should_exit.set()
        if tty_master is not None:
            # Hanging up the terminal ends the interactive bash, which ignores SIGINT.
            os.close(tty_master)
        try:
            tasks = [t for t in (server_out, agent_out) if t is not None]
            for task, outcome in zip(tasks, await asyncio.gather(*tasks, return_exceptions=True)):
                if isinstance(outcome, BaseException) and failed is None:
                    failed = f"{task.get_name()}: {outcome!r}"
            if early_errors and failed is None:
                failed = early_errors[0]
            # Wait a bounded moment so a child dying right after printing the expected
            # output (see #342) has its returncode populated before we reap it.
            procs = (("SERVER", server), ("AGENT", agent))
            for (name, _), code in zip(procs, await asyncio.gather(*(_wait_exit(p, EXIT_GRACE) for _, p in procs))):
                if code not in (None, 0):
                    if failed is None:
                        failed = f"{name} exited with {code} before the expected output"
                    print(f"{name}: exited with {code}")
            await _terminate(agent, "AGENT")
            await _terminate(server, "SERVER")
        except Exception as ex:
            if failed is None:
                failed = repr(ex)
    if failed is not None:
        print(f"FAILED: {failed}")
        return False
    print("Test successfully")
    return True


def main() -> int:
    root = os.getcwd()
    privileged = os.environ.get("PRIVILEGED") == "true"
    home = os.path.expanduser("~")
    cli = f"{home}/.bpftime/bpftime -i {home}/.bpftime"
    env = dict(os.environ)
    for var in ("C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH"):
        env[var] = ":".join(INCLUDE + ([env[var]] if env.get(var) else []))

    built, results = set(), []
    for ex in EXAMPLES:
        if (ex.get("privileged") or ex["syscall_trace"]) and not privileged:
            continue
        name, path = ex["name"], ex["path"]
        print(f"::group::{name}", flush=True)
        start, ok = time.monotonic(), True
        if path not in built:
            ok = subprocess.run(["make", "-C", f"example/{path}", f"-j{min(os.cpu_count() or 1, 4)}"],
                                env=env).returncode == 0
            if ok:
                built.add(path)
        if ok:
            # Each example starts from no bpftime shared memory. Two runs
            # may race on the same segment, so a file that is already gone
            # is not a failure.
            for leftover in glob.glob("/dev/shm/bpftime*"):
                with contextlib.suppress(OSError):
                    os.remove(leftover)
            tls_server = tls_tmp = None
            victim = ex["victim"]
            if name == "sslsniff":
                tls_server, tls_tmp = local_https_server()
                victim = (
                    "/bin/wget --no-proxy --no-check-certificate -q -O /dev/null "
                    f"https://127.0.0.1:{tls_server.server_port}/")
            try:
                ok = asyncio.run(_run_example(
                    ex["executable"], victim, ex["expected"], cli, ex["syscall_trace"],
                    os.path.join(root, "example", path), {**env, **ex.get("env", {})},
                    server_only=ex.get("server_only", False)))
            finally:
                if tls_server is not None:
                    tls_server.shutdown()
                    tls_server.server_close()
                    tls_tmp.cleanup()
        elapsed = time.monotonic() - start
        print("::endgroup::", flush=True)
        if not ok:
            print(f"::error title=Example failed::{name}", flush=True)
        results.append((name, ok, elapsed))

    failed = [name for name, ok, _ in results if not ok]
    lines = ["| Example | Result | Seconds |", "| --- | --- | --- |"]
    lines += [f"| {n} | {'pass' if ok else 'FAIL'} | {s:.0f} |" for n, ok, s in results]
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failed:
        print("Failed examples: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
