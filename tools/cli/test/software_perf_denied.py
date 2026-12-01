"""A denied native perf open releases the workload and preserves its status."""
import ctypes, errno, os, pathlib, subprocess, sys, tempfile, time, uuid

cli, server, helper = map(pathlib.Path, sys.argv[1:4])
root = pathlib.Path(tempfile.mkdtemp(prefix="software-perf-denied-", dir=os.getcwd()))
base = dict(os.environ)
base.pop("LD_PRELOAD", None)
cpus = sorted(os.sched_getaffinity(0))[:2]

class Filter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte),
                ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]

class Program(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("filters", ctypes.POINTER(Filter))]

def deny_perf(error):
    os.sched_setaffinity(0, cpus)
    # This x86-64 fixture restricts only perf_event_open in the CLI and child.
    rules = (Filter * 4)(Filter(0x20, 0, 0, 0), Filter(0x15, 0, 1, 298),
                         Filter(0x06, 0, 0, 0x50000 | error),
                         Filter(0x06, 0, 0, 0x7fff0000))
    program = Program(len(rules), rules)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(program), 0, 0):
        raise OSError(ctypes.get_errno(), "install perf denial")

for error in (errno.EPERM, errno.EACCES):
    run = root / str(error)
    run.mkdir()
    env = dict(base, BPFTIME_SHM_MEMORY_MB="16",
               BPFTIME_GLOBAL_SHM_NAME="sampler_denied_" + uuid.uuid4().hex)
    with (run / "loader.log").open("w") as log:
        loader = subprocess.Popen([helper, "loader", run, "2"],
            env=dict(env, LD_PRELOAD=str(server), BPFTIME_GO_SECCOMP="1"),
            stdout=log, stderr=subprocess.STDOUT,
            preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        try:
            deadline = time.monotonic() + 6
            while not (run / "ready").exists() and loader.poll() is None and time.monotonic() < deadline:
                time.sleep(.01)
            assert (run / "ready").exists() and loader.poll() is None, "loader readiness"
            result = subprocess.run([cli, "start", "--sample", helper, "workload"],
                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=8, preexec_fn=lambda: deny_perf(error))
            (run / "workload.log").write_text(result.stdout)
            assert result.returncode == 7, "released workload exit status"
            assert "perf_event_open" in result.stdout and os.strerror(error) in result.stdout, result.stdout
            assert "Docker" in result.stdout and "seccomp" in result.stdout, result.stdout
            ids = [int(line.split()[0][4:]) for line in result.stdout.splitlines() if line.startswith("pid=")]
            assert ids and all(not pathlib.Path(f"/proc/{pid}").exists() for pid in ids), "completed workload"
            print(run, "PASS", flush=True)
        finally:
            (run / "done").touch()
            try:
                loader.wait(timeout=3)
            except subprocess.TimeoutExpired:
                loader.kill(); loader.wait()
            segment = pathlib.Path("/dev/shm") / env["BPFTIME_GLOBAL_SHM_NAME"]
            if segment.exists(): segment.unlink()
