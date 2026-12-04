"""Real syscall-loader -> CLI sampler -> new target thread, with clock controls."""
import ctypes, errno, json, os, pathlib, re, struct, subprocess, sys, tempfile, time, uuid
cli, server, helper = map(pathlib.Path, sys.argv[1:4])
# CTest supplies the compile-time log level; direct Debug runs keep the check.
trace_enabled = len(sys.argv) < 5 or sys.argv[4] in ("SPDLOG_LEVEL_TRACE", "0")
# A valid native per-task clock establishes whether this host admits perf.
a = bytearray(128)
struct.pack_into("IIQQQQQ", a, 0, 1, 128, 0, 0, 0, 0, (1 << 5) | (1 << 6))
libc = ctypes.CDLL(None, use_errno=True)
buf = (ctypes.c_char * len(a)).from_buffer(a)
fd = libc.syscall(298, ctypes.byref(buf), 0, -1, -1, 8)
if fd < 0:
    if ctypes.get_errno() in (errno.EPERM, errno.EACCES, errno.ENOSYS):
        print("native software perf unavailable")
        sys.exit(77)
    raise OSError(ctypes.get_errno(), "native perf preflight")
os.close(fd)
root = pathlib.Path(tempfile.mkdtemp(prefix="software-perf-", dir=os.getcwd()))
base = dict(os.environ)
base.pop("LD_PRELOAD", None)
base["BPFTIME_SHM_MEMORY_MB"] = "16"
cpus = sorted(os.sched_getaffinity(0))[:2]

def wait_for(test, message):
    deadline = time.monotonic() + 6
    while not test():
        if time.monotonic() > deadline:
            raise AssertionError(message)
        time.sleep(.01)

def read_sample(path):
    try:
        data = path.read_bytes()
        if len(data) == 136:
            value = struct.unpack("17Q", data)
            with (path.parent / "observations.jsonl").open("a") as out:
                out.write(json.dumps({"time_ns": time.monotonic_ns(), "sample": value}) + "\n")
            return value
    except FileNotFoundError:
        pass
    return (0,) * 17

for frequency in (1, 0, 2):
    mapping_only = frequency == 2
    run = root / ({1: "frequency", 0: "period", 2: "mapping-only"}[frequency])
    run.mkdir()
    env = dict(base, BPFTIME_GLOBAL_SHM_NAME="sampler_test_" + uuid.uuid4().hex)
    loader = workload = None
    streams = []
    try:
        log = open(run / "loader.log", "w"); streams.append(log)
        loader = subprocess.Popen([helper, "loader", run, str(frequency)], env=dict(env, LD_PRELOAD=str(server), BPFTIME_GO_SECCOMP="1"), stdout=log, stderr=subprocess.STDOUT, preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        wait_for(lambda: (run / "ready").exists() or loader.poll() is not None, "loader readiness")
        assert loader.poll() is None, "loader failed"
        log = open(run / "workload.log", "w"); streams.append(log)
        workload = subprocess.Popen([cli, "start", "--sample", helper, "workload"], env=dict(env, SPDLOG_LEVEL="trace"), stdout=log, stderr=subprocess.STDOUT, preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        if mapping_only:
            wait_for(lambda: read_sample(run / "sample")[14] >= 1, "native mapping events")
        else:
            wait_for(lambda: read_sample(run / "sample")[0] >= 3, "native BPF samples")
        (run / "disable").touch()
        wait_for(lambda: (run / "disabled").exists(), "disable acknowledgement")
        time.sleep(.08)
        frozen = read_sample(run / "sample")[0]
        time.sleep(.12)
        observed = read_sample(run / "sample")[0]
        assert observed == frozen, f"disabled clock count changed: {frozen} -> {observed}"
        (run / "disable").unlink()
        (run / "enable").touch()
        wait_for(lambda: (run / "enabled").exists(), "enable acknowledgement")
        if not mapping_only:
            wait_for(lambda: read_sample(run / "sample")[0] > frozen + 2, "resumed clock")
        if not mapping_only and len(cpus) == 2 and max(cpus) < 64:
            mask = sum(1 << c for c in cpus)
            wait_for(lambda: read_sample(run / "sample")[13] & mask == mask, "thread CPU migration")
        (run / "close").touch()
        wait_for(lambda: (run / "closed").exists(), "event close")
        time.sleep(.08)
        closed = read_sample(run / "sample")[0]
        time.sleep(.12)
        assert read_sample(run / "sample")[0] == closed, "closed event emitted samples"
        assert workload.wait(timeout=5) == 7, "target exit status propagation"
        value = read_sample(run / "sample")
        identities = [tuple(map(int, line.replace("pid=", "").replace("tid=", "").split())) for line in (run / "workload.log").read_text().splitlines() if line.startswith("pid=")]
        assert value[14] >= 1 and value[15] in {pid for pid, tid in identities}, "target executable MMAP2 record"
        if not mapping_only:
            if trace_enabled:
                diagnostics = [tuple(map(int, row)) for row in re.findall(
                    r"software sample pid=(\d+) tid=(\d+) monotonic_ns=(\d+) native_cpu=(\d+) ip=(\d+)",
                    (run / "workload.log").read_text())]
                assert (value[1] >> 32, value[1] & 0xffffffff, value[2], value[3]) in [
                    (row[0], row[1], row[2], row[4]) for row in diagnostics], "native diagnostic matches BPF identity/time/IP"
            assert value[16] == 0x5a5a, "BPF local-call result"
            assert (value[1] >> 32, value[1] & 0xffffffff) in identities, "sample target identity"
            assert value[2] and value[3] and value[4] and value[5], "sample registers/time/period"
            assert value[6] == 0 and value[7] >= 8 and any(0 < pc < (1 << 63) for pc in value[9:13]), "captured stack read/callchain"
            if not frequency:
                assert value[5] == 10000000, "requested period"
        (run / "decoded.json").write_text(json.dumps({"samples": value[0], "pid": value[1] >> 32, "tid": value[1] & 0xffffffff, "period": value[5], "cpu_mask": value[13], "stack_bytes": value[7], "mappings": value[14], "mapping_pid": value[15], "local_call": value[16]}, indent=2))
        print(run, "PASS", flush=True)
    finally:
        (run / "done").touch()
        for process in (workload, loader):
            if process is not None:
                try: process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait()
        for stream in streams: stream.close()
        segment = pathlib.Path("/dev/shm") / env["BPFTIME_GLOBAL_SHM_NAME"]
        if segment.exists(): segment.unlink()
