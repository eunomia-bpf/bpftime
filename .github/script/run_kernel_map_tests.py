#!/usr/bin/env python3
"""Build Linux v6.6 LTS unmodified test_maps and run it on bpftime.

test_maps.c has no per-subtest CLI flag and aborts on the first failed assert
(such as kernel-only test_devmap), so this script generates the same
map_tests/tests.h header as the kernel Makefile plus a minimal per-subtest
dispatcher and runs each subtest in its own process under the syscall server.
Every (subtest, map_flags) row must appear in MANIFEST with an explicit status:
  - pass:           must pass (PR gate with --fast, zero regression)
  - xfail:          fixable userspace gap (flagged for promotion if it passes)
  - not_applicable: kernel-only networking map type (skipped in --fast)
"""
import argparse, contextlib, json, os, signal, subprocess, sys

# (subtest, takes (task, data) arguments) matching Linux v6.6 test_maps.c
STATIC_TESTS = [("test_hashmap", 1), ("test_hashmap_percpu", 1),
    ("test_hashmap_walk", 1), ("test_hashmap_zero_seed", 0),
    ("test_arraymap", 1), ("test_arraymap_percpu", 1),
    ("test_arraymap_percpu_many_keys", 0), ("test_devmap", 1),
    ("test_devmap_hash", 1), ("test_sockmap", 1), ("test_map_large", 0),
    ("test_map_parallel", 0), ("test_map_stress", 0), ("test_map_rdonly", 0),
    ("test_map_wronly", 0), ("test_reuseport_array", 0),
    ("test_queuemap", 1), ("test_stackmap", 1), ("test_map_in_map", 0)]
# Non-skeleton map_tests in Linux v6.6 (sk_storage/task_storage/percpu_stats
# require kernel-only program skeletons).
TRUNNER_FILES = ["array_map_batch_ops", "htab_map_batch_ops",
    "lpm_trie_map_batch_ops", "map_in_map_batch_ops"]
BPF_PROGS = ["test_map_in_map", "test_map_in_map_invalid"]
SKIP_EXIT_CODE = 77
VALID_STATUSES = {"pass", "xfail", "not_applicable"}


def _manifest(spec):
    return {(n, f): (st, reason)
            for n, (flags, st, reason) in spec.items() for f in flags}


# Complete per-subtest annotation for all 43 Linux v6.6 test_maps rows.
MANIFEST = _manifest({
    # pass (24 rows): enabled in --fast PR gate; any failure fails CI.
    "test_hashmap":                   ("01", "pass", "userspace hash map contract"),
    "test_hashmap_percpu":            ("01", "pass", "per-CPU hash map contract"),
    "test_hashmap_walk":              ("01", "pass", "hash map iteration order"),
    "test_hashmap_zero_seed":         ("01", "pass", "zero-seed hash keys"),
    "test_arraymap":                  ("01", "pass", "userspace array map contract"),
    "test_arraymap_percpu":           ("01", "pass", "per-CPU array map contract"),
    "test_arraymap_percpu_many_keys": ("01", "pass", "large-key per-CPU array map"),
    "test_map_rdonly":                ("01", "pass", "BPF_F_RDONLY_PROG enforcement"),
    "test_map_wronly":                ("01", "pass", "BPF_F_WRONLY_PROG enforcement"),
    "test_queuemap":                  ("01", "pass", "FIFO queue map contract"),
    "test_stackmap":                  ("01", "pass", "LIFO stack map contract"),
    "test_array_map_batch_ops":       ("0",  "pass", "BPF_MAP_*_BATCH on array map"),
    "test_htab_map_batch_ops":        ("0",  "pass", "BPF_MAP_*_BATCH on hash map"),
    # xfail (11 rows): known userspace gaps; auto-flagged if they start passing.
    "test_map_large":                 ("01", "xfail", "exceeds default 20 MB SHM segment"),
    "test_map_parallel":              ("01", "xfail", "fork/multi-process SHM contention in __run_parallel"),
    "test_map_stress":                ("01", "xfail", "fork/multi-process SHM contention in __run_parallel"),
    "test_map_in_map":                ("01", "xfail", "syscall-server accepts invalid map-in-map prog load"),
    "test_lpm_trie_map_batch_ops":    ("0",  "xfail", "LPM_TRIE BPF_MAP_LOOKUP_BATCH returns partial batch"),
    "test_map_in_map_batch_ops_array":("0",  "xfail", "bpf_map_get_fd_by_id on inner array map returns EPERM"),
    "test_map_in_map_batch_ops_hash": ("0",  "xfail", "bpf_map_get_fd_by_id on inner hash map returns EPERM"),
    # not_applicable (8 rows): kernel networking maps outside userspace bpftime.
    "test_devmap":                    ("01", "not_applicable", "kernel XDP BPF_MAP_TYPE_DEVMAP"),
    "test_devmap_hash":               ("01", "not_applicable", "kernel XDP BPF_MAP_TYPE_DEVMAP_HASH"),
    "test_sockmap":                   ("01", "not_applicable", "kernel socket BPF_MAP_TYPE_SOCKMAP (skips rc 77)"),
    "test_reuseport_array":           ("01", "not_applicable", "kernel BPF_MAP_TYPE_REUSEPORT_SOCKARRAY"),
})
EXPECTED_PASS = {k for k, (st, _) in MANIFEST.items() if st == "pass"}
STATUS_BY_RC = {0: "pass", SKIP_EXIT_CODE: "skip", -1: "timeout"}


def validate_manifest(known):
    known_set = set(known)
    bad_status = {k: st for k, (st, _) in MANIFEST.items() if st not in VALID_STATUSES}
    if bad_status:
        sys.exit("invalid manifest status: %s" % bad_status)
    if unannotated := sorted(known_set - set(MANIFEST)):
        sys.exit("unannotated kernel subtests (add to MANIFEST): %s" % unannotated)
    if stale := sorted(set(MANIFEST) - known_set):
        sys.exit("stale MANIFEST entries missing from kernel suite: %s" % stale)


def runner_c():
    dispatch = "".join("\tC%d(%s)\n" % (2 if takes else 0, n)
                       for n, takes in STATIC_TESTS)
    return """/* Generated by run_kernel_map_tests.py; do not edit. */
#define main bpftime_unused_test_maps_main
#include "test_maps.c"
#undef main
#define DEFINE_TEST(name) extern void test_##name(void);
#include <map_tests/tests.h>
#undef DEFINE_TEST
int main(int argc, char **argv)
{
	const char *name = argv[1];
	map_opts.map_flags = argc > 2 ? (unsigned int)strtoul(argv[2], NULL, 0) : 0;
	srand(time(NULL));
	libbpf_set_strict_mode(LIBBPF_STRICT_ALL);
#define C0(n) if (!strcmp(name, #n)) { n(); return skips ? %d : 0; }
#define C2(n) if (!strcmp(name, #n)) { n(0, NULL); return skips ? %d : 0; }
%s#define DEFINE_TEST(n) C0(test_##n)
#include <map_tests/tests.h>
#undef DEFINE_TEST
	fprintf(stderr, "unknown subtest %%s\\n", name);
	return 2;
}
""" % (SKIP_EXIT_CODE, SKIP_EXIT_CODE, dispatch)


def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        sys.exit("command failed: %s\n%s" % (" ".join(cmd), proc.stderr[-2000:]))
    return proc


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for arg in ("--kernel-src", "--libbpf", "--syscall-server", "--workdir"):
        p.add_argument(arg, required=True)
    p.add_argument("--clang", default="clang")
    p.add_argument("--fast", action="store_true", help="run only MANIFEST pass rows as the PR gate")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--output", default="kernel-map-tests.json")
    a = p.parse_args()

    ks = os.path.join(a.kernel_src, "tools/testing/selftests/bpf")
    tools = os.path.join(a.kernel_src, "tools")
    wd = os.path.abspath(a.workdir)
    os.makedirs(os.path.join(wd, "map_tests"), exist_ok=True)
    inc = ["-I", ks, "-I", os.path.join(tools, "lib"),
           "-I", os.path.join(tools, "include"), "-I",
           os.path.join(tools, "include/uapi"), "-I", a.libbpf,
           "-I", os.path.join(a.libbpf, "uapi"), "-I", wd]
    cflags = ["-g", "-O2", "-Wall"] + inc
    bpfflags = ["-g", "-O2", "--target=bpf", "-mcpu=v3", "-D__TARGET_ARCH_x86",
                "-I", os.path.join(tools, "include/uapi"), "-I",
                os.path.join(a.libbpf, "uapi"), "-I", a.libbpf]

    # Generate map_tests/tests.h with the kernel Makefile's own sed rule.
    srcs = [os.path.join(ks, "map_tests", f + ".c") for f in TRUNNER_FILES]
    out = run(["sed", "-n", "-E",
               r"s/^void (serial_)?test_([a-zA-Z0-9_]+)\((void)?\).*/DEFINE_TEST(\2)/p"]
              + srcs).stdout
    with open(os.path.join(wd, "map_tests/tests.h"), "w") as f:
        f.write("/* Generated header, do not edit */\n" + "".join(sorted(out.splitlines(True))))
    trunner = sorted(l[len("DEFINE_TEST("):-1] for l in out.split())

    all_rows = [(n, f) for n, _ in STATIC_TESTS for f in ("0", "1")] + \
               [("test_" + n, "0") for n in trunner]
    validate_manifest(all_rows)

    objs = []
    def cc(src, obj, flags=cflags):
        run([a.clang] + flags + ["-c", src, "-o", obj]); objs.append(obj)
    cc(os.path.join(ks, "testing_helpers.c"), os.path.join(wd, "testing_helpers.o"))
    for name in TRUNNER_FILES:
        cc(os.path.join(ks, "map_tests", name + ".c"), os.path.join(wd, name + ".test.o"))
    for prog in BPF_PROGS:
        run([a.clang] + bpfflags + ["-c", os.path.join(ks, "progs", prog + ".c"),
                                    "-o", os.path.join(wd, prog + ".bpf.o")])
    runner = os.path.join(wd, "runner.c")
    with open(runner, "w") as f:
        f.write(runner_c())
    cc(runner, os.path.join(wd, "runner.o"))
    binary = os.path.join(wd, "test_maps_runner")
    run([a.clang] + objs + [os.path.join(a.libbpf, "libbpf.a"),
        "-lelf", "-lz", "-lrt", "-lpthread", "-lm", "-o", binary])

    rows = sorted(EXPECTED_PASS) if a.fast else all_rows
    results = []
    for name, flags in rows:
        expected, reason = MANIFEST[(name, flags)]
        if expected == "not_applicable" and a.fast:
            continue
        shm = "bpftime_kernel_maps_%d_%d" % (os.getpid(), len(results))
        env = dict(os.environ, LD_PRELOAD=os.path.abspath(a.syscall_server),
                   BPFTIME_GLOBAL_SHM_NAME=shm, BPFTIME_LOG_OUTPUT=os.environ.get(
                       "BPFTIME_LOG_OUTPUT", "/dev/null"))
        proc = subprocess.Popen([binary, name, flags], cwd=wd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            out_s, err_s = proc.communicate(timeout=a.timeout)
            rc, detail = proc.returncode, (out_s + err_s).strip()
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            rc, detail = -1, "timeout after %ds" % a.timeout
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.remove("/dev/shm/" + shm)
        status = STATUS_BY_RC.get(rc, "fail")
        results.append({"subtest": name, "map_flags": flags, "status": status,
                        "expected": expected, "reason": reason, "rc": rc,
                        "detail": detail.splitlines()[-1][:160] if detail else ""})
        print("%-38s flags=%s expected=%-14s actual=%s" % (name, flags, expected, status),
              flush=True)

    with open(a.output, "w") as f:
        json.dump(results, f, indent=1)
    totals = {s: sum(r["status"] == s for r in results) for s in {r["status"] for r in results}}
    by_key = {(r["subtest"], r["map_flags"]): r for r in results}
    regressions = [by_key[k] for k in sorted(EXPECTED_PASS) if by_key[k]["status"] != "pass"]
    promoted = [] if a.fast else [r for r in results if r["status"] == "pass"
                                  and r["expected"] != "pass"]
    lines = ["### Kernel v6.6 test_maps selftests on bpftime (%s)" % (
                 "fast PR gate" if a.fast else "full discovery"), "",
             "| status | subtests |", "| --- | ---: |"]
    lines += ["| %s | %d |" % kv for kv in sorted(totals.items())]
    if regressions:
        lines += ["", "#### Regressions in manifest `pass` entries", "",
                  "| subtest | flags | actual | detail |", "| --- | --- | --- | --- |"]
        lines += ["| %s | %s | %s | %s |" % (r["subtest"], r["map_flags"], r["status"], r["detail"])
                  for r in regressions]
    if promoted:
        lines += ["", "#### Newly passing promotion candidates (upgrade to `pass` in MANIFEST)", "",
                  "| subtest | flags | previous | reason |", "| --- | --- | --- | --- |"]
        lines += ["| %s | %s | %s | %s |" % (r["subtest"], r["map_flags"], r["expected"], r["reason"])
                  for r in promoted]
    non_pass = [r for r in results if r["status"] != "pass"]
    if non_pass:
        lines += ["", "<details><summary>Non-passing subtests (all explicitly annotated)</summary>", "",
                  "| subtest | flags | actual | manifest | reason | detail |",
                  "| --- | --- | --- | --- | --- | --- |"]
        lines += ["| %s | %s | %s | %s | %s | %s |" % (
            r["subtest"], r["map_flags"], r["status"], r["expected"], r["reason"], r["detail"])
            for r in non_pass]
        lines += ["", "</details>"]
    text = "\n".join(lines) + "\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text)
    if promoted:
        print("::warning title=kernel test_maps promotion candidates::%s" %
              ", ".join("%s(flags=%s)" % (r["subtest"], r["map_flags"]) for r in promoted))
    if regressions:
        print("::error title=kernel test_maps regression::%d pass row(s) regressed: %s" % (
            len(regressions), ", ".join("%s(flags=%s:%s)" % (
                r["subtest"], r["map_flags"], r["status"]) for r in regressions)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
