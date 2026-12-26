#!/usr/bin/env python3
"""Run unmodified Linux v6.6 LTS BPF selftests (test_progs, test_maps, bench) on bpftime.

All kernel artifacts are built via the native Linux tools/testing/selftests/bpf
Makefile. test_progs (with upstream test_loader.c) and bench execute unmodified;
test_maps links a minimal per-subtest dispatcher against Makefile-built
map_tests/*.test.o because upstream test_maps.c aborts on the first failure.
"""
import argparse, collections, contextlib, json, os, signal, subprocess, sys, tempfile, time

def _group(specs):
    return {n: val for val, names in specs for n in names.split()}

# 1. Linux v6.6 test_progs manifest (all 74 verifier_* + 25 userspace prog_tests)
TEST_PROGS_MANIFEST = _group([
    (("pass", "unmodified test_progs/test_loader passes on bpftime"), """
        verifier_bounds_deduction_non_const verifier_bswap verifier_div0
        verifier_div_overflow verifier_gotol verifier_ldsx verifier_masking
        verifier_runtime_jit verifier_sdiv verifier_subreg
        verifier_value_adj_spill"""),
    (("xfail", "positive subtests pass; __failure subtests need userspace verifier"), """
        verifier_and verifier_basic_stack verifier_bounds_deduction
        verifier_bounds_mix_sign_unsign verifier_cgroup_inv_retcode
        verifier_cgroup_skb verifier_const_or verifier_ctx_sk_msg
        verifier_helper_value_access verifier_iterating_callbacks verifier_leak_ptr verifier_loops1
        verifier_map_in_map verifier_map_ptr_mixing verifier_meta_access
        verifier_netfilter_retcode verifier_regalloc verifier_reg_equal
        verifier_search_pruning verifier_stack_ptr verifier_value
        verifier_movsx verifier_value_ptr_arith verifier_var_off verifier_xadd
        verifier_xdp_direct_packet_access"""),
    (("xfail", "__failure load-rejection suite requires userspace verifier"), """
        verifier_cfg verifier_direct_stack_access_wraparound
        verifier_helper_restricted verifier_map_ret_val
        verifier_prevent_map_lookup verifier_raw_tp_writable verifier_uninit
        verifier_unpriv_perf verifier_value_illegal_alu verifier_log"""),
    (("xfail", "userspace runtime/prog_test_run/JIT gap tracked for promotion"), """
        verifier_array_access verifier_bounds verifier_bpf_get_stack
        verifier_btf_ctx_access verifier_ctx verifier_direct_packet_access
        verifier_helper_access_var_len verifier_helper_packet_access
        verifier_int_ptr verifier_jeq_infer_not_null verifier_map_ptr
        verifier_raw_stack verifier_ref_tracking verifier_ringbuf
        verifier_scalar_ids verifier_spill_fill verifier_spin_lock
        verifier_subprog_precision verifier_typedef verifier_unpriv
        verifier_value_or_null"""),
    (("not_applicable", "kernel-only networking/cgroup/LSM verifier context"), """
        verifier_cgroup_storage verifier_d_path verifier_ld_ind
        verifier_lwt verifier_netfilter_ctx verifier_sock verifier_xdp"""),
    (("xfail", "userspace-relevant prog_test tracked for discovery/promotion"), """
        atomics bloom_filter_map global_data global_data_init hash_large_key
        inner_array_lookup linked_maps map_init map_lookup_percpu_elem map_ops
        mmap pinning prog_run_opts queue_stack_map rdonly_maps ringbuf
        ringbuf_multi skeleton subprogs subskeleton tailcalls uprobe_autoattach
        uprobe_multi_test user_ringbuf varlen"""),
])

# 2. Linux v6.6 bench manifest (all 40 `bench -l` benchmarks)
BENCH_MANIFEST = _group([
    (("pass", "baseline", "userspace counter/call baseline"),
     "count-global count-local trig-uprobe-base"),
    (("pass", "uprobe", "bpftime uprobe/uretprobe (unmodified upstream bench)"),
     "trig-uprobe-with-nop trig-uretprobe-with-nop trig-uprobe-without-nop trig-uretprobe-without-nop"),
    (("blocked", "syscall", "self-process syscall() interposition order"),
     "strncmp-no-helper strncmp-helper"),
    (("blocked", "fentry", "uses fentry/sys_getpgid trigger"), """
        rb-libbpf rb-custom pb-libbpf pb-custom bloom-lookup bloom-update
        bloom-false-positive hashmap-without-bloom hashmap-with-bloom bpf-loop
        bpf-hashmap-full-update bpf-hashmap-lookup htab-mem"""),
    (("not_applicable", "kernel", "kernel-only VFS/kprobe/fentry/tracepoint/task-storage"), """
        rename-base rename-kprobe rename-kretprobe rename-rawtp rename-fentry rename-fexit
        trig-base trig-tp trig-rawtp trig-kprobe trig-fentry trig-fentry-sleep trig-fmodret
        local-storage-cache-seq-get local-storage-cache-int-get
        local-storage-cache-hashmap-control local-storage-tasks-trace local-storage-create"""),
])

# 3. Linux v6.6 test_maps manifest (all 46 (subtest, map_flags) rows)
STATIC_MAP_TESTS = [
    ("test_hashmap", 1), ("test_hashmap_percpu", 1), ("test_hashmap_walk", 1),
    ("test_hashmap_zero_seed", 0), ("test_arraymap", 1), ("test_arraymap_percpu", 1),
    ("test_arraymap_percpu_many_keys", 0), ("test_devmap", 1), ("test_devmap_hash", 1),
    ("test_sockmap", 1), ("test_map_large", 0), ("test_map_parallel", 0),
    ("test_map_stress", 0), ("test_map_rdonly", 0), ("test_map_wronly", 0),
    ("test_reuseport_array", 0), ("test_queuemap", 1), ("test_stackmap", 1),
    ("test_map_in_map", 0),
]
MAP_MANIFEST = {(n, f): (st, r) for (fs, st, r), names in [
    (("01", "pass", "userspace map contract"), """
        test_hashmap test_hashmap_percpu test_hashmap_walk test_hashmap_zero_seed
        test_arraymap test_arraymap_percpu test_arraymap_percpu_many_keys
        test_map_rdonly test_map_wronly test_queuemap test_stackmap"""),
    (("0",  "pass", "BPF_MAP_*_BATCH on array/hash map"),
     "test_array_map_batch_ops test_htab_map_batch_ops"),
    (("01", "xfail", "SHM size / fork contention / map-in-map verifier gap"),
     "test_map_large test_map_parallel test_map_stress test_map_in_map"),
    (("0",  "xfail", "LPM_TRIE batch lookup / inner map bpf_map_get_fd_by_id EPERM"),
     "test_lpm_trie_map_batch_ops test_map_in_map_batch_ops_array test_map_in_map_batch_ops_hash"),
    (("01", "not_applicable", "kernel networking map"),
     "test_devmap test_devmap_hash test_sockmap test_reuseport_array"),
    (("0",  "not_applicable", "kernel socket/task/percpu-stats skeleton map test"),
     "test_map_percpu_stats test_sk_storage_map test_task_storage_map_stress_lookup"),
] for n in names.split() for f in fs}


def run_cmd(cmd, cwd=None, env=None, timeout=30):
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return -1, "", f"timeout after {timeout}s"


def rm_quiet(*paths):
    for p in paths:
        # Files created under sudo -n belong to root; ignore PermissionError too.
        with contextlib.suppress(OSError):
            os.remove(p)


def btf_env():
    # Upstream skeletons need kernel symbols missing from bpftime's built-in BTF.
    path = os.environ.get("BPFTIME_BTF_PATH")
    if path is None:
        path = "/sys/kernel/btf/vmlinux"
        if not os.path.exists(path):
            return {}
    return {"BPFTIME_BTF_PATH": path}


def run_test_progs(a, ks):
    tp = a.test_progs_bin or os.path.join(ks, "test_progs")
    known = [l.strip() for l in subprocess.check_output([tp, "--list"], text=True).splitlines() if l.strip()]
    verif_missing = sorted(n for n in known if n.startswith("verifier_") and n not in TEST_PROGS_MANIFEST)
    if verif_missing:
        sys.exit(f"unannotated verifier_* suites in test_progs: {verif_missing}")
    if any(not n.startswith("verifier_") for n in known):
        if stale := sorted(set(TEST_PROGS_MANIFEST) - set(known)):
            sys.exit(f"stale TEST_PROGS_MANIFEST entries: {stale}")

    # AppArmor can allow unshare but deny the mount namespace restore in test_progs.
    probe = ["python3", "-c", (
        'import ctypes, os; fd = os.open("/proc/self/ns/mnt", os.O_RDONLY); '
        'raise SystemExit(0 if ctypes.CDLL(None).setns(fd, 0x20000) == 0 else 1)'
    )]
    if os.geteuid() == 0:
        candidates = [["env"], ["unshare", "-Urnm", "env"]]
    else:
        candidates = [["unshare", "-Urnm", "env"], ["sudo", "-n", "env"], ["env"]]
    for prefix in candidates:
        with contextlib.suppress(OSError):
            if subprocess.run(prefix + probe, capture_output=True).returncode == 0:
                break
    else:
        prefix = ["env"]
    prefix.extend(f"{key}={value}" for key, value in btf_env().items())
    ss = os.path.abspath(a.syscall_server)
    targets = [n for n in known if n in TEST_PROGS_MANIFEST and (
        TEST_PROGS_MANIFEST[n][0] == "pass" if a.fast else TEST_PROGS_MANIFEST[n][0] != "not_applicable")]
    rows, regs, proms = [], [], []
    for i, name in enumerate(targets):
        exp, reason = TEST_PROGS_MANIFEST[name]
        shm = f"bpftime_tp_{os.getpid()}_{i}"
        jpath = os.path.join(tempfile.gettempdir(), f"{shm}.json")
        rm_quiet(jpath, "/dev/shm/" + shm)
        rc, out, err = run_cmd(prefix + [
            f"LD_PRELOAD={ss}", f"BPFTIME_GLOBAL_SHM_NAME={shm}",
            f"BPFTIME_LOG_OUTPUT={os.environ.get('BPFTIME_LOG_OUTPUT', '/dev/null')}",
            # test_loader runs the "<desc> @unpriv" variants only where the host
            # allows unprivileged BPF, and they expect the kernel's unprivileged
            # verifier checks; skip them so results do not depend on the runner.
            tp, "-a", name, "-d", "*/*@unpriv", "--json-summary", jpath], cwd=ks, timeout=a.timeout)
        raw = open(jpath).read().strip() if os.path.exists(jpath) else ""
        rm_quiet(jpath, "/dev/shm/" + shm)
        data = json.loads(raw) if raw else {}
        ok = rc == 0 and data.get("failed", 1) == 0 and data.get("success", 0) >= 1
        st = "pass" if ok else ("timeout" if rc == -1 else "fail")
        row = {"suite": name, "expected": exp, "actual": st, "rc": rc,
               "subtests_ok": data.get("success_subtest", 0), "skipped": data.get("skipped", 0),
               "failed": data.get("failed", 0), "reason": reason}
        rows.append(row)
        print(f"[test_progs] {name:38s} expected={exp:6s} actual={st:7s} subtests_ok={row['subtests_ok']}", flush=True)
        if exp == "pass" and not ok:
            regs.append(row)
            tail = "\n".join(s for s in (err, out) if s).splitlines()[-20:]
            if tail:
                print("\n".join(tail)[-4000:], flush=True)
        elif not a.fast and exp != "pass" and ok:
            proms.append(row)
    mc = collections.Counter(TEST_PROGS_MANIFEST.get(n, ("not_applicable", ""))[0] for n in known)
    md = ["### Linux v6.6 `test_progs` + `test_loader` on bpftime",
          f"- Discovered `{len(known)}` suites via `./test_progs --list`; manifest: `{dict(sorted(mc.items()))}`",
          f"- Executed `{len(rows)}` suites (`{sum(r['actual'] == 'pass' for r in rows)}` passed, "
          f"`{sum(r['subtests_ok'] for r in rows if r['actual'] == 'pass')}` passing subtests)"]
    return {"manifest_counts": dict(mc), "results": rows}, regs, proms, md


def parse_bench_hits(out):
    for line in reversed(out.splitlines()):
        if line.startswith("Summary:"):
            parts = line.split()
            if "hits" in parts and (i := parts.index("hits") + 1) < len(parts):
                return float(parts[i])
    return None


def attach_agent(pid, agent_path, shm, deadline):
    agent_dir = os.path.dirname(os.path.abspath(agent_path))
    cli = os.path.join(agent_dir, "bpftime")
    env = dict(os.environ, BPFTIME_GLOBAL_SHM_NAME=shm, BPFTIME_LOG_OUTPUT="console")
    # Wait for syscall-server to publish the session SHM before injecting.
    while not os.path.exists("/dev/shm/" + shm) and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.6)
    rem = max(deadline - time.monotonic(), 2.0)
    rc, out, err = run_cmd([cli, "-i", agent_dir, "attach", str(pid)], env=env, timeout=rem)
    return rc == 0, (out + "\n" + err).strip()


def run_bench_one(bench, name, mode, a, kernel=False):
    cpu = str(min(os.sched_getaffinity(0)) if os.sched_getaffinity(0) else 0)
    cmd = (["sudo", "-n"] if kernel and os.geteuid() != 0 else []) + [
        bench, f"--prod-affinity={cpu}", f"--cons-affinity={cpu}",
        "-w", str(a.warmup), "-d", str(a.duration), name]
    shm = f"bpftime_kbench_{os.getpid()}_{name}"
    env = dict(os.environ)
    if not kernel:
        env.update(btf_env())
        log_path = os.path.join(tempfile.gettempdir(), f"{shm}.log") if mode == "uprobe" else os.environ.get("BPFTIME_LOG_OUTPUT", "/dev/null")
        if mode == "uprobe":
            rm_quiet(log_path)
        env.update(LD_PRELOAD=os.path.abspath(a.syscall_server), BPFTIME_GLOBAL_SHM_NAME=shm,
                   BPFTIME_LOG_OUTPUT=log_path)
    rm_quiet("/dev/shm/" + shm)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    refreshed, attach_log = None, ""
    try:
        if not kernel and mode == "uprobe":
            refreshed, attach_log = attach_agent(proc.pid, a.agent, shm, time.monotonic() + max(a.warmup + a.duration, 5))
        out, err = proc.communicate(timeout=a.warmup + a.duration + 30)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill(); out, err = proc.communicate(); rc = -1
    finally:
        rm_quiet("/dev/shm/" + shm)
    hits = parse_bench_hits(out + "\n" + err)
    result = {"rc": rc, "hits_m_per_s": hits, "ok": rc == 0 and hits is not None and hits > 0.0}
    if refreshed is not None:
        result["refresh_ok"] = refreshed
        result["ok"] &= refreshed
    if not result["ok"]:
        extra = []
        if attach_log:
            extra.append("[attach] " + attach_log[-1000:])
        lp = os.path.join(tempfile.gettempdir(), f"{shm}.log")
        if mode == "uprobe" and os.path.exists(lp):
            extra.append("[bpftime.log] " + open(lp, errors="replace").read()[-1500:])
        result["stderr_tail"] = "\n".join(err.splitlines()[-20:] + extra)
    if mode == "uprobe":
        rm_quiet(os.path.join(tempfile.gettempdir(), f"{shm}.log"))
    return result


def run_bench(a, ks):
    bench = a.bench_bin or os.path.join(ks, "bench")
    known = [l[2:].strip() for l in subprocess.check_output([bench, "-l"], text=True).splitlines() if l.startswith("- ")]
    if diff := sorted(set(known) - set(BENCH_MANIFEST)):
        sys.exit(f"unannotated kernel benchmarks: {diff}")
    if stale := sorted(set(BENCH_MANIFEST) - set(known)):
        sys.exit(f"stale BENCH_MANIFEST entries: {stale}")
    rows, regs = [], []
    for name in [n for n in known if BENCH_MANIFEST[n][0] == "pass"]:
        _, mode, reason = BENCH_MANIFEST[name]
        bt = run_bench_one(bench, name, mode, a, kernel=False)
        kn = run_bench_one(bench, name, mode, a, kernel=True) if a.compare_kernel else None
        rows.append({"benchmark": name, "mode": mode, "reason": reason, "bpftime": bt,
                     **({"kernel": kn} if kn is not None else {})})
        if not bt["ok"]:
            regs.append({"suite": name, "rc": bt["rc"]})
        fmt = lambda r: f"{r['hits_m_per_s']:.3f} M/s" if r and r["hits_m_per_s"] is not None else "FAIL"
        print(f"[bench]      {name:30s} bpftime={fmt(bt)}" + (f"  kernel={fmt(kn)}" if kn else ""), flush=True)
        if not bt["ok"]:
            print(f"[bench]      {name} rc={bt['rc']}", flush=True)
            if bt.get("stderr_tail"):
                print(bt["stderr_tail"], flush=True)
    mc = collections.Counter(st for st, _, _ in BENCH_MANIFEST.values())
    hdr = "| benchmark | bpftime (M/s) | host kernel (M/s) | status |" if a.compare_kernel else "| benchmark | bpftime (M/s) | status |"
    sep = "| --- | ---: | ---: | --- |" if a.compare_kernel else "| --- | ---: | --- |"
    md = ["### Linux v6.6 `bench` on bpftime", f"- Manifest (40 benchmarks): `{dict(sorted(mc.items()))}`", "", hdr, sep]
    for r in rows:
        bh = f"{r['bpftime']['hits_m_per_s']:.3f}" if r["bpftime"]["hits_m_per_s"] is not None else "-"
        st = "pass" if r["bpftime"]["ok"] else "fail"
        kh = f"{r['kernel']['hits_m_per_s']:.3f}" if r.get("kernel") and r["kernel"]["hits_m_per_s"] is not None else "-"
        md.append(f"| `{r['benchmark']}` | {bh} | {kh} | {st} |" if a.compare_kernel else f"| `{r['benchmark']}` | {bh} | {st} |")
    return {"manifest_counts": dict(mc), "results": rows}, regs, [], md


def build_map_dispatcher(ks, bin_path):
    dispatch = "".join(f"\tC{2 if t else 0}({n})\n" for n, t in STATIC_MAP_TESTS)
    src = (f'#define main bpftime_unused_test_maps_main\n#include "test_maps.c"\n#undef main\n'
           f'int main(int argc, char **argv) {{\n\tif (argc < 2) return 2;\n\tconst char *n = argv[1];\n'
           f'\tmap_opts.map_flags = argc > 2 ? (unsigned int)strtoul(argv[2], NULL, 0) : 0;\n'
           f'\tsrand(time(NULL)); libbpf_set_strict_mode(LIBBPF_STRICT_ALL);\n'
           f'#define C0(x) if (!strcmp(n, #x)) {{ x(); return 0; }}\n'
           f'#define C2(x) if (!strcmp(n, #x)) {{ x(0, NULL); return 0; }}\n{dispatch}'
           f'#define DEFINE_TEST(x) C0(test_##x)\n#include <map_tests/tests.h>\n#undef DEFINE_TEST\n\treturn 2;\n}}\n')
    linux = os.path.abspath(os.path.join(ks, "../../../.."))
    with tempfile.TemporaryDirectory(prefix="bpftime_maps_") as wd:
        c_path = os.path.join(wd, "dispatch.c")
        with open(c_path, "w") as f:
            f.write(src)
        map_objs = sorted(os.path.join(ks, f[:-2] + ".test.o")
                          for f in os.listdir(os.path.join(ks, "map_tests")) if f.endswith(".c"))
        rc, _, err = run_cmd([
            "gcc", "-O2", "-Wno-unused-function",
            f"-I{ks}", f"-I{ks}/tools/include", f"-I{linux}/tools/lib",
            f"-I{linux}/tools/include", f"-I{linux}/tools/include/uapi", f"-I{linux}/tools/testing/selftests",
            c_path, os.path.join(ks, "testing_helpers.o"), *map_objs,
            os.path.join(ks, "tools", "build", "libbpf", "libbpf.a"),
            "-lelf", "-lz", "-lrt", "-lpthread", "-lm", "-o", bin_path], cwd=ks, timeout=60)
        if rc != 0:
            sys.exit(f"failed to link test_maps dispatcher:\n{err[-2000:]}")


def run_test_maps(a, ks):
    with open(os.path.join(ks, "map_tests", "tests.h")) as f:
        hdr = f.read().splitlines()
    trunners = ["test_" + l[12:-1] for l in hdr if l.startswith("DEFINE_TEST(") and l.endswith(")")]
    all_rows = [(n, f) for n, _ in STATIC_MAP_TESTS for f in ("0", "1")] + [(n, "0") for n in trunners]
    if diff := sorted(set(all_rows) - set(MAP_MANIFEST)):
        sys.exit(f"unannotated test_maps rows: {diff}")
    if stale := sorted(set(MAP_MANIFEST) - set(all_rows)):
        sys.exit(f"stale MAP_MANIFEST rows: {stale}")

    # The release includes the dispatcher. Keep local kernel builds usable too.
    with tempfile.TemporaryDirectory(prefix="bpftime_maps_") as wd:
        bin_path = os.path.join(ks, "test_maps_dispatch")
        if not os.path.isfile(bin_path):
            bin_path = os.path.join(wd, "test_maps_dispatch")
            build_map_dispatcher(ks, bin_path)
        ss = os.path.abspath(a.syscall_server)
        targets = [r for r in all_rows if (MAP_MANIFEST[r][0] == "pass" if a.fast else MAP_MANIFEST[r][0] != "not_applicable")]
        rows, regs, proms = [], [], []
        for i, (name, flags) in enumerate(targets):
            exp, reason = MAP_MANIFEST[(name, flags)]
            shm = f"bpftime_maps_{os.getpid()}_{i}"
            env = dict(os.environ, LD_PRELOAD=ss, BPFTIME_GLOBAL_SHM_NAME=shm,
                       BPFTIME_LOG_OUTPUT=os.environ.get("BPFTIME_LOG_OUTPUT", "/dev/null"))
            rc, _, _ = run_cmd([bin_path, name, flags], cwd=ks, env=env, timeout=a.timeout)
            rm_quiet("/dev/shm/" + shm)
            st = {0: "pass", 77: "skip", -1: "timeout"}.get(rc, "fail")
            rows.append({"subtest": name, "map_flags": flags, "expected": exp, "actual": st, "rc": rc, "reason": reason})
            print(f"[test_maps]  {name:34s} flags={flags} expected={exp:6s} actual={st}", flush=True)
            if exp == "pass" and st != "pass":
                regs.append({"suite": f"{name}(flags={flags})", "rc": rc})
            elif not a.fast and exp != "pass" and st == "pass":
                proms.append({"suite": f"{name}(flags={flags})"})
    mc = collections.Counter(st for st, _ in MAP_MANIFEST.values())
    md = ["### Linux v6.6 `test_maps` on bpftime",
          f"- Manifest ({len(all_rows)} rows): `{dict(sorted(mc.items()))}`",
          f"- Executed `{len(rows)}` rows (`{sum(r['actual'] == 'pass' for r in rows)}` passed)"]
    return {"manifest_counts": dict(mc), "results": rows}, regs, proms, md


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("--kernel-src", "--syscall-server", "--agent"):
        p.add_argument(arg, required=True)
    p.add_argument("--suite", choices=("all", "test_progs", "bench", "test_maps"), default="all")
    p.add_argument("--fast", action="store_true"); p.add_argument("--compare-kernel", action="store_true")
    p.add_argument("--test-progs-bin"); p.add_argument("--bench-bin")
    p.add_argument("--warmup", type=int, default=2); p.add_argument("--duration", type=int, default=2)
    p.add_argument("--timeout", type=int, default=30); p.add_argument("--output", default="kernel-selftests.json")
    a = p.parse_args()

    ks = os.path.join(os.path.abspath(a.kernel_src), "tools", "testing", "selftests", "bpf")
    runners = {"test_progs": run_test_progs, "test_maps": run_test_maps, "bench": run_bench}
    report, all_regs, all_proms, md = {}, [], [], []
    for s in (("test_progs", "test_maps", "bench") if a.suite == "all" else (a.suite,)):
        res, regs, proms, lines = runners[s](a, ks)
        report[s] = res; all_regs.extend(regs); all_proms.extend(proms); md += lines + [""]
    with open(a.output, "w") as f:
        json.dump(report, f, indent=1)
    text = "\n".join(md)
    print("\n" + text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write(text)
    if all_proms:
        print("::warning title=kernel selftest promotion candidates::" + ", ".join(r["suite"] for r in all_proms))
    if all_regs:
        print("::error title=kernel selftest regression::" + ", ".join(r["suite"] for r in all_regs))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
