#!/usr/bin/env python3
"""Build Linux v6.6 native test_progs and run verifier suites on bpftime.

The kernel's native tools/testing/selftests/bpf/Makefile builds the complete
unmodified test_progs runner (`make O=... test_progs`), including its BTF
decl-tag loader (test_loader.c): every verifier_* suite is then selected with
the runner's own `-t` selector and executed under
LD_PRELOAD=libbpftime-syscall-server.so. bpf_testmod.ko is skipped via
TRUNNER_EXTRA_FILES because no verifier suite needs the module and the sparse
CI checkout has no out-of-tree module build tree.

Each suite runs in its own process with isolated shared memory. MANIFEST
covers all 73 progs/verifier_*.c suites as pass, xfail (fixable userspace gap)
or not_applicable (kernel-only subsystem); --fast runs only pass suites and
fails on any regression.
"""
import argparse, collections, contextlib, glob, json, os, subprocess, sys


VALID_STATUSES = {"pass", "xfail", "not_applicable"}

# Complete per-suite annotation for all 73 Linux v6.6 progs/verifier_*.c files,
# measured against native test_progs under the syscall server.
MANIFEST = {
    # pass (12 suites): deterministic native test_progs success; PR gate.
    "verifier_bounds_deduction_non_const":  ("pass", "non-constant scalar bounds deduction"),
    "verifier_bswap":                       ("pass", "byte swap instruction semantics"),
    "verifier_div0":                        ("pass", "division/modulo by zero semantics"),
    "verifier_div_overflow":                ("pass", "INT_MIN / -1 overflow semantics"),
    "verifier_gotol":                       ("pass", "bounded goto and loop verification"),
    "verifier_ldsx":                        ("pass", "64-bit LDSX instruction semantics"),
    "verifier_masking":                     ("pass", "pointer/scalar masking execution"),
    "verifier_movsx":                       ("pass", "sign-extension move semantics"),
    "verifier_runtime_jit":                 ("pass", "JIT/interpreter runtime edge cases"),
    "verifier_sdiv":                        ("pass", "signed division semantics"),
    "verifier_subreg":                      ("pass", "32-bit subregister zero-extension"),
    "verifier_value_adj_spill":             ("pass", "adjusted map value spill/fill"),
    # not_applicable (16 suites): kernel-only ctx/helper/map subsystems.
    "verifier_btf_ctx_access":              ("not_applicable", "kernel BTF trampoline ctx access"),
    "verifier_cgroup_skb":                  ("not_applicable", "kernel cgroup sk_buff ctx"),
    "verifier_cgroup_storage":              ("not_applicable", "kernel cgroup storage map type"),
    "verifier_ctx":                         ("not_applicable", "kernel sk_buff ctx helpers"),
    "verifier_d_path":                      ("not_applicable", "kernel bpf_d_path VFS helper"),
    "verifier_direct_packet_access":        ("not_applicable", "kernel sk_buff/XDP packet pointers"),
    "verifier_helper_packet_access":        ("not_applicable", "kernel sk_buff packet helpers"),
    "verifier_jeq_infer_not_null":          ("not_applicable", "kernel socket lookup helpers"),
    "verifier_ld_ind":                      ("not_applicable", "legacy kernel BPF_LD|BPF_IND packet load"),
    "verifier_lwt":                         ("not_applicable", "kernel LWT tunnel sk_buff helpers"),
    "verifier_netfilter_ctx":               ("not_applicable", "kernel bpf_nf_ctx and dynptr"),
    "verifier_raw_stack":                   ("not_applicable", "kernel bpf_skb_load_bytes helpers"),
    "verifier_ref_tracking":                ("not_applicable", "kernel socket ref tracking bpf_sk_release"),
    "verifier_sock":                        ("not_applicable", "kernel socket and XSKMAP types"),
    "verifier_typedef":                     ("not_applicable", "kernel BTF typedef kfunc resolution"),
    "verifier_xdp":                         ("not_applicable", "kernel XDP netdev ingress_ifindex ctx"),
    # xfail (45 suites): userspace verifier/VM/helper gaps, measured natively.
    "verifier_and":                         ("xfail", "expect-failure load of invalid AND program is accepted"),
    "verifier_array_access":                ("xfail", "read-only array init/lookup mismatch"),
    "verifier_basic_stack":                 ("xfail", "stack load/store verifier expectation differs"),
    "verifier_bounds":                      ("xfail", "crashes (SIGSEGV) in bounds test under BPF_PROG_TEST_RUN"),
    "verifier_bounds_deduction":            ("xfail", "scalar bounds deduction expectation differs"),
    "verifier_bounds_mix_sign_unsign":      ("xfail", "signed/unsigned bounds mixing expectation differs"),
    "verifier_bpf_get_stack":               ("xfail", "load-time verifier expectation differs"),
    "verifier_cfg":                         ("xfail", "control-flow graph load verification differs"),
    "verifier_cgroup_inv_retcode":          ("xfail", "load-time verifier expectation differs"),
    "verifier_const_or":                    ("xfail", "load-time verifier expectation differs"),
    "verifier_ctx_sk_msg":                  ("xfail", "load-time verifier expectation differs"),
    "verifier_direct_stack_access_wraparound": ("xfail", "load-time verifier expectation differs"),
    "verifier_helper_access_var_len":       ("xfail", "crashes (SIGSEGV) on variadic helper argument"),
    "verifier_helper_restricted":           ("xfail", "load-time verifier expectation differs"),
    "verifier_helper_value_access":         ("xfail", "load-time verifier expectation differs"),
    "verifier_int_ptr":                     ("xfail", "unsupported helper in test run"),
    "verifier_leak_ptr":                    ("xfail", "pointer leak execution checks differ"),
    "verifier_loops1":                      ("xfail", "bounded loop execution expectation differs"),
    "verifier_map_in_map":                  ("xfail", "map-in-map lookup execution differs"),
    "verifier_map_ptr":                     ("xfail", "crashes (SIGSEGV) on map pointer operations"),
    "verifier_map_ptr_mixing":              ("xfail", "map pointer mixing expectation differs"),
    "verifier_map_ret_val":                 ("xfail", "load-time verifier expectation differs"),
    "verifier_meta_access":                 ("xfail", "packet meta access expectation differs"),
    "verifier_netfilter_retcode":           ("xfail", "load-time verifier expectation differs"),
    "verifier_prevent_map_lookup":          ("xfail", "load-time verifier expectation differs"),
    "verifier_raw_tp_writable":             ("xfail", "load-time verifier expectation differs"),
    "verifier_reg_equal":                   ("xfail", "load-time verifier expectation differs"),
    "verifier_regalloc":                    ("xfail", "register allocation verification differs"),
    "verifier_ringbuf":                     ("xfail", "ring buffer helper not supported"),
    "verifier_scalar_ids":                  ("xfail", "crashes (SIGSEGV) in scalar ID tracking"),
    "verifier_search_pruning":              ("xfail", "pruned branch verification differs"),
    "verifier_spill_fill":                  ("xfail", "sk_buff packet pointer spill/fill unsupported"),
    "verifier_spin_lock":                   ("xfail", "bpf_spin_lock/unlock helpers not implemented"),
    "verifier_stack_ptr":                   ("xfail", "stack pointer arithmetic expectation differs"),
    "verifier_subprog_precision":           ("xfail", "crashes (SIGSEGV) in precision subprog handling"),
    "verifier_uninit":                      ("xfail", "uninitialized register verification differs"),
    "verifier_unpriv":                      ("xfail", "spill/fill helper gap in unprivileged variant"),
    "verifier_unpriv_perf":                ("xfail", "load-time verifier expectation differs"),
    "verifier_value":                       ("xfail", "map value access expectation differs"),
    "verifier_value_illegal_alu":           ("xfail", "load-time verifier expectation differs"),
    "verifier_value_or_null":               ("xfail", "lookup-and-null branch helper gap"),
    "verifier_value_ptr_arith":             ("xfail", "map value pointer arithmetic retval mismatch"),
    "verifier_var_off":                     ("xfail", "variable-offset stack/map access differs"),
    "verifier_xadd":                        ("xfail", "atomic fetch-add expectation differs"),
    "verifier_xdp_direct_packet_access":    ("xfail", "direct data_in packet access expectation differs"),
}
EXPECTED_PASS = sorted(k for k, (st, _) in MANIFEST.items() if st == "pass")


def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        sys.exit("command failed: %s\n%s" % (" ".join(cmd), proc.stderr[-2000:]))
    return proc


def validate_manifest(kernel_src):
    if bad := {k: st for k, (st, _) in MANIFEST.items() if st not in VALID_STATUSES}:
        sys.exit("invalid manifest status: %s" % bad)
    progs_dir = os.path.join(kernel_src, "tools", "testing", "selftests", "bpf", "progs")
    known = {os.path.basename(p)[:-2]
             for p in glob.glob(os.path.join(progs_dir, "verifier_*.c"))}
    if unannotated := sorted(known - set(MANIFEST)):
        sys.exit("unannotated kernel verifier suites (add to MANIFEST): %s" % unannotated)
    if stale := sorted(set(MANIFEST) - known):
        sys.exit("stale MANIFEST entries missing from kernel tree: %s" % stale)


def parse_summary(text):
    for line in reversed(text.splitlines()):
        if line.startswith("Summary:"):
            parts = line.split()
            # Summary: <pass>/<total> PASSED, <skip> SKIPPED, <fail> FAILED
            return {"pass": int(parts[1].split("/")[0]), "total": int(parts[1].split("/")[1]),
                    "skip": int(parts[3]), "fail": int(parts[5])}
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kernel-src", required=True, help="Linux v6.6 tree")
    p.add_argument("--syscall-server", required=True, help="libbpftime-syscall-server.so")
    p.add_argument("--workdir", required=True)
    p.add_argument("--clang", default="clang")
    p.add_argument("--llc", default="llc")
    p.add_argument("--llvm-strip", default="llvm-strip")
    p.add_argument("--vmlinux-btf", default="/sys/kernel/btf/vmlinux")
    p.add_argument("--fast", action="store_true", help="run only MANIFEST pass suites as PR gate")
    p.add_argument("--jobs", default=str(os.cpu_count() or 4))
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--output", default="kernel-verifier-tests.json")
    args = p.parse_args()

    ks = os.path.join(args.kernel_src, "tools", "testing", "selftests", "bpf")
    validate_manifest(args.kernel_src)
    wd = os.path.abspath(args.workdir)
    out = os.path.join(wd, "ksft")
    os.makedirs(out, exist_ok=True)

    # Native kernel Makefile build of the complete test_progs runner.
    run(["make", "-C", ks, "O=%s" % out, "test_progs",
         "TRUNNER_EXTRA_FILES=", "RESOLVE_BTFIDS=/bin/true",
         "CLANG=" + args.clang, "LLC=" + args.llc, "LLVM_STRIP=" + args.llvm_strip,
         "VMLINUX_BTF=" + args.vmlinux_btf, "-j" + args.jobs])
    binary = os.path.join(out, "test_progs")

    suites = EXPECTED_PASS if args.fast else sorted(
        k for k, (st, _) in MANIFEST.items() if st in {"pass", "xfail"})
    results = []
    for suite in suites:
        expected, reason = MANIFEST[suite]
        shm = "bpftime_verifier_%d_%d" % (os.getpid(), len(results))
        env = dict(os.environ, LD_PRELOAD=os.path.abspath(args.syscall_server),
                   BPFTIME_GLOBAL_SHM_NAME=shm,
                   BPFTIME_LOG_OUTPUT=os.environ.get("BPFTIME_LOG_OUTPUT", "/dev/null"))
        try:
            proc = subprocess.run([binary, "-t", suite], cwd=out, env=env,
                                  capture_output=True, text=True, timeout=args.timeout)
            text, rc, timed_out = proc.stdout + proc.stderr, proc.returncode, False
        except subprocess.TimeoutExpired as exc:
            text = (exc.stdout or "") + (exc.stderr or "")
            rc, timed_out = exc.returncode, True
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.remove("/dev/shm/" + shm)
        if timed_out:
            status = "timeout"
        elif rc == 0:
            status = "pass"
        elif rc is not None and rc < 0:
            status = "crash"  # Python reports signal death as -N, e.g. SIGSEGV is -11
        else:
            status = "fail"
        summary = parse_summary(text) or {"pass": 0, "total": 0, "skip": 0, "fail": 0}
        detail = next((l for l in reversed(text.splitlines()) if ":FAIL" in l), None)
        if detail is None:
            detail = next((l for l in reversed(text.splitlines()) if l.strip()), "")
        detail = detail[:160]
        results.append({"suite": suite, "status": status, "expected": expected,
                        "reason": reason, "rc": rc, "detail": detail, **summary})
        print("%-40s manifest=%-14s actual=%-7s %s" % (
            suite, expected, status, json.dumps(summary)), flush=True)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=1)
    totals = collections.Counter(r["status"] for r in results)
    subtests = collections.Counter()
    for r in results:
        for key in ("pass", "skip", "fail"):
            subtests[key] += r[key]
    regressions = [r for r in results if r["expected"] == "pass" and r["status"] != "pass"]
    promoted = [] if args.fast else [
        r["suite"] for r in results if r["expected"] == "xfail" and r["status"] == "pass"]
    mode = "fast PR gate" if args.fast else "full pass+xfail discovery"
    lines = ["### Kernel v6.6 verifier selftests on bpftime (%s)" % mode, "",
             "| suite status | suites |", "| --- | ---: |"]
    lines += ["| %s | %d |" % kv for kv in sorted(totals.items())]
    lines += ["", "| subtest result | count |", "| --- | ---: |",
              "| PASS | %d |" % subtests["pass"], "| SKIP | %d |" % subtests["skip"],
              "| FAIL | %d |" % subtests["fail"]]
    if regressions:
        lines += ["", "#### Regressions in manifest `pass` suites", "",
                  "| suite | status | detail |", "| --- | --- | --- |"]
        lines += ["| %s | %s | %s |" % (r["suite"], r["status"], r["detail"]) for r in regressions]
    if promoted:
        lines += ["", "#### Newly passing suites (upgrade to `pass` in MANIFEST)", ""]
        lines += ["- `%s`" % s for s in promoted]
    lines += ["", "<details><summary>Complete 73-suite manifest summary</summary>", "",
              "| manifest | suites |", "| --- | ---: |"]
    mcounts = collections.Counter(st for st, _ in MANIFEST.values())
    lines += ["| %s | %d |" % kv for kv in sorted(mcounts.items())]
    lines += ["", "</details>"]
    text_out = "\n".join(lines) + "\n"
    print(text_out)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(text_out)
    if promoted:
        print("::warning title=kernel verifier promotion candidates::%s" % ", ".join(promoted))
    if regressions:
        print("::error title=kernel verifier regression::%d pass suite(s) regressed: %s" % (
            len(regressions), ", ".join(r["suite"] for r in regressions)))
        return 1
    return 0 if any(r["status"] == "pass" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
