#!/usr/bin/env python3
"""Summarize the CI micro-benchmark results as Markdown and flat JSON.

Reads the result files written by benchmark/uprobe/benchmark.py,
benchmark/syscall/benchmark.py and benchmark/mpk/benchmark.py, and emits:

* a flat JSON object mapping "suite/environment/operation" to the average
  time in nanoseconds (used as the baseline for later runs), and
* a Markdown table with same-run reference ratios and a baseline ratio
  delta, optionally compared against such a baseline file, that the
  Benchmarks workflow posts as a sticky pull-request comment.

Missing or malformed result files are reported in the output instead of
failing, so a partially failed benchmark run still produces a summary.
"""
import argparse
import glob
import json
import math
import os
import sys

# Hidden marker used by the workflow to find and update its own comment.
MARKER = "<!-- bpftime-benchmark-summary -->"


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        print(f"warning: cannot read {path}: {e}", file=sys.stderr)
        return None


def collect_avgs(metrics, prefix, out):
    """Add "<prefix>/<op>" -> avg for every op dict that carries an avg."""
    if not isinstance(metrics, dict):
        return
    for op, value in metrics.items():
        if isinstance(value, dict) and isinstance(value.get("avg"), (int, float)):
            out[f"{prefix}/{op}"] = float(value["avg"])


def collect_results(root):
    results = {}
    missing = []
    skipped = []

    uprobe = load_json(os.path.join(root, "uprobe", "benchmark-output.json"))
    if uprobe is None:
        missing.append("uprobe")
    else:
        for env in ("kernel_uprobe", "userspace_uprobe", "embed"):
            metrics = uprobe.get(env)
            # benchmark.py writes {"skipped": "<reason>"} for an
            # environment it could not run (e.g. kernel uprobe without sudo).
            if isinstance(metrics, dict) and "skipped" in metrics:
                skipped.append((f"uprobe/{env}", str(metrics["skipped"])))
                continue
            collect_avgs(metrics, f"uprobe/{env}", results)

    syscall_files = sorted(
        glob.glob(os.path.join(root, "syscall", "syscall_benchmark_results_*.json"))
    )
    syscall = load_json(syscall_files[-1]) if syscall_files else None
    if syscall is None:
        missing.append("syscall")
    else:
        for env, value in (syscall.get("results") or {}).items():
            if isinstance(value, dict) and isinstance(value.get("avg"), (int, float)):
                results[f"syscall/{env}"] = float(value["avg"])

    mpk = load_json(os.path.join(root, "mpk", "benchmark-output.json"))
    if mpk is None:
        missing.append("mpk")
    else:
        for env in ("mpk", "standard"):
            collect_avgs(mpk.get(env), f"mpk/{env}", results)

    return results, missing, skipped


def _is_finite_number(value):
    """Finite int/float only: booleans, NaN and infinities cannot be ratios."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


# (suite, environment) -> (reference suite, reference environment, label).
# The operation suffix is preserved; syscall rows have no operation.
# A same-run reference cancels the cross-runner variance that raw
# nanosecond deltas between CI runs are dominated by.
_REFERENCES = {
    ("uprobe", "userspace_uprobe"): ("uprobe", "kernel_uprobe", "kernel_uprobe"),
    ("mpk", "standard"): ("uprobe", "kernel_uprobe", "kernel_uprobe"),
    ("mpk", "mpk"): ("mpk", "standard", "mpk/standard"),
    ("syscall", "userspace_syscall"):
        ("syscall", "kernel_tracepoint", "kernel_tracepoint"),
    ("syscall", "kernel_tracepoint"): ("syscall", "native", "native"),
}


def reference_for(key):
    """Same-run (ref_key, ref_label); reference/unpaired rows give (None, None)."""
    suite, _, rest = key.partition("/")
    env, _, op = rest.partition("/")
    rule = _REFERENCES.get((suite, env))
    if rule is None:
        return None, None
    ref_suite, ref_env, label = rule
    ref_key = f"{ref_suite}/{ref_env}/{op}" if op else f"{ref_suite}/{ref_env}"
    return ref_key, label


def compute_ratio(value, ref_value):
    """Return value / ref_value for finite, non-negative values over a >0 ref."""
    if (_is_finite_number(value) and _is_finite_number(ref_value)
            and ref_value > 0 and value >= 0):
        return value / ref_value
    return None


def format_ratio(ratio):
    if ratio is None:
        return "n/a"
    return f"{ratio:.2f}x ({(ratio - 1.0) * 100:+.1f}%)"


def format_ns(value):
    return f"{value:.2f}" if _is_finite_number(value) else "n/a"


def format_delta(current, base):
    """Percent change of current over base; n/a unless both are finite > 0."""
    if _is_finite_number(current) and _is_finite_number(base) and base > 0:
        return f"{(current - base) / base * 100:+.2f}%"
    return "n/a"


def short_sha(sha):
    return f"`{sha[:7]}`" if sha else "unknown commit"


def describe_baseline(info):
    """Name the baseline run so a stale artifact is visible in the table."""
    text = "*Baseline: `Benchmarks` run"
    if info.get("run"):
        text += f" {info['run']}"
    text += f" on `master` at {short_sha(info.get('sha'))}"
    if info.get("created"):
        text += f", created {info['created']}"
    return text + ".*"


def render_markdown(results, missing, baseline, title, baseline_info=None,
                    commit=None, skipped=()):
    baseline_info = baseline_info or {}
    lines = [MARKER, f"## {title}", ""]
    if not results:
        lines.append("No benchmark results were produced; see the job log.")
    else:
        if baseline:
            baseline_header = (
                "| Benchmark | Ref | This (ns) | Raw Δ | This vs Ref | "
                "Base vs Ref | Ratio Δ |"
            )
            baseline_separator = (
                "|-----------|-----|-----------|-------|-------------|"
                "-------------|---------|"
            )
            lines += [baseline_header, baseline_separator]
        else:
            lines += [
                "| Benchmark | Ref | Avg (ns) | vs Ref |",
                "|-----------|-----|----------|--------|",
            ]
        for key in sorted(results):
            current = results[key]
            ref_key, ref_label = reference_for(key)
            if not baseline:
                if ref_key is None:
                    ref_cell = vs_ref = "—"
                else:
                    ref_cell = f"`{ref_label}`"
                    vs_ref = format_ratio(
                        compute_ratio(current, results.get(ref_key)))
                lines.append(
                    f"| `{key}` | {ref_cell} | {format_ns(current)} | {vs_ref} |"
                )
                continue
            base = baseline.get(key)
            if ref_key is not None:
                ref_cell = f"`{ref_label}`"
                this_ratio = compute_ratio(current, results.get(ref_key))
                base_ratio = compute_ratio(base, baseline.get(ref_key))
                this_vs_ref = format_ratio(this_ratio)
                base_vs_ref = format_ratio(base_ratio)
                ratio_delta = format_delta(this_ratio, base_ratio)
            else:
                ref_cell = this_vs_ref = base_vs_ref = "—"
                ratio_delta = "—"
            lines.append(
                f"| `{key}` | {ref_cell} | {format_ns(current)} | "
                f"{format_delta(current, base)} | {this_vs_ref} | "
                f"{base_vs_ref} | {ratio_delta} |"
            )
        lines.append("")
        if baseline:
            lines.append(
                "*Times in nanoseconds, lower is better. `This vs Ref` and "
                "`Base vs Ref` divide each benchmark by its same-run "
                "reference (e.g. userspace uprobe over kernel uprobe): "
                "below `1.00x` / negative `%` is faster than the reference, "
                "above is slower. `Ratio Δ` compares this run's ratio with "
                "the `master` baseline ratio (negative = improved vs the "
                "reference, positive = regressed). `Raw Δ` is the raw "
                "nanosecond change across runs; it is sensitive to shared "
                "CI runner variance, and kernel-trap and pure-userspace "
                "paths can shift at different rates across hypervisor types.*"
            )
        else:
            lines.append(
                "*Times in nanoseconds, lower is better. `vs Ref` divides "
                "each benchmark by its same-run reference: below `1.00x` / "
                "negative `%` is faster than the reference, above is slower.*"
            )
        if commit:
            lines.append(f"*This run: {short_sha(commit)}.*")
        if baseline:
            lines.append(describe_baseline(baseline_info))
        else:
            lines.append("*No baseline from `master` was available for comparison.*")
    if skipped:
        lines.append("")
        lines.append("Skipped: " + ", ".join(
            f"`{name}` ({reason})" for name, reason in skipped))
    if missing:
        lines.append("")
        lines.append("Missing results: " + ", ".join(f"`{m}`" for m in missing))
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="benchmark directory containing the result files",
    )
    parser.add_argument("--baseline", help="flat JSON summary to compare against")
    parser.add_argument("--output-json", help="write the flat JSON summary here")
    parser.add_argument("--output-md", help="write the Markdown summary here")
    parser.add_argument("--baseline-run", help="id of the run the baseline came from")
    parser.add_argument("--baseline-sha", help="commit the baseline run tested")
    parser.add_argument("--baseline-created", help="creation time of the baseline run")
    parser.add_argument("--commit", help="commit this run tested")
    parser.add_argument("--title", default="bpftime micro-benchmark results")
    args = parser.parse_args()

    results, missing, skipped = collect_results(args.root)

    baseline = None
    if args.baseline and os.path.exists(args.baseline):
        loaded = load_json(args.baseline)
        if isinstance(loaded, dict):
            baseline = loaded

    baseline_info = {
        "run": args.baseline_run,
        "sha": args.baseline_sha,
        "created": args.baseline_created,
    }
    markdown = render_markdown(results, missing, baseline, args.title,
                               baseline_info, args.commit, skipped)

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2, sort_keys=True)
    if args.output_md:
        with open(args.output_md, "w") as f:
            f.write(markdown)
    else:
        print(markdown)


if __name__ == "__main__":
    main()
