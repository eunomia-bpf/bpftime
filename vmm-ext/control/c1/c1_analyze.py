#!/usr/bin/env python3
"""Analyze experiment B-2 / C1 (c1.sh).  c1_analyze.py <OUT dir>

Per attach/detach event (host CLOCK_MONOTONIC, aligned to fio's per-I/O log
through the probe's clock-sync packets):
  cmd_ms     duration of the `bpftime attach|detach` command
  stall_ms   largest gap between consecutive fio completions in [t0, t1+0.5s]
             (fio log timestamps: 1 ms resolution)
  maxlat_us  slowest single I/O completing in [t0, t1+0.5s]
ctrl rows: same window length placed half-way between events (noise floor).
Writes events.csv, summary.txt and (if matplotlib is present) fig_c1_*.png.
"""
import bisect
import csv
import glob
import math
import os
import statistics as st
import sys

out = sys.argv[1]
rows, ctrl, crashes = [], [], []


def pct(v, p):
    v = sorted(v)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)] if v else float("nan")


for seg in sorted(glob.glob(os.path.join(out, "r*-v*"))):
    name = os.path.basename(seg)
    rnd, v = name[1:].split("-v")
    meta = open(os.path.join(seg, "meta.txt")).read()
    if "qemu_alive_at_end=NO" in meta:
        crashes.append(name)
    probe = [l.split() for l in open(os.path.join(seg, "probe.log"))]
    probe = [p for p in probe if len(p) == 5]
    lat = []
    if probe:
        off = min(int(p[0]) - int(p[2]) for p in probe)
        for l in open(os.path.join(seg, "lat.log")):
            p = l.split(",")
            if len(p) >= 2:
                lat.append((int(p[0]) * 1_000_000 + off, int(p[1])))
    lat.sort()
    if not lat:
        print(f"{name}: no latency data, skipped")
        continue
    T = [t for t, _ in lat]
    L = [l for _, l in lat]

    def win(a, b):
        i0 = max(0, bisect.bisect_left(T, a) - 1)
        i1 = min(len(T) - 1, bisect.bisect_right(T, b))
        gap = max((T[i + 1] - T[i] for i in range(i0, i1)), default=0)
        ml = max(L[bisect.bisect_left(T, a):bisect.bisect_right(T, b)], default=0)
        return gap / 1e6, ml / 1e3

    ev = [l.rstrip("\n").split("\t") for l in open(os.path.join(seg, "events.tsv"))]
    for i, (kind, idx, thr, t0, t1, note) in enumerate(ev):
        t0, t1 = int(t0), int(t1)
        sg, ml = win(t0, t1 + 5e8)
        rows.append(dict(round=rnd, vcpus=int(v), kind=kind, idx=int(idx), threads=int(thr),
                         cmd_ms=round((t1 - t0) / 1e6, 2), stall_ms=sg,
                         maxlat_us=round(ml, 1), note=note))
        if i + 1 < len(ev):
            m = (t0 + int(ev[i + 1][3])) // 2
            sg, ml = win(m, m + (t1 - t0) + 5e8)
            ctrl.append(dict(round=rnd, vcpus=int(v), stall_ms=sg, maxlat_us=round(ml, 1)))
    print(f"{name}: {len(lat)} I/Os, {len(ev)} events, "
          + " ".join(x for x in meta.split() if x.startswith(("qemu_alive", "threads"))))

with open(os.path.join(out, "events.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def desc(v):
    if not v:
        return "-"
    sd = st.stdev(v) if len(v) > 1 else 0
    return f"{st.mean(v):8.2f} ±{sd:7.2f}  p50 {pct(v, 50):8.2f}  max {max(v):8.2f}  (n={len(v)})"


kinds = ["attach_cold", "attach_warm", "detach"]
lines = [f"QEMU crashes: {len(crashes)} {crashes}"]
for v in sorted({r["vcpus"] for r in rows}):
    R = [r for r in rows if r["vcpus"] == v]
    C = [r for r in ctrl if r["vcpus"] == v]
    lines.append(f"== vCPUs={v}  (QEMU threads at first attach: "
                 f"{sorted({r['threads'] for r in R if r['kind'] == 'attach_cold'})})")
    for k in kinds:
        K = [r for r in R if r["kind"] == k]
        lines += [f"  {k:12s} cmd ms    {desc([r['cmd_ms'] for r in K])}",
                  f"  {'':12s} stall ms  {desc([r['stall_ms'] for r in K])}",
                  f"  {'':12s} maxlat us {desc([r['maxlat_us'] for r in K])}"]
    lines += [f"  {'ctrl':12s} stall ms  {desc([r['stall_ms'] for r in C])}",
              f"  {'':12s} maxlat us {desc([r['maxlat_us'] for r in C])}"]
open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)

COL = {"attach_cold": "#257de0", "attach_warm": "#f47230", "detach": "#00b894"}
INK, INK2, GRID, CTRL = "#1f1f1f", "#5c5c5c", "#e6e6e6", "#9c9c9c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
env = dict(l.split("=", 1) for l in open(os.path.join(out, "env.txt")).read().splitlines() if "=" in l)
foot = (f"kernel {env.get('host_kernel')} | qemu {env.get('qemu')} | bpftime {env.get('bpftime')} | "
        f"{env.get('fio')} | iothreads={env.get('rounds', '').split('iothreads=')[-1] if 'iothreads=' in env.get('rounds', '') else '1'}")
vs = sorted({r["vcpus"] for r in rows})
for field, ylabel, fn in (("stall_ms", "largest gap between I/O completions (ms, log)", "fig_c1_stall.png"),
                          ("maxlat_us", "slowest I/O in window (µs, log)", "fig_c1_maxlat.png"),
                          ("cmd_ms", "command duration (ms, log)", "fig_c1_cmd.png")):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    series = kinds + (["ctrl"] if field != "cmd_ms" else [])
    w = 0.8 / len(series)
    for si, k in enumerate(series):
        for xi, v in enumerate(vs):
            src = ctrl if k == "ctrl" else [r for r in rows if r["kind"] == k]
            y = [r[field] for r in src if r["vcpus"] == v]
            x0 = xi - 0.4 + w * (si + 0.5)
            ax.scatter([x0 + (j % 5 - 2) * w * 0.12 for j in range(len(y))], y, s=24,
                       color=COL.get(k, CTRL), edgecolor="white", linewidth=0.8, zorder=3,
                       label=(k.replace("_", " ") if k != "ctrl" else "no event (control)") if xi == 0 else None)
            if y:
                ax.plot([x0 - w * 0.35, x0 + w * 0.35], [st.median(y)] * 2, color=INK, lw=1.5, zorder=4)
    ax.set_xticks(range(len(vs)), [f"{v} vCPU" for v in vs])
    ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Live attach/detach vs vCPU count — {field} (bar = median)", loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.text(0.01, 0.01, chr(10).join(__import__("textwrap").wrap(foot, 150)), fontsize=6.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out, fn), dpi=150)
    plt.close(fig)
print("figures written")
