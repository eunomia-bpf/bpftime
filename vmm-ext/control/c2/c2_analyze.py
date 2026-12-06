#!/usr/bin/env python3
"""Analyze experiment B-3 / C2 (c2.sh).  c2_analyze.py <OUT dir>

Reads r<round>-<group>/vm<i>.json (fio). Writes c2.csv (one row per round,
group, VM) and summary.txt: per group, VM1 (traced) and VM2..N (neighbours)
IOPS and p99 as mean ± sd and relative to N0. Draws fig_c2.png if matplotlib
is available.
"""
import csv
import glob
import json
import os
import statistics as st
import sys

out = sys.argv[1]
rows = []
for seg in sorted(glob.glob(os.path.join(out, "r*-N*"))):
    rnd, grp = os.path.basename(seg)[1:].split("-")
    for f in sorted(glob.glob(os.path.join(seg, "vm*.json"))):
        vm = int(os.path.basename(f)[2:-5])
        try:
            txt = open(f).read()
            j = json.loads(txt[txt.index("{"):])["jobs"][0]
            pc = j["read"]["clat_ns"]["percentile"]
            rows.append(dict(round=int(rnd), group=grp, vm=vm, iops=round(j["read"]["iops"]),
                             p50_us=round(pc["50.000000"] / 1e3, 1),
                             p99_us=round(pc["99.000000"] / 1e3, 1), err=j["error"]))
        except Exception as e:
            print(f"{f}: unreadable ({e})")
with open(os.path.join(out, "c2.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def agg(grp, who, key):
    v = [r[key] for r in rows if r["group"] == grp and (r["vm"] == 1) == (who == "vm1")]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (float("nan"), 0.0)


groups = [g for g in ("N0", "N1", "N2", "N3") if any(r["group"] == g for r in rows)]
lines = []
for who, label in (("vm1", "VM1 (traced)"), ("nb", "VM2..N (neighbours)")):
    lines.append(f"== {label}")
    b_iops, b_p99 = agg("N0", who, "iops")[0], agg("N0", who, "p99_us")[0]
    for g in groups:
        (mi, si), (mp, sp) = agg(g, who, "iops"), agg(g, who, "p99_us")
        lines.append(f"  {g}: IOPS {mi:9.0f} ±{si:7.0f} ({(mi / b_iops - 1) * 100:+6.1f}% vs N0)   "
                     f"p99 {mp:8.1f} ±{sp:6.1f} us ({(mp / b_p99 - 1) * 100:+6.1f}% vs N0)")
errs = [r for r in rows if r["err"]]
lines.append(f"fio errors: {len(errs)}")
open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
COL = {"vm1": "#257de0", "nb": "#f47230"}
env = dict(l.split("=", 1) for l in open(os.path.join(out, "env.txt")).read().splitlines() if "=" in l)
foot = f"kernel {env.get('host_kernel')} | qemu {env.get('qemu')} | bpftime {env.get('bpftime')} | {env.get('bpftrace')} | {env.get('fio')}"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, key, title in ((axes[0], "iops", "IOPS (% of N0)"), (axes[1], "p99_us", "p99 latency (% of N0)")):
    for k, (who, label) in enumerate((("vm1", "VM1 (traced)"), ("nb", "VM2..N (neighbours)"))):
        base = agg("N0", who, key)[0]
        m = [agg(g, who, key)[0] / base * 100 for g in groups]
        s = [agg(g, who, key)[1] / base * 100 for g in groups]
        x = [i + (k - 0.5) * 0.38 for i in range(len(groups))]
        ax.bar(x, m, width=0.36, yerr=s, color=COL[who], label=label,
               error_kw=dict(ecolor=INK2, lw=1), edgecolor="white", linewidth=2)
    ax.axhline(100, color=INK2, lw=0.8)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_title(title, loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=8)
fig.suptitle("Neighbour tax: tracing VM1 only (N1 predicate, N2 bpftrace -p, N3 bpftime)",
             x=0.01, ha="left", color=INK)
fig.text(0.01, 0.01, chr(10).join(__import__("textwrap").wrap(foot, 150)), fontsize=6.5, color=INK2, va="bottom")
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
fig.savefig(os.path.join(out, "fig_c2.png"), dpi=150)
print("figure written")
