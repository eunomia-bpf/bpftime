#!/usr/bin/env python3
"""Figures for experiment B-1.  plot.py <OUT dir>   (needs python3-matplotlib)

  fig_stall.png     per-change I/O stall per method, with the no-change control
  fig_effect.png    effect time (command -> guest sees the new behaviour)
  fig_timeline_<seg>.png   fio latency over time, rule changes marked
"""
import bisect
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
COL = {"R1": "#257de0", "R2": "#f47230", "R3": "#00b894", "R4": "#f2a600"}
CTRL = "#9c9c9c"
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})
env = open(os.path.join(out, "env.txt")).read().splitlines()
foot = " | ".join(l for l in env if l.split("=")[0] in ("host_kernel", "qemu", "bpftime", "fio"))


def rd(fn):
    p = os.path.join(out, fn)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


ch, ctrl = rd("changes.csv"), rd("ctrl.csv")
meths = sorted({r["method"] for r in ch})


def strip(field, rows, ylabel, title, fn, with_ctrl=False, split_dir=False):
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, m in enumerate(meths):
        groups = [("on", "o"), ("off", "^")] if split_dir else [(None, "o")]
        for d, mk in groups:
            v = [float(r[field]) for r in rows if r["method"] == m and r[field] != ""
                 and (d is None or r["dir"] == d)]
            dx = (-0.08 if d == "on" else 0.08) if split_dir else 0
            ax.scatter([i + dx + (j % 7 - 3) * 0.015 for j in range(len(v))], v, s=36,
                       marker=mk, color=COL.get(m, INK), edgecolor="white", linewidth=1,
                       zorder=3, label=f"{d}" if split_dir and i == 0 else None)
        if with_ctrl:
            c = [float(r[field]) for r in ctrl if r["method"] == m]
            ax.scatter([i + 0.3] * len(c), c, s=20, color=CTRL, edgecolor="white",
                       linewidth=1, zorder=2, label="no change (control)" if i == 0 else None)
    ax.set_xticks(range(len(meths)), meths)
    ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if split_dir:  # shape = on/off; neutral ink so it is not read as "R1"
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], ls="", marker=mk, color=INK2, label=lb)
                           for mk, lb in (("o", "rule on (first EIO)"),
                                          ("^", "rule off (first OK)"))],
                  frameon=False, loc="upper right")
    elif with_ctrl:
        ax.legend(frameon=False, loc="upper right")
    fig.text(0.01, 0.01, chr(10).join(__import__("textwrap").wrap(foot, 150)), fontsize=6.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out, fn), dpi=150)
    plt.close(fig)


strip("stall_ms", ch, "largest gap between I/O completions (ms, log)",
      "I/O stall at each rule change", "fig_stall.png", with_ctrl=True)
strip("maxlat_us", ch, "slowest I/O in window (µs, log)",
      "Slowest single I/O at each rule change", "fig_maxlat.png", with_ctrl=True)
strip("effect_ms", ch, "command -> guest sees new behaviour (ms, log)",
      "Effect time of a rule change", "fig_effect.png", split_dir=True)

# timelines
for seg in sorted(glob.glob(os.path.join(out, "r*-R*"))):
    name = os.path.basename(seg)
    m = name.split("-")[1]
    probe = [l.split() for l in open(os.path.join(seg, "probe.log"))]
    off = min(int(p[0]) - int(p[2]) for p in probe if len(p) == 5)
    lat = sorted((int(l.split(",")[0]) * 1_000_000 + off, int(l.split(",")[1]))
                 for l in open(os.path.join(seg, "lat.log")) if "," in l)
    t0 = lat[0][0]
    ev = [l.rstrip("\n").split("\t") for l in open(os.path.join(seg, "events.tsv"))]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot([(t - t0) / 1e9 for t, _ in lat], [l / 1e3 for _, l in lat], ",",
            color=COL.get(m, INK), alpha=0.5)
    for k, idx, d, a, b, _ in ev:
        x = (int(a) - t0) / 1e9
        ax.axvline(x, color=INK2 if k == "change" else INK, lw=0.8,
                   ls="-" if d == "on" else (":" if d == "off" else "--"))
        ax.text(x, 1.0, "attach" if k == "setup" else d, transform=ax.get_xaxis_transform(),
                fontsize=7, color=INK2, ha="center", va="bottom")
    ax.set_yscale("log")
    ax.set_xlabel("time since fio start (s)")
    ax.set_ylabel("I/O latency (µs, log)")
    ax.set_title(f"{name}: fio latency per I/O, rule changes marked", loc="left",
                 color=INK, pad=14)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.text(0.01, 0.01, chr(10).join(__import__("textwrap").wrap(foot, 150)), fontsize=6.5, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(out, f"fig_timeline_{name}.png"), dpi=150)
    plt.close(fig)
print("figures written to", out)
