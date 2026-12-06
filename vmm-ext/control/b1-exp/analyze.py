#!/usr/bin/env python3
"""Analyze experiment B-1 (b1-exp/run.sh).  analyze.py <OUT dir>

Per rule change (events.tsv, host CLOCK_MONOTONIC):
  cmd_ms      time the change command took on the host
  stall_ms    largest gap between consecutive fio completions in [t0, t1+1s]
              (fio lat-log timestamps have 1 ms resolution)
  maxlat_us   slowest single I/O that completed in [t0, t1+1s]
  spike       p99 over [t0-5s, t1+5s] / steady-state p99
  effect_ms   t0 -> host receives the probe's first OK->EIO (on) or EIO->OK
              (off) transition. Includes the probe period (1 ms while reads
              succeed, 20 ms while they fail, see probe.py) + slirp hop.
"ctrl" rows: same stall metrics at fake events half-way between changes
(noise floor of the metric itself).
Residual overhead: fio window before setup (nothing attached) vs after setup
with all rules off (program attached for R2/R3).
Guest->host clock offset (both CLOCK_MONOTONIC; fio log_alternate_epoch_clock_id=1) = min(host_arrival - guest_send) over probe packets.
"""
import bisect
import csv
import glob
import json
import math
import os
import statistics as st
import sys

out = sys.argv[1]


def pct(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)]


def ms(ns):
    return ns / 1e6


rows, ctrl, resid = [], [], []
for seg in sorted(glob.glob(os.path.join(out, "r*-R*"))):
    name = os.path.basename(seg)
    rnd, meth = name[1:].split("-")
    ev = []
    for line in open(os.path.join(seg, "events.tsv")):
        k, idx, d, t0, t1, note = line.rstrip("\n").split("\t")
        ev.append(dict(kind=k, idx=int(idx), dir=d, t0=int(t0), t1=int(t1), note=note))
    probe = []
    for line in open(os.path.join(seg, "probe.log")):
        p = line.split()
        if len(p) == 5:
            probe.append((int(p[0]), int(p[2]), int(p[3]), p[4]))
    if not probe or not ev:
        print(f"{name}: missing probe/events, skipped")
        continue
    off = min(h - g for h, g, _, _ in probe)
    lat = []
    for line in open(os.path.join(seg, "lat.log")):
        p = line.split(",")
        if len(p) >= 2:
            lat.append((int(p[0]) * 1_000_000 + off, int(p[1])))
    lat.sort()
    if not lat:
        meta = open(os.path.join(seg, "meta.txt")).read().split()
        print(f"{name}: EMPTY fio latency log (QEMU crashed?) "
              + " ".join(x for x in meta if x.startswith("qemu_alive")) + ", skipped")
        continue
    T = [t for t, _ in lat]
    L = [l for _, l in lat]
    trans = [(h, ok) for h, _, ok, k in probe if k == "T"]
    I_ns = None
    ch = [e for e in ev if e["kind"] == "change"]
    setup = next(e for e in ev if e["kind"] == "setup")
    if len(ch) >= 2:
        I_ns = ch[1]["t0"] - ch[0]["t0"]

    def lats(a, b):
        return L[bisect.bisect_left(T, a):bisect.bisect_right(T, b)]

    def stall(a, b):
        i0 = max(0, bisect.bisect_left(T, a) - 1)
        i1 = min(len(T) - 1, bisect.bisect_right(T, b))
        gap = max((T[i + 1] - T[i] for i in range(i0, i1)), default=0)
        return ms(gap), max(lats(a, b), default=0) / 1e3

    # steady state: after setup+5s, >5 s away from every change
    busy = [(e["t0"] - 5e9, e["t1"] + 5e9) for e in ch]
    steady = [l for t, l in lat
              if t > setup["t1"] + 5e9 and not any(a <= t <= b for a, b in busy)]
    p99s = pct(steady, 99)

    for i, e in enumerate(ch):
        nxt = ch[i + 1]["t0"] if i + 1 < len(ch) else T[-1]
        want = 0 if e["dir"] == "on" else 1
        hit = next((h for h, ok in trans if e["t0"] <= h < nxt and ok == want), None)
        sg, ml = stall(e["t0"], e["t1"] + 1e9)
        p99w = pct(lats(e["t0"] - 5e9, e["t1"] + 5e9), 99)
        rows.append(dict(round=rnd, method=meth, idx=e["idx"], dir=e["dir"],
                         cmd_ms=round(ms(e["t1"] - e["t0"]), 3),
                         stall_ms=sg, maxlat_us=round(ml, 1),
                         p99_win_us=round(p99w / 1e3, 1),
                         p99_steady_us=round(p99s / 1e3, 1),
                         spike=round(p99w / p99s, 3),
                         effect_ms=round(ms(hit - e["t0"]), 3) if hit else "",
                         note=e["note"]))
        if I_ns and i + 1 < len(ch):
            m = e["t0"] + I_ns // 2
            sg, ml = stall(m, m + (e["t1"] - e["t0"]) + 1e9)
            ctrl.append(dict(round=rnd, method=meth, stall_ms=sg, maxlat_us=round(ml, 1)))

    # residual overhead (nothing attached vs attached with rules off)
    t_start = T[0]
    a = lats(t_start + 5e9, setup["t0"])
    b = lats(setup["t1"] + 5e9, ch[0]["t0"] if ch else T[-1])
    da = (setup["t0"] - t_start - 5e9) / 1e9
    db = ((ch[0]["t0"] if ch else T[-1]) - setup["t1"] - 5e9) / 1e9
    resid.append(dict(round=rnd, method=meth,
                      iops_before=round(len(a) / da), iops_after=round(len(b) / db),
                      p99_before_us=round(pct(a, 99) / 1e3, 1),
                      p99_after_us=round(pct(b, 99) / 1e3, 1),
                      setup_ms=round(ms(setup["t1"] - setup["t0"]), 1)))
    fj = os.path.join(seg, "fio.json")
    try:
        j = json.load(open(fj))["jobs"][0]
        err = j["error"]
    except Exception:
        err = "?"
    meta = open(os.path.join(seg, "meta.txt")).read().split()
    print(f"{name}: clock offset {off/1e6:.1f} ms, {len(lat)} I/Os, fio error={err}, "
          + " ".join(x for x in meta if x.startswith(("qemu_alive", "threads"))))


def w(fn, data):
    if not data:
        return
    with open(os.path.join(out, fn), "w", newline="") as f:
        c = csv.DictWriter(f, fieldnames=list(data[0]))
        c.writeheader()
        c.writerows(data)


w("changes.csv", rows)
w("ctrl.csv", ctrl)
w("residual.csv", resid)


def ms_sd(v):
    v = [x for x in v if x != ""]
    if not v:
        return "     -"
    sd = st.stdev(v) if len(v) > 1 else 0
    return f"{st.mean(v):8.2f} ±{sd:7.2f} (max {max(v):.2f}, n={len(v)})"


lines = ["metric (mean ± sd)        " + "  ".join(f"{'':4}")]
for m in sorted({r["method"] for r in rows}):
    R = [r for r in rows if r["method"] == m]
    C = [r for r in ctrl if r["method"] == m]
    S = [r for r in resid if r["method"] == m]
    lines += [f"== {m}",
              f"  cmd time ms        {ms_sd([r['cmd_ms'] for r in R])}",
              f"  stall ms           {ms_sd([r['stall_ms'] for r in R])}",
              f"    ctrl (no change) {ms_sd([r['stall_ms'] for r in C])}",
              f"  max I/O lat us     {ms_sd([r['maxlat_us'] for r in R])}",
              f"    ctrl (no change) {ms_sd([r['maxlat_us'] for r in C])}",
              f"  p99 spike ratio    {ms_sd([r['spike'] for r in R])}",
              f"  effect ms (on)     {ms_sd([r['effect_ms'] for r in R if r['dir'] == 'on'])}",
              f"  effect ms (off)    {ms_sd([r['effect_ms'] for r in R if r['dir'] == 'off'])}",
              f"  missed effects     {sum(1 for r in R if r['effect_ms'] == '')}/{len(R)}",
              f"  residual IOPS before/after setup: "
              + ", ".join(f"{s['iops_before']}/{s['iops_after']}" for s in S),
              f"  residual p99 us before/after:      "
              + ", ".join(f"{s['p99_before_us']}/{s['p99_after_us']}" for s in S)]
lines = lines[1:]
open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
