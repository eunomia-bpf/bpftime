#!/usr/bin/env python3
"""Sample the state of every thread of a process while something happens.

    tstate.py <pid> <seconds>     (run as root, in the background during attach)

Every ~0.5 ms reads /proc/<pid>/task/*/stat. Prints, per thread that was ever
seen in ptrace-stop ('t') or stopped ('T'): its name and for how long (ms,
sum of sample intervals). Also the longest time ANY vCPU / IO thread was stopped.
Answers: does `bpftime attach` (Frida ptrace injection) stop all QEMU threads?
"""
import os
import sys
import time

pid, dur = int(sys.argv[1]), float(sys.argv[2])
stopped = {}  # tid -> [name, total_s, cur_run_start or None, longest_s]
end = time.monotonic() + dur
prev = time.monotonic()
samples = 0
while time.monotonic() < end:
    now = time.monotonic()
    dt = now - prev
    prev = now
    samples += 1
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except FileNotFoundError:
        print("process gone")
        break
    for tid in tids:
        try:
            s = open(f"/proc/{pid}/task/{tid}/stat").read()
        except OSError:
            continue
        name = s[s.index("(") + 1:s.rindex(")")]
        st = s[s.rindex(")") + 2]
        e = stopped.setdefault(tid, [name, 0.0, None, 0.0])
        if st in "tT":
            e[1] += dt
            if e[2] is None:
                e[2] = now
            e[3] = max(e[3], now - e[2])
        else:
            e[2] = None
    time.sleep(0.0005)

print(f"samples={samples} (~{dur / max(samples, 1) * 1e3:.2f} ms apart), threads seen={len(stopped)}")
hit = {t: e for t, e in stopped.items() if e[1] > 0}
if not hit:
    print("no thread was ever seen ptrace-stopped")
for tid, (name, tot, _, longest) in sorted(hit.items(), key=lambda kv: -kv[1][1]):
    print(f"  tid {tid:>7} {name:16s} stopped total {tot * 1e3:8.1f} ms, longest run {longest * 1e3:8.1f} ms")
names = sorted({e[0] for e in stopped.values()})
print("all thread names:", ", ".join(names))
