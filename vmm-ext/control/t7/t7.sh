#!/usr/bin/env bash
# T7: does `bpftrace -p PID` instrument ONLY the target process?
# Two processes A (target) and B (neighbour) run the SAME binary and call hot()
# in a tight loop, pinned to different CPUs. We measure calls/s of both:
#   N0  no tracing
#   N1  bpftrace uprobe on hot() for ALL processes, predicate /comm == "t7A"/
#       (comm, not pid: under WSL the distro has its own PID namespace and
#        bpftrace 0.20 `pid` is the root-namespace pid, so /pid == A/ never matches)
#   N2  bpftrace -p A  (pid-scoped uprobe)
# If B slows down under N2 like under N1, the kernel installed the breakpoint
# in B too (no isolation). Cases interleaved, ROUNDS rounds, WIN s each.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROUNDS=${ROUNDS:-5}
WIN=${WIN:-5}
CPU_A=${CPU_A:-2}
CPU_B=${CPU_B:-3}
OUT=${OUT:-$HOME/results/t7/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
V=$OUT/t7victim # one binary file -> one inode -> one uprobe for both processes
gcc -O2 -o "$V" "$HERE/t7victim.c" || exit 1

{
	echo "host_kernel=$(uname -r)"
	echo "bpftrace=$(bpftrace --version)"
	sudo bpftrace --info 2>&1 | grep -iE 'uprobe_multi|uprobe' | tr -s ' ' | sed 's/^/feature: /'
	echo "rounds=$ROUNDS win=${WIN}s cpu_a=$CPU_A cpu_b=$CPU_B"
} | tee "$OUT/env.txt"
echo "round,case,a_calls_per_s,b_calls_per_s,probe_hits" >"$OUT/t7.csv"

run_case() { # round case
	taskset -c "$CPU_A" "$V" t7A >"$OUT/a.out" &
	local A=$!
	taskset -c "$CPU_B" "$V" t7B >"$OUT/b.out" &
	local B=$!
	local BT=""
	case $2 in
	N1) sudo bpftrace -e "uprobe:$V:hot /comm == \"t7A\"/ { @hits = count(); }" >"$OUT/bt.out" 2>&1 & BT=$! ;;
	N2) sudo bpftrace -p "$A" -e "uprobe:$V:hot { @hits = count(); }" >"$OUT/bt.out" 2>&1 & BT=$! ;;
	esac
	if [ -n "$BT" ]; then
		for _ in $(seq 200); do grep -q 'Attaching' "$OUT/bt.out" && break; sleep 0.05; done
	fi
	sleep 1
	kill -USR1 $A $B
	sleep "$WIN"
	kill -USR2 $A $B
	wait $A $B
	local hits=""
	if [ -n "$BT" ]; then
		sudo pkill -INT -f "bpftrace.*$V" ; wait $BT 2>/dev/null
		hits=$(grep -o '@hits: [0-9]*' "$OUT/bt.out" | awk '{print $2}')
	fi
	echo "$1,$2,$(cat "$OUT/a.out"),$(cat "$OUT/b.out"),$hits" | tee -a "$OUT/t7.csv"
}

for r in $(seq "$ROUNDS"); do
	for c in $(shuf -e N0 N1 N2); do run_case "$r" "$c"; done
done

python3 - "$OUT/t7.csv" <<'EOF' | tee "$OUT/summary.txt"
import csv, statistics as st, sys
rows = list(csv.DictReader(open(sys.argv[1])))
base = {k: st.mean(float(r[k]) for r in rows if r["case"] == "N0")
        for k in ("a_calls_per_s", "b_calls_per_s")}
for c in ("N0", "N1", "N2"):
    R = [r for r in rows if r["case"] == c]
    out = []
    for k, who in (("a_calls_per_s", "A target"), ("b_calls_per_s", "B neighbour")):
        v = [float(r[k]) for r in R]
        sd = st.stdev(v) if len(v) > 1 else 0
        out.append(f"{who}: {st.mean(v)/1e6:7.2f} ±{sd/1e6:5.2f} M calls/s ({st.mean(v)/base[k]*100:6.1f}% of N0)")
    print(f"{c}: " + " | ".join(out))
EOF
echo "results in $OUT"
