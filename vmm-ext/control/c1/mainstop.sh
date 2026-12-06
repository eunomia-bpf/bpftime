#!/usr/bin/env bash
# What does the guest see when ONLY QEMU's main-loop thread is ptrace-stopped
# for STOP_MS ms (what Frida does during `bpftime attach`)?  Run for both disk
# setups: IOTHREADS=1 (spec, disks on iothreads) and IOTHREADS=0 (QEMU default).
# For each: N stops of STOP_MS while fio QD1 runs on vdb; report the largest
# I/O completion gap around each stop.
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
EXP="$HERE/../b1-exp"
STOP_MS=${STOP_MS:-500}
N=${N:-10}            # stops per setup, 4 s apart
PORT=5557
mkdir -p "$BUILD" && gcc -O2 -o $BUILD/ptstop "$HERE/ptstop.c" || exit 1
G() { bash "$VM/vmssh.sh" -- "$@"; }
for IOT in 1 0; do
	NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
	IOTHREADS=$IOT NAME=vm1 bash "$VM/start_vm.sh" >/dev/null
	bash "$VM/vmssh.sh" -w -- true || exit 1
	QPID=$(cat $VMDIR/vm1.pid)
	G 'cat > /tmp/probe.py' <"$EXP/probe.py"
	python3 "$EXP/udp_listen.py" $PORT >/tmp/ms-probe.log &
	LST=$!
	G "sudo rm -f /tmp/ms_lat*.log; sudo python3 /tmp/probe.py $((N * 4 + 4)) $PORT -1 >/dev/null 2>&1 & \
	   sudo fio --name=ms --filename=/dev/vdb --rw=randread --bs=4k --direct=1 --ioengine=libaio \
	   --iodepth=1 --runtime=$((N * 4 + 3)) --time_based=1 --write_lat_log=/tmp/ms --log_avg_msec=0 \
	   --log_alternate_epoch=1 --log_alternate_epoch_clock_id=1 >/dev/null; wait" &
	WL=$!
	: >/tmp/ms-stops.txt
	for _ in $(seq "$N"); do
		sleep 4
		sudo $BUILD/ptstop "$QPID" "$STOP_MS" >>/tmp/ms-stops.txt
	done
	wait $WL
	kill $LST
	G 'cat /tmp/ms_lat.1.log' >/tmp/ms-lat.log
	echo "=== IOTHREADS=$IOT  (main thread $QPID stopped ${STOP_MS} ms, $N times)"
	python3 - <<'EOF'
pr = [l.split() for l in open("/tmp/ms-probe.log") if len(l.split()) == 5]
off = min(int(p[0]) - int(p[2]) for p in pr)
T = sorted(int(l.split(",")[0]) * 10**6 + off for l in open("/tmp/ms-lat.log") if "," in l)
import bisect
for line in open("/tmp/ms-stops.txt"):
    a, b = map(int, line.split())
    i0 = max(0, bisect.bisect_left(T, a) - 1)
    i1 = min(len(T) - 1, bisect.bisect_right(T, b + 2 * 10**8))
    gap = max(T[i + 1] - T[i] for i in range(i0, i1))
    print(f"  stop {(b - a) / 1e6:6.0f} ms -> largest I/O gap {gap / 1e6:6.0f} ms")
EOF
done
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
