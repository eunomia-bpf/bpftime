#!/usr/bin/env bash
# Experiment B-2 (C1): cost of live attach / detach of bpftime to a running QEMU,
# as a function of the number of vCPUs.
#
# One segment = one vCPU count on a freshly booted VM:
#   guest: fio randread 4k QD1 on vdb (null-co), per-I/O latency log
#   host:  loader puts the B1 program (rules off) into bpftime shm, then every
#          GAP s:  attach, detach, attach, detach, ...   (K cycles)
#   The first attach of a segment is COLD (Frida injects the agent .so into
#   QEMU); later ones are WARM (agent already loaded: Frida still injects and
#   the injected entry forwards to the existing agent, which refreshes).
# Segments of all vCPU counts are interleaved per round in random order.
#
# Env: ROUNDS=1 VCPUS_LIST="1 4 8" K=10 GAP=3 PIN="" OUT=~/results/c1/<ts>
#      IOTHREADS=1 (spec setup) | 0 (QEMU default: disks served by the main loop,
#      which is the thread Frida ptrace-stops during attach)
# Output: $OUT/r<round>-v<vcpus>/{events.tsv,probe.log,lat.log,fio.json,meta.txt,qemu.log}
#         then c1_analyze.py writes events.csv, summary.txt
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
EXP="$HERE/../b1-exp"
ROUNDS=${ROUNDS:-1}
VCPUS_LIST=${VCPUS_LIST:-"1 4 8"}
K=${K:-10}
GAP=${GAP:-3}
PIN=${PIN:-}
PORT=5556
OUT=${OUT:-$HOME/results/c1/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"

G() { bash "$VM/vmssh.sh" -- "$@"; }
now() { $BUILD/monons; }
sleep_until() { $BUILD/monons sleep_until "$1"; }
log_ev() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >>"$SEG/events.tsv"; } # kind idx threads t0 t1 note
cleanup_bpf() {
	sudo $BT detach >/dev/null 2>&1
	pkill -INT -f "$BUILD/b1" 2>/dev/null
	sleep 0.3
}

segment() { # round vcpus
	local R=$1 V=$2
	SEG="$OUT/r$R-v$V"
	mkdir -p "$SEG"
	: >"$SEG/events.tsv"
	echo "=== round $R  vcpus=$V  ($(date +%T))"
	NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
	cleanup_bpf
	VCPUS=$V NAME=vm1 bash "$VM/start_vm.sh" >/dev/null
	bash "$VM/vmssh.sh" -w -- true || { echo "guest not reachable"; return 1; }
	local QPID=$(cat $VMDIR/vm1.pid)
	[ -n "$PIN" ] && taskset -a -c -p "$PIN" "$QPID" >/dev/null
	local thr0=$(ls /proc/$QPID/task | wc -l)

	$BT load $BUILD/b1/b1 "$QEMU" $OFFS "$FIFO" >"$SEG/loader.log" 2>&1 &
	for _ in $(seq 250); do grep -q '\[b1\] attached' "$SEG/loader.log" && break; sleep 0.02; done
	grep -q '\[b1\] attached' "$SEG/loader.log" || { echo "loader failed"; return 1; }

	local DUR=$((GAP * (2 * K + 1) + 2))
	G 'sudo dmesg -n 1'
	G 'cat > /tmp/probe.py' <"$EXP/probe.py"
	python3 "$EXP/udp_listen.py" $PORT >"$SEG/probe.log" &
	local LST=$!
	G "sudo rm -f /tmp/c1_*.log /tmp/c1.json; \
	   sudo python3 /tmp/probe.py $((DUR + 1)) $PORT -1 >/dev/null 2>&1 & \
	   sudo fio --name=c1 --filename=/dev/vdb --rw=randread --bs=4k --direct=1 --ioengine=libaio \
	     --iodepth=1 --numjobs=1 --runtime=$DUR --time_based=1 \
	     --write_lat_log=/tmp/c1 --log_avg_msec=0 --log_alternate_epoch=1 --log_alternate_epoch_clock_id=1 \
	     --output-format=json --output=/tmp/c1.json; wait" &
	local WL=$!
	local TS=$(now) crashed=0
	for e in $(seq 1 $((2 * K))); do
		sleep_until $((TS + e * GAP * 1000000000))
		local kind thr t0 t1 rc=0
		thr=$(ls /proc/$QPID/task 2>/dev/null | wc -l)
		if [ $((e % 2)) = 1 ]; then
			[ $e = 1 ] && kind=attach_cold || kind=attach_warm
			t0=$(now)
			sudo $BT attach "$QPID" >>"$SEG/attach.log" 2>&1 || rc=$?
			t1=$(now)
		else
			kind=detach
			t0=$(now)
			sudo $BT detach >>"$SEG/attach.log" 2>&1 || rc=$?
			t1=$(now)
		fi
		local alive=1
		kill -0 "$QPID" 2>/dev/null || { alive=0; crashed=1; }
		log_ev "$kind" "$e" "$thr" "$t0" "$t1" "rc=$rc alive=$alive"
		printf '  %-11s %2d  threads %3d  cmd %7.1f ms  rc=%s alive=%s\n' "$kind" "$e" "$thr" \
			"$(awk -v a="$t0" -v b="$t1" 'BEGIN{print (b-a)/1e6}')" $rc $alive
		[ $crashed = 1 ] && break
	done
	wait $WL
	kill $LST 2>/dev/null
	G 'cat /tmp/c1_lat.1.log' >"$SEG/lat.log"
	G 'cat /tmp/c1.json' >"$SEG/fio.json"
	echo stats >"$FIFO"; sleep 0.3
	cp $VMDIR/vm1.qemu.log "$SEG/qemu.log" 2>/dev/null
	local thr1=$(ls /proc/$QPID/task 2>/dev/null | wc -l)
	cleanup_bpf
	cat >"$SEG/meta.txt" <<-EOF
		round=$R vcpus=$V k=$K gap=$GAP pin=$PIN
		qemu_alive_at_end=$([ $crashed = 0 ] && echo yes || echo NO) threads_start=$thr0 threads_end=$thr1
	EOF
	NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
}

bash "$CTRL/b1/build.sh" >/dev/null || exit 1
OFFS=$(bash "$CTRL/b1/offsets.sh" "$QEMU")
{
	echo "date=$(date -Is)"
	echo "host_kernel=$(uname -r)"
	echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
	echo "qemu=$(git -C "$QEMU_SRC" rev-parse --short HEAD)"
	echo "bpftime=$(git -C "$REPO" rev-parse --short HEAD) ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))"
	echo "fio=randread bs=4k direct=1 libaio iodepth=1 numjobs=1 vdb null-co latency-ns=0"
	echo "rounds=$ROUNDS vcpus=$VCPUS_LIST k=$K gap=$GAP iothreads=${IOTHREADS:-1}"
} >"$OUT/env.txt"
cat "$OUT/env.txt"
for R in $(seq 1 "$ROUNDS"); do
	for V in $(shuf -e $VCPUS_LIST); do
		segment "$R" "$V"
	done
done
python3 "$HERE/c1_analyze.py" "$OUT"
echo "results in $OUT"
