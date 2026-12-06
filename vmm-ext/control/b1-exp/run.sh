#!/usr/bin/env bash
# Experiment B-1: cost of changing a fault-injection rule on a running VM.
#
#   R1  blkdebug (QEMU native): blockdev-add a NEW blkdebug node with the new
#       rule, blockdev-reopen vdc's raw node onto it, blockdev-del the old one.
#       (blkdebug rules are fixed when the node is created; this is the fastest
#        native way short of restarting the VM.)
#   R2  bpftime, rule compiled into the program: detach, replace the program
#       with another compiled one (r2loader), attach again.
#   R3  bpftime, attach once, rule in a BPF map: one write to the map (rulectl).
#   R4  agent preloaded at QEMU start (`bpftime start`); like R2 the whole
#       program is replaced, but via the agent IPC socket (detach, swap,
#       refresh) instead of ptrace/Frida. Setup at t=I is a no-op.
#
# One segment = one method on a freshly booted VM:
#   t=0          guest starts fio (randread on vdc, outside the probe block)
#                and probe.py (reads the probe block every 1 ms)
#   t=I          "setup": R2/R3 attach once (rules off); R1/R4 nothing
#   t=2I,3I,...  rule change, alternating ON (EIO on reads of the probe block)
#                and OFF, until DUR-I
# Segments of all methods are interleaved per round in random order.
#
# Env: ROUNDS=1 DUR=600 INTERVAL=30 METHODS="R1 R2 R3" IODEPTH=1 VCPUS=2
#      PIN="" (e.g. PIN=2-5 : taskset all QEMU threads)  OUT=~/results/b1exp/<ts>
# Output: $OUT/r<round>-<method>/{events.tsv,probe.log,lat.log,fio.json,meta.txt}
#         then analyze.py writes $OUT/changes.csv, residual.csv, summary.txt
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
ROUNDS=${ROUNDS:-1}
DUR=${DUR:-600}
I=${INTERVAL:-30}
METHODS=${METHODS:-"R1 R2 R3 R4"}
IODEPTH=${IODEPTH:-1}
VCPUS=${VCPUS:-2}
PIN=${PIN:-}
PORT=5555
PROBE_SECTOR=2048
OUT=${OUT:-$HOME/results/b1exp/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"

G() { bash "$VM/vmssh.sh" -- "$@"; }
now() { $BUILD/monons; } # host CLOCK_MONOTONIC ns (WSL realtime clock jumps)
sleep_until() { $BUILD/monons sleep_until "$1"; } # absolute CLOCK_MONOTONIC ns
log_ev() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >>"$SEG/events.tsv"; } # kind idx dir t0 t1 note
cleanup_bpf() {
	sudo $BT detach >/dev/null 2>&1
	pkill -INT -f "$BUILD/b1" 2>/dev/null
	sleep 0.3
}

start_loader() { # variant-dir ; waits until the program is in shm
	$BT load $BUILD/$1/b1 "$QEMU" $OFFS "$FIFO" >>"$SEG/loader.log" 2>&1 &
	local n=$(grep -c '\[b1\] attached' "$SEG/loader.log" 2>/dev/null)
	for _ in $(seq 250); do
		[ "$(grep -c '\[b1\] attached' "$SEG/loader.log")" -gt "$n" ] && return 0
		sleep 0.02
	done
	echo "loader $1 failed"; return 1
}

# ---------------- rule change implementations ----------------
DBG=0
r1_change() { # on|off
	local new=$((DBG + 1)) rule=""
	[ "$1" = on ] && rule=",\"inject-error\":[{\"event\":\"read_aio\",\"iotype\":\"read\",\"sector\":$PROBE_SECTOR,\"errno\":5,\"once\":false}]"
	local o
	o=$(python3 "$HERE/qmp.py" $VMDIR/vm1.qmp \
		"{\"execute\":\"blockdev-add\",\"arguments\":{\"driver\":\"blkdebug\",\"node-name\":\"vdc-dbg$new\",\"image\":\"vdc-file\"$rule}}" \
		"{\"execute\":\"blockdev-reopen\",\"arguments\":{\"options\":[{\"driver\":\"raw\",\"node-name\":\"vdc\",\"file\":\"vdc-dbg$new\"}]}}" \
		"{\"execute\":\"blockdev-del\",\"arguments\":{\"node-name\":\"vdc-dbg$DBG\"}}")
	CH_RC=$?
	DBG=$new
	CH_T0=$(awk '$1=="t0"{print $2}' <<<"$o")
	CH_T1=$(awk -v t0="$CH_T0" '$1=="ok"||$1=="ERR"{s+=$2} END{printf "%d", t0+s*1e6}' <<<"$o")
}
r2_n() { grep -c '^\[r2\] t=' "$SEG/loader.log" 2>/dev/null; }
r2_wait() { # previous reply count
	for _ in $(seq 250); do [ "$(r2_n)" -gt "$1" ] && return 0; sleep 0.01; done
	return 1
}
r2_obj() { echo $BUILD/b1-r2$1/.output/b1.bpf.o; }
start_r2loader() { # initial program: on|off
	$BT load $BUILD/b1-r2/r2loader "$QEMU" $OFFS "$FIFO" "$(r2_obj "$1")" \
		>>"$SEG/loader.log" 2>&1 &
	r2_wait 0 || { echo "r2loader failed"; return 1; }
}
# R2: detach -> replace the program (rule compiled in) -> attach again.
# The loader process stays alive (see r2loader.c for why).
r2_change() { # on|off
	CH_RC=0
	CH_T0=$(now)
	sudo $BT detach >/dev/null 2>&1 || CH_RC=1
	local n=$(r2_n)
	echo "load $(r2_obj "$1")" >"$FIFO"
	r2_wait "$n" || CH_RC=1
	grep -q FAILED <(tail -1 "$SEG/loader.log") && CH_RC=1
	sudo $BT attach "$QPID" >>"$SEG/attach.log" 2>&1 || CH_RC=1
	CH_T1=$(now)
}
# R4: agent preloaded at QEMU start (bpftime start); programs are swapped like
# R2 but the agent is told over its IPC socket -> no ptrace / Frida at all.
r4_change() { # on|off
	CH_RC=0
	CH_T0=$(now)
	python3 "$HERE/agentctl.py" "$QPID" detach >>"$SEG/attach.log" 2>&1 || CH_RC=1
	local n=$(r2_n)
	echo "load $(r2_obj "$1")" >"$FIFO"
	r2_wait "$n" || CH_RC=1
	grep -q FAILED <(tail -1 "$SEG/loader.log") && CH_RC=1
	python3 "$HERE/agentctl.py" "$QPID" refresh >>"$SEG/attach.log" 2>&1 || CH_RC=1
	CH_T1=$(now)
}
r3_change() { # on|off
	CH_RC=0
	CH_T0=$(now)
	if [ "$1" = on ]; then
		echo "set 0 dev=vdc op=read start=$PROBE_SECTOR end=$((PROBE_SECTOR + 7))" >"$FIFO"
	else
		echo "off 0" >"$FIFO"
	fi
	CH_T1=$(now)
}

segment() { # round method
	local R=$1 M=$2
	SEG="$OUT/r$R-$M"
	mkdir -p "$SEG"
	: >"$SEG/events.tsv"
	echo "=== round $R  $M  ($(date +%T))"
	NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
	cleanup_bpf
	local LAUNCH=""
	if [ $M = R4 ]; then # loader first, then QEMU with the agent LD_PRELOADed
		start_r2loader off || return 1
		LAUNCH=bpftime
	fi
	LAUNCHER=$LAUNCH VDC_BLKDEBUG=1 VCPUS=$VCPUS NAME=vm1 bash "$VM/start_vm.sh" >/dev/null
	bash "$VM/vmssh.sh" -w -- true || { echo "guest not reachable"; return 1; }
	QPID=$(cat $VMDIR/vm1.pid)
	DBG=0
	[ -n "$PIN" ] && taskset -a -c -p "$PIN" "$QPID" >/dev/null
	local thr0=$(ls /proc/$QPID/task | wc -l)

	case $M in
	R2) start_r2loader off || return 1 ;;
	R3) start_loader b1 || return 1 ;;
	esac
	# keep guest I/O-error printk off the (slow, emulated) serial console
	G 'sudo dmesg -n 1; sudo dmesg -C'
	G 'cat > /tmp/probe.py' <"$HERE/probe.py"
	python3 "$HERE/udp_listen.py" $PORT >"$SEG/probe.log" &
	local LST=$!
	G "sudo rm -f /tmp/b1_*.log /tmp/b1.json; \
	   sudo python3 /tmp/probe.py $((DUR + 1)) $PORT $((PROBE_SECTOR * 512)) >/tmp/probe.out 2>&1 & \
	   sudo fio --name=b1 --filename=/dev/vdc --rw=randread --bs=4k --direct=1 --ioengine=libaio \
	     --iodepth=$IODEPTH --numjobs=1 --offset=4m --runtime=$DUR --time_based=1 \
	     --write_lat_log=/tmp/b1 --log_avg_msec=0 --log_alternate_epoch=1 --log_alternate_epoch_clock_id=1 \
	     --output-format=json --output=/tmp/b1.json; wait" &
	local WL=$!
	local TS=$(now)

	local K=$((DUR / I - 1)) dir=off
	for k in $(seq 1 $K); do
		sleep_until $((TS + k * I * 1000000000))
		if [ $k = 1 ]; then # setup: attach once (rules off)
			local t0=$(now) rc=0
			[ $M = R2 ] || [ $M = R3 ] && { sudo $BT attach "$QPID" >>"$SEG/attach.log" 2>&1 || rc=1; }
			log_ev setup 0 - "$t0" "$(now)" "rc=$rc"
			continue
		fi
		[ $dir = on ] && dir=off || dir=on
		case $M in
		R1) r1_change $dir ;;
		R2) r2_change $dir ;;
		R3) r3_change $dir ;;
		R4) r4_change $dir ;;
		esac
		log_ev change $((k - 1)) $dir "$CH_T0" "$CH_T1" "rc=$CH_RC"
		printf '  change %2d %-3s cmd %7.1f ms  rc=%s\n' $((k - 1)) $dir \
			"$(awk -v a="$CH_T0" -v b="$CH_T1" 'BEGIN{print (b-a)/1e6}')" "$CH_RC"
	done
	wait $WL
	local alive=$(kill -0 "$QPID" 2>/dev/null && echo yes || echo NO)
	local thr1=$(ls /proc/$QPID/task 2>/dev/null | wc -l)
	kill $LST 2>/dev/null
	G 'cat /tmp/b1_lat.1.log' >"$SEG/lat.log"
	G 'cat /tmp/b1.json' >"$SEG/fio.json"
	G 'cat /tmp/probe.out; sudo dmesg | grep -c "I/O error, dev vdc"' >"$SEG/guest.txt"
	if [ $M = R3 ]; then echo stats >"$FIFO"; sleep 0.3; fi
	cp $VMDIR/vm1.qemu.log "$SEG/qemu.log" 2>/dev/null
	cleanup_bpf
	cat >"$SEG/meta.txt" <<-EOF
		round=$R method=$M dur=$DUR interval=$I iodepth=$IODEPTH vcpus=$VCPUS pin=$PIN
		qemu_alive_at_end=$alive threads_start=$thr0 threads_end=$thr1
	EOF
	echo "  qemu alive=$alive threads $thr0 -> $thr1"
	NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
}

# ---------------- main ----------------
bash "$CTRL/b1/build.sh" >/dev/null || exit 1
OFFS=$(bash "$CTRL/b1/offsets.sh" "$QEMU")
{
	echo "date=$(date -Is)"
	echo "host_kernel=$(uname -r)"
	echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
	echo "pku=$(grep -qw pku /proc/cpuinfo && echo yes || echo no)"
	echo "qemu=$(git -C "$QEMU_SRC" rev-parse --short HEAD)"
	echo "bpftime=$(git -C "$REPO" rev-parse --short HEAD) ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))"
	echo "fio=randread bs=4k direct=1 libaio iodepth=$IODEPTH numjobs=1 offset=4m runtime=$DUR"
	echo "rounds=$ROUNDS interval=$I methods=$METHODS"
} >"$OUT/env.txt"
cat "$OUT/env.txt"
for R in $(seq 1 "$ROUNDS"); do
	for M in $(shuf -e $METHODS); do
		segment "$R" "$M"
	done
done
python3 "$HERE/analyze.py" "$OUT"
echo "results in $OUT"
