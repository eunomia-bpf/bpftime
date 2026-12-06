#!/usr/bin/env bash
# Experiment B-3 (C2): neighbour tax of tracing ONE VM on a multi-VM host.
# NVM VMs from the SAME qemu-system-x86_64 binary (same inode). Only VM1 is
# traced, on virtio_blk_rw_complete (hit once per I/O). All VMs run the same
# fio (randread 4k on vdb null-co) at the same time.
#   N0  no tracing
#   N1  bpftrace uprobe for all processes, predicate /pid == <VM1>/
#   N2  bpftrace -p <VM1>
#   N3  bpftime: a counting program (same work as the bpftrace probe)
#       live-attached to VM1 only
# Groups interleaved per round in random order (spec 1.3).
#
# Env: ROUNDS=5 NVM=4 RUNTIME=30 IODEPTH=1 VCPUS=2 MEM=2048 PIN=0|1 SETTLE=20 OUT=~/results/c2/<ts>
#      PIN=1: VM i pinned to host CPUs 2i,2i+1 (VM1 -> 2,3 ...)
# Output: $OUT/r<round>-<group>/vm<i>.json, then $OUT/c2.csv + summary.txt
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
ROUNDS=${ROUNDS:-5}
NVM=${NVM:-4}
RUNTIME=${RUNTIME:-30}
IODEPTH=${IODEPTH:-1}
VCPUS=${VCPUS:-2}
MEM=${MEM:-2048}
PIN=${PIN:-0}
OUT=${OUT:-$HOME/results/c2/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
port() { echo $((2221 + $1)); }
G() { local i=$1; shift; bash "$VM/vmssh.sh" -p "$(port "$i")" -- "$@"; }

# ---- start VMs
NAMES=$(for i in $(seq "$NVM"); do printf 'vm%d ' "$i"; done)
missing=$(for n in $NAMES; do [ -f $VMDIR/vda-$n.qcow2 ] || printf '%s ' "$n"; done)
[ -n "$missing" ] && bash "$VM/prepare_guest.sh" $missing >/dev/null
for i in $(seq "$NVM"); do
	NAME=vm$i bash "$VM/stop_vm.sh" >/dev/null
	NAME=vm$i SSH_PORT=$(port "$i") VCPUS=$VCPUS MEM=$MEM bash "$VM/start_vm.sh"
done
for i in $(seq "$NVM"); do
	bash "$VM/vmssh.sh" -p "$(port "$i")" -w -- true || { echo "vm$i not reachable"; exit 1; }
	if [ "$PIN" = 1 ]; then taskset -a -c -p "$((2 * i)),$((2 * i + 1))" "$(cat $VMDIR/vm$i.pid)" >/dev/null; fi
done
resolve_vm1() {
	Q1=$(cat $VMDIR/vm1.pid)
	# pid of VM1 as bpftrace's `pid` sees it (root PID namespace; differs from
	# $Q1 inside WSL, identical on a normal host)
	G 1 'sudo dd if=/dev/vdb of=/dev/null bs=4k count=200000 iflag=direct status=none' &
	local D=$!
	RP=$(sudo timeout 10 bpftrace -p "$Q1" -e "uprobe:$QEMU:virtio_blk_rw_complete { printf(\"%d\n\", pid); exit(); }" 2>/dev/null | grep -E '^[0-9]+$' | head -1)
	wait $D
	echo "VM1 qemu pid $Q1 (bpftrace sees $RP)"
	[ -n "$RP" ] || { echo "could not resolve VM1 pid for bpftrace"; exit 1; }
}
# After bpftime (Frida) attach+detach, the code page of the hooked function
# stays rwxp, and kernel uprobes silently skip writable mappings (see
# interact.sh). So VM1 is restarted after every N3 group.
restart_vm1() {
	NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
	NAME=vm1 SSH_PORT=$(port 1) VCPUS=$VCPUS MEM=$MEM bash "$VM/start_vm.sh" >/dev/null
	bash "$VM/vmssh.sh" -p "$(port 1)" -w -- true || { echo "vm1 not reachable"; exit 1; }
	if [ "$PIN" = 1 ]; then taskset -a -c -p 2,3 "$(cat $VMDIR/vm1.pid)" >/dev/null; fi
	sleep "${SETTLE:-20}" # let the fresh guest finish boot-time work before measuring
	resolve_vm1
}
resolve_vm1

bash "$CTRL/b1/build.sh" >/dev/null || exit 1
OFFS=$(bash "$CTRL/b1/offsets.sh" "$QEMU")
{
	echo "date=$(date -Is)"
	echo "host_kernel=$(uname -r)"
	echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
	echo "qemu=$(git -C "$QEMU_SRC" rev-parse --short HEAD)"
	echo "bpftime=$(git -C "$REPO" rev-parse --short HEAD) ($(git -C "$REPO" rev-parse --abbrev-ref HEAD))"
	echo "bpftrace=$(bpftrace --version)"
	sudo bpftrace --info 2>&1 | grep -i 'uprobe_multi' | tr -s ' ' | sed 's/^ */feature: /'
	echo "fio=randread bs=4k direct=1 libaio iodepth=$IODEPTH numjobs=1 runtime=$RUNTIME vdb null-co"
	echo "rounds=$ROUNDS nvm=$NVM vcpus=$VCPUS mem=$MEM pin=$PIN hook=virtio_blk_rw_complete"
} | tee "$OUT/env.txt"

TR=""
setup() { # group
	case $1 in
	N1) sudo bpftrace -e "uprobe:$QEMU:virtio_blk_rw_complete /pid == $RP/ { @hits = count(); }" >"$SEG/bt.out" 2>&1 & TR=$! ;;
	N2) sudo bpftrace -p "$Q1" -e "uprobe:$QEMU:virtio_blk_rw_complete { @hits = count(); }" >"$SEG/bt.out" 2>&1 & TR=$! ;;
	N3)
		$BT load $BUILD/b1-count/b1 "$QEMU" $OFFS "$FIFO" >"$SEG/loader.log" 2>&1 &
		for _ in $(seq 250); do grep -q '\[b1\] attached' "$SEG/loader.log" && break; sleep 0.02; done
		sudo $BT attach "$Q1" >"$SEG/attach.log" 2>&1
		;;
	esac
	if [ -n "$TR" ]; then
		for _ in $(seq 300); do grep -q Attaching "$SEG/bt.out" && break; sleep 0.05; done
	fi
	sleep 2
}
teardown() { # group
	case $1 in
	N1 | N2) sudo pkill -INT -f "bpftrace.*virtio_blk_rw_complete"; wait "$TR" 2>/dev/null; TR="" ;;
	N3)
		echo stats >"$FIFO"; sleep 0.3; sudo $BT detach >/dev/null 2>&1; pkill -INT -f "$BUILD/b1"; sleep 0.5
		restart_vm1
		;;
	esac
}

for R in $(seq "$ROUNDS"); do
	for GRP in $(shuf -e N0 N1 N2 N3); do
		SEG="$OUT/r$R-$GRP"
		mkdir -p "$SEG"
		echo "=== round $R $GRP ($(date +%T))"
		setup "$GRP"
		FIOS=()
		for i in $(seq "$NVM"); do
			G "$i" "sudo fio --name=c2 --filename=/dev/vdb --rw=randread --bs=4k --direct=1 --ioengine=libaio \
			  --iodepth=$IODEPTH --numjobs=1 --runtime=$RUNTIME --time_based=1 --output-format=json" \
				>"$SEG/vm$i.json" 2>/dev/null &
			FIOS+=($!)
		done
		wait "${FIOS[@]}" # only fio: tracer/loader jobs never exit on their own
		teardown "$GRP"
		alive=""
		for i in $(seq "$NVM"); do kill -0 "$(cat $VMDIR/vm$i.pid)" 2>/dev/null || alive="$alive vm$i-DEAD"; done
		[ -n "$alive" ] && echo "  CRASH:$alive"
		if [ -f "$SEG/bt.out" ]; then
			h=$(grep -o '@hits: [0-9]*' "$SEG/bt.out" | awk '{print $2}')
			echo "  bpftrace hits: ${h:-none}"
			[ "${h:-0}" -gt 0 ] || echo "  WARNING: kernel uprobe never fired in $GRP (results of this group invalid)"
		fi
	done
done
for i in $(seq "$NVM"); do NAME=vm$i bash "$VM/stop_vm.sh" >/dev/null; done
python3 "$HERE/c2_analyze.py" "$OUT"
echo "results in $OUT"
