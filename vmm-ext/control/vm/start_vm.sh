#!/usr/bin/env bash
# Start one guest following the team spec (section 1.1):
#   vda  system disk (qcow2 overlay)
#   vdb  null-co perf disk, latency-ns tunable, fio hits /dev/vdb
#   vdc  raw ext4 fault-injection disk
#   all three virtio-blk, each on its own iothread, rerror/werror=report
#
# Env knobs:
#   NAME=vm1  VCPUS=2  MEM=2048  LAT_NS=0  SSH_PORT=2222
#   ACCEL=kvm|tcg
#   LAUNCHER=""            plain QEMU
#   LAUNCHER="bpftime"     start QEMU under `bpftime start` (agent LD_PRELOADed)
#   MERGE=off|on           request-merging (A1 needs off)
#   VDC_BLKDEBUG=0|1       put a (rule-less) blkdebug node under vdc (B-1 / R1)
#   IOTHREADS=1|0         0 = QEMU default: virtio-blk served by the main loop (C1 contrast)
# QEMU pid -> $VMDIR/<NAME>.pid, serial log -> $VMDIR/<NAME>.serial.log,
# QMP socket -> $VMDIR/<NAME>.qmp   (VMDIR, QEMU: see ../env.sh)
set -euo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
NAME=${NAME:-vm1}
VCPUS=${VCPUS:-2}
MEM=${MEM:-2048}
LAT_NS=${LAT_NS:-0}
SSH_PORT=${SSH_PORT:-2222}
ACCEL=${ACCEL:-kvm}
LAUNCHER=${LAUNCHER:-}
MERGE=${MERGE:-off}
VDC_BLKDEBUG=${VDC_BLKDEBUG:-0}
IOTHREADS=${IOTHREADS:-1}
IOT() { if [ "$IOTHREADS" = 1 ]; then echo ",iothread=io-$1"; fi; } # per-disk iothread option
cd "$VMDIR"

ARGS=(
	-name "$NAME,debug-threads=on" -machine q35,accel="$ACCEL" -cpu "$([ "$ACCEL" = kvm ] && echo host || echo max)"
	-smp "$VCPUS" -m "$MEM"
	-display none -serial "file:$VMDIR/$NAME.serial.log"
	-pidfile "$VMDIR/$NAME.pid"
	-qmp "unix:$VMDIR/$NAME.qmp,server=on,wait=off"
	-netdev "user,id=n0,hostfwd=tcp:127.0.0.1:$SSH_PORT-:22" -device virtio-net-pci,netdev=n0
	-object iothread,id=io-vda -object iothread,id=io-vdb -object iothread,id=io-vdc
	-blockdev "driver=file,filename=$VMDIR/vda-$NAME.qcow2,node-name=vda-file"
	-blockdev "driver=qcow2,file=vda-file,node-name=vda"
	-device "virtio-blk-pci,id=vda,drive=vda$(IOT vda),bootindex=0,rerror=report,werror=report"
	-blockdev "driver=null-co,node-name=vdb,size=4294967296,read-zeroes=on,latency-ns=$LAT_NS"
	-device "virtio-blk-pci,id=vdb,drive=vdb$(IOT vdb),rerror=report,werror=report,request-merging=$MERGE"
	-blockdev "driver=file,filename=$VMDIR/vdc-$NAME.raw,node-name=vdc-file,cache.direct=off"
)
if [ "$VDC_BLKDEBUG" = 1 ]; then
	# R1: raw(vdc) -> blkdebug(vdc-dbg0, no rules) -> file. Rules are changed
	# at runtime by swapping the blkdebug node (b1-exp/run.sh, r1_change).
	ARGS+=(-blockdev "driver=blkdebug,image=vdc-file,node-name=vdc-dbg0"
		-blockdev "driver=raw,file=vdc-dbg0,node-name=vdc")
else
	ARGS+=(-blockdev "driver=raw,file=vdc-file,node-name=vdc")
fi
ARGS+=(
	-device "virtio-blk-pci,id=vdc,drive=vdc$(IOT vdc),rerror=report,werror=report,request-merging=$MERGE"
	-drive "file=$VMDIR/seed-$NAME.iso,format=raw,if=virtio,readonly=on"
)

rm -f "$VMDIR/$NAME.pid"
if [ "$LAUNCHER" = bpftime ]; then
	setsid nohup $BT start "$QEMU" "${ARGS[@]}" >"$VMDIR/$NAME.qemu.log" 2>&1 </dev/null &
else
	setsid nohup "$QEMU" "${ARGS[@]}" >"$VMDIR/$NAME.qemu.log" 2>&1 </dev/null &
fi
for _ in $(seq 50); do [ -s "$VMDIR/$NAME.pid" ] && break; sleep 0.2; done
echo "$NAME started, qemu pid $(cat "$VMDIR/$NAME.pid" 2>/dev/null || echo '?'), ssh -p $SSH_PORT ubuntu@127.0.0.1"
