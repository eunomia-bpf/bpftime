#!/usr/bin/env bash
# Which QEMU threads does `bpftime attach` / `detach` actually stop, and for how long?
# VCPUS=4 bash who_stops.sh
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
VCPUS=${VCPUS:-4}
bash "$CTRL/b1/build.sh" >/dev/null || exit 1
OFFS=$(bash "$CTRL/b1/offsets.sh" "$QEMU")
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null; pkill -f "$BUILD/b1"; sleep 0.3
VCPUS=$VCPUS NAME=vm1 bash "$VM/start_vm.sh" >/dev/null
bash "$VM/vmssh.sh" -w -- true || exit 1
QPID=$(cat $VMDIR/vm1.pid)
$BT load $BUILD/b1/b1 "$QEMU" $OFFS "$FIFO" >/tmp/ws-loader.log 2>&1 &
sleep 2
for step in "attach(cold)" detach "attach(warm)" detach; do
	sudo python3 "$HERE/tstate.py" "$QPID" 3 >/tmp/ws.out &
	S=$!
	sleep 0.5
	case $step in attach*) sudo $BT attach "$QPID" >/dev/null 2>&1 ;; *) sudo $BT detach >/dev/null 2>&1 ;; esac
	wait $S
	echo "=== $step  (vCPUs=$VCPUS)"
	cat /tmp/ws.out
done
sudo $BT detach >/dev/null 2>&1; pkill -INT -f "$BUILD/b1"
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
