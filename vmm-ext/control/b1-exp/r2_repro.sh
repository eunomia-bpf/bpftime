#!/usr/bin/env bash
# Repro/validation for R2 swaps while fio runs:
#   bpftime detach -> r2loader swaps program -> bpftime attach
# After each swap check the NEW program runs ("seen" grows) and the guest sees
# the rule of the program just attached (probe block read OK / EIO).
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
N=${N:-20}
OBJ() { echo $BUILD/b1-$1/.output/b1.bpf.o; }
G() { bash "$VM/vmssh.sh" -- "$@"; }
bash "$CTRL/b1/build.sh" >/dev/null || exit 1
OFFS=$(bash "$CTRL/b1/offsets.sh" "$QEMU")
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null; pkill -f "$BUILD/b1"; sleep 0.3
VDC_BLKDEBUG=1 NAME=vm1 bash "$VM/start_vm.sh" >/dev/null
bash "$VM/vmssh.sh" -w -- true || exit 1
QPID=$(cat $VMDIR/vm1.pid)
L=/tmp/r2repro-loader.log; : >$L
nl() { grep -c '^\[r2\] t=' $L; }
waitl() { for _ in $(seq 250); do [ "$(nl)" -gt "$1" ] && return 0; sleep 0.02; done; return 1; }
$BT load $BUILD/b1-r2/r2loader "$QEMU" $OFFS "$FIFO" "$(OBJ r2off)" >>$L 2>&1 &
waitl 0 || { cat $L; exit 1; }
G "sudo fio --name=x --filename=/dev/vdc --rw=randread --bs=4k --direct=1 --ioengine=libaio --iodepth=1 --offset=4m --runtime=$((N*4+20)) --time_based=1 >/dev/null" &
FIO=$!
sleep 2
sudo $BT attach $QPID >/dev/null 2>&1
ok=0; bad=0
for i in $(seq $N); do
	v=$([ $((i % 2)) = 1 ] && echo r2on || echo r2off)
	T0=$($BUILD/monons)
	sudo $BT detach >/dev/null 2>&1; d=$?
	n=$(nl); echo "load $(OBJ $v)" >"$FIFO"; waitl $n || echo "  loader no reply"
	sudo $BT attach $QPID >/dev/null 2>&1; a=$?
	ms=$(( ($($BUILD/monons) - T0) / 1000000 ))
	sleep 0.5
	echo stats >"$FIFO"; sleep 0.3
	s=$(grep -o 'stats global: seen=[0-9]*' $L | tail -1 | cut -d= -f2)
	p=$(G 'sudo dd if=/dev/vdc of=/dev/null bs=4k count=1 skip=256 iflag=direct status=none 2>/dev/null && echo OK || echo EIO')
	want=$([ $v = r2on ] && echo EIO || echo OK)
	if [ "${s:-0}" -gt 0 ] && [ "$p" = "$want" ]; then ok=$((ok+1)); r=PASS; else bad=$((bad+1)); r=FAIL; fi
	echo "swap $i -> $v  ${ms} ms  detach=$d attach=$a seen=$s probe=$p (want $want) $r"
done
echo "pass=$ok fail=$bad  QEMU alive: $(kill -0 $QPID && echo yes), threads $(ls /proc/$QPID/task | wc -l)"
wait $FIO
sudo $BT detach >/dev/null 2>&1; pkill -INT -f "$BUILD/b1"
