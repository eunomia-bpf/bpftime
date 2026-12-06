#!/usr/bin/env bash
# B1 correctness (spec 3.3): only matching requests fail, and the injected
# ratio is within ±2% of the configured permille.
#   for each PERMILLE in the list: rule on vdc reads with that permille,
#   guest fio randread N I/Os on vdc (continue_on_error), then compare
#     target ratio  vs  injected/seen (eBPF counters)  vs  fio error ratio.
#   fio is rate-limited (RATE IOPS) to keep the guest-visible EIO rate low
#   (QEMU 9.2 aborts at ~1000 EIO/s: monitor.c:381 race, see README-B.md).
# Also checks a sector-range rule: errors only inside [START, END].
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
PERMILLES=${PERMILLES:-"10 100 500"}
N=${N:-20000}
RATE=${RATE:-500}
G() { bash "$VM/vmssh.sh" -- "$@"; }
bash "$CTRL/b1/build.sh" >/dev/null || exit 1
OFFS=$(bash "$HERE/offsets.sh" "$QEMU")
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null; pkill -f "$BUILD/b1"; sleep 0.3
$BT load $BUILD/b1/b1 "$QEMU" $OFFS "$FIFO" >/tmp/acc-loader.log 2>&1 &
sleep 2
LAUNCHER=bpftime NAME=vm1 bash "$VM/start_vm.sh" >/dev/null
bash "$VM/vmssh.sh" -w -- true || exit 1
G 'sudo dmesg -n 1'
stats() { echo stats >"$FIFO"; sleep 0.5; grep -o "stats rule $1 .*" /tmp/acc-loader.log | tail -1; }
fio_run() { # extra fio args -> "<ios> <errors>"
	G "sudo fio --name=acc --filename=/dev/vdc --rw=randread --bs=4k --direct=1 --ioengine=libaio \
	   --iodepth=1 --number_ios=$N --rate_iops=$RATE --continue_on_error=all $* --output-format=json" |
		python3 -c 'import json,sys; t=sys.stdin.read(); j=json.loads(t[t.index("{"):])["jobs"][0]
print(j["read"]["total_ios"], j["total_err"])'  # total_ios already counts failed I/Os
}

echo "permille  target%  ebpf_injected/seen%  fio_err%   |diff| (pp)"
for P in $PERMILLES; do
	echo "set 0 dev=vdc op=read permille=$P" >"$FIFO"; sleep 0.3
	read -r IOS ERR <<<"$(fio_run)"
	S=$(stats 0)
	SEEN=$(sed -n 's/.*seen=\([0-9]*\).*/\1/p' <<<"$S")
	INJ=$(sed -n 's/.*injected=\([0-9]*\).*/\1/p' <<<"$S")
	echo "off 0" >"$FIFO"; sleep 0.3
	python3 -c "
t=$P/10; e=$INJ/$SEEN*100; f=$ERR/$IOS*100
print(f'{$P:8d}  {t:6.1f}   {e:17.2f}   {f:8.2f}   {abs(f-t):5.2f} {\"OK\" if abs(f-t)<=2 else \"OUT OF ±2pp\"}')"
done

# sector range: only [START,END] may fail. fio reads the whole disk;
# afterwards a full sequential read with continue_on_error tells which blocks failed.
START=${START:-409600}   # 200 MiB
END=${END:-411647}       # +1 MiB
# save the block we will rewrite later, so the ext4 on vdc stays intact
G "sudo dd if=/dev/vdc of=/tmp/acc-blk bs=4k count=1 skip=$((START / 8)) iflag=direct status=none"
echo "set 1 dev=vdc op=read start=$START end=$END" >"$FIFO"; sleep 0.3
echo "== sector-range rule [$START,$END]: per-1MiB-chunk read results"
G "for mb in 198 199 200 201 202; do
     sudo dd if=/dev/vdc of=/dev/null bs=1M count=1 skip=\$mb iflag=direct status=none 2>/dev/null \
       && echo \"  MiB \$mb: OK\" || echo \"  MiB \$mb: EIO\"; done"
echo "  expected: only MiB 200 fails (sectors $START..$END)"
echo "== write to the same range must still work (rule is op=read)"
G "sudo dd if=/tmp/acc-blk of=/dev/vdc bs=4k count=1 seek=$((START / 8)) oflag=direct status=none && echo '  write OK (same content written back)'"
echo "off all" >"$FIFO"; sleep 0.3
echo "QEMU alive: $(kill -0 "$(cat $VMDIR/vm1.pid)" && echo yes)"
pkill -INT -f "$BUILD/b1"
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
