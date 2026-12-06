#!/usr/bin/env bash
# T5 smoke test: live attach / detach bpftime to a RUNNING QEMU while the guest
# runs fio on vdb. Reports: QEMU survives?, fio errors?, and the I/O stall
# around attach/detach from fio's per-I/O latency log.
#   fio 30 s:  t=10 s attach (B1 program, rules off)  t=20 s detach
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
B1=$BUILD/b1
G() { bash "$VM/vmssh.sh" -- "$@"; }
mono() { python3 -c 'import time;print(time.clock_gettime_ns(time.CLOCK_MONOTONIC))'; }

echo "== start vm1 with PLAIN qemu (no bpftime yet)"
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
pkill -f "$BUILD/b1" 2>/dev/null
NAME=vm1 bash "$VM/start_vm.sh"
bash "$VM/vmssh.sh" -w -- true || exit 1
QPID=$(cat $VMDIR/vm1.pid)
echo "qemu pid $QPID, threads: $(ls /proc/$QPID/task | wc -l)"

bash "$CTRL/b1/build.sh" >/dev/null || exit 1
echo "== loader: put B1 program into bpftime shm (rules all off)"
OFFS=$(bash "$CTRL/b1/offsets.sh" "$QEMU")
$BT load "$B1/b1" "$QEMU" $OFFS "$FIFO" >/tmp/t5-loader.log 2>&1 &
sleep 2

echo "== guest fio 30 s on vdb (randread 4k qd1, per-I/O latency log)"
G 'sudo rm -f /tmp/t5_lat*.log'
G 'sudo fio --name=t5 --filename=/dev/vdb --rw=randread --bs=4k --direct=1 --ioengine=libaio --iodepth=1 --runtime=30 --time_based=1 --write_lat_log=/tmp/t5 --log_avg_msec=0 --output-format=terse > /tmp/t5.terse 2>&1' &
FIO=$!
T_FIO=$(mono)
sleep 10
T_A0=$(mono)
sudo $BT attach "$QPID" >/tmp/t5-attach.log 2>&1
echo "attach exit=$?"
T_A1=$(mono)
sleep 10
T_D0=$(mono)
sudo $BT detach >/tmp/t5-detach.log 2>&1
echo "detach exit=$?"
T_D1=$(mono)
wait $FIO

ms() { echo $(( ($1 - T_FIO) / 1000000 )); }
echo "== host timeline (ms since fio launch; fio start lags by ssh ~100-300 ms)"
echo "attach cmd: $(ms $T_A0) -> $(ms $T_A1)  (took $(( (T_A1-T_A0)/1000000 )) ms)"
echo "detach cmd: $(ms $T_D0) -> $(ms $T_D1)  (took $(( (T_D1-T_D0)/1000000 )) ms)"
echo "== QEMU alive: $(kill -0 "$QPID" 2>/dev/null && echo yes || echo NO)"
echo "== fio result"
G 'cut -d";" -f5,8 /tmp/t5.terse | tr ";" " " | awk "{print \"fio errors=\"\$1\"  IOPS=\"\$2}"'
echo "== fio per-I/O latency: top 5 slowest I/Os (time_ms latency_us)"
G "sort -t, -k2 -n -r /tmp/t5_lat.1.log | head -5 | awk -F, '{printf \"  t=%d ms  lat=%.1f us\n\", \$1, \$2/1000}'"
echo "== I/Os slower than 1 ms, bucketed per second"
G "awk -F, '\$2>1000000{c[int(\$1/1000)]++} END{for(s in c) printf \"  second %d: %d slow I/Os\n\", s, c[s]}' /tmp/t5_lat.1.log | sort -k2 -n"
echo "== largest gap between consecutive I/O completions (stall)"
G "awk -F, 'NR>1{g=\$1-p; if(g>m){m=g;at=p}} {p=\$1} END{printf \"  max gap %d ms at t=%d ms\n\", m, at}' /tmp/t5_lat.1.log"
echo "== attach log"; tail -3 /tmp/t5-attach.log
echo "== detach log"; tail -3 /tmp/t5-detach.log
echo "== b1 stats while attached"; echo stats > "$FIFO"; sleep 0.5; grep -o '\[b1\] stats global.*' /tmp/t5-loader.log | tail -1
pkill -INT -f "$BUILD/b1"
