#!/usr/bin/env bash
# Boot vm1 with plain QEMU (no bpftime), wait for cloud-init, show disks, quick fio on vdb.
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
VM="$(cd "$(dirname "$0")" && pwd)"
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
NAME=vm1 bash "$VM/start_vm.sh"
T0=$(date +%s)
bash "$VM/vmssh.sh" -w -- true || { echo "guest not reachable"; tail -30 $VMDIR/vm1.serial.log; exit 1; }
echo "guest ready after $(( $(date +%s) - T0 )) s"
bash "$VM/vmssh.sh" -- 'uname -r; lsblk -o NAME,SIZE,TYPE; which fio'
bash "$VM/vmssh.sh" -- 'sudo fio --name=t --filename=/dev/vdb --rw=randread --bs=4k --direct=1 --ioengine=libaio --iodepth=1 --runtime=5 --time_based=1 --output-format=terse' |
	awk -F';' '{printf "fio vdb randread qd1 5s: IOPS=%s  mean_lat=%s us\n", $8, $40}'
