#!/usr/bin/env bash
# B1 end-to-end demo / correctness check (run as the normal user):
#  1. build b1 (b1/build.sh), read QEMU struct offsets
#  2. bpftime load b1 (attach once), start vm1 under bpftime
#  3. guest: mount vdc, write OK  -> rule on -> write/read fails, dmesg I/O error
#  4. rule off -> umount/mount again, I/O OK. VM never restarts.
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
B1=$BUILD/b1
export PATH=$PATH:$BPFTIME_HOME
G() { bash "$VM/vmssh.sh" -- "$@"; }
step() { echo; echo "=== $*"; }

step "build b1"
bash "$CTRL/b1/build.sh" >/dev/null || exit 1
OFFS=$(bash "$HERE/offsets.sh" "$QEMU")
echo "offsets: $OFFS"

step "start b1 loader (attach once) and vm1 under bpftime"
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
pkill -f "$BUILD/b1" 2>/dev/null; sleep 0.5
$BT load "$B1/b1" "$QEMU" $OFFS "$FIFO" >/tmp/b1-loader.log 2>&1 &
sleep 2
grep -o '\[b1\] attached.*' /tmp/b1-loader.log || { tail -20 /tmp/b1-loader.log; exit 1; }
LAUNCHER=bpftime NAME=vm1 bash "$VM/start_vm.sh"
echo "waiting for guest (first boot runs cloud-init + installs fio, can take a few minutes)..."
bash "$VM/vmssh.sh" -w -- true || { echo "guest not reachable"; tail -20 $VMDIR/vm1.serial.log; exit 1; }
G lsblk -o NAME,SIZE,TYPE,MOUNTPOINT

step "baseline: mount vdc, write + read OK"
# commit=1: ext4 commits its journal every second, so a failing sector range
# hits journal/metadata writes quickly -> jbd2 aborts -> fs goes read-only.
G 'sudo mkdir -p /mnt/vdc; sudo umount /mnt/vdc 2>/dev/null; sudo dmesg -C; sudo mount -o errors=remount-ro,commit=1 /dev/vdc /mnt/vdc && sudo dd if=/dev/urandom of=/mnt/vdc/a bs=4k count=256 oflag=direct status=none && sudo dd if=/mnt/vdc/a of=/dev/null bs=4k iflag=direct status=none && echo BASELINE_OK'
G 'grep " /mnt/vdc " /proc/mounts'

step "rule ON: writes to vdc sectors [0, 2097151] (whole 1 GiB disk) -> EIO"
bash "$HERE/rulectl.sh" set 0 dev=vdc op=write start=0 end=2097151 permille=1000 err=5
sleep 0.5
# keep doing metadata updates until ext4 notices the aborted journal and
# remounts read-only (it does so on the next journal start, not immediately)
G 'for i in $(seq 10); do
     sudo sh -c "echo hello > /mnt/vdc/b$i; sync" 2>/dev/null
     # (guest kernel 6.8 keeps "rw" in /proc/mounts after the emergency
     #  remount, so detect it from the kernel log instead)
     if sudo dmesg | grep -q "Remounting filesystem read-only"; then echo "ext4 remounted READ-ONLY after ~${i} s"; break; fi
     sleep 1
   done'
G 'sudo dmesg | grep -iE "I/O error|Aborting journal|Detected aborted|Remounting|read-only" | tail -8'
G 'touch_out=$(sudo touch /mnt/vdc/c 2>&1); echo "new file on vdc: ${touch_out:-OK (unexpected)}"'
bash "$HERE/rulectl.sh" stats; sleep 0.3

step "rule OFF -> remount, I/O recovers (VM never restarted)"
bash "$HERE/rulectl.sh" off all; sleep 0.3
G 'sudo umount /mnt/vdc; sudo fsck.ext4 -fy /dev/vdc >/dev/null 2>&1; sudo mount /dev/vdc /mnt/vdc && sudo dd if=/dev/zero of=/mnt/vdc/c bs=4k count=16 oflag=direct status=none && echo RECOVERED_OK'
G 'grep " /mnt/vdc " /proc/mounts'

step "isolation: rule on vdc must not touch vda/vdb"
bash "$HERE/rulectl.sh" set 1 dev=vdc op=any permille=1000; sleep 0.3
G 'sudo dd if=/dev/vdb of=/dev/null bs=4k count=1000 iflag=direct status=none && echo VDB_OK; sudo dd if=/dev/vda of=/dev/null bs=4k count=1000 iflag=direct status=none && echo VDA_OK; sudo dd if=/dev/vdc of=/dev/null bs=4k count=10 skip=1000 iflag=direct status=none; echo "vdc read exit=$? (expect 1)"'
bash "$HERE/rulectl.sh" off all; sleep 0.3
bash "$HERE/rulectl.sh" stats; sleep 0.5

step "loader log"
grep -o '\[b1\].*' /tmp/b1-loader.log
echo "QEMU still alive: $(kill -0 "$(cat $VMDIR/vm1.pid)" 2>/dev/null && echo yes || echo NO)"
