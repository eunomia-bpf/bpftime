#!/usr/bin/env bash
# Does a kernel uprobe (bpftrace) on virtio_blk_rw_complete still fire in a QEMU
# that bpftime was attached to and then detached from?
#   1. fresh QEMU: bpftrace -p count during guest I/O        (expect hits > 0)
#   2. bpftime attach + detach
#   3. bpftrace -p count again                               (hits?)
#   4. compare the first bytes of virtio_blk_rw_complete in memory vs the file,
#      and the permissions of the mapping holding it (uprobes skip VM_WRITE vmas:
#      kernel/events/uprobes.c valid_vma())
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
VM="$HERE/../vm"
G() { bash "$VM/vmssh.sh" -- "$@"; }
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null; pkill -f "$BUILD/b1"
NAME=vm1 bash "$VM/start_vm.sh" >/dev/null
bash "$VM/vmssh.sh" -w -- true || exit 1
Q=$(cat $VMDIR/vm1.pid)
OFF=$(nm "$QEMU" | awk '$3=="virtio_blk_rw_complete"{print $1}')
BASE=$(awk -v f="$QEMU" '$6==f && $3=="00000000"{print $1; exit}' /proc/$Q/maps | cut -d- -f1)
bytes() { sudo python3 -c "
import sys; a=int('$BASE',16)+int('$OFF',16)
f=open('/proc/$Q/mem','rb'); f.seek(a); print(f.read(16).hex(' '))"; }
perm() { # permissions of the mapping that holds virtio_blk_rw_complete
	sudo python3 -c "
a=int('$BASE',16)+int('$OFF',16)
for l in open('/proc/$Q/maps'):
    r,perm=l.split()[:2]; lo,hi=(int(x,16) for x in r.split('-'))
    if lo<=a<hi: print(perm, r, l.split()[-1] if len(l.split())>5 else '[anon]')"; }
count() {
	G 'sudo dd if=/dev/vdb of=/dev/null bs=4k count=100000 iflag=direct status=none' &
	local D=$!
	sudo timeout 4 bpftrace -p "$Q" -e "uprobe:$QEMU:virtio_blk_rw_complete { @hits = count(); }" 2>&1 |
		grep -o '@hits: [0-9]*' || echo "@hits: (none printed)"
	wait $D
}
echo "file bytes:   $(xxd -s $((16#$OFF)) -l 16 -p "$QEMU" | sed 's/../& /g')"
echo "memory bytes: $(bytes)   mapping: $(perm)"
echo "== 1. fresh QEMU";               count
bash "$CTRL/b1/build.sh" >/dev/null || exit 1
OFFS=$(bash "$CTRL/b1/offsets.sh" "$QEMU")
$BT load $BUILD/b1/b1 "$QEMU" $OFFS "$FIFO" >/tmp/ia-loader.log 2>&1 &
sleep 2
sudo $BT attach "$Q" >/dev/null 2>&1
echo "== attached:   memory bytes: $(bytes)   mapping: $(perm)"
sudo $BT detach >/dev/null 2>&1
sleep 1
echo "== detached:   memory bytes: $(bytes)   mapping: $(perm)"
echo "== 3. after bpftime attach+detach"; count
pkill -INT -f "$BUILD/b1"
NAME=vm1 bash "$VM/stop_vm.sh" >/dev/null
