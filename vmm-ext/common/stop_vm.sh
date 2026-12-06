#!/usr/bin/env bash
# 關掉 run_vm.sh 開的 VM：先請 guest 正常關機，30 秒內沒關就強制結束。
set -euo pipefail
USER_HOME="$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)"
VM_DIR="${VM_DIR:-$USER_HOME/vmm-images}"
PIDFILE="$VM_DIR/qemu.pid"
HERE="$(cd "$(dirname "$0")" && pwd)"

[ -f "$PIDFILE" ] || { echo "沒有正在執行的 VM"; exit 0; }
pid="$(cat "$PIDFILE")"
kill -0 "$pid" 2>/dev/null || { rm -f "$PIDFILE"; echo "沒有正在執行的 VM"; exit 0; }

"$HERE/vm_ssh.sh" -o ConnectTimeout=3 "sudo poweroff" 2>/dev/null || true
for _ in $(seq 1 30); do
  kill -0 "$pid" 2>/dev/null || { rm -f "$PIDFILE"; echo "VM 已關機"; exit 0; }
  sleep 1
done
kill "$pid" 2>/dev/null || true
sleep 2
kill -9 "$pid" 2>/dev/null || true
rm -f "$PIDFILE"
echo "VM 沒有正常關機，已強制結束"
