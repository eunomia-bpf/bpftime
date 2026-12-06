#!/usr/bin/env bash
# 開 L2 測試 VM，等到 ssh 可以連線才結束。所有參數都用環境變數控制：
#   LAT_NS=0          null-co 每個 request 的模擬延遲（ns）
#   SMP=2  MEM=2G     L2 的 vCPU 數和記憶體
#   SSH_PORT=2222     ssh 轉發的 port
#   QEMU_WRAPPER=     放在 QEMU 前面的指令，例如 "bpftime start"（G3–G5 用）
#   QEMU_EXTRA=       額外的 QEMU 參數，例如 G1 的 "-trace events=...,file=..."
#   WAIT_SSH=1        設 0 就不等 ssh
# 關機用 stop_vm.sh。每次開機都是乾淨狀態（snapshot=on）。
set -euo pipefail

USER_HOME="$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)"
QEMU="${QEMU:-$USER_HOME/src/qemu/build/qemu-system-x86_64}"
VM_DIR="${VM_DIR:-$USER_HOME/vmm-images}"
LAT_NS="${LAT_NS:-0}"
SMP="${SMP:-2}"
MEM="${MEM:-2G}"
SSH_PORT="${SSH_PORT:-2222}"
WAIT_SSH="${WAIT_SSH:-1}"
PIDFILE="$VM_DIR/qemu.pid"
HERE="$(cd "$(dirname "$0")" && pwd)"

[ -f "$VM_DIR/guest.qcow2" ] || { echo "找不到 guest.qcow2，請先跑 make_guest_image.sh" >&2; exit 1; }
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "已經有一台 VM 在跑（pid $(cat "$PIDFILE")），請先執行 stop_vm.sh" >&2; exit 1
fi
rm -f "$PIDFILE" "$VM_DIR/qemu.log" "$VM_DIR/serial.log"

# 系統碟掛 AHCI、網卡用 e1000：整台 VM 只有 null-co 這一個 virtio 裝置
# request-merging=off：每個 request 各自呼叫一次 blk_aio_preadv，才能用 req 指標串起來
# poll-max-ns=0：關掉 iothread polling，guest 每次都會送 kick
# shellcheck disable=SC2086
${QEMU_WRAPPER:-} "$QEMU" -enable-kvm -cpu host -smp "$SMP" -m "$MEM" \
  -object iothread,id=io0,poll-max-ns=0 \
  -device ahci,id=ahci \
  -drive file="$VM_DIR/guest.qcow2",if=none,id=sys,snapshot=on \
  -device ide-hd,drive=sys,bus=ahci.0 \
  -blockdev driver=null-co,node-name=nullblk,size=8589934592,read-zeroes=on,latency-ns="$LAT_NS" \
  -device virtio-blk-pci,drive=nullblk,iothread=io0,request-merging=off,rerror=report,werror=report \
  -netdev user,id=n0,hostfwd=tcp:127.0.0.1:"$SSH_PORT"-:22 \
  -device e1000,netdev=n0,mac=52:54:00:12:34:56 \
  -display none -serial file:"$VM_DIR/serial.log" \
  -pidfile "$PIDFILE" ${QEMU_EXTRA:-} \
  > "$VM_DIR/qemu.log" 2>&1 &
LAUNCH_PID=$!

[ "$WAIT_SSH" = 1 ] || exit 0
for i in $(seq 1 120); do
  # QEMU 寫出 pidfile 之後就看 QEMU 本身，之前先看剛啟動的那個程序
  if [ -s "$PIDFILE" ]; then pid="$(cat "$PIDFILE")"; else pid="$LAUNCH_PID"; fi
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "QEMU 結束了，沒有成功開機。qemu.log：" >&2
    cat "$VM_DIR/qemu.log" >&2
    exit 1
  fi
  if SSH_PORT="$SSH_PORT" "$HERE/vm_ssh.sh" -o ConnectTimeout=2 true 2>/dev/null; then
    echo "VM 已開機（QEMU pid $(cat "$PIDFILE")），ssh port $SSH_PORT，花了約 $((i * 2)) 秒"
    exit 0
  fi
  sleep 2
done
echo "等了 240 秒還連不上 ssh，請檢查 $VM_DIR/serial.log" >&2
exit 1
