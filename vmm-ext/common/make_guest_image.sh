#!/usr/bin/env bash
# 建立 L2 測試 VM 的磁碟映像（只需要做一次）。
# 產生：$VM_DIR/guest.qcow2（已裝好 fio、可用 ssh key 登入、cloud-init 已關閉）
#   VM_DIR=路徑   映像存放位置（預設 ~/vmm-images）
#   SSH_PUBKEY=檔 要放進 guest 的公鑰（預設 ~/.ssh/id_ed25519.pub）
set -euo pipefail

QEMU="${QEMU:-$HOME/src/qemu/build/qemu-system-x86_64}"
VM_DIR="${VM_DIR:-$HOME/vmm-images}"
SSH_PUBKEY="${SSH_PUBKEY:-$HOME/.ssh/id_ed25519.pub}"
BASE_URL="https://cloud-images.ubuntu.com/noble/current/noble-server-cloudimg-amd64.img"
BASE="$VM_DIR/noble-server-cloudimg-amd64.img"
GUEST="$VM_DIR/guest.qcow2"

[ -x "$QEMU" ] || { echo "找不到 $QEMU，請先跑 build_qemu.sh" >&2; exit 1; }
[ -f "$SSH_PUBKEY" ] || { echo "找不到公鑰 $SSH_PUBKEY" >&2; exit 1; }
if [ -f "$GUEST" ]; then
  echo "$GUEST 已經存在。要重做的話先刪掉它。" >&2; exit 1
fi
mkdir -p "$VM_DIR"

# 1. 下載 Ubuntu 24.04 cloud image（只讀的底層映像）
[ -f "$BASE" ] || wget -O "$BASE" "$BASE_URL"

# 2. 在它上面建一層 20G 的 overlay，之後所有修改都寫在這層
qemu-img create -f qcow2 -F qcow2 -b "$BASE" "$GUEST" 20G

# 3. cloud-init 設定：建立 user、放 ssh key、裝 fio，做完自動關機
cat > "$VM_DIR/user-data" <<UD
#cloud-config
users:
  - name: user
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys:
      - $(cat "$SSH_PUBKEY")
ssh_pwauth: false
package_update: true
packages: [fio]
runcmd:
  - [systemctl, disable, --now, unattended-upgrades.service, apt-daily.timer, apt-daily-upgrade.timer]
  - [touch, /etc/cloud/cloud-init.disabled]
power_state:
  mode: poweroff
  timeout: 30
UD
cloud-localds "$VM_DIR/seed.img" "$VM_DIR/user-data"

# 4. 第一次開機（不加 snapshot=on，cloud-init 的結果才會留下來）
#    網卡和 MAC 要跟 run_vm.sh 一樣，不然之後開機網路會設定不起來
echo "第一次開機中，cloud-init 會更新套件並安裝 fio，約 5 到 15 分鐘。"
echo "想看進度：另開 terminal 執行 tail -f $VM_DIR/firstboot.log"
"$QEMU" -enable-kvm -cpu host -smp 2 -m 2G \
  -device ahci,id=ahci \
  -drive file="$GUEST",if=none,id=sys \
  -device ide-hd,drive=sys,bus=ahci.0 \
  -drive file="$VM_DIR/seed.img",if=none,id=seed,format=raw,readonly=on \
  -device ide-cd,drive=seed,bus=ahci.1 \
  -netdev user,id=n0 -device e1000,netdev=n0,mac=52:54:00:12:34:56 \
  -display none -serial file:"$VM_DIR/firstboot.log"

if grep -q "cloud-init.*finished" "$VM_DIR/firstboot.log"; then
  echo "完成：$GUEST"
else
  echo "VM 已關機，但 log 裡沒看到 cloud-init 完成的訊息，請檢查 $VM_DIR/firstboot.log" >&2
  exit 1
fi
