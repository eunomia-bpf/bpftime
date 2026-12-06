#!/usr/bin/env bash
# ssh 進 L2。用法：./vm_ssh.sh            → 互動登入
#                   ./vm_ssh.sh "指令"     → 在 guest 執行指令
# guest 每次都是 snapshot，所以不記錄 host key。
# 用 sudo 執行時，仍然使用你自己的 ssh key（root 沒有放進 guest 的 key）。
USER_HOME="$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)"
exec ssh -p "${SSH_PORT:-2222}" -i "${SSH_KEY:-$USER_HOME/.ssh/id_ed25519}" \
  -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o LogLevel=ERROR -o BatchMode=yes \
  user@127.0.0.1 "$@"
