#!/usr/bin/env bash
# ssh 進 L2。用法：./vm_ssh.sh            → 互動登入
#                   ./vm_ssh.sh "指令"     → 在 guest 執行指令
# guest 每次都是 snapshot，所以不記錄 host key。
exec ssh -p "${SSH_PORT:-2222}" \
  -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
  -o LogLevel=ERROR -o BatchMode=yes \
  user@127.0.0.1 "$@"
