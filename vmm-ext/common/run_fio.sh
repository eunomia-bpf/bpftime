#!/usr/bin/env bash
# 在 L2 裡跑 fio，結果（JSON）存到 host 上。
# 用法：./run_fio.sh 輸出檔.json [runtime秒數] [iodepth] [job檔]
#   預設：runtime 30、iodepth 32、job 檔 fio/randread_4k.fio
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?用法：run_fio.sh 輸出檔.json [runtime] [iodepth] [job檔]}"
RUNTIME="${2:-30}"
IODEPTH="${3:-32}"
JOB="${4:-$HERE/fio/randread_4k.fio}"

"$HERE/vm_ssh.sh" "cat > /tmp/job.fio" < "$JOB"
"$HERE/vm_ssh.sh" "sudo env RUNTIME=$RUNTIME IODEPTH=$IODEPTH fio /tmp/job.fio --output-format=json" > "$OUT"
echo "fio 完成：$OUT"
