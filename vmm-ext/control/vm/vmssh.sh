#!/usr/bin/env bash
# Run a command in a guest:  bash vmssh.sh [-p PORT] [-w] -- cmd...
#   -w  wait (up to 300 s) until cloud-init finished (fio installed)
set -euo pipefail
PORT=2222
WAIT=0
while [ $# -gt 0 ]; do
	case "$1" in
	-p) PORT=$2; shift 2 ;;
	-w) WAIT=1; shift ;;
	--) shift; break ;;
	*) break ;;
	esac
done
SSH=(ssh -q -p "$PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=3 ubuntu@127.0.0.1)
if [ $WAIT = 1 ]; then
	for i in $(seq 100); do
		"${SSH[@]}" test -f /var/lib/guest-ready 2>/dev/null && break
		sleep 3
	done
fi
[ $# -gt 0 ] && exec "${SSH[@]}" "$@"
