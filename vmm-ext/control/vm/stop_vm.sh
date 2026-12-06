#!/usr/bin/env bash
# Stop a guest via QMP (falls back to kill). Usage: NAME=vm1 bash stop_vm.sh
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
NAME=${NAME:-vm1}
if [ -S "$VMDIR/$NAME.qmp" ]; then
	printf '{"execute":"qmp_capabilities"}\n{"execute":"quit"}\n' |
		timeout 3 socat - "UNIX-CONNECT:$VMDIR/$NAME.qmp" >/dev/null 2>&1 || true
fi
sleep 1
[ -f "$VMDIR/$NAME.pid" ] && kill "$(cat "$VMDIR/$NAME.pid")" 2>/dev/null || true
rm -f "$VMDIR/$NAME.pid"
echo "$NAME stopped"
