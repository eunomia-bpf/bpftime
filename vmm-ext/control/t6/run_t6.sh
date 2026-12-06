#!/usr/bin/env bash
# Build & run T6 (needs the arg-rewrite commit in attach/frida_uprobe_attach_impl). Usage: bash run_t6.sh uprobe|override [seconds]
set -uo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
MODE="${1:-uprobe}"
SECS="${2:-4}"
SRC="$(cd "$(dirname "$0")" && pwd)"
DST=$BUILD/t6
export PATH=$PATH:$BPFTIME_HOME

mkdir -p "$DST"
cp "$SRC"/victim.c "$SRC"/t6.c "$SRC"/t6.bpf.c "$DST"/
cp $REPO/example/error-inject/attach_override.h "$DST"/
sed -e "s#\.\./\.\./third_party#$REPO/third_party#g" -e 's/^APPS = .*/APPS = t6/' -e 's/gcc victim.c -o victim -Wall -g/gcc victim.c -o victim -Wall -g -O2/' \
	$REPO/example/error-inject/Makefile >"$DST"/Makefile
make -C "$DST" -j"$(nproc)" >/tmp/t6-build.log 2>&1 || { tail -30 /tmp/t6-build.log; exit 1; }

cd "$DST"
rm -f /tmp/t6-loader.log /tmp/t6-victim.log
bpftime load ./t6 "$MODE" ./victim >/tmp/t6-loader.log 2>&1 &
LOADER=$!
sleep 2
timeout "$SECS" bpftime start ./victim >/tmp/t6-victim.log 2>&1
kill -INT $LOADER 2>/dev/null; wait $LOADER 2>/dev/null

echo "===== loader ($MODE) ====="; grep '^\[t6\]' /tmp/t6-loader.log | tail -3
echo "===== victim ====="; grep '^\[victim\]' /tmp/t6-victim.log | tail -4
if grep -q 'ret=-5' /tmp/t6-victim.log; then
	echo "RESULT($MODE): ret WAS rewritten -> T6 PASS"
else
	echo "RESULT($MODE): ret NOT rewritten -> T6 FAIL"
fi
