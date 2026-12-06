#!/usr/bin/env bash
# rulectl: change B1 fault-injection rules without re-attaching anything.
#   rulectl.sh set 0 dev=vdc op=write start=0 end=2048 permille=1000 err=5
#   rulectl.sh off 0 | off all
#   rulectl.sh stats
# Prints the CLOCK_MONOTONIC send time (ns) for effect-latency measurement.
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
FIFO=${RULECTL_FIFO:-$FIFO}
[ -p "$FIFO" ] || { echo "rulectl: $FIFO not found (is b1 loader running?)" >&2; exit 1; }
T=$(python3 -c 'import time;print(time.clock_gettime_ns(time.CLOCK_MONOTONIC))')
echo "$*" >"$FIFO"
echo "rulectl: t=$T sent: $*"
