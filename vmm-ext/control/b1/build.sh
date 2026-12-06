#!/usr/bin/env bash
# Build everything B needs into $BUILD (see ../env.sh):
#   $BUILD/b1/b1          R3/R4: rules in a map (attach once, rulectl)
#   $BUILD/b1-r2on/       R2/R4: rule compiled in (EIO on reads of the probe block)
#   $BUILD/b1-r2off/      R2/R4: rule compiled in but disabled
#   $BUILD/b1-count/b1    C2 N3: count hits only
#   $BUILD/b1-r2/r2loader R2/R4: long-lived loader that swaps programs
#   $BUILD/monons         CLOCK_MONOTONIC helper for the experiment scripts
# Probe block = vdc sectors [PROBE_SECTOR, PROBE_SECTOR+7] (one 4 KiB block).
set -euo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$CTRL/b1"
PROBE_SECTOR=${PROBE_SECTOR:-2048}

build() { # dir  [defines...]
	local D=$BUILD/$1
	shift
	mkdir -p "$D"
	cp "$SRC"/b1.c "$SRC"/b1.h "$D"/
	{ for d in "$@"; do echo "#define ${d%%=*} ${d#*=}"; done; cat "$SRC"/b1.bpf.c; } >"$D"/b1.bpf.c
	cp $REPO/example/error-inject/attach_override.h "$D"/
	sed -e 's/^APPS = .*/APPS = b1/' -e 's/^all: .*/all: $(APPS)/' \
		-e "s#\.\./\.\./third_party#$REPO/third_party#g" \
		$REPO/example/error-inject/Makefile >"$D"/Makefile
	make -C "$D" -j"$(nproc)" >"$BUILD/build-$(basename "$D").log" 2>&1 ||
		{ tail -30 "$BUILD/build-$(basename "$D").log"; exit 1; }
	echo "built $D/b1"
}

FIX=("B1_FIXED_DEV=\"vdc\"" "B1_FIXED_OP=B1_OP_READ"
	"B1_FIXED_LO=${PROBE_SECTOR}ULL" "B1_FIXED_HI=$((PROBE_SECTOR + 7))ULL"
	"B1_FIXED_ERR=5")
build b1
build b1-r2on "B1_FIXED_ENABLED=1" "${FIX[@]}"
build b1-r2off "B1_FIXED_ENABLED=0" "${FIX[@]}"
build b1-count "B1_COUNT_ONLY=1" # C2 N3: count hits only, like the bpftrace probe
gcc -O2 -o $BUILD/monons "$CTRL/b1-exp/monons.c" && echo "built $BUILD/monons"
# R2 swapper: one long-lived loader that swaps the compiled-in-rule programs
mkdir -p $BUILD/b1-r2
gcc -g -O2 -Wall -I $BUILD/b1/.output -I "$SRC" "$CTRL/b1-exp/r2loader.c" \
	$BUILD/b1/.output/libbpf.a -lelf -lz -o $BUILD/b1-r2/r2loader &&
	echo "built $BUILD/b1-r2/r2loader"
