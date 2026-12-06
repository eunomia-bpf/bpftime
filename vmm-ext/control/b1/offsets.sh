#!/usr/bin/env bash
# Print the 4 struct offsets b1 needs, read from QEMU's DWARF debug info.
# Output: "<off_req_dev> <off_req_sector> <off_req_type> <off_dev_id> <off_dev_parent_bus> <off_bus_parent>"
set -euo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
QEMU=${1:-$QEMU}
gdb -batch -nx "$QEMU" \
	-ex 'p/d (long)&((VirtIOBlockReq*)0)->dev' \
	-ex 'p/d (long)&((VirtIOBlockReq*)0)->sector_num' \
	-ex 'p/d (long)&((VirtIOBlockReq*)0)->out.type' \
	-ex 'p/d (long)&((DeviceState*)0)->id' \
	-ex 'p/d (long)&((DeviceState*)0)->parent_bus' \
	-ex 'p/d (long)&((BusState*)0)->parent' 2>/dev/null |
	sed -n 's/^\$[0-9]* = //p' | tr '\n' ' '
echo
