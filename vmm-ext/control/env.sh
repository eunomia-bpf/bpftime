# Shared settings for every script under vmm-ext/control (source it, don't run it).
# Every value can be overridden from the environment.
#   QEMU          QEMU binary (default: the one vmm-ext/common/build_qemu.sh builds)
#   BPFTIME_SRC   bpftime source tree with third_party/ (default: this repository)
#   BPFTIME_HOME  installed bpftime CLI + agent (default: ~/.bpftime, from `make release`)
#   VMDIR         B's guest images, pid files, QMP sockets (default: ~/vmm-images/control)
#   CTRL_BUILD    where B's eBPF programs and helpers are built (default: control/.build)
CTRL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_HOME="$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)"
REPO="${BPFTIME_SRC:-$(cd "$CTRL/../.." && pwd)}"
QEMU="${QEMU:-$USER_HOME/src/qemu/build/qemu-system-x86_64}"
QEMU_SRC="$(cd "$(dirname "$QEMU")/.." 2>/dev/null && pwd || true)" # only for recording the commit
BPFTIME_HOME="${BPFTIME_HOME:-$USER_HOME/.bpftime}"
BT="$BPFTIME_HOME/bpftime -i $BPFTIME_HOME"
VMDIR="${VMDIR:-$USER_HOME/vmm-images/control}"
BUILD="${CTRL_BUILD:-$CTRL/.build}"
FIFO="$VMDIR/rulectl.fifo"
export QEMU VMDIR
