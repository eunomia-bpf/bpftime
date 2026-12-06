#!/usr/bin/env bash
# Prepare guest images in $VMDIR (default ~/vmm-images/control; run as the normal user).
#   base.img       Ubuntu 24.04 cloud image (read-only backing file)
#   vda-<name>.qcow2  per-VM system disk (overlay on base.img)
#   vdc-<name>.raw    per-VM fault-injection disk, ext4, 1 GiB
#   seed-<name>.iso   cloud-init: user ubuntu, ssh key, installs fio
# Usage: bash prepare_guest.sh [vm-name ...]   (default: vm1)
set -euo pipefail
. "$(cd "$(dirname "$0")" && pwd)/../env.sh"
mkdir -p "$VMDIR"
cd "$VMDIR"
NAMES=("$@")
[ ${#NAMES[@]} -eq 0 ] && NAMES=(vm1)

IMG_URL=https://cloud-images.ubuntu.com/minimal/releases/noble/release/ubuntu-24.04-minimal-cloudimg-amd64.img
[ -f base.img ] || { echo "downloading base image"; wget -q -O base.img.part "$IMG_URL" && mv base.img.part base.img; }
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -q -t ed25519 -N '' -f ~/.ssh/id_ed25519
PUBKEY=$(cat ~/.ssh/id_ed25519.pub)

for NAME in "${NAMES[@]}"; do
	[ -f "vda-$NAME.qcow2" ] || qemu-img create -q -f qcow2 -F qcow2 -b base.img "vda-$NAME.qcow2" 10G
	if [ ! -f "vdc-$NAME.raw" ]; then
		truncate -s 1G "vdc-$NAME.raw"
		mkfs.ext4 -q -F -L faultdisk "vdc-$NAME.raw"
	fi
	cat >"user-data-$NAME" <<EOF
#cloud-config
hostname: $NAME
users:
  - name: ubuntu
    sudo: ALL=(ALL) NOPASSWD:ALL
    shell: /bin/bash
    ssh_authorized_keys: [ "$PUBKEY" ]
package_update: true
packages: [fio]
runcmd:
  - [ mkdir, -p, /mnt/vdc ]
  - [ touch, /var/lib/guest-ready ]
EOF
	cloud-localds "seed-$NAME.iso" "user-data-$NAME"
	echo "prepared $NAME"
done
ls -lh "$VMDIR"
