#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Minimal QCOW2 v3 -> raw converter (plain, zero/sparse, and zlib-compressed clusters).
import struct, sys, zlib
# QCOW2 v3 descriptors: the low 56 bits carry the cluster offset, the top byte holds flags.
L2_OFF_MASK = (1 << 56) - 1
OFLAG_ZERO, OFLAG_COMP = 1, 1 << 62

def die(msg): sys.exit(f"qcow2_to_raw: {msg}")

def convert(src_path, dst_path, target_size):
    with open(src_path, "rb") as src:
        hdr = src.read(112)
        if len(hdr) < 112 or hdr[:4] != b"QFI\xfb": die("input is not a QCOW2 image")
        (_, ver, back_off, _, cbits, vsize, crypt, l1_sz, l1_off,
         _, _, _, _, incompat, _, _, _, _) = struct.unpack_from(">4sIQIIQIIQQIIQQQQII", hdr)
        if ver < 2 or crypt != 0 or (incompat & ~1): die("unsupported qcow2 version, encryption or feature bits")
        if back_off != 0: die("backing-file overlays are not supported")
        if not 9 <= cbits <= 30: die("invalid cluster_bits")
        csize = 1 << cbits; l2_cnt = csize // 8; out_size = target_size or vsize
        if out_size < vsize: die("target size smaller than virtual disk size")
        total = (vsize + csize - 1) // csize
        if l1_off == 0 or l1_sz < (total + l2_cnt - 1) // l2_cnt: die("L1 table does not cover the virtual disk")
        src.seek(l1_off); l1 = struct.unpack(f">{l1_sz}Q", src.read(l1_sz * 8))
        width, shift = cbits - 8, 70 - cbits
        off_mask, sec_mask = (1 << shift) - 1, (1 << width) - 1
        done = 0
        with open(dst_path, "wb") as dst:
            dst.truncate(out_size)
            for l1e in l1:
                if l1e == 0: done += min(l2_cnt, total - done); continue
                src.seek(l1e & L2_OFF_MASK)
                for l2e in struct.unpack(f">{l2_cnt}Q", src.read(csize)):
                    if done >= total: break
                    out_off = done * csize; done += 1
                    if l2e & OFLAG_COMP:
                        off = l2e & off_mask
                        clen = (((l2e >> shift) & sec_mask) + 1) * 512 - (off & 511)
                        if clen <= 0: die(f"invalid compressed extent at cluster {done - 1}")
                        src.seek(off); blob = src.read(clen)
                        if len(blob) != clen: die(f"truncated compressed cluster {done - 1}")
                        data = zlib.decompressobj(-15).decompress(blob)
                        if len(data) != csize: die(f"cluster {done - 1}: inflated {len(data)} bytes, expected {csize}")
                    elif l2e == 0 or (l2e & OFLAG_ZERO):
                        continue
                    else:
                        src.seek(l2e & L2_OFF_MASK); data = src.read(csize)
                        if len(data) != csize: die(f"truncated image: short cluster {done - 1}")
                    if out_size - out_off > 0: dst.seek(out_off); dst.write(data[:out_size - out_off])

if __name__ == "__main__":
    if len(sys.argv) < 3: die("usage: qcow2_to_raw.py input.qcow2 output.raw [target_bytes]")
    convert(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
