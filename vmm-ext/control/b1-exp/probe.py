#!/usr/bin/env python3
"""Guest-side probe for experiment B-1 (runs inside the VM as root).

    probe.py <duration_s> <host_udp_port> <byte_offset> [device]
    probe.py <duration_s> <host_udp_port> -1        (clock-sync packets only)

Reads ONE 4 KiB block (O_DIRECT) of the fault-injection disk every ~1 ms.
Sends a UDP datagram to the host (slirp: 10.0.2.2 == host 127.0.0.1):
  - immediately when the read result flips OK<->EIO   (kind T)
  - every 100 ms otherwise                            (kind S, clock sync)
Payload: "<seq> <guest CLOCK_MONOTONIC ns> <ok 1|0> <T|S>"
The host stamps arrival with its own clock: arrival of the first T packet
after a rule change = effect time; min(host - guest) over all packets gives
the guest->host clock offset used to align fio's latency log.
"""
import mmap
import os
import socket
import sys
import time

dur, port, off = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
dev = sys.argv[4] if len(sys.argv) > 4 else "/dev/vdc"
if off < 0:
    # sync-only mode (C1): no disk reads, just a clock-sync packet every 100 ms
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    end, seq = time.monotonic() + dur, 0
    while time.monotonic() < end:
        now = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        s.sendto(f"{seq} {now} 1 S".encode(), ("10.0.2.2", port))
        seq += 1
        time.sleep(0.1)
    sys.exit(0)
fd = os.open(dev, os.O_RDONLY | os.O_DIRECT)
buf = mmap.mmap(-1, 4096)
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
dst = ("10.0.2.2", port)
state, seq, last, n, nerr = None, 0, 0, 0, 0
end = time.monotonic() + dur
while time.monotonic() < end:
    try:
        os.preadv(fd, [buf], off)
        ok = 1
    except OSError:
        ok = 0
        nerr += 1
    n += 1
    now = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    if ok != state or now - last > 100_000_000:
        kind = "T" if ok != state else "S"
        s.sendto(f"{seq} {now} {ok} {kind}".encode(), dst)
        seq += 1
        last = now
        state = ok
    # While reads fail, poll slowly: every guest-visible EIO makes QEMU queue a
    # (rate-limited) BLOCK_IO_ERROR event from the iothread, and at ~1000/s we
    # hit a QEMU 9.2 race (monitor.c:381 assert timer_pending) that aborts QEMU.
    # Effect time of rule ON keeps 1 ms resolution; rule OFF gets ~20 ms.
    time.sleep(0.001 if ok else 0.02)
print(f"probe done: reads={n} eio={nerr}", flush=True)
