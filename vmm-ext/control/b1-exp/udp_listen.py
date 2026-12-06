#!/usr/bin/env python3
"""Host side of probe.py: udp_listen.py <port>  ->  "<host CLOCK_MONOTONIC ns> <payload>" per line."""
import socket
import sys
import time

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("127.0.0.1", int(sys.argv[1])))
while True:
    data = s.recv(256)
    t = time.monotonic_ns()
    sys.stdout.write(f"{t} {data.decode()}\n")
    sys.stdout.flush()
