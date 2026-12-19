#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""End-to-end test for attach-only bpftime-remote-host on Linux and macOS."""
import glob
import json
import os
import platform
import socket
import struct
import subprocess
import sys
import time

TOKEN, RING_VM, PERF_MAP_VM = "a" * 64, 9001, 9002


def insn(code, dst=0, src=0, off=0, imm=0):
    return struct.pack("<BBhi", code, dst | (src << 4), off, imm)


def send_frame(sock, obj, blob=b""):
    payload = json.dumps(obj).encode()
    sock.sendall(struct.pack("<II", len(payload), len(blob)) + payload + blob)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock):
    jlen, blen = struct.unpack("<II", recv_exact(sock, 8))
    js = json.loads(recv_exact(sock, jlen).decode()) if jlen else {}
    return js, (recv_exact(sock, blen) if blen else b"")


def build_ringbuf_prog():
    # ringbuf_output(map, data, size): helper 130.
    return b"".join([
        insn(0xB7, 9), insn(0x7B, 10, 9, -8),
        insn(0x18, 1, 1, 0, RING_VM), b"\x00" * 8,
        insn(0xBF, 2, 10), insn(0x07, 2, 0, 0, -8),
        insn(0xB7, 3, 0, 0, 8), insn(0xB7, 4),
        insn(0x85, 0, 0, 0, 130), insn(0x95),
    ])


def build_perf_output_prog(stack_bytes):
    # bpf_perf_event_output(ctx, map, 0, data, size): helper 25.
    return b"".join([
        insn(0x18, 2, 1, 0, PERF_MAP_VM), b"\x00" * 8,
        insn(0xB7, 3),
        insn(0xBF, 4, 10), insn(0x07, 4, 0, 0, -stack_bytes),
        insn(0xB7, 5, 0, 0, stack_bytes),
        insn(0x85, 0, 0, 0, 25), insn(0x95),
    ])


def parse_elf64(data):
    assert data[:5] == b"\x7fELF\x02", "not ELF64"
    (e_type, _, _, _, _, shoff, _, _, _, _, shent, shnum,
     shstrndx) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    assert e_type == 3, "expected ET_DYN stub ELF"
    shdrs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shent)
             for i in range(shnum)]

    def cstr(tab, off):
        return tab[off:tab.index(b"\x00", off)].decode()

    sh_str = shdrs[shstrndx]
    shstr = data[sh_str[4]:sh_str[4] + sh_str[5]]
    secs = {cstr(shstr, sh[0]): sh for sh in shdrs}
    syms = {}
    for name in (".symtab", ".dynsym"):
        sh = secs.get(name)
        if not sh:
            continue
        _, _, _, _, off, sz, link, _, _, entsz = sh
        lsh = shdrs[link]
        stab = data[lsh[4]:lsh[4] + lsh[5]]
        for o in range(off, off + sz, entsz):
            st_name, _, _, _, st_val, _ = struct.unpack_from("<IBBHQQ", data, o)
            if st_name:
                syms[cstr(stab, st_name)] = st_val
    return secs, syms


def rpc(sock, obj, blob=b""):
    send_frame(sock, dict(token=TOKEN, **obj), blob)
    resp, rblob = recv_frame(sock)
    assert resp.get("ok"), f"op {obj.get('op')} failed: {resp}"
    return resp, rblob


def assert_closed(sock):
    try:
        recv_exact(sock, 1)
        raise AssertionError("socket was not closed")
    except ConnectionError:
        pass


def assert_rejected(port, frame):
    with socket.create_connection(("127.0.0.1", port), timeout=10) as c:
        send_frame(c, frame)
        resp, _ = recv_frame(c)
        assert resp.get("ok") is False
        assert resp.get("error") == "unauthorized", resp
        assert_closed(c)


def attach_uprobe(cli, pid, prog_id, compute_off, victim):
    perf_id = rpc(cli, {
        "op": "perf_event_open", "kind": "uprobe", "module": victim,
        "offset": compute_off, "pid": pid, "cpu": 0, "ref_ctr_off": 0,
    })[0]["host_perf_id"]
    link, _ = rpc(cli, {"op": "bpf_link_create", "host_perf_id": perf_id,
                        "host_prog_id": prog_id, "cookie": 0})
    assert link["host_link_id"] >= 0
    rpc(cli, {"op": "perf_event_enable", "host_perf_id": perf_id, "pid": pid})
    return perf_id


def main():
    port = int(os.environ.get("BPFTIME_REMOTE_PORT", "49523"))
    host_bin, victim, agent_lib = (
        os.environ["BPFTIME_REMOTE_HOST_BIN"],
        os.environ["BPFTIME_REMOTE_E2E_VICTIM"],
        os.environ["BPFTIME_AGENT_LIB"],
    )
    is_darwin, iters = platform.system() == "Darwin", 12
    addr = ("127.0.0.1", port)
    env = dict(os.environ, BPFTIME_REMOTE_TOKEN=TOKEN,
               BPFTIME_SHM_MEMORY_MB=os.environ.get(
                   "BPFTIME_REMOTE_TEST_SHM_MB", "64"))
    host = subprocess.Popen([host_bin, "-p", str(port)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    procs = []

    def start_victim():
        venv = dict(os.environ, LD_PRELOAD=agent_lib,
                    BPFTIME_GLOBAL_SHM_NAME=shm_name,
                    BPFTIME_ENABLE_AGENT_IPC="1")
        p = subprocess.Popen([victim], env=venv, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
        procs.append(p)
        assert p.stdout.readline().startswith(b"pid="), "victim did not start"
        return p

    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                with socket.create_connection(addr, timeout=1):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("daemon did not open port")

        # Negative auth and pre-auth frame bounds.
        for bad in (
            {"op": "hello"},
            {"op": "hello", "token": "deadbeef" * 8},
            {"op": "hello", "token": TOKEN + "0" * 256},
            {"op": "subscribe_events"},
        ):
            assert_rejected(port, bad)
        for payload in (
            struct.pack("<II", 100 * 1024 * 1024, 0),  # oversized JSON
            struct.pack("<II", 16, 1024),              # pre-auth blob
            b"\x01\x00\x00\x00",                       # truncated header
        ):
            with socket.create_connection(addr, timeout=10) as c:
                c.sendall(payload)
                assert_closed(c)

        with socket.create_connection(addr, timeout=30) as cli:
            hello, _ = rpc(cli, {"op": "hello"})
            assert hello["os"] == ("darwin" if is_darwin else "linux"), hello
            assert hello["arch"] in ("arm64", "x86_64")
            assert hello["num_cpus"] >= 1
            shm_name, ncpu = hello["shm_name"], hello["num_cpus"]

            _, victim_elf = rpc(cli, {"op": "fetch_elf", "path": victim})
            secs, syms = parse_elf64(victim_elf)
            assert ".eh_frame" in secs and "compute" in syms
            compute_off = syms["compute"]
            if is_darwin:
                _, sys_elf = rpc(cli, {
                    "op": "fetch_elf",
                    "path": "/bpftime-dyld/usr/lib/libSystem.B.dylib",
                })
                sse, ssy = parse_elf64(sys_elf)
                assert "malloc" in ssy and ".eh_frame" in sse
            else:
                cands = sum((glob.glob(p) for p in (
                    "/lib/aarch64-linux-gnu/libc.so.6",
                    "/lib/x86_64-linux-gnu/libc.so.6",
                    "/usr/lib/*/libc.so.6",
                )), [])
                assert cands, "libc.so.6 not found"
                _, libc = rpc(cli, {"op": "fetch_elf", "path": cands[0]})
                assert libc[:4] == b"\x7fELF" and len(libc) > 4096

            def mk(mt, ks, vs, mx, name):
                return rpc(cli, {
                    "op": "map_create", "map_type": mt, "key_size": ks,
                    "value_size": vs, "max_entries": mx, "flags": 0,
                    "name": name,
                })[0]["host_map_id"]

            ring = mk(27, 0, 0, 65536, "rb")
            hmap = mk(1, 4, 8, 64, "hash")
            amap = mk(2, 4, 8, 1, "array")
            pmap = mk(6, 4, 8, 4, "percpu")
            pmap4 = mk(6, 4, 4, 2, "percpu4")

            rpc(cli, {"op": "map_update", "host_map_id": hmap, "flags": 0},
                struct.pack("<IQ", 7, 42))
            _, blob = rpc(cli, {"op": "map_lookup", "host_map_id": hmap},
                          struct.pack("<I", 7))
            assert struct.unpack("<Q", blob)[0] == 42

            # Iterate both maps through the post-#1312 end marker.
            for mid, first_key in ((hmap, 7), (amap, 0)):
                first, fblob = rpc(cli, {
                    "op": "map_get_next_key", "host_map_id": mid,
                    "has_key": False})
                assert first["ok"] and not first["end"]
                assert struct.unpack("<I", fblob)[0] == first_key
                end, eblob = rpc(cli, {
                    "op": "map_get_next_key", "host_map_id": mid,
                    "has_key": True}, fblob)
                assert end == {"ok": True, "end": True}, end
                assert eblob == b"", eblob
            rpc(cli, {"op": "map_delete", "host_map_id": hmap},
                struct.pack("<I", 7))

            # Per-CPU values round-trip at the 8-byte stride for both widths.
            for mid, width, base in ((pmap, 8, 1000), (pmap4, 4, 2000)):
                values = tuple(base + c for c in range(ncpu))
                if width == 8:
                    packed, fmt = b"".join(
                        struct.pack("<Q", v) for v in values), "<Q"
                else:
                    packed, fmt = b"".join(
                        struct.pack("<I", v) + b"\x00" * 4 for v in values), "<I"
                rpc(cli, {"op": "map_update", "host_map_id": mid, "flags": 0,
                          "is_percpu": True}, struct.pack("<I", 0) + packed)
                pr, pb = rpc(cli, {"op": "map_lookup", "host_map_id": mid},
                             struct.pack("<I", 0))
                assert pr["is_percpu"] and pr["num_cpus"] == ncpu
                assert len(pb) == ncpu * 8
                assert tuple(struct.unpack_from(fmt, pb, c * 8)[0]
                             for c in range(ncpu)) == values

            # P1 regression: explicit close_obj drops the id from the session
            # tracker, so another connection reusing the id survives the first
            # connection's disconnect. Connection 2 opens first so its socket
            # descriptor cannot consume the id freed by connection 1.
            first = socket.create_connection(addr, timeout=30)
            second = socket.create_connection(addr, timeout=30)
            try:
                rpc(first, {"op": "hello"})
                rpc(second, {"op": "hello"})
                reused_id = rpc(first, {
                    "op": "map_create", "map_type": 2, "key_size": 4,
                    "value_size": 8, "max_entries": 1, "flags": 0,
                    "name": "session_one"})[0]["host_map_id"]
                assert rpc(first, {"op": "close_obj",
                                   "host_id": reused_id})[0]["ok"]
                # A duplicate close is a harmless no-op, not a foreign close.
                assert rpc(first, {"op": "close_obj",
                                   "host_id": reused_id})[0]["ok"]
                reused_two = rpc(second, {
                    "op": "map_create", "map_type": 2, "key_size": 4,
                    "value_size": 8, "max_entries": 1, "flags": 0,
                    "name": "session_two"})[0]
                assert reused_two["host_map_id"] == reused_id, reused_two
                first.close()  # disconnect session 1; its cleanup runs remotely
                for _ in range(30):
                    upd, _ = rpc(second, {
                        "op": "map_update", "host_map_id": reused_id,
                        "flags": 0}, struct.pack("<IQ", 0, 0x5151))
                    assert upd["ok"], upd
                    lookup, lblob = rpc(
                        second, {"op": "map_lookup", "host_map_id": reused_id},
                        struct.pack("<I", 0))
                    assert lookup["ok"] and len(lblob) == 8, lookup
                    assert struct.unpack("<Q", lblob)[0] == 0x5151
                    time.sleep(0.1)
            finally:
                second.close()

            sleeper = subprocess.Popen(["/bin/sleep", "30"])
            procs.append(sleeper)
            pc, _ = rpc(cli, {"op": "proc_check", "pid": sleeper.pid})
            assert pc["alive"] and "sleep" in pc["exe"], pc
            assert pc["comm"] == "sleep", pc  # no trailing newline
            assert not pc["comm"].endswith(("\n", "\r")), pc
            if not is_darwin:
                maps, _ = rpc(cli, {"op": "proc_maps", "pid": sleeper.pid})
                assert "sleep" in maps["maps"]
            sleeper.terminate()
            sleeper.wait(timeout=5)

            # Live attach: ringbuf events over a real event stream.
            with socket.create_connection(addr, timeout=30) as sub:
                rpc(sub, {"op": "subscribe_events"})
                if not is_darwin:
                    vp = start_victim()
                    prog_id = rpc(cli, {
                        "op": "prog_load", "prog_type": 0, "name": "ring_prog",
                        "license": "MIT",
                        "fd_map": [{"vm_fd": RING_VM,
                                    "host_map_id": ring}],
                    }, build_ringbuf_prog())[0]["host_prog_id"]
                    attach_uprobe(cli, vp.pid, prog_id, compute_off, victim)
                    sub.settimeout(1.5)
                    got, end = 0, time.time() + 20
                    while got < iters and time.time() < end:
                        try:
                            meta, ev = recv_frame(sub)
                            if (meta.get("type") == "ringbuf"
                                    and meta.get("map_id") == ring
                                    and len(ev) == 8):
                                got += 1
                        except socket.timeout:
                            pass
                    assert got == iters, f"expected {iters} events, got {got}"
                    vp.terminate()
                    vp.wait(timeout=5)
                    assert not rpc(cli, {"op": "proc_check",
                                         "pid": vp.pid})[0]["alive"]

            # P2 regression: PERF_RECORD_LOST arrives as a distinct perf_lost
            # event with its count, never as an empty sample. Flood an
            # un-drained software perf ring until it overflows.
            if not is_darwin:
                perf_slots = max(64, ncpu)
                perf_map = mk(4, 4, 4, perf_slots, "perf_sink_map")
                sink_id = rpc(cli, {
                    "op": "perf_event_open", "kind": "software",
                    "cpu": 0, "sample_period": 0})[0]["host_perf_id"]
                for cpu in range(perf_slots):  # every slot maps to the sink
                    rpc(cli, {"op": "map_update", "host_map_id": perf_map,
                              "flags": 0}, struct.pack("<Ii", cpu, sink_id))
                perf_prog = rpc(cli, {
                    "op": "prog_load", "prog_type": 0,
                    "name": "perf_output_prog", "license": "MIT",
                    "fd_map": [{"vm_fd": PERF_MAP_VM,
                                "host_map_id": perf_map}],
                }, build_perf_output_prog(448))[0]["host_prog_id"]
                flood_victim = start_victim()
                attach_uprobe(cli, flood_victim.pid, perf_prog, compute_off,
                              victim)
                time.sleep(18)  # 464 B records fill the 64-page ring ~13 s
                with socket.create_connection(addr, timeout=30) as lost_sub:
                    rpc(lost_sub, {"op": "subscribe_events"})
                    lost_sub.settimeout(1.5)
                    saw_lost = saw_sample = False
                    drain_end = time.time() + 20
                    while time.time() < drain_end:
                        try:
                            meta, _ev = recv_frame(lost_sub)
                        except socket.timeout:
                            continue
                        if meta.get("map_id") != sink_id:
                            continue
                        if meta.get("type") == "perf_lost":
                            assert isinstance(meta.get("lost"), int)
                            assert meta["lost"] >= 1, meta
                            saw_lost = True
                        elif meta.get("type") == "perf_event":
                            saw_sample = True
                        if saw_lost and saw_sample:
                            break
                    assert saw_lost, "no perf_lost event observed"
                    assert saw_sample, "no sample after ring overflow"
                flood_victim.terminate()
                flood_victim.wait(timeout=5)

        # SIGTERM exits cleanly (rc 0) even with an active event stream.
        with socket.create_connection(addr, timeout=10) as sub:
            rpc(sub, {"op": "subscribe_events"})
            host.terminate()
            _, err = host.communicate(timeout=10)
            assert host.returncode == 0, (
                f"expected clean SIGTERM exit 0, got {host.returncode}")
            if os.environ.get("BPFTIME_REMOTE_VERBOSE"):
                sys.stderr.write(err.decode(errors="replace"))

        print("ALL E2E CHECKS PASSED")
        return 0
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if host.poll() is None:
            host.terminate()
            try:
                host.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                host.kill()
                host.communicate()


if __name__ == "__main__":
    sys.exit(main())
