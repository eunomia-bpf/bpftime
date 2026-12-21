// SPDX-License-Identifier: MIT
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    process::{Child, Command, Stdio},
    time::Duration,
};
#[path = "../src/wire.rs"]
#[allow(dead_code)]
mod wire;
use wire::{parse, recv, send, Value};
const HOST: &str = env!("CARGO_BIN_EXE_bpftime-remote-host");

struct Running(Child);
impl Drop for Running {
    fn drop(&mut self) {
        if self.0.try_wait().unwrap().is_none() {
            unsafe {
                kill(self.0.id() as i32, 15);
            }
            self.0.wait().unwrap();
        }
    }
}
extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}
fn connect(addr: SocketAddr) -> TcpStream {
    let s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s
}
fn response(s: &mut TcpStream) -> (Value, Vec<u8>) {
    let (json, blob) = recv(s, None).unwrap();
    (parse(&json).unwrap(), blob)
}
fn call(s: &mut TcpStream, fields: &str, data: &[u8]) -> (Value, Vec<u8>) {
    send(s, &format!("{{{fields}}}"), data).unwrap();
    let (meta, blob) = response(s);
    assert!(meta.flag("ok").unwrap(), "{fields}: {meta:?}");
    (meta, blob)
}
fn login(addr: SocketAddr, op: &str) -> (TcpStream, Value) {
    let mut s = connect(addr);
    let (meta, _) = call(
        &mut s,
        &format!(r#""op":"{op}","token":"{}""#, "a".repeat(64)),
        &[],
    );
    (s, meta)
}
fn map(s: &mut TcpStream, ty: u32, width: u32, count: usize) -> i32 {
    let key = if ty == 27 { 0 } else { 4 };
    let fields = format!(
        r#""op":"map_create","map_type":{ty},"key_size":{key},"value_size":{width},"max_entries":{count}"#
    );
    call(s, &fields, &[]).0.num("host_map_id", -1).unwrap()
}
fn close(s: &mut TcpStream, id: i32) {
    call(s, &format!(r#""op":"close_obj","host_id":{id}"#), &[]);
}
fn update(s: &mut TcpStream, id: i32, k: u32, v: &[u8]) {
    let mut b = k.to_le_bytes().to_vec();
    b.extend(v);
    call(s, &format!(r#""op":"map_update","host_map_id":{id}"#), &b);
}
#[test]
fn remote() {
    let mut host = Running(
        Command::new(HOST)
            .args(["-p", "0"])
            .env_remove("BPFTIME_REMOTE_PORT")
            .env_remove("BPFTIME_GLOBAL_SHM_NAME")
            .env("BPFTIME_SHM_MEMORY_MB", "24")
            .env("BPFTIME_REMOTE_TOKEN", "a".repeat(64))
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let addr = BufReader::new(host.0.stdout.take().unwrap())
        .lines()
        .next()
        .unwrap()
        .unwrap()
        .parse()
        .unwrap();
    for frame in [
        "[]",
        "1",
        r#"{"op":1}"#,
        r#"{"op":"hello","token":[]}"#,
        r#"{"op":"subscribe_events"}"#,
        &format!(r#"{{"op":"hello","token":"{}"}}"#, "a".repeat(320)),
    ] {
        let mut s = connect(addr);
        send(&mut s, frame, &[]).unwrap();
        assert_eq!(
            response(&mut s).0.text("error", "").unwrap(),
            "unauthorized"
        );
        assert_eq!(s.read(&mut [0]).unwrap(), 0);
    }
    for h in [[4097u32, 0], [16, 1], [0, 0]] {
        let mut s = connect(addr);
        s.write_all(&h.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>())
            .unwrap();
        assert_eq!(s.read(&mut [0]).unwrap(), 0);
    }
    for invalid in [
        r#"{"op":"perf_event_enable","pid":[]}"#,
        r#"{"op":"subscribe_events","token":1}"#,
        r#"{"op":{}}"#,
    ] {
        let (mut client, _) = login(addr, "hello");
        send(&mut client, invalid, &[]).unwrap();
        assert_eq!(client.read(&mut [0]).unwrap(), 0);
    }
    let (mut a, _) = login(addr, "hello");
    let (mut b, hello) = login(addr, "hello");
    let cpus = hello.num("num_cpus", 0usize).unwrap();
    assert!(cpus > 0);
    let first = map(&mut a, 2, 8, 1);
    close(&mut a, first);
    let id = map(&mut b, 2, 8, 1);
    assert_eq!(first, id);
    close(&mut a, id);
    let event = call(&mut a, r#""op":"perf_event_open","kind":"software""#, &[])
        .0
        .num("host_perf_id", -1)
        .unwrap();
    let prog = call(
        &mut a,
        r#""op":"prog_load""#,
        &[0xb7, 0, 0, 0, 0, 0, 0, 0, 0x95, 0, 0, 0, 0, 0, 0, 0],
    )
    .0
    .num("host_prog_id", -1)
    .unwrap();
    let link = format!(r#""op":"bpf_link_create","host_prog_id":{prog},"host_perf_id":{event}"#);
    send(&mut b, &format!("{{{link}}}"), &[]).unwrap();
    assert!(!response(&mut b).0.flag("ok").unwrap());
    let child = call(&mut a, &link, &[]).0.num("host_link_id", -1).unwrap();
    close(&mut a, event);
    assert_eq!(map(&mut b, 2, 8, 1), event);
    assert_eq!(map(&mut b, 2, 8, 1), child);
    a.shutdown(std::net::Shutdown::Write).unwrap();
    assert_eq!(a.read(&mut [0]).unwrap(), 0);
    for mid in [
        id,
        event,
        child,
        map(&mut b, 1, 8, 1),
        map(&mut b, 6, 4, 1),
        map(&mut b, 6, 8, 1),
    ] {
        let values: Vec<u8> = (1..=cpus as u64).flat_map(u64::to_le_bytes).collect();
        update(&mut b, mid, 0, &values);
        let (resp, v) = call(
            &mut b,
            &format!(r#""op":"map_lookup","host_map_id":{mid}"#),
            &[0; 4],
        );
        let n = resp.num("num_cpus", 0usize).unwrap();
        assert_eq!(
            n,
            if resp.flag("is_percpu").unwrap() {
                cpus
            } else {
                1
            }
        );
        assert_eq!(v, &values[..n * 8]);
        let next = format!(r#""op":"map_get_next_key","host_map_id":{mid}"#);
        let (_, key) = call(&mut b, &next, &[]);
        assert_eq!(key, [0; 4]);
        let (last, empty) = call(&mut b, &format!(r#"{next},"has_key":true"#), &key);
        assert!(last.flag("end").unwrap() && empty.is_empty());
    }
    let (pc, _) = call(
        &mut b,
        &format!(r#""op":"proc_check","pid":{}"#, host.0.id()),
        &[],
    );
    assert!(pc.flag("alive").unwrap());
    assert!(!pc.text("comm", "").unwrap().ends_with(['\n', '\r']));
    #[cfg(target_os = "linux")]
    if let Ok(lib) = std::env::var("BPFTIME_PRELOAD") {
        live(&mut b, addr, hello.text("shm_name", "").unwrap(), cpus, lib);
    }
    let (_sub, _) = login(addr, "subscribe_events");
    unsafe {
        kill(host.0.id() as i32, 15);
    }
    assert!(host.0.wait().unwrap().success());
}

#[cfg(target_os = "linux")]
fn live(s: &mut TcpStream, addr: SocketAddr, shm: &str, cpus: usize, lib: String) {
    let path = std::path::Path::new(HOST)
        .parent()
        .unwrap()
        .join("examples/workload");
    let quoted = wire::quote(path.to_str().unwrap());
    let (_, module) = call(s, &format!(r#""op":"fetch_elf","path":{quoted}"#), &[]);
    assert!(module.starts_with(b"\x7fELF") && module.windows(8).any(|w| w == b"compute\0"));
    let mut target = Running(
        Command::new(&path)
            .env("LD_PRELOAD", lib)
            .env("BPFTIME_GLOBAL_SHM_NAME", shm)
            .env("BPFTIME_ENABLE_AGENT_IPC", "1")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let pid = target.0.id();
    let mut lines = BufReader::new(target.0.stdout.take().unwrap()).lines();
    assert_eq!(lines.next().unwrap().unwrap(), format!("pid={pid}"));
    let pc = lines.next().unwrap().unwrap().parse::<u64>().unwrap();
    let (maps, _) = call(s, &format!(r#""op":"proc_maps","pid":{pid}"#), &[]);
    let offset = maps
        .text("maps", "")
        .unwrap()
        .lines()
        .find_map(|line| {
            let mut cols = line.split_whitespace();
            let (lo, hi) = cols.next()?.split_once('-')?;
            let hex = |v| u64::from_str_radix(v, 16).ok();
            let span = hex(lo)?..hex(hi)?;
            if !span.contains(&pc) || !cols.next()?.contains('x') {
                return None;
            }
            Some(hex(cols.next()?)? + pc - span.start)
        })
        .unwrap();
    let ring = map(s, 27, 0, 65536);
    let perf = map(s, 4, 4, cpus);
    let sink: i32 = call(s, r#""op":"perf_event_open","kind":"software""#, &[])
        .0
        .num("host_perf_id", -1)
        .unwrap();
    for i in 0..cpus {
        update(s, perf, i as u32, &sink.to_le_bytes())
    }
    for (mid, helper, size) in [(ring, 130, 8), (perf, 25, 444)] {
        // Store zeroes on the BPF stack, then emit through the selected helper.
        let mut code = Vec::new();
        let mut insn = |op: u8, regs: u8, off: i16, imm: i32| {
            code.extend([op, regs]);
            code.extend(off.to_le_bytes());
            code.extend(imm.to_le_bytes());
        };
        insn(0xb7, 9, 0, 0);
        for i in 1..=(size + 7) / 8 {
            insn(0x7b, 0x9a, -(i as i16) * 8, 0)
        }
        let data = if mid == ring { 2 } else { 4 };
        insn(0x18, if mid == ring { 0x11 } else { 0x12 }, 0, 9001);
        insn(0, 0, 0, 0);
        insn(0xb7, if mid == ring { 4 } else { 3 }, 0, 0);
        insn(0xbf, 0xa0 | data, 0, 0);
        insn(0x07, data, 0, -size);
        insn(0xb7, data + 1, 0, size);
        insn(0x85, 0, 0, helper);
        insn(0x95, 0, 0, 0);
        let prog = call(
            s,
            &format!(r#""op":"prog_load","fd_map":[{{"vm_fd":9001,"host_map_id":{mid}}}]"#),
            &code,
        )
        .0
        .num("host_prog_id", -1)
        .unwrap();
        let event = call(
            s,
            &format!(r#""op":"perf_event_open","pid":{pid},"module":{quoted},"offset":{offset}"#),
            &[],
        )
        .0
        .num("host_perf_id", -1)
        .unwrap();
        call(
            s,
            &format!(r#""op":"bpf_link_create","host_prog_id":{prog},"host_perf_id":{event}"#),
            &[],
        );
        call(
            s,
            &format!(r#""op":"perf_event_enable","host_perf_id":{event},"pid":{pid}"#),
            &[],
        );
        if mid == perf {
            std::thread::sleep(Duration::from_secs(2))
        }
        let (mut sub, _) = login(addr, "subscribe_events");
        let mut lost = false;
        let mut samples = 0;
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        while samples < 12 {
            assert!(std::time::Instant::now() < deadline);
            let (meta, payload) = response(&mut sub);
            if meta.num("map_id", -1).unwrap() != if mid == ring { ring } else { sink } {
                continue;
            }
            match meta.text("type", "").unwrap() {
                "perf_lost" => {
                    assert!(payload.is_empty() && meta.num("lost", 0u64).unwrap() > 0);
                    lost = true;
                }
                kind => {
                    assert_eq!(kind, if mid == ring { "ringbuf" } else { "perf_event" });
                    assert_eq!(payload, vec![0; size as usize]);
                    if lost || mid == ring {
                        samples += 1
                    }
                }
            }
        }
        close(s, prog);
    }
}
