// SPDX-License-Identifier: MIT
use crate::{platform, rt, wire::*, STOP};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{c_void, CString},
    io,
    net::TcpStream,
    ptr,
    sync::{atomic::Ordering, Mutex},
    time::Duration,
};

// All slot creation, use, cascading removal and ownership changes are serialized.
// The separate authenticated event socket consumes the host's shared event feed.
static SHM: Mutex<()> = Mutex::new(());
#[derive(Clone, Copy)]
enum Object {
    Map { ty: i32, key: usize },
    Program,
    Perf,
    Link,
}
#[derive(Default)]
pub struct Session {
    ids: BTreeMap<i32, Object>,
    pids: BTreeSet<i32>,
}
fn check(rc: i32) -> Result<i32> {
    if rc < 0 {
        Err(rc.saturating_abs())
    } else {
        Ok(rc)
    }
}
fn name(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| INVALID)
}
impl Session {
    fn add(&mut self, id: i32, object: Object) -> Reply {
        check(id)?;
        let key = match object {
            Object::Map { .. } => "map",
            Object::Program => "prog",
            Object::Perf => "perf",
            Object::Link => "link",
        };
        self.ids.insert(id, object);
        ok(&format!(r#","host_{key}_id":{id}"#))
    }
    fn close(&mut self, id: i32) {
        if self.ids.remove(&id).is_some() {
            unsafe { rt::bpftime_close(id) };
            self.ids
                .retain(|&fd, _| unsafe { rt::bpftime_next_live(fd) == fd });
        }
    }
    fn map(&self, id: i32) -> Result<(i32, usize)> {
        match self.ids.get(&id) {
            Some(&Object::Map { ty, key }) => Ok((ty, key)),
            _ => Err(2),
        }
    }
    fn map_op(&self, op: &str, r: &Value, data: &[u8]) -> Reply {
        let id = r.num("host_map_id", -1)?;
        let (ty, key) = self.map(id)?;
        let has = op != "map_get_next_key" || r.flag("has_key")?;
        if has && data.len() < key {
            return Err(INVALID);
        }
        let k = if has && key != 0 {
            data.as_ptr()
        } else {
            ptr::null()
        };
        // The runtime accounts for the possible CPU count and aligned stride.
        let size = unsafe { rt::bpftime_map_value_size_from_syscall(id) } as usize;
        if key > MAX || size > MAX {
            return Err(INVALID);
        }
        unsafe {
            match op {
                "map_lookup" => {
                    let p = rt::bpftime_map_lookup_elem(id, k);
                    if p.is_null() {
                        return Err(2);
                    }
                    let per = matches!(ty, 5 | 6 | 10);
                    let n = if per { rt::bpftime_possible_cpus() } else { 1 };
                    let mut out = vec![0; size];
                    ptr::copy_nonoverlapping(p, out.as_mut_ptr(), size);
                    Ok((
                        format!(r#"{{"ok":true,"is_percpu":{per},"num_cpus":{n}}}"#),
                        out,
                    ))
                }
                "map_update" => {
                    let v = data.get(key..key + size).ok_or(INVALID)?;
                    if matches!(ty, 3 | 4 | 12 | 13) {
                        let target = i32::from_ne_bytes(v.try_into().map_err(|_| INVALID)?);
                        match (ty, self.ids.get(&target)) {
                            (3, Some(Object::Program))
                            | (4, Some(Object::Perf))
                            | (12 | 13, Some(Object::Map { .. })) => (),
                            _ => return Err(2),
                        }
                    }
                    check(
                        rt::bpftime_map_update_elem(id, k, v.as_ptr(), r.num("flags", 0)?) as i32,
                    )?;
                    ok("")
                }
                "map_delete" => {
                    check(rt::bpftime_map_delete_elem(id, k) as i32)?;
                    ok("")
                }
                _ => {
                    let mut next = vec![0; key];
                    match rt::bpftime_map_get_next_key(id, k, next.as_mut_ptr()) {
                        -2 => ok(r#","end":true"#),
                        rc => {
                            check(rc)?;
                            Ok((r#"{"ok":true,"end":false}"#.into(), next))
                        }
                    }
                }
            }
        }
    }
    fn program(&mut self, r: &Value, data: &mut [u8]) -> Reply {
        if data.is_empty() || !data.len().is_multiple_of(8) {
            return Err(INVALID);
        }
        let mut maps = BTreeMap::new();
        for pair in r.array("fd_map")? {
            let id = pair.num("host_map_id", -1)?;
            self.map(id)?;
            if maps.insert(pair.num::<i32>("vm_fd", -1)?, id).is_some() {
                return Err(INVALID);
            }
        }
        let mut insns = data.as_chunks_mut::<8>().0.iter_mut();
        while let Some(op) = insns.next() {
            if op[0] != 0x18 {
                continue;
            }
            let upper = insns.next().ok_or(INVALID)?;
            if upper[0] != 0 {
                return Err(INVALID);
            }
            if matches!(op[1] >> 4, 1 | 2) {
                let vm = i32::from_le_bytes(op[4..].try_into().unwrap());
                let id = maps.get(&vm).ok_or(INVALID)?;
                op[4..].copy_from_slice(&id.to_le_bytes());
            }
        }
        let label = name(r.text("name", "remote_prog")?)?;
        self.add(
            unsafe {
                rt::bpftime_progs_create(
                    -1,
                    data.as_ptr(),
                    data.len() / 8,
                    label.as_ptr(),
                    r.num("prog_type", 0)?,
                )
            },
            Object::Program,
        )
    }
    fn event(&mut self, r: &Value) -> Reply {
        let pid = r.num("pid", -1)?;
        let kind = r.text("kind", "uprobe")?;
        let aux = r.num("ref_ctr_off", 0usize)?;
        let id = match kind {
            "uprobe" | "uretprobe" => {
                let (module, offset) =
                    platform::translate(r.text("module", "")?, r.num("offset", 0)?)?;
                let module = name(&module)?;
                unsafe {
                    rt::bpftime_uprobe_create(
                        -1,
                        pid,
                        module.as_ptr(),
                        offset,
                        kind == "uretprobe",
                        aux,
                    )
                }
            }
            "tracepoint" => unsafe { rt::bpftime_tracepoint_create(-1, pid, r.num("tp_id", 0)?) },
            "software" => unsafe {
                extern "C" {
                    fn getpagesize() -> i32;
                }
                let id = check(rt::bpftime_add_software_perf_event(
                    r.num("cpu", 0)?,
                    0,
                    r.num("sample_period", aux as i64)?,
                ))?;
                let mut err = 0;
                if rt::bpftime_get_software_perf_event_raw_buffer(
                    id,
                    65 * getpagesize() as usize,
                    &mut err,
                )
                .is_null()
                {
                    rt::bpftime_close(id);
                    return Err(err.abs().max(1));
                }
                id
            },
            _ => return Err(INVALID),
        };
        self.add(id, Object::Perf)
    }
    pub fn dispatch(&mut self, op: &str, r: &Value, data: &mut [u8]) -> Reply {
        let guard = SHM.lock().map_err(|_| 5)?;
        match op {
            "close_obj" => {
                self.close(r.num("host_id", -1)?);
                ok("")
            }
            "map_create" => {
                let ty = r.num("map_type", 0)?;
                let key = r.num("key_size", 0u32)?;
                let size = r.num("value_size", 0u32)?;
                if size as usize > MAX
                    || key as usize > MAX
                    || (matches!(ty, 2 | 3 | 4 | 6 | 7 | 12) && key != 4)
                    || (matches!(ty, 5 | 6 | 10)
                        && (size as usize).next_multiple_of(8)
                            * rt::bpftime_possible_cpus() as usize
                            > MAX)
                {
                    return Err(INVALID);
                }
                let attr =
                    rt::MapAttr::new(ty, key, size, r.num("max_entries", 0)?, r.num("flags", 0)?);
                let label = name(r.text("name", "")?)?;
                let id = unsafe { rt::bpftime_maps_create(-1, label.as_ptr(), attr) };
                self.add(
                    id,
                    Object::Map {
                        ty,
                        key: key as usize,
                    },
                )
            }
            "map_lookup" | "map_update" | "map_delete" | "map_get_next_key" => {
                self.map_op(op, r, data)
            }
            "prog_load" => self.program(r, data),
            "perf_event_open" => self.event(r),
            "bpf_link_create" | "perf_event_attach_bpf" => {
                let perf = r.num("host_perf_id", -1)?;
                let prog = r.num("host_prog_id", -1)?;
                if !matches!(self.ids.get(&perf), Some(Object::Perf))
                    || !matches!(self.ids.get(&prog), Some(Object::Program))
                {
                    return Err(2);
                }
                let cookie = r.num("cookie", 0)?;
                self.add(
                    unsafe { rt::bpftime_rs_attach_link(-1, perf, prog, &cookie, 0) },
                    Object::Link,
                )
            }
            "perf_event_enable" | "perf_event_disable" => {
                let id = r.num("host_perf_id", -1)?;
                let pid = r.num("pid", -1)?;
                if !matches!(self.ids.get(&id), Some(Object::Perf)) {
                    return Err(2);
                }
                if op == "perf_event_enable" {
                    check(unsafe { rt::bpftime_perf_event_enable(id) })?;
                    if pid > 0 {
                        self.pids.insert(pid);
                        drop(guard);
                        platform::refresh(pid);
                    }
                } else {
                    check(unsafe { rt::bpftime_perf_event_disable(id) })?;
                }
                ok("")
            }
            _ => Err(INVALID),
        }
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Ok(_guard) = SHM.lock() {
            while let Some(&id) = self.ids.keys().next_back() {
                self.close(id)
            }
        }
        for &pid in &self.pids {
            platform::refresh(pid)
        }
    }
}
const LIMIT: usize = 64;
#[derive(Default)]
struct Batch {
    fd: i32,
    events: Vec<(String, Vec<u8>)>,
}
impl Batch {
    fn push(&mut self, kind: &str, data: Vec<u8>, extra: &str) {
        self.events.push((
            format!(
                r#"{{"op":"event","map_id":{},"type":"{kind}"{extra}}}"#,
                self.fd
            ),
            data,
        ))
    }
    fn perf(&mut self, record: &[u8]) {
        if record.len() < 8 {
            return;
        }
        match u32::from_ne_bytes(record[..4].try_into().unwrap()) {
            9 if record.len() >= 12 => {
                let n = u32::from_ne_bytes(record[8..12].try_into().unwrap()) as usize;
                if let Some(payload) = record[12..].get(..n) {
                    self.push("perf_event", payload.to_vec(), "")
                }
            }
            2 if record.len() >= 24 => {
                let n = u64::from_ne_bytes(record[16..24].try_into().unwrap());
                self.push("perf_lost", Vec::new(), &format!(r#","lost":{n}"#))
            }
            _ => (),
        }
    }
}
extern "C" fn collect(ctx: *mut c_void, p: *mut c_void, n: usize) -> i32 {
    let batch = unsafe { &mut *ctx.cast::<Batch>() };
    if n <= MAX {
        let mut bytes = vec![0; n];
        // Avoid borrowing shared memory as a slice. The callback owns this
        // record until the runtime publishes its consumer position.
        unsafe { ptr::copy_nonoverlapping(p.cast(), bytes.as_mut_ptr(), n) }
        batch.push("ringbuf", bytes, "");
    }
    if batch.events.len() >= LIMIT {
        -1
    } else {
        0
    }
}
pub fn stream(s: &mut TcpStream) -> io::Result<()> {
    send(s, r#"{"ok":true}"#, &[])?;
    let mut batch = Batch::default();
    let mut record = vec![0; u16::MAX as usize];
    let mut cursor = 0;
    while !STOP.load(Ordering::Relaxed) {
        s.set_nonblocking(true)?;
        let peer = s.peek(&mut [0]);
        s.set_nonblocking(false)?;
        if !matches!(peer, Err(e) if e.kind() == io::ErrorKind::WouldBlock) {
            break;
        }
        {
            let _guard = SHM
                .lock()
                .map_err(|_| io::Error::other("session unavailable"))?;
            unsafe {
                while batch.events.len() < LIMIT {
                    let fd = rt::bpftime_next_live(cursor);
                    if fd < 0 {
                        cursor = 0;
                        break;
                    }
                    cursor = fd + 1;
                    batch.fd = fd;
                    rt::bpftime_poll_from_ringbuf(
                        fd,
                        ptr::from_mut(&mut batch).cast(),
                        Some(collect),
                    );
                    for _ in batch.events.len()..LIMIT {
                        let mut len = 0;
                        if rt::bpftime_perf_event_drain(
                            fd,
                            record.as_mut_ptr(),
                            record.len(),
                            &mut len,
                        ) != 1
                        {
                            break;
                        }
                        batch.perf(&record[..len]);
                    }
                }
            }
        }
        if batch.events.is_empty() {
            std::thread::sleep(Duration::from_millis(1))
        }
        for (meta, data) in batch.events.drain(..) {
            send(s, &meta, &data)?
        }
    }
    Ok(())
}
#[test]
fn malformed_records_do_not_hide_lost_or_sample() {
    let mut batch = Batch::default();
    batch.perf(&[9; 4]);
    batch.perf(&[9, 0, 0, 0, 0, 0, 12, 0, 1, 0, 0, 0]);
    let mut lost = [0; 32];
    lost[0] = 2;
    lost[16] = 7;
    batch.perf(&lost);
    batch.perf(&[9, 0, 0, 0, 0, 0, 16, 0, 1, 0, 0, 0, 42, 0, 0, 0]);
    assert_eq!(batch.events.len(), 2);
    assert!(batch.events[0].0.contains(r#""lost":7"#));
    assert!(batch.events[0].1.is_empty());
    assert_eq!(batch.events[1].1, [42]);
}
