// SPDX-License-Identifier: MIT
//! A snapshot describes definitions, not live map contents. The caller
//! quiesces the registry for the duration of an import.

use crate::{ffi::snapshot, publish, Result};
use bpftime_host::json::Json::{self, Array, Bool, Null, Number, Object, Text};
use bpftime_runtime::{bpftime_capacity, bpftime_possible_cpus, has_handler, live_fds, MapAttr};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::io::{self, ErrorKind, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::{fs, path::Path};
use Definition::{Event, Link, Map, Program};

pub(crate) enum Definition {
    Map(CString, MapAttr),
    Program(CString, i32, Vec<u8>),
    Event(i32, i32, Option<CString>, u64, usize, bool),
    Link(i32, i32),
}
pub type Plan = BTreeMap<i32, Definition>;

// Reject unsupported map types and overflowing dimensions before publishing into SHM.
fn validate(a: MapAttr) -> Result<MapAttr> {
    let (k, v, m, lb) = (
        a.key_size,
        a.value_size,
        a.max_ents,
        cfg!(feature = "libbpf"),
    );
    let fits = m.checked_mul(v).is_some();
    let pcpu = || (bpftime_possible_cpus() as u32).checked_mul(v);
    let ok = match a.ty {
        1 => {
            let e = 4 + k as u64 + v as u64;
            k > 0 && m <= u32::MAX - 4 && (2 * m as u64).checked_mul(e).is_some()
        }
        2 | 12 => k == 4 && fits && (a.ty == 2 || v == 4),
        3 | 4 => k == 4 && v == 4 && (a.ty == 4 || lb),
        5 => k > 0 && pcpu().is_some(),
        6 => k == 4 && pcpu().and_then(|s| s.checked_mul(m)).is_some(),
        7 => lb && k == 4 && v % 8 == 0,
        9 => k > 0,
        11 => (5..=260).contains(&k),
        22 | 23 | 30 => k == 0 && (a.ty == 30 || fits),
        27 => k == 0 && v == 0 && m.is_power_of_two() && m <= 1 << 30,
        _ => false,
    };
    // An empty array of maps can return key zero forever during iteration.
    ensure!(
        ok && m != 0 && (a.ty == 27 || v != 0),
        "invalid map dimensions"
    );
    Ok(a)
}

fn perf_type(ty: i32) -> Option<(&'static str, Option<&'static str>)> {
    Some(match ty {
        1 => ("software_perf_event_shared_ptr", None),
        2 => ("tracepoint_perf_event_data", None),
        6 | 7 | 1008 | 1009 => ("uprobe_perf_event_data", Some("_module_name")),
        8 | 9 => ("kprobe_perf_event_data", Some("func_name")),
        _ => return None,
    })
}

macro_rules! object {
    ($($k:expr => $v:expr),*) => { BTreeMap::from([$(($k.into(), Number($v.to_string()))),*]) };
}
// Optional map fields use their ABI names in both directions.
macro_rules! map_fields {
    ($($f:ident => $j:literal),*; $($o:ident),*) => {
        fn map_attr(a: &Json) -> Result<MapAttr> {
            validate(MapAttr {
                $($f: a.num($j)?,)*
                $($o: a.optional(stringify!($o))?,)*
                gpu_thread_count: 1024,
            })
        }
        fn map_json(a: MapAttr) -> BTreeMap<String, Json> {
            object![$($j => a.$f,)* $(stringify!($o) => a.$o),*]
        }
    };
}
map_fields! {
    ty => "map_type", max_ents => "max_entries", key_size => "key_size", value_size => "value_size";
    flags, ifindex, btf_vmlinux_value_type_id, btf_id, btf_key_type_id, btf_value_type_id,
    map_extra, kernel_bpf_map_id
}

fn decode(val: &Json, fd: i32, legacy: &mut BTreeMap<i32, Vec<i32>>) -> Result<Definition> {
    let a = val.field("attr")?;
    Ok(match val.text("type")? {
        "bpf_map_handler" => Map(val.cstring("name")?, map_attr(a)?),
        "bpf_prog_handler" => {
            let (ty, hex) = (a.num("type")?, a.text("insns")?);
            let ok = ty >= 0 && a.num::<usize>("cnt")?.checked_mul(16) == Some(hex.len());
            ensure!(
                ok && hex.bytes().all(|b| b.is_ascii_hexdigit()),
                "bad insns"
            );
            let mut code = Vec::with_capacity(hex.len() / 2);
            for off in (0..hex.len()).step_by(16) {
                code.extend(u64::from_str_radix(&hex[off..off + 16], 16)?.to_be_bytes());
            }
            if let Some(list) = a.get("attach_fds") {
                let Array(xs) = list else {
                    return Err("attach_fds must be an array".into());
                };
                legacy.insert(fd, xs.iter().map(Json::integer).collect::<Result<_>>()?);
            }
            Program(val.cstring("name")?, ty, code)
        }
        "bpf_perf_event_handler" => {
            let ty = a.num("type")?;
            let (exp, key) = perf_type(ty).ok_or("unsupported perf event type")?;
            if a.get("data_type").is_some() {
                let dt = a.text("data_type")?;
                let sw =
                    ty == 1 && matches!(dt, "software_perf_event_data" | "software_perf_event");
                ensure!(dt == exp || sw, "perf event type/data_type mismatch");
            }
            let Bool(en) = val.field("enabled")? else {
                return Err("expected enabled".into());
            };
            let name = key.map(|k| a.cstring(k)).transpose()?;
            let (id, v, aux) = match ty {
                1 => (
                    a.num("cpu")?,
                    a.num::<i64>("config")? as u64,
                    a.num::<i32>("sample_type")? as usize,
                ),
                2 => (a.num("pid")?, a.num::<i32>("tracepoint_id")? as u64, 0),
                8 | 9 => (0, a.num("addr")?, a.optional("ref_ctr_off")?),
                _ => (
                    a.num("pid")?,
                    a.num::<i64>("offset")?.try_into()?,
                    a.optional("ref_ctr_off")?,
                ),
            };
            Event(ty, id, name, v, aux, *en)
        }
        "bpf_link_handler" => Link(a.num("prog_fd")?, a.num("target_fd")?),
        _ => return Err("unsupported handler type".into()),
    })
}

pub(crate) fn import(input: &str, single: Option<i32>) -> Result<()> {
    let cap = bpftime_capacity() as i32;
    ensure!(cap > 0, "no shared memory registry");
    let items = match (single, Json::parse(input)?) {
        (Some(fd), val) => BTreeMap::from([(fd.to_string(), val)]),
        (None, Object(map)) => map,
        (None, Null) => return Ok(()),
        _ => return Err("expected an fd-keyed object".into()),
    };
    let free = |fd| (3..cap).contains(&fd) && !has_handler(fd, 0);
    let (mut plan, mut links, mut legacy) = (Plan::new(), BTreeSet::new(), BTreeMap::new());
    for (key, val) in items {
        let fd = key.parse::<i32>()?;
        ensure!(
            key == fd.to_string() && free(fd),
            "invalid or occupied fd: {key}"
        );
        let def = decode(&val, fd, &mut legacy)?;
        if let Link(p, t) = def {
            links.insert((p, t));
        }
        plan.insert(fd, def);
    }
    // Reserve explicit ids before synthesizing legacy links in fd order.
    let mut slots = 3..cap;
    for (prog, targets) in legacy {
        for tgt in targets.into_iter().filter(|&t| links.insert((prog, t))) {
            let fd = slots.find(|id| !plan.contains_key(id) && free(*id));
            plan.insert(fd.ok_or("no free link slot")?, Link(prog, tgt));
        }
    }
    publish(&plan)
}

fn encode(fd: i32, info: &impl Fn(std::fmt::Arguments)) -> Result<Json> {
    let (h, words, label) = snapshot(fd, 0, "handler disappeared")?;
    let (ty, id, v, aux, mut rec) = (h.ty, h.id, h.value, h.aux, BTreeMap::new());
    let (kind, attr) = match h.kind {
        1 | 3 => {
            let nm = label.ok_or("null input")?;
            let out = if h.kind == 1 {
                info(format_args!("bpf_map_handler name={nm} found at {fd}"));
                ("bpf_map_handler", map_json(h.attr))
            } else {
                info(format_args!("find prog fd={fd} name={nm}"));
                let mut a = object!["type" => ty, "cnt" => aux];
                let hex: String = words
                    .iter()
                    .map(|w| format!("{:016x}", w.to_be()))
                    .collect();
                a.insert("insns".into(), Text(hex));
                ("bpf_prog_handler", a)
            };
            rec.insert("name".into(), Text(nm));
            out
        }
        2 => {
            info(format_args!(
                "bpf_link_handler found at {fd}, link {ty} -> {id}"
            ));
            (
                "bpf_link_handler",
                object!["prog_fd" => ty, "target_fd" => id],
            )
        }
        4 => {
            info(format_args!("bpf_perf_event_handler found at {fd}"));
            rec.insert("enabled".into(), Bool(h.enabled.into_inner()));
            let perf = perf_type(ty);
            let mut a = match ty {
                1 => object!["cpu" => id, "config" => v as i64, "sample_type" => aux as i32],
                2 => object!["pid" => id, "tracepoint_id" => v],
                8 | 9 => object!["addr" => v, "ref_ctr_off" => aux],
                _ if perf.is_some() => object!["pid" => id, "offset" => v, "ref_ctr_off" => aux],
                _ => BTreeMap::new(),
            };
            if let Some((dt, key)) = perf {
                if let Some(k) = key {
                    a.insert(k.into(), Text(label.ok_or("null input")?));
                }
                a.insert("data_type".into(), Text(dt.into()));
            }
            a.insert("type".into(), Number(ty.to_string()));
            ("bpf_perf_event_handler", a)
        }
        _ => return Err("unsupported handler".into()),
    };
    rec.insert("type".into(), Text(kind.into()));
    rec.insert("attr".into(), Object(attr));
    Ok(Object(rec))
}

pub(crate) fn export(path: &Path, info: impl Fn(std::fmt::Arguments)) -> Result<()> {
    ensure!(
        bpftime_capacity() as i32 > 0 && !path.as_os_str().is_empty(),
        "invalid export"
    );
    let mut rec = BTreeMap::new();
    for fd in live_fds() {
        rec.insert(fd.to_string(), encode(fd, &info)?);
    }
    let mut out = String::new();
    if rec.is_empty() {
        out.push_str("null");
    } else {
        Object(rec).write(&mut out, 0);
    }
    Ok(write_snapshot(path, out.as_bytes())?)
}

fn write_snapshot(path: &Path, data: &[u8]) -> io::Result<()> {
    let tgt = match path.is_symlink().then(|| path.canonicalize()) {
        None => path.to_owned(),
        Some(Err(e)) if e.kind() == ErrorKind::NotFound => return fs::write(path, data),
        Some(r) => r?,
    };
    let meta = tgt.metadata().ok();
    if meta.as_ref().is_some_and(|m| !m.is_file()) {
        return fs::File::options().write(true).open(tgt)?.write_all(data);
    }
    // Replace regular files atomically without replacing the symlink itself.
    let mut opts = fs::File::options();
    let mode = if meta.is_some() { 0o600 } else { 0o666 };
    opts.write(true).create_new(true).mode(mode);
    let mode = meta.map(|m| fs::Permissions::from_mode(m.permissions().mode() & 0o777));
    for i in 0..64 {
        let tmp = tgt.with_file_name(format!(".bpftime-export-{}-{i}", std::process::id()));
        let mut f = match opts.open(&tmp) {
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            r => r?,
        };
        let go = || -> io::Result<()> {
            if let Some(p) = &mode {
                f.set_permissions(p.clone())?;
            }
            f.write_all(data)?;
            drop(f);
            fs::rename(&tmp, &tgt)
        };
        return go().inspect_err(|_| _ = fs::remove_file(&tmp));
    }
    Err(io::Error::other("no free export filename"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_import_guards() -> Result<()> {
        let accepts = |ty, key, value, entries| -> Result<bool> {
            let map = Json::parse(&format!(
                r#"{{"type":"bpf_map_handler","name":"m","attr":{{
                    "map_type":{ty},"key_size":{key},"value_size":{value},"max_entries":{entries}
                }}}}"#
            ))?;
            Ok(decode(&map, 3, &mut BTreeMap::new()).is_ok())
        };
        // HASH and ARRAY require both dimensions. RINGBUF requires neither.
        for ty in [1, 2] {
            assert!(accepts(ty, 4, 4, 1)?);
            assert!(!accepts(ty, 0, 4, 1)?);
            assert!(!accepts(ty, 4, 0, 1)?);
        }
        assert!(accepts(27, 0, 0, 4096)?);
        assert!(!accepts(12, 4, 4, 0)?);
        assert!(accepts(12, 4, 4, 1)?);
        assert_eq!(accepts(3, 4, 4, 1)?, cfg!(feature = "libbpf"));
        assert_eq!(accepts(7, 4, 8, 1)?, cfg!(feature = "libbpf"));
        Ok(())
    }

    #[test]
    fn replace_snapshot_through_symlink() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("bpftime-export-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let (target, link) = (dir.join("snapshot"), dir.join("link"));
        fs::write(&target, "{}")?;
        std::os::unix::fs::symlink(&target, &link)?;
        write_snapshot(&link, b"null")?;
        assert!(link.is_symlink());
        assert_eq!(fs::read_to_string(target)?, "null");
        Ok(fs::remove_dir_all(dir)?)
    }
}
