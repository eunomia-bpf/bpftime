// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! A snapshot describes definitions, not live map contents. The caller
//! quiesces the registry for the duration of an import.

use crate::json::Json::{self, Array, Bool, Null, Object};
use crate::{json::quote, publish, Result};
use bpftime_runtime::*;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, ErrorKind, Write};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::{ffi::OsStr, fmt::Write as _, fs, os::unix::fs::*, path::Path};
use Definition::{Event, Link, Map, Program};

pub(crate) enum Definition {
    Map(String, MapAttr),
    Program(String, i32, Vec<u8>),
    Event(i32, i32, String, u64, usize, bool),
    Link(i32, i32),
}
pub type Plan = BTreeMap<i32, Definition>;

// Reject unsupported map types and overflowing dimensions before publishing into SHM.
fn validate(attr: MapAttr) -> Result<MapAttr> {
    let (key, val, max) = (attr.key_size, attr.value_size, attr.max_ents);
    let (lb, fits) = (cfg!(feature = "libbpf"), max.checked_mul(val).is_some());
    let pcpu = || (bpftime_possible_cpus() as u32).checked_mul(val);
    let ok = match attr.ty {
        1 => {
            let ent = 4 + key as u64 + val as u64;
            key > 0 && max <= u32::MAX - 4 && (2 * max as u64).checked_mul(ent).is_some()
        }
        2 | 12 => key == 4 && fits && (attr.ty == 2 || val == 4),
        3 | 4 => key == 4 && val == 4 && (attr.ty == 4 || lb),
        5 => key > 0 && pcpu().is_some(),
        6 => key == 4 && pcpu().and_then(|sz| sz.checked_mul(max)).is_some(),
        7 => lb && key == 4 && val % 8 == 0,
        9 => key > 0,
        11 => (5..=260).contains(&key),
        22 | 23 | 30 => key == 0 && (attr.ty == 30 || fits),
        27 => key == 0 && val == 0 && max.is_power_of_two() && max <= 1 << 30,
        _ => false,
    };
    // An empty array of maps can return key zero forever during iteration.
    let ok = ok && max != 0 && (attr.ty == 27 || val != 0);
    ensure!(ok, "invalid map dimensions");
    Ok(attr)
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

const I2: &str = ",\n        ";
const I3: &str = ",\n            ";
// Optional map fields use their ABI names in both directions.
macro_rules! map_fields {
    ($($field:ident => $jkey:literal),*; $($opt:ident),*) => {
        fn map_attr(js: &Json) -> Result<MapAttr> {
            validate(MapAttr {
                $($field: js.num($jkey)?,)*
                $($opt: js.optional(stringify!($opt))?,)*
                gpu_thread_count: 1024,
            })
        }
        fn map_json(at: MapAttr) -> String {
            [$(format!("\"{}\": {}", $jkey, at.$field),)*
             $(format!("\"{}\": {}", stringify!($opt), at.$opt)),*].join(I3)
        }
    };
}
map_fields! {
    ty => "map_type", max_ents => "max_entries", key_size => "key_size", value_size => "value_size";
    flags, ifindex, btf_vmlinux_value_type_id, btf_id, btf_key_type_id, btf_value_type_id,
    map_extra, kernel_bpf_map_id
}

fn decode(val: &Json, fd: i32, legacy: &mut BTreeMap<i32, Vec<i32>>) -> Result<Definition> {
    let at = val.field("attr")?;
    Ok(match val.text("type")? {
        "bpf_map_handler" => Map(val.text("name")?.into(), map_attr(at)?),
        "bpf_prog_handler" => {
            let (ty, hex) = (at.num("type")?, at.text("insns")?);
            let ok = ty >= 0
                && at.num::<usize>("cnt")?.checked_mul(16) == Some(hex.len())
                && hex.bytes().all(|ch| ch.is_ascii_hexdigit());
            ensure!(ok, "bad insns");
            let byte = |off| Ok(u8::from_str_radix(&hex[off..off + 2], 16)?);
            let code = (0..hex.len()).step_by(2).map(byte).collect::<Result<_>>()?;
            if let Some(list) = at.get("attach_fds") {
                let Array(xs) = list else {
                    return Err("attach_fds must be an array".into());
                };
                legacy.insert(fd, xs.iter().map(Json::integer).collect::<Result<_>>()?);
            }
            Program(val.text("name")?.into(), ty, code)
        }
        "bpf_perf_event_handler" => {
            let ty = at.num("type")?;
            let (exp, key) = perf_type(ty).ok_or("unsupported perf event type")?;
            if at.get("data_type").is_some() {
                let dt = at.text("data_type")?;
                let sw =
                    ty == 1 && matches!(dt, "software_perf_event_data" | "software_perf_event");
                ensure!(dt == exp || sw, "perf event type/data_type mismatch");
            }
            let Bool(en) = val.field("enabled")? else {
                return Err("expected enabled".into());
            };
            let name = key.map_or(Ok(String::new()), |col| at.text(col).map(str::to_owned))?;
            let (s64, s32) = (|col| at.num::<i64>(col), |col| at.num::<i32>(col));
            let off = || at.optional("ref_ctr_off");
            let (id, raw_v, aux) = match ty {
                1 => (s32("cpu")?, s64("config")? as _, s32("sample_type")? as _),
                2 => (at.num("pid")?, s32("tracepoint_id")? as u64, 0),
                8 | 9 => (0, at.num("addr")?, off()?),
                _ => (at.num("pid")?, s64("offset")?.try_into()?, off()?),
            };
            Event(ty, id, name, raw_v, aux, *en)
        }
        "bpf_link_handler" => Link(at.num("prog_fd")?, at.num("target_fd")?),
        _ => return Err("unsupported handler type".into()),
    })
}

pub(crate) fn import_file(path: &OsStr) -> Result<()> {
    import(&fs::read_to_string(Path::new(path))?, None)
}
pub(crate) fn import_one(fd: i32, json: &OsStr) -> Result<()> {
    import(json.to_str().ok_or("invalid JSON")?, Some(fd))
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
        let ok = key == fd.to_string() && free(fd);
        ensure!(ok, "invalid or occupied fd: {key}");
        let def = decode(&val, fd, &mut legacy)?;
        if let Link(prog, tgt) = def {
            links.insert((prog, tgt));
        }
        plan.insert(fd, def);
    }
    // Reserve explicit ids before synthesizing legacy links in fd order.
    let mut slots = 3..cap;
    for (prog, targets) in legacy {
        for tgt in targets.into_iter().filter(|&to| links.insert((prog, to))) {
            let fd = slots.find(|id| !plan.contains_key(id) && free(*id));
            plan.insert(fd.ok_or("no free link slot")?, Link(prog, tgt));
        }
    }
    publish(&plan)
}

// Copy descriptor, bytecode, and name while the registry is quiescent.
fn encode(fd: i32, info: &impl Fn(std::fmt::Arguments)) -> Result<String> {
    let to_hex = |byte: &AtomicU8| format!("{:02x}", byte.load(Relaxed));
    let read = |slot: &Handler| {
        let hex: Option<String> = slot.insns().map(|s| s.iter().map(to_hex).collect());
        let label = slot.label_cstr().to_str().ok().map(str::to_owned);
        (slot.snapshot(), hex, label)
    };
    let (hdr, insns, label) = handler_fields(fd, 0, read).ok_or("handler disappeared")?;
    let label = label.ok_or("null input")?;
    let (ty, id, val, aux) = (hdr.ty, hdr.id, hdr.value, hdr.aux);
    let nm = || format!(r#"{I2}"name": {}"#, quote(&label));
    let (kind, ex, attr) = match hdr.kind {
        1 => {
            info(format_args!("bpf_map_handler name={label} found at {fd}"));
            ("bpf_map_handler", nm(), map_json(hdr.attr))
        }
        3 => {
            let hex = insns.ok_or("bad insns")?;
            info(format_args!("find prog fd={fd} name={label}"));
            let at = format!(r#""cnt": {aux}{I3}"insns": "{hex}"{I3}"type": {ty}"#);
            ("bpf_prog_handler", nm(), at)
        }
        2 => {
            info(format_args!(
                "bpf_link_handler found at {fd}, link {ty} -> {id}"
            ));
            let at = format!(r#""prog_fd": {ty}{I3}"target_fd": {id}"#);
            ("bpf_link_handler", String::new(), at)
        }
        4 => {
            info(format_args!("bpf_perf_event_handler found at {fd}"));
            let mut at = String::new();
            if let Some((dt, key)) = perf_type(ty) {
                let (vi, ai) = (val as i64, aux as i32);
                at = match ty {
                    1 => format!(r#""config": {vi}{I3}"cpu": {id}{I3}"sample_type": {ai}{I3}"#),
                    2 => format!(r#""pid": {id}{I3}"tracepoint_id": {val}{I3}"#),
                    8 | 9 => format!(r#""addr": {val}{I3}"ref_ctr_off": {aux}{I3}"#),
                    _ => format!(r#""offset": {val}{I3}"pid": {id}{I3}"ref_ctr_off": {aux}{I3}"#),
                };
                if let Some(col) = key {
                    let _ = write!(at, r#""{col}": {}{I3}"#, quote(&label));
                }
                _ = write!(at, r#""data_type": "{dt}"{I3}"#);
            }
            let en = format!(r#"{I2}"enabled": {}"#, hdr.enabled.into_inner());
            ("bpf_perf_event_handler", en, format!(r#"{at}"type": {ty}"#))
        }
        _ => return Err("unsupported handler".into()),
    };
    let (n2, n3) = (&I2[1..], &I3[1..]);
    Ok(format!(
        "{{{n2}\"attr\": {{{n3}{attr}{n2}}}{ex}{I2}\"type\": \"{kind}\"\n    }}"
    ))
}

pub(crate) fn export(path: &OsStr, info: impl Fn(std::fmt::Arguments)) -> Result<()> {
    let ok = bpftime_capacity() as i32 > 0 && !path.is_empty();
    ensure!(ok, "invalid export");
    let row = |fd| Ok(format!("\"{fd}\": {}", encode(fd, &info)?));
    let mut rows: Vec<_> = live_fds().map(row).collect::<Result<_>>()?;
    rows.sort();
    let body = format!("{{\n    {}\n}}", rows.join(",\n    "));
    let out = if rows.is_empty() { "null" } else { &body };
    Ok(write_snapshot(Path::new(path), out.as_bytes())?)
}

fn write_snapshot(path: &Path, data: &[u8]) -> io::Result<()> {
    let tgt = match path.is_symlink().then(|| path.canonicalize()) {
        None => path.to_owned(),
        Some(Err(err)) if err.kind() == ErrorKind::NotFound => return fs::write(path, data),
        Some(res) => res?,
    };
    let meta = tgt.metadata().ok();
    if meta.as_ref().is_some_and(|md| !md.is_file()) {
        return fs::File::options().write(true).open(tgt)?.write_all(data);
    }
    // Replace regular files atomically without replacing the symlink itself.
    let mut opts = fs::File::options();
    let um = if meta.is_some() { 0o600 } else { 0o666 };
    opts.write(true).create_new(true).mode(um);
    let mode = meta.map(|md| fs::Permissions::from_mode(md.permissions().mode() & 0o777));
    for idx in 0..64 {
        let tmp = tgt.with_file_name(format!(".bpftime-export-{}-{idx}", std::process::id()));
        let mut fh = match opts.open(&tmp) {
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            res => res?,
        };
        let res = mode
            .map_or(Ok(()), |pm| fh.set_permissions(pm))
            .and_then(|()| fh.write_all(data))
            .and_then(|()| fs::rename(&tmp, &tgt));
        return res.inspect_err(|_| _ = fs::remove_file(&tmp));
    }
    Err(io::Error::other("no free export filename"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_import_guards() -> Result<()> {
        let accepts = |ty, key, value, entries| -> Result<bool> {
            let src = format!(
                r#"{{"type":"bpf_map_handler","name":"m","attr":{{
                    "map_type":{ty},"key_size":{key},"value_size":{value},"max_entries":{entries}
                }}}}"#
            );
            Ok(decode(&Json::parse(&src)?, 3, &mut BTreeMap::new()).is_ok())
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
