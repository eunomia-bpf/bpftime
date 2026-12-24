// SPDX-License-Identifier: MIT
//! A snapshot describes definitions, not live map contents. The caller
//! quiesces the registry for the duration of an import.
use crate::{json::Json, Result};
use bpftime_runtime::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{CString, OsStr},
    fs::{self, OpenOptions},
    io,
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::Path,
};
use Json::*;

const MAP: &str = "bpf_map_handler";
const PROGRAM: &str = "bpf_prog_handler";
const LINK: &str = "bpf_link_handler";
const EVENT: &str = "bpf_perf_event_handler";

pub enum Definition {
    Map(CString, MapAttr),
    Program(CString, i32, Vec<u8>),
    Event(i32, i32, Option<CString>, u64, usize, bool),
    Link(i32, i32),
}
use Definition::*;
pub type Plan = BTreeMap<i32, Definition>;

fn validate(a: MapAttr) -> Result<MapAttr> {
    let (k, v, n) = (a.key_size, a.value_size, a.max_ents);
    let fits = n.checked_mul(v).is_some();
    let cpus = || (bpftime_possible_cpus() as u32).checked_mul(v);
    let stride = 4 + k as u64 + v as u64;
    let valid = match a.ty {
        1 => k > 0 && n <= u32::MAX - 4 && (2 * n as u64).checked_mul(stride).is_some(),
        2 => k == 4 && fits,
        3 => cfg!(feature = "libbpf") && k == 4 && v == 4,
        4 => k == 4 && v == 4,
        5 => k > 0 && cpus().is_some(),
        6 => k == 4 && cpus().and_then(|s| s.checked_mul(n)).is_some(),
        7 => cfg!(feature = "libbpf") && k == 4 && v % 8 == 0,
        9 => k > 0,
        11 => (5..=260).contains(&k),
        12 => k == 4 && v == 4 && fits,
        22 | 23 => k == 0 && fits,
        27 => k == 0 && v == 0 && n.is_power_of_two() && n <= 1 << 30,
        30 => k == 0,
        _ => false,
    };
    let valid = valid && n != 0 && (a.ty == 27 || v != 0);
    ensure!(valid, "unsupported map type or invalid dimensions");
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

// Optional map fields use their ABI names in both directions.
macro_rules! map_fields {
    ($($field:ident => $json:literal),*; $($key:ident),*) => {
        fn map_attr(a: &Json) -> Result<MapAttr> {
            validate(MapAttr {
                $($field: a.num($json)?,)*
                $($key: a.optional(stringify!($key))?,)*
                gpu_thread_count: 1024,
            })
        }
        fn map_json(a: MapAttr) -> BTreeMap<String,Json> {
            object![$($json => a.$field,)*
                $(stringify!($key) => a.$key),* ]
        }
    };
}
macro_rules! object {
    ($($key:expr => $v:expr),*) => {
        BTreeMap::from([$(($key.into(), Number($v.to_string()))),*])
    };
}
map_fields! {
    ty => "map_type", max_ents => "max_entries", key_size => "key_size", value_size => "value_size";
    flags, ifindex, btf_vmlinux_value_type_id, btf_id,
    btf_key_type_id, btf_value_type_id, map_extra, kernel_bpf_map_id
}

fn decode(v: &Json, fd: i32, legacy: &mut BTreeMap<i32, Vec<i32>>) -> Result<Definition> {
    let a = v.field("attr")?;
    Ok(match v.text("type")? {
        MAP => Map(v.cstring("name")?, map_attr(a)?),
        PROGRAM => {
            let ty = a.num("type")?;
            let hex = a.text("insns")?;
            let valid = ty >= 0
                && hex.len() % 16 == 0
                && hex.bytes().all(|b| b.is_ascii_hexdigit())
                && hex.len() / 16 == a.num::<usize>("cnt")?;
            ensure!(valid, "invalid program type or bytecode length");
            let mut code = Vec::with_capacity(hex.len() / 2);
            for i in (0..hex.len()).step_by(16) {
                code.extend(u64::from_str_radix(&hex[i..i + 16], 16)?.to_be_bytes());
            }
            if let Some(list) = a.get("attach_fds") {
                let Array(items) = list else {
                    return Err("attach_fds must be an array".into());
                };
                legacy.insert(fd, items.iter().map(Json::integer).collect::<Result<_>>()?);
            }
            Program(v.cstring("name")?, ty, code)
        }
        EVENT => {
            let ty = a.num("type")?;
            let (expected, key) = perf_type(ty).ok_or("unsupported perf event type")?;
            if a.get("data_type").is_some() {
                let dt = a.text("data_type")?;
                let alias =
                    ty == 1 && matches!(dt, "software_perf_event_data" | "software_perf_event");
                let valid = dt == expected || alias;
                ensure!(valid, "perf event type and data_type disagree");
            }
            let Bool(enabled) = v.field("enabled")? else {
                return Err("expected enabled boolean".into());
            };
            let pid = || a.num::<i32>("pid");
            let name = key.map(|k| a.cstring(k)).transpose()?;
            let ref_ctr = || a.optional("ref_ctr_off");
            let (id, value, aux) = match ty {
                1 => (
                    a.num("cpu")?,
                    a.num::<i64>("config")? as u64,
                    a.num::<i32>("sample_type")? as usize,
                ),
                2 => (pid()?, a.num::<i32>("tracepoint_id")? as u64, 0),
                8 | 9 => (0, a.num("addr")?, ref_ctr()?),
                _ => (pid()?, a.num::<i64>("offset")?.try_into()?, ref_ctr()?),
            };
            Event(ty, id, name, value, aux, *enabled)
        }
        LINK => Link(a.num("prog_fd")?, a.num("target_fd")?),
        _ => return Err("unsupported handler type".into()),
    })
}

pub fn load(fd: i32, json: &OsStr) -> Result<()> {
    import(json.to_str().ok_or("invalid JSON")?, Some(fd))
}

fn import(input: &str, single: Option<i32>) -> Result<()> {
    let doc = Json::parse(input)?;
    let capacity = bpftime_capacity() as i32;
    ensure!(capacity > 0, "no shared memory registry");
    let items = match (single, doc) {
        (Some(fd), v) => BTreeMap::from([(fd.to_string(), v)]),
        (None, Object(map)) => map,
        (None, Null) => return Ok(()),
        _ => return Err("expected an fd-keyed object".into()),
    };
    let free = |fd| (3..capacity).contains(&fd) && !has_handler(fd, 0);
    let mut plan = Plan::new();
    let mut links = BTreeSet::new();
    let mut legacy = BTreeMap::new();
    for (key, v) in items {
        let fd = key.parse::<i32>()?;
        let valid = key == fd.to_string() && free(fd);
        ensure!(valid, "invalid or occupied fd: {key}");
        let def = decode(&v, fd, &mut legacy)?;
        if let Link(p, t) = def {
            links.insert((p, t));
        }
        plan.insert(fd, def);
    }
    // Reserve explicit ids before synthesizing legacy links in fd order.
    let mut slots = 3..capacity;
    for (p, targets) in legacy {
        for t in targets {
            if links.insert((p, t)) {
                let fd = slots
                    .find(|f| !plan.contains_key(f) && free(*f))
                    .ok_or("no free link slot")?;
                plan.insert(fd, Link(p, t));
            }
        }
    }
    let matches = |fd: i32, kind| match plan.get(&fd) {
        Some(def) => matches!((def, kind), (Program(..), 3) | (Event(..), 4)),
        None => (3..capacity).contains(&fd) && has_handler(fd, kind),
    };
    for (p, t) in links {
        let valid = matches(p, 3) && matches(t, 4);
        ensure!(valid, "link must reference a program and a perf event");
    }
    // Publish links last. Stable fd order lets rollback replay the same prefix.
    let rows = plan.iter();
    let links = |(_, d): &(_, &Definition)| matches!(d, Link(..));
    let ordered = rows.clone().filter(|r| !links(r)).chain(rows.filter(links));
    let publish = || {
        for (i, (&fd, def)) in ordered.clone().enumerate() {
            if let Err(e) = crate::publish(fd, Some(def)) {
                for (&id, _) in ordered.take(i) {
                    crate::publish(id, None)?;
                }
                return Err(e);
            }
        }
        Ok(())
    };
    #[cfg(feature = "verifier")]
    return crate::with_maps(&plan, publish);
    #[cfg(not(feature = "verifier"))]
    publish()
}

fn encode(fd: i32, info: &impl Fn(std::fmt::Arguments)) -> Result<Json> {
    let (h, words) = crate::snapshot(fd, 0, || "handler disappeared".into())?;
    let (ty, id) = (h.ty, h.id);
    let mut record = BTreeMap::new();
    let (kind, attr) = match h.kind {
        1 => (MAP, map_json(h.attr)),
        2 => {
            info(format_args!("{LINK} found at {fd}, link {ty} -> {id}"));
            (LINK, object!["prog_fd" => ty, "target_fd" => id])
        }
        3 => {
            use std::fmt::Write;
            let mut hex = String::with_capacity(h.len * 2);
            for word in words {
                write!(hex, "{:016x}", word.to_be())?;
            }
            let mut a = object!["type"=>ty,"cnt"=>h.aux];
            a.insert("insns".into(), Text(hex));
            (PROGRAM, a)
        }
        4 => {
            info(format_args!("{EVENT} found at {fd}"));
            record.insert(
                "enabled".into(),
                Bool(h.enabled.load(core::sync::atomic::Ordering::Acquire)),
            );
            let perf = perf_type(ty);
            let mut a = match ty {
                1 => object!["cpu"=>id, "config"=>h.value as i64, "sample_type"=>h.aux as i32],
                2 => object!["pid"=>id, "tracepoint_id"=>h.value],
                8 | 9 => object!["addr"=>h.value, "ref_ctr_off"=>h.aux],
                _ if perf.is_some() => object!["pid"=>id, "offset"=>h.value, "ref_ctr_off"=>h.aux],
                _ => BTreeMap::new(),
            };
            if let Some((dt, key)) = perf {
                if let Some(key) = key {
                    a.insert(key.into(), Text(crate::name(fd)?));
                }
                a.insert("data_type".into(), Text(dt.into()));
            }
            a.insert("type".into(), Number(ty.to_string()));
            (EVENT, a)
        }
        _ => return Err("unsupported handler".into()),
    };
    if matches!(h.kind, 1 | 3) {
        let name = crate::name(fd)?;
        match h.kind {
            1 => info(format_args!("{MAP} name={name} found at {fd}")),
            _ => info(format_args!("find prog fd={fd} name={name}")),
        }
        record.insert("name".into(), Text(name));
    }
    record.insert("type".into(), Text(kind.into()));
    record.insert("attr".into(), Object(attr));
    Ok(Object(record))
}

pub fn export(path: &Path, info: impl Fn(std::fmt::Arguments)) -> Result<()> {
    let valid = bpftime_capacity() as i32 > 0 && !path.as_os_str().is_empty();
    ensure!(valid, "invalid export");
    let mut records = BTreeMap::new();
    let mut fd = bpftime_next_live(0);
    while fd >= 0 {
        records.insert(fd.to_string(), encode(fd, &info)?);
        fd = bpftime_next_live(fd + 1);
    }
    return_if!(records.is_empty(), write_snapshot(path, "null"));
    let mut out = String::new();
    Object(records).write(&mut out, 0);
    write_snapshot(path, &out)
}

fn write_snapshot(path: &Path, out: &str) -> Result<()> {
    let mut opts = OpenOptions::new();
    opts.write(true);
    let write = |file| crate::write_and_close(file, out.as_bytes());
    let target = match path.is_symlink().then(|| path.canonicalize()) {
        None => path.to_owned(),
        Some(Ok(p)) => p,
        Some(Err(e)) if e.kind() == io::ErrorKind::NotFound => {
            return Ok(write(opts.create(true).open(path)?)?)
        }
        Some(Err(e)) => return Err(e.into()),
    };
    let meta = target.metadata().ok();
    if meta.as_ref().is_some_and(|m| !m.is_file()) {
        return Ok(write(opts.open(target)?)?);
    }
    // Replace regular files atomically without replacing the symlink itself.
    opts.create_new(true)
        .mode(if meta.is_some() { 0o600 } else { 0o666 });
    for i in 0..64 {
        let temp = target.with_file_name(format!(".bpftime-export-{}-{i}", std::process::id()));
        let file = match opts.open(&temp) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        };
        let replace = || {
            if let Some(m) = meta {
                file.set_permissions(fs::Permissions::from_mode(m.permissions().mode() & 0o777))?;
            }
            write(file)?;
            fs::rename(&temp, target)
        };
        return Ok(replace().inspect_err(|_| {
            let _ = fs::remove_file(temp);
        })?);
    }
    Err("no free export filename".into())
}

pub fn read(path: &Path) -> Result<()> {
    import(&fs::read_to_string(path)?, None)
}

#[test]
fn replace_snapshot_through_symlink() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("bpftime-export-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let target = dir.join("snapshot");
    let link = dir.join("link");
    fs::write(&target, "{}")?;
    std::os::unix::fs::symlink(&target, &link)?;
    write_snapshot(&link, "null")?;
    assert!(link.is_symlink());
    assert_eq!(fs::read_to_string(target)?, "null");
    Ok(fs::remove_dir_all(dir)?)
}
