// SPDX-License-Identifier: MIT
//! A snapshot describes definitions, not live map contents. The caller
//! quiesces the registry for the duration of an import.
#![forbid(unsafe_code)]
use crate::{json::Json, Result};
use bpftime_runtime::{bpftime_next_live, bpftime_possible_cpus, MapAttr};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::CString,
    fs::{self, OpenOptions},
    io,
    os::unix::fs::{OpenOptionsExt, PermissionsExt},
    path::Path,
};
use Json::*;

pub enum Definition {
    Map(CString, MapAttr),
    Program(CString, i32, Vec<u8>),
    Event(i32, i32, CString, u64, usize, bool),
    Link(i32, i32),
}
use Definition::*;
pub type Plan = BTreeMap<i32, Definition>;

fn validate(a: MapAttr) -> Result<MapAttr> {
    let (k, v, n) = (a.key_size, a.value_size, a.max_ents);
    let cpus = || (bpftime_possible_cpus() as u32).checked_mul(v);
    let stride = 4 + k as u64 + v as u64;
    let valid = match a.ty {
        1 => k > 0 && n <= u32::MAX - 4 && (2 * n as u64).checked_mul(stride).is_some(),
        2 => k == 4 && n.checked_mul(v).is_some(),
        3 => cfg!(feature = "libbpf") && k == 4 && v == 4,
        4 => k == 4 && v == 4,
        5 => k > 0 && cpus().is_some(),
        6 => k == 4 && cpus().and_then(|s| s.checked_mul(n)).is_some(),
        7 => cfg!(feature = "libbpf") && k == 4 && v % 8 == 0,
        9 => k > 0,
        11 => (5..=260).contains(&k),
        12 => k == 4 && v == 4 && n.checked_mul(v).is_some(),
        22 | 23 => k == 0 && n.checked_mul(v).is_some(),
        27 => k == 0 && v == 0 && n.is_power_of_two() && n <= 1 << 30,
        30 => k == 0,
        _ => false,
    };
    if !valid || n == 0 || (a.ty != 27 && v == 0) {
        return Err("unsupported map type or invalid dimensions".into());
    }
    Ok(a)
}

fn perf_type(ty: i32) -> Result<(&'static str, Option<&'static str>)> {
    Ok(match ty {
        1 => ("software_perf_event_shared_ptr", None),
        2 => ("tracepoint_perf_event_data", None),
        6 | 7 | 1008 | 1009 => ("uprobe_perf_event_data", Some("_module_name")),
        8 | 9 => ("kprobe_perf_event_data", Some("func_name")),
        _ => return Err("unsupported perf event type".into()),
    })
}

// Optional map fields use their ABI names in both directions.
macro_rules! map_fields {
    ($($key:ident),*) => {
        fn map_attr(a: &Json) -> Result<MapAttr> {
            validate(MapAttr {
                ty: a.num("map_type")?, max_ents: a.num("max_entries")?,
                key_size: a.num("key_size")?, value_size: a.num("value_size")?,
                $($key: a.optional(stringify!($key))?,)*
                gpu_thread_count: 1024,
            })
        }
        fn map_json(a: MapAttr) -> BTreeMap<String,Json> {
            object![ "map_type" => a.ty, "max_entries" => a.max_ents,
                "key_size" => a.key_size, "value_size" => a.value_size,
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
    flags, ifindex, btf_vmlinux_value_type_id, btf_id,
    btf_key_type_id, btf_value_type_id, map_extra, kernel_bpf_map_id
}

fn decode(v: &Json, fd: i32, legacy: &mut BTreeMap<i32, Vec<i32>>) -> Result<Definition> {
    let a = v.field("attr")?;
    let name = || -> Result<CString> { Ok(CString::new(v.text("name")?)?) };
    Ok(match v.text("type")? {
        "bpf_map_handler" => Map(name()?, map_attr(a)?),
        "bpf_prog_handler" => {
            let ty = a.num("type")?;
            let hex = a.text("insns")?;
            if ty < 0
                || !hex.bytes().all(|b| b.is_ascii_hexdigit())
                || hex.len() % 16 != 0
                || hex.len() / 16 != a.num::<usize>("cnt")?
            {
                return Err("invalid program type or bytecode length".into());
            }
            let code = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16))
                .collect::<std::result::Result<_, _>>()?;
            if let Some(list) = a.get("attach_fds") {
                let Array(items) = list else {
                    return Err("attach_fds must be an array".into());
                };
                legacy.insert(fd, items.iter().map(Json::integer).collect::<Result<_>>()?);
            }
            Program(name()?, ty, code)
        }
        "bpf_perf_event_handler" => {
            let ty = a.num("type")?;
            let (expected, key) = perf_type(ty)?;
            if a.get("data_type").is_some() {
                let dt = a.text("data_type")?;
                let alias =
                    ty == 1 && matches!(dt, "software_perf_event_data" | "software_perf_event");
                if dt != expected && !alias {
                    return Err("perf event type and data_type disagree".into());
                }
            }
            let Bool(enabled) = v.field("enabled")? else {
                return Err("expected enabled boolean".into());
            };
            let pid = || a.num::<i32>("pid");
            let name = key.map_or(Ok(""), |k| a.text(k))?;
            let (id, value) = match ty {
                1 => (a.num("cpu")?, a.num::<i64>("config")? as u64),
                2 => (pid()?, a.num::<i32>("tracepoint_id")? as u64),
                8 | 9 => (0, a.num("addr")?),
                _ => (pid()?, a.num::<i64>("offset")?.try_into()?),
            };
            let aux = match ty {
                1 => a.num::<i32>("sample_type")? as usize,
                2 => 0,
                _ => a.optional("ref_ctr_off")?,
            };
            Event(ty, id, CString::new(name)?, value, aux, *enabled)
        }
        "bpf_link_handler" => Link(a.num("prog_fd")?, a.num("target_fd")?),
        _ => return Err("unsupported handler type".into()),
    })
}

pub fn import(input: &str, single: Option<i32>) -> Result<()> {
    let doc = Json::parse(input)?;
    let capacity = crate::capacity();
    ensure!(capacity > 0, "no shared memory registry");
    let items = match (single, doc) {
        (Some(fd), v) => BTreeMap::from([(fd.to_string(), v)]),
        (None, Object(map)) => map,
        (None, Null) => return Ok(()),
        _ => return Err("expected an fd-keyed object".into()),
    };
    let mut plan = Plan::new();
    let mut links = BTreeSet::new();
    let mut legacy = BTreeMap::new();
    for (key, v) in items {
        let fd = key.parse::<i32>()?;
        if fd < 3 || fd >= capacity || key != fd.to_string() || crate::handler(fd).is_some() {
            return Err(format!("invalid or occupied fd: {key}").into());
        }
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
                    .find(|f| !plan.contains_key(f) && crate::handler(*f).is_none())
                    .ok_or("no free link slot")?;
                plan.insert(fd, Link(p, t));
            }
        }
    }
    let kind = |fd: &i32| match plan.get(fd) {
        Some(Program(..)) => 3,
        Some(Event(..)) => 4,
        Some(_) => 0,
        None if *fd >= 3 && *fd < capacity => crate::handler(*fd).map_or(0, |h| h.kind),
        _ => 0,
    };
    for (p, t) in links {
        ensure!(
            kind(&p) == 3 && kind(&t) == 4,
            "link must reference a program and a perf event"
        );
    }
    let mut staged = Vec::with_capacity(plan.len());
    let mut publish = || {
        for link in [false, true] {
            for (&fd, def) in &plan {
                if matches!(def, Link(..)) == link {
                    crate::create(fd, def)?;
                    staged.push(fd);
                }
            }
        }
        Ok(())
    };
    #[cfg(feature = "verifier")]
    let result = crate::with_maps(&plan, &mut publish);
    #[cfg(not(feature = "verifier"))]
    let result = publish();
    result.inspect_err(|_| staged.into_iter().for_each(crate::unpublish))
}

fn encode(fd: i32, info: &impl Fn(std::fmt::Arguments)) -> Result<Json> {
    let h = crate::handler(fd).ok_or("handler disappeared")?;
    let (ty, id) = (h.ty, h.id);
    let mut record = BTreeMap::new();
    let mut named = |kind| -> Result<_> {
        let name = crate::name(fd)?;
        if h.kind == 1 {
            info(format_args!("{kind} name={name} found at {fd}"));
        } else {
            info(format_args!("find prog fd={fd} name={name}"));
        }
        record.insert("name".into(), Text(name));
        Ok(kind)
    };
    let (kind, attr) = match h.kind {
        1 => (named("bpf_map_handler")?, map_json(h.attr)),
        2 => {
            info(format_args!(
                "bpf_link_handler found at {fd}, link {ty} -> {id}"
            ));
            ("bpf_link_handler", object!["prog_fd"=>ty,"target_fd"=>id])
        }
        3 => {
            use std::fmt::Write;
            let mut hex = String::with_capacity(h.len * 2);
            for byte in crate::code(&h)?.into_iter().flat_map(u64::to_ne_bytes) {
                write!(hex, "{byte:02x}")?;
            }
            let mut a = object!["type"=>ty,"cnt"=>h.aux];
            a.insert("insns".into(), Text(hex));
            (named("bpf_prog_handler")?, a)
        }
        4 => {
            info(format_args!("bpf_perf_event_handler found at {fd}"));
            record.insert("enabled".into(), Bool(h.enabled));
            let mut a = match ty {
                1 => object!["cpu"=>id, "config"=>h.value as i64, "sample_type"=>h.aux as i32],
                2 => object!["pid"=>id, "tracepoint_id"=>h.value],
                8 | 9 => object!["addr"=>h.value, "ref_ctr_off"=>h.aux],
                _ => object!["pid"=>id, "offset"=>h.value, "ref_ctr_off"=>h.aux],
            };
            if let Ok((dt, key)) = perf_type(ty) {
                if let Some(key) = key {
                    a.insert(key.into(), Text(crate::name(fd)?));
                }
                a.insert("data_type".into(), Text(dt.into()));
                a.insert("type".into(), Number(ty.to_string()));
            } else {
                a = object!["type"=>ty];
            }
            ("bpf_perf_event_handler", a)
        }
        _ => return Err("unsupported handler".into()),
    };
    record.insert("type".into(), Text(kind.into()));
    record.insert("attr".into(), Object(attr));
    Ok(Object(record))
}

pub fn export(path: &Path, info: impl Fn(std::fmt::Arguments)) -> Result<()> {
    ensure!(
        crate::capacity() > 0 && !path.as_os_str().is_empty(),
        "invalid export"
    );
    let mut records = BTreeMap::new();
    let mut fd = bpftime_next_live(0);
    while fd >= 0 {
        records.insert(fd.to_string(), encode(fd, &info)?);
        fd = bpftime_next_live(fd + 1);
    }
    let mut out = String::new();
    if records.is_empty() {
        return write_snapshot(path, "null");
    }
    Object(records).write(&mut out, 0);
    write_snapshot(path, &out)
}

fn write_snapshot(path: &Path, out: &str) -> Result<()> {
    let (target, dangling) = if path.is_symlink() {
        match path.canonicalize() {
            Ok(p) => (p, false),
            Err(e) if e.kind() == io::ErrorKind::NotFound => (path.to_owned(), true),
            Err(e) => return Err(e.into()),
        }
    } else {
        (path.to_owned(), false)
    };
    let meta = target.metadata().ok();
    if dangling || meta.as_ref().is_some_and(|m| !m.is_file()) {
        let file = OpenOptions::new()
            .write(true)
            .create(dangling)
            .open(target)?;
        return Ok(crate::write_and_close(file, out.as_bytes())?);
    }
    // Replace regular files atomically without replacing the symlink itself.
    let mut opts = OpenOptions::new();
    opts.write(true)
        .create_new(true)
        .mode(if meta.is_some() { 0o600 } else { 0o666 });
    for i in 0..64 {
        let temp = target.with_file_name(format!(".bpftime-export-{}-{i}", std::process::id()));
        let file = match opts.open(&temp) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        };
        let result = (|| {
            if let Some(m) = meta {
                file.set_permissions(fs::Permissions::from_mode(m.permissions().mode() & 0o777))?;
            }
            crate::write_and_close(file, out.as_bytes())?;
            fs::rename(&temp, target)
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        return Ok(result?);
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
