// SPDX-License-Identifier: MIT
//! Per-thread platform data for verifying raw eBPF instructions.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
use std::cell::RefCell;
use std::collections::{BTreeMap, TryReserveError};
use std::ffi::{c_char, c_void, CStr, CString};
use std::{mem::MaybeUninit, ptr, slice};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapDescriptor {
    pub fd: i32,
    pub map_type: u32,
    pub key_size: u32,
    pub value_size: u32,
    pub max_entries: u32,
    pub inner_map_fd: u32,
}

impl From<[u32; 5]> for MapDescriptor {
    fn from([fd, map_type, key_size, value_size, max_entries]: [u32; 5]) -> Self {
        Self {
            fd: fd as i32,
            map_type,
            key_size,
            value_size,
            max_entries,
            inner_map_fd: u32::MAX,
        }
    }
}

// Discriminants follow ebpf_base.h.
#[repr(C)]
#[derive(Clone, Copy)]
pub enum Argument {
    Unused,
    Anything,
    ConstSize,
    ConstSizeOrZero,
    Context,
    Map,
    ProgramMap,
    MapKey,
    MapValue,
    Readable,
    ReadableOrNull,
    Writable,
    Unsupported,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub enum Return {
    Integer,
    MapValueOrNull,
    IntegerOrNoReturn,
    Unsupported,
}

pub struct Prototype {
    pub name: CString,
    pub result: Return,
    pub args: [Argument; 5],
}

thread_local! {
    static HELPERS: RefCell<BTreeMap<i32, Option<Prototype>>> = const { RefCell::new(BTreeMap::new()) };
    static MAPS: RefCell<Vec<MapDescriptor>> = const { RefCell::new(Vec::new()) };
}

/// A missing prototype selects the engine's Linux definition for that id.
pub fn set_helpers(helpers: impl IntoIterator<Item = (i32, Option<Prototype>)>) {
    HELPERS.set(helpers.into_iter().collect());
}

pub fn set_maps(maps: Vec<MapDescriptor>) {
    MAPS.set(maps);
}

pub fn maps() -> Vec<MapDescriptor> {
    MAPS.with_borrow(Clone::clone)
}

#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_helper_allowed(id: i32) -> bool {
    HELPERS.with_borrow(|h| h.contains_key(&id))
}

#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_helper_proto(
    id: i32,
    result: &mut MaybeUninit<Return>,
    args: &mut MaybeUninit<[Argument; 5]>,
) -> *const c_char {
    HELPERS.with_borrow(|helpers| {
        let Some(Some(p)) = helpers.get(&id) else {
            return ptr::null();
        };
        // The caller supplies writable storage, not necessarily valid enum values.
        result.write(p.result);
        args.write(p.args);
        p.name.as_ptr()
    })
}

#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_map_supported(ty: u32) -> bool {
    matches!(ty, 1 | 2 | 27) // hash, array, ring buffer
}

#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_verifier_error(out: &mut String, data: *const u8, len: usize) -> bool {
    if data.is_null() || len == 0 {
        out.clear();
        return false;
    }
    *out = String::from_utf8_lossy(unsafe { slice::from_raw_parts(data, len) }).into_owned();
    false
}

extern "C" {
    fn bpftime_prevail(
        code: *const u64,
        n: usize,
        section: *const c_char,
        maps: *const MapDescriptor,
        count: usize,
        options: *const c_void,
        error: *mut c_void,
    ) -> bool;
}

#[allow(unsafe_code)]
pub fn verify(code: &[u64], section: &CStr) -> Result<(), String> {
    unsafe { verify_raw(code.as_ptr(), code.len(), section) }
}

#[allow(unsafe_code)]
unsafe fn verify_raw(code: *const u64, n: usize, section: &CStr) -> Result<(), String> {
    if n == 0 {
        return Err("Empty program".into());
    }
    let prefixes = ["uprobe", "uretprobe", "kprobe/", "kretprobe/", "tracepoint"];
    let name = section.to_bytes();
    if !prefixes.iter().any(|s| name.starts_with(s.as_bytes())) {
        let name = section.to_string_lossy();
        return Err(format!("Unsupported section by bpftime: {name}"));
    }
    let mut error = String::new();
    let out = ptr::from_mut(&mut error).cast();
    let section = section.as_ptr();
    let ok = MAPS.with_borrow(|maps| {
        let (data, count) = (maps.as_ptr(), maps.len());
        // Null selects the native bpftime policy.
        unsafe { bpftime_prevail(code, n, section, data, count, ptr::null(), out) }
    });
    ok.then_some(()).ok_or(error)
}

// Preload callbacks and instruction bytes are borrowed for this call only.
#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_verify_program(
    code: *const u64,
    n: usize,
    section: *const c_char,
    helper: unsafe extern "C" fn(u32, usize, *mut i32) -> *const c_char,
    map: unsafe extern "C" fn(i32, *mut [u32; 4]) -> bool,
    report: unsafe extern "C" fn(*const u8, usize),
) -> bool {
    use Argument::{Anything, ReadableOrNull, Unused};

    if code.is_null() || section.is_null() {
        return false;
    }

    set_helpers((1..=3).flat_map(|group| {
        (0..).map_while(move |i| {
            let mut id = 0;
            let name = unsafe { helper(group, i, &mut id) };
            (!name.is_null()).then_some(())?;
            let prototype = (group == 3).then(|| Prototype {
                name: unsafe { CStr::from_ptr(name) }.to_owned(),
                result: Return::Integer,
                args: match id {
                    1000 => [Anything, ReadableOrNull, Unused, Unused, Unused],
                    _ => [ReadableOrNull, Unused, Unused, Unused, Unused],
                },
            });
            Some((id, prototype))
        })
    }));

    let mut maps = BTreeMap::new();
    for i in 0..n {
        let insn = unsafe { code.add(i).read_unaligned() };
        if matches!(insn & 0xf0ff, 0x1018 | 0x2018) {
            let fd = (insn >> 32) as i32;
            let mut row = [fd as u32, 0, 0, 0, 0];
            let [_, attr @ ..] = &mut row;
            if unsafe { map(fd, attr) } {
                maps.insert(fd, row.into());
            }
        }
    }
    set_maps(maps.into_values().collect());

    unsafe { verify_raw(code, n, CStr::from_ptr(section)) }
        .inspect_err(|err| unsafe { report(err.as_ptr(), err.len()) })
        .is_ok()
}

/// Prepare descriptors before publishing handlers. Commit with `set_maps`
/// only after publication succeeds, otherwise drop the pending vector.
pub fn snapshot_maps(rows: &[[u32; 5]]) -> Result<Vec<MapDescriptor>, TryReserveError> {
    MAPS.with_borrow(|maps| {
        let mut next = Vec::new();
        next.try_reserve_exact(maps.len().saturating_add(rows.len()))?;
        next.extend_from_slice(maps);
        for descriptor in rows.iter().copied().map(MapDescriptor::from) {
            match next.iter_mut().find(|m| m.fd == descriptor.fd) {
                Some(old) => *old = descriptor,
                None => next.push(descriptor),
            }
        }
        Ok(next)
    })
}
