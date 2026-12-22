// SPDX-License-Identifier: MIT
//! Per-thread platform data for verifying raw eBPF instructions.
use std::alloc::{alloc, Layout};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::{ptr, slice};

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
    HELPERS.replace(helpers.into_iter().collect());
}

pub fn set_maps(maps: Vec<MapDescriptor>) {
    MAPS.replace(maps);
}

pub fn maps() -> Vec<MapDescriptor> {
    MAPS.with_borrow(Clone::clone)
}

#[no_mangle]
extern "C" fn bpftime_helper_allowed(id: i32) -> bool {
    HELPERS.with_borrow(|h| h.contains_key(&id))
}

#[no_mangle]
unsafe extern "C" fn bpftime_helper_proto(
    id: i32,
    result: *mut Return,
    args: *mut Argument,
) -> *const c_char {
    HELPERS.with_borrow(|helpers| {
        let Some(Some(p)) = helpers.get(&id) else {
            return ptr::null();
        };
        *result = p.result;
        args.copy_from_nonoverlapping(p.args.as_ptr(), 5);
        p.name.as_ptr()
    })
}

#[no_mangle]
extern "C" fn bpftime_map_supported(ty: u32) -> bool {
    matches!(ty, 1 | 2 | 27) // hash, array, ring buffer
}

#[no_mangle]
unsafe extern "C" fn bpftime_verifier_error(out: *mut String, data: *const u8, len: usize) -> bool {
    *out = String::from_utf8_lossy(slice::from_raw_parts(data, len)).into_owned();
    false
}

// Matches ebpf_verifier_options_t in config.hpp.
#[repr(C)]
#[derive(Default)]
struct Options {
    check_termination: bool,
    assume_assertions: bool,
    print_invariants: bool,
    print_failures: bool,
    no_simplify: bool,
    mock_map_fds: bool,
    strict: bool,
    print_line_info: bool,
    allow_division_by_zero: bool,
    setup_constraints: bool,
    dump_btf_types_json: bool,
}

extern "C" {
    fn bpftime_prevail(
        code: *const u64,
        n: usize,
        section: *const c_char,
        maps: *const MapDescriptor,
        count: usize,
        options: *const Options,
        error: *mut c_void,
    ) -> bool;
}

pub fn verify(code: &[u64], section: &CStr) -> Result<(), String> {
    unsafe { verify_raw(code.as_ptr(), code.len(), section) }
}

unsafe fn verify_raw(code: *const u64, n: usize, section: &CStr) -> Result<(), String> {
    if n == 0 {
        return Err("Empty program".into());
    }
    if !["uprobe", "uretprobe", "kprobe/", "kretprobe/", "tracepoint"]
        .iter()
        .any(|s| section.to_bytes().starts_with(s.as_bytes()))
    {
        return Err(format!(
            "Unsupported section by bpftime: {}",
            section.to_string_lossy()
        ));
    }
    let options = Options {
        check_termination: true,
        print_invariants: true,
        print_failures: true,
        no_simplify: true,
        print_line_info: true,
        ..Options::default()
    };
    let mut error = String::new();
    let ok = MAPS.with_borrow(|maps| {
        bpftime_prevail(
            code,
            n,
            section.as_ptr(),
            maps.as_ptr(),
            maps.len(),
            &options,
            ptr::from_mut(&mut error).cast(),
        )
    });
    ok.then_some(()).ok_or(error)
}

// Preload callbacks and instruction bytes are borrowed for this call only.
#[no_mangle]
unsafe extern "C" fn bpftime_verify_program(
    code: *const u64,
    n: usize,
    section: *const c_char,
    helper: unsafe extern "C" fn(u32, usize, *mut i32) -> *const c_char,
    map: unsafe extern "C" fn(i32, *mut [u32; 4]) -> bool,
    report: unsafe extern "C" fn(*const u8, usize),
) -> bool {
    if code.is_null() || section.is_null() {
        return false;
    }
    let mut helpers = BTreeMap::new();
    for group in 1..=3 {
        for i in 0.. {
            let mut id = 0;
            let name = helper(group, i, &mut id);
            if name.is_null() {
                break;
            }
            helpers.insert(
                id,
                (group == 3).then(|| {
                    use Argument::{Anything, ReadableOrNull, Unused};
                    let args = match id {
                        1000 => [Anything, ReadableOrNull, Unused, Unused, Unused],
                        _ => [ReadableOrNull, Unused, Unused, Unused, Unused],
                    };
                    Prototype {
                        name: CStr::from_ptr(name).to_owned(),
                        result: Return::Integer,
                        args,
                    }
                }),
            );
        }
    }
    HELPERS.replace(helpers);
    let mut maps = BTreeMap::new();
    for i in 0..n {
        let insn = code.add(i).read_unaligned();
        if matches!(insn & 0xf0ff, 0x1018 | 0x2018) {
            let fd = (insn >> 32) as i32;
            let mut attr = [0; 4];
            if map(fd, &mut attr) {
                let [ty, key, value, max] = attr;
                maps.insert(fd, [fd as u32, ty, key, value, max].into());
            }
        }
    }
    set_maps(maps.into_values().collect());
    if let Err(err) = verify_raw(code, n, CStr::from_ptr(section)) {
        report(err.as_ptr(), err.len());
        return false;
    }
    true
}

// Prepare all storage before the importer publishes handlers. Finishing a
// transaction consumes the snapshot and never needs another allocation.
#[no_mangle]
unsafe extern "C" fn bpftime_snapshot_maps(
    rows: *const [u32; 5],
    n: usize,
) -> *mut Vec<MapDescriptor> {
    MAPS.with_borrow(|maps| {
        let mut next = Vec::new();
        if next
            .try_reserve_exact(maps.len().saturating_add(n))
            .is_err()
        {
            return ptr::null_mut();
        }
        next.extend_from_slice(maps);
        for &row in slice::from_raw_parts(rows, n) {
            if let Some(old) = next.iter_mut().find(|m| m.fd == row[0] as i32) {
                *old = row.into();
            } else {
                next.push(row.into());
            }
        }
        let snapshot = alloc(Layout::new::<Vec<MapDescriptor>>()).cast::<Vec<MapDescriptor>>();
        if !snapshot.is_null() {
            snapshot.write(next);
        }
        snapshot
    })
}

#[no_mangle]
unsafe extern "C" fn bpftime_finish_maps(snapshot: *mut Vec<MapDescriptor>, commit: bool) -> bool {
    if snapshot.is_null() {
        return false;
    }
    let next = Box::from_raw(snapshot);
    if commit {
        set_maps(*next);
    }
    true
}
