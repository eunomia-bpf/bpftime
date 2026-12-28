// SPDX-License-Identifier: MIT
//! Per-thread platform data for verifying raw eBPF instructions.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
use std::{cell::RefCell, collections::*, ffi::*, mem::MaybeUninit, ptr::NonNull, slice};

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

type HelperMap = BTreeMap<i32, Option<Prototype>>;
thread_local! {
    static HELPERS: RefCell<HelperMap> = const { RefCell::new(BTreeMap::new()) };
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

type OptStr = Option<NonNull<c_char>>;
type MapLookup = unsafe extern "C" fn(i32, &mut [u32; 4]) -> bool;

#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_helper_allowed(id: i32) -> bool {
    HELPERS.with_borrow(|helpers| helpers.contains_key(&id))
}

#[no_mangle]
#[allow(unsafe_code)]
extern "C" fn bpftime_helper_proto(
    id: i32,
    result: &mut MaybeUninit<Return>,
    args: &mut MaybeUninit<[Argument; 5]>,
) -> OptStr {
    HELPERS.with_borrow(|helpers| {
        let proto = helpers.get(&id)?.as_ref()?;
        // The caller supplies writable storage, not necessarily valid enum values.
        result.write(proto.result);
        args.write(proto.args);
        Some(NonNull::from(proto.name.as_bytes_with_nul()).cast())
    })
}

extern "C" {
    fn bpftime_prevail(
        code: NonNull<u8>,
        count: usize,
        section: NonNull<c_char>,
        maps: NonNull<MapDescriptor>,
        map_count: usize,
        lookup: Option<MapLookup>,
    ) -> OptStr;
}

pub fn verify(code: &[u64], section: &CStr) -> Result<(), String> {
    let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_ne_bytes()).collect();
    verify_with(&bytes, section, None)
}

#[allow(unsafe_code)]
fn verify_with(code: &[u8], section: &CStr, lookup: Option<MapLookup>) -> Result<(), String> {
    if code.is_empty() {
        return Err("Empty program".into());
    }
    let prefixes = ["uprobe", "uretprobe", "kprobe/", "kretprobe/", "tracepoint"];
    let raw = section.to_bytes();
    if !prefixes.iter().any(|pfx| raw.starts_with(pfx.as_bytes())) {
        let name = section.to_string_lossy();
        return Err(format!("Unsupported section by bpftime: {name}"));
    }
    let (ptr, count) = (NonNull::from(code).cast(), code.len() / 8);
    let sec = NonNull::from(section.to_bytes_with_nul()).cast();
    let err = MAPS.with_borrow(|maps| {
        // Native bpftime policy; `lookup` resolves decoded map fds when supplied.
        let desc = NonNull::from(maps.as_slice()).cast();
        unsafe { bpftime_prevail(ptr, count, sec, desc, maps.len(), lookup) }
    });
    let Some(msg) = err else { return Ok(()) };
    let text = unsafe { CStr::from_ptr(msg.as_ptr()) };
    Err(text.to_string_lossy().into_owned())
}

fn verify_ffi<'a>(
    input: Option<(&[u8], &CStr)>,
    lookup: MapLookup,
    next: &impl Fn(u32, usize, &mut i32) -> Option<&'a CStr>,
    on_err: impl FnOnce(NonNull<u8>, usize),
) -> bool {
    input.is_some_and(|(code, section)| {
        use Argument::{Anything, ReadableOrNull, Unused};
        set_helpers((1..=3).flat_map(|group| {
            (0..).map_while(move |idx| {
                let mut id = 0;
                let name = next(group, idx, &mut id)?;
                let proto = (group == 3).then(|| Prototype {
                    name: name.to_owned(),
                    result: Return::Integer,
                    args: match id {
                        1000 => [Anything, ReadableOrNull, Unused, Unused, Unused],
                        _ => [ReadableOrNull, Unused, Unused, Unused, Unused],
                    },
                });
                Some((id, proto))
            })
        }));
        verify_with(code, section, Some(lookup))
            .inspect_err(|err| on_err(NonNull::from(err.as_bytes()).cast(), err.len()))
            .is_ok()
    })
}

// Preload callbacks and instruction bytes are borrowed for this call only.
#[no_mangle]
#[allow(unsafe_code)]
unsafe extern "C" fn bpftime_verify_program(
    code: Option<NonNull<u8>>,
    count: usize,
    section: OptStr,
    helper: unsafe extern "C" fn(u32, usize, &mut i32) -> OptStr,
    map: MapLookup,
    report: unsafe extern "C" fn(NonNull<u8>, usize),
) -> bool {
    let cstr = |ptr: NonNull<c_char>| unsafe { CStr::from_ptr(ptr.as_ptr()) };
    let valid = code.zip(section.filter(|_| count <= isize::MAX as usize / 8));
    let bytes = valid.map(|(buf, _)| unsafe { slice::from_raw_parts(buf.as_ptr(), count * 8) });
    let next = |grp: u32, idx: usize, id: &mut i32| unsafe { helper(grp, idx, id) }.map(cstr);
    let fail = |ptr, len| unsafe { report(ptr, len) };
    verify_ffi(bytes.zip(valid.map(|(_, ptr)| cstr(ptr))), map, &next, fail)
}

/// Prepare descriptors before publishing handlers. Commit with `set_maps`
/// only after publication succeeds, otherwise drop the pending vector.
pub fn snapshot_maps(rows: &[[u32; 5]]) -> Result<Vec<MapDescriptor>, TryReserveError> {
    MAPS.with_borrow(|maps| {
        let mut next = Vec::new();
        next.try_reserve_exact(maps.len().saturating_add(rows.len()))?;
        next.extend_from_slice(maps);
        for descriptor in rows.iter().copied().map(MapDescriptor::from) {
            match next.iter_mut().find(|entry| entry.fd == descriptor.fd) {
                Some(old) => *old = descriptor,
                None => next.push(descriptor),
            }
        }
        Ok(next)
    })
}
