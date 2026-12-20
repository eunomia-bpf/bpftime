use std::{ffi::OsStr, fs, os::unix::ffi::OsStrExt, path::Path};
#[cfg(target_os = "linux")] use std::os::unix::fs::MetadataExt;

pub struct Map {
    pub lo: u64, pub hi: u64, pub offset: u64, pub inode: u64,
    pub major: u32, pub minor: u32, pub read: bool, pub exec: bool, pub path: Vec<u8>,
}
/// Decode kernel `\ooo` octal escapes while preserving raw Unix path bytes losslessly.
pub fn unescape(b: &[u8]) -> Vec<u8> {
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        if i + 3 < b.len() && b[i] == b'\\' && b[i + 1..i + 4].iter().all(|c| (b'0'..=b'7').contains(c)) {
            out.push(((b[i + 1] - b'0') << 6) | ((b[i + 2] - b'0') << 3) | (b[i + 3] - b'0'));
            i += 4;
        } else { out.push(b[i]); i += 1; }
    }
    out
}
fn parse_hex_u64(b: &[u8]) -> Option<u64> { u64::from_str_radix(std::str::from_utf8(b).ok()?, 16).ok() }
fn parse_hex_u32(b: &[u8]) -> Option<u32> { u32::from_str_radix(std::str::from_utf8(b).ok()?, 16).ok() }
pub fn maps() -> Vec<Map> {
    let mut result = Vec::new();
    let Ok(raw) = fs::read("/proc/self/maps") else { return result };
    for line in raw.split(|&c| c == b'\n') {
        let mut cols = line.split(|&c| c == b' ' || c == b'\t').filter(|s| !s.is_empty());
        let Some(range) = cols.next() else { continue };
        let Some(dash) = range.iter().position(|&c| c == b'-') else { continue };
        let (Some(lo), Some(hi)) = (parse_hex_u64(&range[..dash]), parse_hex_u64(&range[dash + 1..])) else { continue };
        let perms = cols.next().unwrap_or(b"");
        let Some(offset) = cols.next().and_then(parse_hex_u64) else { continue };
        let Some(dev) = cols.next() else { continue };
        let Some(colon) = dev.iter().position(|&c| c == b':') else { continue };
        let (Some(major), Some(minor)) = (parse_hex_u32(&dev[..colon]), parse_hex_u32(&dev[colon + 1..])) else { continue };
        let Some(inode_bytes) = cols.next() else { continue };
        let Ok(inode) = std::str::from_utf8(inode_bytes).unwrap_or("").parse::<u64>() else { continue };
        // Preserve spaces inside the pathname (everything after the 5th column's whitespace).
        let after_inode = (inode_bytes.as_ptr() as usize - line.as_ptr() as usize) + inode_bytes.len();
        let rest = &line[after_inode..];
        let path_raw = rest.iter().position(|&c| c != b' ' && c != b'\t').map(|p| &rest[p..]).unwrap_or(b"");
        result.push(Map { lo, hi, offset, inode, major, minor,
            read: perms.first() == Some(&b'r'), exec: perms.get(2) == Some(&b'x'),
            path: unescape(path_raw) });
    }
    result
}
fn as_path(b: &[u8]) -> &Path { Path::new(OsStr::from_bytes(b)) }
#[cfg(target_os = "linux")] fn same_file(a: &[u8], b: &[u8]) -> bool {
    if a == b { return true; }
    match (fs::metadata(as_path(a)), fs::metadata(as_path(b))) { (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(), _ => false }
}
#[cfg(not(target_os = "linux"))] fn same_file(a: &[u8], b: &[u8]) -> bool {
    fs::canonicalize(as_path(a)).ok() == fs::canonicalize(as_path(b)).ok() || a == b
}
pub fn path_matches(mapped: &[u8], wanted: &[u8]) -> bool {
    same_file(mapped, wanted) || (!wanted.contains(&b'/') && as_path(mapped).file_name().map(OsStr::as_bytes) == Some(wanted))
}
pub fn target_path(name: &[u8]) -> Vec<u8> {
    if name.is_empty() { std::env::current_exe().ok().map(|p| p.as_os_str().as_bytes().to_vec()).unwrap_or_default() } else { name.to_vec() }
}
#[cfg(target_os = "linux")] fn dev_major_minor(dev: u64) -> (u32, u32) {
    ((((dev & 0xfff00) >> 8) | ((dev >> 32) & 0xfffff000)) as u32,
     ((dev & 0xff) | ((dev >> 12) & 0xfff00)) as u32)
}
#[cfg(target_os = "linux")] fn file_matches(path: &[u8], inode: u64, major: u32, minor: u32) -> bool {
    let Ok(st) = fs::metadata(as_path(path)) else { return false };
    let (dmaj, dmin) = dev_major_minor(st.dev());
    (inode == 0 || st.ino() == inode) && dmaj == major && dmin == minor
}
#[cfg(target_os = "linux")] pub fn resolve_map_file(name: &[u8]) -> Option<Vec<u8>> {
    let Some(rest) = name.strip_prefix(b"/proc/") else { return Some(name.to_vec()) };
    let Some(mid) = rest.windows(11).position(|w| w == b"/map_files/") else { return Some(name.to_vec()) };
    let (pid_b, range_b) = (&rest[..mid], &rest[mid + 11..]);
    let Some(dash) = range_b.iter().position(|&c| c == b'-') else { return Some(name.to_vec()) };
    let Ok(pid) = std::str::from_utf8(pid_b).unwrap_or("").parse::<u32>() else { return Some(name.to_vec()) };
    let (Some(start), Some(end)) = (parse_hex_u64(&range_b[..dash]), parse_hex_u64(&range_b[dash + 1..])) else { return Some(name.to_vec()) };
    if pid != std::process::id() || start >= end { return None; }
    for m in maps() {
        if m.hi <= start || m.lo >= end { continue; }
        if !m.path.starts_with(b"/") || m.path.ends_with(b" (deleted)") || !file_matches(&m.path, m.inode, m.major, m.minor) { return None; }
        return Some(m.path);
    }
    None
}
#[cfg(not(target_os = "linux"))] pub fn resolve_map_file(name: &[u8]) -> Option<Vec<u8>> { Some(name.to_vec()) }
#[cfg(target_os = "linux")] pub fn exec_vma(target: &[u8], file_offset: u64) -> Option<u64> {
    for m in maps() {
        if !m.exec || m.hi <= m.lo || m.inode == 0 || file_offset < m.offset || file_offset - m.offset >= m.hi - m.lo { continue; }
        if !m.path.starts_with(b"/") || m.path.ends_with(b" (deleted)") { continue; }
        if path_matches(&m.path, target) || file_matches(target, m.inode, m.major, m.minor) { return Some(m.lo + file_offset - m.offset); }
    }
    None
}
#[cfg(not(target_os = "linux"))] pub fn exec_vma(_: &[u8], _: u64) -> Option<u64> { None }
pub fn extent(name: &[u8]) -> u64 {
    let wanted = target_path(name);
    let (mut begin, mut end) = (u64::MAX, 0);
    for m in maps() {
        if m.read && m.path.starts_with(b"/") && path_matches(&m.path, &wanted) { begin = begin.min(m.lo); end = end.max(m.hi); }
    }
    if end > begin { end - begin } else { 0 }
}
pub fn contains(name: &[u8], address: u64) -> bool {
    let wanted = target_path(name);
    maps().iter().any(|m| m.read && address >= m.lo && address < m.hi && m.path.starts_with(b"/") && path_matches(&m.path, &wanted))
}
