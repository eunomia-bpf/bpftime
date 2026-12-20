#![forbid(unsafe_code)]
use crate::ffi::{PathBuf, identity};
pub struct Map<'a> {
    pub lo: u64, pub hi: u64, pub offset: u64, pub inode: u64,
    pub major: u32, pub minor: u32, pub read: bool, pub exec: bool, pub path: &'a [u8],
}
/// Decode kernel octal escapes without allocating or changing Unix bytes.
pub fn unescape(b: &[u8]) -> Option<PathBuf> {
    let (mut out, mut i) = (PathBuf::new()?, 0);
    while i < b.len() {
        let byte = if b.get(i) == Some(&b'\\') && b.get(i+1..i+4).is_some_and(|s| s.iter().all(|c| (b'0'..=b'7').contains(c))) {
            let v = ((b[i+1]-b'0') << 6) | ((b[i+2]-b'0') << 3) | (b[i+3]-b'0'); i += 4; v
        } else { let v = b[i]; i += 1; v };
        out.push(byte)?;
    }
    Some(out)
}
fn unescape_in_place(b: &mut [u8]) -> Option<&[u8]> {
    let (mut i, mut n) = (0, 0);
    while i < b.len() {
        let byte = if b.get(i) == Some(&b'\\') && b.get(i+1..i+4).is_some_and(|s| s.iter().all(|c| (b'0'..=b'7').contains(c))) {
            let v = ((b[i+1]-b'0') << 6) | ((b[i+2]-b'0') << 3) | (b[i+3]-b'0'); i += 4; v
        } else { let v = b[i]; i += 1; v };
        if byte == 0 || n >= 4095 { return None; } *b.get_mut(n)? = byte; n += 1;
    }
    b.get(..n)
}
fn parse_hex_u64(b: &[u8]) -> Option<u64> { u64::from_str_radix(core::str::from_utf8(b).ok()?, 16).ok() }
fn parse_hex_u32(b: &[u8]) -> Option<u32> { u32::from_str_radix(core::str::from_utf8(b).ok()?, 16).ok() }
pub fn maps(mut visit: impl FnMut(&Map) -> bool) {
    let Some(mut reader) = crate::ffi::Reader::open(b"/proc/self/maps") else { return };
    let Some(mut raw) = crate::ffi::Mapping::scratch(16640) else { return };
    while let Some(line) = reader.line(raw.bytes_mut()) {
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
        let Ok(inode) = core::str::from_utf8(inode_bytes).unwrap_or("").parse::<u64>() else { continue };
        // Preserve spaces inside the pathname (everything after the 5th column's whitespace).
        let after_inode = (inode_bytes.as_ptr() as usize - line.as_ptr() as usize) + inode_bytes.len();
        let Some(rest) = line.get(after_inode..) else { continue };
        let path_raw = rest.iter().position(|&c| c != b' ' && c != b'\t').map(|p| &rest[p..]).unwrap_or(b"");
        // Decode in the shared line buffer, preserving byte paths without a second copy.
        let start = path_raw.as_ptr() as usize - line.as_ptr() as usize;
        let length = line.len();
        let (read, exec) = (perms.first() == Some(&b'r'), perms.get(2) == Some(&b'x'));
        let Some(path) = raw.bytes_mut().get_mut(start..length).and_then(unescape_in_place) else { continue };
        if visit(&Map { lo, hi, offset, inode, major, minor,
            read, exec,
            path }) { break; }
    }
}
pub fn path_matches(mapped: &[u8], wanted: &[u8]) -> bool {
    mapped == wanted || (!wanted.contains(&b'/') && mapped.rsplit(|b| *b == b'/').next() == Some(wanted)) ||
        identity(mapped).is_some_and(|a| Some(a) == identity(wanted))
}
pub fn target_path(name: &[u8]) -> Option<PathBuf> {
    if name.is_empty() { crate::ffi::executable() } else { PathBuf::from(name) }
}
fn file_matches(path: &[u8], inode: u64, major: u32, minor: u32) -> bool {
    identity(path).is_some_and(|(dev, ino)| {
        let dmaj = (((dev & 0xfff00) >> 8) | ((dev >> 32) & 0xfffff000)) as u32;
        let dmin = ((dev & 0xff) | ((dev >> 12) & 0xfff00)) as u32;
        (inode == 0 || inode == ino) && major == dmaj && minor == dmin
    })
}
pub fn resolve_map_file(name: &[u8]) -> Option<PathBuf> {
    let Some(rest) = name.strip_prefix(b"/proc/") else { return PathBuf::from(name) };
    let Some(mid) = rest.windows(11).position(|w| w == b"/map_files/") else { return PathBuf::from(name) };
    let (pid_b, range_b) = (rest.get(..mid)?, rest.get(mid+11..)?);
    let Some(dash) = range_b.iter().position(|b| *b == b'-') else { return PathBuf::from(name) };
    let Ok(pid) = core::str::from_utf8(pid_b).unwrap_or("").parse::<u32>() else { return PathBuf::from(name) };
    let (Some(start), Some(end)) = (parse_hex_u64(range_b.get(..dash)?), parse_hex_u64(range_b.get(dash+1..)?)) else { return PathBuf::from(name) };
    if pid != crate::ffi::pid() || start >= end { return None; }
    let mut result = None;
    maps(|m| {
        if m.hi <= start || m.lo >= end { return false; }
        if m.path.starts_with(b"/") && !m.path.ends_with(b" (deleted)") && file_matches(&m.path, m.inode, m.major, m.minor) { result = PathBuf::from(m.path); }
        true
    });
    result
}
pub fn exec_vma(target: &[u8], offset: u64) -> Option<u64> {
    let mut result = None;
    maps(|m| {
        if !m.exec || m.hi <= m.lo || m.inode == 0 || offset < m.offset || offset-m.offset >= m.hi-m.lo || !m.path.starts_with(b"/") || m.path.ends_with(b" (deleted)") { return false; }
        if path_matches(&m.path, target) || file_matches(target, m.inode, m.major, m.minor) { result = m.lo.checked_add(offset-m.offset); }
        result.is_some()
    });
    result
}
pub fn extent(name: &[u8]) -> u64 {
    let Some(wanted) = target_path(name) else { return 0 };
    let (mut begin, mut end) = (u64::MAX, 0);
    maps(|m| { if m.read && m.path.starts_with(b"/") && path_matches(&m.path, &wanted) { begin = begin.min(m.lo); end = end.max(m.hi); } false });
    end.saturating_sub(begin)
}
pub fn contains(name: &[u8], address: u64) -> bool {
    let Some(wanted) = target_path(name) else { return false };
    let mut found = false;
    maps(|m| { found = m.read && address >= m.lo && address < m.hi && m.path.starts_with(b"/") && path_matches(&m.path, &wanted); found });
    found
}
