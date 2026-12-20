use std::{fs, path::Path};
#[cfg(target_os = "linux")] use std::os::unix::fs::MetadataExt;

pub struct Map {
    pub lo: u64, pub hi: u64, pub offset: u64, pub inode: u64,
    pub major: u32, pub minor: u32, pub read: bool, pub exec: bool, pub path: String,
}
pub fn unescape(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if i + 3 < b.len() && b[i] == b'\\' && b[i + 1..i + 4].iter().all(u8::is_ascii_digit) {
            out.push((b[i + 1] - b'0') * 64 + (b[i + 2] - b'0') * 8 + b[i + 3] - b'0');
            i += 4;
        } else { out.push(b[i]); i += 1; }
    }
    String::from_utf8_lossy(&out).into_owned()
}
pub fn maps() -> Vec<Map> {
    let mut result = Vec::new();
    let Ok(text) = fs::read_to_string("/proc/self/maps") else { return result };
    for line in text.lines() {
        let mut f = line.split_whitespace();
        let (lo, hi) = f.next().and_then(|s| s.split_once('-')).unwrap_or(("", ""));
        let (Ok(lo), Ok(hi)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16)) else { continue };
        let perms = f.next().unwrap_or("");
        let Ok(offset) = u64::from_str_radix(f.next().unwrap_or("0"), 16) else { continue };
        let Some((major, minor)) = f.next().and_then(|d| d.split_once(':')) else { continue };
        let (Ok(major), Ok(minor), Ok(inode)) = (u32::from_str_radix(major, 16), u32::from_str_radix(minor, 16), f.next().unwrap_or("0").parse()) else { continue };
        result.push(Map { lo, hi, offset, inode, major, minor,
            read: perms.as_bytes().first() == Some(&b'r'), exec: perms.as_bytes().get(2) == Some(&b'x'),
            path: unescape(f.next().unwrap_or("")) });
    }
    result
}
#[cfg(target_os = "linux")] fn same_file(a: &str, b: &str) -> bool {
    if a == b { return true; }
    match (fs::metadata(a), fs::metadata(b)) { (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(), _ => false }
}
#[cfg(not(target_os = "linux"))] fn same_file(a: &str, b: &str) -> bool {
    fs::canonicalize(a).ok() == fs::canonicalize(b).ok() || a == b
}
pub fn path_matches(mapped: &str, wanted: &str) -> bool {
    same_file(mapped, wanted) || (!wanted.contains('/') && Path::new(mapped).file_name().and_then(|x| x.to_str()) == Some(wanted))
}
pub fn target_path(name: &str) -> String {
    if name.is_empty() { std::env::current_exe().ok().and_then(|p| p.to_str().map(str::to_owned)).unwrap_or_default() } else { name.to_owned() }
}
#[cfg(target_os = "linux")] fn dev_major_minor(dev: u64) -> (u32, u32) {
    ((((dev & 0xfff00) >> 8) | ((dev >> 32) & 0xfffff000)) as u32,
     ((dev & 0xff) | ((dev >> 12) & 0xfff00)) as u32)
}
#[cfg(target_os = "linux")] fn file_matches(path: &str, inode: u64, major: u32, minor: u32) -> bool {
    let Ok(st) = fs::metadata(path) else { return false };
    let (dmaj, dmin) = dev_major_minor(st.dev());
    (inode == 0 || st.ino() == inode) && dmaj == major && dmin == minor
}
#[cfg(target_os = "linux")] pub fn resolve_map_file(name: &str) -> Option<String> {
    let Some(rest) = name.strip_prefix("/proc/") else { return Some(name.to_owned()) };
    let Some((pid, rest)) = rest.split_once("/map_files/") else { return Some(name.to_owned()) };
    let Some((start, end)) = rest.split_once('-') else { return Some(name.to_owned()) };
    let (Ok(pid), Ok(start), Ok(end)) = (pid.parse::<u32>(), u64::from_str_radix(start, 16), u64::from_str_radix(end, 16)) else { return Some(name.to_owned()) };
    if pid != std::process::id() || start >= end { return None; }
    for m in maps() {
        if m.hi <= start || m.lo >= end { continue; }
        if !m.path.starts_with('/') || m.path.ends_with(" (deleted)") || !file_matches(&m.path, m.inode, m.major, m.minor) { return None; }
        return Some(m.path);
    }
    None
}
#[cfg(not(target_os = "linux"))] pub fn resolve_map_file(name: &str) -> Option<String> { Some(name.to_owned()) }
#[cfg(target_os = "linux")] pub fn exec_vma(target: &str, file_offset: u64) -> Option<u64> {
    for m in maps() {
        if !m.exec || m.hi <= m.lo || m.inode == 0 || file_offset < m.offset || file_offset - m.offset >= m.hi - m.lo { continue; }
        if !m.path.starts_with('/') || m.path.ends_with(" (deleted)") { continue; }
        if path_matches(&m.path, target) || file_matches(target, m.inode, m.major, m.minor) { return Some(m.lo + file_offset - m.offset); }
    }
    None
}
#[cfg(not(target_os = "linux"))] pub fn exec_vma(_: &str, _: u64) -> Option<u64> { None }
pub fn extent(name: &str) -> u64 {
    let wanted = target_path(name);
    let (mut begin, mut end) = (u64::MAX, 0);
    for m in maps() {
        if m.read && m.path.starts_with('/') && path_matches(&m.path, &wanted) { begin = begin.min(m.lo); end = end.max(m.hi); }
    }
    if end > begin { end - begin } else { 0 }
}
pub fn contains(name: &str, address: u64) -> bool {
    let wanted = target_path(name);
    maps().iter().any(|m| m.read && address >= m.lo && address < m.hi && m.path.starts_with('/') && path_matches(&m.path, &wanted))
}
