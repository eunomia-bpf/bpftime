//! Adapt PTX before computing its cache key. Preserve target modifiers and
//! leave the version alone on architectures that need no upgrade.
#![forbid(unsafe_code)]
use crate::temp;
use bpftime_runtime::{return_if, some_or_return};

pub const MAX_PTX_HEADER: usize = 4096;
pub const MAX_PTX_BYTES: usize = 64 << 20;

#[derive(Debug, PartialEq, Eq)]
pub enum Image<'a> {
    Fatbin(&'a [u8]),
    FatbinWrapper(usize),
    Elf,
    Ptx(&'a [u8]),
    Unknown,
}

pub fn classify_image(bytes: &[u8]) -> Image<'_> {
    if bytes.len() < 4 {
        return Image::Unknown;
    }
    match u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) {
        0xba55ed50 => match crate::elf::fatbin(bytes) {
            [] => Image::Unknown,
            slice => Image::Fatbin(slice),
        },
        0x466243b1 => {
            if bytes.len() < 16 {
                return Image::Unknown;
            }
            let mut raw = [0u8; size_of::<usize>()];
            raw.copy_from_slice(&bytes[8..8 + size_of::<usize>()]);
            match usize::from_le_bytes(raw) {
                0 => Image::Unknown,
                ptr => Image::FatbinWrapper(ptr),
            }
        }
        0x464c457f => Image::Elf,
        _ => extract_ptx(bytes).map_or(Image::Unknown, Image::Ptx),
    }
}

fn is_control_byte(b: u8) -> bool {
    (b < 0x20 && !matches!(b, b'\t' | b'\r' | b'\n')) || b == 0x7f
}

fn extract_ptx(bytes: &[u8]) -> Option<&[u8]> {
    let header = &bytes[..bytes.len().min(MAX_PTX_HEADER)];
    let mut i = 0;
    loop {
        while matches!(header.get(i), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            i += 1;
        }
        if header[i..].starts_with(b"//") {
            i += 2;
            loop {
                let &b = header.get(i)?;
                i += 1;
                if b == b'\n' {
                    break;
                }
                if is_control_byte(b) {
                    return None;
                }
            }
            continue;
        }
        if header[i..].starts_with(b"/*") {
            i += 2;
            loop {
                let &b = header.get(i)?;
                if b == b'*' && header.get(i + 1) == Some(&b'/') {
                    i += 2;
                    break;
                }
                i += 1;
                if is_control_byte(b) {
                    return None;
                }
            }
            continue;
        }
        break;
    }
    let rest = &header[i..];
    if !rest.starts_with(b".version") || !matches!(rest.get(b".version".len()), Some(b' ' | b'\t'))
    {
        return None;
    }
    let body = &bytes[..bytes.len().min(MAX_PTX_BYTES)];
    let nul = body.iter().position(|&b| b == 0)?;
    Some(&bytes[..nul])
}

#[test]
fn classifies_ptx_and_leading_comments() {
    let ptx = b".version 8.0\n.target sm_90\n";
    let mut terminated = ptx.to_vec();
    terminated.push(0);
    assert_eq!(classify_image(&terminated), Image::Ptx(ptx.as_slice()));

    let mut commented = b"// header\n\t/* block */\n.version 8.0\n.target sm_90\n".to_vec();
    commented.push(0);
    let body = &commented[..commented.len() - 1];
    assert_eq!(classify_image(&commented), Image::Ptx(body));
}

#[test]
fn classifies_ptx_larger_than_header_probe() {
    let mut bytes = b".version 8.0\n.target sm_90\n".to_vec();
    bytes.resize(bytes.len() + (16 << 10), b';');
    bytes.push(0);
    let body = &bytes[..bytes.len() - 1];
    assert_eq!(classify_image(&bytes), Image::Ptx(body));
}

#[test]
fn rejects_unterminated_and_non_ptx_buffers() {
    assert_eq!(
        classify_image(b".version 8.0\n.target sm_90\n"),
        Image::Unknown
    );
    assert_eq!(classify_image(b"\x01\x02.version 8.0\0"), Image::Unknown);
    assert_eq!(
        classify_image(b"// bad\x01\n.version 8.0\0"),
        Image::Unknown
    );
    assert_eq!(
        classify_image(b"/* unclosed\n.version 8.0\0"),
        Image::Unknown
    );
    assert_eq!(
        classify_image(b"/* bad\x01 */\n.version 8.0\0"),
        Image::Unknown
    );
    assert_eq!(classify_image(b""), Image::Unknown);
    assert_eq!(classify_image(b"\x7fEL"), Image::Unknown);
    assert_eq!(classify_image(b"\x7fELF"), Image::Elf);
}

#[test]
fn classifies_fatbin_and_wrapper() {
    let mut fatbin = vec![0u8; 24];
    fatbin[..4].copy_from_slice(&0xba55ed50u32.to_le_bytes());
    fatbin[6..8].copy_from_slice(&16u16.to_le_bytes());
    fatbin[8..16].copy_from_slice(&8u64.to_le_bytes());
    assert_eq!(classify_image(&fatbin), Image::Fatbin(&fatbin[..24]));
    assert_eq!(classify_image(&fatbin[..20]), Image::Unknown);

    let mut wrapper = vec![0u8; 16];
    wrapper[..4].copy_from_slice(&0x466243b1u32.to_le_bytes());
    wrapper[8..8 + size_of::<usize>()].copy_from_slice(&0x1234usize.to_le_bytes());
    assert_eq!(classify_image(&wrapper), Image::FatbinWrapper(0x1234));
    assert_eq!(classify_image(&wrapper[..12]), Image::Unknown);
    wrapper[8..8 + size_of::<usize>()].fill(0);
    assert_eq!(classify_image(&wrapper), Image::Unknown);
}

fn replace(ptx: &mut Vec<u8>, directive: &[u8], value: &[u8]) {
    let Some(pos) = ptx.windows(directive.len()).position(|w| w == directive) else {
        return;
    };
    let mut start = pos + directive.len();
    while matches!(ptx.get(start), Some(b' ' | b'\t')) {
        start += 1;
    }
    let end = ptx[start..]
        .iter()
        .position(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b','))
        .map_or(ptx.len(), |n| start + n);
    if start != end {
        ptx.splice(start..end, value.iter().copied());
    }
}
pub fn rewrite(mut ptx: Vec<u8>, sm: &[u8]) -> Vec<u8> {
    return_if!(sm.is_empty(), ptx);
    let arch = sm
        .strip_prefix(b"sm_")
        .unwrap_or_default()
        .iter()
        .copied()
        .take_while(u8::is_ascii_digit)
        .fold(0u32, |n, d| {
            n.saturating_mul(10).saturating_add((d - b'0') as u32)
        });
    let version = match arch {
        120.. => Some(b"8.7"),
        103.. => Some(b"8.8"),
        100.. => Some(b"8.5"),
        _ => None,
    };
    if let Some(v) = version {
        replace(&mut ptx, b".version", v)
    }
    replace(&mut ptx, b".target", sm);
    ptx
}
#[test]
fn keeps_modifiers_and_upgrades_version() {
    let input = b".version 8.1\n.target\tsm_61, texmode_independent\n";
    for (arch, ver) in [
        ("sm_86", "8.1"),
        ("sm_100a", "8.5"),
        ("sm_103", "8.8"),
        ("sm_120", "8.7"),
    ] {
        assert_eq!(
            rewrite(input.to_vec(), arch.as_bytes()),
            format!(".version {ver}\n.target\t{arch}, texmode_independent\n").as_bytes()
        );
    }
}

#[test]
fn rewrites_ptx_with_non_utf8_line_info() {
    let input = c".version 8.1\n.target sm_61\n.file 1 \"/tmp/caf\xe9.cu\"\n";
    assert_eq!(
        rewrite(input.to_bytes().to_vec(), b"sm_120"),
        b".version 8.7\n.target sm_120\n.file 1 \"/tmp/caf\xe9.cu\"\n"
    );
}

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};
pub type Sources = BTreeMap<String, Vec<u8>>;
pub fn arch() -> String {
    if let Some(sm) = setting("BPFTIME_SM_ARCH") {
        return sm;
    }
    let Some(sm) = crate::device::compute_capability().filter(|&n| n != 0) else {
        return "sm_61".into();
    };
    let sm = format!("sm_{sm}");
    env::set_var("BPFTIME_SM_ARCH", &sm);
    sm
}
pub fn setting(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.is_empty())
}

use bpftime_host::cuobjdump;
fn sources(dir: &Path) -> Sources {
    cuobjdump::files(dir)
        .filter_map(|f| Some((f.file_name().into_string().ok()?, fs::read(f.path()).ok()?)))
        .collect()
}
pub fn debug() -> bool {
    bpftime_runtime::log_level(false) <= 1
}
pub fn extract(bytes: &[u8]) -> Sources {
    if let Some(dir) = setting("BPFTIME_CUDA_LATE_PTX_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
    {
        return sources(&dir);
    }
    if bytes.is_empty()
        || setting("BPFTIME_CUDA_DISABLE_CUOBJDUMP").is_some_and(|s| s.starts_with('1'))
    {
        return Sources::new();
    }
    let dir = some_or_return!(temp(), Sources::new());
    let dump = || cuobjdump::extractor(|key| setting(key).map(Into::into), Path::is_file);
    let ok = fs::write(dir.join("temp.fatbin"), bytes).is_ok()
        && std::process::Command::new(dump())
            .args(["--extract-ptx", "all", "temp.fatbin"])
            .current_dir(&dir)
            .env_remove("LD_PRELOAD")
            .status()
            .is_ok_and(|s| s.success());
    let result = if ok {
        sources(&dir)
    } else {
        crate::log(4, "PTX extraction failed");
        Sources::new()
    };
    if !debug() {
        let _ = fs::remove_dir_all(dir);
    }
    result
}

// The pass protocol uses JSON strings. For non-UTF-8 PTX, map each byte to
// the same code point while in JSON, then recover the bytes before compilation.
pub fn transform<T>(
    source: Vec<u8>,
    patch: impl FnOnce(String) -> Option<(String, T)>,
) -> Option<(Vec<u8>, T)> {
    match String::from_utf8(source) {
        Ok(text) => patch(text).map(|(out, changed)| (out.into_bytes(), changed)),
        Err(err) => {
            let (out, changed) = patch(err.into_bytes().into_iter().map(char::from).collect())?;
            let bytes = out
                .chars()
                .map(u8::try_from)
                .collect::<Result<_, _>>()
                .ok()?;
            Some((bytes, changed))
        }
    }
}

pub fn entries(ptx: &[u8]) -> impl Iterator<Item = &str> {
    let directive = b".entry";
    ptx.windows(directive.len())
        .enumerate()
        .filter_map(move |(i, word)| {
            return_if!(word != directive, None);
            let tail = &ptx[i + directive.len()..];
            let s = tail.trim_ascii_start();
            let name = s
                .split(|c| !c.is_ascii_alphanumeric() && !b"_.$".contains(c))
                .next()?;
            if s.len() == tail.len()
                || name.first()?.is_ascii_digit()
                || !s[name.len()..].trim_ascii_start().starts_with(b"(")
            {
                return None;
            }
            std::str::from_utf8(name).ok()
        })
}

#[test]
fn extracted_ptx_preserves_latin1_line_info() {
    let dir = temp().unwrap();
    let input = b".file 1 \"/tmp/caf\xe9.cu\"\n.visible .entry k() {}\n";
    fs::write(dir.join("kernel.ptx"), input).unwrap();
    let mut files = sources(&dir);
    fs::remove_dir_all(dir).unwrap();
    let body = files.remove("kernel.ptx").unwrap();
    assert_eq!(body, input);
    assert_eq!(entries(&body).collect::<Vec<_>>(), ["k"]);
    let (out, ()) = transform(body, |s| Some((trampoline(&s), ()))).unwrap();
    assert!(out.ends_with(input));
}
pub fn trampoline(body: &str) -> String {
    let header = include_str!("../trampoline_ptx.h");
    let (_, body_start) = header.split_once("R\"(").unwrap();
    let (code, _) = body_start.rsplit_once(")\";").unwrap();
    crate::protocol::headers(
        code.lines().chain(body.lines()),
        code.len() + body.len(),
        true,
    )
}

#[test]
fn merges_headers_without_losing_entry_points() {
    let merged = trampoline(
        ".version 7.1\n.target sm_75\n.address_size 64\n.visible .entry _a$1 () {}\n.entry\nb() {}",
    );
    for directive in [".version ", ".target ", ".address_size "] {
        assert_eq!(
            merged.lines().filter(|l| l.starts_with(directive)).count(),
            1
        );
    }
    assert_eq!(
        entries(merged.as_bytes()).collect::<Vec<_>>(),
        ["_a$1", "b"]
    );
}
