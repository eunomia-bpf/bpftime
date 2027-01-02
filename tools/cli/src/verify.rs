// SPDX-License-Identifier: MIT
//! Out-of-process verifier entry point for the syscall server and standalone users.

use bpftime_verifier::{Argument, MapDescriptor, Prototype, Return};
use std::ffi::{CStr, CString, OsStr, OsString};
use std::io::{stdin, Read};
use std::{fs, os::unix::ffi::OsStrExt, path::Path};

const MAX_SECTION_LEN: usize = 1024;
const MAX_CODE_LEN: usize = 16 << 20;

fn read_bytes(input: &mut impl Read, max_len: usize, field: &str) -> Result<Vec<u8>, String> {
    let mut len_bytes = [0; 4];
    input
        .read_exact(&mut len_bytes)
        .map_err(|err| err.to_string())?;
    let len = u32::from_le_bytes(len_bytes) as usize;
    if len > max_len {
        return Err(format!("{field} length {len} exceeds limit {max_len}"));
    }
    let mut bytes = vec![0; len];
    input
        .read_exact(&mut bytes)
        .map_err(|err| format!("truncated {field}: {err}"))?;
    Ok(bytes)
}

fn read_instructions(code: &[u8]) -> Result<Vec<u64>, String> {
    if !code.len().is_multiple_of(8) {
        return Err(format!("code length {} is not a multiple of 8", code.len()));
    }
    Ok(code
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| u64::from_le_bytes(*word))
        .collect())
}

fn verify_with_runtime(section: &CStr, code: &[u8]) -> Result<(), String> {
    use Argument::{Anything, ReadableOrNull, Unused};
    let instructions = read_instructions(code)?;
    let groups = bpftime_runtime::with_config(bpftime_runtime::helper_groups);
    let mut helpers = Vec::new();
    for group in 1..=3u32 {
        if !groups[(group - 1) as usize] {
            continue;
        }
        for entry in bpftime_runtime::helper_entries(group) {
            let id = entry.id as i32;
            let proto = (group == 3)
                .then(|| {
                    let name = CString::new(entry.name.to_bytes())
                        .map_err(|_| "helper name contains a NUL byte")?;
                    let first = if id == 1000 { Anything } else { ReadableOrNull };
                    let second = if id == 1000 { ReadableOrNull } else { Unused };
                    Ok::<_, String>(Prototype {
                        name,
                        result: Return::Integer,
                        args: [first, second, Unused, Unused, Unused],
                    })
                })
                .transpose()?;
            helpers.push((id, proto));
        }
    }
    bpftime_verifier::set_helpers(helpers);
    if crate::open_shm(false).is_ok() {
        let cap = bpftime_runtime::bpftime_capacity() as i32;
        let maps = (0..cap)
            .filter_map(|fd| {
                let attr = bpftime_runtime::handler_fields(fd, 1, |handler| handler.attr)?;
                Some(MapDescriptor {
                    fd,
                    map_type: attr.ty as u32,
                    key_size: attr.key_size,
                    value_size: attr.value_size,
                    max_entries: attr.max_ents,
                    inner_map_fd: u32::MAX,
                })
            })
            .collect();
        bpftime_verifier::set_maps(maps);
    }
    bpftime_verifier::verify(&instructions, section)
}

pub fn run(args: &[OsString]) -> i32 {
    let result = match args {
        [flag] if flag == OsStr::new("--framed") => (|| {
            let mut input = stdin();
            let section = CString::new(read_bytes(&mut input, MAX_SECTION_LEN, "section")?)
                .map_err(|_| "section contains a NUL byte")?;
            let code = read_bytes(&mut input, MAX_CODE_LEN, "BPF code")?;
            verify_with_runtime(&section, &code)
        })(),
        [section, file] => (|| {
            let section =
                CString::new(section.as_bytes()).map_err(|_| "section contains a NUL byte")?;
            let code = if file == OsStr::new("-") {
                let mut bytes = Vec::new();
                stdin()
                    .read_to_end(&mut bytes)
                    .map_err(|err| err.to_string())?;
                bytes
            } else {
                fs::read(Path::new(file)).map_err(|err| err.to_string())?
            };
            verify_with_runtime(&section, &code)
        })(),
        _ => {
            eprintln!(
                "Usage: bpftime verify <section> <file-or-dash>\n       bpftime verify --framed"
            );
            return 2;
        }
    };
    match result {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("{error}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instruction_length_is_checked() -> Result<(), String> {
        assert_eq!(read_instructions(&[0x95, 0, 0, 0, 0, 0, 0, 0])?, vec![0x95]);
        assert!(read_instructions(&[0x95]).is_err());
        Ok(())
    }
}
