use std::{env, fs, path::PathBuf};
#[rustfmt::skip]
fn ctype(t: &str) -> String {
    if let Some(t) = t.strip_prefix("*const ") { return format!("const {} *", ctype(t)); }
    if let Some(t) = t.strip_prefix("*mut ") { return format!("{} *", ctype(t)); }
    match t {
        "c_void" => "void".into(), "c_char" => "char".into(), "u8" => "uint8_t".into(),
        "i32" => "int32_t".into(), "u64" => "uint64_t".into(), "usize" => "size_t".into(),
        "Lookup" | "Option<Lookup>" => "bpftime_attach_lookup_fn".into(), "SyscallSpec" => "bpftime_attach_syscall_spec".into(), _ => t.into(),
    }
}
#[rustfmt::skip]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=src/ffi.rs");
    let Ok(out) = env::var("BPFTIME_RS_HEADER_OUT") else { return Ok(()); };
    let mut protos = Vec::new();
    for line in fs::read_to_string("src/ffi.rs")?.lines() {
        let Some(f) = line.trim().split_once("pub extern \"C\" fn ").map(|x| x.1) else { continue; };
        let Some((name, rest)) = f.split_once('(') else { continue; };
        let Some((args, rest)) = rest.split_once(')') else { continue; };
        let args = args.split(',').filter(|p| !p.trim().is_empty()).map(|p| {
            let (name, ty) = p.split_once(':').unwrap_or(("", p));
            format!("{} {}", ctype(ty.trim()), name.trim())
        }).collect::<Vec<_>>().join(", ");
        let args = if args.is_empty() { "void" } else { &args };
        let ret = rest.split('{').next().unwrap_or("").trim().strip_prefix("-> ").map(ctype).unwrap_or_else(|| "void".into());
        let space = if ret.ends_with('*') { "" } else { " " };
        protos.push(format!("{ret}{space}{name}({args}) BPFTIME_ATTACH_NOEXCEPT;"));
    }
    protos.sort();
    let path = PathBuf::from(out);
    if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
    let header = "#ifndef BPFTIME_ATTACH_RS_H\n#define BPFTIME_ATTACH_RS_H\n#include <stddef.h>\n#include <stdint.h>\n#ifdef __cplusplus\n#define BPFTIME_ATTACH_NOEXCEPT noexcept\nextern \"C\" {\n#else\n#define BPFTIME_ATTACH_NOEXCEPT\n#endif\ntypedef struct { int32_t sys_nr, is_enter, event, kprobe_abi; } bpftime_attach_syscall_spec;\nint32_t bpftime_attach_lookup_syscall(int32_t op, int32_t id, const uint8_t *text, char *out, size_t cap) BPFTIME_ATTACH_NOEXCEPT;\ntypedef int32_t (*bpftime_attach_lookup_fn)(int32_t op, int32_t id, const uint8_t *text, char *out, size_t cap);\n".to_owned()
        + &protos.join("\n") + "\n#ifdef __cplusplus\n}\n#endif\n#undef BPFTIME_ATTACH_NOEXCEPT\n#endif\n";
    fs::write(path, header)?;
    Ok(())
}
