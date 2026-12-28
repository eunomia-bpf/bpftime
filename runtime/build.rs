// SPDX-License-Identifier: MIT
//! Generate target ABI constants, C header, UAPI BPF helper IDs, and minimal BTF.
use std::{env, fmt::Write, fs, path::Path, path::PathBuf, process::Command};

fn var(k: &str) -> String {
    env::var(k).unwrap()
}
fn between<'a>(s: &'a str, a: &str, b: &str) -> &'a str {
    s.split_once(a).unwrap().1.split_once(b).unwrap().0
}
fn run(c: &mut Command) {
    assert!(c.status().unwrap().success());
}

/// FFI-safe Rust type to C type. Byte slices are C `void *` (cbindgen c_void
/// convention) so any element pointer converts implicitly.
fn ctype(t: &str) -> String {
    let t = t.trim();
    for (p, q) in [("*mut ", ""), ("*const ", "const ")] {
        if let Some(s) = t.strip_prefix(p).filter(|&i| i != "u8") {
            return format!("{q}{} *", ctype(s));
        }
    }
    if matches!(t, "RuntimeConfig" | "ProgState" | "Handler") {
        return t.into();
    }
    // Option<RingbufFetchCb> hides inner commas from proto()'s naive argument split.
    let m = "*mut u8=void *|Ptr=void *|Option<VmHandle>=void *|*const u8=const void *|Key=const void *|MapAttr=bpftime_map_attr|c_void=void|c_char=char|u8=uint8_t|Program=ProgState *|Name=const char *|AtomicNative=bpftime_native_fn|AotMap=bpftime_aot_map|u64=uint64_t|AtomicU64=uint64_t|u32=uint32_t|AtomicU32=uint32_t|i32=int32_t|i64=int64_t|usize=size_t|bool=bool|AtomicBool=bool|Option<RingbufFetchCb>=int32_t (*)(void *, void *, size_t)";
    let hit = m
        .split('|')
        .filter_map(|p| p.split_once('='))
        .find(|&(k, _)| k == t);
    hit.expect(t).1.into()
}

fn proto(export: &str) -> Option<String> {
    let sig = export.split_once("=>")?.0.split_once("fn ")?.1;
    let (name, rest) = sig.split_once('(')?;
    // bpftime_attach_ops.h already declares the opaque context API.
    if name.starts_with("bpftime_attach_ctx_") {
        return None;
    }
    let (raw_args, raw_ret) = rest.split_once(')')?;
    let mut args = match name {
        "bpftime_initialize_global_shm" => "bpftime_shm_open_type".into(),
        "bpftime_link_create" => "int32_t, struct bpf_link_create_args *".into(),
        "bpftime_progs_create" => {
            "int32_t, const struct ebpf_inst *, size_t, const char *, int32_t".into()
        }
        _ => {
            let map = |x: &str| Some(ctype(x.split_once(':')?.1));
            let v: Vec<_> = raw_args.split(',').filter_map(map).collect();
            v.join(", ")
        }
    };
    if args.is_empty() {
        args = "void".into();
    }
    let r = raw_ret.trim().strip_prefix("->");
    let ret = r.map_or("void".into(), ctype);
    let sp = if ret.ends_with('*') { "" } else { " " };
    Some(format!("{ret}{sp}{name}({args}) BPFTIME_RS_NOEXCEPT;"))
}

// Probe target-native ABI constants via `$CC -c -O0` (no target execution; cross-compile safe)
// and compile the hidden initial-exec TLS guard + weak suppression symbol in C instead of global_asm!.
fn probe_abi_and_symbols(dir: &Path, is_linux: bool) -> usize {
    let (target, host, u) = (var("TARGET"), var("HOST"), var("TARGET").replace('-', "_"));
    let env_or = |k: &str| {
        println!("cargo:rerun-if-env-changed={k}");
        env::var_os(k).filter(|v| !v.is_empty())
    };
    let up = u.to_ascii_uppercase();
    let cc_cmd = env_or(&format!("CC_{u}"))
        .or_else(|| env_or(&format!("CARGO_TARGET_{up}_LINKER")))
        .or_else(|| env_or("CC"))
        .unwrap_or_else(|| match target.split('-').collect::<Vec<_>>().as_slice() {
            [a, _, "linux", e, ..] if target != host => {
                format!("{}-linux-{e}-gcc", a.strip_suffix("gc").unwrap_or(a)).into()
            }
            _ => "cc".into(),
        });
    let compile = |stem: &str, flags: &[&str], code: &str| {
        let (src, obj) = (dir.join(format!("{stem}.c")), dir.join(format!("{stem}.o")));
        fs::write(&src, code).unwrap();
        let mut cc = Command::new(&cc_cmd);
        if target != host && target.contains("apple-darwin") {
            let a = ["x86_64", "arm64"][usize::from(target.starts_with("aarch64"))];
            cc.args(["-arch", a]);
        }
        run(cc.args(["-c", "-o"]).arg(&obj).args(flags).arg(&src));
        obj
    };
    const M: [u64; 2] = [0x6270_6674_696d_6531, 0x6162_6970_726f_6265];
    let specs: &[(&str, &str)] = &[
        ("usize", "MUTEX_WORDS=(sizeof(pthread_mutex_t)+7)/8 MUTEXATTR_WORDS=(sizeof(pthread_mutexattr_t)+7)/8 STAT_WORDS=(sizeof(S)+7)/8 RLIMIT_NOFILE BPF_PROG_GET_FD_BY_ID=BPFTIME_BPF_FD BPF_OBJ_GET_INFO_BY_FD=BPFTIME_BPF_INFO"),
        ("u64", "S_IFMT S_IFDIR"),
        ("isize", "EINTR AT_FDCWD=(uint64_t)(int64_t)AT_FDCWD"),
        ("i64", "EPERM ENOENT E2BIG EAGAIN ENOMEM EFAULT EBUSY EEXIST EINVAL ENOSPC ENOSYS EOVERFLOW ENOTSUP EOPNOTSUPP"),
        ("i32", "ESRCH EIO EBADF ENAMETOOLONG ECANCELED O_RDONLY O_WRONLY O_RDWR O_CREAT O_EXCL O_APPEND O_NONBLOCK O_CLOEXEC O_DIRECTORY O_NOFOLLOW PROT_READ PROT_WRITE PROT_EXEC MAP_SHARED MAP_PRIVATE MAP_ANONYMOUS=BPFTIME_MAP_ANON F_GETFD F_SETFD FD_CLOEXEC F_DUPFD_CLOEXEC CLOCK_MONOTONIC CLOCK_MONOTONIC_COARSE=BPFTIME_CLK_COARSE CLOCK_BOOTTIME=BPFTIME_CLK_BOOT CLOCK_TAI=BPFTIME_CLK_TAI SC_NPROCESSORS_CONF=_SC_NPROCESSORS_CONF PTHREAD_PROCESS_SHARED"),
        ("usize", "DIRENT64_RECLEN_OFF=offsetof(struct~dirent64,d_reclen) DIRENT64_NAME_OFF=offsetof(struct~dirent64,d_name) AT_SYSINFO_EHDR GRND_NONBLOCK"),
        ("i32", "AT_EMPTY_PATH O_PATH EOWNERDEAD PTHREAD_MUTEX_ROBUST FUTEX_WAIT_PRIVATE FUTEX_WAKE_PRIVATE F_ADD_SEALS F_GET_SEALS MFD_CLOEXEC POLLIN"),
        ("i64", "SYS_RENAMEAT=BPFTIME_RENAMEAT SYS_EPOLL_WAIT=BPFTIME_EPOLL_WAIT SYS_DUP2=BPFTIME_DUP2 SYS_SETRLIMIT=BPFTIME_SETRLIMIT"),
        ("sys", "read write close fstat lseek mmap mprotect munmap ioctl pwrite64 getpid sendto dup fcntl flock ftruncate fchmod getuid geteuid gettid futex statfs getdents64 clock_gettime tgkill openat mkdirat newfstatat unlinkat readlinkat faccessat ppoll epoll_pwait eventfd2 epoll_create1 dup3 perf_event_open prlimit64 getcpu process_vm_readv process_vm_writev seccomp getrandom memfd_create bpf statx pidfd_send_signal faccessat2 prctl epoll_ctl kill wait4"),
    ];
    let hdr = "#define _GNU_SOURCE\n#define _DARWIN_USE_64_BIT_INODE 1\n#include <stddef.h>\n#include <stdint.h>\n#include <errno.h>\n#include <fcntl.h>\n#include <pthread.h>\n#include <sys/mman.h>\n#include <sys/resource.h>\n#include <sys/stat.h>\n#include <time.h>\n#include <unistd.h>\n#define S struct stat\n#ifdef MAP_ANONYMOUS\n#define BPFTIME_MAP_ANON MAP_ANONYMOUS\n#else\n#define BPFTIME_MAP_ANON MAP_ANON\n#endif\n#ifdef __linux__\n#include <dirent.h>\n#include <linux/bpf.h>\n#include <linux/futex.h>\n#include <poll.h>\n#include <sys/auxv.h>\n#include <sys/random.h>\n#include <sys/syscall.h>\n#define BPFTIME_CLK_COARSE CLOCK_MONOTONIC_COARSE\n#define BPFTIME_CLK_BOOT CLOCK_BOOTTIME\n#define BPFTIME_CLK_TAI CLOCK_TAI\n#define BPFTIME_BPF_FD BPF_PROG_GET_FD_BY_ID\n#define BPFTIME_BPF_INFO BPF_OBJ_GET_INFO_BY_FD\n#ifdef SYS_renameat\n#define BPFTIME_RENAMEAT SYS_renameat\n#else\n#define BPFTIME_RENAMEAT SYS_renameat2\n#endif\n#ifdef SYS_epoll_wait\n#define BPFTIME_EPOLL_WAIT SYS_epoll_wait\n#else\n#define BPFTIME_EPOLL_WAIT (-1LL)\n#endif\n#ifdef SYS_dup2\n#define BPFTIME_DUP2 SYS_dup2\n#else\n#define BPFTIME_DUP2 (-1LL)\n#endif\n#ifdef SYS_setrlimit\n#define BPFTIME_SETRLIMIT SYS_setrlimit\n#else\n#define BPFTIME_SETRLIMIT (-1LL)\n#endif\n#else\n#define BPFTIME_CLK_COARSE CLOCK_MONOTONIC\n#define BPFTIME_CLK_BOOT CLOCK_MONOTONIC\n#define BPFTIME_CLK_TAI CLOCK_REALTIME\n#define BPFTIME_BPF_FD 0\n#define BPFTIME_BPF_INFO 0\n#endif\nconst uint64_t __bpftime_sys_abi[]={";
    let mut c = format!("{hdr}{}ULL,{}ULL,", M[0], M[1]);
    let mut items = Vec::new();
    for &(t, s) in &specs[..if is_linux { 9 } else { 5 }] {
        for tok in s.split_whitespace() {
            let (n, e) = tok.split_once('=').unwrap_or((tok, tok));
            let sys = t == "sys";
            let k = if sys {
                format!("SYS_{}", n.to_ascii_uppercase())
            } else {
                n.into()
            };
            let expr = if sys {
                format!("SYS_{n}")
            } else {
                e.replace('~', " ")
            };
            let _ = write!(c, "(uint64_t)({expr}),");
            items.push((k, if sys { "i64" } else { t }));
        }
    }
    for f in "st_dev st_ino st_nlink st_mode st_uid st_size".split(' ') {
        let _ = write!(c, "offsetof(S,{f}),sizeof(((S*)0)->{f}),");
    }
    let raw = fs::read(compile("sys_abi", &["-O0"], &(c + "};\n"))).unwrap();
    let be = usize::from(var("CARGO_CFG_TARGET_ENDIAN") == "big");
    let to_u64 = [u64::from_le_bytes, u64::from_be_bytes][be];
    let magic = M.map(|v| [u64::to_le_bytes, u64::to_be_bytes][be](v));
    let mut win = raw.windows(16);
    let base = win.position(|w| w == magic.as_flattened()).unwrap() + 16;
    let word = |i| to_u64(raw[base + i * 8..base + i * 8 + 8].try_into().unwrap());
    let mut rs = String::from("pub type Mutex = [u64; MUTEX_WORDS];\npub type MutexAttr = [u64; MUTEXATTR_WORDS];\npub type StatBuf = [u64; STAT_WORDS];\n");
    for (i, (n, t)) in items.iter().enumerate() {
        let (v, s) = (word(i), usize::from(t.starts_with('i')));
        let _ = writeln!(
            rs,
            "pub const {n}: {t} = {};",
            [v as i128, v as i64 as i128][s]
        );
    }
    let _ = write!(rs, "pub const STAT_FIELDS: [(usize, usize); 6] = [");
    for i in 0..6 {
        let (o, s) = (word(items.len() + i * 2), word(items.len() + i * 2 + 1));
        let _ = write!(rs, "({o}, {s}),");
    }
    fs::write(dir.join("sys_abi.rs"), rs + "];\n").unwrap();

    let sym = "#ifdef __linux__\n__attribute__((weak)) _Bool process_attach_callbacks_suppressed;\n__attribute__((visibility(\"hidden\"),tls_model(\"initial-exec\")))\n#else\n_Bool process_attach_callbacks_suppressed;\n__attribute__((visibility(\"hidden\")))\n#endif\n_Thread_local void *bpftime_guard;\n";
    let obj = compile("sym", &["-O2", "-fPIC"], sym);
    let lib = dir.join("libbpftime_sym.a");
    let _ = fs::remove_file(&lib);
    let ar = env_or("AR").unwrap_or_else(|| "ar".into());
    run(Command::new(ar).arg("crs").args([&lib, &obj]));
    let d = dir.display();
    println!("cargo:rustc-link-search=native={d}\ncargo:rustc-link-lib=static=bpftime_sym");
    word(0) as usize
}

const TEMPLATE: &str = "/* SPDX-License-Identifier: MIT; auto-generated by build.rs. */\n#ifndef BPFTIME_RUNTIME_RS_H\n#define BPFTIME_RUNTIME_RS_H\n#include \"bpftime_shm.h\"\n#include \"bpftime_attach_ops.h\"\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#ifdef __cplusplus\n#define BPFTIME_RS_NOEXCEPT noexcept\nextern \"C\" {\n#else\n#define BPFTIME_RS_NOEXCEPT\n#endif\n\n@PROTOS@\n#ifdef __cplusplus\n}\n#endif\n#undef BPFTIME_RS_NOEXCEPT\n#endif\n";

mod btf;
fn main() {
    println!("cargo:rustc-check-cfg=cfg(map_fixtures)\ncargo:rerun-if-env-changed=BPFTIME_MAP_BUILD\ncargo:rerun-if-changed=src");
    // Only the native test target supplies the fixture archives.
    if let Some(r) = env::var_os("BPFTIME_MAP_BUILD").map(PathBuf::from) {
        let (d, a) = (r.display(), r.join("libbpftime_map_replay.a"));
        println!("cargo:rustc-cfg=map_fixtures\ncargo:rustc-link-search=native={d}\ncargo:rerun-if-changed={}", a.display());
    }
    let dir = PathBuf::from(var("OUT_DIR"));
    let words = probe_abi_and_symbols(&dir, var("CARGO_CFG_TARGET_OS") == "linux");

    // The pinned 6.1 UAPI table is identical on all targets, including Darwin.
    // #1404: DO NOT delete or trim entries from enum bpf_func_id.
    println!("cargo:rerun-if-changed=../third_party/vmlinux/x86/vmlinux_601.h\ncargo:rerun-if-changed=btf.rs");
    let uapi = include_str!("../third_party/vmlinux/x86/vmlinux_601.h");
    let table = between(uapi, "enum bpf_func_id {", "};");
    assert!(table.contains("__BPF_FUNC_MAX_ID = 212,"));
    assert_eq!(table.matches("BPF_FUNC_").count(), 213);
    let mut ids = format!("#[allow(non_camel_case_types, dead_code)]\n#[repr(u32)]\npub(crate) enum bpf_func_id {{{table}}}\n");
    let pfx = "#[allow(unused_imports)] pub(crate) use bpf_func_id::";
    for l in table.lines().skip(1) {
        let id = l.trim().split_once(" = ").unwrap().0;
        if let Some(n) = id.strip_prefix("BPF_FUNC_") {
            let _ = writeln!(ids, "{pfx}{id} as r#{n};");
        }
    }
    fs::write(dir.join("bpf_func_id.rs"), ids).unwrap();
    fs::write(
        dir.join("vmlinux.btf"),
        btf::vmlinux(&var("CARGO_CFG_TARGET_ARCH")),
    )
    .unwrap();
    let mut out = format!("typedef uint64_t (*bpftime_native_fn)(void *, size_t);\ntypedef struct {{ void *ptr; size_t len; }} bpftime_aot_map;\ntypedef struct {{ uint64_t mutex[{words}]; uint32_t state; }} bpftime_shm_lock_t;\n");
    for spec in "RuntimeConfig:config ProgState:prog/vm Handler:handler/table".split(' ') {
        let (name, m) = spec.split_once(':').unwrap();
        let src = fs::read_to_string(format!("src/{m}.rs")).unwrap();
        let _ = writeln!(out, "typedef struct {name} {{");
        for f in between(&src, &format!("{name} {{"), "}").split(',') {
            let f = f.split_once('=').map_or(f, |p| p.0);
            if let Some((k, ty)) = f.split_once(':') {
                let (k, ty) = (k.trim(), ty.trim());
                let arr = ty.strip_prefix('[').map(|a| a.trim_end_matches(']'));
                let _ = match arr.and_then(|a| a.split_once(';')) {
                    Some((e, n)) => writeln!(out, "    {} {k}[{}];", ctype(e), n.trim()),
                    None => writeln!(out, "    {} {k};", ctype(ty)),
                };
            }
        }
        let _ = writeln!(out, "}} {name};");
    }
    let ffi = fs::read_to_string("src/ffi.rs").unwrap();
    let mut protos: Vec<_> = ffi.split("export!(").skip(1).filter_map(proto).collect();
    protos.sort();
    let b = dir.ancestors().find(|d| d.ends_with("build")).unwrap();
    let path = b.parent().unwrap().join("include/bpftime_runtime_rs.h");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(
        path,
        TEMPLATE.replace("@PROTOS@", &(out + &protos.join("\n"))),
    )
    .unwrap();
}
