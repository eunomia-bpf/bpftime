// SPDX-License-Identifier: MIT
//! Generate target ABI constants, C header, UAPI BPF helper IDs, and minimal BTF.
use std::{env, fmt::Write, fs, path::Path, path::PathBuf, process::Command};

fn var(k: &str) -> String {
    env::var(k).expect(k)
}
fn between<'a>(s: &'a str, a: &str, b: &str) -> &'a str {
    s.split_once(a).expect(a).1.split_once(b).expect(b).0
}
fn run(c: &mut Command) {
    assert!(c.status().expect("status").success());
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
    // Option<RingbufFetchCb> hides inner commas from proto()'s naive argument split.
    // All remaining runtime FFI types map cleanly to C primitives or opaque pointers.
    const TYPES: &str = concat!(
        "Ptr=void *|*mut u8=void *|*const u8=const void *|Key=const void *|",
        "MapAttr=bpftime_map_attr|Name=const char *|u64=uint64_t|u32=uint32_t|i32=int32_t|",
        "i64=int64_t|usize=size_t|bool=bool|",
        "Option<RingbufFetchCb>=int32_t (*)(void *, void *, size_t)",
    );
    let pair = TYPES
        .split('|')
        .filter_map(|p| p.split_once('='))
        .find(|&(k, _)| k == t);
    pair.expect(t).1.into()
}

fn proto(export: &str) -> Option<String> {
    let sig = export.split_once("=>")?.0.split_once("fn ")?.1;
    let (name, rest) = sig.split_once('(')?;
    // bpftime_attach_ops.h already declares the opaque context API.
    if name.starts_with("bpftime_attach_ctx_") {
        return None;
    }
    let (raw_args, raw_ret) = rest.split_once(')')?;
    let args = match name {
        "bpftime_initialize_global_shm" => "bpftime_shm_open_type".into(),
        "bpftime_progs_create" => {
            "int32_t, const struct ebpf_inst *, size_t, const char *, int32_t".into()
        }
        _ => raw_args
            .split(',')
            .filter_map(|arg| Some(ctype(arg.split_once(':')?.1)))
            .collect::<Vec<_>>()
            .join(", "),
    };
    let args = if args.is_empty() { "void" } else { &args };
    let ret = raw_ret
        .trim()
        .strip_prefix("->")
        .map_or("void".into(), ctype);
    let sp = if ret.ends_with('*') { "" } else { " " };
    Some(format!("{ret}{sp}{name}({args}) BPFTIME_RS_NOEXCEPT;"))
}

// Probe target-native ABI constants via `$CC -c -O0` (no target execution; cross-compile safe)
// and compile the hidden initial-exec TLS guard + weak suppression symbol in C instead of global_asm!.
fn probe_abi_and_symbols(dir: &Path, is_linux: bool) {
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
        fs::write(&src, code).expect("write");
        let mut cc = Command::new(&cc_cmd);
        if target != host && target.contains("apple-darwin") {
            let a = if target.starts_with("aarch64") {
                "arm64"
            } else {
                "x86_64"
            };
            cc.args(["-arch", a]);
        }
        run(cc.args(["-c", "-o"]).arg(&obj).args(flags).arg(&src));
        obj
    };
    const M: [u64; 2] = [0x6270_6674_696d_6531, 0x6162_6970_726f_6265];
    let specs: &[(&str, &str)] = &[
        ("usize", "MUTEX_WORDS=(sizeof(pthread_mutex_t)+7)/8 MUTEXATTR_WORDS=(sizeof(pthread_mutexattr_t)+7)/8 STAT_WORDS=(sizeof(S)+7)/8 RLIMIT_NOFILE BPF_PROG_GET_FD_BY_ID=BPFTIME_BPF_FD BPF_OBJ_GET_INFO_BY_FD=BPFTIME_BPF_INFO"),
        ("u64", "S_IFMT S_IFDIR S_IFIFO S_IFCHR S_IFREG S_IFSOCK"),
        ("isize", "EINTR AT_FDCWD=(uint64_t)(int64_t)AT_FDCWD"),
        ("i64", "EPERM ENOENT E2BIG EAGAIN ENOMEM EFAULT EBUSY EEXIST EINVAL ENOSPC ENOSYS EOVERFLOW ENOTSUP EOPNOTSUPP"),
        ("i32", "ESRCH EIO EBADF ENAMETOOLONG ECANCELED O_RDONLY O_WRONLY O_RDWR O_CREAT O_EXCL O_TRUNC O_APPEND O_NONBLOCK O_CLOEXEC O_DIRECTORY O_NOFOLLOW O_NOCTTY AT_SYMLINK_NOFOLLOW PROT_READ PROT_WRITE PROT_EXEC MAP_SHARED MAP_PRIVATE MAP_ANONYMOUS=BPFTIME_MAP_ANON F_DUPFD F_GETFD F_SETFD FD_CLOEXEC F_DUPFD_CLOEXEC LOCK_EX LOCK_NB POLLIN POLLOUT POLLERR POLLHUP POLLNVAL SIGTRAP WNOHANG CLOCK_MONOTONIC CLOCK_MONOTONIC_COARSE=BPFTIME_CLK_COARSE CLOCK_BOOTTIME=BPFTIME_CLK_BOOT CLOCK_TAI=BPFTIME_CLK_TAI SC_NPROCESSORS_CONF=_SC_NPROCESSORS_CONF PTHREAD_PROCESS_SHARED"),
        ("usize", "DIRENT64_RECLEN_OFF=offsetof(struct~dirent64,d_reclen) DIRENT64_NAME_OFF=offsetof(struct~dirent64,d_name) AT_SYSINFO_EHDR GRND_NONBLOCK TCGETS PERF_EVENT_IOC_ENABLE PERF_EVENT_IOC_DISABLE PERF_EVENT_IOC_RESET PERF_EVENT_IOC_SET_BPF PERF_EVENT_IOC_ID PERF_EVENT_IOC_PAUSE_OUTPUT"),
        ("i32", "AT_EMPTY_PATH AT_SYMLINK_FOLLOW AT_REMOVEDIR O_PATH O_TMPFILE EOWNERDEAD PTHREAD_MUTEX_ROBUST FUTEX_WAIT_PRIVATE FUTEX_WAKE_PRIVATE F_ADD_SEALS F_GET_SEALS MFD_CLOEXEC SA_SIGINFO SA_RESTART SA_NODEFER PR_SET_PTRACER MSG_NOSIGNAL MSG_DONTWAIT MAP_FIXED MAP_FIXED_NOREPLACE"),
        ("i64", "SYS_BPF=__NR_bpf SYS_CLOCK_GETTIME=__NR_clock_gettime SYS_CLONE=__NR_clone SYS_CLOSE=__NR_close SYS_DUP=__NR_dup SYS_DUP3=__NR_dup3 SYS_EPOLL_CREATE1=__NR_epoll_create1 SYS_EPOLL_CTL=__NR_epoll_ctl SYS_EPOLL_PWAIT=__NR_epoll_pwait SYS_EVENTFD2=__NR_eventfd2 SYS_EXIT=__NR_exit SYS_EXIT_GROUP=__NR_exit_group SYS_FACCESSAT=__NR_faccessat SYS_FCHMOD=__NR_fchmod SYS_FCNTL=__NR_fcntl SYS_FLOCK=__NR_flock SYS_FTRUNCATE=__NR_ftruncate SYS_FUTEX=__NR_futex SYS_GETCPU=__NR_getcpu SYS_GETDENTS64=__NR_getdents64 SYS_GETEUID=__NR_geteuid SYS_GETPGID=__NR_getpgid SYS_GETPID=__NR_getpid SYS_GETRANDOM=__NR_getrandom SYS_GETTID=__NR_gettid SYS_IOCTL=__NR_ioctl SYS_KILL=__NR_kill SYS_LINKAT=__NR_linkat SYS_LSEEK=__NR_lseek SYS_MEMFD_CREATE=__NR_memfd_create SYS_MKDIRAT=__NR_mkdirat SYS_MMAP=__NR_mmap SYS_MPROTECT=__NR_mprotect SYS_MUNMAP=__NR_munmap SYS_NEWFSTATAT=__NR_newfstatat SYS_OPENAT=__NR_openat SYS_PERF_EVENT_OPEN=__NR_perf_event_open SYS_PIDFD_SEND_SIGNAL=__NR_pidfd_send_signal SYS_PPOLL=__NR_ppoll SYS_PRCTL=__NR_prctl SYS_PRLIMIT64=__NR_prlimit64 SYS_PROCESS_VM_READV=__NR_process_vm_readv SYS_PROCESS_VM_WRITEV=__NR_process_vm_writev SYS_PTRACE=__NR_ptrace SYS_PWRITE64=__NR_pwrite64 SYS_READ=__NR_read SYS_READLINKAT=__NR_readlinkat SYS_SECCOMP=__NR_seccomp SYS_SENDTO=__NR_sendto SYS_STATFS=__NR_statfs SYS_STATX=__NR_statx SYS_TGKILL=__NR_tgkill SYS_UNLINKAT=__NR_unlinkat SYS_WAIT4=__NR_wait4 SYS_WRITE=__NR_write SYS_RENAMEAT=BPFTIME_SYS_RENAMEAT SYS_EPOLL_WAIT=BPFTIME_SYS_EPOLL_WAIT SYS_DUP2=BPFTIME_SYS_DUP2 SYS_SETRLIMIT=BPFTIME_SYS_SETRLIMIT SYS_FACCESSAT2=BPFTIME_SYS_FACCESSAT2 SYS_FORK=BPFTIME_SYS_FORK SYS_VFORK=BPFTIME_SYS_VFORK SYS_CLONE3=BPFTIME_SYS_CLONE3 SYS_ACCEPT=BPFTIME_SYS_ACCEPT"),
    ];
    let hdr = "#define _GNU_SOURCE\n#define _DARWIN_USE_64_BIT_INODE 1\n#include <stddef.h>\n#include <stdint.h>\n#include <errno.h>\n#include <fcntl.h>\n#include <poll.h>\n#include <pthread.h>\n#include <signal.h>\n#include <sys/file.h>\n#include <sys/mman.h>\n#include <sys/resource.h>\n#include <sys/stat.h>\n#include <sys/wait.h>\n#include <time.h>\n#include <unistd.h>\n#define S struct stat\n#ifdef MAP_ANONYMOUS\n#define BPFTIME_MAP_ANON MAP_ANONYMOUS\n#else\n#define BPFTIME_MAP_ANON MAP_ANON\n#endif\n#ifdef __linux__\n#include <dirent.h>\n#include <linux/bpf.h>\n#include <linux/futex.h>\n#include <linux/perf_event.h>\n#include <sys/auxv.h>\n#include <sys/ioctl.h>\n#include <sys/prctl.h>\n#include <sys/random.h>\n#include <sys/socket.h>\n#include <sys/syscall.h>\n#define BPFTIME_CLK_COARSE CLOCK_MONOTONIC_COARSE\n#define BPFTIME_CLK_BOOT CLOCK_BOOTTIME\n#define BPFTIME_CLK_TAI CLOCK_TAI\n#define BPFTIME_BPF_FD BPF_PROG_GET_FD_BY_ID\n#define BPFTIME_BPF_INFO BPF_OBJ_GET_INFO_BY_FD\n#ifdef __NR_renameat\n#define BPFTIME_SYS_RENAMEAT __NR_renameat\n#else\n#define BPFTIME_SYS_RENAMEAT __NR_renameat2\n#endif\n#ifdef __NR_epoll_wait\n#define BPFTIME_SYS_EPOLL_WAIT __NR_epoll_wait\n#else\n#define BPFTIME_SYS_EPOLL_WAIT (-1)\n#endif\n#ifdef __NR_dup2\n#define BPFTIME_SYS_DUP2 __NR_dup2\n#else\n#define BPFTIME_SYS_DUP2 (-1)\n#endif\n#ifdef __NR_setrlimit\n#define BPFTIME_SYS_SETRLIMIT __NR_setrlimit\n#else\n#define BPFTIME_SYS_SETRLIMIT (-1)\n#endif\n#ifdef __NR_faccessat2\n#define BPFTIME_SYS_FACCESSAT2 __NR_faccessat2\n#else\n#define BPFTIME_SYS_FACCESSAT2 (-1)\n#endif\n#ifdef __NR_fork\n#define BPFTIME_SYS_FORK __NR_fork\n#else\n#define BPFTIME_SYS_FORK (-2)\n#endif\n#ifdef __NR_vfork\n#define BPFTIME_SYS_VFORK __NR_vfork\n#else\n#define BPFTIME_SYS_VFORK (-2)\n#endif\n#ifdef __NR_clone3\n#define BPFTIME_SYS_CLONE3 __NR_clone3\n#else\n#define BPFTIME_SYS_CLONE3 (-2)\n#endif\n#ifdef __NR_accept\n#define BPFTIME_SYS_ACCEPT __NR_accept\n#else\n#define BPFTIME_SYS_ACCEPT (-2)\n#endif\n#else\n#define BPFTIME_CLK_COARSE CLOCK_MONOTONIC\n#define BPFTIME_CLK_BOOT CLOCK_MONOTONIC\n#define BPFTIME_CLK_TAI CLOCK_REALTIME\n#define BPFTIME_BPF_FD 0\n#define BPFTIME_BPF_INFO 0\n#endif\nconst uint64_t __bpftime_sys_abi[]={";
    let mut c = format!("{hdr}{}ULL,{}ULL,", M[0], M[1]);
    let mut items = Vec::new();
    for &(t, s) in &specs[..if is_linux { 8 } else { 5 }] {
        for tok in s.split_whitespace() {
            let (n, e) = tok.split_once('=').unwrap_or((tok, tok));
            let _ = write!(c, "(uint64_t)({}),", e.replace('~', " "));
            items.push((n, t));
        }
    }
    for f in "st_dev st_ino st_nlink st_mode st_uid st_size".split(' ') {
        let _ = write!(c, "offsetof(S,{f}),sizeof(((S*)0)->{f}),");
    }
    let raw = fs::read(compile("sys_abi", &["-O0"], &(c + "};\n"))).expect("read");
    let be = usize::from(var("CARGO_CFG_TARGET_ENDIAN") == "big");
    let to_u64 = [u64::from_le_bytes, u64::from_be_bytes][be];
    let magic = M.map(|v| [u64::to_le_bytes, u64::to_be_bytes][be](v));
    let base = raw
        .windows(16)
        .position(|w| w == magic.as_flattened())
        .expect("magic")
        + 16;
    let word = |i| to_u64(raw[base + i * 8..][..8].try_into().expect("word"));
    let mut rs = String::from("pub type Mutex = [u64; MUTEX_WORDS];\npub type MutexAttr = [u64; MUTEXATTR_WORDS];\npub type StatBuf = [u64; STAT_WORDS];\n");
    for (i, (n, t)) in items.iter().enumerate() {
        let val = if t.starts_with('i') {
            word(i) as i64 as i128
        } else {
            word(i) as i128
        };
        let _ = writeln!(rs, "pub const {n}: {t} = {val};");
    }
    let _ = write!(rs, "pub const STAT_FIELDS: [(usize, usize); 6] = [");
    for i in 0..6 {
        let (o, s) = (word(items.len() + i * 2), word(items.len() + i * 2 + 1));
        let _ = write!(rs, "({o}, {s}),");
    }
    rs.push_str("];\n");
    fs::write(dir.join("sys_abi.rs"), rs).expect("write");

    let mut sym = String::from("#ifdef __linux__\n__attribute__((weak)) _Bool process_attach_callbacks_suppressed;\n__attribute__((visibility(\"hidden\"),tls_model(\"initial-exec\")))\n#else\n_Bool process_attach_callbacks_suppressed;\n__attribute__((visibility(\"hidden\")))\n#endif\n_Thread_local void *bpftime_guard;\n");
    if is_linux {
        let nr_c = dir.join("nr.c");
        fs::write(&nr_c, "#include <sys/syscall.h>\n").expect("write");
        let out = Command::new(&cc_cmd)
            .args(["-E", "-dM"])
            .arg(&nr_c)
            .output()
            .expect("cpp");
        assert!(out.status.success());
        let mut syscalls: Vec<_> = String::from_utf8(out.stdout)
            .expect("utf8")
            .lines()
            .filter_map(|line| line.strip_prefix("#define __NR_")?.split_once(' '))
            .filter(|&(name, val)| {
                !val.trim().is_empty()
                    && !matches!(name, "syscalls" | "arch_specific_syscall")
                    && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            })
            .map(|(name, _)| name.to_string())
            .collect();
        syscalls.sort_unstable();
        let has_umount = syscalls
            .binary_search_by(|s| s.as_str().cmp("umount"))
            .is_ok();
        sym.push_str("#include <stddef.h>\n#include <stdint.h>\n#include <sys/syscall.h>\nstatic const struct { const char *p; size_t n; int32_t nr; } bpftime_sc[] = {");
        for raw_name in &syscalls {
            let name = if raw_name == "umount2" && !has_umount {
                "umount"
            } else {
                raw_name
            };
            let _ = write!(sym, "{{{name:?},{},__NR_{raw_name}}},", name.len());
        }
        sym.push_str("};\n__attribute__((visibility(\"hidden\"))) const uint8_t *bpftime_syscall_entry(size_t i, size_t *len, int32_t *nr) { if (i >= sizeof(bpftime_sc) / sizeof(bpftime_sc[0])) return 0; *len = bpftime_sc[i].n; *nr = bpftime_sc[i].nr; return (const uint8_t *)bpftime_sc[i].p; }\n");
    }
    let obj = compile("sym", &["-O2", "-fPIC"], &sym);
    let lib = dir.join("libbpftime_sym.a");
    let _ = fs::remove_file(&lib);
    let ar = env_or("AR").unwrap_or_else(|| "ar".into());
    run(Command::new(ar).arg("crs").args([&lib, &obj]));
    let d = dir.display();
    println!("cargo:rustc-link-search=native={d}\ncargo:rustc-link-lib=static=bpftime_sym");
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
    probe_abi_and_symbols(&dir, var("CARGO_CFG_TARGET_OS") == "linux");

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
        let id = l.trim().split_once(" = ").expect("id").0;
        if let Some(n) = id.strip_prefix("BPF_FUNC_") {
            let _ = writeln!(ids, "{pfx}{id} as r#{n};");
        }
    }
    fs::write(dir.join("bpf_func_id.rs"), ids).expect("write");
    let vmlinux = btf::vmlinux(&var("CARGO_CFG_TARGET_ARCH"));
    fs::write(dir.join("vmlinux.btf"), vmlinux).expect("write");
    let ffi = fs::read_to_string("src/ffi.rs").expect("read");
    let mut protos: Vec<_> = ffi.split("export!(").skip(1).filter_map(proto).collect();
    protos.sort();
    let parent = dir
        .ancestors()
        .find(|d| d.ends_with("build"))
        .and_then(Path::parent);
    let inc = parent.expect("profile").join("include");
    fs::create_dir_all(&inc).expect("mkdir");
    let hdr = TEMPLATE.replace("@PROTOS@", &protos.join("\n"));
    fs::write(inc.join("bpftime_runtime_rs.h"), hdr).expect("write");
}
