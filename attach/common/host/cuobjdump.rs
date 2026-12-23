// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use std::{ffi::OsString, fs, os::unix::ffi::OsStrExt, path::*};

pub fn extractor(get: fn(&str) -> Option<OsString>, valid: fn(&Path) -> bool) -> PathBuf {
    if let Some(s) = get("BPFTIME_CUOBJDUMP") {
        if !s.as_bytes().contains(&b'/') || Path::new(&s).exists() {
            return s.into();
        }
    }
    let roots = "BPFTIME_CUDA_ROOT CUDA_HOME CUDA_PATH LLVMBPF_CUDA_PATH CUDAToolkit_ROOT";
    let env = roots.split_whitespace().filter_map(get);
    let local = entries(Path::new("/usr/local"))
        .filter(|e| e.file_name() == "cuda" || e.file_name().as_bytes().starts_with(b"cuda-"));
    env.map(PathBuf::from)
        .chain(local.map(|e| e.path()))
        .map(|p| p.join("bin/cuobjdump"))
        .find(|p| valid(p))
        .unwrap_or_else(|| "cuobjdump".into())
}

fn entries(dir: &Path) -> impl Iterator<Item = fs::DirEntry> {
    fs::read_dir(dir).into_iter().flatten().flatten()
}

pub fn files(dir: &Path) -> impl Iterator<Item = fs::DirEntry> {
    entries(dir).filter(|e| e.file_name().as_bytes().ends_with(b".ptx") && e.path().is_file())
}
