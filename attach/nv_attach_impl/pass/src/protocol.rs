// SPDX-License-Identifier: MIT
//! Shared by the host and the standalone passes. Only the plugin boundary
//! needs NUL-terminated JSON buffers.
use std::ffi::{c_char, CStr, CString};
use std::fmt::Write;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
macro_rules! ensure {
    ($ok:expr, $message:literal) => {
        if !$ok {
            return Err($message.into());
        }
    };
}
#[allow(
    dead_code,
    reason = "the host uses only the PTX subset of the shared JSON API"
)]
#[path = "../../../../tools/bpftimetool/src/json.rs"]
pub mod json;
use json::Json;

pub struct Config {
    kind: i32,
    includes: Vec<CString>,
    excludes: Vec<CString>,
}

impl Config {
    pub fn parse(raw: &str) -> Option<Self> {
        let Json::Object(obj) = Json::parse(raw).ok()? else {
            return None;
        };
        let patterns = |key| {
            let Some(Json::Object(points)) = obj.get("attach_points") else {
                return Some(vec![]);
            };
            let Json::Array(items) = points.get(key)? else {
                return None;
            };
            items
                .iter()
                .map(|item| match item {
                    Json::Text(s) => CString::new(s.as_str()).ok(),
                    _ => None,
                })
                .collect()
        };
        Some(Self {
            kind: obj
                .get("attach_type")
                .and_then(|v| v.integer().ok())
                .unwrap_or_default(),
            includes: patterns("includes")?,
            excludes: patterns("excludes")?,
        })
    }
    pub fn matches(&self, kind: i32, point: &CStr) -> bool {
        unsafe extern "C" {
            fn ptx_regex(pattern: *const c_char, point: *const c_char) -> bool;
        }
        let hit = |p: &CString| unsafe { ptx_regex(p.as_ptr(), point.as_ptr()) };
        self.kind == kind && self.includes.iter().any(hit) && !self.excludes.iter().any(hit)
    }
}

pub fn request(ptx: String, kernel: String, words: &[u64]) -> String {
    let mut out = String::from("{\"ebpf_instructions\":[");
    for (i, word) in words.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            r#"{{"lower_32bit":{},"upper_32bit":{}}}"#,
            *word as u32,
            word >> 32
        );
    }
    out.push_str(r#"],"input":{"ebpf_communication_data_symbol":"constData","full_ptx":"#);
    Json::Text(ptx).write(&mut out, 0);
    out.push_str(r#","global_ebpf_map_info_symbol":"map_info","to_patch_kernel":"#);
    Json::Text(kernel).write(&mut out, 0);
    out.push_str("}}");
    out
}

pub fn parse_response(raw: &str) -> Option<(String, bool)> {
    let Json::Object(mut obj) = Json::parse(raw).ok()? else {
        return None;
    };
    let (Some(Json::Bool(flag)), Some(Json::Text(out))) =
        (obj.remove("modified"), obj.remove("output_ptx"))
    else {
        return None;
    };
    (!out.contains('\0')).then_some((out, flag))
}
