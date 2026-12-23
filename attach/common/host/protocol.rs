// SPDX-License-Identifier: MIT
//! Shared by the host and the standalone passes. Only the plugin boundary
//! needs NUL-terminated JSON buffers.
use crate::json::Json;
use std::ffi::{CStr, CString};
use std::fmt::Write;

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
    pub fn matches(&self, kind: i32, hit: impl Fn(&CStr) -> bool) -> bool {
        self.kind == kind
            && self.includes.iter().any(|p| hit(p))
            && !self.excludes.iter().any(|p| hit(p))
    }
}

pub fn request(ptx: String, kernel: String, words: &[u64]) -> String {
    let mut out = String::new();
    write_words(&mut out, words);
    out.push_str(r#""full_ptx":"#);
    Json::Text(ptx).write(&mut out, 0);
    out.push_str(r#","global_ebpf_map_info_symbol":"map_info","to_patch_kernel":"#);
    Json::Text(kernel).write(&mut out, 0);
    out.push_str("}}");
    out
}

pub fn request_meta(kernel: &str, words: &[u64]) -> String {
    let mut out = String::new();
    write_words(&mut out, words);
    out.push_str(r#""global_ebpf_map_info_symbol":"map_info","to_patch_kernel":"#);
    Json::Text(kernel.to_owned()).write(&mut out, 0);
    out.push_str("}}");
    out
}

fn write_words(out: &mut String, words: &[u64]) {
    out.push_str(r#"{"ebpf_instructions":["#);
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
    out.push_str(r#"],"input":{"ebpf_communication_data_symbol":"constData","#);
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

pub fn headers<'a>(lines: impl Iterator<Item = &'a str>, len: usize, keep_first: bool) -> String {
    let mut out = String::with_capacity(len);
    let mut seen = [!keep_first; 4];
    for line in lines {
        let prefixes = [".version", ".target", ".address_size", "//"];
        if let Some(i) = prefixes.iter().position(|p| line.starts_with(p)) {
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}
