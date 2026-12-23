// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
use crate::Result;
use std::{collections::BTreeMap, fmt::Write, str::FromStr};

pub enum Json {
    Object(BTreeMap<String, Json>),
    Array(Vec<Json>),
    Text(String),
    Number(String),
    Bool(bool),
    Null,
}

use Json::*;
impl Json {
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Object(map) => map.get(key),
            _ => None,
        }
    }
    pub fn field(&self, key: &str) -> Result<&Self> {
        self.get(key)
            .ok_or_else(|| format!("missing key: {key}").into())
    }
    pub fn text(&self, key: &str) -> Result<&str> {
        match self.field(key)? {
            Text(s) if !s.contains('\0') => Ok(s),
            _ => Err(format!("invalid string for {key}").into()),
        }
    }
    pub fn cstring(&self, key: &str) -> Result<std::ffi::CString> {
        Ok(std::ffi::CString::new(self.text(key)?)?)
    }
    pub fn integer<T: FromStr>(&self) -> Result<T> {
        let Number(n) = self else {
            return Err("expected an integer".into());
        };
        n.parse().map_err(|_| "integer out of range".into())
    }
    pub fn num<T: FromStr>(&self, key: &str) -> Result<T> {
        self.field(key)?.integer()
    }
    pub fn optional<T: FromStr + Default>(&self, key: &str) -> Result<T> {
        self.get(key).map_or(Ok(T::default()), Self::integer)
    }
    pub fn parse(input: &str) -> Result<Self> {
        let mut p = Parser(input.trim_start_matches('\u{feff}'));
        let v = p.value(0)?;
        ensure!(p.rest().is_empty(), "trailing JSON input");
        Ok(v)
    }
    // Snapshots contain only objects with fixed ASCII keys and scalar values.
    pub fn write(&self, out: &mut String, depth: usize) {
        match self {
            Object(m) => {
                out.push('{');
                for (i, (key, v)) in m.iter().enumerate() {
                    let sep = if i == 0 { "" } else { "," };
                    write!(out, "{sep}\n{:width$}\"{key}\": ", "", width = depth + 4).unwrap();
                    v.write(out, depth + 4);
                }
                write!(out, "\n{:depth$}}}", "").unwrap();
            }
            Array(_) => unreachable!("legacy attachments are exported as links"),
            Text(s) => quote(out, s),
            Number(n) => out.push_str(n),
            Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Null => out.push_str("null"),
        }
    }
}

fn quote(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\0'..='\x1f' => write!(out, "\\u{:04x}", ch as u32).unwrap(),
            _ => out.push(ch),
        }
    }
    out.push('"');
}

struct Parser<'a>(&'a str);
impl<'a> Parser<'a> {
    fn rest(&mut self) -> &'a str {
        self.0 = self.0.trim_start_matches([' ', '\t', '\n', '\r']);
        self.0
    }
    fn take(&mut self, s: &str) -> bool {
        self.0.strip_prefix(s).is_some_and(|tail| {
            self.0 = tail;
            true
        })
    }
    fn next(&mut self) -> Result<char> {
        let ch = self.0.chars().next().ok_or("unexpected end of JSON")?;
        self.0 = &self.0[ch.len_utf8()..];
        Ok(ch)
    }
    fn hex(&mut self) -> Result<u16> {
        let hex = self.0.get(..4).ok_or("short unicode escape")?;
        ensure!(!hex.starts_with('+'), "bad unicode escape");
        self.0 = &self.0[4..];
        Ok(u16::from_str_radix(hex, 16)?)
    }
    fn string(&mut self) -> Result<String> {
        ensure!(self.take("\""), "expected JSON string");
        let mut s = String::new();
        loop {
            s.push(match self.next()? {
                '"' => return Ok(s),
                '\0'..='\x1f' => return Err("control character in string".into()),
                '\\' => match self.next()? {
                    c @ ('"' | '/' | '\\') => c,
                    'u' => {
                        let hi = self.hex()?;
                        let mut units = [hi, 0];
                        if (0xd800..=0xdbff).contains(&hi) && self.take("\\u") {
                            units[1] = self.hex()?;
                        }
                        char::decode_utf16(units).next().unwrap()?
                    }
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    'f' => '\x0c',
                    'b' => '\x08',
                    _ => return Err("bad escape".into()),
                },
                c => c,
            });
        }
    }
    fn digits(&mut self) -> Result<()> {
        let len = self.0.len();
        self.0 = self.0.trim_start_matches(|c: char| c.is_ascii_digit());
        ensure!(len != self.0.len(), "expected digit");
        Ok(())
    }
    fn value(&mut self, depth: usize) -> Result<Json> {
        ensure!(depth <= 64, "JSON nesting is too deep");
        let input = self.rest();
        let object = self.take("{");
        if object || self.take("[") {
            let end = if object { "}" } else { "]" };
            let mut map = BTreeMap::new();
            let mut items = Vec::new();
            self.rest();
            while !self.take(end) {
                if !map.is_empty() || !items.is_empty() {
                    ensure!(self.take(","), "expected comma");
                    self.rest();
                }
                if object {
                    let key = self.string()?;
                    self.rest();
                    ensure!(self.take(":"), "expected colon");
                    let old = map.insert(key, self.value(depth + 1)?);
                    ensure!(old.is_none(), "duplicate JSON object key");
                } else {
                    items.push(self.value(depth + 1)?);
                }
                self.rest();
            }
            return Ok(if object { Object(map) } else { Array(items) });
        }
        match input.as_bytes().first() {
            Some(b'"') => return self.string().map(Text),
            _ if self.take("true") => return Ok(Bool(true)),
            _ if self.take("false") => return Ok(Bool(false)),
            _ if self.take("null") => return Ok(Null),
            _ => {}
        }
        self.take("-");
        if !self.take("0") {
            self.digits()?
        }
        if self.take(".") {
            self.digits()?
        }
        if self.take("e") || self.take("E") {
            if !self.take("+") {
                self.take("-");
            }
            self.digits()?;
        }
        let n = &input[..input.len() - self.0.len()];
        Ok(Number(if n == "-0" { "0" } else { n }.into()))
    }
}
