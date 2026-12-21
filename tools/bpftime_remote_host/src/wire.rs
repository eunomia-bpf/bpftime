// SPDX-License-Identifier: MIT
//! The wire schema uses objects, arrays, strings, booleans and integer fields.
use std::{
    collections::BTreeMap,
    io::{self, Read, Write},
    net::TcpStream,
    time::Instant,
};

pub const MAX: usize = 64 << 20;
pub const INVALID: i32 = 22;
pub type Result<T> = std::result::Result<T, i32>;
pub type Reply = Result<(String, Vec<u8>)>;
pub fn ok(fields: &str) -> Reply {
    Ok((format!("{{\"ok\":true{fields}}}"), Vec::new()))
}
pub fn quote(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\0'..='\x1f' => out.push_str(&format!("\\u{:04x}", ch as u32)),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}
#[derive(Debug)]
pub enum Value {
    Object(BTreeMap<String, Value>),
    Array(Vec<Value>),
    String(String),
    Int(i128),
    Bool(bool),
    Null,
}
impl Value {
    fn field(&self, key: &str) -> Result<Option<&Value>> {
        match self {
            Self::Object(map) => Ok(map.get(key)),
            _ => Err(INVALID),
        }
    }
    pub fn text<'a>(&'a self, key: &str, default: &'a str) -> Result<&'a str> {
        match self.field(key)? {
            Some(Self::String(s)) => Ok(s),
            None => Ok(default),
            _ => Err(INVALID),
        }
    }
    pub fn num<T: TryFrom<i128>>(&self, key: &str, default: T) -> Result<T> {
        match self.field(key)? {
            Some(Self::Int(n)) => T::try_from(*n).map_err(|_| INVALID),
            None => Ok(default),
            _ => Err(INVALID),
        }
    }
    pub fn flag(&self, key: &str) -> Result<bool> {
        match self.field(key)? {
            Some(Self::Bool(b)) => Ok(*b),
            None => Ok(false),
            _ => Err(INVALID),
        }
    }
    pub fn array(&self, key: &str) -> Result<&[Value]> {
        match self.field(key)? {
            Some(Self::Array(a)) => Ok(a),
            None => Ok(&[]),
            _ => Err(INVALID),
        }
    }
}
struct Parser<'a>(&'a str);
impl Parser<'_> {
    fn ws(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\n', '\r', '\t']);
    }
    fn take(&mut self, s: &str) -> bool {
        if let Some(rest) = self.0.strip_prefix(s) {
            self.0 = rest;
            true
        } else {
            false
        }
    }
    fn hex(&mut self) -> Result<u16> {
        let s = self.0.get(..4).ok_or(INVALID)?;
        if !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(INVALID);
        }
        self.0 = &self.0[4..];
        u16::from_str_radix(s, 16).map_err(|_| INVALID)
    }
    fn string(&mut self) -> Result<String> {
        if !self.take("\"") {
            return Err(INVALID);
        }
        let mut s = String::new();
        loop {
            let n = self.0.find(['"', '\\']).ok_or(INVALID)?;
            let (prefix, rest) = self.0.split_at(n);
            if prefix.bytes().any(|b| b < 32) {
                return Err(INVALID);
            }
            s.push_str(prefix);
            self.0 = &rest[1..];
            if rest.starts_with('"') {
                return Ok(s);
            }
            let ch = self.0.chars().next().ok_or(INVALID)?;
            self.0 = &self.0[ch.len_utf8()..];
            s.push(match ch {
                '"' | '\\' | '/' => ch,
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                'f' => '\x0c',
                'b' => '\x08',
                'u' => {
                    let hi = self.hex()?;
                    let cp = if (0xd800..=0xdbff).contains(&hi) {
                        if !self.take("\\u") {
                            return Err(INVALID);
                        }
                        let lo = self.hex()?;
                        if !(0xdc00..=0xdfff).contains(&lo) {
                            return Err(INVALID);
                        }
                        0x10000 + ((hi as u32 - 0xd800) << 10) + (lo as u32 - 0xdc00)
                    } else {
                        hi as u32
                    };
                    char::from_u32(cp).ok_or(INVALID)?
                }
                _ => return Err(INVALID),
            });
        }
    }
    fn value(&mut self, depth: usize) -> Result<Value> {
        if depth > 8 {
            return Err(INVALID);
        }
        self.ws();
        if self.take("{") {
            let mut map = BTreeMap::new();
            self.ws();
            if !self.take("}") {
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.ws();
                    if !self.take(":") || map.insert(k, self.value(depth + 1)?).is_some() {
                        return Err(INVALID);
                    }
                    self.ws();
                    if self.take("}") {
                        break;
                    }
                    if !self.take(",") {
                        return Err(INVALID);
                    }
                }
            }
            Ok(Value::Object(map))
        } else if self.take("[") {
            let mut v = vec![];
            self.ws();
            if !self.take("]") {
                loop {
                    v.push(self.value(depth + 1)?);
                    self.ws();
                    if self.take("]") {
                        break;
                    }
                    if !self.take(",") {
                        return Err(INVALID);
                    }
                }
            }
            Ok(Value::Array(v))
        } else if self.0.starts_with('"') {
            self.string().map(Value::String)
        } else if self.take("true") {
            Ok(Value::Bool(true))
        } else if self.take("false") {
            Ok(Value::Bool(false))
        } else if self.take("null") {
            Ok(Value::Null)
        } else {
            let start = self.0;
            self.take("-");
            if !self.take("0") {
                let n = self.0.bytes().take_while(u8::is_ascii_digit).count();
                if n == 0 {
                    return Err(INVALID);
                }
                self.0 = &self.0[n..];
            }
            start[..start.len() - self.0.len()]
                .parse()
                .map(Value::Int)
                .map_err(|_| INVALID)
        }
    }
}
pub fn parse(bytes: &[u8]) -> Result<Value> {
    let mut p = Parser(std::str::from_utf8(bytes).map_err(|_| INVALID)?);
    let v = p.value(0)?;
    p.ws();
    if p.0.is_empty() && matches!(v, Value::Object(_)) {
        Ok(v)
    } else {
        Err(INVALID)
    }
}
pub fn recv(s: &mut TcpStream, deadline: Option<Instant>) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut read = |mut buf: &mut [u8]| {
        while !buf.is_empty() {
            if let Some(end) = deadline {
                s.set_read_timeout(Some(
                    end.checked_duration_since(Instant::now())
                        .ok_or(io::ErrorKind::TimedOut)?,
                ))?;
            }
            let n = s.read(buf)?;
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            buf = &mut buf[n..];
        }
        Ok::<_, io::Error>(())
    };
    let mut header = [0; 8];
    read(&mut header)?;
    let j = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
    let (jm, bm) = if deadline.is_some() {
        (4096, 0)
    } else {
        (1 << 20, MAX)
    };
    if j == 0 || j > jm || n > bm {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut json = vec![0; j];
    read(&mut json)?;
    let mut blob = vec![0; n];
    read(&mut blob)?;
    Ok((json, blob))
}
pub fn send(s: &mut TcpStream, json: &str, blob: &[u8]) -> io::Result<()> {
    if json.len() > 1 << 20 || blob.len() > MAX {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut frame = Vec::with_capacity(8 + json.len() + blob.len());
    frame.extend((json.len() as u32).to_le_bytes());
    frame.extend((blob.len() as u32).to_le_bytes());
    frame.extend(json.as_bytes());
    frame.extend(blob);
    s.write_all(&frame)
}
