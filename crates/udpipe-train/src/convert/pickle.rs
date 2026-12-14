//! Non-executing static protocol 3 & 4 parser for UDPipe 2 `mappings.pickle`.
//!
//! Strictly whitelists the exact opcode and inert record class subset emitted by
//! `udpipe2_dataset.py::UDPipe2Dataset.save_mappings` (including Python protocol 3's
//! `builtins.getattr(UDPipe2Dataset, "_Factor")` nested-class encoding and protocol 4's
//! `STACK_GLOBAL` encoding) while rejecting arbitrary code execution, unknown opcodes,
//! disallowed globals, and OOM attacks with [`UdpipeError::BinaryCodec`].

// DD:DQ-68 — Parse UDPipe 2 mappings.pickle statically without arbitrary code execution.
// DD:DQ-72 — Whitelist protocol 3 and 4 opcodes, inert Dataset/Factor class tags, and exact builtins.getattr(UDPipe2Dataset, "_Factor") REDUCE substitution.
// DD:rej:pickle-serialization — Keep pickle strictly out of the inference runtime and inert in offline conversion.
// DD:F-1 — Reject disallowed globals/REDUCE targets, unknown opcodes, limit overflows, and trailing bytes explicitly.

use std::collections::BTreeMap;

use udpipe_resf_core::{DatasetMappings, FactorKind, FactorMapping, Vocabulary};
use udpipe_resf_infra::unicode::validate_utf8;
use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use super::ConvertLimits;

// Protocol 3 & 4 whitelisted opcodes
const OP_MARK: u8 = 0x28;
const OP_EMPTY_TUPLE: u8 = 0x29;
const OP_STOP: u8 = 0x2E;
const OP_BININT: u8 = 0x4A;
const OP_BININT1: u8 = 0x4B;
const OP_BININT2: u8 = 0x4D;
const OP_NONE: u8 = 0x4E;
const OP_REDUCE: u8 = 0x52;
const OP_BINUNICODE: u8 = 0x58;
const OP_EMPTY_LIST: u8 = 0x5D;
const OP_APPEND: u8 = 0x61;
const OP_BUILD: u8 = 0x62;
const OP_GLOBAL: u8 = 0x63;
const OP_APPENDS: u8 = 0x65;
const OP_BINGET: u8 = 0x68;
const OP_LONG_BINGET: u8 = 0x6A;
const OP_BINPUT: u8 = 0x71;
const OP_LONG_BINPUT: u8 = 0x72;
const OP_SETITEM: u8 = 0x73;
const OP_TUPLE: u8 = 0x74;
const OP_SETITEMS: u8 = 0x75;
const OP_EMPTY_DICT: u8 = 0x7D;
const OP_PROTO: u8 = 0x80;
const OP_NEWOBJ: u8 = 0x81;
const OP_TUPLE1: u8 = 0x85;
const OP_TUPLE2: u8 = 0x86;
const OP_TUPLE3: u8 = 0x87;
const OP_NEWTRUE: u8 = 0x88;
const OP_NEWFALSE: u8 = 0x89;
const OP_LONG1: u8 = 0x8A;
const OP_SHORT_BINUNICODE: u8 = 0x8C;
const OP_STACK_GLOBAL: u8 = 0x93;
const OP_MEMOIZE: u8 = 0x94;
const OP_FRAME: u8 = 0x95;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClassTag {
    Dataset,
    Factor,
}

#[derive(Debug, Clone)]
enum PickleVal {
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    Tuple(Vec<PickleVal>),
    Class(ClassTag),
    BuiltinGetAttr,
    Obj(usize),
}

#[derive(Debug)]
enum HeapObj {
    List(Vec<PickleVal>),
    Dict(Vec<(PickleVal, PickleVal)>),
    Instance {
        tag: ClassTag,
        attrs: BTreeMap<String, PickleVal>,
    },
}

struct StaticPickleVm<'a> {
    bytes: &'a [u8],
    pos: usize,
    proto: Option<u8>,
    ops: usize,
    total_string_bytes: usize,
    stack: Vec<PickleVal>,
    marks: Vec<usize>,
    memo: BTreeMap<u32, PickleVal>,
    objects: Vec<HeapObj>,
    limits: &'a ConvertLimits,
}

impl<'a> StaticPickleVm<'a> {
    fn new(bytes: &'a [u8], limits: &'a ConvertLimits) -> Self {
        Self {
            bytes,
            pos: 0,
            proto: None,
            ops: 0,
            total_string_bytes: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: BTreeMap::new(),
            objects: Vec::new(),
            limits,
        }
    }

    fn push(&mut self, val: PickleVal) -> UdpipeResult<()> {
        if self.stack.len() >= self.limits.max_pickle_stack {
            return Err(UdpipeError::BinaryCodec(format!(
                "pickle stack depth exceeds configured limit {}",
                self.limits.max_pickle_stack
            )));
        }
        self.stack.push(val);
        Ok(())
    }

    fn pop(&mut self) -> UdpipeResult<PickleVal> {
        if let Some(&mark) = self.marks.last()
            && self.stack.len() <= mark
        {
            return Err(UdpipeError::BinaryCodec(
                "pickle stack underflow past active MARK".to_string(),
            ));
        }
        self.stack
            .pop()
            .ok_or_else(|| UdpipeError::BinaryCodec("pickle stack underflow".to_string()))
    }

    fn peek(&self) -> UdpipeResult<&PickleVal> {
        self.stack
            .last()
            .ok_or_else(|| UdpipeError::BinaryCodec("pickle stack is empty".to_string()))
    }

    fn pop_to_mark(&mut self) -> UdpipeResult<Vec<PickleVal>> {
        let mark = self
            .marks
            .pop()
            .ok_or_else(|| UdpipeError::BinaryCodec("pickle MARK stack underflow".to_string()))?;
        if mark > self.stack.len() {
            return Err(UdpipeError::BinaryCodec(
                "corrupt pickle MARK position".to_string(),
            ));
        }
        Ok(self.stack.split_off(mark))
    }

    fn read_u8(&mut self) -> UdpipeResult<u8> {
        if self.pos >= self.bytes.len() {
            return Err(UdpipeError::BinaryCodec(
                "unexpected EOF in pickle stream".to_string(),
            ));
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_slice(&mut self, len: usize) -> UdpipeResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| UdpipeError::BinaryCodec("pickle slice offset overflow".to_string()))?;
        if end > self.bytes.len() {
            return Err(UdpipeError::BinaryCodec(format!(
                "unexpected EOF in pickle stream: need {len} bytes at offset {}",
                self.pos
            )));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u16_le(&mut self) -> UdpipeResult<u16> {
        let s = self.read_slice(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32_le(&mut self) -> UdpipeResult<u32> {
        let s = self.read_slice(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_i32_le(&mut self) -> UdpipeResult<i32> {
        let s = self.read_slice(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u64_le(&mut self) -> UdpipeResult<u64> {
        let s = self.read_slice(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn read_line_utf8(&mut self) -> UdpipeResult<String> {
        let start = self.pos;
        let Some(rel) = self.bytes[start..].iter().position(|&b| b == b'\n') else {
            return Err(UdpipeError::BinaryCodec(
                "unterminated newline-delimited string in pickle GLOBAL opcode".to_string(),
            ));
        };
        let slice = &self.bytes[start..start + rel];
        self.pos = start + rel + 1;
        let s = validate_utf8(slice)?;
        self.account_string_bytes(s.len())?;
        Ok(s.to_string())
    }

    fn account_string_bytes(&mut self, len: usize) -> UdpipeResult<()> {
        self.total_string_bytes = self
            .total_string_bytes
            .checked_add(len)
            .ok_or_else(|| UdpipeError::BinaryCodec("pickle string bytes overflow".to_string()))?;
        if self.total_string_bytes > self.limits.max_uncompressed_bytes {
            return Err(UdpipeError::BinaryCodec(format!(
                "pickle cumulative string bytes {} exceed limit {}",
                self.total_string_bytes, self.limits.max_uncompressed_bytes
            )));
        }
        Ok(())
    }

    fn alloc_obj(&mut self, obj: HeapObj) -> UdpipeResult<PickleVal> {
        if self.objects.len() >= self.limits.max_pickle_ops {
            return Err(UdpipeError::BinaryCodec(
                "pickle allocated object count exceeds limit".to_string(),
            ));
        }
        let id = self.objects.len();
        self.objects.push(obj);
        Ok(PickleVal::Obj(id))
    }

    fn resolve_global(module: &str, name: &str) -> UdpipeResult<PickleVal> {
        match (module, name) {
            ("udpipe2_dataset", "UDPipe2Dataset") | ("__main__", "UDPipe2Dataset") => {
                Ok(PickleVal::Class(ClassTag::Dataset))
            }
            ("udpipe2_dataset", "_Factor")
            | ("__main__", "_Factor")
            | ("udpipe2_dataset", "UDPipe2Dataset._Factor")
            | ("__main__", "UDPipe2Dataset._Factor") => Ok(PickleVal::Class(ClassTag::Factor)),
            ("builtins", "getattr") => Ok(PickleVal::BuiltinGetAttr),
            _ => Err(UdpipeError::BinaryCodec(format!(
                "disallowed pickle global '{module}.{name}' (non-executing static parser only permits UDPipe2Dataset/_Factor records)"
            ))),
        }
    }

    fn run(mut self) -> UdpipeResult<(PickleVal, Vec<HeapObj>)> {
        if self.bytes.is_empty() {
            return Err(UdpipeError::BinaryCodec(
                "empty mappings.pickle input".to_string(),
            ));
        }
        if self.bytes.len() > self.limits.max_file_bytes {
            return Err(UdpipeError::BinaryCodec(format!(
                "mappings.pickle size {} exceeds max_file_bytes {}",
                self.bytes.len(),
                self.limits.max_file_bytes
            )));
        }

        loop {
            self.ops = self.ops.checked_add(1).ok_or_else(|| {
                UdpipeError::BinaryCodec("pickle op counter overflow".to_string())
            })?;
            if self.ops > self.limits.max_pickle_ops {
                return Err(UdpipeError::BinaryCodec(format!(
                    "pickle opcode count exceeds configured limit {}",
                    self.limits.max_pickle_ops
                )));
            }

            let op = self.read_u8()?;
            if self.ops == 1 && op != OP_PROTO {
                return Err(UdpipeError::BinaryCodec(format!(
                    "mappings.pickle must begin with PROTO (0x80), got 0x{op:02x}"
                )));
            }

            match op {
                OP_PROTO => {
                    if self.proto.is_some() {
                        return Err(UdpipeError::BinaryCodec(
                            "duplicate PROTO opcode in pickle stream".to_string(),
                        ));
                    }
                    let ver = self.read_u8()?;
                    if ver != 3 && ver != 4 {
                        return Err(UdpipeError::BinaryCodec(format!(
                            "unsupported pickle protocol {ver} (expected protocol 3 or 4)"
                        )));
                    }
                    self.proto = Some(ver);
                }
                OP_FRAME => {
                    if self.proto != Some(4) {
                        return Err(UdpipeError::BinaryCodec(
                            "FRAME opcode is only permitted in pickle protocol 4".to_string(),
                        ));
                    }
                    let frame_len_u64 = self.read_u64_le()?;
                    let frame_len = usize::try_from(frame_len_u64).map_err(|_| {
                        UdpipeError::BinaryCodec("pickle FRAME length overflows usize".to_string())
                    })?;
                    let remaining = self.bytes.len().saturating_sub(self.pos);
                    if frame_len > remaining {
                        return Err(UdpipeError::BinaryCodec(format!(
                            "pickle FRAME length {frame_len} exceeds remaining {remaining} bytes"
                        )));
                    }
                }
                OP_GLOBAL => {
                    let module = self.read_line_utf8()?;
                    let name = self.read_line_utf8()?;
                    let resolved = Self::resolve_global(&module, &name)?;
                    self.push(resolved)?;
                }
                OP_STACK_GLOBAL => {
                    if self.proto != Some(4) {
                        return Err(UdpipeError::BinaryCodec(
                            "STACK_GLOBAL opcode is only permitted in pickle protocol 4"
                                .to_string(),
                        ));
                    }
                    let name_val = self.pop()?;
                    let module_val = self.pop()?;
                    match (module_val, name_val) {
                        (PickleVal::Str(module), PickleVal::Str(name)) => {
                            let resolved = Self::resolve_global(&module, &name)?;
                            self.push(resolved)?;
                        }
                        _ => {
                            return Err(UdpipeError::BinaryCodec(
                                "STACK_GLOBAL requires two string arguments".to_string(),
                            ));
                        }
                    }
                }
                OP_EMPTY_TUPLE => self.push(PickleVal::Tuple(Vec::new()))?,
                OP_TUPLE => {
                    let items = self.pop_to_mark()?;
                    self.push(PickleVal::Tuple(items))?;
                }
                OP_TUPLE1 => {
                    let a = self.pop()?;
                    self.push(PickleVal::Tuple(vec![a]))?;
                }
                OP_TUPLE2 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(PickleVal::Tuple(vec![a, b]))?;
                }
                OP_TUPLE3 => {
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(PickleVal::Tuple(vec![a, b, c]))?;
                }
                OP_REDUCE => {
                    // Strictly permit ONLY Python protocol 3's nested-class resolution:
                    // builtins.getattr(UDPipe2Dataset, "_Factor") -> ClassTag::Factor.
                    let args = self.pop()?;
                    let callable = self.pop()?;
                    match (callable, args) {
                        (PickleVal::BuiltinGetAttr, PickleVal::Tuple(items))
                            if items.len() == 2 =>
                        {
                            match (&items[0], &items[1]) {
                                (PickleVal::Class(ClassTag::Dataset), PickleVal::Str(attr))
                                    if attr == "_Factor" =>
                                {
                                    self.push(PickleVal::Class(ClassTag::Factor))?;
                                }
                                _ => {
                                    return Err(UdpipeError::BinaryCodec(
                                        "disallowed pickle REDUCE arguments to builtins.getattr"
                                            .to_string(),
                                    ));
                                }
                            }
                        }
                        _ => {
                            return Err(UdpipeError::BinaryCodec(
                                "disallowed pickle REDUCE invocation (arbitrary execution is forbidden)"
                                    .to_string(),
                            ));
                        }
                    }
                }
                OP_NEWOBJ => {
                    let args = self.pop()?;
                    let cls = self.pop()?;
                    match (cls, args) {
                        (PickleVal::Class(tag), PickleVal::Tuple(items)) if items.is_empty() => {
                            let inst = self.alloc_obj(HeapObj::Instance {
                                tag,
                                attrs: BTreeMap::new(),
                            })?;
                            self.push(inst)?;
                        }
                        _ => {
                            return Err(UdpipeError::BinaryCodec(
                                "pickle NEWOBJ requires a whitelisted class tag and empty tuple"
                                    .to_string(),
                            ));
                        }
                    }
                }
                OP_BUILD => {
                    let state = self.pop()?;
                    let inst_id = match self.peek()? {
                        PickleVal::Obj(id) => *id,
                        _ => {
                            return Err(UdpipeError::BinaryCodec(
                                "pickle BUILD target must be a whitelisted instance".to_string(),
                            ));
                        }
                    };
                    let entries: Vec<(String, PickleVal)> = match state {
                        PickleVal::None => Vec::new(),
                        PickleVal::Obj(dict_id) => {
                            let dict_obj = self.objects.get(dict_id).ok_or_else(|| {
                                UdpipeError::BinaryCodec(
                                    "invalid pickle BUILD state object id".to_string(),
                                )
                            })?;
                            let HeapObj::Dict(pairs) = dict_obj else {
                                return Err(UdpipeError::BinaryCodec(
                                    "pickle BUILD state must be a dict".to_string(),
                                ));
                            };
                            let mut kv = Vec::with_capacity(pairs.len());
                            for (k, v) in pairs {
                                let PickleVal::Str(key_str) = k else {
                                    return Err(UdpipeError::BinaryCodec(
                                        "pickle BUILD state dictionary keys must be strings"
                                            .to_string(),
                                    ));
                                };
                                kv.push((key_str.clone(), v.clone()));
                            }
                            kv
                        }
                        _ => {
                            return Err(UdpipeError::BinaryCodec(
                                "pickle BUILD state must be a dict or None".to_string(),
                            ));
                        }
                    };

                    let inst_obj = self.objects.get_mut(inst_id).ok_or_else(|| {
                        UdpipeError::BinaryCodec("invalid pickle instance id".to_string())
                    })?;
                    let HeapObj::Instance { attrs, .. } = inst_obj else {
                        return Err(UdpipeError::BinaryCodec(
                            "pickle BUILD target is not a whitelisted instance".to_string(),
                        ));
                    };
                    for (k, v) in entries {
                        attrs.insert(k, v);
                    }
                }
                OP_EMPTY_DICT => {
                    let obj = self.alloc_obj(HeapObj::Dict(Vec::new()))?;
                    self.push(obj)?;
                }
                OP_EMPTY_LIST => {
                    let obj = self.alloc_obj(HeapObj::List(Vec::new()))?;
                    self.push(obj)?;
                }
                OP_MARK => {
                    if self.marks.len() >= self.limits.max_pickle_stack {
                        return Err(UdpipeError::BinaryCodec(
                            "pickle MARK depth exceeds configured stack limit".to_string(),
                        ));
                    }
                    self.marks.push(self.stack.len());
                }
                OP_APPEND => {
                    let item = self.pop()?;
                    let list_id = match self.peek()? {
                        PickleVal::Obj(id) => *id,
                        _ => {
                            return Err(UdpipeError::BinaryCodec(
                                "pickle APPEND target is not a list".to_string(),
                            ));
                        }
                    };
                    let Some(HeapObj::List(list)) = self.objects.get_mut(list_id) else {
                        return Err(UdpipeError::BinaryCodec(
                            "pickle APPEND target object is not a list".to_string(),
                        ));
                    };
                    list.push(item);
                }
                OP_APPENDS => {
                    let items = self.pop_to_mark()?;
                    let list_id = match self.peek()? {
                        PickleVal::Obj(id) => *id,
                        _ => {
                            return Err(UdpipeError::BinaryCodec(
                                "pickle APPENDS target is not a list".to_string(),
                            ));
                        }
                    };
                    let Some(HeapObj::List(list)) = self.objects.get_mut(list_id) else {
                        return Err(UdpipeError::BinaryCodec(
                            "pickle APPENDS target object is not a list".to_string(),
                        ));
                    };
                    list.extend(items);
                }
                OP_SETITEM => {
                    let val = self.pop()?;
                    let key = self.pop()?;
                    let dict_id = match self.peek()? {
                        PickleVal::Obj(id) => *id,
                        _ => {
                            return Err(UdpipeError::BinaryCodec(
                                "pickle SETITEM target is not a dict".to_string(),
                            ));
                        }
                    };
                    let Some(HeapObj::Dict(dict)) = self.objects.get_mut(dict_id) else {
                        return Err(UdpipeError::BinaryCodec(
                            "pickle SETITEM target object is not a dict".to_string(),
                        ));
                    };
                    dict.push((key, val));
                }
                OP_SETITEMS => {
                    let items = self.pop_to_mark()?;
                    if items.len() % 2 != 0 {
                        return Err(UdpipeError::BinaryCodec(
                            "pickle SETITEMS received odd number of stack entries".to_string(),
                        ));
                    }
                    let dict_id = match self.peek()? {
                        PickleVal::Obj(id) => *id,
                        _ => {
                            return Err(UdpipeError::BinaryCodec(
                                "pickle SETITEMS target is not a dict".to_string(),
                            ));
                        }
                    };
                    let Some(HeapObj::Dict(dict)) = self.objects.get_mut(dict_id) else {
                        return Err(UdpipeError::BinaryCodec(
                            "pickle SETITEMS target object is not a dict".to_string(),
                        ));
                    };
                    let mut iter = items.into_iter();
                    while let (Some(k), Some(v)) = (iter.next(), iter.next()) {
                        dict.push((k, v));
                    }
                }
                OP_BINUNICODE => {
                    let len = self.read_u32_le()? as usize;
                    self.account_string_bytes(len)?;
                    let slice = self.read_slice(len)?;
                    let s = validate_utf8(slice)?;
                    self.push(PickleVal::Str(s.to_string()))?;
                }
                OP_SHORT_BINUNICODE => {
                    let len = usize::from(self.read_u8()?);
                    self.account_string_bytes(len)?;
                    let slice = self.read_slice(len)?;
                    let s = validate_utf8(slice)?;
                    self.push(PickleVal::Str(s.to_string()))?;
                }
                OP_BININT1 => {
                    let v = i64::from(self.read_u8()?);
                    self.push(PickleVal::Int(v))?;
                }
                OP_BININT2 => {
                    let v = i64::from(self.read_u16_le()?);
                    self.push(PickleVal::Int(v))?;
                }
                OP_BININT => {
                    let v = i64::from(self.read_i32_le()?);
                    self.push(PickleVal::Int(v))?;
                }
                OP_LONG1 => {
                    let n = usize::from(self.read_u8()?);
                    if n > 8 {
                        return Err(UdpipeError::BinaryCodec(format!(
                            "pickle LONG1 width {n} exceeds 64-bit integer limit"
                        )));
                    }
                    let raw = self.read_slice(n)?;
                    let v = decode_signed_le_i64(raw);
                    self.push(PickleVal::Int(v))?;
                }
                OP_NEWTRUE => self.push(PickleVal::Bool(true))?,
                OP_NEWFALSE => self.push(PickleVal::Bool(false))?,
                OP_NONE => self.push(PickleVal::None)?,
                OP_BINPUT => {
                    let idx = u32::from(self.read_u8()?);
                    let top = self.peek()?.clone();
                    self.memo.insert(idx, top);
                }
                OP_LONG_BINPUT => {
                    let idx = self.read_u32_le()?;
                    let top = self.peek()?.clone();
                    self.memo.insert(idx, top);
                }
                OP_MEMOIZE => {
                    if self.proto != Some(4) {
                        return Err(UdpipeError::BinaryCodec(
                            "MEMOIZE opcode is only permitted in pickle protocol 4".to_string(),
                        ));
                    }
                    let idx = u32::try_from(self.memo.len()).map_err(|_| {
                        UdpipeError::BinaryCodec("pickle memo table overflow".to_string())
                    })?;
                    let top = self.peek()?.clone();
                    self.memo.insert(idx, top);
                }
                OP_BINGET => {
                    let idx = u32::from(self.read_u8()?);
                    let val = self.memo.get(&idx).cloned().ok_or_else(|| {
                        UdpipeError::BinaryCodec(format!(
                            "pickle BINGET references missing memo index {idx}"
                        ))
                    })?;
                    self.push(val)?;
                }
                OP_LONG_BINGET => {
                    let idx = self.read_u32_le()?;
                    let val = self.memo.get(&idx).cloned().ok_or_else(|| {
                        UdpipeError::BinaryCodec(format!(
                            "pickle LONG_BINGET references missing memo index {idx}"
                        ))
                    })?;
                    self.push(val)?;
                }
                OP_STOP => {
                    if !self.marks.is_empty() {
                        return Err(UdpipeError::BinaryCodec(
                            "unclosed MARK entries at pickle STOP".to_string(),
                        ));
                    }
                    let result = self.pop()?;
                    if !self.stack.is_empty() {
                        return Err(UdpipeError::BinaryCodec(format!(
                            "unexpected {} leftover values on pickle stack at STOP",
                            self.stack.len()
                        )));
                    }
                    if self.pos != self.bytes.len() {
                        return Err(UdpipeError::BinaryCodec(format!(
                            "unexpected {} trailing bytes after pickle STOP",
                            self.bytes.len() - self.pos
                        )));
                    }
                    return Ok((result, self.objects));
                }
                other => {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "disallowed or unsupported pickle opcode 0x{other:02x} at byte offset {}",
                        self.pos.saturating_sub(1)
                    )));
                }
            }
        }
    }
}

fn decode_signed_le_i64(bytes: &[u8]) -> i64 {
    if bytes.is_empty() {
        return 0;
    }
    let sign_byte = if (bytes[bytes.len() - 1] & 0x80) != 0 {
        0xFFu8
    } else {
        0x00u8
    };
    let mut buf = [sign_byte; 8];
    buf[..bytes.len()].copy_from_slice(bytes);
    i64::from_le_bytes(buf)
}

/// Statically parses a UDPipe 2 `mappings.pickle` byte buffer (protocol 3 or 4) into
/// a validated [`DatasetMappings`] without executing arbitrary Python code.
pub(crate) fn parse_mappings_pickle(
    bytes: &[u8],
    limits: &ConvertLimits,
) -> UdpipeResult<DatasetMappings> {
    let vm = StaticPickleVm::new(bytes, limits);
    let (root, objects) = vm.run()?;

    let root_attrs = match root {
        PickleVal::Obj(id) => match objects.get(id) {
            Some(HeapObj::Instance {
                tag: ClassTag::Dataset,
                attrs,
            }) => attrs,
            _ => {
                return Err(UdpipeError::BinaryCodec(
                    "mappings.pickle root object must be a UDPipe2Dataset instance".to_string(),
                ));
            }
        },
        _ => {
            return Err(UdpipeError::BinaryCodec(
                "mappings.pickle root value must be a UDPipe2Dataset instance".to_string(),
            ));
        }
    };

    let allow_copy = match root_attrs.get("_lr_allow_copy") {
        Some(PickleVal::Bool(b)) => *b,
        other => {
            return Err(UdpipeError::BinaryCodec(format!(
                "mappings.pickle field '_lr_allow_copy' must be a bool, got {other:?}"
            )));
        }
    };

    let embeddings_size = match root_attrs.get("_embeddings_size") {
        Some(PickleVal::Int(n)) if *n >= 0 => usize::try_from(*n).map_err(|_| {
            UdpipeError::BinaryCodec("_embeddings_size overflows usize".to_string())
        })?,
        other => {
            return Err(UdpipeError::BinaryCodec(format!(
                "mappings.pickle field '_embeddings_size' must be a non-negative int, got {other:?}"
            )));
        }
    };

    let variants = extract_variant_vocab(root_attrs.get("_variant_map"), &objects)?;

    let factor_vals = match root_attrs.get("_factors") {
        Some(PickleVal::Obj(id)) => match objects.get(*id) {
            Some(HeapObj::List(list)) => list,
            _ => {
                return Err(UdpipeError::BinaryCodec(
                    "mappings.pickle field '_factors' must be a list".to_string(),
                ));
            }
        },
        _ => {
            return Err(UdpipeError::BinaryCodec(
                "mappings.pickle missing required list field '_factors'".to_string(),
            ));
        }
    };

    if factor_vals.len() != FactorKind::ALL.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "mappings.pickle '_factors' must have {} entries, got {}",
            FactorKind::ALL.len(),
            factor_vals.len()
        )));
    }

    let mut mappings = DatasetMappings::new(allow_copy);
    mappings.embeddings_size = embeddings_size;
    mappings.variants = variants;

    let mut char_vocab: Option<Vocabulary> = None;

    for (idx, (&kind, factor_val)) in FactorKind::ALL.iter().zip(factor_vals.iter()).enumerate() {
        let f_attrs = match factor_val {
            PickleVal::Obj(id) => match objects.get(*id) {
                Some(HeapObj::Instance {
                    tag: ClassTag::Factor,
                    attrs,
                }) => attrs,
                _ => {
                    return Err(UdpipeError::BinaryCodec(format!(
                        "mappings.pickle '_factors[{idx}]' must be a _Factor instance"
                    )));
                }
            },
            _ => {
                return Err(UdpipeError::BinaryCodec(format!(
                    "mappings.pickle '_factors[{idx}]' must be a _Factor instance"
                )));
            }
        };

        let with_root = match f_attrs.get("with_root") {
            Some(PickleVal::Bool(b)) => *b,
            _ => {
                return Err(UdpipeError::BinaryCodec(format!(
                    "mappings.pickle '_factors[{idx}]' missing boolean 'with_root'"
                )));
            }
        };
        let characters = match f_attrs.get("characters") {
            Some(PickleVal::Bool(b)) => *b,
            _ => {
                return Err(UdpipeError::BinaryCodec(format!(
                    "mappings.pickle '_factors[{idx}]' missing boolean 'characters'"
                )));
            }
        };
        let words = extract_string_list(f_attrs.get("words"), &objects, "words")?;
        let vocab = Vocabulary::from_tokens(words)?;

        if kind == FactorKind::Forms && characters {
            let alphabet = extract_string_list(f_attrs.get("alphabet"), &objects, "alphabet")?;
            char_vocab = Some(Vocabulary::from_tokens(alphabet)?);
        }

        let mut fm = FactorMapping::new(kind);
        fm.with_root = with_root;
        fm.characters = characters;
        fm.vocab = vocab;
        mappings.factors.insert(kind, fm);
    }

    if let Some(cv) = char_vocab {
        mappings.char_vocab = cv;
    }

    // Validate special tokens, factor completeness, and versioned JSON round-trip invariants.
    let _ = mappings.to_json_string()?;
    Ok(mappings)
}

fn extract_variant_vocab(val: Option<&PickleVal>, objects: &[HeapObj]) -> UdpipeResult<Vocabulary> {
    let Some(PickleVal::Obj(id)) = val else {
        return Err(UdpipeError::BinaryCodec(
            "mappings.pickle missing required dict field '_variant_map'".to_string(),
        ));
    };
    let Some(HeapObj::Dict(pairs)) = objects.get(*id) else {
        return Err(UdpipeError::BinaryCodec(
            "mappings.pickle field '_variant_map' must be a dict".to_string(),
        ));
    };

    // Python dict assignment overwrites earlier keys; collapse to latest value first.
    let mut name_to_id: BTreeMap<String, usize> = BTreeMap::new();
    for (k, v) in pairs {
        let PickleVal::Str(name) = k else {
            return Err(UdpipeError::BinaryCodec(
                "mappings.pickle '_variant_map' keys must be strings".to_string(),
            ));
        };
        let PickleVal::Int(raw_id) = v else {
            return Err(UdpipeError::BinaryCodec(
                "mappings.pickle '_variant_map' values must be integers".to_string(),
            ));
        };
        if *raw_id < 0 {
            return Err(UdpipeError::BinaryCodec(format!(
                "mappings.pickle '_variant_map' contains negative id {raw_id}"
            )));
        }
        let idx = usize::try_from(*raw_id).map_err(|_| {
            UdpipeError::BinaryCodec("'_variant_map' id overflows usize".to_string())
        })?;
        name_to_id.insert(name.clone(), idx);
    }

    let mut ordered: BTreeMap<usize, String> = BTreeMap::new();
    for (name, idx) in name_to_id {
        if ordered.insert(idx, name.clone()).is_some() {
            return Err(UdpipeError::BinaryCodec(format!(
                "mappings.pickle '_variant_map' contains duplicate index {idx}"
            )));
        }
    }

    let mut tokens = Vec::with_capacity(ordered.len());
    for (expected, (actual, name)) in ordered.into_iter().enumerate() {
        if actual != expected {
            return Err(UdpipeError::BinaryCodec(format!(
                "mappings.pickle '_variant_map' indices must be contiguous 0..N; expected {expected}, got {actual}"
            )));
        }
        tokens.push(name);
    }
    Vocabulary::from_tokens(tokens)
}

fn extract_string_list(
    val: Option<&PickleVal>,
    objects: &[HeapObj],
    field: &str,
) -> UdpipeResult<Vec<String>> {
    let Some(PickleVal::Obj(id)) = val else {
        return Err(UdpipeError::BinaryCodec(format!(
            "mappings.pickle missing required list field '{field}'"
        )));
    };
    let Some(HeapObj::List(items)) = objects.get(*id) else {
        return Err(UdpipeError::BinaryCodec(format!(
            "mappings.pickle field '{field}' must be a list"
        )));
    };
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let PickleVal::Str(s) = item else {
            return Err(UdpipeError::BinaryCodec(format!(
                "mappings.pickle field '{field}[{idx}]' must be a string"
            )));
        };
        out.push(s.clone());
    }
    Ok(out)
}
