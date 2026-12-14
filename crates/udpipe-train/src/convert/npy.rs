//! Pure safe Rust NumPy `.npy` v1~v3 parsers for boolean `consistent_feats` matrices
//! and 1D/2D `<f4`/`<f2` weight tensors.

// DD:DQ-68 — Decode NumPy .npy v1~v3 2D |b1 boolean tables and 1D/2D <f4/<f2 weight arrays without external crates.
// DD:DQ-72 — Strictly accept 2D C-order |b1 (0x00/0x01) bool tables and 1D/2D <f4/<f2 arrays in offline conversion.
// DD:F-1 — Reject malformed headers, Fortran order, unsupported dtypes, non-binary bools, and non-finite floats.

use udpipe_resf_infra::{UdpipeError, UdpipeResult};
use udpipe_resf_neural::Tensor;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NpyDtype {
    Bool,
    F16Le,
    F32Le,
}

impl NpyDtype {
    const fn elem_bytes(self) -> usize {
        match self {
            Self::Bool => 1,
            Self::F16Le => 2,
            Self::F32Le => 4,
        }
    }
}

struct ParsedNpyHeader {
    dtype: NpyDtype,
    shape: Vec<usize>,
    data_offset: usize,
}

fn parse_npy_header(bytes: &[u8]) -> UdpipeResult<ParsedNpyHeader> {
    if bytes.len() < 10 {
        return Err(UdpipeError::BinaryCodec(
            "npy payload shorter than 10-byte minimum header".to_string(),
        ));
    }
    if &bytes[..6] != NPY_MAGIC {
        return Err(UdpipeError::BinaryCodec(
            "invalid npy magic bytes (expected \\x93NUMPY)".to_string(),
        ));
    }
    let major = bytes[6];
    let minor = bytes[7];
    let (header_len, header_start) = match (major, minor) {
        (1, 0) => (
            usize::from(u16::from_le_bytes([bytes[8], bytes[9]])),
            10usize,
        ),
        (2, 0) | (3, 0) => {
            if bytes.len() < 12 {
                return Err(UdpipeError::BinaryCodec(
                    "npy v2/v3 payload shorter than 12-byte header prefix".to_string(),
                ));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12usize)
        }
        _ => {
            return Err(UdpipeError::BinaryCodec(format!(
                "unsupported npy format version {major}.{minor}"
            )));
        }
    };

    let header_end = header_start
        .checked_add(header_len)
        .ok_or_else(|| UdpipeError::BinaryCodec("npy header length overflow".to_string()))?;
    if header_end > bytes.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "truncated npy header: need {header_end} bytes, have {}",
            bytes.len()
        )));
    }

    let header_str = std::str::from_utf8(&bytes[header_start..header_end]).map_err(|_| {
        UdpipeError::BinaryCodec("npy header dictionary is not valid UTF-8".to_string())
    })?;
    let (dtype, shape) = parse_npy_header_dict(header_str)?;
    Ok(ParsedNpyHeader {
        dtype,
        shape,
        data_offset: header_end,
    })
}

fn parse_npy_header_dict(header: &str) -> UdpipeResult<(NpyDtype, Vec<usize>)> {
    let trimmed = header.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| {
            UdpipeError::BinaryCodec(format!("malformed npy header dict: '{trimmed}'"))
        })?;

    let mut descr: Option<String> = None;
    let mut fortran_order: Option<bool> = None;
    let mut shape: Option<Vec<usize>> = None;

    let bytes = inner.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        skip_ws_and_commas(bytes, &mut pos);
        if pos >= bytes.len() {
            break;
        }
        let key = parse_py_string(inner, &mut pos)?;
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() || bytes[pos] != b':' {
            return Err(UdpipeError::BinaryCodec(format!(
                "expected ':' after npy header key '{key}'"
            )));
        }
        pos += 1;
        skip_ws(bytes, &mut pos);

        match key.as_str() {
            "descr" => {
                descr = Some(parse_py_string(inner, &mut pos)?);
            }
            "fortran_order" => {
                let rest = &inner[pos..];
                if rest.starts_with("False") {
                    fortran_order = Some(false);
                    pos += 5;
                } else if rest.starts_with("True") {
                    fortran_order = Some(true);
                    pos += 4;
                } else {
                    return Err(UdpipeError::BinaryCodec(
                        "invalid fortran_order value in npy header".to_string(),
                    ));
                }
            }
            "shape" => {
                shape = Some(parse_py_shape(inner, &mut pos)?);
            }
            other => {
                return Err(UdpipeError::BinaryCodec(format!(
                    "unsupported npy header key '{other}'"
                )));
            }
        }
    }

    let dtype = match descr.as_deref() {
        Some("|b1") => NpyDtype::Bool,
        Some("<f2") => NpyDtype::F16Le,
        Some("<f4") => NpyDtype::F32Le,
        Some(other) => {
            return Err(UdpipeError::BinaryCodec(format!(
                "unsupported npy dtype '{other}' (expected '|b1', '<f2', or '<f4')"
            )));
        }
        None => {
            return Err(UdpipeError::BinaryCodec(
                "missing 'descr' field in npy header".to_string(),
            ));
        }
    };

    match fortran_order {
        Some(false) => {}
        Some(true) => {
            return Err(UdpipeError::BinaryCodec(
                "Fortran-order npy arrays are not supported".to_string(),
            ));
        }
        None => {
            return Err(UdpipeError::BinaryCodec(
                "missing 'fortran_order' field in npy header".to_string(),
            ));
        }
    }

    let Some(dims) = shape else {
        return Err(UdpipeError::BinaryCodec(
            "missing 'shape' field in npy header".to_string(),
        ));
    };

    Ok((dtype, dims))
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn skip_ws_and_commas(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && (bytes[*pos].is_ascii_whitespace() || bytes[*pos] == b',') {
        *pos += 1;
    }
}

fn parse_py_string(src: &str, pos: &mut usize) -> UdpipeResult<String> {
    let bytes = src.as_bytes();
    if *pos >= bytes.len() || (bytes[*pos] != b'\'' && bytes[*pos] != b'"') {
        return Err(UdpipeError::BinaryCodec(
            "expected quoted string in npy header".to_string(),
        ));
    }
    let quote = bytes[*pos];
    *pos += 1;
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos] != quote {
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return Err(UdpipeError::BinaryCodec(
            "unterminated quoted string in npy header".to_string(),
        ));
    }
    let val = src[start..*pos].to_string();
    *pos += 1;
    Ok(val)
}

fn parse_py_shape(src: &str, pos: &mut usize) -> UdpipeResult<Vec<usize>> {
    let bytes = src.as_bytes();
    if *pos >= bytes.len() || bytes[*pos] != b'(' {
        return Err(UdpipeError::BinaryCodec(
            "expected '(' for shape tuple in npy header".to_string(),
        ));
    }
    *pos += 1;
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos] != b')' {
        *pos += 1;
    }
    if *pos >= bytes.len() {
        return Err(UdpipeError::BinaryCodec(
            "unterminated shape tuple in npy header".to_string(),
        ));
    }
    let tuple_inner = &src[start..*pos];
    *pos += 1;

    let mut dims = Vec::new();
    for part in tuple_inner.split(',') {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        let dim = token.parse::<usize>().map_err(|_| {
            UdpipeError::BinaryCodec(format!("invalid dimension '{token}' in npy shape tuple"))
        })?;
        dims.push(dim);
    }
    Ok(dims)
}

fn checked_shape_numel(shape: &[usize]) -> UdpipeResult<usize> {
    let mut numel = 1usize;
    for &d in shape {
        numel = numel.checked_mul(d).ok_or_else(|| {
            UdpipeError::BinaryCodec("npy shape element count overflow".to_string())
        })?;
    }
    Ok(numel)
}

/// Converts an IEEE 754 binary16 (`<f2`) bit pattern to `f32`, rejecting `NaN`/`Inf`.
fn f16_bits_to_f32(bits: u16) -> UdpipeResult<f32> {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    if exp == 0x1F {
        return Err(UdpipeError::Tensor(format!(
            "non-finite IEEE 754 float16 value (bits=0x{bits:04x})"
        )));
    }
    if exp == 0 {
        if frac == 0 {
            return Ok(f32::from_bits(sign << 31));
        }
        let mut f = frac;
        let mut e: i32 = -14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let f32_exp = (e + 127) as u32;
        return Ok(f32::from_bits((sign << 31) | (f32_exp << 23) | (f << 13)));
    }

    let f32_exp = exp + 112;
    Ok(f32::from_bits(
        (sign << 31) | (f32_exp << 23) | (frac << 13),
    ))
}

/// Parses a 2D C-order `|b1` NumPy `.npy` array into `(num_upos, num_feats, Vec<bool>)`.
pub(crate) fn parse_npy_2d_bool(
    bytes: &[u8],
    max_elements: usize,
) -> UdpipeResult<(usize, usize, Vec<bool>)> {
    let hdr = parse_npy_header(bytes)?;
    if hdr.dtype != NpyDtype::Bool {
        return Err(UdpipeError::BinaryCodec(
            "consistent_feats .npy array must have dtype '|b1'".to_string(),
        ));
    }
    if hdr.shape.len() != 2 {
        return Err(UdpipeError::BinaryCodec(format!(
            "consistent_feats .npy array must be 2D, got shape {:?}",
            hdr.shape
        )));
    }
    let rows = hdr.shape[0];
    let cols = hdr.shape[1];
    let numel = checked_shape_numel(&hdr.shape)?;
    if numel > max_elements {
        return Err(UdpipeError::BinaryCodec(format!(
            "consistent_feats .npy element count {numel} exceeds limit {max_elements}"
        )));
    }
    let expected_end = hdr
        .data_offset
        .checked_add(numel)
        .ok_or_else(|| UdpipeError::BinaryCodec("npy payload size overflow".to_string()))?;
    if expected_end != bytes.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "consistent_feats .npy byte length mismatch: expected {expected_end}, got {}",
            bytes.len()
        )));
    }

    let mut out = Vec::with_capacity(numel);
    for (idx, &b) in bytes[hdr.data_offset..expected_end].iter().enumerate() {
        match b {
            0 => out.push(false),
            1 => out.push(true),
            other => {
                return Err(UdpipeError::BinaryCodec(format!(
                    "invalid boolean byte 0x{other:02x} at index {idx} in consistent_feats .npy (expected 0 or 1)"
                )));
            }
        }
    }
    Ok((rows, cols, out))
}

/// Parses a 1D or 2D C-order `<f4`/`<f2` NumPy `.npy` array into a validated `f32` [`Tensor`].
pub(crate) fn parse_npy_float_tensor(bytes: &[u8], max_elements: usize) -> UdpipeResult<Tensor> {
    let hdr = parse_npy_header(bytes)?;
    if hdr.dtype == NpyDtype::Bool {
        return Err(UdpipeError::BinaryCodec(
            "weight .npy array must have dtype '<f4' or '<f2', got '|b1'".to_string(),
        ));
    }
    if hdr.shape.is_empty() || hdr.shape.len() > 2 {
        return Err(UdpipeError::BinaryCodec(format!(
            "weight .npy array must be 1D or 2D, got shape {:?}",
            hdr.shape
        )));
    }
    let numel = checked_shape_numel(&hdr.shape)?;
    if numel > max_elements {
        return Err(UdpipeError::BinaryCodec(format!(
            "weight .npy element count {numel} exceeds limit {max_elements}"
        )));
    }
    let data_bytes = numel
        .checked_mul(hdr.dtype.elem_bytes())
        .ok_or_else(|| UdpipeError::BinaryCodec("npy float payload size overflow".to_string()))?;
    let expected_end = hdr
        .data_offset
        .checked_add(data_bytes)
        .ok_or_else(|| UdpipeError::BinaryCodec("npy total size overflow".to_string()))?;
    if expected_end != bytes.len() {
        return Err(UdpipeError::BinaryCodec(format!(
            "weight .npy byte length mismatch: expected {expected_end}, got {}",
            bytes.len()
        )));
    }

    let raw = &bytes[hdr.data_offset..expected_end];
    let mut values = Vec::with_capacity(numel);
    match hdr.dtype {
        NpyDtype::F16Le => {
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                values.push(f16_bits_to_f32(bits)?);
            }
        }
        NpyDtype::F32Le => {
            for chunk in raw.chunks_exact(4) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !val.is_finite() {
                    return Err(UdpipeError::Tensor(format!(
                        "non-finite float32 value ({val}) in weight .npy array"
                    )));
                }
                values.push(val);
            }
        }
        NpyDtype::Bool => {
            return Err(UdpipeError::BinaryCodec(
                "weight .npy array must have dtype '<f4' or '<f2', got '|b1'".to_string(),
            ));
        }
    }

    Tensor::from_vec(hdr.shape, values)
}
