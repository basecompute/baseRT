//! The vendor-quantized `.base` dtypes (`nvfp4`, `mxfp8`, `fp8_e4m3`): their
//! element decoders, the exact f32 value of a stored entry, and the
//! payload a `--store original` transplant writes.
//!
//! One implementation, read by the converter (dense decode of a checkpoint
//! tensor, the original transplant) and `basert fakequant` / the overlay's
//! `dequant_entry`. The runtime never decodes these dtypes: it keeps an
//! original entry resident as stored (`src/weight/base_vendor_layout.h`) for
//! kernels that know the format.
//!
//! Entry layouts (scales live inside the entry, `STORE_CONTRACT.md` §3), for
//! a 2-D `[N, K]` tensor or an expert stack `[E, N, K]` (the per-expert
//! layout repeated E times, expert 0 first):
//!
//! | dtype | codes (offset 0) | scale region | bias region |
//! |---|---|---|---|
//! | `nvfp4` | e2m1, 2 per byte, low nibble = even element | e4m3 per 16 along K | f32 pairs `[global, input_scale]`, one per source tensor / expert (absent = global 1) |
//! | `mxfp8` | e4m3, 1 byte each | ue8m0 per (row, 32 columns) | none |
//! | `fp8_e4m3` | e4m3, 1 byte each | f32 over the `block` grid, row-major | none |
//!
//! Values: nvfp4 `(e2m1 * e4m3) * global` (the e2m1 x e4m3 product is exact
//! in f32, so the one rounding is the multiply by the global); mxfp8
//! `e4m3 * 2^(s - 127)`; fp8 `e4m3 * scale[r / bo][c / bi]`.

use crate::header::{ScaleDtype, TensorDtype, TensorEntry};

/// e2m1 magnitudes by the low three bits of a nibble (bit 3 is the sign).
pub const E2M1_LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// nvfp4 block: 16 elements along K share one e4m3 scale.
pub const NVFP4_GROUP: usize = 16;
/// mxfp8 block: 32 elements along K share one ue8m0 scale.
pub const MXFP8_GROUP: usize = 32;

/// One e2m1 nibble (low 4 bits of `n`) as f32.
pub fn e2m1_to_f32(n: u8) -> f32 {
    let m = E2M1_LEVELS[(n & 0x7) as usize];
    if n & 0x8 != 0 {
        -m
    } else {
        m
    }
}

/// OCP e4m3fn (the `F8_E4M3` safetensors dtype): 1 sign, 4 exponent
/// (bias 7), 3 mantissa bits, no infinities; S.1111.111 is NaN, so the
/// largest finite magnitude is 448.
pub fn e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as f32;
    if exp == 0x0F && b & 0x07 == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        // Subnormal: 0.mmm × 2^-6.
        return sign * (man / 8.0) * 2f32.powi(-6);
    }
    sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
}

/// OCP ue8m0 scale byte: `2^(b - 127)`, 0xFF = NaN. `b = 0` is 2^-127, an
/// f32 subnormal (bit pattern 0x0040_0000); every other byte is the f32 with
/// that biased exponent and a zero mantissa.
pub fn e8m0_to_f32(b: u8) -> f32 {
    match b {
        0xFF => f32::NAN,
        0 => f32::from_bits(0x0040_0000),
        _ => f32::from_bits((b as u32) << 23),
    }
}

fn f32_at(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
}

/// `(outer, rows, K)` of a 2-D `[rows, K]` or stacked `[outer, rows, K]`
/// (higher ranks fold every leading axis into `outer`).
pub fn stack_dims(shape: &[u64]) -> Result<(usize, usize, usize), String> {
    match shape.len() {
        0 | 1 => Err(format!(
            "a packed vendor tensor is at least 2-D, got {shape:?}"
        )),
        n => {
            let outer: u64 = shape[..n - 2].iter().product();
            Ok((outer as usize, shape[n - 2] as usize, shape[n - 1] as usize))
        }
    }
}

/// Exact f32 values of an `nvfp4` payload (`codes` | `scales` | `pairs`):
/// `(e2m1 * e4m3) * global`, global from the pair covering the row (pairs
/// split the `outer * rows` rows evenly; none = 1.0).
pub fn decode_nvfp4(
    codes: &[u8],
    scales: &[u8],
    pairs: &[u8],
    shape: &[u64],
) -> Result<Vec<f32>, String> {
    let (outer, rows, k) = stack_dims(shape)?;
    if k % NVFP4_GROUP != 0 {
        return Err(format!("nvfp4: K = {k} is not a multiple of 16"));
    }
    let total_rows = outer * rows;
    let n = total_rows * k;
    if codes.len() * 2 != n || scales.len() * NVFP4_GROUP != n {
        return Err(format!(
            "nvfp4: {} code / {} scale bytes for {n} values",
            codes.len(),
            scales.len()
        ));
    }
    if pairs.len() % 8 != 0 {
        return Err(format!(
            "nvfp4: {} bias bytes are not f32 pairs",
            pairs.len()
        ));
    }
    let n_pairs = pairs.len() / 8;
    if n_pairs > 0 && total_rows % n_pairs != 0 {
        return Err(format!(
            "nvfp4: {n_pairs} global pairs do not split {total_rows} rows evenly"
        ));
    }
    let rows_per_pair = total_rows.checked_div(n_pairs).unwrap_or(total_rows);
    let lut: [f32; 256] = std::array::from_fn(|i| e4m3fn_to_f32(i as u8));
    let mut out = Vec::with_capacity(n);
    for r in 0..total_rows {
        let global = if n_pairs > 0 {
            f32_at(pairs, 2 * (r / rows_per_pair))
        } else {
            1.0
        };
        let crow = &codes[r * k / 2..(r + 1) * k / 2];
        let srow = &scales[r * k / NVFP4_GROUP..(r + 1) * k / NVFP4_GROUP];
        for (c, &byte) in crow.iter().enumerate() {
            let s = lut[srow[(2 * c) / NVFP4_GROUP] as usize];
            out.push((e2m1_to_f32(byte & 0x0F) * s) * global);
            out.push((e2m1_to_f32(byte >> 4) * s) * global);
        }
    }
    Ok(out)
}

/// Exact f32 values of an `mxfp8` payload: `e4m3 * 2^(s - 127)`, one scale
/// per (row, 32 columns), `ceil(K / 32)` per row.
pub fn decode_mxfp8(codes: &[u8], scales: &[u8], shape: &[u64]) -> Result<Vec<f32>, String> {
    let (outer, rows, k) = stack_dims(shape)?;
    let total_rows = outer * rows;
    let per_row = k.div_ceil(MXFP8_GROUP);
    if codes.len() != total_rows * k || scales.len() != total_rows * per_row {
        return Err(format!(
            "mxfp8: {} code / {} scale bytes for {total_rows} rows of {k}",
            codes.len(),
            scales.len()
        ));
    }
    let lut: [f32; 256] = std::array::from_fn(|i| e4m3fn_to_f32(i as u8));
    let mut out = Vec::with_capacity(codes.len());
    for r in 0..total_rows {
        let srow = &scales[r * per_row..(r + 1) * per_row];
        for (c, &q) in codes[r * k..(r + 1) * k].iter().enumerate() {
            out.push(lut[q as usize] * e8m0_to_f32(srow[c / MXFP8_GROUP]));
        }
    }
    Ok(out)
}

/// Exact f32 values of an `fp8_e4m3` payload: `e4m3 * scale[r/bo][c/bi]`
/// over the tensor viewed as `[R, K]` (R = every leading axis folded into
/// the rows, so an expert stack's grids stack region-wise): the f32 grid is
/// `ceil(R/bo) x ceil(K/bi)`, row-major. A per-tensor scale is one value with
/// `block = [R, K]`; a stack of per-expert per-tensor scales is E values with
/// `block = [N, K]`.
pub fn decode_fp8(
    codes: &[u8],
    scales: &[u8],
    shape: &[u64],
    block: [u32; 2],
) -> Result<Vec<f32>, String> {
    let (outer, rows, k) = stack_dims(shape)?;
    let total_rows = outer * rows;
    let (bo, bi) = (block[0] as usize, block[1] as usize);
    if bo == 0 || bi == 0 {
        return Err(format!("fp8_e4m3: block {block:?} has a zero side"));
    }
    let (gr, gc) = (total_rows.div_ceil(bo), k.div_ceil(bi));
    if codes.len() != total_rows * k || scales.len() != gr * gc * 4 {
        return Err(format!(
            "fp8_e4m3: {} code / {} scale bytes for [{total_rows}, {k}] at block [{bo}, {bi}]",
            codes.len(),
            scales.len()
        ));
    }
    let lut: [f32; 256] = std::array::from_fn(|i| e4m3fn_to_f32(i as u8));
    let mut out = Vec::with_capacity(codes.len());
    for r in 0..total_rows {
        let row = &codes[r * k..(r + 1) * k];
        let sbase = (r / bo) * gc;
        for (c, &q) in row.iter().enumerate() {
            out.push(lut[q as usize] * f32_at(scales, sbase + c / bi));
        }
    }
    Ok(out)
}

/// The weight, scale and bias regions of an entry's payload (`data` spans
/// the entry: weights || scales || biases).
pub fn entry_regions<'a>(entry: &TensorEntry, data: &'a [u8]) -> (&'a [u8], &'a [u8], &'a [u8]) {
    let region = |off: Option<u64>, len: Option<u64>| -> &'a [u8] {
        match (off, len) {
            (Some(o), Some(l)) if (o + l) as usize <= data.len() => {
                &data[o as usize..(o + l) as usize]
            }
            _ => &[],
        }
    };
    let w_end = entry
        .scale_offset
        .map(|o| o as usize)
        .unwrap_or(data.len())
        .min(data.len());
    (
        &data[..w_end],
        region(entry.scale_offset, entry.scale_length),
        region(entry.bias_offset, entry.bias_length),
    )
}

/// The exact f32 image of an `nvfp4` / `mxfp8` / `fp8_e4m3` entry. `None`
/// for any other dtype.
pub fn decode_entry(entry: &TensorEntry, data: &[u8]) -> Option<Result<Vec<f32>, String>> {
    let (codes, scales, biases) = entry_regions(entry, data);
    let r = match entry.dtype {
        TensorDtype::Nvfp4 => decode_nvfp4(codes, scales, biases, &entry.shape),
        TensorDtype::Mxfp8 => decode_mxfp8(codes, scales, &entry.shape),
        TensorDtype::Fp8E4m3 => match entry.block {
            Some(b) => decode_fp8(codes, scales, &entry.shape, b),
            None => Err("fp8_e4m3 entry without `block`".to_string()),
        },
        _ => return None,
    };
    Some(r.map_err(|e| format!("{}: {e}", entry.name)))
}

/// A vendor tensor as `--store original` writes it: the source's codes and
/// scales (and nvfp4 global pairs) in the entry's regions, never decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredPayload {
    pub dtype: TensorDtype,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    /// nvfp4: f32 `[global, input_scale]` pairs; empty otherwise.
    pub biases: Vec<u8>,
    pub group_size: Option<u32>,
    pub scale_dtype: Option<ScaleDtype>,
    /// fp8_e4m3: `[bo, bi]`.
    pub block: Option<[u32; 2]>,
}

impl StoredPayload {
    /// The exact f32 values (`decode_entry` over this payload).
    pub fn decode(&self, shape: &[u64]) -> Result<Vec<f32>, String> {
        match self.dtype {
            TensorDtype::Nvfp4 => decode_nvfp4(&self.codes, &self.scales, &self.biases, shape),
            TensorDtype::Mxfp8 => decode_mxfp8(&self.codes, &self.scales, shape),
            TensorDtype::Fp8E4m3 => decode_fp8(
                &self.codes,
                &self.scales,
                shape,
                self.block.ok_or("fp8_e4m3 payload without a block")?,
            ),
            other => Err(format!("{other:?} is not a vendor-packed dtype")),
        }
    }

    /// Concatenate per-expert payloads (expert 0 first) into the stack's
    /// payload, region-wise: all codes, then all scales, then all pairs.
    /// Every part must share dtype, group size, scale dtype and block; an
    /// fp8 part's rows (`rows`, per expert) must be whole scale blocks, so
    /// the stacked `[E*rows, K]` grid is the per-expert grids end to end.
    pub fn stack(parts: Vec<StoredPayload>, rows: usize) -> Result<StoredPayload, String> {
        let mut it = parts.into_iter();
        let mut out = it.next().ok_or("an empty stack")?;
        for p in it {
            if (p.dtype, p.group_size, p.scale_dtype, p.block)
                != (out.dtype, out.group_size, out.scale_dtype, out.block)
            {
                return Err(format!(
                    "experts disagree on the stored layout ({:?} block {:?} vs {:?} block {:?})",
                    p.dtype, p.block, out.dtype, out.block
                ));
            }
            if p.dtype == TensorDtype::Fp8E4m3 {
                let bo = p.block.map(|b| b[0] as usize).unwrap_or(0);
                if bo == 0 || rows % bo != 0 {
                    return Err(format!(
                        "fp8 experts of {rows} rows at block {:?}: a ragged block row cannot stack",
                        p.block
                    ));
                }
            }
            out.codes.extend_from_slice(&p.codes);
            out.scales.extend_from_slice(&p.scales);
            out.biases.extend_from_slice(&p.biases);
        }
        Ok(out)
    }

    /// Reorder whole rows of codes and scales: output row `r` (within every
    /// expert of a `[.., rows, K]` stack) is input row `map[r]`. nvfp4 / mxfp8
    /// scales are per row; fp8_e4m3 rows share a block's scale, so only a
    /// permutation that keeps every row inside its block of `bo` rows is
    /// lossless (the codes move, the scales stay): a per-tensor scale (one
    /// block), or a per-head RoPE reorder whose head is a multiple of `bo`.
    pub fn permute_rows(&mut self, shape: &[u64], map: &[usize]) -> Result<(), String> {
        let (outer, rows, k) = stack_dims(shape)?;
        if map.len() != rows {
            return Err(format!("a {}-row permutation on {rows} rows", map.len()));
        }
        let (code_row, scale_row) = match self.dtype {
            TensorDtype::Nvfp4 => (k / 2, k / NVFP4_GROUP),
            TensorDtype::Mxfp8 => (k, k.div_ceil(MXFP8_GROUP)),
            TensorDtype::Fp8E4m3 => {
                let bo = self.block.map(|b| b[0] as usize).unwrap_or(0);
                if bo == 0 || map.iter().enumerate().any(|(r, &from)| r / bo != from / bo) {
                    return Err(format!(
                        "fp8 scales cover blocks of {bo} rows; a row permutation that moves a row out of \
                         its block is refused"
                    ));
                }
                (k, 0)
            }
            other => return Err(format!("{other:?} is not a vendor-packed dtype")),
        };
        permute_row_bytes(&mut self.codes, outer, rows, code_row, map);
        if scale_row > 0 {
            permute_row_bytes(&mut self.scales, outer, rows, scale_row, map);
        }
        Ok(())
    }
}

fn permute_row_bytes(bytes: &mut [u8], outer: usize, rows: usize, row: usize, map: &[usize]) {
    let src = bytes.to_vec();
    for e in 0..outer {
        let base = e * rows * row;
        for (r, &from) in map.iter().enumerate() {
            bytes[base + r * row..base + (r + 1) * row]
                .copy_from_slice(&src[base + from * row..base + (from + 1) * row]);
        }
    }
}

/// A lossless reordering of a tensor's rows (the second-to-last axis, per
/// expert of a stack) that a mapper declares and the converter applies to
/// values (dense) or to whole rows of codes and scales (original).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowPermutation {
    /// De-interleave gate/up: `out[j*F + i] = in[2i + j]`, F = rows / 2
    /// (transformers' `Interleave(dim=1)` on a stacked `[E, 2F, K]`).
    InterleaveRows,
}

impl RowPermutation {
    /// Provenance label (`TensorProvenance.transform`).
    pub fn label(self) -> &'static str {
        match self {
            RowPermutation::InterleaveRows => "interleave_rows",
        }
    }

    /// Output row `r` takes input row `map[r]`.
    pub fn map(self, rows: usize) -> Result<Vec<usize>, String> {
        match self {
            RowPermutation::InterleaveRows => {
                if rows % 2 != 0 {
                    return Err(format!("interleave_rows on an odd row count ({rows})"));
                }
                let f = rows / 2;
                let mut m = vec![0usize; rows];
                for j in 0..2 {
                    for i in 0..f {
                        m[j * f + i] = 2 * i + j;
                    }
                }
                Ok(m)
            }
        }
    }
}

/// Apply a row map to f32 values of a `[.., rows, K]` tensor.
pub fn permute_rows_f32(vals: &[f32], shape: &[u64], map: &[usize]) -> Result<Vec<f32>, String> {
    let (outer, rows, k) = stack_dims(shape)?;
    if map.len() != rows || vals.len() != outer * rows * k {
        return Err(format!(
            "a {}-row permutation on {} values of shape {shape:?}",
            map.len(),
            vals.len()
        ));
    }
    let mut out = Vec::with_capacity(vals.len());
    for e in 0..outer {
        for &from in map {
            let s = (e * rows + from) * k;
            out.extend_from_slice(&vals[s..s + k]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn element_decoders() {
        let levels: Vec<f32> = (0u8..16).map(e2m1_to_f32).collect();
        assert_eq!(
            levels,
            [
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
                -6.0
            ]
        );
        assert_eq!(e4m3fn_to_f32(0x38), 1.0);
        assert_eq!(e4m3fn_to_f32(0x7E), 448.0);
        assert_eq!(e4m3fn_to_f32(0x01), 2f32.powi(-9));
        assert!(e4m3fn_to_f32(0x7F).is_nan());
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(1), 2f32.powi(-126));
        assert_eq!(e8m0_to_f32(0), 2f32.powi(-127));
        assert_eq!(e8m0_to_f32(254), 2f32.powi(127));
        assert!(e8m0_to_f32(255).is_nan());
    }

    #[test]
    fn nvfp4_pairs_split_experts_and_order_is_block_then_global() {
        // [2, 1, 16]: expert 0 global 2.0, expert 1 global 0.1.
        let codes = vec![0x31u8; 16]; // low nibble 1 (0.5), high nibble 3 (1.5)
        let scales = vec![0x38u8, 0x40]; // 1.0, 2.0
        let mut pairs = Vec::new();
        for g in [2.0f32, 0.1] {
            pairs.extend_from_slice(&g.to_le_bytes());
            pairs.extend_from_slice(&1.0f32.to_le_bytes());
        }
        let v = decode_nvfp4(&codes, &scales, &pairs, &[2, 1, 16]).unwrap();
        assert_eq!(&v[..2], &[1.0, 3.0]);
        assert_eq!(v[16], (0.5f32 * 2.0) * 0.1);
        assert_eq!(v[17], (1.5f32 * 2.0) * 0.1);
        // No pairs: global 1.
        let v = decode_nvfp4(&codes[..8], &scales[..1], &[], &[1, 16]).unwrap();
        assert_eq!(&v[..2], &[0.5, 1.5]);
    }

    #[test]
    fn interleave_map_and_payload_permutation_agree() {
        let m = RowPermutation::InterleaveRows.map(6).unwrap();
        assert_eq!(m, [0, 2, 4, 1, 3, 5]);
        // mxfp8 [2, 6, 32]: per-row codes = row index, per-row scale = 127 + e.
        let shape = [2u64, 6, 32];
        let mut codes = Vec::new();
        let mut scales = Vec::new();
        for e in 0..2u8 {
            for r in 0..6u8 {
                codes.extend(std::iter::repeat_n(0x38 + r, 32));
                scales.push(120 + 2 * r + e);
            }
        }
        let mut p = StoredPayload {
            dtype: TensorDtype::Mxfp8,
            codes,
            scales,
            biases: vec![],
            group_size: Some(32),
            scale_dtype: Some(ScaleDtype::E8m0),
            block: None,
        };
        let dense = permute_rows_f32(&p.decode(&shape).unwrap(), &shape, &m).unwrap();
        p.permute_rows(&shape, &m).unwrap();
        assert_eq!(p.decode(&shape).unwrap(), dense);
        // fp8 refuses a row permutation.
        let mut f = StoredPayload {
            dtype: TensorDtype::Fp8E4m3,
            codes: vec![0; 6 * 4],
            scales: vec![0; 3 * 4],
            biases: vec![],
            group_size: None,
            scale_dtype: None,
            block: Some([2, 4]),
        };
        assert!(f.permute_rows(&[6, 4], &m).is_err());
    }

    #[test]
    fn fp8_grid_spans_folded_rows() {
        // [2, 2, 2] at block [4, 2]: ONE scale for the whole stack (a
        // per-tensor scale), block = [total rows, K].
        let codes = vec![0x38u8; 8];
        let v = decode_fp8(&codes, &0.5f32.to_le_bytes(), &[2, 2, 2], [4, 2]).unwrap();
        assert_eq!(v, [0.5; 8]);
        // E per-expert scales at block [N, K].
        let mut s = 0.5f32.to_le_bytes().to_vec();
        s.extend_from_slice(&2.0f32.to_le_bytes());
        let v = decode_fp8(&codes, &s, &[2, 2, 2], [2, 2]).unwrap();
        assert_eq!(v, [0.5, 0.5, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0]);
    }
}
