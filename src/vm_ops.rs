//! SCRAWL v1.6 VM Operation Helpers
//!
//! Pure-Rust implementations for:
//! - Tensor: `T_QUANTIZE`, `T_BROADCAST`, `T_RANDOM` (deterministic SplitMix64 PRNG)
//! - Attention: `A_MASK`, `A_FOCUS`, `A_SCATTER`, `A_GATHER`, `A_CROSS`,
//!   `A_MULTI_HEAD`, `A_SPARSE`, `A_LINEAR`, `A_FLASH` (tiled online softmax),
//!   `A_WINDOW`, `A_POOL`, `A_TOPK`
//! - Identity cryptography: Shamir secret sharing over Mersenne prime `2^61 - 1`
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot)

use crate::backend::{gemm_f64, MathBackend};
use crate::identity::sha256;
use crate::registers::{DType, Tensor};

// ═══════════════════════════════════════════════════════════════
// DETERMINISTIC PRNG (SplitMix64)
// ═══════════════════════════════════════════════════════════════

pub fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn next_uniform_f64(state: &mut u64) -> f64 {
    // 53 bits of precision in [0, 1)
    ((splitmix64_next(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Generate a deterministic random tensor of `shape`.
/// `dist`: 0 = uniform [0, 1), 1 = standard normal N(0, 1), 2 = uniform [-1, 1),
/// >= 3 = reseed from `dist` and uniform [0, 1).
pub fn tensor_random(shape: Vec<usize>, dist: i64, rng_state: &mut u64) -> Result<Tensor, String> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(format!("T_RANDOM: invalid shape {:?}", shape));
    }
    let size: usize = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or("T_RANDOM: shape overflow")?;
    if size > 1_000_000 {
        return Err(format!("T_RANDOM: tensor too large ({} elements)", size));
    }
    let mut local_state;
    let st = if dist >= 3 {
        local_state = dist as u64;
        &mut local_state
    } else {
        rng_state
    };

    let mut data = Vec::with_capacity(size);
    match dist {
        1 => {
            // Box-Muller standard normal
            let mut i = 0;
            while i < size {
                let u1 = next_uniform_f64(st).max(1e-15);
                let u2 = next_uniform_f64(st);
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = 2.0 * std::f64::consts::PI * u2;
                data.push(r * theta.cos());
                i += 1;
                if i < size {
                    data.push(r * theta.sin());
                    i += 1;
                }
            }
        }
        2 => {
            for _ in 0..size {
                data.push(next_uniform_f64(st) * 2.0 - 1.0);
            }
        }
        _ => {
            for _ in 0..size {
                data.push(next_uniform_f64(st));
            }
        }
    }
    Tensor::new(data, shape)
}

// ═══════════════════════════════════════════════════════════════
// TENSOR QUANTIZE & BROADCAST
// ═══════════════════════════════════════════════════════════════

/// Quantize `src` to `bits` (1..=16). `scheme`: 0 = symmetric, 1 = asymmetric.
pub fn tensor_quantize(src: &Tensor, bits: i64, scheme: i64) -> Result<Tensor, String> {
    let bits = bits.clamp(1, 16) as u32;
    if src.data.is_empty() {
        return Ok(src.clone());
    }
    if bits == 8 && scheme == 0 {
        return Ok(src.convert_dtype(DType::Int8));
    }
    let min_v = src.data.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_v = src.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    let (scale, zp, qmin, qmax) = if scheme == 1 {
        // Asymmetric unsigned [0, 2^bits - 1]
        let qmin = 0.0;
        let qmax = ((1u64 << bits) - 1) as f64;
        let range = (max_v - min_v).max(1e-12);
        let scale = range / qmax;
        let zp = (-min_v / scale).round().clamp(qmin, qmax);
        (scale, zp, qmin, qmax)
    } else {
        // Symmetric signed [-(2^(b-1)-1), 2^(b-1)-1]
        let qmax = if bits == 1 { 1.0 } else { ((1u64 << (bits - 1)) - 1) as f64 };
        let qmin = -qmax;
        let abs_max = min_v.abs().max(max_v.abs()).max(1e-12);
        let scale = abs_max / qmax;
        (scale, 0.0, qmin, qmax)
    };

    let data: Vec<f64> = src
        .data
        .iter()
        .map(|&x| {
            let q = (x / scale + zp).round().clamp(qmin, qmax);
            (q - zp) * scale
        })
        .collect();
    let mut out = Tensor::new(data, src.shape.clone())?;
    if bits == 8 {
        out.dtype = DType::Int8;
        out.quant_scale = scale;
        out.quant_zero_point = zp as i32;
    }
    Ok(out)
}

/// NumPy-style broadcasting of `src` to `target_shape`.
pub fn tensor_broadcast(src: &Tensor, target_shape: &[usize]) -> Result<Tensor, String> {
    if target_shape.is_empty() || target_shape.contains(&0) {
        return Err(format!("T_BROADCAST: invalid target shape {:?}", target_shape));
    }
    let ndim_t = target_shape.len();
    let ndim_s = src.shape.len();
    if ndim_s > ndim_t {
        return Err(format!(
            "T_BROADCAST: cannot broadcast {:?} to lower-rank {:?}",
            src.shape, target_shape
        ));
    }

    // Pad src shape on the left with 1s
    let mut padded_s = vec![1usize; ndim_t];
    for i in 0..ndim_s {
        padded_s[ndim_t - ndim_s + i] = src.shape[i];
    }
    for i in 0..ndim_t {
        if padded_s[i] != target_shape[i] && padded_s[i] != 1 {
            return Err(format!(
                "T_BROADCAST: incompatible dim {} ({} vs {})",
                i, padded_s[i], target_shape[i]
            ));
        }
    }

    let mut src_strides = vec![0usize; ndim_t];
    let mut stride = 1usize;
    for i in (0..ndim_t).rev() {
        src_strides[i] = if padded_s[i] == 1 { 0 } else { stride };
        stride *= padded_s[i];
    }

    let total: usize = target_shape.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut coords = vec![0usize; ndim_t];
    for _ in 0..total {
        let mut src_idx = 0usize;
        for d in 0..ndim_t {
            src_idx += coords[d] * src_strides[d];
        }
        out.push(src.data[src_idx]);
        for d in (0..ndim_t).rev() {
            coords[d] += 1;
            if coords[d] < target_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Tensor::new(out, target_shape.to_vec())
}

// ═══════════════════════════════════════════════════════════════
// ATTENTION OPERATIONS (12 opcodes)
// ═══════════════════════════════════════════════════════════════

fn row_softmax(data: &mut [f64], rows: usize, cols: usize) {
    for i in 0..rows {
        let row = &mut data[i * cols..(i + 1) * cols];
        let max_v = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for x in row.iter_mut() {
            *x = (*x - max_v).exp();
            sum += *x;
        }
        if sum > 0.0 {
            for x in row.iter_mut() {
                *x /= sum;
            }
        }
    }
}

pub fn scaled_dot_product_attn(
    backend: MathBackend,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> Result<Tensor, String> {
    if q.ndim() != 2 || k.ndim() != 2 || v.ndim() != 2 {
        return Err("attention: Q, K, V must be 2D tensors".into());
    }
    if q.shape[1] != k.shape[1] || k.shape[0] != v.shape[0] {
        return Err(format!(
            "attention: incompatible shapes Q={:?}, K={:?}, V={:?}",
            q.shape, k.shape, v.shape
        ));
    }
    let (seq_q, d_k) = (q.shape[0], q.shape[1]);
    let (seq_k, d_v) = (k.shape[0], v.shape[1]);
    let scale = 1.0 / (d_k as f64).sqrt();

    let mut kt = vec![0.0; d_k * seq_k];
    for i in 0..seq_k {
        for j in 0..d_k {
            kt[j * seq_k + i] = k.data[i * d_k + j];
        }
    }
    let mut scores = vec![0.0; seq_q * seq_k];
    gemm_f64(backend, seq_q, seq_k, d_k, &q.data, &kt, &mut scores);
    for s in &mut scores {
        *s *= scale;
    }
    row_softmax(&mut scores, seq_q, seq_k);

    let mut out = vec![0.0; seq_q * d_v];
    gemm_f64(backend, seq_q, d_v, seq_k, &scores, &v.data, &mut out);
    Tensor::new(out, vec![seq_q, d_v])
}

/// A_MASK: mode 0 = causal (upper triangle -> -1e9), 1 = padding (zeros -> -1e9), 2 = off-diagonal -> -1e9.
pub fn attn_mask(src: &Tensor, mode: i64) -> Result<Tensor, String> {
    let mut data = src.data.clone();
    if src.ndim() == 2 {
        let (rows, cols) = (src.shape[0], src.shape[1]);
        for i in 0..rows {
            for j in 0..cols {
                let mask_out = match mode {
                    0 => j > i,
                    1 => data[i * cols + j] == 0.0,
                    _ => i != j,
                };
                if mask_out {
                    data[i * cols + j] = -1e9;
                }
            }
        }
    } else {
        for x in &mut data {
            if mode == 1 && *x == 0.0 {
                *x = -1e9;
            }
        }
    }
    Tensor::new(data, src.shape.clone())
}

/// A_FOCUS: amplify elements of `target` selected by `indices` (mask or integer index list) by `weight`.
pub fn attn_focus(target: &Tensor, indices: &Tensor, weight: f64) -> Result<Tensor, String> {
    let mut data = target.data.clone();
    if indices.data.len() == target.data.len() {
        for (x, &m) in data.iter_mut().zip(indices.data.iter()) {
            if m != 0.0 {
                *x *= weight;
            }
        }
    } else {
        for &idx_f in &indices.data {
            let idx = idx_f as isize;
            if idx >= 0 && (idx as usize) < data.len() {
                data[idx as usize] *= weight;
            }
        }
    }
    Tensor::new(data, target.shape.clone())
}

/// A_MULTI_HEAD: split 2D (seq, d_model) into `heads` heads, run self-attention per head, concat.
pub fn attn_multi_head(backend: MathBackend, src: &Tensor, heads: usize) -> Result<Tensor, String> {
    if src.ndim() != 2 {
        return Err(format!("A_MULTI: expected 2D tensor, got {:?}", src.shape));
    }
    let (seq, d_model) = (src.shape[0], src.shape[1]);
    if heads == 0 || d_model % heads != 0 {
        return Err(format!("A_MULTI: d_model {} not divisible by heads {}", d_model, heads));
    }
    let d_head = d_model / heads;
    let mut out = vec![0.0; seq * d_model];
    for h in 0..heads {
        let mut slice = vec![0.0; seq * d_head];
        for i in 0..seq {
            for j in 0..d_head {
                slice[i * d_head + j] = src.data[i * d_model + h * d_head + j];
            }
        }
        let head_t = Tensor::new(slice, vec![seq, d_head])?;
        let head_out = scaled_dot_product_attn(backend, &head_t, &head_t, &head_t)?;
        for i in 0..seq {
            for j in 0..d_head {
                out[i * d_model + h * d_head + j] = head_out.data[i * d_head + j];
            }
        }
    }
    Tensor::new(out, vec![seq, d_model])
}

/// A_SPARSE: keep top ceil(seq_k / 2) scores per query row, mask others to -1e9, softmax, multiply V.
pub fn attn_sparse(
    backend: MathBackend,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
) -> Result<Tensor, String> {
    if q.ndim() != 2 || k.ndim() != 2 || v.ndim() != 2 {
        return Err("A_SPARSE: Q, K, V must be 2D".into());
    }
    let (seq_q, d_k) = (q.shape[0], q.shape[1]);
    let (seq_k, d_v) = (k.shape[0], v.shape[1]);
    let scale = 1.0 / (d_k as f64).sqrt();
    let mut kt = vec![0.0; d_k * seq_k];
    for i in 0..seq_k {
        for j in 0..d_k {
            kt[j * seq_k + i] = k.data[i * d_k + j];
        }
    }
    let mut scores = vec![0.0; seq_q * seq_k];
    gemm_f64(backend, seq_q, seq_k, d_k, &q.data, &kt, &mut scores);
    let keep = (seq_k + 1) / 2;
    for i in 0..seq_q {
        let row = &mut scores[i * seq_k..(i + 1) * seq_k];
        for s in row.iter_mut() {
            *s *= scale;
        }
        let mut sorted: Vec<f64> = row.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let thresh = sorted[keep.saturating_sub(1).min(sorted.len() - 1)];
        for s in row.iter_mut() {
            if *s < thresh {
                *s = -1e9;
            }
        }
    }
    row_softmax(&mut scores, seq_q, seq_k);
    let mut out = vec![0.0; seq_q * d_v];
    gemm_f64(backend, seq_q, d_v, seq_k, &scores, &v.data, &mut out);
    Tensor::new(out, vec![seq_q, d_v])
}

/// A_LINEAR: O(N * d^2) kernelized linear attention using phi(x) = elu(x) + 1.
pub fn attn_linear(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor, String> {
    if q.ndim() != 2 || k.ndim() != 2 || v.ndim() != 2 {
        return Err("A_LINEAR: Q, K, V must be 2D".into());
    }
    let (seq_q, d_k) = (q.shape[0], q.shape[1]);
    let (seq_k, d_v) = (k.shape[0], v.shape[1]);
    let phi = |x: f64| if x >= 0.0 { x + 1.0 } else { x.exp() };

    let phi_q: Vec<f64> = q.data.iter().map(|&x| phi(x)).collect();
    let phi_k: Vec<f64> = k.data.iter().map(|&x| phi(x)).collect();

    // KV = phi(K)^T @ V  (d_k x d_v)
    let mut kv = vec![0.0; d_k * d_v];
    let mut k_sum = vec![0.0; d_k];
    for t in 0..seq_k {
        for j in 0..d_k {
            let pk = phi_k[t * d_k + j];
            k_sum[j] += pk;
            for c in 0..d_v {
                kv[j * d_v + c] += pk * v.data[t * d_v + c];
            }
        }
    }

    let mut out = vec![0.0; seq_q * d_v];
    for i in 0..seq_q {
        let mut denom = 0.0;
        for j in 0..d_k {
            denom += phi_q[i * d_k + j] * k_sum[j];
        }
        let inv_d = if denom.abs() > 1e-12 { 1.0 / denom } else { 0.0 };
        for c in 0..d_v {
            let mut num = 0.0;
            for j in 0..d_k {
                num += phi_q[i * d_k + j] * kv[j * d_v + c];
            }
            out[i * d_v + c] = num * inv_d;
        }
    }
    Tensor::new(out, vec![seq_q, d_v])
}

/// A_FLASH: tiled FlashAttention with online softmax (no full N x N matrix materialized).
pub fn attn_flash(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor, String> {
    if q.ndim() != 2 || k.ndim() != 2 || v.ndim() != 2 {
        return Err("A_FLASH: Q, K, V must be 2D".into());
    }
    let (seq_q, d_k) = (q.shape[0], q.shape[1]);
    let (seq_k, d_v) = (k.shape[0], v.shape[1]);
    let scale = 1.0 / (d_k as f64).sqrt();
    let block_c = 16usize;

    let mut out = vec![0.0; seq_q * d_v];
    for i in 0..seq_q {
        let mut m_i = f64::NEG_INFINITY;
        let mut l_i = 0.0_f64;
        let mut acc = vec![0.0; d_v];
        let q_row = &q.data[i * d_k..(i + 1) * d_k];

        let mut j_start = 0;
        while j_start < seq_k {
            let j_end = (j_start + block_c).min(seq_k);
            let mut block_scores = Vec::with_capacity(j_end - j_start);
            let mut m_block = f64::NEG_INFINITY;
            for j in j_start..j_end {
                let k_row = &k.data[j * d_k..(j + 1) * d_k];
                let dot: f64 = q_row.iter().zip(k_row.iter()).map(|(a, b)| a * b).sum();
                let s = dot * scale;
                if s > m_block {
                    m_block = s;
                }
                block_scores.push(s);
            }
            let m_new = m_i.max(m_block);
            let alpha = (m_i - m_new).exp();
            let mut l_block = 0.0;
            for a in &mut acc {
                *a *= alpha;
            }
            for (offset, &s) in block_scores.iter().enumerate() {
                let p = (s - m_new).exp();
                l_block += p;
                let v_row = &v.data[(j_start + offset) * d_v..(j_start + offset + 1) * d_v];
                for c in 0..d_v {
                    acc[c] += p * v_row[c];
                }
            }
            l_i = l_i * alpha + l_block;
            m_i = m_new;
            j_start = j_end;
        }
        if l_i > 0.0 {
            for c in 0..d_v {
                out[i * d_v + c] = acc[c] / l_i;
            }
        }
    }
    Tensor::new(out, vec![seq_q, d_v])
}

/// A_WINDOW: sliding-window self-attention where query i attends only to |i - j| <= size.
pub fn attn_window(src: &Tensor, window_size: usize) -> Result<Tensor, String> {
    if src.ndim() != 2 {
        return Err(format!("A_WINDOW: expected 2D tensor, got {:?}", src.shape));
    }
    let (seq, d) = (src.shape[0], src.shape[1]);
    let scale = 1.0 / (d as f64).sqrt();
    let mut scores = vec![-1e9_f64; seq * seq];
    for i in 0..seq {
        let lo = i.saturating_sub(window_size);
        let hi = (i + window_size + 1).min(seq);
        for j in lo..hi {
            let dot: f64 = (0..d).map(|c| src.data[i * d + c] * src.data[j * d + c]).sum();
            scores[i * seq + j] = dot * scale;
        }
    }
    row_softmax(&mut scores, seq, seq);
    let mut out = vec![0.0; seq * d];
    for i in 0..seq {
        for j in 0..seq {
            let w = scores[i * seq + j];
            if w > 0.0 {
                for c in 0..d {
                    out[i * d + c] += w * src.data[j * d + c];
                }
            }
        }
    }
    Tensor::new(out, vec![seq, d])
}

/// A_POOL: pool over axis 0. mode: 0 = mean, 1 = max, 2 = attention-weighted (softmax of L2 row norms).
pub fn attn_pool(src: &Tensor, mode: i64) -> Result<Tensor, String> {
    if src.ndim() == 1 {
        let v = match mode {
            1 => src.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            _ => src.data.iter().sum::<f64>() / (src.data.len().max(1) as f64),
        };
        return Tensor::new(vec![v], vec![1]);
    }
    if src.ndim() != 2 {
        return Err(format!("A_POOL: expected 1D or 2D tensor, got {:?}", src.shape));
    }
    let (rows, cols) = (src.shape[0], src.shape[1]);
    let mut out = vec![0.0; cols];
    match mode {
        1 => {
            for c in 0..cols {
                let mut m = f64::NEG_INFINITY;
                for r in 0..rows {
                    m = m.max(src.data[r * cols + c]);
                }
                out[c] = m;
            }
        }
        2 => {
            let mut weights: Vec<f64> = (0..rows)
                .map(|r| {
                    (0..cols)
                        .map(|c| src.data[r * cols + c].powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            row_softmax(&mut weights, 1, rows);
            for r in 0..rows {
                for c in 0..cols {
                    out[c] += weights[r] * src.data[r * cols + c];
                }
            }
        }
        _ => {
            for r in 0..rows {
                for c in 0..cols {
                    out[c] += src.data[r * cols + c];
                }
            }
            for x in &mut out {
                *x /= rows.max(1) as f64;
            }
        }
    }
    Tensor::new(out, vec![cols])
}

/// A_TOPK: select top-k largest values per row (2D) or overall (1D), sorted descending.
pub fn attn_topk(src: &Tensor, k: usize) -> Result<Tensor, String> {
    if k == 0 {
        return Err("A_TOPK: k must be >= 1".into());
    }
    if src.ndim() == 2 {
        let (rows, cols) = (src.shape[0], src.shape[1]);
        let kk = k.min(cols);
        let mut out = Vec::with_capacity(rows * kk);
        for r in 0..rows {
            let mut row: Vec<f64> = src.data[r * cols..(r + 1) * cols].to_vec();
            row.sort_by(|a, b| b.total_cmp(a));
            out.extend_from_slice(&row[..kk]);
        }
        Tensor::new(out, vec![rows, kk])
    } else {
        let kk = k.min(src.data.len());
        let mut vals = src.data.clone();
        vals.sort_by(|a, b| b.total_cmp(a));
        vals.truncate(kk);
        Tensor::new(vals, vec![kk])
    }
}

// ═══════════════════════════════════════════════════════════════
// SHAMIR SECRET SHARING OVER GF(2^61 - 1) FOR I_SPLIT
// ═══════════════════════════════════════════════════════════════

pub const SHAMIR_PRIME: u64 = (1u64 << 61) - 1;

fn mod_add(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % (SHAMIR_PRIME as u128)) as u64
}

fn mod_sub(a: u64, b: u64) -> u64 {
    ((a as u128 + SHAMIR_PRIME as u128 - (b % SHAMIR_PRIME) as u128) % (SHAMIR_PRIME as u128)) as u64
}

fn mod_mul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % (SHAMIR_PRIME as u128)) as u64
}

fn mod_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    base %= SHAMIR_PRIME;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mod_mul(acc, base);
        }
        base = mod_mul(base, base);
        exp >>= 1;
    }
    acc
}

fn mod_inv(a: u64) -> u64 {
    mod_pow(a, SHAMIR_PRIME - 2)
}

/// Deterministic Shamir secret sharing over GF(2^61 - 1).
/// Returns `n` shares `(x_i, y_i)` with `x_i = 1..=n`, recoverable from any `threshold` shares.
pub fn shamir_split(secret: u64, n: usize, threshold: usize) -> Result<Vec<(u64, u64)>, String> {
    if n == 0 || threshold == 0 || threshold > n {
        return Err(format!("I_SPLIT: invalid n={}, threshold={}", n, threshold));
    }
    let s = secret % SHAMIR_PRIME;
    let mut coeffs = Vec::with_capacity(threshold);
    coeffs.push(s);
    for k in 1..threshold {
        let mut msg = Vec::with_capacity(16);
        msg.extend_from_slice(&secret.to_le_bytes());
        msg.extend_from_slice(&(k as u64).to_le_bytes());
        let h = sha256(&msg);
        let c = u64::from_le_bytes(h[..8].try_into().unwrap()) % SHAMIR_PRIME;
        coeffs.push(c);
    }

    let mut shares = Vec::with_capacity(n);
    for i in 1..=n {
        let x = i as u64;
        let mut y = 0u64;
        let mut x_pow = 1u64;
        for &c in &coeffs {
            y = mod_add(y, mod_mul(c, x_pow));
            x_pow = mod_mul(x_pow, x);
        }
        shares.push((x, y));
    }
    Ok(shares)
}

/// Reconstruct secret from at least `threshold` Shamir shares via Lagrange interpolation at x = 0.
pub fn shamir_reconstruct(shares: &[(u64, u64)]) -> u64 {
    let mut secret = 0u64;
    for (i, &(xi, yi)) in shares.iter().enumerate() {
        let mut num = 1u64;
        let mut den = 1u64;
        for (j, &(xj, _)) in shares.iter().enumerate() {
            if i == j {
                continue;
            }
            num = mod_mul(num, mod_sub(0, xj));
            den = mod_mul(den, mod_sub(xi, xj));
        }
        let lagrange = mod_mul(num, mod_inv(den));
        secret = mod_add(secret, mod_mul(yi, lagrange));
    }
    secret
}
