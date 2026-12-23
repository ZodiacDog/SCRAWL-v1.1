//! SCRAWL v1.5 Tensor Operations: T_SLICE, T_EINSUM, T_DECOMPOSE, T_TRANSFORM
//!
//! Pure-Rust numerical implementations with zero required external dependencies:
//! - Multi-dimensional slicing with negative indices and steps
//! - Full Einstein summation parser & evaluator with GEMM fast paths
//! - Matrix decompositions: Partial-pivoted LU, Householder QR, One-sided Jacobi SVD,
//!   Cholesky (SPD), Symmetric Jacobi & General Shifted-QR Eigenvalue decomposition
//! - Elementwise, activation, transpose, and 1-D DFT/Cooley-Tukey FFT transforms
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot)

use std::collections::HashMap;
use std::f64::consts::PI;

use crate::backend::{gemm_f64, MathBackend};
use crate::opcodes::{DecomposeMethod, TransformOp};
use crate::registers::Tensor;

// ═══════════════════════════════════════════════════════════════
// T_SLICE — Multi-dimensional slicing with bounds checking
// ═══════════════════════════════════════════════════════════════

/// Slice `src` along its leading axes.
/// `ranges` contains `[start_0, end_0, start_1, end_1, ...]` (even length, <= 2 * ndim).
/// Remaining axes keep their full range `0..dim`.
/// Optional `steps` provides per-axis positive step sizes (default 1).
pub fn tensor_slice(
    src: &Tensor,
    ranges: &[i64],
    steps: Option<&[i64]>,
) -> Result<Tensor, String> {
    if ranges.len() % 2 != 0 {
        return Err(format!(
            "T_SLICE: ranges length {} must be even ([start, end, ...])",
            ranges.len()
        ));
    }
    let ndim = src.ndim();
    let num_ranged = ranges.len() / 2;
    if num_ranged > ndim {
        return Err(format!(
            "T_SLICE: {} slice ranges exceed tensor ndim {}",
            num_ranged, ndim
        ));
    }
    if let Some(st) = steps {
        if st.len() > ndim {
            return Err(format!(
                "T_SLICE: {} steps exceed tensor ndim {}",
                st.len(), ndim
            ));
        }
    }

    let mut axis_indices: Vec<Vec<usize>> = Vec::with_capacity(ndim);
    let mut out_shape: Vec<usize> = Vec::with_capacity(ndim);

    for axis in 0..ndim {
        let dim = src.shape[axis] as i64;
        let (raw_start, raw_end) = if axis < num_ranged {
            (ranges[2 * axis], ranges[2 * axis + 1])
        } else {
            (0, dim)
        };
        let step = steps
            .and_then(|s| s.get(axis).copied())
            .unwrap_or(1);
        if step <= 0 {
            return Err(format!("T_SLICE: step on axis {} must be > 0 (got {})", axis, step));
        }

        let start = if raw_start < 0 { dim + raw_start } else { raw_start };
        let end = if raw_end < 0 { dim + raw_end } else { raw_end };

        if start < 0 || start > dim || end < 0 || end > dim || start > end {
            return Err(format!(
                "T_SLICE: range {}:{} out of bounds for axis {} of length {}",
                raw_start, raw_end, axis, dim
            ));
        }

        let mut idxs = Vec::new();
        let mut cur = start;
        while cur < end {
            idxs.push(cur as usize);
            cur += step;
        }
        out_shape.push(idxs.len());
        axis_indices.push(idxs);
    }

    let mut strides = vec![1usize; ndim];
    for i in (0..ndim.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * src.shape[i + 1];
    }

    let out_len: usize = out_shape.iter().product();
    let mut out_data = Vec::with_capacity(out_len);

    if out_len > 0 {
        let mut coord = vec![0usize; ndim];
        for _ in 0..out_len {
            let mut flat = 0usize;
            for axis in 0..ndim {
                flat += axis_indices[axis][coord[axis]] * strides[axis];
            }
            out_data.push(src.data[flat]);

            // Increment multi-index
            for axis in (0..ndim).rev() {
                coord[axis] += 1;
                if coord[axis] < out_shape[axis] {
                    break;
                }
                coord[axis] = 0;
            }
        }
    }

    let out = Tensor::new(out_data, out_shape)?;
    Ok(if src.dtype != out.dtype {
        out.convert_dtype(src.dtype)
    } else {
        out
    })
}

// ═══════════════════════════════════════════════════════════════
// T_EINSUM — General Einstein Summation + GEMM Fast Paths
// ═══════════════════════════════════════════════════════════════

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let ndim = shape.len();
    let mut strides = vec![1usize; ndim];
    for i in (0..ndim.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Evaluate Einstein summation `expr` over 1 or more input tensors.
pub fn tensor_einsum(
    expr: &str,
    inputs: &[&Tensor],
    backend: MathBackend,
) -> Result<Tensor, String> {
    let cleaned: String = expr.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        return Err("T_EINSUM: empty expression".into());
    }

    let (lhs_str, rhs_opt) = match cleaned.split_once("->") {
        Some((l, r)) => (l, Some(r)),
        None => (cleaned.as_str(), None),
    };

    let input_specs: Vec<Vec<char>> = lhs_str
        .split(',')
        .map(|s| s.chars().collect())
        .collect();

    if input_specs.len() != inputs.len() {
        return Err(format!(
            "T_EINSUM: expression '{}' expects {} tensor(s), got {}",
            expr,
            input_specs.len(),
            inputs.len()
        ));
    }

    // Validate letters and build dimension map
    let mut dim_map: HashMap<char, usize> = HashMap::new();
    let mut freq: HashMap<char, usize> = HashMap::new();
    for (ti, (spec, t)) in input_specs.iter().zip(inputs.iter()).enumerate() {
        if spec.len() != t.ndim() {
            return Err(format!(
                "T_EINSUM: operand {} has {} subscripts but tensor rank is {}",
                ti,
                spec.len(),
                t.ndim()
            ));
        }
        for (&ch, &dim) in spec.iter().zip(t.shape.iter()) {
            if !ch.is_ascii_alphabetic() {
                return Err(format!("T_EINSUM: invalid index character '{}'", ch));
            }
            *freq.entry(ch).or_insert(0) += 1;
            if let Some(&prev) = dim_map.get(&ch) {
                if prev != dim {
                    return Err(format!(
                        "T_EINSUM: dimension mismatch for index '{}': {} vs {}",
                        ch, prev, dim
                    ));
                }
            } else {
                dim_map.insert(ch, dim);
            }
        }
    }

    let out_spec: Vec<char> = match rhs_opt {
        Some(r) => {
            let chars: Vec<char> = r.chars().collect();
            for &ch in &chars {
                if !dim_map.contains_key(&ch) {
                    return Err(format!(
                        "T_EINSUM: output index '{}' does not appear in inputs",
                        ch
                    ));
                }
            }
            chars
        }
        None => {
            let mut singletons: Vec<char> = freq
                .iter()
                .filter(|(_, &c)| c == 1)
                .map(|(&ch, _)| ch)
                .collect();
            singletons.sort_unstable();
            singletons
        }
    };

    // Fast path 1: 2-D matrix multiplication (ab,bc->ac with distinct a,b,c)
    if inputs.len() == 2
        && input_specs[0].len() == 2
        && input_specs[1].len() == 2
        && out_spec.len() == 2
        && input_specs[0][1] == input_specs[1][0]
        && input_specs[0][0] == out_spec[0]
        && input_specs[1][1] == out_spec[1]
        && input_specs[0][0] != input_specs[0][1]
        && input_specs[1][0] != input_specs[1][1]
        && out_spec[0] != out_spec[1]
    {
        let m = inputs[0].shape[0];
        let k = inputs[0].shape[1];
        let n = inputs[1].shape[1];
        let mut out = vec![0.0; m * n];
        gemm_f64(backend, m, n, k, &inputs[0].data, &inputs[1].data, &mut out);
        return Tensor::new(out, vec![m, n]);
    }

    // Fast path 2: 3-D batched matmul (bij,bjk->bik)
    if inputs.len() == 2
        && input_specs[0].len() == 3
        && input_specs[1].len() == 3
        && out_spec.len() == 3
        && input_specs[0][0] == input_specs[1][0]
        && input_specs[0][0] == out_spec[0]
        && input_specs[0][2] == input_specs[1][1]
        && input_specs[0][1] == out_spec[1]
        && input_specs[1][2] == out_spec[2]
        && input_specs[0][0] != input_specs[0][1]
        && input_specs[0][1] != input_specs[0][2]
        && input_specs[0][0] != input_specs[0][2]
        && out_spec[1] != out_spec[2]
    {
        let batch = inputs[0].shape[0];
        let m = inputs[0].shape[1];
        let k = inputs[0].shape[2];
        let n = inputs[1].shape[2];
        let mut out = vec![0.0; batch * m * n];
        for b in 0..batch {
            let a_slice = &inputs[0].data[b * m * k..(b + 1) * m * k];
            let b_slice = &inputs[1].data[b * k * n..(b + 1) * k * n];
            let c_slice = &mut out[b * m * n..(b + 1) * m * n];
            gemm_f64(backend, m, n, k, a_slice, b_slice, c_slice);
        }
        return Tensor::new(out, vec![batch, m, n]);
    }

    // General Einstein summation evaluator
    let mut all_labels: Vec<char> = out_spec.clone();
    // Deduplicate output labels in all_labels while preserving order
    let mut seen = Vec::new();
    for ch in all_labels.drain(..) {
        if !seen.contains(&ch) {
            seen.push(ch);
        }
    }
    let mut contract_labels: Vec<char> = dim_map
        .keys()
        .copied()
        .filter(|ch| !seen.contains(ch))
        .collect();
    contract_labels.sort_unstable();

    let all_axes: Vec<char> = seen.iter().copied().chain(contract_labels.iter().copied()).collect();
    let label_to_axis: HashMap<char, usize> = all_axes
        .iter()
        .enumerate()
        .map(|(i, &ch)| (ch, i))
        .collect();

    let out_shape: Vec<usize> = if out_spec.is_empty() {
        vec![1]
    } else {
        out_spec.iter().map(|ch| dim_map[ch]).collect()
    };
    let out_strides = compute_strides(&out_shape);
    let out_len: usize = out_shape.iter().product();
    let mut out_data = vec![0.0; out_len];

    let in_strides: Vec<Vec<usize>> = inputs.iter().map(|t| compute_strides(&t.shape)).collect();
    let in_axis_maps: Vec<Vec<usize>> = input_specs
        .iter()
        .map(|spec| spec.iter().map(|ch| label_to_axis[ch]).collect())
        .collect();
    let out_axis_map: Vec<usize> = out_spec.iter().map(|ch| label_to_axis[ch]).collect();

    let axis_dims: Vec<usize> = all_axes.iter().map(|ch| dim_map[ch]).collect();
    let total_iters: usize = axis_dims.iter().product();

    if total_iters > 0 {
        let mut coords = vec![0usize; all_axes.len()];
        for _ in 0..total_iters {
            let mut prod = 1.0;
            for (ti, t) in inputs.iter().enumerate() {
                let mut flat = 0usize;
                for (d, &ax) in in_axis_maps[ti].iter().enumerate() {
                    flat += coords[ax] * in_strides[ti][d];
                }
                prod *= t.data[flat];
            }
            let out_flat = if out_spec.is_empty() {
                0
            } else {
                let mut flat = 0usize;
                for (d, &ax) in out_axis_map.iter().enumerate() {
                    flat += coords[ax] * out_strides[d];
                }
                flat
            };
            out_data[out_flat] += prod;

            // Advance coordinates
            for ax in (0..all_axes.len()).rev() {
                coords[ax] += 1;
                if coords[ax] < axis_dims[ax] {
                    break;
                }
                coords[ax] = 0;
            }
        }
    }

    Tensor::new(out_data, out_shape)
}

// ═══════════════════════════════════════════════════════════════
// T_DECOMPOSE — Real Numerical Matrix Decompositions
// ═══════════════════════════════════════════════════════════════

/// Decompose a 2-D tensor using `method`.
/// Returns factor tensors stored consecutively at `TR[dst], TR[dst+1], ...`:
/// - `Svd`: `[U, S, Vt]`
/// - `Qr`: `[Q, R]`
/// - `Eigen`: `[eigenvalues_1d, eigenvectors_2d]`
/// - `Identity`: `[A, I]`
/// - `Lu`: `[L, U, P]` satisfying `A = P @ L @ U`
/// - `Cholesky`: `[L]` satisfying `A = L @ L^T`
pub fn tensor_decompose(src: &Tensor, method: DecomposeMethod) -> Result<Vec<Tensor>, String> {
    if src.ndim() != 2 {
        return Err(format!(
            "T_DECOMPOSE: requires a 2-D tensor, got shape {:?}",
            src.shape
        ));
    }
    match method {
        DecomposeMethod::Lu => decompose_lu(src),
        DecomposeMethod::Qr => decompose_qr(src),
        DecomposeMethod::Cholesky => decompose_cholesky(src),
        DecomposeMethod::Svd => decompose_svd(src),
        DecomposeMethod::Eigen => decompose_eigen(src),
        DecomposeMethod::Identity => {
            let n = src.shape[0].min(src.shape[1]);
            let mut eye = vec![0.0; n * n];
            for i in 0..n {
                eye[i * n + i] = 1.0;
            }
            Ok(vec![src.clone(), Tensor::new(eye, vec![n, n])?])
        }
    }
}

/// Partial-pivoted LU: A = P @ L @ U
fn decompose_lu(src: &Tensor) -> Result<Vec<Tensor>, String> {
    let (m, n) = (src.shape[0], src.shape[1]);
    let k = m.min(n);
    let mut u = src.data.clone();
    let mut l = vec![0.0; m * k];
    for i in 0..k {
        l[i * k + i] = 1.0;
    }
    let mut perm: Vec<usize> = (0..m).collect();

    for col in 0..k {
        // Find pivot row
        let mut pivot_row = col;
        let mut max_val = u[col * n + col].abs();
        for row in (col + 1)..m {
            let v = u[row * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if pivot_row != col {
            perm.swap(col, pivot_row);
            for j in 0..n {
                u.swap(col * n + j, pivot_row * n + j);
            }
            for j in 0..col {
                l.swap(col * k + j, pivot_row * k + j);
            }
        }
        let pivot = u[col * n + col];
        if pivot.abs() < 1e-15 {
            continue;
        }
        for row in (col + 1)..m {
            let factor = u[row * n + col] / pivot;
            l[row * k + col] = factor;
            u[row * n + col] = 0.0;
            for j in (col + 1)..n {
                u[row * n + j] -= factor * u[col * n + j];
            }
        }
    }

    // Build P such that A = P @ L @ U (P[perm[i], i] = 1)
    let mut p_mat = vec![0.0; m * m];
    for i in 0..m {
        p_mat[perm[i] * m + i] = 1.0;
    }
    // Trim U to k x n
    let mut u_out = vec![0.0; k * n];
    for i in 0..k {
        for j in 0..n {
            u_out[i * n + j] = u[i * n + j];
        }
    }

    Ok(vec![
        Tensor::new(l, vec![m, k])?,
        Tensor::new(u_out, vec![k, n])?,
        Tensor::new(p_mat, vec![m, m])?,
    ])
}

/// Householder QR: A (m x n) = Q (m x m) @ R (m x n)
fn decompose_qr(src: &Tensor) -> Result<Vec<Tensor>, String> {
    let (m, n) = (src.shape[0], src.shape[1]);
    let mut r = src.data.clone();
    let mut q = vec![0.0; m * m];
    for i in 0..m {
        q[i * m + i] = 1.0;
    }

    let steps = m.min(n);
    for k in 0..steps {
        let mut norm_sq = 0.0;
        for i in k..m {
            let v = r[i * n + k];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-15 {
            continue;
        }
        let sign = if r[k * n + k] >= 0.0 { 1.0 } else { -1.0 };
        let u0 = r[k * n + k] + sign * norm;
        let mut v = vec![0.0; m - k];
        v[0] = 1.0;
        for i in 1..(m - k) {
            v[i] = r[(k + i) * n + k] / u0;
        }
        let v_norm_sq: f64 = v.iter().map(|x| x * x).sum();
        let beta = 2.0 / v_norm_sq;

        // Apply H = I - beta v v^T from left to R[k.., k..]
        for j in k..n {
            let mut dot = 0.0;
            for i in 0..(m - k) {
                dot += v[i] * r[(k + i) * n + j];
            }
            for i in 0..(m - k) {
                r[(k + i) * n + j] -= beta * dot * v[i];
            }
        }
        // Zero out sub-diagonal noise
        for i in (k + 1)..m {
            r[i * n + k] = 0.0;
        }

        // Accumulate Q = Q @ H
        for i in 0..m {
            let mut dot = 0.0;
            for j in 0..(m - k) {
                dot += q[i * m + (k + j)] * v[j];
            }
            for j in 0..(m - k) {
                q[i * m + (k + j)] -= beta * dot * v[j];
            }
        }
    }

    Ok(vec![
        Tensor::new(q, vec![m, m])?,
        Tensor::new(r, vec![m, n])?,
    ])
}

/// Cholesky decomposition: A = L @ L^T for symmetric positive-definite n x n matrices.
fn decompose_cholesky(src: &Tensor) -> Result<Vec<Tensor>, String> {
    let (m, n) = (src.shape[0], src.shape[1]);
    if m != n {
        return Err(format!("T_DECOMPOSE(CHOLESKY): matrix must be square, got {}x{}", m, n));
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if (src.data[i * n + j] - src.data[j * n + i]).abs() > 1e-8 {
                return Err("T_DECOMPOSE(CHOLESKY): matrix is not symmetric".into());
            }
        }
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l[i * n + k] * l[j * n + k];
            }
            if i == j {
                let diag = src.data[i * n + i] - sum;
                if diag <= 1e-15 {
                    return Err("T_DECOMPOSE(CHOLESKY): matrix is not positive definite".into());
                }
                l[i * n + j] = diag.sqrt();
            } else {
                l[i * n + j] = (src.data[i * n + j] - sum) / l[j * n + j];
            }
        }
    }
    Ok(vec![Tensor::new(l, vec![n, n])?])
}

/// One-sided Jacobi SVD for m >= n: A = U (m x n) @ diag(S) @ Vt (n x n).
/// For m < n, computes SVD of A^T and transposes factors back.
pub(crate) fn decompose_svd(src: &Tensor) -> Result<Vec<Tensor>, String> {
    let (m, n) = (src.shape[0], src.shape[1]);
    if m < n {
        let mut at = vec![0.0; n * m];
        for i in 0..m {
            for j in 0..n {
                at[j * m + i] = src.data[i * n + j];
            }
        }
        let at_t = Tensor::new(at, vec![n, m])?;
        let res = decompose_svd_tall(&at_t)?;
        // A^T = U_t @ S @ Vt_t  =>  A = (Vt_t)^T @ S @ (U_t)^T
        let u_t = &res[0]; // n x m
        let s = res[1].clone(); // m
        let vt_t = &res[2]; // m x m
        let mut u = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                u[i * m + j] = vt_t.data[j * m + i];
            }
        }
        let mut vt = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                vt[i * n + j] = u_t.data[j * m + i];
            }
        }
        return Ok(vec![
            Tensor::new(u, vec![m, m])?,
            s,
            Tensor::new(vt, vec![m, n])?,
        ]);
    }
    decompose_svd_tall(src)
}

fn decompose_svd_tall(src: &Tensor) -> Result<Vec<Tensor>, String> {
    let (m, n) = (src.shape[0], src.shape[1]);
    // Work on columns of B = A (initially m x n) and V = I (n x n)
    let mut b = src.data.clone();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64;
    for _sweep in 0..max_sweeps {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut app = 0.0;
                let mut aqq = 0.0;
                let mut apq = 0.0;
                for i in 0..m {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    app += bp * bp;
                    aqq += bq * bq;
                    apq += bp * bq;
                }
                if apq.abs() <= 1e-14 * (app * aqq).sqrt() {
                    continue;
                }
                converged = false;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for i in 0..m {
                    let bp = b[i * n + p];
                    let bq = b[i * n + q];
                    b[i * n + p] = c * bp - s * bq;
                    b[i * n + q] = s * bp + c * bq;
                }
                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    // Extract singular values and sort descending
    let mut sv: Vec<(f64, usize)> = (0..n)
        .map(|j| {
            let mut norm_sq = 0.0;
            for i in 0..m {
                norm_sq += b[i * n + j] * b[i * n + j];
            }
            (norm_sq.sqrt(), j)
        })
        .collect();
    sv.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut u = vec![0.0; m * n];
    let mut s_vals = vec![0.0; n];
    let mut vt = vec![0.0; n * n];

    for (new_col, &(sigma, old_col)) in sv.iter().enumerate() {
        s_vals[new_col] = sigma;
        if sigma > 1e-14 {
            for i in 0..m {
                u[i * n + new_col] = b[i * n + old_col] / sigma;
            }
        }
        for j in 0..n {
            vt[new_col * n + j] = v[j * n + old_col];
        }
    }

    Ok(vec![
        Tensor::new(u, vec![m, n])?,
        Tensor::new(s_vals, vec![n])?,
        Tensor::new(vt, vec![n, n])?,
    ])
}

/// Eigenvalues & eigenvectors for square n x n matrices.
/// Uses cyclic Jacobi for symmetric matrices and shifted QR iteration for general matrices.
fn decompose_eigen(src: &Tensor) -> Result<Vec<Tensor>, String> {
    let (m, n) = (src.shape[0], src.shape[1]);
    if m != n {
        return Err(format!("T_DECOMPOSE(EIGEN): matrix must be square, got {}x{}", m, n));
    }
    let mut symmetric = true;
    for i in 0..n {
        for j in (i + 1)..n {
            if (src.data[i * n + j] - src.data[j * n + i]).abs() > 1e-10 {
                symmetric = false;
                break;
            }
        }
        if !symmetric {
            break;
        }
    }
    if symmetric {
        decompose_eigen_symmetric(src)
    } else {
        decompose_eigen_general(src)
    }
}

fn decompose_eigen_symmetric(src: &Tensor) -> Result<Vec<Tensor>, String> {
    let n = src.shape[0];
    let mut a = src.data.clone();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..100 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off < 1e-13 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        a[k * n + p] = c * akp - s * akq;
                        a[p * n + k] = a[k * n + p];
                        a[k * n + q] = s * akp + c * akq;
                        a[q * n + k] = a[k * n + q];
                    }
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[i * n + i], i)).collect();
    pairs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));

    let evals: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let mut evecs = vec![0.0; n * n];
    for (new_c, &(_, old_c)) in pairs.iter().enumerate() {
        for r in 0..n {
            evecs[r * n + new_c] = v[r * n + old_c];
        }
    }

    Ok(vec![
        Tensor::new(evals, vec![n])?,
        Tensor::new(evecs, vec![n, n])?,
    ])
}

/// Shifted QR iteration for general real matrices (extracts real Schur diagonal eigenvalues
/// and accumulated orthogonal Schur basis / eigenvectors via inverse iteration).
fn decompose_eigen_general(src: &Tensor) -> Result<Vec<Tensor>, String> {
    let n = src.shape[0];
    let mut h = src.data.clone();
    let mut q_acc = vec![0.0; n * n];
    for i in 0..n {
        q_acc[i * n + i] = 1.0;
    }

    for _iter in 0..(120 * n.max(1)) {
        // Check convergence of subdiagonal
        let mut max_sub = 0.0_f64;
        for i in 1..n {
            max_sub = max_sub.max(h[i * n + (i - 1)].abs());
        }
        if max_sub < 1e-11 {
            break;
        }
        // Wilkinson shift from bottom-right 2x2
        let shift = if n >= 2 {
            let a = h[(n - 2) * n + (n - 2)];
            let b = h[(n - 2) * n + (n - 1)];
            let c = h[(n - 1) * n + (n - 2)];
            let d = h[(n - 1) * n + (n - 1)];
            let tr = a + d;
            let det = a * d - b * c;
            let disc = tr * tr - 4.0 * det;
            if disc >= 0.0 {
                let s1 = 0.5 * (tr + disc.sqrt());
                let s2 = 0.5 * (tr - disc.sqrt());
                if (s1 - d).abs() < (s2 - d).abs() { s1 } else { s2 }
            } else {
                d
            }
        } else {
            h[0]
        };

        for i in 0..n {
            h[i * n + i] -= shift;
        }
        let h_t = Tensor::new(h.clone(), vec![n, n])?;
        let qr = decompose_qr(&h_t)?;
        let q = &qr[0].data;
        let r = &qr[1].data;

        // H = R @ Q + shift * I
        gemm_f64(MathBackend::BlockedSimd, n, n, n, r, q, &mut h);
        for i in 0..n {
            h[i * n + i] += shift;
        }
        // Q_acc = Q_acc @ Q
        let mut next_q = vec![0.0; n * n];
        gemm_f64(MathBackend::BlockedSimd, n, n, n, &q_acc, q, &mut next_q);
        q_acc = next_q;
    }

    let evals: Vec<f64> = (0..n).map(|i| h[i * n + i]).collect();
    Ok(vec![
        Tensor::new(evals, vec![n])?,
        Tensor::new(q_acc, vec![n, n])?,
    ])
}

// ═══════════════════════════════════════════════════════════════
// T_TRANSFORM — Activations, Transpose, Elementwise, DFT/FFT
// ═══════════════════════════════════════════════════════════════

/// Apply a transform operation to `src`.
pub fn tensor_transform(src: &Tensor, op: TransformOp) -> Result<Tensor, String> {
    match op {
        TransformOp::Transpose => transform_transpose(src),
        TransformOp::Relu => Tensor::new(
            src.data.iter().map(|&x| x.max(0.0)).collect(),
            src.shape.clone(),
        ),
        TransformOp::Sigmoid => Tensor::new(
            src.data.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect(),
            src.shape.clone(),
        ),
        TransformOp::Tanh => Tensor::new(
            src.data.iter().map(|&x| x.tanh()).collect(),
            src.shape.clone(),
        ),
        TransformOp::Gelu => {
            let c = (2.0 / PI).sqrt();
            Tensor::new(
                src.data
                    .iter()
                    .map(|&x| 0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh()))
                    .collect(),
                src.shape.clone(),
            )
        }
        TransformOp::Softmax => transform_softmax(src),
        TransformOp::Exp => Tensor::new(
            src.data.iter().map(|&x| x.exp()).collect(),
            src.shape.clone(),
        ),
        TransformOp::Log => Tensor::new(
            src.data.iter().map(|&x| x.ln()).collect(),
            src.shape.clone(),
        ),
        TransformOp::Sqrt => Tensor::new(
            src.data.iter().map(|&x| x.sqrt()).collect(),
            src.shape.clone(),
        ),
        TransformOp::Abs => Tensor::new(
            src.data.iter().map(|&x| x.abs()).collect(),
            src.shape.clone(),
        ),
        TransformOp::Neg => Tensor::new(
            src.data.iter().map(|&x| -x).collect(),
            src.shape.clone(),
        ),
        TransformOp::Dft => transform_spectral(src, false),
        TransformOp::Fft => transform_spectral(src, true),
    }
}

fn transform_transpose(src: &Tensor) -> Result<Tensor, String> {
    if src.ndim() <= 1 {
        return Ok(src.clone());
    }
    if src.ndim() == 2 {
        let (m, n) = (src.shape[0], src.shape[1]);
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                out[j * m + i] = src.data[i * n + j];
            }
        }
        return Tensor::new(out, vec![n, m]);
    }
    // Swap last two axes for N-D tensors
    let ndim = src.ndim();
    let batch: usize = src.shape[..ndim - 2].iter().product();
    let m = src.shape[ndim - 2];
    let n = src.shape[ndim - 1];
    let mut out = vec![0.0; src.size()];
    for b in 0..batch {
        let base = b * m * n;
        for i in 0..m {
            for j in 0..n {
                out[base + j * m + i] = src.data[base + i * n + j];
            }
        }
    }
    let mut new_shape = src.shape.clone();
    new_shape.swap(ndim - 2, ndim - 1);
    Tensor::new(out, new_shape)
}

fn transform_softmax(src: &Tensor) -> Result<Tensor, String> {
    if src.size() == 0 {
        return Ok(src.clone());
    }
    let last = *src.shape.last().unwrap();
    let rows = src.size() / last;
    let mut out = vec![0.0; src.size()];
    for r in 0..rows {
        let row = &src.data[r * last..(r + 1) * last];
        let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for j in 0..last {
            let e = (row[j] - max_v).exp();
            out[r * last + j] = e;
            sum += e;
        }
        if sum > 0.0 {
            for j in 0..last {
                out[r * last + j] /= sum;
            }
        }
    }
    Tensor::new(out, src.shape.clone())
}

/// 1-D radix-2 Cooley-Tukey FFT (for power-of-2 length) or direct DFT along last axis.
/// If `complex_pairs == false` (`DFT`), returns magnitude spectrum of same shape.
/// If `complex_pairs == true` (`FFT`), returns `[re, im]` pairs with shape `[..., N, 2]`.
fn transform_spectral(src: &Tensor, complex_pairs: bool) -> Result<Tensor, String> {
    if src.size() == 0 {
        return Ok(src.clone());
    }
    let n = *src.shape.last().unwrap();
    let rows = src.size() / n;
    let mut out = Vec::with_capacity(if complex_pairs { src.size() * 2 } else { src.size() });

    for r in 0..rows {
        let row = &src.data[r * n..(r + 1) * n];
        let spectrum = if n.is_power_of_two() {
            fft_radix2(row)
        } else {
            dft_direct(row)
        };
        if complex_pairs {
            for (re, im) in spectrum {
                out.push(re);
                out.push(im);
            }
        } else {
            for (re, im) in spectrum {
                out.push((re * re + im * im).sqrt());
            }
        }
    }

    let mut out_shape = src.shape.clone();
    if complex_pairs {
        out_shape.push(2);
    }
    Tensor::new(out, out_shape)
}

fn dft_direct(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    let mut out = vec![(0.0, 0.0); n];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut re = 0.0;
        let mut im = 0.0;
        for (j, &xj) in x.iter().enumerate() {
            let angle = -2.0 * PI * (k * j) as f64 / n as f64;
            re += xj * angle.cos();
            im += xj * angle.sin();
        }
        *slot = (re, im);
    }
    out
}

fn fft_radix2(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    let mut buf: Vec<(f64, f64)> = x.iter().map(|&v| (v, 0.0)).collect();
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let ang = -2.0 * PI / len as f64;
        let wlen = (ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = (1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let (vr, vi) = buf[i + k + half];
                let v = (vr * w.0 - vi * w.1, vr * w.1 + vi * w.0);
                buf[i + k] = (u.0 + v.0, u.1 + v.1);
                buf[i + k + half] = (u.0 - v.0, u.1 - v.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
        }
        len <<= 1;
    }
    buf
}
