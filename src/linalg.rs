//! SCRAWL v1.6 VecMatrix Linear Algebra Module
//!
//! Brings numerical linear algebra from ML's Vector-Matrix-Manipulation-Program
//! (VecMatrix) into SCRAWL's tensor engine and VM:
//! - Complex numbers (`C64`) and complex matrix/vector operations
//! - Linear system solver (`solve`, LU with partial pivoting)
//! - Least squares (`lstsq`, SVD-based minimum-norm solution)
//! - Matrix inverse (`inv`) and Moore-Penrose pseudoinverse (`pinv`)
//! - Determinant (`det`), trace (`trace`), rank (`rank`), condition number (`cond`)
//! - Subspaces: `rref`, `nullspace`, `colspace`, `rowspace`
//! - Modified Gram-Schmidt orthonormalization (`gram_schmidt`)
//! - Matrix powers (`mat_pow`) and matrix functions (`mat_exp`, `mat_log`)
//!
//! Zero external runtime dependencies.
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot)

use crate::opcodes::ComplexMatrixOp;
use crate::registers::Tensor;
use crate::tensor_ops::decompose_svd;

fn svd_2d(data: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let t = Tensor::new(data.to_vec(), vec![m, n]).unwrap();
    let factors = decompose_svd(&t).unwrap();
    (factors[0].data.clone(), factors[1].data.clone(), factors[2].data.clone())
}

const DEFAULT_TOL: f64 = 1e-10;

// ═══════════════════════════════════════════════════════════════
// COMPLEX NUMBERS (C64)
// ═══════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn div(self, rhs: Self) -> Result<Self, String> {
        let denom = rhs.norm_sq();
        if denom == 0.0 {
            return Err("complex division by zero".into());
        }
        Ok(Self::new(
            (self.re * rhs.re + self.im * rhs.im) / denom,
            (self.im * rhs.re - self.re * rhs.im) / denom,
        ))
    }

    #[inline]
    pub fn inv(self) -> Result<Self, String> {
        Self::ONE.div(self)
    }

    #[inline]
    pub fn exp(self) -> Self {
        let r = self.re.exp();
        Self::new(r * self.im.cos(), r * self.im.sin())
    }

    #[inline]
    pub fn ln(self) -> Self {
        Self::new(self.abs().ln(), self.arg())
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.abs();
        let re = ((r + self.re) * 0.5).max(0.0).sqrt();
        let im = ((r - self.re) * 0.5).max(0.0).sqrt();
        Self::new(re, if self.im < 0.0 { -im } else { im })
    }
}

// ═══════════════════════════════════════════════════════════════
// INTERNAL 2D HELPERS
// ═══════════════════════════════════════════════════════════════

fn require_2d(t: &Tensor, name: &str) -> Result<(usize, usize), String> {
    if t.ndim() != 2 {
        return Err(format!("{}: expected 2D tensor, got shape {:?}", name, t.shape));
    }
    Ok((t.shape[0], t.shape[1]))
}

fn require_square(t: &Tensor, name: &str) -> Result<usize, String> {
    let (r, c) = require_2d(t, name)?;
    if r != c {
        return Err(format!("{}: expected square matrix, got {}x{}", name, r, c));
    }
    if r == 0 {
        return Err(format!("{}: empty matrix", name));
    }
    Ok(r)
}

fn eye(n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

fn matmul_raw(m: usize, n: usize, k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            if aip == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i * n + j] += aip * b[p * n + j];
            }
        }
    }
    c
}

/// LU factorization with partial pivoting: returns (lu_packed, perm, sign).
fn lu_factor(n: usize, a: &[f64]) -> Result<(Vec<f64>, Vec<usize>, f64), String> {
    let mut lu = a.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut sign = 1.0;

    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = i;
            }
        }
        if max_val < 1e-14 {
            return Err("matrix is singular".into());
        }
        if pivot_row != k {
            for j in 0..n {
                lu.swap(k * n + j, pivot_row * n + j);
            }
            perm.swap(k, pivot_row);
            sign = -sign;
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            lu[i * n + k] /= diag;
            let factor = lu[i * n + k];
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
        }
    }
    Ok((lu, perm, sign))
}

fn lu_solve_vec(n: usize, lu: &[f64], perm: &[usize], b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[perm[i]];
        for j in 0..i {
            sum -= lu[i * n + j] * y[j];
        }
        y[i] = sum;
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= lu[i * n + j] * x[j];
        }
        x[i] = sum / lu[i * n + i];
    }
    x
}

// ═══════════════════════════════════════════════════════════════
// PUBLIC LINEAR ALGEBRA OPERATIONS
// ═══════════════════════════════════════════════════════════════

/// Solve linear system A * x = b (supports 1D b [n] or 2D B [n, cols]).
pub fn linalg_solve(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    let n = require_square(a, "linalg.solve")?;
    let (lu, perm, _) = lu_factor(n, &a.data)?;

    if b.ndim() == 1 {
        if b.shape[0] != n {
            return Err(format!("linalg.solve: b length {} != {}", b.shape[0], n));
        }
        let x = lu_solve_vec(n, &lu, &perm, &b.data);
        Tensor::new(x, vec![n])
    } else if b.ndim() == 2 {
        if b.shape[0] != n {
            return Err(format!("linalg.solve: B rows {} != {}", b.shape[0], n));
        }
        let rhs_cols = b.shape[1];
        let mut out = vec![0.0; n * rhs_cols];
        for col in 0..rhs_cols {
            let rhs: Vec<f64> = (0..n).map(|r| b.data[r * rhs_cols + col]).collect();
            let sol = lu_solve_vec(n, &lu, &perm, &rhs);
            for r in 0..n {
                out[r * rhs_cols + col] = sol[r];
            }
        }
        Tensor::new(out, vec![n, rhs_cols])
    } else {
        Err(format!("linalg.solve: b must be 1D or 2D, got {:?}", b.shape))
    }
}

/// Matrix inverse A^-1 via LU with partial pivoting.
pub fn linalg_inv(a: &Tensor) -> Result<Tensor, String> {
    let n = require_square(a, "linalg.inv")?;
    let (lu, perm, _) = lu_factor(n, &a.data)?;
    let mut inv = vec![0.0; n * n];
    for col in 0..n {
        let mut e = vec![0.0; n];
        e[col] = 1.0;
        let x = lu_solve_vec(n, &lu, &perm, &e);
        for row in 0..n {
            inv[row * n + col] = x[row];
        }
    }
    Tensor::new(inv, vec![n, n])
}

/// Moore-Penrose pseudoinverse A^+ via SVD: V * Sigma^+ * U^T.
pub fn linalg_pinv(a: &Tensor) -> Result<Tensor, String> {
    let (m, n) = require_2d(a, "linalg.pinv")?;
    let (u, s, vt) = svd_2d(&a.data, m, n);
    let k = s.len();
    let max_s = s.iter().cloned().fold(0.0_f64, f64::max);
    let tol = (m.max(n) as f64) * f64::EPSILON * max_s.max(1.0) * 100.0;

    // A^+ is n x m: sum_{r=0..k, s[r]>tol} (1/s[r]) * V[:, r] * U[:, r]^T
    // Note: V[:, r] is row r of Vt: vt[r * n + i]
    let mut pinv = vec![0.0; n * m];
    for r in 0..k {
        if s[r] > tol {
            let inv_s = 1.0 / s[r];
            for i in 0..n {
                let v_ir = vt[r * n + i] * inv_s;
                for j in 0..m {
                    pinv[i * m + j] += v_ir * u[j * k + r];
                }
            }
        }
    }
    Tensor::new(pinv, vec![n, m])
}

/// Minimum-norm least squares solution to min ||A x - b||_2 via pseudoinverse.
pub fn linalg_lstsq(a: &Tensor, b: &Tensor) -> Result<Tensor, String> {
    let (m, n) = require_2d(a, "linalg.lstsq")?;
    let pinv = linalg_pinv(a)?;
    if b.ndim() == 1 {
        if b.shape[0] != m {
            return Err(format!("linalg.lstsq: b length {} != {}", b.shape[0], m));
        }
        let mut x = vec![0.0; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..m {
                sum += pinv.data[i * m + j] * b.data[j];
            }
            x[i] = sum;
        }
        Tensor::new(x, vec![n])
    } else if b.ndim() == 2 {
        if b.shape[0] != m {
            return Err(format!("linalg.lstsq: B rows {} != {}", b.shape[0], m));
        }
        let cols = b.shape[1];
        let x = matmul_raw(n, cols, m, &pinv.data, &b.data);
        Tensor::new(x, vec![n, cols])
    } else {
        Err(format!("linalg.lstsq: b must be 1D or 2D, got {:?}", b.shape))
    }
}

/// Matrix determinant via LU with partial pivoting.
pub fn linalg_det(a: &Tensor) -> Result<f64, String> {
    let n = require_square(a, "linalg.det")?;
    match lu_factor(n, &a.data) {
        Ok((lu, _, sign)) => {
            let mut prod = sign;
            for i in 0..n {
                prod *= lu[i * n + i];
            }
            Ok(prod)
        }
        Err(_) => Ok(0.0), // singular matrix has determinant 0
    }
}

/// Matrix trace (sum of main diagonal).
pub fn linalg_trace(a: &Tensor) -> Result<f64, String> {
    let n = require_square(a, "linalg.trace")?;
    let mut sum = 0.0;
    for i in 0..n {
        sum += a.data[i * n + i];
    }
    Ok(sum)
}

/// Reduced Row Echelon Form (RREF) and pivot column indices.
pub fn linalg_rref(a: &Tensor, tol: f64) -> Result<(Tensor, Vec<usize>), String> {
    let (m, n) = require_2d(a, "linalg.rref")?;
    let mut mat = a.data.clone();
    let mut pivots = Vec::new();
    let mut row = 0;

    for col in 0..n {
        if row >= m {
            break;
        }
        let mut pivot_row = row;
        let mut max_val = mat[row * n + col].abs();
        for r in (row + 1)..m {
            let v = mat[r * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val <= tol {
            continue;
        }
        if pivot_row != row {
            for c in 0..n {
                mat.swap(row * n + c, pivot_row * n + c);
            }
        }
        let piv = mat[row * n + col];
        for c in col..n {
            mat[row * n + c] /= piv;
        }
        for r in 0..m {
            if r != row {
                let factor = mat[r * n + col];
                if factor.abs() > 0.0 {
                    for c in col..n {
                        mat[r * n + c] -= factor * mat[row * n + c];
                    }
                }
            }
        }
        pivots.push(col);
        row += 1;
    }

    for v in &mut mat {
        if v.abs() <= tol {
            *v = 0.0;
        }
    }
    Ok((Tensor::new(mat, vec![m, n])?, pivots))
}

/// Numerical rank via SVD singular values.
pub fn linalg_rank(a: &Tensor, tol: f64) -> Result<usize, String> {
    let (m, n) = require_2d(a, "linalg.rank")?;
    let (_, s, _) = svd_2d(&a.data, m, n);
    let max_s = s.iter().cloned().fold(0.0_f64, f64::max);
    let thresh = tol.max((m.max(n) as f64) * f64::EPSILON * max_s);
    Ok(s.iter().filter(|&&v| v > thresh).count())
}

/// 2-norm condition number (sigma_max / sigma_min).
pub fn linalg_cond(a: &Tensor) -> Result<f64, String> {
    let (m, n) = require_2d(a, "linalg.cond")?;
    let (_, s, _) = svd_2d(&a.data, m, n);
    if s.is_empty() {
        return Ok(f64::INFINITY);
    }
    let s_max = s.iter().cloned().fold(0.0_f64, f64::max);
    let s_min = s.iter().cloned().fold(f64::INFINITY, f64::min);
    if s_min <= 1e-15 {
        Ok(f64::INFINITY)
    } else {
        Ok(s_max / s_min)
    }
}

/// Nullspace basis of A (each row of the returned tensor is a basis vector of ker(A)).
/// If the nullspace is trivial ({0}), returns a [1, n] zero tensor.
pub fn linalg_nullspace(a: &Tensor) -> Result<Tensor, String> {
    let (_, n) = require_2d(a, "linalg.nullspace")?;
    let (rref, pivots) = linalg_rref(a, DEFAULT_TOL)?;
    let free_cols: Vec<usize> = (0..n).filter(|c| !pivots.contains(c)).collect();
    if free_cols.is_empty() {
        return Tensor::new(vec![0.0; n], vec![1, n]);
    }
    let mut basis = Vec::with_capacity(free_cols.len() * n);
    for &fc in &free_cols {
        let mut vec = vec![0.0; n];
        vec[fc] = 1.0;
        for (row_idx, &pc) in pivots.iter().enumerate() {
            vec[pc] = -rref.data[row_idx * n + fc];
        }
        basis.extend_from_slice(&vec);
    }
    Tensor::new(basis, vec![free_cols.len(), n])
}

/// Column space basis of A (returns pivot columns of A as [m, rank]).
pub fn linalg_colspace(a: &Tensor) -> Result<Tensor, String> {
    let (m, n) = require_2d(a, "linalg.colspace")?;
    let (_, pivots) = linalg_rref(a, DEFAULT_TOL)?;
    if pivots.is_empty() {
        return Tensor::new(vec![0.0; m], vec![m, 1]);
    }
    let r = pivots.len();
    let mut out = vec![0.0; m * r];
    for row in 0..m {
        for (j, &pc) in pivots.iter().enumerate() {
            out[row * r + j] = a.data[row * n + pc];
        }
    }
    Tensor::new(out, vec![m, r])
}

/// Row space basis of A (non-zero rows of RREF as [rank, n]).
pub fn linalg_rowspace(a: &Tensor) -> Result<Tensor, String> {
    let (_, n) = require_2d(a, "linalg.rowspace")?;
    let (rref, pivots) = linalg_rref(a, DEFAULT_TOL)?;
    if pivots.is_empty() {
        return Tensor::new(vec![0.0; n], vec![1, n]);
    }
    let r = pivots.len();
    Tensor::new(rref.data[..r * n].to_vec(), vec![r, n])
}

/// Modified Gram-Schmidt orthonormalization of the rows of a 2D tensor.
/// Drops linearly dependent rows (norm <= 1e-10).
pub fn linalg_gram_schmidt(a: &Tensor) -> Result<Tensor, String> {
    let (m, n) = require_2d(a, "linalg.gram_schmidt")?;
    let mut ortho: Vec<Vec<f64>> = Vec::new();
    for i in 0..m {
        let mut v: Vec<f64> = a.data[i * n..(i + 1) * n].to_vec();
        for q in &ortho {
            let dot: f64 = v.iter().zip(q.iter()).map(|(x, y)| x * y).sum();
            for j in 0..n {
                v[j] -= dot * q[j];
            }
        }
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > DEFAULT_TOL {
            for x in &mut v {
                *x /= norm;
            }
            ortho.push(v);
        }
    }
    if ortho.is_empty() {
        return Tensor::new(vec![0.0; n], vec![1, n]);
    }
    let rows = ortho.len();
    let flat: Vec<f64> = ortho.into_iter().flatten().collect();
    Tensor::new(flat, vec![rows, n])
}

/// Integer matrix power A^exp (supports exp == 0 -> I and exp < 0 -> (A^-1)^|exp|).
pub fn linalg_mat_pow(a: &Tensor, exp: i64) -> Result<Tensor, String> {
    let n = require_square(a, "linalg.matpow")?;
    if exp == 0 {
        return Tensor::new(eye(n), vec![n, n]);
    }
    let (mut base, mut power) = if exp < 0 {
        let inv = linalg_inv(a)?;
        (inv.data, exp.unsigned_abs())
    } else {
        (a.data.clone(), exp as u64)
    };
    let mut result = eye(n);
    while power > 0 {
        if power & 1 == 1 {
            result = matmul_raw(n, n, n, &result, &base);
        }
        power >>= 1;
        if power > 0 {
            base = matmul_raw(n, n, n, &base, &base);
        }
    }
    Tensor::new(result, vec![n, n])
}

fn mat_inf_norm(n: usize, a: &[f64]) -> f64 {
    let mut max_sum = 0.0_f64;
    for i in 0..n {
        let s: f64 = (0..n).map(|j| a[i * n + j].abs()).sum();
        if s > max_sum {
            max_sum = s;
        }
    }
    max_sum
}

/// Matrix exponential exp(A) using scaling-and-squaring with [6/6] Padé approximant.
pub fn linalg_mat_exp(a: &Tensor) -> Result<Tensor, String> {
    let n = require_square(a, "linalg.matexp")?;
    let norm = mat_inf_norm(n, &a.data);
    let s = if norm > 0.5 {
        (norm / 0.5).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let scale = 2.0_f64.powi(-(s as i32));
    let a_s: Vec<f64> = a.data.iter().map(|&v| v * scale).collect();

    let id = eye(n);
    let a2 = matmul_raw(n, n, n, &a_s, &a_s);
    let a4 = matmul_raw(n, n, n, &a2, &a2);
    let a6 = matmul_raw(n, n, n, &a4, &a2);

    // Padé [6/6] coefficients: b_k = (12 - k)! 6! / (12! k! (6 - k)!)
    let b = [1.0, 0.5, 5.0 / 44.0, 1.0 / 66.0, 1.0 / 792.0, 1.0 / 15840.0, 1.0 / 665280.0];

    let mut u_inner = vec![0.0; n * n];
    let mut v_mat = vec![0.0; n * n];
    for i in 0..(n * n) {
        u_inner[i] = b[1] * id[i] + b[3] * a2[i] + b[5] * a4[i];
        v_mat[i] = b[0] * id[i] + b[2] * a2[i] + b[4] * a4[i] + b[6] * a6[i];
    }
    let u_mat = matmul_raw(n, n, n, &a_s, &u_inner);

    let mut num = vec![0.0; n * n];
    let mut den = vec![0.0; n * n];
    for i in 0..(n * n) {
        num[i] = v_mat[i] + u_mat[i];
        den[i] = v_mat[i] - u_mat[i];
    }
    let den_t = Tensor::new(den, vec![n, n])?;
    let num_t = Tensor::new(num, vec![n, n])?;
    let mut res = linalg_solve(&den_t, &num_t)?.data;

    for _ in 0..s {
        res = matmul_raw(n, n, n, &res, &res);
    }
    Tensor::new(res, vec![n, n])
}

/// Matrix square root via Denman-Beavers iteration (for matrices with no non-positive real eigenvalues).
fn mat_sqrt_raw(n: usize, a: &[f64]) -> Result<Vec<f64>, String> {
    let mut y = a.to_vec();
    let mut z = eye(n);
    for _ in 0..50 {
        let y_inv = linalg_inv(&Tensor::new(y.clone(), vec![n, n])?)?.data;
        let z_inv = linalg_inv(&Tensor::new(z.clone(), vec![n, n])?)?.data;
        let mut y_next = vec![0.0; n * n];
        let mut z_next = vec![0.0; n * n];
        let mut diff = 0.0_f64;
        for i in 0..(n * n) {
            y_next[i] = 0.5 * (y[i] + z_inv[i]);
            z_next[i] = 0.5 * (z[i] + y_inv[i]);
            diff = diff.max((y_next[i] - y[i]).abs());
        }
        y = y_next;
        z = z_next;
        if diff < 1e-12 {
            return Ok(y);
        }
    }
    Ok(y)
}

/// Matrix logarithm log(A) via inverse scaling-and-squaring + Mercator/Padé series around I.
pub fn linalg_mat_log(a: &Tensor) -> Result<Tensor, String> {
    let n = require_square(a, "linalg.matlog")?;
    let id = eye(n);
    let mut m = a.data.clone();
    let mut k_sq: u32 = 0;

    // Repeatedly take square roots until ||M - I||_inf < 0.25
    while k_sq < 20 {
        let mut diff = vec![0.0; n * n];
        for i in 0..(n * n) {
            diff[i] = m[i] - id[i];
        }
        if mat_inf_norm(n, &diff) < 0.25 {
            break;
        }
        m = mat_sqrt_raw(n, &m)?;
        k_sq += 1;
    }

    // Series: log(I + X) = X - X^2/2 + X^3/3 - ...
    let x: Vec<f64> = (0..(n * n)).map(|i| m[i] - id[i]).collect();
    let mut x_pow = x.clone();
    let mut acc = vec![0.0; n * n];
    for term in 1..=32 {
        let coeff = if term % 2 == 1 { 1.0 } else { -1.0 } / (term as f64);
        let mut max_term = 0.0_f64;
        for i in 0..(n * n) {
            let delta = coeff * x_pow[i];
            acc[i] += delta;
            max_term = max_term.max(delta.abs());
        }
        if max_term < 1e-14 {
            break;
        }
        x_pow = matmul_raw(n, n, n, &x_pow, &x);
    }

    let factor = 2.0_f64.powi(k_sq as i32);
    for v in &mut acc {
        *v *= factor;
    }
    Tensor::new(acc, vec![n, n])
}

// ═══════════════════════════════════════════════════════════════
// COMPLEX TENSOR OPERATIONS (last dim == 2: [..., 2] = (re, im))
// ═══════════════════════════════════════════════════════════════

fn parse_complex_flat(t: &Tensor) -> Result<(Vec<usize>, Vec<C64>), String> {
    if t.shape.last().copied() != Some(2) {
        return Err(format!(
            "linalg.complex: expected last dimension == 2 for (re, im) pairs, got {:?}",
            t.shape
        ));
    }
    let logical_shape = t.shape[..t.shape.len() - 1].to_vec();
    let count = t.data.len() / 2;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(C64::new(t.data[2 * i], t.data[2 * i + 1]));
    }
    Ok((logical_shape, out))
}

fn pack_complex(logical_shape: &[usize], vals: &[C64]) -> Result<Tensor, String> {
    let mut shape = logical_shape.to_vec();
    shape.push(2);
    let mut data = Vec::with_capacity(vals.len() * 2);
    for &c in vals {
        data.push(c.re);
        data.push(c.im);
    }
    Tensor::new(data, shape)
}

fn complex_lu_solve(n: usize, a: &[C64], b: &[C64], rhs_cols: usize) -> Result<Vec<C64>, String> {
    let mut lu = a.to_vec();
    let mut perm: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut pivot_row = k;
        let mut max_val = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > max_val {
                max_val = v;
                pivot_row = i;
            }
        }
        if max_val < 1e-14 {
            return Err("linalg.complex: singular complex matrix".into());
        }
        if pivot_row != k {
            for j in 0..n {
                lu.swap(k * n + j, pivot_row * n + j);
            }
            perm.swap(k, pivot_row);
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            lu[i * n + k] = lu[i * n + k].div(diag)?;
            let f = lu[i * n + k];
            for j in (k + 1)..n {
                lu[i * n + j] = lu[i * n + j].sub(f.mul(lu[k * n + j]));
            }
        }
    }

    let mut out = vec![C64::ZERO; n * rhs_cols];
    for col in 0..rhs_cols {
        let mut y = vec![C64::ZERO; n];
        for i in 0..n {
            let mut sum = b[perm[i] * rhs_cols + col];
            for j in 0..i {
                sum = sum.sub(lu[i * n + j].mul(y[j]));
            }
            y[i] = sum;
        }
        let mut x = vec![C64::ZERO; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum = sum.sub(lu[i * n + j].mul(x[j]));
            }
            x[i] = sum.div(lu[i * n + i])?;
        }
        for i in 0..n {
            out[i * rhs_cols + col] = x[i];
        }
    }
    Ok(out)
}

/// Complex tensor operations on `[..., 2]` (real, imag) tensors.
pub fn linalg_complex_op(
    a: &Tensor,
    b: Option<&Tensor>,
    op: ComplexMatrixOp,
) -> Result<Tensor, String> {
    let (shape_a, ca) = parse_complex_flat(a)?;
    match op {
        ComplexMatrixOp::Add => {
            let tb = b.ok_or("linalg.complex(add): missing second operand")?;
            let (shape_b, cb) = parse_complex_flat(tb)?;
            if shape_a != shape_b {
                return Err(format!("linalg.complex(add): shape mismatch {:?} vs {:?}", shape_a, shape_b));
            }
            let out: Vec<C64> = ca.iter().zip(cb.iter()).map(|(&x, &y)| x.add(y)).collect();
            pack_complex(&shape_a, &out)
        }
        ComplexMatrixOp::Sub => {
            let tb = b.ok_or("linalg.complex(sub): missing second operand")?;
            let (shape_b, cb) = parse_complex_flat(tb)?;
            if shape_a != shape_b {
                return Err(format!("linalg.complex(sub): shape mismatch {:?} vs {:?}", shape_a, shape_b));
            }
            let out: Vec<C64> = ca.iter().zip(cb.iter()).map(|(&x, &y)| x.sub(y)).collect();
            pack_complex(&shape_a, &out)
        }
        ComplexMatrixOp::Mul => {
            let tb = b.ok_or("linalg.complex(mul): missing second operand")?;
            let (shape_b, cb) = parse_complex_flat(tb)?;
            if shape_a != shape_b {
                return Err(format!("linalg.complex(mul): shape mismatch {:?} vs {:?}", shape_a, shape_b));
            }
            let out: Vec<C64> = ca.iter().zip(cb.iter()).map(|(&x, &y)| x.mul(y)).collect();
            pack_complex(&shape_a, &out)
        }
        ComplexMatrixOp::MatMul => {
            let tb = b.ok_or("linalg.complex(matmul): missing second operand")?;
            let (shape_b, cb) = parse_complex_flat(tb)?;
            if shape_a.len() != 2 || shape_b.len() != 2 || shape_a[1] != shape_b[0] {
                return Err(format!(
                    "linalg.complex(matmul): incompatible shapes {:?} and {:?}",
                    shape_a, shape_b
                ));
            }
            let (m, k, n) = (shape_a[0], shape_a[1], shape_b[1]);
            let mut out = vec![C64::ZERO; m * n];
            for i in 0..m {
                for p in 0..k {
                    for j in 0..n {
                        out[i * n + j] = out[i * n + j].add(ca[i * k + p].mul(cb[p * n + j]));
                    }
                }
            }
            pack_complex(&[m, n], &out)
        }
        ComplexMatrixOp::Conj => {
            let out: Vec<C64> = ca.iter().map(|&c| c.conj()).collect();
            pack_complex(&shape_a, &out)
        }
        ComplexMatrixOp::Abs => {
            let out: Vec<f64> = ca.iter().map(|&c| c.abs()).collect();
            let real_shape = if shape_a.is_empty() { vec![1] } else { shape_a };
            Tensor::new(out, real_shape)
        }
        ComplexMatrixOp::Inv => {
            if shape_a.len() != 2 || shape_a[0] != shape_a[1] {
                return Err(format!("linalg.complex(inv): expected square matrix, got {:?}", shape_a));
            }
            let n = shape_a[0];
            let mut id = vec![C64::ZERO; n * n];
            for i in 0..n {
                id[i * n + i] = C64::ONE;
            }
            let inv = complex_lu_solve(n, &ca, &id, n)?;
            pack_complex(&[n, n], &inv)
        }
        ComplexMatrixOp::Solve => {
            let tb = b.ok_or("linalg.complex(solve): missing RHS operand")?;
            let (shape_b, cb) = parse_complex_flat(tb)?;
            if shape_a.len() != 2 || shape_a[0] != shape_a[1] {
                return Err("linalg.complex(solve): A must be square".into());
            }
            let n = shape_a[0];
            if shape_b.len() == 1 && shape_b[0] == n {
                let x = complex_lu_solve(n, &ca, &cb, 1)?;
                pack_complex(&[n], &x)
            } else if shape_b.len() == 2 && shape_b[0] == n {
                let x = complex_lu_solve(n, &ca, &cb, shape_b[1])?;
                pack_complex(&[n, shape_b[1]], &x)
            } else {
                Err(format!("linalg.complex(solve): incompatible RHS {:?}", shape_b))
            }
        }
        ComplexMatrixOp::Exp => {
            let out: Vec<C64> = ca.iter().map(|&c| c.exp()).collect();
            pack_complex(&shape_a, &out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solve_and_inv() {
        let a = Tensor::new(vec![2.0, 1.0, 5.0, 3.0], vec![2, 2]).unwrap();
        let b = Tensor::new(vec![4.0, 11.0], vec![2]).unwrap();
        let x = linalg_solve(&a, &b).unwrap();
        assert!((x.data[0] - 1.0).abs() < 1e-10);
        assert!((x.data[1] - 2.0).abs() < 1e-10);

        let a_inv = linalg_inv(&a).unwrap();
        // det = 1, inv = [[3, -1], [-5, 2]]
        assert!((a_inv.data[0] - 3.0).abs() < 1e-10);
        assert!((a_inv.data[1] + 1.0).abs() < 1e-10);
        assert!((a_inv.data[2] + 5.0).abs() < 1e-10);
        assert!((a_inv.data[3] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_lstsq_and_pinv() {
        // Overdetermined: fit y = a*x + b to (0,1), (1,3), (2,5) -> exact slope 2, intercept 1
        let a = Tensor::new(vec![0.0, 1.0, 1.0, 1.0, 2.0, 1.0], vec![3, 2]).unwrap();
        let b = Tensor::new(vec![1.0, 3.0, 5.0], vec![3]).unwrap();
        let x = linalg_lstsq(&a, &b).unwrap();
        assert!((x.data[0] - 2.0).abs() < 1e-8);
        assert!((x.data[1] - 1.0).abs() < 1e-8);
    }

    #[test]
    fn test_subspaces_and_gram_schmidt() {
        // Rank-1 matrix [[1, 2, 3], [2, 4, 6]] -> nullspace dim 2, rank 1
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0], vec![2, 3]).unwrap();
        assert_eq!(linalg_rank(&a, DEFAULT_TOL).unwrap(), 1);
        let ns = linalg_nullspace(&a).unwrap();
        assert_eq!(ns.shape, vec![2, 3]);
        // Every nullspace basis vector v must satisfy A * v = 0
        for row in 0..2 {
            let v = &ns.data[row * 3..(row + 1) * 3];
            let dot0 = 1.0 * v[0] + 2.0 * v[1] + 3.0 * v[2];
            assert!(dot0.abs() < 1e-9);
        }

        let vecs = Tensor::new(vec![1.0, 1.0, 0.0, 1.0, 0.0, 1.0], vec![2, 3]).unwrap();
        let q = linalg_gram_schmidt(&vecs).unwrap();
        assert_eq!(q.shape, vec![2, 3]);
        let dot: f64 = (0..3).map(|j| q.data[j] * q.data[3 + j]).sum();
        assert!(dot.abs() < 1e-10);
        let n0: f64 = (0..3).map(|j| q.data[j] * q.data[j]).sum();
        assert!((n0 - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_matpow_matexp_matlog() {
        let a = Tensor::new(vec![1.0, 0.5, 0.0, 2.0], vec![2, 2]).unwrap();
        let a3 = linalg_mat_pow(&a, 3).unwrap();
        let a_inv = linalg_mat_pow(&a, -1).unwrap();
        let id = matmul_raw(2, 2, 2, &a.data, &a_inv.data);
        assert!((id[0] - 1.0).abs() < 1e-10 && id[1].abs() < 1e-10);
        assert!((a3.data[0] - 1.0).abs() < 1e-10 && (a3.data[3] - 8.0).abs() < 1e-10);

        let exp_a = linalg_mat_exp(&a).unwrap();
        let log_exp_a = linalg_mat_log(&exp_a).unwrap();
        for i in 0..4 {
            assert!(
                (log_exp_a.data[i] - a.data[i]).abs() < 1e-7,
                "log(exp(A))[{}] = {}, expected {}",
                i,
                log_exp_a.data[i],
                a.data[i]
            );
        }
    }

    #[test]
    fn test_complex_ops() {
        // (1 + 2i) * (3 + 4i) = -5 + 10i
        let a = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
        let b = Tensor::new(vec![3.0, 4.0], vec![1, 2]).unwrap();
        let prod = linalg_complex_op(&a, Some(&b), ComplexMatrixOp::Mul).unwrap();
        assert!((prod.data[0] + 5.0).abs() < 1e-10);
        assert!((prod.data[1] - 10.0).abs() < 1e-10);

        // Complex 2x2 inverse: [[1+i, 0], [0, 2]]
        let m = Tensor::new(vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0], vec![2, 2, 2]).unwrap();
        let m_inv = linalg_complex_op(&m, None, ComplexMatrixOp::Inv).unwrap();
        let eye_c = linalg_complex_op(&m, Some(&m_inv), ComplexMatrixOp::MatMul).unwrap();
        assert!((eye_c.data[0] - 1.0).abs() < 1e-10 && eye_c.data[1].abs() < 1e-10);
        assert!((eye_c.data[6] - 1.0).abs() < 1e-10 && eye_c.data[7].abs() < 1e-10);
    }
}
