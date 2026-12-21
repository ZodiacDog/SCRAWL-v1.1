//! Accelerated CPU Math Backend for SCRAWL v1.5
//!
//! Provides selectable GEMM backends underneath tensor contractions:
//! - `Naive`: straightforward triple-loop reference implementation
//! - `BlockedSimd`: cache-blocked (64x64x64) pure-Rust GEMM with runtime-dispatched
//!   AVX2+FMA 4x4 f64 microkernel on x86_64 (zero external dependencies)
//! - `Blas`: optional system CBLAS (`cblas_dgemm`) enabled via `--features blas`
//!
//! CPU-only execution: GPU dispatch is not enabled in this build.
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathBackend {
    Naive,
    BlockedSimd,
    Blas,
}

impl MathBackend {
    /// Best available backend compiled into this binary.
    pub fn default_best() -> Self {
        #[cfg(feature = "blas")]
        {
            Self::Blas
        }
        #[cfg(not(feature = "blas"))]
        {
            Self::BlockedSimd
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "naive" => Some(Self::Naive),
            "blocked" | "simd" | "blocked-simd" | "blocked_simd" => Some(Self::BlockedSimd),
            "blas" | "cblas" => Some(Self::Blas),
            _ => None,
        }
    }

    pub fn from_env() -> Option<Self> {
        std::env::var("SCRAWL_BACKEND")
            .ok()
            .and_then(|s| Self::from_name(&s))
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Naive => "naive",
            Self::BlockedSimd => "blocked-simd",
            Self::Blas => "blas",
        }
    }

    pub fn blas_compiled() -> bool {
        cfg!(feature = "blas")
    }
}

/// Human-readable description of active backend and detected CPU SIMD features.
pub fn backend_info(active: MathBackend) -> String {
    #[cfg_attr(not(any(target_arch = "x86", target_arch = "x86_64")), allow(unused_mut))]
    let mut simd: Vec<&'static str> = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            simd.push("avx2");
        }
        if std::arch::is_x86_feature_detected!("fma") {
            simd.push("fma");
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            simd.push("avx512f");
        }
    }
    let simd_str = if simd.is_empty() {
        "scalar".to_string()
    } else {
        simd.join("+")
    };
    format!(
        "active={}, cpu_simd={}, blas_feature={}, gpu=none (CPU-only)",
        active.name(),
        simd_str,
        MathBackend::blas_compiled()
    )
}

/// Row-major GEMM: C (m x n) = A (m x k) * B (k x n).
/// `c` is overwritten with the product.
pub fn gemm_f64(
    backend: MathBackend,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c.fill(0.0);
        return;
    }
    match backend {
        MathBackend::Naive => gemm_naive(m, n, k, a, b, c),
        MathBackend::BlockedSimd => gemm_blocked_simd(m, n, k, a, b, c),
        MathBackend::Blas => gemm_blas_or_fallback(m, n, k, a, b, c),
    }
}

fn gemm_naive(m: usize, n: usize, k: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}

/// Cache-blocked GEMM with AVX2+FMA 4x4 microkernel when available at runtime.
fn gemm_blocked_simd(m: usize, n: usize, k: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    c.fill(0.0);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA were checked above via is_x86_feature_detected!
            unsafe {
                gemm_blocked_avx2_fma(m, n, k, a, b, c);
            }
            return;
        }
    }

    gemm_blocked_portable(m, n, k, a, b, c);
}

fn gemm_blocked_portable(m: usize, n: usize, k: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    const BM: usize = 64;
    const BN: usize = 64;
    const BK: usize = 64;

    for ii in (0..m).step_by(BM) {
        let i_end = (ii + BM).min(m);
        for pp in (0..k).step_by(BK) {
            let p_end = (pp + BK).min(k);
            for jj in (0..n).step_by(BN) {
                let j_end = (jj + BN).min(n);
                for i in ii..i_end {
                    let c_row = &mut c[i * n..i * n + n];
                    for p in pp..p_end {
                        let a_ip = a[i * k + p];
                        let b_row = &b[p * n..p * n + n];
                        for j in jj..j_end {
                            c_row[j] += a_ip * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_blocked_avx2_fma(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
) {
    use std::arch::x86_64::*;

    const BM: usize = 64;
    const BN: usize = 64;
    const BK: usize = 64;

    for ii in (0..m).step_by(BM) {
        let i_end = (ii + BM).min(m);
        for pp in (0..k).step_by(BK) {
            let p_end = (pp + BK).min(k);
            for jj in (0..n).step_by(BN) {
                let j_end = (jj + BN).min(n);

                let mut i = ii;
                // 4-row microkernel
                while i + 4 <= i_end {
                    let mut j = jj;
                    while j + 4 <= j_end {
                        let mut c0 = _mm256_loadu_pd(c.as_ptr().add((i) * n + j));
                        let mut c1 = _mm256_loadu_pd(c.as_ptr().add((i + 1) * n + j));
                        let mut c2 = _mm256_loadu_pd(c.as_ptr().add((i + 2) * n + j));
                        let mut c3 = _mm256_loadu_pd(c.as_ptr().add((i + 3) * n + j));

                        for p in pp..p_end {
                            let bv = _mm256_loadu_pd(b.as_ptr().add(p * n + j));
                            let a0 = _mm256_broadcast_sd(a.get_unchecked(i * k + p));
                            let a1 = _mm256_broadcast_sd(a.get_unchecked((i + 1) * k + p));
                            let a2 = _mm256_broadcast_sd(a.get_unchecked((i + 2) * k + p));
                            let a3 = _mm256_broadcast_sd(a.get_unchecked((i + 3) * k + p));
                            c0 = _mm256_fmadd_pd(a0, bv, c0);
                            c1 = _mm256_fmadd_pd(a1, bv, c1);
                            c2 = _mm256_fmadd_pd(a2, bv, c2);
                            c3 = _mm256_fmadd_pd(a3, bv, c3);
                        }

                        _mm256_storeu_pd(c.as_mut_ptr().add((i) * n + j), c0);
                        _mm256_storeu_pd(c.as_mut_ptr().add((i + 1) * n + j), c1);
                        _mm256_storeu_pd(c.as_mut_ptr().add((i + 2) * n + j), c2);
                        _mm256_storeu_pd(c.as_mut_ptr().add((i + 3) * n + j), c3);
                        j += 4;
                    }
                    // Tail columns for the 4 rows
                    for r in i..i + 4 {
                        for p in pp..p_end {
                            let a_rp = *a.get_unchecked(r * k + p);
                            for col in j..j_end {
                                *c.get_unchecked_mut(r * n + col) +=
                                    a_rp * *b.get_unchecked(p * n + col);
                            }
                        }
                    }
                    i += 4;
                }

                // Tail rows
                while i < i_end {
                    let mut j = jj;
                    while j + 4 <= j_end {
                        let mut c0 = _mm256_loadu_pd(c.as_ptr().add(i * n + j));
                        for p in pp..p_end {
                            let bv = _mm256_loadu_pd(b.as_ptr().add(p * n + j));
                            let a0 = _mm256_broadcast_sd(a.get_unchecked(i * k + p));
                            c0 = _mm256_fmadd_pd(a0, bv, c0);
                        }
                        _mm256_storeu_pd(c.as_mut_ptr().add(i * n + j), c0);
                        j += 4;
                    }
                    for p in pp..p_end {
                        let a_ip = *a.get_unchecked(i * k + p);
                        for col in j..j_end {
                            *c.get_unchecked_mut(i * n + col) +=
                                a_ip * *b.get_unchecked(p * n + col);
                        }
                    }
                    i += 1;
                }
            }
        }
    }
}

#[cfg(feature = "blas")]
extern "C" {
    fn cblas_dgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}

fn gemm_blas_or_fallback(m: usize, n: usize, k: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    #[cfg(feature = "blas")]
    {
        const CBLAS_ROW_MAJOR: i32 = 101;
        const CBLAS_NO_TRANS: i32 = 111;
        unsafe {
            cblas_dgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                n as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            );
        }
    }
    #[cfg(not(feature = "blas"))]
    {
        gemm_blocked_simd(m, n, k, a, b, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backends_agree() {
        let (m, k, n) = (37, 29, 41);
        let a: Vec<f64> = (0..m * k).map(|i| ((i * 7 + 3) % 19) as f64 * 0.1 - 0.9).collect();
        let b: Vec<f64> = (0..k * n).map(|i| ((i * 11 + 5) % 23) as f64 * 0.1 - 1.1).collect();
        let mut c_naive = vec![0.0; m * n];
        let mut c_simd = vec![0.0; m * n];
        let mut c_blas = vec![0.0; m * n];

        gemm_f64(MathBackend::Naive, m, n, k, &a, &b, &mut c_naive);
        gemm_f64(MathBackend::BlockedSimd, m, n, k, &a, &b, &mut c_simd);
        gemm_f64(MathBackend::Blas, m, n, k, &a, &b, &mut c_blas);

        for i in 0..m * n {
            assert!((c_naive[i] - c_simd[i]).abs() < 1e-10, "simd mismatch at {}", i);
            assert!((c_naive[i] - c_blas[i]).abs() < 1e-10, "blas mismatch at {}", i);
        }
    }
}
