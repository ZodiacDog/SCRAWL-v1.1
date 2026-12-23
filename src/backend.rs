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
    Gpu,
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
            "gpu" | "opencl" => Some(Self::Gpu),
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
            Self::Gpu => "gpu",
        }
    }

    pub fn blas_compiled() -> bool {
        cfg!(feature = "blas")
    }

    pub fn gpu_compiled() -> bool {
        cfg!(feature = "gpu")
    }

    /// True if the optional `gpu` feature is compiled AND a usable GPU device is detected at runtime.
    pub fn gpu_available() -> bool {
        gpu_runtime::is_available()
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
        "active={}, cpu_simd={}, blas_feature={}, gpu_feature={}, gpu_available={}",
        active.name(),
        simd_str,
        MathBackend::blas_compiled(),
        MathBackend::gpu_compiled(),
        MathBackend::gpu_available()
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
        MathBackend::Gpu => gemm_gpu_or_fallback(m, n, k, a, b, c),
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

fn gemm_gpu_or_fallback(m: usize, n: usize, k: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    if gpu_runtime::try_gemm_f64(m, n, k, a, b, c) {
        return;
    }
    // Clean fallback to CPU SIMD backend when no GPU runtime/device is present.
    gemm_blocked_simd(m, n, k, a, b, c);
}

#[cfg(feature = "gpu")]
mod gpu_runtime {
    use std::ffi::{c_char, c_int, c_uint, c_void, CString};
    use std::sync::OnceLock;

    const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
    const CL_MEM_READ_ONLY: u64 = 1 << 2;
    const CL_MEM_WRITE_ONLY: u64 = 1 << 1;
    const CL_MEM_COPY_HOST_PTR: u64 = 1 << 5;
    const CL_TRUE: c_uint = 1;
    const RTLD_LAZY: c_int = 1;

    const GEMM_KERNEL_SRC: &str = r#"
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void gemm_f64(
    const int M, const int N, const int K,
    __global const double* A,
    __global const double* B,
    __global double* C
) {
    int row = get_global_id(0);
    int col = get_global_id(1);
    if (row < M && col < N) {
        double acc = 0.0;
        for (int p = 0; p < K; ++p) {
            acc += A[row * K + p] * B[p * N + col];
        }
        C[row * N + col] = acc;
    }
}
"#;

    #[cfg(unix)]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    type ClGetPlatformIDs = unsafe extern "C" fn(c_uint, *mut *mut c_void, *mut c_uint) -> c_int;
    type ClGetDeviceIDs = unsafe extern "C" fn(*mut c_void, u64, c_uint, *mut *mut c_void, *mut c_uint) -> c_int;
    type ClCreateContext = unsafe extern "C" fn(*const isize, c_uint, *const *mut c_void, *const c_void, *mut c_void, *mut c_int) -> *mut c_void;
    type ClCreateCommandQueue = unsafe extern "C" fn(*mut c_void, *mut c_void, u64, *mut c_int) -> *mut c_void;
    type ClCreateProgramWithSource = unsafe extern "C" fn(*mut c_void, c_uint, *const *const c_char, *const usize, *mut c_int) -> *mut c_void;
    type ClBuildProgram = unsafe extern "C" fn(*mut c_void, c_uint, *const *mut c_void, *const c_char, *const c_void, *mut c_void) -> c_int;
    type ClCreateKernel = unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_int) -> *mut c_void;
    type ClCreateBuffer = unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void, *mut c_int) -> *mut c_void;
    type ClSetKernelArg = unsafe extern "C" fn(*mut c_void, c_uint, usize, *const c_void) -> c_int;
    type ClEnqueueNDRangeKernel = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint, *const usize, *const usize, *const usize, c_uint, *const *mut c_void, *mut *mut c_void) -> c_int;
    type ClEnqueueReadBuffer = unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint, usize, usize, *mut c_void, c_uint, *const *mut c_void, *mut *mut c_void) -> c_int;
    type ClReleaseMemObject = unsafe extern "C" fn(*mut c_void) -> c_int;

    struct OpenClState {
        context: *mut c_void,
        queue: *mut c_void,
        kernel: *mut c_void,
        create_buffer: ClCreateBuffer,
        set_kernel_arg: ClSetKernelArg,
        enqueue_ndrange: ClEnqueueNDRangeKernel,
        enqueue_read: ClEnqueueReadBuffer,
        release_mem: ClReleaseMemObject,
    }

    unsafe impl Send for OpenClState {}
    unsafe impl Sync for OpenClState {}

    static OPENCL: OnceLock<Option<OpenClState>> = OnceLock::new();

    #[cfg(unix)]
    unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
        let cname = CString::new(name).ok()?;
        let ptr = dlsym(handle, cname.as_ptr());
        if ptr.is_null() {
            None
        } else {
            Some(std::mem::transmute_copy(&ptr))
        }
    }

    #[cfg(unix)]
    fn init_opencl() -> Option<OpenClState> {
        let candidates = ["libOpenCL.so.1", "libOpenCL.so", "OpenCL.framework/OpenCL"];
        let mut handle = std::ptr::null_mut();
        for name in candidates {
            if let Ok(cname) = CString::new(name) {
                let h = unsafe { dlopen(cname.as_ptr(), RTLD_LAZY) };
                if !h.is_null() {
                    handle = h;
                    break;
                }
            }
        }
        if handle.is_null() {
            return None;
        }
        unsafe {
            let get_platforms: ClGetPlatformIDs = load_sym(handle, "clGetPlatformIDs")?;
            let get_devices: ClGetDeviceIDs = load_sym(handle, "clGetDeviceIDs")?;
            let create_context: ClCreateContext = load_sym(handle, "clCreateContext")?;
            let create_queue: ClCreateCommandQueue = load_sym(handle, "clCreateCommandQueue")?;
            let create_program: ClCreateProgramWithSource = load_sym(handle, "clCreateProgramWithSource")?;
            let build_program: ClBuildProgram = load_sym(handle, "clBuildProgram")?;
            let create_kernel: ClCreateKernel = load_sym(handle, "clCreateKernel")?;
            let create_buffer: ClCreateBuffer = load_sym(handle, "clCreateBuffer")?;
            let set_kernel_arg: ClSetKernelArg = load_sym(handle, "clSetKernelArg")?;
            let enqueue_ndrange: ClEnqueueNDRangeKernel = load_sym(handle, "clEnqueueNDRangeKernel")?;
            let enqueue_read: ClEnqueueReadBuffer = load_sym(handle, "clEnqueueReadBuffer")?;
            let release_mem: ClReleaseMemObject = load_sym(handle, "clReleaseMemObject")?;

            let mut num_platforms: c_uint = 0;
            if get_platforms(0, std::ptr::null_mut(), &mut num_platforms) != 0 || num_platforms == 0 {
                return None;
            }
            let mut platforms = vec![std::ptr::null_mut(); num_platforms as usize];
            if get_platforms(num_platforms, platforms.as_mut_ptr(), std::ptr::null_mut()) != 0 {
                return None;
            }

            let mut device = std::ptr::null_mut();
            for plat in platforms {
                let mut num_dev: c_uint = 0;
                if get_devices(plat, CL_DEVICE_TYPE_GPU, 1, &mut device, &mut num_dev) == 0 && num_dev > 0 {
                    break;
                }
            }
            if device.is_null() {
                return None;
            }

            let mut err: c_int = 0;
            let context = create_context(std::ptr::null(), 1, &device, std::ptr::null(), std::ptr::null_mut(), &mut err);
            if err != 0 || context.is_null() {
                return None;
            }
            let queue = create_queue(context, device, 0, &mut err);
            if err != 0 || queue.is_null() {
                return None;
            }
            let src = CString::new(GEMM_KERNEL_SRC).ok()?;
            let src_ptr = src.as_ptr();
            let src_len = GEMM_KERNEL_SRC.len();
            let program = create_program(context, 1, &src_ptr, &src_len, &mut err);
            if err != 0 || program.is_null() {
                return None;
            }
            if build_program(program, 1, &device, std::ptr::null(), std::ptr::null(), std::ptr::null_mut()) != 0 {
                return None;
            }
            let kname = CString::new("gemm_f64").ok()?;
            let kernel = create_kernel(program, kname.as_ptr(), &mut err);
            if err != 0 || kernel.is_null() {
                return None;
            }

            Some(OpenClState {
                context,
                queue,
                kernel,
                create_buffer,
                set_kernel_arg,
                enqueue_ndrange,
                enqueue_read,
                release_mem,
            })
        }
    }

    #[cfg(not(unix))]
    fn init_opencl() -> Option<OpenClState> {
        None
    }

    pub fn is_available() -> bool {
        OPENCL.get_or_init(init_opencl).is_some()
    }

    pub fn try_gemm_f64(m: usize, n: usize, k: usize, a: &[f64], b: &[f64], c: &mut [f64]) -> bool {
        let Some(state) = OPENCL.get_or_init(init_opencl).as_ref() else {
            return false;
        };
        unsafe {
            let mut err: c_int = 0;
            let buf_a = (state.create_buffer)(
                state.context,
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                std::mem::size_of_val(a),
                a.as_ptr() as *mut c_void,
                &mut err,
            );
            if err != 0 || buf_a.is_null() { return false; }
            let buf_b = (state.create_buffer)(
                state.context,
                CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                std::mem::size_of_val(b),
                b.as_ptr() as *mut c_void,
                &mut err,
            );
            if err != 0 || buf_b.is_null() {
                (state.release_mem)(buf_a);
                return false;
            }
            let buf_c = (state.create_buffer)(
                state.context,
                CL_MEM_WRITE_ONLY,
                std::mem::size_of_val(c),
                std::ptr::null_mut(),
                &mut err,
            );
            if err != 0 || buf_c.is_null() {
                (state.release_mem)(buf_a);
                (state.release_mem)(buf_b);
                return false;
            }

            let m_i32 = m as c_int;
            let n_i32 = n as c_int;
            let k_i32 = k as c_int;
            let mut ok = true;
            ok &= (state.set_kernel_arg)(state.kernel, 0, std::mem::size_of::<c_int>(), &m_i32 as *const _ as *const c_void) == 0;
            ok &= (state.set_kernel_arg)(state.kernel, 1, std::mem::size_of::<c_int>(), &n_i32 as *const _ as *const c_void) == 0;
            ok &= (state.set_kernel_arg)(state.kernel, 2, std::mem::size_of::<c_int>(), &k_i32 as *const _ as *const c_void) == 0;
            ok &= (state.set_kernel_arg)(state.kernel, 3, std::mem::size_of::<*mut c_void>(), &buf_a as *const _ as *const c_void) == 0;
            ok &= (state.set_kernel_arg)(state.kernel, 4, std::mem::size_of::<*mut c_void>(), &buf_b as *const _ as *const c_void) == 0;
            ok &= (state.set_kernel_arg)(state.kernel, 5, std::mem::size_of::<*mut c_void>(), &buf_c as *const _ as *const c_void) == 0;

            let global = [m, n];
            if ok {
                ok &= (state.enqueue_ndrange)(
                    state.queue,
                    state.kernel,
                    2,
                    std::ptr::null(),
                    global.as_ptr(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ) == 0;
            }
            if ok {
                ok &= (state.enqueue_read)(
                    state.queue,
                    buf_c,
                    CL_TRUE,
                    0,
                    std::mem::size_of_val(c),
                    c.as_mut_ptr() as *mut c_void,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                ) == 0;
            }

            (state.release_mem)(buf_a);
            (state.release_mem)(buf_b);
            (state.release_mem)(buf_c);
            ok
        }
    }
}

#[cfg(not(feature = "gpu"))]
mod gpu_runtime {
    pub fn is_available() -> bool {
        false
    }

    pub fn try_gemm_f64(_m: usize, _n: usize, _k: usize, _a: &[f64], _b: &[f64], _c: &mut [f64]) -> bool {
        false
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
