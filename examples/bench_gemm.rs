//! Real GEMM benchmark for SCRAWL v1.5 T_EINSUM ("ij,jk->ik")
//! Compares MathBackend::Naive vs MathBackend::BlockedSimd vs MathBackend::Blas.
//!
//! Run with:
//!   cargo run --release --example bench_gemm
//!   cargo run --release --features blas --example bench_gemm

use std::time::Instant;

use scrawl::backend::{backend_info, MathBackend};
use scrawl::registers::Tensor;
use scrawl::tensor_ops::tensor_einsum;

fn bench_size(n: usize, iters: usize, backend: MathBackend) -> (f64, f64) {
    let a_data: Vec<f64> = (0..n * n).map(|i| ((i * 17 + 3) % 97) as f64 * 0.01 - 0.5).collect();
    let b_data: Vec<f64> = (0..n * n).map(|i| ((i * 13 + 7) % 89) as f64 * 0.01 - 0.4).collect();
    let a = Tensor::new(a_data, vec![n, n]).unwrap();
    let b = Tensor::new(b_data, vec![n, n]).unwrap();

    // Warmup
    let _ = tensor_einsum("ij,jk->ik", &[&a, &b], backend).unwrap();

    let start = Instant::now();
    let mut checksum = 0.0;
    for _ in 0..iters {
        let c = tensor_einsum("ij,jk->ik", &[&a, &b], backend).unwrap();
        checksum += c.data[0];
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let gflops = (2.0 * (n as f64).powi(3)) / (elapsed_ms * 1e6);
    std::hint::black_box(checksum);
    (elapsed_ms, gflops)
}

fn main() {
    println!("Backend info: {}", backend_info(MathBackend::default_best()));
    println!("| Matrix Size | Backend | Avg Time (ms) | Throughput (GFLOP/s) |");
    println!("|---|---|---:|---:|");

    let backends: Vec<MathBackend> = if MathBackend::blas_compiled() {
        vec![MathBackend::Naive, MathBackend::BlockedSimd, MathBackend::Blas]
    } else {
        vec![MathBackend::Naive, MathBackend::BlockedSimd]
    };

    for &(n, iters) in &[(128usize, 10usize), (256, 5), (512, 3)] {
        for &bk in &backends {
            let (ms, gflops) = bench_size(n, iters, bk);
            println!("| {}x{} | {} | {:.3} | {:.2} |", n, n, bk.name(), ms, gflops);
        }
    }
}
