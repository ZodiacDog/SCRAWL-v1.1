//! Comprehensive integration tests for SCRAWL v1.5 ML upgrades.

use scrawl::backend::MathBackend;
use scrawl::opcodes::*;
use scrawl::registers::{DType, PackedData, Tensor};
use scrawl::rosetta;
use scrawl::synapse::{Instruction, Operand, SynapseDecoder, SynapseEncoder};
use scrawl::tensor_ops::{tensor_decompose, tensor_einsum, tensor_slice, tensor_transform};
use scrawl::vm::ScrawlVM;

fn approx_eq(a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "length mismatch {} vs {}", a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            (x - y).abs() <= tol,
            "mismatch at index {}: {} vs {} (diff {}, tol {})",
            i,
            x,
            y,
            (x - y).abs(),
            tol
        );
    }
}

#[test]
fn test_t_slice_multidim_negative_and_steps() {
    let t = Tensor::new((0..24).map(|x| x as f64).collect(), vec![4, 6]).unwrap();

    // Slice rows 1..3, cols 2..5
    let s1 = tensor_slice(&t, &[1, 3, 2, 5], None).unwrap();
    assert_eq!(s1.shape, vec![2, 3]);
    approx_eq(&s1.data, &[8.0, 9.0, 10.0, 14.0, 15.0, 16.0], 1e-12);

    // Negative end index and step=2
    let s2 = tensor_slice(&t, &[0, 4, 0, -1], Some(&[2, 2])).unwrap();
    assert_eq!(s2.shape, vec![2, 3]);
    approx_eq(&s2.data, &[0.0, 2.0, 4.0, 12.0, 14.0, 16.0], 1e-12);

    // Partial leading-axis slice
    let s3 = tensor_slice(&t, &[2, 3], None).unwrap();
    assert_eq!(s3.shape, vec![1, 6]);
    approx_eq(&s3.data, &[12.0, 13.0, 14.0, 15.0, 16.0, 17.0], 1e-12);

    // Out-of-bounds traps
    assert!(tensor_slice(&t, &[0, 5, 0, 2], None).is_err());
    assert!(tensor_slice(&t, &[3, 1, 0, 2], None).is_err());
    assert!(tensor_slice(&t, &[0, 2, 0, 2], Some(&[0, 1])).is_err());

    // ROSETTA + SYNAPSE round-trip & VM execution
    let prog = rosetta::compile(
        "TR1 = tensor.slice(TR0, ranges=[1:3, 2:5])
         TR2 = tensor.slice(TR0, ranges=[0:4, 0:6], steps=(2, 2))
         halt
",
    )
    .unwrap();
    let frame = rosetta::encode(&prog);
    let decoded = SynapseDecoder::new().decode_frame(&frame).unwrap();
    let mut vm = ScrawlVM::new();
    vm.registers.set_treg(0, t);
    let res = vm.execute(&decoded);
    assert!(res.success, "{}", res.error_message);
    assert_eq!(vm.registers.get_treg(1).unwrap().shape, vec![2, 3]);
    assert_eq!(vm.registers.get_treg(2).unwrap().shape, vec![2, 3]);
}

#[test]
fn test_t_einsum_all_ml_contractions() {
    let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
    let b = Tensor::new(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], vec![3, 2]).unwrap();
    let v = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
    let sq = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();

    // Matmul ij,jk->ik
    let c = tensor_einsum("ij,jk->ik", &[&a, &b], MathBackend::BlockedSimd).unwrap();
    assert_eq!(c.shape, vec![2, 2]);
    approx_eq(&c.data, &[58.0, 64.0, 139.0, 154.0], 1e-10);

    // Matvec ij,j->i
    let mv = tensor_einsum("ij,j->i", &[&a, &v], MathBackend::BlockedSimd).unwrap();
    assert_eq!(mv.shape, vec![2]);
    approx_eq(&mv.data, &[14.0, 32.0], 1e-10);

    // Outer product i,j->ij
    let u = Tensor::new(vec![2.0, 3.0], vec![2]).unwrap();
    let outer = tensor_einsum("i,j->ij", &[&u, &v], MathBackend::BlockedSimd).unwrap();
    assert_eq!(outer.shape, vec![2, 3]);
    approx_eq(&outer.data, &[2.0, 4.0, 6.0, 3.0, 6.0, 9.0], 1e-10);

    // Trace ii->
    let tr = tensor_einsum("ii->", &[&sq], MathBackend::BlockedSimd).unwrap();
    assert_eq!(tr.shape, vec![1]);
    approx_eq(&tr.data, &[5.0], 1e-10);

    // Transpose ij->ji
    let at = tensor_einsum("ij->ji", &[&a], MathBackend::BlockedSimd).unwrap();
    assert_eq!(at.shape, vec![3, 2]);
    approx_eq(&at.data, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 1e-10);

    // Frobenius inner product ij,ij->
    let frob = tensor_einsum("ij,ij->", &[&sq, &sq], MathBackend::BlockedSimd).unwrap();
    approx_eq(&frob.data, &[30.0], 1e-10);

    // Batched matmul bij,bjk->bik
    let ba = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 2, 2]).unwrap();
    let bb = Tensor::new(vec![1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0], vec![2, 2, 2]).unwrap();
    let bc = tensor_einsum("bij,bjk->bik", &[&ba, &bb], MathBackend::BlockedSimd).unwrap();
    assert_eq!(bc.shape, vec![2, 2, 2]);
    approx_eq(&bc.data, &[1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 14.0, 16.0], 1e-10);

    // ROSETTA compile -> SYNAPSE -> decompile -> execute
    let src = "TR2 = tensor.einsum(\"ij,jk->ik\", TR0, TR1)\nTR3 = tensor.einsum(\"ii->\", TR2)\nhalt\n";
    let prog = rosetta::compile(src).unwrap();
    let frame = rosetta::encode(&prog);
    let decompiled = rosetta::decompile_frame(&frame).unwrap();
    assert_eq!(decompiled, src);
    let mut vm = ScrawlVM::new();
    vm.registers.set_treg(0, a);
    vm.registers.set_treg(1, b);
    let res = vm.execute(&prog);
    assert!(res.success, "{}", res.error_message);
    approx_eq(&vm.registers.get_treg(3).unwrap().data, &[212.0], 1e-10);
}

#[test]
fn test_t_decompose_lu_qr_svd_cholesky_eigen() {
    // 1. LU (needs pivoting since A[0,0] == 0)
    let a_lu = Tensor::new(vec![0.0, 2.0, 1.0, 1.0, -2.0, -3.0, -1.0, 1.0, 2.0], vec![3, 3]).unwrap();
    let lu = tensor_decompose(&a_lu, DecomposeMethod::Lu).unwrap();
    let (l, u, p) = (&lu[0], &lu[1], &lu[2]);
    let lu_prod = l.dot(u).unwrap();
    let reconstructed = p.dot(&lu_prod).unwrap();
    approx_eq(&reconstructed.data, &a_lu.data, 1e-10);

    // 2. QR
    let a_qr = Tensor::new(vec![12.0, -51.0, 4.0, 6.0, 167.0, -68.0, -4.0, 24.0, -41.0], vec![3, 3]).unwrap();
    let qr = tensor_decompose(&a_qr, DecomposeMethod::Qr).unwrap();
    let (q, r) = (&qr[0], &qr[1]);
    let qt = tensor_transform(q, TransformOp::Transpose).unwrap();
    let qtq = qt.dot(q).unwrap();
    approx_eq(&qtq.data, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 1e-10);
    let qr_rec = q.dot(r).unwrap();
    approx_eq(&qr_rec.data, &a_qr.data, 1e-9);

    // 3. SVD (rectangular 3x2)
    let a_svd = Tensor::new(vec![3.0, 2.0, 2.0, 3.0, 2.0, -2.0], vec![3, 2]).unwrap();
    let svd = tensor_decompose(&a_svd, DecomposeMethod::Svd).unwrap();
    let (u_s, s_vec, vt) = (&svd[0], &svd[1], &svd[2]);
    assert!(s_vec.data[0] >= s_vec.data[1]);
    let s_mat = Tensor::new(vec![s_vec.data[0], 0.0, 0.0, s_vec.data[1]], vec![2, 2]).unwrap();
    let svd_rec = u_s.dot(&s_mat).unwrap().dot(vt).unwrap();
    approx_eq(&svd_rec.data, &a_svd.data, 1e-9);

    // 4. Cholesky (SPD) + negative check
    let a_spd = Tensor::new(vec![4.0, 12.0, -16.0, 12.0, 37.0, -43.0, -16.0, -43.0, 98.0], vec![3, 3]).unwrap();
    let chol = tensor_decompose(&a_spd, DecomposeMethod::Cholesky).unwrap();
    let lt = tensor_transform(&chol[0], TransformOp::Transpose).unwrap();
    let chol_rec = chol[0].dot(&lt).unwrap();
    approx_eq(&chol_rec.data, &a_spd.data, 1e-10);
    let non_spd = Tensor::new(vec![1.0, 2.0, 2.0, 1.0], vec![2, 2]).unwrap();
    assert!(tensor_decompose(&non_spd, DecomposeMethod::Cholesky).is_err());

    // 5. Eigen (symmetric)
    let a_sym = Tensor::new(vec![2.0, 1.0, 1.0, 2.0], vec![2, 2]).unwrap();
    let eig = tensor_decompose(&a_sym, DecomposeMethod::Eigen).unwrap();
    approx_eq(&eig[0].data, &[3.0, 1.0], 1e-10);
    let av = a_sym.dot(&eig[1]).unwrap();
    let lam = Tensor::new(vec![eig[0].data[0], 0.0, 0.0, eig[0].data[1]], vec![2, 2]).unwrap();
    let vl = eig[1].dot(&lam).unwrap();
    approx_eq(&av.data, &vl.data, 1e-10);

    // VM + ROSETTA execution of T_DECOMPOSE
    let prog = rosetta::compile("TR1 = tensor.decompose(TR0, method=LU)
halt
").unwrap();
    let mut vm = ScrawlVM::new();
    vm.registers.set_treg(0, a_lu.clone());
    let res = vm.execute(&prog);
    assert!(res.success, "{}", res.error_message);
    let vm_l = vm.registers.get_treg(1).unwrap();
    let vm_u = vm.registers.get_treg(2).unwrap();
    let vm_p = vm.registers.get_treg(3).unwrap();
    approx_eq(&vm_p.dot(&vm_l.dot(vm_u).unwrap()).unwrap().data, &a_lu.data, 1e-10);
}

#[test]
fn test_t_transform_activations_and_spectral() {
    let x = Tensor::new(vec![-2.0, 0.0, 1.0, 2.0], vec![2, 2]).unwrap();

    let relu = tensor_transform(&x, TransformOp::Relu).unwrap();
    approx_eq(&relu.data, &[0.0, 0.0, 1.0, 2.0], 1e-12);

    let sig = tensor_transform(&x, TransformOp::Sigmoid).unwrap();
    assert!((sig.data[1] - 0.5).abs() < 1e-12);
    assert!(sig.data[0] > 0.0 && sig.data[0] < 0.5);

    let gelu = tensor_transform(&x, TransformOp::Gelu).unwrap();
    assert!((gelu.data[1] - 0.0).abs() < 1e-12);
    assert!((gelu.data[2] - 0.84119).abs() < 1e-3);

    let sm = tensor_transform(&x, TransformOp::Softmax).unwrap();
    assert!(((sm.data[0] + sm.data[1]) - 1.0).abs() < 1e-12);
    assert!(((sm.data[2] + sm.data[3]) - 1.0).abs() < 1e-12);

    let tr = tensor_transform(&x, TransformOp::Transpose).unwrap();
    approx_eq(&tr.data, &[-2.0, 1.0, 0.0, 2.0], 1e-12);

    // 1-D DFT & FFT on constant DC signal [1, 1, 1, 1] -> [4, 0, 0, 0]
    let dc = Tensor::new(vec![1.0, 1.0, 1.0, 1.0], vec![4]).unwrap();
    let dft = tensor_transform(&dc, TransformOp::Dft).unwrap();
    approx_eq(&dft.data, &[4.0, 0.0, 0.0, 0.0], 1e-10);
    let fft = tensor_transform(&dc, TransformOp::Fft).unwrap();
    assert_eq!(fft.shape, vec![4, 2]);
    approx_eq(&fft.data, &[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1e-10);

    // Non-power-of-2 DFT (length 3): [1, 1, 1] -> [3, 0, 0]
    let dc3 = Tensor::new(vec![1.0, 1.0, 1.0], vec![3]).unwrap();
    let dft3 = tensor_transform(&dc3, TransformOp::Dft).unwrap();
    approx_eq(&dft3.data, &[3.0, 0.0, 0.0], 1e-10);
}

#[test]
fn test_low_precision_dtypes_via_vm_and_rosetta() {
    let prog = rosetta::compile(
        "TR1 = tensor.convert(TR0, dtype=F16)
         TR2 = tensor.convert(TR0, dtype=BF16)
         TR3 = tensor.convert(TR0, dtype=I8)
         halt
",
    )
    .unwrap();
    let mut vm = ScrawlVM::new();
    vm.registers.set_treg(
        0,
        Tensor::new(vec![-1.25, -0.5, 0.0, 0.3333333, 1.5], vec![5]).unwrap(),
    );
    let res = vm.execute(&prog);
    assert!(res.success, "{}", res.error_message);

    let f16_t = vm.registers.get_treg(1).unwrap();
    assert_eq!(f16_t.dtype, DType::Float16);
    assert_eq!(f16_t.byte_size(), 10);
    assert!(matches!(f16_t.packed, PackedData::F16(_)));

    let bf16_t = vm.registers.get_treg(2).unwrap();
    assert_eq!(bf16_t.dtype, DType::BFloat16);
    assert_eq!(bf16_t.byte_size(), 10);
    assert!(matches!(bf16_t.packed, PackedData::BF16(_)));

    let i8_t = vm.registers.get_treg(3).unwrap();
    assert_eq!(i8_t.dtype, DType::Int8);
    assert_eq!(i8_t.byte_size(), 5);
    assert!(matches!(i8_t.packed, PackedData::I8(_)));
}

#[test]
fn test_scalar_int_and_float_ops() {
    let src = "R9 = state.compare_and_swap(R1, expected=0, new=20)
R9 = state.compare_and_swap(R2, expected=0, new=6)
R3 = scalar.add(R1, R2)
R4 = scalar.sub(R1, R2)
R5 = scalar.mul(R1, R2)
R6 = scalar.div(R1, R2)
R7 = scalar.mod(R1, R2)
R10 = scalar.fload(9.0)
R11 = scalar.fsqrt(R10)
R12 = scalar.fload(1.5)
R13 = scalar.fadd(R11, R12)
R14 = scalar.fmul(R13, R12)
R15 = scalar.fneg(R14)
R16 = scalar.fcmp(R13, R11, op=GT)
R17 = scalar.f2i(R14)
R18 = scalar.i2f(R3)
yield R3
yield R4
yield R5
yield R6
yield R7
yield R16
yield R17
halt
";
    let prog = rosetta::compile(src).unwrap();
    let frame = rosetta::encode(&prog);
    let decoded = SynapseDecoder::new().decode_frame(&frame).unwrap();
    let mut vm = ScrawlVM::new();
    let res = vm.execute(&decoded);
    assert!(res.success, "{}", res.error_message);
    // 20+6=26, 20-6=14, 20*6=120, 20/6=3, 20%6=2, (4.5 > 3.0)=1, int(4.5*1.5=6.75)=6
    assert_eq!(res.yielded_values, vec![26, 14, 120, 3, 2, 1, 6]);
    assert!((vm.registers.get_freg(15) - (-6.75)).abs() < 1e-12);
    assert!((vm.registers.get_freg(18) - 26.0).abs() < 1e-12);

    // Divide by zero must trap
    let mut vm2 = ScrawlVM::new();
    vm2.registers.set_reg(1, 10);
    vm2.registers.set_reg(2, 0);
    let trap_res = vm2.execute(&[
        Instruction::new(Opcode::Scalar(ScalarOp::Div), vec![Operand::Int(3), Operand::Int(1), Operand::Int(2)]),
    ]);
    assert!(!trap_res.success);
    assert!(trap_res.error_message.contains("division by zero"));
}

#[test]
fn test_backend_equivalence_on_einsum_matmul() {
    let a = Tensor::new((0..48).map(|i| (i as f64) * 0.1 - 2.0).collect(), vec![6, 8]).unwrap();
    let b = Tensor::new((0..56).map(|i| (i as f64) * 0.05 - 1.0).collect(), vec![8, 7]).unwrap();

    let c_naive = tensor_einsum("ij,jk->ik", &[&a, &b], MathBackend::Naive).unwrap();
    let c_simd = tensor_einsum("ij,jk->ik", &[&a, &b], MathBackend::BlockedSimd).unwrap();
    let c_blas = tensor_einsum("ij,jk->ik", &[&a, &b], MathBackend::Blas).unwrap();

    approx_eq(&c_naive.data, &c_simd.data, 1e-10);
    approx_eq(&c_naive.data, &c_blas.data, 1e-10);
}

#[test]
fn test_end_to_end_mlp_forward_pass_example() {
    let src = std::fs::read_to_string("self/programs/mlp_forward.rosetta").unwrap();
    let prog = rosetta::compile(&src).unwrap();
    let frame = rosetta::encode(&prog);
    let decoded = SynapseDecoder::new().decode_frame(&frame).unwrap();

    // Preload 2x3 input, 3x4 W1, 4x2 W2
    let x = Tensor::new(vec![1.0, -0.5, 0.25, -1.0, 0.5, 0.75], vec![2, 3]).unwrap();
    let w1 = Tensor::new(
        vec![
            0.5, -0.25, 0.75, 0.0,
            -0.5, 0.5, 0.25, 0.5,
            0.25, 0.25, -0.5, 0.75,
        ],
        vec![3, 4],
    )
    .unwrap();
    let w2 = Tensor::new(
        vec![0.5, -0.5, 0.25, 0.75, -0.25, 0.5, 0.5, 0.25],
        vec![4, 2],
    )
    .unwrap();

    let mut vm = ScrawlVM::new();
    vm.registers.set_treg(0, x);
    vm.registers.set_treg(1, w1);
    vm.registers.set_treg(2, w2);
    let res = vm.execute(&decoded);
    assert!(res.success, "{}", res.error_message);
    assert_eq!(res.yielded_values, vec![1]);

    // Softmax probabilities for sample 0 must sum to 1.0
    let probs = vm.registers.get_treg(7).unwrap();
    assert_eq!(probs.shape, vec![2, 2]);
    let s0 = vm.registers.get_treg(8).unwrap();
    assert_eq!(s0.shape, vec![1, 2]);
    let sum0 = vm.registers.get_treg(9).unwrap();
    assert!((sum0.data[0] - 1.0).abs() < 1e-12);
    assert!(s0.data[0] > 0.0 && s0.data[1] > 0.0);
}

#[test]
fn test_synapse_string_operand_roundtrip() {
    let mut enc = SynapseEncoder::new();
    let insts = vec![
        Instruction::new(
            Opcode::Tensor(TensorOp::Einsum),
            vec![Operand::Int(3), Operand::Str("bij,bjk->bik".into()), Operand::Int(1), Operand::Int(2)],
        ),
        Instruction::new(Opcode::Execution(ExecutionOp::Halt), vec![]),
    ];
    let frame = enc.encode_frame(&insts);
    let dec = SynapseDecoder::new().decode_frame(&frame).unwrap();
    assert_eq!(dec.len(), 2);
    assert_eq!(dec[0].operands[1], Operand::Str("bij,bjk->bik".into()));
}
