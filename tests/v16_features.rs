use std::collections::HashMap;

use scrawl::backend::{gemm_f64, MathBackend};
use scrawl::host::{HostInputs, ScrawlHost};
use scrawl::registers::Tensor;
use scrawl::rosetta;
use scrawl::synapse::{is_signed_frame, SynapseDecoder, SynapseEncoder};
use scrawl::vm::ScrawlVM;
use scrawl::vm_ops::shamir_reconstruct;

#[test]
fn hl_countdown_matches_canonical_countdown() {
    let canonical = include_str!("../self/programs/countdown.rosetta");
    let hl = include_str!("../self/programs/countdown_hl.rosetta");

    let host = ScrawlHost::new();
    let p_canon = host.load_rosetta(canonical).unwrap();
    let p_hl = host.load_rosetta(hl).unwrap();

    let out_canon = host.run(&p_canon, &HostInputs::new());
    let out_hl = host.run(&p_hl, &HostInputs::new());

    assert!(out_canon.success);
    assert!(out_hl.success, "HL error: {:?}", out_hl.error);
    assert_eq!(out_canon.yielded, vec![3, 2, 1, 0]);
    assert_eq!(out_hl.yielded, out_canon.yielded);
}

#[test]
fn hl_functions_modules_imports_and_for_loop() {
    let mut modules = HashMap::new();
    modules.insert(
        "math".to_string(),
        r#"
fn double(x) {
    let y = x + x
    return y
}
"#
        .to_string(),
    );

    let src = r#"
import math

module helper {
    fn add_three(v) {
        let out = v + 3
        return out
    }
}

let total = 0
for i in 1..5 {
    let d = math.double(i)
    total = total + d
}
let final_val = helper.add_three(total)
yield final_val
halt
"#;
    // sum(2*i for i in 1..5) = 2 + 4 + 6 + 8 = 20; + 3 = 23
    let host = ScrawlHost::new();
    let prog = host.load_rosetta_with_modules(src, &modules).unwrap();
    let out = host.run(&prog, &HostInputs::new());
    assert!(out.success, "error: {:?}", out.error);
    assert_eq!(out.yielded, vec![23]);
}

#[test]
fn concurrent_pubsub_example_runs_deterministically() {
    let src = include_str!("../self/programs/concurrent_pubsub.rosetta");
    let host = ScrawlHost::new();
    let prog = host.load_rosetta(src).unwrap();
    let out = host.run(&prog, &HostInputs::new());
    assert!(out.success, "error: {:?}", out.error);
    assert_eq!(out.yielded, vec![42]);
    assert_eq!(out.topics.get(&7), Some(&vec![10, 32]));
}

#[test]
fn identity_protocol_and_shamir_reconstruction() {
    let src = include_str!("../self/programs/identity_protocol.rosetta");
    let prog = rosetta::compile_program(src).unwrap();
    let mut vm = ScrawlVM::new();
    let res = vm.execute(&prog.instructions);
    assert!(res.success, "error: {}", res.error_message);
    assert_eq!(res.yielded_values, vec![1]);

    // Verify Shamir 3-of-5 shares reconstruct the rotated baseline seed
    let shares = vm.identity_shares.get(&1).expect("CR1 shares");
    assert_eq!(shares.len(), 5);
    let expected_seed = vm.baselines.get(&1).unwrap().seed % scrawl::vm_ops::SHAMIR_PRIME;
    assert_eq!(shamir_reconstruct(&shares[0..3]), expected_seed);
    assert_eq!(shamir_reconstruct(&[shares[0], shares[2], shares[4]]), expected_seed);
    assert_eq!(shamir_reconstruct(&shares[2..5]), expected_seed);
}

#[test]
fn linear_system_example_via_host_interface() {
    let src = include_str!("../self/programs/linear_system_hl.rosetta");
    let host = ScrawlHost::new();
    let prog = host.load_rosetta(src).unwrap();

    let a = Tensor::new(vec![2.0, 1.0, 5.0, 3.0], vec![2, 2]).unwrap();
    let b = Tensor::new(vec![4.0, 11.0], vec![2]).unwrap();
    let inputs = HostInputs::new().with_tensor(0, a).with_tensor(1, b);
    let out = host.run(&prog, &inputs);

    assert!(out.success, "error: {:?}", out.error);
    assert_eq!(out.yielded, vec![2]); // rank = 2
    let x = out.tensors.get(&2).unwrap();
    assert!((x.data[0] - 1.0).abs() < 1e-9);
    assert!((x.data[1] - 2.0).abs() < 1e-9);
    let det = *out.float_registers.get(&0).unwrap();
    let trace = *out.float_registers.get(&1).unwrap();
    assert!((det - 1.0).abs() < 1e-9);
    assert!((trace - 5.0).abs() < 1e-9);
}

#[test]
fn signed_synapse_host_verification_and_step_limit() {
    let host = ScrawlHost::new();
    let prog = host.load_rosetta(include_str!("../self/programs/countdown_hl.rosetta")).unwrap();
    let key = b"defensive-frame-signing-key";
    let key_id = 0xDEAD_BEEF_CAFE_0001u64;

    let mut enc = SynapseEncoder::new();
    let frame = enc.encode_signed_frame(&prog.instructions, key_id, key);
    assert!(is_signed_frame(&frame));

    let verified = host.load_signed_synapse(&frame, key).unwrap();
    assert_eq!(verified.signed_key_id, Some(key_id));
    let out = host.run(&verified, &HostInputs::new());
    assert!(out.success);
    assert_eq!(out.yielded, vec![3, 2, 1, 0]);

    // Wrong key rejected
    assert!(host.load_signed_synapse(&frame, b"wrong").is_err());

    // Step limit traps when too small
    let tight = host.run(&verified, &HostInputs::new().with_max_steps(5));
    assert!(!tight.success);
    assert!(tight.error.as_deref().unwrap_or("").contains("step limit exceeded"));

    // Standard decode_frame still works on signed frames
    let plain = SynapseDecoder::new().decode_frame(&frame).unwrap();
    assert_eq!(plain.len(), prog.instructions.len());
}

#[test]
fn flash_attention_matches_standard_route_and_all_new_attention_tensor_ops_work() {
    let src = r#"
TR3 = attention.route(q=TR0, k=TR1, v=TR2)
TR4 = attention.flash(q=TR0, k=TR1, v=TR2)
TR5 = attention.multi_head(TR0, heads=2)
TR6 = attention.window(TR0, size=1)
TR7 = attention.pool(TR0, mode=MEAN)
TR8 = attention.topk(TR0, k=2)
TR9 = tensor.broadcast(TR10, shape=(2, 4))
TR11 = tensor.quantize(TR0, bits=8, scheme=SYMMETRIC)
TR12 = tensor.random(shape=(2, 4), dist=0)
halt
"#;
    let host = ScrawlHost::new();
    let prog = host.load_rosetta(src).unwrap();
    let q = Tensor::new(vec![1.0, 0.5, -0.5, 2.0, 0.2, 1.1, 0.3, -0.4], vec![2, 4]).unwrap();
    let k = Tensor::new(vec![0.5, 1.0, 0.2, -0.1, 1.5, -0.3, 0.7, 0.8], vec![2, 4]).unwrap();
    let v = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 4]).unwrap();
    let row = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]).unwrap();

    let out = host.run(
        &prog,
        &HostInputs::new()
            .with_tensor(0, q)
            .with_tensor(1, k)
            .with_tensor(2, v)
            .with_tensor(10, row),
    );
    assert!(out.success, "error: {:?}", out.error);

    let route = out.tensors.get(&3).unwrap();
    let flash = out.tensors.get(&4).unwrap();
    assert_eq!(route.shape, flash.shape);
    for (a, b) in route.data.iter().zip(flash.data.iter()) {
        assert!((a - b).abs() < 1e-9, "flash {} != route {}", b, a);
    }
    assert_eq!(out.tensors.get(&5).unwrap().shape, vec![2, 4]);
    assert_eq!(out.tensors.get(&6).unwrap().shape, vec![2, 4]);
    assert_eq!(out.tensors.get(&7).unwrap().shape, vec![4]);
    assert_eq!(out.tensors.get(&8).unwrap().shape, vec![2, 2]);
    assert_eq!(out.tensors.get(&9).unwrap().shape, vec![2, 4]);
    assert_eq!(out.tensors.get(&11).unwrap().shape, vec![2, 4]);
    assert_eq!(out.tensors.get(&12).unwrap().shape, vec![2, 4]);
}

#[test]
fn consensus_extensions_veto_revoke_escalate_delegate_ratify() {
    let src = r#"
consensus.propose(proposal_1, data=R0, agents=[agent_0, agent_1])
consensus.delegate(proposal_1, to=2)
consensus.escalate(proposal_1, level=2)
consensus.timeout(proposal_1, ms=500)
consensus.vote(proposal=1, agent=0, vote=APPROVE)
consensus.vote(proposal=1, agent=1, vote=APPROVE)
consensus.veto(proposal_1, reason=9)
R1 = consensus.commit(proposal_1)
consensus.propose(proposal_2, data=R0, agents=[agent_0, agent_1])
consensus.vote(proposal=2, agent=0, vote=APPROVE)
consensus.vote(proposal=2, agent=1, vote=APPROVE)
consensus.ratify(proposal_2)
R2 = consensus.commit(proposal_2)
yield R1
yield R2
halt
"#;
    let host = ScrawlHost::new();
    let prog = host.load_rosetta(src).unwrap();
    let out = host.run(&prog, &HostInputs::new().with_int(0, 77));
    assert!(out.success, "error: {:?}", out.error);
    // Proposal 1 was vetoed -> commit returns 0; Proposal 2 ratified -> commit returns 1
    assert_eq!(out.yielded, vec![0, 1]);
}

#[test]
fn gpu_backend_falls_back_cleanly_to_cpu() {
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut c_naive = vec![0.0; 4];
    let mut c_gpu = vec![0.0; 4];
    gemm_f64(MathBackend::Naive, 2, 2, 3, &a, &b, &mut c_naive);
    gemm_f64(MathBackend::Gpu, 2, 2, 3, &a, &b, &mut c_gpu);
    for (x, y) in c_naive.iter().zip(c_gpu.iter()) {
        assert!((x - y).abs() < 1e-12);
    }
}
