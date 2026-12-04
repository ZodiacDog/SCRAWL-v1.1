//! ROSETTA v1.3 compiler / decompiler: published byte strings, example
//! programs, idioms, the canonical vote form, and v1.3 layout decisions.

use scrawl::identity::IdentityBaseline;
use scrawl::idioms;
use scrawl::opcodes::*;
use scrawl::rosetta::{self, hex, instruction_bytes};
use scrawl::synapse::{Instruction, Operand};
use scrawl::vm::ScrawlVM;

fn bytes_of(line: &str) -> String {
    let insts = rosetta::compile_line(line).unwrap_or_else(|e| panic!("{}", e));
    assert_eq!(insts.len(), 1, "{}", line);
    hex(&instruction_bytes(&insts[0]))
}

/// text -> instructions -> frame -> instructions -> text must be a fixed point.
fn assert_round_trip(source: &str) -> Vec<Instruction> {
    let insts = rosetta::compile(source).unwrap_or_else(|e| panic!("{}", e));
    let frame = rosetta::encode(&insts);
    let text = rosetta::decompile_frame(&frame).unwrap();
    let again = rosetta::compile(&text).unwrap_or_else(|e| panic!("{}\n{}", e, text));
    assert_eq!(
        rosetta::encode(&again),
        frame,
        "bytes changed through decompile:\n{}",
        text
    );
    assert_eq!(rosetta::decompile(&again), text);
    insts
}

fn run(insts: &[Instruction]) -> (ScrawlVM, scrawl::vm::ExecutionResult) {
    let mut vm = ScrawlVM::new();
    let r = vm.execute(insts);
    (vm, r)
}

// ── Byte strings published in docs/IDIOMS.md and the Code Cleaner Rosetta Stone ──

#[test]
fn heartbeat_bytes_match_published_values() {
    assert_eq!(
        bytes_of("CR0 = identity.derive(seed=0xCAFE, depth=16)"),
        "50 03 01 00 01 fe 95 03 01 10"
    );
    assert_eq!(
        bytes_of("R1 = identity.verify(CR0, R0)"),
        "51 03 01 00 01 00 01 01"
    );
    assert_eq!(
        bytes_of("R2 = identity.fingerprint(CR0)"),
        "59 02 01 02 01 00"
    );
    assert_eq!(bytes_of("yield R1"), "22 01 01 01");
    assert_eq!(bytes_of("halt"), "21 00");
    let frame = rosetta::compile_to_frame(
        "CR0 = identity.derive(seed=0xCAFE, depth=16)\nR1 = identity.verify(CR0, R0)\nyield R1\nhalt\n",
    )
    .unwrap();
    assert_eq!(
        hex(&frame),
        "53 43 52 57 10 00 00 00 00 00 19 04 50 03 01 00 01 fe 95 03 01 10 51 03 01 00 01 00 01 01 \
         22 01 01 01 21 00 6e c0 82 a6"
    );
}

#[test]
fn canonical_vote_bytes_match_published_values() {
    assert_eq!(
        bytes_of("consensus.vote(proposal=1, agent=0, vote=APPROVE)"),
        "41 03 01 01 01 00 01 00"
    );
    assert_eq!(
        bytes_of("consensus.vote(proposal=1, agent=1, vote=APPROVE)"),
        "41 03 01 01 01 01 01 00"
    );
    assert_eq!(
        bytes_of("consensus.vote(proposal=1, agent=1, vote=REJECT)"),
        "41 03 01 01 01 01 01 01"
    );
    // Any field order; prefixed values mean the same.
    assert_eq!(
        bytes_of("consensus.vote(vote=APPROVE, agent=agent_1, proposal=proposal_1)"),
        "41 03 01 01 01 01 01 00"
    );
}

#[test]
fn round_at_two_instruction_bytes_match_published_values() {
    assert_eq!(
        bytes_of("consensus.propose(proposal_1, data=R0, agents=[agent_0, agent_1])"),
        "40 03 01 01 01 00 03 02 00 01"
    );
    assert_eq!(
        bytes_of("consensus.quorum(proposal_1, threshold=0.5)"),
        "44 02 01 01 02 00 00 00 00 00 00 e0 3f"
    );
    assert_eq!(
        bytes_of("R1 = consensus.commit(proposal_1)"),
        "42 02 01 01 01 01"
    );
}

#[test]
fn lex_call_bytes_match_published_values() {
    assert_eq!(bytes_of("lex.call(\"Heartbeat at Cafe\")"), "60 01 01 01");
    assert_eq!(bytes_of("lex.call(id=1)"), "60 01 01 01");
    assert_eq!(
        bytes_of("lex.call(\"Heartbeat at Cafe\", seed=0xCAFE, depth=16)"),
        "60 03 01 01 01 fe 95 03 01 10"
    );
    assert_eq!(bytes_of("lex.call(\"Named Heartbeat\")"), "60 01 01 02");
    assert_eq!(bytes_of("lex.call(\"The Round at Two\")"), "60 01 01 03");
    assert_eq!(
        bytes_of("lex.call(\"The Round at Two\", prop=1, data_reg=0, agent0=0, agent1=1, quorum=0.5, dest=1)"),
        "60 07 01 03 01 01 01 00 01 00 01 01 02 00 00 00 00 00 00 e0 3f 01 01"
    );
    // Same bytes as the Rust host API.
    let api = idioms::lex_call(1, vec![Operand::Int(0xCAFE), Operand::Int(16)]);
    assert_eq!(
        hex(&instruction_bytes(&api)),
        "60 03 01 01 01 fe 95 03 01 10"
    );
    // 26-byte LEX_CALL frame with the lexicon flag, as encode_with_idioms produces.
    let frame = rosetta::compile_to_frame("lex.call(\"Heartbeat at Cafe\", seed=0xCAFE, depth=16)")
        .unwrap();
    assert_eq!(
        hex(&frame),
        "53 43 52 57 10 01 00 00 00 00 0b 01 60 03 01 01 01 fe 95 03 01 10 ce 62 7b cd"
    );
    assert_eq!(
        frame,
        idioms::encode_with_idioms(&idioms::heartbeat_at_cafe(0xCAFE, 16))
    );
}

// ── Idioms 1-3: Darmok line and full SCRAWL give the same VM result ──

#[test]
fn idioms_one_to_three_round_trip_and_match_their_expansions() {
    let cases: [(&str, u16, Vec<Instruction>); 3] = [
        ("lex.call(\"Heartbeat at Cafe\", seed=0xCAFE, depth=16)", 1, idioms::heartbeat_at_cafe(0xCAFE, 16)),
        ("lex.call(\"Named Heartbeat\", seed=0xBEEF, depth=8)", 2, idioms::named_heartbeat(0xBEEF, 8)),
        (
            "lex.call(\"The Round at Two\", prop=1, data_reg=0, agent0=0, agent1=1, quorum=0.5, dest=1)",
            3,
            idioms::the_round_at_two(1, 0, 0, 1, 0.5, 1),
        ),
    ];
    for (line, id, expanded) in cases {
        let insts = assert_round_trip(line);
        assert_eq!(rosetta::decompile(&insts), format!("{}\n", line));
        assert_eq!(insts[0].opcode, Opcode::Lexicon(LexiconOp::Call));
        let (vm_a, ra) = run(&insts);
        let (vm_b, rb) = run(&expanded);
        assert!(
            ra.success && rb.success,
            "{} {}",
            ra.error_message,
            rb.error_message
        );
        assert_eq!(ra.yielded_values, rb.yielded_values);
        for r in 0..4u8 {
            assert_eq!(
                vm_a.registers.get_reg(r),
                vm_b.registers.get_reg(r),
                "idiom {} R{}",
                id,
                r
            );
        }
        // The expansion itself decompiles to text that compiles back to the same bytes.
        let text = rosetta::decompile(&expanded);
        let back = assert_round_trip(&text);
        assert_eq!(rosetta::encode(&back), rosetta::encode(&expanded));
        // And packing that text gives the idiom again.
        let packed = idioms::pack_idioms(&back);
        assert_eq!(packed.len(), 1);
        assert_eq!(rosetta::decompile_instruction(&packed[0]), line);
    }
}

#[test]
fn round_at_two_expansion_reads_as_canonical_text() {
    let text = rosetta::decompile(&idioms::the_round_at_two(1, 0, 0, 1, 0.5, 1));
    assert_eq!(
        text,
        "consensus.propose(proposal_1, data=R0, agents=[agent_0, agent_1])\n\
         consensus.quorum(proposal_1, threshold=0.5)\n\
         consensus.vote(proposal=1, agent=0, vote=APPROVE)\n\
         consensus.vote(proposal=1, agent=1, vote=APPROVE)\n\
         R1 = consensus.commit(proposal_1)\n\
         halt\n"
    );
}

#[test]
fn default_lex_call_decompiles_to_phrase_only() {
    let insts = assert_round_trip("lex.call(id=2)");
    assert_eq!(
        rosetta::decompile(&insts),
        "lex.call(\"Named Heartbeat\")\n"
    );
    let (_, r) = run(&insts);
    assert!(r.success);
    assert_eq!(r.yielded_values, vec![1]);
}

#[test]
fn lex_call_errors_and_notes() {
    let e = rosetta::compile_line("lex.call(\"Silent Retransmit\")").unwrap_err();
    assert!(e.message.contains("host-level"), "{}", e.message);
    let e = rosetta::compile_line("lex.call(id=99)").unwrap_err();
    assert!(e.message.contains("unknown idiom id 99"), "{}", e.message);
    let e = rosetta::compile_line("lex.call(\"Darmok at Tanagra\")").unwrap_err();
    assert!(e.message.contains("unknown phrase"), "{}", e.message);
    let e = rosetta::compile_line("lex.call(\"Heartbeat at Cafe\", speed=3)").unwrap_err();
    assert!(e.message.contains("unknown parameter"), "{}", e.message);
    let p = rosetta::compile_program("lex.call(\"heartbeat  AT cafe\")").unwrap();
    assert_eq!(hex(&instruction_bytes(&p.instructions[0])), "60 01 01 01");
    assert!(p.notes[0].message.contains("canonical"));
    // A later parameter fills the earlier ones with idioms::expand's defaults.
    assert_eq!(
        bytes_of("lex.call(id=1, depth=16)"),
        "60 03 01 01 01 fe 95 03 01 10"
    );
}

// ── C_VOTE forms ──

#[test]
fn legacy_vote_keeps_v1_1_bytes_and_decompiles_to_what_the_vm_does() {
    let p =
        rosetta::compile_program("consensus.vote(proposal_1, vote=APPROVE, evidence=R2)").unwrap();
    assert_eq!(
        hex(&instruction_bytes(&p.instructions[0])),
        "41 03 01 01 01 00 01 02"
    );
    assert!(p.notes[0].message.contains("legacy"));
    assert_eq!(
        rosetta::decompile(&p.instructions),
        "consensus.vote(proposal=1, agent=0, vote=ABSTAIN)\n"
    );
}

#[test]
fn vote_evidence_is_noted_not_carried_and_mixed_forms_fail() {
    let p =
        rosetta::compile_program("consensus.vote(proposal=1, agent=2, vote=REJECT, evidence=R5)")
            .unwrap();
    assert_eq!(
        hex(&instruction_bytes(&p.instructions[0])),
        "41 03 01 01 01 02 01 01"
    );
    assert!(p.notes[0].message.contains("not carried"));
    let e = rosetta::compile_line("consensus.vote(proposal_1, agent=agent_0, vote=APPROVE)")
        .unwrap_err();
    assert!(e.message.contains("name every field"), "{}", e.message);
    let e = rosetta::compile_line("consensus.vote(proposal=1, vote=APPROVE)").unwrap_err();
    assert!(e.message.contains("missing: agent"), "{}", e.message);
    let e = rosetta::compile_line("consensus.vote(proposal=1, agent=0, agent=1, vote=APPROVE)")
        .unwrap_err();
    assert!(e.message.contains("twice"), "{}", e.message);
}

// ── Example programs (self/programs) ──

fn example(name: &str) -> String {
    std::fs::read_to_string(format!(
        "{}/self/programs/{}",
        env!("CARGO_MANIFEST_DIR"),
        name
    ))
    .unwrap()
}

#[test]
fn consensus_round_example_compiles_and_commits() {
    let insts = assert_round_trip(&example("consensus_round.rosetta"));
    assert_eq!(insts.len(), 10);
    let (vm, r) = run(&insts);
    assert!(r.success, "{}", r.error_message);
    assert_eq!(r.yielded_values, vec![1]);
    assert_eq!(vm.registers.get_reg(1), 1);
    assert_eq!(vm.proposals[&1].votes.len(), 3);
}

#[test]
fn fused_attention_example_compiles_and_runs() {
    let insts = assert_round_trip(&example("fused_attention.rosetta"));
    assert_eq!(insts.len(), 5);
    let (_, r) = run(&insts);
    assert!(r.success, "{}", r.error_message);
    assert_eq!(r.yielded_values, vec![1]);
}

#[test]
fn identity_chain_example_yields_the_native_fingerprint() {
    let insts = assert_round_trip(&example("identity_chain.rosetta"));
    assert_eq!(insts.len(), 5);
    let (_, r) = run(&insts);
    assert!(r.success, "{}", r.error_message);
    let expected = u64::from_le_bytes(IdentityBaseline::new(0xBEEF, 16).fingerprint);
    assert_eq!(r.yielded_values, vec![expected]);
}

// ── v1.3 layout decisions: the text says what the VM runs ──

#[test]
fn branch_else_target_is_honored() {
    let src = "if R0: goto 2 else: goto 3\ntrap(1)\ntrap(2)\nyield R0\nhalt\n";
    let (_, r) = run(&assert_round_trip(src));
    assert!(r.success, "{}", r.error_message);
    assert_eq!(r.yielded_values, vec![0]);
    // Two-operand form still falls through.
    let (_, r) = run(&rosetta::compile("if R0: goto 2\nyield R0\nhalt\n").unwrap());
    assert_eq!(r.yielded_values, vec![0]);
}

#[test]
fn loop_counts_down() {
    // X_LOOP decrements R1 and jumps back while it is still nonzero.
    let mut vm = ScrawlVM::new();
    vm.registers.set_reg(1, 3);
    let r = vm.execute(&assert_round_trip("yield R1\nloop R1: goto 0\nhalt\n"));
    assert!(r.success, "{}", r.error_message);
    assert_eq!(r.yielded_values, vec![3, 2, 1]);
}

#[test]
fn restore_chain_reduce_and_cas_use_the_vm_layout() {
    let mut vm = ScrawlVM::new();
    vm.registers.set_reg(5, 10);
    vm.registers.set_treg(
        0,
        scrawl::registers::Tensor::new(vec![1.0, 2.0, 6.0], vec![3]).unwrap(),
    );
    let src = "state.snapshot(snapshot_1, R5)\n\
               R6 = state.compare_and_swap(R5, expected=10, new=99)\n\
               R7 = state.restore(snapshot_1)\n\
               CR2 = identity.derive(seed=0xCAFE, depth=16)\n\
               R8 = identity.chain(CR2)\n\
               TR1 = tensor.reduce(TR0, op=MEAN)\n\
               TR2 = tensor.reduce(TR0, axis=0, op=MAX)\n\
               halt\n";
    let r = vm.execute(&assert_round_trip(src));
    assert!(r.success, "{}", r.error_message);
    assert_eq!(vm.registers.get_reg(5), 99);
    assert_eq!(vm.registers.get_reg(6), 1);
    assert_eq!(vm.registers.get_reg(7), 10);
    assert_eq!(
        vm.registers.get_reg(8),
        IdentityBaseline::new(0xCAFE, 16).chain.len() as u64
    );
    assert!((vm.registers.get_treg(1).unwrap().data[0] - 3.0).abs() < 1e-12);
    assert!((vm.registers.get_treg(2).unwrap().data[0] - 6.0).abs() < 1e-12);
}

#[test]
fn legacy_forms_compile_with_notes() {
    let p = rosetta::compile_program(
        "R0 = state.compare_and_swap(R1, R2)\nCR0 = identity.establish_baseline(pair=(agent_1, agent_2))\n",
    )
    .unwrap();
    assert_eq!(p.notes.len(), 2);
    assert_eq!(rosetta::decompile(&p.instructions), "R0 = state.compare_and_swap(R1, R2)\nCR0 = identity.establish_baseline(pair=(agent_1, agent_2))\n");
}

#[test]
fn macros_expand_in_full() {
    let insts = rosetta::compile("state_checkpoint(1, R5)").unwrap();
    assert_eq!(
        rosetta::decompile(&insts),
        "state.lock(resource_1, timeout_ms=5000)\nstate.snapshot(snapshot_1, R5)\nstate.unlock(resource_1)\n"
    );
    let insts = rosetta::compile(
        "CR0 = identity.derive(seed=0xCAFE, depth=16)\nidentity_check(CR0, R1)\nhalt",
    )
    .unwrap();
    assert_eq!(insts.len(), 4);
    let (vm, r) = run(&insts);
    assert!(r.success);
    assert_eq!(
        vm.registers.get_reg(1),
        u64::from_le_bytes(IdentityBaseline::new(0xCAFE, 16).fingerprint)
    );
}

#[test]
fn v1_1_call_and_func_targets_compile() {
    assert_eq!(
        bytes_of("R2 = call func_0005([])"),
        bytes_of("R2 = call 5()")
    );
    assert_eq!(
        rosetta::decompile(&rosetta::compile("R2 = call func_000A([R1, R3])").unwrap()),
        "R2 = call 10(R1, R3)\n"
    );
}

#[test]
fn errors_name_the_line() {
    let e = rosetta::compile("halt\nnop\nR1 = tensor.einsum(TR0, expr=ij,jk->ik)\n").unwrap_err();
    assert_eq!(e.line, 3);
    assert!(e.message.contains("string operand"), "{}", e.message);
}

#[test]
fn evict_out_of_bank_traps_instead_of_panicking() {
    let (_, r) = run(&rosetta::compile("state.evict(addr=64)").unwrap());
    assert!(!r.success);
    assert!(r.error_message.contains("outside the tensor bank"));
}

// ── v1.4 labels ──

#[test]
fn countdown_example_uses_labels_and_yields_3_2_1_0() {
    let insts = assert_round_trip(&example("countdown.rosetta"));
    assert_eq!(insts.len(), 7);
    let (_, r) = run(&insts);
    assert!(r.success, "{}", r.error_message);
    assert_eq!(r.yielded_values, vec![3, 2, 1, 0]);
}

#[test]
fn labels_compile_to_the_same_bytes_as_instruction_numbers() {
    let labelled = "top:\nyield R1\nloop R1: goto top\nif R1: goto bad else: goto end\nbad:\ntrap(1)\nend:\nhalt\n";
    let numbered = "yield R1\nloop R1: goto 0\nif R1: goto 3 else: goto 4\ntrap(1)\nhalt\n";
    let a = rosetta::compile(labelled).unwrap();
    let b = rosetta::compile(numbered).unwrap();
    assert_eq!(rosetta::encode(&a), rosetta::encode(&b));
}

#[test]
fn labels_count_macro_expansions_and_point_forward() {
    // state_checkpoint expands to three instructions, so `after` is index 4.
    let src = "if R0: goto after\nstate_checkpoint(R2, R3)\nafter:\nhalt\n";
    let insts = rosetta::compile(src).unwrap();
    assert_eq!(insts.len(), 5);
    assert_eq!(
        hex(&instruction_bytes(&insts[0])),
        bytes_of("if R0: goto 4")
    );
}

#[test]
fn call_targets_can_be_labels() {
    let src = "R2 = call double_check(R1)\nyield R2\nhalt\ndouble_check:\nR2 = identity.verify(CR0, R0)\nreturn\n";
    let insts = assert_round_trip(src);
    assert_eq!(
        bytes_of("R2 = call 3(R1)"),
        hex(&instruction_bytes(&insts[0]))
    );
    let text = rosetta::decompile(&insts);
    assert!(text.starts_with("R2 = call L3(R1)\n"), "{}", text);
    assert!(
        text.contains("\nL3:\nR2 = identity.verify(CR0, R0)\n"),
        "{}",
        text
    );
}

#[test]
fn decompiler_generates_labels_only_for_targets_inside_the_program() {
    let insts = rosetta::compile("if R0: goto 2 else: goto 9\nnop\nhalt\n").unwrap();
    assert_eq!(
        rosetta::decompile(&insts),
        "if R0: goto L2 else: goto 9\nnop\nL2:\nhalt\n"
    );
    // A target equal to the program length (just past the end) gets a label too.
    let insts = rosetta::compile("loop R1: goto 1\n").unwrap();
    assert_eq!(rosetta::decompile(&insts), "loop R1: goto L1\nL1:\n");
    assert_round_trip("loop R1: goto 1\n");
    // decompile_instruction alone stays numeric.
    assert_eq!(rosetta::decompile_instruction(&insts[0]), "loop R1: goto 1");
}

#[test]
fn label_errors_name_the_line() {
    let e = rosetta::compile("halt\nif R0: goto nowhere\n").unwrap_err();
    assert_eq!(e.line, 2);
    assert!(
        e.message.contains("undefined label 'nowhere'"),
        "{}",
        e.message
    );

    let e = rosetta::compile("a:\nnop\na:\nhalt\n").unwrap_err();
    assert_eq!(e.line, 3);
    assert!(
        e.message.contains("already defined on line 1"),
        "{}",
        e.message
    );

    for (src, why) in [
        ("halt:\n", "keyword"),
        ("R7:\n", "register"),
        ("func_00A:\n", "numeric call target"),
    ] {
        let e = rosetta::compile(src).unwrap_err();
        assert!(e.message.contains(why), "{}: {}", src, e.message);
    }
}

#[test]
fn unused_label_is_a_note_and_comments_are_ignored() {
    let p = rosetta::compile_program("spare:   # never jumped to\nhalt  # goto nowhere\n").unwrap();
    assert_eq!(p.instructions.len(), 1);
    assert_eq!(p.notes.len(), 1);
    assert_eq!(p.notes[0].line, 1);
    assert!(p.notes[0].message.contains("never used"));
}

#[test]
fn labels_do_not_touch_dotted_calls_or_strings() {
    // `lex.call(` is not a `call` statement, and the phrase is not scanned.
    let a = rosetta::compile("lex.call(\"Heartbeat at Cafe\")\n").unwrap();
    assert_eq!(a.len(), 1);
    assert_eq!(a[0].opcode, Opcode::Lexicon(LexiconOp::Call));
}

#[test]
fn non_ascii_text_is_not_mangled_by_label_resolution() {
    // The error must quote the line exactly as written.
    let e = rosetta::compile("yield R1 é\n").unwrap_err();
    assert_eq!(e.text, "yield R1 é");
}
