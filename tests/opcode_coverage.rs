use scrawl::opcodes::{all_base_opcodes, all_linalg_opcodes, all_scalar_opcodes, Opcode};
use scrawl::vm::{implemented_opcodes, unimplemented_opcodes};

#[test]
fn base_isa_is_84_opcodes() {
    assert_eq!(all_base_opcodes().len(), 84);
}

#[test]
fn all_84_base_opcodes_are_implemented() {
    let impld: Vec<Opcode> = implemented_opcodes()
        .into_iter()
        .filter(|o| !matches!(o, Opcode::Lexicon(_) | Opcode::Scalar(_) | Opcode::LinAlg(_)))
        .collect();
    let unimpl = unimplemented_opcodes();
    assert_eq!(impld.len(), 84);
    assert!(unimpl.is_empty(), "unimplemented: {:?}", unimpl);
}

#[test]
fn lex_call_is_implemented_but_not_a_base_opcode() {
    assert!(implemented_opcodes().iter().any(|o| matches!(o, Opcode::Lexicon(_))));
    assert!(all_base_opcodes().iter().all(|o| !matches!(o, Opcode::Lexicon(_))));
}

#[test]
fn scalar_and_linalg_extension_opcodes_are_implemented() {
    let scalars = all_scalar_opcodes();
    assert_eq!(scalars.len(), 15);
    let linalgs = all_linalg_opcodes();
    assert_eq!(linalgs.len(), 15);
    let impld = implemented_opcodes();
    for op in scalars.into_iter().chain(linalgs) {
        assert!(impld.contains(&op), "{} should be implemented", op.mnemonic());
        assert!(!all_base_opcodes().contains(&op));
    }
}
