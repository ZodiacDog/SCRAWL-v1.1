//! ROSETTA v1.4: text compiler and decompiler for SCRAWL.
//!
//! ROSETTA ("Readable Output System for Evaluating Transparent Transactions in
//! Agents") is SCRAWL's readable text form. This module compiles ROSETTA text
//! to SCRAWL [`Instruction`]s and SYNAPSE frames, and decompiles them back to
//! canonical text. It is the first ROSETTA compiler published in this
//! repository and has no runtime dependencies.
//!
//! * The ROSETTA v1.1 text forms (the patterns of the unpublished Python
//!   `rosetta.py`) are accepted, so existing `.rosetta` programs keep compiling.
//! * The readable forms chosen on 2026-12-04 are added:
//!   `consensus.vote(proposal=1, agent=0, vote=APPROVE)` (every field named, any
//!   order) and the Darmok idiom line `lex.call("Heartbeat at Cafe")`.
//! * Where the v1.1 operand order disagreed with what the v1.2 VM reads, the
//!   compiler emits the order the VM executes, so the text says what runs.
//!   See `docs/ROSETTA.md` for the full list.
//! * Any instruction can also be written raw as `MNEMONIC(operands)`, for
//!   example `X_FORK(1, 2)`. The decompiler falls back to that form when an
//!   instruction's operands do not fit a readable form, so every decoded
//!   instruction round-trips byte for byte.
//! * v1.4: labels. A line `top:` names the next instruction; `goto top`,
//!   `loop R1: goto top` and `call top` resolve to its index. The decompiler
//!   writes generated labels (`L3:`) for jump targets inside the program.
//!
//! ```rust
//! use scrawl::rosetta;
//! use scrawl::vm::ScrawlVM;
//!
//! let program = rosetta::compile(
//!     "CR0 = identity.derive(seed=0xCAFE, depth=16)\n\
//!      R1 = identity.verify(CR0, R0)\n\
//!      yield R1\n\
//!      halt\n",
//! )
//! .unwrap();
//! let result = ScrawlVM::new().execute(&program);
//! assert_eq!(result.yielded_values, vec![1]);
//! assert_eq!(rosetta::decompile_instruction(&program[2]), "yield R1");
//! ```
//!
//! SCRAWL created by M. L. McKnight / ML Innovations Research Lab, 2026.
//! ROSETTA v1.3/v1.4 compiler: Korg (AI assistant, Grok Bot), contributor.

use std::fmt;

use crate::idioms;
use crate::opcodes::*;
use crate::synapse::{Instruction, Operand, SynapseDecoder, SynapseEncoder, SYNAPSE_FLAG_LEXICON};

/// Version of the ROSETTA text language implemented here.
pub const ROSETTA_VERSION: &str = "1.6";

/// Register bank sizes in the v1.2 VM (`registers.rs`): R0-R255, TR0-TR63, CR0-CR15.
pub const GENERAL_REGISTERS: i64 = 256;
pub const TENSOR_REGISTERS: i64 = 64;
pub const CONTEXT_REGISTERS: i64 = 16;

// ═══════════════════════════════════════════════════════════════
// MODE NAMES (value = index), as in ROSETTA v1.1
// ═══════════════════════════════════════════════════════════════

pub const COMPOSE_MODES: &[&str] = &["DOT", "HADAMARD", "OUTER", "CONCAT", "KRONECKER"];
pub const DECOMPOSE_METHODS: &[&str] = &["SVD", "QR", "EIGEN", "IDENTITY", "LU", "CHOLESKY"];
pub const TRANSFORM_OPS: &[&str] = &[
    "TRANSPOSE", "RELU", "SIGMOID", "TANH", "GELU", "SOFTMAX",
    "EXP", "LOG", "SQRT", "ABS", "NEG", "DFT", "FFT",
];
pub const DTYPE_NAMES: &[&str] = &[
    "F32", "F16", "I32", "I16", "I8", "U8", "BOOL", "F64", "BF16", "I64",
];
pub const REDUCE_OPS: &[&str] = &["SUM", "MEAN", "MAX", "MIN", "PROD"];
pub const QUANTIZE_SCHEMES: &[&str] = &["NEAREST", "STOCHASTIC", "SYMMETRIC", "ASYMMETRIC"];
pub const NORM_MODES: &[&str] = &["L1", "L2", "INF", "BATCH", "LAYER"];
pub const COMPARE_MODES: &[&str] = &["EQ", "NE", "LT", "LE", "GT", "GE"];
pub const MASK_MODES: &[&str] = &["CAUSAL", "SPARSE", "BLOCK", "CUSTOM", "PADDING"];
pub const POOL_MODES: &[&str] = &["MEAN", "MAX", "WEIGHTED"];
pub const SYNC_MODES: &[&str] = &["BARRIER", "BROADCAST", "REDUCE", "ALLREDUCE"];
pub const VOTE_VALUES: &[&str] = &["APPROVE", "REJECT", "ABSTAIN"];
pub const COMPLEX_OPS: &[&str] = &["ADD", "SUB", "MUL", "MATMUL", "CONJ", "ABS", "INV", "SOLVE", "EXP"];

// ═══════════════════════════════════════════════════════════════
// ERRORS AND NOTES
// ═══════════════════════════════════════════════════════════════

/// A ROSETTA line that cannot be compiled. Compilation is always strict:
/// a line is never silently dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileError {
    /// 1-based line number in the source (0 when compiling a single line).
    pub line: usize,
    /// The offending source line, trimmed.
    pub text: String,
    pub message: String,
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "line {}: cannot compile '{}': {}",
            self.line, self.text, self.message
        )
    }
}

impl std::error::Error for CompileError {}

/// Something the compiler accepted but wants a reader to know about
/// (a legacy form, a field that is not carried, a form the VM traps on).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Note {
    pub line: usize,
    pub message: String,
}

/// Result of compiling a whole program.
#[derive(Debug, Clone)]
pub struct Program {
    pub instructions: Vec<Instruction>,
    pub notes: Vec<Note>,
}

// ═══════════════════════════════════════════════════════════════
// FORM TABLE
// ═══════════════════════════════════════════════════════════════

/// One readable text form for an opcode.
///
/// A template is literal text with placeholders `{N:KIND}`, where `N` is the
/// operand index on the wire and `KIND` is how it is written. A space in a
/// template matches any whitespace (including none); whitespace around
/// punctuation is optional.
#[derive(Debug, Clone, Copy)]
pub struct Form {
    pub opcode: Opcode,
    pub template: &'static str,
    /// `Some(reason)` for a form kept for compatibility. The reason is
    /// reported as a [`Note`] when the form is compiled.
    pub legacy: Option<&'static str>,
}

const fn f(opcode: Opcode, template: &'static str) -> Form {
    Form {
        opcode,
        template,
        legacy: None,
    }
}

const fn legacy(opcode: Opcode, template: &'static str, why: &'static str) -> Form {
    Form {
        opcode,
        template,
        legacy: Some(why),
    }
}

use Opcode::{
    Attention as A, Consensus as C, Execution as X, Identity as I, LinAlg as LA, Scalar as SC,
    State as S, Tensor as T,
};

/// Every template form, in the order the decompiler prefers them.
/// `C_VOTE`, `LEX_CALL` and `T_EINSUM` are handled separately (see module docs).
pub const FORMS: &[Form] = &[
    // ── Tensor ──
    f(T(TensorOp::Compose), "{0:TR} = tensor.compose({1:TR}, {2:TR}, mode={3:COMPOSE})"),
    f(T(TensorOp::Decompose), "{0:TR} = tensor.decompose({1:TR}, method={2:DECOMPOSE})"),
    f(T(TensorOp::Transform), "{0:TR} = tensor.transform({1:TR}, op={2:TRANSFORM})"),
    f(T(TensorOp::Reshape), "{0:TR} = tensor.reshape({1:TR}, shape={2:DIMS})"),
    f(T(TensorOp::Slice), "{0:TR} = tensor.slice({1:TR}, ranges={2:RANGES})"),
    f(T(TensorOp::Slice), "{0:TR} = tensor.slice({1:TR}, ranges={2:RANGES}, steps={3:DIMS})"),
    f(T(TensorOp::Reduce), "{0:TR} = tensor.reduce({1:TR}, op={2:REDUCE})"),
    f(T(TensorOp::Reduce), "{0:TR} = tensor.reduce({1:TR}, axis={3:INT}, op={2:REDUCE})"),
    f(T(TensorOp::Quantize), "{0:TR} = tensor.quantize({1:TR}, bits={2:INT}, scheme={3:QUANTIZE})"),
    f(T(TensorOp::Broadcast), "{0:TR} = tensor.broadcast({1:TR}, shape={2:DIMS})"),
    f(T(TensorOp::Fill), "{0:TR} = tensor.fill(value={1:FLOAT})"),
    f(T(TensorOp::Copy), "{0:TR} = tensor.copy({1:TR})"),
    f(T(TensorOp::Compare), "{0:R} = tensor.compare({1:TR}, {2:TR}, op={3:COMPARE})"),
    f(T(TensorOp::Compare), "{0:R} = tensor.compare({1:TR}, {2:TR})"),
    f(T(TensorOp::Convert), "{0:TR} = tensor.convert({1:TR}, dtype={2:DTYPE})"),
    f(T(TensorOp::Norm), "{0:TR} = tensor.normalize({1:TR}, mode={2:NORM})"),
    f(T(TensorOp::Random), "{0:TR} = tensor.random(shape={1:DIMS}, dist={2:INT})"),
    f(T(TensorOp::Einsum), "{0:TR} = tensor.einsum({1:STR}, {2:TR})"),
    f(T(TensorOp::Einsum), "{0:TR} = tensor.einsum({1:STR}, {2:TR}, {3:TR})"),
    f(T(TensorOp::Einsum), "{0:TR} = tensor.einsum({1:STR}, {2:TR}, {3:TR}, {4:TR})"),
    // ── Attention ──
    f(A(AttentionOp::Route), "{3:TR} = attention.route(q={0:TR}, k={1:TR}, v={2:TR})"),
    f(A(AttentionOp::Mask), "{0:TR} = attention.mask({1:TR}, mode={2:MASK})"),
    f(A(AttentionOp::Focus), "attention.focus({0:TR}, indices={1:TR}, weight={2:FLOAT})"),
    f(A(AttentionOp::Scatter), "attention.scatter({0:TR}, agents={1:AGENTS}, dst={2:TR})"),
    f(A(AttentionOp::Gather), "{0:TR} = attention.gather(agents={1:AGENTS}, src={2:TR})"),
    f(A(AttentionOp::Cross), "{2:TR} = attention.cross(q={0:TR}, kv={1:TR}, agent={3:INT})"),
    f(A(AttentionOp::SelfAttn), "{1:TR} = attention.self({0:TR})"),
    f(A(AttentionOp::MultiHead), "{1:TR} = attention.multi_head({0:TR}, heads={2:INT})"),
    f(A(AttentionOp::Sparse), "{3:TR} = attention.sparse(q={0:TR}, k={1:TR}, v={2:TR})"),
    f(A(AttentionOp::Linear), "{2:TR} = attention.linear(q={0:TR}, k={1:TR})"),
    f(A(AttentionOp::Flash), "{3:TR} = attention.flash(q={0:TR}, k={1:TR}, v={2:TR})"),
    f(A(AttentionOp::Window), "{1:TR} = attention.window({0:TR}, size={2:INT})"),
    f(A(AttentionOp::Pool), "{1:TR} = attention.pool({0:TR}, mode={2:POOL})"),
    f(A(AttentionOp::TopK), "{1:TR} = attention.topk({0:TR}, k={2:INT})"),
    // ── Execution ──
    f(X(ExecutionOp::Nop), "nop"),
    f(X(ExecutionOp::Halt), "halt"),
    f(X(ExecutionOp::Yield), "yield {0:R}"),
    f(X(ExecutionOp::Abort), "abort(error={0:INT}, context={1:R})"),
    f(X(ExecutionOp::Abort), "abort"),
    f(X(ExecutionOp::Branch), "if {0:R}: goto {1:INT} else: goto {2:INT}"),
    f(X(ExecutionOp::Branch), "if {0:R}: goto {1:INT}"),
    f(X(ExecutionOp::Loop), "loop {0:R}: goto {1:INT}"),
    f(X(ExecutionOp::Call), "{2:R} = call {0:TARGET}({1:ARGS})"),
    f(X(ExecutionOp::Call), "call {0:TARGET}"),
    f(X(ExecutionOp::Return), "return {0:R}"),
    f(X(ExecutionOp::Return), "return"),
    f(X(ExecutionOp::Fork), "execution.fork(branches={0:INT}, targets={1:INT})"),
    f(X(ExecutionOp::Join), "execution.join(barrier={0:INT}, timeout_ms={1:INT})"),
    f(X(ExecutionOp::Trap), "trap({0:INT})"),
    f(X(ExecutionOp::Trap), "trap"),
    f(X(ExecutionOp::Resume), "execution.resume({0:R})"),
    f(X(ExecutionOp::Spawn), "execution.spawn({0:R}, entry={1:INT})"),
    f(X(ExecutionOp::Kill), "execution.kill({0:R})"),
    f(X(ExecutionOp::Sleep), "execution.sleep({0:INT}ms)"),
    f(X(ExecutionOp::Wake), "execution.wake({0:R})"),
    // ── State ──
    f(S(StateOp::Sync), "state.sync(agents={0:AGENTS}, mode={1:SYNC})"),
    f(S(StateOp::Lock), "state.lock({0:RESOURCE}, timeout_ms={1:INT})"),
    f(S(StateOp::Unlock), "state.unlock({0:RESOURCE})"),
    f(S(StateOp::Delta), "{0:R} = state.compute_delta({1:R}, {2:R})"),
    f(S(StateOp::Apply), "{0:R} = state.apply_delta({1:R}, {2:R})"),
    f(S(StateOp::Snapshot), "state.snapshot({0:SNAPSHOT}, {1:R})"),
    f(S(StateOp::Restore), "{1:R} = state.restore({0:SNAPSHOT})"),
    f(S(StateOp::Publish), "state.publish({0:R}, topic={1:INT})"),
    f(S(StateOp::Subscribe), "state.subscribe(topic={0:INT}, handler={1:INT})"),
    f(S(StateOp::Watch), "state.watch({0:R}, condition={1:INT}, handler={2:INT})"),
    f(S(StateOp::Cas), "{3:R} = state.compare_and_swap({0:R}, expected={1:INT}, new={2:INT})"),
    legacy(
        S(StateOp::Cas),
        "{0:R} = state.compare_and_swap({1:R}, {2:R})",
        "ROSETTA v1.1 three-operand compare_and_swap: the v1.2 VM needs (reg, expected, new, result) and traps on it; \
         write R3 = state.compare_and_swap(R0, expected=E, new=N)",
    ),
    f(S(StateOp::Load), "{0:R} = state.load(addr={1:INT})"),
    f(S(StateOp::Store), "state.store(addr={0:INT}, {1:R})"),
    f(S(StateOp::Evict), "state.evict(addr={0:INT})"),
    f(S(StateOp::Prefetch), "state.prefetch(addr={0:INT})"),
    // ── Consensus (C_VOTE is handled separately) ──
    f(C(ConsensusOp::Propose), "consensus.propose(proposal_{0:INT}, data={1:R}, agents={2:AGENTS})"),
    f(C(ConsensusOp::Commit), "{1:R} = consensus.commit(proposal_{0:INT})"),
    f(C(ConsensusOp::Reject), "consensus.reject(proposal_{0:INT}, reason={1:INT})"),
    f(C(ConsensusOp::Reject), "consensus.reject(proposal_{0:INT})"),
    f(C(ConsensusOp::Quorum), "consensus.quorum(proposal_{0:INT}, threshold={1:FLOAT})"),
    f(C(ConsensusOp::Escalate), "consensus.escalate(proposal_{0:INT}, level={1:INT})"),
    f(C(ConsensusOp::Timeout), "consensus.timeout(proposal_{0:INT}, ms={1:INT})"),
    f(C(ConsensusOp::Revoke), "consensus.revoke(proposal_{0:INT})"),
    f(C(ConsensusOp::Delegate), "consensus.delegate(proposal_{0:INT}, to={1:INT})"),
    f(C(ConsensusOp::Audit), "{1:R} = consensus.audit(proposal_{0:INT})"),
    f(C(ConsensusOp::Veto), "consensus.veto(proposal_{0:INT}, reason={1:INT})"),
    f(C(ConsensusOp::Ratify), "consensus.ratify(proposal_{0:INT})"),
    // ── Identity ──
    f(I(IdentityOp::Derive), "{0:CR} = identity.derive(seed={1:HEX}, depth={2:INT})"),
    f(I(IdentityOp::Verify), "{2:R} = identity.verify({0:CR}, {1:R})"),
    f(I(IdentityOp::Baseline), "{0:CR} = identity.establish_baseline(seed={1:HEX}, depth={2:INT})"),
    legacy(
        I(IdentityOp::Baseline),
        "{0:CR} = identity.establish_baseline(pair={1:PAIR})",
        "ROSETTA v1.1 pair form of establish_baseline: the v1.2 VM runs I_BASELINE like I_DERIVE \
         (cr, seed, depth) and traps on it; write CR0 = identity.establish_baseline(seed=S, depth=D)",
    ),
    f(I(IdentityOp::Reconstruct), "{0:CR} = identity.reconstruct({1:CR}, delta={2:R})"),
    f(I(IdentityOp::Rotate), "{0:CR} = identity.rotate({1:CR}, params={2:R})"),
    f(I(IdentityOp::Challenge), "identity.challenge({0:CR}, nonce={1:INT})"),
    f(I(IdentityOp::Respond), "identity.respond({0:CR}, proof={1:R})"),
    f(I(IdentityOp::Bind), "identity.bind({0:CR}, data={1:R})"),
    f(I(IdentityOp::Unbind), "identity.unbind({0:CR}, data={1:R})"),
    f(I(IdentityOp::Fingerprint), "{0:R} = identity.fingerprint({1:CR})"),
    f(I(IdentityOp::Chain), "{1:R} = identity.chain({0:CR})"),
    f(I(IdentityOp::Chain), "{1:R} = identity.chain({0:CR}, depth={2:INT})"),
    f(I(IdentityOp::Split), "{0:CR} = identity.split(n={1:INT}, threshold={2:INT})"),
    // ── Scalar Arithmetic (v1.5 extension: 0x70–0x7E) ──
    f(SC(ScalarOp::Add), "{0:R} = scalar.add({1:R}, {2:R})"),
    f(SC(ScalarOp::Sub), "{0:R} = scalar.sub({1:R}, {2:R})"),
    f(SC(ScalarOp::Mul), "{0:R} = scalar.mul({1:R}, {2:R})"),
    f(SC(ScalarOp::Div), "{0:R} = scalar.div({1:R}, {2:R})"),
    f(SC(ScalarOp::Div), "{0:R} = scalar.div({1:R}, {2:R}, unsigned={3:INT})"),
    f(SC(ScalarOp::Mod), "{0:R} = scalar.mod({1:R}, {2:R})"),
    f(SC(ScalarOp::Mod), "{0:R} = scalar.mod({1:R}, {2:R}, unsigned={3:INT})"),
    f(SC(ScalarOp::FAdd), "{0:R} = scalar.fadd({1:R}, {2:R})"),
    f(SC(ScalarOp::FSub), "{0:R} = scalar.fsub({1:R}, {2:R})"),
    f(SC(ScalarOp::FMul), "{0:R} = scalar.fmul({1:R}, {2:R})"),
    f(SC(ScalarOp::FDiv), "{0:R} = scalar.fdiv({1:R}, {2:R})"),
    f(SC(ScalarOp::FNeg), "{0:R} = scalar.fneg({1:R})"),
    f(SC(ScalarOp::FSqrt), "{0:R} = scalar.fsqrt({1:R})"),
    f(SC(ScalarOp::I2F), "{0:R} = scalar.i2f({1:R})"),
    f(SC(ScalarOp::F2I), "{0:R} = scalar.f2i({1:R})"),
    f(SC(ScalarOp::FCmp), "{0:R} = scalar.fcmp({1:R}, {2:R}, op={3:COMPARE})"),
    f(SC(ScalarOp::FLoad), "{0:R} = scalar.fload({1:FLOAT})"),
    // ── VecMatrix Linear Algebra (v1.6 extension: 0x80–0x8E) ──
    f(LA(LinAlgOp::Solve), "{0:TR} = linalg.solve({1:TR}, {2:TR})"),
    f(LA(LinAlgOp::LstSq), "{0:TR} = linalg.lstsq({1:TR}, {2:TR})"),
    f(LA(LinAlgOp::Inv), "{0:TR} = linalg.inv({1:TR})"),
    f(LA(LinAlgOp::Pinv), "{0:TR} = linalg.pinv({1:TR})"),
    f(LA(LinAlgOp::NullSpace), "{0:TR} = linalg.nullspace({1:TR})"),
    f(LA(LinAlgOp::ColSpace), "{0:TR} = linalg.colspace({1:TR})"),
    f(LA(LinAlgOp::RowSpace), "{0:TR} = linalg.rowspace({1:TR})"),
    f(LA(LinAlgOp::GramSchmidt), "{0:TR} = linalg.gram_schmidt({1:TR})"),
    f(LA(LinAlgOp::MatPow), "{0:TR} = linalg.matpow({1:TR}, exp={2:INT})"),
    f(LA(LinAlgOp::MatExp), "{0:TR} = linalg.matexp({1:TR})"),
    f(LA(LinAlgOp::MatLog), "{0:TR} = linalg.matlog({1:TR})"),
    f(LA(LinAlgOp::Det), "{0:R} = linalg.det({1:TR})"),
    f(LA(LinAlgOp::Trace), "{0:R} = linalg.trace({1:TR})"),
    f(LA(LinAlgOp::Rank), "{0:R} = linalg.rank({1:TR})"),
    f(LA(LinAlgOp::ComplexOp), "{0:TR} = linalg.complex({1:TR}, {2:TR}, op={3:COMPLEX})"),
];

/// The canonical vote form (operands on the wire: proposal, agent, vote).
pub const VOTE_FORM: &str = "consensus.vote(proposal={0:INT}, agent={1:INT}, vote={2:VOTE})";
/// The ROSETTA v1.1 positional vote form, kept with its v1.1 meaning.
pub const LEGACY_VOTE_FORM: &str =
    "consensus.vote(proposal_{0:INT}, vote={1:VOTE}, evidence={2:R})";

const LEGACY_VOTE_NOTE: &str = "legacy ROSETTA v1.1 vote form: compiled to (proposal, vote, evidence) as in v1.1, \
     which the v1.2 VM reads as (proposal, agent, vote); write consensus.vote(proposal=N, agent=A, vote=V)";

// ═══════════════════════════════════════════════════════════════
// OPERAND KINDS
// ═══════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    R,
    Tr,
    Cr,
    Int,
    Hex,
    Float,
    Str,
    Mode(&'static [&'static str]),
    Agents,
    Dims,
    Ranges,
    Pair,
    Snapshot,
    Resource,
    Target,
    Args,
}

impl Kind {
    fn from_name(name: &str) -> Option<Kind> {
        Some(match name {
            "R" => Kind::R,
            "TR" => Kind::Tr,
            "CR" => Kind::Cr,
            "INT" => Kind::Int,
            "HEX" => Kind::Hex,
            "FLOAT" => Kind::Float,
            "STR" => Kind::Str,
            "AGENTS" => Kind::Agents,
            "DIMS" => Kind::Dims,
            "RANGES" => Kind::Ranges,
            "PAIR" => Kind::Pair,
            "SNAPSHOT" => Kind::Snapshot,
            "RESOURCE" => Kind::Resource,
            "TARGET" => Kind::Target,
            "ARGS" => Kind::Args,
            "COMPOSE" => Kind::Mode(COMPOSE_MODES),
            "DECOMPOSE" => Kind::Mode(DECOMPOSE_METHODS),
            "TRANSFORM" => Kind::Mode(TRANSFORM_OPS),
            "DTYPE" => Kind::Mode(DTYPE_NAMES),
            "REDUCE" => Kind::Mode(REDUCE_OPS),
            "QUANTIZE" => Kind::Mode(QUANTIZE_SCHEMES),
            "NORM" => Kind::Mode(NORM_MODES),
            "COMPARE" => Kind::Mode(COMPARE_MODES),
            "MASK" => Kind::Mode(MASK_MODES),
            "POOL" => Kind::Mode(POOL_MODES),
            "COMPLEX" => Kind::Mode(COMPLEX_OPS),
            "SYNC" => Kind::Mode(SYNC_MODES),
            "VOTE" => Kind::Mode(VOTE_VALUES),
            _ => return None,
        })
    }

    fn bank(self) -> Option<(&'static str, i64)> {
        match self {
            Kind::R | Kind::Args => Some(("R", GENERAL_REGISTERS)),
            Kind::Tr => Some(("TR", TENSOR_REGISTERS)),
            Kind::Cr => Some(("CR", CONTEXT_REGISTERS)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Seg {
    Lit(&'static str),
    Ph(usize, Kind),
}

fn parse_template(t: &'static str) -> Vec<Seg> {
    let mut segs = Vec::new();
    let mut rest = t;
    while !rest.is_empty() {
        match rest.find('{') {
            Some(0) => {
                let end = rest
                    .find('}')
                    .expect("unclosed placeholder in ROSETTA template");
                let inner = &rest[1..end];
                let (idx, kind) = inner.split_once(':').expect("placeholder needs N:KIND");
                let idx: usize = idx.parse().expect("placeholder index");
                let kind = Kind::from_name(kind).unwrap_or_else(|| panic!("unknown kind {}", kind));
                segs.push(Seg::Ph(idx, kind));
                rest = &rest[end + 1..];
            }
            Some(n) => {
                segs.push(Seg::Lit(&rest[..n]));
                rest = &rest[n..];
            }
            None => {
                segs.push(Seg::Lit(rest));
                rest = "";
            }
        }
    }
    segs
}

fn placeholder_count(segs: &[Seg]) -> usize {
    segs.iter()
        .filter_map(|s| match s {
            Seg::Ph(i, _) => Some(*i + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

// ═══════════════════════════════════════════════════════════════
// SCANNING
// ═══════════════════════════════════════════════════════════════

fn skip_ws(s: &str, pos: &mut usize) {
    while let Some(c) = s[*pos..].chars().next() {
        if c.is_whitespace() {
            *pos += c.len_utf8();
        } else {
            break;
        }
    }
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn match_lit(lit: &str, s: &str, pos: &mut usize) -> bool {
    for c in lit.chars() {
        if c == ' ' {
            skip_ws(s, pos);
            continue;
        }
        if !is_word(c) {
            skip_ws(s, pos);
        }
        if s[*pos..].starts_with(c) {
            *pos += c.len_utf8();
        } else {
            return false;
        }
        if !is_word(c) {
            skip_ws(s, pos);
        }
    }
    true
}

/// Take a run of characters matching `pred`.
fn take<'a>(s: &'a str, pos: &mut usize, pred: impl Fn(char) -> bool) -> &'a str {
    let start = *pos;
    while let Some(c) = s[*pos..].chars().next() {
        if pred(c) {
            *pos += c.len_utf8();
        } else {
            break;
        }
    }
    &s[start..*pos]
}

/// Parse an integer literal: decimal, `0x` hex, optional leading `-`.
pub fn parse_int(tok: &str) -> Option<i64> {
    let (neg, body) = match tok.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, tok),
    };
    let v = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        if h.is_empty() {
            return None;
        }
        u64::from_str_radix(h, 16).ok()? as i64
    } else {
        if body.is_empty() || !body.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        body.parse::<i64>().ok()?
    };
    Some(if neg { v.wrapping_neg() } else { v })
}

fn scan_int(s: &str, pos: &mut usize) -> Option<i64> {
    let start = *pos;
    if s[*pos..].starts_with('-') {
        *pos += 1;
    }
    if s[*pos..].starts_with("0x") || s[*pos..].starts_with("0X") {
        *pos += 2;
        take(s, pos, |c| c.is_ascii_hexdigit());
    } else {
        take(s, pos, |c| c.is_ascii_digit());
    }
    parse_int(&s[start..*pos])
}

/// A register token: `R5`, `TR5`, `CR5` or a bare `5` (ROSETTA drops the prefix).
fn parse_reg_token(tok: &str) -> Option<i64> {
    let digits = tok
        .strip_prefix("TR")
        .or_else(|| tok.strip_prefix("CR"))
        .or_else(|| tok.strip_prefix('R'))
        .unwrap_or(tok);
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

fn scan_word<'a>(s: &'a str, pos: &mut usize) -> &'a str {
    take(s, pos, is_word)
}

fn scan_prefixed(s: &str, pos: &mut usize, prefix: &str) -> Option<i64> {
    let save = *pos;
    let tok = scan_word(s, pos);
    let body = tok.strip_prefix(prefix).unwrap_or(tok);
    match parse_int(body) {
        Some(v) if v >= 0 => Some(v),
        _ => {
            *pos = save;
            None
        }
    }
}

fn scan_float(s: &str, pos: &mut usize) -> Option<f64> {
    let tok = take(s, pos, |c| {
        c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '+'
    });
    let v: f64 = tok.parse().ok()?;
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

fn scan_mode(s: &str, pos: &mut usize, table: &[&str]) -> Option<i64> {
    let tok = scan_word(s, pos);
    let up = tok.to_ascii_uppercase();
    if let Some(i) = table.iter().position(|m| *m == up) {
        return Some(i as i64);
    }
    parse_int(tok)
}

/// Comma-separated items between `open` and `close`, each parsed by `item`.
fn scan_seq(
    s: &str,
    pos: &mut usize,
    open: char,
    close: char,
    item: impl Fn(&str, &mut usize) -> Option<Vec<i64>>,
) -> Option<Vec<i64>> {
    if !s[*pos..].starts_with(open) {
        return None;
    }
    *pos += 1;
    let mut out = Vec::new();
    skip_ws(s, pos);
    if s[*pos..].starts_with(close) {
        *pos += 1;
        return Some(out);
    }
    loop {
        skip_ws(s, pos);
        out.extend(item(s, pos)?);
        skip_ws(s, pos);
        if s[*pos..].starts_with(',') {
            *pos += 1;
        } else if s[*pos..].starts_with(close) {
            *pos += 1;
            return Some(out);
        } else {
            return None;
        }
    }
}

fn agent_item(s: &str, pos: &mut usize) -> Option<Vec<i64>> {
    scan_prefixed(s, pos, "agent_").map(|v| vec![v])
}

fn int_item(s: &str, pos: &mut usize) -> Option<Vec<i64>> {
    scan_int(s, pos).map(|v| vec![v])
}

fn range_item(s: &str, pos: &mut usize) -> Option<Vec<i64>> {
    let a = scan_int(s, pos)?;
    skip_ws(s, pos);
    if !s[*pos..].starts_with(':') {
        return None;
    }
    *pos += 1;
    skip_ws(s, pos);
    let b = scan_int(s, pos)?;
    Some(vec![a, b])
}

fn reg_item(s: &str, pos: &mut usize) -> Option<Vec<i64>> {
    parse_reg_token(scan_word(s, pos)).map(|v| vec![v])
}

/// Scan one placeholder value. Returns `Err` for a value that clearly belongs
/// here but is invalid (for example a register outside its bank).
fn scan_value(s: &str, pos: &mut usize, kind: Kind) -> Result<Option<Operand>, String> {
    skip_ws(s, pos);
    let v = match kind {
        Kind::R | Kind::Tr | Kind::Cr => {
            let save = *pos;
            let tok = scan_word(s, pos);
            match parse_reg_token(tok) {
                Some(v) => {
                    let (bank, size) = kind.bank().unwrap();
                    if v >= size {
                        return Err(format!(
                            "{} is outside the {} register bank ({}0-{}{})",
                            tok,
                            bank,
                            bank,
                            bank,
                            size - 1
                        ));
                    }
                    Operand::Int(v)
                }
                None => {
                    *pos = save;
                    return Ok(None);
                }
            }
        }
        Kind::Int | Kind::Hex => match scan_int(s, pos) {
            Some(v) => Operand::Int(v),
            None => return Ok(None),
        },
        Kind::Float => match scan_float(s, pos) {
            Some(v) => Operand::Float(v),
            None => return Ok(None),
        },
        Kind::Str => {
            if !s[*pos..].starts_with('"') {
                return Ok(None);
            }
            let rest = &s[*pos + 1..];
            if let Some(end) = rest.find('"') {
                let inner = rest[..end].to_string();
                *pos += end + 2;
                Operand::Str(inner)
            } else {
                return Err("unterminated string literal".into());
            }
        }
        Kind::Mode(table) => match scan_mode(s, pos, table) {
            Some(v) => Operand::Int(v),
            None => return Ok(None),
        },
        Kind::Snapshot => match scan_prefixed(s, pos, "snapshot_") {
            Some(v) => Operand::Int(v),
            None => return Ok(None),
        },
        Kind::Resource => match scan_prefixed(s, pos, "resource_") {
            Some(v) => Operand::Int(v),
            None => return Ok(None),
        },
        Kind::Target => {
            let save = *pos;
            let tok = scan_word(s, pos);
            let v = match tok.strip_prefix("func_") {
                // ROSETTA v1.1 printed call targets as func_XXXX (hex).
                Some(h) if !h.is_empty() => i64::from_str_radix(h, 16).ok(),
                Some(_) => None,
                None => parse_int(tok),
            };
            match v {
                Some(v) if v >= 0 => Operand::Int(v),
                _ => {
                    *pos = save;
                    return Ok(None);
                }
            }
        }
        Kind::Agents => match scan_seq(s, pos, '[', ']', agent_item) {
            Some(v) => Operand::List(v),
            None => return Ok(None),
        },
        Kind::Dims => match scan_seq(s, pos, '(', ')', int_item) {
            Some(v) => Operand::List(v),
            None => return Ok(None),
        },
        Kind::Ranges => match scan_seq(s, pos, '[', ']', range_item) {
            Some(v) => Operand::List(v),
            None => return Ok(None),
        },
        Kind::Pair => match scan_seq(s, pos, '(', ')', agent_item) {
            Some(v) if v.len() == 2 => Operand::List(v),
            _ => return Ok(None),
        },
        Kind::Args => {
            // Call arguments: `R1, R2`, or ROSETTA v1.1's `[]` / `[R1, R2]`.
            let list = if s[*pos..].starts_with('[') {
                scan_seq(s, pos, '[', ']', reg_item)
            } else {
                let mut out = Vec::new();
                let mut ok = true;
                loop {
                    skip_ws(s, pos);
                    if s[*pos..].starts_with(')') {
                        break;
                    }
                    match reg_item(s, pos) {
                        Some(v) => out.extend(v),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                    skip_ws(s, pos);
                    if s[*pos..].starts_with(',') {
                        *pos += 1;
                    }
                }
                if ok {
                    Some(out)
                } else {
                    None
                }
            };
            match list {
                Some(v) => {
                    if let Some(bad) = v.iter().find(|&&r| r >= GENERAL_REGISTERS) {
                        return Err(format!(
                            "call argument R{} is outside the R register bank (R0-R255)",
                            bad
                        ));
                    }
                    Operand::List(v)
                }
                None => return Ok(None),
            }
        }
    };
    Ok(Some(v))
}

/// Try to match one template against a whole line.
fn match_template(segs: &[Seg], line: &str) -> Result<Option<Vec<Operand>>, String> {
    let mut pos = 0;
    let mut slots: Vec<Option<Operand>> = vec![None; placeholder_count(segs)];
    for seg in segs {
        match *seg {
            Seg::Lit(lit) => {
                if !match_lit(lit, line, &mut pos) {
                    return Ok(None);
                }
            }
            Seg::Ph(i, kind) => match scan_value(line, &mut pos, kind)? {
                Some(v) => slots[i] = Some(v),
                None => return Ok(None),
            },
        }
    }
    skip_ws(line, &mut pos);
    if pos != line.len() {
        return Ok(None);
    }
    Ok(Some(
        slots
            .into_iter()
            .map(|o| o.expect("template covers every operand"))
            .collect(),
    ))
}

// ═══════════════════════════════════════════════════════════════
// CALL-STYLE ARGUMENTS (consensus.vote, lex.call, macros, raw form)
// ═══════════════════════════════════════════════════════════════

/// If `line` is `name(...)` with nothing after the closing parenthesis, return
/// the top-level comma-separated arguments.
fn call_args(line: &str, name: &str) -> Option<Result<Vec<String>, String>> {
    let rest = line.strip_prefix(name)?;
    let rest = rest.trim_start();
    let inner = rest.strip_prefix('(')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut args = Vec::new();
    let mut cur = String::new();
    let mut end = None;
    for (i, c) in inner.char_indices() {
        if in_str {
            cur.push(c);
            if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => {
                in_str = true;
                cur.push(c);
            }
            '(' | '[' => {
                depth += 1;
                cur.push(c);
            }
            ')' if depth == 0 => {
                end = Some(i);
                break;
            }
            ')' | ']' => {
                depth -= 1;
                cur.push(c);
            }
            ',' if depth == 0 => {
                args.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    let end = match end {
        Some(e) => e,
        None => return Some(Err("missing closing ')'".into())),
    };
    if !inner[end + 1..].trim().is_empty() {
        return Some(Err(format!(
            "unexpected text after ')': '{}'",
            inner[end + 1..].trim()
        )));
    }
    let last = cur.trim().to_string();
    if !last.is_empty() || !args.is_empty() {
        args.push(last);
    }
    if args.iter().any(|a| a.is_empty()) {
        return Some(Err("empty argument".into()));
    }
    Some(Ok(args))
}

fn split_named(arg: &str) -> Option<(&str, &str)> {
    let (k, v) = arg.split_once('=')?;
    let k = k.trim();
    if !k.is_empty() && k.chars().all(is_word) {
        Some((k, v.trim()))
    } else {
        None
    }
}

fn whole<T>(tok: &str, f: impl Fn(&str, &mut usize) -> Option<T>) -> Option<T> {
    let mut pos = 0;
    let v = f(tok, &mut pos)?;
    if pos == tok.len() {
        Some(v)
    } else {
        None
    }
}

/// A raw operand: integer, float, or `[int, ...]`.
fn parse_raw_operand(tok: &str) -> Option<Operand> {
    if tok.starts_with('"') && tok.ends_with('"') && tok.len() >= 2 {
        return Some(Operand::Str(tok[1..tok.len() - 1].to_string()));
    }
    if tok.starts_with('[') {
        return whole(tok, |s, p| scan_seq(s, p, '[', ']', int_item)).map(Operand::List);
    }
    if let Some(v) = parse_int(tok) {
        return Some(Operand::Int(v));
    }
    let v: f64 = tok.parse().ok()?;
    Some(Operand::Float(v))
}

fn opcode_from_mnemonic(name: &str) -> Option<Opcode> {
    (0u8..=0xFF)
        .filter_map(Opcode::from_byte)
        .find(|op| op.mnemonic() == name)
}

// ═══════════════════════════════════════════════════════════════
// C_VOTE
// ═══════════════════════════════════════════════════════════════

fn compile_vote(args: &[String], notes: &mut Vec<String>) -> Result<Instruction, String> {
    let vote_op = Opcode::Consensus(ConsensusOp::Vote);
    let positional: Vec<&String> = args.iter().filter(|a| split_named(a).is_none()).collect();
    if !positional.is_empty() {
        // ROSETTA v1.1: consensus.vote(proposal_N, vote=V, evidence=R)
        let segs = parse_template(LEGACY_VOTE_FORM);
        let line = format!("consensus.vote({})", args.join(", "));
        if let Some(ops) = match_template(&segs, &line)? {
            notes.push(LEGACY_VOTE_NOTE.into());
            return Ok(Instruction::new(vote_op, ops));
        }
        return Err("this vote form does not compile: name every field, as in \
                    consensus.vote(proposal=1, agent=0, vote=APPROVE) (the ROSETTA v1.1 \
                    positional form consensus.vote(proposal_N, vote=V, evidence=R) is legacy)"
            .into());
    }
    let (mut prop, mut agent, mut vote) = (None, None, None);
    for arg in args {
        let (k, v) = split_named(arg).unwrap();
        let slot = match k {
            "proposal" => &mut prop,
            "agent" => &mut agent,
            "vote" => &mut vote,
            "evidence" => {
                if parse_reg_token(v)
                    .filter(|r| *r < GENERAL_REGISTERS)
                    .is_none()
                {
                    return Err(format!("evidence must be a register, got '{}'", v));
                }
                notes.push(format!(
                    "evidence={} is accepted for documentation but not carried: the vote layout \
                     (proposal, agent, vote) has no evidence slot",
                    v
                ));
                continue;
            }
            other => {
                return Err(format!(
                    "unknown vote field '{}' (expected proposal, agent, vote, evidence)",
                    other
                ))
            }
        };
        if slot.is_some() {
            return Err(format!("vote field '{}' given twice", k));
        }
        let parsed = match k {
            "proposal" => whole(v, |s, p| scan_prefixed(s, p, "proposal_")),
            "agent" => whole(v, |s, p| scan_prefixed(s, p, "agent_")),
            _ => whole(v, |s, p| scan_mode(s, p, VOTE_VALUES)),
        };
        match parsed {
            Some(x) => *slot = Some(x),
            None => return Err(format!("bad value for vote field '{}': '{}'", k, v)),
        }
    }
    match (prop, agent, vote) {
        (Some(p), Some(a), Some(v)) => {
            if a > u32::MAX as i64 {
                return Err(format!("agent {} does not fit the VM's 32-bit agent id", a));
            }
            Ok(Instruction::new(
                vote_op,
                vec![Operand::Int(p), Operand::Int(a), Operand::Int(v)],
            ))
        }
        _ => {
            let missing: Vec<&str> = [("proposal", prop), ("agent", agent), ("vote", vote)]
                .iter()
                .filter(|(_, v)| v.is_none())
                .map(|(n, _)| *n)
                .collect();
            Err(format!(
                "consensus.vote needs proposal, agent and vote; missing: {}",
                missing.join(", ")
            ))
        }
    }
}

fn mode_name(table: &[&str], v: i64) -> String {
    if v >= 0 && (v as usize) < table.len() {
        table[v as usize].to_string()
    } else {
        v.to_string()
    }
}

fn decompile_vote(ops: &[Operand]) -> Option<String> {
    match ops {
        [Operand::Int(p), Operand::Int(a), Operand::Int(v)]
            if *p >= 0 && *a >= 0 && *a <= u32::MAX as i64 =>
        {
            Some(format!(
                "consensus.vote(proposal={}, agent={}, vote={})",
                p,
                a,
                mode_name(VOTE_VALUES, *v)
            ))
        }
        _ => None,
    }
}

// ═══════════════════════════════════════════════════════════════
// LEX_CALL (Darmok idioms)
// ═══════════════════════════════════════════════════════════════

#[derive(Clone, Copy, PartialEq)]
enum LexKind {
    Seed,
    Int,
    Reg,
    Agent,
    Float,
}

/// Named parameters of a VM idiom, in operand order, with the defaults
/// `idioms::expand` uses.
fn lex_params(id: u16) -> Option<Vec<(&'static str, LexKind, Operand)>> {
    match id {
        idioms::ID_HEARTBEAT_AT_CAFE | idioms::ID_NAMED_HEARTBEAT => Some(vec![
            ("seed", LexKind::Seed, Operand::Int(0xCAFE)),
            ("depth", LexKind::Int, Operand::Int(16)),
        ]),
        idioms::ID_THE_ROUND_AT_TWO => Some(vec![
            ("prop", LexKind::Int, Operand::Int(1)),
            ("data_reg", LexKind::Reg, Operand::Int(0)),
            ("agent0", LexKind::Agent, Operand::Int(0)),
            ("agent1", LexKind::Agent, Operand::Int(1)),
            ("quorum", LexKind::Float, Operand::Float(0.5)),
            ("dest", LexKind::Reg, Operand::Int(1)),
        ]),
        _ => None,
    }
}

fn compile_lex(args: &[String], notes: &mut Vec<String>) -> Result<Instruction, String> {
    let first = args.first().ok_or("lex.call needs a phrase or id=N")?;
    let id: u16 = if let Some(q) = first.strip_prefix('"') {
        let phrase = q.strip_suffix('"').ok_or("unterminated phrase string")?;
        let idiom = idioms::lookup_phrase(phrase).ok_or_else(|| {
            format!(
                "unknown phrase \"{}\" in {} v{}",
                phrase,
                idioms::LEXICON_NAME,
                idioms::LEXICON_VERSION
            )
        })?;
        if phrase != idiom.phrase {
            notes.push(format!(
                "phrase \"{}\" matched \"{}\"; the lexicon spelling is canonical",
                phrase, idiom.phrase
            ));
        }
        idiom.id
    } else if let Some(("id", v)) = split_named(first) {
        let n = parse_int(v).ok_or_else(|| format!("bad idiom id '{}'", v))?;
        if !(0..=u16::MAX as i64).contains(&n) {
            return Err(format!("idiom id {} out of range", n));
        }
        n as u16
    } else {
        return Err("lex.call's first argument is the phrase in double quotes, or id=N".into());
    };
    let spec = match idioms::lookup(id) {
        Some(i) if i.kind == idioms::IdiomKind::HostDelta => {
            return Err(format!(
            "\"{}\" (id {}) is a host-level idiom, not a VM program: LEX_CALL {} traps in the VM",
            i.phrase, id, id
        ))
        }
        Some(_) => lex_params(id).expect("VM idiom has a parameter table"),
        None => {
            return Err(format!(
                "unknown idiom id {} in {} v{}",
                id,
                idioms::LEXICON_NAME,
                idioms::LEXICON_VERSION
            ))
        }
    };
    let mut given: Vec<Option<Operand>> = vec![None; spec.len()];
    for arg in &args[1..] {
        let (k, v) = split_named(arg)
            .ok_or_else(|| format!("idiom parameters are named (name=value), got '{}'", arg))?;
        let idx = spec.iter().position(|(n, _, _)| *n == k).ok_or_else(|| {
            let names: Vec<&str> = spec.iter().map(|(n, _, _)| *n).collect();
            format!(
                "unknown parameter '{}' for this idiom (expected {})",
                k,
                names.join(", ")
            )
        })?;
        if given[idx].is_some() {
            return Err(format!("parameter '{}' given twice", k));
        }
        let op = match spec[idx].1 {
            LexKind::Seed | LexKind::Int => parse_int(v).map(Operand::Int),
            LexKind::Reg => parse_reg_token(v)
                .filter(|r| *r < GENERAL_REGISTERS)
                .map(Operand::Int),
            LexKind::Agent => whole(v, |s, p| scan_prefixed(s, p, "agent_")).map(Operand::Int),
            LexKind::Float => whole(v, scan_float).map(Operand::Float),
        }
        .ok_or_else(|| format!("bad value for '{}': '{}'", k, v))?;
        given[idx] = Some(op);
    }
    let mut ops = vec![Operand::Int(id as i64)];
    if let Some(last) = given.iter().rposition(|g| g.is_some()) {
        for (i, g) in given.into_iter().enumerate().take(last + 1) {
            ops.push(g.unwrap_or_else(|| spec[i].2.clone()));
        }
    }
    Ok(Instruction::new(Opcode::Lexicon(LexiconOp::Call), ops))
}

fn decompile_lex(ops: &[Operand]) -> Option<String> {
    let id = match ops.first() {
        Some(Operand::Int(v)) if (0..=u16::MAX as i64).contains(v) => *v as u16,
        _ => return None,
    };
    let idiom = idioms::lookup(id)?;
    let spec = lex_params(id)?;
    let params = &ops[1..];
    if params.len() > spec.len() {
        return None;
    }
    let mut out = format!("lex.call(\"{}\"", idiom.phrase);
    for (op, (name, kind, _)) in params.iter().zip(spec.iter()) {
        let text = match (kind, op) {
            (LexKind::Seed, Operand::Int(v)) if *v >= 0 => format!("0x{:04X}", v),
            (LexKind::Seed, Operand::Int(v)) | (LexKind::Int, Operand::Int(v)) => v.to_string(),
            (LexKind::Reg, Operand::Int(v)) if (0..GENERAL_REGISTERS).contains(v) => v.to_string(),
            (LexKind::Agent, Operand::Int(v)) if *v >= 0 => v.to_string(),
            (LexKind::Float, Operand::Float(v)) if v.is_finite() => format!("{:?}", v),
            _ => return None,
        };
        out.push_str(&format!(", {}={}", name, text));
    }
    out.push(')');
    Some(out)
}

// ═══════════════════════════════════════════════════════════════
// MACROS (ROSETTA v1.1 built-ins)
// ═══════════════════════════════════════════════════════════════

/// ROSETTA v1.1 built-in macros: `(name, parameter names)`.
/// v1.1's `compile_line` kept only the first instruction of a macro; this
/// compiler emits the whole expansion.
pub const MACROS: &[(&str, &[&str])] = &[
    ("fused_attention", &["q", "k", "v", "dst"]),
    ("identity_check", &["cr", "result"]),
    ("state_checkpoint", &["snap_id", "reg"]),
];

fn expand_macro(name: &str, a: &[i64]) -> Vec<Instruction> {
    let int = Operand::Int;
    match name {
        "fused_attention" => vec![
            Instruction::new(A(AttentionOp::Mask), vec![int(a[1]), int(a[1]), int(0)]),
            Instruction::new(
                A(AttentionOp::Route),
                vec![int(a[0]), int(a[1]), int(a[2]), int(a[3])],
            ),
        ],
        "identity_check" => vec![
            Instruction::new(I(IdentityOp::Verify), vec![int(a[0]), int(0), int(a[1])]),
            Instruction::new(I(IdentityOp::Fingerprint), vec![int(a[1]), int(a[0])]),
        ],
        "state_checkpoint" => vec![
            Instruction::new(S(StateOp::Lock), vec![int(a[0]), int(5000)]),
            Instruction::new(S(StateOp::Snapshot), vec![int(a[0]), int(a[1])]),
            Instruction::new(S(StateOp::Unlock), vec![int(a[0])]),
        ],
        _ => unreachable!(),
    }
}

// ═══════════════════════════════════════════════════════════════
// COMPILER
// ═══════════════════════════════════════════════════════════════

fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    for (i, c) in line.char_indices() {
        match c {
            '"' => in_str = !in_str,
            '#' if !in_str => return &line[..i],
            _ => {}
        }
    }
    line
}

fn forms_for(op: Opcode) -> impl Iterator<Item = &'static Form> {
    FORMS.iter().filter(move |f| f.opcode == op)
}

/// The function or keyword a template starts with (`tensor.reduce`, `yield`, ...).
fn form_key(template: &str) -> &str {
    let t = match template.find(" = ") {
        Some(i) if template.starts_with('{') => &template[i + 3..],
        _ => template,
    };
    let end = t.find(['(', ' ', '{']).unwrap_or(t.len());
    &t[..end]
}

fn compile_statement(line: &str, notes: &mut Vec<String>) -> Result<Vec<Instruction>, String> {
    if let Some(args) = call_args(line, "consensus.vote") {
        return compile_vote(&args?, notes).map(|i| vec![i]);
    }
    if let Some(args) = call_args(line, "lex.call") {
        return compile_lex(&args?, notes).map(|i| vec![i]);
    }
    for (name, params) in MACROS {
        if let Some(args) = call_args(line, name) {
            let args = args?;
            if args.len() != params.len() {
                return Err(format!(
                    "macro {} takes {} arguments ({}), got {}",
                    name,
                    params.len(),
                    params.join(", "),
                    args.len()
                ));
            }
            let mut vals = Vec::new();
            for a in &args {
                let v = parse_reg_token(a)
                    .or_else(|| {
                        a.strip_prefix("func_")
                            .and_then(|h| i64::from_str_radix(h, 16).ok())
                    })
                    .ok_or_else(|| format!("bad macro argument '{}'", a))?;
                vals.push(v);
            }
            return Ok(expand_macro(name, &vals));
        }
    }

    // Raw form: MNEMONIC(operands)
    let head: String = line.chars().take_while(|c| is_word(*c)).collect();
    if !head.is_empty()
        && head
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
    {
        if let Some(op) = opcode_from_mnemonic(&head) {
            if let Some(args) = call_args(line, &head) {
                let mut ops = Vec::new();
                for a in args? {
                    ops.push(
                        parse_raw_operand(&a).ok_or_else(|| format!("bad raw operand '{}'", a))?,
                    );
                }
                return Ok(vec![Instruction::new(op, ops)]);
            }
        }
    }
    let mut first_err = None;
    for form in FORMS {
        match match_template(&parse_template(form.template), line) {
            Ok(Some(ops)) => {
                if let Some(why) = form.legacy {
                    notes.push(why.to_string());
                }
                return Ok(vec![Instruction::new(form.opcode, ops)]);
            }
            Ok(None) => {}
            Err(e) => {
                first_err.get_or_insert(e);
            }
        }
    }
    if let Some(e) = first_err {
        return Err(e);
    }
    let hints: Vec<&str> = FORMS
        .iter()
        .filter(|f| {
            let key = form_key(f.template);
            key.len() > 2 && line.contains(key)
        })
        .map(|f| f.template)
        .collect();
    if hints.is_empty() {
        Err("no ROSETTA form matches this line".into())
    } else {
        Err(format!(
            "no ROSETTA form matches; expected {}",
            hints.join(" or ")
        ))
    }
}

/// Compile one line. Blank and comment-only lines give no instructions; a
/// macro gives several.
pub fn compile_line(line: &str) -> Result<Vec<Instruction>, CompileError> {
    compile_line_at(line, 0, &mut Vec::new())
}

fn compile_line_at(
    line: &str,
    num: usize,
    notes: &mut Vec<Note>,
) -> Result<Vec<Instruction>, CompileError> {
    let text = strip_comment(line).trim();
    if text.is_empty() {
        return Ok(vec![]);
    }
    let mut msgs = Vec::new();
    let out = compile_statement(text, &mut msgs).map_err(|message| CompileError {
        line: num,
        text: text.to_string(),
        message,
    })?;
    notes.extend(msgs.into_iter().map(|message| Note { line: num, message }));
    Ok(out)
}

// ═══════════════════════════════════════════════════════════════
// LABELS (v1.4)
// ═══════════════════════════════════════════════════════════════

/// Words that cannot be label names, because they start or end a statement.
pub const RESERVED_LABEL_NAMES: &[&str] = &[
    "if", "else", "goto", "loop", "call", "return", "yield", "halt", "nop", "abort", "trap",
];

fn is_ident(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// A number-like target token: a decimal or hex integer, or v1.1's `func_XXXX`.
fn is_numeric_target(tok: &str) -> bool {
    parse_int(tok).is_some()
        || tok
            .strip_prefix("func_")
            .is_some_and(|h| !h.is_empty() && i64::from_str_radix(h, 16).is_ok())
}

/// If `text` (comment stripped, trimmed) is a label definition `name:`,
/// return the name. Any identifier followed by a colon is a definition; a bad
/// name is reported by [`label_name_problem`].
fn label_definition(text: &str) -> Option<&str> {
    let name = text.strip_suffix(':')?.trim_end();
    if is_ident(name) {
        Some(name)
    } else {
        None
    }
}

/// Why `name` cannot be a label, or `None` if it can.
pub fn label_name_problem(name: &str) -> Option<String> {
    if !is_ident(name) {
        return Some(format!(
            "'{}' is not a label name (use letters, digits and _, starting with a letter or _)",
            name
        ));
    }
    if RESERVED_LABEL_NAMES.contains(&name) {
        return Some(format!(
            "'{}' is a ROSETTA keyword and cannot be a label",
            name
        ));
    }
    if parse_reg_token(name).is_some() {
        return Some(format!(
            "'{}' reads as a register and cannot be a label",
            name
        ));
    }
    if is_numeric_target(name) {
        return Some(format!(
            "'{}' reads as a numeric call target (func_XXXX) and cannot be a label",
            name
        ));
    }
    None
}

/// Replace label references after `goto` and `call` with instruction indexes.
/// With `labels = None` (the first pass), every reference becomes 0, since
/// only the instruction count matters then.
fn resolve_labels(
    text: &str,
    labels: Option<&std::collections::HashMap<String, usize>>,
    used: &mut Vec<String>,
) -> Result<String, String> {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        let c = text[i..].chars().next().unwrap_or(' ');
        if c == '"' {
            in_str = !in_str;
        }
        let boundary = i == 0 || {
            let p = b[i - 1] as char;
            !(p.is_ascii_alphanumeric() || p == '_' || p == '.')
        };
        if !in_str && boundary {
            let kw = ["goto", "call", "handler=", "entry=", "targets="]
                .into_iter()
                .find(|k| {
                    text[i..].starts_with(k)
                        && (k.ends_with('=') || text[i + k.len()..].starts_with([' ', '\t']))
                });
            if let Some(kw) = kw {
                let mut j = i + kw.len();
                while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                    j += 1;
                }
                let mut k = j;
                while k < b.len() && ((b[k] as char).is_ascii_alphanumeric() || b[k] == b'_') {
                    k += 1;
                }
                let tok = &text[j..k];
                out.push_str(&text[i..j]);
                if is_ident(tok) && !is_numeric_target(tok) {
                    let index = match labels {
                        None => 0,
                        Some(map) => *map
                            .get(tok)
                            .ok_or_else(|| format!("undefined label '{}'", tok))?,
                    };
                    used.push(tok.to_string());
                    out.push_str(&index.to_string());
                } else {
                    out.push_str(tok);
                }
                i = k;
                continue;
            }
        }
        out.push(c);
        i += c.len_utf8();
    }
    Ok(out)
}

/// Compile a ROSETTA program, keeping the compiler's notes.
///
/// A line `name:` defines a label at the index of the next instruction, and
/// `goto name`, `loop R1: goto name` and `call name` jump there. Labels are
/// resolved in two passes, so a jump can point forward.
pub fn compile_program_with_dir(source: &str, base_dir: Option<&str>) -> Result<Program, CompileError> {
    if crate::rosetta_hl::is_hl_source(source) {
        let lowered = crate::rosetta_hl::lower_hl(source, &std::collections::HashMap::new(), base_dir)?;
        return compile_canonical_program(&lowered);
    }
    compile_canonical_program(source)
}

pub fn compile_program(source: &str) -> Result<Program, CompileError> {
    compile_program_with_dir(source, None)
}

fn compile_canonical_program(source: &str) -> Result<Program, CompileError> {
    use std::collections::HashMap;
    let lines: Vec<(usize, &str)> = source
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, strip_comment(l).trim()))
        .collect();
    let err = |line: usize, text: &str, message: String| CompileError {
        line,
        text: text.to_string(),
        message,
    };

    // Pass 1: label positions.
    let mut labels: HashMap<String, usize> = HashMap::new();
    let mut defined_on: HashMap<String, usize> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut count = 0usize;
    for &(num, text) in &lines {
        if text.is_empty() {
            continue;
        }
        if let Some(name) = label_definition(text) {
            if let Some(why) = label_name_problem(name) {
                return Err(err(num, text, why));
            }
            if let Some(first) = defined_on.get(name) {
                return Err(err(
                    num,
                    text,
                    format!("label '{}' is already defined on line {}", name, first),
                ));
            }
            labels.insert(name.to_string(), count);
            defined_on.insert(name.to_string(), num);
            order.push(name.to_string());
            continue;
        }
        let resolved =
            resolve_labels(text, None, &mut Vec::new()).map_err(|m| err(num, text, m))?;
        let mut scratch = Vec::new();
        count += compile_statement(&resolved, &mut scratch)
            .map_err(|m| err(num, text, m))?
            .len();
    }

    // Pass 2: compile with real targets.
    let mut instructions = Vec::new();
    let mut notes = Vec::new();
    let mut used = Vec::new();
    for &(num, text) in &lines {
        if text.is_empty() || label_definition(text).is_some() {
            continue;
        }
        let resolved =
            resolve_labels(text, Some(&labels), &mut used).map_err(|m| err(num, text, m))?;
        let mut msgs = Vec::new();
        instructions
            .extend(compile_statement(&resolved, &mut msgs).map_err(|m| err(num, text, m))?);
        notes.extend(msgs.into_iter().map(|message| Note { line: num, message }));
    }
    for name in order {
        if !used.contains(&name) {
            notes.push(Note {
                line: defined_on[&name],
                message: format!("label '{}' is defined but never used", name),
            });
        }
    }
    notes.sort_by_key(|n| n.line);
    Ok(Program {
        instructions,
        notes,
    })
}

/// Compile a ROSETTA program to instructions.
pub fn compile(source: &str) -> Result<Vec<Instruction>, CompileError> {
    compile_program(source).map(|p| p.instructions)
}

/// Encode instructions as one SYNAPSE frame. The lexicon flag (0x01) is set
/// when the program contains `LEX_CALL`, as `idioms::encode_with_idioms` does.
pub fn encode(instructions: &[Instruction]) -> Vec<u8> {
    let has_lex = instructions
        .iter()
        .any(|i| i.opcode == Opcode::Lexicon(LexiconOp::Call));
    let flags = if has_lex { SYNAPSE_FLAG_LEXICON } else { 0 };
    SynapseEncoder::with_flags(flags).encode_frame(instructions)
}

/// Compile a ROSETTA program straight to a SYNAPSE frame.
pub fn compile_to_frame(source: &str) -> Result<Vec<u8>, CompileError> {
    compile(source).map(|i| encode(&i))
}

/// The SYNAPSE bytes of one instruction (opcode, operand count, operands),
/// as produced by the Rust encoder.
pub fn instruction_bytes(inst: &Instruction) -> Vec<u8> {
    let frame = SynapseEncoder::new().encode_frame(std::slice::from_ref(inst));
    // Header: magic(4) version(1) flags(1) seq(4), then the payload length varint.
    let (len, used) = crate::synapse::decode_varint(&frame[10..]);
    let payload = &frame[10 + used..10 + used + len as usize];
    // The payload starts with the instruction-count varint, which is 1 here.
    payload[1..].to_vec()
}

/// Lowercase space-separated hex, as used in the docs.
pub fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect::<Vec<_>>()
        .join(" ")
}

// ═══════════════════════════════════════════════════════════════
// DECOMPILER
// ═══════════════════════════════════════════════════════════════

fn render_value(kind: Kind, op: &Operand) -> Option<String> {
    let fits_reg = |v: i64| {
        kind.bank()
            .map(|(_, n)| (0..n).contains(&v))
            .unwrap_or(false)
    };
    let list = |v: &[i64], f: &dyn Fn(i64) -> String| {
        v.iter().map(|x| f(*x)).collect::<Vec<_>>().join(", ")
    };
    Some(match (kind, op) {
        (Kind::R | Kind::Tr | Kind::Cr, Operand::Int(v)) if fits_reg(*v) => {
            format!("{}{}", kind.bank().unwrap().0, v)
        }
        (Kind::Int, Operand::Int(v)) => v.to_string(),
        (Kind::Hex, Operand::Int(v)) if *v >= 0 => format!("0x{:04X}", v),
        (Kind::Hex, Operand::Int(v)) => v.to_string(),
        (Kind::Float, Operand::Float(v)) if v.is_finite() => format!("{:?}", v),
        (Kind::Str, Operand::Str(s)) => format!("\"{}\"", s),
        (Kind::Mode(table), Operand::Int(v)) => mode_name(table, *v),
        (Kind::Snapshot, Operand::Int(v)) if *v >= 0 => format!("snapshot_{}", v),
        (Kind::Resource, Operand::Int(v)) if *v >= 0 => format!("resource_{}", v),
        (Kind::Target, Operand::Int(v)) if *v >= 0 => v.to_string(),
        (Kind::Agents, Operand::List(v)) if v.iter().all(|x| *x >= 0) => {
            format!("[{}]", list(v, &|x| format!("agent_{}", x)))
        }
        (Kind::Pair, Operand::List(v)) if v.len() == 2 && v.iter().all(|x| *x >= 0) => {
            format!("(agent_{}, agent_{})", v[0], v[1])
        }
        (Kind::Dims, Operand::List(v)) => format!("({})", list(v, &|x| x.to_string())),
        (Kind::Ranges, Operand::List(v)) if v.len() % 2 == 0 => {
            let pairs: Vec<String> = v.chunks(2).map(|p| format!("{}:{}", p[0], p[1])).collect();
            format!("[{}]", pairs.join(", "))
        }
        (Kind::Args, Operand::List(v)) if v.iter().all(|x| (0..GENERAL_REGISTERS).contains(x)) => {
            list(v, &|x| format!("R{}", x))
        }
        _ => return None,
    })
}

fn render_form(form: &Form, ops: &[Operand]) -> Option<String> {
    let segs = parse_template(form.template);
    if placeholder_count(&segs) != ops.len() {
        return None;
    }
    let mut out = String::new();
    for seg in segs {
        match seg {
            Seg::Lit(l) => out.push_str(l),
            Seg::Ph(i, kind) => out.push_str(&render_value(kind, &ops[i])?),
        }
    }
    Some(out)
}

fn render_raw_operand(op: &Operand) -> String {
    match op {
        Operand::Int(v) => v.to_string(),
        Operand::Float(v) => format!("{:?}", v),
        Operand::Str(s) => format!("\"{}\"", s),
        Operand::List(v) => format!(
            "[{}]",
            v.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The raw form `MNEMONIC(operands)`, which compiles back to identical bytes.
pub fn raw_form(inst: &Instruction) -> String {
    let ops: Vec<String> = inst.operands.iter().map(render_raw_operand).collect();
    format!("{}({})", inst.mnemonic(), ops.join(", "))
}

/// Decompile one instruction to its canonical ROSETTA text.
pub fn decompile_instruction(inst: &Instruction) -> String {
    let ops = &inst.operands;
    let special = match inst.opcode {
        Opcode::Consensus(ConsensusOp::Vote) => Some(decompile_vote(ops)),
        Opcode::Lexicon(LexiconOp::Call) => Some(decompile_lex(ops)),
        _ => None,
    };
    let text = match special {
        Some(t) => t,
        None => forms_for(inst.opcode).find_map(|f| render_form(f, ops)),
    };
    text.unwrap_or_else(|| raw_form(inst))
}

/// Operand positions that hold an instruction index the VM jumps to.
fn jump_operands(op: Opcode) -> &'static [usize] {
    match op {
        Opcode::Execution(ExecutionOp::Branch) => &[1, 2],
        Opcode::Execution(ExecutionOp::Loop) => &[1],
        Opcode::Execution(ExecutionOp::Call) => &[0],
        _ => &[],
    }
}

/// The name the decompiler gives a jump target: `L` and the instruction index.
pub fn generated_label(index: usize) -> String {
    format!("L{}", index)
}

/// Replace `keyword value` with `keyword name` where `value` is a whole token.
fn replace_target(text: &str, keyword: &str, value: i64, name: &str) -> String {
    let needle = format!("{} {}", keyword, value);
    let mut out = String::new();
    let mut rest = text;
    while let Some(at) = rest.find(&needle) {
        let end = at + needle.len();
        let before_ok = at == 0 || !is_word(rest[..at].chars().next_back().unwrap());
        let after_ok = !rest[end..].starts_with(|c: char| is_word(c));
        out.push_str(&rest[..at]);
        if before_ok && after_ok {
            out.push_str(keyword);
            out.push(' ');
            out.push_str(name);
        } else {
            out.push_str(&needle);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

/// Decompile instructions to ROSETTA text, one line per instruction.
///
/// Since v1.4, every jump target inside the program (`goto`, `loop`, `call`)
/// gets a generated label (`L3:` before instruction 3), so the text stays
/// readable and compiles back to the same bytes. Targets outside the program
/// stay numeric.
pub fn decompile(instructions: &[Instruction]) -> String {
    let n = instructions.len();
    let texts: Vec<String> = instructions.iter().map(decompile_instruction).collect();
    let mut targets = std::collections::BTreeSet::new();
    for (inst, text) in instructions.iter().zip(&texts) {
        if *text == raw_form(inst) {
            continue;
        }
        for &i in jump_operands(inst.opcode) {
            if let Some(Operand::Int(v)) = inst.operands.get(i) {
                if (0..=n as i64).contains(v) {
                    targets.insert(*v as usize);
                }
            }
        }
    }
    let mut out = String::new();
    for i in 0..=n {
        if targets.contains(&i) {
            out.push_str(&generated_label(i));
            out.push_str(":\n");
        }
        if i == n {
            break;
        }
        let inst = &instructions[i];
        let mut text = texts[i].clone();
        if text != raw_form(inst) {
            let kw = if matches!(inst.opcode, Opcode::Execution(ExecutionOp::Call)) {
                "call"
            } else {
                "goto"
            };
            let mut seen = Vec::new();
            for &j in jump_operands(inst.opcode) {
                if let Some(Operand::Int(v)) = inst.operands.get(j) {
                    if targets.contains(&(*v as usize)) && *v >= 0 && !seen.contains(v) {
                        seen.push(*v);
                        text = replace_target(&text, kw, *v, &generated_label(*v as usize));
                    }
                }
            }
        }
        out.push_str(&text);
        out.push('\n');
    }
    out
}

/// Decode a SYNAPSE frame and decompile it.
pub fn decompile_frame(frame: &[u8]) -> Result<String, String> {
    SynapseDecoder::new()
        .decode_frame(frame)
        .map(|i| decompile(&i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_template_parses() {
        for form in FORMS {
            let segs = parse_template(form.template);
            let n = placeholder_count(&segs);
            for i in 0..n {
                assert!(
                    segs.iter().any(|s| matches!(s, Seg::Ph(j, _) if *j == i)),
                    "{} skips operand {}",
                    form.template,
                    i
                );
            }
        }
    }

    #[test]
    fn whitespace_is_flexible() {
        let a = compile_line("CR0=identity.derive(seed=0xCAFE,depth=16)").unwrap();
        let b = compile_line("  CR0 = identity.derive( seed = 0xCAFE , depth = 16 )  # comment")
            .unwrap();
        assert_eq!(instruction_bytes(&a[0]), instruction_bytes(&b[0]));
    }

    #[test]
    fn register_bank_is_checked() {
        let e = compile_line("CR16 = identity.derive(seed=1, depth=2)").unwrap_err();
        assert!(
            e.message.contains("outside the CR register bank"),
            "{}",
            e.message
        );
        assert!(compile_line("TR64 = tensor.copy(TR0)").is_err());
        assert!(compile_line("yield R256").is_err());
    }

    fn sample(kind: Kind, i: usize) -> Operand {
        let i = i as i64;
        match kind {
            Kind::R | Kind::Tr | Kind::Cr => Operand::Int(i + 1),
            Kind::Int => Operand::Int(i + 2),
            Kind::Hex => Operand::Int(0xCAFE),
            Kind::Float => Operand::Float(0.5),
            Kind::Str => Operand::Str("ij,jk->ik".into()),
            Kind::Mode(_) => Operand::Int(1),
            Kind::Agents => Operand::List(vec![0, 1, 2]),
            Kind::Dims => Operand::List(vec![2, 3]),
            Kind::Ranges => Operand::List(vec![0, 2, 1, 3]),
            Kind::Pair => Operand::List(vec![1, 2]),
            Kind::Snapshot => Operand::Int(3),
            Kind::Resource => Operand::Int(4),
            Kind::Target => Operand::Int(1),
            Kind::Args => Operand::List(vec![1, 2]),
        }
    }

    fn sample_instruction(form: &Form) -> Instruction {
        let segs = parse_template(form.template);
        let mut ops = vec![Operand::Int(0); placeholder_count(&segs)];
        for s in &segs {
            if let Seg::Ph(i, k) = *s {
                ops[i] = sample(k, i);
            }
        }
        Instruction::new(form.opcode, ops)
    }

    /// Every template form: operands -> text -> bytes -> VM -> text again.
    #[test]
    fn every_form_round_trips_and_runs() {
        use crate::vm::{unimplemented_opcodes, ScrawlVM};
        let unimpl = unimplemented_opcodes();
        let mut opcodes = Vec::new();
        for form in FORMS {
            let inst = sample_instruction(form);
            let text = decompile_instruction(&inst);
            // The decompiler prints this form (forms of one opcode differ in operand count).
            assert_eq!(
                text,
                render_form(form, &inst.operands).unwrap(),
                "{}",
                form.template
            );
            let compiled =
                compile_line(&text).unwrap_or_else(|e| panic!("{}: {}", form.template, e));
            assert_eq!(compiled.len(), 1);
            assert_eq!(
                instruction_bytes(&compiled[0]),
                instruction_bytes(&inst),
                "{}",
                text
            );
            // Through a SYNAPSE frame and back.
            let decoded = SynapseDecoder::new()
                .decode_frame(&encode(&compiled))
                .unwrap();
            assert_eq!(decompile_instruction(&decoded[0]), text);
            // On the VM.
            let mut vm = ScrawlVM::new();
            vm.max_instructions = 100;
            let halt = Instruction::new(X(ExecutionOp::Halt), vec![]);
            let result = vm.execute(&[decoded[0].clone(), halt]);
            let err = &result.error_message;
            if unimpl.contains(&form.opcode) {
                assert!(
                    !result.success && err.contains("unimplemented opcode"),
                    "{}: {}",
                    text,
                    err
                );
            } else if form.legacy.is_some() {
                assert!(
                    !result.success && err.contains("requires"),
                    "{} should trap: {}",
                    text,
                    err
                );
            } else if matches!(form.opcode, X(ExecutionOp::Abort) | X(ExecutionOp::Trap)) {
                assert!(!result.success, "{} traps by design", text);
            } else {
                assert!(
                    !err.contains("requires") && !err.contains("unimplemented"),
                    "{}: {}",
                    text,
                    err
                );
            }
            if !opcodes.contains(&form.opcode) {
                opcodes.push(form.opcode);
            }
        }
        // FORMS covers every base opcode except C_VOTE (83) + 15 scalar + 15 linalg = 113.
        assert_eq!(opcodes.len(), 113);
    }

    #[test]
    fn raw_form_round_trips_anything() {
        let insts = vec![
            Instruction::new(
                X(ExecutionOp::Fork),
                vec![Operand::Int(1), Operand::Int(-2), Operand::Int(3)],
            ),
            Instruction::new(
                T(TensorOp::Einsum),
                vec![Operand::Int(0), Operand::List(vec![1, 2])],
            ),
            Instruction::new(T(TensorOp::Fill), vec![Operand::Int(0), Operand::Int(3)]),
            Instruction::new(
                C(ConsensusOp::Quorum),
                vec![Operand::Int(1), Operand::Float(1e-7)],
            ),
            Instruction::new(
                I(IdentityOp::Derive),
                vec![Operand::Int(16), Operand::Int(1), Operand::Int(2)],
            ),
            Instruction::new(Opcode::Lexicon(LexiconOp::Call), vec![Operand::Int(4)]),
        ];
        // No readable form fits these, so the decompiler prints the raw form.
        for inst in &insts[..3] {
            assert_eq!(decompile_instruction(inst), raw_form(inst));
        }
        for inst in &insts {
            for text in [decompile_instruction(inst), raw_form(inst)] {
                let back = compile_line(&text).unwrap();
                assert_eq!(
                    instruction_bytes(&back[0]),
                    instruction_bytes(inst),
                    "{}",
                    text
                );
            }
        }
    }

    #[test]
    fn unknown_line_is_an_error() {
        let e = compile_line("frobnicate R1").unwrap_err();
        assert!(e.message.contains("no ROSETTA form"));
        let e = compile_line("TR1 = tensor.reduce(TR0)").unwrap_err();
        assert!(e.message.contains("tensor.reduce"), "{}", e.message);
    }
}
