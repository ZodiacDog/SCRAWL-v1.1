//! SCRAWL v1.5 Instruction Set Architecture
//!
//! 84 base opcodes in 6 domains (0x00–0x5B), LEX_CALL (0x60) for Darmok-style
//! idioms, and v1.5 scalar integer/floating-point arithmetic (0x70–0x7E).
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot)

/// Tensor operations (0x00–0x0E): 15 opcodes
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TensorOp {
    Compose    = 0x00,
    Decompose  = 0x01,
    Transform  = 0x02,
    Reshape    = 0x03,
    Slice      = 0x04,
    Reduce     = 0x05,
    Quantize   = 0x06,
    Broadcast  = 0x07,
    Fill       = 0x08,
    Copy       = 0x09,
    Compare    = 0x0A,
    Convert    = 0x0B,
    Norm       = 0x0C,
    Random     = 0x0D,
    Einsum     = 0x0E,
}

/// Attention routing (0x10–0x1D): 14 opcodes
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AttentionOp {
    Route     = 0x10,
    Mask      = 0x11,
    Focus     = 0x12,
    Scatter   = 0x13,
    Gather    = 0x14,
    Cross     = 0x15,
    SelfAttn  = 0x16,
    MultiHead = 0x17,
    Sparse    = 0x18,
    Linear    = 0x19,
    Flash     = 0x1A,
    Window    = 0x1B,
    Pool      = 0x1C,
    TopK      = 0x1D,
}

/// Execution control (0x20–0x2F): 16 opcodes
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ExecutionOp {
    Nop    = 0x20,
    Halt   = 0x21,
    Yield  = 0x22,
    Abort  = 0x23,
    Branch = 0x24,
    Loop   = 0x25,
    Call   = 0x26,
    Return = 0x27,
    Fork   = 0x28,
    Join   = 0x29,
    Trap   = 0x2A,
    Resume = 0x2B,
    Spawn  = 0x2C,
    Kill   = 0x2D,
    Sleep  = 0x2E,
    Wake   = 0x2F,
}

/// State management (0x30–0x3E): 15 opcodes
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum StateOp {
    Sync      = 0x30,
    Lock      = 0x31,
    Unlock    = 0x32,
    Delta     = 0x33,
    Apply     = 0x34,
    Snapshot  = 0x35,
    Restore   = 0x36,
    Publish   = 0x37,
    Subscribe = 0x38,
    Watch     = 0x39,
    Cas       = 0x3A,
    Load      = 0x3B,
    Store     = 0x3C,
    Evict     = 0x3D,
    Prefetch  = 0x3E,
}

/// Consensus (0x40–0x4B): 12 opcodes
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ConsensusOp {
    Propose  = 0x40,
    Vote     = 0x41,
    Commit   = 0x42,
    Reject   = 0x43,
    Quorum   = 0x44,
    Escalate = 0x45,
    Timeout  = 0x46,
    Revoke   = 0x47,
    Delegate = 0x48,
    Audit    = 0x49,
    Veto     = 0x4A,
    Ratify   = 0x4B,
}

/// Identity (0x50–0x5B): 12 opcodes
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IdentityOp {
    Derive      = 0x50,
    Verify      = 0x51,
    Baseline    = 0x52,
    Reconstruct = 0x53,
    Rotate      = 0x54,
    Challenge   = 0x55,
    Respond     = 0x56,
    Bind        = 0x57,
    Unbind      = 0x58,
    Fingerprint = 0x59,
    Chain       = 0x5A,
    Split       = 0x5B,
}

/// Compose modes for T_COMPOSE
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ComposeMode {
    Dot       = 0,
    Hadamard  = 1,
    Outer     = 2,
    Concat    = 3,
    Kronecker = 4,
}

/// Decompose methods for T_DECOMPOSE
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DecomposeMethod {
    Svd      = 0,
    Qr       = 1,
    Eigen    = 2,
    Identity = 3,
    Lu       = 4,
    Cholesky = 5,
}

/// Transform operations for T_TRANSFORM
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TransformOp {
    Transpose = 0,
    Relu      = 1,
    Sigmoid   = 2,
    Tanh      = 3,
    Gelu      = 4,
    Softmax   = 5,
    Exp       = 6,
    Log       = 7,
    Sqrt      = 8,
    Abs       = 9,
    Neg       = 10,
    Dft       = 11,
    Fft       = 12,
}

/// Reduce operations for T_REDUCE
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ReduceOp {
    Sum  = 0,
    Mean = 1,
    Max  = 2,
    Min  = 3,
    Prod = 4,
}

/// Vote values for C_VOTE
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VoteValue {
    Approve = 0,
    Reject  = 1,
    Abstain = 2,
}

/// Lexicon / idiom extension (0x60): Darmok-style phrase compression.
/// The 84-opcode base ISA is unchanged; LEX_CALL lives in the reserved 0x60–0xFF range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LexiconOp {
    Call = 0x60,
}

/// Scalar arithmetic extension (0x70–0x7E): integer & IEEE-754 f64 register math.
/// Lives in the reserved extension range without changing any base or lexicon opcode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ScalarOp {
    Add   = 0x70,
    Sub   = 0x71,
    Mul   = 0x72,
    Div   = 0x73,
    Mod   = 0x74,
    FAdd  = 0x75,
    FSub  = 0x76,
    FMul  = 0x77,
    FDiv  = 0x78,
    FNeg  = 0x79,
    FSqrt = 0x7A,
    I2F   = 0x7B,
    F2I   = 0x7C,
    FCmp  = 0x7D,
    FLoad = 0x7E,
}

/// Complex matrix/vector operations for `LA_COMPLEX` (0x8E).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ComplexMatrixOp {
    Add    = 0,
    Sub    = 1,
    Mul    = 2,
    MatMul = 3,
    Conj   = 4,
    Abs    = 5,
    Inv    = 6,
    Solve  = 7,
    Exp    = 8,
}

/// VecMatrix linear algebra extension (0x80–0x8E): 15 opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LinAlgOp {
    Solve       = 0x80,
    LstSq       = 0x81,
    Inv         = 0x82,
    Pinv        = 0x83,
    NullSpace   = 0x84,
    ColSpace    = 0x85,
    RowSpace    = 0x86,
    GramSchmidt = 0x87,
    MatPow      = 0x88,
    MatExp      = 0x89,
    MatLog      = 0x8A,
    Det         = 0x8B,
    Trace       = 0x8C,
    Rank        = 0x8D,
    ComplexOp   = 0x8E,
}

/// Unified opcode covering the 84 base instructions, LEX_CALL (0x60), ScalarOp (0x70–0x7E), and LinAlgOp (0x80–0x8E).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opcode {
    Tensor(TensorOp),
    Attention(AttentionOp),
    Execution(ExecutionOp),
    State(StateOp),
    Consensus(ConsensusOp),
    Identity(IdentityOp),
    Lexicon(LexiconOp),
    Scalar(ScalarOp),
    LinAlg(LinAlgOp),
}

impl Opcode {
    /// Decode from wire byte
    pub fn from_byte(b: u8) -> Option<Self> {
        match b {
            0x00 => Some(Self::Tensor(TensorOp::Compose)),
            0x01 => Some(Self::Tensor(TensorOp::Decompose)),
            0x02 => Some(Self::Tensor(TensorOp::Transform)),
            0x03 => Some(Self::Tensor(TensorOp::Reshape)),
            0x04 => Some(Self::Tensor(TensorOp::Slice)),
            0x05 => Some(Self::Tensor(TensorOp::Reduce)),
            0x06 => Some(Self::Tensor(TensorOp::Quantize)),
            0x07 => Some(Self::Tensor(TensorOp::Broadcast)),
            0x08 => Some(Self::Tensor(TensorOp::Fill)),
            0x09 => Some(Self::Tensor(TensorOp::Copy)),
            0x0A => Some(Self::Tensor(TensorOp::Compare)),
            0x0B => Some(Self::Tensor(TensorOp::Convert)),
            0x0C => Some(Self::Tensor(TensorOp::Norm)),
            0x0D => Some(Self::Tensor(TensorOp::Random)),
            0x0E => Some(Self::Tensor(TensorOp::Einsum)),
            0x10 => Some(Self::Attention(AttentionOp::Route)),
            0x11 => Some(Self::Attention(AttentionOp::Mask)),
            0x12 => Some(Self::Attention(AttentionOp::Focus)),
            0x13 => Some(Self::Attention(AttentionOp::Scatter)),
            0x14 => Some(Self::Attention(AttentionOp::Gather)),
            0x15 => Some(Self::Attention(AttentionOp::Cross)),
            0x16 => Some(Self::Attention(AttentionOp::SelfAttn)),
            0x17 => Some(Self::Attention(AttentionOp::MultiHead)),
            0x18 => Some(Self::Attention(AttentionOp::Sparse)),
            0x19 => Some(Self::Attention(AttentionOp::Linear)),
            0x1A => Some(Self::Attention(AttentionOp::Flash)),
            0x1B => Some(Self::Attention(AttentionOp::Window)),
            0x1C => Some(Self::Attention(AttentionOp::Pool)),
            0x1D => Some(Self::Attention(AttentionOp::TopK)),
            0x20 => Some(Self::Execution(ExecutionOp::Nop)),
            0x21 => Some(Self::Execution(ExecutionOp::Halt)),
            0x22 => Some(Self::Execution(ExecutionOp::Yield)),
            0x23 => Some(Self::Execution(ExecutionOp::Abort)),
            0x24 => Some(Self::Execution(ExecutionOp::Branch)),
            0x25 => Some(Self::Execution(ExecutionOp::Loop)),
            0x26 => Some(Self::Execution(ExecutionOp::Call)),
            0x27 => Some(Self::Execution(ExecutionOp::Return)),
            0x28 => Some(Self::Execution(ExecutionOp::Fork)),
            0x29 => Some(Self::Execution(ExecutionOp::Join)),
            0x2A => Some(Self::Execution(ExecutionOp::Trap)),
            0x2B => Some(Self::Execution(ExecutionOp::Resume)),
            0x2C => Some(Self::Execution(ExecutionOp::Spawn)),
            0x2D => Some(Self::Execution(ExecutionOp::Kill)),
            0x2E => Some(Self::Execution(ExecutionOp::Sleep)),
            0x2F => Some(Self::Execution(ExecutionOp::Wake)),
            0x30 => Some(Self::State(StateOp::Sync)),
            0x31 => Some(Self::State(StateOp::Lock)),
            0x32 => Some(Self::State(StateOp::Unlock)),
            0x33 => Some(Self::State(StateOp::Delta)),
            0x34 => Some(Self::State(StateOp::Apply)),
            0x35 => Some(Self::State(StateOp::Snapshot)),
            0x36 => Some(Self::State(StateOp::Restore)),
            0x37 => Some(Self::State(StateOp::Publish)),
            0x38 => Some(Self::State(StateOp::Subscribe)),
            0x39 => Some(Self::State(StateOp::Watch)),
            0x3A => Some(Self::State(StateOp::Cas)),
            0x3B => Some(Self::State(StateOp::Load)),
            0x3C => Some(Self::State(StateOp::Store)),
            0x3D => Some(Self::State(StateOp::Evict)),
            0x3E => Some(Self::State(StateOp::Prefetch)),
            0x40 => Some(Self::Consensus(ConsensusOp::Propose)),
            0x41 => Some(Self::Consensus(ConsensusOp::Vote)),
            0x42 => Some(Self::Consensus(ConsensusOp::Commit)),
            0x43 => Some(Self::Consensus(ConsensusOp::Reject)),
            0x44 => Some(Self::Consensus(ConsensusOp::Quorum)),
            0x45 => Some(Self::Consensus(ConsensusOp::Escalate)),
            0x46 => Some(Self::Consensus(ConsensusOp::Timeout)),
            0x47 => Some(Self::Consensus(ConsensusOp::Revoke)),
            0x48 => Some(Self::Consensus(ConsensusOp::Delegate)),
            0x49 => Some(Self::Consensus(ConsensusOp::Audit)),
            0x4A => Some(Self::Consensus(ConsensusOp::Veto)),
            0x4B => Some(Self::Consensus(ConsensusOp::Ratify)),
            0x50 => Some(Self::Identity(IdentityOp::Derive)),
            0x51 => Some(Self::Identity(IdentityOp::Verify)),
            0x52 => Some(Self::Identity(IdentityOp::Baseline)),
            0x53 => Some(Self::Identity(IdentityOp::Reconstruct)),
            0x54 => Some(Self::Identity(IdentityOp::Rotate)),
            0x55 => Some(Self::Identity(IdentityOp::Challenge)),
            0x56 => Some(Self::Identity(IdentityOp::Respond)),
            0x57 => Some(Self::Identity(IdentityOp::Bind)),
            0x58 => Some(Self::Identity(IdentityOp::Unbind)),
            0x59 => Some(Self::Identity(IdentityOp::Fingerprint)),
            0x5A => Some(Self::Identity(IdentityOp::Chain)),
            0x5B => Some(Self::Identity(IdentityOp::Split)),
            0x60 => Some(Self::Lexicon(LexiconOp::Call)),
            0x70 => Some(Self::Scalar(ScalarOp::Add)),
            0x71 => Some(Self::Scalar(ScalarOp::Sub)),
            0x72 => Some(Self::Scalar(ScalarOp::Mul)),
            0x73 => Some(Self::Scalar(ScalarOp::Div)),
            0x74 => Some(Self::Scalar(ScalarOp::Mod)),
            0x75 => Some(Self::Scalar(ScalarOp::FAdd)),
            0x76 => Some(Self::Scalar(ScalarOp::FSub)),
            0x77 => Some(Self::Scalar(ScalarOp::FMul)),
            0x78 => Some(Self::Scalar(ScalarOp::FDiv)),
            0x79 => Some(Self::Scalar(ScalarOp::FNeg)),
            0x7A => Some(Self::Scalar(ScalarOp::FSqrt)),
            0x7B => Some(Self::Scalar(ScalarOp::I2F)),
            0x7C => Some(Self::Scalar(ScalarOp::F2I)),
            0x7D => Some(Self::Scalar(ScalarOp::FCmp)),
            0x7E => Some(Self::Scalar(ScalarOp::FLoad)),
            0x80 => Some(Self::LinAlg(LinAlgOp::Solve)),
            0x81 => Some(Self::LinAlg(LinAlgOp::LstSq)),
            0x82 => Some(Self::LinAlg(LinAlgOp::Inv)),
            0x83 => Some(Self::LinAlg(LinAlgOp::Pinv)),
            0x84 => Some(Self::LinAlg(LinAlgOp::NullSpace)),
            0x85 => Some(Self::LinAlg(LinAlgOp::ColSpace)),
            0x86 => Some(Self::LinAlg(LinAlgOp::RowSpace)),
            0x87 => Some(Self::LinAlg(LinAlgOp::GramSchmidt)),
            0x88 => Some(Self::LinAlg(LinAlgOp::MatPow)),
            0x89 => Some(Self::LinAlg(LinAlgOp::MatExp)),
            0x8A => Some(Self::LinAlg(LinAlgOp::MatLog)),
            0x8B => Some(Self::LinAlg(LinAlgOp::Det)),
            0x8C => Some(Self::LinAlg(LinAlgOp::Trace)),
            0x8D => Some(Self::LinAlg(LinAlgOp::Rank)),
            0x8E => Some(Self::LinAlg(LinAlgOp::ComplexOp)),
            _ => None,
        }
    }

    /// Encode to wire byte
    pub fn to_byte(self) -> u8 {
        match self {
            Self::Tensor(op) => op as u8,
            Self::Attention(op) => op as u8,
            Self::Execution(op) => op as u8,
            Self::State(op) => op as u8,
            Self::Consensus(op) => op as u8,
            Self::Identity(op) => op as u8,
            Self::Lexicon(op) => op as u8,
            Self::Scalar(op) => op as u8,
            Self::LinAlg(op) => op as u8,
        }
    }

    /// Human-readable mnemonic
    pub fn mnemonic(self) -> &'static str {
        match self {
            Self::Tensor(TensorOp::Compose) => "T_COMPOSE",
            Self::Tensor(TensorOp::Decompose) => "T_DECOMPOSE",
            Self::Tensor(TensorOp::Transform) => "T_TRANSFORM",
            Self::Tensor(TensorOp::Reshape) => "T_RESHAPE",
            Self::Tensor(TensorOp::Slice) => "T_SLICE",
            Self::Tensor(TensorOp::Reduce) => "T_REDUCE",
            Self::Tensor(TensorOp::Quantize) => "T_QUANTIZE",
            Self::Tensor(TensorOp::Broadcast) => "T_BROADCAST",
            Self::Tensor(TensorOp::Fill) => "T_FILL",
            Self::Tensor(TensorOp::Copy) => "T_COPY",
            Self::Tensor(TensorOp::Compare) => "T_COMPARE",
            Self::Tensor(TensorOp::Convert) => "T_CONVERT",
            Self::Tensor(TensorOp::Norm) => "T_NORM",
            Self::Tensor(TensorOp::Random) => "T_RANDOM",
            Self::Tensor(TensorOp::Einsum) => "T_EINSUM",
            Self::Attention(AttentionOp::Route) => "A_ROUTE",
            Self::Attention(AttentionOp::Mask) => "A_MASK",
            Self::Attention(AttentionOp::Focus) => "A_FOCUS",
            Self::Attention(AttentionOp::Scatter) => "A_SCATTER",
            Self::Attention(AttentionOp::Gather) => "A_GATHER",
            Self::Attention(AttentionOp::Cross) => "A_CROSS",
            Self::Attention(AttentionOp::SelfAttn) => "A_SELF",
            Self::Attention(AttentionOp::MultiHead) => "A_MULTI",
            Self::Attention(AttentionOp::Sparse) => "A_SPARSE",
            Self::Attention(AttentionOp::Linear) => "A_LINEAR",
            Self::Attention(AttentionOp::Flash) => "A_FLASH",
            Self::Attention(AttentionOp::Window) => "A_WINDOW",
            Self::Attention(AttentionOp::Pool) => "A_POOL",
            Self::Attention(AttentionOp::TopK) => "A_TOPK",
            Self::Execution(ExecutionOp::Nop) => "X_NOP",
            Self::Execution(ExecutionOp::Halt) => "X_HALT",
            Self::Execution(ExecutionOp::Yield) => "X_YIELD",
            Self::Execution(ExecutionOp::Abort) => "X_ABORT",
            Self::Execution(ExecutionOp::Branch) => "X_BRANCH",
            Self::Execution(ExecutionOp::Loop) => "X_LOOP",
            Self::Execution(ExecutionOp::Call) => "X_CALL",
            Self::Execution(ExecutionOp::Return) => "X_RETURN",
            Self::Execution(ExecutionOp::Fork) => "X_FORK",
            Self::Execution(ExecutionOp::Join) => "X_JOIN",
            Self::Execution(ExecutionOp::Trap) => "X_TRAP",
            Self::Execution(ExecutionOp::Resume) => "X_RESUME",
            Self::Execution(ExecutionOp::Spawn) => "X_SPAWN",
            Self::Execution(ExecutionOp::Kill) => "X_KILL",
            Self::Execution(ExecutionOp::Sleep) => "X_SLEEP",
            Self::Execution(ExecutionOp::Wake) => "X_WAKE",
            Self::State(StateOp::Sync) => "S_SYNC",
            Self::State(StateOp::Lock) => "S_LOCK",
            Self::State(StateOp::Unlock) => "S_UNLOCK",
            Self::State(StateOp::Delta) => "S_DELTA",
            Self::State(StateOp::Apply) => "S_APPLY",
            Self::State(StateOp::Snapshot) => "S_SNAPSHOT",
            Self::State(StateOp::Restore) => "S_RESTORE",
            Self::State(StateOp::Publish) => "S_PUBLISH",
            Self::State(StateOp::Subscribe) => "S_SUBSCRIBE",
            Self::State(StateOp::Watch) => "S_WATCH",
            Self::State(StateOp::Cas) => "S_CAS",
            Self::State(StateOp::Load) => "S_LOAD",
            Self::State(StateOp::Store) => "S_STORE",
            Self::State(StateOp::Evict) => "S_EVICT",
            Self::State(StateOp::Prefetch) => "S_PREFETCH",
            Self::Consensus(ConsensusOp::Propose) => "C_PROPOSE",
            Self::Consensus(ConsensusOp::Vote) => "C_VOTE",
            Self::Consensus(ConsensusOp::Commit) => "C_COMMIT",
            Self::Consensus(ConsensusOp::Reject) => "C_REJECT",
            Self::Consensus(ConsensusOp::Quorum) => "C_QUORUM",
            Self::Consensus(ConsensusOp::Escalate) => "C_ESCALATE",
            Self::Consensus(ConsensusOp::Timeout) => "C_TIMEOUT",
            Self::Consensus(ConsensusOp::Revoke) => "C_REVOKE",
            Self::Consensus(ConsensusOp::Delegate) => "C_DELEGATE",
            Self::Consensus(ConsensusOp::Audit) => "C_AUDIT",
            Self::Consensus(ConsensusOp::Veto) => "C_VETO",
            Self::Consensus(ConsensusOp::Ratify) => "C_RATIFY",
            Self::Identity(IdentityOp::Derive) => "I_DERIVE",
            Self::Identity(IdentityOp::Verify) => "I_VERIFY",
            Self::Identity(IdentityOp::Baseline) => "I_BASELINE",
            Self::Identity(IdentityOp::Reconstruct) => "I_RECONSTRUCT",
            Self::Identity(IdentityOp::Rotate) => "I_ROTATE",
            Self::Identity(IdentityOp::Challenge) => "I_CHALLENGE",
            Self::Identity(IdentityOp::Respond) => "I_RESPOND",
            Self::Identity(IdentityOp::Bind) => "I_BIND",
            Self::Identity(IdentityOp::Unbind) => "I_UNBIND",
            Self::Identity(IdentityOp::Fingerprint) => "I_FINGERPRINT",
            Self::Identity(IdentityOp::Chain) => "I_CHAIN",
            Self::Identity(IdentityOp::Split) => "I_SPLIT",
            Self::Lexicon(LexiconOp::Call) => "LEX_CALL",
            Self::Scalar(ScalarOp::Add) => "ADD",
            Self::Scalar(ScalarOp::Sub) => "SUB",
            Self::Scalar(ScalarOp::Mul) => "MUL",
            Self::Scalar(ScalarOp::Div) => "DIV",
            Self::Scalar(ScalarOp::Mod) => "MOD",
            Self::Scalar(ScalarOp::FAdd) => "FADD",
            Self::Scalar(ScalarOp::FSub) => "FSUB",
            Self::Scalar(ScalarOp::FMul) => "FMUL",
            Self::Scalar(ScalarOp::FDiv) => "FDIV",
            Self::Scalar(ScalarOp::FNeg) => "FNEG",
            Self::Scalar(ScalarOp::FSqrt) => "FSQRT",
            Self::Scalar(ScalarOp::I2F) => "I2F",
            Self::Scalar(ScalarOp::F2I) => "F2I",
            Self::Scalar(ScalarOp::FCmp) => "FCMP",
            Self::Scalar(ScalarOp::FLoad) => "FLOAD",
            Self::LinAlg(LinAlgOp::Solve) => "LA_SOLVE",
            Self::LinAlg(LinAlgOp::LstSq) => "LA_LSTSQ",
            Self::LinAlg(LinAlgOp::Inv) => "LA_INV",
            Self::LinAlg(LinAlgOp::Pinv) => "LA_PINV",
            Self::LinAlg(LinAlgOp::NullSpace) => "LA_NULLSPACE",
            Self::LinAlg(LinAlgOp::ColSpace) => "LA_COLSPACE",
            Self::LinAlg(LinAlgOp::RowSpace) => "LA_ROWSPACE",
            Self::LinAlg(LinAlgOp::GramSchmidt) => "LA_GRAM_SCHMIDT",
            Self::LinAlg(LinAlgOp::MatPow) => "LA_MATPOW",
            Self::LinAlg(LinAlgOp::MatExp) => "LA_MATEXP",
            Self::LinAlg(LinAlgOp::MatLog) => "LA_MATLOG",
            Self::LinAlg(LinAlgOp::Det) => "LA_DET",
            Self::LinAlg(LinAlgOp::Trace) => "LA_TRACE",
            Self::LinAlg(LinAlgOp::Rank) => "LA_RANK",
            Self::LinAlg(LinAlgOp::ComplexOp) => "LA_COMPLEX",
        }
    }
}

/// All 84 base opcodes, in numeric order. Does not include LEX_CALL (0x60) or ScalarOp (0x70–0x7E).
pub fn all_base_opcodes() -> Vec<Opcode> {
    (0u8..=0x5B).filter_map(Opcode::from_byte).collect()
}

/// All 15 v1.5 scalar arithmetic opcodes (0x70–0x7E).
pub fn all_scalar_opcodes() -> Vec<Opcode> {
    (0x70u8..=0x7E).filter_map(Opcode::from_byte).collect()
}

/// All 15 v1.6 VecMatrix linear algebra opcodes (0x80–0x8E).
pub fn all_linalg_opcodes() -> Vec<Opcode> {
    (0x80u8..=0x8E).filter_map(Opcode::from_byte).collect()
}
