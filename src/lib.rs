//! # SCRAWL v1.5
//!
//! **Structured Compressed Runtime for Agent-to-Agent Workload Language**
//!
//! Binary instruction set and runtime for AI agent communication.
//! 84 base opcodes across 6 domains, LEX_CALL (0x60) Darmok-style idioms,
//! v1.5 scalar integer/floating-point arithmetic (0x70–0x7E), full ML tensor
//! operations (`T_SLICE`, `T_EINSUM`, `T_DECOMPOSE`, `T_TRANSFORM`),
//! bit-exact `f16`/`bf16`/quantized `int8` dtypes, selectable CPU math backends
//! (Naive, Blocked SIMD with AVX2+FMA, optional CBLAS), delta compression from
//! the ML Identity equation, SYNAPSE binary wire format, and the ROSETTA v1.5
//! text compiler and decompiler ([`rosetta`]).
//!
//! ## Zero required external runtime dependencies
//!
//! SHA-256, CRC-32C, tensor math, decompositions, FFT/DFT, and AVX2+FMA tiled
//! GEMM are implemented in pure Rust. An optional `blas` Cargo feature links
//! system `libblas` (`cblas_dgemm`). Criterion is a *dev-dependency* used only
//! for `cargo bench`.
//!
//! ## Quick Start
//!
//! ```rust
//! use scrawl::vm::ScrawlVM;
//! use scrawl::synapse::{Instruction, Operand};
//! use scrawl::opcodes::*;
//!
//! let mut vm = ScrawlVM::new();
//! let result = vm.execute(&[
//!     Instruction::new(Opcode::Identity(IdentityOp::Derive),
//!         vec![Operand::Int(0), Operand::Int(0xCAFE), Operand::Int(16)]),
//!     Instruction::new(Opcode::Identity(IdentityOp::Verify),
//!         vec![Operand::Int(0), Operand::Int(0), Operand::Int(1)]),
//!     Instruction::new(Opcode::Execution(ExecutionOp::Yield),
//!         vec![Operand::Int(1)]),
//!     Instruction::new(Opcode::Execution(ExecutionOp::Halt), vec![]),
//! ]);
//! assert!(result.success);
//! assert_eq!(vm.registers.get_reg(1), 1); // Identity verified (chain recomputed)
//! ```
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot) — v1.2 idioms, v1.3/v1.4 ROSETTA, v1.5 ML upgrades

pub mod opcodes;
pub mod identity;
pub mod registers;
pub mod backend;
pub mod tensor_ops;
pub mod linalg;
pub mod vm_ops;
pub mod synapse;
pub mod idioms;
pub mod vm;
pub mod rosetta;
pub mod rosetta_hl;
pub mod host;
