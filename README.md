# SCRAWL v1.6

**Structured Compressed Runtime for Agent-to-Agent Workload Language**

```
Rust + Python implementations · all 84 base opcodes + LEX_CALL + 15 scalar + 15 VecMatrix linalg ops · ROSETTA v1.6 (canonical + higher-level) · signed SYNAPSE frames · zero required runtime dependencies
```

SCRAWL is a binary instruction set and runtime for AI agent communication. Where existing protocols treat agent messages as text to be parsed, SCRAWL treats them as programs to be executed — 84 opcodes across six domains, transmitted in a compact binary wire format, with delta compression derived from the ML Identity equation. One agent compiles intent into SCRAWL instructions; the receiving agent executes them directly on a register-based VM.

This repository includes both the **Rust implementation** (`src/`) and the **pure-Python implementation** (`python/scrawl/`), sharing byte-identical SYNAPSE frames, ROSETTA v1.6 canonical + higher-level compilation, a standard `ScrawlHost` interface, and cross-language parity tests (`python/tests/test_parity.py`).

**Creator:** Michael L. McKnight (ML) / ML Innovations Research Lab  
**Contributor:** Korg (AI assistant, Grok Bot) — v1.2 fixes and the idiom layer; v1.3/v1.4 ROSETTA compiler; v1.5 ML tensor, dtype, scalar, and SIMD/BLAS backend upgrades; v1.6 full 84-opcode VM completion, higher-level ROSETTA, signed frames, step limits, deterministic concurrency/pub-sub, VecMatrix linear algebra, optional GPU backend, host interface, and Python implementation  
**Contact:** `ml.innovations.research.lab@gmail.com`

## Quick Start

```bash
git clone https://github.com/ZodiacDog/SCRAWL-v1.1.git
cd SCRAWL-v1.1
cargo test
cargo test --release
cargo run --example heartbeat
cargo run --example idioms
cargo run --bin rosetta -- run self/programs/consensus_round.rosetta
```

Install the `rosetta` tool on its own: `cargo install --git https://github.com/ZodiacDog/SCRAWL-v1.1 --tag v1.4.0 --bin rosetta`, or download a prebuilt binary (Linux, macOS, Windows) from the [releases page](https://github.com/ZodiacDog/SCRAWL-v1.1/releases).

**5-line agent heartbeat (Rust):**

```rust
use scrawl::vm::ScrawlVM;
use scrawl::synapse::{Instruction, Operand};
use scrawl::opcodes::*;

let mut vm = ScrawlVM::new();
vm.execute(&[
    Instruction::new(Opcode::Identity(IdentityOp::Derive),
        vec![Operand::Int(0), Operand::Int(0xCAFE), Operand::Int(16)]),
    Instruction::new(Opcode::Identity(IdentityOp::Verify),
        vec![Operand::Int(0), Operand::Int(0), Operand::Int(1)]),
    Instruction::new(Opcode::Execution(ExecutionOp::Yield),
        vec![Operand::Int(1)]),
    Instruction::new(Opcode::Execution(ExecutionOp::Halt), vec![]),
]);
assert_eq!(vm.registers.get_reg(1), 1); // chain recomputed from seed and matched
```

`I_VERIFY` recomputes `ml_identity_chain(seed, depth)` and the fingerprint and compares them to the stored baseline. A tampered chain fails verification.

**The same heartbeat in ROSETTA text** (compiled by `src/rosetta.rs`):

```text
CR0 = identity.derive(seed=0xCAFE, depth=16)
R1 = identity.verify(CR0, R0)
yield R1
halt
```

Save those four lines as `heartbeat.rosetta`, then:

```bash
cargo run --bin rosetta -- list heartbeat.rosetta     # text | mnemonic | SYNAPSE bytes
cargo run --bin rosetta -- run heartbeat.rosetta      # yielded: [1]
```

## What's New in v1.6.0 (Full ISA, Higher-Level ROSETTA, Safety Boundary, Concurrency, VecMatrix LinAlg & Python Core)

SCRAWL v1.6.0 preserves **100% backward compatibility** with all existing `.rosetta`/`.scrawl` programs and SYNAPSE binary frames while delivering:

- **All 84 Base Opcodes Executed (0 unimplemented traps):**
  - Execution & deterministic cooperative concurrency: `X_FORK`, `X_JOIN`, `X_SPAWN`, `X_KILL`, `X_SLEEP` (virtual clock), `X_WAKE`, `X_RESUME`.
  - State & messaging: `S_DELTA`, `S_APPLY`, `S_PUBLISH`, `S_SUBSCRIBE`, `S_WATCH`, `S_PREFETCH`.
  - Identity cryptography: `I_RECONSTRUCT`, `I_ROTATE`, `I_CHALLENGE`, `I_RESPOND`, `I_BIND`, `I_UNBIND`, `I_SPLIT` (Shamir secret sharing over GF(2^61 - 1)).
  - Consensus lifecycle: `C_ESCALATE`, `C_TIMEOUT`, `C_REVOKE`, `C_DELEGATE`, `C_VETO`, `C_RATIFY`.
  - Tensor & Attention: `T_QUANTIZE`, `T_BROADCAST`, `T_RANDOM` (deterministic SplitMix64), plus `A_MASK`, `A_FOCUS`, `A_SCATTER`, `A_GATHER`, `A_CROSS`, `A_MULTI`, `A_SPARSE`, `A_LINEAR`, `A_FLASH` (tiled online softmax), `A_WINDOW`, `A_POOL`, `A_TOPK`.
- **Higher-Level ROSETTA (`src/rosetta_hl.rs`):** Named variables (`let`), functions (`fn` / `return`), structured `if / else`, `while`, `for .. in`, and `module` / `import`, lowering cleanly to canonical labeled ROSETTA and standard SYNAPSE bytes. See `self/programs/countdown_hl.rosetta`.
- **Safety Boundary:**
  - Enforced execution step limit (`ScrawlVM::with_max_steps`) that traps cleanly on infinite loops instead of stopping silently.
  - Authenticated SYNAPSE frames (`SYNAPSE_FLAG_SIGNED = 0x02`) using pure-Rust HMAC-SHA256 with constant-time verification and 8-byte `key_id`.
- **Standard Host Interface:** Uniform `ScrawlHost`, `HostProgram`, `HostInputs`, and `HostOutput` in both Rust (`src/host.rs`) and Python (`python/scrawl/host.py`).
- **VecMatrix Linear Algebra (`src/linalg.rs`, `LinAlgOp` 0x80–0x8E):** `linalg.solve`, `linalg.lstsq`, `linalg.inv`, `linalg.pinv`, `linalg.nullspace`, `linalg.colspace`, `linalg.rowspace`, `linalg.gram_schmidt`, `linalg.matpow`, `linalg.matexp`, `linalg.matlog`, `linalg.det`, `linalg.trace`, `linalg.rank`, and `linalg.complex` (`C64` complex matrix/vector operations).
- **Optional GPU Backend (`--features gpu`):** `MathBackend::Gpu` dynamically probes for an OpenCL GPU at runtime and cleanly falls back to `BlockedSimd` CPU GEMM when no GPU is present (note: GPU execution has not been benchmarked on physical GPU hardware in this build; only compile-time and CPU fallback paths are verified on CPU-only machines).
- **Complete Python Implementation (`python/scrawl/`):** Zero-dependency Python 3 VM, SYNAPSE encoder/decoder (including signed frames), ROSETTA canonical + higher-level compiler/decompiler, VecMatrix linalg, `ScrawlHost`, and cross-language Rust/Python parity tests (`python3 -m unittest discover -s python/tests -v`).

## What's New in v1.5.0 (ML & Numerical Upgrades)

SCRAWL v1.5.0 maintains **100% backward compatibility** with all v1.4.0 `.rosetta`/`.scrawl` programs and SYNAPSE binary frames while adding full ML tensor execution, low-precision dtypes, scalar arithmetic, and an accelerated CPU math backend:

- **Completed Tensor Opcodes (`src/tensor_ops.rs`):**
  - `T_SLICE` (`0x04`): multi-dimensional slicing with negative indices, optional per-axis `steps=(...)`, bounds checking, and dtype preservation.
  - `T_EINSUM` (`0x0E`): full Einstein summation parser and evaluator (`ij,jk->ik`, `bij,bjk->bik`, `i,j->ij`, `ii->`, `ij->ji`, `ij,ij->`, `ij,j->i`, implicit output) backed by SYNAPSE string operand tag `0x04`, with GEMM fast paths for 2-D and 3-D batched contractions.
  - `T_DECOMPOSE` (`0x01`): partial-pivoted `LU` (`A = P @ L @ U`), Householder `QR`, one-sided Jacobi `SVD`, `CHOLESKY` (SPD-checked), `EIGEN` (symmetric Jacobi + general Wilkinson-shifted QR), and `IDENTITY`.
  - `T_TRANSFORM` (`0x02`): `TRANSPOSE`, `RELU`, `SIGMOID`, `TANH`, `GELU`, `SOFTMAX`, `EXP`, `LOG`, `SQRT`, `ABS`, `NEG`, 1-D `DFT` (magnitude), and `FFT` (complex `[re, im]`, radix-2 Cooley-Tukey for power-of-2 lengths).
- **Low-Precision ML DTypes (`src/registers.rs`):** bit-exact IEEE-754 binary16 (`F16`), bfloat16 (`BF16`), symmetric quantized `I8` (per-tensor scale + clamping), plus `F32`, `F64`, `I64`, wired through `T_CONVERT` with real packed storage and `byte_size()`.
- **Scalar Arithmetic Extension (`0x70–0x7E`):** `ADD`, `SUB`, `MUL`, `DIV`, `MOD` (signed/unsigned with div-by-zero trap) and IEEE-754 `f64` register ops `FADD`, `FSUB`, `FMUL`, `FDIV`, `FNEG`, `FSQRT`, `I2F`, `F2I`, `FCMP`, `FLOAD`.
- **Selectable CPU Math Backend (`src/backend.rs`):** `Naive`, `BlockedSimd` (default; pure-Rust 64×64×64 cache-blocked GEMM with runtime-dispatched AVX2+FMA 4×4 microkernel, zero external dependencies), and optional `Blas` (`--features blas`, linking system `libblas` `cblas_dgemm`). Select via `SCRAWL_BACKEND` or `rosetta run --backend <naive|blocked|blas>`; inspect via `rosetta backend`. **CPU-only:** GPU dispatch is not enabled in this build.

### Measured GEMM Benchmarks (`T_EINSUM("ij,jk->ik")`, release build, Intel Xeon CPU, AVX2+FMA)

Run locally via `cargo run --release --features blas --example bench_gemm`:

| Matrix Size | `naive` | `blocked-simd` (AVX2+FMA, zero deps) | `blas` (system Netlib `libblas.so.3`) |
|---|---:|---:|---:|
| 128×128 | 2.244 ms (1.87 GFLOP/s) | **0.236 ms (17.76 GFLOP/s)** | 1.170 ms (3.59 GFLOP/s) |
| 256×256 | 18.615 ms (1.80 GFLOP/s) | **1.914 ms (17.53 GFLOP/s)** | 9.783 ms (3.43 GFLOP/s) |
| 512×512 | 260.557 ms (1.03 GFLOP/s) | **13.412 ms (20.01 GFLOP/s)** | 63.526 ms (4.23 GFLOP/s) |

## ROSETTA: compile and decompile

ROSETTA is SCRAWL's readable text. `src/rosetta.rs` compiles it to SCRAWL instructions and SYNAPSE frames and decompiles frames back to canonical text; every decoded instruction round-trips byte for byte. It reads the ROSETTA v1.1 text forms, so existing `.rosetta` programs keep compiling, and adds the readable forms chosen on 2026-12-04:

- `consensus.vote(proposal=1, agent=0, vote=APPROVE)`: every field named, compiled to the VM layout `(proposal, agent, vote)`. The v1.1 positional `consensus.vote(proposal_1, vote=APPROVE, evidence=R2)` is legacy.
- `lex.call("Heartbeat at Cafe")` or `lex.call(id=1)`: a Darmok idiom as one `LEX_CALL` (`60 01 01 01`).
- **Labels (v1.4):** a line `top:` names the next instruction, and `goto top`, `loop R1: goto top` and `call top` jump there. There is no counting of instruction numbers by hand. The decompiler writes generated labels (`L4:`), so decompiled frames stay readable. See `self/programs/countdown.rosetta`.

Where v1.1 put operands in a different order from what the VM reads (`state.restore`, `identity.chain`, `tensor.reduce`), v1.3 emits the VM's order. The full language reference, the 84-opcode form table, the v1.1 differences and the limits are in [docs/ROSETTA.md](docs/ROSETTA.md).

## What's in this repo vs. what isn't

| Included | Not included |
|----------|----------------|
| Rust crate (`src/`, `examples/`, `benches/`, `tests/`) | Python package `src/*.py` (opcodes, vm, rosetta, …) |
| SYNAPSE encoder/decoder, identity, VM, idiom registry | The Python ROSETTA v1.1 compiler (`rosetta.py`) |
| ROSETTA v1.4 compiler / decompiler in Rust (`src/rosetta.rs`, `rosetta` CLI) | |
| Unit + integration tests (`cargo test`) | The 552 Python tests (`test_scrawl.py`, `test_v11.py`, `flux_scrawl_tests.py`) |
| `benchmarks/bench_scrawl.py` (source) | A runnable Python benchmark — that file imports the unpublished `src` package |
| `docs/IDIOMS.md` and a working LEX_CALL implementation | FLUX 2.0 (`flux_scrawl.py`) |

Python examples that live in the sibling repo [SCRAWL-Structured-…](https://github.com/ZodiacDog/SCRAWL-Structured-Compressed-Runtime-for-Agent-to-Agent-Workload-Language) also `import src.*` and will not run until that core is published.

## Benchmarks (measured)

Run the Rust benches with `cargo bench`. The tables below replace earlier typographic estimates with numbers measured from this encoder and compressor. Methodology: [BENCHMARKS.md](BENCHMARKS.md).

**Wire format size — SCRAWL (this Rust SYNAPSE encoder) vs the JSON payloads in `benchmarks/bench_scrawl.py`:**

| Operation | SCRAWL | JSON | Savings |
|-----------|--------|------|---------|
| Identity derive + verify + halt | 36 B | 192 B | **81.2%** (5.3× smaller) |
| Attention route (Q,K,V→out) + halt | 28 B | 113 B | **75.2%** (4.0× smaller) |
| 3-agent consensus round + halt | 72 B | 471 B | **84.7%** (6.5× smaller) |
| 10-instruction mixed program | 102 B | 664 B | **84.6%** (6.5× smaller) |

**Delta compression** (Rust `DeltaCompressor`, seed `0xBEEF`, depth 16):

| Payload | Raw | First send | Identical retransmit |
|---------|-----|------------|----------------------|
| Small agent state (`pos=(100,200) hp=95 ammo=30`) | 27 B | 28 B (flag + payload) | **3 B** |
| 50-byte buffer | 50 B | 51 B | **3 B (94%)** |
| Large JSON state | 294 B | 295 B | 5 B (RLE run length is capped at 255) |

The first send of a fresh payload is raw size plus a 1-byte flag: XOR against a SHA-256 expectation stream does not shrink the first message in this compressor. The **identical-retransmit 3-byte** path is real (RLE of a zero XOR against the previous message) for payloads of 255 bytes or less.

## Idioms (Darmok-style compression)

A short named phrase can stand for a whole multi-step command sequence. The standard table is **SCRAWL Idioms 1.0**. Full rules — definition record, versioning, lexicon fingerprint in the handshake, `LEX_CALL` (opcode `0x60`), the SYNAPSE flag bit, trap-on-unknown, longest-match packing, and collision handling — are in [docs/IDIOMS.md](docs/IDIOMS.md).

Four idioms are executable in this crate:

| Phrase | Expansion | Measured SYNAPSE frame |
|--------|-----------|------------------------|
| **Heartbeat at Cafe** | `I_DERIVE, I_VERIFY, X_YIELD, X_HALT` | 40 B expanded → **26 B** `LEX_CALL` (**35.0%**) |
| **Named Heartbeat** | `I_DERIVE, I_VERIFY, I_FINGERPRINT, X_YIELD, X_HALT` | 46 B → **26 B** (**43.5%**) |
| **The Round at Two** | propose, quorum 0.5, two APPROVE votes, commit, halt | 63 B → **39 B** (**38.1%**) |
| **Silent Retransmit** | host-level second `compress()` of an unchanged buffer | 50 B payload: 51 B first, **3 B** second |

```bash
cargo run --example idioms
```

Agents include the 8-byte lexicon fingerprint in `IdentityHandshake::derive_shared_key_with_lexicon`. A `LEX_CALL` for an unknown id traps; it is never a silent NOP.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                    ROSETTA v1.4                      │
│     Human-readable form (src/rosetta.rs + CLI)       │
│     84 opcodes + Idioms 1.0 macro / LEX_CALL layer   │
├─────────────────────────────────────────────────────┤
│                   SYNAPSE v1.0                       │
│          Binary wire format + CRC-32C                │
│     Magic | Version | Flags | SeqID | Payload | CRC  │
│     Flag 0x01 = frame may contain LEX_CALL           │
├─────────────────────────────────────────────────────┤
│                  SCRAWL VM v1.3                      │
│     Register-based execution engine                  │
│     256 GP + 64 tensor + 16 context registers        │
│     Unimplemented opcodes trap (not silent NOPs)     │
├──────────┬──────────┬──────────┬────────────────────┤
│ Tensor   │ Attention│ Execution│ State | Consensus   │
│ 15 ops   │ 14 ops   │ 16 ops   │ 15+12 ops          │
├──────────┴──────────┴──────────┴────────────────────┤
│              ML Identity Foundation                  │
│    a + a² + b = b² (integer-only, i128 intermediates)│
└─────────────────────────────────────────────────────┘
```

**Six operational domains — 84 base opcodes**, plus `LEX_CALL` at `0x60` in the reserved extension range `0x60–0xFF`.

- **Tensor** (15): compose, decompose, transform, reshape, slice, reduce, quantize, broadcast, fill, copy, compare, convert, normalize, random, einsum
- **Attention** (14): route, mask, focus, scatter, gather, cross, self, multi-head, sparse, linear, flash, window, pool, topk
- **Execution** (16): nop, halt, yield, abort, branch, loop, call, return, fork, join, trap, resume, spawn, kill, sleep, wake
- **State** (15): sync, lock, unlock, delta, apply, snapshot, restore, publish, subscribe, watch, cas, load, store, evict, prefetch
- **Consensus** (12): propose, vote, commit, reject, quorum, escalate, timeout, revoke, delegate, audit, veto, ratify
- **Identity** (12): derive, verify, baseline, reconstruct, rotate, challenge, respond, bind, unbind, fingerprint, chain, split

See CHANGELOG.md for which of these the VM actually executes, and which still trap with a clear error.

`C_VOTE` operands are `(proposal_id, agent_id, vote_value)`. A two-operand form `(proposal_id, vote_value)` still works and uses `vm.agent_id`. Vote `0` is APPROVE, `1` is REJECT.

## The ML Identity

SCRAWL's mathematical foundation, discovered by M. L. McKnight in 1999 at Raymond High School, Mississippi:

```
a + a² + b = b²    where b = a + 1
```

This identity holds in any commutative ring. SCRAWL uses it for shared baselines, gnomon incremental chain updates, and a zero-cost algebraic check in `C_COMMIT`. **Identity authentication** (`I_VERIFY`) does *not* use that tautology alone: it recomputes the chain from the seed and depth. The complete treatment is in *The ML Identity Theorem Family* paper (17 theorems, 6 engineering applications), which is not shipped in this repository.

## Project Structure

```
scrawl/
├── src/                        # Rust implementation
│   ├── lib.rs
│   ├── opcodes.rs
│   ├── identity.rs
│   ├── registers.rs
│   ├── synapse.rs
│   ├── idioms.rs               # SCRAWL Idioms 1.0
│   ├── rosetta.rs              # ROSETTA v1.4 compiler / decompiler
│   ├── bin/rosetta.rs          # rosetta CLI
│   └── vm.rs
├── examples/
│   ├── heartbeat.rs
│   └── idioms.rs
├── tests/
├── benches/                    # Criterion (cargo bench)
├── benchmarks/                 # Python bench source (requires unpublished src/)
├── self/programs/              # ROSETTA example programs
├── docs/IDIOMS.md
├── docs/ROSETTA.md
├── README.md
├── BENCHMARKS.md
├── CHANGELOG.md
├── AUTHORS.md
├── FORKING.md
├── CONTRIBUTING.md
└── LICENSE                     # Apache 2.0
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run `cargo test` and `cargo test --release` before opening a PR.

## Fork It

SCRAWL is Apache 2.0. See [FORKING.md](FORKING.md). If you build something with SCRAWL, open an issue titled `[Fork] Your Project Name`.

## License

Apache License 2.0 — use it, modify it, ship it. See [LICENSE](LICENSE).

---

**ML Innovations Research Lab** · M. L. McKnight · ml.innovations.research.lab@gmail.com · 662-295-2269 · Pheba, Mississippi · 2026

*Built on the ML Identity — discovered 1999, Raymond High School, Mississippi*
