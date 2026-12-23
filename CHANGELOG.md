# Changelog

## [1.6.0] - 2026-12-23

**Creator:** Michael L. McKnight (ML) / ML Innovations Research Lab  
**Contributor:** Korg (AI assistant, Grok Bot)

### Added
- **Full 84-opcode base ISA execution** (`src/vm.rs`, `src/vm_ops.rs`): implemented all 40 previously trapping base opcodes across Execution, State, Identity, Consensus, Tensor, and Attention (`unimplemented_opcodes()` is now empty).
- **Deterministic cooperative concurrency & messaging**: `X_FORK`, `X_JOIN`, `X_SPAWN`, `X_KILL`, `X_SLEEP`, `X_WAKE`, `X_RESUME`, `S_PUBLISH`, `S_SUBSCRIBE`, `S_WATCH`, `S_DELTA`, `S_APPLY`, and `S_PREFETCH`.
- **Higher-Level ROSETTA (`src/rosetta_hl.rs`)**: `let` variables, `fn` functions, structured `if / else`, `while`, `for`, and `module` / `import`, lowering to canonical labeled ROSETTA without changing bytes for existing canonical `.rosetta`/`.scrawl` programs.
- **Safety boundary**: enforced VM step-limit trapping (`with_max_steps` / `set_max_steps`) and HMAC-SHA256 signed SYNAPSE frames (`SYNAPSE_FLAG_SIGNED = 0x02`, `encode_signed_frame`, `decode_verified_frame`, `verify_frame_signature`).
- **Standard Host Interface**: `ScrawlHost`, `HostProgram`, `HostInputs`, `HostOutput` in Rust (`src/host.rs`) and Python (`python/scrawl/host.py`).
- **VecMatrix Linear Algebra (`src/linalg.rs`, `LinAlgOp` 0x80–0x8E)**: `solve`, `lstsq`, `inv`, `pinv`, `nullspace`, `colspace`, `rowspace`, `gram_schmidt`, `matpow`, `matexp`, `matlog`, `det`, `trace`, `rank`, and `C64` complex matrix/vector operations.
- **Optional GPU backend (`--features gpu`)**: `MathBackend::Gpu` dynamic OpenCL GEMM with clean fallback to `BlockedSimd` when no GPU is present (compile- and fallback-tested on CPU-only hardware; no physical GPU speedup claimed).
- **Pure-Python SCRAWL package (`python/scrawl/`)** and Rust/Python cross-language parity tests (`python/tests/test_parity.py`).
- **New example programs**: `self/programs/countdown_hl.rosetta`, `self/programs/linear_system_hl.rosetta`, `self/programs/concurrent_pubsub.rosetta`, `self/programs/identity_protocol.rosetta`.

## [1.5.0] — 2026-12-20

Created by Michael L. McKnight (ML) / ML Innovations Research Lab (`ml.innovations.research.lab@gmail.com`). v1.5.0 ML tensor, dtype, scalar arithmetic, and SIMD/BLAS backend upgrades by Korg (AI assistant, Grok Bot), contributor.

### Added

- **Completed 4 previously unimplemented tensor opcodes (`src/tensor_ops.rs`):**
  - `T_SLICE` (`0x04`): multi-dimensional slicing with negative indices, optional `steps=(...)`, bounds checking, and dtype preservation.
  - `T_EINSUM` (`0x0E`): general Einstein summation parser & evaluator with GEMM fast paths for 2-D and 3-D batched contractions.
  - `T_DECOMPOSE` (`0x01`): `LU` (partial-pivoted, `A = P @ L @ U`), `QR` (Householder), `SVD` (one-sided Jacobi), `CHOLESKY` (SPD), `EIGEN` (symmetric Jacobi + general shifted QR), and `IDENTITY`.
  - `T_TRANSFORM` (`0x02`): `TRANSPOSE`, `RELU`, `SIGMOID`, `TANH`, `GELU`, `SOFTMAX`, `EXP`, `LOG`, `SQRT`, `ABS`, `NEG`, 1-D `DFT` (magnitude), and `FFT` (complex `[re, im]`, radix-2 Cooley-Tukey for power-of-2 lengths).
- **SYNAPSE string operand tag (`0x04`):** UTF-8 length-prefixed string operands for `T_EINSUM` expressions, 100% backward compatible with existing v1.0–v1.4 frames.
- **Low-precision ML dtypes (`src/registers.rs`):** bit-exact IEEE-754 `f16`, `bf16`, symmetric quantized `int8`, plus `i64` (`DType::BFloat16 = 8`, `DType::Int64 = 9`) with real packed storage and `T_CONVERT` support (`dtype=F16|BF16|I8|...`).
- **Scalar arithmetic extension (`0x70–0x7E`):** `ADD`, `SUB`, `MUL`, `DIV`, `MOD` (signed/unsigned with div-by-zero trap) and IEEE-754 `f64` ops `FADD`, `FSUB`, `FMUL`, `FDIV`, `FNEG`, `FSQRT`, `I2F`, `F2I`, `FCMP`, `FLOAD`.
- **Selectable CPU math backend (`src/backend.rs`):** `Naive`, `BlockedSimd` (pure-Rust 64×64×64 cache-blocked GEMM with runtime-dispatched AVX2+FMA 4×4 microkernel, default, zero deps), and optional `--features blas` linking system `cblas_dgemm`. Added `rosetta backend` and `rosetta run --backend <naive|blocked|blas>`.
- **Examples & tests:** `self/programs/mlp_forward.rosetta`, `self/programs/scalar_ml.rosetta`, `examples/bench_gemm.rs`, and `tests/ml_v15.rs` (103 total tests passing under both default and `--features blas` builds).

### Backward Compatibility

- All 84 base opcodes (`0x00–0x5B`), `LEX_CALL` (`0x60`), and SYNAPSE tags `0x01–0x03` are unchanged.
- Verified 100% parity and byte-identical SYNAPSE round-trips on VecMatrix (13 SCRAWL programs, 38 test cases) and Thermal-Management-Wafers (9 SCRAWL programs, 28 test cases).

## [1.4.0] — 2026-12-04

Created by M. L. McKnight / ML Innovations Research Lab. Labels and release binaries by Korg (AI assistant, Grok Bot), contributor.

### Added

- **Labels in ROSETTA text (ROSETTA 1.4).** A line `name:` defines a label at the next instruction. `goto name`, `loop R1: goto name` and `call name` / `R2 = call name(R1)` resolve it to the instruction index the VM jumps to. Resolution is two-pass (forward references work) and counts macro expansions. Undefined labels, duplicate labels and reserved or register-like names are compile errors with line numbers. Unused labels are notes. Syntax decision and rules: [docs/ROSETTA.md](docs/ROSETTA.md#labels-v14-decided-2026-12-04).
- **Generated labels in the decompiler.** `decompile` / `decompile_frame` print `L<index>:` before every in-program jump target and `goto L<index>` in the jump, so round-trips stay readable and byte-identical. `decompile_instruction` still prints numbers.
- `self/programs/countdown.rosetta`: a labelled counted loop and branch, which yields `3, 2, 1, 0`. CI runs it.
- `rosetta check <file>` (compile only, exit 0/1) and `rosetta --version`.
- **Release workflow** (`.github/workflows/release.yml`): on each published release it builds `rosetta` for Linux x86_64, macOS arm64 and x86_64, and Windows x86_64. It attaches the archives and a `SHA256SUMS` file to the release.
- 9 label tests (89 tests in total, up from 80).

### Changed

- `ROSETTA_VERSION` is `"1.4"`. Programs without labels compile to the same bytes as in 1.3.0. Decompiled text of programs with in-program jump targets now contains generated labels instead of numbers.

### Not changed

- The ISA, SYNAPSE format, VM and Idioms 1.0 are unchanged. Labels are text only.

## [1.3.0] — 2026-12-04

Created by M. L. McKnight / ML Innovations Research Lab. ROSETTA compiler by Korg (AI assistant, Grok Bot), contributor.

### Added

- **ROSETTA v1.3 compiler and decompiler in Rust** (`src/rosetta.rs`, zero runtime dependencies). Before this release the repository had no ROSETTA compiler; `.rosetta` files were source only. It compiles text to instructions and SYNAPSE frames (`compile`, `compile_program`, `compile_to_frame`, `encode`) and decompiles frames to canonical text (`decompile`, `decompile_frame`). Compilation is strict: an unknown line is an error with its line number, never dropped. Full reference: [docs/ROSETTA.md](docs/ROSETTA.md).
- **`rosetta` command-line tool** (`src/bin/rosetta.rs`): `compile`, `decompile` (file or `-x` hex), `list` (text, mnemonic and bytes per instruction) and `run` (execute on the VM).
- All ROSETTA v1.1 text forms (from the Python `rosetta.py` patterns), so existing programs keep compiling, plus forms v1.1 lacked: `loop R1: goto N` (`X_LOOP`), `state.watch(...)` (`S_WATCH`), `R6 = state.compare_and_swap(R5, expected=E, new=N)`, `CR0 = identity.establish_baseline(seed=S, depth=D)`, and the raw form `MNEMONIC(operands)` for any instruction.
- **Canonical vote form** (decided 2026-12-04): `consensus.vote(proposal=1, agent=0, vote=APPROVE)`, every field named, any order, compiled to the VM layout `(proposal, agent, vote)`. `evidence=` is accepted and noted as not carried. The v1.1 positional form `consensus.vote(proposal_N, vote=V, evidence=R)` still compiles with its v1.1 bytes and is reported as legacy.
- **Darmok idiom text form** (decided 2026-12-04): `lex.call("Heartbeat at Cafe")` / `lex.call(id=N)` with named parameters, compiled to exactly the `LEX_CALL` bytes `idioms::lex_call` produces (`60 01 01 01` for id 1 with defaults). Host-level id 4 and unknown phrases or ids are compile errors.
- The three ROSETTA v1.1 built-in macros (`fused_attention`, `identity_check`, `state_checkpoint`), now expanded in full.
- `tests/rosetta.rs` and new unit tests: round-trips for every form, the published byte strings, idioms 1-3, the three example programs, and the v1.3 layout changes. CI now runs the three example programs through the `rosetta` tool.

### Changed

- Where ROSETTA v1.1 put operands in a different order from what the VM reads, the compiler now emits the VM's order: `R7 = state.restore(snapshot_1)` is `(1, 7)`, `R3 = identity.chain(CR0)` is `(0, 3)`, `TR1 = tensor.reduce(TR0, op=MEAN)` is `(1, 0, 1)` (with `axis=` carried after the op). See the table in docs/ROSETTA.md.
- `self/programs/consensus_round.rosetta` uses the canonical vote form. Its `agent=agent_N` vote lines did not compile with ROSETTA v1.1.
- Register operands are checked against their bank (R0-R255, TR0-TR63, CR0-CR15) at compile time.
- Contact email corrected to `ml.innovations.research.lab@gmail.com` (with the s) in the crate metadata, docs and Word document.

### Fixed (VM)

- `X_BRANCH` honors its else target: with three operands, it jumps to operand 2 when the condition register is 0. Two-operand branches fall through as before. (ROSETTA's `if R0: goto 2 else: goto 3` encoded the else target, but the v1.2 VM ignored it.)
- `S_EVICT` with an index outside TR0-TR63 traps instead of panicking.

### Not changed

- The 84-opcode ISA, SYNAPSE format, Idioms 1.0 lexicon and fingerprint, and the set of VM-implemented opcodes (39 of 84 plus `LEX_CALL`) are unchanged.
- `tensor.einsum` has no readable form (its expression is a string and SYNAPSE has no string operand type). The Python core is still not in this repository.

## [1.2.0] — 2026-11-22

Local working tree. Not yet published to GitHub.

Created by M. L. McKnight / ML Innovations Research Lab. v1.2 fixes and the idiom layer by Korg (AI assistant, Grok Bot).

### Fixed

- Proper Cargo layout (`src/`, `examples/`, `benches/`, `tests/`) so `cargo build`, `cargo test`, `cargo test --release`, and `cargo run --example heartbeat` work out of the box.
- `C_COMMIT` no longer fails to compile (E0499: `emit_trace` while a proposal was mutably borrowed).
- `I_VERIFY` / `ml_identity_verify` no longer panic in debug on realistic 32-bit chain values (i128 intermediates).
- `I_VERIFY` is now a real check: it recomputes `ml_identity_chain(seed, depth)` and the fingerprint and compares them to the stored baseline. Tampered chains and fingerprints fail. Tests cover this.
- Unimplemented opcodes no longer silently NOP. They trap with a clear error message.
- `C_VOTE` canonical operands are `(proposal_id, agent_id, vote_value)`. A two-operand form `(proposal_id, vote_value)` still uses `vm.agent_id`.
- README and BENCHMARKS quotes use measured SYNAPSE and delta sizes. The true 3-byte identical-retransmit path is kept. The `github.com/ZodiacDog/SCRAWL-v1.1` URL is replaced with `https://github.com/ZodiacDog/SCRAWL-v1.1`. The missing Python core is stated clearly, not fabricated.
- LICENSE copyright placeholder filled as `Copyright 2026 M. L. McKnight, ML Innovations Research Lab`. Contact email and phone already present in the project are unchanged.

### Added

- **SCRAWL Idioms 1.0** (`src/idioms.rs`, `docs/IDIOMS.md`, `examples/idioms.rs`): Darmok-style phrase compression. Registry, longest-match packer, `LEX_CALL` (0x60), SYNAPSE flag bit 0x01, lexicon fingerprint in `derive_shared_key_with_lexicon`, trap on unknown idiom.
- Built-in executable idioms: Heartbeat at Cafe, Named Heartbeat, The Round at Two; host-level Silent Retransmit (50 B → 3 B on the second send).
- Additional straightforward opcodes (see lists below).
- Per-instruction timeout is now enforced (the field existed in v1.1 but was unused).
- `IdentityBaseline::verify_integrity`, `Opcode::from_byte` is a safe match (no `transmute`).

### Opcode coverage (VM)

**Implemented (39 of 84 base + `LEX_CALL`):**

- Execution: `X_NOP`, `X_HALT`, `X_YIELD`, `X_ABORT`, `X_TRAP`, `X_BRANCH`, `X_LOOP`, `X_CALL`, `X_RETURN`
- Identity: `I_DERIVE`, `I_BASELINE`, `I_VERIFY`, `I_FINGERPRINT`, `I_CHAIN`
- Consensus: `C_PROPOSE`, `C_VOTE`, `C_QUORUM`, `C_COMMIT`, `C_REJECT`, `C_AUDIT`
- Tensor: `T_FILL`, `T_NORM`, `T_COPY`, `T_RESHAPE`, `T_COMPOSE` (dot, hadamard), `T_COMPARE`, `T_CONVERT`, `T_REDUCE`
- Attention: `A_ROUTE`, `A_SELF`
- State: `S_SYNC`, `S_LOCK`, `S_UNLOCK`, `S_SNAPSHOT`, `S_RESTORE`, `S_LOAD`, `S_STORE`, `S_CAS`, `S_EVICT`
- Extension: `LEX_CALL` (0x60)

**Still trapping (45 of 84) — not silent NOPs:**

- Execution: `X_FORK`, `X_JOIN`, `X_RESUME`, `X_SPAWN`, `X_KILL`, `X_SLEEP`, `X_WAKE`
- Identity: `I_RECONSTRUCT`, `I_ROTATE`, `I_CHALLENGE`, `I_RESPOND`, `I_BIND`, `I_UNBIND`, `I_SPLIT`
- Consensus: `C_ESCALATE`, `C_TIMEOUT`, `C_REVOKE`, `C_DELEGATE`, `C_VETO`, `C_RATIFY`
- Tensor: `T_DECOMPOSE`, `T_TRANSFORM`, `T_SLICE`, `T_QUANTIZE`, `T_BROADCAST`, `T_RANDOM`, `T_EINSUM`
- Attention: `A_MASK`, `A_FOCUS`, `A_SCATTER`, `A_GATHER`, `A_CROSS`, `A_MULTI_HEAD`, `A_SPARSE`, `A_LINEAR`, `A_FLASH`, `A_WINDOW`, `A_POOL`, `A_TOPK`
- State: `S_DELTA`, `S_APPLY`, `S_PUBLISH`, `S_SUBSCRIBE`, `S_WATCH`, `S_PREFETCH`

These still trap because there was no precise operand specification in the published tree, or they need runtime features (threads, async sleep, a real pub/sub fabric) that a conservative first pass should not invent.

### Breaking / behavior changes

- Programs that relied on unimplemented opcodes being silent NOPs will now trap.
- `I_VERIFY` will fail if the stored chain does not recompute from the seed (the old check was a tautology and always passed in release).
- `C_VOTE` with three operands is `(prop, agent, vote)`, not `(prop, vote, unused)`.
- `derive_shared_key_with_lexicon` is the handshake entry point that binds Idioms 1.0.

## [1.1.0] — 2026-02-15

Initial public Rust upload of the 84-opcode ISA, SYNAPSE, identity, and a partial VM. Layout and several behaviors were later corrected in 1.2.0.
