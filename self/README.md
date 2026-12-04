# SCRAWL-in-SCRAWL

**SCRAWL programs that implement SCRAWL's own primitives.**

This directory contains ROSETTA pseudocode programs that exercise SCRAWL's core subsystems using SCRAWL's own instruction set. This is self-hosting — the ISA is expressive enough to implement the operations it was designed to support.

## Programs

| Program | What It Implements | Instructions |
|---------|-------------------|-------------|
| `identity_chain.rosetta` | ML Identity chain derivation and fingerprint verification | Identity + Execution |
| `consensus_round.rosetta` | Full propose→vote→commit consensus cycle | Consensus + Identity + Execution |
| `fused_attention.rosetta` | Identity-verified attention computation pipeline | Attention + Identity + Execution |

## Running

These are ROSETTA programs. Compile and run them with the ROSETTA v1.3 compiler in this repository (`src/rosetta.rs`):

```bash
cargo run --bin rosetta -- run self/programs/identity_chain.rosetta
cargo run --bin rosetta -- run self/programs/consensus_round.rosetta    # yielded: [1]
cargo run --bin rosetta -- run self/programs/fused_attention.rosetta    # yielded: [1]
cargo run --bin rosetta -- list self/programs/consensus_round.rosetta   # text | mnemonic | bytes
```

`tests/rosetta.rs` compiles, round-trips and runs all three. `consensus_round.rosetta` uses the canonical vote form `consensus.vote(proposal=1, agent=0, vote=APPROVE)`; its earlier `agent=agent_N` lines did not compile with ROSETTA v1.1. See [docs/ROSETTA.md](../docs/ROSETTA.md).

With the unpublished Python core (ROSETTA v1.1), the equivalent was:

```python
from src.rosetta import compile_program
from src.vm import ScrawlVM

with open("self/programs/identity_chain.rosetta") as f:
    source = f.read()

program = compile_program(source, strict=False)
vm = ScrawlVM()
result = vm.execute(program)
print(f"Success: {result.success}, Yielded: {result.yielded_values}")
```

## Why This Matters

Self-hosting is a standard expressiveness proof for programming languages. If a language can implement itself, it has sufficient expressive power for general computation within its domain. These programs demonstrate that SCRAWL's 84-opcode ISA is not merely a collection of primitives — it's a coherent computational model that can express its own operational semantics.

**For fork builders:** If you're extending SCRAWL with domain-specific opcodes (0x60–0xFF), write a self-hosted program that exercises your extension. If you can't express your domain's core operation as a SCRAWL program, your opcodes might need redesigning.

---

**ML Innovations LLC** · M. L. McKnight · Pheba, Mississippi · 2026
