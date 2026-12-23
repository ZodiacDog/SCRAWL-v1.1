# ROSETTA v1.4: the SCRAWL text language and its compiler

**SCRAWL** created by M. L. McKnight / ML Innovations Research Lab.
ROSETTA v1.3/v1.4 compiler and decompiler: Korg (AI assistant, Grok Bot), contributor.

ROSETTA ("Readable Output System for Evaluating Transparent Transactions in Agents") is SCRAWL's
readable text. Every SCRAWL instruction has a ROSETTA line; the compiler turns lines into SYNAPSE
bytes and the decompiler turns bytes back into lines. Agents exchange the compact bytes, and any
frame can still be read and audited as text.

This repository now includes a ROSETTA compiler and decompiler written in Rust (`src/rosetta.rs`,
zero runtime dependencies) and a command-line tool (`src/bin/rosetta.rs`). Before v1.3 the only
ROSETTA compiler was the Python `rosetta.py` (ROSETTA v1.1), which is part of the unpublished
Python core and is not in this repository.

## Install the `rosetta` tool

```bash
# From source (needs Rust 1.70+):
cargo install --git https://github.com/ZodiacDog/SCRAWL-v1.1 --tag v1.4.0 --bin rosetta
rosetta --version        # rosetta 1.4.0 (ROSETTA 1.4)
```

Prebuilt binaries for Linux (x86_64), macOS (Apple silicon and Intel) and Windows (x86_64) are
attached to each GitHub release from v1.4.0 on, with a `SHA256SUMS` file. The `release` workflow
builds them from the tagged source.

## Quick start

```bash
cargo run --bin rosetta -- run self/programs/consensus_round.rosetta
cargo run --bin rosetta -- run self/programs/countdown.rosetta      # labels: yields [3, 2, 1, 0]
cargo run --bin rosetta -- list self/programs/identity_chain.rosetta
cargo run --bin rosetta -- compile self/programs/fused_attention.rosetta -o fused.synapse
cargo run --bin rosetta -- decompile fused.synapse
cargo run --bin rosetta -- decompile -x "53 43 52 57 10 01 00 00 00 00 0b 01 60 03 01 01 01 fe 95 03 01 10 ce 62 7b cd"
```

| Command | What it does |
|---------|--------------|
| `compile <file> [-o <out>]` | Compiles to one SYNAPSE frame: hex on stdout, or binary to `<out>`. |
| `decompile <file>` / `decompile -x <hex>` | Decodes a frame (CRC checked) and prints canonical ROSETTA. |
| `list <file>` | One row per instruction: canonical text, mnemonic, SYNAPSE bytes. |
| `run <file>` | Compiles and runs on the SCRAWL VM; prints success, yielded values and any trap. Exits 1 if the program traps. |
| `check <file>` | Compiles only. Exits 0 and prints `ok` if the file compiles, 1 otherwise. |
| `--version` | Prints the crate and ROSETTA language versions. |

Compiler notes (legacy forms, values that are not carried, unused labels) are printed on stderr as
`<file>: line <N>: note: <message>`. An error is printed as
`<file>: line <N>: cannot compile '<text>': <message>` and the tool exits 1. Other tools, such as
Code Cleaner, read these lines.

From Rust:

```rust
use scrawl::rosetta;
use scrawl::vm::ScrawlVM;

let program = rosetta::compile("CR0 = identity.derive(seed=0xCAFE, depth=16)\nR1 = identity.verify(CR0, R0)\nyield R1\nhalt").unwrap();
let frame = rosetta::encode(&program);            // SYNAPSE frame, 40 bytes
let text = rosetta::decompile_frame(&frame).unwrap();
let result = ScrawlVM::new().execute(&program);   // yielded [1]
```

API: `compile`, `compile_program` (instructions plus notes), `compile_line`, `compile_to_frame`,
`encode`, `instruction_bytes`, `decompile`, `decompile_instruction`, `decompile_frame`, `raw_form`,
and the `FORMS` table.

## Rules

- **One statement per line.** Blank lines and `#` comments (whole-line or after a statement) are
  ignored. Line numbers in errors are 1-based source lines.
- **Strict.** A line that matches no form is an error with its line number. Nothing is silently
  dropped (ROSETTA v1.1's non-strict mode dropped such lines).
- **Whitespace is free** around punctuation: `CR0=identity.derive(seed=0xCAFE,depth=16)` is the
  same as the canonical spacing.
- **Registers.** `R0`-`R255` (general), `TR0`-`TR63` (tensor), `CR0`-`CR15` (context). As in
  ROSETTA v1.1, the prefix is not encoded: `CR0`, `R0` and `0` are all the integer 0, and the
  opcode decides the bank. The compiler checks the index against the bank the form expects and
  rejects an index outside it (the VM would panic on it). The decompiler prints the bank the VM
  uses.
- **Integers** are decimal or `0x` hex, optionally negative. **Floats** need a decimal point or an
  exponent where a float is expected (`threshold=0.67`); an integer there is read as a float.
- **Mode names** (`DOT`, `SUM`, `APPROVE`, ...) are case-insensitive; a number is also accepted.
  Values outside a mode table print as numbers.
- **Prefixed ids** are as in ROSETTA v1.1: `proposal_1`, `agent_0`, `snapshot_3`, `resource_4`.
  Snapshot and resource ids may also be bare numbers; proposal ids in `consensus.*` forms keep the
  `proposal_` prefix, except in the named vote form.
- **Raw form.** Any instruction can be written `MNEMONIC(operands)`, with integer, float and
  `[int, ...]` list operands, for example `X_FORK(1, 2)` or `LEX_CALL(4)`. The decompiler prints
  the raw form whenever an instruction's operands do not fit a readable form, so every decoded
  instruction decompiles to text that compiles back to identical bytes.
- **Frames.** `encode` sets the SYNAPSE lexicon flag (`0x01`) when the program contains
  `LEX_CALL`, as `idioms::encode_with_idioms` does.

## Labels (v1.4, decided 2026-12-04)

A line that is just a name and a colon defines a **label**. It names the index of the next
instruction. `goto`, `loop` and `call` accept a label wherever they accept an instruction number:

```text
R9 = state.compare_and_swap(R1, expected=0, new=3)   # R1 = 3

top:
yield R1
loop R1: goto top                 # yields 3, 2, 1

if R1: goto failed else: goto done

failed:
trap(1)

done:
yield R1                          # yields 0
halt
```

That is `self/programs/countdown.rosetta`. It compiles to the same bytes as the numbered version
`loop R1: goto 1` / `if R1: goto 4 else: goto 5`.

- **Syntax: `name:` alone on its line.** This was chosen over `@name` or `label name:` because it is
  what assembly languages and most readers already know, it adds no new symbol, and `goto name`
  reads as plain English. A comment may follow (`top:  # loop start`).
- **Names**: letters, digits and `_`, starting with a letter or `_`. A name cannot be a keyword
  (`if else goto loop call return yield halt nop abort trap`), cannot read as a register (`R7`,
  `TR0`, `CR1`) and cannot read as a v1.1 call target (`func_00A`).
- **Where labels go**: the targets of `if R: goto T [else: goto E]` (`X_BRANCH`),
  `loop R: goto T` (`X_LOOP`) and `call T` / `R2 = call T(R1)` (`X_CALL`). These are the
  instruction-index operands the VM jumps to. SCRAWL has no unconditional jump opcode. Other
  operands named `entry=`, `handler=` or `targets=` (`execution.spawn`, `state.subscribe`,
  `state.watch`, `execution.fork`) belong to opcodes the VM does not run yet, so they stay numbers.
- **Resolution** is two-pass, so a label can be used before it is defined. A label counts
  instructions, not lines, so a macro such as `state_checkpoint(...)` (three instructions) moves
  later labels by three. A label after the last instruction is the program length, where the VM
  stops.
- **Errors**: an undefined label, a label defined twice (the message names the first line), and a
  reserved or register-like name are compile errors with the line number. A label that nothing
  jumps to is a **note**.
- **Labels are text only.** Nothing about them is in the SYNAPSE bytes.
- **Decompiler**: `decompile` and `decompile_frame` give every jump target inside the program a
  generated label `L<index>` (`L4:` before instruction 4) and write `goto L4`, so decompiled
  programs stay readable and compile back to identical bytes. Targets outside the program stay
  numbers. `decompile_instruction` (one instruction, no context) prints numbers.

## The canonical readable forms (decided 2026-12-04)

ML Innovations chose these forms for readability (see the Code Cleaner
[DECISIONS.md](https://github.com/ZodiacDog/Code-Cleaner/blob/main/docs/languages/scrawl/DECISIONS.md)).
ROSETTA v1.3 implements them.

### Votes: `consensus.vote(proposal=1, agent=0, vote=APPROVE)`

Every field is named, in any order, so the order cannot be misread. It compiles to the v1.2 VM
layout `(proposal, agent, vote)`:

| Text | SYNAPSE bytes |
|------|---------------|
| `consensus.vote(proposal=1, agent=0, vote=APPROVE)` | `41 03 01 01 01 00 01 00` |
| `consensus.vote(proposal=1, agent=1, vote=REJECT)` | `41 03 01 01 01 01 01 01` |

- `proposal`, `agent` and `vote` are required. `proposal=proposal_1` and `agent=agent_0` are also
  accepted. Votes: `APPROVE` = 0, `REJECT` = 1, `ABSTAIN` = 2.
- `evidence=R5` is accepted for documentation and reported as a note, but it is **not carried**:
  the vote layout has no evidence slot.
- **Legacy:** the ROSETTA v1.1 positional form `consensus.vote(proposal_1, vote=APPROVE,
  evidence=R2)` still compiles with its v1.1 meaning, `(1, 0, 2)`, and the compiler notes that it is
  legacy. The VM reads those bytes as agent 0 voting 2 (ABSTAIN), so the decompiler prints
  `consensus.vote(proposal=1, agent=0, vote=ABSTAIN)`, which is what actually runs.
- A mixed form such as `consensus.vote(proposal_1, agent=agent_0, vote=APPROVE)` (which ROSETTA
  v1.1 could not compile) is an error that shows the canonical form. `self/programs/consensus_round.rosetta`
  now uses the canonical form.

### Darmok idioms: `lex.call("Heartbeat at Cafe")`

A SCRAWL Idioms 1.0 phrase (see [IDIOMS.md](IDIOMS.md)) is written `lex.call("<phrase>")` or
`lex.call(id=N)`, with optional named parameters. It compiles to one `LEX_CALL` (`0x60`), byte for
byte what `idioms::lex_call` produces:

| Text | SYNAPSE bytes |
|------|---------------|
| `lex.call("Heartbeat at Cafe")` or `lex.call(id=1)` | `60 01 01 01` |
| `lex.call("Heartbeat at Cafe", seed=0xCAFE, depth=16)` | `60 03 01 01 01 fe 95 03 01 10` |
| `lex.call("Named Heartbeat")` | `60 01 01 02` |
| `lex.call("The Round at Two")` | `60 01 01 03` |
| `lex.call("The Round at Two", prop=1, data_reg=0, agent0=0, agent1=1, quorum=0.5, dest=1)` | `60 07 01 03 01 01 01 00 01 00 01 01 02 00 00 00 00 00 00 e0 3f 01 01` |

- Parameters: ids 1 and 2 take `seed`, `depth`; id 3 takes `prop`, `data_reg`, `agent0`, `agent1`,
  `quorum`, `dest`. These are `idioms::expand`'s parameters, in operand order. A parameter left out
  takes `expand`'s default; when a later parameter is given, earlier ones are written out with their
  defaults (`lex.call(id=1, depth=16)` is `60 03 01 01 01 fe 95 03 01 10`).
- The phrase is matched like `idioms::lookup_phrase` (case and spacing ignored); a non-canonical
  spelling is noted. The decompiler prints the lexicon spelling and the parameters that are on the
  wire.
- id 4 ("Silent Retransmit") is a host-level idiom and `LEX_CALL 4` traps in the VM, so
  `lex.call("Silent Retransmit")` is a compile error. Unknown phrases and ids are errors. The raw
  form `LEX_CALL(4)` still writes those bytes if you need them.
- Phrases 5-16 in IDIOMS.md have no id yet and cannot be compiled.

## Where v1.3 differs from ROSETTA v1.1

ROSETTA v1.1 text keeps compiling, with these deliberate changes. The rule, as for votes: where
v1.1's operand order disagreed with what the VM executes, the bytes now say what the text says.

| Text | ROSETTA v1.1 bytes (operands) | v1.3 | Why |
|------|-------------------------------|------|-----|
| `R7 = state.restore(snapshot_1)` | `(7, 1)` | `(1, 7)` | The VM reads `S_RESTORE` as `(snapshot, dest)`; v1.1's order restored snapshot 7 into R1. |
| `R3 = identity.chain(CR0, depth=8)` | `(3, 0, 8)` | `(0, 3, 8)`; also `R3 = identity.chain(CR0)` = `(0, 3)` | The VM reads `I_CHAIN` as `(cr_src, dest)` and writes the chain length; `depth` is carried but not used by the VM. |
| `TR1 = tensor.reduce(TR0, axis=0, op=MEAN)` | `(1, 0, 0, 1)` | `(1, 0, 1, 0)`; also `TR1 = tensor.reduce(TR0, op=MEAN)` = `(1, 0, 1)` | The VM reads the op at operand 2; v1.1 put the axis there, so `op=MEAN` ran as SUM. The VM reduces over all elements; `axis` is carried but not used. |
| `R6 = state.compare_and_swap(R5, expected=10, new=99)` | no such form | `(5, 10, 99, 6)` | New form for the VM layout `(reg, expected, new, result)`. v1.1's three-operand `R0 = state.compare_and_swap(R1, R2)` still compiles to `(0, 1, 2)` as legacy; the VM traps on it. |
| `CR0 = identity.establish_baseline(seed=0xCAFE, depth=16)` | no such form | `(0, 0xCAFE, 16)` | New form for what the VM runs (it treats `I_BASELINE` like `I_DERIVE`). v1.1's `pair=(agent_1, agent_2)` form still compiles, to `(0, [1, 2])`, as legacy; the VM traps on it. |
| `if R0: goto 2 else: goto 3` | `(0, 2, 3)` | same bytes | The v1.2 VM ignored the else target and fell through. The v1.3 VM jumps to it. `if R0: goto 2` (two operands) still falls through. |
| `loop R1: goto 0` | no compile form (v1.1 printed `for i in range(R1): # body@.., end@..`) | `(1, 0)` | New form: decrement R1 and jump to the target while it is still nonzero, as the VM runs `X_LOOP`. |
| `R2 = call 5(R1)` | `R2 = call func_0005([])` = `(5, [], 2)` | `(5, [1], 2)` | Arguments are now parsed into the list (v1.1 always wrote `[]`). Targets print as decimal instruction indices; v1.1's `func_XXXX` (hex) is still accepted. The VM jumps to the target and pushes a return address; it does not write the destination register (`return R` yields). |
| macros (`fused_attention`, `identity_check`, `state_checkpoint`) | only the first instruction | the whole expansion | v1.1's `compile_line` kept only the first instruction of a macro. |
| `CR0`-style prefixes | any index | index checked against the bank | Out-of-bank registers panic the VM. |

Other choices where v1.1's Python encoding is not available: `tensor.slice` ranges `[0:2, 1:3]`
are encoded as one flat list `[0, 2, 1, 3]`, and the `pair=(agent_1, agent_2)` and call-argument
lists as plain lists, because SYNAPSE (Rust) has only integer, float and integer-list operands.

## Limits

- **`tensor.einsum`** has no readable form: its `expr` is a string and SYNAPSE has no string
  operand type, so the line is an error. Use the raw form for its integer operands.
- **45 opcodes still trap in the VM** (see the table and CHANGELOG). They compile, decompile and
  round-trip, but executing them traps with "unimplemented opcode". For those opcodes the register
  banks the decompiler prints follow the operand's role in the v1.1 decompiler, not VM behavior.
- `consensus.reject(proposal_1, reason=3)`: the VM treats operand 1 as a register and clears it
  (sets R3 to 0). `state.load(addr=N)` and `state.store(addr=N, R1)` use `addr` as a general
  register index (`R0 = R[N]`, `R[N] = R1`). These are VM behaviors, unchanged here.
- The two-operand VM vote `(proposal, vote)`, which votes as `vm.agent_id`, has no readable form
  (the decision requires `agent`); it decompiles to the raw `C_VOTE(1, 0)`.
- There is no text form for user-defined macros; the three v1.1 built-ins are supported.

## All 84 opcodes

`{N:KIND}` is operand N on the wire, written as KIND: `R`/`TR`/`CR` registers, `INT`, `HEX`
(printed `0xCAFE`), `FLOAT`, a mode table name (`COMPOSE`, `REDUCE`, `VOTE`, ...), `AGENTS`
(`[agent_0, agent_1]`), `DIMS` (`(2, 3)`), `RANGES` (`[0:2, 1:3]`), `PAIR` (`(agent_1, agent_2)`),
`SNAPSHOT` (`snapshot_3`), `RESOURCE` (`resource_4`), `TARGET` (instruction index), `ARGS`
(`R1, R2`). When an opcode has several forms, they differ in operand count, and the decompiler
prints the one that fits. "VM runs it" is the v1.3 VM.

| Byte | Mnemonic | ROSETTA form(s) | VM runs it |
|------|----------|-----------------|------------|
| `0x00` | `T_COMPOSE` | `{0:TR} = tensor.compose({1:TR}, {2:TR}, mode={3:COMPOSE})` | yes |
| `0x01` | `T_DECOMPOSE` | `{0:TR} = tensor.decompose({1:TR}, method={2:DECOMPOSE})` | traps |
| `0x02` | `T_TRANSFORM` | `{0:TR} = tensor.transform({1:TR}, {2:TR})` | traps |
| `0x03` | `T_RESHAPE` | `{0:TR} = tensor.reshape({1:TR}, shape={2:DIMS})` | yes |
| `0x04` | `T_SLICE` | `{0:TR} = tensor.slice({1:TR}, ranges={2:RANGES})` | traps |
| `0x05` | `T_REDUCE` | `{0:TR} = tensor.reduce({1:TR}, op={2:REDUCE})`<br>`{0:TR} = tensor.reduce({1:TR}, axis={3:INT}, op={2:REDUCE})` | yes |
| `0x06` | `T_QUANTIZE` | `{0:TR} = tensor.quantize({1:TR}, bits={2:INT}, scheme={3:QUANTIZE})` | traps |
| `0x07` | `T_BROADCAST` | `{0:TR} = tensor.broadcast({1:TR}, shape={2:DIMS})` | traps |
| `0x08` | `T_FILL` | `{0:TR} = tensor.fill(value={1:FLOAT})` | yes |
| `0x09` | `T_COPY` | `{0:TR} = tensor.copy({1:TR})` | yes |
| `0x0A` | `T_COMPARE` | `{0:R} = tensor.compare({1:TR}, {2:TR}, op={3:COMPARE})`<br>`{0:R} = tensor.compare({1:TR}, {2:TR})` | yes |
| `0x0B` | `T_CONVERT` | `{0:TR} = tensor.convert({1:TR}, dtype={2:INT})` | yes |
| `0x0C` | `T_NORM` | `{0:TR} = tensor.normalize({1:TR}, mode={2:NORM})` | yes |
| `0x0D` | `T_RANDOM` | `{0:TR} = tensor.random(shape={1:DIMS}, dist={2:INT})` | traps |
| `0x0E` | `T_EINSUM` | none: raw form only, e.g. `T_EINSUM(0, 1)` (see Limits) | traps |
| `0x10` | `A_ROUTE` | `{3:TR} = attention.route(q={0:TR}, k={1:TR}, v={2:TR})` | yes |
| `0x11` | `A_MASK` | `{0:TR} = attention.mask({1:TR}, mode={2:MASK})` | traps |
| `0x12` | `A_FOCUS` | `attention.focus({0:TR}, indices={1:TR}, weight={2:FLOAT})` | traps |
| `0x13` | `A_SCATTER` | `attention.scatter({0:TR}, agents={1:AGENTS}, dst={2:TR})` | traps |
| `0x14` | `A_GATHER` | `{0:TR} = attention.gather(agents={1:AGENTS}, src={2:TR})` | traps |
| `0x15` | `A_CROSS` | `{2:TR} = attention.cross(q={0:TR}, kv={1:TR}, agent={3:INT})` | traps |
| `0x16` | `A_SELF` | `{1:TR} = attention.self({0:TR})` | yes |
| `0x17` | `A_MULTI_HEAD` | `{1:TR} = attention.multi_head({0:TR}, heads={2:INT})` | traps |
| `0x18` | `A_SPARSE` | `{3:TR} = attention.sparse(q={0:TR}, k={1:TR}, v={2:TR})` | traps |
| `0x19` | `A_LINEAR` | `{2:TR} = attention.linear(q={0:TR}, k={1:TR})` | traps |
| `0x1A` | `A_FLASH` | `{3:TR} = attention.flash(q={0:TR}, k={1:TR}, v={2:TR})` | traps |
| `0x1B` | `A_WINDOW` | `{1:TR} = attention.window({0:TR}, size={2:INT})` | traps |
| `0x1C` | `A_POOL` | `{1:TR} = attention.pool({0:TR}, mode={2:POOL})` | traps |
| `0x1D` | `A_TOPK` | `{1:TR} = attention.topk({0:TR}, k={2:INT})` | traps |
| `0x20` | `X_NOP` | `nop` | yes |
| `0x21` | `X_HALT` | `halt` | yes |
| `0x22` | `X_YIELD` | `yield {0:R}` | yes |
| `0x23` | `X_ABORT` | `abort(error={0:INT}, context={1:R})`<br>`abort` | yes |
| `0x24` | `X_BRANCH` | `if {0:R}: goto {1:INT} else: goto {2:INT}`<br>`if {0:R}: goto {1:INT}` | yes |
| `0x25` | `X_LOOP` | `loop {0:R}: goto {1:INT}` | yes |
| `0x26` | `X_CALL` | `{2:R} = call {0:TARGET}({1:ARGS})`<br>`call {0:TARGET}` | yes |
| `0x27` | `X_RETURN` | `return {0:R}`<br>`return` | yes |
| `0x28` | `X_FORK` | `execution.fork(branches={0:INT}, targets={1:INT})` | traps |
| `0x29` | `X_JOIN` | `execution.join(barrier={0:INT}, timeout_ms={1:INT})` | traps |
| `0x2A` | `X_TRAP` | `trap({0:INT})`<br>`trap` | yes |
| `0x2B` | `X_RESUME` | `execution.resume({0:R})` | traps |
| `0x2C` | `X_SPAWN` | `execution.spawn({0:R}, entry={1:INT})` | traps |
| `0x2D` | `X_KILL` | `execution.kill({0:R})` | traps |
| `0x2E` | `X_SLEEP` | `execution.sleep({0:INT}ms)` | traps |
| `0x2F` | `X_WAKE` | `execution.wake({0:R})` | traps |
| `0x30` | `S_SYNC` | `state.sync(agents={0:AGENTS}, mode={1:SYNC})` | yes |
| `0x31` | `S_LOCK` | `state.lock({0:RESOURCE}, timeout_ms={1:INT})` | yes |
| `0x32` | `S_UNLOCK` | `state.unlock({0:RESOURCE})` | yes |
| `0x33` | `S_DELTA` | `{0:R} = state.compute_delta({1:R}, {2:R})` | traps |
| `0x34` | `S_APPLY` | `{0:R} = state.apply_delta({1:R}, {2:R})` | traps |
| `0x35` | `S_SNAPSHOT` | `state.snapshot({0:SNAPSHOT}, {1:R})` | yes |
| `0x36` | `S_RESTORE` | `{1:R} = state.restore({0:SNAPSHOT})` | yes |
| `0x37` | `S_PUBLISH` | `state.publish({0:R}, topic={1:INT})` | traps |
| `0x38` | `S_SUBSCRIBE` | `state.subscribe(topic={0:INT}, handler={1:INT})` | traps |
| `0x39` | `S_WATCH` | `state.watch({0:R}, condition={1:INT}, handler={2:INT})` | traps |
| `0x3A` | `S_CAS` | `{3:R} = state.compare_and_swap({0:R}, expected={1:INT}, new={2:INT})`<br>`{0:R} = state.compare_and_swap({1:R}, {2:R})` (legacy) | yes |
| `0x3B` | `S_LOAD` | `{0:R} = state.load(addr={1:INT})` | yes |
| `0x3C` | `S_STORE` | `state.store(addr={0:INT}, {1:R})` | yes |
| `0x3D` | `S_EVICT` | `state.evict(addr={0:INT})` | yes |
| `0x3E` | `S_PREFETCH` | `state.prefetch(addr={0:INT})` | traps |
| `0x40` | `C_PROPOSE` | `consensus.propose(proposal_{0:INT}, data={1:R}, agents={2:AGENTS})` | yes |
| `0x41` | `C_VOTE` | `consensus.vote(proposal={0:INT}, agent={1:INT}, vote={2:VOTE})` (any field order)<br>`consensus.vote(proposal_{0:INT}, vote={1:VOTE}, evidence={2:R})` (legacy) | yes |
| `0x42` | `C_COMMIT` | `{1:R} = consensus.commit(proposal_{0:INT})` | yes |
| `0x43` | `C_REJECT` | `consensus.reject(proposal_{0:INT}, reason={1:INT})`<br>`consensus.reject(proposal_{0:INT})` | yes |
| `0x44` | `C_QUORUM` | `consensus.quorum(proposal_{0:INT}, threshold={1:FLOAT})` | yes |
| `0x45` | `C_ESCALATE` | `consensus.escalate(proposal_{0:INT}, level={1:INT})` | traps |
| `0x46` | `C_TIMEOUT` | `consensus.timeout(proposal_{0:INT}, ms={1:INT})` | traps |
| `0x47` | `C_REVOKE` | `consensus.revoke(proposal_{0:INT})` | traps |
| `0x48` | `C_DELEGATE` | `consensus.delegate(proposal_{0:INT}, to={1:INT})` | traps |
| `0x49` | `C_AUDIT` | `{1:R} = consensus.audit(proposal_{0:INT})` | yes |
| `0x4A` | `C_VETO` | `consensus.veto(proposal_{0:INT}, reason={1:INT})` | traps |
| `0x4B` | `C_RATIFY` | `consensus.ratify(proposal_{0:INT})` | traps |
| `0x50` | `I_DERIVE` | `{0:CR} = identity.derive(seed={1:HEX}, depth={2:INT})` | yes |
| `0x51` | `I_VERIFY` | `{2:R} = identity.verify({0:CR}, {1:R})` | yes |
| `0x52` | `I_BASELINE` | `{0:CR} = identity.establish_baseline(seed={1:HEX}, depth={2:INT})`<br>`{0:CR} = identity.establish_baseline(pair={1:PAIR})` (legacy) | yes |
| `0x53` | `I_RECONSTRUCT` | `{0:CR} = identity.reconstruct({1:CR}, delta={2:R})` | traps |
| `0x54` | `I_ROTATE` | `{0:CR} = identity.rotate({1:CR}, params={2:R})` | traps |
| `0x55` | `I_CHALLENGE` | `identity.challenge({0:CR}, nonce={1:INT})` | traps |
| `0x56` | `I_RESPOND` | `identity.respond({0:CR}, proof={1:R})` | traps |
| `0x57` | `I_BIND` | `identity.bind({0:CR}, data={1:R})` | traps |
| `0x58` | `I_UNBIND` | `identity.unbind({0:CR}, data={1:R})` | traps |
| `0x59` | `I_FINGERPRINT` | `{0:R} = identity.fingerprint({1:CR})` | yes |
| `0x5A` | `I_CHAIN` | `{1:R} = identity.chain({0:CR})`<br>`{1:R} = identity.chain({0:CR}, depth={2:INT})` | yes |
| `0x5B` | `I_SPLIT` | `{0:CR} = identity.split(n={1:INT}, threshold={2:INT})` | traps |

Not in the table: `LEX_CALL` (`0x60`), written `lex.call(...)` (above). The VM runs it.

## Tests

`cargo test` covers, among others:

- every form in the table: operands to text, text to bytes, bytes through a SYNAPSE frame, a VM
  run (unimplemented opcodes must trap as unimplemented, legacy forms must trap as documented, and
  every other form must be accepted by the VM without an operand-layout trap), and back to the same
  text (`src/rosetta.rs`);
- the published byte strings in IDIOMS.md and the Code Cleaner Rosetta Stone (heartbeat
  instructions and its 40-byte frame, the canonical votes, `LEX_CALL` forms and the 26-byte idiom
  frame);
- idioms 1-3: `lex.call` text round-trips, runs to the same result as its expansion, and the
  expansion's text packs back to the same `LEX_CALL`;
- the three `self/programs` examples: compile, round-trip, and run (consensus commits and yields
  1; fused attention yields 1; the identity chain yields the native fingerprint of seed `0xBEEF`,
  depth 16);
- the v1.3 layout changes, legacy forms and their notes, and error messages;
- v1.4 labels: the countdown example (yields 3, 2, 1, 0), label and number forms giving identical

## Higher-Level ROSETTA (v1.6)

ROSETTA v1.6 adds an optional higher-level source layer (`src/rosetta_hl.rs`, `python/scrawl/rosetta.py`) that lowers to canonical labeled ROSETTA and standard SYNAPSE bytes. Existing canonical `.rosetta` and `.scrawl` files bypass this pass completely and compile to identical bytes.

Supported constructs:
- **Named variables:** `let n = 3`, `let f: float = 1.5`, `let A: tensor = ...`, `let id: cr = ...`
- **Arithmetic & comparisons:** `+`, `-`, `*`, `/`, `%`, `==`, `!=`, `<`, `<=`, `>`, `>=`
- **Structured control flow:** `if cond { ... } else { ... }`, `while cond { ... }`, `for i in start..end { ... }`
- **Functions:** `fn name(a, b) { ... return result }`
- **Modules & imports:** `module math { fn double(x) { ... } }`, `import math`, `import "file.rosetta" as alias`
- **Labels on concurrency & messaging:** `handler=<label>`, `entry=<label>`, and `targets=<label>` resolve to instruction indices just like `goto` and `call`.
- **VecMatrix linear algebra forms (0x80–0x8E):** `linalg.solve`, `linalg.lstsq`, `linalg.inv`, `linalg.pinv`, `linalg.nullspace`, `linalg.colspace`, `linalg.rowspace`, `linalg.gram_schmidt`, `linalg.matpow`, `linalg.matexp`, `linalg.matlog`, `linalg.det`, `linalg.trace`, `linalg.rank`, `linalg.complex`.

Note: decompiling a SYNAPSE frame always produces canonical ROSETTA text, so keep higher-level `.rosetta` source alongside compiled `.synapse` frames.
