"""SCRAWL v1.6 ROSETTA Compiler, Decompiler, and Higher-Level Layer (Python).

Matches Rust src/rosetta.rs and src/rosetta_hl.rs.
"""

import os
import re
from dataclasses import dataclass
from typing import Optional

from .opcodes import (
    AttentionOp,
    ConsensusOp,
    ExecutionOp,
    IdentityOp,
    LinAlgOp,
    ScalarOp,
    StateOp,
    TensorOp,
)
from .synapse import Instruction, Operand, SynapseDecoder, SynapseEncoder

ROSETTA_VERSION = "1.6"

MODE_TABLES: dict[str, list[str]] = {
    "COMPOSE": ["DOT", "HADAMARD", "OUTER", "CONCAT", "KRONECKER"],
    "DECOMPOSE": ["SVD", "QR", "EIGEN", "IDENTITY", "LU", "CHOLESKY"],
    "TRANSFORM": ["TRANSPOSE", "RELU", "SIGMOID", "TANH", "GELU", "SOFTMAX", "EXP", "LOG", "SQRT", "ABS", "NEG", "DFT", "FFT"],
    "DTYPE": ["F64", "F32", "F16", "BF16", "INT8"],
    "REDUCE": ["SUM", "MEAN", "MAX", "MIN", "PROD"],
    "QUANTIZE": ["NEAREST", "STOCHASTIC", "SYMMETRIC", "ASYMMETRIC"],
    "NORM": ["L1", "L2", "INF", "BATCH", "LAYER"],
    "COMPARE": ["EQ", "NE", "LT", "LE", "GT", "GE"],
    "MASK": ["CAUSAL", "SPARSE", "BLOCK", "CUSTOM", "PADDING"],
    "POOL": ["MEAN", "MAX", "WEIGHTED"],
    "SYNC": ["BARRIER", "BROADCAST", "REDUCE", "ALLREDUCE"],
    "VOTE": ["APPROVE", "REJECT", "ABSTAIN"],
    "COMPLEX": ["ADD", "SUB", "MUL", "MATMUL", "CONJ", "ABS", "INV", "SOLVE", "EXP"],
}

FORMS: list[tuple[int, str]] = [
    # Tensor
    (TensorOp.COMPOSE, "{0:TR} = tensor.compose({1:TR}, {2:TR}, mode={3:COMPOSE})"),
    (TensorOp.DECOMPOSE, "{0:TR} = tensor.decompose({1:TR}, method={2:DECOMPOSE})"),
    (TensorOp.TRANSFORM, "{0:TR} = tensor.transform({1:TR}, op={2:TRANSFORM})"),
    (TensorOp.RESHAPE, "{0:TR} = tensor.reshape({1:TR}, shape={2:DIMS})"),
    (TensorOp.REDUCE, "{0:TR} = tensor.reduce({1:TR}, op={2:REDUCE})"),
    (TensorOp.QUANTIZE, "{0:TR} = tensor.quantize({1:TR}, bits={2:INT}, scheme={3:QUANTIZE})"),
    (TensorOp.BROADCAST, "{0:TR} = tensor.broadcast({1:TR}, shape={2:DIMS})"),
    (TensorOp.FILL, "{0:TR} = tensor.fill(value={1:FLOAT})"),
    (TensorOp.COPY, "{0:TR} = tensor.copy({1:TR})"),
    (TensorOp.COMPARE, "{0:R} = tensor.compare({1:TR}, {2:TR}, op={3:COMPARE})"),
    (TensorOp.COMPARE, "{0:R} = tensor.compare({1:TR}, {2:TR})"),
    (TensorOp.CONVERT, "{0:TR} = tensor.convert({1:TR}, dtype={2:DTYPE})"),
    (TensorOp.NORM, "{0:TR} = tensor.normalize({1:TR}, mode={2:NORM})"),
    (TensorOp.RANDOM, "{0:TR} = tensor.random(shape={1:DIMS}, dist={2:INT})"),
    # Attention
    (AttentionOp.ROUTE, "{3:TR} = attention.route(q={0:TR}, k={1:TR}, v={2:TR})"),
    (AttentionOp.MASK, "{0:TR} = attention.mask({1:TR}, mode={2:MASK})"),
    (AttentionOp.FOCUS, "attention.focus({0:TR}, indices={1:TR}, weight={2:FLOAT})"),
    (AttentionOp.SCATTER, "attention.scatter({0:TR}, agents={1:AGENTS}, dst={2:TR})"),
    (AttentionOp.GATHER, "{0:TR} = attention.gather(agents={1:AGENTS}, src={2:TR})"),
    (AttentionOp.CROSS, "{2:TR} = attention.cross(q={0:TR}, kv={1:TR}, agent={3:INT})"),
    (AttentionOp.SELF_ATTN, "{1:TR} = attention.self({0:TR})"),
    (AttentionOp.MULTI_HEAD, "{1:TR} = attention.multi_head({0:TR}, heads={2:INT})"),
    (AttentionOp.SPARSE, "{3:TR} = attention.sparse(q={0:TR}, k={1:TR}, v={2:TR})"),
    (AttentionOp.LINEAR, "{2:TR} = attention.linear(q={0:TR}, k={1:TR})"),
    (AttentionOp.FLASH, "{3:TR} = attention.flash(q={0:TR}, k={1:TR}, v={2:TR})"),
    (AttentionOp.WINDOW, "{1:TR} = attention.window({0:TR}, size={2:INT})"),
    (AttentionOp.POOL, "{1:TR} = attention.pool({0:TR}, mode={2:POOL})"),
    (AttentionOp.TOPK, "{1:TR} = attention.topk({0:TR}, k={2:INT})"),
    # Execution
    (ExecutionOp.NOP, "nop"),
    (ExecutionOp.HALT, "halt"),
    (ExecutionOp.YIELD, "yield {0:R}"),
    (ExecutionOp.ABORT, "abort(error={0:INT}, context={1:R})"),
    (ExecutionOp.ABORT, "abort"),
    (ExecutionOp.BRANCH, "if {0:R}: goto {1:INT} else: goto {2:INT}"),
    (ExecutionOp.BRANCH, "if {0:R}: goto {1:INT}"),
    (ExecutionOp.LOOP, "loop {0:R}: goto {1:INT}"),
    (ExecutionOp.CALL, "call {0:INT}"),
    (ExecutionOp.RETURN, "return {0:R}"),
    (ExecutionOp.RETURN, "return"),
    (ExecutionOp.FORK, "execution.fork(branches={0:INT}, targets={1:INT})"),
    (ExecutionOp.JOIN, "execution.join(barrier={0:INT}, timeout_ms={1:INT})"),
    (ExecutionOp.TRAP, "trap({0:INT})"),
    (ExecutionOp.TRAP, "trap"),
    (ExecutionOp.RESUME, "execution.resume({0:R})"),
    (ExecutionOp.SPAWN, "execution.spawn({0:R}, entry={1:INT})"),
    (ExecutionOp.KILL, "execution.kill({0:R})"),
    (ExecutionOp.SLEEP, "execution.sleep({0:INT}ms)"),
    (ExecutionOp.WAKE, "execution.wake({0:R})"),
    # State
    (StateOp.SYNC, "state.sync(agents={0:AGENTS}, mode={1:SYNC})"),
    (StateOp.LOCK, "state.lock({0:RESOURCE}, timeout_ms={1:INT})"),
    (StateOp.UNLOCK, "state.unlock({0:RESOURCE})"),
    (StateOp.DELTA, "{0:R} = state.compute_delta({1:R}, {2:R})"),
    (StateOp.APPLY, "{0:R} = state.apply_delta({1:R}, {2:R})"),
    (StateOp.SNAPSHOT, "state.snapshot({0:SNAPSHOT}, {1:R})"),
    (StateOp.RESTORE, "{1:R} = state.restore({0:SNAPSHOT})"),
    (StateOp.PUBLISH, "state.publish({0:R}, topic={1:INT})"),
    (StateOp.SUBSCRIBE, "state.subscribe(topic={0:INT}, handler={1:INT})"),
    (StateOp.WATCH, "state.watch({0:R}, condition={1:INT}, handler={2:INT})"),
    (StateOp.CAS, "{3:R} = state.compare_and_swap({0:R}, expected={1:INT}, new={2:INT})"),
    (StateOp.LOAD, "{0:R} = state.load(addr={1:INT})"),
    (StateOp.STORE, "state.store(addr={0:INT}, {1:R})"),
    (StateOp.EVICT, "state.evict(addr={0:INT})"),
    (StateOp.PREFETCH, "state.prefetch(addr={0:INT})"),
    # Consensus
    (ConsensusOp.PROPOSE, "consensus.propose(proposal_{0:INT}, data={1:R}, agents={2:AGENTS})"),
    (ConsensusOp.VOTE, "consensus.vote(proposal={0:INT}, agent={1:INT}, vote={2:VOTE})"),
    (ConsensusOp.COMMIT, "{1:R} = consensus.commit(proposal_{0:INT})"),
    (ConsensusOp.REJECT, "consensus.reject(proposal_{0:INT}, reason={1:INT})"),
    (ConsensusOp.REJECT, "consensus.reject(proposal_{0:INT})"),
    (ConsensusOp.QUORUM, "consensus.quorum(proposal_{0:INT}, threshold={1:FLOAT})"),
    (ConsensusOp.ESCALATE, "consensus.escalate(proposal_{0:INT}, level={1:INT})"),
    (ConsensusOp.TIMEOUT, "consensus.timeout(proposal_{0:INT}, ms={1:INT})"),
    (ConsensusOp.REVOKE, "consensus.revoke(proposal_{0:INT})"),
    (ConsensusOp.DELEGATE, "consensus.delegate(proposal_{0:INT}, to={1:INT})"),
    (ConsensusOp.AUDIT, "{1:R} = consensus.audit(proposal_{0:INT})"),
    (ConsensusOp.VETO, "consensus.veto(proposal_{0:INT}, reason={1:INT})"),
    (ConsensusOp.RATIFY, "consensus.ratify(proposal_{0:INT})"),
    # Identity
    (IdentityOp.DERIVE, "{0:CR} = identity.derive(seed={1:HEX}, depth={2:INT})"),
    (IdentityOp.VERIFY, "{2:R} = identity.verify({0:CR}, {1:R})"),
    (IdentityOp.BASELINE, "{0:CR} = identity.establish_baseline(seed={1:HEX}, depth={2:INT})"),
    (IdentityOp.RECONSTRUCT, "{0:CR} = identity.reconstruct({1:CR}, delta={2:R})"),
    (IdentityOp.ROTATE, "{0:CR} = identity.rotate({1:CR}, params={2:R})"),
    (IdentityOp.CHALLENGE, "identity.challenge({0:CR}, nonce={1:INT})"),
    (IdentityOp.RESPOND, "identity.respond({0:CR}, proof={1:R})"),
    (IdentityOp.BIND, "identity.bind({0:CR}, data={1:R})"),
    (IdentityOp.UNBIND, "identity.unbind({0:CR}, data={1:R})"),
    (IdentityOp.FINGERPRINT, "{0:R} = identity.fingerprint({1:CR})"),
    (IdentityOp.CHAIN, "{1:R} = identity.chain({0:CR})"),
    (IdentityOp.CHAIN, "{1:R} = identity.chain({0:CR}, depth={2:INT})"),
    (IdentityOp.SPLIT, "{0:CR} = identity.split(n={1:INT}, threshold={2:INT})"),
    # Scalar (0x70-0x7E)
    (ScalarOp.ADD, "{0:R} = scalar.add({1:R}, {2:R})"),
    (ScalarOp.SUB, "{0:R} = scalar.sub({1:R}, {2:R})"),
    (ScalarOp.MUL, "{0:R} = scalar.mul({1:R}, {2:R})"),
    (ScalarOp.DIV, "{0:R} = scalar.div({1:R}, {2:R})"),
    (ScalarOp.MOD, "{0:R} = scalar.mod({1:R}, {2:R})"),
    (ScalarOp.FADD, "{0:R} = scalar.fadd({1:R}, {2:R})"),
    (ScalarOp.FSUB, "{0:R} = scalar.fsub({1:R}, {2:R})"),
    (ScalarOp.FMUL, "{0:R} = scalar.fmul({1:R}, {2:R})"),
    (ScalarOp.FDIV, "{0:R} = scalar.fdiv({1:R}, {2:R})"),
    (ScalarOp.FNEG, "{0:R} = scalar.fneg({1:R})"),
    (ScalarOp.FSQRT, "{0:R} = scalar.fsqrt({1:R})"),
    (ScalarOp.I2F, "{0:R} = scalar.i2f({1:R})"),
    (ScalarOp.F2I, "{0:R} = scalar.f2i({1:R})"),
    (ScalarOp.FCMP, "{0:R} = scalar.fcmp({1:R}, {2:R}, op={3:COMPARE})"),
    (ScalarOp.FLOAD, "{0:R} = scalar.fload({1:FLOAT})"),
    # VecMatrix LinAlg (0x80-0x8E)
    (LinAlgOp.SOLVE, "{0:TR} = linalg.solve({1:TR}, {2:TR})"),
    (LinAlgOp.LSTSQ, "{0:TR} = linalg.lstsq({1:TR}, {2:TR})"),
    (LinAlgOp.INV, "{0:TR} = linalg.inv({1:TR})"),
    (LinAlgOp.PINV, "{0:TR} = linalg.pinv({1:TR})"),
    (LinAlgOp.NULLSPACE, "{0:TR} = linalg.nullspace({1:TR})"),
    (LinAlgOp.COLSPACE, "{0:TR} = linalg.colspace({1:TR})"),
    (LinAlgOp.ROWSPACE, "{0:TR} = linalg.rowspace({1:TR})"),
    (LinAlgOp.GRAM_SCHMIDT, "{0:TR} = linalg.gram_schmidt({1:TR})"),
    (LinAlgOp.MATPOW, "{0:TR} = linalg.matpow({1:TR}, exp={2:INT})"),
    (LinAlgOp.MATEXP, "{0:TR} = linalg.matexp({1:TR})"),
    (LinAlgOp.MATLOG, "{0:TR} = linalg.matlog({1:TR})"),
    (LinAlgOp.DET, "{0:R} = linalg.det({1:TR})"),
    (LinAlgOp.TRACE, "{0:R} = linalg.trace({1:TR})"),
    (LinAlgOp.RANK, "{0:R} = linalg.rank({1:TR})"),
    (LinAlgOp.COMPLEX, "{0:TR} = linalg.complex({1:TR}, {2:TR}, op={3:COMPLEX})"),
]


def _kind_regex(kind: str) -> str:
    if kind == "R":
        return r"(?:R)?(\d+)"
    if kind == "TR":
        return r"(?:TR)?(\d+)"
    if kind == "CR":
        return r"(?:CR)?(\d+)"
    if kind in ("INT", "HEX"):
        return r"(-?(?:0[xX][0-9a-fA-F]+|\d+))"
    if kind == "FLOAT":
        return r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    if kind == "AGENTS":
        return r"(\[[^\]]*\])"
    if kind == "DIMS":
        return r"(\([^\)]*\)|\[[^\]]*\])"
    if kind == "SNAPSHOT":
        return r"(?:snap_)?(\d+)"
    if kind == "RESOURCE":
        return r"(?:res_)?(\d+)"
    if kind in MODE_TABLES:
        return r"([A-Za-z0-9_]+)"
    return r"([^\s,)]+)"


def _compile_form_regex(template: str) -> tuple[re.Pattern[str], list[tuple[int, str]]]:
    parts: list[str] = ["^"]
    slots: list[tuple[int, str]] = []
    pos = 0
    for m in re.finditer(r"\{(\d+):([A-Z]+)\}", template):
        lit = template[pos : m.start()]
        lit_esc = re.escape(lit).replace(r"\ ", r"\s*")
        parts.append(lit_esc)
        idx = int(m.group(1))
        kind = m.group(2)
        slots.append((idx, kind))
        parts.append(_kind_regex(kind))
        pos = m.end()
    tail = template[pos:]
    parts.append(re.escape(tail).replace(r"\ ", r"\s*"))
    parts.append("$")
    return re.compile("".join(parts)), slots


_COMPILED_FORMS = [(op, tpl, *_compile_form_regex(tpl)) for op, tpl in FORMS]


def _parse_val(raw: str, kind: str) -> Operand:
    if kind in ("R", "TR", "CR", "INT", "HEX", "SNAPSHOT", "RESOURCE"):
        return Operand.int(int(raw, 0))
    if kind == "FLOAT":
        return Operand.float(float(raw))
    if kind == "AGENTS":
        inner = raw.strip()[1:-1].strip()
        if not inner:
            return Operand.list([])
        items = [int(tok.strip().replace("agent_", ""), 0) for tok in inner.split(",")]
        return Operand.list(items)
    if kind == "DIMS":
        inner = raw.strip()[1:-1].strip()
        if not inner:
            return Operand.list([])
        return Operand.list([int(tok.strip(), 0) for tok in inner.split(",")])
    if kind in MODE_TABLES:
        table = MODE_TABLES[kind]
        up = raw.upper()
        if up in table:
            return Operand.int(table.index(up))
        return Operand.int(int(raw, 0))
    return Operand.str(raw)


def _strip_comment(line: str) -> str:
    in_str = False
    for i, ch in enumerate(line):
        if ch == '"':
            in_str = not in_str
        elif not in_str and ch == "#":
            return line[:i]
        elif not in_str and ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
            return line[:i]
    return line


def is_hl_source(source: str) -> bool:
    for raw in source.splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        if (
            line.startswith(("let ", "fn ", "while ", "for ", "module ", "import "))
            or (line.startswith("if ") and "{" in line)
            or line == "}"
            or line.startswith("} else")
        ):
            return True
    return False


def compile_line(line: str) -> Instruction:
    s = _strip_comment(line).strip()
    for op, _tpl, pat, slots in _COMPILED_FORMS:
        m = pat.match(s)
        if m:
            max_idx = max((idx for idx, _ in slots), default=-1)
            ops: list[Optional[Operand]] = [None] * (max_idx + 1)
            for group_i, (slot_idx, kind) in enumerate(slots, start=1):
                ops[slot_idx] = _parse_val(m.group(group_i), kind)
            return Instruction(opcode=int(op), operands=[o for o in ops if o is not None])
    raise ValueError(f"cannot compile ROSETTA line: {s!r}")


def _resolve_labels_in_lines(lines: list[str]) -> list[str]:
    labels: dict[str, int] = {}
    cleaned: list[str] = []
    for raw in lines:
        s = _strip_comment(raw).strip()
        if not s:
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*:$", s):
            labels[s[:-1]] = len(cleaned)
        else:
            cleaned.append(s)

    def repl(m: re.Match[str]) -> str:
        prefix, name = m.group(1), m.group(2)
        if name in labels:
            return f"{prefix}{labels[name]}"
        return m.group(0)

    pat = re.compile(r"(\b(?:goto|call)\s+|\b(?:handler|entry|targets)=)([A-Za-z_][A-Za-z0-9_]*)\b")
    return [pat.sub(repl, ln) for ln in cleaned]


# ── Higher-Level ROSETTA Lowering (matching Rust src/rosetta_hl.rs) ──

TMP_A, TMP_B, TMP_C, TMP_COND = 26, 27, 28, 29


class _HLLowerer:
    def __init__(self, modules: dict[str, str], base_dir: Optional[str] = None) -> None:
        self.vars: dict[str, tuple[str, int]] = {}  # name -> (kind, reg)
        self.next_r = 0
        self.next_tr = 0
        self.next_cr = 0
        self.next_lbl = 0
        self.functions: dict[str, tuple[str, list[str], list[int], int, list[str]]] = {}
        self.modules = dict(modules)
        self.base_dir = base_dir
        self.out: list[str] = []
        self.current_fn_ret: Optional[int] = None

    def fresh(self, p: str) -> str:
        i = self.next_lbl
        self.next_lbl += 1
        return f"__hl_{p}_{i}"

    def alloc_r(self) -> int:
        r = self.next_r
        self.next_r += 1
        return r

    def emit_int(self, r: int, v: int) -> None:
        self.out.append(f"R{r} = scalar.fload({v}.0)")
        self.out.append(f"R{r} = scalar.f2i(R{r})")

    def emit_float(self, r: int, v: float) -> None:
        self.out.append(f"R{r} = scalar.fload({v})")

    def subst_vars(self, text: str) -> str:
        def repl(m: re.Match[str]) -> str:
            w = m.group(0)
            if w in self.vars:
                k, reg = self.vars[w]
                return f"TR{reg}" if k == "tensor" else (f"CR{reg}" if k == "cr" else f"R{reg}")
            return w

        return re.sub(r'(?<![."])\b[A-Za-z_][A-Za-z0-9_]*\b(?![.=])', repl, text)

    def eval_atom(self, e: str, tmp: int) -> tuple[int, bool]:
        e = e.strip()
        if e in self.vars:
            k, r = self.vars[e]
            return r, (k == "float")
        if re.match(r"^R\d+$", e):
            return int(e[1:]), False
        try:
            iv = int(e, 0)
            self.emit_int(tmp, iv)
            return tmp, False
        except ValueError:
            pass
        fv = float(e)
        self.emit_float(tmp, fv)
        return tmp, True

    def eval_expr(self, e: str, dst: int) -> bool:
        e = e.strip()
        m_call = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*)\((.*)\)$", e)
        if m_call and m_call.group(1) in self.functions:
            lbl, params, pregs, ret_r, _ = self.functions[m_call.group(1)]
            args = [a.strip() for a in m_call.group(2).split(",") if a.strip()]
            for a, pr in zip(args, pregs):
                self.eval_expr(a, pr)
            self.out.append(f"call {lbl}")
            if dst != ret_r:
                self.out.append(f"R{dst} = state.load(addr={ret_r})")
            return False

        for sym, cmp_name in [("==", "EQ"), ("!=", "NE"), ("<=", "LE"), (">=", "GE"), ("<", "LT"), (">", "GT")]:
            if sym in e:
                lhs, rhs = e.split(sym, 1)
                ra, fa = self.eval_atom(lhs, TMP_A)
                rb, fb = self.eval_atom(rhs, TMP_B)
                if not fa:
                    self.out.append(f"R{TMP_A} = scalar.i2f(R{ra})")
                    ra = TMP_A
                if not fb:
                    self.out.append(f"R{TMP_B} = scalar.i2f(R{rb})")
                    rb = TMP_B
                self.out.append(f"R{dst} = scalar.fcmp(R{ra}, R{rb}, op={cmp_name})")
                return False

        for sym, iop, fop in [(" + ", "add", "fadd"), (" - ", "sub", "fsub"), (" * ", "mul", "fmul"), (" / ", "div", "fdiv"), (" % ", "mod", "")]:
            if sym in e:
                lhs, rhs = e.split(sym, 1)
                ra, fa = self.eval_atom(lhs, TMP_A)
                rb, fb = self.eval_atom(rhs, TMP_B)
                if fa or fb:
                    if not fa:
                        self.out.append(f"R{TMP_A} = scalar.i2f(R{ra})")
                        ra = TMP_A
                    if not fb:
                        self.out.append(f"R{TMP_B} = scalar.i2f(R{rb})")
                        rb = TMP_B
                    self.out.append(f"R{dst} = scalar.{fop}(R{ra}, R{rb})")
                    return True
                self.out.append(f"R{dst} = scalar.{iop}(R{ra}, R{rb})")
                return False

        r, is_f = self.eval_atom(e, dst)
        if r != dst:
            self.out.append(f"R{dst} = state.load(addr={r})")
        return is_f

    @staticmethod
    def _collect_block(lines: list[str], idx: int) -> tuple[list[str], int]:
        depth = 1
        body: list[str] = []
        while idx < len(lines):
            t = lines[idx].strip()
            idx += 1
            if t == "}" or t.startswith("} else"):
                depth -= 1
                if depth == 0:
                    if t.startswith("} else"):
                        idx -= 1
                    return body, idx
            if t.endswith("{"):
                depth += 1
            body.append(t)
        raise ValueError("unclosed '{' block")

    def extract_decls(self, lines: list[str], prefix: Optional[str] = None) -> list[str]:
        top: list[str] = []
        i = 0
        while i < len(lines):
            t = lines[i].strip()
            if t.startswith("import "):
                rest = t[7:].strip()
                if rest.startswith('"'):
                    end_q = rest.index('"', 1)
                    path = rest[1:end_q]
                    after = rest[end_q + 1 :].strip()
                    alias = after[3:].strip() if after.startswith("as ") else os.path.splitext(os.path.basename(path))[0]
                    src = self.modules.get(path) or self.modules.get(alias)
                    if src is None and self.base_dir:
                        with open(os.path.join(self.base_dir, path), encoding="utf-8") as fh:
                            src = fh.read()
                    if src is not None:
                        self.extract_decls([_strip_comment(x).strip() for x in src.splitlines() if _strip_comment(x).strip()], alias)
                elif rest in self.modules:
                    src = self.modules[rest]
                    self.extract_decls([_strip_comment(x).strip() for x in src.splitlines() if _strip_comment(x).strip()], rest)
                i += 1
                continue
            if t.startswith("module ") and t.endswith("{"):
                name = t[7:-1].strip()
                body, i = self._collect_block(lines, i + 1)
                self.extract_decls(body, name)
                continue
            if t.startswith("fn ") and t.endswith("{"):
                hdr = t[3:-1].strip()
                m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$", hdr)
                assert m is not None
                full = f"{prefix}.{m.group(1)}" if prefix else m.group(1)
                params = [p.strip() for p in m.group(2).split(",") if p.strip()]
                pregs = [self.alloc_r() for _ in params]
                ret_r = self.alloc_r()
                body, i = self._collect_block(lines, i + 1)
                self.functions[full] = (f"__fn_{full.replace('.', '_')}", params, pregs, ret_r, body)
                continue
            top.append(t)
            i += 1
        return top

    def lower_block(self, lines: list[str]) -> None:
        i = 0
        while i < len(lines):
            t = lines[i].strip()
            if not t:
                i += 1
                continue
            if t.startswith("let "):
                lhs, rhs = t[4:].split("=", 1)
                lhs, rhs = lhs.strip(), rhs.strip()
                name = lhs.split(":")[0].strip()
                r = self.alloc_r()
                is_f = self.eval_expr(rhs, r)
                self.vars[name] = ("float" if is_f else "int", r)
                i += 1
                continue
            if t.startswith("if ") and t.endswith("{"):
                cond = t[3:-1].strip()
                then_b, i = self._collect_block(lines, i + 1)
                else_b: list[str] = []
                if i < len(lines) and lines[i].strip().startswith("} else"):
                    else_b, i = self._collect_block(lines, i + 1)
                tl, el, end = self.fresh("then"), self.fresh("else"), self.fresh("endif")
                self.eval_expr(cond, TMP_COND)
                if not else_b:
                    self.out.append(f"if R{TMP_COND}: goto {tl} else: goto {end}")
                    self.out.append(f"{tl}:")
                    self.lower_block(then_b)
                    self.out.append(f"{end}:")
                else:
                    self.out.append(f"if R{TMP_COND}: goto {tl} else: goto {el}")
                    self.out.append(f"{tl}:")
                    self.lower_block(then_b)
                    self.emit_int(TMP_C, 1)
                    self.out.append(f"if R{TMP_C}: goto {end}")
                    self.out.append(f"{el}:")
                    self.lower_block(else_b)
                    self.out.append(f"{end}:")
                continue
            if t.startswith("while ") and t.endswith("{"):
                cond = t[6:-1].strip()
                body, i = self._collect_block(lines, i + 1)
                sl, bl, el = self.fresh("while"), self.fresh("wbody"), self.fresh("wend")
                self.out.append(f"{sl}:")
                self.eval_expr(cond, TMP_COND)
                self.out.append(f"if R{TMP_COND}: goto {bl} else: goto {el}")
                self.out.append(f"{bl}:")
                self.lower_block(body)
                self.emit_int(TMP_C, 1)
                self.out.append(f"if R{TMP_C}: goto {sl}")
                self.out.append(f"{el}:")
                continue
            if t.startswith("for ") and t.endswith("{"):
                hdr = t[4:-1].strip()
                vname, rng = hdr.split(" in ", 1)
                vname = vname.strip()
                s_e, e_e = rng.split("..", 1)
                body, i = self._collect_block(lines, i + 1)
                ir = self.vars[vname][1] if vname in self.vars else self.alloc_r()
                self.vars[vname] = ("int", ir)
                er = self.alloc_r()
                self.eval_expr(s_e.strip(), ir)
                self.eval_expr(e_e.strip(), er)
                sl, bl, el = self.fresh("for"), self.fresh("fbody"), self.fresh("fend")
                self.out.append(f"{sl}:")
                self.out.append(f"R{TMP_A} = scalar.i2f(R{ir})")
                self.out.append(f"R{TMP_B} = scalar.i2f(R{er})")
                self.out.append(f"R{TMP_COND} = scalar.fcmp(R{TMP_A}, R{TMP_B}, op=LT)")
                self.out.append(f"if R{TMP_COND}: goto {bl} else: goto {el}")
                self.out.append(f"{bl}:")
                self.lower_block(body)
                self.emit_int(TMP_A, 1)
                self.out.append(f"R{ir} = scalar.add(R{ir}, R{TMP_A})")
                self.emit_int(TMP_C, 1)
                self.out.append(f"if R{TMP_C}: goto {sl}")
                self.out.append(f"{el}:")
                continue
            if t == "return" or t.startswith("return "):
                if self.current_fn_ret is not None:
                    if t.startswith("return "):
                        self.eval_expr(t[7:].strip(), self.current_fn_ret)
                    self.out.append("return")
                else:
                    self.out.append(self.subst_vars(t))
                i += 1
                continue
            if "=" in t and not t.startswith("if "):
                lhs, rhs = t.split("=", 1)
                lhs_t = lhs.strip()
                if lhs_t in self.vars and not rhs.strip().startswith("="):
                    self.eval_expr(rhs.strip(), self.vars[lhs_t][1])
                    i += 1
                    continue
            self.out.append(self.subst_vars(t))
            i += 1


def lower_hl(source: str, modules: Optional[dict[str, str]] = None, base_dir: Optional[str] = None) -> str:
    lines = [_strip_comment(x).strip() for x in source.splitlines() if _strip_comment(x).strip()]
    low = _HLLowerer(modules or {}, base_dir)
    top = low.extract_decls(lines)
    low.lower_block(top)
    if low.functions and (not low.out or low.out[-1].strip() != "halt"):
        low.out.append("halt")
    for fname in sorted(low.functions):
        lbl, params, pregs, ret_r, body = low.functions[fname]
        saved = dict(low.vars)
        for pn, pr in zip(params, pregs):
            low.vars[pn] = ("int", pr)
        low.current_fn_ret = ret_r
        low.out.append(f"{lbl}:")
        low.lower_block(body)
        if not low.out[-1].strip().startswith("return"):
            low.out.append("return")
        low.current_fn_ret = None
        low.vars = saved
    return "\n".join(low.out)



def compile_program(
    source: str, modules: Optional[dict[str, str]] = None, base_dir: Optional[str] = None
) -> list[Instruction]:
    if is_hl_source(source):
        source = lower_hl(source, modules=modules, base_dir=base_dir)
    resolved = _resolve_labels_in_lines(source.splitlines())
    return [compile_line(ln) for ln in resolved]


def encode(instructions: list[Instruction]) -> bytes:
    return SynapseEncoder().encode_frame(instructions)

def decompile_instruction(inst: Instruction) -> str:
    for op, tpl in FORMS:
        if int(op) != inst.opcode:
            continue
        slots = re.findall(r"\{(\d+):([A-Z]+)\}", tpl)
        if len(slots) != len(inst.operands):
            continue
        out = tpl
        for idx_s, kind in slots:
            idx = int(idx_s)
            oper = inst.operands[idx]
            if kind == "R":
                val = f"R{oper.value}"
            elif kind == "TR":
                val = f"TR{oper.value}"
            elif kind == "CR":
                val = f"CR{oper.value}"
            elif kind == "HEX":
                val = f"0x{int(oper.value):X}"
            elif kind == "SNAPSHOT":
                val = f"snap_{oper.value}"
            elif kind == "RESOURCE":
                val = f"res_{oper.value}"
            elif kind == "AGENTS" and oper.kind == "list":
                val = "[" + ", ".join(f"agent_{x}" for x in oper.value) + "]"
            elif kind == "DIMS" and oper.kind == "list":
                val = "(" + ", ".join(str(x) for x in oper.value) + ")"
            elif kind in MODE_TABLES and oper.kind == "int":
                tbl = MODE_TABLES[kind]
                v = int(oper.value)
                val = tbl[v] if 0 <= v < len(tbl) else str(v)
            else:
                val = str(oper.value)
            out = out.replace(f"{{{idx_s}:{kind}}}", val)
        return out
    return f"raw({inst.mnemonic})"


def decompile_frame(frame: bytes) -> str:
    insts = SynapseDecoder().decode_frame(frame)
    return "\n".join(decompile_instruction(i) for i in insts) + "\n"
