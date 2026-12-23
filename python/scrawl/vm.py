"""SCRAWL v1.6 Virtual Machine (pure Python matching Rust src/vm.rs)."""

import math
import struct
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .identity import IdentityBaseline, ml_algebraic_verify, sha256, shamir_split
from .linalg import (
    linalg_colspace,
    linalg_complex_op,
    linalg_det,
    linalg_gram_schmidt,
    linalg_inv,
    linalg_lstsq,
    linalg_mat_exp,
    linalg_mat_log,
    linalg_mat_pow,
    linalg_nullspace,
    linalg_pinv,
    linalg_rank,
    linalg_rowspace,
    linalg_solve,
    linalg_trace,
    svd_2d,
)
from .opcodes import (
    ALL_BASE_OPCODES,
    ALL_LINALG_OPCODES,
    ALL_SCALAR_OPCODES,
    AttentionOp,
    ConsensusOp,
    ExecutionOp,
    IdentityOp,
    LexiconOp,
    LinAlgOp,
    ScalarOp,
    StateOp,
    TensorOp,
)
from .registers import DType, RegisterFile, Tensor
from .synapse import Instruction, Operand
from .tensor_ops import (
    attn_flash,
    attn_focus,
    attn_linear,
    attn_mask,
    attn_multi_head,
    attn_pool,
    attn_sparse,
    attn_topk,
    attn_window,
    scaled_dot_product_attn,
    tensor_broadcast,
    tensor_quantize,
    tensor_random,
    tensor_transform,
)


class TaskState(Enum):
    READY = "ready"
    SLEEPING = "sleeping"
    WAITING_BARRIER = "waiting_barrier"
    FINISHED = "finished"
    KILLED = "killed"


@dataclass
class ScrawlTask:
    id: int
    pc: int
    call_stack: list[int] = field(default_factory=list)
    state: TaskState = TaskState.READY


@dataclass
class Watchpoint:
    reg: int
    condition: int
    handler: int
    last_value: int
    triggered_count: int = 0


@dataclass
class Proposal:
    data: int
    agents: list[int]
    votes: dict[int, int] = field(default_factory=dict)
    committed: bool = False
    rejected: bool = False
    quorum: float = 0.5
    escalation_level: int = 0
    timeout_ms: int = 0
    revoked: bool = False
    vetoed: bool = False
    veto_reason: Optional[int] = None
    ratified: bool = False
    delegations: list[int] = field(default_factory=list)


@dataclass
class ExecutionResult:
    success: bool = True
    error_code: int = 0
    error_message: str = ""
    instructions_executed: int = 0
    execution_time_ms: float = 0.0
    yielded_values: list[int] = field(default_factory=list)
    halted: bool = False


def _op_int(ops: list[Operand], idx: int) -> Optional[int]:
    if idx >= len(ops):
        return None
    op = ops[idx]
    if op.kind == "int":
        return int(op.value)  # type: ignore[arg-type]
    if op.kind == "float":
        return int(float(op.value))  # type: ignore[arg-type]
    if op.kind == "list":
        lst = op.value  # type: ignore[assignment]
        return int(lst[0]) if lst else 0
    return None


def _op_float(ops: list[Operand], idx: int) -> Optional[float]:
    if idx >= len(ops):
        return None
    op = ops[idx]
    if op.kind in ("float", "int"):
        return float(op.value)  # type: ignore[arg-type]
    if op.kind == "list":
        return 0.0
    return None


def _op_list(ops: list[Operand], idx: int) -> Optional[list[int]]:
    if idx >= len(ops):
        return None
    op = ops[idx]
    if op.kind == "list":
        return [int(x) for x in op.value]  # type: ignore[union-attr]
    if op.kind in ("int", "float"):
        return [int(op.value)]  # type: ignore[arg-type]
    return None


def _u64_to_i64(u: int) -> int:
    u &= 0xFFFFFFFFFFFFFFFF
    return u - 0x10000000000000000 if u >= 0x8000000000000000 else u


def _i64_to_u64(i: int) -> int:
    return i & 0xFFFFFFFFFFFFFFFF


class ScrawlVM:
    def __init__(self, max_instructions: int = 1_000_000) -> None:
        self.registers = RegisterFile()
        self.baselines: dict[int, IdentityBaseline] = {}
        self.proposals: dict[int, Proposal] = {}
        self.snapshots: dict[int, int] = {}
        self.locks: dict[int, bool] = {}
        self.agent_id: int = 0
        self.max_instructions: int = max_instructions
        self.tasks: dict[int, ScrawlTask] = {}
        self._next_task_id: int = 1
        self.virtual_clock_ms: int = 0
        self.topics: dict[int, list[int]] = {}
        self.subscribers: dict[int, list[int]] = {}
        self.watchpoints: list[Watchpoint] = []
        self.prefetched_addrs: set[int] = set()
        self.agent_tensors: dict[tuple[int, int], Tensor] = {}
        self.identity_challenges: dict[int, int] = {}
        self.identity_bindings: dict[int, list[tuple[int, bytes]]] = {}
        self.identity_shares: dict[int, list[tuple[int, int]]] = {}
        self.identity_rotations: dict[int, list[bytes]] = {}
        self.rng_state: int = 0x5C8A0116CAFEBEEF
        self._call_stack: list[int] = []

    def set_max_steps(self, max_steps: int) -> None:
        self.max_instructions = max_steps

    def set_rng_seed(self, seed: int) -> None:
        self.rng_state = seed & 0xFFFFFFFFFFFFFFFF

    def _trap(self, result: ExecutionResult, msg: str) -> None:
        result.success = False
        result.error_code = 1
        result.error_message = msg
        self.registers.halted = True

    def execute(self, instructions: list[Instruction]) -> ExecutionResult:
        result = ExecutionResult()
        t0 = time.perf_counter()
        self.registers.pc = 0
        self.registers.halted = False
        self._call_stack.clear()
        self._run_loop(instructions, result)
        result.halted = self.registers.halted
        result.execution_time_ms = (time.perf_counter() - t0) * 1000.0
        return result

    def _run_loop(self, program: list[Instruction], result: ExecutionResult) -> None:
        while self.registers.pc < len(program) and not self.registers.halted and result.success:
            if result.instructions_executed >= self.max_instructions:
                self._trap(result, f"execution step limit exceeded ({self.max_instructions} steps)")
                break
            inst = program[self.registers.pc]
            jumped = self._exec_one(inst, program, result)
            result.instructions_executed += 1
            if result.success and not self.registers.halted:
                self._check_watchpoints(program, result)
            if not self.registers.halted and result.success and not jumped:
                self.registers.pc += 1

    def _check_watchpoints(self, program: list[Instruction], result: ExecutionResult) -> None:
        for wp in self.watchpoints:
            cur = self.registers.get_reg(wp.reg)
            fired = (
                (cur != wp.last_value)
                if wp.condition == 0
                else (cur != 0 and cur != wp.last_value)
                if wp.condition == 1
                else (cur == (wp.condition & 0xFFFFFFFFFFFFFFFF) and cur != wp.last_value)
            )
            if fired:
                wp.last_value = cur
                wp.triggered_count += 1
                if 0 < wp.handler < len(program):
                    self._run_handler(wp.handler, cur, program, result)

    def _run_handler(
        self, handler_pc: int, msg_val: int, program: list[Instruction], result: ExecutionResult
    ) -> None:
        saved_pc = self.registers.pc
        saved_halted = self.registers.halted
        saved_stack = list(self._call_stack)
        self._call_stack = []
        self.registers.set_reg(30, msg_val)
        self.registers.pc = handler_pc
        self.registers.halted = False
        self._run_loop(program, result)
        self.registers.pc = saved_pc
        self.registers.halted = saved_halted or (not result.success)
        self._call_stack = saved_stack

    def _run_ready_tasks(self, program: list[Instruction], result: ExecutionResult) -> None:
        saved_pc = self.registers.pc
        saved_halted = self.registers.halted
        saved_stack = list(self._call_stack)
        self._call_stack = []
        while result.success:
            ready = sorted(t.id for t in self.tasks.values() if t.state == TaskState.READY)
            if not ready:
                break
            for tid in ready:
                if not result.success:
                    break
                if result.instructions_executed >= self.max_instructions:
                    self._trap(result, f"execution step limit exceeded ({self.max_instructions} steps) during task join")
                    break
                task = self.tasks.get(tid)
                if task is None or task.state != TaskState.READY:
                    continue
                if task.pc >= len(program):
                    task.state = TaskState.FINISHED
                    continue
                self.registers.pc = task.pc
                self.registers.halted = False
                self._call_stack = list(task.call_stack)
                jumped = self._exec_one(program[self.registers.pc], program, result)
                result.instructions_executed += 1
                next_state = (
                    TaskState.FINISHED
                    if (not result.success or self.registers.halted or self.registers.pc >= len(program))
                    else TaskState.READY
                )
                next_pc = (self.registers.pc + 1) if (not jumped and next_state == TaskState.READY) else self.registers.pc
                if task.state != TaskState.KILLED:
                    task.pc = next_pc
                    task.call_stack = list(self._call_stack)
                    task.state = TaskState.FINISHED if next_pc >= len(program) else next_state
        self.registers.pc = saved_pc
        self.registers.halted = saved_halted or (not result.success)
        self._call_stack = saved_stack

    def _exec_one(self, inst: Instruction, program: list[Instruction], result: ExecutionResult) -> bool:
        op = inst.opcode
        ops = inst.operands

        # ── Execution ──
        if op == ExecutionOp.NOP:
            return False
        if op == ExecutionOp.HALT:
            self.registers.halted = True
            return False
        if op == ExecutionOp.YIELD:
            idx = _op_int(ops, 0)
            if idx is not None:
                result.yielded_values.append(self.registers.get_reg(idx))
            return False
        if op == ExecutionOp.ABORT:
            self._trap(result, "X_ABORT")
            return False
        if op == ExecutionOp.TRAP:
            code = _op_int(ops, 0)
            self._trap(result, f"X_TRAP code={code}" if code is not None else "X_TRAP")
            return False
        if op == ExecutionOp.BRANCH:
            cond, target = _op_int(ops, 0), _op_int(ops, 1)
            if cond is None or target is None:
                self._trap(result, "X_BRANCH requires (cond_reg, target_pc)")
                return False
            if self.registers.get_reg(cond) != 0:
                self.registers.pc = target
                return True
            else_t = _op_int(ops, 2)
            if else_t is not None:
                self.registers.pc = else_t
                return True
            return False
        if op == ExecutionOp.LOOP:
            ctr, target = _op_int(ops, 0), _op_int(ops, 1)
            if ctr is None or target is None:
                self._trap(result, "X_LOOP requires (counter_reg, target_pc)")
                return False
            val = self.registers.get_reg(ctr)
            if val > 0:
                self.registers.set_reg(ctr, val - 1)
                if self.registers.get_reg(ctr) > 0:
                    self.registers.pc = target
                    return True
            return False
        if op == ExecutionOp.CALL:
            target = _op_int(ops, 0)
            if target is None:
                self._trap(result, "X_CALL requires target_pc")
                return False
            self._call_stack.append(self.registers.pc + 1)
            self.registers.pc = target
            return True
        if op == ExecutionOp.RETURN:
            idx = _op_int(ops, 0)
            if idx is not None:
                result.yielded_values.append(self.registers.get_reg(idx))
            if self._call_stack:
                self.registers.pc = self._call_stack.pop()
                return True
            self.registers.halted = True
            return False
        if op == ExecutionOp.FORK:
            branches = _op_int(ops, 0)
            if branches is None or len(ops) < 2:
                self._trap(result, "X_FORK requires (branches, targets)")
                return False
            targets = _op_list(ops, 1) or [0]
            for i in range(max(0, min(64, branches))):
                entry = max(0, targets[i] if i < len(targets) else targets[0])
                tid = self._next_task_id
                self._next_task_id += 1
                self.tasks[tid] = ScrawlTask(id=tid, pc=entry)
            return False
        if op == ExecutionOp.JOIN:
            if _op_int(ops, 0) is None:
                self._trap(result, "X_JOIN requires (barrier, timeout_ms)")
                return False
            self._run_ready_tasks(program, result)
            return False
        if op == ExecutionOp.SPAWN:
            dst, entry = _op_int(ops, 0), _op_int(ops, 1)
            if dst is None or entry is None:
                self._trap(result, "X_SPAWN requires (dst_reg, entry_pc)")
                return False
            tid = self._next_task_id
            self._next_task_id += 1
            self.tasks[tid] = ScrawlTask(id=tid, pc=max(0, entry))
            self.registers.set_reg(dst, tid)
            return False
        if op == ExecutionOp.KILL:
            reg = _op_int(ops, 0)
            if reg is None:
                self._trap(result, "X_KILL requires task_id_reg")
                return False
            t = self.tasks.get(self.registers.get_reg(reg))
            if t is not None:
                t.state = TaskState.KILLED
            return False
        if op == ExecutionOp.SLEEP:
            ms = _op_int(ops, 0)
            if ms is None:
                self._trap(result, "X_SLEEP requires duration_ms")
                return False
            self.virtual_clock_ms += max(0, ms)
            return False
        if op in (ExecutionOp.WAKE, ExecutionOp.RESUME):
            reg = _op_int(ops, 0)
            if reg is None:
                self._trap(result, "X_WAKE/X_RESUME requires task_id_reg")
                return False
            t = self.tasks.get(self.registers.get_reg(reg))
            if t is not None and t.state in (TaskState.SLEEPING, TaskState.WAITING_BARRIER):
                t.state = TaskState.READY
            return False

        # ── Identity ──
        if op in (IdentityOp.DERIVE, IdentityOp.BASELINE):
            cr, seed, depth = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            if cr is None or seed is None or depth is None:
                self._trap(result, "I_DERIVE/I_BASELINE requires (cr_dst, seed, depth)")
                return False
            bl = IdentityBaseline.create(seed, depth)
            self.baselines[cr % 16] = bl
            self.registers.set_creg(cr, bl.fingerprint)
            return False
        if op == IdentityOp.VERIFY:
            cr = _op_int(ops, 0)
            dest = _op_int(ops, 2) if len(ops) >= 3 else _op_int(ops, 1)
            if cr is None or dest is None:
                self._trap(result, "I_VERIFY requires (cr_src, _, result_reg)")
                return False
            bl = self.baselines.get(cr % 16)
            ok = 1 if (bl is not None and bl.verify()) else 0
            self.registers.set_reg(dest, ok)
            return False
        if op == IdentityOp.FINGERPRINT:
            dest, cr = _op_int(ops, 0), _op_int(ops, 1)
            if dest is None or cr is None:
                self._trap(result, "I_FINGERPRINT requires (dest_reg, cr_src)")
                return False
            bl = self.baselines.get(cr % 16)
            val = struct.unpack("<Q", bl.fingerprint)[0] if bl is not None else 0
            self.registers.set_reg(dest, val)
            return False
        if op == IdentityOp.CHAIN:
            cr, dest = _op_int(ops, 0), _op_int(ops, 1)
            if cr is None or dest is None:
                self._trap(result, "I_CHAIN requires (cr_src, dest_reg)")
                return False
            bl = self.baselines.get(cr % 16)
            self.registers.set_reg(dest, bl.chain[-1] if (bl and bl.chain) else 0)
            return False
        if op == IdentityOp.RECONSTRUCT:
            dst, src, dreg = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            if dst is None or src is None or dreg is None:
                self._trap(result, "I_RECONSTRUCT requires (cr_dst, cr_src, delta_reg)")
                return False
            delta = self.registers.get_reg(dreg)
            base = self.baselines.get(src % 16)
            seed = ((base.seed + delta) & 0xFFFFFFFFFFFFFFFF) if base else delta
            depth = base.depth if base else 16
            bl = IdentityBaseline.create(seed, depth)
            self.baselines[dst % 16] = bl
            self.registers.set_creg(dst, bl.fingerprint)
            return False
        if op == IdentityOp.ROTATE:
            dst, src, preg = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            if dst is None or src is None or preg is None:
                self._trap(result, "I_ROTATE requires (cr_dst, cr_src, params_reg)")
                return False
            params = self.registers.get_reg(preg)
            base = self.baselines.get(src % 16)
            old_fp = base.fingerprint if base else b"\x00" * 8
            depth = base.depth if base else 16
            h = sha256(old_fp + struct.pack("<Q", params))
            new_seed = struct.unpack("<Q", h[:8])[0]
            bl = IdentityBaseline.create(new_seed, depth)
            self.identity_rotations.setdefault(dst % 16, []).append(old_fp)
            self.baselines[dst % 16] = bl
            self.registers.set_creg(dst, bl.fingerprint)
            return False
        if op == IdentityOp.CHALLENGE:
            cr, nonce = _op_int(ops, 0), _op_int(ops, 1)
            if cr is None or nonce is None:
                self._trap(result, "I_CHALLENGE requires (cr, nonce)")
                return False
            base = self.baselines.get(cr % 16)
            fp = base.fingerprint if base else b"\x00" * 8
            h = sha256(fp + struct.pack("<Q", nonce & 0xFFFFFFFFFFFFFFFF))
            self.identity_challenges[cr % 16] = struct.unpack("<Q", h[:8])[0]
            return False
        if op == IdentityOp.RESPOND:
            cr, preg = _op_int(ops, 0), _op_int(ops, 1)
            if cr is None or preg is None:
                self._trap(result, "I_RESPOND requires (cr, proof_reg)")
                return False
            expected = self.identity_challenges.get(cr % 16, 0)
            cur = self.registers.get_reg(preg)
            if cur == 0:
                self.registers.set_reg(preg, expected)
            else:
                ok = 1 if (cur == expected and (cr % 16) in self.identity_challenges) else 0
                self.registers.set_reg(preg, ok)
            return False
        if op == IdentityOp.BIND:
            cr, dreg = _op_int(ops, 0), _op_int(ops, 1)
            if cr is None or dreg is None:
                self._trap(result, "I_BIND requires (cr, data_reg)")
                return False
            data = self.registers.get_reg(dreg)
            base = self.baselines.get(cr % 16)
            fp = base.fingerprint if base else b"\x00" * 8
            tag = sha256(fp + struct.pack("<Q", data))
            self.identity_bindings.setdefault(cr % 16, []).append((data, tag))
            return False
        if op == IdentityOp.UNBIND:
            cr, dreg = _op_int(ops, 0), _op_int(ops, 1)
            if cr is None or dreg is None:
                self._trap(result, "I_UNBIND requires (cr, data_reg)")
                return False
            data = self.registers.get_reg(dreg)
            if (cr % 16) in self.identity_bindings:
                self.identity_bindings[cr % 16] = [
                    (d, t) for d, t in self.identity_bindings[cr % 16] if d != data
                ]
            return False
        if op == IdentityOp.SPLIT:
            cr, n, thr = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            if cr is None or n is None or thr is None:
                self._trap(result, "I_SPLIT requires (cr, n, threshold)")
                return False
            n_u = max(1, n)
            t_u = max(1, min(n_u, thr))
            base = self.baselines.get(cr % 16)
            secret = base.seed if base else 0xCAFE
            self.identity_shares[cr % 16] = shamir_split(secret, n_u, t_u)
            return False

        # ── Consensus ──
        if op == ConsensusOp.PROPOSE:
            pid, dreg, agents = _op_int(ops, 0), _op_int(ops, 1), _op_list(ops, 2)
            if pid is None or dreg is None or agents is None:
                self._trap(result, "C_PROPOSE requires (prop_id, data_reg, agents)")
                return False
            self.proposals[pid] = Proposal(data=self.registers.get_reg(dreg), agents=list(agents))
            return False
        if op == ConsensusOp.VOTE:
            if len(ops) >= 3:
                pid, aid, v = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            else:
                pid, aid, v = _op_int(ops, 0), self.agent_id, _op_int(ops, 1)
            if pid is None or aid is None or v is None:
                self._trap(result, "C_VOTE requires (prop_id, agent_id, vote)")
                return False
            p = self.proposals.get(pid)
            if p is not None:
                p.votes[aid] = v
            return False
        if op == ConsensusOp.QUORUM:
            pid, thr = _op_int(ops, 0), _op_float(ops, 1)
            if pid is None or thr is None:
                self._trap(result, "C_QUORUM requires (prop_id, threshold)")
                return False
            p = self.proposals.get(pid)
            if p is not None:
                p.quorum = thr
            return False
        if op == ConsensusOp.COMMIT:
            pid, dest = _op_int(ops, 0), _op_int(ops, 1)
            if pid is None or dest is None:
                self._trap(result, "C_COMMIT requires (prop_id, dest_reg)")
                return False
            p = self.proposals.get(pid)
            if p is None:
                self.registers.set_reg(dest, 0)
                return False
            required = max(1, math.ceil(len(p.agents) * p.quorum))
            approvals = sum(1 for v in p.votes.values() if v == 0)
            if not p.rejected and not p.revoked and not p.vetoed and approvals >= required:
                p.committed = True
                self.registers.set_reg(dest, 1)
            else:
                self.registers.set_reg(dest, 0)
            return False
        if op == ConsensusOp.REJECT:
            pid = _op_int(ops, 0)
            if pid is None:
                self._trap(result, "C_REJECT requires prop_id")
                return False
            p = self.proposals.get(pid)
            if p is not None:
                p.rejected = True
                p.committed = False
            dest = _op_int(ops, 1)
            if dest is not None:
                self.registers.set_reg(dest, 0)
            return False
        if op == ConsensusOp.AUDIT:
            pid = _op_int(ops, 0)
            if pid is None:
                self._trap(result, "C_AUDIT requires prop_id")
                return False
            dest = _op_int(ops, 1)
            if dest is not None:
                p = self.proposals.get(pid)
                self.registers.set_reg(dest, len(p.votes) if p else 0)
            return False
        if op == ConsensusOp.ESCALATE:
            pid, lvl = _op_int(ops, 0), _op_int(ops, 1)
            if pid is None or lvl is None:
                self._trap(result, "C_ESCALATE requires (prop_id, level)")
                return False
            if pid in self.proposals:
                self.proposals[pid].escalation_level = lvl
            return False
        if op == ConsensusOp.TIMEOUT:
            pid, ms = _op_int(ops, 0), _op_int(ops, 1)
            if pid is None or ms is None:
                self._trap(result, "C_TIMEOUT requires (prop_id, ms)")
                return False
            if pid in self.proposals:
                self.proposals[pid].timeout_ms = ms
                if ms <= 0:
                    self.proposals[pid].rejected = True
            return False
        if op == ConsensusOp.REVOKE:
            pid = _op_int(ops, 0)
            if pid is None:
                self._trap(result, "C_REVOKE requires prop_id")
                return False
            if pid in self.proposals:
                self.proposals[pid].revoked = True
                self.proposals[pid].committed = False
            return False
        if op == ConsensusOp.DELEGATE:
            pid, to = _op_int(ops, 0), _op_int(ops, 1)
            if pid is None or to is None:
                self._trap(result, "C_DELEGATE requires (prop_id, to_agent)")
                return False
            if pid in self.proposals:
                self.proposals[pid].delegations.append(to)
                if to not in self.proposals[pid].agents:
                    self.proposals[pid].agents.append(to)
            return False
        if op == ConsensusOp.VETO:
            pid, reason = _op_int(ops, 0), _op_int(ops, 1)
            if pid is None or reason is None:
                self._trap(result, "C_VETO requires (prop_id, reason)")
                return False
            if pid in self.proposals:
                self.proposals[pid].vetoed = True
                self.proposals[pid].veto_reason = reason
                self.proposals[pid].committed = False
            return False
        if op == ConsensusOp.RATIFY:
            pid = _op_int(ops, 0)
            if pid is None:
                self._trap(result, "C_RATIFY requires prop_id")
                return False
            p = self.proposals.get(pid)
            if p is not None and not p.rejected and not p.revoked and not p.vetoed:
                p.ratified = True
                p.committed = True
            return False

        # ── State ──
        if op == StateOp.SYNC:
            return False
        if op == StateOp.LOCK:
            lid = _op_int(ops, 0)
            if lid is None:
                self._trap(result, "S_LOCK requires lock_id")
                return False
            self.locks[lid] = True
            return False
        if op == StateOp.UNLOCK:
            lid = _op_int(ops, 0)
            if lid is None:
                self._trap(result, "S_UNLOCK requires lock_id")
                return False
            self.locks[lid] = False
            return False
        if op == StateOp.SNAPSHOT:
            sid, src = _op_int(ops, 0), _op_int(ops, 1)
            if sid is None or src is None:
                self._trap(result, "S_SNAPSHOT requires (snap_id, src_reg)")
                return False
            self.snapshots[sid] = self.registers.get_reg(src)
            return False
        if op == StateOp.RESTORE:
            sid, dst = _op_int(ops, 0), _op_int(ops, 1)
            if sid is None or dst is None:
                self._trap(result, "S_RESTORE requires (snap_id, dest_reg)")
                return False
            self.registers.set_reg(dst, self.snapshots.get(sid, 0))
            return False
        if op in (StateOp.LOAD, StateOp.STORE):
            dst, src = _op_int(ops, 0), _op_int(ops, 1)
            if dst is None or src is None:
                self._trap(result, "S_LOAD/S_STORE requires (dst, src)")
                return False
            self.registers.set_reg(dst, self.registers.get_reg(src))
            return False
        if op == StateOp.CAS:
            reg, exp, new_v, res_r = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2), _op_int(ops, 3)
            if reg is None or exp is None or new_v is None or res_r is None:
                self._trap(result, "S_CAS requires (reg, expected, new, result_reg)")
                return False
            if self.registers.get_reg(reg) == (exp & 0xFFFFFFFFFFFFFFFF):
                self.registers.set_reg(reg, new_v)
                self.registers.set_reg(res_r, 1)
            else:
                self.registers.set_reg(res_r, 0)
            return False
        if op == StateOp.EVICT:
            idx = _op_int(ops, 0)
            if idx is None or idx < 0 or idx >= 64:
                self._trap(result, f"S_EVICT: invalid TR{idx}")
                return False
            self.registers.tensor[idx] = None
            return False
        if op == StateOp.DELTA:
            dst, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            if dst is None or a is None or b is None:
                self._trap(result, "S_DELTA requires (dst, base, target)")
                return False
            self.registers.set_reg(dst, (self.registers.get_reg(b) - self.registers.get_reg(a)) & 0xFFFFFFFFFFFFFFFF)
            return False
        if op == StateOp.APPLY:
            dst, a, d = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            if dst is None or a is None or d is None:
                self._trap(result, "S_APPLY requires (dst, base, delta)")
                return False
            self.registers.set_reg(dst, (self.registers.get_reg(a) + self.registers.get_reg(d)) & 0xFFFFFFFFFFFFFFFF)
            return False
        if op == StateOp.PUBLISH:
            vreg, topic = _op_int(ops, 0), _op_int(ops, 1)
            if vreg is None or topic is None:
                self._trap(result, "S_PUBLISH requires (val_reg, topic)")
                return False
            val = self.registers.get_reg(vreg)
            self.topics.setdefault(topic, []).append(val)
            for h in list(self.subscribers.get(topic, [])):
                if 0 < h < len(program):
                    self._run_handler(h, val, program, result)
            return False
        if op == StateOp.SUBSCRIBE:
            topic, handler = _op_int(ops, 0), _op_int(ops, 1)
            if topic is None or handler is None:
                self._trap(result, "S_SUBSCRIBE requires (topic, handler)")
                return False
            lst = self.subscribers.setdefault(topic, [])
            h = max(0, handler)
            if h not in lst:
                lst.append(h)
            return False
        if op == StateOp.WATCH:
            reg, cond, handler = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            if reg is None or cond is None or handler is None:
                self._trap(result, "S_WATCH requires (reg, condition, handler)")
                return False
            self.watchpoints.append(Watchpoint(reg=reg, condition=cond, handler=max(0, handler), last_value=self.registers.get_reg(reg)))
            return False
        if op == StateOp.PREFETCH:
            addr = _op_int(ops, 0)
            if addr is None:
                self._trap(result, "S_PREFETCH requires addr")
                return False
            self.prefetched_addrs.add(addr)
            return False

        # ── Scalar Arithmetic (0x70-0x7E) ──
        if op == ScalarOp.ADD:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert d is not None and a is not None and b is not None
            self.registers.set_reg(d, self.registers.get_reg(a) + self.registers.get_reg(b))
            return False
        if op == ScalarOp.SUB:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert d is not None and a is not None and b is not None
            self.registers.set_reg(d, self.registers.get_reg(a) - self.registers.get_reg(b))
            return False
        if op == ScalarOp.MUL:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert d is not None and a is not None and b is not None
            self.registers.set_reg(d, self.registers.get_reg(a) * self.registers.get_reg(b))
            return False
        if op == ScalarOp.DIV:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert d is not None and a is not None and b is not None
            vb = self.registers.get_reg(b)
            if vb == 0:
                self._trap(result, "DIV: division by zero")
                return False
            if _op_int(ops, 3):
                self.registers.set_reg(d, self.registers.get_reg(a) // vb)
            else:
                self.registers.set_reg(d, int(_u64_to_i64(self.registers.get_reg(a)) / _u64_to_i64(vb)))
            return False
        if op == ScalarOp.MOD:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert d is not None and a is not None and b is not None
            vb = self.registers.get_reg(b)
            if vb == 0:
                self._trap(result, "MOD: division by zero")
                return False
            self.registers.set_reg(d, self.registers.get_reg(a) % vb)
            return False
        if op == ScalarOp.FADD:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert d is not None and a is not None and b is not None
            self.registers.set_freg(d, self.registers.get_freg(a) + self.registers.get_freg(b))
            return False
        if op == ScalarOp.FSUB:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert d is not None and a is not None and b is not None
            self.registers.set_freg(d, self.registers.get_freg(a) - self.registers.get_freg(b))
            return False
        if op == ScalarOp.FMUL:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert d is not None and a is not None and b is not None
            self.registers.set_freg(d, self.registers.get_freg(a) * self.registers.get_freg(b))
            return False
        if op == ScalarOp.FDIV:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert d is not None and a is not None and b is not None
            self.registers.set_freg(d, self.registers.get_freg(a) / self.registers.get_freg(b))
            return False
        if op == ScalarOp.FNEG:
            d, s = _op_int(ops, 0), _op_int(ops, 1)
            assert d is not None and s is not None
            self.registers.set_freg(d, -self.registers.get_freg(s))
            return False
        if op == ScalarOp.FSQRT:
            d, s = _op_int(ops, 0), _op_int(ops, 1)
            assert d is not None and s is not None
            self.registers.set_freg(d, math.sqrt(self.registers.get_freg(s)))
            return False
        if op == ScalarOp.I2F:
            d, s = _op_int(ops, 0), _op_int(ops, 1)
            assert d is not None and s is not None
            self.registers.set_freg(d, float(_u64_to_i64(self.registers.get_reg(s))))
            return False
        if op == ScalarOp.F2I:
            d, s = _op_int(ops, 0), _op_int(ops, 1)
            assert d is not None and s is not None
            self.registers.set_reg(d, _i64_to_u64(int(self.registers.get_freg(s))))
            return False
        if op == ScalarOp.FCMP:
            d, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            cmp_op = _op_int(ops, 3) or 0
            assert d is not None and a is not None and b is not None
            fa, fb = self.registers.get_freg(a), self.registers.get_freg(b)
            res = [fa == fb, fa != fb, fa < fb, fa <= fb, fa > fb, fa >= fb][cmp_op]
            self.registers.set_reg(d, 1 if res else 0)
            return False
        if op == ScalarOp.FLOAD:
            d, val = _op_int(ops, 0), _op_float(ops, 1)
            assert d is not None and val is not None
            self.registers.set_freg(d, val)
            return False

        # ── Tensor ──
        if op == TensorOp.FILL:
            dst, val = _op_int(ops, 0), _op_float(ops, 1)
            assert dst is not None and val is not None
            existing = self.registers.get_treg(dst)
            shape = list(existing.shape) if existing else [1]
            self.registers.set_treg(dst, Tensor.fill(shape, val))
            return False
        if op == TensorOp.COPY:
            dst, src = _op_int(ops, 0), _op_int(ops, 1)
            assert dst is not None and src is not None
            t = self.registers.get_treg(src)
            if t is not None:
                self.registers.set_treg(dst, t.clone())
            return False
        if op == TensorOp.NORM:
            dst, src = _op_int(ops, 0), _op_int(ops, 1)
            assert dst is not None and src is not None
            t = self.registers.get_treg(src)
            if t is not None:
                self.registers.set_treg(dst, t.normalize())
            return False
        if op == TensorOp.RESHAPE:
            dst, src, dims = _op_int(ops, 0), _op_int(ops, 1), _op_list(ops, 2)
            assert dst is not None and src is not None and dims is not None
            t = self.registers.get_treg(src)
            if t is not None:
                self.registers.set_treg(dst, t.reshape([max(1, d) for d in dims]))
            return False
        if op == TensorOp.CONVERT:
            dst, src = _op_int(ops, 0), _op_int(ops, 1)
            dt = DType(_op_int(ops, 2) or 0)
            assert dst is not None and src is not None
            t = self.registers.get_treg(src)
            if t is not None:
                self.registers.set_treg(dst, t.convert_dtype(dt))
            return False
        if op == TensorOp.QUANTIZE:
            dst, src, bits = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            scheme = _op_int(ops, 3) or 0
            assert dst is not None and src is not None and bits is not None
            t = self.registers.get_treg(src)
            if t is not None:
                self.registers.set_treg(dst, tensor_quantize(t, bits, scheme))
            return False
        if op == TensorOp.BROADCAST:
            dst, src, dims = _op_int(ops, 0), _op_int(ops, 1), _op_list(ops, 2)
            assert dst is not None and src is not None and dims is not None
            t = self.registers.get_treg(src)
            if t is not None:
                self.registers.set_treg(dst, tensor_broadcast(t, [max(1, d) for d in dims]))
            return False
        if op == TensorOp.RANDOM:
            dst, dims = _op_int(ops, 0), _op_list(ops, 1)
            dist = _op_int(ops, 2) or 0
            assert dst is not None and dims is not None
            t, self.rng_state = tensor_random([max(1, d) for d in dims], dist, self.rng_state)
            self.registers.set_treg(dst, t)
            return False
        if op == TensorOp.TRANSFORM:
            dst, src, top = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert dst is not None and src is not None and top is not None
            t = self.registers.get_treg(src)
            if t is not None:
                self.registers.set_treg(dst, tensor_transform(t, top))
            return False
        if op == TensorOp.REDUCE:
            dst, src, rop = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert dst is not None and src is not None and rop is not None
            t = self.registers.get_treg(src)
            if t is not None and t.data:
                if rop == 0:
                    val = sum(t.data)
                elif rop == 1:
                    val = sum(t.data) / len(t.data)
                elif rop == 2:
                    val = max(t.data)
                elif rop == 3:
                    val = min(t.data)
                else:
                    val = math.prod(t.data)
                self.registers.set_treg(dst, Tensor([val], [1]))
            return False
        if op == TensorOp.COMPARE:
            dst, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert dst is not None and a is not None and b is not None
            ta, tb = self.registers.get_treg(a), self.registers.get_treg(b)
            eq = (
                ta is not None
                and tb is not None
                and ta.shape == tb.shape
                and all(abs(x - y) < 1e-6 for x, y in zip(ta.data, tb.data))
            )
            self.registers.set_reg(dst, 1 if eq else 0)
            return False
        if op == TensorOp.COMPOSE:
            dst, a, b, mode = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2), _op_int(ops, 3) or 0
            assert dst is not None and a is not None and b is not None
            ta, tb = self.registers.get_treg(a), self.registers.get_treg(b)
            if ta is not None and tb is not None:
                if mode == 0 and ta.ndim == 1 and tb.ndim == 1:
                    self.registers.set_treg(dst, Tensor([sum(x * y for x, y in zip(ta.data, tb.data))], [1]))
                elif mode == 0 and ta.ndim == 2 and tb.ndim == 2:
                    m, k, n = ta.shape[0], ta.shape[1], tb.shape[1]
                    out = [sum(ta.data[i * k + p] * tb.data[p * n + j] for p in range(k)) for i in range(m) for j in range(n)]
                    self.registers.set_treg(dst, Tensor(out, [m, n]))
                elif mode == 1:
                    self.registers.set_treg(dst, Tensor([x * y for x, y in zip(ta.data, tb.data)], list(ta.shape)))
            return False
        if op in (TensorOp.SLICE, TensorOp.EINSUM, TensorOp.DECOMPOSE):
            # Basic support for decompose SVD & copy fallback
            if op == TensorOp.DECOMPOSE:
                dst, src = _op_int(ops, 0), _op_int(ops, 1)
                if dst is not None and src is not None:
                    t = self.registers.get_treg(src)
                    if t is not None and t.ndim == 2:
                        u, s, vt = svd_2d(t.data, t.shape[0], t.shape[1])
                        k = len(s)
                        self.registers.set_treg(dst, Tensor(u, [t.shape[0], k]))
                        self.registers.set_treg(dst + 1, Tensor(s, [k]))
                        self.registers.set_treg(dst + 2, Tensor(vt, [k, t.shape[1]]))
            return False

        # ── Attention ──
        if op == AttentionOp.ROUTE:
            q, k, v, dst = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2), _op_int(ops, 3)
            assert q is not None and k is not None and v is not None and dst is not None
            tq, tk, tv = self.registers.get_treg(q), self.registers.get_treg(k), self.registers.get_treg(v)
            if tq and tk and tv:
                self.registers.set_treg(dst, scaled_dot_product_attn(tq, tk, tv))
            return False
        if op == AttentionOp.SELF_ATTN:
            src, dst = _op_int(ops, 0), _op_int(ops, 1)
            assert src is not None and dst is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_treg(dst, scaled_dot_product_attn(t, t, t))
            return False
        if op == AttentionOp.MASK:
            dst, src, mode = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2) or 0
            assert dst is not None and src is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_treg(dst, attn_mask(t, mode))
            return False
        if op == AttentionOp.FOCUS:
            tgt, idx_r, w = _op_int(ops, 0), _op_int(ops, 1), _op_float(ops, 2) or 1.0
            assert tgt is not None and idx_r is not None
            t, it = self.registers.get_treg(tgt), self.registers.get_treg(idx_r)
            if t and it:
                self.registers.set_treg(tgt, attn_focus(t, it, w))
            return False
        if op == AttentionOp.SCATTER:
            src, agents, dst = _op_int(ops, 0), _op_list(ops, 1) or [], _op_int(ops, 2)
            assert src is not None and dst is not None
            t = self.registers.get_treg(src)
            if t:
                for ag in agents:
                    self.agent_tensors[(ag, dst % 64)] = t.clone()
                self.registers.set_treg(dst, t.clone())
            return False
        if op == AttentionOp.GATHER:
            dst, agents, src = _op_int(ops, 0), _op_list(ops, 1) or [], _op_int(ops, 2)
            assert dst is not None and src is not None
            chunks = [self.agent_tensors.get((ag, src % 64)) or self.registers.get_treg(src) for ag in agents]
            chunks = [c for c in chunks if c is not None]
            if chunks:
                data = [x for c in chunks for x in c.data]
                if chunks[0].ndim == 2:
                    self.registers.set_treg(dst, Tensor(data, [sum(c.shape[0] for c in chunks), chunks[0].shape[1]]))
                else:
                    self.registers.set_treg(dst, Tensor(data, [len(data)]))
            return False
        if op == AttentionOp.CROSS:
            q, kv, dst = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            ag = _op_int(ops, 3) or 0
            assert q is not None and kv is not None and dst is not None
            tq = self.registers.get_treg(q)
            tkv = self.agent_tensors.get((ag, kv % 64)) or self.registers.get_treg(kv)
            if tq and tkv:
                self.registers.set_treg(dst, scaled_dot_product_attn(tq, tkv, tkv))
            return False
        if op == AttentionOp.MULTI_HEAD:
            src, dst, heads = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2) or 1
            assert src is not None and dst is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_treg(dst, attn_multi_head(t, heads))
            return False
        if op == AttentionOp.SPARSE:
            q, k, v, dst = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2), _op_int(ops, 3)
            assert q is not None and k is not None and v is not None and dst is not None
            tq, tk, tv = self.registers.get_treg(q), self.registers.get_treg(k), self.registers.get_treg(v)
            if tq and tk and tv:
                self.registers.set_treg(dst, attn_sparse(tq, tk, tv))
            return False
        if op == AttentionOp.LINEAR:
            q, k, dst = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert q is not None and k is not None and dst is not None
            tq, tk = self.registers.get_treg(q), self.registers.get_treg(k)
            if tq and tk:
                self.registers.set_treg(dst, attn_linear(tq, tk, tk))
            return False
        if op == AttentionOp.FLASH:
            q, k, v, dst = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2), _op_int(ops, 3)
            assert q is not None and k is not None and v is not None and dst is not None
            tq, tk, tv = self.registers.get_treg(q), self.registers.get_treg(k), self.registers.get_treg(v)
            if tq and tk and tv:
                self.registers.set_treg(dst, attn_flash(tq, tk, tv))
            return False
        if op == AttentionOp.WINDOW:
            src, dst, sz = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2) or 1
            assert src is not None and dst is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_treg(dst, attn_window(t, sz))
            return False
        if op == AttentionOp.POOL:
            src, dst, mode = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2) or 0
            assert src is not None and dst is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_treg(dst, attn_pool(t, mode))
            return False
        if op == AttentionOp.TOPK:
            src, dst, k = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2) or 1
            assert src is not None and dst is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_treg(dst, attn_topk(t, k))
            return False

        # ── VecMatrix LinAlg (0x80-0x8E) ──
        if op in (LinAlgOp.SOLVE, LinAlgOp.LSTSQ):
            dst, a, b = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2)
            assert dst is not None and a is not None and b is not None
            ta, tb = self.registers.get_treg(a), self.registers.get_treg(b)
            if ta and tb:
                fn = linalg_solve if op == LinAlgOp.SOLVE else linalg_lstsq
                self.registers.set_treg(dst, fn(ta, tb))
            return False
        if op in (
            LinAlgOp.INV, LinAlgOp.PINV, LinAlgOp.NULLSPACE, LinAlgOp.COLSPACE,
            LinAlgOp.ROWSPACE, LinAlgOp.GRAM_SCHMIDT, LinAlgOp.MATEXP, LinAlgOp.MATLOG,
        ):
            dst, src = _op_int(ops, 0), _op_int(ops, 1)
            assert dst is not None and src is not None
            t = self.registers.get_treg(src)
            if t:
                fn_map = {
                    LinAlgOp.INV: linalg_inv,
                    LinAlgOp.PINV: linalg_pinv,
                    LinAlgOp.NULLSPACE: linalg_nullspace,
                    LinAlgOp.COLSPACE: linalg_colspace,
                    LinAlgOp.ROWSPACE: linalg_rowspace,
                    LinAlgOp.GRAM_SCHMIDT: linalg_gram_schmidt,
                    LinAlgOp.MATEXP: linalg_mat_exp,
                    LinAlgOp.MATLOG: linalg_mat_log,
                }
                self.registers.set_treg(dst, fn_map[LinAlgOp(op)](t))
            return False
        if op == LinAlgOp.MATPOW:
            dst, src, exp = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2) or 0
            assert dst is not None and src is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_treg(dst, linalg_mat_pow(t, exp))
            return False
        if op == LinAlgOp.DET:
            dst, src = _op_int(ops, 0), _op_int(ops, 1)
            assert dst is not None and src is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_freg(dst, linalg_det(t))
            return False
        if op == LinAlgOp.TRACE:
            dst, src = _op_int(ops, 0), _op_int(ops, 1)
            assert dst is not None and src is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_freg(dst, linalg_trace(t))
            return False
        if op == LinAlgOp.RANK:
            dst, src = _op_int(ops, 0), _op_int(ops, 1)
            assert dst is not None and src is not None
            t = self.registers.get_treg(src)
            if t:
                self.registers.set_reg(dst, linalg_rank(t))
            return False
        if op == LinAlgOp.COMPLEX:
            dst, a, b, cop = _op_int(ops, 0), _op_int(ops, 1), _op_int(ops, 2), _op_int(ops, 3) or 0
            assert dst is not None and a is not None and b is not None
            ta, tb = self.registers.get_treg(a), self.registers.get_treg(b)
            if ta:
                self.registers.set_treg(dst, linalg_complex_op(ta, tb, cop))
            return False

        # ── Lexicon ──
        if op == LexiconOp.CALL:
            # Built-in heartbeat idiom id=1
            idiom_id = _op_int(ops, 0)
            if idiom_id == 1:
                seed = _op_int(ops, 1) or 0xCAFE
                bl = IdentityBaseline.create(seed, 16)
                self.baselines[0] = bl
                self.registers.set_creg(0, bl.fingerprint)
                self.registers.set_reg(1, 1 if bl.verify() else 0)
                result.yielded_values.append(1)
                return False
            self._trap(result, f"LEX_CALL: unknown idiom {idiom_id}")
            return False

        self._trap(result, f"unknown opcode 0x{op:02X}")
        return False


def implemented_opcodes() -> list[int]:
    return list(ALL_BASE_OPCODES) + [int(LexiconOp.CALL)] + list(ALL_SCALAR_OPCODES) + list(ALL_LINALG_OPCODES)
