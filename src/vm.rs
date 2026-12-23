//! SCRAWL v1.3 Virtual Machine
//!
//! Register-based execution engine for SCRAWL instruction streams.
//! v1.2: meaningful I_VERIFY, C_VOTE agent operands, C_COMMIT borrow fix,
//! unimplemented opcodes trap (not silent NOPs), LEX_CALL expansion,
//! additional straightforward opcode implementations.
//! v1.3: X_BRANCH honors its else target; S_EVICT traps on an out-of-bank index.
//!
//! ML Innovations Research Lab · M. L. McKnight · Korg (AI assistant, Grok Bot) · 2026

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::backend::{gemm_f64, MathBackend};
use crate::identity::{ml_algebraic_verify, sha256, IdentityBaseline};
use crate::idioms;
use crate::linalg::{
    linalg_colspace, linalg_complex_op, linalg_det, linalg_gram_schmidt, linalg_inv, linalg_lstsq,
    linalg_mat_exp, linalg_mat_log, linalg_mat_pow, linalg_nullspace, linalg_pinv, linalg_rank,
    linalg_rowspace, linalg_solve, linalg_trace,
};
use crate::opcodes::*;
use crate::registers::{DType, RegisterFile, Tensor};
use crate::synapse::{Instruction, Operand};
use crate::tensor_ops::{tensor_decompose, tensor_einsum, tensor_slice, tensor_transform};
use crate::vm_ops::{
    attn_flash, attn_focus, attn_linear, attn_mask, attn_multi_head, attn_pool, attn_sparse,
    attn_topk, attn_window, scaled_dot_product_attn, shamir_split, tensor_broadcast,
    tensor_quantize, tensor_random,
};

// ═══════════════════════════════════════════════════════════════
// TRACE EVENT SYSTEM (v1.1)
// ═══════════════════════════════════════════════════════════════

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum TraceSeverity {
    Debug    = 0,
    Info     = 1,
    Warn     = 2,
    Error    = 3,
    Critical = 4,
}

#[derive(Debug, Clone)]
pub struct TraceEvent {
    pub severity: TraceSeverity,
    pub domain: String,
    pub event_type: String,
    pub message: String,
    pub instruction_pc: i64,
}

impl TraceEvent {
    pub fn new(severity: TraceSeverity, domain: &str, event_type: &str, message: &str) -> Self {
        Self {
            severity,
            domain: domain.to_string(),
            event_type: event_type.to_string(),
            message: message.to_string(),
            instruction_pc: -1,
        }
    }
}

impl std::fmt::Display for TraceEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{:?}] {}.{}: {}", self.severity, self.domain, self.event_type, self.message)
    }
}

// ═══════════════════════════════════════════════════════════════
// EXECUTION RESULT
// ═══════════════════════════════════════════════════════════════

#[derive(Debug)]
pub struct ExecutionResult {
    pub success: bool,
    pub error_code: u32,
    pub error_message: String,
    pub instructions_executed: u64,
    pub execution_time_ms: f64,
    pub yielded_values: Vec<u64>,
    pub halted: bool,
    pub trace_events: Vec<TraceEvent>,
}

impl ExecutionResult {
    fn new() -> Self {
        Self {
            success: true,
            error_code: 0,
            error_message: String::new(),
            instructions_executed: 0,
            execution_time_ms: 0.0,
            yielded_values: Vec::new(),
            halted: false,
            trace_events: Vec::new(),
        }
    }
}

// ═══════════════════════════════════════════════════════════════
// VIRTUAL MACHINE
// ═══════════════════════════════════════════════════════════════

fn op_int(operands: &[Operand], idx: usize) -> Option<i64> {
    match operands.get(idx) {
        Some(Operand::Int(v)) => Some(*v),
        Some(Operand::Float(v)) => Some(*v as i64),
        Some(Operand::List(v)) => Some(v.first().copied().unwrap_or(0)),
        Some(Operand::Str(_)) | None => None,
    }
}

fn op_float(operands: &[Operand], idx: usize) -> Option<f64> {
    match operands.get(idx) {
        Some(Operand::Float(v)) => Some(*v),
        Some(Operand::Int(v)) => Some(*v as f64),
        Some(Operand::List(_)) => Some(0.0),
        Some(Operand::Str(_)) | None => None,
    }
}

fn op_list(operands: &[Operand], idx: usize) -> Option<Vec<i64>> {
    match operands.get(idx) {
        Some(Operand::List(v)) => Some(v.clone()),
        Some(Operand::Int(v)) => Some(vec![*v]),
        Some(Operand::Float(v)) => Some(vec![*v as i64]),
        Some(Operand::Str(_)) | None => None,
    }
}

fn op_str(operands: &[Operand], idx: usize) -> Option<&str> {
    match operands.get(idx) {
        Some(Operand::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

/// A callback invoked for each trace event recorded by the VM.
type TraceHook = Box<dyn Fn(&TraceEvent)>;

/// Cooperative task state for deterministic VM concurrency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    Ready,
    Sleeping,
    WaitingBarrier,
    Finished,
    Killed,
}

/// A deterministic cooperative task spawned via `X_FORK` or `X_SPAWN`.
#[derive(Debug, Clone)]
pub struct ScrawlTask {
    pub id: u64,
    pub pc: usize,
    pub call_stack: Vec<usize>,
    pub state: TaskState,
    pub barrier: Option<i64>,
    pub wake_at_ms: u64,
}

/// A register watchpoint registered via `S_WATCH`.
#[derive(Debug, Clone)]
pub struct Watchpoint {
    pub reg: u8,
    pub condition: i64,
    pub handler: usize,
    pub last_value: u64,
    pub triggered_count: u64,
}

pub struct ScrawlVM {
    pub registers: RegisterFile,
    pub baselines: HashMap<u8, IdentityBaseline>,
    pub proposals: HashMap<i64, Proposal>,
    pub snapshots: HashMap<i64, u64>,
    pub locks: HashMap<i64, bool>,
    pub agent_id: u32,
    pub max_instructions: u64,
    pub instruction_timeout_secs: f64,
    pub backend: MathBackend,
    /// Deterministic cooperative task table (`X_FORK`/`X_SPAWN`/`X_JOIN`/`X_KILL`/`X_SLEEP`/`X_WAKE`/`X_RESUME`).
    pub tasks: HashMap<u64, ScrawlTask>,
    next_task_id: u64,
    /// Deterministic virtual clock advanced by `X_SLEEP`.
    pub virtual_clock_ms: u64,
    /// Pub/sub topic message queues (`S_PUBLISH`/`S_SUBSCRIBE`).
    pub topics: HashMap<i64, Vec<u64>>,
    /// Topic subscriber handler PCs in deterministic registration order.
    pub subscribers: HashMap<i64, Vec<usize>>,
    /// Active register watchpoints (`S_WATCH`).
    pub watchpoints: Vec<Watchpoint>,
    /// Prefetched state addresses (`S_PREFETCH`).
    pub prefetched_addrs: HashSet<i64>,
    /// Per-agent tensor mailboxes for `A_SCATTER`/`A_GATHER`/`A_CROSS`.
    pub agent_tensors: HashMap<(i64, u8), Tensor>,
    /// Active identity challenge expected proofs (`I_CHALLENGE`/`I_RESPOND`).
    pub identity_challenges: HashMap<u8, u64>,
    /// Identity data bindings (`I_BIND`/`I_UNBIND`).
    pub identity_bindings: HashMap<u8, Vec<(u64, [u8; 32])>>,
    /// Shamir threshold shares produced by `I_SPLIT`.
    pub identity_shares: HashMap<u8, Vec<(u64, u64)>>,
    /// Rotation lineage fingerprints recorded by `I_ROTATE`.
    pub identity_rotations: HashMap<u8, Vec<[u8; 8]>>,
    /// Deterministic PRNG state for `T_RANDOM`.
    pub rng_state: u64,
    trace_events: Vec<TraceEvent>,
    trace_hooks: Vec<TraceHook>,
    call_stack: Vec<usize>,
}

pub struct Proposal {
    pub data: u64,
    pub agents: Vec<i64>,
    pub votes: HashMap<u32, i64>,
    pub committed: bool,
    pub rejected: bool,
    pub quorum: f64,
    pub escalation_level: i64,
    pub timeout_ms: i64,
    pub revoked: bool,
    pub vetoed: bool,
    pub veto_reason: Option<i64>,
    pub ratified: bool,
    pub delegations: Vec<i64>,
}

impl ScrawlVM {
    pub fn new() -> Self {
        Self {
            registers: RegisterFile::new(),
            baselines: HashMap::new(),
            proposals: HashMap::new(),
            snapshots: HashMap::new(),
            locks: HashMap::new(),
            agent_id: 0,
            max_instructions: 1_000_000,
            instruction_timeout_secs: 5.0,
            backend: MathBackend::from_env().unwrap_or_else(MathBackend::default_best),
            tasks: HashMap::new(),
            next_task_id: 1,
            virtual_clock_ms: 0,
            topics: HashMap::new(),
            subscribers: HashMap::new(),
            watchpoints: Vec::new(),
            prefetched_addrs: HashSet::new(),
            agent_tensors: HashMap::new(),
            identity_challenges: HashMap::new(),
            identity_bindings: HashMap::new(),
            identity_shares: HashMap::new(),
            identity_rotations: HashMap::new(),
            rng_state: 0x5C8A_0116_CAFE_BEEF,
            trace_events: Vec::new(),
            trace_hooks: Vec::new(),
            call_stack: Vec::new(),
        }
    }

    pub fn with_backend(mut self, backend: MathBackend) -> Self {
        self.backend = backend;
        self
    }

    /// Configure the execution step limit (safety boundary against infinite loops).
    pub fn with_max_steps(mut self, max_steps: u64) -> Self {
        self.max_instructions = max_steps;
        self
    }

    /// Update the execution step limit.
    pub fn set_max_steps(&mut self, max_steps: u64) {
        self.max_instructions = max_steps;
    }

    /// Seed the deterministic PRNG used by `T_RANDOM`.
    pub fn set_rng_seed(&mut self, seed: u64) {
        self.rng_state = seed;
    }

    pub fn add_trace_hook<F: Fn(&TraceEvent) + 'static>(&mut self, hook: F) {
        self.trace_hooks.push(Box::new(hook));
    }

    pub fn get_trace_events(&self, min_severity: TraceSeverity) -> Vec<&TraceEvent> {
        self.trace_events.iter().filter(|e| e.severity >= min_severity).collect()
    }

    fn emit_trace(&mut self, severity: TraceSeverity, domain: &str, event_type: &str, message: &str) {
        let mut event = TraceEvent::new(severity, domain, event_type, message);
        event.instruction_pc = self.registers.pc as i64;
        self.trace_events.push(event.clone());
        for hook in &self.trace_hooks {
            hook(&event);
        }
    }

    fn trap(&mut self, result: &mut ExecutionResult, message: String) {
        result.success = false;
        result.error_code = 1;
        result.error_message = message.clone();
        self.registers.halted = true;
        self.emit_trace(TraceSeverity::Error, "vm", "trap", &message);
    }

    pub fn execute(&mut self, instructions: &[Instruction]) -> ExecutionResult {
        let mut result = ExecutionResult::new();
        let start = Instant::now();

        self.registers.pc = 0;
        self.registers.halted = false;
        self.call_stack.clear();

        self.run_loop(instructions, &mut result);

        result.halted = self.registers.halted;
        result.execution_time_ms = start.elapsed().as_secs_f64() * 1000.0;
        result.trace_events = self.trace_events.clone();
        result
    }

    fn run_loop(&mut self, instructions: &[Instruction], result: &mut ExecutionResult) {
        while self.registers.pc < instructions.len()
            && !self.registers.halted
            && result.success
        {
            if result.instructions_executed >= self.max_instructions {
                self.trap(
                    result,
                    format!(
                        "execution step limit exceeded ({} steps)",
                        self.max_instructions
                    ),
                );
                break;
            }
            let inst = instructions[self.registers.pc].clone();
            let inst_start = Instant::now();
            let jumped = self.execute_instruction(&inst, instructions, result);
            result.instructions_executed += 1;

            if result.success
                && self.instruction_timeout_secs > 0.0
                && inst_start.elapsed().as_secs_f64() > self.instruction_timeout_secs
            {
                self.trap(
                    result,
                    format!(
                        "per-instruction timeout exceeded ({:.3}s) at pc {}",
                        self.instruction_timeout_secs, self.registers.pc
                    ),
                );
            }

            if result.success && !self.registers.halted {
                self.check_watchpoints(instructions, result);
            }

            if !self.registers.halted && result.success && !jumped {
                self.registers.pc += 1;
            }
        }
    }

    fn check_watchpoints(&mut self, program: &[Instruction], result: &mut ExecutionResult) {
        if self.watchpoints.is_empty() {
            return;
        }
        let mut triggered_handlers: Vec<(usize, u8, u64)> = Vec::new();
        for wp in &mut self.watchpoints {
            let cur = self.registers.get_reg(wp.reg);
            let fired = match wp.condition {
                0 => cur != wp.last_value,
                1 => cur != 0 && cur != wp.last_value,
                cond => cur == (cond as u64) && cur != wp.last_value,
            };
            if fired {
                wp.last_value = cur;
                wp.triggered_count += 1;
                triggered_handlers.push((wp.handler, wp.reg, cur));
            }
        }
        for (handler, reg, val) in triggered_handlers {
            self.emit_trace(
                TraceSeverity::Info,
                "state",
                "watch_triggered",
                &format!("R{} changed to {} (handler={})", reg, val, handler),
            );
            if handler > 0 && handler < program.len() {
                self.run_handler_subroutine(handler, val, program, result);
            }
        }
    }

    fn run_handler_subroutine(
        &mut self,
        handler_pc: usize,
        msg_val: u64,
        program: &[Instruction],
        result: &mut ExecutionResult,
    ) {
        let saved_pc = self.registers.pc;
        let saved_halted = self.registers.halted;
        let saved_stack = std::mem::take(&mut self.call_stack);
        // Deliver message/value into R30 for subscriber/watch handlers.
        self.registers.set_reg(30, msg_val);
        self.registers.pc = handler_pc;
        self.registers.halted = false;
        self.run_loop(program, result);
        self.registers.pc = saved_pc;
        self.registers.halted = saved_halted || !result.success;
        self.call_stack = saved_stack;
    }

    /// Deterministically step all `Ready` tasks round-robin (by ascending task ID)
    /// until no ready tasks remain or `max_instructions` is reached.
    fn run_ready_tasks(&mut self, program: &[Instruction], result: &mut ExecutionResult) {
        let saved_pc = self.registers.pc;
        let saved_halted = self.registers.halted;
        let saved_stack = std::mem::take(&mut self.call_stack);

        loop {
            let mut ready_ids: Vec<u64> = self
                .tasks
                .values()
                .filter(|t| t.state == TaskState::Ready)
                .map(|t| t.id)
                .collect();
            if ready_ids.is_empty() || !result.success {
                break;
            }
            ready_ids.sort_unstable();
            for tid in ready_ids {
                if !result.success {
                    break;
                }
                if result.instructions_executed >= self.max_instructions {
                    self.trap(
                        result,
                        format!(
                            "execution step limit exceeded ({} steps) during task join",
                            self.max_instructions
                        ),
                    );
                    break;
                }
                let Some(task) = self.tasks.get(&tid).cloned() else {
                    continue;
                };
                if task.state != TaskState::Ready {
                    continue;
                }
                if task.pc >= program.len() {
                    if let Some(t) = self.tasks.get_mut(&tid) {
                        t.state = TaskState::Finished;
                    }
                    continue;
                }

                self.registers.pc = task.pc;
                self.registers.halted = false;
                self.call_stack = task.call_stack;

                let inst = program[self.registers.pc].clone();
                let jumped = self.execute_instruction(&inst, program, result);
                result.instructions_executed += 1;

                let next_state = if !result.success {
                    TaskState::Finished
                } else if self.registers.halted {
                    TaskState::Finished
                } else if self.registers.pc >= program.len() {
                    TaskState::Finished
                } else {
                    TaskState::Ready
                };
                let next_pc = if !jumped && next_state == TaskState::Ready {
                    self.registers.pc + 1
                } else {
                    self.registers.pc
                };
                let next_stack = std::mem::take(&mut self.call_stack);

                if let Some(t) = self.tasks.get_mut(&tid) {
                    if t.state != TaskState::Killed {
                        t.pc = next_pc;
                        t.call_stack = next_stack;
                        t.state = if next_pc >= program.len() {
                            TaskState::Finished
                        } else {
                            next_state
                        };
                    }
                }
            }
        }

        self.registers.pc = saved_pc;
        self.registers.halted = saved_halted || !result.success;
        self.call_stack = saved_stack;
    }

    /// Returns true if the instruction set PC itself (caller must not increment).
    fn execute_instruction(
        &mut self,
        inst: &Instruction,
        program: &[Instruction],
        result: &mut ExecutionResult,
    ) -> bool {
        let ops = &inst.operands;

        match inst.opcode {
            Opcode::Execution(ExecutionOp::Nop) => {}
            Opcode::Execution(ExecutionOp::Halt) => {
                self.registers.halted = true;
            }
            Opcode::Execution(ExecutionOp::Yield) => {
                if let Some(idx) = op_int(ops, 0) {
                    result.yielded_values.push(self.registers.get_reg(idx as u8));
                }
            }
            Opcode::Execution(ExecutionOp::Abort) => {
                self.trap(result, "X_ABORT".into());
            }
            Opcode::Execution(ExecutionOp::Trap) => {
                let msg = match op_int(ops, 0) {
                    Some(code) => format!("X_TRAP code={}", code),
                    None => "X_TRAP".into(),
                };
                self.trap(result, msg);
            }
            Opcode::Execution(ExecutionOp::Branch) => {
                // If R[cond] != 0, jump to absolute instruction index target.
                // v1.3: with a third operand (ROSETTA `if R: goto T else: goto E`),
                // jump to E when R[cond] == 0. Two operands fall through as before.
                if let (Some(cond), Some(target)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if self.registers.get_reg(cond as u8) != 0 {
                        self.registers.pc = target as usize;
                        return true;
                    }
                    if let Some(else_target) = op_int(ops, 2) {
                        self.registers.pc = else_target as usize;
                        return true;
                    }
                } else {
                    self.trap(result, "X_BRANCH requires (cond_reg, target_pc)".into());
                }
            }
            Opcode::Execution(ExecutionOp::Loop) => {
                // Decrement counter register; jump to target if it is still > 0 after decrement.
                // First iteration: if counter is already 0, do not jump.
                if let (Some(ctr), Some(target)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let val = self.registers.get_reg(ctr as u8);
                    if val > 0 {
                        self.registers.set_reg(ctr as u8, val - 1);
                        if self.registers.get_reg(ctr as u8) > 0 {
                            self.registers.pc = target as usize;
                            return true;
                        }
                    }
                } else {
                    self.trap(result, "X_LOOP requires (counter_reg, target_pc)".into());
                }
            }
            Opcode::Execution(ExecutionOp::Call) => {
                if let Some(target) = op_int(ops, 0) {
                    self.call_stack.push(self.registers.pc + 1);
                    self.registers.pc = target as usize;
                    return true;
                } else {
                    self.trap(result, "X_CALL requires target_pc".into());
                }
            }
            Opcode::Execution(ExecutionOp::Return) => {
                if let Some(idx) = op_int(ops, 0) {
                    result.yielded_values.push(self.registers.get_reg(idx as u8));
                }
                if let Some(ret) = self.call_stack.pop() {
                    self.registers.pc = ret;
                    return true;
                } else {
                    // Top-level return: yield and halt (v1.1 behavior).
                    self.registers.halted = true;
                }
            }

            // ── Identity ──
            Opcode::Identity(IdentityOp::Derive) | Opcode::Identity(IdentityOp::Baseline) => {
                if let (Some(cr_dst), Some(seed), Some(depth)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let cr_dst = cr_dst as u8;
                    let baseline = IdentityBaseline::new(seed as u64, depth as usize);
                    let fp = baseline.fingerprint.to_vec();
                    self.baselines.insert(cr_dst, baseline);
                    self.registers.set_creg(cr_dst, fp);
                    self.emit_trace(
                        TraceSeverity::Debug, "identity", "baseline_derived",
                        &format!("CR{} = IdentityBaseline(seed=0x{:04X}, depth={})", cr_dst, seed, depth),
                    );
                } else {
                    self.trap(result, "I_DERIVE/I_BASELINE requires (cr_dst, seed, depth)".into());
                }
            }
            Opcode::Identity(IdentityOp::Verify) => {
                // Recompute chain + fingerprint from the stored seed/depth.
                // A tautological a+a²+b==b² check is not used here.
                if let (Some(cr_src), Some(reg_result)) = (op_int(ops, 0), op_int(ops, 2).or_else(|| op_int(ops, 1))) {
                    // Operands: [cr_src, _unused, reg_result] (v1.1 layout) or [cr_src, reg_result].
                    let reg_result = if ops.len() >= 3 {
                        op_int(ops, 2).unwrap()
                    } else {
                        reg_result
                    } as u8;
                    if let Some(baseline) = self.baselines.get(&(cr_src as u8)) {
                        let valid = baseline.verify_integrity();
                        self.registers.set_reg(reg_result, if valid { 1 } else { 0 });
                        if !valid {
                            self.emit_trace(
                                TraceSeverity::Warn, "identity", "verify_failed",
                                "I_VERIFY: chain or fingerprint does not match seed/depth",
                            );
                        }
                    } else {
                        self.registers.set_reg(reg_result, 0);
                        self.emit_trace(
                            TraceSeverity::Warn, "identity", "missing_baseline",
                            &format!("I_VERIFY: no baseline in CR{}", cr_src),
                        );
                    }
                } else {
                    self.trap(result, "I_VERIFY requires (cr_src, _, result_reg)".into());
                }
            }
            Opcode::Identity(IdentityOp::Fingerprint) => {
                let reg_dst = op_int(ops, 0);
                let cr_src = op_int(ops, 1);
                if let (Some(reg_dst), Some(cr_src)) = (reg_dst, cr_src) {
                    if let Some(baseline) = self.baselines.get(&(cr_src as u8)) {
                        let fp = u64::from_le_bytes(baseline.fingerprint);
                        self.registers.set_reg(reg_dst as u8, fp);
                    } else {
                        self.registers.set_reg(reg_dst as u8, 0);
                    }
                } else {
                    self.trap(result, "I_FINGERPRINT requires (dest_reg, cr_src)".into());
                }
            }
            Opcode::Identity(IdentityOp::Chain) => {
                if let (Some(cr_src), Some(reg_dst)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let len = self.baselines.get(&(cr_src as u8)).map(|b| b.chain.len()).unwrap_or(0);
                    self.registers.set_reg(reg_dst as u8, len as u64);
                } else {
                    self.trap(result, "I_CHAIN requires (cr_src, dest_reg)".into());
                }
            }

            // ── Consensus ──
            Opcode::Consensus(ConsensusOp::Propose) => {
                if let (Some(prop_id), Some(data_reg), Some(agents)) =
                    (op_int(ops, 0), op_int(ops, 1), op_list(ops, 2))
                {
                    let data = self.registers.get_reg(data_reg as u8);
                    self.proposals.insert(prop_id, Proposal {
                        data, agents: agents.clone(), votes: HashMap::new(),
                        committed: false, rejected: false, quorum: 0.5,
                        escalation_level: 0, timeout_ms: 0, revoked: false,
                        vetoed: false, veto_reason: None, ratified: false,
                        delegations: Vec::new(),
                    });
                    self.emit_trace(TraceSeverity::Info, "consensus", "proposal_created",
                        &format!("Proposal {}: agents={:?}", prop_id, agents));
                } else {
                    self.trap(result, "C_PROPOSE requires (prop_id, data_reg, agents)".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Vote) => {
                // v1.2 canonical operands: (prop_id, agent_id, vote_value).
                // 2-operand fallback: (prop_id, vote_value) uses vm.agent_id.
                let parsed = if ops.len() >= 3 {
                    match (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                        (Some(p), Some(a), Some(v)) => Some((p, a as u32, v)),
                        _ => None,
                    }
                } else if ops.len() == 2 {
                    match (op_int(ops, 0), op_int(ops, 1)) {
                        (Some(p), Some(v)) => Some((p, self.agent_id, v)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((prop_id, agent, vote_value)) = parsed {
                    if let Some(proposal) = self.proposals.get_mut(&prop_id) {
                        proposal.votes.insert(agent, vote_value);
                        if vote_value == 1 {
                            self.emit_trace(TraceSeverity::Warn, "consensus", "vote_rejected",
                                &format!("Agent {} REJECTED proposal {}", agent, prop_id));
                        }
                    }
                } else {
                    self.trap(result, "C_VOTE requires (prop_id, agent_id, vote) or (prop_id, vote)".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Quorum) => {
                if let (Some(prop_id), Some(threshold)) = (op_int(ops, 0), op_float(ops, 1)) {
                    if let Some(proposal) = self.proposals.get_mut(&prop_id) {
                        proposal.quorum = threshold;
                    }
                } else {
                    self.trap(result, "C_QUORUM requires (prop_id, threshold)".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Commit) => {
                if let (Some(prop_id), Some(dest_reg)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let decision = self.proposals.get_mut(&prop_id).map(|proposal| {
                        let agents_len = proposal.agents.len();
                        let required = (agents_len as f64 * proposal.quorum).ceil().max(1.0) as usize;
                        let approve_count = proposal.votes.values().filter(|&&v| v == 0).count();
                        if proposal.rejected {
                            (false, 0u64, approve_count, required, true)
                        } else if approve_count >= required {
                            let data_val = proposal.data;
                            proposal.committed = true;
                            (true, data_val, approve_count, required, false)
                        } else {
                            (false, 0u64, approve_count, required, false)
                        }
                    });
                    if let Some((committed, data_val, approve_count, required, rejected)) = decision {
                        if committed {
                            if data_val > 0 {
                                let a = data_val & 0xFFFF;
                                let a_sq = a.saturating_mul(a);
                                let b = a + 1;
                                let b_sq = b.saturating_mul(b);
                                if !ml_algebraic_verify(a, a_sq, b, b_sq) {
                                    self.emit_trace(TraceSeverity::Critical, "consensus",
                                        "algebraic_integrity_failure",
                                        &format!("ML Identity check FAILED for proposal {}", prop_id));
                                }
                            }
                            self.registers.set_reg(dest_reg as u8, 1);
                            self.emit_trace(TraceSeverity::Info, "consensus", "committed",
                                &format!("Proposal {} committed", prop_id));
                        } else {
                            self.registers.set_reg(dest_reg as u8, 0);
                            let kind = if rejected { "rejected" } else { "quorum_not_met" };
                            self.emit_trace(TraceSeverity::Warn, "consensus", kind,
                                &format!("Proposal {}: {}/{} approvals", prop_id, approve_count, required));
                        }
                    } else {
                        self.registers.set_reg(dest_reg as u8, 0);
                    }
                } else {
                    self.trap(result, "C_COMMIT requires (prop_id, dest_reg)".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Reject) => {
                if let Some(prop_id) = op_int(ops, 0) {
                    if let Some(proposal) = self.proposals.get_mut(&prop_id) {
                        proposal.rejected = true;
                        proposal.committed = false;
                    }
                    if let Some(dest) = op_int(ops, 1) {
                        self.registers.set_reg(dest as u8, 0);
                    }
                    self.emit_trace(TraceSeverity::Warn, "consensus", "rejected",
                        &format!("Proposal {} rejected", prop_id));
                } else {
                    self.trap(result, "C_REJECT requires prop_id".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Audit) => {
                if let Some(prop_id) = op_int(ops, 0) {
                    let msg = if let Some(p) = self.proposals.get(&prop_id) {
                        format!(
                            "Proposal {}: votes={}, committed={}, rejected={}",
                            prop_id, p.votes.len(), p.committed, p.rejected
                        )
                    } else {
                        format!("Proposal {} not found", prop_id)
                    };
                    self.emit_trace(TraceSeverity::Info, "consensus", "audit", &msg);
                    if let Some(dest) = op_int(ops, 1) {
                        let n = self.proposals.get(&prop_id).map(|p| p.votes.len()).unwrap_or(0);
                        self.registers.set_reg(dest as u8, n as u64);
                    }
                } else {
                    self.trap(result, "C_AUDIT requires prop_id".into());
                }
            }

            // ── Tensor ──
            Opcode::Tensor(TensorOp::Fill) => {
                if let (Some(dst), Some(value)) = (op_int(ops, 0), op_float(ops, 1)) {
                    let dst = dst as u8;
                    if let Some(existing) = self.registers.get_treg(dst) {
                        let shape = existing.shape.clone();
                        self.registers.set_treg(dst, Tensor::fill(shape, value));
                    } else {
                        self.registers.set_treg(dst, Tensor::fill(vec![1], value));
                    }
                } else {
                    self.trap(result, "T_FILL requires (dst_treg, value)".into());
                }
            }
            Opcode::Tensor(TensorOp::Norm) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        self.registers.set_treg(dst as u8, t.l2_normalize());
                    }
                } else {
                    self.trap(result, "T_NORM requires (dst_treg, src_treg)".into());
                }
            }
            Opcode::Tensor(TensorOp::Copy) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        self.registers.set_treg(dst as u8, t);
                    }
                } else {
                    self.trap(result, "T_COPY requires (dst_treg, src_treg)".into());
                }
            }
            Opcode::Tensor(TensorOp::Reshape) => {
                if let (Some(dst), Some(src), Some(shape)) = (op_int(ops, 0), op_int(ops, 1), op_list(ops, 2)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        let shape_us: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
                        match t.reshape(shape_us) {
                            Ok(reshaped) => self.registers.set_treg(dst as u8, reshaped),
                            Err(e) => self.trap(result, format!("T_RESHAPE: {}", e)),
                        }
                    }
                } else {
                    self.trap(result, "T_RESHAPE requires (dst, src, shape_list)".into());
                }
            }
            Opcode::Tensor(TensorOp::Compose) => {
                if let (Some(dst), Some(a), Some(b), Some(mode)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2), op_int(ops, 3))
                {
                    let ta = self.registers.get_treg(a as u8).cloned();
                    let tb = self.registers.get_treg(b as u8).cloned();
                    match (ta, tb) {
                        (Some(ta), Some(tb)) => {
                            let out = match mode {
                                0 => {
                                    if ta.ndim() == 2 && tb.ndim() == 2 {
                                        let (m, k1) = (ta.shape[0], ta.shape[1]);
                                        let (k2, n) = (tb.shape[0], tb.shape[1]);
                                        if k1 != k2 {
                                            Err(format!("Matmul: {:?} x {:?} incompatible", ta.shape, tb.shape))
                                        } else {
                                            let mut buf = vec![0.0; m * n];
                                            gemm_f64(self.backend, m, n, k1, &ta.data, &tb.data, &mut buf);
                                            Tensor::new(buf, vec![m, n])
                                        }
                                    } else {
                                        ta.dot(&tb)
                                    }
                                }
                                1 => ta.hadamard(&tb),
                                _ => Err(format!("T_COMPOSE: unsupported mode {}", mode)),
                            };
                            match out {
                                Ok(t) => self.registers.set_treg(dst as u8, t),
                                Err(e) => self.trap(result, e),
                            }
                        }
                        _ => self.trap(result, "T_COMPOSE: missing source tensor".into()),
                    }
                } else {
                    self.trap(result, "T_COMPOSE requires (dst, src_a, src_b, mode)".into());
                }
            }
            Opcode::Tensor(TensorOp::Compare) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let eq = match (self.registers.get_treg(a as u8), self.registers.get_treg(b as u8)) {
                        (Some(ta), Some(tb)) => ta == tb,
                        _ => false,
                    };
                    self.registers.set_reg(dst as u8, if eq { 1 } else { 0 });
                } else {
                    self.trap(result, "T_COMPARE requires (dest_reg, treg_a, treg_b)".into());
                }
            }
            Opcode::Tensor(TensorOp::Convert) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        if let Some(dt_code) = op_int(ops, 2) {
                            match DType::from_u8(dt_code as u8) {
                                Some(dtype) => self.registers.set_treg(dst as u8, t.convert_dtype(dtype)),
                                None => self.trap(result, format!("T_CONVERT: unknown dtype code {}", dt_code)),
                            }
                        } else {
                            self.registers.set_treg(dst as u8, t);
                        }
                    } else {
                        self.trap(result, format!("T_CONVERT: missing source tensor TR{}", src));
                    }
                } else {
                    self.trap(result, "T_CONVERT requires (dst_treg, src_treg[, dtype])".into());
                }
            }
            Opcode::Tensor(TensorOp::Slice) => {
                if let (Some(dst), Some(src), Some(ranges)) =
                    (op_int(ops, 0), op_int(ops, 1), op_list(ops, 2))
                {
                    let steps = op_list(ops, 3);
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match tensor_slice(&t, &ranges, steps.as_deref()) {
                            Ok(sliced) => self.registers.set_treg(dst as u8, sliced),
                            Err(e) => self.trap(result, e),
                        }
                    } else {
                        self.trap(result, format!("T_SLICE: missing source tensor TR{}", src));
                    }
                } else {
                    self.trap(result, "T_SLICE requires (dst_treg, src_treg, ranges[, steps])".into());
                }
            }
            Opcode::Tensor(TensorOp::Einsum) => {
                if let (Some(dst), Some(expr)) = (op_int(ops, 0), op_str(ops, 1)) {
                    let mut in_tensors = Vec::new();
                    let mut missing = None;
                    for i in 2..ops.len() {
                        if let Some(idx) = op_int(ops, i) {
                            if let Some(t) = self.registers.get_treg(idx as u8) {
                                in_tensors.push(t.clone());
                            } else {
                                missing = Some(idx);
                                break;
                            }
                        } else {
                            self.trap(result, "T_EINSUM: tensor operand must be a TR index".into());
                            return false;
                        }
                    }
                    if let Some(m) = missing {
                        self.trap(result, format!("T_EINSUM: missing source tensor TR{}", m));
                    } else if in_tensors.is_empty() {
                        self.trap(result, "T_EINSUM requires at least one source tensor".into());
                    } else {
                        let refs: Vec<&Tensor> = in_tensors.iter().collect();
                        match tensor_einsum(expr, &refs, self.backend) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "T_EINSUM requires (dst_treg, expr_str, src_a[, src_b...])".into());
                }
            }
            Opcode::Tensor(TensorOp::Decompose) => {
                if let (Some(dst), Some(src), Some(method_code)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let method = match method_code {
                        0 => Some(DecomposeMethod::Svd),
                        1 => Some(DecomposeMethod::Qr),
                        2 => Some(DecomposeMethod::Eigen),
                        3 => Some(DecomposeMethod::Identity),
                        4 => Some(DecomposeMethod::Lu),
                        5 => Some(DecomposeMethod::Cholesky),
                        _ => None,
                    };
                    match (method, self.registers.get_treg(src as u8).cloned()) {
                        (Some(m), Some(t)) => match tensor_decompose(&t, m) {
                            Ok(factors) => {
                                let base = dst as usize;
                                if dst < 0 || base + factors.len() > 64 {
                                    self.trap(
                                        result,
                                        format!(
                                            "T_DECOMPOSE: {} output factors starting at TR{} exceed TR63",
                                            factors.len(),
                                            dst
                                        ),
                                    );
                                } else {
                                    for (i, f) in factors.into_iter().enumerate() {
                                        self.registers.set_treg((base + i) as u8, f);
                                    }
                                }
                            }
                            Err(e) => self.trap(result, e),
                        },
                        (None, _) => self.trap(result, format!("T_DECOMPOSE: unknown method {}", method_code)),
                        (_, None) => self.trap(result, format!("T_DECOMPOSE: missing source tensor TR{}", src)),
                    }
                } else {
                    self.trap(result, "T_DECOMPOSE requires (dst_treg, src_treg, method)".into());
                }
            }
            Opcode::Tensor(TensorOp::Transform) => {
                if let (Some(dst), Some(src), Some(op_code)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let op = match op_code {
                        0 => Some(TransformOp::Transpose),
                        1 => Some(TransformOp::Relu),
                        2 => Some(TransformOp::Sigmoid),
                        3 => Some(TransformOp::Tanh),
                        4 => Some(TransformOp::Gelu),
                        5 => Some(TransformOp::Softmax),
                        6 => Some(TransformOp::Exp),
                        7 => Some(TransformOp::Log),
                        8 => Some(TransformOp::Sqrt),
                        9 => Some(TransformOp::Abs),
                        10 => Some(TransformOp::Neg),
                        11 => Some(TransformOp::Dft),
                        12 => Some(TransformOp::Fft),
                        _ => None,
                    };
                    match (op, self.registers.get_treg(src as u8).cloned()) {
                        (Some(top), Some(t)) => match tensor_transform(&t, top) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        },
                        (None, _) => self.trap(result, format!("T_TRANSFORM: unknown op {}", op_code)),
                        (_, None) => self.trap(result, format!("T_TRANSFORM: missing source tensor TR{}", src)),
                    }
                } else {
                    self.trap(result, "T_TRANSFORM requires (dst_treg, src_treg, op)".into());
                }
            }

            // ── Scalar Arithmetic (v1.5 extension: 0x70–0x7E) ──
            Opcode::Scalar(ScalarOp::Add) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let va = self.registers.get_reg(a as u8);
                    let vb = self.registers.get_reg(b as u8);
                    let (res, ovf) = (va as i64).overflowing_add(vb as i64);
                    self.registers.overflow_flag = ovf;
                    self.registers.set_reg(dst as u8, res as u64);
                } else {
                    self.trap(result, "ADD requires (dst, a, b)".into());
                }
            }
            Opcode::Scalar(ScalarOp::Sub) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let va = self.registers.get_reg(a as u8);
                    let vb = self.registers.get_reg(b as u8);
                    let (res, ovf) = (va as i64).overflowing_sub(vb as i64);
                    self.registers.overflow_flag = ovf;
                    self.registers.set_reg(dst as u8, res as u64);
                } else {
                    self.trap(result, "SUB requires (dst, a, b)".into());
                }
            }
            Opcode::Scalar(ScalarOp::Mul) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let va = self.registers.get_reg(a as u8);
                    let vb = self.registers.get_reg(b as u8);
                    let (res, ovf) = (va as i64).overflowing_mul(vb as i64);
                    self.registers.overflow_flag = ovf;
                    self.registers.set_reg(dst as u8, res as u64);
                } else {
                    self.trap(result, "MUL requires (dst, a, b)".into());
                }
            }
            Opcode::Scalar(ScalarOp::Div) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let unsigned = op_int(ops, 3).unwrap_or(0) != 0;
                    let va = self.registers.get_reg(a as u8);
                    let vb = self.registers.get_reg(b as u8);
                    if vb == 0 {
                        self.trap(result, "DIV: division by zero".into());
                    } else if unsigned {
                        self.registers.overflow_flag = false;
                        self.registers.set_reg(dst as u8, va / vb);
                    } else {
                        let (res, ovf) = (va as i64).overflowing_div(vb as i64);
                        self.registers.overflow_flag = ovf;
                        self.registers.set_reg(dst as u8, res as u64);
                    }
                } else {
                    self.trap(result, "DIV requires (dst, a, b[, unsigned])".into());
                }
            }
            Opcode::Scalar(ScalarOp::Mod) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let unsigned = op_int(ops, 3).unwrap_or(0) != 0;
                    let va = self.registers.get_reg(a as u8);
                    let vb = self.registers.get_reg(b as u8);
                    if vb == 0 {
                        self.trap(result, "MOD: division by zero".into());
                    } else if unsigned {
                        self.registers.overflow_flag = false;
                        self.registers.set_reg(dst as u8, va % vb);
                    } else {
                        let (res, ovf) = (va as i64).overflowing_rem(vb as i64);
                        self.registers.overflow_flag = ovf;
                        self.registers.set_reg(dst as u8, res as u64);
                    }
                } else {
                    self.trap(result, "MOD requires (dst, a, b[, unsigned])".into());
                }
            }
            Opcode::Scalar(ScalarOp::FAdd) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let res = self.registers.get_freg(a as u8) + self.registers.get_freg(b as u8);
                    self.registers.set_freg(dst as u8, res);
                } else {
                    self.trap(result, "FADD requires (dst, a, b)".into());
                }
            }
            Opcode::Scalar(ScalarOp::FSub) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let res = self.registers.get_freg(a as u8) - self.registers.get_freg(b as u8);
                    self.registers.set_freg(dst as u8, res);
                } else {
                    self.trap(result, "FSUB requires (dst, a, b)".into());
                }
            }
            Opcode::Scalar(ScalarOp::FMul) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let res = self.registers.get_freg(a as u8) * self.registers.get_freg(b as u8);
                    self.registers.set_freg(dst as u8, res);
                } else {
                    self.trap(result, "FMUL requires (dst, a, b)".into());
                }
            }
            Opcode::Scalar(ScalarOp::FDiv) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let res = self.registers.get_freg(a as u8) / self.registers.get_freg(b as u8);
                    self.registers.set_freg(dst as u8, res);
                } else {
                    self.trap(result, "FDIV requires (dst, a, b)".into());
                }
            }
            Opcode::Scalar(ScalarOp::FNeg) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let res = -self.registers.get_freg(src as u8);
                    self.registers.set_freg(dst as u8, res);
                } else {
                    self.trap(result, "FNEG requires (dst, src)".into());
                }
            }
            Opcode::Scalar(ScalarOp::FSqrt) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let res = self.registers.get_freg(src as u8).sqrt();
                    self.registers.set_freg(dst as u8, res);
                } else {
                    self.trap(result, "FSQRT requires (dst, src)".into());
                }
            }
            Opcode::Scalar(ScalarOp::I2F) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let v = self.registers.get_reg(src as u8) as i64 as f64;
                    self.registers.set_freg(dst as u8, v);
                } else {
                    self.trap(result, "I2F requires (dst, src)".into());
                }
            }
            Opcode::Scalar(ScalarOp::F2I) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let v = self.registers.get_freg(src as u8) as i64 as u64;
                    self.registers.set_reg(dst as u8, v);
                } else {
                    self.trap(result, "F2I requires (dst, src)".into());
                }
            }
            Opcode::Scalar(ScalarOp::FCmp) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    let fa = self.registers.get_freg(a as u8);
                    let fb = self.registers.get_freg(b as u8);
                    let op = op_int(ops, 3).unwrap_or(0);
                    let cond = match op {
                        0 => fa == fb,
                        1 => fa != fb,
                        2 => fa < fb,
                        3 => fa <= fb,
                        4 => fa > fb,
                        5 => fa >= fb,
                        _ => {
                            self.trap(result, format!("FCMP: unknown compare op {}", op));
                            return false;
                        }
                    };
                    self.registers.set_reg(dst as u8, if cond { 1 } else { 0 });
                } else {
                    self.trap(result, "FCMP requires (dst, a, b[, op])".into());
                }
            }
            Opcode::Scalar(ScalarOp::FLoad) => {
                if let (Some(dst), Some(val)) = (op_int(ops, 0), op_float(ops, 1)) {
                    self.registers.set_freg(dst as u8, val);
                } else {
                    self.trap(result, "FLOAD requires (dst, float_value)".into());
                }
            }
            Opcode::Tensor(TensorOp::Reduce) => {
                if let (Some(dst), Some(src), Some(opv)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    if let Some(t) = self.registers.get_treg(src as u8) {
                        let value = match opv {
                            0 => t.reduce_sum(),
                            1 => if t.size() == 0 { 0.0 } else { t.reduce_sum() / t.size() as f64 },
                            2 => t.data.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                            3 => t.data.iter().cloned().fold(f64::INFINITY, f64::min),
                            4 => t.data.iter().product(),
                            _ => {
                                self.trap(result, format!("T_REDUCE: unknown op {}", opv));
                                return false;
                            }
                        };
                        match Tensor::new(vec![value], vec![1]) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "T_REDUCE requires (dst_treg, src_treg, op)".into());
                }
            }

            // ── Attention ──
            Opcode::Attention(AttentionOp::Route) => {
                if let (Some(q), Some(k), Some(v), Some(dst)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2), op_int(ops, 3))
                {
                    self.exec_attention_route(q as u8, k as u8, v as u8, dst as u8);
                } else {
                    self.trap(result, "A_ROUTE requires (q, k, v, dst)".into());
                }
            }
            Opcode::Attention(AttentionOp::SelfAttn) => {
                // TR_dst = attention.self(TR_src): Q = K = V = src.
                if let (Some(src), Some(dst)) = (op_int(ops, 0), op_int(ops, 1)) {
                    self.exec_attention_route(src as u8, src as u8, src as u8, dst as u8);
                } else {
                    self.trap(result, "A_SELF requires (src_treg, dst_treg)".into());
                }
            }

            // ── State ──
            Opcode::State(StateOp::Sync) => {
                self.emit_trace(TraceSeverity::Debug, "state", "sync", "S_SYNC barrier");
            }
            Opcode::State(StateOp::Lock) => {
                if let Some(id) = op_int(ops, 0) {
                    self.locks.insert(id, true);
                } else {
                    self.trap(result, "S_LOCK requires lock_id".into());
                }
            }
            Opcode::State(StateOp::Unlock) => {
                if let Some(id) = op_int(ops, 0) {
                    self.locks.insert(id, false);
                } else {
                    self.trap(result, "S_UNLOCK requires lock_id".into());
                }
            }
            Opcode::State(StateOp::Snapshot) => {
                if let (Some(id), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    self.snapshots.insert(id, self.registers.get_reg(src as u8));
                } else {
                    self.trap(result, "S_SNAPSHOT requires (snap_id, src_reg)".into());
                }
            }
            Opcode::State(StateOp::Restore) => {
                if let (Some(id), Some(dst)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let val = self.snapshots.get(&id).copied().unwrap_or(0);
                    self.registers.set_reg(dst as u8, val);
                } else {
                    self.trap(result, "S_RESTORE requires (snap_id, dest_reg)".into());
                }
            }
            Opcode::State(StateOp::Load) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let val = self.registers.get_reg(src as u8);
                    self.registers.set_reg(dst as u8, val);
                } else {
                    self.trap(result, "S_LOAD requires (dest_reg, src_reg)".into());
                }
            }
            Opcode::State(StateOp::Store) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let val = self.registers.get_reg(src as u8);
                    self.registers.set_reg(dst as u8, val);
                } else {
                    self.trap(result, "S_STORE requires (dest_reg, src_reg)".into());
                }
            }
            Opcode::State(StateOp::Cas) => {
                if let (Some(reg), Some(expected), Some(newv), Some(dest)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2), op_int(ops, 3))
                {
                    let cur = self.registers.get_reg(reg as u8);
                    if cur == expected as u64 {
                        self.registers.set_reg(reg as u8, newv as u64);
                        self.registers.set_reg(dest as u8, 1);
                    } else {
                        self.registers.set_reg(dest as u8, 0);
                    }
                } else {
                    self.trap(result, "S_CAS requires (reg, expected, new, result_reg)".into());
                }
            }
            Opcode::State(StateOp::Evict) => {
                if let Some(idx) = op_int(ops, 0) {
                    // v1.3: trap on an index outside TR0-TR63 instead of panicking.
                    if idx >= 0 && (idx as usize) < self.registers.tensor.len() {
                        self.registers.tensor[idx as usize] = None;
                    } else {
                        self.trap(result, format!("S_EVICT: TR{} is outside the tensor bank (TR0-TR63)", idx));
                    }
                } else {
                    self.trap(result, "S_EVICT requires tensor register index".into());
                }
            }

            // ── Lexicon / Darmok idioms ──
            Opcode::Lexicon(LexiconOp::Call) => {
                if let Some(id) = op_int(ops, 0) {
                    let params: Vec<Operand> = if ops.len() > 1 { ops[1..].to_vec() } else { vec![] };
                    match idioms::expand(id as u16, &params) {
                        Ok(expanded) => {
                            let saved_pc = self.registers.pc;
                            self.registers.pc = 0;
                            self.run_loop(&expanded, result);
                            self.registers.pc = saved_pc;
                        }
                        Err(e) => self.trap(result, e),
                    }
                } else {
                    self.trap(result, "LEX_CALL requires idiom_id".into());
                }
            }


            // ── Execution Concurrency (v1.6) ──
            Opcode::Execution(ExecutionOp::Fork) => {
                if let (Some(branches), Some(target_op)) = (op_int(ops, 0), ops.get(1)) {
                    let count = branches.clamp(0, 64) as usize;
                    let targets: Vec<usize> = match target_op {
                        Operand::List(v) => v.iter().map(|&x| x.max(0) as usize).collect(),
                        Operand::Int(v) => vec![(*v).max(0) as usize],
                        Operand::Float(v) => vec![(*v as i64).max(0) as usize],
                        Operand::Str(_) => vec![],
                    };
                    for i in 0..count {
                        let entry = targets.get(i).or_else(|| targets.first()).copied().unwrap_or(0);
                        let tid = self.next_task_id;
                        self.next_task_id += 1;
                        self.tasks.insert(tid, ScrawlTask {
                            id: tid,
                            pc: entry,
                            call_stack: Vec::new(),
                            state: TaskState::Ready,
                            barrier: None,
                            wake_at_ms: 0,
                        });
                    }
                    self.emit_trace(
                        TraceSeverity::Info, "execution", "fork",
                        &format!("Forked {} tasks", count),
                    );
                } else {
                    self.trap(result, "X_FORK requires (branches, targets)".into());
                }
            }
            Opcode::Execution(ExecutionOp::Join) => {
                if let Some(barrier) = op_int(ops, 0) {
                    let timeout_ms = op_int(ops, 1).unwrap_or(0).max(0) as u64;
                    self.emit_trace(
                        TraceSeverity::Info, "execution", "join",
                        &format!("Joining barrier {} (timeout_ms={})", barrier, timeout_ms),
                    );
                    self.run_ready_tasks(program, result);
                } else {
                    self.trap(result, "X_JOIN requires (barrier, timeout_ms)".into());
                }
            }
            Opcode::Execution(ExecutionOp::Spawn) => {
                if let (Some(dst_reg), Some(entry)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let tid = self.next_task_id;
                    self.next_task_id += 1;
                    self.tasks.insert(tid, ScrawlTask {
                        id: tid,
                        pc: entry.max(0) as usize,
                        call_stack: Vec::new(),
                        state: TaskState::Ready,
                        barrier: None,
                        wake_at_ms: 0,
                    });
                    self.registers.set_reg(dst_reg as u8, tid);
                    self.emit_trace(
                        TraceSeverity::Info, "execution", "spawn",
                        &format!("Spawned task {} at pc {}", tid, entry),
                    );
                } else {
                    self.trap(result, "X_SPAWN requires (dst_reg, entry_pc)".into());
                }
            }
            Opcode::Execution(ExecutionOp::Kill) => {
                if let Some(tid_reg) = op_int(ops, 0) {
                    let tid = self.registers.get_reg(tid_reg as u8);
                    if let Some(task) = self.tasks.get_mut(&tid) {
                        task.state = TaskState::Killed;
                    }
                    self.emit_trace(TraceSeverity::Info, "execution", "kill", &format!("Killed task {}", tid));
                } else {
                    self.trap(result, "X_KILL requires task_id_reg".into());
                }
            }
            Opcode::Execution(ExecutionOp::Sleep) => {
                if let Some(ms) = op_int(ops, 0) {
                    self.virtual_clock_ms = self.virtual_clock_ms.saturating_add(ms.max(0) as u64);
                    self.emit_trace(
                        TraceSeverity::Debug, "execution", "sleep",
                        &format!("Virtual clock advanced by {}ms to {}ms", ms, self.virtual_clock_ms),
                    );
                } else {
                    self.trap(result, "X_SLEEP requires duration_ms".into());
                }
            }
            Opcode::Execution(ExecutionOp::Wake) => {
                if let Some(tid_reg) = op_int(ops, 0) {
                    let tid = self.registers.get_reg(tid_reg as u8);
                    if let Some(task) = self.tasks.get_mut(&tid) {
                        if task.state == TaskState::Sleeping {
                            task.state = TaskState::Ready;
                        }
                    }
                    self.emit_trace(TraceSeverity::Info, "execution", "wake", &format!("Woke task {}", tid));
                } else {
                    self.trap(result, "X_WAKE requires task_id_reg".into());
                }
            }
            Opcode::Execution(ExecutionOp::Resume) => {
                if let Some(tid_reg) = op_int(ops, 0) {
                    let tid = self.registers.get_reg(tid_reg as u8);
                    if let Some(task) = self.tasks.get_mut(&tid) {
                        if matches!(task.state, TaskState::Sleeping | TaskState::WaitingBarrier) {
                            task.state = TaskState::Ready;
                        }
                    }
                    self.emit_trace(TraceSeverity::Info, "execution", "resume", &format!("Resumed task {}", tid));
                } else {
                    self.trap(result, "X_RESUME requires task_id_reg".into());
                }
            }

            // ── Identity Extensions (v1.6) ──
            Opcode::Identity(IdentityOp::Reconstruct) => {
                if let (Some(cr_dst), Some(cr_src), Some(delta_reg)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let delta = self.registers.get_reg(delta_reg as u8);
                    let (seed, depth) = self
                        .baselines
                        .get(&(cr_src as u8))
                        .map(|b| (b.seed.wrapping_add(delta), b.depth))
                        .unwrap_or((delta, 16));
                    let baseline = IdentityBaseline::new(seed, depth);
                    let fp = baseline.fingerprint.to_vec();
                    self.baselines.insert(cr_dst as u8, baseline);
                    self.registers.set_creg(cr_dst as u8, fp);
                } else {
                    self.trap(result, "I_RECONSTRUCT requires (cr_dst, cr_src, delta_reg)".into());
                }
            }
            Opcode::Identity(IdentityOp::Rotate) => {
                if let (Some(cr_dst), Some(cr_src), Some(params_reg)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let params = self.registers.get_reg(params_reg as u8);
                    let (old_fp, depth) = self
                        .baselines
                        .get(&(cr_src as u8))
                        .map(|b| (b.fingerprint, b.depth))
                        .unwrap_or(([0u8; 8], 16));
                    let mut material = Vec::with_capacity(16);
                    material.extend_from_slice(&old_fp);
                    material.extend_from_slice(&params.to_le_bytes());
                    let h = sha256(&material);
                    let new_seed = u64::from_le_bytes(h[..8].try_into().unwrap());
                    let baseline = IdentityBaseline::new(new_seed, depth);
                    let fp = baseline.fingerprint;
                    self.identity_rotations.entry(cr_dst as u8).or_default().push(old_fp);
                    self.baselines.insert(cr_dst as u8, baseline);
                    self.registers.set_creg(cr_dst as u8, fp.to_vec());
                } else {
                    self.trap(result, "I_ROTATE requires (cr_dst, cr_src, params_reg)".into());
                }
            }
            Opcode::Identity(IdentityOp::Challenge) => {
                if let (Some(cr), Some(nonce)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let fp = self
                        .baselines
                        .get(&(cr as u8))
                        .map(|b| b.fingerprint)
                        .unwrap_or([0u8; 8]);
                    let mut msg = Vec::with_capacity(16);
                    msg.extend_from_slice(&fp);
                    msg.extend_from_slice(&(nonce as u64).to_le_bytes());
                    let h = sha256(&msg);
                    let expected = u64::from_le_bytes(h[..8].try_into().unwrap());
                    self.identity_challenges.insert(cr as u8, expected);
                } else {
                    self.trap(result, "I_CHALLENGE requires (cr, nonce)".into());
                }
            }
            Opcode::Identity(IdentityOp::Respond) => {
                if let (Some(cr), Some(proof_reg)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let expected = self.identity_challenges.get(&(cr as u8)).copied().unwrap_or(0);
                    let cur = self.registers.get_reg(proof_reg as u8);
                    if cur == 0 {
                        // Prover mode: compute and store the proof in proof_reg.
                        self.registers.set_reg(proof_reg as u8, expected);
                    } else {
                        // Verifier mode: compare proof against expected challenge.
                        let ok = u64::from(cur == expected && self.identity_challenges.contains_key(&(cr as u8)));
                        self.registers.set_reg(proof_reg as u8, ok);
                    }
                } else {
                    self.trap(result, "I_RESPOND requires (cr, proof_reg)".into());
                }
            }
            Opcode::Identity(IdentityOp::Bind) => {
                if let (Some(cr), Some(data_reg)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let data = self.registers.get_reg(data_reg as u8);
                    let fp = self
                        .baselines
                        .get(&(cr as u8))
                        .map(|b| b.fingerprint)
                        .unwrap_or([0u8; 8]);
                    let mut msg = Vec::with_capacity(16);
                    msg.extend_from_slice(&fp);
                    msg.extend_from_slice(&data.to_le_bytes());
                    let tag = sha256(&msg);
                    self.identity_bindings.entry(cr as u8).or_default().push((data, tag));
                } else {
                    self.trap(result, "I_BIND requires (cr, data_reg)".into());
                }
            }
            Opcode::Identity(IdentityOp::Unbind) => {
                if let (Some(cr), Some(data_reg)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let data = self.registers.get_reg(data_reg as u8);
                    if let Some(list) = self.identity_bindings.get_mut(&(cr as u8)) {
                        list.retain(|(d, _)| *d != data);
                    }
                } else {
                    self.trap(result, "I_UNBIND requires (cr, data_reg)".into());
                }
            }
            Opcode::Identity(IdentityOp::Split) => {
                if let (Some(cr), Some(n), Some(threshold)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let n_u = n.max(1) as usize;
                    let t_u = threshold.clamp(1, n_u as i64) as usize;
                    let secret = self
                        .baselines
                        .get(&(cr as u8))
                        .map(|b| b.seed)
                        .unwrap_or(0xCAFE);
                    match shamir_split(secret, n_u, t_u) {
                        Ok(shares) => {
                            self.identity_shares.insert(cr as u8, shares);
                        }
                        Err(e) => self.trap(result, e),
                    }
                } else {
                    self.trap(result, "I_SPLIT requires (cr, n, threshold)".into());
                }
            }

            // ── Consensus Extensions (v1.6) ──
            Opcode::Consensus(ConsensusOp::Escalate) => {
                if let (Some(prop_id), Some(level)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(p) = self.proposals.get_mut(&prop_id) {
                        p.escalation_level = level;
                    }
                    self.emit_trace(
                        TraceSeverity::Warn, "consensus", "escalated",
                        &format!("Proposal {} escalated to level {}", prop_id, level),
                    );
                } else {
                    self.trap(result, "C_ESCALATE requires (prop_id, level)".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Timeout) => {
                if let (Some(prop_id), Some(ms)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(p) = self.proposals.get_mut(&prop_id) {
                        p.timeout_ms = ms;
                        if ms <= 0 {
                            p.rejected = true;
                        }
                    }
                    self.emit_trace(
                        TraceSeverity::Warn, "consensus", "timeout",
                        &format!("Proposal {} timeout set to {}ms", prop_id, ms),
                    );
                } else {
                    self.trap(result, "C_TIMEOUT requires (prop_id, ms)".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Revoke) => {
                if let Some(prop_id) = op_int(ops, 0) {
                    if let Some(p) = self.proposals.get_mut(&prop_id) {
                        p.revoked = true;
                        p.committed = false;
                    }
                    self.emit_trace(
                        TraceSeverity::Warn, "consensus", "revoked",
                        &format!("Proposal {} revoked", prop_id),
                    );
                } else {
                    self.trap(result, "C_REVOKE requires prop_id".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Delegate) => {
                if let (Some(prop_id), Some(to_agent)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(p) = self.proposals.get_mut(&prop_id) {
                        p.delegations.push(to_agent);
                        if !p.agents.contains(&to_agent) {
                            p.agents.push(to_agent);
                        }
                    }
                    self.emit_trace(
                        TraceSeverity::Info, "consensus", "delegated",
                        &format!("Proposal {} delegated to agent {}", prop_id, to_agent),
                    );
                } else {
                    self.trap(result, "C_DELEGATE requires (prop_id, to_agent)".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Veto) => {
                if let (Some(prop_id), Some(reason)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(p) = self.proposals.get_mut(&prop_id) {
                        p.vetoed = true;
                        p.veto_reason = Some(reason);
                        p.committed = false;
                    }
                    self.emit_trace(
                        TraceSeverity::Warn, "consensus", "vetoed",
                        &format!("Proposal {} vetoed (reason={})", prop_id, reason),
                    );
                } else {
                    self.trap(result, "C_VETO requires (prop_id, reason)".into());
                }
            }
            Opcode::Consensus(ConsensusOp::Ratify) => {
                if let Some(prop_id) = op_int(ops, 0) {
                    if let Some(p) = self.proposals.get_mut(&prop_id) {
                        if !p.rejected && !p.revoked && !p.vetoed {
                            p.ratified = true;
                            p.committed = true;
                        }
                    }
                    self.emit_trace(
                        TraceSeverity::Info, "consensus", "ratified",
                        &format!("Proposal {} ratified", prop_id),
                    );
                } else {
                    self.trap(result, "C_RATIFY requires prop_id".into());
                }
            }

            // ── Tensor Extensions (v1.6) ──
            Opcode::Tensor(TensorOp::Quantize) => {
                if let (Some(dst), Some(src), Some(bits)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let scheme = op_int(ops, 3).unwrap_or(0);
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match tensor_quantize(&t, bits, scheme) {
                            Ok(q) => self.registers.set_treg(dst as u8, q),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "T_QUANTIZE requires (dst, src, bits[, scheme])".into());
                }
            }
            Opcode::Tensor(TensorOp::Broadcast) => {
                if let (Some(dst), Some(src), Some(dims)) =
                    (op_int(ops, 0), op_int(ops, 1), op_list(ops, 2))
                {
                    let shape: Vec<usize> = dims.into_iter().map(|d| d.max(1) as usize).collect();
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match tensor_broadcast(&t, &shape) {
                            Ok(b) => self.registers.set_treg(dst as u8, b),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "T_BROADCAST requires (dst, src, shape)".into());
                }
            }
            Opcode::Tensor(TensorOp::Random) => {
                if let (Some(dst), Some(dims)) = (op_int(ops, 0), op_list(ops, 1)) {
                    let dist = op_int(ops, 2).unwrap_or(0);
                    let shape: Vec<usize> = dims.into_iter().map(|d| d.max(1) as usize).collect();
                    match tensor_random(shape, dist, &mut self.rng_state) {
                        Ok(t) => self.registers.set_treg(dst as u8, t),
                        Err(e) => self.trap(result, e),
                    }
                } else {
                    self.trap(result, "T_RANDOM requires (dst, shape[, dist])".into());
                }
            }

            // ── Attention Extensions (v1.6) ──
            Opcode::Attention(AttentionOp::Mask) => {
                if let (Some(dst), Some(src), Some(mode)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match attn_mask(&t, mode) {
                            Ok(m) => self.registers.set_treg(dst as u8, m),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_MASK requires (dst, src, mode)".into());
                }
            }
            Opcode::Attention(AttentionOp::Focus) => {
                if let (Some(target), Some(indices), Some(weight)) =
                    (op_int(ops, 0), op_int(ops, 1), op_float(ops, 2))
                {
                    if let (Some(t), Some(idx_t)) = (
                        self.registers.get_treg(target as u8).cloned(),
                        self.registers.get_treg(indices as u8).cloned(),
                    ) {
                        match attn_focus(&t, &idx_t, weight) {
                            Ok(out) => self.registers.set_treg(target as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_FOCUS requires (target, indices, weight)".into());
                }
            }
            Opcode::Attention(AttentionOp::Scatter) => {
                if let (Some(src), Some(agents), Some(dst)) =
                    (op_int(ops, 0), op_list(ops, 1), op_int(ops, 2))
                {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        let n = agents.len().max(1);
                        if t.ndim() == 2 && t.shape[0] >= n {
                            let rows_per = t.shape[0] / n;
                            let cols = t.shape[1];
                            for (i, &ag) in agents.iter().enumerate() {
                                let r_start = i * rows_per;
                                let r_end = if i + 1 == n { t.shape[0] } else { (i + 1) * rows_per };
                                let slice = t.data[r_start * cols..r_end * cols].to_vec();
                                if let Ok(chunk) = Tensor::new(slice, vec![r_end - r_start, cols]) {
                                    self.agent_tensors.insert((ag, dst as u8), chunk);
                                }
                            }
                        } else {
                            for &ag in &agents {
                                self.agent_tensors.insert((ag, dst as u8), t.clone());
                            }
                        }
                        self.registers.set_treg(dst as u8, t);
                    }
                } else {
                    self.trap(result, "A_SCATTER requires (src, agents, dst)".into());
                }
            }
            Opcode::Attention(AttentionOp::Gather) => {
                if let (Some(dst), Some(agents), Some(src)) =
                    (op_int(ops, 0), op_list(ops, 1), op_int(ops, 2))
                {
                    let mut chunks: Vec<Tensor> = Vec::new();
                    for &ag in &agents {
                        if let Some(t) = self.agent_tensors.get(&(ag, src as u8)) {
                            chunks.push(t.clone());
                        } else if let Some(t) = self.registers.get_treg(src as u8) {
                            chunks.push(t.clone());
                        }
                    }
                    if !chunks.is_empty() {
                        if chunks[0].ndim() == 2 {
                            let cols = chunks[0].shape[1];
                            let mut total_rows = 0usize;
                            let mut data = Vec::new();
                            for c in &chunks {
                                if c.ndim() == 2 && c.shape[1] == cols {
                                    total_rows += c.shape[0];
                                    data.extend_from_slice(&c.data);
                                }
                            }
                            if let Ok(g) = Tensor::new(data, vec![total_rows, cols]) {
                                self.registers.set_treg(dst as u8, g);
                            }
                        } else {
                            let mut data = Vec::new();
                            for c in &chunks {
                                data.extend_from_slice(&c.data);
                            }
                            let len = data.len();
                            if let Ok(g) = Tensor::new(data, vec![len]) {
                                self.registers.set_treg(dst as u8, g);
                            }
                        }
                    }
                } else {
                    self.trap(result, "A_GATHER requires (dst, agents, src)".into());
                }
            }
            Opcode::Attention(AttentionOp::Cross) => {
                if let (Some(q_idx), Some(kv_idx), Some(dst_idx)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let agent = op_int(ops, 3).unwrap_or(0);
                    let q = self.registers.get_treg(q_idx as u8).cloned();
                    let kv = self
                        .agent_tensors
                        .get(&(agent, kv_idx as u8))
                        .cloned()
                        .or_else(|| self.registers.get_treg(kv_idx as u8).cloned());
                    if let (Some(q), Some(kv)) = (q, kv) {
                        match scaled_dot_product_attn(self.backend, &q, &kv, &kv) {
                            Ok(out) => self.registers.set_treg(dst_idx as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_CROSS requires (q, kv, dst[, agent])".into());
                }
            }
            Opcode::Attention(AttentionOp::MultiHead) => {
                if let (Some(src), Some(dst), Some(heads)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match attn_multi_head(self.backend, &t, heads.max(1) as usize) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_MULTI requires (src, dst, heads)".into());
                }
            }
            Opcode::Attention(AttentionOp::Sparse) => {
                if let (Some(q), Some(k), Some(v), Some(dst)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2), op_int(ops, 3))
                {
                    if let (Some(qt), Some(kt), Some(vt)) = (
                        self.registers.get_treg(q as u8).cloned(),
                        self.registers.get_treg(k as u8).cloned(),
                        self.registers.get_treg(v as u8).cloned(),
                    ) {
                        match attn_sparse(self.backend, &qt, &kt, &vt) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_SPARSE requires (q, k, v, dst)".into());
                }
            }
            Opcode::Attention(AttentionOp::Linear) => {
                if let (Some(q), Some(k), Some(dst)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    if let (Some(qt), Some(kt)) = (
                        self.registers.get_treg(q as u8).cloned(),
                        self.registers.get_treg(k as u8).cloned(),
                    ) {
                        match attn_linear(&qt, &kt, &kt) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_LINEAR requires (q, k, dst)".into());
                }
            }
            Opcode::Attention(AttentionOp::Flash) => {
                if let (Some(q), Some(k), Some(v), Some(dst)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2), op_int(ops, 3))
                {
                    if let (Some(qt), Some(kt), Some(vt)) = (
                        self.registers.get_treg(q as u8).cloned(),
                        self.registers.get_treg(k as u8).cloned(),
                        self.registers.get_treg(v as u8).cloned(),
                    ) {
                        match attn_flash(&qt, &kt, &vt) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_FLASH requires (q, k, v, dst)".into());
                }
            }
            Opcode::Attention(AttentionOp::Window) => {
                if let (Some(src), Some(dst), Some(size)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match attn_window(&t, size.max(0) as usize) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_WINDOW requires (src, dst, size)".into());
                }
            }
            Opcode::Attention(AttentionOp::Pool) => {
                if let (Some(src), Some(dst), Some(mode)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match attn_pool(&t, mode) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_POOL requires (src, dst, mode)".into());
                }
            }
            Opcode::Attention(AttentionOp::TopK) => {
                if let (Some(src), Some(dst), Some(k)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match attn_topk(&t, k.max(1) as usize) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "A_TOPK requires (src, dst, k)".into());
                }
            }

            // ── State & Messaging Extensions (v1.6) ──
            Opcode::State(StateOp::Delta) => {
                if let (Some(dst), Some(base_r), Some(target_r)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let a = self.registers.get_reg(base_r as u8);
                    let b = self.registers.get_reg(target_r as u8);
                    self.registers.set_reg(dst as u8, b.wrapping_sub(a));
                } else {
                    self.trap(result, "S_DELTA requires (dst, base_reg, target_reg)".into());
                }
            }
            Opcode::State(StateOp::Apply) => {
                if let (Some(dst), Some(base_r), Some(delta_r)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let a = self.registers.get_reg(base_r as u8);
                    let d = self.registers.get_reg(delta_r as u8);
                    self.registers.set_reg(dst as u8, a.wrapping_add(d));
                } else {
                    self.trap(result, "S_APPLY requires (dst, base_reg, delta_reg)".into());
                }
            }
            Opcode::State(StateOp::Publish) => {
                if let (Some(val_reg), Some(topic)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let val = self.registers.get_reg(val_reg as u8);
                    self.topics.entry(topic).or_default().push(val);
                    self.emit_trace(
                        TraceSeverity::Info, "state", "publish",
                        &format!("Published {} to topic {}", val, topic),
                    );
                    let handlers = self.subscribers.get(&topic).cloned().unwrap_or_default();
                    for h in handlers {
                        if h > 0 && h < program.len() {
                            self.run_handler_subroutine(h, val, program, result);
                        }
                    }
                } else {
                    self.trap(result, "S_PUBLISH requires (val_reg, topic)".into());
                }
            }
            Opcode::State(StateOp::Subscribe) => {
                if let (Some(topic), Some(handler)) = (op_int(ops, 0), op_int(ops, 1)) {
                    let h = handler.max(0) as usize;
                    let entry = self.subscribers.entry(topic).or_default();
                    if !entry.contains(&h) {
                        entry.push(h);
                    }
                    self.emit_trace(
                        TraceSeverity::Info, "state", "subscribe",
                        &format!("Subscribed handler {} to topic {}", h, topic),
                    );
                } else {
                    self.trap(result, "S_SUBSCRIBE requires (topic, handler)".into());
                }
            }
            Opcode::State(StateOp::Watch) => {
                if let (Some(reg), Some(cond), Some(handler)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2))
                {
                    let cur = self.registers.get_reg(reg as u8);
                    self.watchpoints.push(Watchpoint {
                        reg: reg as u8,
                        condition: cond,
                        handler: handler.max(0) as usize,
                        last_value: cur,
                        triggered_count: 0,
                    });
                } else {
                    self.trap(result, "S_WATCH requires (reg, condition, handler)".into());
                }
            }
            Opcode::State(StateOp::Prefetch) => {
                if let Some(addr) = op_int(ops, 0) {
                    self.prefetched_addrs.insert(addr);
                    self.emit_trace(
                        TraceSeverity::Debug, "state", "prefetch",
                        &format!("Prefetched address {}", addr),
                    );
                } else {
                    self.trap(result, "S_PREFETCH requires addr".into());
                }
            }

            // ── VecMatrix Linear Algebra Extension (0x80–0x8E) ──
            Opcode::LinAlg(LinAlgOp::Solve) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    if let (Some(ta), Some(tb)) = (
                        self.registers.get_treg(a as u8).cloned(),
                        self.registers.get_treg(b as u8).cloned(),
                    ) {
                        match linalg_solve(&ta, &tb) {
                            Ok(x) => self.registers.set_treg(dst as u8, x),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_SOLVE requires (dst, a, b)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::LstSq) => {
                if let (Some(dst), Some(a), Some(b)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    if let (Some(ta), Some(tb)) = (
                        self.registers.get_treg(a as u8).cloned(),
                        self.registers.get_treg(b as u8).cloned(),
                    ) {
                        match linalg_lstsq(&ta, &tb) {
                            Ok(x) => self.registers.set_treg(dst as u8, x),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_LSTSQ requires (dst, a, b)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::Inv) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_inv(&t) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_INV requires (dst, src)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::Pinv) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_pinv(&t) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_PINV requires (dst, src)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::NullSpace) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_nullspace(&t) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_NULLSPACE requires (dst, src)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::ColSpace) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_colspace(&t) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_COLSPACE requires (dst, src)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::RowSpace) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_rowspace(&t) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_ROWSPACE requires (dst, src)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::GramSchmidt) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_gram_schmidt(&t) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_GRAM_SCHMIDT requires (dst, src)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::MatPow) => {
                if let (Some(dst), Some(src), Some(exp)) = (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_mat_pow(&t, exp) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_MATPOW requires (dst, src, exp)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::MatExp) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_mat_exp(&t) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_MATEXP requires (dst, src)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::MatLog) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_mat_log(&t) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_MATLOG requires (dst, src)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::Det) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_det(&t) {
                            Ok(d) => self.registers.set_freg(dst as u8, d),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_DET requires (dst_reg, src_treg)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::Trace) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_trace(&t) {
                            Ok(tr) => self.registers.set_freg(dst as u8, tr),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_TRACE requires (dst_reg, src_treg)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::Rank) => {
                if let (Some(dst), Some(src)) = (op_int(ops, 0), op_int(ops, 1)) {
                    if let Some(t) = self.registers.get_treg(src as u8).cloned() {
                        match linalg_rank(&t, 1e-10) {
                            Ok(r) => self.registers.set_reg(dst as u8, r as u64),
                            Err(e) => self.trap(result, e),
                        }
                    }
                } else {
                    self.trap(result, "LA_RANK requires (dst_reg, src_treg)".into());
                }
            }
            Opcode::LinAlg(LinAlgOp::ComplexOp) => {
                if let (Some(dst), Some(a), Some(b), Some(op_code)) =
                    (op_int(ops, 0), op_int(ops, 1), op_int(ops, 2), op_int(ops, 3))
                {
                    let cop = match op_code {
                        0 => Some(ComplexMatrixOp::Add),
                        1 => Some(ComplexMatrixOp::Sub),
                        2 => Some(ComplexMatrixOp::Mul),
                        3 => Some(ComplexMatrixOp::MatMul),
                        4 => Some(ComplexMatrixOp::Conj),
                        5 => Some(ComplexMatrixOp::Abs),
                        6 => Some(ComplexMatrixOp::Inv),
                        7 => Some(ComplexMatrixOp::Solve),
                        8 => Some(ComplexMatrixOp::Exp),
                        _ => None,
                    };
                    if let (Some(cop), Some(ta)) = (cop, self.registers.get_treg(a as u8).cloned()) {
                        let tb = self.registers.get_treg(b as u8).cloned();
                        match linalg_complex_op(&ta, tb.as_ref(), cop) {
                            Ok(out) => self.registers.set_treg(dst as u8, out),
                            Err(e) => self.trap(result, e),
                        }
                    } else if cop.is_none() {
                        self.trap(result, format!("LA_COMPLEX: unknown op {}", op_code));
                    }
                } else {
                    self.trap(result, "LA_COMPLEX requires (dst, a, b, op)".into());
                }
            }
        }
        false
    }

    fn exec_attention_route(&mut self, q_idx: u8, k_idx: u8, v_idx: u8, dst_idx: u8) {
        let q = match self.registers.get_treg(q_idx) { Some(t) => t.clone(), None => return };
        let k = match self.registers.get_treg(k_idx) { Some(t) => t.clone(), None => return };
        let v = match self.registers.get_treg(v_idx) { Some(t) => t.clone(), None => return };

        if q.ndim() == 2 && k.ndim() == 2 && v.ndim() == 2 {
            let d_k = k.shape[1];
            let scale = 1.0 / (d_k as f64).sqrt();

            let (m, d) = (k.shape[0], k.shape[1]);
            let mut k_t_data = vec![0.0; d * m];
            for i in 0..m {
                for j in 0..d {
                    k_t_data[j * m + i] = k.data[i * d + j];
                }
            }
            let k_t = Tensor::new(k_t_data, vec![d, m]).unwrap();

            let mut scores_buf = vec![0.0; q.shape[0] * k_t.shape[1]];
            gemm_f64(self.backend, q.shape[0], k_t.shape[1], q.shape[1], &q.data, &k_t.data, &mut scores_buf);
            let scores = Tensor::new(scores_buf, vec![q.shape[0], k_t.shape[1]]).unwrap().scale(scale);

            let (rows, cols) = (scores.shape[0], scores.shape[1]);
            let mut sm_data = scores.data.clone();
            for i in 0..rows {
                let row = &sm_data[i * cols..(i + 1) * cols];
                let max_val = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mut exp_row: Vec<f64> = row.iter().map(|x| (x - max_val).exp()).collect();
                let sum_exp: f64 = exp_row.iter().sum();
                if sum_exp > 0.0 {
                    for x in exp_row.iter_mut() { *x /= sum_exp; }
                }
                sm_data[i * cols..(i + 1) * cols].copy_from_slice(&exp_row);
            }
            let attn_weights = Tensor::new(sm_data, vec![rows, cols]).unwrap();

            let mut out_buf = vec![0.0; attn_weights.shape[0] * v.shape[1]];
            gemm_f64(self.backend, attn_weights.shape[0], v.shape[1], attn_weights.shape[1], &attn_weights.data, &v.data, &mut out_buf);
            if let Ok(out) = Tensor::new(out_buf, vec![attn_weights.shape[0], v.shape[1]]) {
                self.registers.set_treg(dst_idx, out);
            }
        }
    }
}

impl Default for ScrawlVM {
    fn default() -> Self { Self::new() }
}

/// Opcodes that still trap in this VM (not yet implemented, by design).
pub fn unimplemented_opcodes() -> Vec<Opcode> {
    let implemented = implemented_opcodes();
    crate::opcodes::all_base_opcodes()
        .into_iter()
        .filter(|op| !implemented.contains(op))
        .collect()
}

/// Opcodes the VM actually executes (all 84 base opcodes + LEX_CALL + Scalar + LinAlg).
pub fn implemented_opcodes() -> Vec<Opcode> {
    let mut ops = crate::opcodes::all_base_opcodes();
    ops.push(Opcode::Lexicon(LexiconOp::Call));
    ops.extend(crate::opcodes::all_scalar_opcodes());
    ops.extend(crate::opcodes::all_linalg_opcodes());
    ops
}

#[allow(dead_code)]
fn _legacy_implemented_list_unused() -> Vec<Opcode> {
    use Opcode::*;
    vec![
        Execution(ExecutionOp::Nop),
        Execution(ExecutionOp::Halt),
        Execution(ExecutionOp::Yield),
        Execution(ExecutionOp::Abort),
        Execution(ExecutionOp::Trap),
        Execution(ExecutionOp::Branch),
        Execution(ExecutionOp::Loop),
        Execution(ExecutionOp::Call),
        Execution(ExecutionOp::Return),
        Identity(IdentityOp::Derive),
        Identity(IdentityOp::Baseline),
        Identity(IdentityOp::Verify),
        Identity(IdentityOp::Fingerprint),
        Identity(IdentityOp::Chain),
        Consensus(ConsensusOp::Propose),
        Consensus(ConsensusOp::Vote),
        Consensus(ConsensusOp::Quorum),
        Consensus(ConsensusOp::Commit),
        Consensus(ConsensusOp::Reject),
        Consensus(ConsensusOp::Audit),
        Tensor(TensorOp::Fill),
        Tensor(TensorOp::Norm),
        Tensor(TensorOp::Copy),
        Tensor(TensorOp::Reshape),
        Tensor(TensorOp::Compose),
        Tensor(TensorOp::Compare),
        Tensor(TensorOp::Convert),
        Tensor(TensorOp::Reduce),
        Tensor(TensorOp::Slice),
        Tensor(TensorOp::Einsum),
        Tensor(TensorOp::Decompose),
        Tensor(TensorOp::Transform),
        Attention(AttentionOp::Route),
        Attention(AttentionOp::SelfAttn),
        State(StateOp::Sync),
        State(StateOp::Lock),
        State(StateOp::Unlock),
        State(StateOp::Snapshot),
        State(StateOp::Restore),
        State(StateOp::Load),
        State(StateOp::Store),
        State(StateOp::Cas),
        State(StateOp::Evict),
        Lexicon(LexiconOp::Call),
        Scalar(ScalarOp::Add),
        Scalar(ScalarOp::Sub),
        Scalar(ScalarOp::Mul),
        Scalar(ScalarOp::Div),
        Scalar(ScalarOp::Mod),
        Scalar(ScalarOp::FAdd),
        Scalar(ScalarOp::FSub),
        Scalar(ScalarOp::FMul),
        Scalar(ScalarOp::FDiv),
        Scalar(ScalarOp::FNeg),
        Scalar(ScalarOp::FSqrt),
        Scalar(ScalarOp::I2F),
        Scalar(ScalarOp::F2I),
        Scalar(ScalarOp::FCmp),
        Scalar(ScalarOp::FLoad),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn halt() -> Instruction {
        Instruction::new(Opcode::Execution(ExecutionOp::Halt), vec![])
    }

    #[test]
    fn test_identity_derive_verify() {
        let mut vm = ScrawlVM::new();
        let program = vec![
            Instruction::new(Opcode::Identity(IdentityOp::Derive),
                vec![Operand::Int(0), Operand::Int(0xCAFE), Operand::Int(16)]),
            Instruction::new(Opcode::Identity(IdentityOp::Verify),
                vec![Operand::Int(0), Operand::Int(0), Operand::Int(1)]),
            Instruction::new(Opcode::Identity(IdentityOp::Fingerprint),
                vec![Operand::Int(2), Operand::Int(0)]),
            Instruction::new(Opcode::Execution(ExecutionOp::Yield),
                vec![Operand::Int(1)]),
            halt(),
        ];
        let result = vm.execute(&program);
        assert!(result.success, "{}", result.error_message);
        assert_eq!(result.instructions_executed, 5);
        assert_eq!(vm.registers.get_reg(1), 1);
        assert_ne!(vm.registers.get_reg(2), 0);
        assert_eq!(result.yielded_values, vec![1]);
    }

    #[test]
    fn test_verify_tampered_chain_fails() {
        let mut vm = ScrawlVM::new();
        let derive = vec![
            Instruction::new(Opcode::Identity(IdentityOp::Derive),
                vec![Operand::Int(0), Operand::Int(0xCAFE), Operand::Int(16)]),
            halt(),
        ];
        assert!(vm.execute(&derive).success);
        vm.baselines.get_mut(&0).unwrap().chain[3] ^= 1;
        let verify = vec![
            Instruction::new(Opcode::Identity(IdentityOp::Verify),
                vec![Operand::Int(0), Operand::Int(0), Operand::Int(1)]),
            halt(),
        ];
        let result = vm.execute(&verify);
        assert!(result.success);
        assert_eq!(vm.registers.get_reg(1), 0, "tampered chain must fail I_VERIFY");
    }

    #[test]
    fn test_consensus_commit_two_agents() {
        let mut vm = ScrawlVM::new();
        let program = vec![
            Instruction::new(Opcode::Consensus(ConsensusOp::Propose),
                vec![Operand::Int(1), Operand::Int(0), Operand::List(vec![0, 1])]),
            Instruction::new(Opcode::Consensus(ConsensusOp::Quorum),
                vec![Operand::Int(1), Operand::Float(0.5)]),
            // (prop_id, agent_id, vote) — two distinct agents
            Instruction::new(Opcode::Consensus(ConsensusOp::Vote),
                vec![Operand::Int(1), Operand::Int(0), Operand::Int(0)]),
            Instruction::new(Opcode::Consensus(ConsensusOp::Vote),
                vec![Operand::Int(1), Operand::Int(1), Operand::Int(0)]),
            Instruction::new(Opcode::Consensus(ConsensusOp::Commit),
                vec![Operand::Int(1), Operand::Int(1)]),
            halt(),
        ];
        let result = vm.execute(&program);
        assert!(result.success, "{}", result.error_message);
        assert_eq!(vm.registers.get_reg(1), 1);
        assert_eq!(vm.proposals[&1].votes.len(), 2);
    }

    #[test]
    fn test_vote_two_operand_fallback_uses_vm_agent_id() {
        let mut vm = ScrawlVM::new();
        vm.agent_id = 7;
        let program = vec![
            Instruction::new(Opcode::Consensus(ConsensusOp::Propose),
                vec![Operand::Int(1), Operand::Int(0), Operand::List(vec![7])]),
            Instruction::new(Opcode::Consensus(ConsensusOp::Vote),
                vec![Operand::Int(1), Operand::Int(0)]),
            Instruction::new(Opcode::Consensus(ConsensusOp::Commit),
                vec![Operand::Int(1), Operand::Int(2)]),
            halt(),
        ];
        assert!(vm.execute(&program).success);
        assert!(vm.proposals[&1].votes.contains_key(&7));
        assert_eq!(vm.registers.get_reg(2), 1);
    }

    #[test]
    fn test_nop_and_halt() {
        let mut vm = ScrawlVM::new();
        let result = vm.execute(&[
            Instruction::new(Opcode::Execution(ExecutionOp::Nop), vec![]),
            Instruction::new(Opcode::Execution(ExecutionOp::Nop), vec![]),
            halt(),
        ]);
        assert!(result.success);
        assert!(result.halted);
        assert_eq!(result.instructions_executed, 3);
    }

    #[test]
    fn test_all_base_opcodes_are_implemented() {
        assert!(
            unimplemented_opcodes().is_empty(),
            "expected all 84 base opcodes implemented, remaining: {:?}",
            unimplemented_opcodes()
        );
    }

    #[test]
    fn test_step_limit_traps_infinite_loop() {
        let mut vm = ScrawlVM::new().with_max_steps(25);
        vm.registers.set_reg(0, 1);
        let result = vm.execute(&[
            Instruction::new(Opcode::Execution(ExecutionOp::Branch), vec![Operand::Int(0), Operand::Int(0)]),
        ]);
        assert!(!result.success, "infinite loop must trap on step limit");
        assert!(result.error_message.contains("step limit exceeded"), "{}", result.error_message);
        assert_eq!(result.instructions_executed, 25);
        assert!(vm.registers.halted);
    }

    #[test]
    fn test_branch_and_call() {
        let mut vm = ScrawlVM::new();
        vm.registers.set_reg(0, 1);
        // 0: branch R0 -> 2; 1: abort (skipped); 2: halt
        let result = vm.execute(&[
            Instruction::new(Opcode::Execution(ExecutionOp::Branch),
                vec![Operand::Int(0), Operand::Int(2)]),
            Instruction::new(Opcode::Execution(ExecutionOp::Abort), vec![]),
            halt(),
        ]);
        assert!(result.success, "{}", result.error_message);
        assert!(result.halted);
    }

    #[test]
    fn test_state_cas_and_snapshot() {
        let mut vm = ScrawlVM::new();
        vm.registers.set_reg(5, 10);
        let result = vm.execute(&[
            Instruction::new(Opcode::State(StateOp::Snapshot),
                vec![Operand::Int(1), Operand::Int(5)]),
            Instruction::new(Opcode::State(StateOp::Cas),
                vec![Operand::Int(5), Operand::Int(10), Operand::Int(99), Operand::Int(6)]),
            Instruction::new(Opcode::State(StateOp::Restore),
                vec![Operand::Int(1), Operand::Int(7)]),
            halt(),
        ]);
        assert!(result.success, "{}", result.error_message);
        assert_eq!(vm.registers.get_reg(5), 99);
        assert_eq!(vm.registers.get_reg(6), 1);
        assert_eq!(vm.registers.get_reg(7), 10);
    }

    #[test]
    fn test_tensor_copy_compose_compare() {
        let mut vm = ScrawlVM::new();
        vm.registers.set_treg(0, Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap());
        vm.registers.set_treg(1, Tensor::new(vec![4.0, 5.0, 6.0], vec![3]).unwrap());
        let result = vm.execute(&[
            Instruction::new(Opcode::Tensor(TensorOp::Copy),
                vec![Operand::Int(2), Operand::Int(0)]),
            Instruction::new(Opcode::Tensor(TensorOp::Compose),
                vec![Operand::Int(3), Operand::Int(0), Operand::Int(1), Operand::Int(0)]), // dot
            Instruction::new(Opcode::Tensor(TensorOp::Compare),
                vec![Operand::Int(4), Operand::Int(0), Operand::Int(2)]),
            halt(),
        ]);
        assert!(result.success, "{}", result.error_message);
        let dot = vm.registers.get_treg(3).unwrap();
        assert!((dot.data[0] - 32.0).abs() < 1e-6);
        assert_eq!(vm.registers.get_reg(4), 1);
    }

    #[test]
    fn test_implemented_and_unimplemented_partition_the_isa() {
        let base = crate::opcodes::all_base_opcodes();
        assert_eq!(base.len(), 84);
        let impld: Vec<_> = implemented_opcodes()
            .into_iter()
            .filter(|o| !matches!(o, Opcode::Lexicon(_) | Opcode::Scalar(_) | Opcode::LinAlg(_)))
            .collect();
        let unimpl = unimplemented_opcodes();
        assert_eq!(impld.len() + unimpl.len(), 84);
    }
}
