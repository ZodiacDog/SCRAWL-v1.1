//! SCRAWL v1.6 Standard Host Interface
//!
//! One uniform way for Rust (and matching Python) hosts to load a SCRAWL
//! program (from ROSETTA text, higher-level ROSETTA, plain SYNAPSE bytes, or
//! HMAC-SHA256 signed SYNAPSE bytes), pass scalar & tensor inputs, run it with
//! a step limit, and read structured results and errors.
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot)

use std::collections::HashMap;

use crate::backend::MathBackend;
use crate::registers::Tensor;
use crate::rosetta::{self, Note};
use crate::rosetta_hl;
use crate::synapse::{Instruction, SynapseDecoder};
use crate::vm::ScrawlVM;

/// A compiled or decoded SCRAWL program ready for host execution.
#[derive(Debug, Clone)]
pub struct HostProgram {
    pub instructions: Vec<Instruction>,
    pub notes: Vec<Note>,
    pub signed_key_id: Option<u64>,
}

/// Structured inputs and execution policy for a host run.
#[derive(Debug, Clone, Default)]
pub struct HostInputs {
    pub ints: HashMap<u8, i64>,
    pub floats: HashMap<u8, f64>,
    pub tensors: HashMap<u8, Tensor>,
    pub max_steps: Option<u64>,
    pub backend: Option<MathBackend>,
    pub rng_seed: Option<u64>,
    pub agent_id: Option<u32>,
}

impl HostInputs {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_int(mut self, reg: u8, value: i64) -> Self {
        self.ints.insert(reg, value);
        self
    }

    pub fn with_float(mut self, reg: u8, value: f64) -> Self {
        self.floats.insert(reg, value);
        self
    }

    pub fn with_tensor(mut self, treg: u8, tensor: Tensor) -> Self {
        self.tensors.insert(treg, tensor);
        self
    }

    pub fn with_max_steps(mut self, max_steps: u64) -> Self {
        self.max_steps = Some(max_steps);
        self
    }

    pub fn with_backend(mut self, backend: MathBackend) -> Self {
        self.backend = Some(backend);
        self
    }

    pub fn with_rng_seed(mut self, seed: u64) -> Self {
        self.rng_seed = Some(seed);
        self
    }
}

/// Structured output returned by `ScrawlHost::run`.
#[derive(Debug, Clone)]
pub struct HostOutput {
    pub success: bool,
    pub halted: bool,
    pub error: Option<String>,
    pub steps: u64,
    pub yielded: Vec<u64>,
    pub registers: HashMap<u8, u64>,
    pub float_registers: HashMap<u8, f64>,
    pub tensors: HashMap<u8, Tensor>,
    pub topics: HashMap<i64, Vec<u64>>,
    pub trace_count: usize,
}

/// Standard SCRAWL host runtime facade.
pub struct ScrawlHost {
    pub default_max_steps: u64,
    pub default_backend: MathBackend,
}

impl ScrawlHost {
    pub fn new() -> Self {
        Self {
            default_max_steps: 1_000_000,
            default_backend: MathBackend::from_env().unwrap_or_else(MathBackend::default_best),
        }
    }

    pub fn load_rosetta(&self, source: &str) -> Result<HostProgram, String> {
        let prog = rosetta::compile_program(source).map_err(|e| e.to_string())?;
        Ok(HostProgram {
            instructions: prog.instructions,
            notes: prog.notes,
            signed_key_id: None,
        })
    }

    pub fn load_rosetta_with_modules(
        &self,
        source: &str,
        modules: &HashMap<String, String>,
    ) -> Result<HostProgram, String> {
        let canonical = if rosetta_hl::is_hl_source(source) {
            rosetta_hl::lower_hl(source, modules, None).map_err(|e| e.to_string())?
        } else {
            source.to_string()
        };
        let prog = rosetta::compile_program(&canonical).map_err(|e| e.to_string())?;
        Ok(HostProgram {
            instructions: prog.instructions,
            notes: prog.notes,
            signed_key_id: None,
        })
    }

    pub fn load_synapse(&self, frame: &[u8]) -> Result<HostProgram, String> {
        let instructions = SynapseDecoder::new().decode_frame(frame)?;
        Ok(HostProgram {
            instructions,
            notes: Vec::new(),
            signed_key_id: None,
        })
    }

    pub fn load_signed_synapse(&self, frame: &[u8], key: &[u8]) -> Result<HostProgram, String> {
        let (instructions, key_id) = SynapseDecoder::new().decode_verified_frame(frame, key)?;
        Ok(HostProgram {
            instructions,
            notes: Vec::new(),
            signed_key_id: Some(key_id),
        })
    }

    pub fn run(&self, program: &HostProgram, inputs: &HostInputs) -> HostOutput {
        let mut vm = ScrawlVM::new()
            .with_backend(inputs.backend.unwrap_or(self.default_backend))
            .with_max_steps(inputs.max_steps.unwrap_or(self.default_max_steps));
        if let Some(seed) = inputs.rng_seed {
            vm.set_rng_seed(seed);
        }
        if let Some(aid) = inputs.agent_id {
            vm.agent_id = aid;
        }
        for (&r, &v) in &inputs.ints {
            vm.registers.set_reg(r, v as u64);
        }
        for (&r, &v) in &inputs.floats {
            vm.registers.set_freg(r, v);
        }
        for (&tr, t) in &inputs.tensors {
            vm.registers.set_treg(tr, t.clone());
        }

        let res = vm.execute(&program.instructions);

        let mut registers = HashMap::new();
        let mut float_registers = HashMap::new();
        for r in 0u8..32 {
            let v = vm.registers.get_reg(r);
            if v != 0 {
                registers.insert(r, v);
                float_registers.insert(r, f64::from_bits(v));
            }
        }
        let mut tensors = HashMap::new();
        for tr in 0u8..64 {
            if let Some(t) = vm.registers.get_treg(tr) {
                tensors.insert(tr, t.clone());
            }
        }

        HostOutput {
            success: res.success,
            halted: res.halted,
            error: if res.success { None } else { Some(res.error_message) },
            steps: res.instructions_executed,
            yielded: res.yielded_values,
            registers,
            float_registers,
            tensors,
            topics: vm.topics,
            trace_count: res.trace_events.len(),
        }
    }
}

impl Default for ScrawlHost {
    fn default() -> Self {
        Self::new()
    }
}
