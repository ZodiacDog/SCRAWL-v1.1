"""SCRAWL v1.6 Standard Python Host Interface (matches Rust src/host.rs)."""

from dataclasses import dataclass, field
from typing import Optional

from .registers import Tensor
from .rosetta import compile_program
from .synapse import Instruction, SynapseDecoder
from .vm import ScrawlVM


@dataclass
class HostProgram:
    instructions: list[Instruction]
    signed_key_id: Optional[int] = None


@dataclass
class HostInputs:
    ints: dict[int, int] = field(default_factory=dict)
    floats: dict[int, float] = field(default_factory=dict)
    tensors: dict[int, Tensor] = field(default_factory=dict)
    max_steps: Optional[int] = None
    rng_seed: Optional[int] = None
    agent_id: Optional[int] = None


@dataclass
class HostOutput:
    success: bool
    halted: bool
    error: Optional[str]
    steps: int
    yielded: list[int]
    registers: dict[int, int]
    float_registers: dict[int, float]
    tensors: dict[int, Tensor]
    topics: dict[int, list[int]]


class ScrawlHost:
    def __init__(self, default_max_steps: int = 1_000_000) -> None:
        self.default_max_steps = default_max_steps

    def load_rosetta(
        self, source: str, modules: Optional[dict[str, str]] = None
    ) -> HostProgram:
        return HostProgram(instructions=compile_program(source, modules=modules))

    def load_synapse(self, frame: bytes) -> HostProgram:
        return HostProgram(instructions=SynapseDecoder().decode_frame(frame))

    def load_signed_synapse(self, frame: bytes, key: bytes) -> HostProgram:
        insts, key_id = SynapseDecoder().decode_verified_frame(frame, key)
        return HostProgram(instructions=insts, signed_key_id=key_id)

    def run(self, program: HostProgram, inputs: Optional[HostInputs] = None) -> HostOutput:
        inp = inputs or HostInputs()
        vm = ScrawlVM(max_instructions=inp.max_steps or self.default_max_steps)
        if inp.rng_seed is not None:
            vm.set_rng_seed(inp.rng_seed)
        if inp.agent_id is not None:
            vm.agent_id = inp.agent_id
        for r, v in inp.ints.items():
            vm.registers.set_reg(r, v)
        for r, v in inp.floats.items():
            vm.registers.set_freg(r, v)
        for tr, t in inp.tensors.items():
            vm.registers.set_treg(tr, t.clone())

        res = vm.execute(program.instructions)
        regs = {r: vm.registers.get_reg(r) for r in range(32) if vm.registers.get_reg(r) != 0}
        fregs = {r: vm.registers.get_freg(r) for r in regs}
        tensors = {tr: t.clone() for tr in range(64) if (t := vm.registers.get_treg(tr)) is not None}

        return HostOutput(
            success=res.success,
            halted=res.halted,
            error=None if res.success else res.error_message,
            steps=res.instructions_executed,
            yielded=list(res.yielded_values),
            registers=regs,
            float_registers=fregs,
            tensors=tensors,
            topics={k: list(v) for k, v in vm.topics.items()},
        )
