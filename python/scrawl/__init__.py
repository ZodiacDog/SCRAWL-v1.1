"""SCRAWL v1.6 — Structured Compressed Runtime for Agent-to-Agent Workload Language."""

from .host import HostInputs, HostOutput, HostProgram, ScrawlHost
from .identity import IdentityBaseline, shamir_reconstruct, shamir_split
from .opcodes import (
    ALL_BASE_OPCODES,
    ALL_LINALG_OPCODES,
    ALL_SCALAR_OPCODES,
    AttentionOp,
    ComplexMatrixOp,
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
from .rosetta import ROSETTA_VERSION, compile_program, decompile_frame, encode, lower_hl
from .synapse import (
    SYNAPSE_FLAG_LEXICON,
    SYNAPSE_FLAG_SIGNED,
    Instruction,
    Operand,
    SynapseDecoder,
    SynapseEncoder,
    is_signed_frame,
)
from .vm import ExecutionResult, ScrawlVM, implemented_opcodes

__version__ = "1.6.0"
__all__ = [
    "__version__",
    "ROSETTA_VERSION",
    "ScrawlHost",
    "HostProgram",
    "HostInputs",
    "HostOutput",
    "ScrawlVM",
    "ExecutionResult",
    "Tensor",
    "DType",
    "RegisterFile",
    "Instruction",
    "Operand",
    "SynapseEncoder",
    "SynapseDecoder",
    "is_signed_frame",
    "SYNAPSE_FLAG_LEXICON",
    "SYNAPSE_FLAG_SIGNED",
    "IdentityBaseline",
    "shamir_split",
    "shamir_reconstruct",
    "compile_program",
    "decompile_frame",
    "encode",
    "lower_hl",
    "implemented_opcodes",
    "ALL_BASE_OPCODES",
    "ALL_SCALAR_OPCODES",
    "ALL_LINALG_OPCODES",
    "TensorOp",
    "AttentionOp",
    "ExecutionOp",
    "StateOp",
    "ConsensusOp",
    "IdentityOp",
    "LexiconOp",
    "ScalarOp",
    "LinAlgOp",
    "ComplexMatrixOp",
]
