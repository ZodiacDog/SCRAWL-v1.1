"""SCRAWL v1.6 Instruction Set Architecture (Python implementation).

84 base opcodes across 6 domains (0x00-0x5B), LEX_CALL (0x60),
ScalarOp (0x70-0x7E), and VecMatrix LinAlgOp (0x80-0x8E).

ML Innovations Research Lab · Michael L. McKnight (ML) · 2026
Contributor: Korg (AI assistant, Grok Bot)
"""

from enum import IntEnum


class TensorOp(IntEnum):
    COMPOSE = 0x00
    DECOMPOSE = 0x01
    TRANSFORM = 0x02
    RESHAPE = 0x03
    SLICE = 0x04
    REDUCE = 0x05
    QUANTIZE = 0x06
    BROADCAST = 0x07
    FILL = 0x08
    COPY = 0x09
    COMPARE = 0x0A
    CONVERT = 0x0B
    NORM = 0x0C
    RANDOM = 0x0D
    EINSUM = 0x0E


class AttentionOp(IntEnum):
    ROUTE = 0x10
    MASK = 0x11
    FOCUS = 0x12
    SCATTER = 0x13
    GATHER = 0x14
    CROSS = 0x15
    SELF_ATTN = 0x16
    MULTI_HEAD = 0x17
    SPARSE = 0x18
    LINEAR = 0x19
    FLASH = 0x1A
    WINDOW = 0x1B
    POOL = 0x1C
    TOPK = 0x1D


class ExecutionOp(IntEnum):
    NOP = 0x20
    HALT = 0x21
    YIELD = 0x22
    ABORT = 0x23
    BRANCH = 0x24
    LOOP = 0x25
    CALL = 0x26
    RETURN = 0x27
    FORK = 0x28
    JOIN = 0x29
    TRAP = 0x2A
    RESUME = 0x2B
    SPAWN = 0x2C
    KILL = 0x2D
    SLEEP = 0x2E
    WAKE = 0x2F


class StateOp(IntEnum):
    SYNC = 0x30
    LOCK = 0x31
    UNLOCK = 0x32
    DELTA = 0x33
    APPLY = 0x34
    SNAPSHOT = 0x35
    RESTORE = 0x36
    PUBLISH = 0x37
    SUBSCRIBE = 0x38
    WATCH = 0x39
    CAS = 0x3A
    LOAD = 0x3B
    STORE = 0x3C
    EVICT = 0x3D
    PREFETCH = 0x3E


class ConsensusOp(IntEnum):
    PROPOSE = 0x40
    VOTE = 0x41
    COMMIT = 0x42
    REJECT = 0x43
    QUORUM = 0x44
    ESCALATE = 0x45
    TIMEOUT = 0x46
    REVOKE = 0x47
    DELEGATE = 0x48
    AUDIT = 0x49
    VETO = 0x4A
    RATIFY = 0x4B


class IdentityOp(IntEnum):
    DERIVE = 0x50
    VERIFY = 0x51
    BASELINE = 0x52
    RECONSTRUCT = 0x53
    ROTATE = 0x54
    CHALLENGE = 0x55
    RESPOND = 0x56
    BIND = 0x57
    UNBIND = 0x58
    FINGERPRINT = 0x59
    CHAIN = 0x5A
    SPLIT = 0x5B


class LexiconOp(IntEnum):
    CALL = 0x60


class ScalarOp(IntEnum):
    ADD = 0x70
    SUB = 0x71
    MUL = 0x72
    DIV = 0x73
    MOD = 0x74
    FADD = 0x75
    FSUB = 0x76
    FMUL = 0x77
    FDIV = 0x78
    FNEG = 0x79
    FSQRT = 0x7A
    I2F = 0x7B
    F2I = 0x7C
    FCMP = 0x7D
    FLOAD = 0x7E


class LinAlgOp(IntEnum):
    SOLVE = 0x80
    LSTSQ = 0x81
    INV = 0x82
    PINV = 0x83
    NULLSPACE = 0x84
    COLSPACE = 0x85
    ROWSPACE = 0x86
    GRAM_SCHMIDT = 0x87
    MATPOW = 0x88
    MATEXP = 0x89
    MATLOG = 0x8A
    DET = 0x8B
    TRACE = 0x8C
    RANK = 0x8D
    COMPLEX = 0x8E


class ComplexMatrixOp(IntEnum):
    ADD = 0
    SUB = 1
    MUL = 2
    MATMUL = 3
    CONJ = 4
    ABS = 5
    INV = 6
    SOLVE = 7
    EXP = 8


OPCODE_MNEMONICS: dict[int, str] = {
    0x00: "T_COMPOSE", 0x01: "T_DECOMPOSE", 0x02: "T_TRANSFORM", 0x03: "T_RESHAPE",
    0x04: "T_SLICE", 0x05: "T_REDUCE", 0x06: "T_QUANTIZE", 0x07: "T_BROADCAST",
    0x08: "T_FILL", 0x09: "T_COPY", 0x0A: "T_COMPARE", 0x0B: "T_CONVERT",
    0x0C: "T_NORM", 0x0D: "T_RANDOM", 0x0E: "T_EINSUM",
    0x10: "A_ROUTE", 0x11: "A_MASK", 0x12: "A_FOCUS", 0x13: "A_SCATTER",
    0x14: "A_GATHER", 0x15: "A_CROSS", 0x16: "A_SELF", 0x17: "A_MULTI",
    0x18: "A_SPARSE", 0x19: "A_LINEAR", 0x1A: "A_FLASH", 0x1B: "A_WINDOW",
    0x1C: "A_POOL", 0x1D: "A_TOPK",
    0x20: "X_NOP", 0x21: "X_HALT", 0x22: "X_YIELD", 0x23: "X_ABORT",
    0x24: "X_BRANCH", 0x25: "X_LOOP", 0x26: "X_CALL", 0x27: "X_RETURN",
    0x28: "X_FORK", 0x29: "X_JOIN", 0x2A: "X_TRAP", 0x2B: "X_RESUME",
    0x2C: "X_SPAWN", 0x2D: "X_KILL", 0x2E: "X_SLEEP", 0x2F: "X_WAKE",
    0x30: "S_SYNC", 0x31: "S_LOCK", 0x32: "S_UNLOCK", 0x33: "S_DELTA",
    0x34: "S_APPLY", 0x35: "S_SNAPSHOT", 0x36: "S_RESTORE", 0x37: "S_PUBLISH",
    0x38: "S_SUBSCRIBE", 0x39: "S_WATCH", 0x3A: "S_CAS", 0x3B: "S_LOAD",
    0x3C: "S_STORE", 0x3D: "S_EVICT", 0x3E: "S_PREFETCH",
    0x40: "C_PROPOSE", 0x41: "C_VOTE", 0x42: "C_COMMIT", 0x43: "C_REJECT",
    0x44: "C_QUORUM", 0x45: "C_ESCALATE", 0x46: "C_TIMEOUT", 0x47: "C_REVOKE",
    0x48: "C_DELEGATE", 0x49: "C_AUDIT", 0x4A: "C_VETO", 0x4B: "C_RATIFY",
    0x50: "I_DERIVE", 0x51: "I_VERIFY", 0x52: "I_BASELINE", 0x53: "I_RECONSTRUCT",
    0x54: "I_ROTATE", 0x55: "I_CHALLENGE", 0x56: "I_RESPOND", 0x57: "I_BIND",
    0x58: "I_UNBIND", 0x59: "I_FINGERPRINT", 0x5A: "I_CHAIN", 0x5B: "I_SPLIT",
    0x60: "LEX_CALL",
    0x70: "ADD", 0x71: "SUB", 0x72: "MUL", 0x73: "DIV", 0x74: "MOD",
    0x75: "FADD", 0x76: "FSUB", 0x77: "FMUL", 0x78: "FDIV", 0x79: "FNEG",
    0x7A: "FSQRT", 0x7B: "I2F", 0x7C: "F2I", 0x7D: "FCMP", 0x7E: "FLOAD",
    0x80: "LA_SOLVE", 0x81: "LA_LSTSQ", 0x82: "LA_INV", 0x83: "LA_PINV",
    0x84: "LA_NULLSPACE", 0x85: "LA_COLSPACE", 0x86: "LA_ROWSPACE",
    0x87: "LA_GRAM_SCHMIDT", 0x88: "LA_MATPOW", 0x89: "LA_MATEXP",
    0x8A: "LA_MATLOG", 0x8B: "LA_DET", 0x8C: "LA_TRACE", 0x8D: "LA_RANK",
    0x8E: "LA_COMPLEX",
}

ALL_BASE_OPCODES: list[int] = [b for b in range(0x00, 0x5C) if b in OPCODE_MNEMONICS]
ALL_SCALAR_OPCODES: list[int] = list(range(0x70, 0x7F))
ALL_LINALG_OPCODES: list[int] = list(range(0x80, 0x8F))
