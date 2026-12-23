"""SCRAWL v1.6 RegisterFile and Tensor (Python implementation)."""

import math
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


class DType(IntEnum):
    F64 = 0
    F32 = 1
    F16 = 2
    BF16 = 3
    INT8 = 4


@dataclass
class Tensor:
    data: list[float]
    shape: list[int]
    dtype: DType = DType.F64
    quant_scale: float = 1.0
    quant_zero_point: int = 0

    def __post_init__(self) -> None:
        expected = 1
        for d in self.shape:
            expected *= d
        if len(self.data) != expected:
            raise ValueError(f"Tensor data len {len(self.data)} != shape product {expected}")
        self.data = [float(x) for x in self.data]
        self.shape = [int(d) for d in self.shape]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def clone(self) -> "Tensor":
        return Tensor(
            data=list(self.data),
            shape=list(self.shape),
            dtype=self.dtype,
            quant_scale=self.quant_scale,
            quant_zero_point=self.quant_zero_point,
        )

    @classmethod
    def fill(cls, shape: list[int], value: float) -> "Tensor":
        size = 1
        for d in shape:
            size *= d
        return cls([float(value)] * size, list(shape))

    def normalize(self) -> "Tensor":
        norm = math.sqrt(sum(x * x for x in self.data))
        if norm == 0.0:
            return self.clone()
        return Tensor([x / norm for x in self.data], list(self.shape), self.dtype)

    def reshape(self, new_shape: list[int]) -> "Tensor":
        return Tensor(list(self.data), list(new_shape), self.dtype)

    def convert_dtype(self, dt: DType) -> "Tensor":
        if dt == DType.F64:
            return Tensor(list(self.data), list(self.shape), DType.F64)
        if dt == DType.F32:
            return Tensor(
                [struct.unpack("<f", struct.pack("<f", x))[0] for x in self.data],
                list(self.shape),
                DType.F32,
            )
        if dt == DType.BF16:
            out = []
            for x in self.data:
                bits = struct.unpack("<I", struct.pack("<f", x))[0]
                bits &= 0xFFFF0000
                out.append(struct.unpack("<f", struct.pack("<I", bits))[0])
            return Tensor(out, list(self.shape), DType.BF16)
        if dt == DType.INT8:
            abs_max = max((abs(x) for x in self.data), default=0.0)
            scale = max(abs_max, 1e-12) / 127.0
            out = [max(-127.0, min(127.0, round(x / scale))) * scale for x in self.data]
            return Tensor(out, list(self.shape), DType.INT8, quant_scale=scale, quant_zero_point=0)
        return Tensor(list(self.data), list(self.shape), dt)


class RegisterFile:
    def __init__(self) -> None:
        self.general: list[int] = [0] * 32
        self.tensor: list[Optional[Tensor]] = [None] * 64
        self.context: list[Optional[bytes]] = [None] * 16
        self.pc: int = 0
        self.halted: bool = False

    def get_reg(self, idx: int) -> int:
        return self.general[idx % 32]

    def set_reg(self, idx: int, val: int) -> None:
        self.general[idx % 32] = int(val) & 0xFFFFFFFFFFFFFFFF

    def get_freg(self, idx: int) -> float:
        return struct.unpack("<d", struct.pack("<Q", self.get_reg(idx)))[0]

    def set_freg(self, idx: int, val: float) -> None:
        self.set_reg(idx, struct.unpack("<Q", struct.pack("<d", float(val)))[0])

    def get_treg(self, idx: int) -> Optional[Tensor]:
        return self.tensor[idx % 64]

    def set_treg(self, idx: int, t: Tensor) -> None:
        self.tensor[idx % 64] = t

    def get_creg(self, idx: int) -> Optional[bytes]:
        return self.context[idx % 16]

    def set_creg(self, idx: int, b: bytes) -> None:
        self.context[idx % 16] = bytes(b)
