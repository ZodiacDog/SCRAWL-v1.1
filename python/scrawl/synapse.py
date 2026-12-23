"""SYNAPSE v1.0 / v1.6 Binary Wire Format (byte-identical to Rust src/synapse.rs)."""

import hmac
import hashlib
import struct
from dataclasses import dataclass
from typing import Union

from .opcodes import OPCODE_MNEMONICS

SYNAPSE_MAGIC = b"SCRW"
SYNAPSE_VERSION = 0x10
SYNAPSE_FLAG_LEXICON = 0x01
SYNAPSE_FLAG_SIGNED = 0x02
SYNAPSE_SIGNATURE_TRAILER_LEN = 40


@dataclass(frozen=True)
class Operand:
    kind: str  # "int" | "float" | "list" | "str"
    value: Union[int, float, list[int], str]

    @classmethod
    def int(cls, v: int) -> "Operand":
        return cls("int", int(v))

    @classmethod
    def float(cls, v: float) -> "Operand":
        return cls("float", float(v))

    @classmethod
    def list(cls, v: list[int]) -> "Operand":
        return cls("list", [int(x) for x in v])

    @classmethod
    def str(cls, v: str) -> "Operand":
        return cls("str", str(v))


@dataclass
class Instruction:
    opcode: int
    operands: list[Operand]

    @property
    def mnemonic(self) -> str:
        return OPCODE_MNEMONICS.get(self.opcode, f"OP_0x{self.opcode:02X}")


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0x82F63B78
            else:
                crc >>= 1
    return (~crc) & 0xFFFFFFFF


def hmac_sha256(key: bytes, message: bytes) -> bytes:
    return hmac.new(key, message, hashlib.sha256).digest()


def encode_varint(value: int) -> bytes:
    v = value & 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        byte = v & 0x7F
        v >>= 7
        if v:
            byte |= 0x80
        out.append(byte)
        if not v:
            break
    return bytes(out)


def decode_varint(data: bytes, offset: int = 0) -> tuple[int, int]:
    value = 0
    shift = 0
    i = offset
    n = len(data)
    while i < n:
        byte = data[i]
        value |= (byte & 0x7F) << shift
        i += 1
        if not (byte & 0x80):
            break
        shift += 7
    return value, i - offset


def _to_i64(u: int) -> int:
    u &= 0xFFFFFFFFFFFFFFFF
    return u - 0x10000000000000000 if u >= 0x8000000000000000 else u


def encode_instruction(inst: Instruction) -> bytes:
    buf = bytearray()
    buf.append(inst.opcode & 0xFF)
    buf.append(len(inst.operands) & 0xFF)
    for op in inst.operands:
        if op.kind == "int":
            buf.append(0x01)
            buf.extend(encode_varint(int(op.value)))
        elif op.kind == "float":
            buf.append(0x02)
            buf.extend(struct.pack("<d", float(op.value)))
        elif op.kind == "list":
            items = list(op.value)  # type: ignore[arg-type]
            buf.append(0x03)
            buf.extend(encode_varint(len(items)))
            for item in items:
                buf.extend(encode_varint(int(item)))
        elif op.kind == "str":
            raw = str(op.value).encode("utf-8")
            buf.append(0x04)
            buf.extend(encode_varint(len(raw)))
            buf.extend(raw)
        else:
            raise ValueError(f"Unknown operand kind: {op.kind}")
    return bytes(buf)


class SynapseEncoder:
    def __init__(self, flags: int = 0) -> None:
        self.sequence_id = 0
        self.flags = flags

    def _encode_payload(self, instructions: list[Instruction]) -> bytes:
        payload = bytearray()
        payload.extend(encode_varint(len(instructions)))
        for inst in instructions:
            payload.extend(encode_instruction(inst))
        return bytes(payload)

    def encode_frame(self, instructions: list[Instruction]) -> bytes:
        payload = self._encode_payload(instructions)
        frame = bytearray()
        frame.extend(SYNAPSE_MAGIC)
        frame.append(SYNAPSE_VERSION)
        frame.append(self.flags & 0xFF)
        frame.extend(struct.pack("<I", self.sequence_id))
        frame.extend(encode_varint(len(payload)))
        frame.extend(payload)
        frame.extend(struct.pack("<I", crc32c(bytes(frame))))
        self.sequence_id += 1
        return bytes(frame)

    def encode_signed_frame(
        self, instructions: list[Instruction], key_id: int, key: bytes
    ) -> bytes:
        payload = self._encode_payload(instructions)
        flags = (self.flags | SYNAPSE_FLAG_SIGNED) & 0xFF
        frame = bytearray()
        frame.extend(SYNAPSE_MAGIC)
        frame.append(SYNAPSE_VERSION)
        frame.append(flags)
        frame.extend(struct.pack("<I", self.sequence_id))
        frame.extend(encode_varint(len(payload)))
        frame.extend(payload)
        frame.extend(struct.pack("<Q", key_id & 0xFFFFFFFFFFFFFFFF))
        tag = hmac_sha256(key, bytes(frame))
        frame.extend(tag)
        frame.extend(struct.pack("<I", crc32c(bytes(frame))))
        self.sequence_id += 1
        return bytes(frame)


def is_signed_frame(frame: bytes) -> bool:
    return len(frame) >= 14 and frame[:4] == SYNAPSE_MAGIC and bool(frame[5] & SYNAPSE_FLAG_SIGNED)


class SynapseDecoder:
    def _parse_header(self, frame: bytes) -> tuple[int, int, int, bytes, int]:
        if len(frame) < 14:
            raise ValueError("Frame too short")
        if frame[:4] != SYNAPSE_MAGIC:
            raise ValueError("Invalid SYNAPSE magic")
        crc_offset = len(frame) - 4
        stored_crc = struct.unpack("<I", frame[crc_offset:])[0]
        if stored_crc != crc32c(frame[:crc_offset]):
            raise ValueError("CRC mismatch")
        offset = 4
        _version = frame[offset]
        offset += 1
        flags = frame[offset]
        offset += 1
        seq_id = struct.unpack("<I", frame[offset : offset + 4])[0]
        offset += 4
        payload_len, consumed = decode_varint(frame, offset)
        offset += consumed
        payload_end = offset + payload_len
        if payload_end > crc_offset:
            raise ValueError("Truncated payload")
        return flags, seq_id, payload_end, frame[offset:payload_end], crc_offset

    def decode_frame(self, frame: bytes) -> list[Instruction]:
        _flags, _seq, _pend, payload, _crc = self._parse_header(frame)
        pos = 0
        inst_count, consumed = decode_varint(payload, pos)
        pos += consumed
        instructions: list[Instruction] = []
        for _ in range(inst_count):
            if pos >= len(payload):
                break
            opcode = payload[pos]
            pos += 1
            if opcode not in OPCODE_MNEMONICS:
                raise ValueError(f"Unknown opcode: 0x{opcode:02X}")
            op_count = payload[pos]
            pos += 1
            operands: list[Operand] = []
            for _ in range(op_count):
                if pos >= len(payload):
                    break
                tag = payload[pos]
                pos += 1
                if tag == 0x01:
                    v, c = decode_varint(payload, pos)
                    pos += c
                    operands.append(Operand.int(_to_i64(v)))
                elif tag == 0x02:
                    v = struct.unpack("<d", payload[pos : pos + 8])[0]
                    pos += 8
                    operands.append(Operand.float(v))
                elif tag == 0x03:
                    ln, c = decode_varint(payload, pos)
                    pos += c
                    items = []
                    for _ in range(ln):
                        iv, c = decode_varint(payload, pos)
                        pos += c
                        items.append(_to_i64(iv))
                    operands.append(Operand.list(items))
                elif tag == 0x04:
                    ln, c = decode_varint(payload, pos)
                    pos += c
                    if pos + ln > len(payload):
                        raise ValueError("Truncated string operand")
                    s = payload[pos : pos + ln].decode("utf-8")
                    pos += ln
                    operands.append(Operand.str(s))
                else:
                    raise ValueError(f"Unknown operand type: 0x{tag:02X}")
            instructions.append(Instruction(opcode=opcode, operands=operands))
        return instructions

    def verify_frame_signature(self, frame: bytes, key: bytes) -> int:
        flags, _seq, payload_end, _payload, crc_offset = self._parse_header(frame)
        if not (flags & SYNAPSE_FLAG_SIGNED):
            raise ValueError("Frame is not signed (SYNAPSE_FLAG_SIGNED not set)")
        if crc_offset != payload_end + SYNAPSE_SIGNATURE_TRAILER_LEN:
            raise ValueError("Invalid signed frame trailer length")
        key_id = struct.unpack("<Q", frame[payload_end : payload_end + 8])[0]
        stored_tag = frame[payload_end + 8 : crc_offset]
        computed_tag = hmac_sha256(key, frame[: payload_end + 8])
        if not hmac.compare_digest(stored_tag, computed_tag):
            raise ValueError("Signature verification failed: invalid key or tampered frame")
        return key_id

    def decode_verified_frame(self, frame: bytes, key: bytes) -> tuple[list[Instruction], int]:
        key_id = self.verify_frame_signature(frame, key)
        return self.decode_frame(frame), key_id
