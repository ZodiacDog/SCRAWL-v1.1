"""SCRAWL v1.6 Identity Module (Python implementation matching Rust src/identity.rs)."""

import hashlib
import struct
from dataclasses import dataclass

SHAMIR_PRIME = (1 << 61) - 1


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def ml_identity(a: int) -> tuple[int, int]:
    b = a + 1
    return b, a + a * a + b


def ml_algebraic_verify(a: int, a_sq: int, b: int, b_sq: int) -> bool:
    return a + a_sq + b == b_sq


def ml_identity_chain(seed: int, depth: int) -> list[int]:
    """Integer-only ML Identity chain matching Rust src/identity.rs::ml_identity_chain."""
    mod = 1 << 64
    seed_u64 = seed & 0xFFFFFFFFFFFFFFFF
    chain: list[int] = [seed_u64]
    a = seed_u64 & 0xFFFFFFFF
    a_sq = a * a
    for _ in range(depth):
        b = a + 1
        b_sq = a_sq + a + b
        mixed = ((b_sq ^ ((a * 2654435761) & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF)) + b * 1103515245 + 12345) % mod
        chain.append(mixed & 0xFFFFFFFF)
        a = (((mixed >> 16) & 0xFFFF) | ((mixed & 0xFFFF) << 16)) & 0xFFFFFFFF
        a_sq = a * a
    return chain


@dataclass
class IdentityBaseline:
    seed: int
    depth: int
    chain: list[int]
    fingerprint: bytes

    @classmethod
    def create(cls, seed: int, depth: int) -> "IdentityBaseline":
        seed_u64 = seed & 0xFFFFFFFFFFFFFFFF
        chain = ml_identity_chain(seed_u64, depth)
        fp = cls.compute_fingerprint(seed_u64, depth, chain)
        return cls(seed=seed_u64, depth=depth, chain=chain, fingerprint=fp)

    @staticmethod
    def compute_fingerprint(seed: int, depth: int, chain: list[int]) -> bytes:
        buf = bytearray()
        buf.extend(struct.pack("<QI", seed & 0xFFFFFFFFFFFFFFFF, depth & 0xFFFFFFFF))
        for v in chain:
            buf.extend(struct.pack("<Q", v & 0xFFFFFFFFFFFFFFFF))
        return sha256(bytes(buf))[:8]

    def verify(self) -> bool:
        expected_chain = ml_identity_chain(self.seed, self.depth)
        if self.chain != expected_chain:
            return False
        return self.fingerprint == self.compute_fingerprint(self.seed, self.depth, expected_chain)


def shamir_split(secret: int, n: int, threshold: int) -> list[tuple[int, int]]:
    if n <= 0 or threshold <= 0 or threshold > n:
        raise ValueError(f"I_SPLIT: invalid n={n}, threshold={threshold}")
    s = (secret & 0xFFFFFFFFFFFFFFFF) % SHAMIR_PRIME
    coeffs = [s]
    for k in range(1, threshold):
        h = sha256(struct.pack("<QQ", secret & 0xFFFFFFFFFFFFFFFF, k))
        coeffs.append(struct.unpack("<Q", h[:8])[0] % SHAMIR_PRIME)
    shares: list[tuple[int, int]] = []
    for x in range(1, n + 1):
        y = 0
        x_pow = 1
        for c in coeffs:
            y = (y + c * x_pow) % SHAMIR_PRIME
            x_pow = (x_pow * x) % SHAMIR_PRIME
        shares.append((x, y))
    return shares


def shamir_reconstruct(shares: list[tuple[int, int]]) -> int:
    secret = 0
    for i, (xi, yi) in enumerate(shares):
        num = 1
        den = 1
        for j, (xj, _) in enumerate(shares):
            if i == j:
                continue
            num = (num * (-xj % SHAMIR_PRIME)) % SHAMIR_PRIME
            den = (den * ((xi - xj) % SHAMIR_PRIME)) % SHAMIR_PRIME
        lagrange = (num * pow(den, SHAMIR_PRIME - 2, SHAMIR_PRIME)) % SHAMIR_PRIME
        secret = (secret + yi * lagrange) % SHAMIR_PRIME
    return secret
