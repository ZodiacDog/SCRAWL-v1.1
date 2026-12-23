"""Unit and integration tests for the Python SCRAWL v1.6 implementation."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import scrawl
from scrawl import (
    ALL_BASE_OPCODES,
    ALL_LINALG_OPCODES,
    ALL_SCALAR_OPCODES,
    HostInputs,
    ScrawlHost,
    ScrawlVM,
    SynapseDecoder,
    SynapseEncoder,
    Tensor,
    compile_program,
    encode,
    implemented_opcodes,
    is_signed_frame,
    shamir_reconstruct,
)
from scrawl.synapse import crc32c, hmac_sha256

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class TestScrawlPython(unittest.TestCase):
    def test_all_84_base_plus_extensions_implemented(self):
        self.assertEqual(len(ALL_BASE_OPCODES), 84)
        self.assertEqual(len(ALL_SCALAR_OPCODES), 15)
        self.assertEqual(len(ALL_LINALG_OPCODES), 15)
        impl = set(implemented_opcodes())
        for op in ALL_BASE_OPCODES + ALL_SCALAR_OPCODES + ALL_LINALG_OPCODES:
            self.assertIn(op, impl)

    def test_hmac_sha256_rfc4231(self):
        tag = hmac_sha256(b"Jefe", b"what do ya want for nothing?").hex()
        self.assertEqual(tag, "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843")

    def test_signed_frame_roundtrip_and_tamper_detection(self):
        insts = compile_program("CR0 = identity.derive(seed=0xCAFE, depth=16)\nhalt\n")
        key = b"ml-innovations-signing-secret-key"
        key_id = 0x123456789ABCDEF0
        frame = SynapseEncoder().encode_signed_frame(insts, key_id, key)
        self.assertTrue(is_signed_frame(frame))

        dec = SynapseDecoder()
        decoded, verified_id = dec.decode_verified_frame(frame, key)
        self.assertEqual(verified_id, key_id)
        self.assertEqual(len(decoded), 2)

        with self.assertRaises(ValueError):
            dec.decode_verified_frame(frame, b"wrong-key")

        # Tamper payload and recompute CRC -> HMAC must still reject
        tampered = bytearray(frame)
        tampered[12] ^= 0x01
        crc_off = len(tampered) - 4
        tampered[crc_off:] = crc32c(bytes(tampered[:crc_off])).to_bytes(4, "little")
        with self.assertRaises(ValueError):
            dec.decode_verified_frame(bytes(tampered), key)

    def test_step_limit_traps_infinite_loop(self):
        host = ScrawlHost()
        prog = host.load_rosetta("top:\nif R0: goto top\nhalt\n")
        out = host.run(prog, HostInputs(ints={0: 1}, max_steps=20))
        self.assertFalse(out.success)
        self.assertIn("step limit exceeded", out.error or "")
        self.assertEqual(out.steps, 20)

    def test_hl_countdown_functions_modules_and_for_loop(self):
        with open(os.path.join(REPO_ROOT, "self/programs/countdown_hl.rosetta"), encoding="utf-8") as fh:
            hl_src = fh.read()
        host = ScrawlHost()
        out = host.run(host.load_rosetta(hl_src))
        self.assertTrue(out.success, out.error)
        self.assertEqual(out.yielded, [3, 2, 1, 0])

        modules = {"math": "fn double(x) {\n  let y = x + x\n  return y\n}\n"}
        src = """
import math
module helper {
    fn add_three(v) {
        let out = v + 3
        return out
    }
}
let total = 0
for i in 1..5 {
    let d = math.double(i)
    total = total + d
}
let final_val = helper.add_three(total)
yield final_val
halt
"""
        out2 = host.run(host.load_rosetta(src, modules=modules))
        self.assertTrue(out2.success, out2.error)
        self.assertEqual(out2.yielded, [23])

    def test_concurrent_pubsub_and_identity_protocol(self):
        host = ScrawlHost()
        with open(os.path.join(REPO_ROOT, "self/programs/concurrent_pubsub.rosetta"), encoding="utf-8") as fh:
            out = host.run(host.load_rosetta(fh.read()))
        self.assertTrue(out.success, out.error)
        self.assertEqual(out.yielded, [42])
        self.assertEqual(out.topics.get(7), [10, 32])

        with open(os.path.join(REPO_ROOT, "self/programs/identity_protocol.rosetta"), encoding="utf-8") as fh:
            insts = compile_program(fh.read())
        vm = ScrawlVM()
        res = vm.execute(insts)
        self.assertTrue(res.success, res.error_message)
        self.assertEqual(res.yielded_values, [1])
        shares = vm.identity_shares[1]
        self.assertEqual(len(shares), 5)
        expected = vm.baselines[1].seed % scrawl.identity.SHAMIR_PRIME
        self.assertEqual(shamir_reconstruct(shares[:3]), expected)
        self.assertEqual(shamir_reconstruct([shares[0], shares[2], shares[4]]), expected)

    def test_vecmatrix_linalg_pipeline(self):
        with open(os.path.join(REPO_ROOT, "self/programs/linear_system_hl.rosetta"), encoding="utf-8") as fh:
            src = fh.read()
        host = ScrawlHost()
        a = Tensor([2.0, 1.0, 5.0, 3.0], [2, 2])
        b = Tensor([4.0, 11.0], [2])
        out = host.run(host.load_rosetta(src), HostInputs(tensors={0: a, 1: b}))
        self.assertTrue(out.success, out.error)
        self.assertEqual(out.yielded, [2])
        self.assertAlmostEqual(out.tensors[2].data[0], 1.0, places=9)
        self.assertAlmostEqual(out.tensors[2].data[1], 2.0, places=9)
        self.assertAlmostEqual(out.float_registers[0], 1.0, places=9)
        self.assertAlmostEqual(out.float_registers[1], 5.0, places=9)


if __name__ == "__main__":
    unittest.main()
