"""Cross-language Rust <-> Python parity tests for SCRAWL v1.6.

Compiles and runs shared ROSETTA programs on both the Rust `rosetta` binary
and the Python `scrawl` runtime, verifying byte-identical SYNAPSE frames
and identical execution outputs.
"""

import os
import re
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scrawl import ScrawlHost, compile_program, encode

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUST_BIN = os.path.join(REPO_ROOT, "target", "debug", "rosetta")


def _rust_cmd(*args: str) -> str:
    proc = subprocess.run(
        [RUST_BIN, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


class TestRustPythonParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not os.path.exists(RUST_BIN):
            subprocess.run(["cargo", "build", "--bin", "rosetta"], cwd=REPO_ROOT, check=True)

    def test_byte_identical_synapse_frames(self):
        programs = [
            "self/programs/countdown.rosetta",
            "self/programs/countdown_hl.rosetta",
            "self/programs/consensus_round.rosetta",
            "self/programs/identity_chain.rosetta",
            "self/programs/linear_system_hl.rosetta",
            "self/programs/concurrent_pubsub.rosetta",
            "self/programs/identity_protocol.rosetta",
        ]
        for rel in programs:
            path = os.path.join(REPO_ROOT, rel)
            rust_hex = "".join(_rust_cmd("compile", path).split()).lower()
            with open(path, encoding="utf-8") as fh:
                py_hex = encode(compile_program(fh.read())).hex().lower()
            self.assertEqual(py_hex, rust_hex, f"SYNAPSE frame byte mismatch on {rel}")

    def test_identical_execution_yields(self):
        runnable = [
            "self/programs/countdown.rosetta",
            "self/programs/countdown_hl.rosetta",
            "self/programs/consensus_round.rosetta",
            "self/programs/identity_chain.rosetta",
            "self/programs/concurrent_pubsub.rosetta",
            "self/programs/identity_protocol.rosetta",
        ]
        host = ScrawlHost()
        for rel in runnable:
            path = os.path.join(REPO_ROOT, rel)
            rust_out = _rust_cmd("run", path)
            m = re.search(r"yielded:\s*\[([^\]]*)\]", rust_out)
            self.assertIsNotNone(m, f"could not parse rust output for {rel}: {rust_out}")
            inner = m.group(1).strip()  # type: ignore[union-attr]
            rust_yielded = [int(x.strip()) for x in inner.split(",") if x.strip()]

            with open(path, encoding="utf-8") as fh:
                py_out = host.run(host.load_rosetta(fh.read()))
            self.assertTrue(py_out.success, f"Python failed on {rel}: {py_out.error}")
            self.assertEqual(py_out.yielded, rust_yielded, f"yield mismatch on {rel}")


if __name__ == "__main__":
    unittest.main()
