"""Runs the browser extension's Node unit tests (graph, controller, popup) under pytest.

Equivalent to ``node --test extension/test/*.test.js`` (the glob is expanded here, because
``node --test DIR`` does not search a directory on Node 22). Fails with Node's output if any
test fails; skipped (not failed) when ``node`` is not installed. Takes about a second.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = REPO_ROOT / "extension" / "test"


def test_extension_node_unit_tests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    files = sorted(str(p) for p in TEST_DIR.glob("*.test.js"))
    assert files, f"no *.test.js files in {TEST_DIR}"
    proc = subprocess.run([node, "--test", *files], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"node --test exited with {proc.returncode}:\n{output}"
