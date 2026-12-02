"""Round-trip acceptance test for the browser extension's audio graph.

Runs ``extension/test/run_roundtrip.py``: headless Google Chrome renders seeded signals through
``Gamma40Graph`` in an OfflineAudioContext and the outputs are scored with ``gamma40.verify``.
Skipped (not failed) when Chrome is not installed.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNNER = REPO_ROOT / "extension" / "test" / "run_roundtrip.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("gamma40_run_roundtrip", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.browser
def test_extension_roundtrip():
    runner = _load_runner()
    if runner.find_chrome() is None:
        pytest.skip("Google Chrome is not installed")
    try:
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--timeout", "600"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"round-trip runner did not finish in 900 s\n{exc.stdout or ''}")
    output = proc.stdout + proc.stderr
    print(output)
    assert proc.returncode == 0, f"round-trip runner exited with {proc.returncode}:\n{output}"
