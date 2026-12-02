"""Live tests of the browser extension in headless Google Chrome.

``test_extension_live`` runs ``extension/test/run_live.py``: the real controller and popup drive
real media elements (with a fake ``chrome``), the controller's output is recorded in real time
and scored with ``gamma40.verify``. It takes about 3 minutes, because the recordings are real
time. ``test_extension_e2e`` runs ``extension/test/run_e2e.py``: the real unpacked extension
is loaded over the DevTools protocol and driven through its real popup (about 12 s).

Both are skipped (not failed) when Chrome is not installed.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = REPO_ROOT / "extension" / "test"


def _chrome_available() -> bool:
    sys.dont_write_bytecode = True  # no __pycache__ in extension/test
    spec = importlib.util.spec_from_file_location("gamma40_cdp_pipe", TEST_DIR / "cdp_pipe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.find_chrome() is not None


def _run(script: str, args: list[str], timeout: float) -> None:
    if not _chrome_available():
        pytest.skip("Google Chrome is not installed")
    try:
        proc = subprocess.run([sys.executable, str(TEST_DIR / script), *args], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"{script} did not finish in {timeout:.0f} s\n{exc.stdout or ''}")
    output = proc.stdout + proc.stderr
    print(output)
    assert proc.returncode == 0, f"{script} exited with {proc.returncode}:\n{output}"


@pytest.mark.browser
def test_extension_live():
    _run("run_live.py", ["--timeout", "600"], timeout=900)


@pytest.mark.browser
def test_extension_e2e():
    _run("run_e2e.py", [], timeout=180)
