"""The extension's icons: referenced by the manifest, the right size, and reproducible."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest

EXT_DIR = Path(__file__).resolve().parent.parent / "extension"
ICON_DIR = EXT_DIR / "icons"


def _load_generator():
    spec = importlib.util.spec_from_file_location("make_icons", ICON_DIR / "make_icons.py")
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # leave no __pycache__ inside the extension folder
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def _manifest() -> dict:
    return json.loads((EXT_DIR / "manifest.json").read_text(encoding="utf-8"))


def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def test_manifest_lists_the_standard_icon_sizes():
    manifest = _manifest()
    assert set(manifest["icons"]) == {"16", "32", "48", "128"}
    assert set(manifest["action"]["default_icon"]) <= set(manifest["icons"])


@pytest.mark.parametrize("section", ["icons", "action.default_icon"])
def test_every_icon_in_the_manifest_exists_with_its_declared_size(section):
    entries = _manifest()
    for key in section.split("."):
        entries = entries[key]
    for size, rel_path in entries.items():
        path = EXT_DIR / rel_path
        assert path.is_file(), rel_path
        assert _png_size(path.read_bytes()) == (int(size), int(size)), rel_path


def test_committed_icons_match_the_generator():
    make_icons = _load_generator()
    for size in make_icons.SIZES:
        assert make_icons.icon_path(size).read_bytes() == make_icons.png_bytes(size), size


def test_icon_has_transparent_corners_and_an_opaque_centre():
    make_icons = _load_generator()
    size = 32
    rgba = make_icons.render(size)

    def pixel(x: int, y: int) -> tuple[int, int, int, int]:
        i = (y * size + x) * 4
        return tuple(rgba[i : i + 4])

    assert pixel(0, 0)[3] == 0
    assert pixel(size - 1, size - 1)[3] == 0
    assert pixel(size // 2, size // 2) == (*make_icons.BAR_RGB, 255)  # the tallest bar
    assert pixel(size // 2, 1) == (*make_icons.TILE_RGB, 255)  # tile above the bars
