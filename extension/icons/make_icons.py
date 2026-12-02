#!/usr/bin/env python3
"""Generate the extension's icons as PNG files. Standard library only.

Run from anywhere:

    python extension/icons/make_icons.py

It writes icon16.png, icon32.png, icon48.png and icon128.png next to this file. The output is
deterministic, so re-running it leaves the committed files unchanged.

The drawing is five white bars on a rounded blue tile (the popup's accent colour). The bar
heights follow one cycle of the sine gain envelope, from one dip to the next. Bar positions
and heights are whole pixels at every size, so the 16-pixel icon stays sharp.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

SIZES = (16, 32, 48, 128)
TILE_RGB = (0x2F, 0x5F, 0xD0)  # --accent in src/popup.css (light scheme)
BAR_RGB = (0xFF, 0xFF, 0xFF)
BAR_HEIGHTS = (0.4, 0.7, 1.0, 0.7, 0.4)  # gain envelope, dip to dip
TALLEST_BAR = 0.66  # height of the tallest bar as a fraction of the icon
TILE_RADIUS = 0.22  # corner radius as a fraction of the icon
SUPERSAMPLE = 8  # sub-samples per pixel along each axis, for smooth edges


def _in_rounded_rect(x: float, y: float, x0: float, y0: float, x1: float, y1: float, r: float) -> bool:
    """True if the point lies inside the rectangle [x0, x1] x [y0, y1] with corner radius r."""
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return False
    cx = min(max(x, x0 + r), x1 - r)
    cy = min(max(y, y0 + r), y1 - r)
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def bar_rects(size: int) -> list[tuple[float, float, float, float, float]]:
    """Bars as (x0, y0, x1, y1, radius) in pixels. Needs a size divisible by 16."""
    if size % 16:
        raise ValueError("icon size must be a multiple of 16")
    width = size // 8
    gap = size // 16
    left = size // 16
    rects = []
    for i, h in enumerate(BAR_HEIGHTS):
        height = 2 * round(TALLEST_BAR * size * h / 2)  # even, so the bar is centred exactly
        x0 = left + i * (width + gap)
        y0 = (size - height) / 2
        rects.append((float(x0), y0, float(x0 + width), y0 + height, width / 2))
    return rects


def render(size: int) -> bytes:
    """Return the icon as RGBA bytes, row by row."""
    bars = bar_rects(size)
    radius = TILE_RADIUS * size
    n = SUPERSAMPLE
    total = n * n
    out = bytearray()
    for py in range(size):
        for px in range(size):
            tile = 0
            bar = 0
            for sy in range(n):
                y = py + (sy + 0.5) / n
                for sx in range(n):
                    x = px + (sx + 0.5) / n
                    if not _in_rounded_rect(x, y, 0.0, 0.0, float(size), float(size), radius):
                        continue
                    tile += 1
                    if any(_in_rounded_rect(x, y, *b) for b in bars):
                        bar += 1
            if tile == 0:
                out += b"\x00\x00\x00\x00"
                continue
            mix = bar / tile
            for t, b in zip(TILE_RGB, BAR_RGB):
                out.append(round(t + (b - t) * mix))
            out.append(round(255 * tile / total))
    return bytes(out)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png_bytes(size: int) -> bytes:
    """Return the icon as a complete PNG file (8-bit RGBA)."""
    rgba = render(size)
    stride = size * 4
    raw = b"".join(b"\x00" + rgba[y * stride : (y + 1) * stride] for y in range(size))
    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw, 9))
        + _chunk(b"IEND", b"")
    )


def icon_path(size: int) -> Path:
    return Path(__file__).resolve().parent / f"icon{size}.png"


def main() -> int:
    for size in SIZES:
        path = icon_path(size)
        path.write_bytes(png_bytes(size))
        print(f"wrote {path.name} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
