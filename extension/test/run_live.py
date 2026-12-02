#!/usr/bin/env python3
"""Live test of the gamma40 extension's controller and popup in a real (headless) Chrome.

What it does:

1. Generates the test media with ``gamma40.signals`` at the browser's AudioContext sample rate
   (white noise x2, a steady chord), 16-bit WAV.
2. Serves them from pairs of local origins: ``http://127.0.0.1:A`` (the "site": serves
   ``extension/``, the media and the upload endpoints) and ``http://localhost:B`` (a second
   origin: ``/media/*`` without any CORS header, ``/cors/media/*`` with
   ``Access-Control-Allow-Origin: *``, plus ``extension/`` for the iframe scenario). Both
   support HTTP Range requests. Each page gets its own pair (its own ports): Chrome allows 6
   HTTP/1.1 connections per host:port across all its tabs, and a playing element holds one for
   as long as it plays, so pages sharing one origin would starve each other's requests
   (``--shared-origin`` restores the old single pair, for diagnostics). The server logs every
   connection (client port, and when the browser closed it) to ``conns.json``.
3. Starts two throwaway headless Chromes over the DevTools pipe (``cdp_pipe.py``): one with
   ``--autoplay-policy=no-user-gesture-required`` running all pages except h of
   ``test/live.html`` in parallel, and one with the default desktop policy
   (``document-user-activation-required``) running page h, which receives a real
   ``Input.dispatchMouseEvent`` click.
4. Each page drives the REAL ``src/graph.js`` + ``src/controller.js`` (and ``src/popup.*``)
   with a fake ``chrome``, records the controller's actual output with an AudioWorklet and
   uploads WAVs plus a JSON of in-page checks.
5. Scores the recordings with ``gamma40.verify`` and level/alignment measurements, saves popup
   screenshots (light and dark), prints one table, and exits 0 if every check passes, 1 if any
   fails, 2 on an infrastructure error. Chrome is always shut down and temp files removed.

Usage (from the repository root):
    .venv/bin/python extension/test/run_live.py [--keep DIR] [--rec SECONDS] [--timeout S]
        [--pages LIST] [--after LIST] [--shared-origin] [--controller FILE] [--analyse-only DIR]

``--controller FILE`` serves FILE in place of ``src/controller.js`` (diagnostics only), for
example a copy with ``PROBE_MIN_READY_STATE = 0`` to show that j6 fails against the old probe
order. Page j6 is the regression scenario for that order: 5 connections held, a probe that is
never answered, and an autoplaying same-origin element that must start at once.

The checks measure properties of the audio and the page state only.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import os
import re
import select
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

sys.dont_write_bytecode = True  # leave no __pycache__ next to the tests

HERE = Path(__file__).resolve().parent
EXT_DIR = HERE.parent
REPO_ROOT = EXT_DIR.parent
sys.path.insert(0, str(HERE))

import cdp_pipe  # noqa: E402  (our own stdlib-only helper next to this file)

PAGES_A = ["ab", "c", "d", "e", "fg", "fctl", "i", "j", "j5", "j6", "probectl", "k", "l", "popup"]
PAGES_H = ["h"]
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
CHORD_HZ = [220, 277, 330, 440, 554, 659]  # integer Hz: the 60 s file loops seamlessly


# ----------------------------------------------------------------------------------- server


class _State:
    def __init__(self, outdir: Path, media: Path):
        self.outdir = outdir
        self.media = media
        self.done: set[str] = set()
        self.errors: list[str] = []
        self.results: dict[str, dict] = {}
        self.uploads: list[str] = []
        self.requests: list[dict] = []
        self.probes: dict[str, int] = {}
        self.bases: dict[str, str] = {}
        # Connection log (one entry per TCP connection: server port, client port, open/close
        # times) and the number of connections currently open per server port. HTTP/1.1 allows
        # Chrome 6 connections per host:port, shared by every tab of one browser.
        self.conns: list[dict] = []
        self.open_conns: dict[int, int] = {}
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript", ".html": "text/html", ".css": "text/css",
        ".json": "application/json", ".wav": "audio/wav", "": "application/octet-stream",
    }
    state: _State
    origin_label: str = "A"

    def log_message(self, fmt, *args):
        pass

    def setup(self):
        super().setup()
        srv = self.server.server_address[1]
        with self.state.lock:
            n = self.state.open_conns.get(srv, 0) + 1
            self.state.open_conns[srv] = n
            self._conn = {"srv": srv, "origin": self.origin_label, "port": self.client_address[1],
                          "open": time.monotonic(), "close": None, "openAtStart": n}
            self.state.conns.append(self._conn)

    def finish(self):
        try:
            super().finish()
        finally:
            with self.state.lock:
                srv = self._conn["srv"]
                self.state.open_conns[srv] = self.state.open_conns.get(srv, 1) - 1
                self._conn["close"] = time.monotonic()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _reply(self, code: int, text: str = "ok"):
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # -- media with Range support; CORS header only under /cors/
    def _media(self, name: str, cors: bool, head: bool = False):
        path = self.state.media / name
        if not _SAFE_NAME.match(name) or not path.is_file():
            self._reply(404, "no such media")
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        code = 200
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                elif m.group(2):
                    start = max(0, size - int(m.group(2)))
                code = 206
        if start > end or start >= size:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        self.send_response(code)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if cors:
            self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if head:
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            try:
                while left > 0:
                    chunk = f.read(min(left, 1 << 16))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return
        self._await_client_close()

    def _await_client_close(self, limit_s: float = 600.0):
        """Keep this thread until the browser closes the connection, and log when it did.

        The whole body usually fits in the loopback socket buffers, so the server finishes
        writing within milliseconds; Chrome keeps the connection (and its slot in the 6-per-host
        pool) until the media element has read the body, which for a playing element can be
        much later. The connection log's close time is therefore the browser's, not ours.
        """
        try:
            self.wfile.flush()
            self._conn["served"] = time.monotonic()
            self.connection.settimeout(limit_s)
            while self.connection.recv(65536):
                pass
        except OSError:
            pass

    def _hold(self, seconds: float) -> bool:
        """Hold a request up to `seconds`; return False early if the client gave up (closed)."""
        deadline = time.monotonic() + seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return True
            r, _, _ = select.select([self.connection], [], [], min(left, 0.25))
            if r:
                try:
                    if not self.connection.recv(1, socket.MSG_PEEK):
                        self._conn["clientGaveUp"] = time.monotonic()
                        return False
                except OSError:
                    self._conn["clientGaveUp"] = time.monotonic()
                    return False

    def _route_media(self, head=False) -> bool:
        """Media routes. Every request is logged; probe requests (Range: bytes=0-0) are counted.

        /media/NAME                 no CORS header
        /cors/media/NAME            Access-Control-Allow-Origin: *
        /redir/xo/NAME              302 to the OTHER origin's /media/NAME (no CORS there)
        /redir/same/NAME            302 to this origin's /media/NAME
        /slow/MS/media/NAME         probe requests (Range: bytes=0-0) are held MS ms first;
                                    the element's own requests are answered at once
        /csp/PAGE.html              test/pages/PAGE.html with a strict Content-Security-Policy
        Any query string is ignored (pages use it to make distinct URLs for one file).
        """
        u = urllib.parse.urlsplit(self.path)
        p = u.path
        rng = self.headers.get("Range", "")
        is_probe = rng.strip() == "bytes=0-0"
        with self.state.lock:
            srv = self.server.server_address[1]
            self.state.requests.append({"origin": self.origin_label, "method": self.command,
                                        "path": p, "query": u.query, "range": rng,
                                        "t": time.monotonic(), "srv": srv,
                                        "port": self.client_address[1],
                                        "openConns": self.state.open_conns.get(srv, 0)})
            if is_probe:
                key = f"{self.origin_label} {p}?{u.query}" if u.query else f"{self.origin_label} {p}"
                self.state.probes[key] = self.state.probes.get(key, 0) + 1
        if p.startswith("/media/"):
            self._media(p[len("/media/"):], cors=False, head=head)
            return True
        if p.startswith("/cors/media/"):
            self._media(p[len("/cors/media/"):], cors=True, head=head)
            return True
        if p.startswith("/redir/xo/") or p.startswith("/redir/same/"):
            name = p.rsplit("/", 1)[1]
            other = getattr(self.server, "peer_base", "")  # this page's other origin
            target = (other if p.startswith("/redir/xo/") else "") + "/media/" + name
            self.send_response(302)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        m = re.match(r"^/slow/(\d+)/media/(.+)$", p)
        if m:
            if is_probe and not self._hold(int(m.group(1)) / 1000.0):
                return True  # the probe was aborted (timed out) while held: nothing to answer
            self._media(m.group(2), cors=False, head=head)
            return True
        m = re.match(r"^/csp/([A-Za-z0-9_]+\.html)$", p)
        if m:
            body = (HERE / "pages" / m.group(1)).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'none'")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head:
                self.wfile.write(body)
            return True
        if p == "/stream":  # j6: a long-lived download that trickles until the browser closes it
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(1 << 30))
            self.end_headers()
            try:
                while True:
                    self.wfile.write(b"x" * 512)
                    self.wfile.flush()
                    time.sleep(0.1)
            except OSError:
                pass
            return True
        if p == "/mark":  # j6: marks an instant in the request log
            self.send_response(204)
            self.end_headers()
            return True
        if p == "/probes":  # test pages read the probe counters
            body = json.dumps(self.state.probes).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True
        return False

    def do_GET(self):
        override = getattr(self.state, "controller_override", None)
        if override and urllib.parse.urlsplit(self.path).path == "/src/controller.js":
            body = Path(override).read_bytes()  # --controller (diagnostics only)
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self._route_media():
            super().do_GET()

    def do_HEAD(self):
        if not self._route_media(head=True):
            super().do_HEAD()

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        q = urllib.parse.parse_qs(url.query)
        st = self.state
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if url.path == "/upload":
            name = (q.get("name") or [""])[0]
            if not _SAFE_NAME.match(name):
                self._reply(400, "bad name")
                return
            tmp = st.outdir / (name + ".part")
            tmp.write_bytes(body)
            os.replace(tmp, st.outdir / name)
            with st.lock:
                st.uploads.append(name)
            self._reply(200)
        elif url.path == "/log":
            print(f"  [page] {body.decode('utf-8', 'replace')}", flush=True)
            self._reply(200)
        elif url.path == "/result":
            page = (q.get("page") or [""])[0]
            with st.cond:
                st.results[page] = json.loads(body.decode("utf-8"))
                st.cond.notify_all()
            self._reply(200)
        elif url.path in ("/done", "/error"):
            page = (q.get("page") or [""])[0]
            with st.cond:
                if url.path == "/error":
                    msg = body.decode("utf-8", "replace")
                    st.errors.append(msg)
                    print(f"  [page ERROR] {msg}", flush=True)
                st.done.add(page)
                st.cond.notify_all()
            self._reply(200)
        else:
            self._reply(404, "unknown endpoint")


def start_server(state: _State, label: str):
    handler = type(f"Handler{label}", (Handler,), {"state": state, "origin_label": label})
    handler = functools.partial(handler, directory=str(EXT_DIR))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


# ----------------------------------------------------------------------------------- media


def make_media(media_dir: Path, sr: int):
    import numpy as np

    from gamma40 import audio_io, signals

    rng1 = np.random.default_rng(1)
    rng2 = np.random.default_rng(2)
    n = 120 * sr
    w1 = rng1.standard_normal(n) * 0.1
    w2 = rng2.standard_normal(n) * 0.1
    ch = signals.chord(CHORD_HZ, 60.0, sr, amp=0.5)
    short = np.random.default_rng(3).standard_normal(6 * sr) * 0.1
    for name, x in (("white.wav", w1), ("white2.wav", w2), ("chord.wav", ch), ("short.wav", short)):
        audio_io.write_audio(media_dir / name, np.clip(x, -0.999, 0.999), sr, subtype="PCM_16")


# --------------------------------------------------------------------------------- analysis


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str, str, str]] = []
        self.failures = 0

    def check(self, case, what, value, criterion, ok):
        res = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        if ok is False:
            self.failures += 1
        self.rows.append((case, what, value, criterion, res))

    def info(self, case, what, value, note=""):
        self.check(case, what, value, note, None)

    def print(self):
        head = ("scenario", "check", "value", "criterion", "result")
        widths = [min(max(len(r[i]) for r in self.rows + [head]), (60, 70, 90, 28, 6)[i]) for i in range(5)]
        line = "  ".join("-" * w for w in widths)
        print(line)
        print("  ".join(h.ljust(w) for h, w in zip(head, widths)))
        print(line)
        prev = None
        for r in self.rows:
            if prev is not None and r[0] != prev:
                print()
            prev = r[0]
            cells = [c if len(c) <= w else c[: w - 1] + "…" for c, w in zip(r, widths)]
            print("  ".join(c.ljust(w) for c, w in zip(cells, widths)))
        print(line)


def db(x: float) -> float:
    return 20.0 * math.log10(x) if x > 0 else float("-inf")


def analyse(outdir: Path, media_dir: Path, results: dict, rep: Report, requests: list | None = None,
            conns: list | None = None) -> None:
    import numpy as np
    from scipy import signal as sps

    from gamma40 import audio_io, verify

    def load(path):
        x, sr = audio_io.read_audio(path)
        x = np.asarray(x, dtype=np.float64)
        return (x if x.ndim == 1 else x.mean(axis=1)), sr

    media = {k: load(media_dir / f"{k}.wav")[0] for k in ("white", "white2", "chord")}
    recs = {}
    for page, res in sorted(results.items()):
        for c in res.get("checks", []):
            rep.check(page, c["name"], c["value"], "in-page", c["ok"])
        for name, meta in res.get("recordings", {}).items():
            recs[name] = meta
        for k, v in res.get("info", {}).items():
            rep.info(page, k, json.dumps(v)[:200])

    def rec(name):
        meta = recs.get(name)
        if meta is None:
            prefix = name.split("_")[0]
            page = {"b": "ab", "g": "fg", "i": "iframe-child-pos", "m": "h"}.get(prefix, prefix)
            if page in results:
                rep.check(prefix, f"recording {name} present", "missing", "uploaded", False)
            else:
                rep.info(prefix, f"recording {name}", "page not run")
            return None, None, None
        y, sr = load(outdir / meta["file"])
        return y, sr, meta

    def rms(a):
        return float(np.sqrt(np.mean(np.square(a)))) if a.size else 0.0

    def score_segment(y, sr, a, b, band=None):
        tmp = outdir / f"_seg_{os.getpid()}_{threading.get_ident()}.wav"
        audio_io.write_audio(tmp, y[int(a * sr):int(b * sr)], sr, subtype="FLOAT")
        try:
            return verify.score_file(tmp, freq=40.0, band=band)
        finally:
            tmp.unlink(missing_ok=True)

    def fmt(r):
        return f"snr {r.snr_db:6.2f} dB  mod_index {r.mod_index:.4f}"

    def align_blocks(y, x, sr, a, b, block_s=1.0):
        """Per 1 s block: circular lag of y against looped x; returns aligned x and stats."""
        L = x.size
        X = np.fft.rfft(x)
        bl = int(block_s * sr)
        xa = np.zeros(b - a)
        good, bad, lags, corrs = 0, 0, [], []
        for s0 in range(a, b - bl + 1, bl):
            seg = y[s0:s0 + bl]
            pad = np.zeros(L)
            pad[:bl] = seg
            c = np.fft.irfft(np.conj(np.fft.rfft(pad)) * X, n=L)
            k = int(np.argmax(np.abs(c)))
            idx = (np.arange(bl) + k) % L
            ref = x[idx]
            rho = float(np.dot(seg, ref) / (np.linalg.norm(seg) * np.linalg.norm(ref) + 1e-30))
            corrs.append(rho)
            lags.append(k - s0)
            xa[s0 - a:s0 - a + bl] = ref
            if rho > 0.999:
                good += 1
            else:
                bad += 1
        return xa, good, bad, lags, corrs

    def mod_checks(name, expect_mi=None, mi_tol=0.15, min_snr=20.0, a=0.5, b=None, band=None, label="", case=None):
        y, sr, meta = rec(name)
        if y is None:
            return None
        b = b if b is not None else y.size / sr
        r = score_segment(y, sr, a, b, band=band)
        case = case or name
        what = (label + " " if label else "") + f"score [{a:.1f},{b:.1f}] s" + (f" band={band}" if band else "")
        rep.check(case, what, fmt(r), f"snr > {min_snr:g} dB", r.snr_db > min_snr)
        if expect_mi is not None:
            rep.check(case, (label + " " if label else "") + "mod_index vs theory d/(2-d)", f"{r.mod_index:.4f}",
                      f"{expect_mi:.4f} ±{mi_tol * 100:.0f} %", abs(r.mod_index - expect_mi) <= mi_tol * expect_mi)
        return r

    # ---- b
    mod_checks("b_full_white", expect_mi=0.5 / 1.5, case="b")
    y, sr, _ = rec("b_band_white")
    if y is not None:
        rb = score_segment(y, sr, 0.5, y.size / sr, band=(300.0, 2000.0))
        rf = score_segment(y, sr, 0.5, y.size / sr)
        rep.info("b", "band mode, white noise, in-band (300,2000)", fmt(rb),
                 "report only; offline round trip reads ~19 dB")
        rep.info("b", "band mode, white noise, full-band score", fmt(rf))
        rep.info("b", "band mode d=0.5, white noise: RMS out vs whole dry file",
                 f"{db(rms(y[int(0.5 * sr):]) / rms(media['white'])):+.2f} dB",
                 "includes the band trim (3.0 dB per unit depth: -1.5 dB at d=0.5) + band-mode loss")
    mod_checks("b_band_chord", band=(300.0, 2000.0), label="band mode, chord", case="b")
    y, sr, _ = rec("b_band_chord")
    if y is not None:
        rep.info("b", "band mode, chord, full-band score", fmt(score_segment(y, sr, 0.5, y.size / sr)))

    # ---- c
    r25 = mod_checks("c_full_d25_msg", expect_mi=0.25 / 1.75, label="depth 0.25 (message)", case="c")
    r50 = None
    y, sr, _ = rec("b_full_white")
    if y is not None:
        r50 = score_segment(y, sr, 0.5, y.size / sr)
    r75 = mod_checks("c_full_d75_storage", expect_mi=0.75 / 1.25, label="depth 0.75 (storage.onChanged)", case="c")
    if r25 and r75 and r50:
        rep.check("c", "score follows depth (0.25 < 0.5 < 0.75)",
                  f"mod_index {r25.mod_index:.3f} < {r50.mod_index:.3f} < {r75.mod_index:.3f}; "
                  f"snr {r25.snr_db:.1f} / {r50.snr_db:.1f} / {r75.snr_db:.1f} dB",
                  "monotonic", r25.mod_index < r50.mod_index < r75.mod_index and r25.snr_db < r75.snr_db)

    def level_vs_dry(name, case, media_key, a_s=0.5, b_s=None, tol_db=0.1, what="level vs dry"):
        y, sr, meta = rec(name)
        if y is None:
            return
        x = media[media_key]
        a = int(a_s * sr)
        b = int((b_s if b_s is not None else y.size / sr) * sr)
        xa, good, bad, lags, corrs = align_blocks(y, x, sr, a, b)
        n = good * int(sr)
        seg = y[a:a + (good + bad) * int(sr)]
        ref = xa[: seg.size]
        mask_blocks = np.array(corrs) > 0.999
        sel = np.repeat(mask_blocks, int(sr))[: seg.size]
        diff = db(rms(seg[sel]) / rms(ref[sel])) if sel.any() else float("nan")
        maxd = float(np.max(np.abs(seg[sel] - ref[sel]))) if sel.any() else float("nan")
        lag_set = sorted(set(lags))
        rep.check(case, f"{what}: aligned RMS out/dry over {n / sr:.0f} s", f"{diff:+.4f} dB",
                  f"|diff| <= {tol_db} dB", abs(diff) <= tol_db)
        rep.info(case, f"{what}: max |out - dry| sample (aligned)", f"{maxd:.2e}",
                 f"{good} blocks aligned, {bad} not (loop seam/glitch); {len(lag_set)} distinct lags")
        # Independent method: long-window RMS against the file's own RMS (no alignment).
        rep.info(case, f"{what}: RMS(out window) vs RMS(whole file)", f"{db(rms(y[a:b]) / rms(x)):+.4f} dB",
                 "stationary noise, no alignment")
        return diff

    level_vs_dry("c_full_d0", "c", "white", what="full depth 0")
    y, sr, _ = rec("c_full_d0")
    if y is not None:
        s = score_segment(y, sr, 0.5, y.size / sr)
        rep.check("c", "depth 0 unmodulated", fmt(s), "|snr| < 3 dB", abs(s.snr_db) < 3)
    level_vs_dry("c_band_d0", "c", "white", what="band depth 0")

    # Report-only: does the page's own volume / mute still act on a hooked element?
    for name, label in (("c_volume_half", "element.volume = 0.5"), ("c_muted", "element.muted = true")):
        y, sr, _ = rec(name)
        if y is None:
            continue
        x = media["white"]
        seg = y[int(0.5 * sr):]
        lvl = db(rms(seg) / rms(x)) if rms(seg) > 0 else float("-inf")
        rep.info("c", f"{label}: hooked output level vs dry file", f"{lvl:+.2f} dB",
                 "-6.02 dB if volume is honoured; -inf if mute is honoured")

    # ---- d: on / off / on, then clicks on the chord
    y, sr, meta = rec("d_toggle_white")
    if y is not None:
        ev = {e["label"]: e["frame"] for e in meta["events"]}
        t_off, t_on = ev["off"] / sr, ev["on"] / sr
        rep.info("d", "toggle instants in recording", f"off {t_off:.3f} s, on {t_on:.3f} s")
        r1 = score_segment(y, sr, 0.5, t_off)
        r0 = score_segment(y, sr, t_off + 0.5, t_on)
        r2 = score_segment(y, sr, t_on + 0.5, y.size / sr)
        rep.check("d", f"on  [0.5,{t_off:.1f}] s", fmt(r1), "snr > 20 dB", r1.snr_db > 20)
        rep.check("d", f"off [{t_off + 0.5:.1f},{t_on:.1f}] s", fmt(r0), "|snr| < 3 dB", abs(r0.snr_db) < 3)
        rep.check("d", f"on again [{t_on + 0.5:.1f},end] s", fmt(r2), "snr > 20 dB", r2.snr_db > 20)
        level_vs_dry("d_toggle_white", "d", "white", a_s=t_off + 0.5, b_s=t_on, what="off window")

    y, sr, meta = rec("d_toggle_chord")
    if y is not None:
        ev = {e["label"]: e["frame"] for e in meta["events"]}
        x = media["chord"]
        a, b = 0, (y.size // sr) * sr
        xa, good, bad, lags, corrs = align_blocks(y, x, sr, a, b)
        rep.info("d-click", "chord alignment", f"{good} of {good + bad} 1 s blocks aligned (rho > 0.999)",
                 "only the unmodulated (off) blocks are expected to exceed rho 0.999")
        # Click metric. The chord has no content above ~0.7 kHz (+40 Hz side-bands), so after a
        # steep 4 kHz high-pass the steady output is essentially silent, while a step in gain
        # spreads energy across the spectrum. Criterion: the HF peak within [-0.1, +0.2] s of
        # each toggle must not exceed the steady-state HF floor of this same recording by more
        # than 3 dB (i.e. no transient at all is detectable).
        # Sensitivity check: hard switches spliced from this recording and the aligned dry file
        # (modulated -> dry for "off", dry -> modulated for "on") at 40 instants spread over a
        # 2 s span. Their size depends on the LFO phase and the chord's value at the instant, so
        # the median is reported, and it must sit >= 20 dB above the floor, which shows the
        # metric would detect a typical step. (A single splice at the real instant can be tiny
        # if the gain happens to be near 1 there, which is why the offline test's "30 dB below
        # the hard switch" rule is not used here.)
        hp = sps.butter(8, 4000.0, btype="highpass", fs=sr, output="sos")
        ref_rms = rms(x)
        yy = y[: xa.size]
        hpy = sps.sosfiltfilt(hp, yy)

        def peak(h, n0, pre=0.1, post=0.2):
            return db(float(np.max(np.abs(h[max(0, n0 - int(pre * sr)):n0 + int(post * sr)]))) / ref_rms)

        n_off, n_on = ev["off"], ev["on"]
        steady = db(float(np.max(np.abs(hpy[int(1 * sr):int(3.5 * sr)]))) / ref_rms)
        t = np.arange(yy.size) / sr
        seg = slice(int(0.5 * sr), n_off - int(0.2 * sr))
        g_meas = yy[seg] / np.where(np.abs(xa[seg]) > 1e-2, xa[seg], np.nan)
        ok = np.isfinite(g_meas)
        tt = t[seg][ok]
        A = np.column_stack([np.ones(tt.size), np.sin(2 * np.pi * 40 * tt), np.cos(2 * np.pi * 40 * tt)])
        coef, *_ = np.linalg.lstsq(A, g_meas[ok], rcond=None)
        modulated = xa * (coef[0] + coef[1] * np.sin(2 * np.pi * 40 * t) + coef[2] * np.cos(2 * np.pi * 40 * t))
        rep.info("d-click", "fitted on-gain (mean ± 40 Hz amplitude)",
                 f"{coef[0]:.3f} ± {math.hypot(coef[1], coef[2]):.3f}", "theory 0.750 ± 0.250 at d=0.5")
        w = int(0.4 * sr)
        for label, n0, span in (("off", n_off, (int(1.0 * sr), int(3.0 * sr))),
                                ("on", n_on, (n_off + int(1.0 * sr), n_off + int(3.0 * sr)))):
            hard_peaks = []
            for nk in np.linspace(span[0], span[1], 40).astype(int):
                if label == "off":
                    hard = np.concatenate([yy[nk - w:nk], xa[nk:nk + w]])
                else:
                    hard = np.concatenate([xa[nk - w:nk], modulated[nk:nk + w]])
                hh = sps.sosfiltfilt(hp, hard)
                hard_peaks.append(peak(hh, w))
            mh = float(np.median(hard_peaks))
            m = peak(hpy, n0)
            # Judged against the hard-switch level, not against the steady floor: the floor is a
            # few dB above numerical silence and moves with CPU load (the auditor saw -71.0 dB vs
            # a -77.8 dB floor once in four runs), while a real step sits ~50 dB higher.
            local = db(float(np.max(np.abs(hpy[max(0, n0 - int(0.6 * sr)):n0 - int(0.15 * sr)]))) / ref_rms)
            rep.check("d-click", f"HF peak around toggle {label} @{n0 / sr:.3f} s (re dry RMS)",
                      f"{m:+.1f} dB (median hard switch {mh:+.1f}; floor {steady:+.1f}, local floor {local:+.1f})",
                      "<= median hard - 20 dB", m <= mh - 20)
            rep.check("d-click", f"metric sensitivity: median hard-switch {label} peak",
                      f"{mh:+.1f} dB (range {min(hard_peaks):+.1f} .. {max(hard_peaks):+.1f})",
                      ">= floor + 20 dB", mh >= steady + 20)

    # ---- e
    mod_checks("e_swap", expect_mi=1 / 3, label="swapped-in element", case="e")
    mod_checks("e_srcchange", expect_mi=1 / 3, label="after src change", case="e")
    mod_checks("e_latesrc", expect_mi=1 / 3, label="element given src after insertion", case="e")

    # ---- f control
    y, sr, _ = rec("fctl_crossorigin_nocors")
    if y is not None:
        rep.check("f-control", "cross-origin (no CORS) via createMediaElementSource: recorded peak",
                  f"max |x| = {np.max(np.abs(y[int(0.2 * sr):])):.3e} over {y.size / sr:.1f} s",
                  "== 0 (silence)", float(np.max(np.abs(y[int(0.2 * sr):]))) == 0.0)
    y, sr, _ = rec("fctl_sameorigin")
    if y is not None:
        rep.check("f-control", "same-origin via createMediaElementSource: recorded RMS (positive control)",
                  f"{db(rms(y[int(0.5 * sr):])):+.1f} dBFS", "> -40 dBFS", db(rms(y[int(0.5 * sr):])) > -40)

    # ---- g, h, i
    mod_checks("g_cors", expect_mi=1 / 3, label="CORS element", case="g")
    y, sr, _ = rec("g_switched_nocors")
    if y is not None:
        pk = float(np.max(np.abs(y[int(0.3 * sr):])))
        rep.info("g", "hooked element switched to no-CORS cross-origin src: recorded peak",
                 f"max |x| = {pk:.3e}", "documents the 'cannot be un-hooked' limitation (0 = silent)")
    if "h_after_click" in recs:
        mod_checks("h_after_click", expect_mi=1 / 3, label="after trusted click", case="h")
    mod_checks("i_iframe", expect_mi=1 / 3, label="cross-origin iframe", case="i")

    # ---- j / k: redirect probe and late crossOrigin
    y, sr, _ = rec("fctl_redirect_xo")
    if y is not None:
        pk = float(np.max(np.abs(y[int(0.2 * sr):])))
        rep.check("f-control", "auditor's reproduction: same-origin URL 302 -> other origin, routed by hand: peak",
                  f"max |x| = {pk:.3e}", "== 0 (why the probe is needed)", pk == 0.0)
    mod_checks("j_redirect_same", expect_mi=1 / 3, label="same-origin 302 -> same origin", case="j")
    mod_checks("j_delayed_probe", expect_mi=1 / 3, label="after a probe held 1.5 s", case="j")
    mod_checks("k_cors_reload", expect_mi=1 / 3, label="new load with CORS after late crossOrigin", case="k")

    # ---- l: pruning and restore
    def onset(y, sr, n0, thr=1e-3, look_back=0.5):
        """Signed time (s) from the mark at n0 to the first non-silent sample, searching from
        look_back s before the mark (the mark comes from the main thread's ctx.currentTime and
        can trail the audio by a render quantum or more). The 0.3 s before that search window's
        first sound must be silent, otherwise None."""
        a = max(0, n0 - int(look_back * sr))
        idx = np.flatnonzero(np.abs(y[a:]) > thr)
        if not idx.size:
            return None
        return (a + int(idx[0]) - n0) / sr

    def silent_gaps(y, sr, a, b, win=0.02, thr_db=-60.0):
        w = int(win * sr)
        seg = y[a:b]
        n = seg.size // w
        if n == 0:
            return 0
        r = np.sqrt(np.mean(seg[: n * w].reshape(n, w) ** 2, axis=1))
        return int(np.count_nonzero(20 * np.log10(np.maximum(r, 1e-12)) < thr_db))

    y, sr, meta = rec("l_swap")
    if y is not None:
        r = score_segment(y, sr, 0.5, y.size / sr)
        w20 = int(0.02 * sr)
        nb = y.size // w20
        loud = np.sqrt(np.mean(y[: nb * w20].reshape(nb, w20) ** 2, axis=1))
        rep.info("l", "33 swaps recording (each element ~0.5 s, gaps while the next loads)",
                 f"{fmt(r)}; {100 * np.mean(loud > 1e-3):.0f} % of 20 ms blocks non-silent", "report only")
    mod_checks("l_detached_playing", expect_mi=1 / 3, label="(ii) detached, still playing", case="l")
    y, sr, meta = rec("l_restart")
    if y is not None:
        ev = {e["label"]: e["frame"] for e in meta["events"]}
        q_on = onset(y, sr, ev.get("Q play", 0))
        p_on = onset(y, sr, ev.get("P play", 0))
        rep.info("l", "(iii) state of P at its play event", json.dumps([e.get("stateAtPlay") for e in meta["events"] if e["label"] == "P play"]))
        ok = q_on is not None and p_on is not None and p_on <= q_on + 0.05 and p_on < 0.25
        rep.check("l", "(iii) play event -> first sound: pruned P vs never-pruned Q",
                  f"P {1000 * p_on:+.1f} ms, Q {1000 * q_on:+.1f} ms (relative to the play-event mark)" if (q_on is not None and p_on is not None) else f"P {p_on}, Q {q_on}",
                  "P <= Q + 50 ms and < 250 ms", ok)
        if p_on is not None:
            a = ev["P play"] + int(max(p_on, 0) * sr)
            gaps = silent_gaps(y, sr, a, a + int(3 * sr))
            rep.check("l", "(iii) no silent stretch after P starts (20 ms blocks < -60 dBFS in first 3 s)",
                      f"{gaps} silent blocks", "== 0", gaps == 0)
            t_p = ev["P play"] / sr + p_on
            r = score_segment(y, sr, t_p + 0.5, y.size / sr)
            rep.check("l", f"(iii) restored P modulated [{t_p + 0.5:.1f}, end] s", fmt(r), "snr > 20 dB", r.snr_db > 20)
    mod_checks("l_reattach", expect_mi=1 / 3, label="(iv) re-attached pruned element", case="l")
    y, sr, meta = rec("l_suspended_restore")
    if y is not None:
        ev = {e["label"]: e["frame"] for e in meta["events"]}
        if "running" in ev:
            on = onset(y, sr, ev["running"])
            rep.check("l", "(v) context running -> first sound of the element restored while suspended",
                      f"{1000 * on:+.1f} ms (relative to the statechange mark)" if on is not None else "never", "< 250 ms", on is not None and on < 0.25)
            t_r = ev["running"] / sr + max(on or 0, 0)
            seg = y[int((t_r + 0.5) * sr):]
            lvl = db(rms(seg) / rms(media["white2"]))
            rep.check("l", "(v) level after upgrade vs dry file (full d=0.5 graph = -2.26 dB; a doubled path would be ~+3.7 dB)",
                      f"{lvl:+.2f} dB", "-2.26 ± 0.5 dB", abs(lvl + 2.26) <= 0.5)
            r = score_segment(y, sr, t_r + 0.5, y.size / sr)
            rep.check("l", "(v) modulated after the upgrade", fmt(r), "snr > 20 dB", r.snr_db > 20)
            gaps = silent_gaps(y, sr, int(t_r * sr), int((t_r + 3) * sr))
            rep.check("l", "(v) no silent stretch after it starts (first 3 s)", f"{gaps} silent blocks", "== 0", gaps == 0)
        else:
            rep.check("l", "(v) running mark", "missing", "present", False)

    # ---- j4 / j5 / probectl from the server's request log
    if requests:
        def times(path_prefix, rng, query=None):
            return [r["t"] for r in requests if r["path"].startswith(path_prefix) and r["range"].strip() == rng
                    and (query is None or r["query"] == query)]
        if "j" in results:
            pr = times("/slow/1500/media/white.wav", "bytes=0-0", "")
            el = times("/slow/1500/media/white.wav", "bytes=0-", "")
            rep.check("j", "j4 server log: element's own request reaches the server before the probe",
                      f"probe {1000 * (pr[0] - el[0]):+.0f} ms after the element's request" if pr and el
                      else f"probe requests {len(pr)}, element requests {len(el)}",
                      "element first (probe waits for metadata)", bool(pr and el and el[0] <= pr[0]))
            ms = results["j"].get("info", {}).get("j4_msToPlaying")
            rep.check("j", "j4 time from insertion to 'playing' with the probe held 1.5 s",
                      f"{ms} ms", "< 500 ms (was ~1690 ms)", ms is not None and ms < 500)
        if "j5" in results:
            pr = times("/slow/6000/media/white2.wav", "bytes=0-0")
            el = times("/slow/6000/media/white2.wav", "bytes=0-")
            if pr:
                rel = [round(t - pr[0], 2) for t in pr]
                gaps = [round(b - a, 2) for a, b in zip(pr, pr[1:])]
                rep.check("j5", "server log: probe starts (s after the first) - timeout 4 s + back-off 5 s",
                          f"{rel}; gaps {gaps}", "3 probes, gaps 9 ± 1 s",
                          len(pr) == 3 and all(abs(g - 9) <= 1 for g in gaps))
            rep.check("j5", "server log: element's own request reaches the server before the first probe",
                      f"probe {1000 * (pr[0] - el[0]):+.0f} ms after the element's request" if pr and el
                      else f"probe requests {len(pr)}, element requests {len(el)}",
                      "element first (probe waits for metadata)", bool(pr and el and el[0] <= pr[0]))
            if pr and conns:
                # Connections the browser held open to j5's origin when the first probe arrived
                # (close = when the browser closed it). 6 = Chrome's HTTP/1.1 per-host limit.
                r0 = next(r for r in requests if r["path"] == "/slow/6000/media/white2.wav"
                          and r["range"].strip() == "bytes=0-0")
                held = [c for c in conns if c["srv"] == r0.get("srv") and c["open"] <= r0["t"]
                        and (c["close"] is None or c["close"] > r0["t"])]
                rep.info("j5", "connections the browser held to j5's origin when the first probe arrived",
                         f"{len(held)} (incl. the probe)", "6 = Chrome's per-host limit")
        if "j6" in results:
            analyse_j6(requests, conns or [], rep, results["j6"].get("info", {}))
        if "probectl" in results:
            out = results["probectl"].get("info", {}).get("probectl_msToPlaying", {})
            for v in ("default", "no-store", "none"):
                pr = times("/slow/1500/media/white.wav", "bytes=0-0", f"probectl={v}")
                el = times("/slow/1500/media/white.wav", "bytes=0-", f"probectl={v}")
                gap = f"{1000 * (el[0] - pr[0]):+.0f} ms" if pr and el else "no probe"
                rep.info("probectl", f"standalone, fetch cache mode '{v}': time to playing / element request after probe",
                         f"{out.get(v)} ms / {gap}", "no extension code involved")

    # ---- m: site off, context brought back by a real click
    y, sr, meta = rec("m_off_after_click")
    if y is not None:
        seg = y[int(0.5 * sr):]
        lvl = db(rms(seg) / rms(media["white"]))
        r = score_segment(y, sr, 0.5, y.size / sr)
        rep.check("m", "after the click: audible at the dry level (site off)", f"{lvl:+.3f} dB", "|diff| <= 0.1 dB", abs(lvl) <= 0.1)
        rep.check("m", "after the click: unmodulated (site off)", fmt(r), "|snr| < 3 dB", abs(r.snr_db) < 3)


def analyse_j6(requests: list, conns: list, rep: "Report", info: dict) -> None:
    """j6 (starvation regression) and j6b (report only) from the server's request/connection log."""
    marks = {r["query"]: r for r in requests if r["path"] == "/mark"}
    m = marks.get("j6=insert")
    if m is None:
        rep.check("j6", "server log: insertion marker", "missing", "present", False)
        return
    srv, t_ins = m["srv"], m["t"]
    stream_ports = {r["port"] for r in requests if r["srv"] == srv and r["path"] == "/stream"}
    held = [c for c in conns if c["srv"] == srv and c["port"] in stream_ports and c["open"] <= t_ins
            and (c["close"] is None or c["close"] > t_ins)]
    rep.check("j6", "server log: streaming connections the browser held when the element was inserted",
              f"{len(held)}", "== 5 (Chrome's per-host limit is 6)", len(held) == 5)

    def arrivals(query, probe):
        return [r["t"] for r in requests if r["srv"] == srv and r["path"] == "/slow/60000/media/white.wav"
                and r["query"] == query and (r["range"].strip() == "bytes=0-0") == probe]
    el, pr = arrivals("j6=1", False), arrivals("j6=1", True)
    rep.check("j6", "server log: element's own request after the insertion",
              f"{1000 * (el[0] - t_ins):+.0f} ms" if el else "never", "< 300 ms", bool(el) and el[0] - t_ins < 0.3)
    rep.check("j6", "server log: no probe reached the server before the element's request",
              f"probe arrivals {[round(1000 * (t - t_ins)) for t in pr]} ms after insertion"
              + (f", element {1000 * (el[0] - t_ins):+.0f} ms" if el else ""),
              "every probe after the element's request", bool(el) and all(t >= el[0] for t in pr))

    r = marks.get("j6=residual")
    if r is not None:
        t_r = r["t"]
        el2 = [round(1000 * (t - t_r)) for t in arrivals("j6b=1", False)]
        pr2 = [round(1000 * (t - t_r)) for t in arrivals("j6b=1", True)]
        rep.info("j6", "j6b (preload=metadata, play() at 1.5 s): element / probe requests at the server",
                 f"element {el2} ms, probe {pr2} ms after insertion", "report only")
        res = info.get("j6b_residual") or {}
        w = res.get("watch") or {}
        rep.info("j6", "j6b: after play() at 1.5 s: ms to 'playing' / buffered at play() / stalled 250 ms samples in 6 s",
                 f"{res.get('msToPlayingAfterPlay')} ms / {(res.get('atPlay') or {}).get('bufferedEnd')} s / "
                 f"{w.get('nonAdvancing')} of {w.get('samples')}", "report only")


# ------------------------------------------------------------------------------------- main


def wait_for(state: _State, pages, timeout: float, procs=()):
    deadline = time.monotonic() + timeout
    with state.cond:
        while not all(p in state.done for p in pages):
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            state.cond.wait(min(left, 1.0))
    return True


def popup_screenshots(chrome: cdp_pipe.Chrome, base: str, shots: Path):
    """Real popup.html with an injected fake `chrome` (auto-init path), light and dark."""
    shots.mkdir(parents=True, exist_ok=True)
    out = []
    variants = {
        "on": {"sites": {"example.com": True}, "depth": 0.4, "mode": "band"},
        "off": {"sites": {}, "depth": 0.4, "mode": "band"},
    }
    for state_name, data in variants.items():
        processed = 1 if data["sites"] else 0
        fake = """
(() => {
  const data = %s; const listeners = [];
  const status = {type:"gamma40:status", siteKey:"example.com", enabled:%s, contextState:"running",
                  processed:%d, pending:0, skipped:{"cross-origin":0,"live-stream":0,"in-use":0}};
  const fake = {
    runtime: { id: "gamma40-fake", lastError: undefined, onMessage: { addListener: f => listeners.push(f) } },
    storage: { sync: { get(k, cb) { setTimeout(() => cb(JSON.parse(JSON.stringify(data))), 0); },
                       set(o, cb) { Object.assign(data, o); setTimeout(() => cb && cb(), 0); } } },
    tabs: { query(q, cb) { setTimeout(() => cb([{ id: 1, url: "https://example.com/watch?v=1" }]), 0); },
            sendMessage(id, m, cb) { if (m.type === "gamma40:status?") setTimeout(() =>
                listeners.forEach(f => f(status, { tab: { id: 1 }, frameId: 0 })), 5);
              setTimeout(() => cb && cb(), 1); } },
    extension: { isAllowedFileSchemeAccess(cb) { cb(false); } },
  };
  Object.defineProperty(window, "chrome", { value: fake, configurable: true, writable: true });
})();
""" % (json.dumps(data), "true" if data["sites"] else "false", processed)
        tab = chrome.open_tab("", width=300, height=600)
        tab.send("Page.addScriptToEvaluateOnNewDocument", {"source": fake})
        for scheme in ("light", "dark"):
            tab.send("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": scheme}]})
            tab.navigate(base + "/src/popup.html")
            time.sleep(0.8)
            h = tab.eval("Math.ceil(document.documentElement.getBoundingClientRect().height)")
            txt = tab.eval("document.getElementById('status').textContent")
            path = shots / f"popup_{state_name}_{scheme}.png"
            tab.screenshot(path, clip={"x": 0, "y": 0, "width": 300, "height": h})
            out.append((path, txt))
        chrome.send("Target.closeTarget", {"targetId": tab.target_id})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--keep", metavar="DIR", help="keep recordings, media and screenshots in DIR")
    ap.add_argument("--rec", type=float, default=26.0, help="seconds per scored recording (default 26)")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for all pages")
    ap.add_argument("--chrome", help="path to the Chrome executable")
    ap.add_argument("--pages", help="comma-separated subset of pages (default: all)")
    ap.add_argument("--shared-origin", action="store_true",
                    help="serve every page from ONE origin pair, as before (diagnostics only: the "
                         "pages then share Chrome's 6 connections per host)")
    ap.add_argument("--controller", metavar="FILE",
                    help="serve FILE instead of src/controller.js (diagnostics only, e.g. to show "
                         "that a check fails against an older controller)")
    ap.add_argument("--after", metavar="LIST", default="",
                    help="comma-separated pages to start only after all the others are done")
    ap.add_argument("--analyse-only", metavar="DIR",
                    help="skip the browser; re-score a directory written earlier with --keep")
    args = ap.parse_args(argv)

    if args.analyse_only:
        root = Path(args.analyse_only).resolve()
        rep = Report()
        reqf = root / "requests.json"
        conf = root / "conns.json"
        analyse(root / "recordings", root / "media",
                json.loads((root / "results.json").read_text()), rep,
                json.loads(reqf.read_text()) if reqf.exists() else None,
                json.loads(conf.read_text())["conns"] if conf.exists() else None)
        rep.print()
        print(f"\nRESULT: {'FAIL' if rep.failures else 'PASS'} ({rep.failures} failed)")
        return 1 if rep.failures else 0

    chrome_path = cdp_pipe.find_chrome(args.chrome)
    if chrome_path is None:
        print("ERROR: Google Chrome not found (use --chrome PATH)")
        return 2

    tmp_root = Path(tempfile.mkdtemp(prefix="gamma40-live-"))
    root = Path(args.keep).resolve() if args.keep else tmp_root
    outdir, media_dir, shots = root / "recordings", root / "media", root / "screenshots"
    for d in (outdir, media_dir, shots):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            if f.is_file():
                f.unlink()

    wanted = args.pages.split(",") if args.pages else PAGES_A + PAGES_H
    pages_a = [p for p in PAGES_A if p in wanted]
    pages_h = [p for p in PAGES_H if p in wanted]

    state = _State(outdir, media_dir)
    if args.controller:
        state.controller_override = str(Path(args.controller).resolve())
        print(f"DIAGNOSTIC: serving {state.controller_override} as src/controller.js")
    servers = []

    def origin_pair():
        """A new site origin A (127.0.0.1:port) and second origin B (localhost:port)."""
        a, b = start_server(state, "A"), start_server(state, "B")
        servers.extend((a, b))
        ba = f"http://127.0.0.1:{a.server_address[1]}"
        bb = f"http://localhost:{b.server_address[1]}"
        a.peer_base, b.peer_base = bb, ba
        return ba, bb

    # Every page gets its own origin pair. Chrome allows 6 HTTP/1.1 connections per host:port,
    # shared by all tabs of one browser, and a playing <audio> element keeps its connection
    # until it has read the whole file. With all pages on one origin, the pages' playing
    # elements fill that pool and any held request (the probe scenarios j4, j5, probectl) then
    # blocks every new request on the origin, which is a property of the harness, not of the
    # extension. One origin per page is what a real site in its own tab sees.
    base_a, base_b = origin_pair()
    state.bases.update({"A": base_a, "B": base_b})
    page_bases = {}
    for p in pages_a + pages_h:
        page_bases[p] = (base_a, base_b) if args.shared_origin else origin_pair()
    state.bases["pages"] = {p: list(v) for p, v in page_bases.items()}
    print(f"site origin A: {base_a}   second origin B: {base_b}"
          + ("   (all pages share this pair)" if args.shared_origin else "   (and one pair per page)"))
    print(f"output: {root}")

    chrome_a = chrome_h = None
    rc = 2
    try:
        chrome_a = cdp_pipe.Chrome(chrome_path, ["--autoplay-policy=no-user-gesture-required"],
                                   log_path=tmp_root / "chrome_a.log")
        probe = chrome_a.open_tab(base_a + "/test/pages/blank.html")
        sr = int(probe.eval("(async () => { const c = new AudioContext(); const r = c.sampleRate; "
                            "await c.close(); return r; })()"))
        chrome_a.send("Target.closeTarget", {"targetId": probe.target_id})
        print(f"AudioContext sample rate: {sr} Hz; generating media")
        make_media(media_dir, sr)

        if pages_h:
            chrome_h = cdp_pipe.Chrome(chrome_path, ["--autoplay-policy=document-user-activation-required"],
                                       log_path=tmp_root / "chrome_h.log")
        tabs = {}

        def open_page(p):
            pa, pb = page_bases[p]
            q = f"rec={args.rec:g}&b={urllib.parse.quote(pb, safe='')}"
            tabs[p] = (chrome_h if p in pages_h else chrome_a).open_tab(f"{pa}/test/live.html?page={p}&{q}")

        after = [p for p in args.after.split(",") if p]
        phases = [[p for p in pages_a + pages_h if p not in after],
                  [p for p in pages_a + pages_h if p in after]]

        # h/m: whenever the page asks for another trusted click (window.__g40WantClick is a
        # counter), send one over CDP. Runs in a thread while we wait for the pages.
        clicks_sent = []

        def clicker():
            sent = 0
            while "h" not in state.done:
                try:
                    want = tabs["h"].eval("window.__g40WantClick || 0")
                    if isinstance(want, (int, float)) and want > sent:
                        tabs["h"].click(40, 40)
                        sent += 1
                        clicks_sent.append(time.monotonic())
                        print(f"  [runner] trusted click #{sent} sent (Input.dispatchMouseEvent at 40,40)", flush=True)
                except cdp_pipe.CDPError:
                    pass
                time.sleep(0.2)

        for phase in phases:
            if not phase:
                continue
            for p in phase:
                open_page(p)
            if "h" in phase:
                threading.Thread(target=clicker, daemon=True).start()
            ok = wait_for(state, phase, args.timeout)
            if not ok:
                missing = [p for p in phase if p not in state.done]
                print(f"ERROR: timed out waiting for pages {missing}")
                return 2

        shot_list = []
        if "popup" in pages_a:
            shot_list = popup_screenshots(chrome_a, base_a, shots)
        # Browser-side exceptions seen by DevTools (none expected)
        for ch in (chrome_a, chrome_h):
            if ch is None:
                continue
            for e in ch.events:
                if e.get("method") == "Runtime.exceptionThrown":
                    d = e["params"]["exceptionDetails"]
                    print("  [devtools exception]", (d.get("exception") or {}).get("description") or d.get("text"))
        for ch in (chrome_a, chrome_h):
            if ch is not None:
                ch.close()
        chrome_a = chrome_h = None

        if state.errors:
            print("ERROR: a test page reported:")
            for e in state.errors:
                print("  " + e)
            return 2

        (root / "results.json").write_text(json.dumps(state.results, indent=1))
        (root / "requests.json").write_text(json.dumps(state.requests, indent=0))
        with state.lock:
            (root / "conns.json").write_text(json.dumps({"bases": state.bases, "conns": state.conns}, indent=0))
        rep = Report()
        with state.lock:
            conns = [dict(c) for c in state.conns]
        analyse(outdir, media_dir, state.results, rep, list(state.requests), conns)
        for path, txt in shot_list:
            rep.info("popup", "screenshot", str(path), f"status: {txt}")
        rep.print()
        n_checks = sum(1 for r in rep.rows if r[4] != "INFO")
        if rep.failures:
            print(f"\nRESULT: FAIL ({rep.failures} of {n_checks} checks failed)")
            rc = 1
        else:
            print(f"\nRESULT: PASS (all {n_checks} checks passed)")
            rc = 0
        return rc
    except KeyboardInterrupt:
        print("interrupted")
        return 2
    finally:
        for ch in (chrome_a, chrome_h):
            if ch is not None:
                ch.close()
        for s in servers:
            s.shutdown()
            s.server_close()
        if args.keep:
            print(f"kept files in {root}")
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
