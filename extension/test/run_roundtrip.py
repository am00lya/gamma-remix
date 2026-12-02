#!/usr/bin/env python3
"""Round-trip acceptance test for the gamma40 extension audio graph.

1. Serves ``extension/`` on 127.0.0.1 (free port) with a stdlib HTTP server that also accepts
   ``POST /upload?name=...`` (files into the output dir), ``POST /log``, ``POST /error`` and
   ``POST /done`` from the test page.
2. Launches headless Google Chrome (throwaway ``--user-data-dir``) at ``test/roundtrip.html``,
   which renders seeded signals through ``Gamma40Graph`` in an ``OfflineAudioContext`` and
   uploads 32-bit float WAVs plus ``meta.json``. With ``--no-launch`` it only prints the URL
   and waits for a browser you open yourself.
3. Shuts Chrome down (always, also on error/timeout) and scores every file with
   ``gamma40.verify`` and plain numpy level measurements, prints a table, and exits 0 when
   every assertion passes, 1 when any fails, 2 on an infrastructure error (timeout, page
   error, Chrome failure).

Usage (from the repo root):
    .venv/bin/python extension/test/run_roundtrip.py [--keep DIR] [--no-launch] [--timeout S]

The checks measure properties of the audio only.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT_DIR = HERE.parent
REPO_ROOT = EXT_DIR.parent
PAGE_PATH = "/test/roundtrip.html"

DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CHROME_CANDIDATES = [
    DEFAULT_CHROME,
    "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
]

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")


def find_chrome(explicit: str | None = None) -> str | None:
    """Path of a Chrome/Chromium executable, or None."""
    for cand in ([explicit] if explicit else []) + CHROME_CANDIDATES:
        if not cand:
            continue
        if os.path.isabs(cand):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        else:
            found = shutil.which(cand)
            if found:
                return found
    return None


# ----------------------------------------------------------------------------------- server


class _State:
    def __init__(self, outdir: Path):
        self.outdir = outdir
        self.done = threading.Event()
        self.errors: list[str] = []
        self.logs: list[str] = []
        self.uploads: list[str] = []
        self.lock = threading.Lock()
        self.verbose = True


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
        ".html": "text/html",
        ".css": "text/css",
        ".json": "application/json",
        ".wav": "audio/wav",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        "": "application/octet-stream",
    }

    state: _State  # set on the subclass

    def log_message(self, fmt, *args):  # quiet
        pass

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

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        chunks, left = [], length
        while left > 0:
            chunk = self.rfile.read(min(left, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            left -= len(chunk)
        return b"".join(chunks)

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        st = self.state
        try:
            body = self._body()
        except Exception as exc:  # pragma: no cover - network failure
            self._reply(400, f"bad body: {exc}")
            return
        if url.path == "/upload":
            q = urllib.parse.parse_qs(url.query)
            name = (q.get("name") or [""])[0]
            if not _SAFE_NAME.match(name) or ".." in name or "/" in name or "\\" in name:
                self._reply(400, "bad name")
                with st.lock:
                    st.errors.append(f"rejected upload name {name!r}")
                return
            dest = st.outdir / name
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(body)
            os.replace(tmp, dest)
            with st.lock:
                st.uploads.append(name)
            self._reply(200)
        elif url.path == "/log":
            msg = body.decode("utf-8", "replace")
            with st.lock:
                st.logs.append(msg)
            if st.verbose:
                print(f"  [page] {msg}", flush=True)
            self._reply(200)
        elif url.path == "/error":
            msg = body.decode("utf-8", "replace") or "(empty error message)"
            with st.lock:
                st.errors.append(msg)
            print(f"  [page ERROR] {msg}", flush=True)
            self._reply(200)
            st.done.set()
        elif url.path == "/done":
            self._reply(200)
            st.done.set()
        else:
            self._reply(404, "unknown endpoint")


def start_server(outdir: Path, port: int = 0):
    state = _State(outdir)
    handler = type("BoundHandler", (Handler,), {"state": state})
    handler = functools.partial(handler, directory=str(EXT_DIR))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    httpd.daemon_threads = True
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    return httpd, state


# ----------------------------------------------------------------------------------- chrome


def launch_chrome(chrome: str, url: str, profile_dir: Path, log_path: Path) -> subprocess.Popen:
    args = [
        chrome,
        "--headless=new",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-gpu",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-sync",
        "--disable-default-apps",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
        "--disable-backgrounding-occluded-windows",
        "--metrics-recording-only",
        "--password-store=basic",
        "--use-mock-keychain",
        "--mute-audio",
        "--autoplay-policy=no-user-gesture-required",
        "--remote-debugging-port=0",  # keeps headless Chrome alive on the page
        url,
    ]
    log = open(log_path, "wb")
    return subprocess.Popen(
        args, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True
    )


def stop_chrome(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    for sig, wait in ((signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            break
        except subprocess.TimeoutExpired:
            continue
    # Any helper still in the group gets a final SIGKILL.
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


# --------------------------------------------------------------------------------- analysis


def db(x: float) -> float:
    return 20.0 * math.log10(x) if x > 0 else float("-inf")


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str, str, str]] = []
        self.failures = 0

    def check(self, case: str, what: str, value: str, criterion: str, ok: bool | None):
        res = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        if ok is False:
            self.failures += 1
        self.rows.append((case, what, value, criterion, res))

    def info(self, case: str, what: str, value: str, note: str = ""):
        self.check(case, what, value, note, None)

    def print(self):
        head = ("case", "check", "value", "criterion", "result")
        widths = [max(len(r[i]) for r in self.rows + [head]) for i in range(5)]
        line = "  ".join("-" * w for w in widths)
        print(line)
        print("  ".join(h.ljust(w) for h, w in zip(head, widths)))
        print(line)
        prev = None
        for r in self.rows:
            if prev is not None and r[0] != prev:
                print()
            prev = r[0]
            print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
        print(line)


def analyse(outdir: Path) -> int:
    import numpy as np
    from scipy import signal as sps

    from gamma40 import audio_io, modulate, verify

    meta = json.loads((outdir / "meta.json").read_text())
    sr = int(meta["sampleRate"])
    tc = float(meta["timeConstant"])
    cases = {c["name"]: c for c in meta["cases"]}
    rep = Report()

    print(f"\nrendered by: {meta.get('userAgent')}")
    print(f"files in: {outdir}\n")

    cache: dict[str, np.ndarray] = {}

    def load(name: str) -> np.ndarray:
        if name not in cache:
            x, file_sr = audio_io.read_audio(outdir / name)
            if file_sr != sr:
                raise RuntimeError(f"{name}: sample rate {file_sr} != {sr}")
            cache[name] = np.asarray(x, dtype=np.float64)
        return cache[name]

    def io(case: str):
        c = cases[case]
        x, y = load(c["inputFile"]), load(c["file"])
        if x.shape != y.shape:
            raise RuntimeError(f"{case}: input {x.shape} vs output {y.shape}")
        return c, x, y

    def rms(a):
        return float(np.sqrt(np.mean(np.square(a)))) if a.size else 0.0

    def score(case: str, freq=40.0, band=None):
        return verify.score_file(outdir / cases[case]["file"], freq=freq, band=band)

    def fmt_score(r) -> str:
        return f"snr {r.snr_db:6.2f} dB  mod_index {r.mod_index:.4f}"

    # ---- assertion 4 for every case: output RMS and peak never above the input's
    REL_TOL = 1e-6  # float32 rounding only
    # (The full-scale "hot" inputs are measured separately below, report-only.)
    for name in cases:
        if cases[name].get("hot"):
            continue
        c, x, y = io(name)
        r_rms = rms(y) / rms(x)
        r_pk = float(np.max(np.abs(y)) / np.max(np.abs(x)))
        rep.check(name, "out/in RMS", f"{db(r_rms):+8.3f} dB", "<= 0 dB", r_rms <= 1 + REL_TOL)
        rep.check(name, "out/in peak", f"{db(r_pk):+8.3f} dB", "<= 0 dB", r_pk <= 1 + REL_TOL)

    # ---- the browser render vs an independent float64 numpy model of the contract graph
    # (RBJ band-pass biquad as specified for BiquadFilterNode, LFO = sin(2*pi*f*t) from t = 0).
    # Differences come only from float32 processing and Chrome's wavetable oscillator, so a
    # relative RMS error below 1e-3 (-60 dB) means the browser builds exactly the intended graph.
    def model_output(x, params):
        d, f = params["depth"], params["freq"]
        lo, hi = params["band"]
        n = np.arange(x.size)
        s = np.sin(2 * np.pi * f * n / sr)
        if params["mode"] == "full":
            return x * ((1 - d / 2) + (d / 2) * s)
        f0 = math.sqrt(lo * hi)
        q = f0 / (hi - lo)
        w0 = 2 * math.pi * f0 / sr
        al = math.sin(w0) / (2 * q)
        bp = sps.lfilter([al, 0.0, -al], [1 + al, -2 * math.cos(w0), 1 - al], x)
        c = 10.0 ** (-params.get("bandTrimDb", 0.0) * d / 20.0)  # band-mode output trim
        return c * x + c * (-d / 2 + (d / 2) * s) * bp

    for name in ("white_full_d50", "white_band_d50", "pink_full_d50", "pink_band_d50",
                 "chord_full_d50", "chord_band_d50", "white_full_d50_sham37",
                 "white_band_d50_notrim", "hotwhite_band_d40", "hotwhite_band_d40_notrim"):
        c, x, y = io(name)
        err = rms(y - model_output(x, c["params"])) / rms(x)
        rep.check(name, "browser vs numpy model of graph", f"rel RMS err {err:.2e}",
                  "< 1e-3", err < 1e-3)

    # Short-window levels: the "never louder" property is a steady-state (spectral) one; over
    # very short windows the band-pass's memory can let a few ms come out slightly louder.
    for name in ("white_band_d50", "pink_band_d50", "chord_band_d50",
                 "white_full_d50", "pink_full_d50", "chord_full_d50"):
        c, x, y = io(name)
        parts = []
        for w_s in (0.005, 0.025, 0.1):
            w = int(w_s * sr)
            k = np.ones(w)
            ey = np.convolve(y * y, k, "valid")[:: w // 2]
            ex = np.convolve(x * x, k, "valid")[:: w // 2]
            parts.append(f"{w_s * 1000:g} ms {10 * math.log10(float(np.max(ey / ex))):+.3f}")
        rep.info(name, "max short-window out/in level", " | ".join(parts) + " dB",
                 "windows hop by half")

    # ---- 1. full mode, depth 0.5, white noise 60 s
    r = score("white_full_d50")
    rep.check("white_full_d50", "full-band score", fmt_score(r), "snr > 20 dB", r.snr_db > 20)
    rep.info("white_full_d50", "mod_index vs theory", f"{r.mod_index:.4f}", "theory d/(2-d) = 0.3333")

    # ---- audio-band pink noise. Full mode is asserted (> 20 dB): Phase 1 measured ~22.4 dB for
    # this carrier, i.e. ~2.4 dB above the threshold, about 4-5x the 0.5 dB standard deviation
    # of the 60 s estimator.
    rp = score("pink_full_d50")
    rep.check("pink_full_d50", "full-band score", fmt_score(rp), "snr > 20 dB", rp.snr_db > 20)

    # ---- 2. band mode, depth 0.5 (revised by the conductor).
    # The browser band mode is ONE 2nd-order band-pass biquad centred at sqrt(300*2000) = 775 Hz
    # with Q = 775/1700 ~ 0.456: it is only -3 dB at 300 and 2000 Hz (with +-45 deg phase), so
    # content away from the centre is only partly modulated, and the in-band score on broadband
    # noise is lower than the Python band mode (a 4th-order zero-phase Butterworth split, which
    # modulates the whole band fully). What we assert, therefore:
    #   a. on the SAME noise, browser in-band snr within 3.0 dB of the Python reference and
    #      browser mod_index >= 0.70 x the reference's (white and pink);
    #   b. an absolute regression floor on white noise, in-band: snr > 17 dB;
    #   c. on the steady chord, in-band: snr > 20 dB;
    #   d. an INFO row stating plainly where band mode on noise stands relative to 20 dB.
    BAND = (300.0, 2000.0)

    def python_band_ref(input_key: str, label: str):
        x = load(meta["inputs"][input_key]["file"])
        yref = modulate.modulate_band(x, sr, 0.5)
        tmp = outdir / f"pyref_{input_key}_band_d50.wav"
        audio_io.write_audio(tmp, yref, sr, subtype="FLOAT")
        a = verify.score_file(tmp, freq=40.0, band=BAND)
        b = verify.score_file(tmp, freq=40.0)
        rep.info(label, "Python ref band, band=(300,2000)", fmt_score(a))
        rep.info(label, "Python ref band, full-band", fmt_score(b))
        rep.info(label, "Python ref band out/in RMS", f"{db(rms(yref) / rms(x)):+8.3f} dB")
        rep.info(label, "Python ref band out/in peak",
                 f"{db(float(np.max(np.abs(yref)) / np.max(np.abs(x)))):+8.3f} dB")
        return a

    for key in ("white", "pink"):
        name = f"{key}_band_d50"
        rb = score(name, band=BAND)
        rf = score(name)
        rep.info(name, "score band=(300,2000)", fmt_score(rb))
        rep.info(name, "full-band score", fmt_score(rf))
        ref = python_band_ref(key, name)
        gap = ref.snr_db - rb.snr_db
        ratio = rb.mod_index / ref.mod_index if ref.mod_index > 0 else 0.0
        rep.check(name, "2a in-band snr vs Python ref", f"{rb.snr_db:.2f} vs {ref.snr_db:.2f} dB "
                  f"(gap {gap:+.2f})", "|gap| <= 3.0 dB", abs(gap) <= 3.0)
        rep.check(name, "2a in-band mod_index vs Python ref",
                  f"{rb.mod_index:.4f} vs {ref.mod_index:.4f} ({ratio:.2f}x)", ">= 0.70x",
                  ratio >= 0.70)
        if key == "white":
            rep.check(name, "2b in-band snr regression floor", f"{rb.snr_db:.2f} dB",
                      "snr > 17 dB", rb.snr_db > 17)
        rel = "above" if rb.snr_db > 20 else "below"
        rep.info(name, "2d NOTE vs 20 dB",
                 f"single-biquad band mode on broadband {key} noise: {rb.snr_db:.2f} dB in-band, "
                 f"{abs(rb.snr_db - 20):.2f} dB {rel} 20 dB; {gap:.2f} dB below the Python band mode",
                 "band mode does NOT clear 20 dB on noise" if rb.snr_db <= 20 else "")
        # The band-mode output trim (default 2.5 dB per unit depth) is a constant gain on the
        # whole output, so it must leave the verifier's numbers unchanged.
        rn = score(f"{key}_band_d50_notrim", band=BAND)
        d_snr = rb.snr_db - rn.snr_db
        d_mi = rb.mod_index / rn.mod_index - 1.0 if rn.mod_index > 0 else float("inf")
        rep.check(name, "trim leaves in-band score unchanged",
                  f"trim {rb.snr_db:.4f} dB / {rb.mod_index:.5f} vs no trim {rn.snr_db:.4f} dB / "
                  f"{rn.mod_index:.5f}", "|d snr| < 0.01 dB, |d mi| < 0.1 %",
                  abs(d_snr) < 0.01 and abs(d_mi) < 1e-3)

    # Unmodulated baselines (the inputs themselves), for context
    for key in ("white", "pink"):
        f = outdir / meta["inputs"][key]["file"]
        u = verify.score_file(f, freq=40.0)
        ub = verify.score_file(f, freq=40.0, band=(300.0, 2000.0))
        rep.info(f"input_{key}", "unmodulated, full-band", fmt_score(u))
        rep.info(f"input_{key}", "unmodulated, band=(300,2000)", fmt_score(ub))

    # chord (steady carrier) mod_index
    rc = score("chord_full_d50")
    rep.info("chord_full_d50", "full-band score", fmt_score(rc), "steady carrier; theory 0.3333")
    rcb = score("chord_band_d50", band=(300.0, 2000.0))
    rep.check("chord_band_d50", "2c score band=(300,2000)", fmt_score(rcb), "snr > 20 dB",
              rcb.snr_db > 20)
    rep.info("chord_band_d50", "full-band score", fmt_score(score("chord_band_d50")))

    # ---- 3. depth 0 in both modes
    for name in ("chordnoise_full_d0", "chordnoise_band_d0"):
        c, x, y = io(name)
        diff = db(rms(y) / rms(x))
        maxd = float(np.max(np.abs(y - x)))
        rep.check(name, "level out vs in", f"{diff:+.6f} dB", "|diff| <= 0.1 dB", abs(diff) <= 0.1)
        rep.info(name, "max |out - in| sample", f"{maxd:.3e}", "reported")

    # ---- click metric helpers
    # A gain change that happens as a step multiplies the signal by a discontinuous function,
    # which spreads energy across the whole spectrum; a smooth (exponential, tc = 30 ms) change
    # keeps the side-bands within a few hundred Hz of the partials. The chord only has partials
    # up to 659 Hz (+40 Hz modulation side-bands), so after a steep zero-phase high-pass at
    # 4 kHz a click-free output is essentially silent and any step shows up directly.
    # Metric: peak |HP4k(out)| within [-0.1, +0.2] s of the switching instant, relative to the
    # input RMS, in dB. It is compared with the same metric on a "hard" version in which the
    # change happens instantly (spliced from steady renders at the same LFO phase); a pass
    # needs the real output at least 30 dB (a factor ~32 in amplitude) below the hard switch.
    hp_sos = sps.butter(8, 4000.0, btype="highpass", fs=sr, output="sos")
    CLICK_MARGIN_DB = 30.0

    def hf_peak_db(sig, ref_rms, t, pre=0.1, post=0.2):
        hp = sps.sosfiltfilt(hp_sos, sig)
        a, b = int((t - pre) * sr), int((t + post) * sr)
        return db(float(np.max(np.abs(hp[a:b]))) / ref_rms)

    def steady_hf_db(sig, ref_rms, t0=2.0, t1=8.0):
        hp = sps.sosfiltfilt(hp_sos, sig)
        return db(float(np.max(np.abs(hp[int(t0 * sr):int(t1 * sr)]))) / ref_rms)

    # ---- 5. toggle off / on
    settle = 10 * tc  # exp(-10) = 4.5e-5 of the step remains
    for mode in ("full", "band"):
        name = f"toggle_chordnoise_{mode}"
        c, x, y = io(name)
        ev = c["events"]
        t_off, t_on = ev[0]["actual"], ev[1]["actual"]
        a, b = int((t_off + settle) * sr), int(t_on * sr)
        diff = db(rms(y[a:b]) / rms(x[a:b]))
        maxd = float(np.max(np.abs(y[a:b] - x[a:b])))
        rep.check(name, f"off window [{t_off + settle:.2f},{t_on:.2f}] s level",
                  f"{diff:+.6f} dB", "|diff| <= 0.1 dB", abs(diff) <= 0.1)
        rep.info(name, "off window max |out - in|", f"{maxd:.3e}")
        on1 = db(rms(y[int(2 * sr):int((t_off) * sr)]) / rms(x[int(2 * sr):int((t_off) * sr)]))
        on2 = db(rms(y[int((t_on + settle) * sr):]) / rms(x[int((t_on + settle) * sr):]))
        rep.info(name, "level before off / after re-on", f"{on1:+.3f} / {on2:+.3f} dB",
                 "should match each other")

        name = f"toggle_chord_{mode}"
        c, x, y = io(name)
        ev = c["events"]
        t_off, t_on = ev[0]["actual"], ev[1]["actual"]
        steady = load(cases[f"chord_{mode}_d50"]["file"])
        n_off, n_on = int(round(t_off * sr)), int(round(t_on * sr))
        hard = steady.copy()
        hard[n_off:n_on] = x[n_off:n_on]
        ref = rms(x)
        base = steady_hf_db(y, ref)
        for label, t in (("off", t_off), ("on", t_on)):
            m = hf_peak_db(y, ref, t)
            mh = hf_peak_db(hard, ref, t)
            step = float(abs(steady[int(round(t * sr))] - x[int(round(t * sr))]) / ref)
            rep.check(name, f"click @{label} {t:.3f}s (HF peak re in-RMS)",
                      f"{m:+8.1f} dB (hard {mh:+.1f}, steady {base:+.1f})",
                      f"<= hard - {CLICK_MARGIN_DB:.0f} dB", m <= mh - CLICK_MARGIN_DB)
            rep.info(name, f"hard-switch step @{label}", f"{step:.3f} x in-RMS", "reference size")

    # ---- mode switch full -> band -> full
    name = "modeswitch_chord"
    c, x, y = io(name)
    ev = c["events"]
    t1, t2 = ev[0]["actual"], ev[1]["actual"]
    full = load(cases["chord_full_d50"]["file"])
    band = load(cases["chord_band_d50"]["file"])
    n1, n2 = int(round(t1 * sr)), int(round(t2 * sr))
    hard = full.copy()
    hard[n1:n2] = band[n1:n2]
    ref = rms(x)
    win, hop = int(0.1 * sr), int(0.01 * sr)
    worst = -1e9
    worst_t = 0.0
    for t in (t1, t2):
        start = int((t - 0.2) * sr)
        stop = int((t + 0.5) * sr)
        for s0 in range(start, stop - win + 1, hop):
            r_ = db(rms(y[s0:s0 + win]) / rms(x[s0:s0 + win]))
            if r_ > worst:
                worst, worst_t = r_, s0 / sr
    rep.check(name, "max 100 ms-window out/in level around switches",
              f"{worst:+.3f} dB @ {worst_t:.2f}s", "<= 0 dB", worst <= 0.0)
    steady_full = db(rms(full[int(2 * sr):int(8 * sr)]) / rms(x[int(2 * sr):int(8 * sr)]))
    steady_band = db(rms(band[int(2 * sr):int(8 * sr)]) / rms(x[int(2 * sr):int(8 * sr)]))
    rep.info(name, "steady level full / band", f"{steady_full:+.3f} / {steady_band:+.3f} dB")
    base = steady_hf_db(y, ref)
    for label, t in (("full->band", t1), ("band->full", t2)):
        m = hf_peak_db(y, ref, t)
        mh = hf_peak_db(hard, ref, t)
        rep.check(name, f"click @{label} {t:.3f}s (HF peak re in-RMS)",
                  f"{m:+8.1f} dB (hard {mh:+.1f}, steady {base:+.1f})",
                  f"<= hard - {CLICK_MARGIN_DB:.0f} dB", m <= mh - CLICK_MARGIN_DB)

    # ---- 6. 37 Hz sham
    s37 = score("white_full_d50_sham37", freq=37.0)
    s40 = score("white_full_d50_sham37", freq=40.0)
    rep.check("white_full_d50_sham37", "score @37 Hz", fmt_score(s37), "snr > 20 dB", s37.snr_db > 20)
    rep.check("white_full_d50_sham37", "score @40 Hz", fmt_score(s40), "snr < 3 dB", s40.snr_db < 3)

    # ---- destroy / rebuild from the same source node
    name = "rebuild_white_band_d50"
    c, x, y = io(name)
    ev = c["events"]
    t_d, t_r = ev[0]["actual"], ev[1]["actual"]
    n_d, n_r = int(round(t_d * sr)), int(round(t_r * sr))
    fresh = load(cases["white_band_d50"]["file"])
    pre = float(np.max(np.abs(y[:n_d] - fresh[:n_d])))
    rep.check(name, f"before destroy (0-{t_d:.3f} s) vs fresh build", f"max |diff| {pre:.3e}",
              "== 0 (identical)", pre == 0.0)
    gap = float(np.max(np.abs(y[n_d:n_r])))
    rep.check(name, f"after destroyGraph [{t_d:.3f},{t_r:.3f}) s: source connected to nothing",
              f"max |out| {gap:.3e}", "exactly 0 (expected silence)", gap == 0.0)
    a0 = int((t_r + 10 * tc) * sr)
    lvl = db(rms(y[a0:]) / rms(fresh[a0:]))
    rep.check(name, f"level after rebuild vs fresh build [{a0 / sr:.2f} s, end]",
              f"{lvl:+.4f} dB", "|diff| <= 0.01 dB (nothing doubled)", abs(lvl) <= 0.01)
    r_new = verify.score(y[n_r:], sr, freq=40.0, band=(300.0, 2000.0))
    r_ref = verify.score(fresh[n_r:], sr, freq=40.0, band=(300.0, 2000.0))
    rep.check(name, "after rebuild, in-band score", fmt_score(r_new) +
              f" (fresh same window: {r_ref.snr_db:.2f} dB / {r_ref.mod_index:.4f})",
              "|d snr| <= 1 dB, mod_index within 2 %",
              abs(r_new.snr_db - r_ref.snr_db) <= 1.0
              and abs(r_new.mod_index / r_ref.mod_index - 1) <= 0.02)

    # ---- full-scale overshoot with inputs whose sample peak is exactly 1.0.
    # Asserted ("assert" cases): band mode with the DEFAULT output trim (bandTrimDb 3.0 dB per
    # unit depth) at depths 0.4 / 0.5 / 1.0 on the hot programme-like signals and on ordinary
    # full-scale square / sawtooth waves (110 and 440 Hz), plus full-mode depth-1.0 controls
    # (gain in [0, 1] sample by sample): max |out| <= 1.0 and no sample over.
    # Reported only ("info" cases): the same band-mode hot renders with bandTrimDb 0 (what the
    # trim protects against), the adversarial input constructed against the band-pass, and
    # 1 kHz square / sawtooth (fundamental inside the band).
    # The trim is one constant gain c = 10^(-k*d/20), so the trimmed peak is the untrimmed peak
    # minus k*d dB; "k needed" is the per-unit-depth trim that would just reach 0 dBFS.
    hot_rows = []
    for name, c in cases.items():
        if not c.get("hot"):
            continue
        c, x, y = io(name)
        a = np.abs(y)
        over = a > 1.0
        n_over = int(np.count_nonzero(over))
        longest = 0
        if n_over:
            idx = np.flatnonzero(over)
            breaks = np.flatnonzero(np.diff(idx) != 1)
            starts = np.concatenate(([0], breaks + 1))
            ends = np.concatenate((breaks, [idx.size - 1]))
            longest = int(np.max(ends - starts + 1))
        pk = float(np.max(a))
        p9999 = float(np.percentile(a, 99.99))
        prm = c["params"]
        trim_k = float(prm.get("bandTrimDb", 0.0)) if prm["mode"] == "band" else 0.0
        k_needed = (trim_k + db(pk) / prm["depth"]) if prm["mode"] == "band" else 0.0
        row = dict(name=name, in_rms_db=db(rms(x)), peak_dbfs=db(pk), n_over=n_over,
                   frac=n_over / a.size, longest=longest, p9999=p9999, mode=prm["mode"],
                   depth=prm["depth"], trim_k=trim_k, k_needed=max(k_needed, 0.0))
        hot_rows.append(row)
        summary = (f"max {row['peak_dbfs']:+.3f} dBFS, >1.0: {n_over} ({row['frac'] * 100:.4f} %), "
                   f"longest run {longest}, p99.99 {p9999:.4f}")
        if prm["mode"] == "full":
            rep.check(name, "full-scale control (full d=1.0)", summary,
                      "max |out| <= 1.0, 0 over", pk <= 1.0 and n_over == 0)
        elif c.get("fullScale") == "info":
            what = ("WITHOUT trim" if trim_k == 0 else
                    f"ADVERSARIAL input, trim {trim_k:g}" if name.startswith("adversarial") else
                    f"in-band fundamental, trim {trim_k:g}")
            rep.info(name, f"full-scale overshoot, {what}", summary, "report-only")
        else:
            rep.check(name, f"full scale, trim {trim_k:g} dB/depth", summary + 
                      f", margin {-row['peak_dbfs']:.3f} dB", "max |out| <= 1.0, 0 over",
                      pk <= 1.0 and n_over == 0)

    rep.print()
    if hot_rows:
        print("\nFull-scale overshoot (inputs with sample peak exactly 1.0; float render, no clipping):")
        hdr = (f"{'case':<30} {'in RMS':>8} {'mode':>5} {'d':>4} {'trim k':>7} {'max|out|':>11} "
               f"{'n>1.0':>7} {'frac>1.0':>10} {'longest':>8} {'p99.99':>8} {'margin':>9} "
               f"{'k needed':>9}")
        print(hdr)
        print("-" * len(hdr))
        for r in sorted(hot_rows, key=lambda r: (r["name"].split("_")[0], r["mode"],
                                                  r["depth"], r["name"])):
            kn = f"{r['k_needed']:>6.3f} dB" if r["mode"] == "band" else f"{'-':>9}"
            print(f"{r['name']:<30} {r['in_rms_db']:>+7.2f}  {r['mode']:>5} {r['depth']:>4.1f} "
                  f"{r['trim_k']:>7.2f} {r['peak_dbfs']:>+8.3f} dB {r['n_over']:>7d} "
                  f"{r['frac'] * 100:>9.4f}% {r['longest']:>8d} {r['p9999']:>8.4f} "
                  f"{-r['peak_dbfs']:>+6.3f} dB {kn}")
        print()

    n_checks = sum(1 for r in rep.rows if r[4] != "INFO")
    if rep.failures:
        print(f"\nRESULT: FAIL ({rep.failures} of {n_checks} checks failed)")
        return 1
    print(f"\nRESULT: PASS (all {n_checks} checks passed)")
    return 0


# ------------------------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--keep", metavar="DIR", help="write the WAVs to DIR and keep them")
    ap.add_argument("--no-launch", action="store_true",
                    help="do not start Chrome; print the URL and wait for a browser you open")
    ap.add_argument("--timeout", type=float, default=None,
                    help="seconds to wait for the page (default 600, or 1800 with --no-launch)")
    ap.add_argument("--chrome", help="path to the Chrome executable")
    ap.add_argument("--port", type=int, default=0, help="server port (default: a free port)")
    ap.add_argument("--analyse-only", metavar="DIR",
                    help="skip rendering; score the files already in DIR")
    args = ap.parse_args(argv)

    if args.analyse_only:
        return analyse(Path(args.analyse_only).resolve())

    timeout = args.timeout or (1800.0 if args.no_launch else 600.0)
    tmp_root = None
    if args.keep:
        outdir = Path(args.keep).resolve()
        outdir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_root = Path(tempfile.mkdtemp(prefix="gamma40-roundtrip-"))
        outdir = tmp_root / "out"
        outdir.mkdir()
    for stale in outdir.glob("*.wav"):
        stale.unlink()
    meta_stale = outdir / "meta.json"
    if meta_stale.exists():
        meta_stale.unlink()

    chrome = None
    if not args.no_launch:
        chrome = find_chrome(args.chrome)
        if chrome is None:
            print("ERROR: Google Chrome not found (use --chrome PATH or --no-launch)")
            return 2

    httpd, state = start_server(outdir, args.port)
    port = httpd.server_address[1]
    url = f"http://127.0.0.1:{port}{PAGE_PATH}"
    print(f"serving {EXT_DIR} at http://127.0.0.1:{port}/")
    print(f"output dir: {outdir}")

    proc = None
    profile = None
    chrome_log = None
    rc = 2
    try:
        if args.no_launch:
            print(f"\nOpen this URL in Chrome and leave the tab open until it says 'done':\n  {url}\n")
        else:
            profile = Path(tempfile.mkdtemp(prefix="gamma40-chrome-profile-"))
            chrome_log = (tmp_root or outdir) / "chrome.log"
            print(f"launching headless Chrome: {chrome}")
            proc = launch_chrome(chrome, url, profile, chrome_log)

        t0 = time.monotonic()
        while not state.done.wait(0.25):
            if proc is not None and proc.poll() is not None:
                print(f"ERROR: Chrome exited early with code {proc.returncode}")
                _print_tail(chrome_log)
                return 2
            if time.monotonic() - t0 > timeout:
                print(f"ERROR: timed out after {timeout:.0f} s waiting for the page "
                      f"({len(state.uploads)} files uploaded so far)")
                _print_tail(chrome_log)
                return 2
        elapsed = time.monotonic() - t0
        stop_chrome(proc)
        proc = None
        if state.errors:
            print("ERROR: the test page reported:")
            for e in state.errors:
                print("  " + e)
            return 2
        print(f"page finished in {elapsed:.1f} s, {len(state.uploads)} files uploaded")
        rc = analyse(outdir)
        return rc
    except KeyboardInterrupt:
        print("interrupted")
        return 2
    finally:
        stop_chrome(proc)
        httpd.shutdown()
        httpd.server_close()
        if profile is not None:
            shutil.rmtree(profile, ignore_errors=True)
        if tmp_root is not None:
            shutil.rmtree(tmp_root, ignore_errors=True)
        elif args.keep:
            print(f"kept files in {outdir}")


def _print_tail(path: Path | None, n: int = 30) -> None:
    if path is None or not path.exists():
        return
    lines = path.read_text(errors="replace").splitlines()[-n:]
    if lines:
        print("--- last lines of Chrome's output ---")
        for line in lines:
            print("  " + line)


if __name__ == "__main__":
    sys.exit(main())
