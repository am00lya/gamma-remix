"""Minimal Chrome DevTools Protocol client over ``--remote-debugging-pipe`` (stdlib only).

Chrome reads commands from file descriptor 3 and writes replies/events to file descriptor 4;
every message is one JSON object terminated by a NUL byte. This module starts a throwaway
headless Chrome with that transport, so tests can open tabs, evaluate script, click, take
screenshots and (with ``--enable-unsafe-extension-debugging``) load an unpacked extension,
without any websocket library.

Used by ``run_live.py`` and ``run_e2e.py``. It never touches a real Chrome profile: every
launch gets a fresh temporary ``--user-data-dir`` that is deleted on ``close()``.
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path

DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CHROME_CANDIDATES = [
    DEFAULT_CHROME,
    "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
]

BASE_FLAGS = [
    "--headless=new",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-gpu",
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
]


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


class CDPError(RuntimeError):
    pass


class Chrome:
    """A headless Chrome driven over the DevTools pipe. Use as a context manager."""

    def __init__(self, chrome: str, extra_flags: list[str] | None = None,
                 log_path: Path | None = None):
        self.profile = Path(tempfile.mkdtemp(prefix="gamma40-live-profile-"))
        self.log_path = log_path
        # Our ends: we write commands into w_cmd (Chrome's fd 3), read from r_evt (Chrome's fd 4).
        r_cmd0, w_cmd = os.pipe()
        r_evt, w_evt0 = os.pipe()
        # Move Chrome's ends to high descriptors so the shell redirections below cannot clash
        # with 3/4, then let /bin/sh place them on 3 and 4 and exec Chrome (same pid).
        r_cmd = fcntl.fcntl(r_cmd0, fcntl.F_DUPFD, 20)
        w_evt = fcntl.fcntl(w_evt0, fcntl.F_DUPFD, 20)
        os.close(r_cmd0)
        os.close(w_evt0)
        args = [chrome, *BASE_FLAGS, f"--user-data-dir={self.profile}",
                "--remote-debugging-pipe", *(extra_flags or []), "about:blank"]
        script = f'exec "$@" 3<&{r_cmd} 4>&{w_evt} {r_cmd}<&- {w_evt}>&-'

        log = open(log_path, "wb") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(
            ["/bin/sh", "-c", script, "sh", *args], stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, pass_fds=(r_cmd, w_evt), start_new_session=True,
        )
        if log_path:
            log.close()
        os.close(r_cmd)
        os.close(w_evt)
        self._w = os.fdopen(w_cmd, "wb", buffering=0)
        self._r = os.fdopen(r_evt, "rb", buffering=0)
        self._next_id = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition()
        self._replies: dict[int, dict] = {}
        self.events: list[dict] = []
        self._closed = False
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    # ------------------------------------------------------------------ transport
    def _read_loop(self):
        buf = b""
        while True:
            try:
                chunk = self._r.read(65536)
            except OSError:
                chunk = b""
            if not chunk:
                break
            buf += chunk
            while b"\0" in buf:
                raw, buf = buf.split(b"\0", 1)
                try:
                    msg = json.loads(raw.decode("utf-8", "replace"))
                except ValueError:
                    continue
                with self._cond:
                    if "id" in msg:
                        self._replies[msg["id"]] = msg
                    else:
                        self.events.append(msg)
                    self._cond.notify_all()
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def send(self, method: str, params: dict | None = None, session: str | None = None,
             timeout: float = 30.0) -> dict:
        with self._lock:
            self._next_id += 1
            mid = self._next_id
        msg = {"id": mid, "method": method, "params": params or {}}
        if session:
            msg["sessionId"] = session
        self._w.write(json.dumps(msg).encode() + b"\0")
        deadline = time.monotonic() + timeout
        with self._cond:
            while mid not in self._replies:
                left = deadline - time.monotonic()
                if left <= 0 or self._closed:
                    raise CDPError(f"{method}: no reply ({'pipe closed' if self._closed else 'timeout'})")
                self._cond.wait(left)
            reply = self._replies.pop(mid)
        if "error" in reply:
            raise CDPError(f"{method}: {reply['error'].get('message')} "
                           f"({reply['error'].get('code')}) {reply['error'].get('data', '')}".strip())
        return reply.get("result", {})

    def wait_event(self, pred, timeout: float = 10.0, start: int = 0):
        """First event (from index ``start``) for which pred(event) is true, or None."""
        deadline = time.monotonic() + timeout
        with self._cond:
            i = start
            while True:
                while i < len(self.events):
                    if pred(self.events[i]):
                        return self.events[i]
                    i += 1
                left = deadline - time.monotonic()
                if left <= 0 or self._closed:
                    return None
                self._cond.wait(left)

    # ------------------------------------------------------------------ helpers
    def open_tab(self, url: str, width: int = 1000, height: int = 700) -> "Tab":
        tid = self.send("Target.createTarget", {"url": "about:blank", "width": width,
                                                "height": height, "newWindow": True})["targetId"]
        sid = self.send("Target.attachToTarget", {"targetId": tid, "flatten": True})["sessionId"]
        tab = Tab(self, tid, sid)
        tab.send("Runtime.enable")
        tab.send("Page.enable")
        if url:
            tab.navigate(url)
        return tab

    def close(self):
        try:
            if self.proc.poll() is None:
                try:
                    self.send("Browser.close", timeout=3)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            _kill_group(self.proc)
            for f in (self._w, self._r):
                try:
                    f.close()
                except Exception:
                    pass
            shutil.rmtree(self.profile, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Tab:
    def __init__(self, chrome: Chrome, target_id: str, session: str):
        self.chrome = chrome
        self.target_id = target_id
        self.session = session

    def send(self, method, params=None, timeout=30.0):
        return self.chrome.send(method, params, session=self.session, timeout=timeout)

    def navigate(self, url: str, timeout: float = 30.0):
        start = len(self.chrome.events)
        self.send("Page.navigate", {"url": url})
        ev = self.chrome.wait_event(
            lambda e: e.get("sessionId") == self.session and e.get("method") == "Page.loadEventFired",
            timeout=timeout, start=start)
        if ev is None:
            raise CDPError(f"page did not load: {url}")

    def eval(self, expr: str, timeout: float = 30.0, context_id: int | None = None):
        params = {"expression": expr, "awaitPromise": True, "returnByValue": True}
        if context_id is not None:
            params["contextId"] = context_id
        r = self.send("Runtime.evaluate", params, timeout=timeout)
        if "exceptionDetails" in r:
            ex = r["exceptionDetails"]
            desc = (ex.get("exception") or {}).get("description") or ex.get("text")
            raise CDPError(f"evaluate failed: {desc}")
        return (r.get("result") or {}).get("value")

    def click(self, x: float, y: float):
        for typ in ("mousePressed", "mouseReleased"):
            self.send("Input.dispatchMouseEvent", {"type": typ, "x": x, "y": y,
                                                   "button": "left", "clickCount": 1})

    def screenshot(self, path: Path, clip: dict | None = None):
        import base64
        params = {"format": "png"}
        if clip:
            params["clip"] = {**clip, "scale": clip.get("scale", 1)}
        data = self.send("Page.captureScreenshot", params)["data"]
        Path(path).write_bytes(base64.b64decode(data))


def _kill_group(proc: subprocess.Popen):
    if proc.poll() is None:
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                continue
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
