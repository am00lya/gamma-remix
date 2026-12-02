#!/usr/bin/env python3
"""Smoke test of the REAL unpacked extension (real chrome.* APIs) in headless Chrome.

Branded Chrome ignores ``--load-extension``; this uses the DevTools protocol instead:
Chrome is started with ``--remote-debugging-pipe --enable-unsafe-extension-debugging`` and
``Extensions.loadUnpacked`` loads ``extension/``. Then:

1. a plain page with one ``<audio>`` element is opened (served from 127.0.0.1);
2. the content script's isolated world is found and ``Gamma40Content.controller`` is read
   (expected: site off, no AudioContext, element untouched);
3. the real ``src/popup.html`` is opened as a background tab in the same window, so its
   ``tabs.query({active, currentWindow})`` returns the page tab; its toggle is clicked;
4. the content script must react through real ``chrome.storage.sync`` / ``tabs.sendMessage``
   (processed = 1, context running) and the popup must show the status it received back via
   ``runtime.sendMessage``;
5. the popup's depth slider and toggle-off are exercised the same way.

Prints every step with PASS/FAIL and exits 0/1 (2 on infrastructure errors). Uses a throwaway
profile; never touches a real Chrome profile.

Usage: .venv/bin/python extension/test/run_e2e.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT_DIR = HERE.parent
sys.dont_write_bytecode = True  # no __pycache__ next to the tests
sys.path.insert(0, str(HERE))

import cdp_pipe  # noqa: E402
import run_live  # noqa: E402  (server and media helpers; our own file)

RESULTS: list[tuple[str, bool | None, str]] = []


def step(name: str, ok: bool | None, value) -> None:
    v = value if isinstance(value, str) else json.dumps(value)
    RESULTS.append((name, ok, v))
    tag = "INFO" if ok is None else ("PASS" if ok else "FAIL")
    print(f"{tag}  {name}: {v}", flush=True)


def poll(fn, timeout=8.0, every=0.2):
    t0 = time.monotonic()
    last = None
    while time.monotonic() - t0 < timeout:
        try:
            last = fn()
            if last:
                return last
        except cdp_pipe.CDPError as e:
            last = str(e)
        time.sleep(every)
    return last


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chrome", help="path to the Chrome executable")
    args = ap.parse_args(argv)
    chrome_path = cdp_pipe.find_chrome(args.chrome)
    if chrome_path is None:
        print("ERROR: Google Chrome not found")
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="gamma40-e2e-"))
    media = tmp / "media"
    media.mkdir()
    state = run_live._State(tmp, media)
    srv = run_live.start_server(state, "A")
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    chrome = None
    try:
        chrome = cdp_pipe.Chrome(chrome_path, ["--autoplay-policy=no-user-gesture-required",
                                               "--enable-unsafe-extension-debugging"],
                                 log_path=tmp / "chrome.log")
        # media at the browser's rate
        probe = chrome.open_tab(base + "/test/pages/blank.html")
        sr = int(probe.eval("(async()=>{const c=new AudioContext();const r=c.sampleRate;await c.close();return r})()"))
        chrome.send("Target.closeTarget", {"targetId": probe.target_id})
        run_live.make_media(media, sr)

        try:
            ext_id = chrome.send("Extensions.loadUnpacked", {"path": str(EXT_DIR)})["id"]
        except cdp_pipe.CDPError as e:
            step("Extensions.loadUnpacked", False, str(e))
            return 1
        step("Extensions.loadUnpacked", True, {"id": ext_id, "path": str(EXT_DIR)})

        # Page tab: created in the default window (not a new one) so the popup tab can share it.
        tid = chrome.send("Target.createTarget", {"url": "about:blank"})["targetId"]
        sid = chrome.send("Target.attachToTarget", {"targetId": tid, "flatten": True})["sessionId"]
        page = cdp_pipe.Tab(chrome, tid, sid)
        page.send("Runtime.enable")
        page.send("Page.enable")
        page.navigate(base + "/test/pages/plain_audio.html")
        playing = poll(lambda: page.eval("(() => { const a = document.getElementById('a'); "
                                         "return !a.paused && a.currentTime > 0.5; })()"))
        step("plain page: <audio> plays", bool(playing), {"playing": playing})

        def iso_context():
            for e in chrome.events:
                if e.get("sessionId") == sid and e.get("method") == "Runtime.executionContextCreated":
                    c = e["params"]["context"]
                    if c.get("origin", "").startswith("chrome-extension://" + ext_id) or \
                            (c.get("auxData", {}).get("type") == "isolated" and c.get("name", "").startswith("gamma40")):
                        return c
            return None

        ctx = poll(iso_context, timeout=8)
        step("content script isolated world exists in the page frame", bool(ctx),
             {k: ctx.get(k) for k in ("id", "name", "origin")} if ctx else "no isolated context")
        if not ctx:
            return 1
        cid = ctx["id"]

        def ctrl(expr):
            return page.eval(f"(() => {{ const c = Gamma40Content.controller; const a = document.getElementById('a'); return {expr}; }})()",
                             context_id=cid)

        s0 = poll(lambda: ctrl("({status: c.getStatus(), siteKey: c.siteKey, ctx: c.getContext() ? c.getContext().state : null, rec: c.stateOf(a)})"))
        step("site off by default: enabled=false, no AudioContext, element untouched",
             bool(s0) and s0["status"]["enabled"] is False and s0["ctx"] is None and s0["rec"] is None, s0)
        main_world_ac = page.eval("typeof Gamma40Content")
        step("content script not visible in the page's main world", main_world_ac == "undefined", main_world_ac)

        # Open the REAL popup the way a click on the toolbar button does: Extensions.triggerAction
        # on the page's tab target. This also grants activeTab, so the popup can read tab.url.
        # (Opening popup.html as an ordinary tab instead does NOT grant activeTab: tabs.query
        # then returns the tab without a url and the popup correctly says "Can't run on this page".)
        tab_targets = [t for t in chrome.send("Target.getTargets", {"filter": [{}]})["targetInfos"]
                       if t["type"] == "tab" and t["url"].startswith(base)]
        chrome.send("Extensions.triggerAction", {"id": ext_id, "targetId": tab_targets[0]["targetId"]})
        popup_url = f"chrome-extension://{ext_id}/src/popup.html"
        pinfo = poll(lambda: next((t for t in chrome.send("Target.getTargets")["targetInfos"]
                                   if t["url"] == popup_url), None), timeout=5)
        step("Extensions.triggerAction opens the real popup", bool(pinfo), pinfo or "no popup target")
        if not pinfo:
            return 1
        psid = chrome.send("Target.attachToTarget", {"targetId": pinfo["targetId"], "flatten": True})["sessionId"]
        popup = cdp_pipe.Tab(chrome, pinfo["targetId"], psid)
        popup.send("Runtime.enable")
        time.sleep(0.8)
        pstate = lambda: popup.eval(  # noqa: E731
            "({host: document.getElementById('host').textContent, checked: document.getElementById('enabled').checked,"
            " disabled: document.getElementById('enabled').disabled, status: document.getElementById('status').textContent,"
            " detail: document.getElementById('detail').textContent, error: document.getElementById('error').textContent})")
        active = popup.eval("chrome.tabs.query({active: true, currentWindow: true}).then(t => t.map(x => ({id: x.id, url: x.url || null, title: x.title || null})))")
        step("popup's tabs.query(active, currentWindow) finds the page tab", bool(active), active)
        p0 = pstate()
        step("popup opens: host 127.0.0.1, unchecked, status 'Off for this site'",
             p0["host"] == "127.0.0.1" and not p0["checked"] and p0["status"] == "Off for this site", p0)

        popup.eval("document.getElementById('enabled').click()")
        s1 = poll(lambda: (lambda s: s if s["status"]["processed"] == 1 and s["ctx"] == "running" else None)(
            ctrl("({status: c.getStatus(), ctx: c.getContext() ? c.getContext().state : null, rec: c.stateOf(a), graphs: c.graphCount(), errors: c.errors()})")),
            timeout=8)
        step("toggle in real popup -> content script hooks the element (processed=1, context running)",
             bool(s1) and isinstance(s1, dict), s1)
        stored = popup.eval("chrome.storage.sync.get(null)")
        step("chrome.storage.sync after toggle", stored.get("sites", {}).get("127.0.0.1") is True, stored)
        p1 = poll(lambda: (lambda p: p if p["status"].startswith("Processing") else None)(pstate()), timeout=5)
        step("popup shows the status pushed back by the content script", bool(p1), p1 or pstate())

        # Status round trip: a fresh status? from the extension page, replies via runtime.onMessage
        rt = popup.eval("""(async () => {
            const tabs = await chrome.tabs.query({active: true, currentWindow: true});
            const got = [];
            const l = (m, sender) => { if (m && m.type === 'gamma40:status') got.push({m, frameId: sender.frameId, tab: sender.tab && sender.tab.id}); };
            chrome.runtime.onMessage.addListener(l);
            await chrome.tabs.sendMessage(tabs[0].id, {type: 'gamma40:status?'}).catch(e => got.push({error: String(e)}));
            await new Promise(r => setTimeout(r, 400));
            chrome.runtime.onMessage.removeListener(l);
            return got;
        })()""")
        ok_rt = any(isinstance(r, dict) and r.get("m", {}).get("processed") == 1 for r in rt or [])
        step("status? -> gamma40:status round trip over real tabs.sendMessage/runtime.sendMessage", ok_rt, rt)

        # Depth via the slider: input (live message) then change (persist)
        popup.eval("(() => { const d = document.getElementById('depth'); d.value = '70'; d.dispatchEvent(new Event('input', {bubbles: true})); })()")
        time.sleep(0.4)
        mid = popup.eval("chrome.storage.sync.get('depth')")
        popup.eval("document.getElementById('depth').dispatchEvent(new Event('change', {bubbles: true}))")
        after = poll(lambda: (lambda d: d if d.get("depth") == 0.7 else None)(popup.eval("chrome.storage.sync.get('depth')")), timeout=4)
        step("slider input does not persist; change persists depth 0.7", mid.get("depth") != 0.7 and bool(after),
             {"after_input": mid, "after_change": after})
        settings = ctrl("c.getSettings()")
        step("content script settings follow (depth 0.7)", settings.get("depth") == 0.7, settings)

        # Toggle off
        popup.eval("document.getElementById('enabled').click()")
        s2 = poll(lambda: (lambda s: s if s["enabled"] is False else None)(
            ctrl("({enabled: c.isEnabled(), ctx: c.getContext() && c.getContext().state, rec: c.stateOf(a), graphs: c.graphCount(), status: c.getStatus()})")),
            timeout=5)
        step("toggle off -> controller disabled, same context still running, element still hooked (ramped to depth 0)",
             bool(s2) and s2["ctx"] == "running" and s2["rec"]["state"] == "hooked" and s2["graphs"] == 1, s2)
        t_a = page.eval("document.getElementById('a').currentTime")
        time.sleep(1.0)
        t_b = page.eval("document.getElementById('a').currentTime")
        step("element keeps playing after toggle off", t_b - t_a > 0.8, {"advanced_in_1s": round(t_b - t_a, 3)})
        p2 = poll(lambda: (lambda p: p if p["status"] == "Off for this site" else None)(pstate()), timeout=5)
        step("popup shows 'Off for this site'", bool(p2), p2 or pstate())

        # ---- redirect probe from the real content script (plain page)
        with state.lock:
            probes = dict(state.probes)
        step("redirect probe sent by the real content script (Range: bytes=0-0 on the page's media URL)",
             probes.get("A /media/white.wav", 0) >= 1, probes)

        def iso_context_for(session):
            for e in chrome.events:
                if e.get("sessionId") == session and e.get("method") == "Runtime.executionContextCreated":
                    c = e["params"]["context"]
                    if c.get("origin", "").startswith("chrome-extension://" + ext_id):
                        return c
            return None

        def open_page(url):
            t = chrome.send("Target.createTarget", {"url": "about:blank"})["targetId"]
            s_ = chrome.send("Target.attachToTarget", {"targetId": t, "flatten": True})["sessionId"]
            tab = cdp_pipe.Tab(chrome, t, s_)
            tab.send("Runtime.enable")
            tab.send("Page.enable")
            tab.navigate(url)
            return tab

        # Turn the site on again (through the real extension storage, from the popup page).
        popup.eval("chrome.storage.sync.set({sites: {'127.0.0.1': true}})")

        # ---- strict CSP page: default-src 'self'; connect-src 'none'
        with state.lock:
            before = state.probes.get("A /media/white2.wav", 0)
        csp = open_page(base + "/csp/plain_audio_csp.html")
        cctx = poll(lambda: iso_context_for(csp.session), timeout=8)
        def csp_state():
            return csp.eval("(() => { const c = Gamma40Content.controller; const a = document.getElementById('a');"
                            " return {status: c.getStatus(), rec: c.stateOf(a), errors: c.errors()}; })()",
                            context_id=cctx["id"])
        cs = poll(lambda: (lambda s_: s_ if s_["rec"] and s_["rec"]["state"] in ("hooked", "skipped", "none") and
                           s_["status"]["checking"] == 0 else None)(csp_state()), timeout=10) if cctx else None
        cs = cs or (csp_state() if cctx else None)
        with state.lock:
            after = state.probes.get("A /media/white2.wav", 0)
        playing = csp.eval("(() => { const a = document.getElementById('a'); return {paused: a.paused, t: a.currentTime}; })()")
        blocked = bool(cs) and cs["rec"]["state"] != "hooked"
        step("CSP page (connect-src 'none'): probe result",
             None, {"probeReachedServer": after - before, "state": cs and cs["rec"], "status": cs and cs["status"],
                    "probeErrors": cs and [e for e in cs["errors"] if e.get("where") == "probe"], "media": playing})
        step("CSP page: element is either hooked, or left un-hooked AND playing",
             bool(cs) and (cs["rec"]["state"] == "hooked" or (not playing["paused"] and playing["t"] > 0.5)),
             {"blocked": blocked, "state": cs and cs["rec"]["state"], "media": playing})
        chrome.send("Target.closeTarget", {"targetId": csp.target_id})

        # ---- extension removed while the plain page is modulating
        on = poll(lambda: (lambda s_: s_ if s_["status"]["enabled"] and s_["status"]["processed"] == 1 else None)(
            ctrl("({status: c.getStatus()})")), timeout=6)
        step("plain page modulating again before removal", bool(on), on)
        # Spy on the graph module the controller uses (same object in the isolated world).
        page.eval("""(() => { const G = Gamma40Graph; if (G.__spy) return 0; G.__spy = [];
            const real = G.updateGraph;
            G.updateGraph = function (g, p, o) { G.__spy.push({t: performance.now(), p: JSON.parse(JSON.stringify(p)), g}); return real.call(this, g, p, o); };
            return 1; })()""", context_id=cid)
        t_un = page.eval("performance.now()", context_id=cid)
        chrome.send("Extensions.uninstall", {"id": ext_id})
        step("Extensions.uninstall (DevTools protocol)", True, {"id": ext_id})
        time.sleep(0.2)
        try:
            alive_ctx = page.eval("typeof Gamma40Content", context_id=cid)
        except cdp_pipe.CDPError as e:
            alive_ctx = f"isolated world gone: {e}"
        step("content script's isolated world after removal", None, alive_ctx)
        inert = poll(lambda: (lambda r: r if r["inert"] else None)(page.eval(
            "(() => { const c = Gamma40Content.controller; return {inert: c.isInert(), runtimeId: (typeof chrome !== 'undefined' && chrome.runtime) ? (chrome.runtime.id || null) : null}; })()",
            context_id=cid)), timeout=6, every=0.1)
        time.sleep(1.0)  # > 10 time constants of the 30 ms ramp
        res = page.eval("""(() => { const s = Gamma40Graph.__spy || []; const after = s.filter(x => x.t >= %f);
            const last = after[after.length - 1];
            const n = last ? last.g.nodes : null;
            return {updatesAfterRemoval: after.map(x => ({ms: Math.round(x.t - %f), p: x.p})),
                    params: n ? {dryGain: n.dryGain.gain.value, lfoDry: n.lfoDry.gain.value, wetGain: n.wetGain.gain.value, lfoWet: n.lfoWet.gain.value} : null,
                    ctx: Gamma40Content.controller.getContext().state}; })()""" % (t_un, t_un), context_id=cid)
        ok_ramp = bool(inert) and bool(res["updatesAfterRemoval"]) and res["updatesAfterRemoval"][-1]["p"]["enabled"] is False \
            and res["params"] and abs(res["params"]["lfoDry"]) < 1e-3 and abs(res["params"]["lfoWet"]) < 1e-3 \
            and abs(res["params"]["wetGain"]) < 1e-3 and abs(res["params"]["dryGain"] - 1) < 1e-3
        step("after removal: controller goes inert and ramps every graph to depth 0 (AudioParams read back)",
             ok_ramp, {"inert": inert, **res})
        t_a = page.eval("document.getElementById('a').currentTime")
        time.sleep(1.0)
        t_b = page.eval("(() => { const a = document.getElementById('a'); return {t: a.currentTime, paused: a.paused}; })()")
        step("audio keeps playing after the extension is removed", t_b["t"] - t_a > 0.8 and not t_b["paused"],
             {"advanced_in_1s": round(t_b["t"] - t_a, 3)})

        # Any extension errors/exceptions seen by DevTools
        exc = [e for e in chrome.events if e.get("method") == "Runtime.exceptionThrown"]
        step("DevTools exceptions during the run", len(exc) == 0,
             [((e["params"]["exceptionDetails"].get("exception") or {}).get("description") or e["params"]["exceptionDetails"].get("text")) for e in exc])
        log = (tmp / "chrome.log").read_text(errors="replace") if (tmp / "chrome.log").exists() else ""
        ext_lines = [ln for ln in log.splitlines() if "xtension" in ln or ext_id in ln]
        step("Chrome log lines mentioning the extension", None, ext_lines[:10] or "none")
        failed = [r for r in RESULTS if r[1] is False]
        print(f"\nRESULT: {'FAIL' if failed else 'PASS'} ({len(failed)} failed of {sum(1 for r in RESULTS if r[1] is not None)})")
        return 1 if failed else 0
    except cdp_pipe.CDPError as e:
        print(f"ERROR: {e}")
        return 2
    finally:
        if chrome is not None:
            chrome.close()
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
