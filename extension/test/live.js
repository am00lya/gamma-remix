/*
 * gamma40 live test page logic (test only, not part of the extension).
 *
 * Loaded by live.html after the REAL src/graph.js and src/controller.js. Each page id
 * (?page=...) runs one group of scenarios against real <audio> elements and a real
 * AudioContext, with a fake `chrome` (storage.sync + runtime) written here. The controller's
 * output is captured by a recorder AudioWorklet inserted through the controller's
 * `getDestination` hook, encoded as 32-bit float WAV and uploaded to run_live.py, which scores
 * it with gamma40.verify. In-page checks (hook counts, status messages, playback) are uploaded
 * as JSON with the recordings' event timing.
 *
 * Query parameters: page, rec (seconds per scored recording), b (origin of the second,
 * cross-origin server), which (iframe child variant).
 */
(function () {
  "use strict";

  const Q = new URLSearchParams(location.search);
  const PAGE = Q.get("page") || "";
  const REC_S = Number(Q.get("rec") || 26);
  const ORIGIN_B = Q.get("b") || "";
  const SITE = location.hostname;
  const RESULT_NAME = PAGE === "iframe-child" ? "iframe-child-" + (Q.get("which") || "") : PAGE;

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const clone = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));

  // ------------------------------------------------------------------ reporting

  const result = { page: RESULT_NAME, ua: navigator.userAgent, checks: [], info: {}, recordings: {} };

  function post(path, body, type) {
    return fetch(path, {
      method: "POST",
      body,
      headers: { "Content-Type": type || "text/plain" },
    }).then((r) => {
      if (!r.ok) throw new Error(path + " -> HTTP " + r.status);
      return r;
    });
  }

  function log(msg) {
    const el = document.getElementById("log");
    if (el) el.textContent += msg + "\n";
    return post("/log", "[" + RESULT_NAME + "] " + msg).catch(() => {});
  }

  function fmt(v) {
    if (v === undefined) return "undefined";
    if (typeof v === "string") return v;
    try {
      return JSON.stringify(v);
    } catch (_) {
      return String(v);
    }
  }

  function check(name, ok, value) {
    result.checks.push({ name, ok: !!ok, value: fmt(value) });
    log((ok ? "PASS " : "FAIL ") + name + " = " + fmt(value));
  }

  function info(name, value) {
    result.info[name] = value;
  }

  async function finish() {
    await post("/result?page=" + encodeURIComponent(RESULT_NAME), JSON.stringify(result), "application/json");
    if (PAGE !== "iframe-child") await post("/done?page=" + encodeURIComponent(PAGE), "ok");
    document.getElementById("status").textContent = "done";
  }

  function fatal(e) {
    const msg = "[" + RESULT_NAME + "] " + (e && e.stack ? e.stack : String(e));
    log("ERROR " + msg);
    return post("/error?page=" + encodeURIComponent(PAGE), msg).catch(() => {});
  }

  window.addEventListener("error", (e) => log("window error: " + (e.message || e)));
  window.addEventListener("unhandledrejection", (e) => log("unhandled rejection: " + (e.reason && e.reason.stack || e.reason)));

  async function until(pred, timeoutMs, stepMs) {
    const t0 = performance.now();
    for (;;) {
      let ok = false;
      try {
        ok = !!pred();
      } catch (_) {
        ok = false;
      }
      if (ok) return true;
      if (performance.now() - t0 > (timeoutMs || 5000)) return false;
      await sleep(stepMs || 25);
    }
  }

  // ------------------------------------------------------------------ instrumentation
  // Installed before any controller exists. Pass-through wrappers that only count calls.

  const inst = {
    acCreated: 0,
    contexts: [],
    mesTotal: 0,
    mesPer: new WeakMap(),
    moCreated: 0,
    gestureAdds: [],
    gestureRemoves: [],
    builds: [],
    updates: [],
    destroys: [],
    fetches: [],
  };

  const RealAC = window.AudioContext;
  class CountingAudioContext extends RealAC {
    constructor(...args) {
      super(...args);
      inst.acCreated++;
      inst.contexts.push(this);
    }
  }
  const realMES = RealAC.prototype.createMediaElementSource;
  RealAC.prototype.createMediaElementSource = function (el) {
    inst.mesTotal++;
    inst.mesPer.set(el, (inst.mesPer.get(el) || 0) + 1);
    return realMES.call(this, el);
  };

  const RealMO = window.MutationObserver;
  window.MutationObserver = class extends RealMO {
    constructor(cb) {
      super(cb);
      inst.moCreated++;
    }
  };

  const GESTURES = ["pointerdown", "pointerup", "keydown"];
  const realAdd = window.addEventListener;
  const realRemove = window.removeEventListener;
  window.addEventListener = function (type, fn, opts) {
    if (GESTURES.indexOf(type) >= 0 && fn && fn.name !== "pageOwnHandler") inst.gestureAdds.push(type);
    return realAdd.call(this, type, fn, opts);
  };
  window.removeEventListener = function (type, fn, opts) {
    if (GESTURES.indexOf(type) >= 0) inst.gestureRemoves.push(type);
    return realRemove.call(this, type, fn, opts);
  };

  const RealGraph = window.Gamma40Graph;
  const GraphSpy = Object.assign({}, RealGraph, {
    buildGraph(ctx, src, params, dest) {
      const g = RealGraph.buildGraph(ctx, src, params, dest);
      inst.builds.push(g);
      return g;
    },
    updateGraph(g, params, opts) {
      inst.updates.push({ t: g && g.ctx ? g.ctx.currentTime : null, params: clone(params), graph: g });
      return RealGraph.updateGraph(g, params, opts);
    },
    destroyGraph(g) {
      inst.destroys.push(g);
      return RealGraph.destroyGraph(g);
    },
  });

  // The controller's redirect probe goes through the page's real fetch; count the calls.
  const countingFetch = (url, init) => {
    inst.fetches.push({ url: String(url), mode: init && init.mode, range: init && init.headers && init.headers.Range });
    return window.fetch(url, init);
  };

  // ------------------------------------------------------------------ fake chrome

  function makeFakeChrome(initial, remoteGet) {
    let data = clone(initial || {});
    const changed = [];
    const onMsg = [];
    const sent = [];
    const runtime = {
      id: "gamma40-fake-extension-id",
      lastError: undefined,
      onMessage: {
        addListener: (f) => onMsg.push(f),
        removeListener: (f) => onMsg.splice(onMsg.indexOf(f) >>> 0, 1),
      },
      sendMessage(msg) {
        sent.push(clone(msg));
        if (fake.onSend) fake.onSend(clone(msg));
        return Promise.resolve();
      },
    };
    function pick(keys) {
      const ks = keys == null ? Object.keys(data) : Array.isArray(keys) ? keys
        : typeof keys === "string" ? [keys] : Object.keys(keys);
      const out = {};
      for (const k of ks) if (Object.prototype.hasOwnProperty.call(data, k)) out[k] = clone(data[k]);
      return out;
    }
    const sync = {
      get(keys, cb) {
        const p = remoteGet ? remoteGet().then((d) => { data = clone(d); return pick(keys); })
          : new Promise((r) => setTimeout(() => r(pick(keys)), 0));
        if (typeof cb === "function") {
          p.then((v) => cb(v));
          return undefined;
        }
        return p;
      },
      set(obj, cb) {
        const changes = {};
        for (const k of Object.keys(obj)) {
          if (JSON.stringify(data[k]) === JSON.stringify(obj[k])) continue; // like chrome: no-op
          changes[k] = { oldValue: clone(data[k]), newValue: clone(obj[k]) };
          data[k] = clone(obj[k]);
        }
        const p = new Promise((r) => setTimeout(() => {
          if (Object.keys(changes).length) for (const f of changed.slice()) f(clone(changes));
          r();
        }, 0));
        if (typeof cb === "function") {
          p.then(() => cb());
          return undefined;
        }
        return p;
      },
      onChanged: { addListener: (f) => changed.push(f) },
    };
    const fake = {
      runtime,
      storage: { sync },
      sent,
      onMsg,
      changed,
      data: () => clone(data),
      /** A message from the popup (an extension page: no sender.tab). */
      deliver(msg) {
        for (const f of onMsg.slice()) f(clone(msg), { id: runtime.id });
      },
      lastStatus() {
        for (let i = sent.length - 1; i >= 0; i--) if (sent[i].type === "gamma40:status") return sent[i];
        return null;
      },
      onSend: null,
    };
    return fake;
  }

  // ------------------------------------------------------------------ recorder

  const recorders = new Map(); // AudioContext -> recorder

  function recorderFor(ctx) {
    let r = recorders.get(ctx);
    if (r) return r;
    const tap = ctx.createGain(); // what the controller's graph connects to
    tap.connect(ctx.destination);
    r = { ctx, tap, node: null, chunks: [], startFrame: null };
    r.ready = ctx.audioWorklet
      .addModule(new URL("pages/recorder.worklet.js", location.href).href)
      .then(() => {
        const node = new AudioWorkletNode(ctx, "gamma40-recorder", {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          outputChannelCount: [1],
          channelCount: 1,
          channelCountMode: "explicit",
          channelInterpretation: "speakers",
        });
        node.port.onmessage = (e) => {
          const m = e.data;
          if (m.type === "chunk") r.chunks.push(m.data);
          else if (m.type === "started") {
            r.startFrame = m.frame;
            if (r._started) r._started();
          } else if (m.type === "stopped") {
            r.total = m.frames;
            if (r._stopped) r._stopped();
          }
        };
        tap.connect(node);
        node.connect(ctx.destination); // keeps it pulled; its output is silence
        r.node = node;
      });
    r.start = async () => {
      await r.ready;
      r.chunks = [];
      r.startFrame = null;
      const p = new Promise((res) => (r._started = res));
      r.node.port.postMessage({ cmd: "start" });
      await p;
    };
    r.stop = async () => {
      const p = new Promise((res) => (r._stopped = res));
      r.node.port.postMessage({ cmd: "stop" });
      await p;
      let n = 0;
      for (const c of r.chunks) n += c.length;
      const out = new Float32Array(n);
      let o = 0;
      for (const c of r.chunks) {
        out.set(c, o);
        o += c.length;
      }
      r.chunks = [];
      return out;
    };
    recorders.set(ctx, r);
    return r;
  }

  /** The controller's getDestination hook: a node that feeds ctx.destination AND the recorder. */
  function getDestination(ctx) {
    return recorderFor(ctx).tap;
  }

  function encodeWavFloat32(samples, sr) {
    const dataBytes = samples.length * 4;
    const buf = new ArrayBuffer(44 + dataBytes);
    const v = new DataView(buf);
    const str = (off, s) => { for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i)); };
    str(0, "RIFF");
    v.setUint32(4, 36 + dataBytes, true);
    str(8, "WAVE");
    str(12, "fmt ");
    v.setUint32(16, 16, true);
    v.setUint16(20, 3, true); // IEEE float
    v.setUint16(22, 1, true);
    v.setUint32(24, sr, true);
    v.setUint32(28, sr * 4, true);
    v.setUint16(32, 4, true);
    v.setUint16(34, 32, true);
    str(36, "data");
    v.setUint32(40, dataBytes, true);
    new Float32Array(buf, 44).set(samples);
    return buf;
  }

  /**
   * Record the controller's output for `seconds` (or while `script(mark)` runs) and upload it.
   * `mark(label, fn)` runs fn (a settings change) and stores the sample index (relative to the
   * recording start) at which the controller's next updateGraph call anchored its ramp.
   */
  async function record(ctx, name, meta, seconds, script) {
    const r = recorderFor(ctx);
    await r.start();
    const sr = ctx.sampleRate;
    const events = [];
    const mark = async (label, fn) => {
      const n = inst.updates.length;
      await fn();
      const ok = await until(() => inst.updates.length > n, 3000, 5);
      const u = inst.updates[n];
      events.push({
        label,
        frame: ok && u.t != null ? Math.round(u.t * sr) - r.startFrame : null,
        params: ok ? u.params : null,
      });
    };
    /** Mark "now" (the context's current time) without a settings change. */
    const markNow = (label, extra) => {
      events.push(Object.assign({ label, frame: Math.round(ctx.currentTime * sr) - r.startFrame }, extra || {}));
    };
    if (script) await script(mark, markNow);
    else await sleep(seconds * 1000);
    const x = await r.stop();
    await post("/upload?name=" + encodeURIComponent(name + ".wav"), new Blob([encodeWavFloat32(x, sr)]),
      "application/octet-stream");
    result.recordings[name] = Object.assign({ file: name + ".wav", sr, frames: x.length, startFrame: r.startFrame, events }, meta);
    log("recorded " + name + " (" + (x.length / sr).toFixed(1) + " s)");
  }

  // ------------------------------------------------------------------ media helpers

  function addAudio(src, opts) {
    const o = opts || {};
    const el = document.createElement("audio");
    el.controls = true;
    if (o.loop !== false) el.loop = true;
    if (o.crossOrigin) el.crossOrigin = o.crossOrigin;
    if (o.id) el.id = o.id;
    if (src) el.src = src;
    (o.parent || document.getElementById("media")).appendChild(el);
    if (src && o.play !== false) el.play().catch((e) => log("play() rejected: " + e.name));
    return el;
  }

  /**
   * Remove an element the test is done with AND release its network connection. Without the
   * src reset, Chrome keeps a paused element's media connection open, and after a few elements
   * the page runs into the 6-connections-per-host limit (HTTP/1.1), which stalls new players and
   * the controller's probes alike. Not used where pruning of a removed element is under test.
   */
  function discard(el) {
    try { el.pause(); } catch (_) { /* ignore */ }
    el.remove();
    el.removeAttribute("src");
    try { el.load(); } catch (_) { /* ignore */ }
  }

  function waitPlaying(el, timeoutMs) {
    const t = el.currentTime;
    return until(() => !el.paused && el.currentTime > t + 0.05, timeoutMs || 8000);
  }

  /** Sample paused/currentTime every 250 ms until stop(); returns a summary. */
  function watchPlayback(el) {
    const samples = [];
    let running = true;
    (async () => {
      while (running) {
        samples.push({ t: performance.now() / 1000, ct: el.currentTime, paused: el.paused, ended: el.ended });
        await sleep(250);
      }
    })();
    return async () => {
      running = false;
      await sleep(300);
      let pausedSeen = false;
      let maxGap = 0;
      let nonAdvancing = 0;
      for (let i = 1; i < samples.length; i++) {
        if (samples[i].paused || samples[i].ended) pausedSeen = true;
        const dt = samples[i].t - samples[i - 1].t;
        const dct = samples[i].ct - samples[i - 1].ct;
        // A loop wrap makes dct negative; count only true stalls.
        if (dct >= 0 && dct < 0.2 * dt) nonAdvancing++;
        maxGap = Math.max(maxGap, dt);
      }
      const wall = samples.length > 1 ? samples[samples.length - 1].t - samples[0].t : 0;
      return { samples: samples.length, wall: +wall.toFixed(2), pausedSeen, nonAdvancing };
    };
  }

  function makeController(fc, extra) {
    return window.Gamma40Controller.create(Object.assign({
      doc: document,
      win: window,
      storage: fc.storage.sync,
      runtime: fc.runtime,
      AudioContextCtor: CountingAudioContext,
      graph: GraphSpy,
      getDestination,
      fetch: countingFetch,
      AbortController: window.AbortController,
    }, extra || {}));
  }

  const hooked = (ctrl, el) => {
    const s = ctrl.stateOf(el);
    return !!s && s.state === "hooked";
  };
  const statusSummary = (s) => s && {
    enabled: s.enabled, contextState: s.contextState, processed: s.processed, pending: s.pending,
    skipped: s.skipped, siteKey: s.siteKey, error: s.error,
  };

  async function statusRoundTrip(fc) {
    const n = fc.sent.length;
    fc.deliver({ type: "gamma40:status?" });
    await until(() => fc.sent.slice(n).some((m) => m.type === "gamma40:status"), 2000);
    const replies = fc.sent.slice(n).filter((m) => m.type === "gamma40:status");
    return replies[replies.length - 1] || null;
  }

  async function setAndSettle(fn, ms) {
    await fn();
    await sleep(ms == null ? 1000 : ms);
  }

  const W = "/media/white.wav";
  const W2 = "/media/white2.wav";
  const CH = "/media/chord.wav";
  const SHORT = "/media/short.wav";

  // ------------------------------------------------------------------ pages

  const pages = {};

  // a. site off (default) then b. site on through storage.
  pages.ab = async () => {
    const fc = makeFakeChrome({});
    const el = addAudio(W);
    check("a: page's own element starts playing", await waitPlaying(el), { paused: el.paused, t: el.currentTime });
    const ctrl = makeController(fc);
    await ctrl.start();
    const stopWatch = watchPlayback(el);
    const t0 = el.currentTime;
    await sleep(3000);
    const w = await stopWatch();
    check("a: no AudioContext created", inst.acCreated === 0, inst.acCreated);
    check("a: createMediaElementSource never called", inst.mesTotal === 0, inst.mesTotal);
    check("a: element has no controller record", ctrl.stateOf(el) === null, ctrl.stateOf(el));
    check("a: no MutationObserver created", inst.moCreated === 0, inst.moCreated);
    check("a: no gesture listeners added", inst.gestureAdds.length === 0, inst.gestureAdds);
    check("a: only settings listeners (storage.onChanged, runtime.onMessage)",
      fc.changed.length === 1 && fc.onMsg.length === 1, { onChanged: fc.changed.length, onMessage: fc.onMsg.length });
    check("a: element keeps playing (currentTime advances, never paused)",
      !w.pausedSeen && w.nonAdvancing === 0 && el.currentTime - t0 > 2.5,
      { advanced: +(el.currentTime - t0).toFixed(2), over_s: 3, watch: w });
    check("a: nothing pushed while off", fc.sent.length === 0, fc.sent.length);
    const st = await statusRoundTrip(fc);
    check("a: status? answered: enabled false, contextState none, processed 0",
      !!st && st.enabled === false && st.contextState === "none" && st.processed === 0, statusSummary(st));
    check("a: still no AudioContext after status request", inst.acCreated === 0, inst.acCreated);

    // Depth/mode changes while off must not wake anything.
    await setAndSettle(() => fc.storage.sync.set({ depth: 0.5, mode: "full" }), 500);
    check("a: settings change while off creates nothing", inst.acCreated === 0 && inst.mesTotal === 0,
      { ac: inst.acCreated, mes: inst.mesTotal });

    // ---- b. turn the site on via storage
    await fc.storage.sync.set({ sites: { [SITE]: true } });
    const ok = await until(() => hooked(ctrl, el), 5000);
    await sleep(500);
    check("b: element hooked after site on", ok, ctrl.stateOf(el));
    check("b: exactly one AudioContext", inst.acCreated === 1, inst.acCreated);
    check("b: createMediaElementSource called once for the element", inst.mesPer.get(el) === 1, inst.mesPer.get(el));
    check("b: context running", ctrl.getContext() && ctrl.getContext().state === "running", ctrl.getContext() && ctrl.getContext().state);
    const pushed = fc.lastStatus();
    check("b: pushed status processed=1 pending=0", !!pushed && pushed.processed === 1 && pushed.pending === 0 && pushed.enabled === true,
      statusSummary(pushed));
    const st2 = await statusRoundTrip(fc);
    check("b: status? reply processed=1", !!st2 && st2.processed === 1, statusSummary(st2));
    check("b: one MutationObserver, gesture listeners added", inst.moCreated === 1 && inst.gestureAdds.length === 3,
      { mo: inst.moCreated, gestures: inst.gestureAdds });
    check("b: new graph built at depth 0 then ramped to target",
      inst.builds.length === 1 && inst.updates.length >= 1 && inst.updates[0].params.depth === 0.5,
      { builds: inst.builds.length, firstUpdate: inst.updates[0] && inst.updates[0].params });
    const ctx = ctrl.getContext();
    info("sampleRate", ctx.sampleRate);
    info("baseLatency", ctx.baseLatency);
    info("outputLatency", ctx.outputLatency);
    await recorderFor(ctx).ready;
    await sleep(500);
    await record(ctx, "b_full_white", { media: "white", mode: "full", depth: 0.5 }, REC_S);

    await setAndSettle(() => fc.deliver({ type: "gamma40:set", settings: { mode: "band" } }));
    await record(ctx, "b_band_white", { media: "white", mode: "band", depth: 0.5 }, REC_S);

    el.src = CH;
    el.play().catch((e) => log("play() rejected: " + e.name));
    check("b: chord src (same-origin) plays", await waitPlaying(el), el.currentTime);
    await sleep(1000);
    check("b: src change keeps the single hook (no second createMediaElementSource)",
      inst.mesPer.get(el) === 1 && hooked(ctrl, el) && ctrl.graphCount() === 1,
      { mes: inst.mesPer.get(el), graphs: ctrl.graphCount() });
    await record(ctx, "b_band_chord", { media: "chord", mode: "band", depth: 0.5 }, REC_S);
    info("controllerErrors", ctrl.errors());
  };

  // c. depth via the live message path and via storage.onChanged; depth 0 reference.
  pages.c = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    const el = addAudio(W);
    const ctrl = makeController(fc);
    await ctrl.start();
    check("c: hooked at start (site preset on)", await until(() => hooked(ctrl, el), 8000), ctrl.stateOf(el));
    const ctx = ctrl.getContext();
    await recorderFor(ctx).ready;
    const lastDepth = () => inst.updates.length && inst.updates[inst.updates.length - 1].params.depth;

    await setAndSettle(() => fc.deliver({ type: "gamma40:set", settings: { depth: 0.25 } }));
    check("c: live message gamma40:set depth 0.25 reached updateGraph", lastDepth() === 0.25, lastDepth());
    check("c: live message did not write storage", fc.data().depth === 0.5, fc.data().depth);
    await record(ctx, "c_full_d25_msg", { media: "white", mode: "full", depth: 0.25, path: "message" }, REC_S);

    await setAndSettle(() => fc.storage.sync.set({ depth: 0.75 }));
    check("c: storage.onChanged depth 0.75 reached updateGraph", lastDepth() === 0.75, lastDepth());
    await record(ctx, "c_full_d75_storage", { media: "white", mode: "full", depth: 0.75, path: "storage" }, REC_S);

    await setAndSettle(() => fc.deliver({ type: "gamma40:set", settings: { depth: 0 } }));
    check("c: depth 0 reached updateGraph", lastDepth() === 0, lastDepth());
    await record(ctx, "c_full_d0", { media: "white", mode: "full", depth: 0, path: "message" }, REC_S);

    await setAndSettle(() => fc.deliver({ type: "gamma40:set", settings: { mode: "band" } }));
    await record(ctx, "c_band_d0", { media: "white", mode: "band", depth: 0, path: "message" }, 12);

    // Does the page's own volume / mute still act on a hooked element? (Report-only.)
    el.volume = 0.5;
    await sleep(300);
    await record(ctx, "c_volume_half", { media: "white", mode: "band", depth: 0, note: "element.volume = 0.5" }, 6);
    el.volume = 1;
    el.muted = true;
    await sleep(300);
    await record(ctx, "c_muted", { media: "white", mode: "band", depth: 0, note: "element.muted = true" }, 4);
    el.muted = false;

    check("c: still one hook and one graph", inst.mesPer.get(el) === 1 && ctrl.graphCount() === 1,
      { mes: inst.mesPer.get(el), graphs: ctrl.graphCount() });
    info("controllerErrors", ctrl.errors());
  };

  // d. toggle off/on while playing.
  pages.d = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    const el = addAudio(W);
    const ctrl = makeController(fc);
    await ctrl.start();
    check("d: hooked at start", await until(() => hooked(ctrl, el), 8000), ctrl.stateOf(el));
    const ctx = ctrl.getContext();
    const graph0 = inst.builds[0];
    await recorderFor(ctx).ready;
    await sleep(500);
    const stopWatch = watchPlayback(el);
    const states = [];
    await record(ctx, "d_toggle_white", { media: "white", mode: "full", depth: 0.5 }, null, async (mark) => {
      await sleep(REC_S * 1000);
      // Off the way the popup does it: live message, then persist.
      await mark("off", () => fc.deliver({ type: "gamma40:set", settings: { sites: { [SITE]: false } } }));
      await fc.storage.sync.set({ sites: {} });
      await sleep(500);
      states.push({ when: "off", status: statusSummary(fc.lastStatus()), ctx: ctx.state, enabled: ctrl.isEnabled() });
      await sleep((REC_S + 0.5) * 1000);
      // On again through storage.onChanged only.
      await mark("on", () => fc.storage.sync.set({ sites: { [SITE]: true } }));
      await sleep(500);
      states.push({ when: "on", status: statusSummary(fc.lastStatus()), ctx: ctx.state, enabled: ctrl.isEnabled() });
      await sleep((REC_S - 0.5) * 1000);
    });
    const w = await stopWatch();
    check("d: element never paused/stalled through off and on", !w.pausedSeen && w.nonAdvancing === 0, w);
    check("d: while off: status enabled=false, context still running",
      states[0].enabled === false && states[0].status && states[0].status.enabled === false && states[0].ctx === "running", states[0]);
    check("d: after on: processed=1, running", states[1].enabled === true && states[1].status && states[1].status.processed === 1 && states[1].ctx === "running", states[1]);
    check("d: same AudioContext, same graph object, one hook, nothing rebuilt",
      ctrl.getContext() === ctx && inst.acCreated === 1 && inst.builds.length === 1 && inst.builds[0] === graph0 &&
        inst.mesPer.get(el) === 1 && ctrl.graphCount() === 1 && inst.updates.every((u) => u.graph === graph0),
      { ac: inst.acCreated, builds: inst.builds.length, mes: inst.mesPer.get(el), graphs: ctrl.graphCount() });
    check("d: off ramp uses enabled:false (no disconnect)",
      result.recordings.d_toggle_white.events[0].params && result.recordings.d_toggle_white.events[0].params.enabled === false,
      result.recordings.d_toggle_white.events[0].params);

    // Click check on a steady chord (no content above ~1 kHz, so a step would stand out).
    el.src = CH;
    el.play().catch((e) => log("play() rejected: " + e.name));
    await waitPlaying(el);
    await sleep(1500);
    await record(ctx, "d_toggle_chord", { media: "chord", mode: "full", depth: 0.5 }, null, async (mark) => {
      await sleep(4000);
      await mark("off", () => fc.deliver({ type: "gamma40:set", settings: { sites: { [SITE]: false } } }));
      await sleep(4000);
      await mark("on", () => fc.deliver({ type: "gamma40:set", settings: { sites: { [SITE]: true } } }));
      await sleep(4000);
    });
    info("gestureAdds", inst.gestureAdds);
    info("gestureRemoves", inst.gestureRemoves);
    info("controllerErrors", ctrl.errors());
  };

  // e. SPA swap: element replaced; src changed; element inserted before it has a source.
  pages.e = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    const a = addAudio(W2, { id: "A" });
    const ctrl = makeController(fc);
    await ctrl.start();
    check("e: first element hooked", await until(() => hooked(ctrl, a), 8000), ctrl.stateOf(a));
    const ctx = ctrl.getContext();
    await recorderFor(ctx).ready;

    a.remove();
    const b = addAudio(W, { id: "B" });
    check("e: swapped-in element hooked via MutationObserver", await until(() => hooked(ctrl, b), 5000), ctrl.stateOf(b));
    await sleep(1800); // > prune delay (1 s after the removal)
    const st = await statusRoundTrip(fc);
    check("e: status counts only the new element (processed=1)", !!st && st.processed === 1, statusSummary(st));
    check("e: new element hooked exactly once; removed (paused) one pruned, not hooked again",
      inst.mesPer.get(b) === 1 && inst.mesPer.get(a) === 1 && ctrl.stateOf(a).state === "pruned" && ctrl.graphCount() === 1,
      { b: inst.mesPer.get(b), a: inst.mesPer.get(a), aState: ctrl.stateOf(a).state, graphs: ctrl.graphCount() });
    info("removedElementPaused", a.paused);
    await record(ctx, "e_swap", { media: "white", mode: "full", depth: 0.5 }, REC_S);

    b.src = W2;
    b.play().catch((x) => log("play() rejected: " + x.name));
    await waitPlaying(b);
    await sleep(800);
    check("e: src change on hooked element keeps one hook, no new graph",
      inst.mesPer.get(b) === 1 && hooked(ctrl, b) && ctrl.graphCount() === 1 && !ctrl.stateOf(b).switched,
      { mes: inst.mesPer.get(b), state: ctrl.stateOf(b), graphs: ctrl.graphCount() });
    await record(ctx, "e_srcchange", { media: "white2", mode: "full", depth: 0.5 }, REC_S);

    b.remove();
    const c = addAudio(null, { id: "C", play: false });
    await sleep(600);
    check("e: element inserted without a source is not hooked yet",
      !hooked(ctrl, c) && !inst.mesPer.get(c), ctrl.stateOf(c));
    c.src = W;
    c.play().catch((x) => log("play() rejected: " + x.name));
    check("e: late src → hooked via media events", await until(() => hooked(ctrl, c), 5000), ctrl.stateOf(c));
    await waitPlaying(c);
    await sleep(800);
    const st2 = await statusRoundTrip(fc);
    check("e: status processed=1 after second swap", !!st2 && st2.processed === 1, statusSummary(st2));
    await record(ctx, "e_latesrc", { media: "white", mode: "full", depth: 0.5 }, REC_S);
    info("controllerErrors", ctrl.errors());
  };

  // f. cross-origin without CORS (skipped), g. with CORS (hooked).
  pages.fg = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    const f = addAudio(ORIGIN_B + "/media/white.wav", { id: "F" });
    const ctrl = makeController(fc);
    await ctrl.start();
    check("f: cross-origin element plays", await waitPlaying(f), f.currentTime);
    await sleep(1500);
    const stopWatch = watchPlayback(f);
    const t0 = f.currentTime;
    await sleep(3000);
    const w = await stopWatch();
    const s = ctrl.stateOf(f);
    check("f: not hooked, reason cross-origin", !!s && s.state === "skipped" && s.reason === "cross-origin", s);
    check("f: createMediaElementSource never called for it", !inst.mesPer.get(f), inst.mesPer.get(f) || 0);
    const st = await statusRoundTrip(fc);
    check("f: status skipped cross-origin=1, processed=0",
      !!st && st.skipped["cross-origin"] === 1 && st.processed === 0, statusSummary(st));
    check("f: keeps playing", !w.pausedSeen && w.nonAdvancing === 0 && f.currentTime - t0 > 2.5,
      { advanced: +(f.currentTime - t0).toFixed(2), watch: w });
    info("f_audioContextCreated", inst.acCreated);
    info("f_popupText", window.Gamma40Controller.statusText(window.Gamma40Controller.aggregateStatus([st])).text);

    const g = addAudio(ORIGIN_B + "/cors/media/white2.wav", { id: "G", crossOrigin: "anonymous" });
    check("g: CORS element hooked", await until(() => hooked(ctrl, g), 8000), ctrl.stateOf(g));
    await waitPlaying(g);
    await sleep(800);
    const st2 = await statusRoundTrip(fc);
    check("g: status processed=1, cross-origin=1", !!st2 && st2.processed === 1 && st2.skipped["cross-origin"] === 1,
      statusSummary(st2));
    check("g: hooked exactly once", inst.mesPer.get(g) === 1, inst.mesPer.get(g));
    const ctx = ctrl.getContext();
    await recorderFor(ctx).ready;
    const t1 = f.currentTime;
    await record(ctx, "g_cors", { media: "white2", mode: "full", depth: 0.5 }, REC_S);
    check("f: cross-origin element still playing after g", !f.paused && f.currentTime - t1 > REC_S - 2,
      { advanced: +(f.currentTime - t1).toFixed(2) });

    // Known limitation, measured: a hooked element that switches to cross-origin media without
    // CORS cannot be un-hooked and goes silent; the controller should count it as switched.
    g.removeAttribute("crossorigin");
    g.src = ORIGIN_B + "/media/white2.wav";
    g.play().catch((x) => log("play() rejected: " + x.name));
    await waitPlaying(g);
    await sleep(800);
    const st3 = await statusRoundTrip(fc);
    check("g→switched: status counts it as switched-cross-origin, not processed",
      !!st3 && st3.skipped["switched-cross-origin"] === 1 && st3.processed === 0, statusSummary(st3));
    info("g_switched_popupText", window.Gamma40Controller.statusText(window.Gamma40Controller.aggregateStatus([st3])).text);
    await record(ctx, "g_switched_nocors", { media: "white2", note: "hooked element switched to cross-origin src without CORS" }, 4);
    info("controllerErrors", ctrl.errors());
  };

  // f control: why the guard is needed (no controller involved).
  pages.fctl = async () => {
    const ctx = new RealAC();
    await until(() => ctx.state === "running", 3000);
    const rec = recorderFor(ctx);
    await rec.ready;
    const x = addAudio(ORIGIN_B + "/media/white.wav", { id: "X" });
    await waitPlaying(x);
    const srcX = ctx.createMediaElementSource(x);
    srcX.connect(rec.tap);
    await sleep(500);
    const t0 = x.currentTime;
    await record(ctx, "fctl_crossorigin_nocors", { media: "white", note: "cross-origin, no CORS, routed by hand" }, 5);
    check("fctl: cross-origin element keeps advancing while routed", !x.paused && x.currentTime - t0 > 4, x.currentTime - t0);
    x.pause();
    x.remove();
    // The auditor's reproduction: a SAME-ORIGIN URL that redirects to another origin (no CORS)
    // routed through Web Audio by hand. currentSrc stays same-origin, the output is silence.
    const rx = addAudio("/redir/xo/white.wav", { id: "RX" });
    await waitPlaying(rx);
    info("fctl_redirect_currentSrc", rx.currentSrc);
    const srcRX = ctx.createMediaElementSource(rx);
    srcRX.connect(rec.tap);
    await sleep(500);
    await record(ctx, "fctl_redirect_xo", { media: "white", note: "same-origin URL, 302 to other origin, routed by hand" }, 5);
    rx.pause();
    rx.remove();
    const y = addAudio(W, { id: "Y" });
    await waitPlaying(y);
    const srcY = ctx.createMediaElementSource(y);
    srcY.connect(rec.tap);
    await sleep(500);
    await record(ctx, "fctl_sameorigin", { media: "white", note: "same-origin, routed by hand (positive control)" }, 5);
  };

  // h. autoplay blocked (second Chrome without the autoplay flag); real click sent over CDP.
  pages.h = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    const el = addAudio(W, { play: false });
    el.preload = "auto";
    let playErr = null;
    try {
      await el.play();
    } catch (e) {
      playErr = e.name;
    }
    info("h_initialPlay", playErr || "allowed");
    const ctrl = makeController(fc);
    await ctrl.start();
    await until(() => ctrl.stateOf(el) && ctrl.stateOf(el).state === "pending", 5000);
    await sleep(1500);
    const ctx = ctrl.getContext();
    check("h: AudioContext created and suspended", !!ctx && ctx.state === "suspended", ctx && ctx.state);
    check("h: element queued as pending, not hooked", ctrl.stateOf(el) && ctrl.stateOf(el).state === "pending", ctrl.stateOf(el));
    check("h: createMediaElementSource not called while suspended", !inst.mesPer.get(el), inst.mesPer.get(el) || 0);
    const st = await statusRoundTrip(fc);
    check("h: status pending=1 processed=0", !!st && st.pending === 1 && st.processed === 0, statusSummary(st));
    info("h_popupText", window.Gamma40Controller.statusText(window.Gamma40Controller.aggregateStatus([st])).text);

    // Page's own click handler starts playback (like a site's play button).
    let clicked = false;
    window.addEventListener("click", function pageOwnHandler() {
      clicked = true;
      el.play().catch((e) => log("play() after click rejected: " + e.name));
    });
    window.__g40WantClick = 1; // run_live.py sends one trusted click per request
    log("waiting for a trusted click (sent by run_live.py over CDP)");
    const gotClick = await until(() => clicked, 30000, 50);
    check("h: trusted click received", gotClick, clicked);
    if (!gotClick) return;
    check("h: context running after click", await until(() => ctx.state === "running", 5000), ctx.state);
    check("h: queued element hooked after click", await until(() => hooked(ctrl, el), 5000), ctrl.stateOf(el));
    check("h: hooked exactly once", inst.mesPer.get(el) === 1, inst.mesPer.get(el));
    check("h: element plays after click", await waitPlaying(el), { paused: el.paused, t: el.currentTime });
    await sleep(800);
    const st2 = await statusRoundTrip(fc);
    check("h: status processed=1 pending=0", !!st2 && st2.processed === 1 && st2.pending === 0, statusSummary(st2));
    await recorderFor(ctx).ready;
    await record(ctx, "h_after_click", { media: "white", mode: "full", depth: 0.5 }, REC_S);

    // m. Site turned off, then the context leaves "running"; a real click must bring it back.
    fc.deliver({ type: "gamma40:set", settings: { sites: { [SITE]: false } } });
    await sleep(600);
    check("m: site off: controller disabled, element still hooked, gesture listeners kept (something is routed)",
      !ctrl.isEnabled() && hooked(ctrl, el) && inst.gestureRemoves.length === 0 && inst.gestureAdds.length === 3,
      { enabled: ctrl.isEnabled(), state: ctrl.stateOf(el), adds: inst.gestureAdds.length, removes: inst.gestureRemoves.length });
    // m1. This document has sticky activation (it was clicked), so Chrome lets resume() succeed:
    //     the controller should bring the context back by itself.
    const tS = performance.now();
    await ctx.suspend();
    const back = await until(() => ctx.state === "running", 3000, 5);
    check("m1: off + context suspended -> controller resumes it on statechange (sticky activation)",
      back, { ms: Math.round(performance.now() - tS), state: ctx.state });
    // m2. Emulate a document WITHOUT activation: resume() only proceeds while a user gesture is
    //     active (navigator.userActivation.isActive), otherwise it never settles - like Chrome
    //     before the first click. Then a real trusted click is sent.
    const realResume = ctx.resume.bind(ctx);
    const resumeCalls = [];
    ctx.resume = function () {
      const active = navigator.userActivation.isActive;
      resumeCalls.push({ active, state: ctx.state });
      return active ? realResume() : new Promise(() => {});
    };
    await ctx.suspend();
    await sleep(1500);
    const stuck = ctx.state;
    const callsBeforeClick = resumeCalls.length;
    let resumedAt = null;
    ctx.addEventListener("statechange", () => { if (ctx.state === "running" && resumedAt === null) resumedAt = performance.now(); });
    const tClick = performance.now();
    window.__g40WantClick = 2;
    const runningAgain = await until(() => ctx.state === "running", 30000, 20);
    check("m2: while suspended with resume held, context stays suspended (controller retried without a gesture)",
      stuck === "suspended" && callsBeforeClick >= 1 && resumeCalls.slice(0, callsBeforeClick).every((c) => !c.active),
      { stateBeforeClick: stuck, resumeCallsBeforeClick: callsBeforeClick });
    check("m2: a real click (Input.dispatchMouseEvent) -> controller calls resume() during the gesture -> running",
      runningAgain && resumeCalls.slice(callsBeforeClick).some((c) => c.active),
      { state: ctx.state, callsAfterClick: resumeCalls.slice(callsBeforeClick), msFromClickRequest: resumedAt ? Math.round(resumedAt - tClick) : null });
    delete ctx.resume;
    check("m2: element still playing and hooked after the click", !el.paused && hooked(ctrl, el), { paused: el.paused, state: ctrl.stateOf(el) });
    await sleep(500);
    await record(ctx, "m_off_after_click", { media: "white", mode: "full", depth: 0, note: "site off: expect unmodulated, dry level" }, 12);
    info("controllerErrors", ctrl.errors());
  };

  // i. cross-origin iframe: site key must come from the top frame.
  pages.i = async () => {
    const SETTINGS = {
      pos: { sites: { [SITE]: true }, depth: 0.5, mode: "full" },
      neg: { sites: { [new URL(ORIGIN_B).hostname]: true }, depth: 0.5, mode: "full" },
    };
    const results = {};
    window.addEventListener("message", (e) => {
      const m = e.data || {};
      if (m.type === "g40-bridge-get") e.source.postMessage({ type: "g40-bridge-data", data: SETTINGS[m.which] }, e.origin);
      if (m.type === "g40-child-done") results[m.which] = m;
    });
    for (const which of ["pos", "neg"]) {
      const fr = document.createElement("iframe");
      fr.width = 400;
      fr.height = 200;
      fr.src = ORIGIN_B + "/test/live.html?page=iframe-child&which=" + which + "&rec=" + REC_S;
      document.getElementById("media").appendChild(fr);
      const ok = await until(() => results[which], (REC_S + 40) * 1000, 200);
      check("i: iframe (" + which + ") finished", ok, results[which] || null);
      fr.remove();
    }
  };

  pages["iframe-child"] = async () => {
    const which = Q.get("which");
    const remoteGet = () => new Promise((resolve) => {
      const onMsg = (e) => {
        if (e.data && e.data.type === "g40-bridge-data") {
          window.removeEventListener("message", onMsg);
          resolve(e.data.data);
        }
      };
      window.addEventListener("message", onMsg);
      parent.postMessage({ type: "g40-bridge-get", which }, "*");
    });
    const fc = makeFakeChrome({}, remoteGet);
    const el = addAudio(W);
    await waitPlaying(el);
    const ctrl = makeController(fc);
    await ctrl.start();
    info("location", { hostname: location.hostname, ancestorOrigins: Array.from(location.ancestorOrigins || []) });
    check("i/" + which + ": controller isTop=false", ctrl.isTop === false, ctrl.isTop);
    check("i/" + which + ": site key is the top frame's host (" + new URL(document.referrer || location.ancestorOrigins[0]).hostname + ")",
      ctrl.siteKey === new URL(location.ancestorOrigins[location.ancestorOrigins.length - 1]).hostname, ctrl.siteKey);
    if (which === "pos") {
      check("i/pos: enabled (top site on) and element hooked", await until(() => hooked(ctrl, el), 8000),
        { enabled: ctrl.isEnabled(), state: ctrl.stateOf(el) });
      const ctx = ctrl.getContext();
      await recorderFor(ctx).ready;
      await sleep(500);
      await record(ctx, "i_iframe", { media: "white", mode: "full", depth: 0.5 }, REC_S);
    } else {
      await sleep(2000);
      check("i/neg: frame's own host on but top site off -> stays off, no AudioContext",
        !ctrl.isEnabled() && inst.acCreated === 0 && !inst.mesPer.get(el), { enabled: ctrl.isEnabled(), ac: inst.acCreated });
    }
    await finish();
    parent.postMessage({ type: "g40-child-done", which, checks: result.checks }, "*");
  };

  // ------------------------------------------------------------------ redirect probe, late crossOrigin, pruning

  const probeCounts = () => fetch("/probes").then((r) => r.json());
  const fetchesFor = (path) => inst.fetches.filter((f) => new URL(f.url, location.href).pathname + new URL(f.url, location.href).search === path).length;

  /** Sample an element's controller state and playback every `ms` until pred() or timeout. */
  async function timeline(ctrl, el, pred, timeoutMs, ms) {
    const out = [];
    const t0 = performance.now();
    for (;;) {
      const st = ctrl.stateOf(el);
      out.push({ t: Math.round(performance.now() - t0), state: st && st.state, paused: el.paused, ct: +el.currentTime.toFixed(2),
        mes: inst.mesPer.get(el) || 0 });
      if (pred() || performance.now() - t0 > timeoutMs) return out;
      await sleep(ms || 100);
    }
  }

  // j. redirect probe
  pages.j = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    const ctrl = makeController(fc);
    await ctrl.start();

    // j1. same-origin URL -> 302 -> other origin, no CORS: must never be routed
    const x = addAudio("/redir/xo/white.wav", { id: "JX" });
    check("j1: redirected element plays", await waitPlaying(x), { t: x.currentTime, currentSrc: x.currentSrc });
    await until(() => ctrl.stateOf(x) && ctrl.stateOf(x).state === "skipped", 6000);
    const wx = watchPlayback(x);
    const tx = x.currentTime;
    await sleep(3000);
    const wxs = await wx();
    const stX = await statusRoundTrip(fc);
    check("j1: same-origin URL redirecting cross-origin -> skipped as cross-origin, never passed to createMediaElementSource",
      ctrl.stateOf(x).state === "skipped" && ctrl.stateOf(x).reason === "cross-origin" && !inst.mesPer.get(x),
      { state: ctrl.stateOf(x), mes: inst.mesPer.get(x) || 0, currentSrc: x.currentSrc, probes: fetchesFor("/redir/xo/white.wav") });
    check("j1: status counts it as cross-origin", !!stX && stX.skipped["cross-origin"] === 1 && stX.processed === 0, statusSummary(stX));
    check("j1: keeps playing", !wxs.pausedSeen && wxs.nonAdvancing === 0 && x.currentTime - tx > 2.5,
      { advanced: +(x.currentTime - tx).toFixed(2), watch: wxs });
    info("j1_controllerErrors", ctrl.errors());

    // j2. same-origin URL -> 302 -> same origin: hooked and modulated
    const y = addAudio("/redir/same/white2.wav", { id: "JY" });
    check("j2: same-origin redirect -> hooked", await until(() => hooked(ctrl, y), 8000),
      { state: ctrl.stateOf(y), probes: fetchesFor("/redir/same/white2.wav") });
    check("j2: hooked exactly once", inst.mesPer.get(y) === 1, inst.mesPer.get(y));
    await waitPlaying(y);
    const ctx = ctrl.getContext();
    await recorderFor(ctx).ready;
    await sleep(500);
    await record(ctx, "j_redirect_same", { media: "white2", mode: "full", depth: 0.5 }, REC_S);
    discard(x); discard(y);
    await sleep(1500);

    // j3. many elements sharing one URL -> exactly one probe
    const u = "/media/chord.wav?j3=" + Date.now();
    const before = await probeCounts();
    const els = [0, 1, 2, 3].map((i) => addAudio(u, { id: "J3" + i }));
    const allHooked = await until(() => els.every((e) => hooked(ctrl, e)), 8000);
    const after = await probeCounts();
    const key = "A " + u;
    check("j3: 4 elements sharing one same-origin URL all hooked after exactly ONE probe",
      allHooked && (after[key] || 0) - (before[key] || 0) === 1 && fetchesFor(u) === 1 && els.every((e) => inst.mesPer.get(e) === 1),
      { hooked: els.map((e) => ctrl.stateOf(e).state), serverProbes: after[key] || 0, controllerFetches: fetchesFor(u),
        fetchInit: inst.fetches.filter((f) => f.url.indexOf("j3=") >= 0)[0] });
    for (const e of els) discard(e);
    await sleep(1500);

    // j4. probe held 1.5 s by the server: element is "checking", not hooked, and playing meanwhile
    const tAdd4 = performance.now();
    const z = addAudio("/slow/1500/media/white.wav", { id: "JZ" });
    z.addEventListener("playing", () => info("j4_msToPlaying", Math.round(performance.now() - tAdd4)), { once: true });
    let stChecking = null;
    const tlP = timeline(ctrl, z, () => hooked(ctrl, z), 6000, 100);
    await sleep(700);
    stChecking = await statusRoundTrip(fc);
    const tl = await tlP;
    const checkingRows = tl.filter((r) => r.state === "checking");
    const firstHook = tl.find((r) => r.state === "hooked");
    const playedWhileChecking = checkingRows.length > 2 && checkingRows[checkingRows.length - 1].ct > checkingRows[0].ct &&
      checkingRows.every((r) => r.mes === 0);
    check("j4: delayed probe -> 'checking', never passed to createMediaElementSource until the probe answers, then hooked",
      checkingRows.length > 0 && checkingRows.every((r) => r.mes === 0) && !!firstHook && firstHook.t >= 1300,
      { checkingSamples: checkingRows.length, hookedAtMs: firstHook ? firstHook.t : null });
    check("j4: the element PLAYS while its probe is outstanding (the probe must not delay the page's own load)",
      playedWhileChecking,
      { checkingSamples: checkingRows.length, checkingFromMs: checkingRows.length ? checkingRows[0].t : null,
        checkingToMs: checkingRows.length ? checkingRows[checkingRows.length - 1].t : null,
        playedDuringChecking: checkingRows.length ? +(checkingRows[checkingRows.length - 1].ct - checkingRows[0].ct).toFixed(2) : 0,
        hookedAtMs: firstHook ? firstHook.t : null });
    check("j4: status while checking: checking=1 -> 'Checking where the player's media comes from'",
      !!stChecking && stChecking.checking === 1 &&
        window.Gamma40Controller.statusText(window.Gamma40Controller.aggregateStatus([stChecking])).text === "Checking where the player's media comes from",
      statusSummary(stChecking) && Object.assign(statusSummary(stChecking), { checking: stChecking.checking }));
    await waitPlaying(z);
    await sleep(500);
    await record(ctx, "j_delayed_probe", { media: "white", mode: "full", depth: 0.5 }, REC_S);
    discard(z);
    await sleep(1500);

    info("sizes_end", ctrl.sizes());
    info("controllerErrors", ctrl.errors());
  };


  // j5. a probe that never answers (server holds it 6 s > the 4 s timeout). Own page, so we can
  //     also check that no AudioContext is ever created for the element.
  pages.j5 = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    const ctrl = makeController(fc);
    await ctrl.start();
    const tAdd = performance.now();
    const w = addAudio("/slow/6000/media/white2.wav", { id: "JW" });
    w.addEventListener("playing", () => info("j5_msToPlaying", Math.round(performance.now() - tAdd)), { once: true });
    const watch = watchPlayback(w);
    const statuses = [];
    const tlP = timeline(ctrl, w, () => ctrl.stateOf(w) && ctrl.stateOf(w).state === "skipped", 30000, 250);
    for (const at of [2000, 7000, 12000]) {
      await sleep(at - (performance.now() - tAdd));
      const st = await statusRoundTrip(fc);
      statuses.push({ atMs: Math.round(performance.now() - tAdd), checking: st && st.checking, unverified: st && st.skipped.unverified,
        text: window.Gamma40Controller.statusText(window.Gamma40Controller.aggregateStatus([st])).text });
    }
    const tl = await tlP;
    await sleep(1500);
    const stEnd = await statusRoundTrip(fc);
    const wsum = await watch();
    const first = tl.find((r) => r.ct > 0.05);
    const skippedAt = tl.find((r) => r.state === "skipped");
    info("j5_statusTimeline", statuses);
    info("j5_stateTimeline", tl.filter((r, i) => i === 0 || r.state !== tl[i - 1].state));
    check("j5: element plays from the start while the probe hangs", !!first && first.t < 1000,
      { firstAdvancingAtMs: first ? first.t : null });
    check("j5: status reads 'Checking…' during the first probe", statuses[0].checking === 1 &&
      statuses[0].text === "Checking where the player's media comes from", statuses[0]);
    check("j5: after 3 timeouts -> skipped as 'unverified' with the new status line",
      !!skippedAt && ctrl.stateOf(w).reason === "unverified" && stEnd.skipped.unverified === 1 && stEnd.checking === 0 &&
        window.Gamma40Controller.statusText(window.Gamma40Controller.aggregateStatus([stEnd])).text ===
          "Can't process this player (its media source could not be checked)",
      { skippedAtMs: skippedAt ? skippedAt.t : null, state: ctrl.stateOf(w), status: statusSummary(stEnd) });
    check("j5: never hooked, no AudioContext created, played normally throughout",
      tl.every((r) => r.mes === 0) && inst.acCreated === 0 && !wsum.pausedSeen && wsum.nonAdvancing === 0 && !w.paused,
      { ac: inst.acCreated, watch: wsum, played: +w.currentTime.toFixed(1) });
    const sz = ctrl.sizes();
    check("j5: no probe timers, in-flight probes or waiters left", sz.probeRetryTimers === 0 && sz.probeInflight === 0 && sz.probeWaiters === 0, sz);
    discard(w);
    info("controllerErrors", ctrl.errors());
  };

  // Standalone reproduction (no extension code): a same-origin Range fetch for the media URL,
  // then an <audio> for the same URL; time to "playing" with and without cache: "no-store".
  pages.probectl = async () => {
    const out = {};
    for (const variant of ["default", "no-store", "none"]) {
      const url = "/slow/1500/media/white.wav?probectl=" + variant;
      const t0 = performance.now();
      if (variant !== "none") {
        const init = { mode: "same-origin", credentials: "same-origin", headers: { Range: "bytes=0-0" } };
        if (variant === "no-store") init.cache = "no-store";
        fetch(url, init).then((r) => r.body && r.body.cancel()).catch(() => {});
      }
      const a = addAudio(url, { id: "PC-" + variant });
      await new Promise((r) => a.addEventListener("playing", r, { once: true }));
      out[variant] = Math.round(performance.now() - t0);
      discard(a);
      await sleep(300);
    }
    info("probectl_msToPlaying", out);
    check("probectl: with cache:'no-store' the probe no longer delays the element (< 500 ms to playing)",
      out["no-store"] < 500, out);
  };

  // j6. Regression for connection starvation (run_live.py serves every page from its own origin,
  //     so the 5 streams below are the only other connections to this host). Chrome allows 6
  //     HTTP/1.1 connections per host. With 5 held, a probe sent before the element's own request
  //     takes the last one and, if the server never answers it, the element waits for the probe's
  //     4 s timeout. The controller must let the element's request go first. run_live.py checks
  //     the server side (5 connections held at insertion, request order, request delay).
  //     j6b (report only): the same with preload="metadata" and play() 1.5 s after insertion.
  pages.j6 = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    let tIns = null;
    let probeOf = null; // the element whose probe calls are being timed
    const calls = [];
    const timedFetch = (url, init) => {
      calls.push({ url: String(url), atMs: tIns == null ? null : Math.round(performance.now() - tIns),
        readyState: probeOf ? probeOf.readyState : null });
      return countingFetch(url, init);
    };
    const ctrl = makeController(fc, { fetch: timedFetch });
    await ctrl.start();

    const streams = [];
    for (let i = 0; i < 5; i++) {
      const ac = new AbortController();
      const ok = fetch("/stream?j6=" + i, { signal: ac.signal, cache: "no-store" }).then((r) => {
        const rd = r.body.getReader();
        (async () => { try { for (;;) { if ((await rd.read()).done) break; } } catch (_) { /* aborted */ } })();
        return true;
      }, () => false);
      streams.push({ ac, ok });
    }
    const established = await Promise.all(streams.map((s) => s.ok));
    await sleep(300);
    // Nothing else may be in flight from here to the insertion (no log() calls): the marker
    // request gives the server the insertion time.
    await fetch("/mark?j6=insert", { cache: "no-store" });
    const url = "/slow/60000/media/white.wav?j6=1";
    tIns = performance.now();
    const el = addAudio(url, { id: "J6" });
    probeOf = el;
    let msToPlaying = null;
    el.addEventListener("playing", () => { if (msToPlaying === null) msToPlaying = Math.round(performance.now() - tIns); });
    await until(() => msToPlaying !== null, 6000);
    const ct0 = el.currentTime;
    const watch = watchPlayback(el);
    await sleep(3000);
    const ws = await watch();
    const advanced = +(el.currentTime - ct0).toFixed(2);
    const probeCalls = calls.filter((c) => c.url.indexOf("j6=1") >= 0);
    check("j6: 5 long-lived streaming connections to this origin established before the insertion",
      established.every(Boolean), established);
    check("j6: 'playing' within 500 ms of insertion (5 connections held, probe never answered)",
      msToPlaying !== null && msToPlaying < 500, { msToPlaying });
    check("j6: element advances (3 s watch)", advanced > 2.5 && ws.nonAdvancing === 0 && !ws.pausedSeen,
      { advanced, watch: ws });
    check("j6: the controller started the probe only once the element had metadata (readyState >= 1)",
      probeCalls.length > 0 && probeCalls[0].readyState >= 1, { firstProbeCall: probeCalls[0] || null, calls: probeCalls.length });
    info("j6_msToPlaying", msToPlaying);
    info("j6_probeCalls", probeCalls);
    info("j6_state", ctrl.stateOf(el));
    discard(el);
    await until(() => ctrl.sizes().probeInflight === 0, 8000);
    await sleep(500);

    // j6b, report only
    await fetch("/mark?j6=residual", { cache: "no-store" });
    const p = document.createElement("audio");
    p.preload = "metadata";
    p.controls = true;
    p.id = "J6B";
    tIns = performance.now();
    p.src = "/slow/60000/media/white.wav?j6b=1";
    document.getElementById("media").appendChild(p);
    probeOf = p;
    await sleep(1500 - (performance.now() - tIns));
    const tPlay = performance.now();
    const atPlay = { readyState: p.readyState, bufferedEnd: p.buffered.length ? +p.buffered.end(p.buffered.length - 1).toFixed(2) : 0 };
    let pPlaying = null;
    p.addEventListener("playing", () => { if (pPlaying === null) pPlaying = Math.round(performance.now() - tPlay); });
    p.play().catch((e) => log("j6b play() rejected: " + e.name));
    const w2 = watchPlayback(p);
    await sleep(6000);
    const ws2 = await w2();
    info("j6b_residual", { atPlay, msToPlayingAfterPlay: pPlaying, currentTimeAfter6s: +p.currentTime.toFixed(2),
      watch: ws2, probeCalls: calls.filter((c) => c.url.indexOf("j6b=1") >= 0), state: ctrl.stateOf(p) });
    discard(p);
    for (const s of streams) s.ac.abort();
    await until(() => ctrl.sizes().probeInflight === 0, 8000);
    info("controllerErrors", ctrl.errors());
  };

  // k. crossOrigin added AFTER a no-CORS load; then a new load with CORS
  pages.k = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    const ctrl = makeController(fc);
    await ctrl.start();
    const el = addAudio(ORIGIN_B + "/media/white.wav", { id: "K" });
    await waitPlaying(el);
    check("k: no-CORS cross-origin element skipped", await until(() => ctrl.stateOf(el) && ctrl.stateOf(el).state === "skipped", 5000), ctrl.stateOf(el));
    el.setAttribute("crossorigin", "anonymous"); // no new load: the resource stays tainted
    const wk = watchPlayback(el);
    const t0 = el.currentTime;
    ctrl.scan();
    window.dispatchEvent(new PointerEvent("pointerdown"));
    await sleep(1100);
    const st1 = await statusRoundTrip(fc);
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "a" }));
    await sleep(1100);
    ctrl.scan();
    await sleep(300);
    const wks = await wk();
    check("k: crossorigin added after the load -> still skipped across scans, gestures and status requests",
      ctrl.stateOf(el).state === "skipped" && ctrl.stateOf(el).reason === "cross-origin" && ctrl.stateOf(el).cors === null && !inst.mesPer.get(el) &&
        !!st1 && st1.skipped["cross-origin"] === 1,
      { state: ctrl.stateOf(el), mes: inst.mesPer.get(el) || 0, status: statusSummary(st1) });
    check("k: still playing", !wks.pausedSeen && wks.nonAdvancing === 0 && el.currentTime - t0 > 2, { advanced: +(el.currentTime - t0).toFixed(2), watch: wks });
    el.src = ORIGIN_B + "/cors/media/white.wav"; // new load, now in CORS mode with ACAO
    el.play().catch((e) => log("play() rejected: " + e.name));
    check("k: new load with CORS -> hooked", await until(() => hooked(ctrl, el), 8000), ctrl.stateOf(el));
    check("k: snapshot taken at loadstart is 'anonymous'; one createMediaElementSource",
      ctrl.stateOf(el).cors === "anonymous" && inst.mesPer.get(el) === 1, { state: ctrl.stateOf(el), mes: inst.mesPer.get(el) });
    await waitPlaying(el);
    const ctx = ctrl.getContext();
    await recorderFor(ctx).ready;
    await sleep(500);
    await record(ctx, "k_cors_reload", { media: "white", mode: "full", depth: 0.5 }, REC_S);
    info("controllerErrors", ctrl.errors());
  };

  // l. pruning and restore
  pages.l = async () => {
    const fc = makeFakeChrome({ sites: { [SITE]: true }, depth: 0.5, mode: "full" });
    const ctrl = makeController(fc);
    await ctrl.start();
    const first = addAudio(W, { id: "L0" });
    await until(() => hooked(ctrl, first), 8000);
    const ctx = ctrl.getContext();
    await recorderFor(ctx).ready;
    first.pause();
    first.remove();

    // (i) 32 more swaps, each element plays ~0.5 s and is removed
    const N = 32;
    const swapped = [];
    await record(ctx, "l_swap", { media: "white", mode: "full", depth: 0.5, note: N + " swaps" }, null, async () => {
      for (let i = 0; i < N; i++) {
        const el = addAudio(SHORT, { id: "LS" + i }); // 6 s file: fully buffered, connection closes
        swapped.push(el);
        await until(() => hooked(ctrl, el) && !el.paused && el.currentTime > 0.05, 5000);
        await sleep(500);
        el.remove();
      }
    });
    const sizesJustAfter = ctrl.sizes();
    const builds = inst.builds.length;
    await sleep(3500); // sweep (1 s) + heartbeat (2 s)
    const sizesAfter = ctrl.sizes();
    check("l(i): after 33 swaps and the prune delay: graphs, live elements, directs, pending all 0",
      sizesAfter.graphs === 0 && sizesAfter.live === 0 && sizesAfter.directs === 0 && sizesAfter.pending === 0 &&
        sizesAfter.probeInflight === 0 && sizesAfter.probeWaiters === 0 &&
        swapped.every((e) => ctrl.stateOf(e).state === "pruned") && inst.destroys.length === builds,
      { justAfterLastSwap: sizesJustAfter, afterPruneDelay: sizesAfter, graphsBuilt: builds, graphsDestroyed: inst.destroys.length,
        hooks: swapped.reduce((n, e) => n + (inst.mesPer.get(e) || 0), 0) });
    const n0 = inst.updates.length;
    fc.deliver({ type: "gamma40:set", settings: { depth: 0.45 } });
    await sleep(200);
    const updPerChangeNoLive = inst.updates.length - n0;
    fc.deliver({ type: "gamma40:set", settings: { depth: 0.5 } });
    await sleep(200);

    // (ii) remove a PLAYING element and keep it playing detached: not pruned
    const P = addAudio(W2, { id: "LP" });
    await until(() => hooked(ctrl, P) && !P.paused, 8000);
    await sleep(500);
    P.remove();
    await sleep(100);
    const pausedByRemoval = P.paused;
    P.play().catch((e) => log("detached play() rejected: " + e.name));
    const replayed = await waitPlaying(P);
    await sleep(4500); // > sweep delay + 2 heartbeats
    const n1 = inst.updates.length;
    fc.deliver({ type: "gamma40:set", settings: { depth: 0.45 } });
    await sleep(200);
    const updPerChangeOneLive = inst.updates.length - n1;
    fc.deliver({ type: "gamma40:set", settings: { depth: 0.5 } });
    await sleep(800);
    check("l(i): updateGraph calls per settings change bounded by live graphs (0 live -> 0 calls, 1 live -> 1 call)",
      updPerChangeNoLive === 0 && updPerChangeOneLive === 1, { noLive: updPerChangeNoLive, oneLive: updPerChangeOneLive });
    const stP = await statusRoundTrip(fc);
    check("l(ii): detached but playing element is NOT pruned (state hooked, graph kept, counted)",
      replayed && P.isConnected === false && !P.paused && ctrl.stateOf(P).state === "hooked" && ctrl.graphCount() === 1 && stP.processed === 1,
      { pausedByRemoval, replayed, state: ctrl.stateOf(P), graphs: ctrl.graphCount(), status: statusSummary(stP) });
    await record(ctx, "l_detached_playing", { media: "white2", mode: "full", depth: 0.5 }, REC_S);

    // (iii) prune P (pause while detached), then play() it again while detached.
    // Control first: Q is attached, hooked and paused (never pruned); time from its play event to sound.
    const Q = addAudio(W, { id: "LQ", play: false });
    Q.preload = "auto";
    await until(() => hooked(ctrl, Q), 8000);
    P.pause();
    const prunedOk = await until(() => ctrl.stateOf(P).state === "pruned", 4000);
    check("l(iii): paused detached element pruned (its graph destroyed, source kept; only Q's graph left)",
      prunedOk && ctrl.graphCount() === 1 && inst.destroys.length >= builds + 1,
      { state: ctrl.stateOf(P), graphs: ctrl.graphCount(), graphsDestroyedSinceSwaps: inst.destroys.length - builds,
        note: "2 = P was also pruned+restored in the ~100 ms between removal (which pauses it) and play() in (ii), when a heartbeat sweep landed there",
        sizes: ctrl.sizes() });
    await record(ctx, "l_restart", { media: "white2", mode: "full", depth: 0.5, note: "Q control, then pruned P" }, null, async (mark, markNow) => {
      await sleep(1000);
      Q.addEventListener("play", () => markNow("Q play"), { once: true });
      Q.play();
      await sleep(4000);
      Q.pause();
      await sleep(1500);
      P.addEventListener("play", () => markNow("P play", { stateAtPlay: ctrl.stateOf(P).state }), { once: true });
      P.play();
      await sleep(REC_S * 1000);
    });
    check("l(iii): pruned element restored on play (hooked, new graph), still one createMediaElementSource",
      ctrl.stateOf(P).state === "hooked" && inst.mesPer.get(P) === 1 && !ctrl.stateOf(P).direct,
      { state: ctrl.stateOf(P), mes: inst.mesPer.get(P), graphs: ctrl.graphCount() });
    Q.pause();
    Q.remove();

    // (iv) re-attach a pruned element
    P.pause();
    await until(() => ctrl.stateOf(P).state === "pruned", 4000);
    const prunedBeforeAttach = ctrl.stateOf(P).state;
    document.getElementById("media").appendChild(P);
    const restoredByAttach = await until(() => ctrl.stateOf(P).state === "hooked", 3000);
    check("l(iv): re-attaching a pruned element restores it; still exactly one createMediaElementSource",
      prunedBeforeAttach === "pruned" && restoredByAttach && inst.mesPer.get(P) === 1,
      { before: prunedBeforeAttach, after: ctrl.stateOf(P), mes: inst.mesPer.get(P) });
    P.play();
    await waitPlaying(P);
    await sleep(500);
    await record(ctx, "l_reattach", { media: "white2", mode: "full", depth: 0.5 }, REC_S);

    // (v) prune, then restore while the context is NOT running. With autoplay allowed (or after
    // any click) Chrome resumes a suspended context within milliseconds, so the controller's
    // resume() calls are held by a wrapper on this one context instance until we release them.
    P.pause();
    P.remove();
    await until(() => ctrl.stateOf(P).state === "pruned", 4000);
    const realResume = ctx.resume.bind(ctx);
    let heldResumes = 0;
    ctx.resume = () => { heldResumes++; return new Promise(() => {}); };
    let directAtPlay = null;
    let upgradeSeen = null;
    await record(ctx, "l_suspended_restore", { media: "white2", mode: "full", depth: 0.5 }, null, async (mark, markNow) => {
      await sleep(1500);
      markNow("suspend");
      await ctx.suspend();
      const stateAfterSuspend = ctx.state;
      P.addEventListener("play", () => {
        directAtPlay = Object.assign({ ctxState: ctx.state, graphs: ctrl.graphCount(), sizes: ctrl.sizes() }, ctrl.stateOf(P));
      }, { once: true });
      P.play();
      await sleep(1000);
      info("l_v_beforeRun", { stateAfterSuspend, directAtPlay, heldResumes, paused: P.paused });
      ctx.addEventListener("statechange", () => {
        if (ctx.state === "running") {
          markNow("running");
          upgradeSeen = Object.assign({ graphs: ctrl.graphCount(), sizes: ctrl.sizes() }, ctrl.stateOf(P));
        }
      }, { once: true });
      delete ctx.resume; // back to the real AudioContext.prototype.resume
      await realResume();
      await sleep(REC_S * 1000);
    });
    check("l(v): restored while suspended -> direct connection (no graph yet), resume requested",
      !!directAtPlay && directAtPlay.ctxState === "suspended" && directAtPlay.state === "hooked" && directAtPlay.direct === true &&
        directAtPlay.sizes.directs === 1 && heldResumes >= 1, { directAtPlay, heldResumes });
    check("l(v): once running -> upgraded to a real graph, direct path removed, one createMediaElementSource",
      !!upgradeSeen && upgradeSeen.direct === false && upgradeSeen.sizes.directs === 0 && upgradeSeen.graphs === 1 && inst.mesPer.get(P) === 1,
      { upgradeSeen, mes: inst.mesPer.get(P) });
    info("sizes_end", ctrl.sizes());
    info("controllerErrors", ctrl.errors());
  };

  // ------------------------------------------------------------------ popup (real popup.html in an iframe)

  /**
   * A fake chrome for the popup plus a fake tab. `frames` are content-side responders: each is
   * { frameId, onMessage(msg) } and answers status? by calling reply(statusMsg). For the
   * integrated case a real controller is wired in as frame 0.
   */
  function makePopupBus(opts) {
    const data = clone(opts.data || {});
    const popupListeners = [];
    const contentListeners = []; // { frameId, fn }
    const changed = [];
    const calls = { set: [], sent: [], get: [], setTimes: [] };
    const tab = { id: 7, url: opts.url };
    let lastError;
    const popupRuntime = {
      id: "gamma40-fake-extension-id",
      get lastError() { return lastError; },
      onMessage: { addListener: (f) => popupListeners.push(f) },
    };
    const toPopup = (msg, frameId) => setTimeout(() => {
      for (const f of popupListeners.slice()) f(clone(msg), { id: popupRuntime.id, tab: { id: tab.id }, frameId, url: tab.url });
    }, 5);
    const sync = {
      get(keys, cb) {
        calls.get.push(clone(keys));
        const out = {};
        for (const k of keys) if (k in data) out[k] = clone(data[k]);
        setTimeout(() => cb(out), 0);
      },
      set(obj, cb) {
        calls.set.push(clone(obj));
        calls.setTimes.push(performance.now());
        const fail = opts.failSet ? opts.failSet(obj) : null;
        if (fail) {
          setTimeout(() => {
            lastError = { message: fail };
            if (cb) cb();
            lastError = undefined;
          }, 0);
          return;
        }
        const changes = {};
        for (const k of Object.keys(obj)) {
          if (JSON.stringify(data[k]) !== JSON.stringify(obj[k])) changes[k] = { oldValue: clone(data[k]), newValue: clone(obj[k]) };
          data[k] = clone(obj[k]);
        }
        setTimeout(() => {
          if (Object.keys(changes).length) for (const f of changed.slice()) f(clone(changes));
          if (cb) cb();
        }, 0);
      },
      onChanged: { addListener: (f) => changed.push(f) },
    };
    const popupChrome = {
      runtime: popupRuntime,
      storage: { sync },
      tabs: {
        query(q, cb) { setTimeout(() => cb([clone(tab)]), 0); },
        sendMessage(tabId, msg, cb) {
          calls.sent.push(clone(msg));
          const n = contentListeners.length;
          for (const l of contentListeners.slice()) setTimeout(() => l.fn(clone(msg), { id: popupRuntime.id }), 0);
          setTimeout(() => {
            if (n === 0) lastError = { message: "Could not establish connection. Receiving end does not exist." };
            if (cb) cb(undefined);
            lastError = undefined;
          }, 1);
        },
      },
      extension: { isAllowedFileSchemeAccess(cb) { setTimeout(() => cb(!!opts.fileAccess), 0); } },
    };
    // Simulated frames
    for (const fr of opts.frames || []) {
      contentListeners.push({
        frameId: fr.frameId,
        fn: (msg) => {
          if (msg.type === "gamma40:status?") toPopup(Object.assign({ type: "gamma40:status" }, fr.status), fr.frameId);
        },
      });
    }
    /** A content-side fake chrome for a real controller in this page (frame 0). */
    function contentChrome() {
      const runtime = {
        id: popupRuntime.id,
        lastError: undefined,
        onMessage: { addListener: (f) => contentListeners.push({ frameId: 0, fn: f }) },
        sendMessage(msg) { toPopup(msg, 0); return Promise.resolve(); },
      };
      return { runtime, storage: { sync } };
    }
    /** Another popup (or device) writes storage directly. */
    const external = (obj) => { for (const k of Object.keys(obj)) data[k] = clone(obj[k]); };
    return { popupChrome, contentChrome, calls, data: () => clone(data), external };
  }

  async function loadPopup(opts) {
    const fr = document.createElement("iframe");
    fr.src = "/src/popup.html";
    fr.width = 320;
    fr.height = 460;
    const loaded = new Promise((r) => fr.addEventListener("load", r, { once: true }));
    document.getElementById("media").appendChild(fr);
    await loaded;
    const bus = makePopupBus(opts);
    if (opts.withController) await opts.withController(bus);
    const api = fr.contentWindow.Gamma40Popup.init({ chromeApi: bus.popupChrome, doc: fr.contentDocument });
    await api.ready;
    const $ = (id) => fr.contentDocument.getElementById(id);
    return { fr, api, bus, $, close: () => fr.remove() };
  }

  const ST = (o) => Object.assign({ siteKey: "example.com", enabled: true, contextState: "running", processed: 0, pending: 0,
    skipped: { "cross-origin": 0, "live-stream": 0, "in-use": 0 } }, o);

  pages.popup = async () => {
    const URL1 = "https://example.com/watch?v=1";
    // P1 initial state for a site that is off; other sites preserved.
    let p = await loadPopup({ url: URL1, data: { sites: { "other.org": true } }, frames: [{ frameId: 0, status: ST({ enabled: false }) }] });
    const snap = () => ({
      host: p.$("host").textContent, checked: p.$("enabled").checked, disabled: p.$("enabled").disabled,
      depth: p.$("depth").value, depthLabel: p.$("depth-value").textContent, aria: p.$("depth").getAttribute("aria-valuetext"),
      full: p.$("mode-full").checked, band: p.$("mode-band").checked, status: p.$("status").textContent,
      detail: p.$("detail").textContent, errorHidden: p.$("error").hidden,
    });
    let s = snap();
    check("popup: initial off-site state", s.host === "example.com" && !s.checked && !s.disabled && s.depth === "40" &&
      s.depthLabel === "40%" && s.aria === "40%" && s.band && !s.full && s.status === "Off for this site" && s.detail === "" && s.errorHidden, s);
    check("popup: status? sent to the tab on open", p.bus.calls.sent.some((m) => m.type === "gamma40:status?"), p.bus.calls.sent);

    // P2 toggle on/off
    p.bus.calls.sent.length = 0;
    p.$("enabled").click();
    await sleep(60);
    check("popup: toggle on sends live gamma40:set {sites:{host:true}}",
      p.bus.calls.sent.some((m) => m.type === "gamma40:set" && JSON.stringify(m.settings) === JSON.stringify({ sites: { "example.com": true } })),
      p.bus.calls.sent);
    check("popup: toggle on persists sites with the other site kept",
      p.bus.calls.set.length === 1 && JSON.stringify(p.bus.calls.set[0]) === JSON.stringify({ sites: { "other.org": true, "example.com": true } }),
      p.bus.calls.set);
    p.$("enabled").click();
    await sleep(60);
    check("popup: toggle off sends {sites:{host:false}} and persists without the host",
      p.bus.calls.sent.some((m) => m.type === "gamma40:set" && m.settings.sites && m.settings.sites["example.com"] === false) &&
        JSON.stringify(p.bus.calls.set[1]) === JSON.stringify({ sites: { "other.org": true } }),
      { sent: p.bus.calls.sent, set: p.bus.calls.set });

    // P3 slider input vs change (persist is debounced 400 ms)
    const setsBefore = p.bus.calls.set.length;
    p.bus.calls.sent.length = 0;
    p.$("depth").value = "70";
    p.$("depth").dispatchEvent(new Event("input", { bubbles: true }));
    await sleep(40);
    check("popup: slider input -> live depth 0.7, label 70%, no storage write",
      p.bus.calls.sent.some((m) => m.type === "gamma40:set" && m.settings.depth === 0.7) &&
        p.bus.calls.set.length === setsBefore && p.$("depth-value").textContent === "70%" &&
        p.$("depth").getAttribute("aria-valuetext") === "70%",
      { sent: p.bus.calls.sent, sets: p.bus.calls.set.length - setsBefore, label: p.$("depth-value").textContent });
    const tChange = performance.now();
    p.$("depth").dispatchEvent(new Event("change", { bubbles: true }));
    await sleep(150);
    const setsAt150 = p.bus.calls.set.length - setsBefore;
    await sleep(450);
    check("popup: slider change -> persists {depth: 0.7} once, after the 400 ms debounce",
      setsAt150 === 0 && p.bus.calls.set.length === setsBefore + 1 &&
        JSON.stringify(p.bus.calls.set[setsBefore]) === JSON.stringify({ depth: 0.7 }),
      { writesAt150ms: setsAt150, writes: p.bus.calls.set.slice(setsBefore),
        delayMs: p.bus.calls.setTimes.length > setsBefore ? Math.round(p.bus.calls.setTimes[setsBefore] - tChange) : null });

    // P4 mode radios
    p.bus.calls.sent.length = 0;
    p.$("mode-full").click();
    await sleep(40);
    const liveFull = p.bus.calls.sent.some((m) => m.type === "gamma40:set" && m.settings.mode === "full");
    await sleep(500);
    check("popup: mode full -> live {mode:full} at once + persist {mode:full} after debounce",
      liveFull && JSON.stringify(p.bus.calls.set[p.bus.calls.set.length - 1]) === JSON.stringify({ mode: "full" }),
      { sent: p.bus.calls.sent, lastSet: p.bus.calls.set[p.bus.calls.set.length - 1] });
    p.$("mode-band").click();
    await sleep(500);
    check("popup: mode band -> persist {mode:band}",
      JSON.stringify(p.bus.calls.set[p.bus.calls.set.length - 1]) === JSON.stringify({ mode: "band" }), p.bus.calls.set[p.bus.calls.set.length - 1]);

    // n1. holding an arrow key: a burst of input+change events -> live messages immediately,
    //     ONE storage write with the final value.
    {
      const before = p.bus.calls.set.length;
      p.bus.calls.sent.length = 0;
      const t0 = performance.now();
      for (let v = 71; v <= 90; v++) {
        p.$("depth").value = String(v);
        p.$("depth").dispatchEvent(new Event("input", { bubbles: true }));
        p.$("depth").dispatchEvent(new Event("change", { bubbles: true }));
        await sleep(15);
      }
      const burstMs = performance.now() - t0;
      const liveDepths = p.bus.calls.sent.filter((m) => m.type === "gamma40:set" && typeof m.settings.depth === "number").map((m) => m.settings.depth);
      const writesDuring = p.bus.calls.set.length - before;
      await sleep(600);
      const writes = p.bus.calls.set.slice(before);
      check("popup n: held-arrow burst (20 steps in " + Math.round(burstMs) + " ms) -> one storage write of the final value",
        writesDuring === 0 && writes.length === 1 && writes[0].depth === 0.9 && p.bus.data().depth === 0.9,
        { writesDuringBurst: writesDuring, writes, stored: p.bus.data().depth });
      check("popup n: live messages during the burst are immediate (one per event, last = 0.9)",
        liveDepths.length >= 20 && liveDepths[liveDepths.length - 1] === 0.9 && liveDepths.indexOf(0.71) >= 0,
        { liveMessages: liveDepths.length, first: liveDepths[0], last: liveDepths[liveDepths.length - 1] });
    }
    p.close();

    // n2. pending depth write is flushed on pagehide (iframe removed before the debounce ends)
    {
      p = await loadPopup({ url: URL1, data: { sites: {}, depth: 0.4 }, frames: [{ frameId: 0, status: ST({ enabled: false }) }] });
      const before = p.bus.calls.set.length;
      p.$("depth").value = "55";
      p.$("depth").dispatchEvent(new Event("input", { bubbles: true }));
      p.$("depth").dispatchEvent(new Event("change", { bubbles: true }));
      const t0 = performance.now();
      const bus = p.bus;
      p.close(); // unloading the popup document fires pagehide
      await sleep(30);
      const writes = bus.calls.set.slice(before);
      check("popup n: closing the popup within the debounce flushes the write (pagehide)",
        writes.length === 1 && writes[0].depth === 0.55 && bus.calls.setTimes[before] - t0 < 100,
        { writes, msAfterChange: writes.length ? Math.round(bus.calls.setTimes[before] - t0) : null });
    }

    // n3. failed save -> depth control and tab reverted, error shown
    {
      p = await loadPopup({ url: URL1, data: { sites: { "example.com": true }, depth: 0.4 },
        frames: [{ frameId: 0, status: ST({ processed: 1 }) }],
        failSet: (obj) => ("depth" in obj || "sites" in obj ? "QUOTA_BYTES_PER_ITEM quota exceeded" : null) });
      p.bus.calls.sent.length = 0;
      p.$("depth").value = "80";
      p.$("depth").dispatchEvent(new Event("input", { bubbles: true }));
      p.$("depth").dispatchEvent(new Event("change", { bubbles: true }));
      await sleep(600);
      const live = p.bus.calls.sent.filter((m) => m.type === "gamma40:set").map((m) => m.settings);
      check("popup n: failed depth save -> slider back to 40%, tab told depth 0.4 again, error shown",
        p.$("depth").value === "40" && p.$("depth-value").textContent === "40%" &&
          live.length >= 2 && live[live.length - 1].depth === 0.4 && !p.$("error").hidden &&
          /Couldn't save settings: QUOTA_BYTES_PER_ITEM quota exceeded/.test(p.$("error").textContent),
        { slider: p.$("depth").value, live, error: p.$("error").textContent });
      p.bus.calls.sent.length = 0;
      p.$("enabled").click(); // turn off -> fails
      await sleep(100);
      const live2 = p.bus.calls.sent.filter((m) => m.type === "gamma40:set").map((m) => m.settings);
      check("popup n: failed toggle save -> switch back on, tab told the site is on again, error shown",
        p.$("enabled").checked === true && live2.length === 2 && live2[0].sites["example.com"] === false &&
          live2[1].sites["example.com"] === true && /left on/.test(p.$("error").textContent),
        { checked: p.$("enabled").checked, live: live2, error: p.$("error").textContent });
      p.close();
    }

    // n4. toggle does a fresh read-modify-write of `sites`
    {
      p = await loadPopup({ url: URL1, data: { sites: { "a.org": true } }, frames: [{ frameId: 0, status: ST({ enabled: false }) }] });
      p.bus.external({ sites: { "a.org": true, "b.org": true } }); // another popup added b.org meanwhile
      p.$("enabled").click();
      await sleep(100);
      check("popup n: toggle keeps a site another popup added after this one opened",
        JSON.stringify(p.bus.data().sites) === JSON.stringify({ "a.org": true, "b.org": true, "example.com": true }) &&
          p.bus.calls.get.some((k) => JSON.stringify(k) === JSON.stringify(["sites"])),
        { stored: p.bus.data().sites, reads: p.bus.calls.get });
      p.close();
    }

    // n5. new band label
    p = await loadPopup({ url: URL1, data: {}, frames: [{ frameId: 0, status: ST({ enabled: false }) }] });
    const bandLabel = p.fr.contentDocument.querySelector('label[for="mode-band"]').textContent;
    check("popup n: band label", bandLabel === "Band: mainly 300–2000 Hz", bandLabel);
    p.close();

    // P5 initial state for a site that is on, stored depth/mode
    p = await loadPopup({ url: URL1, data: { sites: { "example.com": true }, depth: 0.65, mode: "full" },
      frames: [{ frameId: 0, status: ST({ processed: 1 }) }] });
    s = snap();
    check("popup: initial on-site state (checked, 65%, full)", s.checked && s.depth === "65" && s.depthLabel === "65%" && s.full && !s.band, s);
    p.close();

    // P6 each status line
    const statusCases = [
      ["processing 1", [{ frameId: 0, status: ST({ processed: 1 }) }], "Processing 1 media element(s)"],
      ["processing across 2 frames", [{ frameId: 0, status: ST({ processed: 1 }) }, { frameId: 3, status: ST({ processed: 2 }) }], "Processing 3 media element(s)"],
      ["none found", [{ frameId: 0, status: ST({}) }], "No audio or video found on this page"],
      ["cross-origin", [{ frameId: 0, status: ST({ skipped: { "cross-origin": 1, "live-stream": 0, "in-use": 0 } }) }], "Can't process this player (cross-origin media)"],
      ["pending (suspended)", [{ frameId: 0, status: ST({ pending: 1, contextState: "suspended" }) }], "Click anywhere on the page to start"],
      ["no content script", [], "Reload the page to use the extension here"],
      ["off", [{ frameId: 0, status: ST({ enabled: false }) }], "Off for this site"],
      ["checking (redirect probe)", [{ frameId: 0, status: ST({ checking: 1 }) }], "Checking where the player's media comes from"],
      ["unverified", [{ frameId: 0, status: ST({ skipped: { "cross-origin": 0, "live-stream": 0, "in-use": 0, "switched-cross-origin": 0, unverified: 1 } }) }],
        "Can't process this player (its media source could not be checked)"],
      ["unverified across 2 frames, cross-origin ranks first",
        [{ frameId: 0, status: ST({ skipped: { "cross-origin": 1, unverified: 0 } }) }, { frameId: 2, status: ST({ skipped: { unverified: 2 } }) }],
        "Can't process this player (cross-origin media)"],
    ];
    for (const [label, frames, want] of statusCases) {
      p = await loadPopup({ url: URL1, data: { sites: { "example.com": true } }, frames });
      check("popup status: " + label, p.$("status").textContent === want, { got: p.$("status").textContent, detail: p.$("detail").textContent });
      p.close();
    }
    p = await loadPopup({ url: URL1, data: { sites: { "example.com": true } },
      frames: [{ frameId: 0, status: ST({ processed: 1, skipped: { "cross-origin": 1, "live-stream": 0, "in-use": 0 } }) }] });
    p.close();
    p = await loadPopup({ url: URL1, data: { sites: { "example.com": true } },
      frames: [{ frameId: 0, status: ST({ processed: 1 }) }, { frameId: 4, status: ST({ skipped: { unverified: 2 } }) }] });
    check("popup status: processed in one frame + 2 unverified in another -> detail line",
      p.$("status").textContent === "Processing 1 media element(s)" &&
        p.$("detail").textContent.indexOf("2 players left alone (media source could not be checked).") >= 0,
      { status: p.$("status").textContent, detail: p.$("detail").textContent });
    p.close();
    p = await loadPopup({ url: URL1, data: { sites: { "example.com": true } },
      frames: [{ frameId: 0, status: ST({ processed: 1, skipped: { "cross-origin": 1, "live-stream": 0, "in-use": 0 } }) }] });
    check("popup status: processed + cross-origin shows a detail line",
      p.$("status").textContent === "Processing 1 media element(s)" && /cross-origin/.test(p.$("detail").textContent),
      { status: p.$("status").textContent, detail: p.$("detail").textContent });
    p.close();

    // P7 restricted pages
    for (const [label, url, fileAccess] of [
      ["chrome://extensions", "chrome://extensions/", false],
      ["Chrome Web Store", "https://chromewebstore.google.com/detail/abc", false],
      ["file:// without file access", "file:///Users/x/page.html", false],
    ]) {
      p = await loadPopup({ url, fileAccess, data: {}, frames: [{ frameId: 0, status: ST({}) }] });
      check("popup restricted: " + label, p.$("status").textContent === "Can't run on this page" && p.$("enabled").disabled &&
        p.$("depth").disabled && p.$("mode-full").disabled,
        { status: p.$("status").textContent, disabled: p.$("enabled").disabled, host: p.$("host").textContent });
      p.close();
    }

    // P8 integrated: real popup <-> real controller (fake transport only), real <audio> here.
    const el = addAudio(W);
    await waitPlaying(el);
    let ctrl = null;
    const pageUrl = location.href;
    p = await loadPopup({
      url: pageUrl, data: { depth: 0.5, mode: "full" },
      withController: async (bus) => {
        const cc = bus.contentChrome();
        ctrl = makeController({ storage: cc.storage, runtime: cc.runtime });
        await ctrl.start();
      },
    });
    check("popup+controller: opens as off for this site", p.$("status").textContent === "Off for this site" && !p.$("enabled").checked,
      { status: p.$("status").textContent, host: p.$("host").textContent });
    p.$("enabled").click();
    const hookedOk = await until(() => hooked(ctrl, el), 5000);
    await sleep(400); // pushed status arrives after the controller's debounce
    check("popup+controller: toggle on hooks the element; pushed status re-renders the popup",
      hookedOk && p.$("status").textContent === "Processing 1 media element(s)",
      { hooked: hookedOk, status: p.$("status").textContent, stored: p.bus.data() });
    p.$("depth").value = "20";
    p.$("depth").dispatchEvent(new Event("input", { bubbles: true }));
    await sleep(100);
    const lastU = inst.updates[inst.updates.length - 1];
    check("popup+controller: slider input reaches updateGraph live (depth 0.2) before any storage write",
      lastU && lastU.params.depth === 0.2 && p.bus.data().depth === 0.5, { update: lastU && lastU.params, stored: p.bus.data().depth });
    await p.api.refresh();
    check("popup+controller: refresh() status round trip", p.$("status").textContent === "Processing 1 media element(s)", p.$("status").textContent);
    p.$("enabled").click();
    await sleep(400);
    check("popup+controller: toggle off -> controller disabled, element still hooked (ramped to 0)",
      !ctrl.isEnabled() && hooked(ctrl, el) && p.$("status").textContent === "Off for this site" && !el.paused,
      { enabled: ctrl.isEnabled(), status: p.$("status").textContent, paused: el.paused });
    info("controllerErrors", ctrl.errors());
  };

  // ------------------------------------------------------------------ main

  window.__g40 = { inst, result, pages: Object.keys(pages) };
  (async () => {
    try {
      if (!pages[PAGE]) throw new Error("unknown page " + PAGE);
      document.getElementById("status").textContent = "running " + PAGE;
      await pages[PAGE]();
      if (PAGE !== "iframe-child") await finish();
    } catch (e) {
      await fatal(e);
    }
  })();
})();
