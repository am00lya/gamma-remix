/*
 * gamma40 controller: finds <audio>/<video> elements in one frame, decides which ones can be
 * routed through Web Audio safely, and keeps their Gamma40Graph in sync with the settings.
 *
 * Classic script (no import/export). Attaches globalThis.Gamma40Controller and, under Node,
 * module.exports. Every browser object is injected through create(deps) so the logic can be
 * driven by fakes in `node --test` and by a fake `chrome` in a test page.
 *
 * Safety model (the extension must never silence a user's audio or break a page):
 *   - Site off: no AudioContext, no element touched, no observers or page listeners.
 *   - An element is only passed to createMediaElementSource when the context is `running`
 *     and its current resource is known to be readable by Web Audio: blob:, data:, loaded in
 *     CORS mode (crossOrigin attribute present when the load started), or same-origin AND a
 *     probe fetch with mode "same-origin" confirmed no redirect leaves the origin.
 *   - Every Web Audio call is wrapped; failures are recorded, never thrown into the page.
 *   - The context is never suspended or closed. Turning a site off (or the extension going
 *     away) ramps the modulation depth to 0 through Gamma40Graph.updateGraph.
 *   - The only teardown is pruning: an element that is both detached from the document and
 *     paused/ended has its graph destroyed (Gamma40Graph.destroyGraph). Its source node is kept
 *     in the element's record, and a `play`/`playing` listener (or seeing it attached again)
 *     rebuilds the graph synchronously, or connects the source straight to the destination
 *     when the context is not running, so a pruned element is never left unconnected when it
 *     plays.
 */
(function (root) {
  "use strict";

  const SETTINGS_KEYS = ["depth", "mode", "sites"];
  const DEFAULT_DEPTH = 0.4;
  const DEFAULT_MODE = "band";
  const MODES = ["full", "band"];
  const SKIP_REASONS = ["cross-origin", "live-stream", "in-use", "switched-cross-origin", "unverified"];
  const MEDIA_EVENTS = ["loadstart", "loadedmetadata", "emptied"];
  const PLAYBACK_EVENTS = ["play", "playing", "pause", "ended"];
  const GESTURE_EVENTS = ["pointerdown", "pointerup", "keydown"];
  const STATUS_DEBOUNCE_MS = 120;
  const RESCAN_MIN_INTERVAL_MS = 1000;
  const SWEEP_DELAY_MS = 1000;
  const HEARTBEAT_MS = 2000;
  const PROBE_TIMEOUT_MS = 4000;
  const PROBE_RETRY_MS = 5000;
  // A probe is only started once the element's own request has been answered (readyState >= 1,
  // i.e. loadedmetadata), so the probe can never take a connection the element's first request
  // needs (Chrome allows 6 HTTP/1.1 connections per host). Measured: probing at once delayed
  // playback by the full probe timeout when 5 connections were busy; at readyState >= 1 it did not.
  const PROBE_MIN_READY_STATE = 1;
  const PROBE_MAX_ATTEMPTS = 3; // then give up: "unverified" (left alone) until the cache entry expires
  const PROBE_CACHE_MAX = 100;
  const PROBE_OK_TTL_MS = 10 * 60 * 1000;
  const PROBE_FAIL_TTL_MS = 30 * 1000;
  const MAX_ERRORS = 50;

  const STATUS_TEXT = {
    unsupported: "Can't run on this page",
    noReply: "Reload the page to use the extension here",
    off: "Off for this site",
    // Contract wording, kept literally so tests and docs can match it.
    processing: (n) => "Processing " + n + " media element(s)",
    pending: "Click anywhere on the page to start",
    checking: "Checking where the player's media comes from",
    crossOrigin: "Can't process this player (cross-origin media)",
    unverified: "Can't process this player (its media source could not be checked)",
    switchedCrossOrigin:
      "A player switched to cross-origin media after it was processed; reload the page if it is silent",
    inUse: "Can't process this player (the page already routes it through its own audio processing)",
    liveStream: "Can't process this player (live stream)",
    error: "Can't process audio on this page",
    none: "No audio or video found on this page",
  };

  // ---------------------------------------------------------------- pure helpers

  /** Site key for a URL or an origin string: hostname for http(s), "file://" for file:, else "". */
  function siteKeyFromUrl(url) {
    if (typeof url !== "string" || !url || url === "null") return "";
    let u;
    try {
      u = new URL(url);
    } catch (_) {
      return "";
    }
    if (u.protocol === "file:") return "file://";
    if (u.protocol === "http:" || u.protocol === "https:") return u.hostname.toLowerCase();
    return "";
  }

  /**
   * Site key = hostname of the TOP frame. In a frame, Chrome exposes the top origin as the last
   * entry of location.ancestorOrigins. If we are in a frame and cannot learn the top origin, the
   * key is "" (which can never be enabled), so the frame stays inert.
   */
  function siteKeyFromLocation(loc, isTop) {
    if (!loc) return "";
    const anc = loc.ancestorOrigins;
    if (anc && anc.length > 0) {
      const last = typeof anc.item === "function" ? anc.item(anc.length - 1) : anc[anc.length - 1];
      return siteKeyFromUrl(last);
    }
    if (isTop === false) return "";
    if (loc.protocol === "file:") return "file://";
    if (loc.protocol === "http:" || loc.protocol === "https:") {
      return String(loc.hostname || "").toLowerCase();
    }
    return "";
  }

  /** Settings with defaults: { depth: 0..1 (0.4), mode: "full"|"band" ("band"), sites: {host: true} }. */
  function normalizeSettings(raw) {
    const r = raw && typeof raw === "object" && !Array.isArray(raw) ? raw : {};
    const depth =
      typeof r.depth === "number" && Number.isFinite(r.depth)
        ? Math.min(1, Math.max(0, r.depth))
        : DEFAULT_DEPTH;
    const mode = MODES.indexOf(r.mode) >= 0 ? r.mode : DEFAULT_MODE;
    const sites = {};
    if (r.sites && typeof r.sites === "object" && !Array.isArray(r.sites)) {
      for (const k of Object.keys(r.sites)) {
        if (k && k !== "__proto__" && r.sites[k] === true) sites[k] = true;
      }
    }
    return { depth, mode, sites };
  }

  /** The element's crossorigin attribute as it is right now (null when absent). */
  function readCrossOrigin(el) {
    try {
      if (el.crossOrigin != null) return el.crossOrigin;
      if (typeof el.getAttribute === "function") return el.getAttribute("crossorigin");
    } catch (_) { /* fall through */ }
    return null;
  }

  /**
   * Plain description of a media element, the input of classifyElement. `crossOrigin` here is the
   * live attribute; the controller replaces it with the value snapshotted when the current load
   * started, because that is the mode the current resource was actually fetched with.
   */
  function describeElement(el) {
    const d = { currentSrc: "", src: "", crossOrigin: null, hasSrcObject: false, baseURI: "" };
    if (!el) return d;
    try { d.currentSrc = String(el.currentSrc || ""); } catch (_) { /* keep default */ }
    try { d.src = String(el.src || ""); } catch (_) { /* keep default */ }
    d.crossOrigin = readCrossOrigin(el);
    try { d.hasSrcObject = el.srcObject != null; } catch (_) { /* keep default */ }
    try { d.baseURI = String(el.baseURI || ""); } catch (_) { /* keep default */ }
    return d;
  }

  /** Absolute URL of the element's resource, or null. */
  function resourceUrl(desc) {
    const url = (desc && (desc.currentSrc || desc.src)) || "";
    if (!url) return null;
    try {
      return desc.baseURI ? new URL(url, desc.baseURI) : new URL(url);
    } catch (_) {
      return null;
    }
  }

  /**
   * Decide whether an element may be routed through Web Audio.
   *   "ok"           same-origin, blob:, data:, or crossOrigin attribute present
   *                  (same-origin http(s) without crossOrigin still needs a redirect probe,
   *                  see needsProbe)
   *   "live-stream"  srcObject is set (MediaStream / MediaSource object)
   *   "no-source"    nothing selected yet (wait for loadstart)
   *   "cross-origin" anything else, including unparsable URLs (fail safe: leave it alone)
   */
  function classifyElement(desc, frameOrigin) {
    if (!desc) return "no-source";
    if (desc.hasSrcObject) return "live-stream";
    if (!(desc.currentSrc || desc.src)) return "no-source";
    const u = resourceUrl(desc);
    if (!u) return "cross-origin";
    if (u.protocol === "blob:" || u.protocol === "data:") return "ok";
    if (desc.crossOrigin !== null && desc.crossOrigin !== undefined) return "ok";
    if (frameOrigin && frameOrigin !== "null" && u.origin !== "null" && u.origin === frameOrigin) {
      return "ok";
    }
    return "cross-origin";
  }

  /**
   * True when an "ok" element is only ok because its URL is same-origin: a same-origin URL can
   * redirect to another origin, which taints the media without changing currentSrc. Such
   * elements are probed with fetch(mode: "same-origin") before they are hooked. blob:/data:
   * resources and CORS-mode loads need no probe.
   */
  function needsProbe(desc, frameOrigin) {
    if (!desc || desc.hasSrcObject) return false;
    if (desc.crossOrigin !== null && desc.crossOrigin !== undefined) return false;
    const u = resourceUrl(desc);
    if (!u || (u.protocol !== "http:" && u.protocol !== "https:")) return false;
    return classifyElement(desc, frameOrigin) === "ok";
  }

  function emptySkipped() {
    const s = {};
    for (const r of SKIP_REASONS) s[r] = 0;
    return s;
  }

  /** Sum the per-frame gamma40:status messages the popup collected. */
  function aggregateStatus(replies) {
    const agg = {
      frames: 0,
      enabled: false,
      processed: 0,
      pending: 0,
      checking: 0,
      skipped: emptySkipped(),
      suspended: false,
      errors: 0,
    };
    for (const r of replies || []) {
      if (!r || r.type !== "gamma40:status") continue;
      agg.frames++;
      if (!r.enabled) continue;
      agg.enabled = true;
      const processed = toCount(r.processed);
      agg.processed += processed;
      agg.pending += toCount(r.pending);
      agg.checking += toCount(r.checking);
      const sk = r.skipped && typeof r.skipped === "object" ? r.skipped : {};
      for (const reason of SKIP_REASONS) agg.skipped[reason] += toCount(sk[reason]);
      if (processed > 0 && r.contextState && r.contextState !== "running") agg.suspended = true;
      if (r.error) agg.errors++;
    }
    return agg;
  }

  function toCount(n) {
    return typeof n === "number" && Number.isFinite(n) && n > 0 ? Math.floor(n) : 0;
  }

  function players(n) {
    return n + (n === 1 ? " player" : " players");
  }

  /**
   * Status line for the popup. Returns { kind, text, details: [string] }.
   * opts.unsupported: the page cannot run content scripts at all.
   */
  function statusText(agg, opts) {
    const o = opts || {};
    if (o.unsupported) return { kind: "unsupported", text: STATUS_TEXT.unsupported, details: [] };
    if (!agg || agg.frames === 0) return { kind: "no-reply", text: STATUS_TEXT.noReply, details: [] };
    if (!agg.enabled) return { kind: "off", text: STATUS_TEXT.off, details: [] };
    const sk = agg.skipped;
    const checking = agg.checking || 0;
    const details = [];
    let kind;
    let text;
    if (agg.processed > 0 && !agg.suspended) {
      kind = "processing";
      text = STATUS_TEXT.processing(agg.processed);
      if (agg.pending > 0) details.push(players(agg.pending) + " waiting for a click on the page.");
    } else if (agg.pending > 0 || agg.suspended) {
      kind = "pending";
      text = STATUS_TEXT.pending;
    } else if (checking > 0) {
      kind = "checking";
      text = STATUS_TEXT.checking;
    } else if (sk["cross-origin"] > 0) {
      kind = "cross-origin";
      text = STATUS_TEXT.crossOrigin;
    } else if (sk["switched-cross-origin"] > 0) {
      kind = "switched-cross-origin";
      text = STATUS_TEXT.switchedCrossOrigin;
    } else if (sk.unverified > 0) {
      kind = "unverified";
      text = STATUS_TEXT.unverified;
    } else if (sk["in-use"] > 0) {
      kind = "in-use";
      text = STATUS_TEXT.inUse;
    } else if (sk["live-stream"] > 0) {
      kind = "live-stream";
      text = STATUS_TEXT.liveStream;
    } else if (agg.errors > 0) {
      kind = "error";
      text = STATUS_TEXT.error;
    } else {
      return { kind: "none", text: STATUS_TEXT.none, details: [] };
    }
    // Secondary reasons, so a page with one processed and one skipped player says both.
    if (kind !== "checking" && checking > 0) {
      details.push(players(checking) + " still being checked.");
    }
    if (kind !== "cross-origin" && sk["cross-origin"] > 0) {
      details.push(players(sk["cross-origin"]) + " can't be processed (cross-origin media).");
    }
    if (kind !== "switched-cross-origin" && sk["switched-cross-origin"] > 0) {
      details.push(
        players(sk["switched-cross-origin"]) +
          " switched to cross-origin media after being processed; reload the page if it is silent."
      );
    }
    if (kind !== "unverified" && sk.unverified > 0) {
      details.push(players(sk.unverified) + " left alone (media source could not be checked).");
    }
    if (kind !== "in-use" && sk["in-use"] > 0) {
      details.push(players(sk["in-use"]) + " already used by the page's own audio processing.");
    }
    if (kind !== "live-stream" && sk["live-stream"] > 0) {
      details.push(players(sk["live-stream"]) + " playing a live stream (left alone).");
    }
    return { kind, text, details };
  }

  /**
   * Call a chrome.* API that may be callback-style or promise-style. Resolves once with the
   * result; rejects on runtime.lastError, a rejected promise, or a synchronous throw.
   */
  function callChrome(thisObj, fn, args, runtime) {
    return new Promise((resolve, reject) => {
      let done = false;
      const finish = (f, v) => {
        if (!done) {
          done = true;
          f(v);
        }
      };
      try {
        const cb = function (value) {
          let le = null;
          try {
            le = runtime ? runtime.lastError : null;
          } catch (_) {
            le = null;
          }
          if (le) finish(reject, new Error(le.message || String(le)));
          else finish(resolve, value);
        };
        const r = fn.apply(thisObj, (args || []).concat([cb]));
        if (r && typeof r.then === "function") {
          r.then((v) => finish(resolve, v), (e) => finish(reject, e));
        }
      } catch (e) {
        finish(reject, e);
      }
    });
  }

  function errMessage(e) {
    if (!e) return "unknown error";
    if (typeof e === "string") return e;
    return (e.name ? e.name + ": " : "") + (e.message || String(e));
  }

  // ---------------------------------------------------------------- controller

  function create(deps) {
    const d = deps || {};
    const doc = d.doc;
    const win = d.win || {};
    const storage = d.storage;
    const runtime = d.runtime;
    const G = d.graph;
    const AC = d.AudioContextCtor;
    const getDestination = typeof d.getDestination === "function" ? d.getDestination : null;
    const getShadowRoot = typeof d.getShadowRoot === "function" ? d.getShadowRoot : null;
    const fetchFn = typeof d.fetch === "function" ? d.fetch : null;
    const AbortCtor = d.AbortController || win.AbortController || null;
    const MO = d.MutationObserver || win.MutationObserver || null;
    const setT = d.setTimeout || ((f, ms) => win.setTimeout(f, ms));
    const clearT = d.clearTimeout || ((id) => win.clearTimeout(id));
    const setI = d.setInterval || ((f, ms) => win.setInterval(f, ms));
    const clearI = d.clearInterval || ((id) => win.clearInterval(id));
    const now = d.now || (() => Date.now());

    const isTop = computeIsTop(win);
    const loc = (doc && doc.location) || win.location || null;
    const siteKey = siteKeyFromLocation(loc, isTop);
    const frameOrigin = computeFrameOrigin(win, loc);
    const canProcess =
      !!G && typeof G.buildGraph === "function" && typeof G.updateGraph === "function" &&
      typeof AC === "function";
    const canPrune = !!G && typeof G.destroyGraph === "function";

    let settings = normalizeSettings(null);
    let enabled = false;
    let started = false;
    let startPromise = null;
    let inert = false;

    let ctx = null;
    let ctxError = null;
    let graphError = null;

    /*
     * element -> record. States:
     *   "none"     seen, nothing to do yet (no source / waiting for a new load)
     *   "checking" same-origin source, redirect probe outstanding or inconclusive
     *   "pending"  eligible, waiting for the context to run
     *   "hooked"   routed through Web Audio (graph, or direct source -> destination)
     *   "pruned"   routed, but its graph was destroyed while detached and idle; `source` kept
     *   "skipped"  left alone (reason)
     * Never stored anywhere else long-term, so a removed element can be garbage-collected.
     */
    const records = new WeakMap();
    // Elements we count: attached ones, plus hooked ones that are detached but still playing.
    const live = new Set();
    const pending = new Set();
    const graphs = new Set();
    const directs = new Set(); // records whose source is connected straight to the destination
    const errors = [];

    // Redirect probes: url -> { result, at }; in-flight urls; url -> Set(elements waiting).
    const probeCache = new Map();
    const probeInflight = new Set();
    const probeRetryAt = new Map();
    const probeAttempts = new Map(); // url -> consecutive timed-out probes
    const probeRetryTimers = new Map(); // url -> timer re-evaluating that URL's waiters
    const probeWaiters = new Map();

    let observer = null;
    let observedRoots = new WeakSet();
    let gesturesOn = false;
    let lastScanAt = -Infinity;
    let statusTimer = null;
    let sweepTimer = null;
    let heartbeat = null;
    let lastSentSig = null;
    let lastSentEnabled = false;

    function recordError(where, e) {
      errors.push({ where, message: errMessage(e) });
      if (errors.length > MAX_ERRORS) errors.shift();
    }

    /** Run fn, swallowing and recording any exception. Used for every page-facing callback. */
    function guard(where, fn) {
      return function () {
        try {
          return fn.apply(this, arguments);
        } catch (e) {
          recordError(where, e);
          return undefined;
        }
      };
    }

    function alive() {
      try {
        return !!(runtime && runtime.id);
      } catch (_) {
        return false;
      }
    }

    function params() {
      return { enabled: enabled && !inert, depth: settings.depth, mode: settings.mode };
    }

    function hasHooked() {
      return graphs.size > 0 || directs.size > 0;
    }

    function ctxState() {
      if (!ctx) return ctxError ? "error" : "none";
      try {
        return String(ctx.state);
      } catch (_) {
        return "unknown";
      }
    }

    function ctxRunning() {
      return !!ctx && ctxState() === "running";
    }

    // ------------------------------------------------------------ audio context

    function ensureContext() {
      if (ctx || ctxError) return ctx;
      try {
        ctx = new AC();
      } catch (e) {
        ctxError = e;
        recordError("AudioContext", e);
        return null;
      }
      const onState = guard("statechange", onStateChange);
      try {
        if (typeof ctx.addEventListener === "function") ctx.addEventListener("statechange", onState);
        else ctx.onstatechange = onState;
      } catch (e) {
        recordError("statechange-listener", e);
      }
      return ctx;
    }

    /** Ask the context to run. Pure Web Audio, so it is also used after going inert. */
    function tryResume() {
      if (!ctx) return;
      const st = ctxState();
      if (st === "running" || st === "closed") return;
      try {
        const p = ctx.resume();
        if (p && typeof p.then === "function") {
          p.then(
            guard("resume-resolved", () => {
              if (ctxRunning()) onRunning();
              scheduleStatus();
            }),
            (e) => recordError("resume", e)
          );
        }
      } catch (e) {
        recordError("resume", e);
      }
    }

    function onRunning() {
      upgradeDirects();
      flushPending();
    }

    function onStateChange() {
      const st = ctxState();
      if (st === "running") onRunning();
      // Hooked elements are silent while the context is not running: retry whether or not the
      // site is still on, and even after the extension went away.
      else if (st !== "closed" && ((enabled && !inert) || hasHooked())) tryResume();
      scheduleStatus();
    }

    function destinationFor(c) {
      if (getDestination) {
        try {
          const dest = getDestination(c);
          if (dest) return dest;
        } catch (e) {
          recordError("getDestination", e);
        }
      }
      return c.destination;
    }

    function safeUpdate(graph, p) {
      try {
        G.updateGraph(graph, p);
      } catch (e) {
        recordError("updateGraph", e);
      }
    }

    function updateAll() {
      for (const g of Array.from(graphs)) safeUpdate(g, params());
    }

    // ------------------------------------------------------------ routing primitives

    /** Build a graph from rec.source at depth 0 and ramp it to the current params. */
    function buildFor(rec) {
      let graph;
      try {
        graph = G.buildGraph(ctx, rec.source, { enabled: true, depth: 0, mode: settings.mode }, destinationFor(ctx));
      } catch (e) {
        graphError = e;
        recordError("buildGraph", e);
        return false;
      }
      rec.graph = graph;
      graphs.add(graph);
      safeUpdate(graph, params()); // fades in from depth 0 (stays at 0 when off/inert)
      return true;
    }

    /** Keep the element audible, unmodulated: source straight to the destination. */
    function connectDirect(rec, why) {
      const dest = destinationFor(ctx);
      try {
        rec.source.connect(dest);
      } catch (e) {
        recordError("direct-connect", e);
        return;
      }
      rec.direct = true;
      rec.directDest = dest;
      rec.directWhy = why;
      directs.add(rec);
    }

    /** Swap direct connections made while the context was not running for real graphs. */
    function upgradeDirects() {
      if (!ctxRunning()) return;
      for (const rec of Array.from(directs)) {
        if (rec.directWhy !== "suspended" || rec.state !== "hooked") continue;
        try {
          rec.source.disconnect(rec.directDest); // targeted: only the direct path
        } catch (e) {
          recordError("direct-disconnect", e);
          continue; // leave it audible as it is
        }
        directs.delete(rec);
        rec.direct = false;
        rec.directDest = null;
        if (!buildFor(rec)) {
          rec.passthrough = true;
          connectDirect(rec, "build-failed");
        }
      }
    }

    /** Graph of a detached, idle element: destroy it, keep the source for a later rebuild. */
    function prune(el, rec) {
      if (rec.graph) {
        try {
          G.destroyGraph(rec.graph);
        } catch (e) {
          recordError("destroyGraph", e);
        }
        graphs.delete(rec.graph);
        rec.graph = null;
      }
      if (rec.direct) {
        try {
          rec.source.disconnect(rec.directDest);
        } catch (e) {
          recordError("direct-disconnect", e);
        }
        directs.delete(rec);
        rec.direct = false;
        rec.directDest = null;
      }
      rec.state = "pruned";
      rec.switched = false;
      live.delete(el);
    }

    /** A pruned element is about to play or is attached again: reconnect it right now. */
    function restore(el, rec) {
      if (rec.state !== "pruned" || !rec.source || !ctx) return;
      rec.state = "hooked";
      live.add(el);
      ensureHeartbeat();
      if (ctxRunning()) {
        if (!buildFor(rec)) {
          rec.passthrough = true;
          connectDirect(rec, "build-failed");
        }
      } else {
        connectDirect(rec, "suspended");
        tryResume();
      }
      scheduleStatus();
    }

    function isIdle(el) {
      try {
        return el.paused === true || el.ended === true;
      } catch (_) {
        return false;
      }
    }

    function isDetached(el) {
      try {
        return el.isConnected === false;
      } catch (_) {
        return false;
      }
    }

    /**
     * Drop elements that left the document. A hooked one is pruned only if it is ALSO paused or
     * ended at this moment; a detached element that is still playing keeps its graph.
     */
    function sweep() {
      for (const el of Array.from(live)) {
        if (!isDetached(el)) continue;
        const rec = records.get(el);
        if (!rec) {
          live.delete(el);
          continue;
        }
        if (rec.state === "hooked") {
          if (canPrune && isIdle(el)) prune(el, rec);
          continue;
        }
        if (rec.state === "pending" || rec.state === "checking") setState(el, rec, "none", null);
        live.delete(el);
      }
      scheduleStatus();
    }

    function scheduleSweep() {
      if (sweepTimer !== null) return;
      try {
        sweepTimer = setT(
          guard("sweep", () => {
            sweepTimer = null;
            sweep();
          }),
          SWEEP_DELAY_MS
        );
      } catch (e) {
        sweepTimer = null;
        recordError("setTimeout", e);
      }
    }

    /** While anything is routed: notice extension shutdown and prune detached idle elements. */
    function ensureHeartbeat() {
      if (heartbeat !== null || inert) return;
      try {
        heartbeat = setI(
          guard("heartbeat", () => {
            if (!alive()) {
              goInert();
              return;
            }
            sweep();
          }),
          HEARTBEAT_MS
        );
      } catch (e) {
        heartbeat = null;
        recordError("setInterval", e);
      }
    }

    // ------------------------------------------------------------ redirect probe

    function cacheGet(url) {
      const hit = probeCache.get(url);
      if (!hit) return null;
      const ttl = hit.result === "ok" ? PROBE_OK_TTL_MS : PROBE_FAIL_TTL_MS;
      if (now() - hit.at > ttl) {
        probeCache.delete(url);
        return null;
      }
      return hit.result;
    }

    function cacheSet(url, result) {
      probeCache.delete(url);
      probeCache.set(url, { result, at: now() });
      while (probeCache.size > PROBE_CACHE_MAX) probeCache.delete(probeCache.keys().next().value);
    }

    function readyForProbe(el) {
      try {
        return typeof el.readyState === "number" && el.readyState >= PROBE_MIN_READY_STATE;
      } catch (_) {
        return false;
      }
    }

    /**
     * Probe answer for `url` as far as `el` is concerned. A cached answer is used at once. An
     * element may join a probe already in flight. A NEW request is only made once the element has
     * reached PROBE_MIN_READY_STATE for its current load; until then it stays "checking" and the
     * loadedmetadata event re-evaluates it.
     */
    function lookupProbe(url, el) {
      const hit = cacheGet(url);
      if (hit) return hit;
      if (probeInflight.has(url)) {
        addWaiter(url, el);
        return null;
      }
      if (!readyForProbe(el)) return null;
      return probeResult(url, el);
    }

    /**
     * "ok" | "cross-origin" | "unverified" from the cache, or null (unknown). When unknown, registers `el` to
     * be re-evaluated when the probe settles and starts one unless one is in flight or a recent
     * probe for this URL timed out.
     */
    function probeResult(url, el) {
      const hit = cacheGet(url);
      if (hit) return hit;
      if (probeInflight.has(url)) {
        addWaiter(url, el);
        return null;
      }
      if (!fetchFn) return null;
      if (probeRetryTimers.has(url) || now() < (probeRetryAt.get(url) || 0)) {
        addWaiter(url, el); // re-evaluated by the retry timer
        scheduleProbeRetry(url);
        return null;
      }
      addWaiter(url, el);
      startProbe(url);
      return null;
    }

    function addWaiter(url, el) {
      let set = probeWaiters.get(url);
      if (!set) {
        set = new Set();
        probeWaiters.set(url, set);
      }
      set.add(el);
    }

    /** One re-evaluation of a URL's waiting elements once its back-off has passed. */
    function scheduleProbeRetry(url) {
      if (probeRetryTimers.has(url)) return;
      const delay = Math.max(0, (probeRetryAt.get(url) || 0) - now());
      try {
        const id = setT(
          guard("probe-retry", () => {
            probeRetryTimers.delete(url);
            probeRetryAt.delete(url);
            const waiting = probeWaiters.get(url);
            probeWaiters.delete(url);
            if (!waiting || inert || !enabled) return;
            for (const el of waiting) {
              const rec = records.get(el);
              if (!rec || rec.state !== "checking") continue;
              setState(el, rec, "none", null);
              if (!isDetached(el)) evaluate(el, rec);
            }
            scheduleStatus();
          }),
          delay
        );
        probeRetryTimers.set(url, id);
      } catch (e) {
        recordError("setTimeout", e);
      }
    }

    /** Cancel scheduled probe retries and forget elements that only waited for them. */
    function clearProbeRetries() {
      for (const [url, id] of probeRetryTimers) {
        try {
          clearT(id);
        } catch (_) { /* ignore */ }
        if (!probeInflight.has(url)) probeWaiters.delete(url);
      }
      probeRetryTimers.clear();
    }

    function startProbe(url) {
      let done = false;
      let timer = null;
      let controller = null;
      probeInflight.add(url);
      const settle = (result) => {
        if (done) return;
        done = true;
        if (timer !== null) {
          try {
            clearT(timer);
          } catch (_) { /* ignore */ }
        }
        probeInflight.delete(url);
        let retry = false;
        if (result === "unknown") {
          const attempts = (probeAttempts.get(url) || 0) + 1;
          if (attempts >= PROBE_MAX_ATTEMPTS) {
            // Give up for now: a stable, truthful state (left alone, still playing normally).
            probeAttempts.delete(url);
            probeRetryAt.delete(url);
            cacheSet(url, "unverified");
          } else {
            probeAttempts.set(url, attempts);
            probeRetryAt.set(url, now() + PROBE_RETRY_MS);
            retry = true;
          }
        } else {
          probeAttempts.delete(url);
          probeRetryAt.delete(url);
          cacheSet(url, result);
        }
        const waiting = probeWaiters.get(url);
        probeWaiters.delete(url);
        if (!waiting) return;
        for (const el of waiting) {
          const rec = records.get(el);
          if (!rec) continue;
          if (rec.state === "checking") setState(el, rec, "none", null);
          // Re-read everything: the element may have been removed, changed its source, or the
          // site may have been turned off (or the extension unloaded) meanwhile.
          if (!isDetached(el)) evaluate(el, rec);
        }
        if (retry && !inert && enabled && probeWaiters.has(url)) scheduleProbeRetry(url);
        scheduleStatus();
      };
      try {
        controller = AbortCtor ? new AbortCtor() : null;
      } catch (_) {
        controller = null;
      }
      try {
        timer = setT(
          guard("probe-timeout", () => {
            timer = null;
            try {
              if (controller) controller.abort();
            } catch (_) { /* ignore */ }
            settle("unknown"); // fail safe: stays un-hooked, retried later
          }),
          PROBE_TIMEOUT_MS
        );
      } catch (e) {
        recordError("setTimeout", e);
      }
      let p;
      try {
        p = fetchFn(url, {
          method: "GET",
          mode: "same-origin", // rejects if any redirect leaves the origin
          credentials: "same-origin",
          // Bypass the HTTP cache: a cache-mode probe makes Chrome hold the element's own request
          // for this URL until the probe's headers arrive. no-store has no per-URL cache lock.
          cache: "no-store",
          redirect: "follow",
          headers: { Range: "bytes=0-0" },
          signal: controller ? controller.signal : undefined,
        });
      } catch (e) {
        recordError("probe", e);
        settle("unknown");
        return;
      }
      Promise.resolve(p).then(
        (res) => {
          try {
            if (res && res.body && typeof res.body.cancel === "function") {
              const c = res.body.cancel();
              if (c && typeof c.catch === "function") c.catch(() => {});
            }
          } catch (_) { /* ignore */ }
          settle("ok"); // any response at all: no cross-origin redirect
          try {
            if (controller) controller.abort(); // close our connection; never the element's
          } catch (_) { /* ignore */ }
        },
        (e) => {
          if (done) return; // our own timeout abort
          recordError("probe", e);
          settle("cross-origin");
        }
      );
    }

    // ------------------------------------------------------------ elements

    function isMedia(n) {
      if (!n || n.nodeType !== 1) return false;
      const t = String(n.tagName || "").toUpperCase();
      return t === "AUDIO" || t === "VIDEO";
    }

    function recordFor(el) {
      let rec = records.get(el);
      if (!rec) {
        rec = {
          state: "none",
          reason: null,
          graph: null,
          source: null,
          switched: false,
          passthrough: false,
          direct: false,
          directDest: null,
          directWhy: null,
          // crossorigin attribute as it was when the current resource's load started
          cors: readCrossOrigin(el),
          playbackListeners: false,
        };
        records.set(el, rec);
        for (const type of MEDIA_EVENTS) {
          try {
            el.addEventListener(type, onMediaEvent);
          } catch (e) {
            recordError("element-listener", e);
          }
        }
      }
      return rec;
    }

    function describeFor(el, rec) {
      const desc = describeElement(el);
      desc.crossOrigin = rec.cors;
      return desc;
    }

    function processElement(el) {
      if (!enabled || inert || !isMedia(el)) return;
      const rec = recordFor(el);
      live.add(el);
      evaluate(el, rec);
    }

    function evaluate(el, rec) {
      if (inert) return;
      if (rec.state === "pruned" && !isDetached(el)) restore(el, rec); // attached again
      if (!enabled) return;
      const desc = describeFor(el, rec);
      const c = classifyElement(desc, frameOrigin);
      const probe = c === "ok" && needsProbe(desc, frameOrigin);
      const url = probe ? resourceUrl(desc).href : null;

      if (rec.state === "hooked" || rec.state === "pruned") {
        // Cannot be un-hooked. If its source became cross-origin (directly or via a redirect)
        // it now outputs silence through our graph; count it separately so the popup says so.
        if (c === "cross-origin") rec.switched = true;
        else if (probe) {
          const r = lookupProbe(url, el);
          if (r) rec.switched = r === "cross-origin";
        } else rec.switched = false;
        return;
      }
      if (rec.state === "skipped" && rec.reason === "in-use") return; // permanent
      if (isDetached(el)) {
        // Not routed and not in the document: start nothing (no probe, no hook). It is
        // evaluated again if it is attached again.
        setState(el, rec, "none", null);
        return;
      }

      if (c === "ok") {
        if (!canProcess) {
          setState(el, rec, "none", null);
          return;
        }
        if (probe) {
          const r = lookupProbe(url, el);
          if (r === "cross-origin" || r === "unverified") {
            setState(el, rec, "skipped", r);
            return;
          }
          if (r !== "ok") {
            setState(el, rec, "checking", null); // never hooked while unverified
            return;
          }
        }
        ensureContext();
        if (!ctx) {
          setState(el, rec, "none", null);
          return;
        }
        if (ctxRunning()) {
          hook(el, rec);
        } else {
          setState(el, rec, "pending", null);
          tryResume();
        }
      } else if (c === "no-source") {
        setState(el, rec, "none", null);
      } else {
        setState(el, rec, "skipped", c);
      }
    }

    function setState(el, rec, state, reason) {
      rec.state = state;
      rec.reason = reason;
      if (state === "pending") pending.add(el);
      else pending.delete(el);
    }

    function hook(el, rec) {
      pending.delete(el);
      let source;
      try {
        source = ctx.createMediaElementSource(el);
      } catch (e) {
        // Typically InvalidStateError: the page already owns this element in its own graph.
        // Nothing changed for the element; leave it alone for good.
        setState(el, rec, "skipped", "in-use");
        recordError("createMediaElementSource", e);
        return;
      }
      // From here on the element's audio only reaches the speakers through `source`.
      rec.source = source;
      rec.state = "hooked";
      rec.reason = null;
      if (!rec.playbackListeners) {
        rec.playbackListeners = true;
        for (const type of PLAYBACK_EVENTS) {
          try {
            el.addEventListener(type, onPlaybackEvent);
          } catch (e) {
            recordError("element-listener", e);
          }
        }
      }
      ensureHeartbeat();
      if (!buildFor(rec)) {
        // Keep the audio audible: plain pass-through, no modulation.
        rec.passthrough = true;
        connectDirect(rec, "build-failed");
      }
    }

    function flushPending() {
      if (!enabled || inert || !ctxRunning()) return;
      for (const el of Array.from(pending)) {
        pending.delete(el);
        const rec = records.get(el);
        if (!rec) continue;
        rec.state = "none";
        if (isDetached(el)) continue; // re-evaluated if it is added again
        evaluate(el, rec);
      }
      scheduleStatus();
    }

    // ------------------------------------------------------------ discovery

    function shadowRootOf(el) {
      try {
        if (getShadowRoot) return getShadowRoot(el) || null;
        return el.shadowRoot || null;
      } catch (_) {
        return null;
      }
    }

    function scanRoot(r) {
      let list;
      try {
        list = r.querySelectorAll("audio, video");
      } catch (_) {
        return;
      }
      for (const el of Array.from(list)) processElement(el);
    }

    function watchShadowRoot(sr) {
      if (!sr || observedRoots.has(sr)) return;
      observedRoots.add(sr);
      if (observer) {
        try {
          observer.observe(sr, { childList: true, subtree: true });
        } catch (e) {
          recordError("observe-shadow", e);
        }
      }
      scanRoot(sr);
      sweepShadowRoots(sr);
    }

    function sweepShadowRoots(r) {
      let all;
      try {
        all = r.querySelectorAll("*");
      } catch (_) {
        return;
      }
      for (const el of Array.from(all)) {
        const sr = shadowRootOf(el);
        if (sr) watchShadowRoot(sr);
      }
    }

    function scanAll() {
      if (!enabled || inert || !doc) return;
      lastScanAt = now();
      scanRoot(doc);
      sweepShadowRoots(doc);
      scheduleStatus();
    }

    function maybeRescan() {
      if (now() - lastScanAt >= RESCAN_MIN_INTERVAL_MS) scanAll();
    }

    function onMutations(mutations) {
      if (inert) return;
      if (!alive()) {
        goInert();
        return;
      }
      if (!enabled) return;
      let changed = false;
      let removed = false;
      for (const m of mutations || []) {
        if (m.removedNodes && m.removedNodes.length) removed = true;
        for (const n of Array.from(m.addedNodes || [])) {
          if (!n || n.nodeType !== 1) continue;
          changed = true;
          if (isMedia(n)) processElement(n);
          scanRoot(n);
          const sr = shadowRootOf(n);
          if (sr) watchShadowRoot(sr);
          sweepShadowRoots(n);
        }
      }
      // Removal pauses media asynchronously, so decide about pruning later, not here.
      if (removed) scheduleSweep();
      if (changed || removed) scheduleStatus();
    }

    function onMediaEvent(event) {
      try {
        const el = (event && (event.currentTarget || event.target)) || null;
        if (!isMedia(el)) return;
        const rec = records.get(el);
        // A new load fetches with the crossorigin attribute as it is now: snapshot it even
        // while the site is off, because that is the mode the new resource is loaded with.
        if (rec && event.type === "loadstart") rec.cors = readCrossOrigin(el);
        if (inert || !enabled) return;
        processElement(el);
        scheduleStatus();
      } catch (e) {
        recordError("media-event", e);
      }
    }

    /** play/playing/pause/ended on a hooked (or pruned) element. Works when off and when inert. */
    function onPlaybackEvent(event) {
      try {
        const el = (event && (event.currentTarget || event.target)) || null;
        const rec = el ? records.get(el) : null;
        if (!rec) return;
        if (event.type === "play" || event.type === "playing") {
          if (rec.state === "pruned") restore(el, rec); // before any audio can flow
          else if (rec.state === "hooked") live.add(el);
          if (!ctxRunning()) tryResume();
        } else if (isDetached(el)) {
          scheduleSweep();
        }
      } catch (e) {
        recordError("playback-event", e);
      }
    }

    const onGesture = guard("gesture", function () {
      if (!inert && !alive()) goInert();
      if ((enabled && !inert) || hasHooked()) tryResume();
      if (enabled && !inert) maybeRescan();
    });

    function addGestureListeners() {
      if (gesturesOn || typeof win.addEventListener !== "function") return;
      for (const type of GESTURE_EVENTS) {
        try {
          win.addEventListener(type, onGesture, { capture: true, passive: true });
        } catch (e) {
          recordError("gesture-listener", e);
        }
      }
      gesturesOn = true;
    }

    function removeGestureListeners() {
      if (!gesturesOn || typeof win.removeEventListener !== "function") return;
      for (const type of GESTURE_EVENTS) {
        try {
          win.removeEventListener(type, onGesture, true);
        } catch (e) {
          recordError("gesture-listener", e);
        }
      }
      gesturesOn = false;
    }

    function startObserver() {
      if (observer || !MO || !doc) return;
      try {
        observer = new MO(guard("mutation", onMutations));
        observer.observe(doc, { childList: true, subtree: true });
      } catch (e) {
        observer = null;
        recordError("MutationObserver", e);
      }
      observedRoots = new WeakSet();
    }

    function stopObserver() {
      if (!observer) return;
      try {
        observer.disconnect(); // stops DOM observation only; no audio node is touched
      } catch (e) {
        recordError("MutationObserver", e);
      }
      observer = null;
    }

    /** Forget queued and in-check elements (they were never routed). */
    function dropUnrouted() {
      for (const el of Array.from(pending)) {
        const rec = records.get(el);
        if (rec) rec.state = "none";
      }
      pending.clear();
      for (const set of probeWaiters.values()) {
        for (const el of set) {
          const rec = records.get(el);
          if (rec && rec.state === "checking") rec.state = "none";
        }
      }
      for (const el of Array.from(live)) {
        const rec = records.get(el);
        if (rec && rec.state === "checking") rec.state = "none"; // waiting for readyState 1
      }
      clearProbeRetries();
    }

    // ------------------------------------------------------------ settings

    function activate() {
      startObserver();
      addGestureListeners();
      updateAll(); // fade back in on re-enable
      scanAll();
      tryResume();
    }

    function deactivate() {
      updateAll(); // enabled:false ramps depth to 0
      stopObserver();
      // Keep resume-on-gesture while anything is routed: those elements need a running context.
      if (!hasHooked()) removeGestureListeners();
      dropUnrouted();
    }

    function applySettings(next) {
      const prev = settings;
      settings = next;
      const was = enabled;
      enabled = !!siteKey && next.sites[siteKey] === true;
      if (enabled && !was) activate();
      else if (!enabled && was) deactivate();
      else if (enabled && (prev.depth !== next.depth || prev.mode !== next.mode)) updateAll();
      scheduleStatus();
    }

    function onStorageChanged(changes, areaName) {
      if (inert || !changes || typeof changes !== "object") return;
      if (areaName && areaName !== "sync") return;
      const raw = { depth: settings.depth, mode: settings.mode, sites: settings.sites };
      let touched = false;
      for (const k of SETTINGS_KEYS) {
        if (Object.prototype.hasOwnProperty.call(changes, k)) {
          raw[k] = changes[k] ? changes[k].newValue : undefined;
          touched = true;
        }
      }
      if (touched) applySettings(normalizeSettings(raw));
    }

    /** Live partial update from the popup: { depth?, mode?, sites?: { host: bool } }. */
    function mergeLiveSettings(s) {
      if (!s || typeof s !== "object") return;
      const raw = { depth: settings.depth, mode: settings.mode, sites: Object.assign({}, settings.sites) };
      if (typeof s.depth === "number" && Number.isFinite(s.depth)) raw.depth = s.depth;
      if (MODES.indexOf(s.mode) >= 0) raw.mode = s.mode;
      if (s.sites && typeof s.sites === "object" && !Array.isArray(s.sites)) {
        for (const k of Object.keys(s.sites)) raw.sites[k] = s.sites[k] === true;
      }
      applySettings(normalizeSettings(raw));
    }

    function onMessage(msg, sender) {
      if (inert || !msg || typeof msg !== "object") return undefined;
      // Only the popup (an extension page, no sender.tab) drives us.
      if (sender && sender.tab) return undefined;
      if (msg.type === "gamma40:set") {
        mergeLiveSettings(msg.settings);
        if (enabled || hasHooked()) tryResume();
      } else if (msg.type === "gamma40:status?") {
        if (enabled || hasHooked()) tryResume();
        if (enabled) maybeRescan();
        sendStatus(true);
      }
      return undefined; // never keep the channel open; status goes out as a separate message
    }

    function loadSettings() {
      if (!storage || typeof storage.get !== "function") return Promise.resolve({});
      return callChrome(storage, storage.get, [SETTINGS_KEYS], runtime);
    }

    // ------------------------------------------------------------ status

    function buildStatus() {
      const s = {
        type: "gamma40:status",
        siteKey,
        top: isTop,
        enabled,
        contextState: ctxState(),
        processed: 0,
        pending: 0,
        checking: 0,
        skipped: emptySkipped(),
        error: ctxError ? "audio-context" : graphError ? "graph" : !canProcess && enabled ? "unavailable" : null,
      };
      for (const el of Array.from(live)) {
        const rec = records.get(el);
        if (!rec) continue;
        if (isDetached(el) && !(rec.state === "hooked" && !isIdle(el))) continue;
        if (rec.state === "hooked") {
          if (rec.switched) s.skipped["switched-cross-origin"]++;
          else if (!rec.passthrough) s.processed++;
        } else if (rec.state === "pending") {
          s.pending++;
        } else if (rec.state === "checking") {
          s.checking++;
        } else if (rec.state === "skipped" && rec.reason) {
          s.skipped[rec.reason] = (s.skipped[rec.reason] || 0) + 1;
        }
      }
      return s;
    }

    function send(msg) {
      if (!alive()) {
        goInert();
        return false;
      }
      try {
        const p = runtime.sendMessage(msg);
        if (p && typeof p.catch === "function") p.catch(() => {}); // no popup open: fine
        return true;
      } catch (e) {
        if (!alive()) goInert();
        else recordError("sendMessage", e);
        return false;
      }
    }

    function sendStatus(force) {
      if (inert) return;
      const msg = buildStatus();
      const sig = JSON.stringify(msg);
      if (!force) {
        if (sig === lastSentSig) return;
        // A site that is off (and was off at the last push) stays silent.
        if (!msg.enabled && !lastSentEnabled) {
          lastSentSig = sig;
          return;
        }
      }
      lastSentSig = sig;
      lastSentEnabled = msg.enabled;
      send(msg);
    }

    function scheduleStatus() {
      if (inert || statusTimer !== null) return;
      try {
        statusTimer = setT(
          guard("status-timer", () => {
            statusTimer = null;
            sendStatus(false);
          }),
          STATUS_DEBOUNCE_MS
        );
      } catch (e) {
        statusTimer = null;
        recordError("setTimeout", e);
      }
    }

    // ------------------------------------------------------------ lifecycle

    /**
     * The extension was disabled, reloaded or removed: chrome.* calls now throw. Ramp every graph
     * to depth 0 (pure Web Audio), so the modulation stops in tabs that stay open, then stop
     * listening to the page. Routed elements stay connected (at depth 0 a graph passes the audio
     * through unchanged); play listeners keep restoring pruned ones and resume-on-gesture stays
     * while anything is routed, because those elements need a running context to be heard.
     */
    function goInert() {
      if (inert) return;
      inert = true;
      updateAll(); // params().enabled is false once inert
      stopObserver();
      if (!hasHooked()) removeGestureListeners();
      dropUnrouted();
      if (statusTimer !== null) {
        try {
          clearT(statusTimer);
        } catch (_) { /* ignore */ }
        statusTimer = null;
      }
      if (heartbeat !== null) {
        try {
          clearI(heartbeat);
        } catch (_) { /* ignore */ }
        heartbeat = null;
      }
    }

    function start() {
      if (started) return startPromise;
      started = true;
      if (!alive()) {
        goInert();
        startPromise = Promise.resolve(api);
        return startPromise;
      }
      try {
        storage.onChanged.addListener(guard("storage.onChanged", onStorageChanged));
      } catch (e) {
        recordError("storage.onChanged", e);
      }
      try {
        runtime.onMessage.addListener(guard("onMessage", onMessage));
      } catch (e) {
        recordError("onMessage", e);
      }
      startPromise = loadSettings()
        .then(
          (raw) => {
            if (!inert) applySettings(normalizeSettings(raw));
          },
          (e) => {
            recordError("storage.get", e);
            if (!alive()) goInert();
          }
        )
        .then(() => api);
      return startPromise;
    }

    const api = {
      start,
      siteKey,
      isTop,
      frameOrigin,
      getStatus: () => buildStatus(),
      getSettings: () => ({ depth: settings.depth, mode: settings.mode, sites: Object.assign({}, settings.sites) }),
      isEnabled: () => enabled,
      isInert: () => inert,
      scan: () => scanAll(),
      sweep: () => sweep(),
      getContext: () => ctx,
      graphCount: () => graphs.size,
      errors: () => errors.slice(),
      /** Sizes of every internal collection (leak checks in tests and live debugging). */
      sizes: () => ({
        live: live.size,
        pending: pending.size,
        graphs: graphs.size,
        directs: directs.size,
        probeCache: probeCache.size,
        probeInflight: probeInflight.size,
        probeWaiters: probeWaiters.size,
        probeRetryTimers: probeRetryTimers.size,
      }),
      /** Copy of the per-element record (for tests and live debugging). */
      stateOf: (el) => {
        const rec = records.get(el);
        return rec
          ? {
              state: rec.state,
              reason: rec.reason,
              switched: rec.switched,
              passthrough: rec.passthrough,
              direct: rec.direct,
              cors: rec.cors,
            }
          : null;
      },
    };
    return api;
  }

  function computeIsTop(win) {
    try {
      return !win.top || win.top === win || win.top === win.self;
    } catch (_) {
      return false;
    }
  }

  function computeFrameOrigin(win, loc) {
    try {
      if (typeof win.origin === "string" && win.origin) return win.origin;
    } catch (_) { /* fall through */ }
    try {
      if (loc && typeof loc.origin === "string") return loc.origin;
    } catch (_) { /* fall through */ }
    return "null";
  }

  const Gamma40Controller = {
    create,
    siteKeyFromUrl,
    siteKeyFromLocation,
    normalizeSettings,
    describeElement,
    classifyElement,
    needsProbe,
    aggregateStatus,
    statusText,
    callChrome,
    STATUS_TEXT,
    SKIP_REASONS,
    DEFAULT_SETTINGS: Object.freeze({ depth: DEFAULT_DEPTH, mode: DEFAULT_MODE, sites: Object.freeze({}) }),
  };

  root.Gamma40Controller = Gamma40Controller;
  if (typeof module !== "undefined" && module.exports) module.exports = Gamma40Controller;
})(typeof globalThis !== "undefined" ? globalThis : this);
