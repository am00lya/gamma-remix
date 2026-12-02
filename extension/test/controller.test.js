// node --test extension/test/controller.test.js
// Pure-logic tests for src/controller.js with small hand-written fakes (no jsdom, no graph.js).
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const C = require(path.join(__dirname, "..", "src", "controller.js"));

const ORIGIN = "https://site.test";

// ------------------------------------------------------------------ fakes

class FakeTarget {
  constructor() {
    this.listeners = {};
  }
  addEventListener(type, fn) {
    (this.listeners[type] = this.listeners[type] || []).push(fn);
  }
  removeEventListener(type, fn) {
    this.listeners[type] = (this.listeners[type] || []).filter((f) => f !== fn);
  }
  listenerCount(type) {
    return (this.listeners[type] || []).length;
  }
  totalListeners() {
    return Object.values(this.listeners).reduce((n, l) => n + l.length, 0);
  }
  dispatch(type, extra) {
    const ev = Object.assign({ type, target: this, currentTarget: this }, extra || {});
    for (const f of (this.listeners[type] || []).slice()) f(ev);
  }
}

class FakeNode extends FakeTarget {
  constructor(tag, props) {
    super();
    this.nodeType = 1;
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.parent = null;
    this.shadowRoot = null;
    this.currentSrc = "";
    this.src = "";
    this.crossOrigin = null;
    this.srcObject = null;
    this.paused = true;
    this.ended = false;
    this.readyState = 0;
    this.baseURI = ORIGIN + "/page";
    this._connected = false;
    Object.assign(this, props || {});
  }
  get isConnected() {
    return this._connected;
  }
  append(...kids) {
    for (const k of kids) {
      k.parent = this;
      this.children.push(k);
      setConnected(k, this._connected);
    }
    return this;
  }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this);
    this.parent = null;
    setConnected(this, false);
  }
  querySelectorAll(sel) {
    const out = [];
    const want = sel === "*" ? null : sel.split(",").map((s) => s.trim().toUpperCase());
    const walk = (n) => {
      for (const c of n.children) {
        if (!want || want.includes(c.tagName)) out.push(c);
        walk(c); // light DOM only, like the real querySelectorAll
      }
    };
    walk(this);
    return out;
  }
}

function setConnected(n, v) {
  n._connected = v;
  for (const c of n.children) setConnected(c, v);
  if (n.shadowRoot) setConnected(n.shadowRoot, v);
}

function media(tag, props) {
  return new FakeNode(tag, props);
}

class FakeDocument extends FakeNode {
  constructor(location) {
    super("#document");
    this.nodeType = 9;
    this.location = location;
    this._connected = true;
  }
}

function makeLocation(opts) {
  const o = opts || {};
  const url = new URL(o.href || ORIGIN + "/page");
  return {
    href: url.href,
    protocol: url.protocol,
    hostname: url.hostname,
    origin: url.origin,
    ancestorOrigins: o.ancestorOrigins || [],
  };
}

function makeEnv(opts) {
  const o = opts || {};
  const log = {
    contexts: [],
    hooks: [],
    builds: [],
    updates: [],
    destroys: [],
    forbidden: [],
    targeted: [],
    sent: [],
    observers: [],
    fetches: [],
  };

  class FakeAudioContext extends FakeTarget {
    constructor() {
      super();
      if (o.ctxThrows) throw new Error("no audio device");
      this.state = o.ctxState || "running";
      this.allowResume = o.allowResume !== false;
      this.resumeCalls = 0;
      this.destination = { kind: "destination" };
      log.contexts.push(this);
    }
    createMediaElementSource(el) {
      log.hooks.push(el);
      if (this.state !== "running") log.forbidden.push("hooked while " + this.state);
      if (el.ownedByPage) {
        const e = new Error("HTMLMediaElement already connected previously to a different MediaElementSourceNode.");
        e.name = "InvalidStateError";
        throw e;
      }
      return {
        el,
        connected: [],
        connect(dest) {
          this.connected.push(dest);
        },
        disconnect(target) {
          if (target === undefined) {
            log.forbidden.push("bare source.disconnect()");
            this.connected = [];
            return;
          }
          log.targeted.push({ source: this, target });
          this.connected = this.connected.filter((t) => t !== target);
        },
      };
    }
    resume() {
      this.resumeCalls++;
      if (this.allowResume && this.state !== "running") {
        this.state = "running";
        this.dispatch("statechange");
      }
      return Promise.resolve();
    }
    suspend() {
      log.forbidden.push("suspend");
      return Promise.resolve();
    }
    close() {
      log.forbidden.push("close");
      return Promise.resolve();
    }
  }

  const graph = {
    DEFAULTS: { enabled: true, depth: 0.4, mode: "band", freq: 40, band: [300, 2000] },
    buildGraph(ctx, source, params, destination) {
      if (o.buildThrows || graph.buildThrowsNow) throw new Error("build failed");
      const g = {
        ctx,
        source,
        destination,
        destroyed: false,
        params: Object.assign({}, params),
        disconnect() {
          log.forbidden.push("graph.disconnect");
        },
      };
      source.connected.push("graph");
      log.builds.push({ graph: g, params: Object.assign({}, params), destination, source });
      return g;
    },
    updateGraph(g, params, opts2) {
      if (o.updateThrows) throw new Error("update failed");
      if (g.destroyed) log.forbidden.push("updateGraph on destroyed graph");
      log.updates.push({ graph: g, params: Object.assign({}, params), opts: opts2 });
      g.params = Object.assign({}, g.params, params);
      return g;
    },
    destroyGraph(g) {
      log.destroys.push(g);
      g.destroyed = true;
      g.source.connected = g.source.connected.filter((t) => t !== "graph");
      if (o.destroyThrows) throw new Error("destroy failed");
      return g;
    },
  };
  if (o.noDestroy) delete graph.destroyGraph;

  class FakeMO {
    constructor(cb) {
      this.cb = cb;
      this.targets = [];
      this.disconnected = false;
      log.observers.push(this);
    }
    observe(target, init) {
      this.targets.push({ target, init });
    }
    disconnect() {
      this.disconnected = true;
    }
    fire(records) {
      if (!this.disconnected) this.cb(records, this);
    }
  }

  // Timers: run explicitly with flushTimers(); intervals with heartbeat().
  const timers = new Map();
  let nextTimer = 1;
  const intervals = new Map();
  const clock = { t: 1000000 };
  const win = new FakeTarget();
  win.top = o.isTop === false ? {} : win;
  win.self = win;
  win.origin = o.origin || ORIGIN;
  win.MutationObserver = FakeMO;
  win.setTimeout = (fn, ms) => {
    const id = nextTimer++;
    timers.set(id, { fn, ms });
    return id;
  };
  win.clearTimeout = (id) => timers.delete(id);
  win.setInterval = (fn) => {
    const id = nextTimer++;
    intervals.set(id, fn);
    return id;
  };
  win.clearInterval = (id) => intervals.delete(id);
  win.AbortController = AbortController;

  // fetch: per-URL behaviour "ok" (default) | "redirect" (reject like a cross-origin redirect)
  // | "hang" (never settles; rejects when aborted) | "defer" (settled manually).
  const fetchBehaviour = new Map(o.fetchBehaviour || []);
  const deferred = [];
  function fakeFetch(url, init) {
    log.fetches.push({ url, init });
    const b = fetchBehaviour.get(url) || "ok";
    if (b === "redirect") return Promise.reject(new TypeError("Failed to fetch"));
    if (b === "hang" || b === "defer") {
      return new Promise((resolve, reject) => {
        deferred.push({ url, resolve, reject });
        if (init && init.signal) init.signal.addEventListener("abort", () => reject(new Error("AbortError")));
      });
    }
    let cancelled = false;
    return Promise.resolve({ status: 206, body: { cancel: () => ((cancelled = true), Promise.resolve()) }, get cancelled() { return cancelled; } });
  }

  const doc = new FakeDocument(makeLocation(o.location));
  const body = new FakeNode("body");
  doc.append(body);

  const storageData = { sites: o.sites || {} };
  if (o.depth !== undefined) storageData.depth = o.depth;
  if (o.mode !== undefined) storageData.mode = o.mode;
  const storageListeners = [];
  const storage = {
    data: storageData,
    get(keys) {
      if (o.storageGetThrows) return Promise.reject(new Error("storage broken"));
      const out = {};
      for (const k of keys) if (k in storageData) out[k] = JSON.parse(JSON.stringify(storageData[k]));
      return Promise.resolve(out);
    },
    onChanged: {
      addListener(fn) {
        storageListeners.push(fn);
      },
    },
    change(changes) {
      const c = {};
      for (const [k, v] of Object.entries(changes)) {
        c[k] = { oldValue: storageData[k], newValue: v };
        storageData[k] = v;
      }
      for (const fn of storageListeners) fn(c);
    },
    listenerCount: () => storageListeners.length,
  };

  const msgListeners = [];
  const runtime = {
    id: "gamma40-test-id",
    lastError: undefined,
    sendMessage(msg) {
      log.sent.push(JSON.parse(JSON.stringify(msg)));
      // Nobody listening (popup closed): Chrome rejects; the controller must swallow it.
      return Promise.reject(new Error("Could not establish connection. Receiving end does not exist."));
    },
    onMessage: {
      addListener(fn) {
        msgListeners.push(fn);
      },
    },
    deliver(msg, sender) {
      let r;
      for (const fn of msgListeners) r = fn(msg, sender || { id: "gamma40-test-id" }, () => {});
      return r;
    },
    listenerCount: () => msgListeners.length,
  };

  const deps = {
    doc,
    win,
    storage,
    runtime,
    AudioContextCtor: FakeAudioContext,
    graph,
    fetch: o.noFetch ? undefined : fakeFetch,
    now: () => clock.t,
  };
  if (o.getDestination) deps.getDestination = o.getDestination;
  if (o.noGraph) deps.graph = undefined;
  const ctrl = C.create(deps);

  return {
    ctrl,
    doc,
    body,
    win,
    storage,
    runtime,
    graph,
    log,
    clock,
    fetchBehaviour,
    deferred,
    FakeAudioContext,
    flushTimers() {
      let guardN = 0;
      while (timers.size && guardN++ < 1000) {
        const [id, t] = timers.entries().next().value;
        timers.delete(id);
        t.fn();
      }
    },
    pendingTimers: () => timers.size,
    /** Run only the timers that exist right now (not ones they schedule). */
    runDue() {
      for (const id of Array.from(timers.keys())) {
        const t = timers.get(id);
        if (!t) continue;
        timers.delete(id);
        t.fn();
      }
    },
    timerDelays: () => Array.from(timers.values()).map((t) => t.ms),
    heartbeat() {
      for (const fn of Array.from(intervals.values())) fn();
    },
    intervalCount: () => intervals.size,
    mo: () => log.observers[log.observers.length - 1],
    ctx: () => log.contexts[0],
  };
}

const tick = () => new Promise((r) => setImmediate(r));
const settle = async () => {
  for (let i = 0; i < 4; i++) await tick();
};

async function started(opts) {
  const env = makeEnv(opts);
  await env.ctrl.start();
  await settle();
  return env;
}

const ON = { "site.test": true };
// Same-origin element whose current load has already been answered (readyState 4), so a probe
// may start at once. Elements still waiting for their own response are built with readyState 0.
const sameOrigin = (tag, file, readyState) =>
  media(tag || "audio", {
    currentSrc: ORIGIN + "/" + (file || "a.mp3"),
    src: ORIGIN + "/" + (file || "a.mp3"),
    readyState: readyState === undefined ? 4 : readyState,
  });
const blobMedia = (tag, id) => media(tag || "video", { currentSrc: "blob:" + ORIGIN + "/" + id });
const add = (env, el) => {
  env.body.append(el);
  env.mo().fire([{ addedNodes: [el], removedNodes: [] }]);
};
const removeEl = (env, el) => {
  el.remove();
  env.mo().fire([{ addedNodes: [], removedNodes: [el] }]);
};

// ------------------------------------------------------------------ pure helpers

test("siteKeyFromLocation: top frame uses own hostname, nested frame uses last ancestor origin", () => {
  assert.equal(C.siteKeyFromLocation(makeLocation({ href: "https://www.YouTube.com/watch?v=1" }), true), "www.youtube.com");
  assert.equal(
    C.siteKeyFromLocation(
      makeLocation({ href: "https://player.cdn.test/embed", ancestorOrigins: ["https://middle.test", "https://top.example"] }),
      false
    ),
    "top.example"
  );
  const anc = { length: 1, item: (i) => ["https://news.example"][i] };
  assert.equal(C.siteKeyFromLocation({ protocol: "about:", hostname: "", ancestorOrigins: anc }, false), "news.example");
  assert.equal(C.siteKeyFromLocation({ protocol: "https:", hostname: "frame.test" }, false), "");
  assert.equal(C.siteKeyFromLocation(makeLocation({ href: "file:///Users/x/a.html" }), true), "file://");
  assert.equal(C.siteKeyFromLocation({ protocol: "chrome:", hostname: "newtab" }, true), "");
  assert.equal(C.siteKeyFromLocation(makeLocation({ href: "https://x.test/", ancestorOrigins: ["null"] }), false), "");
  assert.equal(C.siteKeyFromLocation(null, true), "");
});

test("siteKeyFromUrl", () => {
  assert.equal(C.siteKeyFromUrl("https://Example.com:8443/a?b"), "example.com");
  assert.equal(C.siteKeyFromUrl("http://127.0.0.1:8000/"), "127.0.0.1");
  assert.equal(C.siteKeyFromUrl("file:///tmp/x.html"), "file://");
  assert.equal(C.siteKeyFromUrl("chrome://extensions"), "");
  assert.equal(C.siteKeyFromUrl("about:blank"), "");
  assert.equal(C.siteKeyFromUrl("not a url"), "");
  assert.equal(C.siteKeyFromUrl(undefined), "");
});

test("normalizeSettings fills defaults and rejects junk", () => {
  const def = { depth: 0.4, mode: "band", sites: {} };
  assert.deepEqual(C.normalizeSettings(undefined), def);
  assert.deepEqual(C.normalizeSettings(null), def);
  assert.deepEqual(C.normalizeSettings("junk"), def);
  assert.deepEqual(C.normalizeSettings([1, 2]), def);
  assert.deepEqual(C.normalizeSettings({ depth: "0.7", mode: "loud", sites: [] }), def);
  assert.deepEqual(C.normalizeSettings({ depth: NaN, sites: null }), def);
  assert.deepEqual(C.normalizeSettings({ depth: Infinity }), def);
  assert.deepEqual(C.normalizeSettings({ depth: 5 }).depth, 1);
  assert.deepEqual(C.normalizeSettings({ depth: -1 }).depth, 0);
  assert.deepEqual(C.normalizeSettings({ depth: 0 }).depth, 0);
  assert.deepEqual(C.normalizeSettings({ mode: "full" }).mode, "full");
  assert.deepEqual(
    C.normalizeSettings({ sites: { "a.test": true, "b.test": false, "c.test": "yes", "d.test": 1, "": true, __proto__x: true } }).sites,
    { "a.test": true, __proto__x: true }
  );
  const proto = JSON.parse('{"sites": {"__proto__": true, "ok.test": true}}');
  assert.deepEqual(C.normalizeSettings(proto).sites, { "ok.test": true });
});

test("classifyElement and needsProbe decision table", () => {
  const base = { currentSrc: "", src: "", crossOrigin: null, hasSrcObject: false };
  const c = (d) => C.classifyElement(Object.assign({}, base, d), ORIGIN);
  const p = (d) => C.needsProbe(Object.assign({}, base, d), ORIGIN);
  assert.equal(c({ currentSrc: ORIGIN + "/a.mp3" }), "ok");
  assert.equal(p({ currentSrc: ORIGIN + "/a.mp3" }), true, "same-origin http(s) needs the redirect probe");
  assert.equal(c({ currentSrc: "https://cdn.other.test/a.mp3" }), "cross-origin");
  assert.equal(p({ currentSrc: "https://cdn.other.test/a.mp3" }), false);
  assert.equal(c({ currentSrc: "http://site.test/a.mp3" }), "cross-origin");
  assert.equal(c({ currentSrc: "https://site.test:444/a.mp3" }), "cross-origin");
  assert.equal(c({ currentSrc: "https://cdn.other.test/a.mp3", crossOrigin: "anonymous" }), "ok");
  assert.equal(p({ currentSrc: "https://cdn.other.test/a.mp3", crossOrigin: "anonymous" }), false);
  assert.equal(p({ currentSrc: ORIGIN + "/a.mp3", crossOrigin: "" }), false, "CORS-mode load needs no probe");
  assert.equal(c({ currentSrc: "https://cdn.other.test/a.mp3", crossOrigin: "" }), "ok");
  assert.equal(c({ currentSrc: "https://cdn.other.test/a.mp3", crossOrigin: "use-credentials" }), "ok");
  assert.equal(c({ currentSrc: "blob:https://site.test/1234-5678" }), "ok");
  assert.equal(p({ currentSrc: "blob:https://site.test/1234-5678" }), false);
  assert.equal(c({ currentSrc: "blob:https://other.test/1234" }), "ok");
  assert.equal(c({ currentSrc: "data:audio/wav;base64,UklGRg==" }), "ok");
  assert.equal(p({ currentSrc: "data:audio/wav;base64,UklGRg==" }), false);
  assert.equal(c({ currentSrc: "", src: "" }), "no-source");
  assert.equal(c({ currentSrc: "", src: ORIGIN + "/b.mp3" }), "ok");
  assert.equal(c({ currentSrc: "", src: "https://cdn.other.test/b.mp3" }), "cross-origin");
  assert.equal(c({ hasSrcObject: true, currentSrc: ORIGIN + "/a.mp3" }), "live-stream");
  assert.equal(p({ hasSrcObject: true, currentSrc: ORIGIN + "/a.mp3" }), false);
  assert.equal(c({ currentSrc: "/relative.mp3", baseURI: ORIGIN + "/page" }), "ok");
  assert.equal(c({ currentSrc: "http://[bad" }), "cross-origin");
  assert.equal(C.classifyElement({ currentSrc: "file:///a.mp3" }, "null"), "cross-origin");
  assert.equal(C.classifyElement({ currentSrc: "https://x.test/a.mp3" }, "null"), "cross-origin");
  assert.equal(C.classifyElement(null, ORIGIN), "no-source");
});

test("describeElement reads a media element into a plain description", () => {
  const el = media("video", { currentSrc: "blob:x", src: "", crossOrigin: "anonymous", srcObject: {} });
  const d = C.describeElement(el);
  assert.equal(d.currentSrc, "blob:x");
  assert.equal(d.crossOrigin, "anonymous");
  assert.equal(d.hasSrcObject, true);
  const throwing = {
    get currentSrc() {
      throw new Error("boom");
    },
    getAttribute: () => "anonymous",
  };
  const d2 = C.describeElement(throwing);
  assert.equal(d2.currentSrc, "");
  assert.equal(d2.crossOrigin, "anonymous");
});

test("aggregateStatus + statusText give the contract texts", () => {
  const st = (over) =>
    Object.assign(
      {
        type: "gamma40:status",
        enabled: true,
        contextState: "running",
        processed: 0,
        pending: 0,
        checking: 0,
        skipped: { "cross-origin": 0, "live-stream": 0, "in-use": 0, "switched-cross-origin": 0 },
      },
      over
    );
  const text = (replies, opts) => C.statusText(C.aggregateStatus(replies), opts).text;
  assert.equal(text([], { unsupported: true }), "Can't run on this page");
  assert.equal(text([]), "Reload the page to use the extension here");
  assert.equal(text([st({ enabled: false })]), "Off for this site");
  assert.equal(text([st({ processed: 2 }), st({ processed: 1 })]), "Processing 3 media element(s)");
  assert.equal(text([st({ processed: 1 })]), "Processing 1 media element(s)");
  assert.equal(text([st({})]), "No audio or video found on this page");
  assert.equal(text([st({ skipped: { "cross-origin": 1 } })]), "Can't process this player (cross-origin media)");
  assert.equal(text([st({ pending: 1, contextState: "suspended" })]), "Click anywhere on the page to start");
  assert.equal(text([st({ processed: 1, contextState: "suspended" })]), "Click anywhere on the page to start");
  assert.equal(text([st({ checking: 1 })]), "Checking where the player's media comes from");
  assert.match(text([st({ skipped: { "in-use": 1 } })]), /^Can't process this player/);
  assert.match(text([st({ skipped: { "live-stream": 1 } })]), /live stream/);
  assert.match(text([st({ skipped: { "switched-cross-origin": 1 } })]), /reload the page/);
  assert.equal(text([st({ error: "audio-context" })]), "Can't process audio on this page");
  assert.equal(text([st({ enabled: false, processed: 5 }), st({ processed: 1 })]), "Processing 1 media element(s)");
  const r = C.statusText(C.aggregateStatus([st({ processed: 1, checking: 1 }), st({ skipped: { "cross-origin": 2 } })]));
  assert.equal(r.text, "Processing 1 media element(s)");
  assert.deepEqual(r.details, ["1 player still being checked.", "2 players can't be processed (cross-origin media)."]);
  assert.equal(text([null, { type: "other" }, st({ processed: -3, pending: "x" })]), "No audio or video found on this page");
});

// ------------------------------------------------------------------ controller: site off

test("site off: nothing is created or touched", async () => {
  const env = makeEnv({ sites: { "other.test": true } });
  const el = sameOrigin();
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  env.flushTimers();
  assert.equal(env.ctrl.isEnabled(), false);
  assert.equal(env.log.contexts.length, 0, "no AudioContext");
  assert.equal(env.log.observers.length, 0, "no MutationObserver");
  assert.equal(env.win.totalListeners(), 0, "no window listeners");
  assert.equal(el.totalListeners(), 0, "element untouched");
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.log.fetches.length, 0, "no probe requests");
  assert.equal(env.intervalCount(), 0, "no heartbeat");
  assert.equal(env.log.sent.length, 0, "no status pushes from an off site");
  assert.equal(env.storage.listenerCount(), 1);
  assert.equal(env.runtime.listenerCount(), 1);
  env.runtime.deliver({ type: "gamma40:status?" });
  assert.equal(env.log.sent.length, 1);
  assert.equal(env.log.sent[0].enabled, false);
  assert.equal(env.log.contexts.length, 0);
  el.dispatch("loadstart");
  assert.equal(env.log.hooks.length, 0);
});

test("unknown site key (nested frame without ancestorOrigins) stays off even if '' were stored", async () => {
  const env = await started({ isTop: false, sites: { "": true, "site.test": true } });
  assert.equal(env.ctrl.siteKey, "");
  assert.equal(env.ctrl.isEnabled(), false);
  assert.equal(env.log.contexts.length, 0);
});

// ------------------------------------------------------------------ controller: enable + hook

test("enable: one context, same-origin element probed then hooked exactly once even if seen repeatedly", async () => {
  const env = makeEnv({ sites: ON, fetchBehaviour: [[ORIGIN + "/a.mp3", "defer"]] });
  const el = sameOrigin();
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  assert.equal(env.log.hooks.length, 0, "not hooked before the probe answers");
  assert.equal(env.ctrl.stateOf(el).state, "checking");
  env.deferred[0].resolve({ status: 206, body: { cancel: () => Promise.resolve() } });
  await settle();
  assert.equal(env.log.fetches.length, 1);
  const f = env.log.fetches[0];
  assert.equal(f.url, ORIGIN + "/a.mp3");
  const { signal, ...rest } = f.init;
  assert.deepEqual(rest, {
    method: "GET",
    mode: "same-origin", // rejects on a cross-origin redirect
    credentials: "same-origin",
    cache: "no-store", // must not hold the element's own request behind the HTTP cache lock
    redirect: "follow",
    headers: { Range: "bytes=0-0" },
  });
  assert.ok(signal instanceof AbortSignal, "probe can be aborted");
  assert.equal(env.log.contexts.length, 1);
  assert.deepEqual(env.log.hooks, [el]);
  assert.equal(env.log.builds.length, 1);
  assert.equal(env.log.builds[0].params.depth, 0);
  assert.equal(env.log.builds[0].destination, env.ctx().destination);
  const lastUpd = env.log.updates[env.log.updates.length - 1];
  assert.deepEqual(lastUpd.params, { enabled: true, depth: 0.4, mode: "band" });
  assert.equal(lastUpd.graph, env.log.builds[0].graph);

  env.ctrl.scan();
  env.mo().fire([{ addedNodes: [el], removedNodes: [] }]);
  el.dispatch("loadstart");
  el.dispatch("loadedmetadata");
  el.remove();
  add(env, el);
  const el2 = sameOrigin("video");
  add(env, el2); // same URL: probe result cached, hooked synchronously
  assert.deepEqual(env.log.hooks, [el, el2]);
  assert.equal(env.log.fetches.length, 1, "probe cached per URL");
  assert.equal(env.log.contexts.length, 1, "still one context");
  assert.equal(env.ctrl.getStatus().processed, 2);
  assert.deepEqual(env.log.forbidden, []);
  assert.equal(env.win.listenerCount("pointerdown"), 1);
  assert.equal(env.win.listenerCount("keydown"), 1);
});

test("context is created lazily: enabled site with no usable media creates no AudioContext", async () => {
  const env = await started({ sites: ON });
  assert.equal(env.ctrl.isEnabled(), true);
  assert.equal(env.log.contexts.length, 0);
  add(env, media("video", { currentSrc: "https://cdn.other.test/v.mp4" }));
  assert.equal(env.log.contexts.length, 0, "cross-origin media alone does not need a context");
});

test("getDestination is honoured", async () => {
  const dest = { kind: "custom" };
  const env = makeEnv({ sites: ON, getDestination: () => dest });
  env.body.append(blobMedia("video", "d"));
  await env.ctrl.start();
  assert.equal(env.log.builds[0].destination, dest);
});

test("suspended context: element queued, not hooked; hooked once the context runs", async () => {
  const env = makeEnv({ sites: ON, ctxState: "suspended", allowResume: false });
  const el = sameOrigin();
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  const ctx = env.ctx();
  assert.ok(ctx.resumeCalls >= 1, "resume() attempted right away");
  assert.equal(env.log.hooks.length, 0, "never hooked while suspended");
  assert.equal(env.ctrl.stateOf(el).state, "pending");
  const s = env.ctrl.getStatus();
  assert.equal(s.pending, 1);
  assert.equal(s.contextState, "suspended");
  ctx.state = "running";
  ctx.dispatch("statechange");
  assert.deepEqual(env.log.hooks, [el]);
  assert.equal(env.ctrl.stateOf(el).state, "hooked");
  assert.equal(env.ctrl.getStatus().pending, 0);
  assert.deepEqual(env.log.forbidden, []);
});

test("gesture (pointerdown / keydown) calls resume() and then hooks queued elements", async () => {
  const env = makeEnv({ sites: ON, ctxState: "suspended", allowResume: false });
  const el = blobMedia("audio", "g");
  env.body.append(el);
  await env.ctrl.start();
  const ctx = env.ctx();
  const before = ctx.resumeCalls;
  env.win.dispatch("keydown");
  assert.equal(ctx.resumeCalls, before + 1);
  assert.equal(env.log.hooks.length, 0);
  ctx.allowResume = true;
  env.win.dispatch("pointerdown");
  await tick();
  assert.equal(ctx.state, "running");
  assert.deepEqual(env.log.hooks, [el]);
  assert.deepEqual(env.log.forbidden, []);
});

test("statechange to suspended after running re-tries resume()", async () => {
  const env = makeEnv({ sites: ON });
  env.body.append(blobMedia("video", "s"));
  await env.ctrl.start();
  const ctx = env.ctx();
  const before = ctx.resumeCalls;
  ctx.allowResume = false;
  ctx.state = "suspended";
  ctx.dispatch("statechange");
  assert.equal(ctx.resumeCalls, before + 1);
  assert.deepEqual(env.log.forbidden, []);
});

test("site turned OFF, context later leaves running: resume() still retried (gesture, poke, statechange)", async () => {
  const env = makeEnv({ sites: ON });
  env.body.append(blobMedia("video", "off"));
  await env.ctrl.start();
  env.storage.change({ sites: {} });
  assert.equal(env.ctrl.isEnabled(), false);
  const ctx = env.ctx();
  ctx.allowResume = false;
  const before = ctx.resumeCalls;
  ctx.state = "suspended";
  ctx.dispatch("statechange");
  assert.equal(ctx.resumeCalls, before + 1, "statechange retry while off");
  env.win.dispatch("pointerdown");
  assert.equal(ctx.resumeCalls, before + 2, "gesture listener kept while something is routed");
  env.runtime.deliver({ type: "gamma40:status?" });
  assert.equal(ctx.resumeCalls, before + 3, "popup poke");
  env.runtime.deliver({ type: "gamma40:set", settings: { depth: 0.3 } });
  assert.equal(ctx.resumeCalls, before + 4, "popup set");
});

test("gamma40:set from the popup triggers resume() (and nothing else does here)", async () => {
  const env = makeEnv({ sites: ON, ctxState: "suspended", allowResume: false });
  const el = blobMedia("audio", "r");
  env.body.append(el);
  await env.ctrl.start();
  const ctx = env.ctx();
  const before = ctx.resumeCalls;
  env.runtime.deliver({ type: "gamma40:set", settings: { depth: 0.55 } });
  assert.equal(ctx.resumeCalls, before + 1);
  ctx.allowResume = true;
  env.runtime.deliver({ type: "gamma40:set", settings: { mode: "full" } });
  await tick();
  assert.deepEqual(env.log.hooks, [el], "hooked once the poke made the context run");
});

test("element removed while pending is not hooked; re-added later it is", async () => {
  const env = makeEnv({ sites: ON, ctxState: "suspended", allowResume: false });
  const el = blobMedia("audio", "p");
  env.body.append(el);
  await env.ctrl.start();
  el.remove();
  const ctx = env.ctx();
  ctx.state = "running";
  ctx.dispatch("statechange");
  assert.equal(env.log.hooks.length, 0);
  add(env, el);
  assert.deepEqual(env.log.hooks, [el]);
});

// ------------------------------------------------------------------ skip rules

test("cross-origin without crossOrigin is skipped and never passed to createMediaElementSource", async () => {
  const env = makeEnv({ sites: ON });
  const x = media("audio", { currentSrc: "https://cdn.other.test/a.mp3", src: "https://cdn.other.test/a.mp3" });
  env.body.append(x);
  await env.ctrl.start();
  x.dispatch("loadstart");
  x.dispatch("loadedmetadata");
  env.ctrl.scan();
  await settle();
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.log.fetches.length, 0, "cross-origin URLs are not probed");
  assert.equal(env.ctrl.stateOf(x).state, "skipped");
  assert.equal(env.ctrl.stateOf(x).reason, "cross-origin");
  assert.equal(env.ctrl.getStatus().skipped["cross-origin"], 1);
});

test("blob:, data: and crossOrigin-attribute sources are hooked without a probe", async () => {
  const env = makeEnv({ sites: ON });
  const a = media("video", { currentSrc: "blob:https://site.test/abc" });
  const b = media("audio", { currentSrc: "data:audio/wav;base64,UklGRg==" });
  const c = media("audio", { currentSrc: "https://cdn.other.test/a.mp3", crossOrigin: "anonymous" });
  const d = media("audio", { currentSrc: ORIGIN + "/cors.mp3", crossOrigin: "" });
  env.body.append(a, b, c, d);
  await env.ctrl.start();
  assert.deepEqual(env.log.hooks, [a, b, c, d]);
  assert.equal(env.log.fetches.length, 0);
  assert.equal(env.ctrl.getStatus().processed, 4);
});

test("srcObject (live MediaStream) is skipped as live-stream", async () => {
  const env = makeEnv({ sites: ON });
  const s = media("video", { srcObject: { kind: "MediaStream" } });
  env.body.append(s);
  await env.ctrl.start();
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.ctrl.stateOf(s).reason, "live-stream");
});

test("element with no source yet waits; hooked on loadstart once it has a same-origin source", async () => {
  const env = makeEnv({ sites: ON });
  const el = media("audio");
  env.body.append(el);
  await env.ctrl.start();
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.ctrl.stateOf(el).state, "none");
  el.currentSrc = ORIGIN + "/later.mp3";
  el.dispatch("loadstart");
  await settle();
  assert.equal(env.log.fetches.length, 0, "not probed before the element's own response");
  el.readyState = 1;
  el.dispatch("loadedmetadata");
  await settle();
  assert.deepEqual(env.log.hooks, [el]);
});

test("createMediaElementSource throwing (page owns the element) -> in-use, nothing escapes", async () => {
  const env = makeEnv({ sites: ON });
  const owned = sameOrigin();
  owned.ownedByPage = true;
  const fine = sameOrigin("video");
  env.body.append(owned, fine);
  await assert.doesNotReject(env.ctrl.start());
  await settle();
  assert.equal(env.ctrl.stateOf(owned).reason, "in-use");
  assert.equal(env.ctrl.stateOf(fine).state, "hooked");
  assert.equal(env.log.builds.length, 1);
  owned.dispatch("loadstart");
  env.ctrl.scan();
  assert.equal(env.log.hooks.filter((e) => e === owned).length, 1);
  const s = env.ctrl.getStatus();
  assert.equal(s.skipped["in-use"], 1);
  assert.equal(s.processed, 1);
  assert.ok(env.ctrl.errors().some((e) => e.where === "createMediaElementSource"));
});

test("skipped cross-origin element later given a blob source gets hooked", async () => {
  const env = makeEnv({ sites: ON });
  const el = media("video", { currentSrc: "https://cdn.other.test/v.mp4" });
  env.body.append(el);
  await env.ctrl.start();
  assert.equal(env.ctrl.stateOf(el).reason, "cross-origin");
  el.currentSrc = "blob:https://site.test/mse-1";
  el.dispatch("loadstart");
  assert.deepEqual(env.log.hooks, [el]);
  assert.equal(env.ctrl.getStatus().skipped["cross-origin"], 0);
});

test("hooked element that switches to a cross-origin source is counted separately (cannot unhook)", async () => {
  const env = makeEnv({ sites: ON });
  const el = sameOrigin();
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  el.currentSrc = "https://cdn.other.test/next.mp3";
  el.dispatch("loadstart");
  assert.equal(env.ctrl.stateOf(el).state, "hooked");
  assert.equal(env.ctrl.stateOf(el).switched, true);
  let s = env.ctrl.getStatus();
  assert.equal(s.processed, 0);
  assert.equal(s.skipped["switched-cross-origin"], 1);
  assert.match(C.statusText(C.aggregateStatus([s])).text, /switched to cross-origin/);
  el.currentSrc = ORIGIN + "/again.mp3";
  el.dispatch("loadstart");
  await settle();
  s = env.ctrl.getStatus();
  assert.equal(s.processed, 1);
  assert.equal(env.log.hooks.length, 1);
  assert.deepEqual(env.log.forbidden, []);
});

// ------------------------------------------------------------------ redirect probe (item 1)

test("same-origin URL that redirects cross-origin: probe rejects -> skipped cross-origin, never hooked", async () => {
  const env = makeEnv({ sites: ON, fetchBehaviour: [[ORIGIN + "/redir/x.wav", "redirect"]] });
  const el = sameOrigin("audio", "redir/x.wav");
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.ctrl.stateOf(el).state, "skipped");
  assert.equal(env.ctrl.stateOf(el).reason, "cross-origin");
  assert.equal(C.statusText(C.aggregateStatus([env.ctrl.getStatus()])).text, "Can't process this player (cross-origin media)");
  // cached: a second element with the same URL is skipped without another request
  add(env, sameOrigin("video", "redir/x.wav"));
  assert.equal(env.log.fetches.length, 1);
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.log.contexts.length, 0, "no context needed");
});

test("hooked element whose new same-origin source redirects cross-origin is flagged switched", async () => {
  const env = makeEnv({ sites: ON, fetchBehaviour: [[ORIGIN + "/redir/y.wav", "redirect"]] });
  const el = sameOrigin();
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  el.currentSrc = ORIGIN + "/redir/y.wav";
  el.dispatch("loadstart");
  await settle();
  assert.equal(env.ctrl.stateOf(el).switched, true);
  assert.equal(env.ctrl.getStatus().skipped["switched-cross-origin"], 1);
});

test("probe in flight: never hooked meanwhile; status says checking, not processing; many elements share one probe", async () => {
  const url = ORIGIN + "/slow.mp3";
  const env = makeEnv({ sites: ON, fetchBehaviour: [[url, "defer"]] });
  const a = sameOrigin("audio", "slow.mp3");
  const b = sameOrigin("video", "slow.mp3");
  env.body.append(a, b);
  await env.ctrl.start();
  await settle();
  env.ctrl.scan();
  a.dispatch("loadstart");
  assert.equal(env.log.fetches.length, 1, "one probe for a shared URL");
  assert.equal(env.log.hooks.length, 0);
  const s = env.ctrl.getStatus();
  assert.equal(s.checking, 2);
  assert.equal(s.processed, 0);
  assert.equal(C.statusText(C.aggregateStatus([s])).text, "Checking where the player's media comes from");
  env.deferred[0].resolve({ status: 206, body: { cancel: () => Promise.resolve() } });
  await settle();
  assert.deepEqual(env.log.hooks, [a, b]);
  assert.equal(env.ctrl.sizes().probeWaiters, 0);
  assert.equal(env.ctrl.sizes().probeInflight, 0);
});

test("probe resolves with any status (404/416) -> ok; body is cancelled, not downloaded", async () => {
  const url = ORIGIN + "/odd.mp3";
  const env = makeEnv({ sites: ON, fetchBehaviour: [[url, "defer"]] });
  const el = sameOrigin("audio", "odd.mp3");
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  let cancelled = false;
  env.deferred[0].resolve({ status: 416, body: { cancel: () => ((cancelled = true), Promise.resolve()) } });
  await settle();
  assert.equal(cancelled, true);
  assert.deepEqual(env.log.hooks, [el]);
});

test("page changes src mid-probe: the old result is not applied to the new URL", async () => {
  const env = makeEnv({
    sites: ON,
    fetchBehaviour: [
      [ORIGIN + "/first.mp3", "defer"],
      [ORIGIN + "/second.mp3", "redirect"],
    ],
  });
  const el = sameOrigin("audio", "first.mp3");
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  el.currentSrc = ORIGIN + "/second.mp3";
  el.src = el.currentSrc;
  el.dispatch("loadstart");
  await settle();
  assert.equal(env.ctrl.stateOf(el).reason, "cross-origin");
  env.deferred[0].resolve({ status: 200, body: null }); // first URL is fine, but no longer current
  await settle();
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.ctrl.stateOf(el).reason, "cross-origin");
});

test("element removed or site turned off mid-probe: not hooked when the probe resolves", async () => {
  const env = makeEnv({ sites: ON, fetchBehaviour: [[ORIGIN + "/r.mp3", "defer"], [ORIGIN + "/o.mp3", "defer"]] });
  const r = sameOrigin("audio", "r.mp3");
  env.body.append(r);
  await env.ctrl.start();
  await settle();
  removeEl(env, r);
  env.deferred[0].resolve({ status: 200 });
  await settle();
  assert.equal(env.log.hooks.length, 0, "removed element not hooked");
  const o = sameOrigin("audio", "o.mp3");
  add(env, o);
  env.storage.change({ sites: {} });
  env.deferred[1].resolve({ status: 200 });
  await settle();
  assert.equal(env.log.hooks.length, 0, "site off: not hooked");
  assert.equal(env.ctrl.stateOf(o).state, "none");
  assert.equal(env.ctrl.sizes().probeWaiters, 0, "no element kept by the probe bookkeeping");
});

test("extension context dies mid-probe: nothing hooked, nothing thrown", async () => {
  const env = makeEnv({ sites: ON, fetchBehaviour: [[ORIGIN + "/d.mp3", "defer"]] });
  const el = sameOrigin("audio", "d.mp3");
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  env.runtime.id = undefined;
  env.win.dispatch("pointerdown"); // notices the dead context
  assert.equal(env.ctrl.isInert(), true);
  env.deferred[0].resolve({ status: 200 });
  await settle();
  assert.equal(env.log.hooks.length, 0);
});

test("probe response: body cancelled and our request aborted right away (nothing downloaded)", async () => {
  const url = ORIGIN + "/body.mp3";
  const env = makeEnv({ sites: ON, fetchBehaviour: [[url, "defer"]] });
  env.body.append(sameOrigin("audio", "body.mp3"));
  await env.ctrl.start();
  await settle();
  let cancelled = false;
  env.deferred[0].resolve({ status: 206, body: { cancel: () => ((cancelled = true), Promise.resolve()) } });
  await settle();
  assert.equal(cancelled, true);
  assert.equal(env.log.fetches[0].init.signal.aborted, true, "our probe connection is closed");
});

test("probe timeout: stays un-hooked, then re-checked at the retry time with no external trigger", async () => {
  const url = ORIGIN + "/hang.mp3";
  const env = makeEnv({ sites: ON, fetchBehaviour: [[url, "hang"]] });
  const el = sameOrigin("audio", "hang.mp3");
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  assert.ok(env.timerDelays().includes(4000), "4 s probe timeout armed");
  env.runDue(); // probe timeout fires (and aborts our fetch)
  await settle();
  assert.equal(env.log.hooks.length, 0, "fail safe: not hooked");
  assert.equal(env.ctrl.stateOf(el).state, "checking");
  assert.equal(env.log.fetches[0].init.signal.aborted, true);
  assert.equal(env.ctrl.sizes().probeRetryTimers, 1, "one retry scheduled");
  assert.ok(env.timerDelays().includes(5000), "retry at the back-off time");
  el.dispatch("loadstart"); // an evaluation during the back-off does not probe early
  assert.equal(env.log.fetches.length, 1);
  env.fetchBehaviour.set(url, "ok");
  env.runDue(); // the retry timer itself, nothing else
  await settle();
  assert.equal(env.log.fetches.length, 2, "re-probed by the timer");
  assert.deepEqual(env.log.hooks, [el]);
  assert.equal(env.ctrl.sizes().probeRetryTimers, 0);
  assert.equal(env.ctrl.sizes().probeWaiters, 0);
});

test("a permanently hanging URL: retries are bounded and it settles as 'unverified' (left alone)", async () => {
  const url = ORIGIN + "/forever.mp3";
  const env = makeEnv({ sites: ON, fetchBehaviour: [[url, "hang"]] });
  const el = sameOrigin("audio", "forever.mp3");
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  for (let i = 0; i < 30; i++) {
    env.runDue();
    await settle();
  }
  assert.equal(env.log.fetches.length, 3, "three attempts, then stop");
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.log.contexts.length, 0);
  assert.deepEqual(env.ctrl.stateOf(el).state, "skipped");
  assert.equal(env.ctrl.stateOf(el).reason, "unverified");
  assert.equal(env.pendingTimers(), 0, "no timers left running");
  const st = env.ctrl.getStatus();
  assert.equal(st.checking, 0);
  assert.equal(st.skipped.unverified, 1);
  assert.equal(C.statusText(C.aggregateStatus([st])).text, "Can't process this player (its media source could not be checked)");
  // other elements with the same URL get the cached answer without new requests
  add(env, sameOrigin("video", "forever.mp3"));
  await settle();
  assert.equal(env.log.fetches.length, 3);
  const sizes = env.ctrl.sizes();
  assert.equal(sizes.probeWaiters + sizes.probeInflight + sizes.probeRetryTimers, 0);
});

test("probe retry timer is cleared when the site is turned off; re-enabling re-arms it", async () => {
  const url = ORIGIN + "/off.mp3";
  const env = makeEnv({ sites: ON, fetchBehaviour: [[url, "hang"]] });
  const el = sameOrigin("audio", "off.mp3");
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  env.runDue(); // timeout
  await settle();
  assert.equal(env.ctrl.sizes().probeRetryTimers, 1);
  env.storage.change({ sites: {} });
  assert.equal(env.ctrl.sizes().probeRetryTimers, 0, "timer cleared");
  assert.equal(env.ctrl.sizes().probeWaiters, 0, "element released");
  assert.equal(env.ctrl.stateOf(el).state, "none");
  env.flushTimers();
  await settle();
  assert.equal(env.log.fetches.length, 1, "no probe while off");
  env.storage.change({ sites: ON }); // still inside the back-off window
  assert.equal(env.ctrl.sizes().probeRetryTimers, 1, "re-armed, so it is not stuck in 'checking'");
  env.fetchBehaviour.set(url, "ok");
  env.runDue();
  await settle();
  assert.deepEqual(env.log.hooks, [el]);
});

test("probe retry timer is cleared when the controller goes inert", async () => {
  const url = ORIGIN + "/inert.mp3";
  const env = makeEnv({ sites: ON, fetchBehaviour: [[url, "hang"]] });
  env.body.append(sameOrigin("audio", "inert.mp3"));
  await env.ctrl.start();
  await settle();
  env.runDue();
  await settle();
  assert.equal(env.ctrl.sizes().probeRetryTimers, 1);
  env.runtime.id = undefined;
  env.win.dispatch("pointerdown");
  assert.equal(env.ctrl.isInert(), true);
  assert.equal(env.ctrl.sizes().probeRetryTimers, 0);
  env.flushTimers();
  await settle();
  assert.equal(env.log.fetches.length, 1);
  assert.equal(env.log.hooks.length, 0);
});

test("no fetch available: same-origin http(s) media is never hooked", async () => {
  const env = makeEnv({ sites: ON, noFetch: true });
  const el = sameOrigin();
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.ctrl.stateOf(el).state, "checking");
});

// ------------------------------------------------------------------ probe waits for the element's own response

test("readyState below 1: no probe request, counted as checking, not hooked", async () => {
  const env = makeEnv({ sites: ON });
  const el = sameOrigin("audio", "wait.mp3", 0);
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  env.ctrl.scan();
  el.dispatch("loadstart");
  await settle();
  assert.equal(env.log.fetches.length, 0, "no request may compete with the element's own");
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.ctrl.stateOf(el).state, "checking");
  const st = env.ctrl.getStatus();
  assert.equal(st.checking, 1);
  assert.equal(st.processed, 0);
  assert.equal(C.statusText(C.aggregateStatus([st])).text, "Checking where the player's media comes from");
  assert.equal(env.ctrl.sizes().probeWaiters, 0);
});

test("loadedmetadata (readyState 1) starts exactly one probe; ok -> hooked", async () => {
  const env = makeEnv({ sites: ON });
  const el = sameOrigin("audio", "meta.mp3", 0);
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  assert.equal(env.log.fetches.length, 0);
  el.readyState = 1;
  el.dispatch("loadedmetadata");
  el.readyState = 2;
  el.dispatch("loadedmetadata"); // a repeat while in flight joins the same probe
  await settle();
  assert.equal(env.log.fetches.length, 1);
  assert.equal(env.log.fetches[0].url, ORIGIN + "/meta.mp3");
  assert.deepEqual(env.log.hooks, [el]);
});

test("element already at readyState >= 1 when first seen is probed immediately", async () => {
  for (const rs of [1, 2, 4]) {
    const env = makeEnv({ sites: ON });
    const el = sameOrigin("audio", "ready" + rs + ".mp3", rs);
    env.body.append(el);
    await env.ctrl.start();
    await settle();
    assert.equal(env.log.fetches.length, 1, "readyState " + rs);
    assert.deepEqual(env.log.hooks, [el]);
  }
});

test("cached ok result + element below readyState 1: hooked at once, no request", async () => {
  const env = makeEnv({ sites: ON });
  const first = sameOrigin("audio", "cached.mp3", 4);
  env.body.append(first);
  await env.ctrl.start();
  await settle();
  assert.equal(env.log.fetches.length, 1);
  const fresh = sameOrigin("video", "cached.mp3", 0);
  add(env, fresh);
  assert.deepEqual(env.log.hooks, [first, fresh], "hooked synchronously from the cache");
  assert.equal(env.log.fetches.length, 1, "no new request");
  // a cached cross-origin answer is also applied regardless of readyState
  env.fetchBehaviour.set(ORIGIN + "/bad.mp3", "redirect");
  add(env, sameOrigin("audio", "bad.mp3", 4));
  await settle();
  const late = sameOrigin("audio", "bad.mp3", 0);
  add(env, late);
  assert.equal(env.ctrl.stateOf(late).reason, "cross-origin");
  assert.equal(env.log.fetches.length, 2);
});

test("source change before readyState 1: old URL never probed, new URL probed only at readyState 1", async () => {
  const env = makeEnv({ sites: ON });
  const el = sameOrigin("audio", "old.mp3", 0);
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  el.currentSrc = ORIGIN + "/new.mp3";
  el.src = el.currentSrc;
  el.readyState = 0; // a new load resets readyState
  el.dispatch("emptied");
  el.dispatch("loadstart");
  await settle();
  assert.equal(env.log.fetches.length, 0);
  el.readyState = 1;
  el.dispatch("loadedmetadata");
  await settle();
  assert.deepEqual(env.log.fetches.map((f) => f.url), [ORIGIN + "/new.mp3"], "old URL never requested");
  assert.deepEqual(env.log.hooks, [el]);
  // a later new load on the same (hooked) element waits again before its switch check
  el.currentSrc = ORIGIN + "/third.mp3";
  el.readyState = 0;
  el.dispatch("loadstart");
  await settle();
  assert.equal(env.log.fetches.length, 1, "switch check also waits for readyState 1");
  el.readyState = 1;
  el.dispatch("loadedmetadata");
  await settle();
  assert.deepEqual(env.log.fetches.map((f) => f.url), [ORIGIN + "/new.mp3", ORIGIN + "/third.mp3"]);
});

test("element removed while waiting for readyState 1: nothing leaks, no request ever made", async () => {
  const env = makeEnv({ sites: ON });
  await env.ctrl.start();
  await settle();
  const baseline = env.ctrl.sizes();
  for (let i = 0; i < 50; i++) {
    const el = sameOrigin("audio", "gone" + i + ".mp3", 0);
    add(env, el);
    removeEl(env, el);
    el.readyState = 1;
    el.dispatch("loadedmetadata"); // even a late event on a detached element must not probe
  }
  env.flushTimers(); // delayed sweep
  await settle();
  assert.equal(env.log.fetches.length, 0);
  assert.deepEqual(env.ctrl.sizes(), baseline);
});

test("site turned off while waiting for readyState 1: no request afterwards, no timers left", async () => {
  const env = makeEnv({ sites: ON });
  const el = sameOrigin("audio", "offwait.mp3", 0);
  env.body.append(el);
  await env.ctrl.start();
  await settle();
  env.storage.change({ sites: {} });
  env.flushTimers();
  el.readyState = 1;
  el.dispatch("loadedmetadata");
  await settle();
  assert.equal(env.log.fetches.length, 0);
  assert.equal(env.ctrl.stateOf(el).state, "none", "no longer waiting");
  assert.equal(env.pendingTimers(), 0);
  assert.equal(env.intervalCount(), 0);
  assert.equal(env.win.totalListeners(), 0, "no window listeners while off and nothing routed");
  const sz = env.ctrl.sizes();
  assert.equal(sz.probeWaiters + sz.probeInflight + sz.probeRetryTimers + sz.pending, 0);
});

// ------------------------------------------------------------------ crossOrigin snapshot (item 2)

test("crossOrigin attribute added after a no-CORS load: still skipped until a new load starts with it", async () => {
  const env = makeEnv({ sites: ON });
  const el = media("audio", { currentSrc: "https://cdn.other.test/a.mp3", src: "https://cdn.other.test/a.mp3" });
  env.body.append(el);
  await env.ctrl.start();
  assert.equal(env.ctrl.stateOf(el).reason, "cross-origin");
  el.crossOrigin = "anonymous"; // attribute added, no new load
  env.ctrl.scan();
  add(env, el);
  el.dispatch("loadedmetadata");
  assert.equal(env.log.hooks.length, 0, "the current resource was fetched without CORS");
  assert.equal(env.ctrl.stateOf(el).cors, null);
  el.dispatch("loadstart"); // new load uses the attribute as it is now
  assert.deepEqual(env.log.hooks, [el]);
});

test("crossOrigin snapshot is also taken on loadstart while the site is off", async () => {
  const env = makeEnv({ sites: ON });
  const el = media("audio", { currentSrc: "https://cdn.other.test/a.mp3", crossOrigin: "anonymous" });
  env.body.append(el);
  env.ctrl; // first seen with the attribute -> CORS load -> hooked
  await env.ctrl.start();
  assert.deepEqual(env.log.hooks, [el]);
  const x = media("audio", { currentSrc: "https://cdn.other.test/b.mp3" });
  add(env, x);
  env.storage.change({ sites: {} });
  x.crossOrigin = "anonymous";
  x.dispatch("loadstart"); // new load (with CORS) while off
  env.storage.change({ sites: ON });
  assert.deepEqual(env.log.hooks, [el, x]);
});

// ------------------------------------------------------------------ discovery

test("MutationObserver: nested added <video> is hooked; removed elements stop counting", async () => {
  const env = await started({ sites: ON });
  const mo = env.mo();
  assert.equal(mo.targets[0].target, env.doc);
  assert.deepEqual(mo.targets[0].init, { childList: true, subtree: true });
  const wrapper = new FakeNode("div");
  const inner = new FakeNode("section");
  const v = media("video", { currentSrc: "blob:https://site.test/1" });
  inner.append(v);
  wrapper.append(inner);
  env.body.append(wrapper);
  mo.fire([{ addedNodes: [{ nodeType: 3 }, wrapper], removedNodes: [] }]);
  assert.deepEqual(env.log.hooks, [v]);
  assert.equal(env.ctrl.getStatus().processed, 1);
  wrapper.remove();
  mo.fire([{ addedNodes: [], removedNodes: [wrapper] }]);
  assert.equal(env.ctrl.getStatus().processed, 0);
  const v2 = media("video", { currentSrc: "blob:https://site.test/2" });
  add(env, v2);
  assert.deepEqual(env.log.hooks, [v, v2]);
  assert.equal(env.ctrl.getStatus().processed, 1);
  assert.deepEqual(env.log.forbidden, []);
});

test("open shadow roots: media inside is found and the root is observed", async () => {
  const env = makeEnv({ sites: ON });
  const host = new FakeNode("x-player");
  const shadow = new FakeNode("#shadow-root");
  shadow.nodeType = 11;
  const v = media("video", { currentSrc: "blob:https://site.test/s" });
  shadow.append(v);
  host.shadowRoot = shadow;
  env.body.append(host);
  setConnected(host, true);
  await env.ctrl.start();
  assert.deepEqual(env.log.hooks, [v]);
  assert.ok(env.mo().targets.some((t) => t.target === shadow), "shadow root observed");
  const host2 = new FakeNode("x-player");
  const shadow2 = new FakeNode("#shadow-root");
  shadow2.nodeType = 11;
  const a = blobMedia("audio", "s2");
  shadow2.append(a);
  host2.shadowRoot = shadow2;
  env.body.append(host2);
  env.mo().fire([{ addedNodes: [host2], removedNodes: [] }]);
  assert.deepEqual(env.log.hooks, [v, a]);
});

// ------------------------------------------------------------------ pruning (item 4)

test("300 swap cycles: graphs, update calls and internal collections stay bounded", async () => {
  const env = await started({ sites: ON });
  for (let i = 0; i < 300; i++) {
    const v = blobMedia("video", "swap-" + i);
    add(env, v);
    v.paused = false; // plays
    removeEl(env, v);
    v.paused = true; // removal pauses it (asynchronously in a browser)
    env.flushTimers(); // the delayed sweep
  }
  const keep = blobMedia("video", "keep");
  add(env, keep);
  assert.equal(env.log.hooks.length, 301);
  assert.equal(env.log.destroys.length, 300);
  assert.deepEqual(env.ctrl.sizes(), {
    live: 1,
    pending: 0,
    graphs: 1,
    directs: 0,
    probeCache: 0,
    probeInflight: 0,
    probeWaiters: 0,
    probeRetryTimers: 0,
  });
  env.log.updates.length = 0;
  env.storage.change({ depth: 0.9 });
  assert.equal(env.log.updates.length, 1, "one updateGraph per settings change");
  assert.equal(env.ctrl.getStatus().processed, 1);
  assert.deepEqual(env.log.forbidden, []);
});

test("pruned then re-attached: one createMediaElementSource ever, fresh buildGraph from the saved source", async () => {
  const env = await started({ sites: ON });
  const v = blobMedia("video", "re");
  add(env, v);
  const firstSource = env.log.builds[0].source;
  removeEl(env, v);
  env.flushTimers();
  assert.equal(env.ctrl.stateOf(v).state, "pruned");
  assert.equal(env.log.destroys.length, 1);
  assert.equal(env.ctrl.sizes().graphs, 0);
  add(env, v);
  assert.equal(env.log.hooks.length, 1, "createMediaElementSource called once in total");
  assert.equal(env.log.builds.length, 2);
  assert.equal(env.log.builds[1].source, firstSource);
  assert.equal(env.log.builds[1].params.depth, 0, "rebuilt at depth 0 ...");
  assert.deepEqual(env.log.updates.at(-1).params, { enabled: true, depth: 0.4, mode: "band" }, "... then ramped");
  assert.equal(env.ctrl.stateOf(v).state, "hooked");
  assert.deepEqual(env.log.forbidden, []);
});

test("pruned then play while detached: rebuilt synchronously inside the play event", async () => {
  const env = await started({ sites: ON });
  const v = blobMedia("audio", "pd");
  add(env, v);
  removeEl(env, v);
  env.flushTimers();
  assert.equal(env.ctrl.stateOf(v).state, "pruned");
  assert.equal(env.log.builds[0].source.connected.length, 0, "source feeds nothing while pruned");
  v.paused = false;
  v.dispatch("play");
  // no await: the rebuild happened inside the event handler
  assert.equal(env.log.builds.length, 2);
  assert.deepEqual(env.log.builds[1].source.connected, ["graph"]);
  assert.equal(env.ctrl.stateOf(v).state, "hooked");
  assert.equal(env.ctrl.getStatus().processed, 1, "a detached element that plays is counted");
  // still detached and playing: a sweep must not prune it again
  env.ctrl.sweep();
  assert.equal(env.ctrl.stateOf(v).state, "hooked");
});

test("`playing` also restores a pruned element", async () => {
  const env = await started({ sites: ON });
  const v = blobMedia("audio", "pl");
  add(env, v);
  removeEl(env, v);
  env.flushTimers();
  v.dispatch("playing");
  assert.equal(env.ctrl.stateOf(v).state, "hooked");
});

test("detached but still playing: not pruned; pruned after it pauses", async () => {
  const env = await started({ sites: ON });
  const v = blobMedia("video", "dp");
  add(env, v);
  v.paused = false;
  removeEl(env, v);
  env.flushTimers();
  env.heartbeat();
  assert.equal(env.ctrl.stateOf(v).state, "hooked");
  assert.equal(env.log.destroys.length, 0);
  assert.equal(env.ctrl.getStatus().processed, 1);
  env.storage.change({ depth: 0.2 });
  assert.equal(env.log.updates.at(-1).params.depth, 0.2, "still updated while detached and playing");
  v.paused = true;
  v.dispatch("pause");
  env.flushTimers();
  assert.equal(env.ctrl.stateOf(v).state, "pruned");
  assert.equal(env.log.destroys.length, 1);
});

test("prune decision re-checks state at prune time (paused at removal, playing again by the sweep)", async () => {
  const env = await started({ sites: ON });
  const v = blobMedia("video", "rc");
  add(env, v);
  removeEl(env, v); // paused (default) when removed
  v.paused = false; // ...but playing by the time the sweep runs
  env.flushTimers();
  assert.equal(env.ctrl.stateOf(v).state, "hooked");
  // re-attached before the sweep: not pruned either
  const w = blobMedia("video", "rc2");
  add(env, w);
  removeEl(env, w);
  env.body.append(w);
  env.flushTimers();
  assert.equal(env.ctrl.stateOf(w).state, "hooked");
  assert.equal(env.log.destroys.length, 0);
  // ended counts as idle
  v.ended = true;
  env.heartbeat();
  assert.equal(env.ctrl.stateOf(v).state, "pruned");
});

test("context not running at restore: direct connection first, upgraded to a graph when it runs", async () => {
  const env = await started({ sites: ON });
  const v = blobMedia("audio", "cs");
  add(env, v);
  removeEl(env, v);
  env.flushTimers();
  const ctx = env.ctx();
  const src = env.log.builds[0].source;
  ctx.allowResume = false;
  ctx.state = "suspended";
  const before = ctx.resumeCalls;
  v.dispatch("play");
  assert.deepEqual(src.connected, [ctx.destination], "audible unmodulated via a direct connection");
  assert.equal(env.ctrl.stateOf(v).direct, true);
  assert.ok(ctx.resumeCalls > before, "resume() requested");
  assert.equal(env.log.builds.length, 1, "no graph built while suspended");
  ctx.state = "running";
  ctx.dispatch("statechange");
  assert.equal(env.log.builds.length, 2);
  assert.deepEqual(src.connected, ["graph"], "direct path removed (targeted), graph in place");
  assert.equal(env.log.targeted.length, 1);
  assert.equal(env.log.targeted[0].target, ctx.destination);
  assert.equal(env.ctrl.stateOf(v).direct, false);
  assert.equal(env.ctrl.sizes().directs, 0);
  assert.deepEqual(env.log.forbidden, []);
});

test("rebuild throwing at restore: falls back to the direct connection", async () => {
  const env = await started({ sites: ON });
  const v = blobMedia("audio", "bt");
  add(env, v);
  removeEl(env, v);
  env.flushTimers();
  env.graph.buildThrowsNow = true;
  assert.doesNotThrow(() => v.dispatch("play"));
  const src = env.log.builds[0].source;
  assert.deepEqual(src.connected, [env.ctx().destination]);
  assert.equal(env.ctrl.stateOf(v).direct, true);
});

test("destroyGraph throwing: no exception escapes and play still restores", async () => {
  const env = await started({ sites: ON, destroyThrows: true });
  const v = blobMedia("audio", "dt");
  add(env, v);
  removeEl(env, v);
  assert.doesNotThrow(() => env.flushTimers());
  assert.equal(env.ctrl.stateOf(v).state, "pruned");
  assert.ok(env.ctrl.errors().some((e) => e.where === "destroyGraph"));
  v.dispatch("play");
  assert.equal(env.ctrl.stateOf(v).state, "hooked");
});

test("no destroyGraph in the graph API: nothing is ever pruned", async () => {
  const env = await started({ sites: ON, noDestroy: true });
  const v = blobMedia("audio", "nd");
  add(env, v);
  removeEl(env, v);
  env.flushTimers();
  assert.equal(env.ctrl.stateOf(v).state, "hooked");
});

test("pruned element still restored on play after the site was turned off (at depth 0)", async () => {
  const env = await started({ sites: ON });
  const v = blobMedia("audio", "po");
  add(env, v);
  removeEl(env, v);
  env.flushTimers();
  env.storage.change({ sites: {} });
  v.dispatch("play");
  assert.equal(env.ctrl.stateOf(v).state, "hooked");
  assert.equal(env.log.updates.at(-1).params.enabled, false, "rebuilt graph stays at depth 0 when off");
});

// ------------------------------------------------------------------ settings changes

test("disable: updateGraph(enabled:false) on every graph; nothing disconnected, suspended or closed", async () => {
  const env = makeEnv({ sites: ON });
  const a = sameOrigin();
  const b = media("video", { currentSrc: "blob:https://site.test/x" });
  env.body.append(a, b);
  await env.ctrl.start();
  await settle();
  const graphsBuilt = env.log.builds.map((x) => x.graph);
  env.log.updates.length = 0;
  env.storage.change({ sites: {} });
  assert.equal(env.ctrl.isEnabled(), false);
  assert.equal(env.log.updates.length, 2);
  for (const g of graphsBuilt) {
    const u = env.log.updates.find((x) => x.graph === g);
    assert.ok(u, "graph updated");
    assert.equal(u.params.enabled, false);
  }
  assert.deepEqual(env.log.forbidden, []);
  assert.equal(env.log.targeted.length, 0);
  assert.equal(env.log.destroys.length, 0);
  assert.equal(env.ctx().state, "running", "context kept");
  assert.ok(env.mo().disconnected, "DOM observer stopped (no audio node touched)");
  env.log.updates.length = 0;
  env.storage.change({ sites: ON });
  assert.equal(env.log.contexts.length, 1);
  assert.equal(env.log.hooks.length, 2);
  assert.equal(env.log.updates.filter((u) => u.params.enabled === true).length, 2);
});

test("disable while elements are queued: they are dropped, never hooked later", async () => {
  const env = makeEnv({ sites: ON, ctxState: "suspended", allowResume: false });
  const el = blobMedia("audio", "q");
  env.body.append(el);
  await env.ctrl.start();
  env.storage.change({ sites: {} });
  const ctx = env.ctx();
  ctx.state = "running";
  ctx.dispatch("statechange");
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.win.listenerCount("pointerdown"), 0, "no gesture listeners when nothing is routed");
});

test("depth/mode change via storage.onChanged -> updateGraph with new params", async () => {
  const env = makeEnv({ sites: ON });
  env.body.append(blobMedia("audio", "dm"));
  await env.ctrl.start();
  env.log.updates.length = 0;
  env.storage.change({ depth: 0.75 });
  assert.deepEqual(env.log.updates.at(-1).params, { enabled: true, depth: 0.75, mode: "band" });
  env.storage.change({ mode: "full" });
  assert.deepEqual(env.log.updates.at(-1).params, { enabled: true, depth: 0.75, mode: "full" });
  env.storage.change({ mode: "garbage" });
  assert.deepEqual(env.log.updates.at(-1).params, { enabled: true, depth: 0.75, mode: "band" });
  const n = env.log.updates.length;
  env.storage.change({ unrelated: 1 });
  assert.equal(env.log.updates.length, n, "unrelated keys ignored");
  assert.deepEqual(env.log.forbidden, []);
});

test("live gamma40:set message path (popup slider drag, toggle)", async () => {
  const env = makeEnv({ sites: {} });
  const el = blobMedia("audio", "live");
  env.body.append(el);
  await env.ctrl.start();
  assert.equal(env.log.contexts.length, 0);
  const r = env.runtime.deliver({ type: "gamma40:set", settings: { sites: { "site.test": true } } });
  assert.equal(r, undefined, "listener never keeps the channel open");
  assert.equal(env.ctrl.isEnabled(), true);
  assert.deepEqual(env.log.hooks, [el]);
  env.runtime.deliver({ type: "gamma40:set", settings: { depth: 0.9 } });
  assert.deepEqual(env.log.updates.at(-1).params, { enabled: true, depth: 0.9, mode: "band" });
  env.runtime.deliver({ type: "gamma40:set", settings: { depth: "loud", mode: "full" } });
  assert.deepEqual(env.log.updates.at(-1).params, { enabled: true, depth: 0.9, mode: "full" });
  env.runtime.deliver({ type: "gamma40:set", settings: null });
  env.runtime.deliver({ type: "gamma40:set" });
  env.runtime.deliver(null);
  env.runtime.deliver("gamma40:set");
  env.runtime.deliver({ type: "gamma40:set", settings: { depth: 0.1 } }, { id: "x", tab: { id: 3 } });
  assert.equal(env.ctrl.getSettings().depth, 0.9);
  env.runtime.deliver({ type: "gamma40:set", settings: { sites: { "site.test": false } } });
  assert.equal(env.ctrl.isEnabled(), false);
  assert.equal(env.log.updates.at(-1).params.enabled, false);
  assert.deepEqual(env.log.forbidden, []);
});

// ------------------------------------------------------------------ status messages

test("status message contents in each state; separate message per query; push debounced", async () => {
  const env = makeEnv({ sites: {} });
  await env.ctrl.start();
  env.runtime.deliver({ type: "gamma40:status?" });
  assert.deepEqual(env.log.sent.at(-1), {
    type: "gamma40:status",
    siteKey: "site.test",
    top: true,
    enabled: false,
    contextState: "none",
    processed: 0,
    pending: 0,
    checking: 0,
    skipped: { "cross-origin": 0, "live-stream": 0, "in-use": 0, "switched-cross-origin": 0, unverified: 0 },
    error: null,
  });

  const env2 = makeEnv({ sites: ON, ctxState: "suspended", allowResume: false });
  const p = sameOrigin();
  const x = media("audio", { currentSrc: "https://cdn.other.test/a.mp3" });
  const s = media("video", { srcObject: {} });
  env2.body.append(p, x, s);
  await env2.ctrl.start();
  await settle();
  assert.equal(env2.log.sent.length, 0, "nothing sent before the debounce fires");
  assert.ok(env2.pendingTimers() >= 1);
  env2.flushTimers();
  await settle();
  assert.equal(env2.log.sent.length, 1, "one debounced push");
  const m = env2.log.sent[0];
  assert.equal(m.enabled, true);
  assert.equal(m.contextState, "suspended");
  assert.equal(m.pending, 1);
  assert.equal(m.processed, 0);
  assert.equal(m.checking, 0);
  assert.equal(m.skipped["cross-origin"], 1);
  assert.equal(m.skipped["live-stream"], 1);
  assert.equal(C.statusText(C.aggregateStatus([m])).text, "Click anywhere on the page to start");

  env2.ctrl.scan();
  env2.flushTimers();
  assert.equal(env2.log.sent.length, 1);

  const ctx = env2.ctx();
  ctx.state = "running";
  ctx.dispatch("statechange");
  env2.flushTimers();
  assert.equal(env2.log.sent.length, 2);
  assert.equal(env2.log.sent[1].processed, 1);
  assert.equal(env2.log.sent[1].pending, 0);
  assert.equal(C.statusText(C.aggregateStatus([env2.log.sent[1]])).text, "Processing 1 media element(s)");

  env2.storage.change({ sites: {} });
  env2.flushTimers();
  assert.equal(env2.log.sent.length, 3);
  assert.equal(env2.log.sent[2].enabled, false);
  env2.ctrl.scan();
  env2.flushTimers();
  assert.equal(env2.log.sent.length, 3);
});

test("status in a nested frame reports top:false and the top site key", async () => {
  const env = await started({
    isTop: false,
    origin: "https://player.cdn.test",
    location: { href: "https://player.cdn.test/embed/1", ancestorOrigins: ["https://site.test"] },
    sites: ON,
  });
  assert.equal(env.ctrl.siteKey, "site.test");
  assert.equal(env.ctrl.isEnabled(), true);
  env.runtime.deliver({ type: "gamma40:status?" });
  const m = env.log.sent.at(-1);
  assert.equal(m.top, false);
  assert.equal(m.siteKey, "site.test");
  const el = media("audio", { currentSrc: "https://player.cdn.test/a.mp3", readyState: 4 });
  add(env, el);
  await settle();
  assert.equal(env.log.fetches.at(-1).url, "https://player.cdn.test/a.mp3", "probed against the frame's own origin");
  assert.deepEqual(env.log.hooks, [el]);
});

// ------------------------------------------------------------------ failure handling

test("buildGraph throwing after the element was routed -> plain pass-through, nothing thrown", async () => {
  const env = makeEnv({ sites: ON, buildThrows: true });
  const el = blobMedia("audio", "bf");
  env.body.append(el);
  await assert.doesNotReject(env.ctrl.start());
  assert.equal(env.log.hooks.length, 1);
  assert.equal(env.ctrl.stateOf(el).passthrough, true);
  assert.equal(env.ctrl.stateOf(el).direct, true);
  assert.equal(env.ctrl.getStatus().error, "graph");
});

test("updateGraph throwing is swallowed", async () => {
  const env = makeEnv({ sites: ON, updateThrows: true });
  env.body.append(blobMedia("audio", "ut"));
  await assert.doesNotReject(env.ctrl.start());
  assert.doesNotThrow(() => env.storage.change({ depth: 0.2 }));
  assert.doesNotThrow(() => env.storage.change({ sites: {} }));
  assert.ok(env.ctrl.errors().some((e) => e.where === "updateGraph"));
});

test("AudioContext constructor throwing: element left alone, status reports an error", async () => {
  const env = makeEnv({ sites: ON, ctxThrows: true });
  const el = blobMedia("audio", "ct");
  env.body.append(el);
  await assert.doesNotReject(env.ctrl.start());
  assert.equal(env.log.hooks.length, 0);
  const s = env.ctrl.getStatus();
  assert.equal(s.contextState, "error");
  assert.equal(C.statusText(C.aggregateStatus([s])).text, "Can't process audio on this page");
});

test("graph API missing: never creates a context or hooks anything", async () => {
  const env = makeEnv({ sites: ON, noGraph: true });
  env.body.append(blobMedia("audio", "ng"));
  await env.ctrl.start();
  assert.equal(env.log.contexts.length, 0);
  assert.equal(env.log.hooks.length, 0);
  assert.equal(env.ctrl.getStatus().error, "unavailable");
});

test("storage.get failing leaves the site off", async () => {
  const env = makeEnv({ sites: ON, storageGetThrows: true });
  env.body.append(sameOrigin());
  await assert.doesNotReject(env.ctrl.start());
  assert.equal(env.ctrl.isEnabled(), false);
  assert.equal(env.log.contexts.length, 0);
});

test("extension context invalidated: every graph ramps to depth 0, then inert; nothing torn down", async () => {
  const env = makeEnv({ sites: ON });
  const a = blobMedia("audio", "i1");
  const b = blobMedia("video", "i2");
  env.body.append(a, b);
  await env.ctrl.start();
  env.log.updates.length = 0;
  env.runtime.id = undefined;
  env.runtime.sendMessage = () => {
    throw new Error("Extension context invalidated.");
  };
  assert.doesNotThrow(() => env.win.dispatch("pointerdown"));
  assert.equal(env.ctrl.isInert(), true);
  assert.equal(env.log.updates.length, 2, "both graphs ramped");
  for (const u of env.log.updates) assert.equal(u.params.enabled, false);
  assert.ok(env.mo().disconnected);
  assert.equal(env.intervalCount(), 0, "heartbeat stopped");
  assert.doesNotThrow(() => env.storage.change({ sites: ON, depth: 1 }));
  assert.doesNotThrow(() => env.runtime.deliver({ type: "gamma40:status?" }));
  assert.equal(env.log.updates.length, 2, "settings no longer applied");
  assert.deepEqual(env.log.forbidden, [], "no suspend/close/disconnect");
  assert.equal(env.log.destroys.length, 0);
  // resume still works for the routed elements
  const ctx = env.ctx();
  ctx.allowResume = false;
  ctx.state = "suspended";
  const before = ctx.resumeCalls;
  ctx.dispatch("statechange");
  assert.equal(ctx.resumeCalls, before + 1);
});

test("heartbeat notices a disabled/removed extension on a quiet page and ramps to 0", async () => {
  const env = makeEnv({ sites: ON });
  env.body.append(blobMedia("audio", "hb"));
  await env.ctrl.start();
  assert.equal(env.intervalCount(), 1);
  env.log.updates.length = 0;
  env.runtime.id = undefined;
  env.heartbeat();
  assert.equal(env.ctrl.isInert(), true);
  assert.equal(env.log.updates.length, 1);
  assert.equal(env.log.updates[0].params.enabled, false);
});

test("sendMessage throwing while still alive is recorded, not thrown", async () => {
  const env = await started({ sites: {} });
  env.runtime.sendMessage = () => {
    throw new Error("Message length exceeded maximum allowed length.");
  };
  assert.doesNotThrow(() => env.runtime.deliver({ type: "gamma40:status?" }));
  assert.equal(env.ctrl.isInert(), false);
  assert.ok(env.ctrl.errors().some((e) => e.where === "sendMessage"));
});

test("start() when the runtime is already gone does nothing", async () => {
  const env = makeEnv({ sites: ON });
  env.runtime.id = undefined;
  env.body.append(sameOrigin());
  await env.ctrl.start();
  assert.equal(env.ctrl.isInert(), true);
  assert.equal(env.runtime.listenerCount(), 0);
  assert.equal(env.log.contexts.length, 0);
});

test("callChrome handles callback style, promise style, lastError and throws", async () => {
  const rt = { lastError: undefined };
  assert.equal(await C.callChrome(null, (a, cb) => cb(a + 1), [1], rt), 2);
  assert.equal(await C.callChrome(null, () => Promise.resolve(5), [], rt), 5);
  await assert.rejects(C.callChrome(null, () => Promise.reject(new Error("x")), [], rt), /x/);
  await assert.rejects(
    C.callChrome(
      null,
      (cb) => {
        rt.lastError = { message: "QUOTA_BYTES_PER_ITEM quota exceeded" };
        cb();
        rt.lastError = undefined;
      },
      [],
      rt
    ),
    /QUOTA/
  );
  await assert.rejects(C.callChrome(null, () => { throw new Error("sync"); }, [], rt), /sync/);
});
