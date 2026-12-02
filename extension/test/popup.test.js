// node --test extension/test/popup.test.js
// Drives Gamma40Popup.init with a fake `chrome` and a fake document (no jsdom).
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const P = require(path.join(__dirname, "..", "src", "popup.js"));
const C = require(path.join(__dirname, "..", "src", "controller.js"));

function fakeEl(id, props) {
  const el = {
    id,
    checked: false,
    value: "",
    disabled: false,
    hidden: false,
    textContent: "",
    attrs: {},
    listeners: {},
    addEventListener(type, fn) {
      (this.listeners[type] = this.listeners[type] || []).push(fn);
    },
    setAttribute(k, v) {
      this.attrs[k] = String(v);
    },
    fire(type) {
      for (const fn of this.listeners[type] || []) fn({ type, target: this, currentTarget: this });
    },
  };
  return Object.assign(el, props || {});
}

function fakeDoc() {
  const els = {
    host: fakeEl("host"),
    enabled: fakeEl("enabled"),
    depth: fakeEl("depth", { value: "40" }),
    "depth-value": fakeEl("depth-value"),
    "mode-full": fakeEl("mode-full", { value: "full" }),
    "mode-band": fakeEl("mode-band", { value: "band", checked: true }),
    status: fakeEl("status"),
    detail: fakeEl("detail"),
    error: fakeEl("error"),
  };
  const listeners = {};
  return {
    els,
    visibilityState: "visible",
    getElementById: (id) => els[id] || null,
    addEventListener(type, fn) {
      (listeners[type] = listeners[type] || []).push(fn);
    },
    fire(type) {
      for (const fn of listeners[type] || []) fn({ type });
    },
  };
}

function fakeChrome(opts) {
  const o = opts || {};
  const tab = { id: 7, url: o.url || "https://www.example.com/watch?v=1" };
  const data = o.sharedData || JSON.parse(JSON.stringify(o.data || {}));
  const listeners = [];
  const log = { toTab: [], sets: [] };
  const chromeApi = {
    runtime: {
      id: "popup-test",
      lastError: undefined,
      onMessage: { addListener: (fn) => listeners.push(fn) },
    },
    tabs: {
      query: async () => [tab],
      sendMessage: async (tabId, msg) => {
        log.toTab.push({ tabId, msg: JSON.parse(JSON.stringify(msg)) });
        if (o.noContentScript) throw new Error("Could not establish connection. Receiving end does not exist.");
        if (msg.type === "gamma40:status?" && o.frames) {
          // each frame answers with its own runtime message
          o.frames.forEach((reply, i) => {
            setTimeout(() => {
              for (const fn of listeners) fn(reply, { tab: { id: tabId }, frameId: i });
            }, 1);
          });
        }
        return undefined;
      },
    },
    storage: {
      sync: {
        get: async (keys) => {
          if (o.getFails) throw new Error("sync unavailable");
          const out = {};
          for (const k of keys) if (k in data) out[k] = data[k];
          return out;
        },
        set: async (obj) => {
          log.sets.push(JSON.parse(JSON.stringify(obj)));
          if (o.setFails || (o.failSet && o.failSet())) throw new Error("MAX_WRITE_OPERATIONS_PER_MINUTE quota exceeded");
          Object.assign(data, obj);
        },
      },
    },
    extension: {
      isAllowedFileSchemeAccess: async () => !!o.fileAccess,
    },
  };
  return { chromeApi, log, data, deliver: (msg, sender) => listeners.forEach((fn) => fn(msg, sender)) };
}

const status = (over) =>
  Object.assign(
    {
      type: "gamma40:status",
      enabled: true,
      contextState: "running",
      processed: 0,
      pending: 0,
      skipped: { "cross-origin": 0, "live-stream": 0, "in-use": 0, "switched-cross-origin": 0 },
    },
    over
  );

function fakeWin() {
  const listeners = {};
  return {
    addEventListener(type, fn) {
      (listeners[type] = listeners[type] || []).push(fn);
    },
    fire(type) {
      for (const fn of listeners[type] || []) fn({ type });
    },
  };
}

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function open(opts) {
  const doc = fakeDoc();
  const fc = fakeChrome(opts);
  const win = fakeWin();
  const popup = P.init({ chromeApi: fc.chromeApi, doc, win, replyWindowMs: 30, persistDebounceMs: (opts && opts.persistMs) || 20 });
  await popup.ready;
  return { doc, els: doc.els, fc, popup, win };
}

test("isRestrictedUrl", () => {
  for (const u of [
    "chrome://extensions/",
    "chrome://newtab/",
    "edge://settings",
    "about:blank",
    "view-source:https://x.test",
    "chrome-extension://abc/popup.html",
    "https://chromewebstore.google.com/detail/x",
    "https://chrome.google.com/webstore/category/extensions",
    "",
    "garbage",
  ]) {
    assert.equal(P.isRestrictedUrl(u), true, u);
  }
  for (const u of ["https://www.youtube.com/watch?v=1", "http://127.0.0.1:8000/", "file:///tmp/a.html", "https://chrome.google.com/other"]) {
    assert.equal(P.isRestrictedUrl(u), false, u);
  }
});

test("chrome:// page: controls disabled, 'Can't run on this page'", async () => {
  const { els, fc } = await open({ url: "chrome://newtab/" });
  assert.equal(els.status.textContent, "Can't run on this page");
  assert.equal(els.enabled.disabled, true);
  assert.equal(els.depth.disabled, true);
  assert.equal(els["mode-full"].disabled, true);
  assert.equal(fc.log.toTab.length, 0, "no message sent to a page that cannot run scripts");
});

test("Web Store page counts as can't-run", async () => {
  const { els } = await open({ url: "https://chromewebstore.google.com/detail/abc" });
  assert.equal(els.status.textContent, "Can't run on this page");
});

test("file:// without file access: can't run; with access: works", async () => {
  let r = await open({ url: "file:///Users/x/a.html", fileAccess: false });
  assert.equal(r.els.status.textContent, "Can't run on this page");
  r = await open({ url: "file:///Users/x/a.html", fileAccess: true, frames: [status({ enabled: false })] });
  assert.equal(r.els.host.textContent, "Local file");
  assert.equal(r.els.enabled.disabled, false);
  assert.equal(r.els.status.textContent, "Off for this site");
});

test("no content script answered: 'Reload the page to use the extension here'", async () => {
  const { els } = await open({ noContentScript: true });
  assert.equal(els.status.textContent, "Reload the page to use the extension here");
  assert.equal(els.host.textContent, "www.example.com");
});

test("defaults: toggle off, depth 40 %, mode band; status from frames aggregated", async () => {
  const { els } = await open({ frames: [status({ enabled: false })] });
  assert.equal(els.enabled.checked, false);
  assert.equal(els.enabled.disabled, false);
  assert.equal(els.depth.value, "40");
  assert.equal(els["depth-value"].textContent, "40%");
  assert.equal(els["mode-band"].checked, true);
  assert.equal(els["mode-full"].checked, false);
  assert.equal(els.status.textContent, "Off for this site");
});

test("stored settings are shown; multi-frame status is summed", async () => {
  const { els } = await open({
    data: { depth: 0.65, mode: "full", sites: { "www.example.com": true } },
    frames: [status({ processed: 1 }), status({ processed: 1, skipped: { "cross-origin": 1 } }), status({ enabled: true })],
  });
  assert.equal(els.enabled.checked, true);
  assert.equal(els.depth.value, "65");
  assert.equal(els["depth-value"].textContent, "65%");
  assert.equal(els["mode-full"].checked, true);
  assert.equal(els.status.textContent, "Processing 2 media element(s)");
  assert.equal(els.detail.textContent, "1 player can't be processed (cross-origin media).");
});

test("status pushed after the reply window updates the line; other tabs are ignored", async () => {
  const { els, fc } = await open({ frames: [status({ pending: 1, contextState: "suspended" })] });
  assert.equal(els.status.textContent, "Click anywhere on the page to start");
  fc.deliver(status({ processed: 1 }), { tab: { id: 7 }, frameId: 0 });
  assert.equal(els.status.textContent, "Processing 1 media element(s)");
  fc.deliver(status({ enabled: false }), { tab: { id: 99 }, frameId: 0 });
  assert.equal(els.status.textContent, "Processing 1 media element(s)");
});

test("toggle: live message to the tab and persisted site list (other sites kept)", async () => {
  const { els, fc, popup } = await open({
    data: { sites: { "other.test": true } },
    frames: [status({ enabled: false })],
  });
  els.enabled.checked = true;
  await popup.handlers.onToggle();
  const live = fc.log.toTab.filter((m) => m.msg.type === "gamma40:set");
  assert.deepEqual(live.at(-1), { tabId: 7, msg: { type: "gamma40:set", settings: { sites: { "www.example.com": true } } } });
  assert.deepEqual(fc.log.sets.at(-1), { sites: { "other.test": true, "www.example.com": true } });
  els.enabled.checked = false;
  await popup.handlers.onToggle();
  assert.deepEqual(fc.log.toTab.at(-1).msg.settings, { sites: { "www.example.com": false } });
  assert.deepEqual(fc.log.sets.at(-1), { sites: { "other.test": true } });
});

test("depth slider: input sends live without persisting; change persists", async () => {
  const { els, fc } = await open({ frames: [status({})] });
  els.depth.value = "73";
  els.depth.fire("input");
  assert.equal(els["depth-value"].textContent, "73%");
  assert.equal(els.depth.attrs["aria-valuetext"], "73%");
  assert.deepEqual(fc.log.toTab.at(-1).msg, { type: "gamma40:set", settings: { depth: 0.73 } });
  assert.equal(fc.log.sets.length, 0, "no storage write while dragging");
  els.depth.value = "80";
  els.depth.fire("change");
  assert.equal(fc.log.sets.length, 0, "write is debounced");
  await wait(60);
  assert.deepEqual(fc.log.sets.at(-1), { depth: 0.8 });
});

test("mode radio: live + persisted", async () => {
  const { els, fc } = await open({ frames: [status({})] });
  els["mode-full"].checked = true;
  els["mode-full"].fire("change");
  await wait(60);
  assert.deepEqual(fc.log.toTab.at(-1).msg, { type: "gamma40:set", settings: { mode: "full" } });
  assert.deepEqual(fc.log.sets.at(-1), { mode: "full" });
});

test("storage write failure is shown; read failure disables the controls", async () => {
  const r = await open({ setFails: true, frames: [status({})] });
  r.els.depth.value = "10";
  await r.popup.handlers.onDepthChange();
  assert.equal(r.els.error.hidden, false);
  assert.match(r.els.error.textContent, /^Couldn't save settings: MAX_WRITE/);

  const r2 = await open({ getFails: true, frames: [status({ enabled: false })] });
  assert.equal(r2.els.enabled.disabled, true);
  assert.equal(r2.els.depth.disabled, true);
  assert.match(r2.els.error.textContent, /^Couldn't read settings/);
  assert.equal(r2.els.status.textContent, "Off for this site", "status still shown");
});

test("popup and controller agree on the site key", () => {
  assert.equal(C.siteKeyFromUrl("https://www.example.com/watch?v=1"), "www.example.com");
});

test("keyboard on the slider: every key press goes live, storage is written once after the quiet period", async () => {
  const { els, fc } = await open({ frames: [status({})], persistMs: 40 });
  for (let i = 1; i <= 50; i++) {
    els.depth.value = String(i);
    els.depth.fire("input");
    els.depth.fire("change"); // keyboard fires change on every press
  }
  const live = fc.log.toTab.filter((m) => m.msg.type === "gamma40:set");
  assert.equal(live.length, 100, "live messages are immediate");
  assert.equal(fc.log.sets.length, 0);
  await wait(100);
  assert.deepEqual(fc.log.sets, [{ depth: 0.5 }], "one storage write");
});

test("pending write is flushed when the popup is hidden or closed", async () => {
  const r = await open({ frames: [status({})], persistMs: 10000 });
  r.els.depth.value = "12";
  r.els.depth.fire("change");
  assert.equal(r.fc.log.sets.length, 0);
  r.win.fire("pagehide");
  await wait(5);
  assert.deepEqual(r.fc.log.sets, [{ depth: 0.12 }]);

  const r2 = await open({ frames: [status({})], persistMs: 10000 });
  r2.els["mode-full"].checked = true;
  r2.els["mode-full"].fire("change");
  r2.doc.visibilityState = "hidden";
  r2.doc.fire("visibilitychange");
  await wait(5);
  assert.deepEqual(r2.fc.log.sets, [{ mode: "full" }]);
  r2.win.fire("pagehide"); // nothing left to write
  await wait(5);
  assert.equal(r2.fc.log.sets.length, 1);
});

test("toggle does a fresh read-modify-write: two open popups don't lose each other's sites", async () => {
  const shared = { sites: {} };
  const a = await open({ url: "https://a.test/", sharedData: shared, frames: [status({ enabled: false })] });
  const b = await open({ url: "https://b.test/", sharedData: shared, frames: [status({ enabled: false })] });
  a.els.enabled.checked = true;
  await a.popup.handlers.onToggle();
  b.els.enabled.checked = true;
  await b.popup.handlers.onToggle(); // b's snapshot (read at open) did not contain a.test
  assert.deepEqual(shared.sites, { "a.test": true, "b.test": true });
  a.els.enabled.checked = false;
  await a.popup.handlers.onToggle();
  assert.deepEqual(shared.sites, { "b.test": true });
});

test("toggle save failure: switch and tab reverted to the stored state, error shown", async () => {
  const { els, fc, popup } = await open({ setFails: true, frames: [status({ enabled: false })] });
  els.enabled.checked = true;
  await popup.handlers.onToggle();
  assert.equal(els.enabled.checked, false, "switch back off");
  const live = fc.log.toTab.filter((m) => m.msg.type === "gamma40:set").map((m) => m.msg.settings);
  assert.deepEqual(live, [{ sites: { "www.example.com": true } }, { sites: { "www.example.com": false } }], "tab told on, then back off");
  assert.equal(els.error.hidden, false);
  assert.match(els.error.textContent, /^Couldn't save settings: .*The site was left off\.$/);
});

test("depth/mode save failure: control and tab reverted to the saved value", async () => {
  let fail = false;
  const { els, fc, popup } = await open({ data: { depth: 0.3, mode: "band" }, failSet: () => fail, frames: [status({})] });
  fail = true;
  els.depth.value = "90";
  els.depth.fire("input");
  await popup.handlers.onDepthChange();
  assert.equal(els.depth.value, "30");
  assert.equal(els["depth-value"].textContent, "30%");
  assert.deepEqual(fc.log.toTab.at(-1).msg, { type: "gamma40:set", settings: { depth: 0.3 } });
  assert.match(els.error.textContent, /previous value was restored/);
  els["mode-full"].checked = true;
  await popup.handlers.onModeChange({ target: els["mode-full"] });
  assert.equal(els["mode-band"].checked, true);
  assert.deepEqual(fc.log.toTab.at(-1).msg, { type: "gamma40:set", settings: { mode: "band" } });
  // a later successful save clears the error
  fail = false;
  els.depth.value = "50";
  await popup.handlers.onDepthChange();
  assert.equal(els.error.hidden, true);
});
