/*
 * gamma40 popup. All logic lives in Gamma40Popup.init({ chromeApi, doc }) so it can be driven by
 * a fake `chrome` (Node tests, test pages). Auto-invoked with the real `chrome` on DOMContentLoaded.
 * Classic script; needs src/controller.js loaded first (status text and settings helpers).
 *
 * Storage rules:
 *   - Slider and mode changes go to the tab immediately (live message) and are written to
 *     chrome.storage.sync after a short quiet period, so holding an arrow key cannot exceed the
 *     sync write quota. Pending writes are flushed when the popup is hidden or closed.
 *   - The site toggle re-reads `sites` right before writing it (read-modify-write), so two open
 *     popups cannot overwrite each other's sites.
 *   - If a write fails, the control and the tab are put back to the last saved value and the
 *     error is shown, so the popup, the tab and storage never silently disagree.
 */
(function (root) {
  "use strict";

  const C =
    root.Gamma40Controller ||
    (typeof require === "function" ? require("./controller.js") : null);

  const REPLY_WINDOW_MS = 300;
  const PERSIST_DEBOUNCE_MS = 400;
  const WEB_STORE_HOSTS = ["chromewebstore.google.com"];

  /** True for pages where Chrome never runs content scripts. file: is checked separately. */
  function isRestrictedUrl(url) {
    let u;
    try {
      u = new URL(String(url || ""));
    } catch (_) {
      return true;
    }
    if (u.protocol !== "http:" && u.protocol !== "https:" && u.protocol !== "file:") return true;
    const host = u.hostname.toLowerCase();
    if (WEB_STORE_HOSTS.indexOf(host) >= 0) return true;
    if (host === "chrome.google.com" && u.pathname.indexOf("/webstore") === 0) return true;
    return false;
  }

  function init(options) {
    const o = options || {};
    const chromeApi = o.chromeApi;
    const doc = o.doc;
    const win = o.win || (typeof window !== "undefined" ? window : null);
    const windowMs = typeof o.replyWindowMs === "number" ? o.replyWindowMs : REPLY_WINDOW_MS;
    const persistMs = typeof o.persistDebounceMs === "number" ? o.persistDebounceMs : PERSIST_DEBOUNCE_MS;
    const setT = o.setTimeout || ((f, ms) => setTimeout(f, ms));
    const clearT = o.clearTimeout || ((id) => clearTimeout(id));
    const runtime = chromeApi && chromeApi.runtime;
    const storage = chromeApi && chromeApi.storage && chromeApi.storage.sync;
    const tabs = chromeApi && chromeApi.tabs;

    const $ = (id) => doc.getElementById(id);
    const els = {
      host: $("host"),
      enabled: $("enabled"),
      depth: $("depth"),
      depthValue: $("depth-value"),
      modeFull: $("mode-full"),
      modeBand: $("mode-band"),
      status: $("status"),
      detail: $("detail"),
      error: $("error"),
    };

    const state = {
      tab: null,
      siteKey: "",
      settings: C.normalizeSettings(null), // what the controls show / the tab was told
      saved: C.normalizeSettings(null), // last value known to be in storage
      unsupported: false,
      replies: new Map(),
      windowOpen: false,
      statusKind: "checking",
      pendingWrite: null, // { depth?, mode? } waiting for the debounce
      writeTimer: null,
    };

    function setDisabled(disabled) {
      for (const el of [els.enabled, els.depth, els.modeFull, els.modeBand]) el.disabled = disabled;
    }

    function setStatus(text, details) {
      els.status.textContent = text;
      els.detail.textContent = (details || []).join(" ");
    }

    function showError(text) {
      els.error.textContent = text;
      els.error.hidden = !text;
    }

    function errText(e) {
      return (e && e.message) || String(e);
    }

    function pct(depth) {
      return Math.round(depth * 100);
    }

    function renderControls() {
      const s = state.settings;
      els.enabled.checked = !!(state.siteKey && s.sites[state.siteKey] === true);
      els.depth.value = String(pct(s.depth));
      renderDepthLabel(pct(s.depth));
      els.modeFull.checked = s.mode === "full";
      els.modeBand.checked = s.mode === "band";
    }

    function renderDepthLabel(p) {
      els.depthValue.textContent = p + "%";
      els.depth.setAttribute("aria-valuetext", p + "%");
    }

    function renderStatus() {
      const agg = C.aggregateStatus(Array.from(state.replies.values()));
      const st = C.statusText(agg, { unsupported: state.unsupported });
      state.statusKind = st.kind;
      setStatus(st.text, st.details);
    }

    function sendToTab(msg) {
      if (!state.tab || state.tab.id == null) return Promise.resolve();
      return C.callChrome(tabs, tabs.sendMessage, [state.tab.id, msg], runtime).catch(() => {
        // No content script in the tab (yet): the status window will report it.
      });
    }

    function sendLive(partial) {
      return sendToTab({ type: "gamma40:set", settings: partial });
    }

    function storageSet(obj) {
      return C.callChrome(storage, storage.set, [obj], runtime);
    }

    /** Put depth/mode back to the saved values in the controls and in the tab. */
    function revertKeys(keys) {
      const back = {};
      for (const k of keys) {
        state.settings = Object.assign({}, state.settings, { [k]: state.saved[k] });
        back[k] = state.saved[k];
      }
      renderControls();
      sendLive(back);
    }

    /** Write the debounced depth/mode change now. */
    function flushWrite() {
      if (state.writeTimer !== null) {
        try {
          clearT(state.writeTimer);
        } catch (_) { /* ignore */ }
        state.writeTimer = null;
      }
      const obj = state.pendingWrite;
      state.pendingWrite = null;
      if (!obj) return Promise.resolve();
      return storageSet(obj).then(
        () => {
          state.saved = Object.assign({}, state.saved, obj);
          showError("");
        },
        (e) => {
          // Do not let the controls and the tab show a value that storage does not hold.
          if (!state.pendingWrite) revertKeys(Object.keys(obj));
          showError("Couldn't save settings: " + errText(e) + ". The previous value was restored.");
        }
      );
    }

    function queueWrite(obj) {
      state.pendingWrite = Object.assign(state.pendingWrite || {}, obj);
      if (state.writeTimer !== null) {
        try {
          clearT(state.writeTimer);
        } catch (_) { /* ignore */ }
      }
      let resolveDone;
      const done = new Promise((r) => (resolveDone = r));
      state.writeTimer = setT(() => {
        state.writeTimer = null;
        flushWrite().then(resolveDone, resolveDone);
      }, persistMs);
      return done;
    }

    /** Ask every frame for its status; render what arrived after the reply window. */
    function requestStatus() {
      state.replies.clear();
      state.windowOpen = true;
      const asked = sendToTab({ type: "gamma40:status?" });
      return new Promise((resolve) => {
        setT(() => {
          state.windowOpen = false;
          renderStatus();
          resolve();
        }, windowMs);
      }).then(() => asked);
    }

    function onRuntimeMessage(msg, sender) {
      if (!msg || msg.type !== "gamma40:status") return undefined;
      if (!state.tab || !sender || !sender.tab || sender.tab.id !== state.tab.id) return undefined;
      const key = sender.frameId != null ? "f" + sender.frameId : "u" + (sender.url || state.replies.size);
      state.replies.set(key, msg);
      if (!state.windowOpen) renderStatus();
      return undefined;
    }

    /** Site toggle: live message now, then a fresh read-modify-write of `sites`. */
    async function onToggle() {
      const on = !!els.enabled.checked;
      const key = state.siteKey;
      state.settings = Object.assign({}, state.settings, {
        sites: Object.assign({}, state.settings.sites, { [key]: on }),
      });
      sendLive({ sites: { [key]: on } });
      try {
        const fresh = await C.callChrome(storage, storage.get, [["sites"]], runtime);
        const sites = C.normalizeSettings({ sites: fresh && fresh.sites }).sites;
        if (on) sites[key] = true;
        else delete sites[key];
        await storageSet({ sites });
        state.saved = Object.assign({}, state.saved, { sites });
        state.settings = Object.assign({}, state.settings, { sites });
        showError("");
      } catch (e) {
        // Put the switch and the tab back to what is stored.
        const was = state.saved.sites[key] === true;
        els.enabled.checked = was;
        state.settings = Object.assign({}, state.settings, {
          sites: Object.assign({}, state.settings.sites, { [key]: was }),
        });
        sendLive({ sites: { [key]: was } });
        showError(
          "Couldn't save settings: " + errText(e) + ". The site was left " + (was ? "on" : "off") + "."
        );
      }
    }

    function onDepthInput() {
      const p = Math.max(0, Math.min(100, Math.round(Number(els.depth.value) || 0)));
      renderDepthLabel(p);
      state.settings = Object.assign({}, state.settings, { depth: p / 100 });
      return sendLive({ depth: p / 100 });
    }

    function onDepthChange() {
      onDepthInput();
      return queueWrite({ depth: state.settings.depth });
    }

    function onModeChange(event) {
      const target = event && event.target;
      const mode = target && target.value === "full" ? "full" : "band";
      if (target && !target.checked) return Promise.resolve();
      state.settings = Object.assign({}, state.settings, { mode });
      sendLive({ mode });
      return queueWrite({ mode });
    }

    function onHide() {
      flushWrite();
    }

    function fileAccessAllowed() {
      const ext = chromeApi.extension;
      if (!ext || typeof ext.isAllowedFileSchemeAccess !== "function") return Promise.resolve(false);
      return C.callChrome(ext, ext.isAllowedFileSchemeAccess, [], runtime).then(
        (v) => v === true,
        () => false
      );
    }

    function currentTab() {
      return C.callChrome(tabs, tabs.query, [{ active: true, currentWindow: true }], runtime).then(
        (list) => (Array.isArray(list) && list.length ? list[0] : null)
      );
    }

    const api = {
      state,
      refresh: requestStatus,
      flush: flushWrite,
      ready: null,
      handlers: { onToggle, onDepthInput, onDepthChange, onModeChange, onRuntimeMessage, onHide },
    };

    setDisabled(true);
    setStatus("Checking this page…");
    showError("");

    api.ready = (async () => {
      let tab = null;
      try {
        tab = await currentTab();
      } catch (_) {
        tab = null;
      }
      state.tab = tab;
      const url = tab ? tab.url || tab.pendingUrl || "" : "";
      state.siteKey = C.siteKeyFromUrl(url);
      els.host.textContent =
        state.siteKey === "file://" ? "Local file" : state.siteKey || "This page";

      let unsupported = !tab || !state.siteKey || isRestrictedUrl(url);
      if (!unsupported && state.siteKey === "file://") unsupported = !(await fileAccessAllowed());
      if (unsupported) {
        state.unsupported = true;
        setDisabled(true);
        renderStatus();
        return api;
      }

      try {
        runtime.onMessage.addListener(onRuntimeMessage);
      } catch (_) { /* status will show "Reload the page..." */ }

      try {
        const raw = await C.callChrome(storage, storage.get, [["depth", "mode", "sites"]], runtime);
        state.settings = C.normalizeSettings(raw);
        state.saved = C.normalizeSettings(raw);
      } catch (e) {
        // Without the stored site list we could overwrite it, so keep the controls off.
        renderControls();
        setDisabled(true);
        showError("Couldn't read settings: " + errText(e));
        await requestStatus();
        return api;
      }
      renderControls();
      setDisabled(false);

      els.enabled.addEventListener("change", onToggle);
      els.depth.addEventListener("input", onDepthInput);
      els.depth.addEventListener("change", onDepthChange);
      els.modeFull.addEventListener("change", onModeChange);
      els.modeBand.addEventListener("change", onModeChange);
      try {
        doc.addEventListener("visibilitychange", () => {
          if (doc.visibilityState === "hidden") onHide();
        });
        if (win && typeof win.addEventListener === "function") win.addEventListener("pagehide", onHide);
      } catch (_) { /* best effort */ }

      await requestStatus();
      return api;
    })();

    return api;
  }

  const Gamma40Popup = { init, isRestrictedUrl, REPLY_WINDOW_MS, PERSIST_DEBOUNCE_MS };
  root.Gamma40Popup = Gamma40Popup;
  if (typeof module !== "undefined" && module.exports) module.exports = Gamma40Popup;

  if (
    typeof document !== "undefined" &&
    typeof chrome !== "undefined" &&
    chrome.runtime &&
    chrome.runtime.id &&
    !root.__gamma40PopupNoAutoInit
  ) {
    const run = () => init({ chromeApi: chrome, doc: document, win: window });
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", run);
    else run();
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
