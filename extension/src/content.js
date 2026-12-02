/*
 * gamma40 content script: wiring only. Hands the real browser objects to the controller.
 * Loaded after src/graph.js and src/controller.js (see manifest.json).
 */
(function (root) {
  "use strict";
  if (root.Gamma40Content) return; // already started in this frame's isolated world
  const chromeApi = typeof chrome !== "undefined" ? chrome : null;
  if (!chromeApi || !chromeApi.runtime || !chromeApi.runtime.id || !root.Gamma40Controller) return;

  const dom = chromeApi.dom;
  const controller = root.Gamma40Controller.create({
    doc: document,
    win: window,
    storage: chromeApi.storage.sync,
    runtime: chromeApi.runtime,
    AudioContextCtor: window.AudioContext,
    graph: root.Gamma40Graph,
    // Redirect probe for same-origin media (fetch with mode "same-origin").
    fetch: typeof fetch === "function" ? (url, init) => fetch(url, init) : undefined,
    AbortController: typeof AbortController === "function" ? AbortController : undefined,
    // Lets the controller see media inside closed shadow roots too, where Chrome supports it.
    getShadowRoot:
      dom && typeof dom.openOrClosedShadowRoot === "function"
        ? (el) => dom.openOrClosedShadowRoot(el)
        : undefined,
  });
  root.Gamma40Content = { controller };
  controller.start();
})(globalThis);
