/*
 * gamma40 audio graph: adds a periodic (40 Hz by default) amplitude modulation to whatever
 * audio is routed into it. Pure Web Audio, no chrome.* and no DOM, so the same file runs as a
 * content script, in a plain test page, and (with a fake context) under `node --test`.
 *
 *   source ──────────────► dryGain ───────────► destination
 *   source ─► bandpass ──► wetGain ───────────► destination
 *   lfo ─► lfoDry (GainNode) ─► dryGain.gain   (AudioParam input)
 *   lfo ─► lfoWet (GainNode) ─► wetGain.gain   (AudioParam input)
 *
 * Web Audio semantics this relies on:
 * - An AudioParam's computed value is its intrinsic value (`.value` / automation) PLUS the sum
 *   of every audio-rate input connected to it. So `dryGain.gain` = base + lfoDry.gain * sin(...)
 *   where base is what we set. With depth d (and s = sin of the LFO phase):
 *     full: dryGain = (1 - d/2) + (d/2)·s  ∈ [1 - d, 1];   wetGain = 0
 *     band: dryGain = c;   wetGain = c·(-d/2 + (d/2)·s) ∈ c·[-d, 0]   (c: output trim, below)
 *   In band mode the output is x - m(t)·bp(x) with m(t) ∈ [0, d]: only the band-passed part
 *   is pulled down, and because a single 2nd-order band-pass has H(f) on the circle of
 *   diameter 1 through 0 and 1, |1 - m·H(f)| <= 1 for every m in [0, 1].
 *
 * Band-mode output trim (`bandTrimDb`, default 3.0 dB per unit of depth):
 *   The |1 - m·H| <= 1 bound is a steady-state, per-frequency (energy) property. It does not
 *   bound individual samples: wherever the band-passed signal has the opposite sign to x, the
 *   sample magnitude rises. Measured without a trim, hard-limited full-scale white noise
 *   reached about +2.3 dB over full scale per unit of depth (+0.93 dB at d = 0.4, +1.15 dB at
 *   0.5, +2.28 dB at 1.0), and the browser has no peak protection after this graph. So in band
 *   mode the WHOLE output (both the dry and the band path) is scaled by
 *     c = 10^(-bandTrimDb·d/20)
 *   i.e. dryGain = c, wetGain = -c·d/2, lfoWet = c·d/2. Scaling both paths only changes the
 *   overall level: the modulation shape (and the measured mod_index / snr_db) is unchanged.
 *   At d = 0 (and when disabled) c = 1 exactly, so depth 0 stays bit-transparent and turning
 *   the effect off ramps the level back through the same setTargetAtTime path.
 *   The default 3.0 dB leaves a visible margin over what hard-limited noise needs (2.25-2.46
 *   dB per unit depth across depths 0.02-1.0); 2.5 dB, the first value tried, was calibrated
 *   on that same signal and left only ~0.07 dB at d = 0.4.
 *   LIMITS - this is a MEASURED bound on dense full-scale programme material, NOT a guarantee.
 *   The guaranteed per-sample bound is c·max over m in [0, d] of ||δ - m·h||₁ (h = band-pass
 *   impulse response, ||h||₁ ≈ 1.52). A ±1 signal constructed against the filter (the sign of
 *   the time-reversed impulse response, repeated) still exceeds full scale by about +2.4 dB
 *   at the default depth 0.4 with the 3.0 dB trim (+2.8 dB at 0.5, +4.2 dB at 1.0), and
 *   naive full-scale square/sawtooth waves with fundamentals inside the band (about 900 Hz
 *   and up) can exceed it by a few tenths of a dB. Full mode is the mode with a strict
 *   per-sample guarantee: its gain is in [1-d, 1] sample by sample, so it needs no trim.
 *   Pass `bandTrimDb: 0` to turn the trim off.
 * - setTargetAtTime approaches its target exponentially. Before re-targeting we cancel future
 *   events and anchor the param at its exact current automated value (tracked here
 *   analytically, see `_valueAt`) so a new change never starts with a step.
 * - The LFO OscillatorNode is started exactly once, in buildGraph. updateGraph never starts,
 *   stops, connects or disconnects anything; it only moves parameter targets.
 * - destroyGraph is the ONLY teardown: it stops the LFO and undoes, with targeted
 *   disconnect(target) calls, exactly the connections buildGraph made (including
 *   source → dryGain and source → bandpass; a connection the caller made from the same source
 *   is left alone). Afterwards the source feeds nothing of this graph, so its audio is not
 *   heard through it; a new graph may be built later from the same source node.
 *
 * Parameter sanitising (never throws on bad params, so a slider glitch or corrupt stored
 * setting cannot break the audio path):
 * - params that are not an object → treated as {} (all defaults / previous values).
 * - enabled: must be a boolean, otherwise the fallback value is used.
 * - depth: finite numbers are clamped to [0, 1]; non-numbers / NaN / ±Infinity → fallback.
 * - mode: "full" or "band", anything else → fallback.
 * - freq: finite number > 0, capped at 20000 Hz; otherwise → fallback.
 * - band: [lo, hi] with finite 0 < lo < hi; otherwise (incl. lo >= hi) → fallback band.
 * - bandTrimDb: finite number >= 0, capped at 12 dB; otherwise → fallback.
 * The fallback is DEFAULTS for buildGraph/targetValues, and the graph's previous (already
 * sanitised) params for updateGraph, so `updateGraph(g, { enabled: false })` keeps depth/mode.
 */
(function (root) {
  "use strict";

  var DEFAULTS = Object.freeze({
    enabled: true,
    depth: 0.4,
    mode: "band",
    freq: 40,
    band: Object.freeze([300, 2000]),
    bandTrimDb: 3.0,
  });

  var DEFAULT_TIME_CONSTANT = 0.03; // seconds
  var MAX_FREQ = 20000;
  var MAX_BAND_TRIM_DB = 12;

  var PARAM_NAMES = ["dryGain", "lfoDry", "wetGain", "lfoWet", "lfoFreq", "bandFreq", "bandQ"];

  function isFiniteNumber(v) {
    return typeof v === "number" && isFinite(v);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  /** Merge `params` over `base` (an already-sanitised params object), sanitising each field. */
  function sanitize(params, base) {
    var p = params !== null && typeof params === "object" ? params : {};
    var b = base || DEFAULTS;
    var out = {
      enabled: typeof p.enabled === "boolean" ? p.enabled : b.enabled,
      depth: isFiniteNumber(p.depth) ? clamp(p.depth, 0, 1) : b.depth,
      mode: p.mode === "full" || p.mode === "band" ? p.mode : b.mode,
      freq: isFiniteNumber(p.freq) && p.freq > 0 ? Math.min(p.freq, MAX_FREQ) : b.freq,
      band: [b.band[0], b.band[1]],
      bandTrimDb:
        isFiniteNumber(p.bandTrimDb) && p.bandTrimDb >= 0
          ? Math.min(p.bandTrimDb, MAX_BAND_TRIM_DB)
          : isFiniteNumber(b.bandTrimDb) ? b.bandTrimDb : DEFAULTS.bandTrimDb,
    };
    var bd = p.band;
    if (
      bd &&
      typeof bd === "object" &&
      bd.length === 2 &&
      isFiniteNumber(bd[0]) &&
      isFiniteNumber(bd[1]) &&
      bd[0] > 0 &&
      bd[1] > bd[0]
    ) {
      out.band = [bd[0], bd[1]];
    }
    return out;
  }

  /**
   * Pure number-crunching. d = enabled ? clamp(depth, 0, 1) : 0
   *   full: dryGain = 1 − d/2, lfoDry = d/2, wetGain = 0,    lfoWet = 0
   *   band: dryGain = c,       lfoDry = 0,   wetGain = −c·d/2, lfoWet = c·d/2,
   *         c = 10^(−bandTrimDb·d/20)   (c = 1 at d = 0; bandTrimDb 0 gives the untrimmed graph)
   *   bandFreq = sqrt(lo·hi), bandQ = bandFreq / (hi − lo), lfoFreq = freq
   * The band filter settings are always computed (both paths always exist).
   * Also returns `outputTrimDb` (informational, not an AudioParam): the steady overall trim
   * in dB applied by the band-mode output scaling (bandTrimDb·d in band mode, 0 in full).
   */
  function targetValues(params) {
    var p = sanitize(params, DEFAULTS);
    return targetsFromSanitized(p);
  }

  function targetsFromSanitized(p) {
    var d = p.enabled ? p.depth : 0;
    var lo = p.band[0];
    var hi = p.band[1];
    var bandFreq = Math.sqrt(lo * hi);
    var t = {
      dryGain: 1,
      lfoDry: 0,
      wetGain: 0,
      lfoWet: 0,
      lfoFreq: p.freq,
      bandFreq: bandFreq,
      bandQ: bandFreq / (hi - lo),
      outputTrimDb: 0,
    };
    if (p.mode === "full") {
      t.dryGain = 1 - d / 2;
      t.lfoDry = d / 2;
    } else {
      var trimDb = p.bandTrimDb * d;
      var c = trimDb > 0 ? Math.pow(10, -trimDb / 20) : 1; // exactly 1 at d = 0
      t.dryGain = c;
      t.wetGain = (-c * d) / 2;
      t.lfoWet = (c * d) / 2;
      t.outputTrimDb = trimDb;
    }
    // Avoid -0 so that d = 0 gives literally 0 everywhere.
    if (t.wetGain === 0) t.wetGain = 0;
    return t;
  }

  /** The AudioParam that carries each target value. */
  function audioParams(nodes) {
    return {
      dryGain: nodes.dryGain.gain,
      lfoDry: nodes.lfoDry.gain,
      wetGain: nodes.wetGain.gain,
      lfoWet: nodes.lfoWet.gain,
      lfoFreq: nodes.lfo.frequency,
      bandFreq: nodes.bandpass.frequency,
      bandQ: nodes.bandpass.Q,
    };
  }

  /**
   * Build the graph. Every AudioParam is set with `.value = ...` (exact from t = 0, so an
   * OfflineAudioContext render is deterministic). Missing params fall back to DEFAULTS.
   */
  function buildGraph(ctx, sourceNode, params, destination) {
    var p = sanitize(params, DEFAULTS);
    var t = targetsFromSanitized(p);
    var dest = destination || ctx.destination;

    var dryGain = ctx.createGain();
    var bandpass = ctx.createBiquadFilter();
    var wetGain = ctx.createGain();
    var lfo = ctx.createOscillator();
    var lfoDry = ctx.createGain();
    var lfoWet = ctx.createGain();

    bandpass.type = "bandpass";
    lfo.type = "sine";

    var nodes = {
      dryGain: dryGain,
      bandpass: bandpass,
      wetGain: wetGain,
      lfo: lfo,
      lfoDry: lfoDry,
      lfoWet: lfoWet,
    };
    var ap = audioParams(nodes);
    var now = ctx.currentTime || 0;
    var auto = {};
    for (var i = 0; i < PARAM_NAMES.length; i++) {
      var name = PARAM_NAMES[i];
      ap[name].value = t[name];
      // Track the automation state so later updates can anchor at the exact current value.
      auto[name] = { t0: now, v0: t[name], target: t[name], tc: 0 };
    }

    sourceNode.connect(dryGain);
    sourceNode.connect(bandpass);
    bandpass.connect(wetGain);
    dryGain.connect(dest);
    wetGain.connect(dest);
    lfo.connect(lfoDry);
    lfo.connect(lfoWet);
    lfoDry.connect(dryGain.gain);
    lfoWet.connect(wetGain.gain);

    lfo.start();

    return {
      ctx: ctx,
      source: sourceNode,
      destination: dest,
      nodes: nodes,
      params: p,
      destroyed: false,
      _auto: auto,
    };
  }

  /**
   * Tear a graph down: stop the LFO and disconnect every connection buildGraph made, with
   * targeted disconnect(target) calls (never a bare source.disconnect(), so connections the
   * caller made from the same source survive). Marks graph.destroyed = true. Idempotent, never
   * throws (each step's error is swallowed), returns the graph. updateGraph on a destroyed
   * graph is a no-op. The source node can be passed to buildGraph again afterwards.
   */
  function destroyGraph(graph) {
    if (!graph || typeof graph !== "object" || graph.destroyed) return graph;
    graph.destroyed = true;
    var n = graph.nodes || {};
    var src = graph.source;
    var dest = graph.destination || (graph.ctx && graph.ctx.destination);
    function attempt(fn) {
      try {
        fn();
      } catch (e) {
        /* already stopped / not connected / node gone: nothing to undo */
      }
    }
    attempt(function () { n.lfo.stop(); });
    attempt(function () { src.disconnect(n.dryGain); });
    attempt(function () { src.disconnect(n.bandpass); });
    attempt(function () { n.bandpass.disconnect(n.wetGain); });
    attempt(function () { n.dryGain.disconnect(dest); });
    attempt(function () { n.wetGain.disconnect(dest); });
    attempt(function () { n.lfo.disconnect(n.lfoDry); });
    attempt(function () { n.lfo.disconnect(n.lfoWet); });
    attempt(function () { n.lfoDry.disconnect(n.dryGain.gain); });
    attempt(function () { n.lfoWet.disconnect(n.wetGain.gain); });
    return graph;
  }

  /** Value of a tracked setTargetAtTime curve at time `time`. */
  function _valueAt(a, time) {
    if (!(a.tc > 0)) return a.target;
    var dt = time - a.t0;
    if (!(dt > 0)) return a.v0;
    return a.target + (a.v0 - a.target) * Math.exp(-dt / a.tc);
  }

  /**
   * Click-free parameter change: on every AudioParam, cancel scheduled values from now on,
   * anchor the current value with setValueAtTime, then setTargetAtTime(target, now, tc).
   * `params` is merged over the graph's current params. `enabled: false` ramps depth to 0;
   * nothing is disconnected, stopped or torn down. opts.timeConstant defaults to 0.03 s.
   */
  function updateGraph(graph, params, opts) {
    if (!graph || !graph.nodes || !graph.ctx || graph.destroyed) return graph;
    var tc = opts && isFiniteNumber(opts.timeConstant) && opts.timeConstant > 0
      ? opts.timeConstant
      : DEFAULT_TIME_CONSTANT;
    var p = sanitize(params, graph.params || DEFAULTS);
    var t = targetsFromSanitized(p);
    var ap = audioParams(graph.nodes);
    var now = graph.ctx.currentTime || 0;
    if (!graph._auto) graph._auto = {};
    for (var i = 0; i < PARAM_NAMES.length; i++) {
      var name = PARAM_NAMES[i];
      var param = ap[name];
      var a = graph._auto[name];
      var current = a ? _valueAt(a, now) : param.value;
      param.cancelScheduledValues(now);
      param.setValueAtTime(current, now);
      param.setTargetAtTime(t[name], now, tc);
      graph._auto[name] = { t0: now, v0: current, target: t[name], tc: tc };
    }
    graph.params = p;
    return graph;
  }

  var Gamma40Graph = {
    DEFAULTS: DEFAULTS,
    DEFAULT_TIME_CONSTANT: DEFAULT_TIME_CONSTANT,
    targetValues: targetValues,
    sanitizeParams: function (params, base) {
      return sanitize(params, base);
    },
    buildGraph: buildGraph,
    updateGraph: updateGraph,
    destroyGraph: destroyGraph,
  };

  root.Gamma40Graph = Gamma40Graph;
  if (typeof module !== "undefined" && module.exports) module.exports = Gamma40Graph;
})(typeof globalThis !== "undefined" ? globalThis : this);
