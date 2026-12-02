/*
 * Round-trip render for the gamma40 extension graph.
 *
 * Generates seeded test signals, renders each through Gamma40Graph.buildGraph in an
 * OfflineAudioContext (scheduling updateGraph calls with ctx.suspend(t) for the toggle and
 * mode-switch cases), encodes 32-bit float WAV and POSTs every file to the local server:
 *   POST /upload?name=<file>   body: the file (application/octet-stream)
 *   POST /log                  body: a progress line (text/plain)
 *   POST /error                body: an error message (text/plain) -> the runner fails at once
 *   POST /done                 body: empty
 * The runner (run_roundtrip.py) scores the files with gamma40.verify. Nothing here judges
 * pass/fail; the page only renders and describes what it rendered in meta.json.
 */
(function () {
  "use strict";

  var SR = 44100;
  var QUANTUM = 128;
  var LONG_S = 60; // verifier inputs: 60 s for a stable snr_db
  var SHORT_S = 30; // level / toggle / switch checks

  var statusEl = document.getElementById("status");
  var logEl = document.getElementById("log");

  function post(path, body, type) {
    return fetch(path, {
      method: "POST",
      headers: { "Content-Type": type || "text/plain" },
      body: body,
    }).then(function (r) {
      if (!r.ok) throw new Error("POST " + path + " failed: HTTP " + r.status);
      return r;
    });
  }

  function log(msg) {
    logEl.textContent += msg + "\n";
    statusEl.textContent = msg;
    return post("/log", msg).catch(function () {});
  }

  var reported = false;
  function reportError(msg) {
    if (reported) return;
    reported = true;
    statusEl.textContent = "ERROR: " + msg;
    post("/error", String(msg)).catch(function () {});
  }
  window.addEventListener("error", function (e) {
    reportError("uncaught " + (e.error && e.error.stack ? e.error.stack : e.message));
  });
  window.addEventListener("unhandledrejection", function (e) {
    var r = e.reason;
    reportError("unhandled rejection: " + (r && r.stack ? r.stack : String(r)));
  });
  var origConsoleError = console.error;
  console.error = function () {
    var parts = Array.prototype.map.call(arguments, String);
    post("/log", "console.error: " + parts.join(" ")).catch(function () {});
    return origConsoleError.apply(console, arguments);
  };

  // ------------------------------------------------------------------ seeded signals

  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** Standard normal samples (Box-Muller) from a seeded PRNG, as Float64Array. */
  function gaussian(n, seed) {
    var rnd = mulberry32(seed);
    var out = new Float64Array(n);
    for (var i = 0; i < n; i += 2) {
      var u1 = rnd();
      var u2 = rnd();
      if (u1 < 1e-300) u1 = 1e-300;
      var r = Math.sqrt(-2 * Math.log(u1));
      out[i] = r * Math.cos(2 * Math.PI * u2);
      if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * u2);
    }
    return out;
  }

  function scaleToRms(x, rms) {
    var s = 0;
    for (var i = 0; i < x.length; i++) s += x[i] * x[i];
    var k = rms / Math.sqrt(s / x.length);
    var out = new Float32Array(x.length);
    for (var j = 0; j < x.length; j++) out[j] = x[j] * k;
    return out;
  }

  function whiteNoise(n, seed) {
    return scaleToRms(gaussian(n, seed), 0.1);
  }

  /** RBJ-cookbook 2nd-order high-pass, applied in place, sample by sample. */
  function highpassBiquad(x, fc, q) {
    var w0 = (2 * Math.PI * fc) / SR;
    var cw = Math.cos(w0);
    var alpha = Math.sin(w0) / (2 * q);
    var a0 = 1 + alpha;
    var b0 = (1 + cw) / 2 / a0;
    var b1 = -(1 + cw) / a0;
    var b2 = (1 + cw) / 2 / a0;
    var a1 = (-2 * cw) / a0;
    var a2 = (1 - alpha) / a0;
    var x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (var i = 0; i < x.length; i++) {
      var xi = x[i];
      var y = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      x2 = x1; x1 = xi; y2 = y1; y1 = y;
      x[i] = y;
    }
  }

  /**
   * Audio-band pink noise: Paul Kellet's refined pink filter on seeded white noise, then a
   * 4th-order Butterworth high-pass at 20 Hz (two cascaded biquads, Q 0.5412 and 1.3066).
   * Two extra seconds are generated and dropped so the filters start settled.
   */
  function pinkNoise(n, seed) {
    var warm = 2 * SR;
    var w = gaussian(n + warm, seed);
    var p = new Float64Array(n + warm);
    var b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    for (var i = 0; i < w.length; i++) {
      var white = w[i];
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.969 * b2 + white * 0.153852;
      b3 = 0.8665 * b3 + white * 0.3104856;
      b4 = 0.55 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.016898;
      p[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
      b6 = white * 0.115926;
    }
    highpassBiquad(p, 20, 0.5411961);
    highpassBiquad(p, 20, 1.3065630);
    return scaleToRms(p.subarray(warm), 0.1);
  }

  var CHORD_HZ = [220, 277.18, 329.63, 440, 554.37, 659.26];

  /** Steady six-tone chord (seeded phases), each partial at amplitude 0.05. */
  function chord(n, seed) {
    var rnd = mulberry32(seed);
    var out = new Float32Array(n);
    var acc = new Float64Array(n);
    for (var k = 0; k < CHORD_HZ.length; k++) {
      var ph = 2 * Math.PI * rnd();
      var w = (2 * Math.PI * CHORD_HZ[k]) / SR;
      for (var i = 0; i < n; i++) acc[i] += 0.05 * Math.sin(w * i + ph);
    }
    for (var j = 0; j < n; j++) out[j] = acc[j];
    return out;
  }

  /** Chord plus seeded white noise at RMS 0.02. */
  function chordNoise(n, seed) {
    var c = chord(n, seed);
    var w = gaussian(n, seed + 1000);
    var out = new Float32Array(n);
    for (var i = 0; i < n; i++) out[i] = c[i] + 0.02 * w[i];
    return out;
  }

  // ------------------------------------------------------------------------ WAV encoding

  /** Mono 32-bit IEEE float WAV: 44-byte header, format tag 3. */
  function encodeWavFloat32(samples, sr) {
    var dataBytes = samples.length * 4;
    var buf = new ArrayBuffer(44 + dataBytes);
    var v = new DataView(buf);
    function str(off, s) {
      for (var i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
    }
    str(0, "RIFF");
    v.setUint32(4, 36 + dataBytes, true);
    str(8, "WAVE");
    str(12, "fmt ");
    v.setUint32(16, 16, true); // fmt chunk size
    v.setUint16(20, 3, true); // WAVE_FORMAT_IEEE_FLOAT
    v.setUint16(22, 1, true); // channels
    v.setUint32(24, sr, true);
    v.setUint32(28, sr * 4, true); // byte rate
    v.setUint16(32, 4, true); // block align
    v.setUint16(34, 32, true); // bits per sample
    str(36, "data");
    v.setUint32(40, dataBytes, true);
    new Float32Array(buf, 44).set(samples);
    return buf;
  }

  function upload(name, samples) {
    var wav = encodeWavFloat32(samples, SR);
    return post("/upload?name=" + encodeURIComponent(name), new Blob([wav]), "application/octet-stream");
  }

  // ---------------------------------------------------------------------------- render

  /** Time of the render-quantum boundary nearest to `t` (suspend() works per quantum). */
  function quantumTime(t) {
    return (Math.round((t * SR) / QUANTUM) * QUANTUM) / SR;
  }

  /**
   * Render `input` through buildGraph(params). `events` = [{ time, action?, params }] run at the
   * render quantum nearest `time`: action "update" (default) calls updateGraph(graph, params),
   * "destroy" calls destroyGraph(graph), "rebuild" calls buildGraph(ctx, sameSource, params).
   * Returns { output, eventTimes, finalParams }.
   */
  function render(input, params, events) {
    var ctx = new OfflineAudioContext(1, input.length, SR);
    var buffer = ctx.createBuffer(1, input.length, SR);
    buffer.copyToChannel(input, 0);
    var src = ctx.createBufferSource();
    src.buffer = buffer;
    var graph = Gamma40Graph.buildGraph(ctx, src, params);
    src.start(0);
    var eventTimes = [];
    (events || []).forEach(function (ev) {
      var t = quantumTime(ev.time);
      ctx.suspend(t).then(function () {
        var action = ev.action || "update";
        eventTimes.push({ requested: t, actual: ctx.currentTime, action: action, params: ev.params || null });
        if (action === "destroy") Gamma40Graph.destroyGraph(graph);
        else if (action === "rebuild") graph = Gamma40Graph.buildGraph(ctx, src, ev.params);
        else Gamma40Graph.updateGraph(graph, ev.params);
        return ctx.resume();
      }).catch(function (err) {
        reportError("suspend/resume at " + t + " s failed: " + err);
      });
    });
    return ctx.startRendering().then(function (rendered) {
      return { output: rendered.getChannelData(0), eventTimes: eventTimes, finalParams: graph.params };
    });
  }

  // ----------------------------------------------------------------------------- cases

  // ---- "hot" inputs with a sample peak of exactly 1.0 (full scale), for the band-mode
  // overshoot measurement. Computed in float64, then rounded once to float32.

  function toFloat32(x) {
    var out = new Float32Array(x.length);
    for (var i = 0; i < x.length; i++) out[i] = x[i];
    return out;
  }

  function peakNormalise(x) {
    var pk = 0;
    for (var i = 0; i < x.length; i++) pk = Math.max(pk, Math.abs(x[i]));
    var out = new Float32Array(x.length);
    for (var j = 0; j < x.length; j++) out[j] = x[j] / pk;
    // The sample that defined the peak is now exactly ±1.0 in float32.
    return out;
  }

  /** White noise (RMS 0.1) times 4, hard-limited to [-1, 1]: RMS ~0.4, ~1.2 % clipped. */
  function hotWhite(n, seed) {
    var w = whiteNoise(n, seed);
    var out = new Float64Array(n);
    for (var i = 0; i < n; i++) out[i] = Math.max(-1, Math.min(1, w[i] * 4));
    return toFloat32(out);
  }

  /** Audio-band pink noise (RMS 0.1) through tanh(4x), normalised to peak 1.0. */
  function hotPink(n, seed) {
    var p = pinkNoise(n, seed);
    var out = new Float64Array(n);
    for (var i = 0; i < n; i++) out[i] = Math.tanh(4 * p[i]);
    return peakNormalise(out);
  }

  /** The steady chord normalised to peak 1.0. */
  function hotChord(n, seed) {
    return peakNormalise(chord(n, seed));
  }

  /** Impulse response (length n) of the band-pass biquad exactly as BiquadFilterNode defines it. */
  function bandpassImpulse(n, lo, hi) {
    var f0 = Math.sqrt(lo * hi);
    var q = f0 / (hi - lo);
    var w0 = (2 * Math.PI * f0) / SR;
    var alpha = Math.sin(w0) / (2 * q);
    var a0 = 1 + alpha;
    var b0 = alpha / a0, b2 = -alpha / a0, a1 = (-2 * Math.cos(w0)) / a0, a2 = (1 - alpha) / a0;
    var h = new Float64Array(n);
    var x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (var i = 0; i < n; i++) {
      var xi = i === 0 ? 1 : 0;
      var y = b0 * xi + b2 * x2 - a1 * y1 - a2 * y2;
      x2 = x1; x1 = xi; y2 = y1; y1 = y;
      h[i] = y;
    }
    return h;
  }

  /**
   * Adversarial ±1 input, constructed against the band-pass: one period (4096 samples) is the
   * sign of the time-reversed band-pass impulse response, repeated. This is NOT programme
   * material; it documents the limit of the measured band-mode trim.
   */
  function adversarial(n) {
    var P = 4096;
    var h = bandpassImpulse(P, 300, 2000);
    var out = new Float32Array(n);
    for (var i = 0; i < n; i++) out[i] = h[P - 1 - (i % P)] >= 0 ? 1 : -1;
    return out;
  }

  /** Naive (non-band-limited) full-scale square / sawtooth, peak exactly 1.0. */
  function square(n, f) {
    var out = new Float32Array(n);
    for (var i = 0; i < n; i++) out[i] = ((i * f) / SR) % 1 < 0.5 ? 1 : -1;
    return out;
  }
  function sawtooth(n, f) {
    var out = new Float32Array(n);
    for (var i = 0; i < n; i++) out[i] = 2 * (((i * f) / SR) % 1) - 1;
    return peakNormalise(out);
  }

  var WAVE_S = 10;

  var INPUTS = {
    white: { seconds: LONG_S, make: function (n) { return whiteNoise(n, 40); } },
    pink: { seconds: LONG_S, make: function (n) { return pinkNoise(n, 41); } },
    chordnoise: { seconds: SHORT_S, make: function (n) { return chordNoise(n, 42); } },
    chord: { seconds: SHORT_S, make: function (n) { return chord(n, 43); } },
    hotwhite: { seconds: SHORT_S, make: function (n) { return hotWhite(n, 44); } },
    hotpink: { seconds: SHORT_S, make: function (n) { return hotPink(n, 45); } },
    hotchord: { seconds: SHORT_S, make: function (n) { return hotChord(n, 43); } },
    adversarial: { seconds: SHORT_S, make: adversarial },
    square110: { seconds: WAVE_S, make: function (n) { return square(n, 110); } },
    saw110: { seconds: WAVE_S, make: function (n) { return sawtooth(n, 110); } },
    square440: { seconds: WAVE_S, make: function (n) { return square(n, 440); } },
    saw440: { seconds: WAVE_S, make: function (n) { return sawtooth(n, 440); } },
    square1000: { seconds: WAVE_S, make: function (n) { return square(n, 1000); } },
    saw1000: { seconds: WAVE_S, make: function (n) { return sawtooth(n, 1000); } },
  };

  var OFF_AT = 10;
  var ON_AT = 20;

  var CASES = [
    { name: "white_full_d50", input: "white", params: { mode: "full", depth: 0.5 } },
    { name: "white_band_d50", input: "white", params: { mode: "band", depth: 0.5 } },
    { name: "pink_full_d50", input: "pink", params: { mode: "full", depth: 0.5 } },
    { name: "pink_band_d50", input: "pink", params: { mode: "band", depth: 0.5 } },
    // Same as the two above with the output trim off: the trim is a constant gain, so the
    // verifier's snr_db and mod_index must not change.
    { name: "white_band_d50_notrim", input: "white", params: { mode: "band", depth: 0.5, bandTrimDb: 0 } },
    { name: "pink_band_d50_notrim", input: "pink", params: { mode: "band", depth: 0.5, bandTrimDb: 0 } },
    { name: "white_full_d50_sham37", input: "white", params: { mode: "full", depth: 0.5, freq: 37 } },
    { name: "chordnoise_full_d0", input: "chordnoise", params: { mode: "full", depth: 0 } },
    { name: "chordnoise_band_d0", input: "chordnoise", params: { mode: "band", depth: 0 } },
    { name: "chord_full_d50", input: "chord", params: { mode: "full", depth: 0.5 } },
    { name: "chord_band_d50", input: "chord", params: { mode: "band", depth: 0.5 } },
    {
      name: "toggle_chordnoise_full", input: "chordnoise", params: { mode: "full", depth: 0.5 },
      events: [{ time: OFF_AT, params: { enabled: false } }, { time: ON_AT, params: { enabled: true } }],
    },
    {
      name: "toggle_chordnoise_band", input: "chordnoise", params: { mode: "band", depth: 0.5 },
      events: [{ time: OFF_AT, params: { enabled: false } }, { time: ON_AT, params: { enabled: true } }],
    },
    {
      name: "toggle_chord_full", input: "chord", params: { mode: "full", depth: 0.5 },
      events: [{ time: OFF_AT, params: { enabled: false } }, { time: ON_AT, params: { enabled: true } }],
    },
    {
      name: "toggle_chord_band", input: "chord", params: { mode: "band", depth: 0.5 },
      events: [{ time: OFF_AT, params: { enabled: false } }, { time: ON_AT, params: { enabled: true } }],
    },
    {
      name: "modeswitch_chord", input: "chord", params: { mode: "full", depth: 0.5 },
      events: [{ time: OFF_AT, params: { mode: "band" } }, { time: ON_AT, params: { mode: "full" } }],
    },
  ];

  // Full-scale overshoot: band mode at depth 0.4 / 0.5 / 1.0 with the default output trim
  // (asserted by the runner), the same with bandTrimDb 0 (reported, to show what the trim
  // protects against), and a full-mode depth 1.0 control, on each hot input. Rendered in
  // float, so nothing clips here.
  ["hotwhite", "hotpink", "hotchord"].forEach(function (inp) {
    [0.4, 0.5, 1.0].forEach(function (d) {
      CASES.push({
        name: inp + "_band_d" + Math.round(d * 100), input: inp, hot: true, fullScale: "assert",
        params: { mode: "band", depth: d },
      });
      CASES.push({
        name: inp + "_band_d" + Math.round(d * 100) + "_notrim", input: inp, hot: true, fullScale: "info",
        params: { mode: "band", depth: d, bandTrimDb: 0 },
      });
    });
    CASES.push({ name: inp + "_full_d100", input: inp, hot: true, fullScale: "assert", params: { mode: "full", depth: 1.0 } });
  });

  // Adversarial input (report-only): default trim at 0.4 / 0.5 / 1.0, and the old 2.5 dB trim
  // at 0.4 for comparison with the audit.
  [0.4, 0.5, 1.0].forEach(function (d) {
    CASES.push({
      name: "adversarial_band_d" + Math.round(d * 100), input: "adversarial", hot: true,
      fullScale: "info", params: { mode: "band", depth: d },
    });
  });
  CASES.push({
    name: "adversarial_band_d40_trim2.5", input: "adversarial", hot: true, fullScale: "info",
    params: { mode: "band", depth: 0.4, bandTrimDb: 2.5 },
  });
  CASES.push({
    name: "adversarial_full_d100", input: "adversarial", hot: true, fullScale: "assert",
    params: { mode: "full", depth: 1.0 },
  });

  // Ordinary full-scale square and sawtooth waves (110 and 440 Hz): asserted, band mode at
  // 0.4 / 0.5 / 1.0. At 1 kHz (fundamental inside the band) reported only.
  ["square110", "saw110", "square440", "saw440"].forEach(function (inp) {
    [0.4, 0.5, 1.0].forEach(function (d) {
      CASES.push({
        name: inp + "_band_d" + Math.round(d * 100), input: inp, hot: true, fullScale: "assert",
        params: { mode: "band", depth: d },
      });
    });
  });
  ["square1000", "saw1000"].forEach(function (inp) {
    [0.4, 1.0].forEach(function (d) {
      CASES.push({
        name: inp + "_band_d" + Math.round(d * 100), input: inp, hot: true, fullScale: "info",
        params: { mode: "band", depth: d },
      });
    });
  });

  // Destroy and rebuild from the same source node: build at 0 s, destroyGraph at 10 s,
  // buildGraph(ctx, sameSource, ...) at 20 s.
  CASES.push({
    name: "rebuild_white_band_d50", input: "white", params: { mode: "band", depth: 0.5 },
    events: [
      { time: OFF_AT, action: "destroy" },
      { time: ON_AT, action: "rebuild", params: { mode: "band", depth: 0.5 } },
    ],
  });

  function run() {
    var meta = {
      sampleRate: SR,
      timeConstant: Gamma40Graph.DEFAULT_TIME_CONSTANT,
      userAgent: navigator.userAgent,
      inputs: {},
      cases: [],
    };
    var cache = {};
    var chain = Promise.resolve();

    Object.keys(INPUTS).forEach(function (key) {
      chain = chain.then(function () {
        var spec = INPUTS[key];
        var n = Math.round(spec.seconds * SR);
        var x = spec.make(n);
        cache[key] = x;
        meta.inputs[key] = { file: "in_" + key + ".wav", seconds: spec.seconds, samples: n };
        return log("generated input " + key + " (" + spec.seconds + " s)").then(function () {
          return upload("in_" + key + ".wav", x);
        });
      });
    });

    CASES.forEach(function (c) {
      chain = chain.then(function () {
        var t0 = performance.now();
        return render(cache[c.input], c.params, c.events).then(function (r) {
          var ms = performance.now() - t0;
          meta.cases.push({
            name: c.name,
            input: c.input,
            inputFile: "in_" + c.input + ".wav",
            file: c.name + ".wav",
            params: Gamma40Graph.sanitizeParams(c.params),
            hot: !!c.hot,
            fullScale: c.fullScale || null,
            events: r.eventTimes,
            finalParams: r.finalParams,
            renderMs: Math.round(ms),
          });
          return log("rendered " + c.name + " in " + Math.round(ms) + " ms").then(function () {
            return upload(c.name + ".wav", r.output);
          });
        });
      });
    });

    return chain
      .then(function () {
        var json = new Blob([JSON.stringify(meta, null, 2)]);
        return post("/upload?name=meta.json", json, "application/octet-stream");
      })
      .then(function () {
        return log("all uploads done");
      })
      .then(function () {
        statusEl.textContent = "done";
        return post("/done", "");
      });
  }

  if (typeof OfflineAudioContext === "undefined") {
    reportError("OfflineAudioContext is not available in this browser");
  } else if (typeof Gamma40Graph === "undefined") {
    reportError("Gamma40Graph not loaded (../src/graph.js)");
  } else {
    run().catch(function (err) {
      reportError(err && err.stack ? err.stack : String(err));
    });
  }
})();
