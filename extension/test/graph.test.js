// node --test extension/test/graph.test.js
"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const G = require(path.join(__dirname, "..", "src", "graph.js"));

const close = (a, b, eps = 1e-12) => Math.abs(a - b) <= eps;

// ---------------------------------------------------------------- minimal fake AudioContext

function makeFakeContext() {
  const log = { created: [], connections: [], valueSets: [], calls: [], starts: [], stops: [], disconnects: [] };
  let nextId = 0;

  function makeParam(owner, name, initial) {
    const param = {
      kind: "AudioParam",
      label: `${owner.label}.${name}`,
      _value: initial,
      get value() {
        return this._value;
      },
      set value(v) {
        this._value = v;
        log.valueSets.push({ param: this.label, value: v });
      },
    };
    for (const m of ["setValueAtTime", "setTargetAtTime", "cancelScheduledValues",
      "linearRampToValueAtTime", "exponentialRampToValueAtTime", "cancelAndHoldAtTime"]) {
      param[m] = (...args) => {
        log.calls.push({ param: param.label, method: m, args });
        return param;
      };
    }
    return param;
  }

  function makeNode(type) {
    const node = { kind: "AudioNode", type: undefined, nodeType: type, label: `${type}#${nextId++}` };
    node.connect = (target) => {
      log.connections.push({ from: node.label, to: target.label });
      return target;
    };
    node.disconnect = (...args) => {
      if (node.throwOnDisconnect) throw new Error("InvalidAccessError: not connected");
      log.disconnects.push({ from: node.label, args, to: args[0] && args[0].label });
    };
    log.created.push(node.label);
    return node;
  }

  const ctx = {
    currentTime: 0,
    destination: { label: "destination", kind: "AudioDestinationNode" },
    createGain() {
      const n = makeNode("Gain");
      n.gain = makeParam(n, "gain", 1);
      return n;
    },
    createBiquadFilter() {
      const n = makeNode("Biquad");
      n.type = "lowpass";
      n.frequency = makeParam(n, "frequency", 350);
      n.Q = makeParam(n, "Q", 1);
      n.gain = makeParam(n, "gain", 0);
      return n;
    },
    createOscillator() {
      const n = makeNode("Osc");
      n.type = "sine";
      n.frequency = makeParam(n, "frequency", 440);
      n.detune = makeParam(n, "detune", 0);
      n.start = (...args) => log.starts.push({ node: n.label, args });
      n.stop = (...args) => log.stops.push({ node: n.label, args });
      return n;
    },
  };
  const source = { label: "source", kind: "AudioNode" };
  source.connect = (target) => {
    log.connections.push({ from: "source", to: target.label });
    return target;
  };
  source.disconnect = (...args) => log.disconnects.push({ from: "source", args, to: args[0] && args[0].label });
  return { ctx, source, log };
}

// ------------------------------------------------------------------------- targetValues

test("DEFAULTS match the contract", () => {
  assert.deepEqual(
    { ...G.DEFAULTS, band: [...G.DEFAULTS.band] },
    { enabled: true, depth: 0.4, mode: "band", freq: 40, band: [300, 2000], bandTrimDb: 3 },
  );
});

test("targetValues: full mode", () => {
  const t = G.targetValues({ mode: "full", depth: 0.5 });
  assert.equal(t.dryGain, 0.75);
  assert.equal(t.lfoDry, 0.25);
  assert.equal(t.wetGain, 0);
  assert.equal(t.lfoWet, 0);
  assert.equal(t.lfoFreq, 40);
  assert.ok(close(t.bandFreq, Math.sqrt(300 * 2000)));
  assert.ok(close(t.bandQ, Math.sqrt(300 * 2000) / 1700));
});

test("targetValues: band mode with bandTrimDb 0 reproduces the untrimmed values", () => {
  const t = G.targetValues({ mode: "band", depth: 0.5, band: [500, 1500], freq: 37, bandTrimDb: 0 });
  assert.equal(t.dryGain, 1);
  assert.equal(t.lfoDry, 0);
  assert.equal(t.wetGain, -0.25);
  assert.equal(t.lfoWet, 0.25);
  assert.equal(t.lfoFreq, 37);
  assert.ok(close(t.bandFreq, Math.sqrt(500 * 1500)));
  assert.ok(close(t.bandQ, Math.sqrt(500 * 1500) / 1000));
});

test("targetValues: gain swings stay within [1-d, 1] (full) and [-d, 0] (band)", () => {
  for (const d of [0, 0.1, 0.4, 0.5, 1]) {
    const f = G.targetValues({ mode: "full", depth: d });
    assert.ok(close(f.dryGain - f.lfoDry, 1 - d) && close(f.dryGain + f.lfoDry, 1));
    const b = G.targetValues({ mode: "band", depth: d, bandTrimDb: 0 });
    assert.ok(close(b.wetGain - b.lfoWet, -d) && close(b.wetGain + b.lfoWet, 0));
    assert.equal(b.dryGain, 1);
    // With the default trim both paths are scaled by c = dryGain: swing c·[-d, 0].
    const bt = G.targetValues({ mode: "band", depth: d });
    const c = bt.dryGain;
    assert.ok(c > 0 && c <= 1);
    assert.ok(close(bt.wetGain - bt.lfoWet, -c * d) && close(bt.wetGain + bt.lfoWet, 0));
  }
});

test("targetValues: enabled false gives identity in both modes", () => {
  for (const mode of ["full", "band"]) {
    const t = G.targetValues({ mode, depth: 0.9, enabled: false });
    assert.equal(t.dryGain, 1);
    assert.equal(t.lfoDry, 0);
    assert.ok(Object.is(t.wetGain, 0), "wetGain must be +0, not -0");
    assert.equal(t.lfoWet, 0);
  }
});

test("targetValues: depth 0 gives exactly zero modulation terms", () => {
  for (const mode of ["full", "band"]) {
    const t = G.targetValues({ mode, depth: 0 });
    assert.equal(t.dryGain, 1);
    assert.equal(t.lfoDry, 0);
    assert.ok(Object.is(t.wetGain, 0));
    assert.equal(t.lfoWet, 0);
  }
});

test("targetValues: depth is clamped to [0, 1]", () => {
  assert.equal(G.targetValues({ mode: "full", depth: 7 }).lfoDry, 0.5);
  assert.equal(G.targetValues({ mode: "full", depth: -3 }).lfoDry, 0);
  assert.equal(G.targetValues({ mode: "band", depth: 1.5, bandTrimDb: 0 }).wetGain, -0.5);
  assert.equal(G.targetValues({ mode: "band", depth: 1.5 }).wetGain, G.targetValues({ mode: "band", depth: 1 }).wetGain);
});

test("targetValues: bad input is sanitised, never throws", () => {
  const D = G.targetValues({});
  const cases = [
    undefined, null, 42, "x", [],
    { depth: NaN }, { depth: Infinity }, { depth: "0.5" }, { depth: null },
    { mode: "loud" }, { mode: 3 },
    { freq: NaN }, { freq: -40 }, { freq: 0 }, { freq: "40" },
    { band: [2000, 300] }, { band: [500, 500] }, { band: [0, 100] }, { band: [NaN, 100] },
    { band: [100] }, { band: "300-2000" }, { band: null },
    { enabled: "yes" }, { enabled: 1 },
  ];
  for (const c of cases) {
    const t = G.targetValues(c);
    for (const k of Object.keys(t)) assert.ok(Number.isFinite(t[k]), `${k} finite for ${JSON.stringify(c)}`);
    assert.deepEqual(t, D, `falls back to defaults for ${JSON.stringify(c)}`);
  }
  assert.equal(G.targetValues({ freq: 1e9 }).lfoFreq, 20000);
});

test("targetValues: DEFAULTS merge field by field", () => {
  const t = G.targetValues({ mode: "full" });
  assert.equal(t.lfoDry, 0.2); // default depth 0.4
  assert.equal(t.lfoFreq, 40);
  const t2 = G.targetValues({ depth: 0.6 });
  assert.ok(close(t2.wetGain, -0.24384915484922975, 1e-15)); // default mode band, default trim
  assert.ok(close(t2.dryGain, 0.8128305161640992, 1e-15));
  assert.ok(close(t2.bandFreq, Math.sqrt(300 * 2000)));
  assert.deepEqual([...G.DEFAULTS.band], [300, 2000], "DEFAULTS not mutated");
});

// ------------------------------------------------------------------- buildGraph topology

test("buildGraph: exact contract topology, values set with .value, LFO started once", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, { mode: "full", depth: 0.5 });
  const n = g.nodes;
  assert.equal(g.ctx, ctx);
  assert.equal(g.source, source);
  assert.deepEqual(Object.keys(n).sort(), ["bandpass", "dryGain", "lfo", "lfoDry", "lfoWet", "wetGain"]);
  assert.equal(n.bandpass.type, "bandpass");
  assert.equal(n.lfo.type, "sine");
  assert.equal(log.created.length, 6, "exactly six nodes: one biquad, one oscillator, four gains");
  assert.equal(log.created.filter((l) => l.startsWith("Biquad")).length, 1);

  const L = (x) => x.label;
  const expected = [
    ["source", L(n.dryGain)],
    ["source", L(n.bandpass)],
    [L(n.bandpass), L(n.wetGain)],
    [L(n.dryGain), "destination"],
    [L(n.wetGain), "destination"],
    [L(n.lfo), L(n.lfoDry)],
    [L(n.lfo), L(n.lfoWet)],
    [L(n.lfoDry), L(n.dryGain) + ".gain"],
    [L(n.lfoWet), L(n.wetGain) + ".gain"],
  ].map(([from, to]) => `${from} -> ${to}`).sort();
  assert.deepEqual(log.connections.map((c) => `${c.from} -> ${c.to}`).sort(), expected);

  assert.equal(log.starts.length, 1);
  assert.equal(log.calls.length, 0, "buildGraph uses plain .value assignments only");
  assert.equal(n.dryGain.gain.value, 0.75);
  assert.equal(n.lfoDry.gain.value, 0.25);
  assert.equal(n.wetGain.gain.value, 0);
  assert.equal(n.lfoWet.gain.value, 0);
  assert.equal(n.lfo.frequency.value, 40);
  assert.ok(close(n.bandpass.frequency.value, Math.sqrt(600000)));
  assert.ok(close(n.bandpass.Q.value, Math.sqrt(600000) / 1700));
  assert.equal(log.valueSets.length, 7);
  assert.deepEqual(g.params, { enabled: true, depth: 0.5, mode: "full", freq: 40, band: [300, 2000], bandTrimDb: 3 });
});

test("buildGraph: custom destination and DEFAULTS fallback", () => {
  const { ctx, source, log } = makeFakeContext();
  const dest = { label: "myDest" };
  const g = G.buildGraph(ctx, source, undefined, dest);
  assert.equal(log.connections.filter((c) => c.to === "myDest").length, 2);
  assert.equal(log.connections.filter((c) => c.to === "destination").length, 0);
  assert.deepEqual(g.params, { enabled: true, depth: 0.4, mode: "band", freq: 40, band: [300, 2000], bandTrimDb: 3 });
  assert.ok(close(g.nodes.wetGain.gain.value, -0.17419271799121613, 1e-15));
  assert.ok(close(g.nodes.lfoWet.gain.value, 0.17419271799121613, 1e-15));
  assert.ok(close(g.nodes.dryGain.gain.value, 0.8709635899560806, 1e-15));
});

test("buildGraph: depth 0 gives identity values", () => {
  const { ctx, source } = makeFakeContext();
  for (const mode of ["full", "band"]) {
    const g = G.buildGraph(ctx, source, { mode, depth: 0 });
    assert.equal(g.nodes.dryGain.gain.value, 1);
    assert.equal(g.nodes.lfoDry.gain.value, 0);
    assert.equal(g.nodes.wetGain.gain.value, 0);
    assert.equal(g.nodes.lfoWet.gain.value, 0);
  }
});

// -------------------------------------------------------------------------- updateGraph

function scheduledByParam(log, from = 0) {
  const by = {};
  for (const c of log.calls.slice(from)) (by[c.param] = by[c.param] || []).push(c);
  return by;
}

test("updateGraph: cancel -> anchor -> setTargetAtTime on every param, no topology change", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, { mode: "full", depth: 0.5 });
  const nConn = log.connections.length;
  ctx.currentTime = 2.5;
  const ret = G.updateGraph(g, { depth: 0.2 });
  assert.equal(ret, g);
  const by = scheduledByParam(log);
  const params = [
    [g.nodes.dryGain.gain, 0.9], [g.nodes.lfoDry.gain, 0.1], [g.nodes.wetGain.gain, 0],
    [g.nodes.lfoWet.gain, 0], [g.nodes.lfo.frequency, 40],
    [g.nodes.bandpass.frequency, Math.sqrt(600000)], [g.nodes.bandpass.Q, Math.sqrt(600000) / 1700],
  ];
  assert.equal(Object.keys(by).length, 7);
  for (const [p, target] of params) {
    const calls = by[p.label];
    assert.deepEqual(calls.map((c) => c.method), ["cancelScheduledValues", "setValueAtTime", "setTargetAtTime"], p.label);
    assert.deepEqual(calls[0].args, [2.5]);
    assert.equal(calls[1].args[1], 2.5);
    assert.equal(calls[1].args[0], p.value, "anchors at the current (settled) value");
    assert.ok(close(calls[2].args[0], target), `${p.label} target`);
    assert.equal(calls[2].args[1], 2.5);
    assert.equal(calls[2].args[2], 0.03, "default time constant");
  }
  assert.equal(log.connections.length, nConn, "no new connections");
  assert.equal(log.disconnects.length, 0, "never disconnects");
  assert.equal(log.starts.length, 1, "LFO not started again");
  assert.equal(g.params.mode, "full", "unspecified fields keep previous values");
  assert.equal(g.params.depth, 0.2);
});

test("updateGraph: anchors mid-ramp at the exact exponential value", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, { mode: "full", depth: 0.5 });
  ctx.currentTime = 1;
  G.updateGraph(g, { enabled: false }, { timeConstant: 0.1 });
  const from = log.calls.length;
  ctx.currentTime = 1.1; // one time constant later
  G.updateGraph(g, { enabled: true }, { timeConstant: 0.1 });
  const by = scheduledByParam(log, from);
  const anchor = by[g.nodes.dryGain.gain.label][1].args[0];
  const expected = 1 + (0.75 - 1) * Math.exp(-1);
  assert.ok(close(anchor, expected, 1e-12), `${anchor} vs ${expected}`);
  assert.equal(by[g.nodes.dryGain.gain.label][2].args[0], 0.75);
  assert.equal(by[g.nodes.dryGain.gain.label][2].args[2], 0.1);
});

test("updateGraph: disabling and switching mode only change targets", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, { mode: "full", depth: 0.5 });
  const nConn = log.connections.length;
  const nodesBefore = { ...g.nodes };

  ctx.currentTime = 1;
  let from = log.calls.length;
  G.updateGraph(g, { enabled: false });
  let by = scheduledByParam(log, from);
  const target = (p) => by[p.label][2].args[0];
  assert.equal(target(g.nodes.dryGain.gain), 1);
  assert.equal(target(g.nodes.lfoDry.gain), 0);
  assert.equal(target(g.nodes.wetGain.gain), 0);
  assert.equal(target(g.nodes.lfoWet.gain), 0);
  assert.equal(g.params.enabled, false);
  assert.equal(g.params.depth, 0.5, "depth remembered while disabled");

  ctx.currentTime = 2;
  from = log.calls.length;
  G.updateGraph(g, { enabled: true, mode: "band" });
  by = scheduledByParam(log, from);
  assert.ok(close(target(g.nodes.dryGain.gain), 0.841395141645195, 1e-15));
  assert.equal(target(g.nodes.lfoDry.gain), 0);
  assert.ok(close(target(g.nodes.wetGain.gain), -0.21034878541129876, 1e-15));
  assert.ok(close(target(g.nodes.lfoWet.gain), 0.21034878541129876, 1e-15));

  // band -> full and band -> disabled are target changes only, too
  ctx.currentTime = 3;
  from = log.calls.length;
  G.updateGraph(g, { mode: "full" });
  by = scheduledByParam(log, from);
  assert.equal(target(g.nodes.dryGain.gain), 0.75);
  assert.equal(target(g.nodes.lfoDry.gain), 0.25);
  assert.equal(target(g.nodes.wetGain.gain), 0);
  assert.equal(target(g.nodes.lfoWet.gain), 0);
  ctx.currentTime = 4;
  G.updateGraph(g, { mode: "band" });
  ctx.currentTime = 5;
  from = log.calls.length;
  G.updateGraph(g, { enabled: false });
  by = scheduledByParam(log, from);
  assert.equal(target(g.nodes.dryGain.gain), 1, "disabled band mode ramps the trim back to exactly 1");
  assert.equal(target(g.nodes.wetGain.gain), 0);
  assert.equal(target(g.nodes.lfoWet.gain), 0);

  assert.equal(log.connections.length, nConn);
  assert.equal(log.disconnects.length, 0);
  assert.equal(log.starts.length, 1);
  assert.equal(log.created.length, 6, "no nodes created by updates");
  assert.equal(log.stops.length, 0, "updateGraph never stops the LFO");
  for (const k of Object.keys(nodesBefore)) assert.equal(g.nodes[k], nodesBefore[k]);
});

test("updateGraph: bad params and bad opts never throw and keep previous values", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, { mode: "full", depth: 0.5, band: [400, 1600] });
  ctx.currentTime = 1;
  G.updateGraph(g, { depth: NaN, mode: "?", band: [5, 1], freq: -1 }, { timeConstant: -4 });
  assert.deepEqual(g.params, { enabled: true, depth: 0.5, mode: "full", freq: 40, band: [400, 1600], bandTrimDb: 3 });
  const tcs = log.calls.filter((c) => c.method === "setTargetAtTime").map((c) => c.args[2]);
  assert.ok(tcs.length === 7 && tcs.every((tc) => tc === 0.03));
  for (const c of log.calls) for (const a of c.args) assert.ok(Number.isFinite(a));
  assert.equal(G.updateGraph(null, {}), null);
  G.updateGraph(g, null);
  assert.equal(g.params.depth, 0.5);
});

// ---------------------------------------------------------------------- band-mode output trim

test("targetValues: band mode with the default 3.0 dB/depth trim, exact numbers", () => {
  const expected = {
    0: { c: 1, w: 0 },
    0.4: { c: 0.8709635899560806, w: 0.17419271799121613 },
    0.5: { c: 0.841395141645195, w: 0.21034878541129876 },
    1: { c: 0.7079457843841379, w: 0.35397289219206896 },
  };
  for (const [d, e] of Object.entries(expected)) {
    const t = G.targetValues({ mode: "band", depth: Number(d) });
    assert.ok(close(t.dryGain, e.c, 1e-15), `dryGain d=${d}: ${t.dryGain}`);
    assert.ok(close(t.wetGain, -e.w, 1e-15), `wetGain d=${d}: ${t.wetGain}`);
    assert.ok(close(t.lfoWet, e.w, 1e-15), `lfoWet d=${d}: ${t.lfoWet}`);
    assert.equal(t.lfoDry, 0);
    assert.ok(close(t.outputTrimDb, 3 * Number(d), 1e-15));
  }
  const t0 = G.targetValues({ mode: "band", depth: 0 });
  assert.equal(t0.dryGain, 1, "depth 0 is exactly transparent");
  assert.ok(Object.is(t0.wetGain, 0));
  assert.equal(t0.lfoWet, 0);
  const off = G.targetValues({ mode: "band", depth: 1, enabled: false });
  assert.equal(off.dryGain, 1);
  assert.ok(Object.is(off.wetGain, 0));
  assert.equal(off.outputTrimDb, 0);
});

test("targetValues: custom bandTrimDb and its sanitising", () => {
  const t6 = G.targetValues({ mode: "band", depth: 0.5, bandTrimDb: 6 });
  assert.ok(close(t6.dryGain, Math.pow(10, -3 / 20), 1e-15));
  assert.ok(close(t6.lfoWet, Math.pow(10, -3 / 20) * 0.25, 1e-15));
  assert.equal(G.sanitizeParams({ bandTrimDb: 100 }).bandTrimDb, 12, "capped at 12 dB");
  for (const bad of [-1, NaN, Infinity, -Infinity, "3", null, true, [2]]) {
    assert.equal(G.sanitizeParams({ bandTrimDb: bad }).bandTrimDb, 3, `bad ${String(bad)} -> default`);
    assert.deepEqual(G.targetValues({ mode: "band", depth: 0.5, bandTrimDb: bad }),
      G.targetValues({ mode: "band", depth: 0.5 }));
  }
  assert.equal(G.sanitizeParams({ bandTrimDb: 0 }).bandTrimDb, 0, "0 disables the trim");
  assert.equal(G.sanitizeParams({}, { ...G.sanitizeParams({}), bandTrimDb: 4 }).bandTrimDb, 4,
    "falls back to the previous value in updates");
});

test("targetValues: full mode is unaffected by bandTrimDb", () => {
  for (const tr of [0, 2.5, 12]) {
    for (const d of [0, 0.4, 1]) {
      const t = G.targetValues({ mode: "full", depth: d, bandTrimDb: tr });
      assert.equal(t.dryGain, 1 - d / 2);
      assert.equal(t.lfoDry, d / 2);
      assert.equal(t.wetGain, 0);
      assert.equal(t.lfoWet, 0);
      assert.equal(t.outputTrimDb, 0);
    }
  }
});

test("updateGraph: bandTrimDb is kept across updates and only changes targets", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, { mode: "band", depth: 0.5, bandTrimDb: 0 });
  assert.equal(g.nodes.dryGain.gain.value, 1);
  ctx.currentTime = 1;
  G.updateGraph(g, { depth: 0.4 });
  assert.equal(g.params.bandTrimDb, 0, "previous trim kept");
  const last = log.calls.filter((c) => c.method === "setTargetAtTime" && c.param === g.nodes.dryGain.gain.label).at(-1);
  assert.equal(last.args[0], 1);
  G.updateGraph(g, { bandTrimDb: 3 });
  const last2 = log.calls.filter((c) => c.method === "setTargetAtTime" && c.param === g.nodes.dryGain.gain.label).at(-1);
  assert.ok(close(last2.args[0], 0.8709635899560806, 1e-15));
  assert.equal(log.disconnects.length, 0);
  assert.equal(log.starts.length, 1);
  assert.equal(log.created.length, 6);
});

// ---------------------------------------------------------------------------- destroyGraph

const connKey = (c) => `${c.from} -> ${c.to}`;

test("DEFAULTS.bandTrimDb is 3.0", () => {
  assert.equal(G.DEFAULTS.bandTrimDb, 3);
});

test("destroyGraph: undoes every connection buildGraph made, stops the LFO once", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, { mode: "band", depth: 0.5 });
  const made = log.connections.map(connKey).sort();
  assert.equal(made.length, 9);
  const ret = G.destroyGraph(g);
  assert.equal(ret, g);
  assert.equal(g.destroyed, true);
  assert.equal(log.stops.length, 1, "LFO stopped once");
  assert.equal(log.stops[0].node, g.nodes.lfo.label);
  for (const d of log.disconnects) assert.equal(d.args.length, 1, `targeted disconnect only (${d.from})`);
  assert.deepEqual(log.disconnects.map(connKey).sort(), made, "one matching disconnect per connection");
  assert.equal(log.disconnects.filter((d) => d.from === "source").length, 2);
});

test("destroyGraph: idempotent, never throws, handles garbage", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, {});
  G.destroyGraph(g);
  const n = log.disconnects.length;
  G.destroyGraph(g);
  G.destroyGraph(g);
  assert.equal(log.disconnects.length, n, "second call does nothing");
  assert.equal(log.stops.length, 1);
  for (const bad of [null, undefined, 3, "g", {}, { nodes: null }]) {
    assert.doesNotThrow(() => G.destroyGraph(bad));
  }
});

test("destroyGraph: a throwing disconnect/stop does not stop the rest of the teardown", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, {});
  g.nodes.lfo.stop = () => {
    throw new Error("InvalidStateError");
  };
  g.nodes.bandpass.throwOnDisconnect = true;
  g.nodes.dryGain.throwOnDisconnect = true;
  assert.doesNotThrow(() => G.destroyGraph(g));
  assert.equal(g.destroyed, true);
  // 9 connections, two of them owned by throwing nodes -> 7 recorded disconnects
  assert.equal(log.disconnects.length, 7);
  assert.ok(log.disconnects.some((d) => d.from === g.nodes.lfoWet.label));
});

test("updateGraph after destroyGraph schedules nothing", () => {
  const { ctx, source, log } = makeFakeContext();
  const g = G.buildGraph(ctx, source, { mode: "full", depth: 0.5 });
  G.destroyGraph(g);
  const nCalls = log.calls.length;
  ctx.currentTime = 3;
  assert.equal(G.updateGraph(g, { depth: 0.1, mode: "band" }), g);
  assert.equal(log.calls.length, nCalls);
  assert.equal(g.params.depth, 0.5, "params untouched");
  assert.equal(log.connections.length, 9);
});

test("build -> destroy -> build on the same source behaves like a first build", () => {
  const first = makeFakeContext();
  const g0 = G.buildGraph(first.ctx, first.source, { mode: "band", depth: 0.5 });
  const shape = (log, g) => log.connections.map((c) => {
    const names = Object.fromEntries(Object.entries(g.nodes).map(([k, v]) => [v.label, k]));
    const nm = (l) => (l === "source" || l === "destination" ? l : names[l] || names[l.replace(/\.gain$/, "")] + ".gain");
    return `${nm(c.from)} -> ${nm(c.to)}`;
  }).sort();
  const expected = shape(first.log, g0);

  const { ctx, source, log } = makeFakeContext();
  const g1 = G.buildGraph(ctx, source, { mode: "band", depth: 0.5 });
  ctx.currentTime = 10;
  G.destroyGraph(g1);
  const before = { conn: log.connections.length, created: log.created.length, starts: log.starts.length, sets: log.valueSets.length };
  ctx.currentTime = 20;
  const g2 = G.buildGraph(ctx, source, { mode: "band", depth: 0.5 });
  const fresh = { connections: log.connections.slice(before.conn) };
  assert.deepEqual(shape(fresh, g2), expected, "same topology as a first build");
  assert.equal(log.created.length - before.created, 6);
  assert.equal(log.starts.length - before.starts, 1, "new LFO started once");
  assert.equal(log.valueSets.length - before.sets, 7);
  assert.equal(g2.destroyed, false);
  for (const k of Object.keys(g2.nodes)) assert.notEqual(g2.nodes[k], g1.nodes[k], "all new nodes");
  for (const k of ["dryGain", "wetGain", "lfoWet"]) {
    assert.equal(g2.nodes[k].gain.value, g0.nodes[k].gain.value);
  }
  // updates on the new graph work, on the old one they do nothing
  const n = log.calls.length;
  G.updateGraph(g1, { depth: 0 });
  assert.equal(log.calls.length, n);
  G.updateGraph(g2, { depth: 0 });
  assert.equal(log.calls.length, n + 21);
});
