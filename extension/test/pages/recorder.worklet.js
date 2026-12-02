/*
 * Test-only AudioWorklet that records its (mono, down-mixed) input and ships Float32 blocks to
 * the page. Used by extension/test/live.js to capture what actually comes out of the
 * controller's audio graph in real time. Not part of the extension.
 *
 * Messages in:  { cmd: "start" } | { cmd: "stop" }
 * Messages out: { type: "started", frame } (context frame of the first recorded sample)
 *               { type: "chunk", data: Float32Array }
 *               { type: "stopped", frames } (total recorded samples)
 */
class Gamma40Recorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.recording = false;
    this.buf = new Float32Array(16384);
    this.fill = 0;
    this.total = 0;
    this.port.onmessage = (e) => {
      const cmd = e.data && e.data.cmd;
      if (cmd === "start") {
        this.recording = true;
        this.fill = 0;
        this.total = 0;
        this.pendingStart = true;
      } else if (cmd === "stop") {
        this.recording = false;
        this.flush();
        this.port.postMessage({ type: "stopped", frames: this.total });
      }
    };
  }

  flush() {
    if (this.fill > 0) {
      const out = this.buf.slice(0, this.fill);
      this.port.postMessage({ type: "chunk", data: out }, [out.buffer]);
      this.fill = 0;
    }
  }

  process(inputs) {
    if (!this.recording) return true;
    if (this.pendingStart) {
      this.pendingStart = false;
      this.port.postMessage({ type: "started", frame: currentFrame });
    }
    const ch = inputs[0] && inputs[0][0];
    const n = ch ? ch.length : 128;
    for (let i = 0; i < n; i++) {
      this.buf[this.fill++] = ch ? ch[i] : 0;
      if (this.fill === this.buf.length) this.flush();
    }
    this.total += n;
    return true;
  }
}

registerProcessor("gamma40-recorder", Gamma40Recorder);
