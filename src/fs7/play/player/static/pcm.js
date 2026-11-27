// FS7 release player: the core's sound, read for the speakers (T306). Shared by
// the AudioWorklet (audio-worklet.js) and the ScriptProcessor fallback in the
// page (browsers without AudioWorklet), so both behave the same:
// * input: 44.1 kHz s16 stereo from the emulator worker, through a
//   SharedArrayBuffer ring, or chunks posted on a MessagePort without one;
// * resampled to the device rate (iOS often runs at 48 kHz) with 4-point cubic
//   (Hermite) interpolation, not just linear;
// * starts once ~33 ms are queued, counts underruns (a block that ran dry after
//   playback started) and the peak level (headless checks: sound reached the
//   speakers' input, not just the worker).
class Fs7PcmSource {
  constructor(rate, deviceRate, sab) {
    this.step = rate / deviceRate;
    this.pos = 0;
    this.l = new Float32Array(4); this.r = new Float32Array(4);   // x[-1], x[0], x[1], x[2]
    this.under = 0; this.started = false; this.played = 0; this.peak = 0; this.blocks = 0;
    if (sab) {
      this.idx = new Int32Array(sab, 0, 2);
      this.buf = new Int16Array(sab, 8);
      this.size = this.buf.length;
    } else {
      this.q = []; this.qoff = 0; this.qn = 0;
    }
  }
  push(chunk) { this.q.push(chunk); this.qn += chunk.length; }
  avail() {
    if (this.idx) { const w = Atomics.load(this.idx, 0), r = Atomics.load(this.idx, 1); return (w - r + this.size) % this.size; }
    return this.qn;
  }
  // shift the next input pair into the window; false when dry
  next() {
    let L, R;
    if (this.idx) {
      const w = Atomics.load(this.idx, 0);
      let r = Atomics.load(this.idx, 1);
      if (r === w) return false;
      L = this.buf[r]; R = this.buf[r + 1];
      Atomics.store(this.idx, 1, (r + 2) % this.size);
    } else {
      if (!this.qn) return false;
      const c = this.q[0];
      L = c[this.qoff]; R = c[this.qoff + 1];
      this.qoff += 2; this.qn -= 2;
      if (this.qoff >= c.length) { this.q.shift(); this.qoff = 0; }
    }
    const l = this.l, r = this.r;
    l[0] = l[1]; l[1] = l[2]; l[2] = l[3]; l[3] = L / 32768;
    r[0] = r[1]; r[1] = r[2]; r[2] = r[3]; r[3] = R / 32768;
    this.played += 2;
    return true;
  }
  // fill n samples of L and R (R may be L for mono output); returns whether it ran dry
  fill(L, R, n) {
    this.blocks++;
    if (!this.started && this.avail() >= 1470 * 2) this.started = true;
    let dry = false;
    const l = this.l, r = this.r;
    for (let i = 0; i < n; i++) {
      if (!this.started || dry) { L[i] = 0; if (R !== L) R[i] = 0; continue; }
      const f = this.pos;
      let a = herm(l[0], l[1], l[2], l[3], f), b = herm(r[0], r[1], r[2], r[3], f);
      if (a > 1) a = 1; else if (a < -1) a = -1;
      if (b > 1) b = 1; else if (b < -1) b = -1;
      if (R === L) { L[i] = (a + b) * 0.5; } else { L[i] = a; R[i] = b; }
      const m = a > 0 ? a : -a;
      if (m > this.peak) this.peak = m;
      this.pos += this.step;
      while (this.pos >= 1) {
        this.pos -= 1;
        if (!this.next()) { dry = true; break; }
      }
    }
    if (dry && this.started) { this.under++; this.started = this.avail() >= 1470 * 2; }
    return dry;
  }
  report() { const r = { under: this.under, blocks: this.blocks, avail: this.avail(), peak: this.peak, played: this.played }; this.peak = 0; return r; }
}

function herm(xm1, x0, x1, x2, t) {
  const c1 = 0.5 * (x1 - xm1);
  const c2 = xm1 - 2.5 * x0 + 2 * x1 - 0.5 * x2;
  const c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
  return ((c3 * t + c2) * t + c1) * t + x0;
}

if (typeof globalThis !== "undefined") globalThis.Fs7PcmSource = Fs7PcmSource;
