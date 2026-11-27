// Final Seinfeld 7: 44.1 kHz s16 stereo PCM source.
// Shared by the AudioWorklet and the ScriptProcessor fallback.
// - Batches SharedArrayBuffer atomic cursor updates once per render quantum.
// - Fast-paths exact 44.1 kHz playback (zero resampling overhead).
// - Uses 4-point cubic Hermite resampling on 48 kHz devices (iOS/Android/BT).
// - Applies a 64-sample (~1.4 ms) de-click ramp on startup and underruns.
"use strict";

const INV_32768 = 1 / 32768;
const RAMP_STEP = 1 / 64;
const START_THRESH = 1470 * 2; // ~33 ms stereo s16 samples

class Fs7PcmSource {
  constructor(rate, deviceRate, sab) {
    this.step = rate / deviceRate;
    this.exact = Math.abs(this.step - 1) < 1e-6;
    this.pos = 0;
    this.l = new Float32Array(4);
    this.r = new Float32Array(4);
    this.under = 0;
    this.started = false;
    this.played = 0;
    this.blocks = 0;
    this.gain = 0;
    this.lastL = 0;
    this.lastR = 0;
    if (sab) {
      this.idx = new Int32Array(sab, 0, 2);
      this.buf = new Int16Array(sab, 8);
      this.size = this.buf.length;
    } else {
      this.q = [];
      this.qoff = 0;
      this.qn = 0;
    }
  }

  push(chunk) {
    this.q.push(chunk);
    this.qn += chunk.length;
  }

  avail() {
    if (this.idx) {
      const w = Atomics.load(this.idx, 0);
      const r = Atomics.load(this.idx, 1);
      return (w - r + this.size) % this.size;
    }
    return this.qn;
  }

  _nextPort(l, r) {
    if (!this.qn) return false;
    const c = this.q[0];
    const sL = c[this.qoff] * INV_32768;
    const sR = c[this.qoff + 1] * INV_32768;
    this.qoff += 2;
    this.qn -= 2;
    if (this.qoff >= c.length) {
      this.q.shift();
      this.qoff = 0;
    }
    l[0] = l[1]; l[1] = l[2]; l[2] = l[3]; l[3] = sL;
    r[0] = r[1]; r[1] = r[2]; r[2] = r[3]; r[3] = sR;
    this.played += 2;
    return true;
  }

  fill(L, R, n) {
    this.blocks++;
    const mono = R === L;
    const idx = this.idx;
    const buf = this.buf;
    const size = this.size;
    let w = 0, r = 0, consumed = 0;
    let avail;
    if (idx) {
      w = Atomics.load(idx, 0);
      r = Atomics.load(idx, 1);
      avail = (w - r + size) % size;
    } else {
      avail = this.qn;
    }

    if (!this.started && avail >= START_THRESH) this.started = true;

    let dry = false;
    let gain = this.gain;
    let lastL = this.lastL;
    let lastR = this.lastR;

    if (!this.started) {
      for (let i = 0; i < n; i++) {
        if (gain > 0) {
          gain = gain > RAMP_STEP ? gain - RAMP_STEP : 0;
          const a = lastL * gain, b = lastR * gain;
          if (mono) L[i] = (a + b) * 0.5; else { L[i] = a; R[i] = b; }
        } else {
          L[i] = 0;
          if (!mono) R[i] = 0;
        }
      }
      this.gain = gain;
      return false;
    }

    if (this.exact) {
      // Fast path: 1:1 native 44.1 kHz playback, zero interpolation cost.
      for (let i = 0; i < n; i++) {
        let a, b;
        if (!dry) {
          if (idx) {
            if (r === w) {
              dry = true;
            } else {
              a = buf[r] * INV_32768;
              b = buf[r + 1] * INV_32768;
              r += 2;
              if (r >= size) r = 0;
              consumed += 2;
            }
          } else {
            if (!this.qn) {
              dry = true;
            } else {
              const c = this.q[0];
              a = c[this.qoff] * INV_32768;
              b = c[this.qoff + 1] * INV_32768;
              this.qoff += 2;
              this.qn -= 2;
              if (this.qoff >= c.length) { this.q.shift(); this.qoff = 0; }
              this.played += 2;
            }
          }
        }
        if (dry) {
          if (gain > 0) {
            gain = gain > RAMP_STEP ? gain - RAMP_STEP : 0;
            a = lastL * gain; b = lastR * gain;
            if (mono) L[i] = (a + b) * 0.5; else { L[i] = a; R[i] = b; }
          } else {
            L[i] = 0;
            if (!mono) R[i] = 0;
          }
          continue;
        }
        lastL = a; lastR = b;
        if (gain < 1) {
          gain += RAMP_STEP;
          if (gain > 1) gain = 1;
          a *= gain; b *= gain;
        }
        if (mono) L[i] = (a + b) * 0.5; else { L[i] = a; R[i] = b; }
      }
    } else {
      // 4-point cubic Hermite resampling (e.g. 44.1 kHz -> 48 kHz on iOS/Android).
      const l = this.l, rr = this.r;
      let pos = this.pos;
      const step = this.step;
      for (let i = 0; i < n; i++) {
        if (dry) {
          if (gain > 0) {
            gain = gain > RAMP_STEP ? gain - RAMP_STEP : 0;
            const a = lastL * gain, b = lastR * gain;
            if (mono) L[i] = (a + b) * 0.5; else { L[i] = a; R[i] = b; }
          } else {
            L[i] = 0;
            if (!mono) R[i] = 0;
          }
          continue;
        }
        let a = herm(l[0], l[1], l[2], l[3], pos);
        let b = herm(rr[0], rr[1], rr[2], rr[3], pos);
        if (a > 1) a = 1; else if (a < -1) a = -1;
        if (b > 1) b = 1; else if (b < -1) b = -1;
        lastL = a; lastR = b;
        if (gain < 1) {
          gain += RAMP_STEP;
          if (gain > 1) gain = 1;
          a *= gain; b *= gain;
        }
        if (mono) L[i] = (a + b) * 0.5; else { L[i] = a; R[i] = b; }
        pos += step;
        while (pos >= 1) {
          pos -= 1;
          if (idx) {
            if (r === w) { dry = true; break; }
            const sL = buf[r] * INV_32768;
            const sR = buf[r + 1] * INV_32768;
            r += 2;
            if (r >= size) r = 0;
            consumed += 2;
            l[0] = l[1]; l[1] = l[2]; l[2] = l[3]; l[3] = sL;
            rr[0] = rr[1]; rr[1] = rr[2]; rr[2] = rr[3]; rr[3] = sR;
          } else if (!this._nextPort(l, rr)) {
            dry = true;
            break;
          }
        }
      }
      this.pos = pos;
    }

    if (idx && consumed > 0) {
      Atomics.store(idx, 1, r);
      this.played += consumed;
    }
    this.gain = gain;
    this.lastL = lastL;
    this.lastR = lastR;

    if (dry && this.started) {
      this.under++;
      const rem = idx ? (w - r + size) % size : this.qn;
      this.started = rem >= START_THRESH;
    }
    return dry;
  }
}

function herm(xm1, x0, x1, x2, t) {
  const c1 = 0.5 * (x1 - xm1);
  const c2 = xm1 - 2.5 * x0 + 2 * x1 - 0.5 * x2;
  const c3 = 0.5 * (x2 - xm1) + 1.5 * (x0 - x1);
  return ((c3 * t + c2) * t + c1) * t + x0;
}

if (typeof globalThis !== "undefined") globalThis.Fs7PcmSource = Fs7PcmSource;
