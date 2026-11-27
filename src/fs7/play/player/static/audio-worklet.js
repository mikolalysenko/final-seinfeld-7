// FS7 release player: the sound card (T300, T306). An AudioWorklet that plays
// the core's samples through Fs7PcmSource (pcm.js, loaded into the worklet
// scope first): the SharedArrayBuffer ring the emulator worker fills, or chunks
// on a MessagePort without cross-origin isolation. Reports underruns, peak
// level and samples played to the page (and played counts to the worker).
class Fs7Pcm extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = options.processorOptions || {};
    this.src = new globalThis.Fs7PcmSource(o.rate || 44100, sampleRate, o.sab || null);
    this.port.onmessage = (e) => {
      if (e.data && e.data.port) {          // the worker's end, for posted chunks
        this.wport = e.data.port;
        this.wport.onmessage = (ev) => this.src.push(ev.data);
      }
    };
  }
  process(_, outputs) {
    const out = outputs[0];
    const L = out[0], R = out[1] || L;
    this.src.fill(L, R, L.length);
    if ((this.src.blocks & 7) === 0) {
      if (this.wport) this.wport.postMessage({ played: this.src.played });
      this.port.postMessage(this.src.report());
    }
    return true;
  }
}
registerProcessor("fs7-pcm", Fs7Pcm);
