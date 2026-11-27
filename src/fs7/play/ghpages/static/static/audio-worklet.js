// Final Seinfeld 7: AudioWorklet playback processor.
class Fs7Pcm extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const o = options.processorOptions || {};
    this.src = new globalThis.Fs7PcmSource(o.rate || 44100, sampleRate, o.sab || null);
    this.port.onmessage = (e) => {
      if (e.data && e.data.port) {
        this.wport = e.data.port;
        this.wport.onmessage = (ev) => this.src.push(ev.data);
      }
    };
  }
  process(_, outputs) {
    const out = outputs[0];
    const L = out[0], R = out[1] || L;
    this.src.fill(L, R, L.length);
    if ((this.src.blocks & 7) === 0 && this.wport) {
      this.wport.postMessage({ played: this.src.played });
    }
    return true;
  }
}
registerProcessor("fs7-pcm", Fs7Pcm);
