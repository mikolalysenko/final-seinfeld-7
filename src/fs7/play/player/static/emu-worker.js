// FS7 release player: the emulator worker (T300). Runs PCSX ReARMed (wasm,
// fs7core.c) off the main thread so touch input and the page never wait on it.
//
// Discs are CHD files read on demand from the browser's disc cache (OPFS) or
// the network (the disc cache section below). With a T507 core the CD drive
// asks before each data sector whether its bytes are here; if not, they are
// fetched and the drive simply waits (the game sees a slow drive, the machine
// keeps running), so streaming never freezes the picture or starves the sound.
//
// Pacing (T306): the page's requestAnimationFrame wakes this worker once per
// display refresh (a shared counter + Atomics.waitAsync, or a message); each
// wake runs the frames needed. With sound on, frames run when the audio ring
// needs samples (the sound card is the clock, so audio never starves or
// drifts; on a 60 Hz screen that is one frame a refresh, on 120 Hz one every
// other); before the first tap unlocks audio, by the clock at the core's rate.
// Pictures go into a shared triple buffer (or pooled transferred buffers) that
// the page draws with WebGL on its next refresh. Nothing allocates per frame.
"use strict";

const CHUNK = 1 << 16;        // 64 KB: what the drive waits for on a miss (~100 ms at 5 Mbit/s plus a round trip)
let M = null;                 // the emscripten module
let frame = null;             // shared triple buffer {hdr, slots}: hdr = [latest slot, slot the page reads, picture seq, w0, h0, w1, h1, w2, h2]
const pool = [];              // without SharedArrayBuffer: picture buffers the page hands back
let vsyncView = null;         // the page's refresh counter (SharedArrayBuffer)
let lastWake = 0;
let inputView = null, mask = 0;           // SharedArrayBuffer pad state, else postMessage
let ring = null;              // audio ring (SAB) or port
let audioPort = null, portSent = 0, portPlayed = 0;
let running = false, paused = false, started = false;
let fps = 60, frames = 0, t0 = 0, lastVideoSeq = -1;
let discs = [];
let diskNow = 0;             // the disc in the drive
const curDisc = () => discs[diskNow];
let discDir = null;       // the OPFS folder of the disc cache (a lazy disc opens its file there when it goes in)
let cardPtr = 0, cardSize = 0, cardHash = null, cardCheckAt = 0, cardKey = "card", blankCard = null;
let stats = null;
let speed = 1;
let busy = false;
let slow = 1;             // debug: spin so each frame costs `slow` times as much (a slower phone)        // frames are running behind: background downloads wait longer
// audio kept queued (stereo samples): 50 ms at 44.1 kHz, more when this browser's timers are coarse
// (headless Chromium wakes a worker every ~22-35 ms instead of 4)
let MIN_TARGET = 2205 * 2;
const MAX_TARGET = 11025 * 2;
let TARGET = MIN_TARGET;
const gaps = new Float32Array(120);
let gapN = 0, lastTick = 0;

function post(type, extra = {}, transfer = []) { self.postMessage({ type, ...extra }, transfer); }
function log(...a) { post("log", { text: a.join(" ") }); }

// ---------------------------------------------------------------- the disc cache
// A disc is cached in 64 KB chunks (a request may carry several). Three kinds of request share the link, in this order:
//   demand     the drive needs these bytes now (with a T507 core the drive waits for them while the
//              machine keeps running; with an older core, or a read nobody announced, a synchronous
//              request blocks the emulator for one round trip)
//   readahead  the next chunks after the ones the drive reads (FF7 reads files front to back)
//   download   the rest of the disc, into the browser's disc cache (OPFS), only while nothing else
//              is waiting, and only when allowed (Settings → Download whole disc; "auto" skips it on
//              a metered or slow link and when there is no disc cache)
// A demand request cancels a download request in flight, so it never queues behind a megabyte.
// Without OPFS (private browsing, older iOS) chunks live in memory, at most MEM_CAP of them (the
// oldest are dropped and fetched again if needed): the tab's memory stays bounded.
let MEM_CAP = 1024;           // 64 MB of disc in memory without OPFS (?memcap=<MB> for tests)
const MEM_CACHE = 384;        // with OPFS: recently read chunks kept in memory too (24 MB)
const READAHEAD = 8;          // chunks fetched ahead of the drive (512 KB, one request)
const SPAN = [1, 8, 16];      // chunks per request: demand, readahead, background (1 MB)
const net = { queue: [], active: 0, demandActive: 0, rate: 0, rateN: 0, policy: "auto", meteredHint: false, waitPosted: false };
let quotaDebug = 0;           // ?quota=<MB> (tests): the disc cache "fills up" after that much
let audioOn = true;           // the sound card plays (false: iOS interrupted or suspended it; frames run by the clock)
let cdWaitDebug = 0;          // ?cdwait=<ms> (tests): a read that jumps elsewhere on the disc answers "not yet" for that long

function linkAllowsDownload() {
  if (net.policy === "always") return true;
  if (net.policy === "never") return false;
  const c = self.navigator && self.navigator.connection;
  if (c && (c.saveData || c.type === "cellular" || /(^|-)2g|3g/.test(c.effectiveType || ""))) return false;
  if (net.rateN >= 3 && net.rate < 0.25) return false;     // measured under ~2 Mbit/s: stream only what is played
  return true;
}

function pumpNext() {
  // start queued requests: demand at once, whatever else is in flight; readahead one at a time and
  // only while the drive waits for nothing (a big request in flight would share the link with it)
  net.queue.sort((a, b) => a.prio - b.prio);
  while (net.queue.length) {
    const job = net.queue[0];
    if (job.prio > 0 && (net.demandActive || net.active > 0)) break;
    net.queue.shift();
    if (job.disc.have[job.i] || job.disc.inflight.has(job.i)) continue;
    job.disc.fetchChunks(job.i, job.prio);   // with the missing chunks after it, up to SPAN[prio]
  }
  if (curDisc()) curDisc().wake();
}

class Disc {
  constructor(spec) {
    this.url = spec.url; this.size = spec.bytes; this.name = spec.file; this.key = spec.key;
    this.lazy = !!spec.lazy; this.opened = false;   // lazy (the demo disc): its cache file is made when it goes in
    this.n = Math.ceil(this.size / CHUNK);
    this.have = new Uint8Array(this.n);    // 1: in the disc cache (OPFS), 2: in memory only (may be dropped)
    this.mem = new Map();                  // chunk -> bytes, oldest first
    this.memBytes = 0;
    this.handle = null; this.mapHandle = null; this.full = false;
    this.inflight = new Map();             // chunk -> prio
    this.netBytes = 0; this.syncFetches = 0; this.syncMs = 0; this.syncMsMax = 0;
    this.waits = 0; this.waitMs = 0; this.waitMsMax = 0; this.waitStart = 0; this.dropped = 0;
    this.cursor = 0;                       // where the drive read last: the download continues from here
    this.downloading = false; this.dlCtrl = null; this.wakeDl = null; this.dlCount = 0;
    this.released = cdWaitDebug ? new Map() : null;
  }
  async open(dir) {
    this.opened = true;
    if (!dir) return;
    try {
      const fh = await dir.getFileHandle(this.key + ".chd", { create: true });
      const mh = await dir.getFileHandle(this.key + ".map", { create: true });
      this.handle = await fh.createSyncAccessHandle();
      this.mapHandle = await mh.createSyncAccessHandle();
      if (this.mapHandle.getSize() === this.n && this.handle.getSize() === this.size) {
        this.mapHandle.read(this.have, { at: 0 });
      } else {
        this.handle.truncate(this.size);
        this.mapHandle.truncate(this.n);
        this.mapHandle.write(this.have, { at: 0 });
      }
    } catch (e) {
      log("disc cache unavailable (" + e.name + "), streaming " + this.name + " through memory");
      try { if (this.handle) this.handle.close(); if (this.mapHandle) this.mapHandle.close(); } catch (_) {}
      this.handle = this.mapHandle = null;
    }
  }
  // out of the drive: drop what is only in memory (the disc cache keeps the rest)
  forget() {
    for (const [k, b] of this.mem) { if (this.have[k] === 2) this.have[k] = 0; this.memBytes -= b.length; }
    this.mem.clear();
    if (this.dlCtrl) this.dlCtrl.abort();
    net.queue = net.queue.filter((j) => j.disc !== this);
  }
  cached() { let c = 0; for (let i = 0; i < this.n; i++) c += this.have[i] ? 1 : 0; return c; }
  persisted() { let c = 0; for (let i = 0; i < this.n; i++) c += this.have[i] === 1 ? 1 : 0; return c; }
  span(i) { return Math.min(CHUNK, this.size - i * CHUNK); }
  remember(i, bytes) {
    const old = this.mem.get(i);
    if (old) { this.mem.delete(i); this.memBytes -= old.length; }
    this.mem.set(i, bytes); this.memBytes += bytes.length;
    const cap = this.handle && !this.full ? MEM_CACHE : MEM_CAP;
    while (this.mem.size > cap) {
      const [k, b] = this.mem.entries().next().value;
      this.mem.delete(k); this.memBytes -= b.length;
      if (this.have[k] === 2) { this.have[k] = 0; this.dropped++; }     // only in memory: gone, fetched again if needed
    }
  }
  store(i, bytes) {
    if (this.have[i]) return;
    if (this.handle && !this.full) {
      try {
        if (quotaDebug && (this.persisted() + 1) * CHUNK > quotaDebug) throw new DOMException("test quota", "QuotaExceededError");
        this.handle.write(bytes, { at: i * CHUNK });
        this.mapHandle.write(Uint8Array.of(1), { at: i });
        this.have[i] = 1;
        this.remember(i, bytes);
        return;
      } catch (e) {
        // the disc cache is full (QuotaExceededError) or broken: keep playing from memory
        this.full = true;
        log("disc cache stopped growing (" + e.name + "): streaming the rest of " + this.name + " through memory");
        post("cachefull", { disc: this.name, error: e.name });
      }
    }
    this.have[i] = 2;
    this.remember(i, bytes);
  }
  chunk(i) {
    const m = this.mem.get(i);
    if (m) { this.mem.delete(i); this.mem.set(i, m); return m; }
    if (this.have[i] === 1 && this.handle) {
      const b = new Uint8Array(this.span(i));
      this.handle.read(b, { at: i * CHUNK });
      this.remember(i, b);
      return b;
    }
    // not here: fetch it now, synchronously (blocks the emulator for a round trip). With a T507
    // core the drive's data reads never get here (they wait in ready() instead); this is for the
    // reads nobody announces: the disc's header and map when it goes in, a save state's sector.
    if (this.dlCtrl) this.dlCtrl.abort();
    const t = performance.now();
    (this.syncLog || (this.syncLog = [])).push({ i, inflight: this.inflight.has(i), probe: this.lastProbe });
    // a blocking read costs a round trip: take 256 KB at once (a release core without the drive's
    // waits reads everything this way, so it gets the old request size)
    let last = i;
    while (last + 1 < this.n && last - i < 3 && !this.have[last + 1]) last++;
    const xhr = new XMLHttpRequest();
    xhr.open("GET", this.url, false);
    xhr.responseType = "arraybuffer";
    xhr.setRequestHeader("Range", `bytes=${i * CHUNK}-${last * CHUNK + this.span(last) - 1}`);
    xhr.send();
    if (xhr.status !== 206 && xhr.status !== 200) throw new Error(`disc read ${this.name} chunk ${i}: HTTP ${xhr.status}`);
    const all = new Uint8Array(xhr.response);
    const base = xhr.status === 200 ? i * CHUNK : 0;
    for (let k = last; k >= i; k--) {            // the wanted chunk last, so it is the newest in memory
      const o = base + (k - i) * CHUNK;
      if (!this.have[k]) this.store(k, all.slice(o, o + this.span(k)));
    }
    const bytes = this.mem.get(i) || all.slice(base, base + this.span(i));
    const dt = performance.now() - t;
    this.netBytes += all.length; this.syncFetches++; this.syncMs += dt; this.syncMsMax = Math.max(this.syncMsMax, dt);
    return bytes;
  }
  read(dst, off, pos, len) {
    let done = 0;
    while (done < len && pos < this.size) {
      const i = Math.floor(pos / CHUNK), o = pos - i * CHUNK;
      // a short read rather than a fetch for a chunk the caller may not need: the C library's
      // buffer asks for more than a hunk, and if the rest is needed, the next read asks again
      if (done > 0 && !this.have[i] && !this.mem.has(i)) break;
      const c = this.chunk(i);
      const n = Math.min(len - done, c.length - o);
      dst.set(c.subarray(o, o + n), off + done);
      done += n; pos += n;
    }
    return done;
  }
  // the drive asks (T507 core): are these bytes here? If not, fetch them and say no (the drive tries
  // again a moment later). Called synchronously from inside a frame: cheap, never blocks.
  ready(off, len, hint) {
    const a = Math.floor(off / CHUNK), b = Math.min(this.n - 1, Math.floor((off + len - 1) / CHUNK));
    let ok = true;
    for (let i = a; i <= b; i++) if (!this.have[i]) { ok = false; this.want(i, 0); }
    if (cdWaitDebug && !hint) {
      // tests: a read that jumps elsewhere on the disc (not the chunk the drive read last, or the
      // next) is "not here yet" for cdWaitDebug ms, as on a link with that round trip
      const now = performance.now();
      let t = this.released.get(a);
      if (t === undefined && a !== this.cursor && a !== this.cursor + 1) { t = now + cdWaitDebug; this.released.set(a, t); }
      if (t !== undefined && now < t) ok = false;
    }
    for (let k = 1; k <= READAHEAD; k++) { const j = b + k; if (j < this.n && !this.have[j]) this.want(j, 1); }
    if (!hint) this.cursor = b;
    this.lastProbe = [a, b, off, len, hint, ok];
    if (!hint) {
      if (!ok && !this.waitStart) { this.waitStart = performance.now(); this.waits++; }
      else if (ok && this.waitStart) {
        const w = performance.now() - this.waitStart;
        this.waitMs += w; this.waitMsMax = Math.max(this.waitMsMax, w); this.waitStart = 0;
      }
    }
    return ok ? 1 : 0;
  }
  want(i, prio) {
    if (this.have[i] || this.inflight.has(i)) return;
    if (net.queue.some((j) => j.disc === this && j.i === i && j.prio <= prio)) return;
    net.queue.push({ disc: this, i, prio });
    if (prio === 0 && this.dlCtrl) this.dlCtrl.abort();       // the drive first
    pumpNext();
  }
  async fetchChunks(i, prio) {
    let last = i;
    while (last + 1 < this.n && last + 1 - i < SPAN[prio] && !this.have[last + 1] && !this.inflight.has(last + 1)) last++;
    for (let k = i; k <= last; k++) this.inflight.set(k, prio);
    net.active++; if (prio === 0) net.demandActive++;
    const t = performance.now();
    try {
      for (let attempt = 0; ; attempt++) {
        try {
          const r = await fetch(this.url, { headers: { Range: `bytes=${i * CHUNK}-${last * CHUNK + this.span(last) - 1}` },
                                            priority: prio === 0 ? "high" : "auto" });
          if (r.status !== 206 && r.status !== 200) throw new Error("HTTP " + r.status);
          let all = new Uint8Array(await r.arrayBuffer());
          if (r.status === 200) all = all.slice(i * CHUNK, last * CHUNK + this.span(last));
          for (let k = i; k <= last; k++) this.store(k, all.slice((k - i) * CHUNK, (k - i) * CHUNK + this.span(k)));
          this.netBytes += all.length;
          const dt = performance.now() - t;
          net.rate = (net.rate * net.rateN + all.length / Math.max(1, dt) / 1000) / (net.rateN + 1);   // MB/s
          net.rateN = Math.min(net.rateN + 1, 20);
          break;
        } catch (e) {
          // offline or a server hiccup: the drive keeps waiting; try again (a second, then more)
          if (attempt === 0) log("disc fetch " + this.name + " chunk " + i + " failed (" + e.message + "), retrying");
          await new Promise((res) => setTimeout(res, Math.min(8000, 1000 * (attempt + 1))));
        }
      }
    } finally {
      for (let k = i; k <= last; k++) this.inflight.delete(k);
      net.active--; if (prio === 0) net.demandActive--;
      pumpNext();
    }
  }
  // the background download: the rest of the disc into the disc cache, from where the drive is,
  // one request at a time and only while the drive needs nothing
  wake() { if (this.wakeDl) { const w = this.wakeDl; this.wakeDl = null; w(); } }
  async download() {
    if (this.downloading) return;
    this.downloading = true;
    try {
      for (;;) {
        if (!this.handle || this.full) break;                 // no disc cache: stream only what is played
        if (this !== curDisc()) break;                         // out of the drive
        if (!linkAllowsDownload()) {
          post("progress", { disc: this.name, have: this.cached(), total: this.n, paused: true });
          await new Promise((res) => { this.wakeDl = res; setTimeout(res, 15000); });
          continue;
        }
        if (net.queue.length || net.active) {                  // the drive's requests go first
          await new Promise((res) => { this.wakeDl = res; setTimeout(res, 500); });
          continue;
        }
        let i = this.cursor, k = 0;
        while (k < this.n && this.have[i]) { i = (i + 1) % this.n; k++; }
        if (k >= this.n) break;
        let last = i;
        const most = net.rateN < 3 || net.rate > 1 ? SPAN[2] : 4;   // over ~8 Mbit/s: 1 MB per request, else 256 KB
        while (last + 1 < this.n && last + 1 - i < most && !this.have[last + 1] && !this.inflight.has(last + 1)) last++;
        const ctrl = this.dlCtrl = new AbortController();
        try {
          const r = await fetch(this.url, { headers: { Range: `bytes=${i * CHUNK}-${last * CHUNK + this.span(last) - 1}` },
                                            signal: ctrl.signal, priority: "low" });
          if (r.status !== 206) throw new Error("HTTP " + r.status);
          const all = new Uint8Array(await r.arrayBuffer());
          for (let j = i; j <= last; j++) {
            if (!this.have[j]) this.store(j, all.slice((j - i) * CHUNK, (j - i) * CHUNK + this.span(j)));
          }
          this.netBytes += all.length;
          if (++this.dlCount % 16 === 0) {
            if (this.mapHandle) this.mapHandle.flush();
            post("progress", { disc: this.name, have: this.cached(), total: this.n });
          }
        } catch (e) {
          if (e.name !== "AbortError") {
            log("background download of " + this.name + " paused: " + e.message);
            await new Promise((res) => setTimeout(res, 10000));
          }
        } finally { if (this.dlCtrl === ctrl) this.dlCtrl = null; }
        await new Promise((res) => setTimeout(res, busy ? 30 : 2));
      }
      if (this.mapHandle) this.mapHandle.flush();
      post("progress", { disc: this.name, have: this.cached(), total: this.n });
    } finally {
      this.downloading = false;
    }
  }
}

function lazyFile(FS, dir, name, disc) {
  const node = FS.createFile(dir, name, {}, true, false);
  node.contents = {};          // truthy: emscripten treats it as loaded
  Object.defineProperty(node, "usedBytes", { get: () => disc.size });
  const ops = Object.assign({}, node.stream_ops);
  ops.read = (stream, buffer, offset, length, position) => disc.read(buffer, offset, position, length);
  ops.mmap = () => { throw new FS.ErrnoError(28); };
  node.stream_ops = ops;
  return node;
}

// ---------------------------------------------------------------- frames
function present() {
  const seq = M._fs7_video_seq();
  if (seq === lastVideoSeq) return;
  lastVideoSeq = seq;
  const w = M._fs7_video_w(), h = M._fs7_video_h();
  if (!w || !h) return;
  const p = M._fs7_video(), n = w * h * 4;
  const src = M.HEAPU8.subarray(p, p + n);
  if (frame) {
    const hdr = frame.hdr;
    let s = (Atomics.load(hdr, 0) + 1) % 3;
    if (s === Atomics.load(hdr, 1)) s = (s + 1) % 3;           // never the one the page is drawing
    frame.slots[s].set(src);
    hdr[3 + 2 * s] = w; hdr[4 + 2 * s] = h;
    Atomics.store(hdr, 0, s);
    Atomics.add(hdr, 2, 1);
  } else if (pool.length) {
    const buf = pool.pop();
    new Uint8Array(buf, 0, n).set(src);
    self.postMessage({ type: "frame", w, h, buf }, [buf]);
  } else {
    stats.starved++;                                            // the page still holds every buffer
  }
  stats.pictures++;
}

function queued() {
  if (ring) {
    const w = Atomics.load(ring.idx, 0), r = Atomics.load(ring.idx, 1);
    return (w - r + ring.size) % ring.size;
  }
  if (audioPort) return portSent - portPlayed;
  return -1;
}

function pushAudio() {
  const n = M._fs7_audio_n();
  if (!n) return;
  if (!started || paused || speed !== 1 || !audioOn) { M._fs7_audio_clear(); return; }
  const src = new Int16Array(M.HEAP16.buffer, M._fs7_audio(), n);
  if (ring) {
    const size = ring.size;
    let w = Atomics.load(ring.idx, 0);
    const r = Atomics.load(ring.idx, 1);
    const free = (r - w - 2 + size) % size;
    const m = Math.min(n, free);
    const first = Math.min(m, size - w);
    ring.buf.set(src.subarray(0, first), w);
    if (m > first) ring.buf.set(src.subarray(first, m), 0);
    Atomics.store(ring.idx, 0, (w + m) % size);
  } else if (audioPort) {
    const copy = new Int16Array(src);
    audioPort.postMessage(copy, [copy.buffer]);
    portSent += n;
  }
  M._fs7_audio_clear();
}

function runFrame() {
  const m = inputView ? Atomics.load(inputView, 0) : mask;
  const a = performance.now(), net0 = netWait();
  M._fs7_run(m);
  let dt = performance.now() - a;
  // ?cpu=N: spin so the emulator's own work costs N times as much (time blocked on the network is not multiplied)
  if (slow > 1) { const work = Math.max(0, dt - (netWait() - net0)); const until = performance.now() + work * (slow - 1);
                  while (performance.now() < until); dt += work * (slow - 1); }
  stats.emu[stats.ran % stats.emu.length] = dt;
  frames++; stats.ran++;
  pushAudio();
}

function netWait() { let t = 0; for (const d of discs) t += d.syncMs; return t; }

function checkCard(now, force = false) {
  if (!cardPtr || (!force && now < cardCheckAt)) return;
  cardCheckAt = now + 200;
  const v = new Uint32Array(M.HEAPU8.buffer, cardPtr, cardSize >> 2);
  let h = 0x811c9dc5 | 0;
  for (let i = 0; i < v.length; i++) h = Math.imul(h ^ v[i], 16777619);
  if (h !== cardHash) {
    const first = cardHash === null;
    cardHash = h;
    if (!first) post("card", { key: cardKey, data: new Uint8Array(M.HEAPU8.buffer, cardPtr, cardSize).slice() });
  }
}

function tick() {
  if (!running || paused) { lastTick = 0; return; }
  const now = performance.now();
  try { tickBody(now); } finally {
    const dt = performance.now() - now;              // how long the worker was busy in this wake
    if (dt > stats.tickMax) stats.tickMax = dt;
    if (dt > 50) { stats.stalls++; stats.stallMs += dt; }
  }
}
function tickBody(now) {
  if (lastTick) {
    gaps[gapN++ % gaps.length] = now - lastTick;
    if (gapN % 60 === 0) {
      const g = Array.from(gaps).sort((a, b) => a - b)[Math.floor(gaps.length * 0.95)];
      TARGET = Math.max(MIN_TARGET, Math.min(MAX_TARGET, Math.round(g * 88.2 * 2.2) & ~1));
    }
  }
  lastTick = now;
  let n = 0;
  const q = started && audioOn ? queued() : -1;
  if (speed > 1) {
    for (let k = 0; k < speed; k++) runFrame();
    n = speed;
    t0 = now; frames = 0;
  } else if (q >= 0) {
    // audio clock: keep TARGET queued; up to 4 frames to catch up after a hiccup
    while (n < 4 && queued() < TARGET) { runFrame(); n++; }
    t0 = now; frames = 0;
  } else {
    // no sound yet: the clock, at the core's rate
    const due = Math.floor((now - t0) * fps / 1000) - frames;
    if (due > 6) { t0 = now; frames = 0; runFrame(); n = 1; }
    else for (; n < due; n++) runFrame();
  }
  busy = n > 1;
  if (n) present();
  checkCard(now);
  // the drive has waited a while for the network: the page shows it
  const d = curDisc();
  const waiting = !!(d && d.waitStart && now - d.waitStart > 600);
  if (waiting !== net.waitPosted) { net.waitPosted = waiting; post("netwait", { on: waiting }); }
}

// one wake per display refresh, and never later than the audio ring needs: if the page's
// refreshes stall (a busy main thread on a slow phone, a hidden tab), the worker wakes itself
// before the ring runs low, so the sound never starves
function nextWait() {
  if (!running || paused) return 50;
  const q = started && audioOn ? queued() : -1;
  if (q >= 0 && speed === 1) return Math.max(1, Math.min(34, (q - TARGET / 2) / 88.2));
  return 34;
}
function wakeLoop() {
  const go = () => { lastWake = performance.now(); tick(); wakeLoop(); };
  if (vsyncView && Atomics.waitAsync) {
    const r = Atomics.waitAsync(vsyncView, 0, Atomics.load(vsyncView, 0), nextWait());
    if (r.async) r.value.then(go); else setTimeout(go, 0);
  } else {
    setTimeout(() => { if (performance.now() - lastWake > nextWait() - 1) tick(); wakeLoop(); }, Math.min(8, nextWait()));
  }
}

// ---------------------------------------------------------------- boot
async function init(msg) {
  stats = { emu: new Float32Array(600), t: performance.now(), ran: 0, pictures: 0, starved: 0, tickMax: 0, stalls: 0, stallMs: 0 };
  slow = Math.max(1, +msg.slow || 1);
  if (msg.inputSab) inputView = new Int32Array(msg.inputSab);
  if (msg.vsyncSab) vsyncView = new Int32Array(msg.vsyncSab);
  if (msg.frameSab) {
    const SLOT = 1024 * 512 * 4;
    frame = { hdr: new Int32Array(msg.frameSab, 0, 16), slots: [0, 1, 2].map((k) => new Uint8Array(msg.frameSab, 64 + k * SLOT, SLOT)) };
  }
  for (const b of msg.pool || []) pool.push(b);
  const t = performance.now();
  importScripts(msg.coreUrl);
  M = await self.FS7Core({
    locateFile: (p) => p.endsWith(".wasm") ? msg.wasmUrl : p,
    print: (s) => log(s), printErr: (s) => log(s),
  });
  const tCore = performance.now() - t;
  const FS = M.FS;
  FS.mkdir("/system"); FS.mkdir("/saves"); FS.mkdir("/disc");
  let dir = null;
  try {
    if (msg.noopfs) throw new DOMException("?noopfs", "SecurityError");     // tests: as private browsing
    const root = await navigator.storage.getDirectory();
    dir = await root.getDirectoryHandle("fs7-discs", { create: true });
    // drop other releases' discs (one release cached at a time)
    const keep = new Set(msg.discs.flatMap((d) => [d.key + ".chd", d.key + ".map"]));
    for await (const [name] of dir.entries()) if (!keep.has(name)) { try { await dir.removeEntry(name); } catch (_) {} }
  } catch (e) { log("no OPFS (" + e.name + "): discs are kept in memory only"); dir = null; }
  cdWaitDebug = Math.max(0, +msg.cdwaitDebug || 0);
  quotaDebug = Math.max(0, +msg.quota || 0) * 1048576;
  if (+msg.memcap > 0) MEM_CAP = Math.max(8, Math.round(+msg.memcap * 1048576 / CHUNK));
  net.policy = msg.download || "auto";
  discs = msg.discs.map((d) => new Disc(d));
  discDir = dir;
  for (const d of discs) { if (!d.lazy) await d.open(dir); lazyFile(FS, "/disc", d.name, d); }
  if (msg.m3u) FS.writeFile("/disc/" + msg.m3u.name, msg.m3u.text);
  for (const [k, v] of Object.entries(msg.options || {})) M.ccall("fs7_set_option", null, ["string", "string"], [k, v]);
  M._fs7_init();
  const tLoad = performance.now();
  const image = msg.m3u ? "/disc/" + msg.m3u.name : "/disc/" + discs[0].name;
  if (!M.ccall("fs7_load", "number", ["string"], [image])) throw new Error("the core could not open " + image);
  diskNow = M._fs7_disk_index ? M._fs7_disk_index() : 0;
  // T507: the drive waits for sectors still streaming in (a release core without it blocks on a miss)
  const waitOk = !!M._fs7_cd_wait && msg.cdwait !== false;
  if (waitOk) { M.fs7CdReady = (off, len, hint) => { const d = curDisc(); return d ? d.ready(off, len, hint) : 1; }; M._fs7_cd_wait(1); }
  fps = M._fs7_fps() || 60;
  cardPtr = M._fs7_card(); cardSize = M._fs7_card_size();
  cardKey = msg.cardKey || "card";
  if (cardPtr) blankCard = M.HEAPU8.slice(cardPtr, cardPtr + cardSize);
  if (msg.card && cardPtr && msg.card.byteLength === cardSize) M.HEAPU8.set(new Uint8Array(msg.card), cardPtr);
  if (cardPtr) checkCard(0);
  if (msg.state) loadState(msg.state);
  const cachedAtStart = discs.map((d) => d.cached() / d.n);
  running = true; paused = !msg.run; t0 = performance.now(); frames = 0;
  post("ready", { fps, rate: M._fs7_sample_rate(), disks: M._fs7_disk_count(), shared: !!frame,
                  load: { core_ms: Math.round(tCore), boot_ms: Math.round(performance.now() - tLoad),
                          total_ms: Math.round(performance.now() - t), cached: cachedAtStart,
                          sync_fetches: discs.reduce((s, d) => s + d.syncFetches, 0),
                          net_bytes: discs.reduce((s, d) => s + d.netBytes, 0), opfs: !!dir, cdwait: waitOk,
                          opfs_sync: discs.some((d) => !!d.handle) } });
  wakeLoop();
  // the current disc downloads in the background (the others when you get there), if allowed
  setTimeout(() => curDisc().download(), 1500);
}

function saveState() {
  const n = M._fs7_state_size();
  const p = M._malloc(n);
  try {
    if (!M._fs7_save_state(p, n)) throw new Error("save state failed");
    return M.HEAPU8.slice(p, p + n);
  } finally { M._free(p); }
}

function loadState(buf) {
  const b = new Uint8Array(buf);
  const p = M._malloc(b.length);
  try {
    M.HEAPU8.set(b, p);
    if (!M._fs7_load_state(p, b.length)) throw new Error("this state doesn't fit this core");
  } finally { M._free(p); }
  t0 = performance.now(); frames = 0; lastVideoSeq = -1;
}

function pct(a, q) { if (!a.length) return null; const s = Array.from(a).sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; }

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    switch (msg.type) {
      case "init": await init(msg); break;
      case "input": mask = msg.mask | 0; break;
      case "audio":       // the audio path is ready (first tap)
        if (msg.minTarget) { MIN_TARGET = Math.max(MIN_TARGET, msg.minTarget); TARGET = Math.max(TARGET, MIN_TARGET); }
        if (msg.sab) ring = { idx: new Int32Array(msg.sab, 0, 2), buf: new Int16Array(msg.sab, 8), size: (msg.sab.byteLength - 8) >> 1 };
        if (msg.port) {
          audioPort = msg.port; portSent = portPlayed = 0;
          audioPort.onmessage = (ev) => { portPlayed = ev.data.played; };
        }
        started = true;
        break;
      case "audioclock":   // the sound card stopped (iOS interruption) or plays again: who paces the frames
        if (audioOn !== !!msg.on) { audioOn = !!msg.on; t0 = performance.now(); frames = 0; }
        break;
      case "pause": if (msg.value) checkCard(performance.now(), true); paused = !!msg.value; if (!paused) { t0 = performance.now(); frames = 0; } break;
      case "speed": speed = Math.max(1, msg.value | 0); break;
      case "download": net.policy = msg.value || "auto"; if (curDisc()) { curDisc().wake(); curDisc().download(); } break;
      case "reset": M._fs7_reset(); break;
      case "save_state": {
        const data = saveState();
        post("state", { id: msg.id, data, w: M._fs7_video_w(), h: M._fs7_video_h(),
                        picture: new Uint8ClampedArray(M.HEAPU8.buffer, M._fs7_video(), M._fs7_video_w() * M._fs7_video_h() * 4).slice() }, [data.buffer]);
        break;
      }
      case "load_state": loadState(msg.data); post("loaded", { id: msg.id }); break;
      case "card": {
        const data = msg.data ? new Uint8Array(msg.data) : blankCard;
        if (!cardPtr || !data || data.byteLength !== cardSize) throw new Error("invalid memory card size");
        if (msg.key !== cardKey) checkCard(performance.now(), true);
        M.HEAPU8.set(data, cardPtr);
        cardKey = msg.key;
        cardHash = null;
        checkCard(performance.now(), true);
        post("loaded", { id: msg.id });
        break;
      }
      case "get_card": post("card", { id: msg.id, data: cardPtr ? new Uint8Array(M.HEAPU8.buffer, cardPtr, cardSize).slice() : null }); break;
      case "disc": {
        // open the lid, let the game see it, swap, close (as fs7.emu.boot.Machine.change_disc)
        const want = discs[msg.index];
        if (want && !want.opened) await want.open(discDir);
        M._fs7_disk_eject(1);
        for (let k = 0; k < 60; k++) runFrame();
        M._fs7_disk_set(msg.index);
        diskNow = M._fs7_disk_index();
        M._fs7_disk_eject(0);
        const d = discs[msg.index];
        // the discs out of the drive give their memory back (what is in the disc cache stays)
        for (const o of discs) if (o !== d) o.forget();
        if (d) setTimeout(() => d.download(), 500);
        post("disc", { id: msg.id, index: M._fs7_disk_index() });
        break;
      }
      case "poke": M.HEAPU8.set(new Uint8Array(msg.data), M._fs7_ram() + (msg.addr & 0x1fffff)); post("poked", { id: msg.id }); break;
      case "ram": post("ram", { id: msg.id, data: new Uint8Array(M.HEAPU8.buffer, M._fs7_ram() + (msg.addr & 0x1fffff), msg.len).slice() }); break;
      case "luma": {    // mean brightness of the current picture (headless checks)
        const w = M._fs7_video_w(), h = M._fs7_video_h(), px = new Uint8Array(M.HEAPU8.buffer, M._fs7_video(), w * h * 4);
        let s = 0; for (let i = 0; i < px.length; i += 64) s += px[i] + px[i + 1] + px[i + 2];
        post("luma", { id: msg.id, value: s / (px.length / 64), seq: M._fs7_video_seq() });
        break;
      }
      case "stats": {
        const now = performance.now();
        const emu = stats.emu.subarray(0, Math.min(stats.ran, stats.emu.length));
        post("stats", { id: msg.id, t: now - stats.t, ran: stats.ran, pictures: stats.pictures, starved: stats.starved,
                        tick_ms_max: Math.round(stats.tickMax), stalls_over_50ms: stats.stalls, stall_ms: Math.round(stats.stallMs),
                        target: TARGET, wake_ms_p50: pct(gaps.subarray(0, Math.min(gapN, gaps.length)), 0.5), wake_ms_p95: pct(gaps.subarray(0, Math.min(gapN, gaps.length)), 0.95), emu_ms_median: pct(emu, 0.5), emu_ms_p95: pct(emu, 0.95), queued: queued(),
                        cd_waits: M && M._fs7_cd_waits ? M._fs7_cd_waits() : null, heap_mb: M ? +(M.HEAPU8.length / 1048576).toFixed(1) : 0,
                        net_rate_mbit: +(net.rate * 8).toFixed(1), download_policy: net.policy, download_allowed: linkAllowsDownload(),
                        discs: discs.map((d) => ({ name: d.name, have: d.cached(), persisted: d.persisted(), total: d.n, net: d.netBytes,
                                                   waits: d.waits, wait_ms: Math.round(d.waitMs), wait_ms_max: Math.round(d.waitMsMax),
                                                   mem_mb: +(d.memBytes / 1048576).toFixed(1), dropped: d.dropped, full: d.full, downloading: d.downloading,
                                                   sync_fetches: d.syncFetches, sync_ms: Math.round(d.syncMs),
                                                   sync_ms_max: Math.round(d.syncMsMax), opfs: !!d.handle, sync_log: (d.syncLog || []).slice(-12) })),
                        disk_index: M ? M._fs7_disk_index() : 0 });
        if (msg.reset) {
          stats.emu.fill(0); stats.t = now; stats.ran = 0; stats.pictures = 0; stats.starved = 0;
          stats.tickMax = 0; stats.stalls = 0; stats.stallMs = 0;
          for (const d of discs) { d.syncMsMax = 0; d.waitMsMax = 0; }
        }
        break;
      }
      case "frame_back": pool.push(msg.buf); break;      // the page drew it
      case "vsync": lastWake = performance.now(); tick(); break;   // no SharedArrayBuffer: the page's refresh, by message
    }
  } catch (err) {
    post("error", { id: msg.id, message: err && err.message ? err.message : String(err) });
  }
};
