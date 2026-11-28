// Final Seinfeld 7: WebAssembly PlayStation emulator worker.
// Runs PCSX ReARMed (fs7core.wasm) off the main thread with a deduplicated
// sharded 3-disc CHD virtual filesystem, lazy per-shard OPFS caching,
// non-blocking async CD reads (T507), 8x fast data loading (T490), and
// audio-clock pacing.
"use strict";

const CHUNK = 1 << 16;          // 64 KiB cache chunks
const LOW_MEM = !!((self.navigator && self.navigator.deviceMemory && self.navigator.deviceMemory <= 4)
  || (self.navigator && /iPhone|iPad|iPod|Mobile/i.test(self.navigator.userAgent || "")));
const MEM_CAP = LOW_MEM ? 640 : 1024;    // 40 MiB mobile / 64 MiB desktop RAM fallback without OPFS
const MEM_CACHE = LOW_MEM ? 256 : 384;   // 16 MiB mobile / 24 MiB desktop hot RAM LRU alongside OPFS
const READAHEAD = 8;            // 512 KiB readahead on demand reads
const SPAN = [1, 8, 16];        // chunks per request: demand, readahead, background
const ONE_BYTE = new Uint8Array([1]);

let M = null, corePromise = null;
let frame = null;
const poolBufs = [];
let vsyncView = null, lastWake = 0;
let inputView = null, mask = 0;
let ring = null, audioPort = null, portSent = 0, portPlayed = 0;
let running = false, paused = false, started = false, audioOn = true;
let fps = 60, frames = 0, t0 = 0, lastVideoSeq = -1;
let speed = 1, busy = false;
let chunkPool = null, discs = [], diskNow = 0;
const curDisc = () => discs[diskNow];
let cardPtr = 0, cardSize = 0, cardHash = null, cardCheckAt = 0, blankCard = null, cardView = null;

let MIN_TARGET = 2205 * 2;
const MAX_TARGET = 11025 * 2;
let TARGET = MIN_TARGET;
const gaps = new Float32Array(120);
const gapsScratch = new Float32Array(120);
let gapN = 0, lastTick = 0;

const net = { queue: [], active: 0, demandActive: 0, rate: 0, rateN: 0, policy: "auto", waitPosted: false };

function post(type, extra = {}, transfer = []) { self.postMessage({ type, ...extra }, transfer); }

function loadCore(coreUrl, wasmUrl) {
  if (corePromise) return corePromise;
  importScripts(coreUrl);
  corePromise = self.FS7Core({
    locateFile: (p) => p.endsWith(".wasm") ? wasmUrl : p,
    print: () => {},
    printErr: () => {},
  });
  return corePromise;
}

function linkAllowsDownload() {
  if (net.policy === "always") return true;
  if (net.policy === "never") return false;
  const c = self.navigator && self.navigator.connection;
  if (c && (c.saveData || c.type === "cellular" || /(^|-)2g|3g/.test(c.effectiveType || ""))) return false;
  if (net.rateN >= 3 && net.rate < 0.25) return false;
  return true;
}

async function fetchRange(url, startOff, endOff, { signal, priority = "auto", timeoutMs = 15000 } = {}) {
  const expected = endOff - startOff + 1;
  const ctrl = new AbortController();
  const onAbort = () => ctrl.abort();
  if (signal) {
    if (signal.aborted) { const e = new Error("Aborted"); e.name = "AbortError"; throw e; }
    signal.addEventListener("abort", onAbort, { once: true });
  }
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(url, {
      headers: { Range: `bytes=${startOff}-${endOff}` },
      signal: ctrl.signal,
      priority,
    });
    if (r.status !== 206 && r.status !== 200) throw new Error("HTTP " + r.status);
    let all = new Uint8Array(await r.arrayBuffer());
    if (r.status === 200) {
      if (all.byteLength < endOff + 1) throw new Error(`short 200 body (${all.byteLength} < ${endOff + 1})`);
      all = all.subarray(startOff, endOff + 1);
    } else if (all.byteLength !== expected) {
      throw new Error(`short 206 body (${all.byteLength} != ${expected})`);
    }
    return all;
  } finally {
    clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", onAbort);
  }
}

function pumpNext() {
  if (net.queue.length > 1) net.queue.sort((a, b) => a.prio - b.prio);
  while (net.queue.length) {
    const job = net.queue[0];
    if (job.prio > 0 && (net.demandActive || net.active > 0)) break;
    net.queue.shift();
    if (chunkPool.have[job.i] || chunkPool.inflight.has(job.i)) continue;
    chunkPool.fetchChunks(job.i, job.prio);
  }
  if (curDisc()) curDisc().wake();
}

function discEagerShards(spec, pool) {
  if (!spec || !spec.extents || !spec.extents.length) return [];
  const first = spec.extents[0];
  const last = spec.extents[spec.extents.length - 1];
  const s0 = pool.shardOf(Math.floor(first[1] / pool.chunkBytes));
  const s1 = pool.shardOf(Math.floor((last[1] + last[2] - 1) / pool.chunkBytes));
  return s0 === s1 ? [s0] : [s0, s1];
}

// ---------------------------------------------------------------- deduplicated sharded pool
class ChunkPool {
  constructor(spec) {
    this.poolId = spec.poolId;
    this.chunkBytes = spec.chunkBytes || CHUNK;
    this.shardBytes = spec.shardBytes;
    this.shardChunks = this.shardBytes / this.chunkBytes;
    this.poolBytes = spec.poolBytes;
    this.shards = spec.shards;                     // [{ url, bytes }]
    this.n = Math.ceil(this.poolBytes / this.chunkBytes);
    this.have = new Uint8Array(this.n);            // 0 absent, 1 OPFS, 2 RAM only
    this.mem = new Map();
    this.memBytes = 0;
    this.inflight = new Map();
    this.dir = null;
    this.mapHandle = null;
    this.shardHandles = new Array(this.shards.length).fill(null);
    this.shardOpening = new Map();
    this.opfsOk = false;
    this.full = false;
    this.dlCtrl = null;
  }

  span(i) { return Math.min(this.chunkBytes, this.poolBytes - i * this.chunkBytes); }
  shardOf(i) { return Math.floor(i / this.shardChunks); }
  shardOffOf(i) { return (i % this.shardChunks) * this.chunkBytes; }

  async open(dir, eagerShards) {
    this.dir = dir;
    if (!dir) return;
    try {
      const mh = await dir.getFileHandle(this.poolId + "-map.bin", { create: true });
      this.mapHandle = await mh.createSyncAccessHandle();
      if (this.mapHandle.getSize() === this.n) {
        this.mapHandle.read(this.have, { at: 0 });
      } else {
        this.mapHandle.truncate(this.n);
        this.mapHandle.write(this.have, { at: 0 });
      }
      this.opfsOk = true;
      // Open any shard with persisted chunks plus eager boot shards in parallel.
      const toOpen = new Set(eagerShards || []);
      for (let i = 0; i < this.n; i++) {
        if (this.have[i] === 1) toOpen.add(this.shardOf(i));
      }
      await Promise.all([...toOpen].map(async (s) => {
        const h = await this.ensureShard(s, true);
        if (!h) {
          const a = s * this.shardChunks;
          const b = Math.min(this.n, a + this.shardChunks);
          let cleared = false;
          for (let i = a; i < b; i++) if (this.have[i] === 1) { this.have[i] = 0; cleared = true; }
          if (cleared && this.mapHandle) this.mapHandle.write(this.have.subarray(a, b), { at: a });
        }
      }));
    } catch (_) {
      try { if (this.mapHandle) this.mapHandle.close(); } catch (__) {}
      this.mapHandle = null;
      this.opfsOk = false;
    }
  }

  async ensureShard(s, existingCheck = false) {
    if (this.shardHandles[s]) return this.shardHandles[s];
    if (!this.opfsOk || this.full || s < 0 || s >= this.shards.length) return null;
    if (this.shardOpening.has(s)) return this.shardOpening.get(s);
    const p = (async () => {
      let h = null;
      try {
        const name = `${this.poolId}-s${String(s).padStart(2, "0")}.bin`;
        const fh = await this.dir.getFileHandle(name, { create: true });
        h = await fh.createSyncAccessHandle();
        const want = this.shards[s].bytes;
        if (h.getSize() !== want) {
          if (existingCheck) {
            const a = s * this.shardChunks;
            const b = Math.min(this.n, a + this.shardChunks);
            let cleared = false;
            for (let i = a; i < b; i++) if (this.have[i] === 1) { this.have[i] = 0; cleared = true; }
            if (cleared && this.mapHandle) this.mapHandle.write(this.have.subarray(a, b), { at: a });
          }
          h.truncate(want);
        }
        this.shardHandles[s] = h;
        return h;
      } catch (e) {
        try { if (h) h.close(); } catch (_) {}
        if (!this.full) {
          this.full = true;
          post("cachefull", { error: e && e.name ? e.name : "QuotaExceededError" });
        }
        return null;
      } finally {
        this.shardOpening.delete(s);
      }
    })();
    this.shardOpening.set(s, p);
    return p;
  }

  remember(i, bytes) {
    const old = this.mem.get(i);
    if (old) { this.mem.delete(i); this.memBytes -= old.length; }
    this.mem.set(i, bytes);
    this.memBytes += bytes.length;
    const cap = this.opfsOk && !this.full ? MEM_CACHE : MEM_CAP;
    while (this.mem.size > cap) {
      const [k, b] = this.mem.entries().next().value;
      this.mem.delete(k);
      this.memBytes -= b.length;
      if (this.have[k] === 2) this.have[k] = 0;
    }
  }

  store(i, bytes, hot = true) {
    if (this.have[i] === 1) {
      if (hot && !this.mem.has(i)) this.remember(i, bytes);
      return;
    }
    const s = this.shardOf(i);
    const sh = this.shardHandles[s];
    if (sh && this.mapHandle && !this.full) {
      try {
        sh.write(bytes, { at: this.shardOffOf(i) });
        this.mapHandle.write(ONE_BYTE, { at: i });
        this.have[i] = 1;
        if (hot) this.remember(i, bytes);
        return;
      } catch (e) {
        if (!this.full) {
          this.full = true;
          post("cachefull", { error: e && e.name ? e.name : "StorageError" });
        }
      }
    }
    if (!hot) return; // Don't pollute RAM LRU with cold background chunks when OPFS is unavailable/full
    this.have[i] = 2;
    this.remember(i, bytes);
    if (this.opfsOk && !this.full && !sh) this.persistLater(i, bytes);
  }

  storeContiguous(first, last, all, hot) {
    const s = this.shardOf(first);
    const sh = this.shardHandles[s];
    const startOff = this.shardOffOf(first);
    if (sh && this.mapHandle && !this.full) {
      try {
        sh.write(all, { at: startOff });
        this.have.fill(1, first, last + 1);
        this.mapHandle.write(this.have.subarray(first, last + 1), { at: first });
        if (hot) {
          for (let k = first; k <= last; k++) {
            const o = (k - first) * this.chunkBytes;
            this.remember(k, all.slice(o, o + this.span(k)));
          }
        }
        return true;
      } catch (e) {
        if (!this.full) {
          this.full = true;
          post("cachefull", { error: e && e.name ? e.name : "StorageError" });
        }
      }
    }
    if (!hot) return false;
    for (let k = first; k <= last; k++) {
      const o = (k - first) * this.chunkBytes;
      this.store(k, all.slice(o, o + this.span(k)), true);
    }
    return true;
  }

  async persistLater(i, bytes) {
    const sh = await this.ensureShard(this.shardOf(i));
    if (!sh || !this.mapHandle || this.full || this.have[i] === 1) return;
    try {
      sh.write(bytes, { at: this.shardOffOf(i) });
      this.mapHandle.write(ONE_BYTE, { at: i });
      this.have[i] = 1;
    } catch (_) {
      this.full = true;
    }
  }

  chunk(i) {
    const m = this.mem.get(i);
    if (m) { this.mem.delete(i); this.mem.set(i, m); return m; }
    const s = this.shardOf(i);
    const sh = this.shardHandles[s];
    if (this.have[i] === 1 && sh) {
      const b = new Uint8Array(this.span(i));
      sh.read(b, { at: this.shardOffOf(i) });
      this.remember(i, b);
      return b;
    }
    // Synchronous fallback (used for unannounced header/map reads at boot or disc swap).
    if (this.dlCtrl) this.dlCtrl.abort();
    let last = i;
    while (last + 1 < this.n && last - i < 3 && this.shardOf(last + 1) === s && !this.have[last + 1]) last++;
    const startOff = this.shardOffOf(i);
    const endOff = this.shardOffOf(last) + this.span(last) - 1;
    const expected = endOff - startOff + 1;
    let all = null, base = 0, lastErr = null;
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const xhr = new XMLHttpRequest();
        xhr.open("GET", this.shards[s].url, false);
        xhr.responseType = "arraybuffer";
        try { xhr.timeout = 15000; } catch (_) {}
        xhr.setRequestHeader("Range", `bytes=${startOff}-${endOff}`);
        xhr.send();
        if (xhr.status !== 206 && xhr.status !== 200) {
          throw new Error(`HTTP ${xhr.status}`);
        }
        const buf = new Uint8Array(xhr.response);
        base = xhr.status === 200 ? startOff : 0;
        if (buf.byteLength < base + expected) {
          throw new Error(`short response (${buf.byteLength})`);
        }
        all = buf;
        break;
      } catch (err) {
        lastErr = err;
      }
    }
    if (!all) {
      throw new Error(`disc read shard ${s} chunk ${i}: ${lastErr ? lastErr.message : "network error"}`);
    }
    const view = base ? all.subarray(base, base + expected) : all;
    if (sh && this.mapHandle && !this.full) {
      this.storeContiguous(i, last, view, true);
    } else {
      for (let k = last; k >= i; k--) {
        const o = (k - i) * this.chunkBytes;
        if (this.have[k] !== 1) this.store(k, view.slice(o, o + this.span(k)), true);
      }
    }
    return this.mem.get(i) || view.slice(0, this.span(i));
  }

  read(dst, dstOff, poolPos, len, allowShort) {
    let done = 0;
    while (done < len && poolPos < this.poolBytes) {
      const i = Math.floor(poolPos / this.chunkBytes);
      const o = poolPos - i * this.chunkBytes;
      if ((allowShort || done > 0) && !this.have[i] && !this.mem.has(i)) break;
      const c = this.chunk(i);
      const n = Math.min(len - done, c.length - o);
      dst.set(c.subarray(o, o + n), dstOff + done);
      done += n;
      poolPos += n;
    }
    return done;
  }

  want(i, prio) {
    if (this.have[i] || this.inflight.has(i)) return;
    for (let k = 0; k < net.queue.length; k++) {
      if (net.queue[k].i === i) {
        if (prio < net.queue[k].prio) net.queue[k].prio = prio;
        if (prio === 0 && this.dlCtrl) this.dlCtrl.abort();
        pumpNext();
        return;
      }
    }
    net.queue.push({ i, prio });
    if (prio === 0 && this.dlCtrl) this.dlCtrl.abort();
    pumpNext();
  }

  async fetchChunks(i, prio) {
    const s = this.shardOf(i);
    let last = i;
    while (last + 1 < this.n && last + 1 - i < SPAN[prio]
           && this.shardOf(last + 1) === s && !this.have[last + 1] && !this.inflight.has(last + 1)) {
      last++;
    }
    for (let k = i; k <= last; k++) this.inflight.set(k, prio);
    net.active++;
    if (prio === 0) net.demandActive++;
    const t = performance.now();
    const startOff = this.shardOffOf(i);
    const endOff = this.shardOffOf(last) + this.span(last) - 1;
    try {
      const maxAttempts = prio === 0 ? Infinity : 3;
      for (let attempt = 0; attempt < maxAttempts; attempt++) {
        try {
          const all = await fetchRange(this.shards[s].url, startOff, endOff, {
            priority: prio === 0 ? "high" : "auto",
            timeoutMs: prio === 0 ? 12000 : 20000,
          });
          if (this.opfsOk && !this.full && !this.shardHandles[s]) await this.ensureShard(s);
          this.storeContiguous(i, last, all, true);
          const dt = performance.now() - t;
          net.rate = (net.rate * net.rateN + all.length / Math.max(1, dt) / 1000) / (net.rateN + 1);
          net.rateN = Math.min(net.rateN + 1, 20);
          break;
        } catch (_) {
          if (attempt + 1 >= maxAttempts) break;
          await new Promise((res) => setTimeout(res, Math.min(8000, 800 * (attempt + 1))));
        }
      }
    } finally {
      for (let k = i; k <= last; k++) this.inflight.delete(k);
      net.active--;
      if (prio === 0) net.demandActive--;
      pumpNext();
    }
  }
}

// ---------------------------------------------------------------- virtual deduplicated disc
class VirtualDisc {
  constructor(spec, pool) {
    this.disc = spec.disc;
    this.name = spec.file;
    this.size = spec.bytes;
    this.extents = spec.extents;                   // [[discOff, poolOff, len], ...]
    this.pool = pool;
    this.waitStart = 0;
    this.cursorIdx = 0;
    this.downloading = false;
    this.wakeDl = null;
    this.dlCount = 0;

    // Ordered unique pool chunk list touched by this disc (in disc-read order).
    const seen = new Uint8Array(pool.n);
    const list = [];
    for (const [, pOff, len] of this.extents) {
      const a = Math.floor(pOff / pool.chunkBytes);
      const b = Math.min(pool.n - 1, Math.floor((pOff + len - 1) / pool.chunkBytes));
      for (let c = a; c <= b; c++) {
        if (!seen[c]) { seen[c] = 1; list.push(c); }
      }
    }
    this.chunkList = new Int32Array(list);
    this.chunkPos = new Map();
    for (let idx = 0; idx < this.chunkList.length; idx++) this.chunkPos.set(this.chunkList[idx], idx);
  }

  findExtent(pos) {
    const ex = this.extents;
    let lo = 0, hi = ex.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const e = ex[mid];
      if (pos < e[0]) hi = mid - 1;
      else if (pos >= e[0] + e[2]) lo = mid + 1;
      else return mid;
    }
    return -1;
  }

  read(dst, dstOff, pos, len) {
    let done = 0;
    while (done < len && pos < this.size) {
      const ei = this.findExtent(pos);
      if (ei < 0) break;
      const e = this.extents[ei];
      const inExt = pos - e[0];
      const take = Math.min(len - done, e[2] - inExt);
      const got = this.pool.read(dst, dstOff + done, e[1] + inExt, take, done > 0);
      done += got;
      pos += got;
      if (got < take) break;
    }
    return done;
  }

  ready(off, len, hint) {
    let ok = true;
    let rem = len, pos = off, lastChunk = -1;
    while (rem > 0 && pos < this.size) {
      const ei = this.findExtent(pos);
      if (ei < 0) break;
      const e = this.extents[ei];
      const inExt = pos - e[0];
      const take = Math.min(rem, e[2] - inExt);
      const pOff = e[1] + inExt;
      const a = Math.floor(pOff / this.pool.chunkBytes);
      const b = Math.min(this.pool.n - 1, Math.floor((pOff + take - 1) / this.pool.chunkBytes));
      for (let c = a; c <= b; c++) {
        if (!this.pool.have[c]) { ok = false; this.pool.want(c, 0); }
        lastChunk = c;
      }
      pos += take;
      rem -= take;
    }
    // Readahead along this disc's logical extents.
    let raRem = READAHEAD * this.pool.chunkBytes;
    let raPos = off + len;
    while (raRem > 0 && raPos < this.size) {
      const ei = this.findExtent(raPos);
      if (ei < 0) break;
      const e = this.extents[ei];
      const inExt = raPos - e[0];
      const take = Math.min(raRem, e[2] - inExt);
      const pOff = e[1] + inExt;
      const a = Math.floor(pOff / this.pool.chunkBytes);
      const b = Math.min(this.pool.n - 1, Math.floor((pOff + take - 1) / this.pool.chunkBytes));
      for (let c = a; c <= b; c++) {
        if (!this.pool.have[c]) this.pool.want(c, 1);
      }
      raPos += take;
      raRem -= take;
    }
    if (!hint) {
      if (lastChunk >= 0) {
        const idx = this.chunkPos.get(lastChunk);
        if (idx !== undefined) this.cursorIdx = idx;
      }
      if (!ok && !this.waitStart) this.waitStart = performance.now();
      else if (ok && this.waitStart) this.waitStart = 0;
    }
    return ok ? 1 : 0;
  }

  stats() {
    let persisted = 0, cached = 0;
    const have = this.pool.have;
    const cl = this.chunkList;
    for (let i = 0; i < cl.length; i++) {
      const v = have[cl[i]];
      if (v) { cached++; if (v === 1) persisted++; }
    }
    return {
      disc: this.disc,
      persisted,
      cached,
      total: cl.length,
      opfs: this.pool.opfsOk,
      full: this.pool.full,
      mem_mb: +(this.pool.memBytes / 1048576).toFixed(1),
      download_allowed: linkAllowsDownload(),
    };
  }

  wake() { if (this.wakeDl) { const w = this.wakeDl; this.wakeDl = null; w(); } }

  async download() {
    if (this.downloading) return;
    this.downloading = true;
    const pool = this.pool;
    const cl = this.chunkList;
    const n = cl.length;
    try {
      for (;;) {
        if (!pool.opfsOk || pool.full) break;
        if (this !== curDisc()) break;
        if (!linkAllowsDownload()) {
          post("progress", this.stats());
          await new Promise((res) => { this.wakeDl = res; setTimeout(res, 15000); });
          continue;
        }
        if (net.queue.length || net.active) {
          await new Promise((res) => { this.wakeDl = res; setTimeout(res, 500); });
          continue;
        }
        let idx = this.cursorIdx % n, scanned = 0;
        while (scanned < n && pool.have[cl[idx]] === 1) { idx = (idx + 1) % n; scanned++; }
        if (scanned >= n) break;

        const firstChunk = cl[idx];
        const s = pool.shardOf(firstChunk);
        const most = net.rateN < 3 || net.rate > 1 ? SPAN[2] : 4;
        let count = 1;
        while (count < most && idx + count < n) {
          const nextChunk = cl[idx + count];
          if (nextChunk !== firstChunk + count) break;
          if (pool.shardOf(nextChunk) !== s) break;
          if (pool.have[nextChunk] === 1 || pool.inflight.has(nextChunk)) break;
          count++;
        }
        const lastChunk = firstChunk + count - 1;
        const startOff = pool.shardOffOf(firstChunk);
        const endOff = pool.shardOffOf(lastChunk) + pool.span(lastChunk) - 1;
        const ctrl = pool.dlCtrl = new AbortController();
        try {
          const all = await fetchRange(pool.shards[s].url, startOff, endOff, {
            signal: ctrl.signal,
            priority: "low",
            timeoutMs: 25000,
          });
          if (pool.opfsOk && !pool.full && !pool.shardHandles[s]) await pool.ensureShard(s);
          if (!pool.opfsOk || pool.full) break;
          // Single contiguous OPFS write; hot=false keeps gameplay chunks pinned in RAM LRU.
          pool.storeContiguous(firstChunk, lastChunk, all, false);
          if (++this.dlCount % 12 === 0) {
            if (pool.mapHandle) pool.mapHandle.flush();
            post("progress", this.stats());
          }
        } catch (e) {
          if (e.name !== "AbortError") await new Promise((res) => setTimeout(res, 8000));
        } finally {
          if (pool.dlCtrl === ctrl) pool.dlCtrl = null;
        }
        await new Promise((res) => setTimeout(res, busy ? 30 : 2));
      }
      if (pool.mapHandle) pool.mapHandle.flush();
      post("progress", this.stats());
    } finally {
      this.downloading = false;
    }
  }
}

function lazyFile(FS, dir, name, disc) {
  const node = FS.createFile(dir, name, {}, true, false);
  node.contents = {};
  Object.defineProperty(node, "usedBytes", { get: () => disc.size });
  const ops = Object.assign({}, node.stream_ops);
  ops.read = (stream, buffer, offset, length, position) => disc.read(buffer, offset, position, length);
  ops.mmap = () => { throw new FS.ErrnoError(28); };
  node.stream_ops = ops;
  return node;
}

// ---------------------------------------------------------------- frames & audio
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
    if (s === Atomics.load(hdr, 1)) s = (s + 1) % 3;
    frame.slots[s].set(src);
    hdr[3 + 2 * s] = w;
    hdr[4 + 2 * s] = h;
    Atomics.store(hdr, 0, s);
    Atomics.add(hdr, 2, 1);
  } else if (poolBufs.length) {
    const buf = poolBufs.pop();
    new Uint8Array(buf, 0, n).set(src);
    self.postMessage({ type: "frame", w, h, buf }, [buf]);
  }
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
  const p16 = M._fs7_audio() >> 1;
  const src = M.HEAP16.subarray(p16, p16 + n);
  if (ring) {
    const size = ring.size;
    const w = Atomics.load(ring.idx, 0);
    const r = Atomics.load(ring.idx, 1);
    const free = (r - w - 2 + size) % size;
    const m = Math.min(n, free);
    const first = Math.min(m, size - w);
    ring.buf.set(src.subarray(0, first), w);
    if (m > first) ring.buf.set(src.subarray(first, m), 0);
    Atomics.store(ring.idx, 0, (w + m) % size);
  } else if (audioPort) {
    const copy = src.slice();
    audioPort.postMessage(copy, [copy.buffer]);
    portSent += n;
  }
  M._fs7_audio_clear();
}

function runFrame() {
  const m = inputView ? Atomics.load(inputView, 0) : mask;
  M._fs7_run(m);
  frames++;
  pushAudio();
}

function checkCard(now, force = false) {
  if (!cardPtr || (!force && now < cardCheckAt)) return;
  cardCheckAt = now + 250;
  if (!cardView || cardView.buffer !== M.HEAPU8.buffer) {
    cardView = new Uint32Array(M.HEAPU8.buffer, cardPtr, cardSize >> 2);
  }
  const v = cardView;
  let h = 0x811c9dc5 | 0;
  for (let i = 0, len = v.length; i < len; i++) h = Math.imul(h ^ v[i], 16777619);
  if (h !== cardHash) {
    const first = cardHash === null;
    cardHash = h;
    if (!first) post("card", { data: M.HEAPU8.slice(cardPtr, cardPtr + cardSize) });
  }
}

function tick() {
  if (!running || paused) { lastTick = 0; return; }
  const now = performance.now();
  if (lastTick) {
    gaps[gapN % gaps.length] = now - lastTick;
    gapN++;
    if (gapN % 60 === 0) {
      const len = Math.min(gapN, gaps.length);
      gapsScratch.set(gaps.subarray(0, len));
      const view = gapsScratch.subarray(0, len);
      view.sort();
      const g = view[Math.floor(len * 0.95)];
      TARGET = Math.max(MIN_TARGET, Math.min(MAX_TARGET, Math.round(g * 88.2 * 2.2) & ~1));
    }
  }
  lastTick = now;
  let n = 0;
  const q = started && audioOn ? queued() : -1;
  if (speed > 1) {
    // Wall-clock 3x pacing (180 fps cap so 120 Hz displays don't run 6x) + 13 ms frame budget
    // so slower phones keep smooth input/UI responsiveness during fast-forward.
    const due = Math.floor((now - t0) * (fps * speed) / 1000) - frames;
    if (due > speed * 2) {
      t0 = now; frames = 0; runFrame(); n = 1;
    } else if (due > 0) {
      const lim = Math.min(due, speed);
      const budget = now + 13;
      for (; n < lim; n++) {
        if (n > 0 && performance.now() > budget) break;
        runFrame();
      }
    }
  } else if (q >= 0) {
    while (n < 4 && queued() < TARGET) { runFrame(); n++; }
    t0 = now; frames = 0;
  } else {
    const due = Math.floor((now - t0) * fps / 1000) - frames;
    if (due > 6) { t0 = now; frames = 0; runFrame(); n = 1; }
    else for (; n < due; n++) runFrame();
  }
  busy = n > 1;
  if (n) present();
  checkCard(now);
  const d = curDisc();
  const waiting = !!(d && d.waitStart && now - d.waitStart > 600);
  if (waiting !== net.waitPosted) { net.waitPosted = waiting; post("netwait", { on: waiting }); }
}

function nextWait() {
  if (!running || paused) return 250;
  const q = started && audioOn ? queued() : -1;
  if (q >= 0 && speed === 1) return Math.max(1, Math.min(34, (q - TARGET / 2) / 88.2));
  return speed > 1 ? 16 : 34;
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

// ---------------------------------------------------------------- init & state
async function init(msg) {
  if (msg.inputSab) inputView = new Int32Array(msg.inputSab);
  if (msg.vsyncSab) vsyncView = new Int32Array(msg.vsyncSab);
  if (msg.frameSab) {
    const SLOT = 1024 * 512 * 4;
    frame = {
      hdr: new Int32Array(msg.frameSab, 0, 16),
      slots: [0, 1, 2].map((k) => new Uint8Array(msg.frameSab, 64 + k * SLOT, SLOT)),
    };
  }
  for (const b of msg.pool || []) poolBufs.push(b);

  net.policy = msg.download || "auto";
  chunkPool = new ChunkPool(msg.poolSpec);
  const eager = discEagerShards(msg.discs[0], chunkPool);

  // Overlap WASM compilation with OPFS directory + sync handle setup.
  const openPool = async () => {
    let dir = null;
    try {
      const root = await navigator.storage.getDirectory();
      dir = await root.getDirectoryHandle("fs7-gh-pool", { create: true });
      const prefix = msg.poolSpec.poolId + "-";
      for await (const [name] of dir.entries()) {
        if (!name.startsWith(prefix)) { try { await dir.removeEntry(name); } catch (_) {} }
      }
    } catch (_) { dir = null; }
    await chunkPool.open(dir, eager);
  };

  [M] = await Promise.all([loadCore(msg.coreUrl, msg.wasmUrl), openPool()]);

  const FS = M.FS;
  FS.mkdir("/system");
  FS.mkdir("/saves");
  FS.mkdir("/disc");

  discs = msg.discs.map((spec) => new VirtualDisc(spec, chunkPool));
  for (const d of discs) lazyFile(FS, "/disc", d.name, d);
  FS.writeFile("/disc/" + msg.m3u.name, msg.m3u.text);

  for (const [k, v] of Object.entries(msg.options || {})) {
    M.ccall("fs7_set_option", null, ["string", "string"], [k, v]);
  }
  M._fs7_init();

  const image = "/disc/" + msg.m3u.name;
  if (!M.ccall("fs7_load", "number", ["string"], [image])) {
    throw new Error("Could not load game disc image");
  }
  diskNow = M._fs7_disk_index ? M._fs7_disk_index() : 0;

  if (M._fs7_cd_wait) {
    M.fs7CdReady = (off, len, hint) => {
      const d = curDisc();
      return d ? d.ready(off, len, hint) : 1;
    };
    M._fs7_cd_wait(1);
  }

  fps = M._fs7_fps() || 60;
  cardPtr = M._fs7_card();
  cardSize = M._fs7_card_size();
  cardView = null;
  if (cardPtr) blankCard = M.HEAPU8.slice(cardPtr, cardPtr + cardSize);
  if (msg.card && cardPtr && msg.card.byteLength === cardSize) {
    M.HEAPU8.set(new Uint8Array(msg.card), cardPtr);
  }
  if (cardPtr) checkCard(0);

  running = true;
  paused = true;
  t0 = performance.now();
  frames = 0;
  post("ready", { fps, disks: M._fs7_disk_count(), shared: !!frame, disc: diskNow });
  wakeLoop();
  setTimeout(() => curDisc().download(), 1500);
}

function saveState() {
  const n = M._fs7_state_size();
  const p = M._malloc(n);
  try {
    if (!M._fs7_save_state(p, n)) throw new Error("Save state failed");
    return M.HEAPU8.slice(p, p + n);
  } finally { M._free(p); }
}

function loadState(buf) {
  const b = new Uint8Array(buf);
  const p = M._malloc(b.length);
  try {
    M.HEAPU8.set(b, p);
    if (!M._fs7_load_state(p, b.length)) throw new Error("Incompatible save state");
  } finally { M._free(p); }
  t0 = performance.now();
  frames = 0;
  lastVideoSeq = -1;
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    switch (msg.type) {
      case "preload": loadCore(msg.coreUrl, msg.wasmUrl).catch(() => {}); break;
      case "init": await init(msg); break;
      case "input": mask = msg.mask | 0; break;
      case "audio":
        if (msg.minTarget) { MIN_TARGET = Math.max(MIN_TARGET, msg.minTarget); TARGET = Math.max(TARGET, MIN_TARGET); }
        if (msg.sab) ring = { idx: new Int32Array(msg.sab, 0, 2), buf: new Int16Array(msg.sab, 8), size: (msg.sab.byteLength - 8) >> 1 };
        if (msg.port) {
          audioPort = msg.port; portSent = portPlayed = 0;
          audioPort.onmessage = (ev) => { portPlayed = ev.data.played; };
        }
        started = true;
        break;
      case "audioclock":
        if (audioOn !== !!msg.on) { audioOn = !!msg.on; t0 = performance.now(); frames = 0; }
        break;
      case "pause":
        if (msg.value) checkCard(performance.now(), true);
        paused = !!msg.value;
        if (!paused) { t0 = performance.now(); frames = 0; tick(); }
        break;
      case "speed": {
        const next = Math.max(1, msg.value | 0);
        if (next !== speed) { speed = next; t0 = performance.now(); frames = 0; }
        break;
      }
      case "download":
        net.policy = msg.value || "auto";
        if (curDisc()) { curDisc().wake(); curDisc().download(); }
        break;
      case "reset":
        checkCard(performance.now(), true);
        M._fs7_reset();
        t0 = performance.now(); frames = 0; lastVideoSeq = -1;
        break;
      case "save_state": {
        const data = saveState();
        const w = M._fs7_video_w(), h = M._fs7_video_h();
        const picture = w && h ? new Uint8ClampedArray(M.HEAPU8.buffer, M._fs7_video(), w * h * 4).slice() : null;
        const transfer = [data.buffer];
        if (picture) transfer.push(picture.buffer);
        post("state", { id: msg.id, data, w, h, picture }, transfer);
        break;
      }
      case "load_state":
        loadState(msg.data);
        post("loaded", { id: msg.id });
        break;
      case "card": {
        const data = msg.data ? new Uint8Array(msg.data) : blankCard;
        if (!cardPtr || !data || data.byteLength !== cardSize) throw new Error("Invalid memory card size");
        M.HEAPU8.set(data, cardPtr);
        cardHash = null;
        checkCard(performance.now(), true);
        post("loaded", { id: msg.id });
        break;
      }
      case "get_card": {
        const data = cardPtr ? M.HEAPU8.slice(cardPtr, cardPtr + cardSize) : null;
        post("card_data", { id: msg.id, data }, data ? [data.buffer] : []);
        break;
      }
      case "disc": {
        checkCard(performance.now(), true);
        if (chunkPool && chunkPool.dlCtrl) chunkPool.dlCtrl.abort();
        const target = discs[msg.index];
        if (target && chunkPool) {
          await Promise.all(discEagerShards(target, chunkPool).map((s) => chunkPool.ensureShard(s)));
        }
        // Open lid, let FF7 detect lid open without audio clicks, swap disc, close lid.
        const prevAudio = audioOn;
        audioOn = false;
        M._fs7_disk_eject(1);
        try {
          for (let k = 0; k < 60; k++) runFrame();
          M._fs7_disk_set(msg.index);
          diskNow = M._fs7_disk_index();
        } finally {
          M._fs7_disk_eject(0);
          audioOn = prevAudio;
        }
        t0 = performance.now(); frames = 0;
        const d = curDisc();
        if (d) { d.waitStart = 0; setTimeout(() => d.download(), 500); }
        post("disc", { id: msg.id, index: diskNow });
        break;
      }
      case "cache_status":
        post("cache_status", { id: msg.id, ...(curDisc() ? curDisc().stats() : {}), disk_index: diskNow });
        break;
      case "frame_back": poolBufs.push(msg.buf); break;
      case "vsync": lastWake = performance.now(); tick(); break;
    }
  } catch (err) {
    post("error", { id: msg.id, message: err && err.message ? err.message : String(err) });
  }
};
