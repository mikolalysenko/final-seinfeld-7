// FS7 release player (T300): the page. The game runs in emu-worker.js (PCSX
// ReARMed as wasm); this file does the touch pad, keyboard and gamepad, sound,
// the memory card and save states (browser storage + the mini), the menu, and
// full screen / wake lock. docs/PLAY.md "Release player".
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v; else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined) el.append(kid.nodeType ? kid : String(kid));
  return el;
};
const ls = { get(k, d) { try { const v = localStorage.getItem("fs7p." + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
             set(k, v) { try { localStorage.setItem("fs7p." + k, JSON.stringify(v)); } catch (_) {} } };

// RetroPad bits, PlayStation names (the core maps them to the PS pad)
const BIT = { cross: 0, square: 1, select: 2, start: 3, up: 4, down: 5, left: 6, right: 7,
              circle: 8, triangle: 9, l1: 10, r1: 11, l2: 12, r2: 13, l3: 14, r3: 15 };
const KEYS = { ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right",
  KeyX: "circle", KeyZ: "cross", KeyS: "triangle", KeyA: "square", Enter: "start",
  KeyV: "select", ShiftLeft: "select", ShiftRight: "select", KeyQ: "l1", KeyW: "r1", Digit1: "l2", Digit2: "r2" };
// standard Gamepad mapping, index -> PlayStation button (0 bottom, 1 right, 2 left, 3 top)
const PAD_PS = ["cross", "circle", "square", "triangle", "l1", "r1", "l2", "r2", "select", "start", "l3", "r3", "up", "down", "left", "right"];
const PAD_XBOX = ["circle", "cross", "triangle", "square", "l1", "r1", "l2", "r2", "select", "start", "l3", "r3", "up", "down", "left", "right"];

const settings = Object.assign({ size: 100, opacity: 55, haptics: true, pad: null, sharp: true, fps: false, xbox: false, name: "", download: "auto" },
                               ls.get("settings", {}));
// a touch screen: phones, and iPads (which say "Macintosh" in their user agent, and may have a trackpad
// or keyboard attached, so (pointer: coarse) can be false there: maxTouchPoints still tells)
const touchDevice = navigator.maxTouchPoints > 0 || matchMedia("(pointer: coarse), (any-pointer: coarse)").matches || "ontouchstart" in window;
const params = new URLSearchParams(location.search);
// Fast loading (T490, docs/PLAY.md): the core reads FF7's data 8x faster with instant seeks and
// keeps movies and XA audio in real time; ?fastcd=off plays with the accurate drive
// (?fastcd=2|4|16|32 another speed). A release core without the option ignores it.
const fastCd = () => { const v = params.get("fastcd") || "8"; return v === "off" || v === "0" ? "disabled" : v; };
// Streaming (T507): with a core that has it, the CD drive waits for a sector that is still on its way
// instead of the page freezing for a network round trip. On by default; ?fastcd=off is the stock drive,
// blocking reads included, unless ?cdwait=on. ?cdwait=off: the old blocking reads.
// ?cdwait=<ms> (tests): a read that jumps elsewhere on the disc answers "not yet" for that long.
const cdWait = () => { const v = params.get("cdwait"); if (v === "off" || v === "0") return false; if (v) return true; return fastCd() !== "disabled"; };
const cdWaitDebug = () => { const v = +params.get("cdwait"); return v > 1 ? v : 0; };
// what the report says: a release core built before T490 has no fast CD (core.json without patches_sha1)
const cdLabel = () => (release && release.core && release.core.patches_sha1 && fastCd() !== "disabled")
  ? `fast CD ${fastCd()}x` : "accurate CD";
let worker, release = null, manifest = null, ready = false, startedPlay = false;
let inputSab = null, inputView = null;
let actx = null, audioNode = null, audioPath = "", under = 0, audioAvail = 0, audioPeak = 0, audioPlayed = 0;
let pending = new Map(), nextId = 1;
let diskIndex = 0, loadInfo = null, lastStats = null;
const held = { key: 0, touch: 0, pad: 0, auto: 0 };
let sentMask = -1;

// ---------------------------------------------------------------- helpers
function toast(msg, ms = 2600) {
  const t = $("#toast");
  t.textContent = msg; t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => { t.hidden = true; }, ms);
}
function overlay(text, progress = null, go = false) {
  $("#overlay").hidden = text === null;
  if (text === null) return;
  $("#overlay-text").textContent = text;
  $("#overlay-bar").hidden = progress === null;
  if (progress !== null) $("#overlay-bar i").style.width = Math.round(progress * 100) + "%";
  $("#overlay-go").hidden = !go;
}
function ask(type, extra = {}, transfer = []) {
  const id = nextId++;
  return new Promise((res, rej) => { pending.set(id, { res, rej }); worker.postMessage({ type, id, ...extra }, transfer); });
}
function deviceId() {
  let d = ls.get("device");
  if (!d) { d = "d-" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4); ls.set("device", d); }
  return d;
}
function deviceName() {
  if (settings.name) return settings.name;
  const ua = navigator.userAgent;
  return /iPhone/.test(ua) ? "iPhone" : /iPad/.test(ua) ? "iPad" : /Android/.test(ua) ? "Android" : /Mac/.test(ua) ? "Mac" : "Browser";
}
const fmtTime = (s) => s ? s.replace("T", " ").slice(0, 16) : "";

// ---------------------------------------------------------------- IndexedDB (card, states)
const db = (() => {
  let p = null;
  const open = () => p || (p = new Promise((res, rej) => {
    const r = indexedDB.open("fs7-player", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("kv");
    r.onsuccess = () => res(r.result); r.onerror = () => { p = null; rej(r.error); };
  }));
  const tx = async (mode, fn) => { const d = await open(); return new Promise((res, rej) => {
    const t = d.transaction("kv", mode); const s = t.objectStore("kv"); const r = fn(s);
    t.oncomplete = () => res(r && r.result); t.onabort = () => rej(t.error || new Error("storage transaction aborted")); t.onerror = () => rej(t.error || r.error || new Error("browser storage write failed")); }); };
  return { get: (k) => tx("readonly", (s) => s.get(k)),
           put: (k, v) => tx("readwrite", (s) => s.put(v, k)) };
})();

async function gzip(u8) {
  if (!window.CompressionStream) return { data: u8, gz: false };
  const s = new Blob([u8]).stream().pipeThrough(new CompressionStream("gzip"));
  return { data: new Uint8Array(await new Response(s).arrayBuffer()), gz: true };
}
async function gunzip(u8) {
  const s = new Blob([u8]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(s).arrayBuffer());
}

// ---------------------------------------------------------------- boot
async function boot() {
  applySettings();
  overlay("Loading the release…", 0);
  try { if (navigator.storage && navigator.storage.persist) navigator.storage.persist(); } catch (_) {}
  const rel = await (await fetch("api/releases")).json();
  const want = params.get("release") || rel.latest;
  release = rel.releases.find((r) => r.folder === want) || rel.releases[0];
  if (!release) { overlay("No release yet. On the mini: make release (docs/PLAY.md)"); return; }
  manifest = release;
  $("#version").textContent = `${release.version || release.folder}${release.commit ? " · " + release.commit.slice(0, 8) : ""}`;
  $("#sheet-release").textContent = `release ${release.version || release.folder}`;
  document.title = `Final Seinfeld 7 ${release.version || ""}`.trim();
  const base = `release/${encodeURIComponent(release.folder)}/`;
  const discs = release.discs.map((d) => ({ file: d.file, bytes: d.bytes, url: new URL(base + encodeURIComponent(d.file), location.href).href,
                                            key: `${release.folder}-${(d.sha1 || "").slice(0, 10)}-d${d.disc}-c64` }));   // -c64: 64 KB chunks (T507)
  // Demo: Reactor's own disc 1 (T310): after the regular discs, in the core's list but fetched and cached only
  // once the Demo: Reactor quick start puts it in; everything else plays the regular discs
  demoIndex = null;
  if (release.demo_disc) {
    const d = release.demo_disc;
    demoIndex = discs.length;
    discs.push({ file: d.file, bytes: d.bytes, url: new URL(base + encodeURIComponent(d.file), location.href).href,
                 key: `${release.folder}-${(d.sha1 || "").slice(0, 10)}-demo-c64`, lazy: true });
  }
  let coreUrl, wasmUrl;
  if (release.core && release.core.in_release) {
    coreUrl = new URL(base + "core/fs7core.js", location.href).href;
    wasmUrl = new URL(base + "core/fs7core.wasm", location.href).href;
  } else {
    const cj = await (await fetch("core/core.json")).json();
    coreUrl = new URL(`core/fs7core.js?v=${encodeURIComponent(cj.built)}`, location.href).href;
    wasmUrl = new URL(`core/fs7core.wasm?v=${encodeURIComponent(cj.built)}`, location.href).href;
  }
  const m3u = release.m3u ? { name: release.m3u, text: discs.map((d) => d.file).join("\n") + "\n" } : null;
  renderDiscs(release.discs.length);
  renderAbout();
  const card = await db.get(activeCard());
  const mine = activeCard() === "card" ? card : await db.get("card");
  if (mine && mine.sync && mine.sync !== ls.get("card-revision")) {
    cardDirty = mine;
    cardTimer = setTimeout(flushCard, 4000);
  }
  setTimeout(retrySlots, 4000);
  worker = new Worker("static/emu-worker.js");
  worker.onmessage = onWorker;
  worker.onerror = (e) => overlay("The emulator stopped: " + (e.message || e));
  const msg = { type: "init", cardKey: activeCard(), slow: +params.get("cpu") || 1, coreUrl, wasmUrl, discs, m3u, card: card ? card.data.buffer.slice(0) : null,
                options: { pcsx_rearmed_bios: "HLE", pcsx_rearmed_region: "NTSC", pcsx_rearmed_memcard2: "none",
                           pcsx_rearmed_fs7_fastcd: fastCd() },
                cdwait: cdWait(), cdwaitDebug: cdWaitDebug(), download: params.get("download") || settings.download,
                noopfs: params.has("noopfs"), memcap: +params.get("memcap") || 0, quota: +params.get("quota") || 0 };
  const transfer = [];
  const shared = window.crossOriginIsolated && window.SharedArrayBuffer && !params.has("nosab");
  if (shared) {
    inputSab = new SharedArrayBuffer(4); inputView = new Int32Array(inputSab); msg.inputSab = inputSab;
    vsyncSab = new SharedArrayBuffer(4); vsyncView = new Int32Array(vsyncSab); msg.vsyncSab = vsyncSab;
    frameSab = new SharedArrayBuffer(64 + 3 * FRAME_SLOT);
    frameHdr = new Int32Array(frameSab, 0, 16);
    frameSlots = [0, 1, 2].map((k) => new Uint8Array(frameSab, 64 + k * FRAME_SLOT, FRAME_SLOT));
    msg.frameSab = frameSab;
  } else {
    msg.pool = [0, 1, 2].map(() => new ArrayBuffer(FRAME_SLOT));
    transfer.push(...msg.pool);
  }
  setupScreen();
  if (msg.card) transfer.push(msg.card);
  worker.postMessage(msg, transfer);
  overlay("Starting the emulator…", 0.1);
  requestAnimationFrame(frameLoop);
}

// ---------------------------------------------------------------- the picture
// The worker leaves each new picture in a shared triple buffer (or posts a pooled
// buffer); on every display refresh this draws the newest one with WebGL, scaled
// to the screen with "sharp bilinear" (whole-pixel blocks, blended only at their
// edges: crisp without shimmer at any size) or plain bilinear. The refresh also
// wakes the worker, so frames are made in step with the display (one per refresh
// at 60 Hz, one per two at 120 Hz). Nothing here allocates per frame.
const FRAME_SLOT = 1024 * 512 * 4;
let frameSab = null, frameHdr = null, frameSlots = null, vsyncSab = null, vsyncView = null;
const scr = { gl: null, ctx: null, tex: null, uTex: null, uOut: null, uSharp: null, tw: 0, th: 0, img: null, cw: 0, ch: 0, bound: false };
const copy = new Uint8Array(FRAME_SLOT);
let copyView = null, copyN = 0, lastSeq = 0, posted = null;
const raf = { gaps: new Float32Array(2400), n: 0, last: 0, shown: 0, dropped: 0, dupes: 0 };

function setupScreen() {
  const c = $("#screen");
  const gl = params.has("no-webgl") ? null : c.getContext("webgl", { alpha: false, antialias: false, depth: false, stencil: false,
                                                                     preserveDrawingBuffer: false, powerPreference: "high-performance" });
  if (!gl) { scr.ctx = c.getContext("2d", { alpha: false }); return; }
  const sh = (type, src) => { const o = gl.createShader(type); gl.shaderSource(o, src); gl.compileShader(o); return o; };
  const prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, "attribute vec2 p; varying vec2 uv; void main(){ uv = vec2(p.x * .5 + .5, .5 - p.y * .5); gl_Position = vec4(p, 0., 1.); }"));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, `precision mediump float; varying vec2 uv; uniform sampler2D tex; uniform vec2 tsize, osize; uniform float sharp;
    void main(){
      vec2 texel = uv * tsize;
      vec2 scale = max(floor(osize / tsize), 1.);
      vec2 c = fract(texel) - .5;
      vec2 range = .5 - .5 / scale;
      vec2 f = (c - clamp(c, -range, range)) * scale + .5;
      vec2 sharpUv = (floor(texel) + f) / tsize;
      gl_FragColor = vec4(texture2D(tex, mix(uv, sharpUv, sharp)).rgb, 1.);
    }`));
  gl.linkProgram(prog);
  gl.useProgram(prog);
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  scr.tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, scr.tex);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  scr.uTex = gl.getUniformLocation(prog, "tsize"); scr.uOut = gl.getUniformLocation(prog, "osize"); scr.uSharp = gl.getUniformLocation(prog, "sharp");
  scr.gl = gl;
  if (!scr.bound) {
    scr.bound = true;
    c.addEventListener("webglcontextlost", (e) => { e.preventDefault(); }, false);
    c.addEventListener("webglcontextrestored", () => { scr.tw = scr.th = 0; scr.cw = scr.ch = 0; setupScreen(); }, false);
  }
}

function fitCanvas() {
  const c = $("#screen");
  const w = Math.max(1, Math.round(c.clientWidth * devicePixelRatio)), h = Math.max(1, Math.round(c.clientHeight * devicePixelRatio));
  if (w !== scr.cw || h !== scr.ch) { scr.cw = w; scr.ch = h; c.width = w; c.height = h; if (scr.gl) scr.gl.viewport(0, 0, w, h); }
}
addEventListener("resize", () => { scr.cw = 0; });

function draw(w, h, px) {
  const gl = scr.gl;
  if (!gl) {         // no WebGL: 2D at the picture's own size, the page scales it
    const c = $("#screen");
    if (!scr.img || scr.img.width !== w || scr.img.height !== h) { c.width = w; c.height = h; scr.img = new ImageData(w, h); scr.cw = 0; }
    scr.img.data.set(px.subarray(0, w * h * 4)); scr.ctx.putImageData(scr.img, 0, 0);
    return;
  }
  if (gl.isContextLost()) return;
  fitCanvas();
  if (w !== scr.tw || h !== scr.th) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    scr.tw = w; scr.th = h;
  } else {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
  }
  gl.uniform2f(scr.uTex, w, h);
  gl.uniform2f(scr.uOut, scr.cw, scr.ch);
  gl.uniform1f(scr.uSharp, settings.sharp ? 1 : 0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function frameLoop(t) {
  requestAnimationFrame(frameLoop);
  if (raf.last) raf.gaps[raf.n++ % raf.gaps.length] = t - raf.last;
  raf.last = t;
  // wake the emulator for this refresh
  if (startedPlay) {
    if (vsyncView) { Atomics.add(vsyncView, 0, 1); Atomics.notify(vsyncView, 0); }
    else if (worker) worker.postMessage({ type: "vsync" });
  }
  if (frameHdr) {
    const seq = Atomics.load(frameHdr, 2);
    if (seq === lastSeq) { if (startedPlay) raf.dupes++; return; }
    const s = Atomics.load(frameHdr, 0);
    Atomics.store(frameHdr, 1, s);                     // the worker won't write this slot now
    const w = frameHdr[3 + 2 * s], h = frameHdr[4 + 2 * s], n = w * h * 4;
    if (n !== copyN) { copyN = n; copyView = copy.subarray(0, n); }
    copyView.set(frameSlots[s].subarray(0, n));         // WebGL won't read a shared buffer
    if (lastSeq) raf.dropped += Math.max(0, seq - lastSeq - 1);
    lastSeq = seq;
    draw(w, h, copyView);
    raf.shown++;
  } else if (posted) {
    const m = posted; posted = null;
    const n = m.w * m.h * 4;
    if (n !== copyN || !copyView || copyView.buffer !== m.buf) { copyN = n; copyView = new Uint8Array(m.buf, 0, n); }
    draw(m.w, m.h, copyView);
    copyView = null; copyN = 0;
    worker.postMessage({ type: "frame_back", buf: m.buf }, [m.buf]);
    raf.shown++;
  } else if (startedPlay) raf.dupes++;
}

function onWorker(e) {
  const m = e.data;
  if (m.id && pending.has(m.id)) {
    const p = pending.get(m.id); pending.delete(m.id);
    if (m.type === "error") p.rej(new Error(m.message)); else p.res(m);
    return;
  }
  switch (m.type) {
    case "ready":
      ready = true; loadInfo = m.load; diskIndex = 0;
      overlay(touchDevice ? "Tap to play" : "Click or press a key to play", null, true);
      $("#overlay-text").textContent = "";
      if (params.has("autostart")) start(); else offerResume().catch(() => {});
      break;
    case "frame":             // no SharedArrayBuffer: a pooled buffer, drawn on the next refresh
      if (posted) { raf.dropped++; worker.postMessage({ type: "frame_back", buf: posted.buf }, [posted.buf]); }
      posted = m;
      break;
    case "card": rememberCard(m.data, m.key); break;
    case "progress": if (sheetOpen()) renderDiscCache(); break;
    case "netwait": $("#netwait").hidden = !m.on; break;          // the drive is waiting for the network
    case "cachefull": toast("The browser's disc storage is full: the game keeps streaming from the network", 6000); break;
    case "log": if (params.has("debug")) console.log(m.text); break;
    case "error": toast("⚠ " + m.message, 6000); console.error(m.message); break;
  }
}

// first tap/click/key: sound on (needs a user gesture on phones), then run
async function start() {
  if (!ready || startedPlay) return;
  startedPlay = true;
  hideOffer();
  overlay(null);
  worker.postMessage({ type: "pause", value: false });
  startAudio();
  wakeLock();
  if (touchDevice && !ls.get("hinted")) { toast("FF7 confirms with ○ and cancels with ✕", 4000); ls.set("hinted", true); }
}

// Sound on phones. The AudioContext is made and resumed inside the first tap's
// handler (touchend/click/key: what iOS counts as a gesture). On iPhone a silent
// looping <audio> element started in the same gesture moves Web Audio onto the
// media channel, so it plays with the ringer switch off (navigator.audioSession
// too, where it exists). If the context is suspended or "interrupted" (a call,
// Siri, another app), a "Tap for sound" button shows until a tap resumes it.
// AudioWorklet where available, else a ScriptProcessor; a SharedArrayBuffer ring
// when the page is cross-origin isolated, else chunks on a MessagePort.
let silentEl = null;
function silentUrl() {
  const n = 8000, b = new Uint8Array(44 + n), v = new DataView(b.buffer);
  const str = (o, x) => { for (let i = 0; i < x.length; i++) b[o + i] = x.charCodeAt(i); };
  str(0, "RIFF"); v.setUint32(4, 36 + n, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true);
  v.setUint16(22, 1, true); v.setUint32(24, 8000, true); v.setUint32(28, 8000, true); v.setUint16(32, 1, true); v.setUint16(34, 8, true);
  str(36, "data"); v.setUint32(40, n, true); b.fill(128, 44);
  return URL.createObjectURL(new Blob([b], { type: "audio/wav" }));
}
function unlockMedia() {
  try {
    if (!silentEl) { silentEl = document.createElement("audio"); silentEl.src = silentUrl(); silentEl.loop = true;
                     silentEl.setAttribute("playsinline", ""); silentEl.setAttribute("x-webkit-airplay", "deny"); }
    const p = silentEl.play(); if (p && p.catch) p.catch(() => {});
  } catch (_) {}
}
function startAudio() {             // call from inside a user gesture
  if (actx) { resumeAudio(); return; }
  if (!window.isSecureContext) { toast("Sound needs the https address"); return; }
  try { if (navigator.audioSession) navigator.audioSession.type = "playback"; } catch (_) {}
  unlockMedia();
  const AC = window.AudioContext || window.webkitAudioContext;
  // ?rate=48000: a 48 kHz device like most iPhones (tests the resampler)
  try { actx = new AC({ latencyHint: "interactive", sampleRate: +params.get("rate") || 44100 }); } catch (_) { actx = new AC({ latencyHint: "interactive" }); }
  actx.resume().catch(() => {});
  actx.onstatechange = audioState;
  setupAudio().catch((e) => { toast("⚠ sound: " + e.message, 5000); console.error(e); });
}
async function setupAudio() {
  const shared = window.crossOriginIsolated && window.SharedArrayBuffer && !params.has("nosab");
  const sab = shared ? new SharedArrayBuffer(8 + 2 * 44100 * 2) : null;    // 1 s ring
  let port = null, minTarget = 0;
  audioPath = "";
  if (window.AudioWorkletNode && actx.audioWorklet && !params.has("scriptaudio")) {
    try {
      await actx.audioWorklet.addModule("static/pcm.js");
      await actx.audioWorklet.addModule("static/audio-worklet.js");
      audioNode = new AudioWorkletNode(actx, "fs7-pcm", { numberOfInputs: 0, outputChannelCount: [2], processorOptions: { rate: 44100, sab } });
      audioNode.port.onmessage = (ev) => audioReport(ev.data);
      if (!sab) { const ch = new MessageChannel(); audioNode.port.postMessage({ port: ch.port2 }, [ch.port2]); port = ch.port1; }
      audioPath = "worklet";
    } catch (e) { console.warn("AudioWorklet failed, using a ScriptProcessor", e); audioNode = null; }
  }
  if (!audioNode) {
    // the fallback: a ScriptProcessor on the page pulls from the same source (2048-sample blocks on the main thread: keep ~140 ms queued; the worker hears every block's count)
    const src = new Fs7PcmSource(44100, actx.sampleRate, sab);
    audioNode = actx.createScriptProcessor(2048, 0, 2);
    let blocks = 0, wport = null;
    audioNode.onaudioprocess = (ev) => {
      const ob = ev.outputBuffer;
      src.fill(ob.getChannelData(0), ob.numberOfChannels > 1 ? ob.getChannelData(1) : ob.getChannelData(0), ob.length);
      if (wport) wport.postMessage({ played: src.played });
      if ((++blocks & 3) === 0) audioReport(src.report());
    };
    if (!sab) { const ch = new MessageChannel(); wport = ch.port2; wport.onmessage = (ev) => src.push(ev.data); port = ch.port1; }
    minTarget = 2048 * 2 * 3;
    audioPath = "script";
  }
  audioNode.connect(actx.destination);
  audioPath += sab ? "+shared" : "+port";
  worker.postMessage({ type: "audio", sab, port, minTarget }, port ? [port] : []);
  audioState();
}
function audioReport(d) { under = d.under; audioAvail = d.avail; audioPeak = Math.max(audioPeak, d.peak || 0); audioPlayed = d.played || 0; }
function resumeAudio() {            // inside a gesture
  if (!actx) { startAudio(); return; }
  unlockMedia();
  if (actx.state !== "running") actx.resume().then(audioState, audioState);
  audioState();
}
function audioState() {
  const on = actx && actx.state === "running";
  // while the sound card is stopped (an iOS interruption, a suspended context) the game keeps running on
  // the clock instead of waiting for the sound card; the "Tap for sound" button brings the sound back
  if (worker && audioNode && on !== audioClock) { audioClock = on; worker.postMessage({ type: "audioclock", on }); }
  $("#btn-sound").textContent = on ? "🔊" : "🔇";
  $("#tap-sound").hidden = !(startedPlay && actx && !on && !soundOff && document.visibilityState === "visible");
}
let soundOff = false, audioClock = true;
$("#tap-sound").addEventListener("click", (e) => { e.stopPropagation(); soundOff = false; resumeAudio(); });

function toggleSound() {
  if (!actx) { startAudio(); return; }
  if (actx.state === "running") { soundOff = true; actx.suspend().then(audioState, audioState); if (silentEl) silentEl.pause(); }
  else { soundOff = false; resumeAudio(); }
}

let lock = null;
async function wakeLock() {
  try { if (navigator.wakeLock && document.visibilityState === "visible") { lock = await navigator.wakeLock.request("screen"); } } catch (_) {}
}
document.addEventListener("visibilitychange", () => {
  if (!worker || !startedPlay) return;
  const hidden = document.visibilityState !== "visible";
  worker.postMessage({ type: "pause", value: hidden });
  if (actx) {
    if (hidden) { actx.suspend().catch(() => {}); if (silentEl) silentEl.pause(); }
    else if (!soundOff) { actx.resume().then(audioState, audioState); setTimeout(audioState, 400); }   // may need a tap: the button shows
  }
  if (hidden) { flushCard(); autosaveNow("hidden"); } else wakeLock();
});
addEventListener("pagehide", () => { flushCard(); autosaveNow("pagehide"); });

// ---------------------------------------------------------------- input
function mask() { return held.key | held.touch | held.pad | held.auto; }
function pushInput() {
  const m = mask();
  if (m === sentMask) return;
  sentMask = m;
  if (inputView) Atomics.store(inputView, 0, m); else if (worker) worker.postMessage({ type: "input", mask: m });
  showPressed(m);
}
const bitOf = (names) => names.reduce((m, n) => m | (1 << BIT[n]), 0);

const keysDown = new Set();
addEventListener("keydown", (e) => {
  if (e.target instanceof Element && e.target.matches("input, select, textarea")) return;
  if (!startedPlay && ready && !offering) { start(); }
  if (offering) return;                                  // Resume or Start from the title: the buttons (focused)
  if (e.code === "Escape") { sheetOpen() ? closeSheet() : openSheet(); e.preventDefault(); return; }
  if (sheetOpen()) return;
  if (e.code === "KeyF" && !e.repeat) { setSpeed(speed === 1 ? 4 : 1); return; }
  const b = KEYS[e.code];
  if (b) { keysDown.add(e.code); held.key = bitOf([...keysDown].map(code => KEYS[code])); pushInput(); e.preventDefault(); }
});
addEventListener("keyup", (e) => {
  const b = KEYS[e.code];
  if (b) { keysDown.delete(e.code); held.key = bitOf([...keysDown].map(code => KEYS[code])); pushInput(); }
});
addEventListener("blur", () => { keysDown.clear(); held.key = 0; touches.clear(); touchUpdate(); });

let speed = 1;
function setSpeed(v) { speed = v; worker.postMessage({ type: "speed", value: v }); toast(v > 1 ? `Fast forward ×${v} (F again for normal)` : "Normal speed"); }

// gamepad: polled each animation frame while one is connected
let pads = 0;
addEventListener("gamepadconnected", () => {
  const was = pads++;
  toast("Gamepad connected");
  if (!startedPlay && ready && !offering) overlay("Press any button to play", null, true);
  if (!was) pollPads();
});
addEventListener("gamepaddisconnected", () => { pads = Math.max(0, pads - 1); held.pad = 0; pushInput(); });
function pollPads() {
  if (!pads) return;
  let m = 0;
  const map = settings.xbox ? PAD_XBOX : PAD_PS;
  for (const gp of navigator.getGamepads ? navigator.getGamepads() : []) {
    if (!gp) continue;
    gp.buttons.forEach((b, i) => { if ((b.pressed || b.value > 0.5) && map[i]) m |= 1 << BIT[map[i]]; });
    const [x = 0, y = 0] = gp.axes;
    if (x < -0.5) m |= 1 << BIT.left; if (x > 0.5) m |= 1 << BIT.right;
    if (y < -0.5) m |= 1 << BIT.up; if (y > 0.5) m |= 1 << BIT.down;
  }
  if (m && !startedPlay && ready) { if (offering) { if (!held.pad) resumeAuto(); } else start(); }
  if (m !== held.pad) { held.pad = m; pushInput(); }
  requestAnimationFrame(pollPads);
}

// ---------------------------------------------------------------- the touch pad
// Every finger is tracked; where it is decides what it presses, so a thumb can
// roll from ✕ to ○ or round the d-pad (diagonals press two arrows).
const touches = new Map();     // pointerId -> set of button names
let geo = null;
function measure() {
  const r = (el) => el.getBoundingClientRect();
  const d = r($("#dpad"));
  geo = {
    dpad: { cx: d.left + d.width / 2, cy: d.top + d.height / 2, r: d.width / 2 },
    buttons: $$("#pad button[data-btn]").map((b) => {
      const q = r(b);
      return { name: b.dataset.btn, round: b.closest(".face") !== null, cx: q.left + q.width / 2, cy: q.top + q.height / 2,
               w: q.width, h: q.height, rad: Math.max(q.width, q.height) / 2 };
    }),
  };
}
function hit(x, y) {
  if (!geo) measure();
  const out = new Set();
  const d = geo.dpad;
  const dx = x - d.cx, dy = y - d.cy, dist = Math.hypot(dx, dy);
  if (dist < d.r * 1.45 && dist > d.r * 0.16) {
    // 8 sectors of 45°: a diagonal presses both arrows
    const a = (Math.atan2(dy, dx) * 180 / Math.PI + 360 + 22.5) % 360;
    const sector = Math.floor(a / 45);
    const dirs = [["right"], ["right", "down"], ["down"], ["down", "left"], ["left"], ["left", "up"], ["up"], ["up", "right"]][sector];
    dirs.forEach((n) => out.add(n));
    return out;
  }
  if (dist <= d.r * 0.16) return out;     // dead centre
  // face buttons: the nearest within reach (generous: a thumb is big); others: their box plus a margin
  let best = null, bestD = 1e9;
  for (const b of geo.buttons) {
    if (b.round) {
      const bd = Math.hypot(x - b.cx, y - b.cy) / b.rad;          // in radii
      if (bd < 1.5 && bd < bestD) { best = b; bestD = bd; }
    } else {
      // shoulders, Start/Select: inside the box plus a margin; the nearest wins where margins overlap
      const ex = Math.max(0, Math.abs(x - b.cx) - b.w / 2), ey = Math.max(0, Math.abs(y - b.cy) - b.h / 2);
      const bd = Math.hypot(ex, ey) / 14 + Math.hypot((x - b.cx) / b.w, (y - b.cy) / b.h) * 0.01;
      if (ex < 14 && ey < 14 && bd < bestD) { best = b; bestD = bd; }
    }
  }
  if (best) out.add(best.name);
  return out;
}
let lastHaptic = new Set();
function touchUpdate() {
  const names = new Set();
  for (const s of touches.values()) for (const n of s) names.add(n);
  const fresh = [...names].some((n) => !lastHaptic.has(n));
  lastHaptic = names;
  if (fresh) buzz();
  held.touch = bitOf([...names]);
  pushInput();
}
function buzz() {
  if (!settings.haptics) return;
  if (navigator.vibrate) { try { navigator.vibrate(8); } catch (_) {} return; }
  // iOS 18+: toggling a switch checkbox through its label gives a light tick
  try { $("#haptic").click(); } catch (_) {}
}
function showPressed(m) {
  for (const b of $$("#pad [data-btn]")) b.classList.toggle("on", !!(m & (1 << BIT[b.dataset.btn])));
  for (const a of $$("#pad .arm")) a.classList.toggle("on", !!(m & (1 << BIT[a.dataset.dir])));
}
const padEl = $("#pad");
function onPointer(e) {
  if (e.pointerType === "mouse" && !document.body.classList.contains("forcepad")) return;
  e.preventDefault();
  if (e.type === "pointerdown") { try { padEl.setPointerCapture(e.pointerId); } catch (_) {} }
  if (e.type === "pointerup" || e.type === "pointercancel") touches.delete(e.pointerId);
  else touches.set(e.pointerId, hit(e.clientX, e.clientY));
  touchUpdate();
}
for (const t of ["pointerdown", "pointermove", "pointerup", "pointercancel"]) padEl.addEventListener(t, onPointer, { passive: false });
// nothing on the page scrolls, zooms, selects or opens a long-press menu
for (const t of ["touchstart", "touchmove"]) $("#app").addEventListener(t, (e) => { if (e.cancelable) e.preventDefault(); }, { passive: false });
for (const t of ["gesturestart", "gesturechange", "dblclick", "contextmenu", "selectstart"]) document.addEventListener(t, (e) => {
  if (!(e.target instanceof Element && e.target.closest("#sheet"))) e.preventDefault(); });
addEventListener("resize", () => { geo = null; });
addEventListener("orientationchange", () => { geo = null; setTimeout(applyPadScale, 300); });
// the first touch anywhere (pointerup/touchend count as the user gesture iOS wants for sound)
for (const t of ["pointerup", "touchend", "click"]) addEventListener(t, (e) => {
  if (e.target instanceof Element && e.target.closest("#sheet, #bar")) return;
  if (offering) return;                                  // the offer's own buttons decide
  if (ready && !startedPlay) start(); else if (startedPlay && !soundOff && (!actx || actx.state !== "running") && document.visibilityState === "visible") resumeAudio();
}, { passive: true });

// ---------------------------------------------------------------- discs & state serialization
let demoIndex = null;      // the demo disc's place in the core's disc list (null: the release has none)
let stateChain = Promise.resolve();
function queueStateOp(action) {
  const cur = stateChain.catch(() => {}).then(action);
  stateChain = cur;
  return cur;
}
async function _ensureDisc(i) {
  if (!Number.isInteger(i) || i < 0 || i >= release.discs.length + (demoIndex !== null ? 1 : 0)) throw new Error("this save needs a disc outside this release");
  if (diskIndex === i) return;
  stateBusy++;
  try {
    const r = await ask("disc", { index: i });
    diskIndex = r.index;
  } finally { stateBusy--; }
  if (diskIndex !== i) throw new Error("could not insert the saved disc");
}
function ensureDisc(i) { return queueStateOp(() => _ensureDisc(i)); }
// Keep the disc, card and the operation that needs them together, including on a failed restore.
function withGameMedia(disc, card, action) {
  return queueStateOp(async () => {
    const oldDisc = diskIndex, oldCard = activeCard();
    stateBusy++;
    try {
      if (disc != null) await _ensureDisc(disc - 1);
      if (card) await useCard(card);
      await action();
    } catch (error) {
      if (diskIndex !== oldDisc) await _ensureDisc(oldDisc);
      if (activeCard() !== oldCard) await useCard(oldCard);
      throw error;
    } finally { stateBusy--; }
  });
}
async function newGame() {
  try {
    await withGameMedia(1, "card", () => worker.postMessage({ type: "reset" }));
    lastQuick = null;
    if (!startedPlay) start();
    closeSheet();
  } catch (error) { toast("Could not start a new game: " + error.message, 5000); }
}

// ---------------------------------------------------------------- memory card
// The card in slot 1 is yours ("card", synced to the mini) unless a quick start put its own in
// ("card:<id>", e.g. the Demo: Reactor); Saves -> Back to my card swaps yours back.
const activeCard = () => ls.get("activeCard", "card");
let cardTimer = null, cardDirty = null, cardUpload = null;
function saveError(error) { toast("Save failed: " + (error?.message || "browser storage unavailable"), 6000); }
async function responseBytes(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("HTTP " + response.status);
  return new Uint8Array(await response.arrayBuffer());
}
const pendingCards = new Map();
function rememberCard(data, key) {
  pendingCards.set(key, data);
  saveCard(data, key).then(() => {
    if (pendingCards.get(key) === data) pendingCards.delete(key);
  }).catch(() => {
    if (pendingCards.get(key) !== data) return;
    toast("Memory card write failed in this browser. Keep this tab open to retry.", 6000);
    setTimeout(() => { if (pendingCards.get(key) === data) rememberCard(data, key); }, 4000);
  });
}
async function saveCard(data, key) {
  const rec = { data, saved: new Date().toISOString(), release: release.folder };
  if (key === "card") rec.sync = crypto.randomUUID();
  await db.put(key, rec);
  if (key === "card") {
    cardDirty = rec;
    clearTimeout(cardTimer);
    cardTimer = setTimeout(flushCard, 4000);
  }
  if (sheetOpen()) renderSaves();
}
function flushCard() {
  if (cardUpload) return cardUpload;
  clearTimeout(cardTimer);
  cardUpload = (async () => {
    while (cardDirty) {
      const rec = cardDirty;
      const r = await fetch(`api/sync/${deviceId()}/card`, { method: "PUT", body: rec.data, signal: globalThis.AbortSignal?.timeout?.(15000),
        headers: { "X-FS7-Name": deviceName(), "X-FS7-Release": rec.release, "Content-Type": "application/octet-stream" } });
      if (!r.ok) throw new Error("HTTP " + r.status);
      ls.set("card-synced", new Date().toISOString());
      ls.set("card-revision", rec.sync);
      if (cardDirty === rec) cardDirty = null;
    }
    return true;
  })().catch(() => {
    clearTimeout(cardTimer);
    cardTimer = setTimeout(flushCard, 30000);
    return false;
  }).finally(() => { cardUpload = null; if (sheetOpen()) renderSaves(); });
  return cardUpload;
}

// ---------------------------------------------------------------- save states
const SLOTS = 4;
const slotWrites = new Map(), slotCopies = new Map();
async function thumbOf(m) {
  const c = new OffscreenCanvas(m.w, m.h);
  c.getContext("2d").putImageData(new ImageData(m.picture, m.w, m.h), 0, 0);
  const small = new OffscreenCanvas(160, 120);
  small.getContext("2d").drawImage(c, 0, 0, 160, 120);
  return await small.convertToBlob({ type: "image/jpeg", quality: 0.8 });
}
function queueSlot(queue, slot, action) {
  const previous = queue.get(slot) || Promise.resolve();
  const current = previous.catch(() => {}).then(action).finally(() => {
    if (queue.get(slot) === current) queue.delete(slot);
  });
  queue.set(slot, current);
  return current;
}
function saveSlot(slot) {
  return queueSlot(slotWrites, slot, () => writeSlot(slot)).then(() => syncSlot(slot, true));
}
async function writeSlot(slot) {
  const disc = diskIndex + 1;
  const m = await ask("save_state");
  const z = await gzip(m.data);
  const thumb = await thumbOf(m);
  // the picture as bytes, not a Blob: Safari's private browsing can't keep Blobs in IndexedDB (the save would fail)
  const rec = { data: z.data, gz: z.gz, release: release.folder, saved: new Date().toISOString(),
                thumbBytes: new Uint8Array(await thumb.arrayBuffer()), disc, sync: crypto.randomUUID() };
  await db.put("state:" + slot, rec);
  toast(`Saved to slot ${slot}`);
  renderSaves();
}
// ---------------------------------------------------------------- autosave (T632)
// A rolling save state in this browser, so a closed tab or a crash loses at most a minute of play: every
// AUTOSAVE_S seconds the game runs with the page showing, and (best effort: it may not finish) when the page
// hides. The session's first autosave moves the last one to "auto-prev", so starting fresh by mistake
// doesn't erase it. Local only: about 1.8 MB each time, too much to copy to the mini every minute (the
// memory card is copied). The start screen offers Resume for this release's latest; both are in
// Menu → Saves. It reuses the worker's save_state and load_state. ?autosave=<seconds> (0: off).
const AUTOSAVE_S = params.has("autosave") ? Math.max(0, +params.get("autosave") || 0) : 60;
const AUTO_KEYS = ["state:auto", "state:auto-prev"];
let autoPlayed = 0, autoRotated = false, autoError = "", stateBusy = 0, offering = null;
function autosaveNow(reason) {
  if (!AUTOSAVE_S || !startedPlay || stateBusy || slotWrites.has("auto")) return Promise.resolve(false);
  return queueSlot(slotWrites, "auto", () => writeAutosave(reason));
}
async function writeAutosave(reason) {
  try {
    const disc = diskIndex + 1, card = activeCard();
    const m = await ask("save_state");
    if (!autoRotated) {
      const last = await db.get(AUTO_KEYS[0]);
      if (last) await db.put(AUTO_KEYS[1], last);
      autoRotated = true;
    }
    const z = await gzip(m.data);
    const thumb = await thumbOf(m);
    // no `sync` field: retrySlots never copies it to the mini
    await db.put(AUTO_KEYS[0], { data: z.data, gz: z.gz, release: release.folder, saved: new Date().toISOString(),
                                 thumbBytes: new Uint8Array(await thumb.arrayBuffer()), disc, card, reason });
    autoError = ""; autoPlayed = 0;
    if (sheetOpen()) renderSaves();
    return true;
  } catch (e) {
    autoError = e?.message || "browser storage unavailable";          // quiet: shown in Saves, tried again later
    autoPlayed = -2 * AUTOSAVE_S;
    if (sheetOpen()) renderSaves();
    return false;
  }
}
setInterval(() => {
  if (!AUTOSAVE_S || !startedPlay || stateBusy || document.visibilityState !== "visible") return;
  if (++autoPlayed >= AUTOSAVE_S) autosaveNow("timer");
}, 1000);
const ago = (iso) => { const s = Math.max(0, (Date.now() - Date.parse(iso)) / 1000);
  return s < 90 ? "just now" : s < 5400 ? `${Math.round(s / 60)} minutes ago` : s < 129600 ? `${Math.round(s / 3600)} hours ago` : fmtTime(iso); };
let resumePicUrl = null;
function setResumePic(bytes) {
  const pic = $("#overlay-resume-pic");
  if (resumePicUrl) { URL.revokeObjectURL(resumePicUrl); resumePicUrl = null; }
  if (bytes) {
    resumePicUrl = URL.createObjectURL(new Blob([bytes], { type: "image/jpeg" }));
    pic.src = resumePicUrl;
  } else {
    pic.removeAttribute("src");
  }
}
async function offerResume() {
  if (!AUTOSAVE_S || startedPlay) return;
  const rec = await db.get(AUTO_KEYS[0]);
  if (!rec || rec.release !== release.folder || startedPlay) return;          // another release's: in Saves only
  offering = rec;
  setResumePic(rec.thumbBytes);
  $("#overlay-resume-when").textContent = `${ago(rec.saved)} · disc ${rec.disc || 1}`;
  $("#overlay-resume").hidden = false;
  $("#overlay-go").textContent = "Start from the title";
  $("#overlay-resume").focus();
}
function hideOffer() { offering = null; setResumePic(null); $("#overlay-resume").hidden = true; }
// the memory card the autosave was made with (a quick start's, e.g. the Demo: Reactor's, or yours)
async function useCard(key) {
  if (key === activeCard()) return;
  const rec = await db.get(key);
  const data = pendingCards.get(key) || rec?.data;
  if (key !== "card" && !data) throw new Error("the saved memory card is missing from this browser");
  if (cardDirty) await flushCard();
  await ask("card", { key, data: data ? data.buffer.slice(0) : null });
  ls.set("activeCard", key);
}
function loadAutosave(key, label) {
  return queueSlot(slotWrites, "auto", async () => {
    const rec = await db.get(key);
    if (!rec) return;
    if (rec.release !== release.folder) toast(`Made on release ${rec.release}; maps load from this release's discs`, 4000);
    await loadStateBytes(rec.data, rec.gz, label, rec.disc, rec.card);
  });
}
function resumeAuto() {
  if (!offering) return;
  hideOffer();
  start();                                               // inside the tap: sound on
  return loadAutosave(AUTO_KEYS[0], "the autosave").catch(saveError);
}
let slotRetry = null;
function retrySlots() {
  for (let slot = 1; slot <= SLOTS; slot++) syncSlot(slot, false).catch(saveError);
}
function syncSlot(slot, notify) {
  return queueSlot(slotCopies, slot, async () => {
    const rec = await db.get("state:" + slot);
    if (!rec?.sync || rec.sync === ls.get("synced-slot-" + slot)) return;
    if (!await copySlot(slot, rec) && notify) toast(`Slot ${slot} saved in this browser. Copy to the mini failed and will retry.`, 5000);
  });
}
async function copySlot(slot, rec) {
  const fd = new FormData();
  fd.append("state", new Blob([rec.data]));
  fd.append("thumb", new Blob([rec.thumbBytes], { type: "image/jpeg" }));
  fd.append("meta", JSON.stringify({ release: rec.release, gz: rec.gz, disc: rec.disc, label: `slot ${slot}` }));
  try {
    const r = await fetch(`api/sync/${deviceId()}/state/${slot}`, { method: "POST", body: fd, signal: globalThis.AbortSignal?.timeout?.(15000),
      headers: { "X-FS7-Name": deviceName() } });
    if (!r.ok) throw new Error("HTTP " + r.status);
    ls.set("synced-slot-" + slot, rec.sync);
    if (sheetOpen()) renderSaves();
    return true;
  } catch (_) {
    clearTimeout(slotRetry);
    slotRetry = setTimeout(retrySlots, 30000);
    return false;
  }
}
async function loadStateBytes(bytes, gz, label, disc, card) {
  await withGameMedia(disc, card, async () => {
    const data = gz ? await gunzip(bytes) : bytes;
    await ask("load_state", { data: data.buffer }, [data.buffer]);
  });
  autoPlayed = 0;
  if (!startedPlay) start();
  toast(`Loaded ${label}`);
}
function loadSlot(slot) {
  return queueSlot(slotWrites, slot, async () => {
    const rec = await db.get("state:" + slot);
    if (!rec) return;
    if (rec.release !== release.folder) toast(`Made on release ${rec.release}; maps load from this release's discs`, 4000);
    await loadStateBytes(rec.data, rec.gz, `slot ${slot}`, rec.disc);
    closeSheet();
  });
}

// ---------------------------------------------------------------- menu sheet
const sheetOpen = () => !$("#sheet").hidden;
function openSheet() {
  $("#sheet").hidden = false;
  renderSaves(); renderDiscCache(); renderQuick(); renderTech();
  ask("stats").then((s) => { diskIndex = s.disk_index; renderDiscs(release.discs.length); }).catch(() => {});
}
function closeSheet() { $("#sheet").hidden = true; }
$("#btn-menu").onclick = () => sheetOpen() ? closeSheet() : openSheet();
$("#sheet-close").onclick = closeSheet;
$("#sheet").addEventListener("click", (e) => { if (e.target.id === "sheet") closeSheet(); });
for (const b of $$(".tabs button")) b.onclick = () => {
  for (const x of $$(".tabs button")) x.classList.toggle("on", x === b);
  for (const t of $$(".tab")) t.hidden = t.dataset.tab !== b.dataset.tab;
};
$("#btn-sound").onclick = toggleSound;
$("#btn-full").onclick = () => {
  const el = document.documentElement;
  if (document.fullscreenElement || document.webkitFullscreenElement) { (document.exitFullscreen || document.webkitExitFullscreen).call(document); return; }
  const req = el.requestFullscreen || el.webkitRequestFullscreen;
  if (req) req.call(el, { navigationUI: "hide" }).catch(() => {});
  else toast("On iPhone: Share → Add to Home Screen opens FS7 full screen", 5000);
};
$("#overlay-go").onclick = () => start();
$("#overlay-resume").onclick = () => resumeAuto();
$("#btn-report").hidden = false;
$("#btn-report").onclick = () => report();
$("#btn-flag").onclick = () => report();
async function report() {
  closeSheet();
  const was = startedPlay;
  worker.postMessage({ type: "pause", value: true });
  const disc = diskIndex + 1;
  let m, note;
  try {
    m = await ask("save_state");                        // the moment, before the note is typed
    note = prompt("What's wrong here? (goes to the mini with this moment and a picture)", "");
  } catch (e) {
    toast("⚠ report failed: " + e.message, 6000);
    return;
  } finally {
    worker.postMessage({ type: "pause", value: !was });
  }
  if (!note || !note.trim()) { toast("No report sent"); return; }
  const c = new OffscreenCanvas(m.w, m.h);
  c.getContext("2d").putImageData(new ImageData(m.picture, m.w, m.h), 0, 0);
  const png = await c.convertToBlob({ type: "image/png" });
  const b64 = async (blob) => { const u = new Uint8Array(await blob.arrayBuffer()); let s = "";
    for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000)); return btoa(s); };
  const body = { note: note.trim(), who: deviceName(), build: `release-${release.folder}`, disc,
                 scene: lastQuick ? (lastQuick.scene || `quick:${lastQuick.id}`) : null,
                 client: `release player ${release.version || release.folder} (main ${release.commit || "?"}), ${navigator.userAgent.slice(0, 120)}`,
                 core: `pcsx_rearmed ${(release.core && release.core.version) || ""} wasm, HLE BIOS, ${cdLabel()}, ${streamLabel()}`,
                 screenshot: await b64(png), state: await b64(new Blob([m.data])) };
  try {
    const r = await fetch("api/report", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || "HTTP " + r.status);
    toast(`Report sent: ${j.path}`, 5000);
  } catch (e) { toast("⚠ report failed: " + e.message, 6000); }
}
$("#btn-reset").onclick = () => { if (confirm("Reset the console? Unsaved progress is lost.")) { worker.postMessage({ type: "reset" }); closeSheet(); } };
$("#card-back").onclick = async () => {
  const disc = demoIndex !== null && diskIndex === demoIndex ? 1 : null;
  try {
    await withGameMedia(disc, "card", () => worker.postMessage({ type: "reset" }));
    toast("Your memory card is back in; the console reset");
    renderSaves(); closeSheet();
  } catch (error) { saveError(error); }
};
$("#card-up").onclick = async () => {
  if (activeCard() !== "card") return;
  try {
    const m = await ask("get_card");
    await saveCard(m.data, "card");
    toast(await flushCard() ? "Memory card copied to the mini" : "Card saved in this browser. Copy failed and will retry.", 5000);
  } catch (e) { saveError(e); }
};

function renderDiscs(n) {
  const row = $("#discs");
  row.replaceChildren(...Array.from({ length: n }, (_, i) => h("button", {
    class: i === diskIndex ? "current" : "", onclick: async () => {
      try {
        await ensureDisc(i);
        renderDiscs(n); toast(`Disc ${i + 1} in`); closeSheet();
      } catch (error) { toast("Could not insert disc: " + error.message, 5000); }
    } }, `Disc ${i + 1}${i === diskIndex ? " (in)" : ""}`)),
    ...(demoIndex !== null && diskIndex === demoIndex ? [h("small", {}, " The demo disc is in (Demo: Reactor); New game puts disc 1 back.")] : []));
}
async function renderDiscCache() {
  try {
    const s = await ask("stats");
    const disc = s.discs[s.disk_index] || s.discs[0];
    $("#disc-cache").textContent = `${disc.name.replace(/^final-seinfeld-7-/, "").replace(/\.chd$/, "")}: `
      + (disc.opfs && !disc.full ? `${Math.round(100 * disc.persisted / disc.total)}% in this browser`
         : `streaming (${disc.opfs ? "the browser's storage is full" : "no disc storage in this browser"}), ${disc.mem_mb} MB in memory`)
      + (disc.opfs && !disc.full && disc.persisted < disc.total && !s.download_allowed ? ", downloading paused (Settings)" : "");
  } catch (_) {}
}
let renderSavesSeq = 0;
let thumbUrls = [];
function revokeThumbUrls() {
  for (let i = 0; i < thumbUrls.length; i++) URL.revokeObjectURL(thumbUrls[i]);
  thumbUrls = [];
}
function makeThumbImg(pic) {
  if (!pic) return h("img", { alt: "" });
  const url = URL.createObjectURL(pic);
  thumbUrls.push(url);
  return h("img", { src: url, alt: "" });
}
async function renderSaves() {
  const seq = ++renderSavesSeq;
  const card = await db.get("card");
  const slots = await Promise.all(Array.from({ length: SLOTS }, (_, i) => db.get("state:" + (i + 1))));
  const autos = await Promise.all(AUTO_KEYS.map((k) => db.get(k).catch(() => null)));
  if (seq !== renderSavesSeq) return;
  revokeThumbUrls();
  const synced = ls.get("card-synced");
  const other = activeCard() !== "card";
  const cardPending = card?.sync && card.sync !== ls.get("card-revision");
  $("#card-line").textContent = other ? `In slot 1 now: the ${activeCard().slice(5)} card (a quick start's). Your own card is kept.`
    : card ? `This device's card: saved ${fmtTime(card.saved)}${cardPending ? ", mini backup pending" : synced ? `, on the mini ${fmtTime(synced)}` : ""}.`
           : "No memory card saves on this device yet.";
  $("#card-back").hidden = !other;
  $("#card-up").disabled = other;
  $("#slots").replaceChildren(...slots.map((rec, i) => {
    const slot = i + 1;
    const backup = rec?.sync ? (rec.sync === ls.get("synced-slot-" + slot) ? " · backed up" : " · mini backup pending") : "";
    const pic = rec && (rec.thumbBytes ? new Blob([rec.thumbBytes], { type: "image/jpeg" }) : rec.thumb);
    const img = makeThumbImg(pic);
    return h("li", {}, img, h("div", { class: "what" }, `Slot ${slot}`, h("small", {}, rec ? `${fmtTime(rec.saved)} · disc ${rec.disc || 1}${backup}` : "empty")),
      h("button", { onclick: () => saveSlot(slot).catch(saveError) }, "Save"),
      rec ? h("button", { class: "primary", onclick: () => loadSlot(slot).catch(saveError) }, "Load") : null);
  }));
  $("#auto-line").textContent = !AUTOSAVE_S ? "Autosave is off on this page (?autosave=0)."
    : autoError ? `The last autosave failed (${autoError}); it tries again in a minute or two.`
    : `Every ${AUTOSAVE_S < 120 ? AUTOSAVE_S + " s" : Math.round(AUTOSAVE_S / 60) + " minutes"} of play and when you leave the page, in this browser only (not copied to the mini).`;
  $("#autos").replaceChildren(...autos.map((rec, i) => rec ? h("li", {},
      makeThumbImg(rec.thumbBytes ? new Blob([rec.thumbBytes], { type: "image/jpeg" }) : null),
      h("div", { class: "what" }, i ? "Previous autosave" : "Autosave", h("small", {}, `${fmtTime(rec.saved)} · disc ${rec.disc || 1}${rec.release !== release.folder ? " · release " + rec.release : ""}`)),
      h("button", { class: "primary", onclick: () => loadAutosave(AUTO_KEYS[i], i ? "the previous autosave" : "the autosave").then(closeSheet).catch(saveError) }, "Load")) : null).filter(Boolean));
  // other devices: their cards and states, from the mini
  try {
    const rows = (await (await fetch("api/sync")).json()).filter((r) => r.device !== deviceId());
    if (seq !== renderSavesSeq) return;
    const box = $("#card-others");
    box.replaceChildren(...(rows.length ? [h("h4", {}, "From your other devices")] : []), ...rows.map((r) => h("div", { class: "list" },
      r.card ? h("li", {}, h("div", { class: "what" }, `${r.name}'s memory card`, h("small", {}, `saved ${new Date(r.card * 1000).toLocaleString()}`)),
        h("button", { onclick: () => takeCard(r).catch(saveError) }, "Use it here")) : null,
      ...r.states.map((s) => h("li", {}, h("img", { src: `api/sync/${r.device}/state/${s.slot}?thumb=1`, alt: "" }),
        h("div", { class: "what" }, `${r.name}: ${s.label || "slot " + s.slot}`, h("small", {}, `${s.saved} · ${s.release || ""}`)),
        h("button", { onclick: () => takeState(r, s).catch(saveError) }, "Load"))))));
  } catch (_) {}
}
async function takeCard(r) {
  if (activeCard() !== "card") { toast("Put your own card back first (Saves)"); return; }
  if (!confirm(`Replace this device's memory card with ${r.name}'s? (This one is kept as a backup in this browser.)`)) return;
  const data = await responseBytes(`api/sync/${r.device}/card`);
  if (data.length !== 128 * 1024 || data[0] !== 77 || data[1] !== 67) throw new Error("invalid PlayStation memory card");
  const old = await db.get("card");
  if (old) await db.put("card-backup", old);
  pendingCards.delete("card");
  await saveCard(data, "card");
  await ask("card", { key: "card", data: data.buffer.slice(0) });
  toast(`Using ${r.name}'s memory card. Choose the save’s disc under Start, then Continue in FF7.`, 6000);
  renderSaves();
}
async function takeState(r, s) {
  const rev = s.revision ? "?revision=" + encodeURIComponent(s.revision) : "";
  const bytes = await responseBytes(`api/sync/${r.device}/state/${s.slot}${rev}`);
  if (s.bytes && bytes.length !== s.bytes) throw new Error("save has changed or is incomplete; reopen Saves");
  await loadStateBytes(bytes, !!s.gz, `${r.name}'s ${s.label || "slot " + s.slot}`, s.disc);
  closeSheet();
}
function renderQuick() {
  const list = $("#quick");
  const q = (manifest && manifest.quick) || [];
  if (!q.length) { list.replaceChildren(h("li", {}, h("div", { class: "what" }, "New game", h("small", {}, "Reset, then pick NEW GAME on the title screen")),
    h("button", { onclick: newGame }, "Go"))); return; }
  const out = [];
  let group = null;
  for (const s of q) {
    if (s.group && s.group !== group) { group = s.group; out.push(h("li", { class: "group" }, group)); }
    out.push(h("li", {},
      s.thumb ? h("img", { src: `release/${encodeURIComponent(release.folder)}/quick/${encodeURIComponent(s.thumb)}`, alt: "" }) : h("img", { alt: "" }),
      h("div", { class: "what" }, s.title, h("small", {}, s.note || "")),
      h("button", { class: "primary", onclick: () => quickStart(s) }, "Play")));
  }
  out.push(h("li", {}, h("img", { alt: "" }), h("div", { class: "what" }, "New game", h("small", {}, "Reset, then NEW GAME on the title screen")),
    h("button", { onclick: newGame }, "Go")));
  list.replaceChildren(...out);
}
let lastQuick = null;
async function quickStart(s) {
  closeSheet();
  overlay(`Loading ${s.title}…`, null);
  try {
    if (s.kind === "card") {
      // the demo's own memory card in slot 1 (yours stays in this browser), then power on: Continue
      const key = "card:" + s.id;
      let rec = await db.get(key);
      if (!rec || rec.release !== release.folder) {
        const data = await responseBytes(`release/${encodeURIComponent(release.folder)}/quick/${encodeURIComponent(s.card)}`);
        if (data.length !== 128 * 1024) throw new Error("incomplete memory card");
        rec = { data, saved: new Date().toISOString(), release: release.folder };
        await db.put(key, rec);
      }
      await withGameMedia(s.disc_file && demoIndex !== null ? demoIndex + 1 : (s.disc || 1), null, async () => {
        if (cardDirty) await flushCard();
        await ask("card", { key, data: rec.data.buffer.slice(0) });
        ls.set("activeCard", key);
        worker.postMessage({ type: "reset" });
      });
      lastQuick = s;
      if (!startedPlay) start();
      overlay(null);
      toast(`${s.title}: at the title pick CONTINUE, then Slot 1, File 01 (Saves → Back to my card afterwards)`, 7000);
      return;
    }
    const bytes = await responseBytes(`release/${encodeURIComponent(release.folder)}/quick/${encodeURIComponent(s.state)}`);
    await loadStateBytes(bytes, s.state.endsWith(".gz"), s.title, s.disc || 1, "card");
    lastQuick = s;
  } catch (e) { toast("⚠ " + e.message, 5000); }
  overlay(null);
}
// how this page streams the disc (T507): the About tab and the report say it, so a device check can confirm it
const streamLabel = () => !loadInfo ? "" : (loadInfo.cdwait ? "drive waits for the network" : "blocking disc reads (core without T507)")
  + (loadInfo.opfs_sync ? ", disc cache in the browser" : ", no disc cache (memory only)");
function renderTech() {
  $("#tech").textContent = `Core: ${(release && release.core && release.core.version) || "?"} · ${cdLabel()} · ${streamLabel()}`
    + ` · ${window.crossOriginIsolated ? "shared memory" : "no shared memory"} · ${audioPath || "sound not started"}`;
}
function renderAbout() {
  const r = release;
  const lines = [h("p", {}, h("b", {}, `Release ${r.version || r.folder}`), ` · built ${fmtTime(r.built)}`, r.commit ? ` · commit ${r.commit.slice(0, 10)}` : "")];
  if (r.changelog && r.changelog.length) lines.push(h("h4", {}, "What's new"), h("ul", {}, ...r.changelog.slice(0, 40).map((c) => h("li", {}, c))));
  $("#about").replaceChildren(...lines);
  const host = location.hostname;
  if (host !== "127.0.0.1" && host !== "localhost") {
    $("#dev-link").href = `https://${host}:8470/`; $("#studio-link").href = `https://${host}:8472/`;
  }
}

// ---------------------------------------------------------------- settings
function applySettings() {
  const root = document.documentElement.style;
  root.setProperty("--pad-opacity", settings.opacity / 100);
  const showPad = settings.pad === null ? touchDevice : settings.pad;
  document.body.classList.toggle("desktop", !touchDevice);
  document.body.classList.toggle("forcepad", !!showPad && !touchDevice);
  document.body.classList.toggle("nopad", !showPad);
  document.body.classList.toggle("sharp", settings.sharp);
  $("#fps").hidden = !settings.fps;
  geo = null;
  $("#set-size").value = settings.size; $("#set-opacity").value = settings.opacity;
  $("#set-haptics").checked = settings.haptics; $("#set-pad").checked = !!showPad;
  $("#set-sharp").checked = settings.sharp; $("#set-fps").checked = settings.fps; $("#set-xbox").checked = settings.xbox;
  $("#set-name").value = settings.name || deviceName();
  $("#set-download").value = settings.download;
  $("#btn-pad").classList.toggle("off", !showPad);
  applyPadScale();
}
// The pad's size follows the screen: phone size on a phone (smaller only if it would not fit), up to
// 1.6x on an iPad so the buttons sit under the thumbs, never more than the room it has: below the
// picture in portrait (a narrow split view too), the screen's height beside it in landscape.
function padAuto() {
  const W = innerWidth, H = innerHeight, cs = getComputedStyle(document.documentElement);
  const inset = (k) => parseFloat(cs.getPropertyValue(k)) || 0;
  const want = Math.max(1, Math.min(1.6, Math.min(W, H) / 420));
  let fit;
  if (H >= W) {         // portrait: shoulders + face + Select/Start in the pad's height; d-pad + face across
    const ph = $("#pad").clientHeight || H * 0.4;
    fit = Math.min((ph - inset("--sab") - 44) / 250, (W - inset("--sal") - inset("--sar") - 36) / 340);
  } else {              // landscape: shoulders under the bar, the d-pad / face above the bottom edge
    fit = (H - inset("--sat") - inset("--sab") - 84) / 236;
  }
  return Math.max(0.7, Math.min(want, fit));
}
function applyPadScale() { document.documentElement.style.setProperty("--pad-scale", ((settings.size / 100) * padAuto()).toFixed(3)); geo = null; }
addEventListener("resize", () => requestAnimationFrame(applyPadScale));
const bindSet = (id, key, get) => $(id).addEventListener("input", (e) => { settings[key] = get(e.target); ls.set("settings", settings); applySettings(); });
bindSet("#set-size", "size", (t) => +t.value);
bindSet("#set-opacity", "opacity", (t) => +t.value);
bindSet("#set-haptics", "haptics", (t) => t.checked);
bindSet("#set-pad", "pad", (t) => t.checked);
bindSet("#set-sharp", "sharp", (t) => t.checked);
bindSet("#set-fps", "fps", (t) => t.checked);
bindSet("#set-xbox", "xbox", (t) => t.checked);
bindSet("#set-name", "name", (t) => t.value.trim());
$("#set-download").addEventListener("change", (e) => { settings.download = e.target.value; ls.set("settings", settings);
  if (worker) worker.postMessage({ type: "download", value: settings.download }); });
// ✛ in the bar: the touch pad on or off (an iPad with a keyboard or a pad attached, a desktop with a touch screen)
$("#btn-pad").onclick = () => { const on = settings.pad === null ? touchDevice : settings.pad; settings.pad = !on; ls.set("settings", settings); applySettings(); };

// the display side of the numbers: refresh gaps, pictures shown, dropped (never shown) and repeated refreshes
function rafStats(reset) {
  const n = Math.min(raf.n, raf.gaps.length);
  const g = Array.from(raf.gaps.subarray(0, n)).sort((a, b) => a - b);
  const mean = g.reduce((a, b) => a + b, 0) / (n || 1);
  const sd = Math.sqrt(g.reduce((a, b) => a + (b - mean) * (b - mean), 0) / (n || 1));
  const r = { refreshes: n, refresh_ms_mean: +mean.toFixed(2), refresh_ms_sd: +sd.toFixed(2),
              refresh_ms_p95: n ? +g[Math.floor(0.95 * (n - 1))].toFixed(2) : null, refresh_ms_max: n ? +g[n - 1].toFixed(2) : null,
              late_refreshes: g.filter((x) => x > mean * 1.5).length, shown: raf.shown, dropped: raf.dropped, repeats: raf.dupes };
  if (reset) { raf.n = 0; raf.shown = 0; raf.dropped = 0; raf.dupes = 0; raf.last = 0; }
  return r;
}

// frame-rate readout
setInterval(async () => {
  if (!settings.fps || !ready) return;
  try {
    const s = await ask("stats", { reset: true });
    const d = rafStats(true);
    $("#fps").textContent = `${(s.ran / (s.t / 1000)).toFixed(0)} fps · shown ${d.shown} · dropped ${d.dropped} · emu ${(s.emu_ms_median || 0).toFixed(1)} ms · ♪${under}`;
  } catch (_) {}
}, 1000);

// ---------------------------------------------------------------- for headless checks (fs7.play.player.bench, tests)
window.fs7player = {
  ready: () => ready, started: () => startedPlay, start, loadInfo: () => loadInfo, mask, release: () => release,
  async stats() {
    const s = await ask("stats");
    return { ...s, display: rafStats(false), under: under - underBase, audioAvail, audioPath, shared: !!frameHdr,
             webgl: !!scr.gl, emu_fps: s.emu_ms_median ? 1000 / s.emu_ms_median : null };
  },
  async resetStats() { await ask("stats", { reset: true }); rafStats(true); underBase = under; },
  async luma() { return (await ask("luma")).value; },
  audioSuspend() { if (actx) actx.suspend().then(audioState, audioState); },     // tests: as an iOS interruption
  audio() { const r = { peak: audioPeak, played: audioPlayed, under, state: actx && actx.state, rate: actx && actx.sampleRate, path: audioPath };
            audioPeak = 0; return r; },
  poke: (addr, bytes) => ask("poke", { addr, data: new Uint8Array(bytes).buffer }),
  async ram(addr, len) { return Array.from((await ask("ram", { addr, len })).data); },
  press(names, ms = 120) { held.auto = bitOf(names.split("+")); pushInput(); return new Promise((r) => setTimeout(() => { held.auto = 0; pushInput(); r(); }, ms)); },
  hold(names) { held.auto = names ? bitOf(names.split("+")) : 0; pushInput(); },
  saveSlot, loadSlot, quickStart, newGame, autosave: () => autosaveNow("test"), resumeAuto, offering: () => !!offering,
  async autosaves() { const [a, b] = await Promise.all(AUTO_KEYS.map((k) => db.get(k))); return { latest: a?.saved || null, previous: b?.saved || null, error: autoError, every: AUTOSAVE_S }; },
  loadAutosave: (prev) => loadAutosave(AUTO_KEYS[prev ? 1 : 0], prev ? "the previous autosave" : "the autosave"), disc: (i) => ask("disc", { index: i }), diskIndex: () => diskIndex,
  demoIndex: () => demoIndex, saveStateBytes: async () => (await ask("save_state")).data,
  loadState: async (u8) => ask("load_state", { data: u8.buffer }, [u8.buffer]),
  card: async () => (await ask("get_card")).data, setSpeed, hit: (x, y) => [...hit(x, y)], openSheet, closeSheet,
};
let underBase = 0;

boot().catch((e) => { overlay("Couldn't start: " + e.message); console.error(e); });
