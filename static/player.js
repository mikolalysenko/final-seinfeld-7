// Final Seinfeld 7: standalone browser & mobile WASM player.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined) el.append(kid.nodeType ? kid : String(kid));
  return el;
};
const ls = {
  get(k, d) { try { const v = localStorage.getItem("fs7gh." + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
  set(k, v) { try { localStorage.setItem("fs7gh." + k, JSON.stringify(v)); } catch (_) {} },
};

// Cached hot DOM references
const screenEl = $("#screen");
const padEl = $("#pad");
const sheetEl = $("#sheet");
const toastEl = $("#toast");
const netwaitEl = $("#netwait");
const btnSpeedEl = $("#btn-speed");
const btnFfEl = $("#btn-ff");
const padFfEl = $("#pad-ff");

// RetroPad bit indices (PlayStation mapping)
const BIT = {
  cross: 0, square: 1, select: 2, start: 3, up: 4, down: 5, left: 6, right: 7,
  circle: 8, triangle: 9, l1: 10, r1: 11, l2: 12, r2: 13, l3: 14, r3: 15,
};
const MASK_UP = 1 << BIT.up, MASK_DOWN = 1 << BIT.down, MASK_LEFT = 1 << BIT.left, MASK_RIGHT = 1 << BIT.right;
const DPAD_SECTORS = new Int32Array([
  MASK_RIGHT, MASK_RIGHT | MASK_DOWN, MASK_DOWN, MASK_DOWN | MASK_LEFT,
  MASK_LEFT, MASK_LEFT | MASK_UP, MASK_UP, MASK_UP | MASK_RIGHT,
]);
const KEYS = {
  ArrowUp: 1 << BIT.up, ArrowDown: 1 << BIT.down, ArrowLeft: 1 << BIT.left, ArrowRight: 1 << BIT.right,
  KeyX: 1 << BIT.circle, KeyZ: 1 << BIT.cross, KeyS: 1 << BIT.triangle, KeyA: 1 << BIT.square,
  Enter: 1 << BIT.start, KeyV: 1 << BIT.select, ShiftLeft: 1 << BIT.select, ShiftRight: 1 << BIT.select,
  KeyQ: 1 << BIT.l1, KeyW: 1 << BIT.r1, Digit1: 1 << BIT.l2, Digit2: 1 << BIT.r2,
};
const PAD_PS_MASK = new Int32Array(
  ["cross", "circle", "square", "triangle", "l1", "r1", "l2", "r2", "select", "start", "l3", "r3", "up", "down", "left", "right"]
    .map((n) => 1 << BIT[n])
);
const PAD_XBOX_MASK = new Int32Array(
  ["circle", "cross", "triangle", "square", "l1", "r1", "l2", "r2", "select", "start", "l3", "r3", "up", "down", "left", "right"]
    .map((n) => 1 << BIT[n])
);

const settings = Object.assign(
  { size: 100, opacity: 55, haptics: true, pad: null, sharp: true, xbox: false, autosave: true, download: "auto" },
  ls.get("settings", {})
);
const touchDevice = navigator.maxTouchPoints > 0
  || matchMedia("(pointer: coarse), (any-pointer: coarse)").matches
  || "ontouchstart" in window;

let worker = null, workerDead = false, workerPaused = true, game = null, ready = false, startedPlay = false, resetNotice = "";
let inputView = null, vsyncView = null, frameHdr = null, frameSlots = null;
let actx = null, audioNode = null, soundOff = false, audioClock = true, silentEl = null;
const pending = new Map();
let nextId = 1;
let diskIndex = 0, speed = 1, ffToggle = false, ffHold = false;
const held = { key: 0, touch: 0, pad: 0 };
let sentMask = -1, shownMask = 0;

// ---------------------------------------------------------------- UI helpers
function toast(msg, ms = 2800) {
  toastEl.textContent = msg;
  toastEl.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => { toastEl.hidden = true; }, ms);
}
function overlay(text, progress = null, go = false, sub = "") {
  $("#overlay").hidden = text === null;
  if (text === null) return;
  $("#overlay-text").textContent = text;
  $("#overlay-bar").hidden = progress === null;
  if (progress !== null) $("#overlay-bar i").style.width = Math.round(progress * 100) + "%";
  $("#overlay-go").hidden = !go;
  $("#overlay-sub").textContent = sub;
  $("#overlay-sub").hidden = !sub;
}
function ask(type, extra = {}, transfer = []) {
  if (!worker || workerDead) return Promise.reject(new Error("Emulator is not running"));
  const id = nextId++;
  return new Promise((res, rej) => {
    pending.set(id, { res, rej });
    worker.postMessage({ type, id, ...extra }, transfer);
  });
}
const fmtTime = (s) => s ? s.replace("T", " ").slice(0, 16) : "";
const toBuf = (u8) => u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
const ago = (iso) => {
  const s = Math.max(0, (Date.now() - Date.parse(iso)) / 1000);
  if (s < 90) return "just now";
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 129600) return `${Math.round(s / 3600)} hr ago`;
  return fmtTime(iso);
};
function updateDiscBadge() {
  $("#disc-badge").textContent = `Disc ${diskIndex + 1}`;
}

// ---------------------------------------------------------------- IndexedDB (card & save states)
const db = (() => {
  let p = null;
  const open = () => p || (p = new Promise((res, rej) => {
    const r = indexedDB.open("fs7-gh-player", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("kv");
    r.onsuccess = () => res(r.result);
    r.onerror = () => { p = null; rej(r.error); };
  }));
  const tx = async (mode, fn) => {
    const d = await open();
    return new Promise((res, rej) => {
      const t = d.transaction("kv", mode);
      const s = t.objectStore("kv");
      const r = fn(s);
      t.oncomplete = () => res(typeof r === "function" ? r() : (r && r.result));
      t.onabort = () => rej(t.error || new Error("Storage write aborted"));
      t.onerror = () => rej(t.error || (r && r.error) || new Error("Browser storage unavailable"));
    });
  };
  return {
    get: (k) => tx("readonly", (s) => s.get(k)),
    getMany: (keys) => tx("readonly", (s) => {
      const reqs = keys.map((k) => s.get(k));
      return () => reqs.map((r) => r.result);
    }),
    put: (k, v) => tx("readwrite", (s) => s.put(v, k)),
    del: (k) => tx("readwrite", (s) => s.delete(k)),
    delMany: (keys) => keys.length ? tx("readwrite", (s) => { for (const k of keys) s.delete(k); }) : Promise.resolve(),
  };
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

// ---------------------------------------------------------------- COI service worker bootstrap
async function ensureIsolation() {
  if (window.crossOriginIsolated) {
    try { sessionStorage.removeItem("fs7-coi"); } catch (_) {}
    return false;
  }
  if (!window.isSecureContext || !("serviceWorker" in navigator)) return false;
  let tried = false;
  try { tried = sessionStorage.getItem("fs7-coi") === "1"; } catch (_) { return false; }
  if (tried) return false;
  try {
    const reg = await navigator.serviceWorker.register("./coi-sw.js");
    const active = reg.active || await new Promise((resolve) => {
      const sw = reg.installing || reg.waiting;
      if (!sw) { resolve(null); return; }
      const timer = setTimeout(() => resolve(null), 2000);
      sw.addEventListener("statechange", () => {
        if (sw.state === "activated") { clearTimeout(timer); resolve(sw); }
        else if (sw.state === "redundant") { clearTimeout(timer); resolve(null); }
      });
    });
    if (active) {
      sessionStorage.setItem("fs7-coi", "1");
      location.reload();
      return true;
    }
  } catch (_) {}
  return false;
}

// ---------------------------------------------------------------- boot
async function boot() {
  applySettings();
  updateGamepadHelp();
  overlay("Loading Final Seinfeld 7…", 0.05);
  if (await ensureIsolation()) return;

  try { if (navigator.storage && navigator.storage.persist) navigator.storage.persist(); } catch (_) {}

  // Start worker + WASM preload immediately in parallel with game.json & IndexedDB.
  const coreUrl = new URL("core/fs7core.js", location.href).href;
  const wasmUrl = new URL("core/fs7core.wasm", location.href).href;
  worker = new Worker("static/emu-worker.js");
  worker.onmessage = onWorker;
  worker.onerror = onWorkerFatal;
  worker.postMessage({ type: "preload", coreUrl, wasmUrl });

  const [resp, card] = await Promise.all([
    fetch("game.json"),
    db.get("card").catch(() => null),
  ]);
  if (!resp.ok) throw new Error("Could not load game.json (HTTP " + resp.status + ")");
  game = await resp.json();
  $("#sheet-ver").textContent = game.version ? `v${game.version}` : "";
  const clearedOld = await resetStaleSaveStates();
  if (clearedOld) {
    resetNotice = `Updated to v${game.version}: previous save states were reset. Your Memory Card saves are kept — use Continue on the title screen.`;
  }

  const poolSpec = {
    poolId: game.poolId,
    chunkBytes: game.chunkBytes,
    shardBytes: game.shardBytes,
    poolBytes: game.poolBytes,
    shards: game.shards.map((s) => ({ url: new URL(s.file, location.href).href, bytes: s.bytes })),
  };
  const m3u = { name: game.m3u, text: game.discs.map((d) => d.file).join("\n") + "\n" };

  renderDiscs(game.discs.length);

  const msg = {
    type: "init",
    coreUrl,
    wasmUrl,
    poolSpec,
    discs: game.discs,
    m3u,
    card: card && card.data ? toBuf(card.data) : null,
    download: settings.download,
    options: {
      pcsx_rearmed_bios: "HLE",
      pcsx_rearmed_region: "NTSC",
      pcsx_rearmed_memcard2: "none",
      pcsx_rearmed_fs7_fastcd: "8",
    },
  };
  const transfer = [];
  const shared = !!(window.crossOriginIsolated && window.SharedArrayBuffer);
  if (shared) {
    const inputSab = new SharedArrayBuffer(4);
    inputView = new Int32Array(inputSab);
    msg.inputSab = inputSab;
    const vsyncSab = new SharedArrayBuffer(4);
    vsyncView = new Int32Array(vsyncSab);
    msg.vsyncSab = vsyncSab;
    const frameSab = new SharedArrayBuffer(64 + 3 * FRAME_SLOT);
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
  overlay("Starting emulator…", 0.25);
  requestAnimationFrame(frameLoop);
}

function onWorkerFatal(e) {
  workerDead = true;
  workerPaused = true;
  const err = new Error(e && e.message ? e.message : "Emulator worker stopped unexpectedly");
  for (const p of pending.values()) p.rej(err);
  pending.clear();
  hideOffer();
  $("#overlay-go").textContent = "↻ Reload Player";
  $("#overlay-go").onclick = () => location.reload();
  overlay("Emulator error: " + err.message, null, true, "Your Memory Card and Save States are preserved in this browser.");
}

// ---------------------------------------------------------------- WebGL screen (sharp bilinear)
const FRAME_SLOT = 1024 * 512 * 4;
const scr = {
  gl: null, ctx: null, tex: null, uTex: null, uOut: null, uSharp: null,
  tw: 0, th: 0, img: null, cw: 0, ch: 0, uOutW: 0, uOutH: 0, uSharpV: -1,
  dirty: true, bound: false,
};
const copy = new Uint8Array(FRAME_SLOT);
let copyView = null, copyN = 0, lastSeq = 0, posted = null;

if (typeof ResizeObserver !== "undefined") {
  new ResizeObserver(() => { scr.dirty = true; }).observe(screenEl);
}

function setupScreen() {
  const c = screenEl;
  const gl = c.getContext("webgl", {
    alpha: false, antialias: false, depth: false, stencil: false,
    preserveDrawingBuffer: false, powerPreference: "high-performance",
  });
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
  gl.disable(gl.BLEND);
  gl.disable(gl.DITHER);
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  scr.tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, scr.tex);
  for (const [k, v] of [
    [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
  ]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  scr.uTex = gl.getUniformLocation(prog, "tsize");
  scr.uOut = gl.getUniformLocation(prog, "osize");
  scr.uSharp = gl.getUniformLocation(prog, "sharp");
  scr.tw = scr.th = scr.uOutW = scr.uOutH = 0;
  scr.uSharpV = -1;
  scr.dirty = true;
  scr.gl = gl;
  if (!scr.bound) {
    scr.bound = true;
    c.addEventListener("webglcontextlost", (e) => { e.preventDefault(); }, false);
    c.addEventListener("webglcontextrestored", () => { scr.cw = scr.ch = 0; setupScreen(); }, false);
  }
}

function fitCanvas() {
  if (!scr.dirty && scr.cw && scr.ch) return;
  scr.dirty = false;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(screenEl.clientWidth * dpr));
  const hh = Math.max(1, Math.round(screenEl.clientHeight * dpr));
  if (w !== scr.cw || hh !== scr.ch) {
    scr.cw = w; scr.ch = hh; screenEl.width = w; screenEl.height = hh;
    if (scr.gl) scr.gl.viewport(0, 0, w, hh);
  }
}
addEventListener("resize", () => { scr.dirty = true; });

function draw(w, h, px) {
  const gl = scr.gl;
  if (!gl) {
    if (!scr.img || scr.img.width !== w || scr.img.height !== h) {
      screenEl.width = w; screenEl.height = h; scr.img = new ImageData(w, h); scr.cw = 0;
    }
    scr.img.data.set(px.subarray(0, w * h * 4));
    scr.ctx.putImageData(scr.img, 0, 0);
    return;
  }
  if (gl.isContextLost()) return;
  fitCanvas();
  if (w !== scr.tw || h !== scr.th) {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, px);
    scr.tw = w; scr.th = h;
    gl.uniform2f(scr.uTex, w, h);
  } else {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
  }
  if (scr.cw !== scr.uOutW || scr.ch !== scr.uOutH) {
    scr.uOutW = scr.cw; scr.uOutH = scr.ch;
    gl.uniform2f(scr.uOut, scr.cw, scr.ch);
  }
  const sh = settings.sharp ? 1 : 0;
  if (sh !== scr.uSharpV) {
    scr.uSharpV = sh;
    gl.uniform1f(scr.uSharp, sh);
  }
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function frameLoop() {
  if (workerDead) return;
  requestAnimationFrame(frameLoop);
  if (gpConnected) pollPads();
  const visible = document.visibilityState === "visible";
  if (startedPlay && !workerPaused && visible) {
    if (vsyncView) { Atomics.add(vsyncView, 0, 1); Atomics.notify(vsyncView, 0); }
    else if (worker) worker.postMessage({ type: "vsync" });
  }
  if (!visible) return;
  if (frameHdr) {
    const seq = Atomics.load(frameHdr, 2);
    if (seq === lastSeq) return;
    const s = Atomics.load(frameHdr, 0);
    Atomics.store(frameHdr, 1, s);
    const w = frameHdr[3 + 2 * s], hh = frameHdr[4 + 2 * s], n = w * hh * 4;
    if (n !== copyN) { copyN = n; copyView = copy.subarray(0, n); }
    copyView.set(frameSlots[s].subarray(0, n));
    lastSeq = seq;
    draw(w, hh, copyView);
  } else if (posted) {
    const m = posted; posted = null;
    const n = m.w * m.h * 4;
    if (n !== copyN || !copyView || copyView.buffer !== m.buf) { copyN = n; copyView = new Uint8Array(m.buf, 0, n); }
    draw(m.w, m.h, copyView);
    copyView = null; copyN = 0;
    worker.postMessage({ type: "frame_back", buf: m.buf }, [m.buf]);
  }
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
      ready = true;
      diskIndex = m.disc || 0;
      updateDiscBadge();
      showStartOverlay();
      break;
    case "frame":
      if (posted) worker.postMessage({ type: "frame_back", buf: posted.buf }, [posted.buf]);
      posted = m;
      break;
    case "card": rememberCard(m.data); break;
    case "progress": if (sheetOpen()) renderDiscCache(m); break;
    case "netwait": netwaitEl.hidden = !m.on; break;
    case "cachefull": toast("Browser storage full — continuing to stream from network", 5000); break;
    case "error": toast("⚠ " + m.message, 6000); break;
  }
}

let resumePicUrl = null;
function setResumePic(bytes) {
  const pic = $("#overlay-resume-pic");
  if (resumePicUrl) { URL.revokeObjectURL(resumePicUrl); resumePicUrl = null; }
  if (bytes) {
    resumePicUrl = URL.createObjectURL(new Blob([bytes], { type: "image/jpeg" }));
    pic.src = resumePicUrl;
    pic.hidden = false;
  } else {
    pic.removeAttribute("src");
    pic.hidden = true;
  }
}

async function showStartOverlay() {
  const [auto, card] = await db.getMany([AUTO_KEYS[0], "card"]).catch(() => [null, null]);
  if (startedPlay || workerDead) return;
  if (settings.autosave && auto && isCurrentState(auto)) {
    offering = auto;
    setResumePic(auto.thumbBytes);
    $("#overlay-resume-when").textContent = `${ago(auto.saved)} · Disc ${auto.disc || 1}`;
    $("#overlay-resume").hidden = false;
    $("#overlay-go").textContent = "Start from Title (New Game / Continue)";
    overlay("", null, true, "Save states are optional — starting from the title keeps your Memory Card saves.");
    $("#overlay-resume").focus();
  } else {
    offering = null;
    setResumePic(null);
    $("#overlay-resume").hidden = true;
    $("#overlay-go").textContent = touchDevice ? "▶ Tap to Play" : "▶ Play Final Seinfeld 7";
    const sub = resetNotice || (card
      ? "Memory Card found — choose Continue on the title screen to load your saved game."
      : "");
    overlay("", null, true, sub);
    $("#overlay-go").focus();
  }
}

function start() {
  if (!ready || startedPlay || workerDead) return;
  startedPlay = true;
  workerPaused = false;
  hideOffer();
  overlay(null);
  worker.postMessage({ type: "pause", value: false });
  startAudio();
  wakeLock();
  if (touchDevice && !ls.get("hinted")) {
    toast("FF7 confirms with ○ and cancels with ✕", 4000);
    ls.set("hinted", true);
  }
}

// ---------------------------------------------------------------- audio (iOS & desktop)
function silentUrl() {
  const n = 8000, b = new Uint8Array(44 + n), v = new DataView(b.buffer);
  const str = (o, x) => { for (let i = 0; i < x.length; i++) b[o + i] = x.charCodeAt(i); };
  str(0, "RIFF"); v.setUint32(4, 36 + n, true); str(8, "WAVEfmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, 8000, true);
  v.setUint32(28, 8000, true); v.setUint16(32, 1, true); v.setUint16(34, 8, true);
  str(36, "data"); v.setUint32(40, n, true); b.fill(128, 44);
  return URL.createObjectURL(new Blob([b], { type: "audio/wav" }));
}
function unlockMedia() {
  try {
    if (!silentEl) {
      silentEl = document.createElement("audio");
      silentEl.src = silentUrl();
      silentEl.loop = true;
      silentEl.setAttribute("playsinline", "");
      silentEl.setAttribute("x-webkit-airplay", "deny");
    }
    const p = silentEl.play();
    if (p && p.catch) p.catch(() => {});
  } catch (_) {}
}
function startAudio() {
  if (actx) { resumeAudio(); return; }
  if (!window.isSecureContext) return;
  try { if (navigator.audioSession) navigator.audioSession.type = "playback"; } catch (_) {}
  unlockMedia();
  const AC = window.AudioContext || window.webkitAudioContext;
  try { actx = new AC({ latencyHint: "interactive", sampleRate: 44100 }); }
  catch (_) { actx = new AC({ latencyHint: "interactive" }); }
  actx.resume().catch(() => {});
  actx.onstatechange = audioState;
  setupAudio().catch((e) => toast("⚠ Sound error: " + e.message, 5000));
}
async function setupAudio() {
  const shared = !!(window.crossOriginIsolated && window.SharedArrayBuffer);
  const sab = shared ? new SharedArrayBuffer(8 + 2 * 44100 * 2) : null;
  let port = null, minTarget = 0;
  if (window.AudioWorkletNode && actx.audioWorklet) {
    try {
      await actx.audioWorklet.addModule("static/pcm.js");
      await actx.audioWorklet.addModule("static/audio-worklet.js");
      audioNode = new AudioWorkletNode(actx, "fs7-pcm", {
        numberOfInputs: 0, outputChannelCount: [2], processorOptions: { rate: 44100, sab },
      });
      if (!sab) {
        const ch = new MessageChannel();
        audioNode.port.postMessage({ port: ch.port2 }, [ch.port2]);
        port = ch.port1;
      }
    } catch (_) { audioNode = null; }
  }
  if (!audioNode) {
    const src = new Fs7PcmSource(44100, actx.sampleRate, sab);
    audioNode = actx.createScriptProcessor(2048, 0, 2);
    let wport = null;
    audioNode.onaudioprocess = (ev) => {
      const ob = ev.outputBuffer;
      src.fill(ob.getChannelData(0), ob.numberOfChannels > 1 ? ob.getChannelData(1) : ob.getChannelData(0), ob.length);
      if (wport) wport.postMessage({ played: src.played });
    };
    if (!sab) {
      const ch = new MessageChannel();
      wport = ch.port2;
      wport.onmessage = (ev) => src.push(ev.data);
      port = ch.port1;
    }
    minTarget = 2048 * 2 * 3;
  }
  audioNode.connect(actx.destination);
  if (worker && !workerDead) worker.postMessage({ type: "audio", sab, port, minTarget }, port ? [port] : []);
  audioState();
}
function resumeAudio() {
  if (!actx) { startAudio(); return; }
  unlockMedia();
  if (actx.state !== "running") actx.resume().then(audioState, audioState);
  audioState();
}
function audioState() {
  const on = !!(actx && actx.state === "running");
  if (worker && !workerDead && audioNode && on !== audioClock) {
    audioClock = on;
    worker.postMessage({ type: "audioclock", on });
  }
  $("#btn-sound").textContent = on ? "🔊" : "🔇";
  $("#tap-sound").hidden = !(startedPlay && actx && !on && !soundOff && document.visibilityState === "visible");
}
$("#tap-sound").addEventListener("click", (e) => { e.stopPropagation(); soundOff = false; resumeAudio(); });
function toggleSound() {
  if (!actx) { startAudio(); return; }
  if (actx.state === "running") {
    soundOff = true;
    actx.suspend().then(audioState, audioState);
    if (silentEl) silentEl.pause();
  } else {
    soundOff = false;
    resumeAudio();
  }
}

// ---------------------------------------------------------------- wake lock & lifecycle
let lock = null;
async function wakeLock() {
  try { if (navigator.wakeLock && document.visibilityState === "visible") lock = await navigator.wakeLock.request("screen"); } catch (_) {}
}
function releaseTransientInput() {
  keysDown.clear();
  held.key = 0;
  if (ffHold) { ffHold = false; syncSpeed(false); }
  if (touches.size || held.touch) { touches.clear(); touchUpdate(); }
  else pushInput();
}
document.addEventListener("visibilitychange", () => {
  if (!worker || workerDead || !startedPlay) return;
  const hidden = document.visibilityState !== "visible";
  workerPaused = hidden;
  worker.postMessage({ type: "pause", value: hidden });
  if (hidden) releaseTransientInput();
  if (actx) {
    if (hidden) { actx.suspend().catch(() => {}); if (silentEl) silentEl.pause(); }
    else if (!soundOff) { actx.resume().then(audioState, audioState); setTimeout(audioState, 400); }
  }
  if (hidden) {
    if (lock) { lock.release().catch(() => {}); lock = null; }
    autosaveNow("hidden");
  } else {
    wakeLock();
  }
});
addEventListener("pagehide", () => {
  if (worker && !workerDead && startedPlay) worker.postMessage({ type: "pause", value: true });
  autosaveNow("pagehide");
});

// ---------------------------------------------------------------- fullscreen
function isFullscreen() {
  return !!(document.fullscreenElement || document.webkitFullscreenElement);
}
let barIdleTimer = null;
function wakeBar() {
  document.body.classList.remove("bar-idle");
  clearTimeout(barIdleTimer);
  if (isFullscreen() && !touchDevice && !sheetOpen()) {
    barIdleTimer = setTimeout(() => {
      if (isFullscreen() && !sheetOpen()) document.body.classList.add("bar-idle");
    }, 2200);
  }
}
function onFullscreenChange() {
  const fs = isFullscreen();
  document.body.classList.toggle("fullscreen", fs);
  $("#btn-full").textContent = fs ? "✕" : "⛶";
  $("#btn-full").title = fs ? "Exit full screen" : "Full screen";
  if (fs) wakeBar(); else { clearTimeout(barIdleTimer); document.body.classList.remove("bar-idle"); }
  scr.dirty = true;
  geo = null;
  requestAnimationFrame(() => { fitCanvas(); applyPadScale(); });
}
document.addEventListener("fullscreenchange", onFullscreenChange);
document.addEventListener("webkitfullscreenchange", onFullscreenChange);
addEventListener("mousemove", () => { if (isFullscreen()) wakeBar(); }, { passive: true });

$("#btn-full").onclick = () => {
  const el = document.documentElement;
  if (isFullscreen()) {
    (document.exitFullscreen || document.webkitExitFullscreen).call(document);
    return;
  }
  const req = el.requestFullscreen || el.webkitRequestFullscreen;
  if (req) req.call(el, { navigationUI: "hide" }).catch(() => {});
  else toast("On iPhone: Share → Add to Home Screen opens fullscreen", 5000);
};

// ---------------------------------------------------------------- input: keyboard & gamepad
const padVisuals = [
  ...$$("#pad [data-btn]").map((el) => ({ el, mask: 1 << BIT[el.dataset.btn] })),
  ...$$("#pad .arm").map((el) => ({ el, mask: 1 << BIT[el.dataset.dir] })),
];

function showPressed(m) {
  if (document.body.classList.contains("nopad")) return;
  const diff = m ^ shownMask;
  if (!diff) return;
  shownMask = m;
  for (let i = 0; i < padVisuals.length; i++) {
    const pv = padVisuals[i];
    if (diff & pv.mask) pv.el.classList.toggle("on", !!(m & pv.mask));
  }
}

function pushInput() {
  const m = held.key | held.touch | held.pad;
  if (m === sentMask) return;
  sentMask = m;
  if (inputView) Atomics.store(inputView, 0, m);
  else if (worker && !workerDead) worker.postMessage({ type: "input", mask: m });
  showPressed(m);
}

const keysDown = new Set();
function syncKeysMask() {
  let m = 0;
  for (const code of keysDown) m |= KEYS[code];
  held.key = m;
  pushInput();
}

addEventListener("keydown", (e) => {
  if (e.target instanceof Element && e.target.matches("input, select, textarea")) return;
  if (!startedPlay && ready && !offering && !workerDead) {
    if (e.code === "Escape" || e.code === "Tab") return;
    start();
  }
  if (offering) return;
  if (e.code === "Escape") {
    if (isFullscreen()) return;                   // let Escape exit fullscreen cleanly
    sheetOpen() ? closeSheet() : openSheet();
    e.preventDefault();
    return;
  }
  if (sheetOpen()) return;
  if (e.code === "Tab") {
    e.preventDefault();
    if (!ffHold) { ffHold = true; syncSpeed(false); }
    return;
  }
  if (e.code === "KeyF" && !e.repeat) { toggleSpeed(); return; }
  if ((e.code === "BracketLeft" || e.code === "F2") && !e.repeat) {
    e.preventDefault();
    if (startedPlay && !stateBusy) quickSave();
    return;
  }
  if ((e.code === "BracketRight" || e.code === "F4") && !e.repeat) {
    e.preventDefault();
    if (startedPlay && !stateBusy) quickLoad();
    return;
  }
  if (KEYS[e.code]) {
    if (!keysDown.has(e.code)) {
      keysDown.add(e.code);
      syncKeysMask();
    }
    e.preventDefault();
  }
});
addEventListener("keyup", (e) => {
  if (e.code === "Tab") {
    if (ffHold) { ffHold = false; syncSpeed(false); }
    return;
  }
  if (KEYS[e.code] && keysDown.delete(e.code)) syncKeysMask();
});
addEventListener("blur", releaseTransientInput);

function syncSpeed(announce = true) {
  const v = (ffToggle || ffHold) ? 3 : 1;
  if (v === speed) return;
  speed = v;
  if (worker && !workerDead) worker.postMessage({ type: "speed", value: v });
  btnSpeedEl.textContent = `${v}×`;
  btnSpeedEl.classList.toggle("active", v > 1);
  btnFfEl.textContent = ffToggle ? "Fast Forward: On (3×)" : "Fast Forward: Off";
  if (padFfEl) { padFfEl.textContent = v > 1 ? `${v}×` : "FF"; padFfEl.classList.toggle("on", v > 1); }
  if (announce) toast(v > 1 ? "Fast forward 3×" : "Normal speed");
}
function toggleSpeed() { ffToggle = !ffToggle; syncSpeed(true); }
padFfEl.addEventListener("pointerdown", (e) => {
  e.stopPropagation();
  e.preventDefault();
  buzz();
  if (ready && !startedPlay && !offering) start();
  toggleSpeed();
});

// Gamepad support (unified into frameLoop — zero duplicate rAF, zero per-frame allocations)
let gpConnected = false, connectedPadName = "";
function updateGamepadHelp() {
  const status = $("#gp-status"), mapEl = $("#gp-map");
  if (connectedPadName) {
    status.textContent = `🎮 Connected: ${connectedPadName}`;
    status.classList.add("connected");
    $("#pad-badge").hidden = false;
  } else {
    status.textContent = "Connect any USB or Bluetooth controller and press a button.";
    status.classList.remove("connected");
    $("#pad-badge").hidden = true;
  }
  mapEl.textContent = settings.xbox
    ? "D-Pad / Left Stick: Move · A: Confirm (○) · B: Cancel (✕) · Y: Menu (△) · X: Switch (□) · LB/RB/LT/RT · Start/Select"
    : "D-Pad / Left Stick: Move · Right (○): Confirm · Bottom (✕): Cancel · Top (△): Menu · Left (□): Switch · L1/R1/L2/R2 · Start/Select";
}
function scanPads() {
  const list = navigator.getGamepads ? navigator.getGamepads() : null;
  let activeName = "";
  if (list) {
    for (let i = 0; i < list.length; i++) {
      const gp = list[i];
      if (gp && gp.connected) { activeName = gp.id.replace(/\s*\([^)]*\)\s*/g, " ").trim() || "Gamepad"; break; }
    }
  }
  if (activeName !== connectedPadName) {
    const was = !!connectedPadName;
    connectedPadName = activeName;
    updateGamepadHelp();
    if (activeName && !was) toast(`Gamepad connected: ${activeName}`);
  }
  gpConnected = !!activeName;
}
addEventListener("gamepadconnected", scanPads);
addEventListener("gamepaddisconnected", () => { held.pad = 0; pushInput(); scanPads(); });
setInterval(() => { if (!gpConnected && document.visibilityState === "visible") scanPads(); }, 1000);

function pollPads() {
  const list = navigator.getGamepads ? navigator.getGamepads() : null;
  let any = false, m = 0;
  const map = settings.xbox ? PAD_XBOX_MASK : PAD_PS_MASK;
  if (list) {
    for (let g = 0; g < list.length; g++) {
      const gp = list[g];
      if (!gp || !gp.connected) continue;
      any = true;
      const btns = gp.buttons;
      const blen = Math.min(btns.length, map.length);
      for (let i = 0; i < blen; i++) {
        const b = btns[i];
        if (b && (b.pressed || b.value > 0.5)) m |= map[i];
      }
      const axes = gp.axes;
      if (axes && axes.length >= 2) {
        const x = axes[0], y = axes[1];
        if (x < -0.45) m |= MASK_LEFT;
        else if (x > 0.45) m |= MASK_RIGHT;
        if (y < -0.45) m |= MASK_UP;
        else if (y > 0.45) m |= MASK_DOWN;
      }
    }
  }
  if (!any) {
    gpConnected = false;
    if (held.pad) { held.pad = 0; pushInput(); }
    if (connectedPadName) { connectedPadName = ""; updateGamepadHelp(); }
    return;
  }
  if (m && !startedPlay && ready) {
    if (offering) { if (!held.pad) resumeAuto(); }
    else start();
  }
  if (m !== held.pad) { held.pad = m; pushInput(); }
}

// ---------------------------------------------------------------- touch controller (zero-alloc hot path)
const touches = new Map();
let geo = null, lastTouchMask = 0;
function measure() {
  const d = $("#dpad").getBoundingClientRect();
  geo = {
    dpad: { cx: d.left + d.width / 2, cy: d.top + d.height / 2, r: d.width / 2 },
    buttons: $$("#pad button[data-btn]").map((b) => {
      const q = b.getBoundingClientRect();
      return {
        mask: 1 << BIT[b.dataset.btn], round: b.closest(".face") !== null,
        cx: q.left + q.width / 2, cy: q.top + q.height / 2,
        w: q.width, h: q.height, rad: Math.max(q.width, q.height) / 2,
      };
    }),
  };
}
function hit(x, y) {
  if (!geo) measure();
  const d = geo.dpad;
  const dx = x - d.cx, dy = y - d.cy, dist = Math.hypot(dx, dy);
  if (dist < d.r * 1.45) {
    if (dist <= d.r * 0.16) return 0;
    const a = (Math.atan2(dy, dx) * (180 / Math.PI) + 382.5) % 360;
    return DPAD_SECTORS[(a / 45) | 0];
  }
  let bestMask = 0, bestD = 1e9;
  const buttons = geo.buttons;
  for (let i = 0; i < buttons.length; i++) {
    const b = buttons[i];
    if (b.round) {
      const bd = Math.hypot(x - b.cx, y - b.cy) / b.rad;
      if (bd < 1.5 && bd < bestD) { bestMask = b.mask; bestD = bd; }
    } else {
      const ex = Math.max(0, Math.abs(x - b.cx) - b.w * 0.5);
      const ey = Math.max(0, Math.abs(y - b.cy) - b.h * 0.5);
      if (ex < 14 && ey < 14) {
        const bd = Math.hypot(ex, ey) / 14 + Math.hypot((x - b.cx) / b.w, (y - b.cy) / b.h) * 0.01;
        if (bd < bestD) { bestMask = b.mask; bestD = bd; }
      }
    }
  }
  return bestMask;
}
function touchUpdate() {
  let m = 0;
  for (const b of touches.values()) m |= b;
  if (m & ~lastTouchMask) buzz();
  lastTouchMask = m;
  held.touch = m;
  pushInput();
}
function buzz() {
  if (!settings.haptics) return;
  if (navigator.vibrate) { try { navigator.vibrate(8); } catch (_) {} return; }
  try { $("#haptic").click(); } catch (_) {}
}
function onPointer(e) {
  if (e.pointerType === "mouse" && !document.body.classList.contains("forcepad")) return;
  e.preventDefault();
  if (e.type === "pointerdown") { try { padEl.setPointerCapture(e.pointerId); } catch (_) {} }
  if (e.type === "pointerup" || e.type === "pointercancel") touches.delete(e.pointerId);
  else touches.set(e.pointerId, hit(e.clientX, e.clientY));
  touchUpdate();
}
for (const t of ["pointerdown", "pointermove", "pointerup", "pointercancel"]) padEl.addEventListener(t, onPointer, { passive: false });
for (const t of ["touchstart", "touchmove"]) $("#app").addEventListener(t, (e) => { if (e.cancelable) e.preventDefault(); }, { passive: false });
for (const t of ["gesturestart", "gesturechange", "dblclick", "contextmenu", "selectstart"]) {
  document.addEventListener(t, (e) => {
    if (!(e.target instanceof Element && e.target.closest("#sheet, #controls"))) e.preventDefault();
  });
}
addEventListener("resize", () => { geo = null; });
addEventListener("orientationchange", () => { geo = null; scr.dirty = true; setTimeout(applyPadScale, 300); });
for (const t of ["pointerup", "touchend", "click"]) {
  addEventListener(t, (e) => {
    if (e.target instanceof Element && e.target.closest("#sheet, #bar, #controls")) return;
    if (offering) return;
    if (ready && !startedPlay) start();
    else if (startedPlay && !soundOff && (!actx || actx.state !== "running") && document.visibilityState === "visible") resumeAudio();
  }, { passive: true });
}

// ---------------------------------------------------------------- memory card (saved games)
let pendingCard = null;
function saveError(err) { toast("Save failed: " + (err && err.message ? err.message : "browser storage unavailable"), 5000); }
function rememberCard(data) {
  pendingCard = data;
  db.put("card", { data, saved: new Date().toISOString(), poolId: game ? game.poolId : "" }).then(() => {
    if (pendingCard === data) pendingCard = null;
    if (sheetOpen()) renderSaves();
  }).catch(() => {
    if (pendingCard !== data) return;
    toast("Memory card save failed — retrying…", 4000);
    setTimeout(() => { if (pendingCard === data) rememberCard(data); }, 4000);
  });
}

$("#card-export").onclick = async () => {
  try {
    const m = await ask("get_card");
    if (!m.data) throw new Error("Memory card not ready");
    const url = URL.createObjectURL(new Blob([m.data], { type: "application/octet-stream" }));
    const a = h("a", { href: url, download: "final-seinfeld-7.mcd" });
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    toast("Exported Memory Card (.mcd)");
  } catch (e) { saveError(e); }
};
$("#card-import").onclick = () => $("#card-file").click();
$("#card-file").addEventListener("change", async (e) => {
  const file = e.target.files && e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try {
    const data = new Uint8Array(await file.arrayBuffer());
    if (data.length !== 128 * 1024 || data[0] !== 0x4d || data[1] !== 0x43) {
      throw new Error("File is not a valid 128 KB PlayStation memory card (.mcd)");
    }
    if (!confirm("Replace this browser's Memory Card with the imported file?")) return;
    const old = await db.get("card").catch(() => null);
    if (old) await db.put("card-backup", old);
    await db.put("card", { data, saved: new Date().toISOString(), poolId: game.poolId });
    await ask("card", { data: toBuf(data) });
    renderSaves();
    toast("Memory Card imported! Restart to Title and pick Continue.", 5000);
  } catch (err) { saveError(err); }
});

// ---------------------------------------------------------------- discs & state serialization
let stateChain = Promise.resolve();
function queueStateOp(action) {
  const cur = stateChain.catch(() => {}).then(action);
  stateChain = cur;
  return cur;
}
async function _ensureDisc(i) {
  if (!Number.isInteger(i) || i < 0 || i >= game.discs.length) throw new Error("Invalid disc number");
  if (diskIndex === i) return;
  stateBusy++;
  try {
    const r = await ask("disc", { index: i });
    diskIndex = r.index;
    updateDiscBadge();
  } finally { stateBusy--; }
}
function ensureDisc(i) {
  return queueStateOp(() => _ensureDisc(i));
}

// ---------------------------------------------------------------- save states & optional autosave
const SLOTS = 4;
const AUTO_KEYS = ["state:auto", "state:auto-prev"];
const AUTOSAVE_S = 60;
const slotWrites = new Map();
let autoPlayed = 0, autoRotated = false, autoError = "", stateBusy = 0, offering = null;

function stateKeys() {
  return [...Array.from({ length: SLOTS }, (_, i) => "state:" + (i + 1)), ...AUTO_KEYS];
}
function isCurrentState(rec) {
  return !!(rec && game && rec.version === game.version && rec.poolId === game.poolId);
}
async function resetStaleSaveStates() {
  const curVer = `${game.version || ""}:${game.poolId || ""}`;
  const prevVer = ls.get("stateVersion", null);
  const keys = stateKeys();
  const recs = await db.getMany(keys).catch(() => keys.map(() => null));
  const toDelete = [];
  for (let i = 0; i < keys.length; i++) {
    const rec = recs[i];
    if (!rec) continue;
    if ((prevVer && prevVer !== curVer) || !isCurrentState(rec)) toDelete.push(keys[i]);
  }
  if (toDelete.length) await db.delMany(toDelete).catch(() => {});
  ls.set("stateVersion", curVer);
  return toDelete.length > 0;
}

async function thumbOf(m) {
  if (!m.picture || !m.w || !m.h) return null;
  try {
    if (window.OffscreenCanvas) {
      const c = new OffscreenCanvas(m.w, m.h);
      c.getContext("2d").putImageData(new ImageData(m.picture, m.w, m.h), 0, 0);
      const small = new OffscreenCanvas(160, 120);
      small.getContext("2d").drawImage(c, 0, 0, 160, 120);
      const blob = await small.convertToBlob({ type: "image/jpeg", quality: 0.8 });
      return new Uint8Array(await blob.arrayBuffer());
    }
    const c = document.createElement("canvas");
    c.width = m.w; c.height = m.h;
    c.getContext("2d").putImageData(new ImageData(m.picture, m.w, m.h), 0, 0);
    const small = document.createElement("canvas");
    small.width = 160; small.height = 120;
    small.getContext("2d").drawImage(c, 0, 0, 160, 120);
    const blob = await new Promise((res) => small.toBlob(res, "image/jpeg", 0.8));
    return blob ? new Uint8Array(await blob.arrayBuffer()) : null;
  } catch (_) { return null; }
}
function queueSlot(slot, action) {
  const prev = slotWrites.get(slot) || Promise.resolve();
  const cur = prev.catch(() => {}).then(action).finally(() => { if (slotWrites.get(slot) === cur) slotWrites.delete(slot); });
  slotWrites.set(slot, cur);
  return cur;
}
function saveSlot(slot) {
  if (!ready || workerDead) return Promise.resolve();
  return queueSlot(slot, async () => {
    const disc = diskIndex + 1;
    const m = await ask("save_state");
    const z = await gzip(m.data);
    const thumbBytes = await thumbOf(m);
    await db.put("state:" + slot, {
      data: z.data, gz: z.gz, version: game.version, poolId: game.poolId,
      saved: new Date().toISOString(), thumbBytes, disc,
    });
    toast(`Saved to Slot ${slot}`);
    if (sheetOpen()) renderSaves();
  });
}
function deleteSlot(slot) {
  return queueSlot(slot, async () => {
    await db.del("state:" + slot);
    toast(`Cleared Slot ${slot}`);
    if (sheetOpen()) renderSaves();
  });
}
function loadStateBytes(bytes, gz, label, disc) {
  return queueStateOp(async () => {
    const data = gz ? await gunzip(bytes) : bytes;
    const prev = diskIndex;
    stateBusy++;
    try {
      if (disc) await _ensureDisc(disc - 1);
      const buf = toBuf(data);
      await ask("load_state", { data: buf }, [buf]);
    } catch (e) {
      if (diskIndex !== prev) await _ensureDisc(prev);
      throw e;
    } finally { stateBusy--; }
    autoPlayed = 0;
    if (!startedPlay) start();
    toast(`Loaded ${label}`);
  });
}
function loadSlot(slot) {
  return queueSlot(slot, async () => {
    const rec = await db.get("state:" + slot);
    if (!rec) return false;
    if (!isCurrentState(rec)) {
      await db.del("state:" + slot).catch(() => {});
      toast(`Slot ${slot} was from an older version and was reset`);
      if (sheetOpen()) renderSaves();
      return false;
    }
    await loadStateBytes(rec.data, rec.gz, `Slot ${slot}`, rec.disc);
    closeSheet();
    return true;
  });
}
function quickSave() {
  saveSlot(1).catch(saveError);
}
async function quickLoad() {
  try {
    const ok = await loadSlot(1);
    if (!ok) toast("Slot 1 is empty — press [ or F2 to quick save");
  } catch (e) { saveError(e); }
}

function autosaveNow(reason) {
  if (!settings.autosave || !startedPlay || workerDead || stateBusy || slotWrites.has("auto")) return Promise.resolve(false);
  return queueSlot("auto", async () => {
    try {
      const disc = diskIndex + 1;
      const m = await ask("save_state");
      if (!autoRotated) {
        const last = await db.get(AUTO_KEYS[0]);
        if (last && isCurrentState(last)) await db.put(AUTO_KEYS[1], last);
        autoRotated = true;
      }
      const z = await gzip(m.data);
      const thumbBytes = await thumbOf(m);
      await db.put(AUTO_KEYS[0], {
        data: z.data, gz: z.gz, version: game.version, poolId: game.poolId,
        saved: new Date().toISOString(), thumbBytes, disc, reason,
      });
      autoError = "";
      autoPlayed = 0;
      if (sheetOpen()) renderSaves();
      return true;
    } catch (e) {
      autoError = (e && e.message) || "browser storage unavailable";
      autoPlayed = -2 * AUTOSAVE_S;
      if (sheetOpen()) renderSaves();
      return false;
    }
  });
}
setInterval(() => {
  if (!settings.autosave || !startedPlay || workerDead || stateBusy || document.visibilityState !== "visible") return;
  if (++autoPlayed >= AUTOSAVE_S) autosaveNow("timer");
}, 1000);

function hideOffer() {
  offering = null;
  setResumePic(null);
  $("#overlay-resume").hidden = true;
}
function loadAutosave(key, label) {
  return queueSlot("auto", async () => {
    const rec = await db.get(key);
    if (!rec) return false;
    if (!isCurrentState(rec)) {
      await db.del(key).catch(() => {});
      toast("Autosave was from an older version and was reset");
      if (sheetOpen()) renderSaves();
      return false;
    }
    await loadStateBytes(rec.data, rec.gz, label, rec.disc);
    return true;
  });
}
function resumeAuto() {
  if (!offering) return;
  hideOffer();
  startAudio();
  wakeLock();
  overlay("Resuming save state…", null, false);
  return loadAutosave(AUTO_KEYS[0], "Autosave").then((ok) => {
    if (!ok && !startedPlay) start();
  }).catch((e) => {
    saveError(e);
    if (!startedPlay) start();
  });
}

// ---------------------------------------------------------------- menu sheet & actions
const sheetOpen = () => !sheetEl.hidden;
function openSheet() {
  sheetEl.hidden = false;
  document.body.classList.remove("bar-idle");
  renderSaves();
  renderDiscs(game ? game.discs.length : 3);
  ask("cache_status").then((s) => {
    diskIndex = s.disk_index;
    updateDiscBadge();
    renderDiscs(game.discs.length);
    renderDiscCache(s);
  }).catch(() => {});
}
function closeSheet() {
  sheetEl.hidden = true;
  if (isFullscreen()) wakeBar();
}
$("#btn-menu").onclick = () => sheetOpen() ? closeSheet() : openSheet();
$("#sheet-close").onclick = closeSheet;
sheetEl.addEventListener("click", (e) => { if (e.target === sheetEl) closeSheet(); });
for (const b of $$(".tabs button")) {
  b.onclick = () => {
    for (const x of $$(".tabs button")) x.classList.toggle("on", x === b);
    for (const t of $$(".tab")) t.hidden = t.dataset.tab !== b.dataset.tab;
  };
}
$("#btn-sound").onclick = toggleSound;
btnSpeedEl.onclick = toggleSpeed;
btnFfEl.onclick = toggleSpeed;
$("#overlay-go").onclick = () => start();
$("#overlay-resume").onclick = () => resumeAuto();
$("#btn-reset").onclick = () => {
  if (!confirm("Restart to the title screen? Your Memory Card saves are kept so you can choose Continue.")) return;
  queueStateOp(() => {
    if (worker && !workerDead) worker.postMessage({ type: "reset" });
    autoPlayed = 0;
    if (!startedPlay) start();
  });
  closeSheet();
  toast("Console restarted — choose New Game or Continue");
};

function renderDiscs(n) {
  $("#discs").replaceChildren(
    ...Array.from({ length: n }, (_, i) => h("button", {
      class: i === diskIndex ? "current" : "",
      onclick: async () => {
        try {
          await ensureDisc(i);
          renderDiscs(n);
          toast(`Disc ${i + 1} inserted`);
          closeSheet();
        } catch (e) { toast("⚠ " + e.message, 5000); }
      },
    }, `Disc ${i + 1}${i === diskIndex ? " (active)" : ""}`))
  );
}
function renderDiscCache(s) {
  if (!s || !s.total) return;
  const pct = Math.round((100 * s.persisted) / s.total);
  $("#disc-cache").textContent = s.opfs && !s.full
    ? `Disc ${s.disc}: ${pct}% cached offline${pct < 100 && !s.download_allowed ? " (background download paused)" : ""}`
    : `Disc ${s.disc}: streaming (${s.mem_mb} MB in memory)`;
}

let thumbUrls = [];
function makeThumbImg(bytes) {
  if (!bytes) return h("img", { alt: "" });
  const url = URL.createObjectURL(new Blob([bytes], { type: "image/jpeg" }));
  thumbUrls.push(url);
  return h("img", { src: url, alt: "" });
}
function revokeThumbUrls() {
  for (let i = 0; i < thumbUrls.length; i++) URL.revokeObjectURL(thumbUrls[i]);
  thumbUrls = [];
}

let renderSavesSeq = 0;
async function renderSaves() {
  const seq = ++renderSavesSeq;
  const keys = ["card", ...stateKeys()];
  const vals = await db.getMany(keys).catch(() => keys.map(() => null));
  if (seq !== renderSavesSeq) return;
  const card = vals[0];
  const slots = vals.slice(1, 1 + SLOTS);
  const autos = vals.slice(1 + SLOTS);

  revokeThumbUrls();

  $("#card-line").textContent = card
    ? `Memory Card saved ${fmtTime(card.saved)} in this browser.`
    : "No Memory Card saves yet. Save in-game at a Save Point or on the World Map.";

  $("#slots").replaceChildren(...slots.map((rec, i) => {
    const slot = i + 1;
    return h(
      "li", {}, makeThumbImg(rec && rec.thumbBytes),
      h("div", { class: "what" }, slot === 1 ? "Slot 1 (Quick Save)" : `Slot ${slot}`, h("small", {}, rec ? `${fmtTime(rec.saved)} · Disc ${rec.disc || 1}` : "Empty")),
      h("button", { onclick: () => saveSlot(slot).catch(saveError) }, "Save"),
      rec ? h("button", { class: "primary", onclick: () => loadSlot(slot).catch(saveError) }, "Load") : null,
      rec ? h("button", { class: "danger", title: `Clear Slot ${slot}`, onclick: () => deleteSlot(slot).catch(saveError) }, "✕") : null
    );
  }));

  $("#auto-line").textContent = !settings.autosave
    ? "Autosave is turned off. The game will start at the title screen so you can use Continue or manual Save States."
    : autoError
      ? `Last autosave failed (${autoError}); will retry automatically.`
      : "Saves automatically every minute of play and when leaving the tab.";
  $("#autos").replaceChildren(...autos.map((rec, i) => rec ? h(
    "li", {},
    makeThumbImg(rec.thumbBytes),
    h("div", { class: "what" }, i ? "Previous autosave" : "Latest autosave", h("small", {}, `${fmtTime(rec.saved)} · Disc ${rec.disc || 1}`)),
    h("button", { class: "primary", onclick: () => loadAutosave(AUTO_KEYS[i], i ? "Previous autosave" : "Autosave").then(closeSheet).catch(saveError) }, "Load"),
    h("button", { class: "danger", title: "Clear autosave", onclick: () => queueSlot("auto", () => db.del(AUTO_KEYS[i])).then(renderSaves).catch(saveError) }, "✕")
  ) : null).filter(Boolean));
}

// ---------------------------------------------------------------- settings
function applySettings() {
  const root = document.documentElement.style;
  root.setProperty("--pad-opacity", settings.opacity / 100);
  const showPad = settings.pad === null ? touchDevice : settings.pad;
  document.body.classList.toggle("desktop", !touchDevice);
  document.body.classList.toggle("forcepad", !!showPad && !touchDevice);
  document.body.classList.toggle("nopad", !showPad);
  geo = null;
  scr.dirty = true;
  if (showPad) { shownMask = -1; showPressed(held.key | held.touch | held.pad); }

  $("#set-size").value = settings.size;
  $("#set-opacity").value = settings.opacity;
  $("#set-haptics").checked = settings.haptics;
  $("#set-pad").checked = !!showPad;
  $("#set-sharp").checked = settings.sharp;
  $("#set-xbox").checked = settings.xbox;
  $("#ctrl-xbox").checked = settings.xbox;
  $("#set-autosave").checked = settings.autosave;
  $("#saves-autosave").checked = settings.autosave;
  $("#set-download").value = settings.download;
  $("#btn-pad").classList.toggle("off", !showPad);
  updateGamepadHelp();
  applyPadScale();
}

function padAuto() {
  const W = innerWidth, H = innerHeight, cs = getComputedStyle(document.documentElement);
  const inset = (k) => parseFloat(cs.getPropertyValue(k)) || 0;
  const want = Math.max(1, Math.min(1.6, Math.min(W, H) / 420));
  let fit;
  if (H >= W) {
    const ph = padEl.clientHeight || H * 0.4;
    fit = Math.min((ph - inset("--sab") - 44) / 250, (W - inset("--sal") - inset("--sar") - 36) / 340);
  } else {
    fit = (H - inset("--sat") - inset("--sab") - 84) / 236;
  }
  return Math.max(0.7, Math.min(want, fit));
}
function applyPadScale() {
  document.documentElement.style.setProperty("--pad-scale", ((settings.size / 100) * padAuto()).toFixed(3));
  geo = null;
}
addEventListener("resize", () => requestAnimationFrame(applyPadScale));

const bindSet = (id, key, get) => $(id).addEventListener("input", (e) => {
  settings[key] = get(e.target);
  ls.set("settings", settings);
  applySettings();
  if (sheetOpen() && key === "autosave") renderSaves();
});
bindSet("#set-size", "size", (t) => +t.value);
bindSet("#set-opacity", "opacity", (t) => +t.value);
bindSet("#set-haptics", "haptics", (t) => t.checked);
bindSet("#set-pad", "pad", (t) => t.checked);
bindSet("#set-sharp", "sharp", (t) => t.checked);
bindSet("#set-xbox", "xbox", (t) => t.checked);
bindSet("#ctrl-xbox", "xbox", (t) => t.checked);
bindSet("#set-autosave", "autosave", (t) => t.checked);
bindSet("#saves-autosave", "autosave", (t) => t.checked);
$("#set-download").addEventListener("change", (e) => {
  settings.download = e.target.value;
  ls.set("settings", settings);
  if (worker && !workerDead) worker.postMessage({ type: "download", value: settings.download });
});
$("#btn-pad").onclick = () => {
  const on = settings.pad === null ? touchDevice : settings.pad;
  settings.pad = !on;
  ls.set("settings", settings);
  applySettings();
};

boot().catch((e) => { overlay("Could not start: " + e.message); console.error(e); });
