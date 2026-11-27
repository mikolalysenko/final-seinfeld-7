// FS7 play client: stream frames + audio from the server, send input and
// debug commands; pick a build and a scene from the library. No build step,
// no external dependencies. docs/PLAY.md.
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
const store = { get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } },
                set(k, v) { try { localStorage.setItem(k, v); } catch (_) {} } };

// RetroPad bits, PlayStation names (server maps them to the core).
const BIT = { cross: 0, square: 1, select: 2, start: 3, up: 4, down: 5, left: 6, right: 7,
              circle: 8, triangle: 9, l1: 10, r1: 11, l2: 12, r2: 13, l3: 14, r3: 15 };
const GLYPH = { cross: "✕", square: "□", select: "SEL", start: "START", up: "▲", down: "▼", left: "◀", right: "▶",
                circle: "○", triangle: "△", l1: "L1", r1: "R1", l2: "L2", r2: "R2", l3: "L3", r3: "R3" };
const KEYS = { ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right",
  KeyZ: "cross", KeyX: "circle", KeyA: "square", KeyS: "triangle", Enter: "start",
  KeyV: "select", ShiftLeft: "select", ShiftRight: "select", KeyQ: "l1", KeyW: "r1", Digit1: "l2", Digit2: "r2" };
// Standard Gamepad mapping (index -> PlayStation button): 0 bottom, 1 right, 2 left, 3 top, ...
const PAD = ["cross", "circle", "square", "triangle", "l1", "r1", "l2", "r2", "select", "start",
             "l3", "r3", "up", "down", "left", "right"];

const canvas = $("#screen");
const ctx = canvas.getContext("2d");
let ws, status = {}, disc = 1, warps = [], fieldNames = {}, fieldLeaders = {};
let builds = [], lib = null, chars = [];
const held = { key: 0, touch: 0, pad: 0 };
let lastMask = -1;
const BASE = location.pathname.replace(/[^/]*$/, "");   // relative: the studio proxies this page

// ---------------------------------------------------------------- socket
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}${BASE}ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { $("#dot").classList.add("ok"); sendClient(); lastMask = -1; pushInput(); };
  ws.onclose = () => { $("#dot").classList.remove("ok"); $("#info").textContent = "reconnecting…"; setTimeout(connect, 1000); };
  ws.onmessage = (e) => typeof e.data === "string" ? onJson(JSON.parse(e.data)) : onBinary(e.data);
}
const send = (obj) => ws && ws.readyState === 1 && ws.send(JSON.stringify(obj));
const cmd = (name, extra = {}) => send({ type: "cmd", cmd: name, ...extra });
let streamQuality = 70, streamDiv = 1, audioOn = false;
const sendClient = () => send({ type: "client", quality: streamQuality, fps_div: streamDiv, audio: audioOn });

// ---------------------------------------------------------------- video
let decoding = false, pending = null;
window.fs7Frames = 0;     // frames drawn (headless checks read it)
function onBinary(buf) {
  const kind = new Uint8Array(buf, 0, 1)[0];
  if (kind === 1) { pending = buf; if (!decoding) drawNext(); }
  else if (kind === 2) playAudio(buf);
}
async function drawNext() {
  if (!pending) return;
  decoding = true;
  const buf = pending; pending = null;
  try {
    const bmp = await createImageBitmap(new Blob([new Uint8Array(buf, 1)], { type: "image/jpeg" }));
    if (canvas.width !== bmp.width || canvas.height !== bmp.height) { canvas.width = bmp.width; canvas.height = bmp.height; }
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    window.fs7Frames++;
    if (!status.busy && $("#ask").hidden) $("#overlay").hidden = true;
  } catch (_) { /* dropped frame */ }
  decoding = false;
  if (pending) drawNext();
}

// ---------------------------------------------------------------- audio
let actx, node;
window.fs7Audio = 0;      // PCM packets handed to the worklet
const WORKLET = `
class Pcm extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Float32Array(1 << 17); this.r = 0; this.w = 0; this.n = 0;
    this.step = 44100 / sampleRate; this.pos = 0;
    this.port.onmessage = (e) => { const d = e.data, B = this.buf, M = B.length - 1;
      for (let i = 0; i < d.length; i++) { B[this.w] = d[i]; this.w = (this.w + 1) & M; }
      this.n += d.length;
      const max = 44100 * 2 * 0.25;  // keep latency under ~250 ms
      if (this.n > max) { const drop = (this.n - 44100 * 2 * 0.08) & ~1; this.r = (this.r + drop) & M; this.n -= drop; } } }
  process(_, outputs) { const L = outputs[0][0], R = outputs[0][1] || L, B = this.buf, M = B.length - 1;
    for (let i = 0; i < L.length; i++) {
      if (this.n < 4) { L[i] = R[i] = 0; continue; }
      L[i] = B[this.r]; R[i] = B[(this.r + 1) & M];
      this.pos += this.step;
      while (this.pos >= 1) { this.pos -= 1; this.r = (this.r + 2) & M; this.n -= 2; } }
    return true; } }
registerProcessor("pcm", Pcm);`;
async function startAudio() {
  if (actx) { audioOn = !audioOn; sendClient(); $("#btn-sound").textContent = audioOn ? "🔊" : "🔇"; return; }
  if (!window.isSecureContext || !window.AudioWorkletNode) { toast("Sound needs HTTPS (open via the tailnet https URL)"); return; }
  actx = new AudioContext({ latencyHint: "interactive" });
  await actx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" })));
  node = new AudioWorkletNode(actx, "pcm", { outputChannelCount: [2] });
  node.connect(actx.destination);
  await actx.resume();
  audioOn = true; sendClient();
  $("#btn-sound").textContent = "🔊";
}
function playAudio(buf) {
  if (!node || !audioOn) return;
  const pcm = new Int16Array(buf.slice(1));
  const f = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
  node.port.postMessage(f, [f.buffer]);
  window.fs7Audio++;
}

// ---------------------------------------------------------------- input
function maskOf(names) { return names.reduce((m, n) => n.split("+").reduce((a, p) => a | (1 << BIT[p]), m), 0); }
function pushInput() {
  const m = held.key | held.touch | held.pad;
  if (m !== lastMask) { lastMask = m; send({ type: "cmd", cmd: "input", buttons: m }); }
}
const keysDown = new Set();
addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) return;
  if (e.code === "KeyP") { togglePause(); return; }
  if (e.code === "KeyF") { setSpeed(status.speed === 0 ? 1 : 0); return; }
  if (e.code === "Period") { cmd("step"); return; }
  if (KEYS[e.code]) { keysDown.add(e.code); held.key = maskOf([...keysDown].map(code => KEYS[code])); pushInput(); e.preventDefault(); }
});
addEventListener("keyup", (e) => {
  if (KEYS[e.code]) { keysDown.delete(e.code); held.key = maskOf([...keysDown].map(code => KEYS[code])); pushInput(); }
});
addEventListener("blur", () => { keysDown.clear(); held.key = 0; held.touch = 0; pointers.clear(); touchUpdate(); });

// touch: track each pointer, a finger can slide between buttons (and onto the diagonals)
const pointers = new Map();
function touchUpdate() {
  const names = new Set([...pointers.values()].filter(Boolean));
  const parts = new Set([...names].flatMap((n) => n.split("+")));
  $$("#pad button").forEach((b) => b.classList.toggle("down-now", names.has(b.dataset.b) || parts.has(b.dataset.b)));
  held.touch = maskOf([...names]);
  pushInput();
}
function buttonAt(x, y) { const el = document.elementFromPoint(x, y); return el && el.dataset && el.dataset.b ? el.dataset.b : null; }
const padEl = $("#pad");
padEl.addEventListener("pointerdown", (e) => {
  const b = buttonAt(e.clientX, e.clientY);
  pointers.set(e.pointerId, b); touchUpdate(); e.preventDefault();
  if (b && navigator.vibrate) navigator.vibrate(8);
  try { padEl.setPointerCapture(e.pointerId); } catch (_) {}
});
padEl.addEventListener("pointermove", (e) => {
  if (!pointers.has(e.pointerId)) return;
  const b = buttonAt(e.clientX, e.clientY);
  if (b !== pointers.get(e.pointerId)) { pointers.set(e.pointerId, b); touchUpdate(); if (b && navigator.vibrate) navigator.vibrate(5); }
});
["pointerup", "pointercancel", "lostpointercapture"].forEach((t) => padEl.addEventListener(t, (e) => { pointers.delete(e.pointerId); touchUpdate(); }));
padEl.addEventListener("contextmenu", (e) => e.preventDefault());
const coarse = matchMedia("(pointer: coarse)").matches;
function setPad(on) { document.body.classList.toggle("touch", on); store.set("fs7.pad", on ? "1" : "0"); }
setPad(store.get("fs7.pad") ? store.get("fs7.pad") === "1" : coarse);
$("#btn-pad").onclick = () => setPad(!document.body.classList.contains("touch"));

// gamepads (Gamepad API): polled every animation frame
let swapOk = store.get("fs7.swapok") === "1";
$("#swap-ok").checked = swapOk;
$("#swap-ok").onchange = (e) => { swapOk = e.target.checked; store.set("fs7.swapok", swapOk ? "1" : "0"); };
function padButton(i) {
  const n = PAD[i];
  if (swapOk && n === "cross") return "circle";
  if (swapOk && n === "circle") return "cross";
  return n;
}
let padsSeen = 0;
function pollPads() {
  let m = 0, n = 0;
  for (const gp of navigator.getGamepads ? navigator.getGamepads() : []) {
    if (!gp || !gp.connected) continue;
    n++;
    gp.buttons.forEach((b, i) => { if ((b.pressed || b.value > 0.5) && PAD[i]) m |= 1 << BIT[padButton(i)]; });
    const [x = 0, y = 0] = gp.axes;
    if (x < -0.5) m |= 1 << BIT.left; if (x > 0.5) m |= 1 << BIT.right;
    if (y < -0.5) m |= 1 << BIT.up; if (y > 0.5) m |= 1 << BIT.down;
  }
  if (n !== padsSeen) { padsSeen = n; $("#pad-chip").hidden = !n; }
  if (m !== held.pad) { held.pad = m; pushInput(); }
  requestAnimationFrame(pollPads);
}
addEventListener("gamepadconnected", (e) => toast(`gamepad: ${e.gamepad.id.slice(0, 40)}`));
addEventListener("gamepaddisconnected", () => toast("gamepad disconnected"));
requestAnimationFrame(pollPads);

// ---------------------------------------------------------------- status & messages
const charName = (id) => { const c = chars.find((x) => x.id === id); return c ? label(c) : (id ?? "?"); };
const label = (c) => { const mod = c.names.find((n) => /[A-Z]/.test(n)) || (c.names[0] || "").replace(/_/g, " ");
  const ff7 = c.ff7.replace(/_/g, " ").replace(/\b\w/g, (x) => x.toUpperCase());
  return mod && mod.toLowerCase() !== ff7.toLowerCase() ? `${mod} (${ff7})` : ff7; };
function onJson(m) {
  if (m.type === "status") {
    const first = !status.type;
    status = m;
    if (m.disc && m.disc !== disc) { disc = m.disc; refreshMaps(); }
    const g = m.game;
    const where = g && g.field ? `${fieldNames[g.field] || "field"} #${g.field} · ${g.module}${g.request !== "none" ? " · " + g.request : ""}` : (g ? g.module : "");
    const lead = m.player && m.player.char !== null && m.player.char !== undefined && g && g.module === "field" ? charName(m.player.char) : "";
    $("#info").textContent = [m.build ? `${m.build}${m.disc > 1 ? " d" + m.disc : ""}` : "no build", where, lead,
      m.paused ? "paused" : `${m.fps} fps`, m.busy, m.macro ? `macro ${m.macro}` : ""].filter(Boolean).join(" · ");
    if (watches === null && m.watch) watches = m.watch.map(({ addr, size, label: l }) => ({ addr, size, label: l }));
    renderWarps();
    renderLeaderOptions();
    $("#pause").textContent = m.paused ? "Resume" : "Pause";
    $$("#speed button").forEach((b) => b.classList.toggle("on", +b.dataset.speed === m.speed));
    renderWatches(m.watch || []);
    const pressed = Object.keys(BIT).filter((k) => m.buttons & (1 << BIT[k])).map((k) => GLYPH[k]);
    $("#held").textContent = pressed.join(" ");
    $("#held").hidden = !pressed.length;
    if (m.busy) { $("#overlay").hidden = false; $("#overlay-text").textContent = m.busy; }
    else if (m.error) $("#overlay-text").textContent = m.error;
    if (!m.image) { $("#overlay").hidden = false; }
    if (first) { syncBuildPicker(); handleLink(); }
    if (m.key && lib && lib.key !== m.key && m.image === selectedImage()) refreshLibrary();
  } else if (m.type === "loaded") { toast(`loaded ${m.image.split("/").slice(-2).join("/")}`); syncBuildPicker(true); }
  else if (m.type === "toast") toast(m.message);
  else if (m.type === "error") { toast(m.message); }
  else if (m.type === "peek") renderHex(m.addr, m.hex);
  else if (m.type === "search") renderSearch(m);
  else if (m.type === "screenshot") { toast("screenshot saved"); window.open(m.url, "_blank"); }
  else if (m.type === "scenes_changed") refreshLibrary();
  else if (m.type === "scene_loaded") { if (!m.cached) refreshLibrary(); }   // (and the tour with it)
  else if (m.type === "saved") showShare(m);
  else if (m.type === "reported") onReported(m);
}
let toastTimer;
function toast(text) {
  const t = $("#toast"); t.textContent = text; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 3200);
}

// ---------------------------------------------------------------- drawer: chrome and play tab
$("#btn-debug").onclick = () => { $("#drawer").hidden = !$("#drawer").hidden; };
$("#btn-sound").onclick = startAudio;
$("#btn-full").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.());
$$(".tabs button").forEach((b) => b.onclick = () => {
  $$(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
  $$(".tab").forEach((p) => p.hidden = p.dataset.panel !== b.dataset.tab);
});
$$("[data-cmd]").forEach((b) => b.onclick = () => cmd(b.dataset.cmd));
const togglePause = () => cmd("pause", { value: !status.paused });
$("#pause").onclick = togglePause;
const setSpeed = (v) => cmd("speed", { value: v });
$$("#speed [data-speed]").forEach((b) => b.onclick = () => setSpeed(+b.dataset.speed));
$("#mash").onclick = () => cmd("macro", { buttons: 1 << BIT.circle, on: 4, off: 26, frames: 60 * 20 });
$("#new-game").onclick = () => cmd("new_game");
$$("[data-qsave]").forEach((b) => b.onclick = () => cmd("quick_save", { slot: +b.dataset.qsave }));
$$("[data-qload]").forEach((b) => b.onclick = () => cmd("quick_load", { slot: +b.dataset.qload }));
$$("#quality [data-q]").forEach((b) => b.onclick = () => {
  streamQuality = +b.dataset.q; streamDiv = +b.dataset.div; sendClient();
  $$("#quality [data-q]").forEach((x) => x.classList.toggle("on", x === b));
});

async function api(url, opts) {
  const r = await fetch(url, opts);
  const body = await r.json();
  if (!r.ok) { toast(body.error || `${url}: ${r.status}`); throw new Error(body.error); }
  return body;
}

// ---------------------------------------------------------------- builds
const buildOf = (name) => builds.find((b) => b.name === name) || builds.find((b) => b.branch === name);   // out/ folder or branch
function selectedImage() {
  const b = buildOf($("#build").value);
  return b ? (b.discs[$("#disc").value] || b.discs[Object.keys(b.discs)[0]]) : null;
}
async function refreshBuilds(name) {
  builds = await api(name ? "api/builds?build=" + encodeURIComponent(name) : "api/builds");
  const sel = $("#build"), keep = sel.value;
  sel.innerHTML = "";
  const groups = { main: h("optgroup", { label: "main" }), demo: h("optgroup", { label: "demo disc (out/demo/, make demo)" }),
                   branch: h("optgroup", { label: "branches (out/<branch>/)" }), original: h("optgroup", { label: "original discs" }) };
  for (const b of builds) {
    const when = b.built ? b.built.slice(5, 16).replace("T", " ") : "";
    const o = h("option", { value: b.name }, `${b.label || b.name}${when ? "  · " + when : ""}${b.cached ? "  · " + b.cached + " cached" : ""}`);
    (b.name === "main" ? groups.main : b.kind === "demo" ? groups.demo : b.kind === "original" ? groups.original : groups.branch).append(o);
  }
  Object.values(groups).forEach((g) => g.children.length && sel.append(g));
  sel.value = keep && buildOf(keep) ? keep : (buildOf("main") ? "main" : (builds[0] || {}).name);
  renderDiscs();
}
function renderDiscs() {
  const b = buildOf($("#build").value), sel = $("#disc"), keep = sel.value;
  sel.innerHTML = "";
  for (const n of Object.keys(b ? b.discs : {}).sort()) sel.append(h("option", { value: n }, `disc ${n}`));
  if (b && b.discs[keep]) sel.value = keep;
  sel.hidden = !b || Object.keys(b.discs).length < 2;
  const info = b ? [b.built ? `built ${b.built.replace("T", " ").slice(0, 16)}` : "FF7 as shipped",
    b.commit ? `commit ${b.commit}` : "", b.head && b.commit && !b.head.startsWith(b.commit) && !b.commit.startsWith(b.head)
      ? `${b.branch} is now at ${b.head}: rebuild (make build1) for newer work` : (b.head ? "up to date with its branch" : ""),
    b.key ? `build key ${b.key}` : ""].filter(Boolean).join(" · ") : "";
  $("#build-info").textContent = info;
  refreshLibrary();
}
$("#build").onchange = () => { pickedAt = Date.now(); renderDiscs(); };
$("#disc").onchange = () => { pickedAt = Date.now(); renderDiscs(); };
let pickedAt = 0;
function syncBuildPicker(force = false) {
  // follow what is loaded, unless the viewer just picked something else
  if (!status.build || !buildOf(status.build) || (!force && Date.now() - pickedAt < 60000 && $("#build").value)) return;
  if ($("#build").value === status.build && $("#disc").value === String(status.disc)) return;
  $("#build").value = status.build; renderDiscs(); $("#disc").value = String(status.disc || 1); renderDiscs();
}
$("#load").onclick = () => { const v = selectedImage(); if (v) cmd("load", { image: v }); };

// ---------------------------------------------------------------- library
const leaderPick = () => $("#leader").value;
function playScene(id, extra = {}) {
  const image = selectedImage();
  if (!image) return toast("no build picked");
  cmd("scene", { id, image, leader: leaderPick() || undefined, ...extra });
  if (matchMedia("(max-width: 900px)").matches) $("#drawer").hidden = true;   // phones: show the game
}
function linkFor(params) {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== ""));
  return `${location.origin}${location.pathname}?${q}`;
}
async function copyLink(url) {
  try { await navigator.clipboard.writeText(url); toast("link copied"); }
  catch (_) { prompt("Copy this link", url); }
}
const sceneLink = (id) => linkFor({ build: $("#build").value, disc: $("#disc").value !== "1" ? $("#disc").value : "", scene: id, leader: leaderPick() });
let libKey = "", libLoading = null;
async function refreshLibrary() {
  const image = selectedImage();
  if (!image || libLoading === image) return;
  const want = image;
  let data;
  libLoading = image;
  try { data = await api(`api/library?image=${encodeURIComponent(image)}`); } catch (_) { return; } finally { libLoading = null; }
  if (want !== selectedImage()) return;
  refreshTour().catch(() => {});
  lib = data;
  chars = data.characters || chars;
  renderLeaderOptions(true);
  libKey = "";
  renderLibrary();
  if (data.disc !== disc) { disc = data.disc; }
  refreshMaps();
  refreshScenarios().catch(() => {});
}
function groupOrder(g) { const m = /^Chapter (\d+)/.exec(g); return m ? +m[1] : ({ "Story scenes": 900, Movies: 920, "Test scenarios": 940 }[g] || 990); }
function renderLibrary() {
  if (!lib) return;
  const q = $("#lib-filter").value.trim().toLowerCase();
  const key = `${q}|${lib.key}|${lib.scenes.length}`;
  if (key === libKey) return;
  libKey = key;
  const box = $("#lib");
  box.innerHTML = "";
  const groups = {};
  for (const s of lib.scenes.filter((s) => s.kind !== "saved")) {
    if (q && !`${s.title} ${s.id} ${s.note || ""}`.toLowerCase().includes(q)) continue;
    (groups[s.group] = groups[s.group] || []).push(s);
  }
  const names = Object.keys(groups).sort((a, b) => groupOrder(a) - groupOrder(b));
  if (!names.length) box.append(h("p", { class: "hint" }, q ? "No scene matches." : "No scenes for this build/disc."));
  for (const g of names) {
    const list = groups[g];
    const cached = list.filter((s) => s.cached).length;
    const det = h("details", { open: q || /^Chapter|Story/.test(g) ? true : undefined },
      h("summary", {}, g, " ", h("span", { class: "count" }, `${cached}/${list.length} ready`)),
      h("ul", { class: "list" }, list.map(sceneRow)));
    box.append(det);
  }
  const saved = lib.scenes.filter((s) => s.kind === "saved");
  $("#saved-count").textContent = saved.length ? String(saved.length) : "";
  const ul = $("#saved-list");
  ul.innerHTML = "";
  if (!saved.length) ul.append(h("li", { class: "s" }, "Nothing saved on this disc yet."));
  for (const s of saved) ul.append(savedRow(s));
}
function sceneRow(s) {
  const thumb = s.thumb ? h("img", { alt: "", loading: "lazy", src: s.thumb }) : h("div", { class: "noimg" }, s.kind === "movie" ? "🎬" : "▶");
  let caseSel = null;
  if (s.cases && s.cases.length > 1) {
    caseSel = h("select", { title: "Case" }, s.cases.map((c) => h("option", { value: c }, c)));
  }
  const sub = [s.cached ? `ready${s.seconds ? " (built in " + s.seconds + " s)" : ""}` : "built on first play",
    s.kind === "movie" && !s.tested ? "untested" : "", s.steps ? `${s.steps} steps` : ""].filter(Boolean).join(" · ");
  const idOf = () => s.id + (caseSel ? "/" + caseSel.value : "");
  return h("li", { class: s.error ? "bad" : "" }, thumb,
    h("div", { class: "grow" }, h("div", { class: "t", title: s.note || s.title }, s.title), h("div", { class: "s" }, s.error || sub)),
    caseSel,
    h("button", { class: "icon", title: "Copy a link that opens this scene", onclick: () => copyLink(sceneLink(idOf())) }, "🔗"),
    h("button", { class: "primary", disabled: !!s.error, onclick: () => playScene(idOf()) }, "Play"));
}
function savedRow(s) {
  const [d, sid] = s.id.slice(6).split("/");
  return h("li", {}, h("img", { alt: "", loading: "lazy", src: `scenes/${d}/${sid}.jpg` }),
    h("div", { class: "grow" }, h("div", { class: "t", title: s.note || s.title }, s.title),
      h("div", { class: "s" }, [s.created, s.build ? `on ${s.build}` : "", s.who].filter(Boolean).join(" · "))),
    h("button", { class: "icon", title: "Copy a link that opens this state", onclick: () => copyLink(linkFor({ build: s.build || $("#build").value, disc: d !== "1" ? d : "", scene: s.id })) }, "🔗"),
    h("a", { class: "btn icon", title: "Download the .state", href: `scenes/${d}/${sid}.state`, download: "" }, "⬇"),
    h("button", { class: "icon", title: "Delete", onclick: () => confirm(`Delete “${s.title}”?`) && cmd("delete_scene", { id: sid }) }, "✕"),
    h("button", { class: "primary", onclick: () => playScene(s.id) }, "Load"));
}
$("#lib-filter").oninput = () => { renderLibrary(); renderWarps(); if ($("#lib-filter").value.trim()) $("#maps-box").open = true; };
$("#scene-save").onclick = () => {
  const name = $("#scene-name").value.trim();
  if (!name) return toast("name the moment first");
  cmd("save_scene", { name, who: store.get("fs7.who") || "" }); $("#scene-name").value = "";
};
function showShare(m) {
  const url = linkFor({ build: m.build, disc: m.disc !== 1 ? m.disc : "", scene: m.id });
  const p = $("#share");
  p.hidden = false; p.innerHTML = "";
  p.append("Saved. Share: ", h("a", { href: url }, url), " ", h("button", { class: "icon", onclick: () => copyLink(url) }, "Copy"));
  copyLink(url);
}

// leader
let leaderKey = "";
function renderLeaderOptions(force = false) {
  const field = status.game && status.game.field;
  const here = fieldLeaders[field];
  const key = `${chars.length}|${field}|${here}`;
  if (key === leaderKey && !force) return;
  leaderKey = key;
  const sel = $("#leader"), keep = sel.value;
  sel.innerHTML = "";
  sel.append(h("option", { value: "" }, "as the scene has it"));
  for (const c of chars) {
    const away = here && !here.includes(c.id);
    sel.append(h("option", { value: c.ff7 }, label(c) + (away ? " · not on this map" : "")));
  }
  sel.value = keep;
}
$("#leader-now").onclick = () => { if (!leaderPick()) return toast("pick who leads"); cmd("leader", { who: leaderPick() }); };

// warm
let warmPoll;
$("#warm").onclick = async () => {
  const image = selectedImage();
  if (!image) return;
  await api("api/library/warm", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image }) });
  pollWarm();
};
async function pollWarm() {
  clearTimeout(warmPoll);
  const st = await api("api/library/warm").catch(() => null);
  if (!st) return;
  const line = st.running ? `preparing… ${st.log.slice(-1)[0] || ""}` : (st.exit === 0 ? `done: ${st.log.slice(-1)[0] || ""}` : st.exit ? `stopped: ${st.log.slice(-1)[0] || ""}` : "");
  $(st.tour ? "#tour-status" : "#warm-status").textContent = line;
  $("#warm").disabled = $("#tour-warm").disabled = st.running;
  if (st.running) { warmPoll = setTimeout(pollWarm, 2000); if (st.tour && tour) refreshTour().catch(() => {}); }
  else if (st.exit !== null) { refreshLibrary(); refreshBuilds(); }
}

// ---------------------------------------------------------------- Playtest tour (fs7.play.tour, T291)
let tour = null, tourBuild = "";
async function refreshTour() {
  const build = $("#build").value;
  if (!build) return;
  const data = await api(`api/tour?build=${encodeURIComponent(build)}`);
  if (build !== $("#build").value) return;
  tour = data; tourBuild = build;
  renderTour();
}
function renderTour() {
  const box = $("#tour");
  box.innerHTML = "";
  if (!tour || !tour.entries.length) { box.append(h("p", { class: "hint" }, "No tour for this build.")); return; }
  const groups = {};
  for (const e of tour.entries) (groups[e.group] = groups[e.group] || []).push(e);
  for (const [g, list] of Object.entries(groups)) {
    const ready = list.filter((e) => e.cached).length;
    box.append(h("details", { open: true }, h("summary", {}, g, " ", h("span", { class: "count" }, `${ready}/${list.length} ready`)),
      h("ul", { class: "list" }, list.map(tourRow))));
  }
  $("#tour-status").textContent = `${tour.ready}/${tour.count} ready on ${tour.build}`;
}
function tourRow(e) {
  const why = e.error || e.broken;
  const bad = !e.cached && !!why;
  const thumb = e.thumb ? h("img", { alt: "", loading: "lazy", src: e.thumb }) : h("div", { class: "noimg" }, bad ? "✕" : e.scene.startsWith("movie:") ? "🎬" : "▶");
  const sub = e.cached ? `ready${e.seconds ? " (built in " + e.seconds + " s)" : ""}${e.disc > 1 ? " · disc " + e.disc : ""}${e.build !== tour.build ? " · " + e.build : ""}`
    : bad ? `not working: ${why}` : "built on first play";
  const subLine = e.wip ? `work in progress · ${sub}` : sub;
  const link = linkFor({ build: e.build, disc: e.disc !== 1 ? e.disc : "", scene: e.scene, leader: e.leader });
  return h("li", { class: bad ? "broken" : "", "data-tour": e.id }, thumb,
    h("div", { class: "grow" }, h("div", { class: "t", title: e.note || e.title }, e.title), h("div", { class: "s", title: why || e.note || "" }, subLine)),
    h("button", { class: "icon", title: "Copy a link that opens this", onclick: () => copyLink(link) }, "🔗"),
    h("button", { class: "primary", disabled: !e.image, onclick: () => playTour(e) }, bad ? "Try" : "Play"));
}
function playTour(e) {
  if (!e.image) return toast("no build for it");
  pickedAt = 0;
  cmd("scene", { id: e.scene, image: e.image, leader: e.leader || undefined });
  if (matchMedia("(max-width: 900px)").matches) $("#drawer").hidden = true;
}
$("#tour-warm").onclick = async () => {
  await api("api/tour/warm", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ build: $("#build").value }) });
  pollWarm();
};

// ---------------------------------------------------------------- Report (fs7.play.report, T291)
let reportPaused = false;
const reports = [];
function openReport() {
  const g = status.game || {};
  const where = [status.build ? `${status.build}${status.disc > 1 ? " disc " + status.disc : ""}` : "no build loaded",
    status.scene ? `scene ${status.scene.title || status.scene.id}` : "",
    g.field ? `${fieldNames[g.field] || "map"} #${g.field}` : "", g.module || "", status.frame ? `frame ${status.frame}` : ""].filter(Boolean).join(" · ");
  $("#report-where").textContent = where;
  $("#report-who").value = store.get("fs7.who") || "";
  reportPaused = !status.paused && !!status.image;
  if (reportPaused) cmd("pause", { value: true });
  $("#report-dlg").hidden = false;
  setTimeout(() => $("#report-note").focus(), 30);
}
function closeReport() {
  $("#report-dlg").hidden = true;
  if (reportPaused) cmd("pause", { value: false });
  reportPaused = false;
}
$("#btn-report").onclick = () => { if (!status.image) return toast("load a build first: a report saves the game's moment"); openReport(); };
$("#report-cancel").onclick = closeReport;
$("#report-form").onsubmit = (ev) => {
  ev.preventDefault();
  const note = $("#report-note").value.trim();
  if (!note) return toast("write what you saw first");
  const who = $("#report-who").value.trim();
  if (who) store.set("fs7.who", who);
  cmd("report", { note, who });
  $("#report-note").value = "";
  closeReport();
};
addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#report-dlg").hidden) closeReport(); });
function onReported(m) {
  reports.unshift(m);
  const movie = m.movie ? ` · ${m.movie.name}${m.movie.frame ? " frame " + m.movie.frame : ""}` : "";
  toast(`Report saved (${m.path})${movie}`);
  $("#reports-count").textContent = String(reports.length);
  const ul = $("#reports-list");
  ul.innerHTML = "";
  for (const r of reports) {
    ul.append(h("li", {}, h("div", { class: "grow" }, h("div", { class: "t" }, r.id), h("div", { class: "s" }, r.path + (r.movie ? ` · ${r.movie.name} frame ${r.movie.frame ?? "?"}` : ""))),
      h("button", { class: "icon", title: "Copy a link that opens this moment", onclick: () => copyLink(linkFor({ build: status.build, disc: status.disc !== 1 ? status.disc : "", scene: `report:${r.id}` })) }, "🔗")));
  }
}

// ---------------------------------------------------------------- maps (warps)
async function refreshMaps() {
  const data = await api(`api/scenes?disc=${disc}`).catch(() => null);
  if (!data) return;
  warps = data.warps;
  fieldNames = data.fields || {};
  fieldLeaders = Object.fromEntries(warps.map((w) => [w.id, w.leaders || []]));
  $("#maps-count").textContent = String(warps.length);
  warpKey = "";
  renderWarps();
}
// On an idle field the jump happens at once (RAM poke); otherwise from the
// build's cached after-opening state (the first time: boots the opening once).
const idle = () => status.game && status.game.idle;
function warpTo(w, entry = 0) {
  if (idle() && status.image === selectedImage() && !leaderPick()) cmd("jump", { field: w.id, ...w.entry });
  else playScene(`warp:${w.id}${entry ? ":" + entry : ""}`);
}
$("#debug-room").onclick = () => cmd("warp", { spec: "debug-room" });
$("#warp-filter").oninput = () => { warpKey = ""; renderWarps(); };
let warpKey = "";
function renderWarps() {
  const q = ($("#warp-filter").value.trim() || $("#lib-filter").value.trim()).toLowerCase();
  const key = `${q}|${warps.length}|${idle()}`;
  if (key === warpKey) return;   // status arrives 4x a second; rebuild only on change
  warpKey = key;
  $("#warp-mode").textContent = idle() ? "Jumps now (runtime, RAM poke)." : "Loads the build's after-opening state, then jumps.";
  const ul = $("#warp-list");
  ul.innerHTML = "";
  for (const w of warps.filter((w) => !q || w.name.toLowerCase().includes(q) || String(w.id) === q).slice(0, 80)) {
    const who = (w.leaders || []).map((c) => (chars.find((x) => x.id === c) || {}).ff7).filter(Boolean);
    ul.append(h("li", {}, h("div", { class: "grow" }, h("div", { class: "t" }, `${w.name}  #${w.id}`),
      h("div", { class: "s" }, `${w.entries} entr${w.entries === 1 ? "y" : "ies"} (${w.kinds.join(", ")}) · from ${w.from.join(", ") || "-"}${who.length ? " · leads: " + who.join(", ") : ""}`)),
      h("button", { class: "icon", title: "Copy a link to this map", onclick: () => copyLink(sceneLink(`warp:${w.name}`)) }, "🔗"),
      h("button", { onclick: () => warpTo(w) }, idle() ? "Jump" : "Go")));
  }
}

// ---------------------------------------------------------------- test scenarios (play tab)
async function refreshScenarios() {
  const list = await api("api/scenarios");
  const ul = $("#scenario-list");
  ul.innerHTML = "";
  if (!list.length) ul.innerHTML = '<li class="s">No scenarios in tests/scenarios/.</li>';
  for (const sc of list) {
    const sel = h("select", { title: "Case", hidden: sc.cases.length <= 1 }, (sc.cases.length > 1 ? sc.cases : []).map((c) => h("option", { value: c }, c)));
    const steps = h("input", { class: "mono short", title: "Steps to run before you take over", type: "number", min: "0", value: sc.play_from || 0 });
    ul.append(h("li", {}, h("div", { class: "grow" }, h("div", { class: "t" }, sc.title), h("div", { class: "s" }, `${sc.name} · ${sc.steps || 0} steps`)),
      sel, steps, h("button", { class: "primary", onclick: () => cmd("scenario", { name: sc.name, case: sel.value || "", steps: +steps.value || 0 }) }, "Play")));
  }
}

// ---------------------------------------------------------------- links: ?build=&disc=&scene=&leader=
const params = new URLSearchParams(location.search);
let linkHandled = false;
async function handleLink() {
  // once the builds and the first status (what is running) are both in
  if (linkHandled || !builds.length || !status.type || !(params.get("scene") || params.get("build") || params.get("image"))) return;
  linkHandled = true;
  let image = params.get("image");
  if (!image) {
    let b = buildOf(params.get("build") || "main");
    if (!b && (params.get("scene") || "").startsWith("saved:")) return toast("The original build for this save is unavailable.");
    if (!b) { b = buildOf("main"); toast(`no build of ${params.get("build")}: playing main's`); }
    if (!b) return toast(`no build ${params.get("build")}`);
    $("#build").value = b.name; renderDiscs();
    if (params.get("disc")) { $("#disc").value = params.get("disc"); renderDiscs(); }
    image = selectedImage();
  }
  if (params.get("leader")) $("#leader").value = params.get("leader");
  const scene = params.get("scene");
  const what = `${scene || "the build"} on ${params.get("build") || image.split("/").slice(-2, -1)[0]}`;
  const go = () => {
    $("#ask").hidden = true; $("#overlay-text").hidden = false;
    if (scene) cmd("scene", { id: scene, image, leader: params.get("leader") || undefined });
    else cmd("load", { image });
  };
  if (!status.image || status.image === image && !scene) return go();
  $("#overlay").hidden = false;
  $("#ask").hidden = false; $("#overlay-text").hidden = true;
  $("#ask-text").textContent = `This link opens ${what}. Loading it replaces the game running now, for everyone watching.`;
  $("#ask-yes").onclick = go;
  $("#ask-no").onclick = () => { $("#ask").hidden = true; $("#overlay-text").hidden = false; $("#overlay").hidden = !!status.image; };
}

// ---------------------------------------------------------------- drawer: RAM
const hexNum = (s) => Number.parseInt(String(s).trim().replace(/^0x/i, ""), 16);
function renderHex(addr, hex) {
  const bytes = hex.match(/../g) || [];
  let out = "";
  for (let i = 0; i < bytes.length; i += 16) {
    const row = bytes.slice(i, i + 16);
    const ascii = row.map((b) => { const c = parseInt(b, 16); return c >= 32 && c < 127 ? String.fromCharCode(c) : "."; }).join("");
    out += `${(addr + i).toString(16).padStart(8, "0")}  ${row.join(" ").padEnd(47)}  ${ascii}\n`;
  }
  $("#hex").textContent = out;
}
const peek = () => cmd("peek", { addr: hexNum($("#peek-addr").value), len: +$("#peek-len").value || 256 });
$("#peek").onclick = peek;
setInterval(() => { if ($("#peek-live").checked && !$("#drawer").hidden) peek(); }, 250);
$("#poke").onclick = () => cmd("poke", { addr: hexNum($("#poke-addr").value), hex: $("#poke-hex").value.replace(/\s+/g, "") });
// null until the first status: then the server's defaults (field, module, request, moment, gil)
let watches = JSON.parse(store.get("fs7.watches") || "null");
if (watches && !watches.length) watches = null;
function saveWatches() { store.set("fs7.watches", JSON.stringify(watches)); cmd("watch", { items: watches }); }
$("#watch-add").onclick = () => {
  const addr = hexNum($("#watch-addr").value);
  if (Number.isNaN(addr)) return toast("bad address");
  watches = watches || [];
  watches.push({ addr, size: +$("#watch-size").value, label: $("#watch-label").value });
  saveWatches();
};
function renderWatches(list) {
  const t = $("#watch-table");
  t.innerHTML = "";
  list.forEach((w, i) => {
    t.append(h("tr", {}, h("td", { class: "mono" }, (0x80000000 + (w.addr & 0x1fffff)).toString(16)), h("td", {}, w.label || `u${w.size * 8}`),
      h("td", { class: "mono" }, String(w.value)), h("td", { class: "mono" }, `0x${(w.value ?? 0).toString(16)}`),
      h("td", {}, h("button", { onclick: () => { watches.splice(i, 1); saveWatches(); } }, "✕"))));
  });
}

// ---------------------------------------------------------------- drawer: search
$("#search-start").onclick = () => cmd("search_start", { width: +$("#search-width").value });
$$("[data-op]").forEach((b) => b.onclick = () => cmd("search_filter", { op: b.dataset.op, value: +$("#search-value").value || 0 }));
function renderSearch(m) {
  $("#search-count").textContent = `${m.count.toLocaleString()} candidates`;
  const ul = $("#search-hits");
  ul.innerHTML = "";
  for (const hit of m.hits) {
    ul.append(h("li", {}, h("div", { class: "grow" }, `${hit.addr.toString(16)} = ${hit.value}`),
      h("button", { onclick: () => { (watches = watches || []).push({ addr: hit.addr, size: m.width, label: "" }); saveWatches(); } }, "Watch")));
  }
}

// ---------------------------------------------------------------- boot
// the release player lives on the same host, port 8473 (docs/PLAY.md "Release player")
if (!/^(127\.0\.0\.1|localhost)$/.test(location.hostname)) {
  $("#player-link").href = `https://${location.hostname}:8473/`;
  $("#player-banner-link").href = `https://${location.hostname}:8473/`;
}
// phones: this page streams every frame over Wi-Fi; point at the release player (T306)
if (coarse && store.get("fs7.playerBanner") !== "hidden") $("#player-banner").hidden = false;
$("#player-banner-close").onclick = () => { $("#player-banner").hidden = true; store.set("fs7.playerBanner", "hidden"); };
window.fs7 = { status: () => status, library: () => lib, builds: () => builds, tour: () => tour };   // for headless checks (fs7.play.uicheck)
window.fs7cmd = cmd;
connect();
async function initialBuilds() {
  const name = params.get("build");
  if (name) {
    await refreshBuilds(name);
    if (buildOf(name)) await handleLink();
  }
  await refreshBuilds();
  await handleLink();
}
initialBuilds().catch(() => {});
pollWarm();
if (!coarse && !params.get("scene")) $("#drawer").hidden = false;   // desktop: open the scene list
setTimeout(() => watches && cmd("watch", { items: watches }), 500);
