// FS7 studio: 3D model and animation viewer (three.js r160, vendored in /static/vendor).
// Original (base disc) and mod (as the importer builds it) side by side with one camera and one clock,
// PS1 look (low resolution, nearest, vertex snapping, affine textures), wireframe, counts vs budgets.
// Also renders model thumbnails for the review board.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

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
const loader = new GLTFLoader();
const PS1_HEIGHT = 240;                      // internal render height in PS1 mode
const TEX_GAIN = 1 / 0.2158;                 // PS1 modulates textures by colour/128: undo 128/255 (linear)

export function modelUrl(p, extra = {}) {
  const q = new URLSearchParams({ side: p.side || "original" });
  if (p.snapshot) q.set("snapshot", p.snapshot);
  if (p.weapon !== undefined && p.weapon !== null) q.set("weapon", p.weapon);
  for (const [k, v] of Object.entries(extra)) q.set(k, v);
  return `/api/models/${p.kind}/${p.name}.glb?${q}`;
}

async function loadModel(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(await r.text());
  const buf = await r.arrayBuffer();
  return new Promise((ok, fail) => loader.parse(buf, "", ok, fail));
}

// -- materials: the game's look -------------------------------------------------------------
function ps1Patch(mat, snap) {
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uSnap = snap;
    shader.vertexShader = "uniform vec2 uSnap;\nvarying float vAffW;\n" + shader.vertexShader.replace(
      "#include <project_vertex>",
      `#include <project_vertex>
       gl_Position.xy = floor(gl_Position.xy / gl_Position.w * uSnap + 0.5) / uSnap * gl_Position.w;
       vAffW = gl_Position.w;
       #ifdef USE_MAP
       vMapUv *= vAffW;
       #endif`);
    shader.fragmentShader = "varying float vAffW;\n" + shader.fragmentShader.replace(
      "#include <map_fragment>",
      `#ifdef USE_MAP
       vec4 sampledDiffuseColor = texture2D( map, vMapUv / vAffW );
       diffuseColor *= sampledDiffuseColor;
       #endif`);
  };
  mat.customProgramCacheKey = () => "fs7-ps1";
}

function gameMaterials(root, opts) {
  root.traverse((o) => {
    if (!o.isMesh) return;
    const src = o.userData.srcMaterial || o.material;
    o.userData.srcMaterial = src;
    const hasColor = !!o.geometry.attributes.color;
    const params = { map: src.map || null, vertexColors: hasColor, side: THREE.FrontSide, wireframe: !!opts.wireframe,
      transparent: src.transparent, opacity: src.opacity, alphaTest: src.map ? 0.5 : 0 };
    if (src.map) { src.map.magFilter = THREE.NearestFilter; src.map.minFilter = THREE.NearestFilter; src.map.generateMipmaps = false; }
    const mat = opts.lit ? new THREE.MeshLambertMaterial(params) : new THREE.MeshBasicMaterial(params);
    if (src.map && hasColor) mat.color.setScalar(TEX_GAIN);
    if (opts.ps1) ps1Patch(mat, opts.snap);
    o.material = mat;
  });
}

// bounding box of the body (weapons left out, so a long sword doesn't shrink the character)
function bodyBox(root) {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3();
  root.traverse((o) => {
    if (!o.isMesh) return;
    for (let p = o; p; p = p.parent) if (/^weapon\d+$/.test(p.name)) return;
    box.expandByObject(o, true);
  });
  return box.isEmpty() ? new THREE.Box3().setFromObject(root, true) : box;
}

function frameCamera(camera, controls, box) {
  const size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
  const radius = Math.max(size.length() / 2, 0.05);
  const dist = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.05;
  const dir = new THREE.Vector3(0.45, 0.2, 1).normalize();
  camera.position.copy(center).addScaledVector(dir, dist);
  camera.near = dist / 100; camera.far = dist * 100; camera.updateProjectionMatrix();
  if (controls) { controls.target.copy(center); controls.update(); }
}

// -- thumbnails for the review board ------------------------------------------------------------
let thumbR = null, thumbQueue = Promise.resolve();
export function renderThumb(params, size = 192) {
  const job = async () => {
    if (!thumbR) {
      thumbR = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, alpha: true });
      thumbR.setPixelRatio(1); thumbR.setSize(size, size); thumbR.setClearColor(0x000000, 0);
    }
    const gltf = await loadModel(modelUrl(params));
    const scene = new THREE.Scene();
    scene.add(gltf.scene);
    gameMaterials(gltf.scene, {});
    const box = bodyBox(gltf.scene);
    const cam = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
    if (box.isEmpty()) return null;
    frameCamera(cam, null, box);
    cam.lookAt(box.getCenter(new THREE.Vector3()));
    thumbR.render(scene, cam);
    const blob = await new Promise((ok) => thumbR.domElement.toBlob(ok, "image/png"));
    scene.traverse((o) => { if (o.isMesh) { o.geometry.dispose(); o.material.dispose(); } });
    return blob;
  };
  const p = thumbQueue.then(job, job);
  thumbQueue = p.catch(() => null);
  return p;
}

// -- the viewer ---------------------------------------------------------------------------
const V = {
  catalog: null, kind: "battle", current: null, side: "both", weapon: 0,
  sides: { original: null, mod: null },   // { root, mixer, clips, info }
  t: 0, playing: true, speed: 1, clip: null, fps: 15, frames: 1,
  renderer: null, camera: null, controls: null, snap: { value: new THREE.Vector2(160, 120) }, clock: new THREE.Clock(),
};

function initRenderer() {
  if (V.renderer) return;
  const canvas = $("#model-canvas");
  V.renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
  V.renderer.setClearColor(0x1b1714);
  V.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
  V.controls = new OrbitControls(V.camera, canvas);
  V.controls.enableDamping = true;
  V.light = new THREE.HemisphereLight(0xffffff, 0x554433, 1.6);
  V.sun = new THREE.DirectionalLight(0xffffff, 1.6);
  V.sun.position.set(-1, 2, 2);
  new ResizeObserver(() => resize()).observe($("#viewport"));
  resize();
  requestAnimationFrame(tick);
}

function resize() {
  const vp = $("#viewport");
  const w = vp.clientWidth, hgt = vp.clientHeight;
  if (!w || !hgt || !V.renderer) return;
  const ps1 = $("#model-ps1").checked;
  if (ps1) {
    const s = hgt / PS1_HEIGHT;
    V.renderer.setPixelRatio(1);
    V.renderer.setSize(Math.max(1, Math.round(w / s)), PS1_HEIGHT, false);
  } else {
    V.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    V.renderer.setSize(w, hgt, false);
  }
  $("#model-canvas").classList.toggle("pixelated", ps1);
}

function viewports() {
  const size = V.renderer.getDrawingBufferSize(new THREE.Vector2()).divideScalar(V.renderer.getPixelRatio());
  const w = size.x, hgt = size.y;
  if (V.side === "both") return [["original", 0, Math.floor(w / 2)], ["mod", Math.floor(w / 2), w - Math.floor(w / 2)]].map(([s, x, ww]) => ({ side: s, x, w: ww, h: hgt }));
  return [{ side: V.side, x: 0, w, h: hgt }];
}

function tick() {
  requestAnimationFrame(tick);
  const dt = Math.min(V.clock.getDelta(), 0.1);
  if (!V.renderer || $("section[data-panel=models]").hidden) return;
  if (V.clip && V.playing) {
    V.t += dt * V.speed;
    const dur = Math.max(V.frames - 1, 1) / V.fps;
    if (V.t > dur) V.t = V.t % dur;
    showFrame();
  }
  V.controls.update();
  V.renderer.setScissorTest(true);
  const vps = viewports();
  for (const vp of vps) {
    V.renderer.setViewport(vp.x, 0, vp.w, vp.h);
    V.renderer.setScissor(vp.x, 0, vp.w, vp.h);
    V.camera.aspect = vp.w / vp.h; V.camera.updateProjectionMatrix();
    V.snap.value.set(vp.w / 2, vp.h / 2);
    const s = V.sides[vp.side];
    V.renderer.render(s && s.scene ? s.scene : V.empty || (V.empty = new THREE.Scene()), V.camera);
  }
  V.renderer.setScissorTest(false);
}

function showFrame() {
  for (const s of Object.values(V.sides)) if (s && s.mixer) s.mixer.setTime(V.t);
  const f = Math.min(Math.round(V.t * V.fps), V.frames - 1);
  $("#anim-scrub").value = f;
  $("#anim-frame").textContent = `${f + 1}/${V.frames}`;
}

function setClip(name) {
  V.clip = name;
  let frames = 1;
  for (const s of Object.values(V.sides)) {
    if (!s || !s.mixer) continue;
    s.mixer.stopAllAction();
    const clip = s.clips.find((c) => c.name === name);
    if (clip) { s.mixer.clipAction(clip).play(); }
  }
  const info = (V.sides.original || V.sides.mod)?.info;
  const a = info?.animations.find((x) => x.name === name);
  frames = a ? a.frames : 1;
  V.frames = frames; V.t = 0;
  $("#anim-scrub").max = Math.max(frames - 1, 0);
  showFrame();
}

function applyLook() {
  const opts = { ps1: $("#model-ps1").checked, wireframe: $("#model-wire").checked, lit: $("#model-lit").checked, snap: V.snap };
  for (const s of Object.values(V.sides)) if (s && s.root) gameMaterials(s.root, opts);
  for (const s of Object.values(V.sides)) {
    if (!s || !s.scene) continue;
    if (opts.lit) { if (!s.scene.children.includes(s.light)) { s.light = V.light.clone(); s.sun = V.sun.clone(); s.scene.add(s.light, s.sun); } }
    else if (s.light) { s.scene.remove(s.light, s.sun); s.light = null; }
  }
  resize();
}

async function loadSide(params, side) {
  const [gltf, info] = await Promise.all([loadModel(modelUrl({ ...params, side }) ), fetch(`/api/models/${params.kind}/${params.name}/info?` + new URLSearchParams({ side, ...(params.snapshot ? { snapshot: params.snapshot } : {}) })).then((r) => r.ok ? r.json() : r.text().then((t) => { throw new Error(t); }))]);
  const scene = new THREE.Scene();
  scene.add(gltf.scene);
  const grid = new THREE.GridHelper(4, 16, 0x5a4d40, 0x2c2520);
  scene.add(grid);
  const mixer = gltf.animations.length ? new THREE.AnimationMixer(gltf.scene) : null;
  return { scene, root: gltf.scene, grid, mixer, clips: gltf.animations, info };
}

// T123/T087: a party model walks a map where that character can lead (fs7.preview.ingame.LEAD_MAPS);
// a map's own model (MD1STIN-03) plays its map. The play page is the studio's /play/ worker.
const LEADS = { CLOUD: ["MD1_1", "cloud"], BALLET: ["MD1_1", "barret"], TIFA: ["MDS7", "tifa"], EARITH: ["CHURCH", "aeris"],
  RED: ["MKT_IA", "red_xiii"], YUFI: ["MKT_IA", "yuffie"], KETCY: ["MKT_IA", "cait_sith"], VINCENT: ["MKT_IA", "vincent"], CID: ["MKT_IA", "cid"] };
function playLinkFor(params) {
  const a = $("#model-play");
  if (!a) return;
  const lead = params.kind === "field" && LEADS[params.name];
  const map = params.kind === "field" && !lead && params.name.includes("-") ? params.name.split("-")[0] : null;
  const q = lead ? { scene: "warp:" + lead[0], leader: lead[1] } : map ? { scene: "warp:" + map } : null;
  a.hidden = !q;
  if (q) a.href = "/play/?" + new URLSearchParams({ build: (window.FS7meta && window.FS7meta.branch) || "main", ...q });
  a.title = lead ? `Walk ${params.name} on ${lead[0]} as the field leader, in the emulator` : map ? `Play ${map}` : "";
}
async function open(params) {
  initRenderer();
  V.current = params;
  const label = params.kind === "field" ? `${params.name} (field)` : params.kind === "summon" ? `${params.name} (summon)` : params.name;
  $("#model-title").textContent = label + (params.snapshot ? ` · review snapshot ${params.snapshot}` : "");
  playLinkFor(params);
  history.replaceState(null, "", `#models/${params.kind}/${params.name}${params.snapshot ? "@" + params.snapshot : ""}`);
  $$("#model-list li").forEach((li) => li.classList.toggle("on", li.dataset.name === params.name));
  const msg = $("#model-msg"); msg.textContent = "loading…";
  try {
    const orig = await loadSide({ ...params, weapon: V.weapon }, "original");
    let mod = null;
    try {
      mod = await loadSide({ ...params, weapon: V.weapon }, "mod");
      if (!mod.info.changed && !params.snapshot) mod = null;
    } catch (e) { mod = { error: e.message }; }
    for (const s of Object.values(V.sides)) if (s && s.scene) s.scene.traverse((o) => { if (o.isMesh) o.geometry.dispose(); });
    V.sides = { original: orig, mod: mod && !mod.error ? mod : null };
    V.fps = orig.info.fps;
    msg.textContent = "";
    $("#vlabel-l").textContent = V.side === "mod" ? "mod" : "FF7 original";
    const modLabel = mod?.info?.hidden ? "mod: hidden, never drawn" : params.snapshot ? "submitted for review" : "mod (as imported)";
    $("#vlabel-r").textContent = V.side === "both" ? (mod?.error ? "mod: import failed" : mod ? modLabel : "no mod version") : "";
    if (mod?.error) msg.textContent = mod.error;
    else if (V.side === "mod" && !mod) msg.textContent = "No mod version of this model.";
    // weapons
    const wsel = $("#model-weapon");
    wsel.hidden = !orig.info.weapons;
    if (orig.info.weapons && wsel.options.length !== orig.info.weapons) {
      wsel.innerHTML = "";
      for (let i = 0; i < orig.info.weapons; i++) wsel.append(h("option", { value: i }, `weapon ${i}`));
    }
    wsel.value = V.weapon;
    // animations
    const pick = $("#anim-pick"); pick.innerHTML = "";
    for (const a of orig.info.animations) pick.append(h("option", { value: a.name }, `${a.name} (${a.frames} f)`));
    if (orig.mixer && orig.info.animations.length) setClip(orig.info.animations.some((a) => a.name === V.clip) ? V.clip : orig.info.animations[0].name);
    else { V.clip = null; V.frames = 1; $("#anim-frame").textContent = "no animations"; }
    pick.value = V.clip || "";
    applyLook();
    // camera: the original at rest, seen three-quarter front
    const box = bodyBox(orig.root);
    if (mod && mod.root) box.union(bodyBox(mod.root));
    if (!box.isEmpty()) {
      for (const s of [orig, mod]) if (s && s.grid) s.grid.position.y = box.min.y;
      V.box = box; frameCamera(V.camera, V.controls, box);
    }
    renderStats(orig.info, mod && !mod.error ? mod.info : null);
  } catch (e) {
    msg.textContent = e.message;
  }
}

function budgetBar(info) {
  const b = info.budget;
  if (info.kind === "field") {
    const max = Math.max(b.biggest, info.polygons) * 1.1;
    return h("div", { class: "budget" },
      h("div", { class: "fill" + (info.polygons > b.biggest ? " bad" : info.polygons > b.party_high ? " warn" : ""), style: `width:${100 * info.polygons / max}%` }),
      h("i", { style: `left:${100 * b.party_high / max}%`, title: `party models: ${b.party_low}-${b.party_high}` }),
      h("i", { class: "bad", style: `left:${100 * b.biggest / max}%`, title: `largest field model in the game: ${b.biggest}` }));
  }
  const max = Math.max(b.hangs, info.polygons) * 1.05;
  return h("div", { class: "budget" },
    h("div", { class: "fill" + (info.polygons >= b.hangs ? " bad" : info.polygons > b.biggest ? " warn" : ""), style: `width:${100 * info.polygons / max}%` }),
    h("i", { style: `left:${100 * b.biggest / max}%`, title: `FF7's largest: ${b.biggest}` }),
    h("i", { class: "warn", style: `left:${100 * b.tested / max}%`, title: `tested in battle: ${b.tested}` }),
    h("i", { class: "bad", style: `left:${100 * b.hangs / max}%`, title: `hung the battle: ${b.hangs}` }));
}

function renderStats(o, m) {
  const box = $("#model-stats"); box.innerHTML = "";
  const rows = [["polygons", (i) => i.polygons + (i.polygon_kinds ? " (" + Object.entries(i.polygon_kinds).map(([k, v]) => `${k} ${v}`).join(", ") + ")" : "")],
    ["vertices", (i) => i.vertices], ["bones", (i) => i.bones], ["parts", (i) => i.parts],
    ["largest part", (i) => (i.largest_mesh_vertices ?? i.largest_part_vertices) + " vertices" + (i.kind === "field" ? " (max 255)" : " (max 8192)")],
    ["animations", (i) => `${i.animations.length} at ${i.fps} fps`], ["texture", (i) => i.texture ?? (i.textures !== undefined ? `${i.textures} texture settings` : "")]];
  if (o.slot_bytes) rows.push(["overlay slot", (i) => `${i.slot_bytes} bytes`]);
  const table = h("table", { class: "grid" }, h("thead", {}, h("tr", {}, h("th", {}), h("th", {}, "FF7 original"), h("th", {}, m ? "mod" : "mod (none)"))),
    h("tbody", {}, rows.map(([k, f]) => h("tr", {}, h("th", {}, k), h("td", { class: "mono" }, String(f(o) ?? "")), h("td", { class: "mono" }, m ? String(f(m) ?? "") : "")))));
  const budgetNote = o.kind === "field" ? `Field budget: party models have ${o.budget.party_low}-${o.budget.party_high} polygons, the largest field model ${o.budget.biggest}; the RAM limit is not known yet (docs/FORMATS.md).`
    : `Battle budget: FF7's largest model has ${o.budget.biggest} polygons; ${o.budget.tested} worked in battle; ${o.budget.hangs} hung it (docs/FORMATS.md).`;
  box.append(table, h("div", { class: "brow" }, h("span", { class: "hint" }, "FF7"), budgetBar(o)),
    m ? h("div", { class: "brow" }, h("span", { class: "hint" }, "mod"), budgetBar(m)) : null,
    h("p", { class: "hint" }, budgetNote),
    ...[...(m?.warnings || []), ...o.warnings].map((w) => h("p", { class: "warn" }, w)),
    ...(m?.notes || []).map((n) => h("p", { class: "hint" }, "mod: " + n)),
    ...(o.notes || []).map((n) => h("p", { class: "hint" }, n)));
}

async function loadCatalog() {
  if (!V.catalog) V.catalog = await (await fetch("/api/models")).json();
  renderList();
}

function renderList() {
  const q = $("#model-filter").value.trim().toLowerCase();
  const ul = $("#model-list"); ul.innerHTML = "";
  const rows = (V.catalog?.[V.kind] || []).filter((r) => !q || r.name.toLowerCase().includes(q) || (r.who || "").toLowerCase().includes(q) || (r.cameo || "").toLowerCase().includes(q) || (r.ff7 || "").toLowerCase().includes(q));
  for (const r of rows.slice(0, 500)) {
    const sub = V.kind === "summon" ? `${r.cameo} (${r.ff7})` : r.who;
    ul.append(h("li", { "data-name": r.name, onclick: () => { V.weapon = 0; open({ kind: V.kind, name: r.name }); } },
      h("span", {}, r.name, r.mod ? h("span", { class: "dot" }, " ●") : null), h("span", { class: "n" }, sub)));
  }
  if (V.kind === "field") {
    for (const n of V.catalog?.mod_field_maps || []) ul.append(h("li", { "data-name": n, onclick: () => open({ kind: "field", name: n }) }, h("span", {}, n, h("span", { class: "dot" }, " ●")), h("span", { class: "n" }, "map model")));
    ul.append(h("li", { class: "hint" }, "Any map model: type MAP-NN (MD1STIN-03) and press Enter."));
  }
}

function setKind(kind) {
  V.kind = kind;
  $$("#model-kind button").forEach((x) => x.classList.toggle("on", x.dataset.kind === kind));
  renderList();
}

let wired = false;
function wire() {
  if (wired) return; wired = true;
  $$("#model-kind button").forEach((b) => b.onclick = () => setKind(b.dataset.kind));
  $("#model-filter").oninput = renderList;
  $("#model-filter").onkeydown = (e) => {
    if (e.key !== "Enter") return;
    const v = e.target.value.trim().toUpperCase();
    if (/^[A-Z0-9_]+-\d+$/.test(v)) { setKind("field"); open({ kind: "field", name: v }); }
  };
  $$("#model-sides button").forEach((b) => b.onclick = () => {
    V.side = b.dataset.side; $$("#model-sides button").forEach((x) => x.classList.toggle("on", x === b));
    if (V.current) open(V.current);
  });
  for (const id of ["#model-ps1", "#model-wire", "#model-lit"]) $(id).onchange = applyLook;
  $("#model-weapon").onchange = (e) => { V.weapon = Number(e.target.value); if (V.current) open(V.current); };
  $("#model-reset").onclick = () => { if (V.box) frameCamera(V.camera, V.controls, V.box); };
  $("#anim-play").onclick = () => { V.playing = !V.playing; $("#anim-play").textContent = V.playing ? "Pause" : "Play"; };
  $("#anim-pick").onchange = (e) => setClip(e.target.value);
  $("#anim-scrub").oninput = (e) => { V.playing = false; $("#anim-play").textContent = "Play"; V.t = Number(e.target.value) / V.fps; showFrame(); };
  $("#anim-speed").onchange = (e) => { V.speed = Number(e.target.value); };
  document.addEventListener("keydown", (e) => {
    if ($("section[data-panel=models]").hidden || /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName)) return;
    if (e.key === " ") { e.preventDefault(); $("#anim-play").click(); }
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      V.playing = false; $("#anim-play").textContent = "Play";
      const f = Math.max(0, Math.min(V.frames - 1, Math.round(V.t * V.fps) + (e.key === "ArrowRight" ? 1 : -1)));
      V.t = f / V.fps; showFrame();
    }
  });
}

// #models/battle/CLOUD  #models/field/MD1STIN-03  #models/summon/SIVA  (…@<snapshot hash>)
export async function show(route = "") {
  wire();
  await loadCatalog();
  const [kind, rest] = route.split("/");
  if (kind && ["battle", "field", "summon"].includes(kind)) setKind(kind);
  if (rest) {
    const [name, snapshot] = rest.split("@");
    V.weapon = 0;
    await open({ kind, name: name.toUpperCase(), snapshot });
  } else if (!V.current) {
    initRenderer();
  }
  resize();
}
