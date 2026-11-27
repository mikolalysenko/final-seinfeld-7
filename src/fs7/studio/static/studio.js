// FS7 studio: viewers and editors for dialog, battle, item text, images, maps, builds.
// The Review board and the 3D Models viewer are ES modules (review.js, models.js).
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
let META = { editable: false };
let toastTimer;
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 3000); }
function cineNoteForm(name, k) {
  // a rework note on a cut (docs/FMV.md "Consistency and rework"): into the movie's NAS inbox
  const text = h("input", { type: "text", placeholder: "rework note (e.g. Jerry's knee bends backwards)", size: 34 });
  const frames = h("input", { type: "text", placeholder: k.first + "-" + k.last, size: 9 });
  const add = async () => {
    if (!text.value.trim()) return;
    const fr = frames.value.trim() ? frames.value.split(/[-–, ]+/).map(Number).filter((x) => !isNaN(x)) : null;
    await api(`/api/movies/${name}/cine/note`, { method: "POST", body: { cut: k.name, text: text.value, frames: fr && fr.length ? fr : null } });
    toast("note added to " + k.name);
    route(decodeURIComponent(location.hash.slice(1)));
  };
  return h("div", { class: "name" }, text, " frames ", frames, " ", h("button", { onclick: add }, "add note"));
}

async function api(url, opts = {}) {
  const r = await fetch(url, opts.body ? { ...opts, headers: { "Content-Type": "application/json" }, body: JSON.stringify(opts.body) } : opts);
  if (!r.ok) { const msg = await r.text(); toast(msg); throw new Error(msg); }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}
const hex = (n, w = 4) => "0x" + n.toString(16).padStart(w, "0");
// Play links (T123): the studio's play worker at /play/ (fs7.studio.playlink), on this checkout's
// branch build (the page falls back to main when the branch has none); docs/PLAY.md "Links"
const playHref = (params) => "/play/?" + new URLSearchParams({ build: META.branch || "main", ...params });
const playLink = (params, text = "▶ Play in game", title = "Open the play page here, at this scene") =>
  h("a", { class: "btn play", href: playHref(params), target: "fs7-play", title }, text);

// ---------------------------------------------------------------- tabs
$$("#tabs button").forEach((b) => b.onclick = () => {
  if (location.hash.startsWith("#review/spells")) history.replaceState(null, "", "#" + b.dataset.tab);
  $$("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
  $$("main > section").forEach((p) => p.hidden = p.dataset.panel !== b.dataset.tab);
  const load = { battle: loadBattleList, text: loadKernelList, images: loadImages, maps: loadFieldList, movies: loadMovies, builds: loadBuilds, music: () => window.FS7music.show(), combat: () => window.FS7combat.show(), cameos: () => window.FS7cameos.show(), snaps: () => window.FS7snaps.show(), playtest: () => window.FS7playtest.show(), trailer: () => window.FS7trailer.show(), design: () => window.FS7design.show(), ideas: () => window.FS7ideas.show(),
    models: () => window.FS7ready.then((m) => m.models.show()), review: () => window.FS7ready.then((m) => m.review.show()) }[b.dataset.tab];
  if (load) load();
});

// ---------------------------------------------------------------- dialog
let MAPS = [];
async function loadMaps() {
  MAPS = await api("/api/maps");
  renderMapList();
}
function renderMapList() {
  const q = $("#map-filter").value.trim().toUpperCase();
  const ul = $("#map-list"); ul.innerHTML = "";
  for (const m of MAPS.filter((m) => !q || m.name.includes(q)).slice(0, 400)) {
    ul.append(h("li", { onclick: () => openMap(m.name), "data-name": m.name },
      h("span", {}, m.name, m.overrides ? h("span", { class: "dot" }, " ●") : null),
      h("span", { class: "n" }, `${m.shown}/${m.strings}${m.group > 1 ? " ⧉" + m.group : ""}`)));
  }
}
$("#map-filter").oninput = renderMapList;
$("#dialog-search").onkeydown = async (e) => {
  if (e.key !== "Enter") return;
  const rows = await api("/api/search?q=" + encodeURIComponent(e.target.value));
  const main = $("#dialog-main"); main.innerHTML = "";
  main.append(h("h2", {}, `${rows.length} matches`));
  for (const r of rows) main.append(lineRow(r.map, { index: r.index, original: r.original, mod: r.mod, shown_in: r.shown_in, limit: null, source: null }, true));
};
$("#only-shown").onchange = () => current && openMap(current);
let current = null;
async function openMap(name) {
  current = name; history.replaceState(null, "", "#dialog/" + name);
  $$("#map-list li").forEach((li) => li.classList.toggle("on", li.dataset.name === name));
  const d = await api("/api/maps/" + name);
  const main = $("#dialog-main"); main.innerHTML = "";
  main.append(h("h2", {}, name, " ", playLink({ scene: "warp:" + name }, "▶ Play this map", "Warp there from the after-opening state (no story flags)")),
    h("p", { class: "hint" }, d.group.length > 1 ? `Same string table as: ${d.group.filter((g) => g !== name).join(" ")}. An override here reaches all of them.` : "This map has its own string table."));
  const onlyShown = $("#only-shown").checked;
  for (const r of d.rows) if (!onlyShown || r.shown_in.includes(name) || r.mod !== null) main.append(lineRow(name, r));
}
function lineRow(map, r, withMap = false) {
  const box = h("textarea", { rows: Math.max(3, (r.mod ?? r.original).split("\n").length + 1), readonly: !META.editable }, r.mod ?? r.original);
  const warn = h("div", { class: "warn" }, (r.warnings || []).join(" · "));
  const img = h("img", { alt: "", loading: "lazy" });
  const previewBox = h("div", { class: "preview" }, img);
  const showPreview = () => { img.src = `/api/preview?map=${map}&index=${r.index}&text=${encodeURIComponent(box.value)}`; };
  const head = h("div", { class: "head" },
    h("b", {}, withMap ? `${map} ## ${r.index}` : `## ${r.index}`),
    r.shown_in.length ? h("span", {}, "shown in ", ...r.shown_in.map((m) => h("span", { class: "chip" }, m))) : h("span", {}, "not shown by any map script found"),
    r.mod !== null ? h("span", { class: "chip mod" }, r.source && r.source !== map ? `override via ${r.source}` : "override") : null,
    r.limit ? h("span", {}, `fits ${r.limit.width}px × ${r.limit.lines} lines (${r.limit.why})`) : null);
  const actions = h("div", { class: "actions" },
    h("button", { onclick: showPreview }, "Preview"),
    META.editable ? h("button", { class: "primary", onclick: async () => {
      const res = await api(`/api/maps/${map}/${r.index}`, { method: "PUT", body: { text: box.value } });
      toast("saved " + res.saved); if (!withMap) openMap(map);
    } }, "Save") : null,
    META.editable && r.mod !== null && (!r.source || r.source === map) ? h("button", { onclick: async () => {
      await api(`/api/maps/${map}/${r.index}`, { method: "PUT", body: { text: null } }); toast("override removed"); openMap(map);
    } }, "Revert") : null, warn);
  box.oninput = () => { warn.textContent = ""; };
  return h("div", { class: "row" }, head,
    h("div", { class: "cols" }, h("div", {}, h("div", { class: "hint" }, "original"), h("pre", {}, r.original)),
      h("div", {}, h("div", { class: "hint" }, META.editable ? "mod (edit, then Save)" : "mod (read-only here)"), box)),
    actions, previewBox);
}

// ---------------------------------------------------------------- battle
let battleKind = "enemies", BATTLE = [];
$$("#battle-kind button").forEach((b) => b.onclick = () => {
  battleKind = b.dataset.kind; $$("#battle-kind button").forEach((x) => x.classList.toggle("on", x === b)); loadBattleList();
});
$("#battle-filter").oninput = renderBattleList;
async function loadBattleList() { BATTLE = await api("/api/" + battleKind); renderBattleList(); }
function renderBattleList() {
  const q = $("#battle-filter").value.trim().toLowerCase();
  const ul = $("#battle-list"); ul.innerHTML = "";
  for (const x of BATTLE.filter((x) => !q || (x.name || "").toLowerCase().includes(q) || hex(x.id).includes(q) || String(x.id) === q).slice(0, 500)) {
    const sub = battleKind === "enemies" ? `L${x.level} ${x.hp}HP` : battleKind === "attacks" ? `pow ${x.power}` : `${x.mp}MP`;
    ul.append(h("li", { onclick: () => openBattle(x) },
      h("span", {}, x.name || "(unnamed)", x.overridden || (x.override && Object.keys(x.override).length) ? h("span", { class: "dot" }, " ●") : null),
      h("span", { class: "n" }, `${battleKind === "spells" ? x.id : hex(x.id)} · ${sub}`)));
  }
}
const ENEMY_FIELDS = ["name", "level", "speed", "luck", "evade", "strength", "defense", "magic", "magic_defense", "mp", "ap", "morph_item", "back_damage", "hp", "exp", "gil", "status_immunities"];
const ATTACK_FIELDS = ["hit", "impact_effect", "mp", "target", "effect", "damage_calc", "power", "status_chance", "status", "elements", "special"];
async function openBattle(x) {
  history.replaceState(null, "", "#battle/" + battleKind + "/" + x.id);
  const main = $("#battle-main"); main.innerHTML = "";
  let original, override, file, fields, kind;
  if (battleKind === "enemies") {
    const d = await api("/api/enemies/" + x.id); original = d.original; override = d.override; file = d.file; fields = ENEMY_FIELDS; kind = "enemy";
  } else if (battleKind === "attacks") {
    original = x; override = x.override || {}; file = x.file; fields = ["name", ...ATTACK_FIELDS]; kind = "attack";
  } else { original = x; override = x.override || {}; file = x.file; fields = ATTACK_FIELDS; kind = "spell"; }
  const inputs = {};
  const tbody = h("tbody");
  for (const f of fields) {
    const input = h("input", { value: override[f] ?? "", placeholder: String(original[f] ?? ""), disabled: !META.editable || (file && file !== "studio.toml") });
    inputs[f] = input;
    tbody.append(h("tr", {}, h("th", {}, f), h("td", { class: "mono" }, String(original[f] ?? "")), h("td", {}, input)));
  }
  main.append(h("h2", {}, `${original.name || "(unnamed)"}  ${kind === "spell" ? "#" + x.id : hex(x.id)}`),
    h("p", { class: "hint" }, kind === "enemy" ? `In scenes ${original.scenes.join(" ")}${original.variants > 1 ? ` (${original.variants} stat variants)` : ""}.` : "",
      file && file !== "studio.toml" ? ` Defined in mod/battle/${file}: edit it there.` : ""),
    h("table", { class: "grid" }, h("thead", {}, h("tr", {}, h("th", {}, "field"), h("th", {}, "original"), h("th", {}, "override"))), tbody));
  if (kind === "enemy") {
    main.append(h("h3", {}, "Attacks"), h("p", { class: "mono" }, Object.entries(original.attack_names).map(([id, n]) => `${id} ${n}`).join(" · ")),
      h("h3", {}, "Drops / steals"), h("p", { class: "mono" }, original.drops.map((d) => `${d.steal ? "steal" : "drop"} item ${hex(d.item)} (${d.chance}/64)`).join(" · ") || "none"));
  }
  if (META.editable && !(file && file !== "studio.toml")) {
    main.append(h("div", { class: "actions" }, h("button", { class: "primary", onclick: async () => {
      const body = {};
      for (const [f, el] of Object.entries(inputs)) if (el.value !== "") body[f] = f === "name" ? el.value : Number(el.value);
      const res = await api(`/api/battle/${kind}/${x.id}`, { method: "PUT", body });
      toast("saved " + res.saved); loadBattleList();
    } }, "Save override"), h("span", { class: "hint" }, "Empty fields keep the original. Save with all empty to remove.")));
  }
}

// ---------------------------------------------------------------- kernel text
async function loadKernelList() {
  const tables = await api("/api/kernel");
  const ul = $("#kernel-list"); ul.innerHTML = "";
  for (const t of tables) ul.append(h("li", { onclick: () => openKernel(t.section) }, h("span", {}, t.name), h("span", { class: "n" }, `${t.section} · ${t.count}`)));
}
async function openKernel(section) {
  history.replaceState(null, "", "#text/" + section);
  const d = await api("/api/kernel/" + section);
  const main = $("#kernel-main"); main.innerHTML = "";
  main.append(h("h2", {}, `${d.name} (KERNEL ${section})`), h("p", { class: "hint" }, `Saved to mod/text/kernel/${String(section).padStart(2, "0")}-${d.name}.txt`));
  const tbody = h("tbody");
  for (const r of d.rows) {
    if (!r.original && r.mod === null) continue;
    const input = h("input", { value: r.mod ?? "", placeholder: r.original, disabled: !META.editable, style: "width:100%" });
    tbody.append(h("tr", {}, h("td", { class: "n" }, r.index), h("td", {}, r.original), h("td", {}, input),
      META.editable ? h("td", {}, h("button", { onclick: async () => {
        await api(`/api/kernel/${section}/${r.index}`, { method: "PUT", body: { text: input.value === "" ? null : input.value } }); toast("saved");
      } }, "Save")) : null));
  }
  main.append(h("table", { class: "grid" }, h("thead", {}, h("tr", {}, h("th", {}, "#"), h("th", {}, "original"), h("th", {}, "mod"), h("th", {}))), tbody));
}

// ---------------------------------------------------------------- images
let IMAGES = [];
async function loadImages() { if (!IMAGES.length) IMAGES = await api("/api/images"); renderImageList(); }
$("#image-filter").oninput = renderImageList;
function renderImageList() {
  const q = $("#image-filter").value.trim().toUpperCase();
  const ul = $("#image-list"); ul.innerHTML = "";
  for (const d of IMAGES.filter((d) => !q || d.path.toUpperCase().includes(q)).slice(0, 600))
    ul.append(h("li", { onclick: () => openImages(d) }, h("span", {}, d.path, d.replaced.length ? h("span", { class: "dot" }, " ●") : null), h("span", { class: "n" }, d.images.length)));
}
function openImages(d) {
  history.replaceState(null, "", "#images/" + d.path);
  const main = $("#image-main"); main.innerHTML = "";
  main.append(h("h2", {}, d.path), h("p", { class: "hint" }, "Replacements live in mod/graphics/tim/" + d.path + "/ under the same name. Ship one palette version per TIM."));
  const grid = h("div", { class: "gallery" });
  for (const name of d.images) {
    const replaced = d.replaced.includes(name);
    const file = h("input", { type: "file", accept: "image/png", hidden: true, onchange: async (e) => {
      const f = e.target.files[0]; if (!f) return;
      const r = await fetch(`/api/images/${d.path}/${name}`, { method: "PUT", body: f });
      if (!r.ok) return toast(await r.text());
      toast("saved"); IMAGES = []; await loadImages(); openImages(IMAGES.find((x) => x.path === d.path));
    } });
    grid.append(h("div", { class: "tile" },
      h("div", { class: "name" }, name),
      h("img", { src: `/files/assets/common/images/${d.path}/${name}`, loading: "lazy", alt: "original" }),
      replaced ? h("img", { src: `/files/mod/${d.path}/${name}?t=${Date.now()}`, alt: "replacement" }) : null,
      h("div", { class: "actions" },
        h("a", { href: `/files/assets/common/images/${d.path}/${name}`, download: name }, h("button", {}, "Download")),
        META.editable ? h("button", { onclick: () => file.click() }, replaced ? "Replace again" : "Upload replacement") : null, file,
        replaced ? h("span", { class: "chip mod" }, "replaced") : null)));
  }
  main.append(grid);
}

// ---------------------------------------------------------------- maps
async function loadFieldList() {
  if (!MAPS.length) MAPS = await api("/api/maps");
  const q = $("#field-filter").value.trim().toUpperCase();
  const ul = $("#field-list"); ul.innerHTML = "";
  for (const m of MAPS.filter((m) => !q || m.name.includes(q)).slice(0, 400)) ul.append(h("li", { onclick: () => openField(m.name) }, h("span", {}, m.name)));
}
$("#field-filter").oninput = loadFieldList;
async function openField(name) {
  history.replaceState(null, "", "#maps/" + name);
  const info = await api("/api/fields/" + name);
  const main = $("#field-main"); main.innerHTML = "";
  main.append(h("h2", {}, `${name}  #${info.field_id ?? "?"} `, playLink({ scene: "warp:" + name }, "▶ Play this map")),
    h("p", { class: "hint" }, `${info.strings} strings · ${info.walkmesh_triangles} walkmesh triangles · loads at ${info.load_address}`),
    h("h3", {}, "Entities"), h("p", { class: "mono" }, info.entities.join(" · ")),
    h("h3", {}, "Warp entry points"),
    info.entry_points.length ? h("table", { class: "grid" }, h("tbody", {}, info.entry_points.map((e, i) =>
      h("tr", {}, h("td", {}, `warp:${info.field_id}:${i}`), h("td", { class: "mono" }, `x ${e.x} y ${e.y} tri ${e.triangle} dir ${e.direction}`), h("td", {}, e.kind && e.kind !== "mapjump" ? `${e.kind}${e.source ? " from " + e.source : ""}` : `from ${e.source}`),
        h("td", {}, playLink({ scene: `warp:${info.field_id}:${i}` }, "▶")))))) : h("p", { class: "hint" }, "none known"),
    h("h3", {}, "Background tiles (raw VRAM view)"),
    h("img", { class: "vram", src: `/files/assets/common/fields/${name}/background-vram-8bpp.png`, alt: "" }),
    h("p", {}, h("button", { onclick: () => { $$("#tabs button").find((b) => b.dataset.tab === "dialog").click(); openMap(name); } }, "Open its dialog")));
}

// ---------------------------------------------------------------- builds
async function loadBuilds() {
  const rows = await api("/api/builds");
  const main = $("#builds-main"); main.innerHTML = "";
  main.append(h("h2", {}, "Builds"), h("p", { class: "hint" }, "out/<branch>/: newest manifests from make build1 / make build."));
  main.append(h("table", { class: "grid" }, h("thead", {}, h("tr", {}, ["", "image", "built", "commit", "variant", "files", "moved", "tight"].map((t) => h("th", {}, t)))),
    h("tbody", {}, rows.reverse().map((b) => h("tr", {}, h("td", {}, playLink({ build: b.file.includes("/") ? b.file.slice(0, b.file.lastIndexOf("/")) : "out", disc: (b.file.match(/disc(\d)/) || [0, 1])[1] }, "▶", "Play this build")),
      h("td", { class: "mono" }, b.file), h("td", {}, (b.built || "").replace("T", " ")), h("td", { class: "mono" }, b.commit),
      h("td", {}, b.variant), h("td", {}, b.changes), h("td", { class: "mono" }, b.moved.join(" ")), h("td", { class: "mono warn" }, b.tight.join(" ")))))));
}

// ---------------------------------------------------------------- movies
let MOVIES = [];
async function loadMovies() {
  MOVIES = await api("/api/movies");
  renderMovieList();
}
function renderMovieList() {
  const q = $("#movie-filter").value.trim().toUpperCase();
  const ul = $("#movie-list"); ul.innerHTML = "";
  if (!MOVIES.length) ul.append(h("li", {}, "none yet: run fs7 movie extract"));
  if (!q || "CAST".includes(q)) ul.append(h("li", { onclick: () => openMovie("_CAST"), "data-name": "_CAST" },
    h("span", {}, "★ cine cast"), h("span", { class: "n" }, "who is in which cut")));
  for (const m of MOVIES.filter((m) => !q || m.name.includes(q))) {
    const status = m.spec ? " ●" : m.generated ? " ◐" : "";
    ul.append(h("li", { onclick: () => openMovie(m.name), "data-name": m.name },
      h("span", {}, m.name, status ? h("span", { class: "dot" }, status) : null),
      h("span", { class: "n" }, m.seconds.toFixed(1) + "s" + (m.sound ? "" : " loop") + (m.camera ? " cam" : ""))));
  }
}
$("#movie-filter").oninput = renderMovieList;
async function openCast() {
  // the movie cast as every movie shows it (docs/FMV.md "Consistency and rework"): each character's canonical
  // definition, its turntable, its check sheet, and every cut that shows it with that cut's status
  const main = $("#movie-main"); main.innerHTML = "";
  const cast = await api("/api/cine/cast");
  main.append(h("h2", {}, "the movie cast"), h("p", { class: "hint" }, "One canonical definition per character: mod/movies/cast/<name>.cine.json (its \"movie\" section: height and look) and the rigged model. Every movie shows it through c.actor / gang.cast; a cut that changes it says why (overrides). Turntables: fs7 cine castsheet; who uses what: fs7 cine uses <name>."));
  for (const p of cast) {
    const sec = h("div", { class: "cine" }, h("h3", {}, p.name + " (" + (p.height ? p.height + " m" : "no canonical height") + "; heads " + p.heads.join(", ") + ")"));
    if (p.look.length) sec.append(h("p", { class: "hint" }, "look: " + p.look.join("; ")));
    sec.append(h("div", { class: "gallery" },
      p.turn ? h("div", { class: "tile wide" }, h("a", { href: "/files/cast/" + p.turn, target: "_blank" }, h("img", { src: "/files/cast/" + p.turn, loading: "lazy" })), h("div", { class: "name" }, "as every movie shows it")) : h("div", { class: "name hint" }, "no turntable yet: fs7 cine castsheet " + p.name),
      p.sheet ? h("div", { class: "tile wide" }, h("a", { href: "/files/cast/" + p.sheet, target: "_blank" }, h("img", { src: "/files/cast/" + p.sheet, loading: "lazy" })), h("div", { class: "name" }, "rig check sheet")) : null));
    const stale = p.uses.filter((u) => u.stale).length;
    sec.append(h("h4", {}, p.uses.length + " cuts show " + p.name + (stale ? ", " + stale + " stale" : "")),
      h("table", { class: "grid" }, p.uses.map((u) => h("tr", {},
        h("td", {}, h("a", { href: "#movies/" + u.movie }, u.movie)), h("td", {}, u.cut), h("td", {}, u.heads),
        h("td", {}, Object.keys(u.overrides || {}).length ? "overrides: " + Object.entries(u.overrides).map(([k, v]) => k + (v ? " (" + v + ")" : " (no why)")).join(", ") : ""),
        h("td", {}, h("span", { class: "chip" + (u.stale ? "" : " mod") }, u.state))))));
    main.append(sec);
  }
}
async function openMovie(name) {
  if (name === "_CAST") { history.replaceState(null, "", "#movies/_cast"); $$("#movie-list li").forEach((li) => li.classList.toggle("on", li.dataset.name === name)); return openCast(); }
  history.replaceState(null, "", "#movies/" + name);
  $$("#movie-list li").forEach((li) => li.classList.toggle("on", li.dataset.name === name));
  const m = await api("/api/movies/" + name);
  const main = $("#movie-main"); main.innerHTML = "";
  const video = (src) => h("video", { src, controls: true, preload: "metadata", class: "movie", playsinline: true });
  const ranges = (m.camera_ranges || []).map(([a, b]) => a === b ? String(a) : a + "–" + b).join(", ");
  main.append(h("h2", {}, m.name, " ", playLink({ scene: "movie:" + m.name }, "▶ Play in game", "A few seconds before a field plays it, on this branch's build (fs7.moviescene)")),
    h("p", { class: "hint" }, m.frames + " frames, " + m.seconds + "s at " + m.fps + " fps, " + m.width + "×" + m.height +
      "; discs " + (m.discs || []).join(", ") + "; ",
      m.audio ? "sound " + m.audio.rate + " Hz " + (m.audio.channels === 2 ? "stereo" : "mono") : "silent field loop",
      m.camera ? "; camera data on frames " + ranges + " (the field draws 3D models over these)" : ""));
  const players = h("div", { class: "cols2" });
  if (m.encoded) players.append(h("div", {}, h("h3", {}, "In-game movie"), video("/files/encoded/" + name + ".mp4")));
  players.append(h("div", {}, h("h3", {}, "FFVII original"), video("/files/movies/" + name + "/" + name + ".mp4")));
  main.append(players);
  if (m.cine) {
    // the movie re-made in Blender with the rigged movie cast (docs/FMV.md "Cine")
    const c = m.cine, pad = (n) => String(n).padStart(2, "0");
    const sec = h("div", { class: "cine" }, h("h3", {}, "cine: re-made in Blender with the movie cast"));
    if (c.error) sec.append(h("p", { class: "hint" }, c.error));
    if (c.assembly) sec.append(h("p", { class: "hint" }, "the assembled movie is behind: " + c.assembly + " (fs7 cine rebuild " + name + " --stale)"));
    if (c.review) sec.append(h("div", {}, h("p", { class: "hint" }, "the whole movie, the cuts laid over FF7's frames, with FF7's sound (fs7 cine assemble " + name + ")"), video("/files/movies/" + c.review)));
    else sec.append(h("p", { class: "hint" }, "not assembled yet: fs7 cine render " + name + ", then fs7 cine assemble " + name));
    if ((c.clips || []).length) sec.append(h("h4", {}, "review clips ($FS7_WORK/movies/" + name + "/review/)"), h("div", { class: "gallery" }, c.clips.map((f) => h("div", { class: "tile wide" },
      /\.mp4$/i.test(f) ? video("/files/movies/" + f) : h("a", { href: "/files/movies/" + f, target: "_blank" }, h("img", { src: "/files/movies/" + f, loading: "lazy" })),
      h("div", { class: "name" }, f.split("/").pop())))));
    if (c.shots.length) sec.append(h("h4", {}, "FF7 next to the cine cut, shot by shot"), h("div", { class: "gallery" }, c.shots.map((n) => h("div", { class: "tile wide" },
      video("/files/movies/" + name + "/gen/shot" + pad(n) + "/compare-cine.mp4"), h("div", { class: "name" }, "shot " + n)))));
    sec.append(h("h4", {}, c.cuts.length + " cuts (mod/movies/cine/" + name + "/)"), h("div", { class: "gallery" }, c.cuts.map((k) => h("div", { class: "tile wide" },
      k.video ? video("/files/movies/" + k.video) : null,
      k.sheet ? h("a", { href: "/files/movies/" + k.sheet, target: "_blank" }, h("img", { src: "/files/movies/" + k.sheet, loading: "lazy" })) : null,
      h("div", { class: "name" }, k.name + ": shot " + k.shot + ", frames " + k.first + "–" + k.last + " ", h("span", { class: "chip" + (k.stale ? "" : " mod") }, k.state)),
      k.note ? h("div", { class: "name hint" }, k.note) : null,
      ...(k.notes || []).map((n) => h("div", { class: "name" }, h("span", { class: "chip" + (n.state === "to review" ? " mod" : "") }, "note " + n.id + ": " + n.state),
        " " + (n.frames ? "f" + n.frames[0] + "–" + n.frames[1] + " " : "") + n.text + (n.who ? " (" + n.who + ")" : ""),
        n.inbox && n.state === "to review" ? h("button", { onclick: async () => { await api(`/api/movies/${name}/cine/note`, { method: "POST", body: { done: [n.id] } }); route(decodeURIComponent(location.hash.slice(1))); } }, "reviewed") : null)),
      cineNoteForm(name, k)))));
    if (c.clean && c.clean.length) {
      // clean plates: FF7's figures taken out with FF7's own pixels from other frames (docs/FMV.md "Clean plates")
      const pct = (a, b) => b ? Math.round(100 * a / b) + "%" : "–";
      sec.append(h("h4", {}, "clean plates: the plate the cut had next to the clean one (fs7 cine clean " + name + ")"),
        h("p", { class: "hint" }, "The finished cut over the plate now and over the clean plate; then the plates bare: FF7, the plate now / the hole by where its pixels came from (green: FF7's own from another frame, yellow: a key's fill carried along, red: smudged on the frame; dimmed where our cast covers it), the clean plate; then each plate's change from frame to frame (x6, the camera's motion taken out: shimmer shows as speckle) and that per frame."),
        h("div", { class: "gallery" }, c.clean.map((k) => {
          const r = k.report, t = r && r.totals, sn = r && r.seen;
          return h("div", { class: "tile wide" },
            k.final ? video("/files/movies/" + k.final) : null,
            k.compare ? video("/files/movies/" + k.compare) : h("div", { class: "name hint" }, "not made yet: fs7 cine clean " + name + " " + k.cut),
            k.sheet ? h("a", { href: "/files/movies/" + k.sheet, target: "_blank" }, h("img", { src: "/files/movies/" + k.sheet, loading: "lazy" })) : null,
            k.temporal ? video("/files/movies/" + k.temporal) : null,
            k.preview ? h("div", {}, h("div", { class: "name hint" }, "quick look (fs7 cine plate " + name + " " + k.cut + " --preview): the masks, the cached plate, the finished frame"),
              h("a", { href: "/files/movies/" + k.preview, target: "_blank" }, h("img", { src: "/files/movies/" + k.preview, loading: "lazy" }))) : null,
            k.curve ? h("img", { src: "/files/movies/" + k.curve, loading: "lazy" }) : null,
            r && r.flicker ? h("div", { class: "name hint" }, "flicker (mean change per frame with the camera's motion taken out, 0-255; lower is steadier): where the plates repaint, now " +
              r.flicker.inside.now + " / clean " + r.flicker.inside.clean + (r.flicker.seen.now != null ? "; seen past the cast, now " + r.flicker.seen.now + " / clean " + r.flicker.seen.clean : "") +
              "; FF7's own untouched pixels " + r.flicker.outside.clean) : null,
            h("div", { class: "name" }, k.cut + ", frames " + k.first + "–" + k.last + " ",
              h("span", { class: "chip" + (k.uses ? " mod" : "") }, k.uses ? "the cut uses it" : "trial: the cut keeps its plate")),
            t ? h("div", { class: "name hint" }, "hole " + pct(t.real, t.hole) + " FF7's pixels from other frames, " + pct(t.key, t.hole) + " carried fill, " +
              pct(t.smudge, t.hole) + " smudged" + (sn ? "; " + pct(sn.seen, sn.hole) + " of it seen past the cast, of that " + pct(sn.seen_real, sn.seen) + " FF7's own" : "") +
              "; " + r.clean_seconds + " s" + (r.sam_seconds ? " + SAM 2 " + r.sam_seconds + " s" : "")) : null,
            k.note ? h("div", { class: "name hint" }, k.note) : null);
        })));
    }
    if (c.cast.length) sec.append(h("h4", {}, "the movie cast (rigged models: fs7 cine rig)"), h("div", { class: "gallery" }, c.cast.map((p) => h("div", { class: "tile wide" },
      p.sheet ? h("a", { href: "/files/cast/" + p.sheet, target: "_blank" }, h("img", { src: "/files/cast/" + p.sheet, loading: "lazy" })) : h("div", { class: "name hint" }, "no check sheet yet"),
      h("div", { class: "name" }, p.name)))));
    main.append(sec);
  }
  const genNote = m.prepped ? m.generated + "/" + m.prepped + " shots generated in gen/." : "Run fs7 movie prep " + name + " to cut it into shots for a video model.";
  main.append(h("h3", {}, "replacement"), m.spec ? h("pre", { class: "row" }, m.spec)
    : h("p", { class: "hint" }, "No mod/movies/" + name + ".toml yet. " + genNote));
  main.append(h("h3", {}, m.shots.length + " shots"), h("div", { class: "gallery" }, m.shots.map((s) => h("div", { class: "tile" },
    h("img", { src: "/files/movies/" + name + "/shots/" + String(s.first).padStart(4, "0") + ".png", loading: "lazy" }),
    h("div", { class: "name" }, "shot " + s.shot + ": frames " + s.first + "–" + s.last + " (" + s.seconds + "s) ",
      s.camera_frames ? h("span", { class: "chip" }, "camera " + s.camera_frames) : null,
      s.generated ? h("span", { class: "chip mod" }, "generated") : null),
    s.generated ? video("/files/movies/" + name + "/gen/shot" + String(s.shot).padStart(2, "0") + "/out.mp4") : null,
    s.gen ? h("div", { class: "name hint" }, s.gen) : null,
    s.prompt ? h("div", { class: "name" }, s.prompt) : null))));
}

// ---------------------------------------------------------------- boot
window.addEventListener("DOMContentLoaded", async () => {
  META = await api("/api/meta");
  window.FS7meta = META;
  $("#mode").innerHTML = "";
  $("#mode").append(META.editable ? h("span", { class: "edit" }, `editing mod/ on ${META.branch}`) : h("span", { class: "ro" }, `read-only (${META.branch}); start a task to edit`));
  await route(decodeURIComponent(location.hash.slice(1)) || "review");
  loadMaps();
}, { once: true });

window.addEventListener("hashchange", () => route(decodeURIComponent(location.hash.slice(1))));

// deep links: #cameos/shiva  #snaps/jerry-1-1  #combat/324  #combat/scenario/NAME  #combat/run/ID  #music/CUE  #dialog/MAP  #battle/enemies/22  #text/19  #images/MENU/CLOUD.TIM  #maps/MAP  #movies/NAME  #builds
// #models/battle/CLOUD[@snapshot]  #review  #review/<asset id>
async function route(hash) {
  const [tab, ...rest] = hash.split("/");
  const btn = $$("#tabs button").find((b) => b.dataset.tab === tab);
  if (!btn) return;
  if (tab === "models" || tab === "review") {
    $$("#tabs button").forEach((x) => x.classList.toggle("on", x === btn));
    $$("main > section").forEach((p) => p.hidden = p.dataset.panel !== tab);
    const m = await window.FS7ready;
    return tab === "models" ? m.models.show(rest.join("/")) : m.review.show(rest.join("/"));
  }
  if (tab === "design" || tab === "ideas" || tab === "cameos" || tab === "trailer") {
    $$("#tabs button").forEach((x) => x.classList.toggle("on", x === btn));
    $$("main > section").forEach((p) => p.hidden = p.dataset.panel !== tab);
    if (tab === "cameos") return window.FS7cameos.show(rest[0]);
    if (tab === "trailer") return window.FS7trailer.show(rest[0]);
    return tab === "design" ? window.FS7design.show(rest.join("/")) : window.FS7ideas.show(rest.join("/"));
  }
  btn.click();
  if (tab === "dialog" && rest[0]) await openMap(rest[0].toUpperCase());
  if (tab === "battle" && rest[0]) {
    const kindBtn = $$("#battle-kind button").find((b) => b.dataset.kind === rest[0]);
    if (kindBtn) { battleKind = rest[0]; $$("#battle-kind button").forEach((x) => x.classList.toggle("on", x === kindBtn)); }
    await loadBattleList();
    const item = BATTLE.find((x) => String(x.id) === rest[1] || hex(x.id) === rest[1]);
    if (item) await openBattle(item);
  }
  if (tab === "text" && rest[0]) await openKernel(Number(rest[0]));
  if (tab === "images" && rest.length) {
    await loadImages();
    const d = IMAGES.find((x) => x.path === rest.join("/"));
    if (d) openImages(d);
  }
  if (tab === "maps" && rest[0]) await openField(rest[0].toUpperCase());
  if (tab === "movies" && rest[0]) await openMovie(rest[0].toUpperCase());
  if (tab === "music" && rest[0]) await window.FS7music.open(rest[0]);
  if (tab === "combat" && rest[0]) await window.FS7combat.open(rest);
  if (tab === "snaps" && rest[0]) await window.FS7snaps.open(rest[0]);
}
