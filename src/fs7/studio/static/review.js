// FS7 studio: the art review board. Every in-scope asset (characters, bosses, summons, movies per shot,
// portraits, UI, concept sheets) as a pipeline of stages (concept, template, WIP, final, in game; a movie
// shot: storyboard, keyframe, layout, encoded, in game), each with FF7's original next to the current
// version, its own status tied to a content hash, and threaded notes. Pictures are rendered on the server;
// a model the server can't render falls back to the browser (three.js). Phone first: cards, a bottom sheet.
// Music cues (T103: reference, score, render, in game) carry audio: spectrogram strips that play on a tap.
// Concept candidates (T116): the concept stage holds a gallery per brief (rounds newest first), a full-size
// viewer next to FF7's template, the references or another candidate, pick / reject / notes per candidate;
// #review/concepts is the summary of every brief (status, spend); #review/queue steps through the briefs waiting (queue.js).
import * as models from "./models.js";
import * as queue from "./queue.js";
import * as spells from "./spells.js";

const $ = (s, el = document) => el.querySelector(s);
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v; else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) el.append(kid.nodeType ? kid : String(kid));
  return el;
};
let toastTimer;
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 3500); }
const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } } };

const GROUP_NAMES = { all: "All", characters: "Characters", bosses: "Bosses", summons: "Summons", movies: "Movies", portraits: "Portraits", ui: "UI", music: "Music" };
const KIND_NAMES = { "field-model": "field model", "battle-model": "battle model", summon: "summon", movie: "movie", shot: "movie shot", portrait: "portrait", image: "image", concept: "concept sheets", cue: "music cue", revoice: "re-voiced FF7 song" };
const R = { data: null, group: store.get("fs7.rv.group") || "all", statuses: new Set(JSON.parse(store.get("fs7.rv.st") || "[]")),
  priority: "", chapter: "", kind: "", stage: "", q: "", open: new Set(JSON.parse(store.get("fs7.rv.open") || "[]")), current: null, sheetStage: null,
  view: "board", concepts: null, cstat: new Set(JSON.parse(store.get("fs7.rv.cstat") || "[]")), cmp: store.get("fs7.rv.cmp") || "" };

function who() { return R.data?.meta.who || $("#rv-who").value.trim(); }
const when = (iso) => iso ? iso.slice(0, 16).replace("T", " ") : "";
const stageOf = (a, s) => a.stages.find((x) => x.stage === s);

async function load(fresh = false) {
  const r = await fetch("/api/review/board" + (fresh ? "?fresh=1" : ""));
  if (!r.ok) { $("#rv-list").textContent = await r.text(); return; }
  R.data = await r.json();
  renderFilters();
  render();
  watchTakes();
}

// -- music: in-game takes are recorded in the background (one emulator at a time); poll until they land
let takeTimer = null;
function watchTakes() {
  const busy = (R.data?.assets || []).some((a) => ["queued", "running"].includes(a.recording?.state));
  clearTimeout(takeTimer);
  if (!busy) return;
  takeTimer = setTimeout(async () => {
    try {
      const st = await (await fetch("/api/review/music/status")).json();
      const was = (R.data.assets || []).filter((a) => ["queued", "running"].includes(a.recording?.state)).length;
      if (st.active < was) { await load(true); if (R.current && R.current.startsWith("music/")) openSheet(R.current, R.sheetStage?.stage); return; }
    } catch { /* the studio restarted: try again */ }
    watchTakes();
  }, 5000);
}

// -- filters -------------------------------------------------------------------------------------
function statusesOf(a) { return R.stage ? (stageOf(a, R.stage) ? [stageOf(a, R.stage).status] : []) : a.statuses; }
function staleOf(a) { return R.stage ? !!stageOf(a, R.stage)?.stale : a.stages.some((s) => s.stale); }

function renderFilters() {
  const d = R.data, meta = d.meta;
  const cov = d.coverage.groups;
  const sc = d.coverage.stages || {};
  $("#rv-cover").innerHTML = "";
  $("#rv-cover").append(...meta.groups.filter((g) => cov[g]).map((g) => {
    const c = cov[g];
    return h("span", { class: "cov", title: `${c.original} of ${c.total} still FF7's original` },
      h("b", {}, GROUP_NAMES[g]), ` ${c.changed}/${c.total} changed`, c.approved ? ` · ${c.approved} approved` : "",
      c.partial ? h("span", { title: `replaced on some maps only: ${c.partial_ids.join(", ")}` }, ` · ${c.partial} partial`) : "");
  }), ...["concept", "template", "wip", "keyframe", "layout"].filter((s) => sc[s]).map((s) =>
    h("span", { class: "cov stagecov", title: `${sc[s].has} of ${sc[s].total} have a ${meta.stages[s].name} stage; ${sc[s].approved} approved` },
      h("b", {}, meta.stages[s].name), ` ${sc[s].has}/${sc[s].total}`)),
  ...conceptLink(d.assets),
  h("span", { class: "hint store" }, ` store ${meta.store} · ${meta.branch}`));
  const g = $("#rv-group"); g.innerHTML = "";
  for (const k of ["all", ...meta.groups]) g.append(h("button", { class: R.group === k ? "on" : "", onclick: () => { R.group = k; store.set("fs7.rv.group", k); renderFilters(); render(); } }, GROUP_NAMES[k]));
  const counts = {};
  for (const a of visible(inGroup(d.assets))) for (const s of statusesOf(a)) counts[s] = (counts[s] || 0) + 1;
  const st = $("#rv-status"); st.innerHTML = "";
  for (const s of [...meta.statuses, ...(R.stage ? ["none"] : [])]) st.append(h("button", { class: `st st-${s}` + (R.statuses.has(s) ? " on" : ""), onclick: () => {
    R.statuses.has(s) ? R.statuses.delete(s) : R.statuses.add(s); store.set("fs7.rv.st", JSON.stringify([...R.statuses])); renderFilters(); render();
  } }, `${meta.labels[s]} ${counts[s] || 0}`));
  const stale = visible(inGroup(d.assets)).filter(staleOf).length;
  st.append(h("button", { class: "st st-stale" + (R.statuses.has("stale") ? " on" : ""), onclick: () => {
    R.statuses.has("stale") ? R.statuses.delete("stale") : R.statuses.add("stale"); store.set("fs7.rv.st", JSON.stringify([...R.statuses])); renderFilters(); render();
  } }, `differs from reviewed ${stale}`));
  const chapters = [...new Set(d.assets.map((a) => a.chapter).filter((c) => c))].sort((a, b) => a - b);
  const cs = $("#rv-chapter");
  if (cs.options.length <= 1) for (const c of chapters) cs.append(h("option", { value: c }, `ch. ${c}`));
  const ks = $("#rv-kind");
  if (ks.options.length <= 1) for (const k of [...new Set(d.assets.map((a) => a.kind))]) ks.append(h("option", { value: k }, KIND_NAMES[k] || k));
  const ss = $("#rv-stage");
  if (ss && ss.options.length <= 1) for (const s of Object.keys(meta.stages)) ss.append(h("option", { value: s }, meta.stages[s].name));
  bulkBar();
  const w = $("#rv-who");
  if (meta.who) { w.value = meta.who; w.disabled = true; w.title = "from your tailnet login"; }
  else if (!w.value) w.value = store.get("fs7.who") || "";
}

function inGroup(assets) { return R.group === "all" ? assets : assets.filter((a) => a.group === R.group); }
// concept assets of subjects that have no sheet yet stay out of the way unless asked for
function visible(assets) { return assets.filter((a) => !a.empty || R.kind === "concept" || R.stage === "concept" || R.q); }

function filtered() {
  const q = R.q.toLowerCase();
  return visible(inGroup(R.data.assets)).filter((a) =>
    (!R.statuses.size || statusesOf(a).some((s) => R.statuses.has(s)) || (R.statuses.has("stale") && staleOf(a))) &&
    (!R.priority || a.priority === R.priority) && (!R.chapter || String(a.chapter) === R.chapter) &&
    (!R.kind || a.kind === R.kind) && (!R.stage || stageOf(a, R.stage)) &&
    (!q || a.id.toLowerCase().includes(q) || a.title.toLowerCase().includes(q) || a.subject_title.toLowerCase().includes(q)));
}

// -- pictures ------------------------------------------------------------------------------------
// big: the detail sheet (native audio controls under a spectrogram); else a card (tap the strip to play)
function thumbEl(t, label, empty = "—", big = false) {
  const fig = h("figure", {});
  label = t?.label || label;
  if (!t || t.text) { fig.append(h("div", { class: "ph" }, t ? t.text : empty), h("figcaption", {}, label)); return fig; }
  const img = h("img", { loading: "lazy", alt: "", src: t.img });
  img.addEventListener("error", () => fallback(img, t), { once: true });
  if (!t.audio) { fig.append(img, h("figcaption", {}, label)); return fig; }
  fig.append(h("div", { class: "strip" }, img, h("div", { class: "playhead" })), h("figcaption", {}, label));
  {
    fig.classList.add("aud");
    if (big) {
      const a = h("audio", { controls: true, preload: "none", src: t.audio });
      a.addEventListener("play", () => { stopCard(); for (const o of document.querySelectorAll("#rv-sheet audio")) if (o !== a) o.pause(); });
      a.addEventListener("timeupdate", () => { if (a.duration) fig.style.setProperty("--pos", `${(100 * a.currentTime / a.duration).toFixed(2)}%`); });
      fig.insertBefore(a, fig.lastChild);
    } else {
      fig.firstChild.append(h("span", { class: "play", "aria-hidden": "true" }));
      fig.title = `play: ${label}`;
      fig.addEventListener("click", (e) => { e.stopPropagation(); playIn(fig, t.audio); });
    }
  }
  return fig;
}

// one player for every card: a tap plays that strip (another tap pauses), the playhead follows
const player = new Audio();
player.preload = "none";
let playing = null;
function playIn(fig, src) {
  if (playing && playing.fig === fig) { player.paused ? player.play() : player.pause(); return; }
  stopCard();
  for (const o of document.querySelectorAll("#rv-sheet audio")) o.pause();
  playing = { fig };
  player.src = src;
  fig.classList.add("playing");
  player.play().catch((e) => { toast(`can't play: ${e.message}`); stopCard(); });
}
function stopCard() {
  if (playing) { playing.fig.classList.remove("playing"); playing.fig.style.removeProperty("--pos"); }
  playing = null; player.pause();
}
function follow() {
  if (!playing || player.paused) return;
  if (player.duration) playing.fig.style.setProperty("--pos", `${(100 * player.currentTime / player.duration).toFixed(2)}%`);
  requestAnimationFrame(follow);
}
player.addEventListener("play", () => { playing?.fig.classList.add("playing"); requestAnimationFrame(follow); });
player.addEventListener("pause", () => playing?.fig.classList.remove("playing"));
player.addEventListener("ended", stopCard);

// a server render failed: render a model in the browser instead (T080's renderer), else say so
function fallback(img, t) {
  if (t.model) { img.dataset.render = JSON.stringify(t); img.classList.add("rendering"); io.observe(img); return; }
  img.replaceWith(h("div", { class: "ph err", title: "the server could not render this; fs7 review verify says why" }, "no picture"));
}
const io = new IntersectionObserver((entries) => {
  for (const e of entries) if (e.isIntersecting) { io.unobserve(e.target); renderInto(e.target); }
}, { rootMargin: "200px" });
async function renderInto(img) {
  const t = JSON.parse(img.dataset.render);
  try {
    const blob = await models.renderThumb(t.model);
    if (!blob) { img.replaceWith(h("div", { class: "ph" }, "nothing drawn")); return; }
    img.src = URL.createObjectURL(blob);
    fetch(`/api/review/thumbs/${t.key}.png`, { method: "PUT", body: blob }).catch(() => {});
  } catch (e) { img.replaceWith(h("div", { class: "ph err" }, "no render")); }
  img.classList.remove("rendering");
}

// -- cards ---------------------------------------------------------------------------------------
function pipeEl(a, onPick) {
  return h("div", { class: "pipe" }, a.stages.map((s) => h("span", {
    class: `pst st-${s.status}` + (s.has || s.events || (s.main && s.status !== "original") ? " on" : "") + (s.stale ? " stale" : "") + (s.stage === a.active ? " act" : ""),
    title: `${s.name}: ${s.label}${s.stale ? " (" + s.stale + ")" : ""}`,
    onclick: onPick ? (e) => { e.stopPropagation(); onPick(s.stage); } : null }, s.short)));
}

function musicFigs(a) {
  const take = a.ingame[0];
  const rec = a.recording?.state ? a.recording : null;
  const ig = take ? thumbEl(take, take.current ? "in game" : "in game (older version)")
    : h("figure", {}, h("div", { class: "ph" + (rec?.state === "failed" ? " err" : "") }, rec ? (rec.state === "failed" ? `not recorded: ${rec.error}` : rec.state === "skipped" ? "too big for the driver recorder: live takes only" : `recording in game… (${rec.state})`) : "not recorded in game"), h("figcaption", {}, "in game"));
  ig.classList.add("ig");
  const ff7 = a.view.music.song != null ? thumbEl(a.thumbs.original, "FF7") : null;     // a new cue: nothing of FF7's to hear
  return [ff7, thumbEl(a.thumbs.current, "now", "—"), ig];
}

function card(a) {
  const shot = a.ingame[0];
  const act = stageOf(a, a.active);
  const meta = R.data.meta;
  if (a.pipe === "music" || a.pipe === "revoice") {
    const m = a.view.music;
    return h("div", { class: `card music st-${act.status}` + (a.stale ? " stale" : "") + (R.sel?.has(a.id) ? " sel" : ""), "data-id": a.id, onclick: (e) => R.sel ? toggleSel(a.id, e.currentTarget) : openSheet(a.id) },
      h("div", { class: "ctitle" }, a.title),
      h("div", { class: "thumbs" }, ...musicFigs(a)),
      pipeEl(a, (s) => openSheet(a.id, s)),
      h("div", { class: "cmeta" }, h("span", { class: `pill st-${act.status}` }, `${meta.stages[a.active].name}: ${act.label}`),
        a.stale ? h("span", { class: "pill st-stale", title: a.stale }, a.elsewhere ? `on ${a.elsewhere}` : "changed since") : null,
        m.revoice ? h("span", {}, `song ${m.song}`) : h("span", {}, `${m.seconds ?? "?"} s`), m.placements.length ? h("span", {}, `${m.placements.length} place${m.placements.length > 1 ? "s" : ""}`) : null,
        a.notes ? h("span", {}, `${a.notes} note${a.notes > 1 ? "s" : ""}`) : null));
  }
  const curLabel = a.thumbs.shows === "snapshot" ? "submitted" : a.thumbs.stage && !stageOf(a, a.thumbs.stage).main ? meta.stages[a.thumbs.stage].name : "now";
  const cands = a.kind === "concept" ? stageOf(a, "concept").info.cands : null;
  const figs = a.kind === "concept"
    ? [thumbEl(a.thumbs.current, a.sources.length > 1 ? `${a.sources.length} sheets` : a.sources.length || !cands?.n ? "sheet" : `${cands.n} candidate${cands.n > 1 ? "s" : ""}`, `no sheet yet (${(stageOf(a, "concept").info.ca || []).join(", ")})`)]
    : [thumbEl(a.thumbs.original, "FF7"), thumbEl(a.thumbs.current, curLabel, "= FF7")];
  const check = a.check ? h("span", { class: `pill chk chk-${a.check.status}`, title: a.check.summary || "" }, `anim ${a.check.status}`) : null;
  return h("div", { class: `card st-${act.status}` + (a.stale ? " stale" : "") + (R.sel?.has(a.id) ? " sel" : ""), "data-id": a.id, onclick: (e) => R.sel ? toggleSel(a.id, e.currentTarget) : openSheet(a.id) },
    h("div", { class: "thumbs" }, ...figs,
      shot ? h("figure", { class: "ig" }, h("img", { src: shot.img, loading: "lazy", alt: "in game" }), h("figcaption", {}, "in game")) : null),
    h("div", { class: "ctitle" }, a.title),
    a.kind === "concept" ? null : pipeEl(a, (s) => openSheet(a.id, s)),
    h("div", { class: "cmeta" }, h("span", { class: `pill st-${act.status}` }, a.kind === "concept" ? act.label : `${meta.stages[a.active].name}: ${act.label}`),
      a.stale ? h("span", { class: "pill st-stale", title: a.stale }, a.elsewhere ? `on ${a.elsewhere}` : "changed since") : null,
      check, h("span", {}, a.priority), a.notes ? h("span", {}, `${a.notes} note${a.notes > 1 ? "s" : ""}`) : null,
      a.instances?.replaced ? h("span", { class: `pill ${a.partial ? "st-changes" : "st-wip"}`, title: a.partial ? `still FF7's: ${a.instances.missing.join(" ")}` : "every copy replaced" }, `${a.instances.replaced}/${a.instances.total} copies`) : null,
      cands?.open ? h("span", { class: "pill st-ready" }, `${cands.open} to review`) : null,
      cands?.unexported?.length ? h("span", { class: "pill st-wip", title: cands.unexported.join(", ") }, "picked, not exported") : null));
}

function render() {
  if (R.view === "queue") return;                      // queue.js owns the list
  if (R.view === "concepts") { renderConcepts(); return; }
  const list = $("#rv-list"); list.innerHTML = "";
  const order = R.data.meta.groups;
  const rows = filtered().map((a, i) => [order.indexOf(a.group), a.kind === "concept" ? 0 : 1, i, a])
    .sort((x, y) => x[0] - y[0] || (x[3].subject === y[3].subject ? x[1] - y[1] : 0) || x[2] - y[2]).map((x) => x[3]);
  const subjects = new Map();
  for (const a of rows) {
    if (!subjects.has(a.subject)) subjects.set(a.subject, { title: a.subject_title, group: a.group, assets: [] });
    subjects.get(a.subject).assets.push(a);
  }
  // a subject's concept card goes first in its section
  for (const s of subjects.values()) s.assets.sort((x, y) => (x.kind === "concept" ? 0 : 1) - (y.kind === "concept" ? 0 : 1));
  if (!rows.length) list.append(h("p", { class: "hint" }, "Nothing matches these filters."));
  const filtering = R.statuses.size || R.q || R.priority || R.chapter || R.kind || R.stage;
  R.shown = [];
  for (const [key, s] of subjects) {
    const isMovie = s.group === "movies";
    const open = !isMovie || filtering || R.open.has(key);
    const main = isMovie && !open ? s.assets.filter((a) => a.kind === "movie") : s.assets;
    const changed = s.assets.filter((a) => a.stages.some((x) => x.has && x.stage !== "template")).length;
    const head = h("div", { class: "subj-head" }, h("h3", {}, s.title), h("span", { class: "hint" }, `${s.assets.length} · ${changed} with work`),
      isMovie && !filtering ? h("button", { class: "small", onclick: () => { open ? R.open.delete(key) : R.open.add(key); store.set("fs7.rv.open", JSON.stringify([...R.open])); render(); } },
        open ? "hide shots" : `${s.assets.length - 1} shots`) : null);
    R.shown.push(...main);
    list.append(h("section", { class: "subj" }, head, h("div", { class: "cards" }, main.map(card))));
  }
  bulkBar();
}

// -- bulk approve (T120): everything shown, or a multi-select; one approval per asset and stage ----------------
function toggleSel(id, el) { R.sel.has(id) ? R.sel.delete(id) : R.sel.add(id); el.classList.toggle("sel", R.sel.has(id)); bulkBar(); }
// the stage each card stands for: the stage filter, else the one the card shows; nothing already approved and current
function bulkItems(assets) {
  return assets.map((a) => [a, stageOf(a, R.stage || a.active)]).filter(([, st]) => st && !(st.status === "approved" && !st.stale))
    .map(([a, st]) => ({ id: a.id, stage: st.stage, hash: st.shows === "snapshot" ? st.snapshot : undefined, title: a.title, label: st.label }));
}
async function bulkApprove(assets) {
  const items = bulkItems(assets);
  if (!items.length) { toast("Nothing to approve: everything here is approved already"); return; }
  const name = who();
  if (!name) { toast("Enter your name first (top right of the board)"); $("#rv-who").focus(); return; }
  const by = {};
  for (const it of items) by[it.label] = (by[it.label] || 0) + 1;
  const list = items.slice(0, 12).map((it) => `  ${it.title} [${it.stage}]`).join("\n") + (items.length > 12 ? `\n  … and ${items.length - 12} more` : "");
  if (!confirm(`Approve ${items.length} stage${items.length > 1 ? "s" : ""} as ${name}? (${Object.entries(by).map(([k, v]) => `${v} ${k}`).join(", ")})\n${list}`)) return;
  store.set("fs7.who", name);
  const r = await fetch("/api/review/bulk", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items: items.map(({ id, stage, hash }) => ({ id, stage, hash })), who: name }) });
  if (!r.ok) { toast(await r.text()); return; }
  const d = await r.json();
  toast(`${d.events.length} approved` + (d.skipped.length ? ` · ${d.skipped.length} skipped: ${d.skipped[0]}` : ""));
  R.sel = null;
  await load(true);
}
function bulkBar() {
  if (!R.data || R.view !== "board") return;
  let bar = $("#rv-bulk");
  if (!bar) { bar = h("div", { id: "rv-bulk", class: "rv-row rv-bulk" }); $(".rv-filters").append(bar); }
  bar.innerHTML = "";
  const n = bulkItems(R.shown || []).length;
  if (R.sel) {
    const sel = (R.shown || []).filter((a) => R.sel.has(a.id));
    bar.append(h("span", { class: "hint" }, `${R.sel.size} selected: tap cards`),
      h("button", { class: "approve small", disabled: !sel.length, onclick: () => bulkApprove(sel) }, `Approve selected`),
      h("button", { class: "small", onclick: () => { R.sel = new Set(); render(); } }, "Clear"),
      h("button", { class: "small", onclick: () => { R.sel = null; render(); } }, "Done"));
  } else {
    bar.append(h("button", { class: "small", onclick: () => { R.sel = new Set(); render(); } }, "Select…"),
      h("button", { class: "small", disabled: !n, title: R.stage ? `the ${R.stage} stage of every card shown` : "the stage each card shows (pick a stage filter to choose one)",
        onclick: () => bulkApprove(R.shown || []) }, `Approve all shown (${n})`));
  }
}

// -- the detail sheet ------------------------------------------------------------------------------
function help(a, s) {
  const tpl = R.data.meta.help[`${a.pipe}:${s.stage}`] || R.data.meta.help[s.stage] || "";
  const shot = a.view.shot || {};
  return tpl.replaceAll("{id}", a.id).replaceAll("{ca}", (stageOf(a, "concept")?.info.ca || ["CA-xx"])[0])
    .replaceAll("{template}", a.template || "<kind>-<NAME>").replaceAll("{movie}", shot.movie || a.view.movie?.name || "")
    .replaceAll("{shot}", shot.shot ? String(shot.shot).padStart(2, "0") : "NN").replaceAll("{n}", shot.shot ? String(shot.shot) : "N")
    .replaceAll("{cue}", a.view.music?.cue || "<cue>").replaceAll("{revoice}", a.view.music?.revoice || "<key>");
}

// markdown: lines within a paragraph join; blank lines and list items stay
const reflow = (t) => (t || "").replace(/([^\n])\n(?!\n|\s*[-*] |\s*\d+\. )/g, "$1 ");

function mediaEl(m) {
  if (m.clips) {                     // one animation at a time, FF7's next to ours, as GIFs rendered on the server
    const sides = Object.keys(m.clips[0]).filter((k) => !["name", "frames"].includes(k));
    const figs = sides.map((who) => h("figure", { class: "big" }, h("img", { alt: who, loading: "lazy" }), h("figcaption", {}, who)));
    const pick = (i) => { const c = m.clips[i]; sides.forEach((who, k) => { figs[k].querySelector("img").src = c[who]; figs[k].querySelector("figcaption").textContent = `${who}: ${c.name} (${c.frames} frames, ${m.fps} fps)`; }); };
    const sel = h("select", { onchange: (e) => pick(+e.target.value) }, m.clips.map((c, i) => h("option", { value: i }, `${c.name} · ${c.frames} frames`)));
    pick(0);
    return h("div", { class: "clips" }, h("label", { class: "hint" }, "animation ", sel), h("div", { class: "media" }, figs));
  }
  if (m.video) return h("figure", { class: "big" }, h("video", { src: m.video, controls: true, preload: "metadata", playsinline: true }), h("figcaption", {}, m.label));
  if (m.audio) { const fig = thumbEl(m, m.label, "", true); fig.classList.add("big"); if (m.note) fig.append(h("div", { class: "hint small" }, m.note)); return fig; }
  if (m.score) return h("figure", { class: "big score" }, h("pre", { class: "scoretext" }, m.score), h("figcaption", {}, m.label));
  if (m.text) return h("p", { class: "hint" }, m.text);
  if (m.img) return h("figure", { class: "big" }, h("a", { href: m.href || m.img, target: "_blank" }, h("img", { src: m.img, alt: m.label, loading: "lazy" })), h("figcaption", {}, m.label));
  return h("p", { class: "mono small" }, m.href ? h("a", { href: m.href, download: m.download ? "" : null, target: "_blank" }, m.label) : m.label);
}

async function openSheet(id, stage = null, opts = {}) {
  R.current = id;
  history.replaceState(null, "", "#review/" + id);
  const sheet = $("#rv-sheet");
  sheet.hidden = false; sheet.innerHTML = ""; sheet.append(h("div", { class: "sheet-body" }, h("p", { class: "hint" }, "loading…")));
  const r = await fetch("/api/review/asset/" + id);
  if (!r.ok) { sheet.firstChild.textContent = await r.text(); return; }
  const a = await r.json();
  const meta = a.meta;
  const pick = stage && stageOf(a, stage) ? stage : (R.sheetStage?.id === id && stageOf(a, R.sheetStage.stage) ? R.sheetStage.stage : a.active);
  R.sheetStage = { id, stage: pick };
  history.replaceState(null, "", `#review/${id}@${pick}`);
  const st = stageOf(a, pick);
  const body = h("div", { class: "sheet-body" });
  sheet.innerHTML = ""; sheet.append(h("div", { class: "sheet-bg", onclick: closeSheet }), body);

  // the stage's pictures: FF7's next to the current (or submitted) version, then what else the stage holds
  const snap = st.shows === "snapshot" ? st.snapshot : null;
  const big = (t, label, empty) => { const fig = thumbEl(t, label, empty, true); fig.classList.add("big"); fig.querySelector(".ph")?.classList.add("big"); return fig; };
  const extra = (st.media || []).filter((m) => !m.source);
  // stages whose files are listed below show FF7's original here, then each file once
  const listed = ["concept", "wip", "template", "keyframe", "ingame", "storyboard"].includes(pick) && extra.some((m) => m.img);
  const pair = [];
  if (!["keyframe", "storyboard"].includes(pick) || !listed) {
    if (st.thumbs.original || a.kind !== "concept") pair.push(big(st.thumbs.original, "FF7 original", "—"));
    if (!listed && !st.gallery) pair.push(big(st.thumbs.current, snap ? `submitted (${snap})` : st.name, st.main && st.status === "original" ? "no change: shows FF7's original" : "nothing yet"));
  }
  const gallery = st.gallery ? galleryEl(a, st, { id, pick }) : null;
  const sources = (st.media || []).filter((m) => m.source);
  let text = null;
  if (pick === "storyboard") {
    const i = st.info;
    text = h("div", { class: "storyboard" },
      a.kind === "movie" && i.brief ? h("div", { class: "sbtext" }, reflow(i.brief)) : null,
      a.kind === "shot" ? h("div", { class: "sbtext" }, reflow(i.text) || "(no section for this shot yet)") : null,
      (i.subtitles || []).length ? h("table", { class: "subs" }, h("tr", {}, h("th", {}, "frames"), h("th", {}, "subtitle")),
        i.subtitles.map((s) => h("tr", {}, h("td", { class: "mono" }, `${s.frames[0]}–${s.frames[1]}`), h("td", {}, s.text)))) : null,
      h("p", { class: "hint mono" }, `mod/${i.file}`));
  }
  const mu = a.view.music;
  if (mu && pick === "score") {         // the score text full width, the piano rolls in the pair above
    const sc = extra.find((x) => x.score);
    if (sc) text = h("div", { class: "storyboard" }, h("pre", { class: "scoretext" }, sc.score), h("p", { class: "hint mono" }, sc.label));
  }
  const musicBox = mu ? musicPanel(a, st, pick, id) : null;
  const m = a.view.model;
  const viewer = m && m.name ? h("button", { onclick: () => { closeSheet(); location.hash = `#models/${m.kind}/${m.name}${snap ? "@" + snap : ""}`; } }, "Open in 3D viewer") : null;
  let checkBox = null;
  if (m && m.name && (pick === "final" || pick === "wip") && stageOf(a, "final").has) {
    checkBox = h("div", { class: "check" });
    const show = (res) => {
      checkBox.innerHTML = "";
      if (!res || res.status === "none") { checkBox.append(h("span", { class: "hint" }, "animation template check: not available yet (T094)")); return; }
      checkBox.append(h("div", {}, h("span", { class: `pill chk chk-${res.status}` }, `animation check: ${res.status}`), " ", res.summary || ""),
        ...(res.items || []).slice(0, 12).map((x) => h("div", { class: "small mono" }, typeof x === "string" ? x : JSON.stringify(x))),
        res.overlay ? h("a", { href: res.overlay, target: "_blank" }, h("img", { src: res.overlay, class: "tshot", alt: "ghost overlay" })) : null);
    };
    if (a.check) show(a.check);
    else checkBox.append(h("button", { class: "small", onclick: async () => { checkBox.textContent = "checking…"; show(await (await fetch("/api/review/check/" + id)).json()); } }, "Run the animation template check"));
  }

  const note = h("textarea", { rows: 3, placeholder: `Note on the ${st.name} stage (what to change, what works)…` });
  let replyTo = null;
  const replyLabel = h("span", { class: "hint" });
  const post = async (payload) => {
    const name = who();
    if (!name) { toast("Enter your name first (top right of the board)"); $("#rv-who").focus(); return; }
    store.set("fs7.who", name);
    const res = await fetch("/api/review/asset/" + id, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...payload, stage: pick, who: name }) });
    if (!res.ok) { toast(await res.text()); return; }
    toast("saved"); await load(true); openSheet(id, pick);
  };
  const reviewed = snap || st.hash;
  const status = (s) => () => post({ action: "status", status: s, text: note.value, hash: reviewed });
  const original = st.main && st.status === "original" || (!st.has && !snap);
  const actions = h("div", { class: "actions big" },
    h("button", { class: "approve", onclick: status("approved") }, original ? (st.main ? "Approve as FF7's" : `Approve: no ${st.name} needed`) : `Approve ${st.name}`),
    h("button", { class: "changes", onclick: () => note.value.trim() ? status("changes")() : (toast("Say what to change in the note"), note.focus()) }, "Request changes"),
    h("button", { onclick: () => note.value.trim() ? post({ action: "note", text: note.value, reply_to: replyTo }) : note.focus() }, "Post note"),
    h("details", { class: "more" }, h("summary", {}, "more"), h("div", { class: "actions" },
      h("button", { onclick: status("ready") }, "Mark ready for review"), h("button", { onclick: status("wip") }, "Mark WIP"))));

  const tabs = h("div", { class: "stages" }, a.stages.map((s) => h("button", {
    class: `stab st-${s.status}` + (s.stage === pick ? " on" : "") + (s.has || s.events ? " has" : ""),
    onclick: () => openSheet(id, s.stage) }, h("b", {}, s.short), ` ${s.name}`, h("span", { class: "stl" }, s.label + (s.stale ? " *" : "")))));
  const concept = pick === "concept" && st.owner !== a.id ? h("p", { class: "hint" }, `Shared by every asset of ${a.subject_title}: kept on `, h("a", { href: "#review/" + st.owner, onclick: (e) => { e.preventDefault(); openSheet(st.owner); } }, st.owner), ".") : null;

  body.append(...[
    h("div", { class: "sheet-head" }, h("div", {}, h("div", { class: "hint" }, `${a.subject_title} · ${KIND_NAMES[a.kind] || a.kind} · ${a.priority}${a.chapter ? " · ch. " + a.chapter : ""}`), h("h2", {}, a.title)),
      h("button", { class: "close", onclick: closeSheet, "aria-label": "close" }, "Close")),
    a.kind === "concept" ? null : tabs,
    h("div", { class: "cmeta" }, h("span", { class: `pill st-${st.status}` }, `${st.name}: ${st.label}`), st.by ? h("span", { class: "hint" }, `by ${st.by} ${when(st.when)}`) : null,
      st.hash && st.hash !== "original" ? h("span", { class: "hint mono" }, st.hash) : null),
    st.stale ? h("p", { class: "warn" }, st.stale + (st.reviewed ? ` (reviewed ${st.reviewed}, files here ${st.hash})` : "")) : null,
    a.note ? h("p", { class: "warn" }, a.note) : null,
    concept,
    gallery,
    text,
    listed ? h("div", { class: "media" }, pair, extra.map(mediaEl)) : pair.length ? h("div", { class: "media" }, pair) : null,
    !listed && extra.filter((x) => !x.score).length ? h("div", { class: "media" }, extra.filter((x) => !x.score).map(mediaEl)) : null,
    musicBox,
    sources.length ? h("div", {}, h("h3", {}, "Sources on the NAS"), ...sources.map(mediaEl)) : null,
    h("p", { class: "hint" }, help(a, st)),
    checkBox,
    a.view.movie ? h("p", {}, h("a", { href: `#movies/${a.view.movie.name}`, onclick: () => { $("#rv-sheet").hidden = true; } }, "Open in the Movies tab (original and encoded replacement with sound)")) : null,
    id === "newman/battle/ENEMY331" ? h("p", {}, h("a", { href: "#cameos/postage-due", onclick: () => { $("#rv-sheet").hidden = true; } }, "Review Postage Due, his Super Nova battle recording")) : null,
    viewer ? h("p", {}, viewer) : null,
    note, h("div", {}, replyLabel), actions,
    h("h3", {}, "History and notes"), threadEl(a.threads, (ev) => { replyTo = ev.id; replyLabel.textContent = `replying to ${ev.who} (${when(ev.time)}) `; replyLabel.append(h("button", { class: "small", onclick: () => { replyTo = null; replyLabel.textContent = ""; } }, "cancel")); note.focus(); }),
    h("h3", {}, "Files"), h("p", { class: "mono small" }, ...(st.main ? [...a.sources.map((s) => `mod/${s}`), ...a.work.map((s) => `$FS7_WORK/${s}`)]
      : (st.files || []).map((s) => `mod/${s}`)).flatMap((s) => [s, h("br")])),
    h("p", { class: "hint" }, `Agents: fs7 review show ${a.id}` + (st.main ? "" : `; fs7 review ready ${a.id} --stage ${pick}`))].filter(Boolean));
  if (opts.brief) document.getElementById(`brief-${opts.brief}`)?.scrollIntoView({ block: "start" });
  if (opts.viewer && st.gallery) {
    const all = galleryList(st.gallery);
    const i = all.findIndex((c) => c.id === opts.viewer);
    if (i >= 0) openViewer(all, i, { id, pick, a, gallery: st.gallery });
  }
}

// a cue's sheet: where it plays, the FF7 song it replaces or blends, the editor, in-game takes
function musicPanel(a, st, pick, id) {
  const mu = a.view.music;
  const rel = mu.what || mu.relation;
  const rows = mu.placements.map((p) => h("tr", {}, h("td", {}, p.chapter ? `ch. ${p.chapter}` : ""), h("td", { class: "mono" }, p.where),
    h("td", {}, [p.moment || p.what || "", p.resume !== undefined && p.resume !== "auto" ? ` (then song ${p.resume})` : ""].join(""))));
  const rec = async (body, what) => {
    const r = await fetch("/api/review/music/record", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) { toast(await r.text()); return; }
    toast(`${what}: queued (~7 s in the emulator)`); await load(true); openSheet(id, pick);
  };
  const r = a.recording || {};
  const recording = [r.state ? h("p", { class: r.state === "failed" ? "warn" : "hint" },
    r.state === "failed" ? `Our in-game take failed: ${r.error}` : r.state === "skipped" ? `No driver take: ${r.error}` : `Recording ours in game in the background (${r.state})…`) : null,
  r.ff7_error ? h("p", { class: "hint" }, `FF7 song ${mu.song} can't be recorded in game: ${r.ff7_error}`) : null];
  return h("div", { class: "musicbox" },
    h("p", {}, h("b", {}, rel), mu.use ? ` · ${mu.use}` : "", mu.error ? h("span", { class: "warn" }, ` ${mu.error}`) : ""),
    rows.length ? h("table", { class: "subs" }, h("tr", {}, h("th", {}, ""), h("th", {}, "where it plays"), h("th", {}, "moment")), rows) : h("p", { class: "hint" }, "not placed anywhere yet"),
    mu.revoice && mu.note ? h("p", { class: "hint" }, mu.note) : null,
    h("p", {}, mu.revoice ? h("span", { class: "hint mono" }, `mod/music/revoice.toml [${mu.revoice}]`)
      : h("a", { href: `#music/${mu.cue}`, class: "button", onclick: () => { $("#rv-sheet").hidden = true; } }, "Open in the Music tab editor"),
      " ", pick === "ingame" ? h("button", { class: "small", onclick: () => rec(mu.revoice ? { revoice: mu.revoice } : { cue: mu.cue }, "our take") }, "Record ours in game again") : null,
      " ", pick === "ingame" && mu.song != null ? h("button", { class: "small", onclick: () => rec({ song: mu.song }, `FF7 song ${mu.song}`) }, `Record FF7 song ${mu.song} again`) : null),
    recording);
}

// -- concept candidates (T116) ---------------------------------------------------------------------
const slug = (t) => String(t || "").toLowerCase().replace(/[^a-z0-9]+/g, "-");
const money = (x) => x == null ? "" : `$${Number(x).toFixed(2)}`;
function spend(x) {
  const parts = [];
  if (x.cost != null) parts.push(money(x.cost));
  if (x.uncosted) parts.push(`${x.uncosted} image${x.uncosted > 1 ? "s" : ""} without a cost`);
  return parts.join(" + ");
}
const short = (c) => c.id.startsWith(c.brief + "-") ? c.id.slice(c.brief.length + 1) : c.id;
const galleryList = (gal) => gal.flatMap((g) => g.rounds.flatMap((r) => r.candidates));

// the board's way into the summary: briefs waiting for a look, picks waiting for an export
function conceptLink(assets) {
  let waiting = 0, unexported = 0;
  for (const a of assets) for (const s of a.stages) {
    const c = s.info?.cands;
    if (!c || s.owner !== a.id) continue;
    waiting += Object.values(c.status || {}).filter((x) => x === "waiting for review").length;
    unexported += (c.unexported || []).length;
  }
  return [h("a", { class: "cov conceptlink", href: "#review/concepts", title: "every concept brief: status, candidates, spend" },
    h("b", {}, "Concept art"), waiting ? ` ${waiting} to review` : " summary", unexported ? ` · ${unexported} to export` : "", " ›"),
  h("a", { class: "cov conceptlink", href: "#review/queue", title: "one brief at a time, latest round first (T120)" }, h("b", {}, "Review queue"), " ›")];
}

function galleryEl(a, st, ctx) {
  const status = st.info.cands?.status || {};
  const all = galleryList(st.gallery);
  const wrap = h("div", { class: "cgallery" }, h("p", { class: "hint" },
    "Tap a candidate to see it full size next to FF7's template, the references or another candidate. ",
    h("b", {}, "Pick"), " = this is the one (asks for its export to mod/graphics/concept/); reject needs a reason; ",
    "then approve the stage below, or request changes for a new round."));
  for (const g of st.gallery) {
    const b = g.info || {};
    const bs = status[g.brief] || (g.n ? "waiting for review" : "no candidates");
    const head = h("div", { class: "brief-head", id: `brief-${g.brief}` },
      h("div", { class: "btitle" }, h("b", { class: "mono" }, g.brief), b.title ? ` ${b.title}` : ""),
      h("div", { class: "cmeta" }, h("span", { class: `pill bs-${slug(bs)}` }, bs),
        b.priority ? h("span", {}, b.priority) : null, b.kind ? h("span", {}, b.kind) : null,
        g.n ? h("span", {}, `${g.n} candidate${g.n > 1 ? "s" : ""} · ${g.n_rounds} round${g.n_rounds > 1 ? "s" : ""}`) : null,
        spend(g) ? h("span", {}, spend(g)) : null,
        (g.unexported || []).length ? h("span", { class: "pill st-wip", title: g.unexported.join(", ") }, "picked, not exported") : null));
    const compare = [...(g.templates || []), ...(g.references || [])];
    const strip = compare.length ? h("div", { class: "cmpstrip" }, compare.map((x) => x.thumb
      ? h("a", { href: x.full, target: "_blank", class: "cmpitem", title: x.label }, h("img", { src: x.thumb, loading: "lazy", alt: x.label }),
        h("span", {}, x.role ? `FF7 ${x.key}` : x.label), x.role ? h("span", { class: "role" }, x.role) : null)
      : h("span", { class: "cmpitem none hint" }, x.label))) : null;
    const rounds = g.rounds.map((r) => {
      const ri = r.info || {};
      const costs = r.candidates.map((c) => c.cost_usd).filter((x) => x != null);
      const model = ri.model || r.candidates[0]?.model || "";
      const fb = ri.feedback || r.candidates.find((c) => c.feedback)?.feedback || "";
      return h("div", { class: "round" },
        h("div", { class: "round-head" + (r.superseded ? " hint" : "") }, h("b", {}, `Round ${r.round}`), " ",
          r.superseded ? h("span", { class: "pill", title: r.superseded }, "superseded") : null, " ", h("span", { class: "hint" },
          [`${r.candidates.length} image${r.candidates.length > 1 ? "s" : ""}`, model, when(ri.time || r.candidates[0]?.time),
            costs.length ? money(costs.reduce((x, y) => x + y, 0)) : ""].filter(Boolean).join(" · "))),
        fb ? h("p", { class: "hint small fb" }, `Answers: ${fb}`) : null,
        h("div", { class: "cgrid" }, r.candidates.map((c) => tile(c, () => openViewer(all, all.indexOf(c), { ...ctx, a, gallery: st.gallery })))));
    });
    wrap.append(h("section", { class: "brief" }, head, briefText(b, g), strip, ...rounds,
      g.rounds.length ? null : h("p", { class: "hint" }, b.keep_ff7 ? `Keep FF7's: ${b.reason || ""}` : b.hold ? `On hold: ${b.hold}`
        : g.elsewhere ? ["Its candidates are reviewed on ", h("a", { href: `#review/${g.elsewhere.owner}@${g.elsewhere.stage}`,
          onclick: (e) => { e.preventDefault(); openSheet(g.elsewhere.owner, g.elsewhere.stage, { brief: g.brief }); } }, `${g.elsewhere.owner} (${g.elsewhere.stage})`), "."]
        : `No candidates yet: fs7 concept gen ${g.brief} (T115) writes them to $FS7_WORK/art/${g.brief}/concept/`)));
  }
  return wrap;
}

function briefText(b, g) {
  if (!b || !b.id) return h("p", { class: "warn" }, `No brief file for ${g.brief} (mod/concept/briefs/${g.brief}.toml, T114).`);
  const list = (v) => Array.isArray(v) ? v.join(", ") : v;
  const rows = [["character", b.who], ["description", b.description], ["costume", b.costume], ["props", list(b.props)], ["palette", b.palette],
    ["output", b.output], ["notes", b.notes], ["depends on", list(b.depends)], ["references wanted", list(b.look_for)],
    ["templates", list(b.templates)], ["references", list(b.references)]].filter(([, v]) => v && String(v).trim());
  const first = (b.description || "").split(/(?<=[.!?])\s/)[0];
  return h("details", { class: "brieftext" },
    h("summary", {}, h("b", {}, "Brief "), h("span", { class: "hint" }, first.length > 160 ? first.slice(0, 157) + "…" : first)),
    h("dl", {}, rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, reflow(String(v)))])),
    (b.acceptance || []).length ? h("div", {}, h("b", { class: "small" }, "Acceptance"), h("ul", { class: "small" }, b.acceptance.map((x) => h("li", {}, x)))) : null,
    b.file ? h("p", { class: "hint mono small" }, `mod/${b.file}`) : null);
}

function tile(c, onOpen) {
  const badge = c.state === "picked" ? (c.exported?.length ? "picked · exported" : "picked") : c.state === "rejected" ? "rejected"
    : c.state === "agent-picked" ? "agent pick · not reviewed" : c.discarded ? "set aside" : "";
  const img = h("img", { src: c.thumb, loading: "lazy", alt: c.id });
  img.addEventListener("error", () => img.replaceWith(h("div", { class: "ph err" }, "no picture")), { once: true });
  return h("button", { class: `ctile cs-${c.state || (c.discarded ? "discarded" : "open")}` + (c.stale ? " stale" : ""), onclick: onOpen,
    title: c.discarded ? `${c.id}: set aside by the runner: ${c.discarded}` : c.id },
    img, badge ? h("span", { class: "cbadge" }, badge) : null,
    h("span", { class: "ccap" }, short(c), c.direction ? ` · ${c.direction}` : "", c.flags?.length ? " · ⚑ proportions" : "",
      c.notes?.length ? ` · ${c.notes.length} note${c.notes.length > 1 ? "s" : ""}` : ""));
}

// the full-size viewer: one candidate at a time (arrows, swipe), next to a comparison of your choice
const V = { el: null, list: [], i: 0, ctx: null };
function closeViewer() { if (V.el) { V.el.remove(); V.el = null; document.body.classList.remove("cv-open"); } }
function step(d) { if (V.list.length > 1) { V.i = (V.i + d + V.list.length) % V.list.length; drawViewer(); } }
function openViewer(list, i, ctx) {
  closeViewer();
  V.list = list; V.i = i; V.ctx = ctx;
  V.el = h("div", { class: "cv", role: "dialog", "aria-label": "concept candidate" });
  document.body.append(V.el);
  document.body.classList.add("cv-open");
  drawViewer();
}

function compareChoices(c) {
  const g = V.ctx.gallery || [];
  const brief = (st) => st.find((x) => x.brief === c.brief) || {};
  const gb = brief(g);
  const out = [];
  for (const t of gb.templates || []) if (t.full) out.push({ key: `t:${t.label}`, label: t.label, thumb: t.thumb, full: t.full });
  for (const r of [...(gb.references || []), ...(c.refs || [])]) if (r.full && !out.some((x) => x.full === r.full)) out.push({ key: `r:${r.full}`, label: `reference ${r.label}`, thumb: r.thumb, full: r.full });
  for (const o of V.list) if (o.id !== c.id && o.brief === c.brief) out.push({ key: `c:${o.id}`, label: `candidate ${short(o)}${o.state ? ` (${o.state})` : ""}`, thumb: o.thumb, full: o.full });
  return out;
}

function fullImg(thumb, full, alt) {
  const img = h("img", { src: thumb, alt, class: "loading" });
  const big = new Image();
  big.onload = () => { img.src = full; img.classList.remove("loading"); };
  big.onerror = () => img.classList.remove("loading");
  big.src = full;
  return h("a", { href: full, target: "_blank", title: "open the full-size file" }, img);
}

function drawViewer() {
  const c = V.list[V.i], ctx = V.ctx, el = V.el;
  if (!c || !el) return;
  el.innerHTML = "";
  const choices = compareChoices(c);
  let cmp = choices.find((x) => x.key === R.cmp) || (R.cmp === "" && innerWidth >= 900 ? choices[0] : null);
  const cmpFig = h("figure", { class: "cv-cmp" });
  const drawCmp = () => {
    cmpFig.innerHTML = "";
    stage.classList.toggle("split", !!cmp);
    if (cmp) cmpFig.append(fullImg(cmp.thumb || cmp.full, cmp.full, cmp.label), h("figcaption", {}, cmp.label));
  };
  const sel = h("select", { onchange: (e) => { cmp = choices.find((x) => x.key === e.target.value) || null; R.cmp = cmp ? cmp.key : "none"; store.set("fs7.rv.cmp", R.cmp); drawCmp(); } },
    h("option", { value: "none" }, "compare with…"), choices.map((x) => h("option", { value: x.key, selected: cmp && x.key === cmp.key }, x.label)));
  const main = h("figure", { class: "cv-main" }, fullImg(c.thumb, c.full, c.id),
    h("figcaption", {}, `${c.id}${c.size?.length ? ` · ${c.size[0]}×${c.size[1]}` : ""}`));
  // landscape pictures (style frames, keyframes) stack on a phone, portrait sheets sit side by side
  const stage = h("div", { class: "cv-stage" + ((c.size?.[0] || 0) > (c.size?.[1] || 0) ? " wide" : "") }, main, cmpFig);
  drawCmp();
  // swipe left/right with one finger (two fingers stay the browser's zoom)
  let x0 = null;
  stage.addEventListener("touchstart", (e) => { x0 = e.touches.length === 1 ? e.touches[0].clientX : null; }, { passive: true });
  stage.addEventListener("touchend", (e) => { if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; x0 = null; if (Math.abs(dx) > 60) step(dx < 0 ? 1 : -1); });

  const text = h("textarea", { rows: 2, placeholder: "Reason (to reject) or a note on this candidate…" });
  const decided = c.state ? h("p", { class: `cs-line cs-${c.state}` }, h("b", {}, { picked: "Picked", "agent-picked": "Agent pick, not reviewed:", rejected: "Rejected" }[c.state]),
    ` by ${c.decided_by} ${when(c.decided)}`, c.reason ? `: ${c.reason}` : "",
    c.state === "picked" || c.state === "agent-picked" ? (c.exported?.length ? ` · exported as mod/${c.exported[0]}` : " · not exported yet (an agent runs fs7 concept pick --from-board)") : "",
    c.stale ? h("span", { class: "warn" }, " · the image changed since this decision") : null)
    : c.discarded ? h("p", { class: "cs-line cs-discarded" }, h("b", {}, "Set aside by the runner"), `: ${c.discarded}`) : null;
  const act = (action, needText) => async () => {
    if (needText && !text.value.trim()) { toast(action === "reject" ? "Say why in the box (a reject needs a reason)" : "Write the note first"); text.focus(); return; }
    await postCandidate(ctx, c, action, text.value);
  };
  const buttons = h("div", { class: "actions big" },
    c.state === "picked" ? h("button", { onclick: act("reset") }, "Undo pick")
      : h("button", { class: "approve", onclick: act("pick") }, c.state === "agent-picked" ? "Confirm pick" : c.discarded ? "Pick anyway" : "Pick (export)"),
    c.state === "rejected" ? h("button", { onclick: act("reset") }, "Undo reject")
      : h("button", { class: "changes", onclick: act("reject", true) }, "Reject"),
    h("button", { onclick: act("note", true) }, "Post note"));
  const notes = (c.notes || []).length ? h("ul", { class: "thread" }, c.notes.map((n) => h("li", {}, h("div", { class: "thead" }, h("b", {}, n.who), " ", h("span", { class: "hint" }, when(n.time))), h("div", { class: "ttext" }, n.text)))) : null;
  const meta = [c.direction ? `direction ${c.direction}${c.direction_name ? `: ${c.direction_name}` : ""}` : "",
    [c.model, c.backend, c.quality].filter(Boolean).join(" "), `round ${c.round}`, c.cost_usd != null ? money(c.cost_usd) : "cost not recorded", c.seconds ? `${Math.round(c.seconds)} s` : "", when(c.time)].filter(Boolean).join(" · ");
  const refs = (c.refs || []).length ? h("div", { class: "small" }, h("b", {}, "Sent with: "), c.refs.flatMap((r, k) => [k ? ", " : "", r.full ? h("a", { href: r.full, target: "_blank" }, r.label) : h("span", { class: "mono" }, r.label)])) : null;

  el.append(
    h("div", { class: "cv-bar" },
      h("button", { onclick: () => step(-1), "aria-label": "previous", disabled: V.list.length < 2 }, "‹"),
      h("div", { class: "cv-title" }, h("b", {}, short(c)), h("span", { class: "hint" }, ` ${V.i + 1}/${V.list.length} · ${c.brief}`)),
      h("button", { onclick: () => step(1), "aria-label": "next", disabled: V.list.length < 2 }, "›"),
      sel,
      h("button", { class: "close", onclick: closeViewer }, "Close")),
    stage,
    h("div", { class: "cv-info" },
      decided, buttons, text,
      h("p", { class: "hint small" }, meta),
      c.parent ? h("p", { class: "hint small" }, `revises ${c.parent}`) : null,
      c.feedback ? h("p", { class: "hint small" }, `Answers: ${c.feedback}`) : null,
      c.prompt ? h("details", { class: "prompt" }, h("summary", {}, "Prompt"), h("pre", { class: "scoretext" }, c.prompt)) : null,
      (c.flags || []).length ? h("ul", { class: "small warn" }, c.flags.map((f) => h("li", {}, `Check: ${f}`))) : null,
      c.names != null ? h("p", { class: "hint small" }, c.names ? "Prompt names the show and the character"
        : c.named_refused ? `Trait-only prompt: the API refused the named one (${c.named_refused})` : "Trait-only prompt") : null,
      refs, c.note ? h("p", { class: "hint small" }, c.note) : null,
      notes,
      h("p", { class: "hint mono small" }, `$FS7_WORK/${c.path}`)));
  el.scrollTop = 0;
}

async function postCandidate(ctx, c, action, text) {
  const name = who();
  if (!name) { toast("Enter your name first (top right of the board)"); return; }
  store.set("fs7.who", name);
  const res = await fetch("/api/review/asset/" + ctx.id, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, candidate: c.id, text, stage: ctx.pick, who: name }) });
  if (!res.ok) { toast(await res.text()); return; }
  toast({ pick: "picked: export requested", reject: "rejected", reset: "undecided again", note: "note saved" }[action] || "saved");
  await load(true);
  await openSheet(ctx.id, ctx.pick, { viewer: c.id });
}

// #review/concepts: every brief with its status and spend, grouped by what it needs
const CORDER = ["waiting for review", "agent pick", "picked", "changes requested", "all rejected", "approved", "no candidates", "on hold", "keep FF7"];
async function renderConcepts() {
  const list = $("#rv-list");
  if (!R.concepts) list.innerHTML = '<p class="hint">loading…</p>';
  const r = await fetch("/api/review/concepts");
  if (!r.ok) { list.textContent = await r.text(); return; }
  R.concepts = await r.json();
  if (R.view !== "concepts") return;
  const d = R.concepts, t = d.totals;
  list.innerHTML = "";
  const chips = h("div", { class: "seg wrap" }, CORDER.filter((s) => t.status[s]).map((s) => h("button", {
    class: `st bs-${slug(s)}` + (R.cstat.has(s) ? " on" : ""),
    onclick: () => { R.cstat.has(s) ? R.cstat.delete(s) : R.cstat.add(s); store.set("fs7.rv.cstat", JSON.stringify([...R.cstat])); renderConcepts(); } }, `${s} ${t.status[s]}`)));
  list.append(h("div", { class: "csum-head" },
    h("a", { href: "#review", class: "button small" }, "‹ Board"),
    h("h3", {}, "Concept art"),
    t.status["waiting for review"] ? h("a", { href: "#review/queue", class: "button small" }, `Review queue: ${t.status["waiting for review"]} waiting ›`) : null,
    h("span", { class: "hint" }, `${t.briefs} briefs · ${t.candidates} candidates costing ${money(t.cost ?? 0)}` +
      (t.uncosted ? ` (+ ${t.uncosted} without a cost)` : "") +
      (t.spent != null ? ` · spent so far ${money(t.spent)} on ${t.calls} image call${t.calls === 1 ? "" : "s"} (the runner's ledger)` : "") +
      (t.unexported ? ` · ${t.unexported} picked, not exported` : ""))), chips);
  if (!d.briefs.length) list.append(h("p", { class: "hint" }, "No briefs yet: mod/concept/briefs/ (T114), candidates from fs7 concept gen (T115)."));
  for (const s of CORDER) {
    const rows = d.briefs.filter((b) => b.status === s && (!R.cstat.size || R.cstat.has(s)));
    if (!rows.length) continue;
    // nothing to look at yet (no candidates, on hold, keep FF7): folded unless that status is picked above
    if (["no candidates", "on hold", "keep FF7"].includes(s) && !R.cstat.has(s)) {
      const cards = h("div", { class: "cards" });
      const det = h("details", { class: "subj fold" }, h("summary", { class: "subj-head" }, h("h3", {}, s), h("span", { class: "hint" }, `${rows.length} · tap to list`)), cards);
      det.addEventListener("toggle", () => { if (det.open && !cards.childElementCount) cards.append(...rows.map(briefCard)); });
      list.append(det);
      continue;
    }
    list.append(h("section", { class: "subj" }, h("div", { class: "subj-head" }, h("h3", {}, s), h("span", { class: "hint" }, `${rows.length}`)),
      h("div", { class: "cards" }, rows.map(briefCard))));
  }
}

function briefCard(b) {
  const fig = b.cover ? h("figure", {}, h("img", { src: b.cover.thumb, loading: "lazy", alt: b.brief }), h("figcaption", {}, b.picked?.length ? "picked" : "newest"))
    : h("figure", {}, h("div", { class: "ph" }, b.status));
  const open = () => b.owner ? openSheet(b.owner, b.stage, { brief: b.brief }) : toast(`${b.brief}: no card on the board (no brief file says whose it is)`);
  return h("div", { class: `card bcard bs-${slug(b.status)}`, onclick: open, "data-brief": b.brief },
    h("div", { class: "thumbs" }, fig),
    h("div", { class: "ctitle" }, b.title),
    h("div", { class: "cmeta" }, h("span", { class: `pill bs-${slug(b.status)}` }, b.status), h("span", { class: "mono bid" }, b.brief),
      b.priority ? h("span", {}, b.priority) : null,
      b.n ? h("span", {}, `${b.n} cand. · ${b.rounds} round${b.rounds > 1 ? "s" : ""}`) : null,
      spend(b) ? h("span", { title: b.spent != null ? `spent ${money(b.spent)} in all (ledger)` : "" }, spend(b)) : null,
      b.open && b.status !== "waiting for review" ? h("span", {}, `${b.open} open`) : null),
    (b.unexported || []).length ? h("div", { class: "warn small" }, `picked, not exported: ${b.unexported.join(", ")}`) : null,
    b.file ? null : h("div", { class: "warn small" }, "no brief file: not on the board"),
    b.stale && b.stage_status !== "none" ? h("div", { class: "hint small" }, `stage ${b.stage_label}, since changed`) : null);
}

function threadEl(items, onReply) {
  if (!items.length) return h("p", { class: "hint" }, "No notes yet.");
  const ul = h("ul", { class: "thread" });
  const meta = R.data.meta;
  for (const it of items) {
    const what = it.action === "status" ? h("span", { class: `pill st-${it.status}` }, meta.labels[it.status]) : it.action === "shot" ? h("span", { class: "pill" }, "in-game shot")
      : it.candidate ? h("span", { class: `pill cs-${it.action}` }, `${{ pick: "picked", "agent-pick": "agent pick", reject: "rejected", reset: "undecided", note: "note on" }[it.action] || it.action} ${it.candidate}`) : null;
    ul.append(h("li", {}, h("div", { class: "thead" }, h("b", {}, it.who), " ", h("span", { class: "hint" }, when(it.time)), " ",
      it.stage ? h("span", { class: "pill stagepill" }, meta.stages[it.stage]?.name || it.stage) : null, what,
      it.branch && it.action === "status" ? h("span", { class: "hint" }, ` ${it.hash} on ${it.branch}`) : null,
      h("button", { class: "small link", onclick: () => onReply(it) }, "reply")),
      it.text ? h("div", { class: "ttext" }, it.text) : null,
      it.file ? h("a", { href: "/files/review/" + it.file, target: "_blank" }, h("img", { src: "/files/review/" + it.file, class: "tshot" })) : null,
      it.replies.length ? threadEl(it.replies, onReply) : null));
  }
  return ul;
}

function closeSheet() {
  for (const o of document.querySelectorAll("#rv-sheet audio")) o.pause();
  closeViewer();
  $("#rv-sheet").hidden = true; R.current = null;
  history.replaceState(null, "", R.view === "concepts" ? "#review/concepts" : "#review");
}

let wired = false;
function wire() {
  if (wired) return; wired = true;
  $("#rv-priority").onchange = (e) => { R.priority = e.target.value; render(); };
  $("#rv-chapter").onchange = (e) => { R.chapter = e.target.value; render(); };
  $("#rv-kind").onchange = (e) => { R.kind = e.target.value; renderFilters(); render(); };
  if ($("#rv-stage")) $("#rv-stage").onchange = (e) => { R.stage = e.target.value; renderFilters(); render(); };
  let timer;
  $("#rv-q").oninput = (e) => { clearTimeout(timer); timer = setTimeout(() => { R.q = e.target.value.trim(); render(); }, 150); };
  $("#rv-who").onchange = (e) => store.set("fs7.who", e.target.value.trim());
  document.addEventListener("keydown", (e) => {
    if (V.el) {                        // the candidate viewer is on top
      if (e.target.matches?.("textarea, input, select")) { if (e.key === "Escape") e.target.blur(); return; }
      if (e.key === "Escape") closeViewer(); else if (e.key === "ArrowLeft") step(-1); else if (e.key === "ArrowRight") step(1);
      return;
    }
    if (e.key === "Escape" && !$("#rv-sheet").hidden) closeSheet();
  });
}

export async function show(route = "") {
  wire();
  const spellView = route === "spells" || route.startsWith("spells/");
  $("#review-main").hidden = spellView;
  $("#spell-review").hidden = !spellView;
  if (spellView) {
    queue.hide(); stopCard(); closeViewer(); $("#rv-sheet").hidden = true; R.current = null;
    return spells.show(route.split("/")[1]);
  }
  spells.hide();
  if (route === "queue" || route.startsWith("queue/")) {                          // #review/queue[/<brief>] (T120)
    closeViewer(); $("#rv-sheet").hidden = true; R.current = null;
    R.view = "queue";
    $("#review-main").classList.remove("concepts"); $("#review-main").classList.add("queue");
    return queue.show(route.slice(6), { onChange: () => { R.dirty = true; } });
  }
  queue.hide();
  const view = route === "concepts" ? "concepts" : route && R.view !== "queue" ? R.view : "board";   // #review/concepts: the summary
  const changed = view !== R.view;
  R.view = view;
  $("#review-main").classList.toggle("concepts", view === "concepts");
  $("#review-main").classList.remove("queue");
  if (!R.data || R.dirty) { const fresh = !!R.dirty; R.dirty = false; await load(fresh); } else if (changed) render();
  if (route && route !== "concepts") { const [id, stage] = route.split("@"); await openSheet(id, stage || null); }   // #review/<id>[@<stage>]
  else if (!$("#rv-sheet").hidden) closeSheet();
}

const review = { show, reload: () => load(true) };
window.FS7resolve({ models, review });
