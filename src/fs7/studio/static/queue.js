// FS7 studio: the review queue (T120), #review/queue[/<brief id>]. One concept brief at a time, in the summary's
// priority order, the ones waiting for review: the latest round big, older rounds folded, superseded rounds
// (round.json "superseded", T121) hidden until asked for; the brief, FF7's templates and the references one tap
// away. Pick / reject (with a reason) / note per candidate, approve / request changes / note on the stage: the
// same POSTs as the gallery and the sheet (review.js), so the store can't tell them apart. "n of N" counts the
// briefs that were waiting when this tab opened the queue; ‹ › skip the ones decided since. Phone first.
// Review doesn't block (T120): a brief with only an agent's provisional pick ("agent pick, not reviewed") is in the
// queue too, to confirm with one tap; "Approve all" approves every brief still waiting here at once (bulk).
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
const kv = (s) => ({ get: (k) => { try { return s().getItem(k); } catch { return null; } }, set: (k, v) => { try { s().setItem(k, v); } catch { /* private mode */ } } });
const store = kv(() => localStorage), sess = kv(() => sessionStorage);
const when = (iso) => iso ? iso.slice(0, 16).replace("T", " ") : "";
const money = (x) => x == null ? "" : `$${Number(x).toFixed(2)}`;
const slug = (t) => String(t || "").toLowerCase().replace(/[^a-z0-9]+/g, "-");
const short = (c) => c.id.startsWith(c.brief + "-") ? c.id.slice(c.brief.length + 1) : c.id;
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const reflow = (t) => (t || "").replace(/([^\n])\n(?!\n|\s*[-*] |\s*\d+\. )/g, "$1 ");
const WAIT = ["waiting for review", "agent pick"];
const waiting = (b) => WAIT.includes(b.status);

document.head.append(h("link", { rel: "stylesheet", href: "/static/queue.css" }));

const Q = {
  all: [],                    // the summary's briefs that have a card (an owner) to decide on
  list: [],                   // the queue: briefs waiting now or since this tab opened it, priority order
  seen: new Set(JSON.parse(sess.get("fs7.q.seen") || "[]")),
  prio: store.get("fs7.q.prio") || "",
  cur: null, token: 0, active: false, onChange: null, who: null,
  details: new Map(),         // owner -> promise of /api/review/asset/<owner>
  panel: sess.get("fs7.q.panel") || "", sup: false,
};

async function loadSummary() {
  const r = await fetch("/api/review/concepts");
  if (!r.ok) throw new Error(await r.text());
  Q.all = (await r.json()).briefs.filter((b) => b.owner);
  for (const b of Q.all) if (waiting(b)) Q.seen.add(b.brief);
  sess.set("fs7.q.seen", JSON.stringify([...Q.seen]));
  Q.list = Q.all.filter((b) => Q.seen.has(b.brief) && (!Q.prio || b.priority === Q.prio));
}

function detail(owner, fresh = false) {
  if (fresh || !Q.details.has(owner)) {
    const p = fetch("/api/review/asset/" + owner).then(async (r) => { if (!r.ok) throw new Error(await r.text()); return r.json(); });
    p.catch(() => { if (Q.details.get(owner) === p) Q.details.delete(owner); });
    Q.details.set(owner, p);
  }
  return Q.details.get(owner);
}

// the next (d = 1) or previous (-1) brief still waiting, wrapping; null when nothing in the queue waits
function nextWaiting(d = 1, from = Q.cur) {
  const n = Q.list.length, i = Q.list.findIndex((b) => b.brief === from);
  for (let k = 1; k <= n; k++) { const b = Q.list[(((i < 0 && d < 0 ? 0 : i) + d * k) % n + n) % n]; if (waiting(b)) return b.brief; }
  return null;
}

function go(brief, { top = true } = {}) {
  Q.cur = brief;
  history.replaceState(null, "", "#review/queue" + (brief ? "/" + brief : ""));
  if (top) $("#review-main").scrollTop = 0;
  return render(!top);
}

// -- the page --------------------------------------------------------------------------------------
function topBar() {
  const left = (p) => Q.all.filter((b) => waiting(b) && (!p || b.priority === p)).length;
  const prios = [...new Set(Q.all.filter((b) => Q.seen.has(b.brief)).map((b) => b.priority).filter(Boolean))].sort();
  const i = Q.list.findIndex((b) => b.brief === Q.cur), N = Q.list.length;
  const done = Q.list.filter((b) => !waiting(b)).length;
  const jump = h("select", { "aria-label": "jump to a brief", onchange: (e) => go(e.target.value) },
    Q.list.map((b, k) => h("option", { value: b.brief, selected: b.brief === Q.cur }, `${k + 1}. ${waiting(b) ? "" : "✓ "}${b.brief}`)));
  const name = Q.who ? null : h("input", { class: "q-who", placeholder: "Your name", value: store.get("fs7.who") || "",
    onchange: (e) => store.set("fs7.who", e.target.value.trim()) });
  return h("div", { class: "q-top" },
    h("div", { class: "q-row" },
      h("a", { href: "#review", class: "button small" }, "‹ Board"),
      h("b", { class: "q-name" }, "Review queue"),
      h("div", { class: "seg q-prio" }, ["", ...prios].map((p) => h("button", { class: Q.prio === p ? "on" : "",
        onclick: () => { Q.prio = p; store.set("fs7.q.prio", p); Q.list = Q.all.filter((b) => Q.seen.has(b.brief) && (!p || b.priority === p));
          go(Q.list.some((b) => b.brief === Q.cur) && waiting(Q.list.find((b) => b.brief === Q.cur)) ? Q.cur : nextWaiting(1, null)); } },
      `${p || "All"} ${left(p)}`))),
      name,
      left(Q.prio) ? h("button", { class: "small approve q-all", onclick: approveAll, title: "approve the stage of every brief still waiting in this queue (one approval per stage)" }, `Approve all ${left(Q.prio)}…`) : null),
    h("div", { class: "q-prog" }, h("b", {}, i >= 0 ? `${i + 1} of ${N}` : `${N} in the queue`),
      h("span", { class: "hint" }, `${done} decided`), h("div", { class: "q-meter", title: `${done} of ${N} decided` }, h("i", { style: `width:${N ? (100 * done / N).toFixed(1) : 0}%` })),
      N ? jump : null));
}

function nav() {
  return h("div", { class: "q-nav" },
    h("button", { onclick: () => { const b = nextWaiting(-1); b ? go(b) : go(null); }, "aria-label": "previous brief" }, "‹ Prev"),
    h("button", { class: "primary", onclick: () => { const b = nextWaiting(1); b ? go(b) : go(null); }, "aria-label": "next brief" }, "Next ›"));
}

async function render(keep = false) {
  const list = $("#rv-list");
  const token = ++Q.token;
  const b = Q.all.find((x) => x.brief === Q.cur);
  if (!b) {
    list.innerHTML = "";
    const other = Q.all.filter(waiting).length;
    list.append(topBar(), h("div", { class: "q-done" },
      h("h2", {}, Q.list.length ? "Nothing left to decide here" : "Nothing waiting for review"),
      h("p", { class: "hint" }, Q.list.length ? `All ${plural(Q.list.length, "brief")} in this queue are decided.` : "No concept brief has open candidates."),
      Q.prio && other ? h("p", {}, h("button", { class: "primary", onclick: () => { Q.prio = ""; store.set("fs7.q.prio", ""); Q.list = Q.all.filter((x) => Q.seen.has(x.brief)); go(nextWaiting(1, null)); } }, `${other} waiting in other priorities ›`)) : null,
      h("p", {}, h("a", { href: "#review/concepts", class: "button" }, "Concept summary"))));
    return;
  }
  if (!keep) { list.innerHTML = ""; list.append(topBar(), h("p", { class: "hint q-loading" }, `loading ${b.brief}…`)); }
  let d;
  try { d = await detail(b.owner); } catch (e) { if (token === Q.token) list.querySelector(".q-loading, .q-brief")?.replaceWith(h("p", { class: "warn" }, String(e.message || e))); return; }
  if (token !== Q.token || !Q.active) return;
  Q.who = d.meta?.who || null;
  const st = d.stages.find((s) => s.stage === b.stage);
  const g = st?.gallery?.find((x) => x.brief === b.brief);
  const top = $("#review-main").scrollTop;
  list.innerHTML = "";
  list.append(topBar(), briefEl(b, d, st, g), nav());
  if (keep) $("#review-main").scrollTop = top;
  prefetch();
}

// the next brief's card data and thumbnails, so ‹Next› is instant
function prefetch() {
  const nb = Q.all.find((x) => x.brief === nextWaiting(1));
  if (!nb || nb.brief === Q.cur) return;
  detail(nb.owner).then((d) => {
    const g = d.stages.find((s) => s.stage === nb.stage)?.gallery?.find((x) => x.brief === nb.brief);
    for (const c of liveRounds(g)[0]?.candidates || []) new Image().src = c.thumb;
  }).catch(() => {});
}

const liveRounds = (g) => (g?.rounds || []).filter((r) => !r.superseded);

function briefEl(b, d, st, g) {
  const info = g?.info || {};
  const rounds = liveRounds(g), sup = (g?.rounds || []).filter((r) => r.superseded);
  const latest = rounds[0], older = rounds.slice(1);
  const all = [...rounds, ...(Q.sup ? sup : [])].flatMap((r) => r.candidates);
  const ctx = { b, st, g, all };
  const tpl = (g?.templates || []), refs = (g?.references || []);
  const toggle = (k) => () => { Q.panel = Q.panel === k ? "" : k; sess.set("fs7.q.panel", Q.panel); render(true); };
  const tools = h("div", { class: "q-tools" },
    h("button", { class: Q.panel === "brief" ? "on" : "", onclick: toggle("brief") }, "Brief"),
    tpl.length ? h("button", { class: Q.panel === "tpl" ? "on" : "", onclick: toggle("tpl") }, `FF7 template${tpl.filter((t) => t.full).length > 1 ? "s" : ""}`) : null,
    refs.length ? h("button", { class: Q.panel === "refs" ? "on" : "", onclick: toggle("refs") }, `References ${refs.length}`) : null,
    h("a", { class: "button", href: `#review/${b.owner}@${b.stage}`, title: "the full gallery: prompts, metadata, history" }, "On the board ›"));
  const panel = Q.panel === "brief" ? briefPanel(info, b) : Q.panel === "tpl" && tpl.length ? picsPanel(tpl) : Q.panel === "refs" && refs.length ? picsPanel(refs) : null;
  const decided = latest ? latest.candidates.filter((c) => c.state).length : 0;
  return h("div", { class: "q-brief" },
    h("div", { class: "hint mono small" }, b.brief),
    h("h2", { class: "q-title" }, b.title),
    h("div", { class: "cmeta" }, h("span", { class: `pill bs-${slug(b.status)}` }, b.status), b.priority ? h("span", {}, b.priority) : null,
      b.kind ? h("span", {}, b.kind) : null,
      h("span", {}, `${plural(rounds.flatMap((r) => r.candidates).length, "candidate")} in ${plural(rounds.length, "round")}` + (sup.length ? ` (+ ${sup.length} superseded)` : "")),
      b.cost != null ? h("span", {}, money(b.cost)) : null),
    tools, panel,
    latest ? roundEl(latest, ctx, true, `Latest: round ${latest.round}` + (decided ? ` · ${decided} of ${latest.candidates.length} decided` : "")) : h("p", { class: "hint" }, sup.length ? "Every round is superseded: a new one is on its way." : "No candidates yet."),
    older.map((r) => foldEl(r, ctx)),
    sup.length ? (Q.sup ? [h("p", {}, h("button", { class: "small", onclick: () => { Q.sup = false; render(true); } }, `Hide ${plural(sup.length, "superseded round")}`)), ...sup.map((r) => foldEl(r, ctx))]
      : h("p", {}, h("button", { class: "small", onclick: () => { Q.sup = true; render(true); } }, `Show ${plural(sup.length, "superseded round")} (hidden)`))) : null,
    stageEl(b, d, st));
}

function roundHead(r) {
  const ri = r.info || {}, cs = r.candidates;
  const costs = cs.map((c) => c.cost_usd).filter((x) => x != null);
  return [`${plural(cs.length, "image")}`, ri.model || cs[0]?.model, cs[0]?.direction_name || ri.direction && `direction ${ri.direction}`,
    when(ri.time || cs[0]?.time), costs.length ? money(costs.reduce((x, y) => x + y, 0)) : ""].filter(Boolean).join(" · ");
}

function roundEl(r, ctx, big, title) {
  const fb = r.info?.feedback || r.candidates.find((c) => c.feedback)?.feedback || "";
  return h("section", { class: "q-round" },
    title ? h("div", { class: "q-round-head" }, h("b", {}, title), " ", h("span", { class: "hint" }, roundHead(r))) : null,
    fb ? h("p", { class: "hint small" }, `Answers: ${fb}`) : null,
    h("div", { class: `q-cands ${big ? "big" : "small"}` }, r.candidates.map((c) => candEl(c, ctx, big))));
}

// an older (or superseded) round: folded; its pictures load when it opens
function foldEl(r, ctx) {
  const n = { picked: 0, rejected: 0 };
  for (const c of r.candidates) if (c.state) n[c.state]++;
  const body = h("div", {});
  const det = h("details", { class: "q-old" + (r.superseded ? " sup" : "") },
    h("summary", {}, h("b", {}, `Round ${r.round}`), " ", h("span", { class: "hint" }, [roundHead(r), n.picked ? `${n.picked} picked` : "", n.rejected ? `${n.rejected} rejected` : "",
      r.superseded ? r.superseded : ""].filter(Boolean).join(" · "))), body);
  det.addEventListener("toggle", () => { if (det.open && !body.childElementCount) body.append(roundEl(r, ctx, false, "")); });
  return det;
}

function candEl(c, ctx, big) {
  const state = c.state || (c.discarded ? "discarded" : c.superseded ? "superseded" : "open");
  const img = h("img", { src: c.thumb, alt: c.id, loading: big ? "eager" : "lazy" });
  img.addEventListener("error", () => img.replaceWith(h("div", { class: "ph err" }, "no picture")), { once: true });
  if (big) { const full = new Image(); full.onload = () => { img.src = c.full; }; full.src = c.full; }   // thumbnail first, then sharp
  const text = h("textarea", { rows: 2, placeholder: "Why (a reject needs a reason), or a note on this one…" });
  const say = h("div", { class: "q-say", hidden: true }, text);
  let mode = null;
  const send = h("button", { class: "primary" });
  say.append(h("div", { class: "q-acts" }, send, h("button", { onclick: () => { say.hidden = true; mode = null; } }, "Cancel")));
  const ask = (m) => () => { mode = m; say.hidden = false; send.textContent = m === "reject" ? "Reject with this reason" : "Post note"; send.className = m === "reject" ? "changes" : "primary"; text.focus(); };
  const act = async (action, txt = "") => {
    if (await post(ctx.b, { action, candidate: c.id, text: txt }))
      toast({ pick: "picked: export requested", reject: "rejected", reset: "undecided again", note: "note saved" }[action] || "saved");
  };
  send.onclick = () => { if (!text.value.trim()) { toast(mode === "reject" ? "Say why (a reject needs a reason)" : "Write the note first"); text.focus(); return; } act(mode, text.value); };
  text.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) send.click(); });
  const line = c.state ? h("div", { class: `q-line cs-line cs-${c.state}` }, h("b", {}, { picked: "Picked", "agent-picked": "Agent pick, not reviewed:", rejected: "Rejected" }[c.state]), ` by ${c.decided_by} ${when(c.decided)}`,
    c.reason ? `: ${c.reason}` : "", c.stale ? h("span", { class: "warn" }, " · the image changed since") : null)
    : c.overridden ? h("div", { class: "q-line hint" }, "Was the agent's pick: your pick replaced it")
    : c.discarded ? h("div", { class: "q-line hint" }, `Set aside by the runner: ${c.discarded}`) : c.superseded ? h("div", { class: "q-line hint" }, c.superseded) : null;
  const notes = (c.notes || []).map((n) => h("div", { class: "q-line small" }, h("b", {}, n.who), ` ${n.text}`));
  return h("div", { class: `q-cand cs-${state}`, "data-id": c.id },
    h("button", { class: "q-img", title: "full size", onclick: () => lightbox(ctx, c) }, img),
    h("div", { class: "q-cap" }, h("b", {}, short(c)), c.direction ? ` · ${c.direction_name || "direction " + c.direction}` : "",
      c.flags?.length ? h("span", { class: "warn", title: c.flags.join("; ") }, " · ⚑ check proportions") : null),
    line, notes,
    h("div", { class: "q-acts" },
      c.state === "picked" ? h("button", { onclick: () => act("reset") }, "Undo pick")
        : h("button", { class: "approve", onclick: () => act("pick") }, c.state === "agent-picked" ? "Confirm pick" : c.discarded ? "Pick anyway" : "Pick"),
      c.state === "rejected" ? h("button", { onclick: () => act("reset") }, "Undo reject") : h("button", { class: "changes", onclick: ask("reject") }, "Reject"),
      h("button", { onclick: ask("note") }, "Note")),
    say);
}

function briefPanel(b, row) {
  if (!b.id) return h("div", { class: "q-panel warn" }, `No brief file for ${row.brief} (mod/concept/briefs/, T114).`);
  const list = (v) => Array.isArray(v) ? v.join(", ") : v;
  const rows = [["character", b.who], ["description", b.description], ["costume", b.costume], ["props", list(b.props)], ["palette", b.palette],
    ["output", b.output], ["notes", b.notes], ["depends on", list(b.depends)]].filter(([, v]) => v && String(v).trim());
  return h("div", { class: "q-panel brieftext" },
    h("dl", {}, rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, reflow(String(v)))])),
    (b.acceptance || []).length ? h("div", {}, h("b", { class: "small" }, "Acceptance"), h("ul", { class: "small" }, b.acceptance.map((x) => h("li", {}, x)))) : null,
    b.file ? h("p", { class: "hint mono small" }, `mod/${b.file}`) : null);
}

function picsPanel(items) {
  return h("div", { class: "q-panel q-pics" }, items.map((x) => x.full
    ? h("figure", {}, h("a", { href: x.full, target: "_blank" }, h("img", { src: x.thumb || x.full, alt: x.label, loading: "lazy" })), h("figcaption", {}, x.label))
    : h("p", { class: "hint small" }, x.label)));
}

// -- the stage: approve / request changes / note, as on the sheet ----------------------------------
function stageEl(b, d, st) {
  if (!st) return null;
  const briefs = st.info?.cands?.briefs || [];
  const note = h("textarea", { rows: 2, placeholder: `Note on ${d.title} (${st.name}): what to change, what works…` });
  const reviewed = (st.shows === "snapshot" ? st.snapshot : null) || st.hash;
  const status = (s) => async () => {
    if (s === "changes" && !note.value.trim()) { toast("Say what to change in the note"); note.focus(); return; }
    if (await post(b, { action: "status", status: s, text: note.value, hash: reviewed })) {
      toast(s === "approved" ? "approved" : "changes requested");
      const nxt = nextWaiting(1);
      if (nxt && nxt !== b.brief) go(nxt);
    }
  };
  return h("section", { class: "q-stage" },
    h("div", { class: "cmeta" }, h("b", {}, `${d.title}: ${st.name}`), h("span", { class: `pill st-${st.status}` }, st.label),
      st.by ? h("span", { class: "hint" }, `by ${st.by} ${when(st.when)}`) : null),
    briefs.length > 1 ? h("p", { class: "hint small" }, `This stage holds ${plural(briefs.length, "brief")} (${briefs.join(", ")}): approving or requesting changes covers them all.`) : null,
    note,
    h("div", { class: "q-acts" },
      h("button", { class: "approve", onclick: status("approved") }, `Approve ${st.name}`),
      h("button", { class: "changes", onclick: status("changes") }, "Request changes"),
      h("button", { onclick: async () => { if (!note.value.trim()) { note.focus(); return; } if (await post(b, { action: "note", text: note.value, reply_to: null })) toast("note saved"); } }, "Post note")));
}

function whoName() {
  const name = Q.who || $(".q-who")?.value.trim() || store.get("fs7.who") || "";
  if (!name) { toast("Enter your name first (top of the queue)"); $(".q-who")?.focus(); return ""; }
  store.set("fs7.who", name);
  return name;
}

// bulk (T120): the stage of every brief still waiting in this queue, approved as a single approve would
async function approveAll() {
  const left = Q.list.filter(waiting);
  const items = [...new Map(left.map((b) => [`${b.owner}@${b.stage}`, { id: b.owner, stage: b.stage }])).values()];
  const name = whoName();
  if (!name || !items.length) return;
  const agent = left.filter((b) => b.status === "agent pick").length;
  if (!confirm(`Approve ${plural(left.length, "brief")} (${plural(items.length, "stage")}) as ${name}?` +
    (agent ? ` ${agent} of them have an agent pick: approving confirms it.` : "") + " The others are approved as they are, with no pick.")) return;
  const r = await fetch("/api/review/bulk", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ items, who: name }) });
  if (!r.ok) { toast(await r.text()); return; }
  const d = await r.json();
  toast(`${d.events.length} approved` + (d.skipped.length ? ` · ${d.skipped.length} skipped: ${d.skipped[0]}` : ""));
  Q.onChange?.();
  Q.details.clear();
  try { await loadSummary(); } catch (e) { toast(String(e.message || e)); }
  go(nextWaiting(1));
}

async function post(b, body) {
  const name = whoName();
  if (!name) return false;
  const r = await fetch("/api/review/asset/" + b.owner, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...body, stage: b.stage, who: name }) });
  if (!r.ok) { toast(await r.text()); return false; }
  Q.onChange?.();
  Q.details.delete(b.owner);
  try { await loadSummary(); } catch (e) { toast(String(e.message || e)); }
  await render(true);
  return true;
}

// -- full size: one candidate at a time (‹ › or swipe), next to a FF7 template or a reference if asked --
let LB = null;
function closeLightbox() { if (LB) { LB.el.remove(); LB = null; document.body.classList.remove("cv-open"); } }
function lightbox(ctx, c) {
  closeLightbox();
  const choices = [...(ctx.g?.templates || []), ...(ctx.g?.references || [])].filter((x) => x.full);
  LB = { el: h("div", { class: "q-lb", role: "dialog", "aria-label": "candidate full size" }), ctx, list: ctx.all.length ? ctx.all : [c], i: 0, choices,
    cmp: Math.min(+(sess.get("fs7.q.cmp") ?? -1), choices.length - 1) };
  LB.i = Math.max(0, LB.list.findIndex((x) => x.id === c.id));
  document.body.append(LB.el); document.body.classList.add("cv-open");
  drawLightbox();
}
function lbStep(d) { if (LB && LB.list.length > 1) { LB.i = (LB.i + d + LB.list.length) % LB.list.length; drawLightbox(); } }
function fig(thumb, full, label) {
  const img = h("img", { src: thumb || full, alt: label });
  if (thumb && thumb !== full) { const big = new Image(); big.onload = () => { img.src = full; }; big.src = full; }
  return h("figure", {}, h("a", { href: full, target: "_blank", title: "open the file" }, img), h("figcaption", {}, label));
}
function drawLightbox() {
  const c = LB.list[LB.i], el = LB.el, cmp = LB.choices[LB.cmp];
  el.innerHTML = "";
  const stage = h("div", { class: "q-lb-stage" + (cmp ? " split" : "") + ((c.size?.[0] || 0) > (c.size?.[1] || 0) ? " wide" : "") },
    fig(c.thumb, c.full, `${short(c)} · round ${c.round}${c.state ? " · " + c.state : ""}`), cmp ? fig(cmp.thumb, cmp.full, cmp.label) : null);
  let x0 = null;
  stage.addEventListener("touchstart", (e) => { x0 = e.touches.length === 1 ? e.touches[0].clientX : null; }, { passive: true });
  stage.addEventListener("touchend", (e) => { if (x0 === null) return; const dx = e.changedTouches[0].clientX - x0; x0 = null; if (Math.abs(dx) > 60) lbStep(dx < 0 ? 1 : -1); });
  const sel = LB.choices.length ? h("select", { onchange: (e) => { LB.cmp = +e.target.value; sess.set("fs7.q.cmp", String(LB.cmp)); drawLightbox(); } },
    h("option", { value: -1 }, "compare with…"), LB.choices.map((x, k) => h("option", { value: k, selected: k === LB.cmp }, x.label))) : null;
  el.append(h("div", { class: "q-lb-bar" },
    h("button", { onclick: () => lbStep(-1), "aria-label": "previous", disabled: LB.list.length < 2 }, "‹"),
    h("span", { class: "t" }, h("b", {}, short(c)), h("span", { class: "hint" }, ` ${LB.i + 1}/${LB.list.length}`)),
    h("button", { onclick: () => lbStep(1), "aria-label": "next", disabled: LB.list.length < 2 }, "›"),
    sel, h("button", { onclick: closeLightbox }, "Close")), stage);
}

// -- entry points (review.js routes #review/queue here) ----------------------------------------------
document.addEventListener("keydown", (e) => {
  if (!Q.active || e.target.matches?.("textarea, input, select")) return;
  if (LB) { if (e.key === "Escape") closeLightbox(); else if (e.key === "ArrowLeft") lbStep(-1); else if (e.key === "ArrowRight") lbStep(1); return; }
  if (e.key === "ArrowRight") { const b = nextWaiting(1); if (b) go(b); }
  else if (e.key === "ArrowLeft") { const b = nextWaiting(-1); if (b) go(b); }
});

export async function show(route = "", opts = {}) {
  Q.active = true;
  Q.onChange = opts.onChange || null;
  const list = $("#rv-list");
  if (!Q.all.length) list.innerHTML = '<p class="hint">loading the queue…</p>';
  try { await loadSummary(); } catch (e) { list.textContent = String(e.message || e); return; }
  if (!Q.active) return;
  const want = route && Q.all.find((b) => b.brief === route);
  if (want && !Q.list.includes(want)) { Q.seen.add(want.brief); if (Q.prio && want.priority !== Q.prio) { Q.prio = ""; store.set("fs7.q.prio", ""); } Q.list = Q.all.filter((b) => Q.seen.has(b.brief) && (!Q.prio || b.priority === Q.prio)); }
  await go(want ? want.brief : nextWaiting(1, null));
}

export function hide() { Q.active = false; Q.token++; closeLightbox(); }
