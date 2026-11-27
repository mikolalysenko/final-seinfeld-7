// Studio review of recorded spell casts. Rows use the game's permanent spell IDs.
const url = "/api/review/spells";
const labels = { unreviewed: "Unreviewed", approved: "Approved", changes: "Changes requested" };
const drafts = new Map(), saving = new Set();
let rows = [], reviewer = "", current = null, active = false, request = 0, wired = false;
let side = "mod", speed = 1;
const link = (id) => "#review/spells/" + id;
const button = (text, run, attrs = {}) => h("button", { type: "button", ...attrs, onclick: run }, text);
const timeLabel = (s) => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
function localName() { try { return localStorage.getItem("fs7.who") || ""; } catch { return ""; } }

function matches() {
  const q = $("#sp-search").value.trim().toLowerCase();
  const kind = $("#sp-kind").value, status = $("#sp-filter").value;
  return rows.filter((r) => (!kind || kind === r.kind) && (!status || status === r.status) &&
    (!q || [r.name, r.original, r.coupon, r.materia, String(r.id)].some((s) => s.toLowerCase().includes(q))));
}

function browse(open) {
  $("#sp-list").classList.toggle("open", open);
  $("#sp-browse").setAttribute("aria-expanded", String(open));
  $("#sp-browse").textContent = open ? "Close list" : "Browse spells";
}

function list(visible) {
  const approved = rows.filter((r) => r.status === "approved").length;
  $("#sp-count").textContent = approved + " of " + rows.length + " approved";
  $("#sp-meter").max = rows.length || 1; $("#sp-meter").value = approved;
  $("#sp-results").textContent = visible.length + (visible.length === 1 ? " spell" : " spells");
  $("#sp-list").replaceChildren(...visible.map((r) => h("a", { href: link(r.id), class: "sp-entry",
    "aria-current": String(current === r.id), title: r.name + " · " + labels[r.status], onclick: () => browse(false) },
    h("span", {}, h("strong", {}, r.name), h("small", {}, r.original)),
    r.status === "unreviewed" ? null : h("span", { class: "sp-marker sp-" + r.status,
      "aria-label": labels[r.status] }, r.status === "approved" ? "✓" : "↺"))));
}

function clearFilters() {
  for (const key of ["search", "kind", "filter"]) $("#sp-" + key).value = "";
}

function player(row) {
  const host = h("div", {});
  function draw() {
    const take = row.media[side];
    const sides = h("div", { class: "sp-sides", "aria-label": "Recording" },
      ...[["mod", "Seinfeld"], ["original", "Original FF7"]].map(([key, name]) =>
        button(name, () => { side = key; draw(); }, { "aria-pressed": String(side === key), class: side === key ? "on" : "" })));
    const bar = h("div", { class: "sp-transport" }, sides);
    if (!take) {
      host.replaceChildren(bar, h("div", { class: "sp-screen sp-empty" }, "No recording available for this version."));
      return;
    }
    const video = h("video", { controls: true, playsinline: true, preload: "metadata", poster: take.poster,
      src: take.video, "aria-label": row.name + (side === "mod" ? " Seinfeld cast" : " original FF7 cast") });
    video.playbackRate = speed;
    const rates = h("select", { "aria-label": "Playback speed", onchange: (e) => {
      speed = Number(e.target.value); video.playbackRate = speed;
    } }, ...[0.25, 0.5, 1, 1.5, 2].map((n) => h("option", { value: n, selected: speed === n }, n + "×")));
    const feedback = h("div", { role: "status", class: "sp-feedback" });
    video.addEventListener("error", () => { feedback.textContent = "The recording could not be loaded. Reload this page to try again."; });
    const jump = take.highlight == null ? null : button("Jump to effect", async () => {
      try {
        video.currentTime = Math.max(0, take.highlight - 0.15);
        await video.play();
      } catch { feedback.textContent = "Press Play to start the recording."; }
    });
    bar.append(h("span", { class: "sp-muted" }, timeLabel(take.seconds) + (take.build ? " · Build " + take.build : "")));
    host.replaceChildren(bar, h("div", { class: "sp-panel sp-screen" }, video),
      h("div", { class: "sp-transport" }, jump, h("label", {}, "Speed", rates)), feedback);
  }
  draw();
  return host;
}

function reviewForm(row) {
  const note = h("textarea", { rows: 2, "aria-label": "Review note", placeholder: "Leave a note about this cast",
    oninput: (e) => drafts.set(row.id, e.target.value) });
  note.value = drafts.get(row.id) || "";
  const name = h("input", { value: reviewer || localName(), autocomplete: "name", size: 18,
    onchange: () => { try { localStorage.setItem("fs7.who", name.value.trim()); } catch {} } });
  const message = h("div", { role: "status", class: "sp-feedback" });
  const controls = h("div", { class: "sp-buttons" });
  async function save(action) {
    if (saving.has(row.id)) return;
    if ((!reviewer && !name.value.trim()) || (action !== "approved" && !note.value.trim())) {
      message.textContent = !reviewer && !name.value.trim() ? "Enter your name to save." : "Enter a review note.";
      (!reviewer && !name.value.trim() ? name : note).focus(); return;
    }
    const body = { action, version: row.version, text: note.value.trim(), who: reviewer || name.value.trim() };
    saving.add(row.id);
    for (const b of controls.children) b.disabled = true;
    message.textContent = "Saving…";
    try {
      const response = await fetch(url + "/" + row.id, { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
      if (!response.ok) throw new Error(await response.text());
      const event = await response.json();
      row.history.unshift(event);
      if (event.status) { row.status = event.status; row.stale = false; }
      if ((drafts.get(row.id) || "").trim() === body.text) drafts.delete(row.id);
      toast("Review saved");
      if (active && current === row.id) {
        const visible = matches();
        if (visible.some((r) => r.id === current)) {
          list(visible);
          $("#sp-detail .sp-review").replaceWith(reviewForm(row));
        } else select(null, true);
      } else if (active) list(matches());
    } catch (e) { message.textContent = e.message; }
    finally {
      saving.delete(row.id);
      for (const b of controls.children) b.disabled = b.classList.contains("approve") && !row.media.mod;
    }
  }
  const edit = (label, action, disabled = false) => button(label, () => save(action), {
    class: action === "approved" ? "approve" : action, disabled });
  controls.append(edit("Approve", "approved", !row.media.mod), edit("Request changes", "changes"), edit("Save note", "note"));
  const history = h("ul", { class: "sp-history", "aria-label": "Review history" },
    ...row.history.map((e) => h("li", {}, h("strong", {}, e.who), " · ",
      h("span", { class: "sp-muted" }, (labels[e.status] || "Note") + " · " + new Date(e.time).toLocaleString()),
      e.text ? h("p", {}, e.text) : null)));
  return h("section", { class: "sp-review sp-panel" },
    h("div", { class: "sp-review-head" }, h("h3", {}, "Review this cast"),
      h("span", { class: "sp-status " + row.status }, labels[row.status])),
    row.stale ? h("p", { class: "sp-feedback" }, "This cast has changed since its last review.") : null,
    note, reviewer ? null : h("label", {}, "Reviewer", name), controls, message, history);
}

function select(id, updateAddress) {
  const visible = matches();
  const row = visible.find((r) => r.id === id) || visible[0];
  current = row?.id ?? null;
  if (updateAddress || (id !== null && current !== id)) history.replaceState(null, "", row ? link(row.id) : "#review/spells");
  list(visible);
  const detail = $("#sp-detail");
  if (!row) {
    detail.replaceChildren(h("p", {}, "No spells match these filters."), button("Clear filters", () => { clearFilters(); select(null, true); }));
    return;
  }
  const i = visible.indexOf(row);
  const nav = h("nav", { class: "sp-nav", "aria-label": "Step through matching spells" },
    i > 0 ? h("a", { href: link(visible[i - 1].id), "aria-label": "Previous spell" }, "← Previous") : null,
    i + 1 < visible.length ? h("a", { href: link(visible[i + 1].id), "aria-label": "Next spell" }, "Next →") : null);
  const info = h("aside", { class: "sp-panel sp-info" },
    h("h3", {}, "Animation"), h("p", {}, row.visual),
    h("dl", {}, h("dt", {}, "Coupon"), h("dd", {}, row.coupon, row.coupon_help ? h("div", { class: "sp-muted" }, row.coupon_help) : null),
      row.coupon === row.materia ? null : h("dt", {}, "FF7 materia"),
      row.coupon === row.materia ? null : h("dd", {}, row.materia)));
  detail.replaceChildren(h("div", { class: "sp-title" }, h("div", {}, h("h2", {}, row.name),
    h("div", { class: "sp-muted" }, row.original + " · " + row.kind),
    row.help ? h("p", {}, row.help) : null), nav),
    h("div", { class: "sp-content" }, player(row), h("div", {}, info, reviewForm(row))));
  const selected = $("#sp-list a[aria-current=true]");
  const catalog = $("#sp-list");
  if (selected && catalog.clientHeight) {
    const top = selected.getBoundingClientRect().top - catalog.getBoundingClientRect().top;
    if (top < 0 || top + selected.offsetHeight > catalog.clientHeight) catalog.scrollTop += top - catalog.clientHeight / 3;
  }
}

function wire() {
  if (wired) return;
  wired = true;
  for (const k of ["search", "kind", "filter"]) $("#sp-" + k).addEventListener(k === "search" ? "input" : "change",
    () => { select(current, true); if (k === "search") browse(true); });
  $("#sp-browse").onclick = () => browse(!$("#sp-list").classList.contains("open"));
  // Studio tabs can change without a hashchange. Stop sound when the panel closes.
  const panel = $("#spell-review").closest("[data-panel]");
  new MutationObserver(() => { if (panel.hidden) hide(); }).observe(panel, { attributes: true, attributeFilter: ["hidden"] });
}

export async function show(key) {
  wire();
  const entering = !active;
  active = true;
  const token = ++request;
  const message = $("#sp-message");
  if (entering || !rows.length) {
    message.textContent = "Loading spell casts…"; $("#sp-workspace").hidden = true;
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(await response.text());
      const data = await response.json();
      if (!active || token !== request) return;
      rows = data.spells; reviewer = data.who;
    } catch (e) { if (token === request) message.replaceChildren("Could not load spell casts. ", button("Retry", () => { active = false; show(key); }, { title: e.message })); return; }
  }
  if (token !== request) return;
  const id = key == null ? null : Number(key);
  if (key != null && !rows.some((r) => String(r.id) === key)) {
    message.replaceChildren("Unknown spell. ", h("a", { href: "#review/spells" }, "Open the catalogue"));
    $("#sp-workspace").hidden = true; return;
  }
  if (id !== null && !matches().some((r) => r.id === id)) clearFilters();
  message.textContent = ""; $("#sp-workspace").hidden = false;
  select(id ?? current, false);
}

export function hide() {
  active = false; request++;
  $("#sp-detail video")?.pause();
}
