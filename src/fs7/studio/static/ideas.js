// FS7 studio: the Ideas board (T320). mod/ideas/*.toml grouped by status and kind; approve, reject, park, pick an
// option, set a status or comment. The studio's checkout is read-only, so every action goes to the NAS inbox
// ($FS7_WORK/ideas/inbox) and shows at once, marked "not synced"; `uv run fs7 ideas sync` in a task worktree folds
// the inbox into mod/ideas (docs/STUDIO.md "Ideas").
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const h = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") el.className = v; else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) el.append(kid.nodeType ? kid : String(kid));
    return el;
  };
  const toast = (msg) => { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); setTimeout(() => t.classList.remove("show"), 3500); };
  const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private */ } } };
  const OPEN = ["idea", "proposed", "approved", "building"];
  const LABEL = { snap: "Snap", plot: "plot", cameo: "Cameo", boss: "boss", joke: "joke", music: "music", naming: "naming", movie: "movie" };
  let DATA = null, kind = store.get("ideas.kind") || "", tag = "", q = "", onClose = null;

  // **bold**, *italic* and `code` in pitch text, safely
  function md(text) {
    const out = h("div", { class: "dz-pre" });
    // undo the source's hard wrapping: lines join into their paragraph unless they start a list item
    text = (text || "").split(/\n\s*\n/).map((para) => para.split("\n").reduce((acc, ln) =>
      acc === null ? ln.trim() : /^\s*(\d+\.|-) /.test(ln) ? acc + "\n" + ln.trim() : acc + " " + ln.trim(), null)).join("\n\n");
    const re = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g;
    let last = 0;
    for (const m of (text || "").matchAll(re)) {
      out.append(text.slice(last, m.index));
      const t = m[0];
      out.append(t.startsWith("**") ? h("b", {}, t.slice(2, -2)) : t.startsWith("`") ? h("code", {}, t.slice(1, -1)) : h("i", {}, t.slice(1, -1)));
      last = m.index + t.length;
    }
    out.append((text || "").slice(last));
    return out;
  }
  const who = () => (DATA && DATA.who) || store.get("review.who") || store.get("ideas.who") || "";

  async function load() {
    const r = await fetch("/api/ideas");
    DATA = await r.json();
    return DATA;
  }

  async function show(sub) {
    const m = $("#ideas-main");
    if (!DATA) m.replaceChildren(h("p", { class: "hint" }, "Reading mod/ideas…"));
    try { await load(); } catch (e) { m.replaceChildren(h("div", { class: "dz-err" }, "The Ideas board couldn't load: " + e)); return; }
    render();
    if (sub) sheet(decodeURIComponent(sub));
  }

  function render() {
    const m = $("#ideas-main");
    if (location.hash.split("/")[0] === "#ideas" && !$(".ib-sheet") && location.hash !== "#ideas") history.replaceState(null, "", "#ideas");
    if (DATA.error) { m.replaceChildren(h("div", { class: "dz-err" }, "mod/ideas couldn't be read: " + DATA.error)); return; }
    const all = DATA.ideas;
    const kinds = DATA.kinds.filter((k) => all.some((i) => i.kind === k));
    const tags = [...new Set(all.flatMap((i) => i.tags || []))].sort();
    const search = h("input", { type: "search", placeholder: "Search ideas", value: q });
    search.oninput = () => { q = search.value.trim().toLowerCase(); list(); };
    const name = h("input", { placeholder: "Your name", size: 9, value: who() });
    name.onchange = () => store.set("ideas.who", name.value.trim());
    const top = h("div", { class: "dz-top" },
      h("div", { class: "dz-row" }, h("div", { class: "dz-chips" }, [["", "every kind"], ...kinds.map((k) => [k, LABEL[k] || k])].map(([v, l]) =>
        h("button", { class: kind === v ? "on" : "", onclick: () => { kind = v; store.set("ideas.kind", v); render(); } }, l, h("span", { class: "n" }, all.filter((i) => !v || i.kind === v).length))))),
      h("div", { class: "dz-row" }, search,
        h("select", { onchange: (e) => { tag = e.target.value; list(); } }, h("option", { value: "" }, "any tag"), tags.map((t) => h("option", { value: t, selected: t === tag }, t))),
        DATA.who ? h("span", { class: "hint" }, "as " + DATA.who) : name,
        h("button", { class: "small", onclick: () => show() }, "Refresh")),
      h("div", { class: "dz-src" }, `mod/ideas/*.toml + the board's inbox (${DATA.inbox})`,
        DATA.pending ? h("b", { style: "color: var(--accent)" }, ` · ${DATA.pending} action(s) not synced into mod/ideas yet (•): an agent runs uv run fs7 ideas sync`) : " · everything synced"));
    m.replaceChildren(top, h("div", { id: "ib-list" }));
    list();
  }

  function list() {
    const el = $("#ib-list");
    const rows = DATA.ideas.filter((i) => (!kind || i.kind === kind) && (!tag || (i.tags || []).includes(tag)) &&
      (!q || JSON.stringify(i).toLowerCase().includes(q)));
    const out = [];
    const files = [...new Set(rows.map((i) => i.file))];
    for (const f of files) if (DATA.about[f] && (!kind || rows.some((i) => i.file === f))) out.push(h("div", { class: "ib-about" }, h("b", {}, f + ": "), DATA.about[f]));
    for (const st of DATA.statuses) {
      const group = rows.filter((i) => i.status === st);
      if (!group.length) continue;
      const det = h("details", { class: `ib-group id-${st}`, open: OPEN.includes(st) || q || tag ? true : null },
        h("summary", {}, `${st} (${group.length})`),
        h("div", { class: "dz-grid" }, group.map(card)));
      out.push(det);
    }
    el.replaceChildren(...(out.length ? out : [h("p", { class: "hint" }, "Nothing matches.")]));
  }

  function card(i) {
    const opts = i.options || [];
    return h("div", { class: `dz-card ib-card id-${i.status}`, onclick: () => sheet(i.id) },
      h("div", { class: "kind" }, (LABEL[i.kind] || i.kind) + ((i.tags || []).length ? " · " + i.tags.join(" · ") : "")),
      h("h4", {}, i.title, i.pending ? h("span", { class: "pill pending", title: "a board action not synced into mod/ideas yet" }, "not synced") : null),
      i.decision ? h("p", { class: "hint" }, i.decision + (i.quote ? ` — “${i.quote.slice(0, 90)}${i.quote.length > 90 ? "…" : ""}”` : "")) : null,
      !i.decision && i.pitch ? h("p", {}, i.pitch.length > 140 ? i.pitch.slice(0, 140) + "…" : i.pitch) : null,
      opts.length > 1 ? h("div", { class: "opts" }, opts.slice(0, 6).map((o, n) => [n ? " · " : "", o === (i.picked || i.recommended) ? h("b", {}, o) : o]), opts.length > 6 ? ` +${opts.length - 6}` : "") : null);
  }

  const refLink = (r) => {
    const [k, a, b] = r.split(":");
    const href = { condition: "#design/statuses", snap: `#design/snaps/${a}`, cameo: `#cameos/${a}`, movie: `#movies/${a}`, item: "#design/material",
      boss: "#design/bosses", cast: "#design/cast", music: `#music/${a}` }[k];
    return href ? h("a", { class: "chip", href, onclick: () => close(true) }, r) : h("span", { class: "chip" }, r);
  };

  async function act(i, body) {
    const w = who() || (DATA.who ? "" : prompt("Your name (for the record)") || "");
    if (w && !DATA.who) store.set("ideas.who", w);
    const r = await fetch(`/api/ideas/${encodeURIComponent(i.id)}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...body, who: w }) });
    if (!r.ok) { toast(await r.text()); return false; }
    toast("Saved to the inbox: shows now, lands in mod/ideas at the next fs7 ideas sync");
    await load();
    render();
    sheet(i.id);
    return true;
  }

  function close(keepHash) {
    const s = $(".ib-sheet");
    if (s) s.remove();
    document.removeEventListener("keydown", esc);
    if (!keepHash && location.hash.startsWith("#ideas/")) history.replaceState(null, "", "#ideas");
    if (onClose) { const f = onClose; onClose = null; f(); }
  }
  const esc = (e) => { if (e.key === "Escape") close(); };

  async function sheet(id, after) {
    if (!DATA) await load();
    if (after) onClose = after;
    const i = DATA.ideas.find((x) => x.id === id);
    if (!i) { toast("no idea " + id); return; }
    const old = $(".ib-sheet");
    if (old) old.remove();
    if (location.hash.split("/")[0] === "#ideas") history.replaceState(null, "", "#ideas/" + encodeURIComponent(id));
    const s = i.snap || {};
    const opts = i.options || [];
    let chosen = i.picked || i.recommended || opts[0] || "";
    const note = h("textarea", { placeholder: "Your words (kept as the decision's quote, or the comment)" });
    const optBox = opts.length > 1 ? h("div", { class: "ib-opts" }, opts.map((o) => {
      const lab = h("label", { class: o === chosen ? "on" : "" }, h("input", { type: "radio", name: "ib-opt", checked: o === chosen ? true : null, onchange: () => {
        chosen = o; for (const l of optBox.querySelectorAll("label")) l.classList.toggle("on", l === lab);
      } }), h("span", {}, o, o === i.recommended ? h("span", { class: "hint" }, "  ★ recommended") : null, o === i.picked ? h("span", { class: "hint" }, "  ✓ picked") : null));
      return lab;
    })) : null;
    const statusSel = h("select", {}, DATA.statuses.map((x) => h("option", { value: x, selected: x === i.status }, x)));
    const withOpt = () => (opts.length > 1 && chosen && chosen !== i.picked ? { option: chosen } : {});
    const box = h("div", { class: "box" },
      h("button", { class: "close small", onclick: () => close() }, "✕"),
      h("div", { class: "kind hint" }, `${LABEL[i.kind] || i.kind} · ${i.id} · mod/ideas/${i.file}`),
      h("h2", {}, i.title),
      h("div", { class: "dz-links" }, h("span", { class: `pill id-${i.status}` }, i.status), (i.tags || []).map((t) => h("span", { class: "chip" }, t))),
      i.pending ? h("div", { class: "ib-pending" }, "Not synced into mod/ideas yet (agents see it after uv run fs7 ideas sync): ",
        i.pending.map((e) => h("div", {}, `${e.time} ${e.who}: ${e.action}${e.option ? " " + e.option : ""}${e.status ? " " + e.status : ""}${e.text ? " — “" + e.text + "”" : ""}`))) : null,
      i.decision ? h("div", { class: "ib-hist" }, h("b", {}, i.decision), i.by || i.decided ? h("span", { class: "hint" }, ` (${[i.by, i.decided].filter(Boolean).join(", ")})`) : null,
        i.quote ? h("div", {}, "“" + i.quote + "”") : null) : null,
      i.pitch ? md(i.pitch) : null,
      s.ff7 ? h("p", {}, h("span", { class: "lbl" }, "FF7"), s.ff7 + (s.ff7_does ? ": " : ""), s.ff7_does ? md(s.ff7_does) : null) : null,
      s.gag && !(i.pitch || "").startsWith(s.gag) ? h("div", {}, h("span", { class: "lbl" }, "the gag"), md(s.gag)) : null,
      s.build ? h("div", {}, h("span", { class: "lbl" }, "build"), md(s.build)) : null,
      s.help ? h("p", {}, h("span", { class: "lbl" }, "help"), s.help) : null,
      s.alternate ? h("div", {}, h("span", { class: "lbl" }, "alternate"), md(s.alternate)) : null,
      (s.extra || []).map((x) => md(x)),
      optBox ? [h("h3", {}, "Options"), optBox] : null,
      h("h3", {}, "Decide"),
      h("div", { class: "ib-act" }, note),
      h("div", { class: "ib-act" },
        h("button", { class: "ok", onclick: () => act(i, { action: "approve", text: note.value, ...withOpt() }) }, opts.length > 1 ? `Approve (${chosen || "as pitched"})` : "Approve"),
        h("button", { class: "no", onclick: () => act(i, { action: "reject", text: note.value }) }, "Reject"),
        h("button", { class: "park", onclick: () => act(i, { action: "park", text: note.value }) }, "Park"),
        opts.length > 1 ? h("button", { onclick: () => chosen ? act(i, { action: "pick", option: chosen, text: note.value }) : toast("pick an option first") }, "Pick option only") : null,
        h("button", { onclick: () => note.value.trim() ? act(i, { action: "comment", text: note.value }) : toast("write the comment first") }, "Comment")),
      h("div", { class: "ib-act" }, h("span", { class: "hint" }, "or set the status:"), statusSel, h("button", { class: "small", onclick: () => act(i, { action: "status", status: statusSel.value, text: note.value }) }, "Set")),
      (i.comment || []).length ? [h("h3", {}, "Comments"), i.comment.map((c) => h("div", { class: "ib-hist" }, h("span", { class: "hint" }, `${c.date} ${c.who}: `), c.text))] : null,
      h("h3", {}, "Where it comes from"),
      i.source ? h("p", { class: "hint" }, i.source) : null,
      (i.tasks || []).length ? h("p", { class: "hint" }, "tasks: " + i.tasks.join(", ")) : null,
      (i.refs || []).length ? h("div", { class: "dz-links" }, h("span", { class: "lbl" }, "about"), i.refs.map(refLink)) : null,
      (i.links || []).length ? h("div", { class: "dz-links" }, h("span", { class: "lbl" }, "links"), i.links.map((l) => l.startsWith("#") ? h("a", { class: "chip", href: l, onclick: () => close(true) }, l) : h("span", { class: "chip mono" }, l))) : null,
      i.updated ? h("p", { class: "dz-src" }, "last decision folded in: " + i.updated) : null);
    const wrap = h("div", { class: "ib-sheet", onclick: (e) => { if (e.target === wrap) close(); } }, box);
    document.body.append(wrap);
    document.addEventListener("keydown", esc);
  }

  window.FS7ideas = { show, sheet };
})();
