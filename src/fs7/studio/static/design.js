// FS7 studio: the Design tab (T320). Every character swap, condition, Snap!, Cameo, boss, Material/Bit/Stuff name and
// movie, generated live by the server from the repo's sources (fs7.studio.design), with links to the models, review
// cards, Cameo and Snap clips, and the ideas (mod/ideas) about each one.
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
  const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private */ } } };
  const SECTIONS = [["cast", "Cast"], ["statuses", "Statuses"], ["snaps", "Snaps"], ["cameos", "Cameos"], ["bosses", "Bosses"], ["material", "Coupons, Bits, Stuff"], ["movies", "Movies"]];
  let DATA = null, BOARD = null, boardLoading = null, sec = store.get("design.sec") || "cast", q = "", chip = "", who = "";

  // -- the review board's pictures and statuses, fetched once, filled in where an asset is linked
  function loadBoard() {
    if (BOARD || boardLoading) return boardLoading;
    boardLoading = fetch("/api/review/board").then((r) => r.json()).then((d) => {
      BOARD = {};
      for (const a of d.assets || []) BOARD[a.id] = a;
      fillAssets();
    }).catch(() => { BOARD = {}; });
    return boardLoading;
  }
  function fillAssets() {
    if (!BOARD) return;
    for (const el of document.querySelectorAll("#design-main [data-asset]:not([data-filled])")) {
      const a = BOARD[el.dataset.asset];
      el.dataset.filled = "1";
      if (!a) continue;
      const t = (a.thumbs && (a.thumbs.current || a.thumbs.original)) || {};
      const img = el.querySelector("img");
      if (t.img && img) img.src = t.img;
      const p = el.querySelector(".pill");
      if (p) { p.textContent = a.label || a.status || ""; p.className = "pill st-" + (a.stale ? "stale" : a.status || "none"); p.title = a.stale || a.label || ""; }
    }
  }
  const asset = (a) => h("a", { class: "dz-asset", href: "#review/" + a.id, "data-asset": a.id, title: `${a.id}: ${a.title} (review card)` },
    h("img", { alt: "", loading: "lazy" }), h("span", { class: "pill" }, "…"), h("span", { class: "t" }, a.title.replace(/ \(.*\)$/, "")));
  const modelLink = (a) => {
    const m = a.id.match(/\/(battle|field)\/(.+)$/);
    return m && !a.id.startsWith("summon/") ? h("a", { class: "btn small", href: `#models/${m[1]}/${m[2]}`, title: "the 3D viewer: FF7's next to the mod's" }, `3D ${m[2]}`) : null;
  };
  const ideaBadge = (i) => h("a", { class: `dz-idea id-${i.status}${i.pending ? " pending" : ""}`, href: "#ideas/" + i.id, title: `${i.title} (${i.status}${i.pending ? ", not synced yet" : ""})`,
    onclick: (e) => { if (window.FS7ideas) { e.preventDefault(); window.FS7ideas.sheet(i.id, show); } } }, `${i.status}: ${i.name || i.title}`);
  const ideas = (rows) => rows && rows.length ? h("div", { class: "dz-links" }, h("span", { class: "lbl" }, "ideas"), rows.map(ideaBadge)) : null;
  const unwrap = (t) => (t || "").split(/\n\s*\n/).map((para) => para.split("\n").reduce((acc, ln) =>
    acc === null ? ln.trim() : /^\s*(\d+\.|-) /.test(ln) ? acc + "\n" + ln.trim() : acc + " " + ln.trim(), null)).join("\n\n").replace(/\*\*(.+?)\*\*|\*(.+?)\*/g, "$1$2");
  const txt = (o) => JSON.stringify(o).toLowerCase();
  const match = (o) => !q || txt(o).includes(q);

  async function show(sub) {
    if (sub) {
      const [section, filter] = sub.split("/");
      if (SECTIONS.some(([key]) => key === section)) sec = section;
      if (section === "snaps" && filter) who = filter;
      if (section === "material") { chip = filter === "coupons" ? "Coupons" : ""; q = ""; }
    }
    const m = $("#design-main");
    if (!DATA) m.replaceChildren(h("p", { class: "hint" }, "Reading the sources…"));
    try {
      const r = await fetch("/api/design");
      DATA = await r.json();
    } catch (e) { m.replaceChildren(h("div", { class: "dz-err" }, "The Design tab couldn't load: " + e)); return; }
    render();
    loadBoard();
  }

  function setHash() {
    const filter = sec === "material" && chip === "Coupons" ? "/coupons" : "";
    const want = "#design/" + sec + (sec === "snaps" && who ? "/" + who : filter);
    if (location.hash !== want) history.replaceState(null, "", want);
  }

  function chips(options, cur, set) {
    return h("div", { class: "dz-chips" }, options.map(([v, label, n]) => h("button", { class: cur === v ? "on" : "", onclick: () => set(v) }, label, n !== undefined ? h("span", { class: "n" }, n) : null)));
  }

  function render() {
    store.set("design.sec", sec);
    setHash();
    const m = $("#design-main");
    if (DATA.error) { m.replaceChildren(h("div", { class: "dz-err" }, DATA.error)); return; }
    const S = DATA.sections[sec] || {};
    const search = h("input", { type: "search", placeholder: "Search this section", value: q });
    search.oninput = () => { q = search.value.trim().toLowerCase(); body(); };
    const top = h("div", { class: "dz-top" },
      h("div", { class: "dz-row" }, chips(SECTIONS.map(([k, l]) => [k, l]), sec, (v) => { sec = v; chip = ""; render(); })),
      h("div", { class: "dz-row" }, search, h("button", { class: "small", onclick: () => show(), title: "read the sources again" }, "Refresh")),
      h("div", { id: "dz-filters", class: "dz-row" }),
      h("div", { class: "dz-src" }, `From ${(S.sources || []).join(", ")} · generated ${DATA.generated}` + (DATA.ideas_error ? "" : " · ideas from mod/ideas + the board's inbox")));
    const list = h("div", { id: "dz-body" });
    m.replaceChildren(top, DATA.ideas_error ? h("div", { class: "dz-err" }, DATA.ideas_error) : "", list);
    body();
  }

  function body() {
    const S = DATA.sections[sec] || {};
    const list = $("#dz-body"), filters = $("#dz-filters");
    filters.replaceChildren();
    if (S.error) { list.replaceChildren(h("div", { class: "dz-err" }, `This section couldn't be generated: ${S.error}\n\nSources: ${(S.sources || []).join(", ")}`)); return; }
    list.replaceChildren(...({ cast, statuses, snaps, cameos, bosses, material, movies }[sec](S, filters)));
    fillAssets();
  }

  // -- cast
  function cast(S, filters) {
    const groups = S.groups || [];
    const counts = Object.fromEntries(groups.map((g) => [g, S.rows.filter((r) => r.group === g).length]));
    filters.append(chips([["", "everyone"], ...groups.map((g) => [g, g, counts[g]])], chip, (v) => { chip = v; body(); }));
    const out = [];
    for (const g of groups) {
      if (chip && chip !== g) continue;
      const rows = S.rows.filter((r) => r.group === g && match(r));
      if (!rows.length) continue;
      out.push(h("h3", {}, g), h("div", { class: "dz-grid" }, rows.map((r) => h("div", { class: "dz-card" },
        h("h4", {}, r.name, h("span", { class: "ff7" }, r.ff7 + (r.word && r.word !== r.name ? ` · "${r.word}" in the text` : ""))),
        r.note ? h("p", {}, r.note) : null,
        r.identity ? h("p", {}, h("span", { class: "lbl" }, "battle"), r.identity) : null,
        r.weapon ? h("p", {}, h("span", { class: "lbl" }, "weapons"), r.weapon) : null,
        r.snaps ? h("p", {}, h("span", { class: "lbl" }, "Snaps"), r.snaps, " ", h("a", { href: "#design/snaps/" + r.key, onclick: (e) => { e.preventDefault(); sec = "snaps"; who = r.key; render(); } }, "all ›")) : null,
        r.cine && r.cine.turn ? h("a", { href: r.cine.sheet || r.cine.turn, target: "_blank", title: "the movie cast's turntable (fs7 cine castsheet)" }, h("img", { class: "dz-turn", src: r.cine.turn, loading: "lazy", alt: "turntable" })) : null,
        r.assets && r.assets.length ? h("div", { class: "dz-links" }, r.assets.map(asset)) : null,
        h("div", { class: "dz-links" }, (r.assets || []).map(modelLink).filter(Boolean).slice(0, 4),
          r.cine ? h("a", { class: "btn small", href: "#movies", title: "movie cast: mod/movies/cast/" + r.cine.name + ".cine.json" }, "movie cast") : null,
          r.cameo ? h("a", { class: "btn small", href: "#cameos/" + r.cameo }, "Cameo clip") : null),
        ideas(r.ideas)))));
    }
    return out.length ? out : [h("p", { class: "hint" }, "Nothing matches.")];
  }

  // -- statuses
  function statuses(S, filters) {
    const nrev = S.rows.filter((r) => r.revisit).length;
    filters.append(chips([["", "all 26"], ["revisit", "to revisit", nrev]], chip, (v) => { chip = v; body(); }));
    const rows = S.rows.filter((r) => (!chip || r.revisit) && match(r));
    return [h("div", { class: "dz-grid" }, rows.map((r) => h("div", { class: "dz-card" + (r.revisit ? " id-parked" : "") },
      h("h4", {}, r.name, h("span", { class: "ff7" }, r.ff7 + (r.short ? ` · short: ${r.short}` : "")), r.revisit ? h("span", { class: "dz-flag" }, "to revisit") : null,
        r.applied && r.applied !== r.name ? h("span", { class: "dz-flag", title: "tools/conditions.py hasn't run since the name changed" }, "text still says " + r.applied) : null),
      r.what ? h("p", {}, r.what) : null,
      r.inflicted ? h("p", {}, h("span", { class: "lbl" }, "from"), r.inflicted) : null,
      r.cured ? h("p", {}, h("span", { class: "lbl" }, "cured"), r.cured) : null,
      r.links.length ? h("div", { class: "dz-links" }, h("span", { class: "lbl" }, "names it"), r.links.map((l) =>
        h("a", { class: "chip", href: l.table === "bit" ? "#battle/spells/" + l.n : "#text/" + (l.table === "item" ? 19 : l.table === "peeve" ? 23 : 17), title: `${l.ff7}: ${l.help} (mod/text/peeves.toml [${l.table}.${l.n}])` }, l.name))) : null,
      ideas(r.ideas))))];
  }

  // -- snaps
  function snaps(S, filters) {
    const all = S.party.flatMap((p) => p.slots.map((s) => ({ ...s, who: p.who, person: p.name })));
    const state = (s) => s.pitch ? s.pitch.status : s.built ? "built" : "none";
    const kinds = [["", "all", all.length], ["built", "built", all.filter((s) => state(s) === "built").length],
      ["building", "building", all.filter((s) => state(s) === "building").length], ["approved", "approved", all.filter((s) => state(s) === "approved").length],
      ["proposed", "pitched", all.filter((s) => state(s) === "proposed").length], ["clip", "has a clip", all.filter((s) => s.clip).length],
      ["alts", "with parked alternatives", all.filter((s) => s.others.length).length]];
    const pick = h("select", { onchange: (e) => { who = e.target.value; setHash(); body(); } }, h("option", { value: "" }, "every character"),
      S.party.map((p) => h("option", { value: p.who, selected: p.who === who || p.name.toLowerCase().replace(/ /g, "-") === who }, p.name)));
    filters.append(pick, chips(kinds, chip, (v) => { chip = v; body(); }));
    const wantWho = (p) => !who || p.who === who || p.name.toLowerCase().replace(/ /g, "-") === who;
    const out = [];
    for (const p of S.party) {
      if (!wantWho(p)) continue;
      const rows = p.slots.filter((s) => match(s) && (!chip || (chip === "clip" ? s.clip : chip === "alts" ? s.others.length : state(s) === chip)));
      if (!rows.length) continue;
      out.push(h("h3", {}, p.name, h("span", { class: "hint" }, `  ${p.slots.filter((s) => s.built).length} of ${p.slots.length} built`)),
        h("div", { class: "dz-snaps" }, rows.map((s) => snapRow(s, p))));
    }
    return out.length ? out : [h("p", { class: "hint" }, "Nothing matches.")];
  }
  function snapRow(s, p) {
    const pt = s.pitch;
    const vid = h("div");
    const playBtn = s.clip ? h("button", { class: "small", onclick: () => {
      vid.replaceChildren(h("video", { src: s.clip.video + "?t=" + encodeURIComponent(s.clip.recorded || ""), controls: true, autoplay: true, loop: true, playsinline: true, muted: false }));
    } }, "▶ clip") : null;
    const nameNow = s.ingame || "—";
    const changing = pt && pt.name && pt.name !== s.ingame;
    return h("div", { class: `dz-snap id-${pt ? pt.status : s.built ? "built" : "idea"}` },
      h("div", { class: "slot" }, s.slot.startsWith("slots:") ? "slots" : s.slot, h("small", {}, s.ff7)),
      h("div", {},
        h("div", {}, h("b", {}, pt ? pt.name : nameNow), " ",
          pt ? h("span", { class: `pill id-${pt.status}${pt.pending ? " pending" : ""}` }, pt.status) : null, " ",
          s.built ? h("span", { class: "dz-flag good", title: "mod/limits has a [snap] look for this slot" }, "custom in game") : h("span", { class: "dz-flag muted" }, "FF7's attack in game"), " ",
          pt && pt.risk && pt.risk !== "built" ? h("span", { class: "hint" }, "risk " + pt.risk) : null),
        h("p", { class: "hint" }, "in game now: ", h("b", {}, nameNow), changing ? ` → ${pt.name}` : "", s.limit != null ? ` (KERNEL ${s.limit})` : ""),
        pt && pt.summary ? h("p", {}, pt.summary) : null,
        pt && pt.decision ? h("p", { class: "hint" }, pt.decision, pt.quote ? ` — “${pt.quote}”` : "") : null,
        pt ? h("details", {}, h("summary", {}, "the pitch"),
          pt.gag ? h("div", { class: "dz-pre" }, unwrap(pt.gag)) : null,
          pt.options.length > 1 ? h("p", {}, h("span", { class: "lbl" }, "names"), pt.options.map((o, n) => [n ? " · " : "", o === pt.recommended ? h("b", {}, o) : o])) : null,
          pt.help ? h("p", {}, h("span", { class: "lbl" }, "help"), pt.help) : null,
          pt.alternate ? h("p", {}, h("span", { class: "lbl" }, "alternate"), unwrap(pt.alternate)) : null) : null,
        h("div", { class: "dz-links" }, playBtn,
          s.key ? h("a", { class: "btn small", href: "#snaps/" + s.key, title: "the Snaps tab: FF7 next to the mod, record again" }, s.clip ? `Snaps tab (${(s.clip.recorded || "").slice(5, 16).replace("T", " ")})` : "Snaps tab: not recorded") : null,
          pt ? h("button", { class: "small", onclick: () => window.FS7ideas && window.FS7ideas.sheet(pt.id, show) }, "decide…") : null,
          s.others.length ? h("span", { class: "lbl" }, "alternatives") : null, s.others.map(ideaBadge)),
        vid));
  }

  // -- cameos, bosses
  function cameos(S, filters) {
    filters.append(chips([["", "all 16"], ["reshot", "re-shot", S.rows.filter((r) => r.reshot).length], ["clip", "has a clip", S.rows.filter((r) => r.clip).length]], chip, (v) => { chip = v; body(); }));
    const rows = S.rows.filter((r) => match(r) && (!chip || (chip === "reshot" ? r.reshot : r.clip)));
    return [S.warning ? h("p", { class: "warn" }, "mod/summons: " + S.warning) : "", h("div", { class: "dz-grid" }, rows.map((r) => {
      const vid = h("div");
      return h("div", { class: "dz-card" },
        h("h4", {}, r.name, h("span", { class: "ff7" }, r.ff7), r.reshot ? h("span", { class: "dz-flag good" }, "re-shot") : h("span", { class: "dz-flag muted" }, "FF7's creature")),
        r.banner || r.attack ? h("p", {}, h("span", { class: "lbl" }, "attack"), r.banner || r.attack) : null,
        r.joke ? h("details", {}, h("summary", {}, r.joke.slice(0, 90) + (r.joke.length > 90 ? "…" : "")), h("div", { class: "dz-pre" }, r.joke)) : null,
        h("div", { class: "dz-links" }, asset({ id: r.asset, title: "review card" }),
          r.clip ? h("button", { class: "small", onclick: () => vid.replaceChildren(h("video", { src: r.clip.video, controls: true, autoplay: true, loop: true, playsinline: true })) }, "▶ clip") : null,
          h("a", { class: "btn small", href: "#cameos/" + r.key }, r.clip ? "Cameos tab" : "Cameos tab: not recorded"),
          r.toml.map((t) => h("span", { class: "hint mono" }, t))),
        vid, ideas(r.ideas));
    }))];
  }
  function bosses(S, filters) {
    filters.append(chips([["", "all"], ["ingame", "named in game", S.rows.filter((r) => r.ingame).length]], chip, (v) => { chip = v; body(); }));
    const rows = S.rows.filter((r) => match(r) && (!chip || r.ingame));
    return [h("div", { class: "dz-grid" }, rows.map((r) => h("div", { class: "dz-card" },
      h("h4", {}, r.cameo, h("span", { class: "ff7" }, `${r.ff7}${r.where ? " · " + r.where : ""}`)),
      r.joke ? h("p", {}, r.joke) : null,
      r.assets.length ? h("div", { class: "dz-links" }, r.assets.map(asset)) : h("p", { class: "hint" }, "no review card"),
      h("div", { class: "dz-links" }, r.assets.slice(0, 3).map((a) => h("a", { class: "btn small", href: `#models/battle/${a.id.split("/").pop()}` }, "3D " + a.id.split("/").pop()))),
      ideas(r.ideas))))];
  }

  // -- Material, Bits, Stuff
  function material(S, filters) {
    const tables = [...new Set(S.rows.map((r) => r.table))];
    const nflag = S.rows.filter((r) => r.flagged).length;
    filters.append(chips([["", "all"], ...tables.map((t) => [t, t, S.rows.filter((r) => r.table === t).length]), ["flagged", "flagged", nflag]], chip, (v) => { chip = v; setHash(); body(); }));
    const rows = S.rows.filter((r) => match(r) && (!chip || (chip === "flagged" ? r.flagged : r.table === chip)));
    const term = S.term || {};
    return [term.one ? h("p", { class: "hint" }, `Coupons: one ${term.one.toLowerCase()}` + (term.alt?.length ? ` (alternatives: ${term.alt.join(", ")})` : "")) : "",
      h("p", { class: "hint" }, Object.entries(S.categories || {}).map(([color, category]) => `${color}: ${category.name}`).join(" · ")),
      h("table", { class: "dz-table" }, h("thead", {}, h("tr", {}, h("th", {}, "FF7"), h("th", {}, "FS7"), h("th", {}, "Help and battle effect"), h("th", { class: "hide-sm" }, "alternatives / why kept"))),
        h("tbody", {}, rows.slice(0, 600).map((r) => h("tr", {},
          h("td", {}, r.ff7, h("div", { class: "alt" }, r.table + (r.n !== null ? " " + r.n : ""))),
          h("td", {}, h("b", {}, r.name), r.flagged ? [" ", h("span", { class: "dz-flag" }, "flagged")] : null, r.ideas.length ? h("div", {}, r.ideas.map(ideaBadge)) : null),
          h("td", {}, r.help, r.visual ? h("div", { class: "alt" }, r.visual, " ", h("a", { href: "#review/spells/" + r.n }, "Review cast")) : null),
          h("td", { class: "hide-sm alt" }, (r.alt || []).join(" · "), r.keep ? h("div", {}, r.keep) : null)))))];
  }

  // -- movies
  function movies(S, filters) {
    const st = ["cine", "spec", "not started", "keeps FF7's"];
    filters.append(chips([["", "all"], ...st.map((s) => [s, s, S.rows.filter((r) => r.state === s).length])], chip, (v) => { chip = v; body(); }));
    const rows = S.rows.filter((r) => match(r) && (!chip || r.state === chip));
    return [h("table", { class: "dz-table" }, h("thead", {}, h("tr", {}, h("th", {}, "movie"), h("th", {}, "state"), h("th", { class: "hide-sm" }, "keyframe briefs"), h("th", {}, "ideas"))),
      h("tbody", {}, rows.map((r) => h("tr", {},
        h("td", {}, h("a", { href: "#movies/" + r.name }, r.name)),
        h("td", {}, h("span", { class: "dz-flag " + (r.state === "cine" ? "good" : r.state === "not started" ? "" : "muted") }, r.state), r.cuts ? h("span", { class: "hint" }, ` ${r.cuts} cut files`) : null),
        h("td", { class: "hide-sm" }, r.keyframes || ""),
        h("td", {}, r.ideas.map(ideaBadge))))))];
  }

  window.FS7design = { show };
})();
