// FS7 studio: the Playtest tab (T291). Reports from the play page's Report button (fs7.play.report:
// work/playtest/<date>/<id>/ on the NAS), newest first, and the Playtest tour's contact sheet per build.
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const h = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") el.className = v; else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined) el.append(kid.nodeType ? kid : String(kid));
    return el;
  };
  const toast = (msg) => { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); setTimeout(() => t.classList.remove("show"), 4000); };
  const q = (s) => `'${String(s).replace(/'/g, "'\\''")}'`;
  const playHref = (r) => "/play/?" + new URLSearchParams(Object.entries({ build: r.build || "main", disc: r.disc && r.disc !== 1 ? r.disc : "", scene: `report:${r.id}` }).filter(([, v]) => v !== ""));

  function taskLine(r) {
    const first = (r.note || "playtest note").split("\n")[0].slice(0, 90);
    const where = [r.build && `build ${r.build}${r.commit ? " @ " + r.commit : ""}`, r.disc && `disc ${r.disc}`, r.scene && `scene ${r.scene}`,
      r.map && `map ${r.map}`, r.module, r.movie && `movie ${r.movie.name}${r.movie.frame != null ? " frame " + r.movie.frame : ""}`].filter(Boolean).join(", ");
    const body = `Playtest report ${r.id} (${r.who || "playtest"}, ${r.created}): ${r.note} -- ${where}. State, picture and details: work/playtest/${r.id}/ (load it in the play page: scene report:${r.id}).`
      + (r.movie && r.movie.cut ? ` Cut ${r.movie.cut} (${r.movie.status}).` : r.movie && r.movie.status ? ` (${r.movie.status}).` : "");
    return `uv run fs7 task new --title ${q("Playtest: " + first)} --stream <stream> --paths <paths> --body ${q(body)}`;
  }

  function card(r) {
    const base = `/files/playtest/${r.id}/`;
    const facts = [r.created, r.who, r.build ? `${r.build}${r.commit ? " @ " + r.commit : ""}` : null, r.disc ? `disc ${r.disc}` : null,
      r.scene ? `scene: ${r.scene}` : null, r.map ? `${r.map} #${r.field}` : (r.field ? `field #${r.field}` : null), r.module, r.frame ? `frame ${r.frame}` : null].filter(Boolean);
    const mv = r.movie;
    const movie = mv ? h("p", { class: "hint" }, `Movie ${mv.name}`, mv.frame != null ? `, frame ${mv.frame}` : "", mv.playing ? " (playing)" : mv.before ? ` (${mv.before})` : "",
      " · ", h("a", { href: `#movies/${mv.name}` }, "Movies tab"),
      mv.cut ? [" · cut ", h("code", {}, mv.cut)] : mv.cine ? [" · cuts in ", h("code", {}, mv.cine)] : null,
      mv.notes ? [" · rework notes ", h("code", {}, mv.notes)] : null,
      mv.status ? [" · ", h("code", {}, mv.status)] : null,
      mv.note_cmd ? [" ", h("button", { class: "small", title: mv.note_cmd, onclick: async () => { const t = mv.note_cmd.replace("<what is wrong>", (r.note || "").split("\n")[0].replace(/"/g, "'")); try { await navigator.clipboard.writeText(t); toast("fs7 cine note line copied"); } catch { prompt("Copy", t); } } }, "Copy as cine note")] : null) : null;
    const line = taskLine(r);
    return h("div", { class: "report-card" },
      r.files.includes("shot.png") ? h("a", { href: base + "shot.png", target: "_blank" }, h("img", { src: base + "thumb.jpg", loading: "lazy", alt: "", class: "report-thumb" })) : null,
      h("div", { class: "grow" },
        h("p", { class: "report-note" }, r.note || "(no note)"),
        h("p", { class: "hint" }, facts.join(" · ")),
        movie,
        h("div", { class: "actions" },
          h("a", { class: "btn play", href: playHref(r), target: "fs7-play", title: "Open this moment in the play page" }, "▶ Open the moment"),
          h("a", { class: "btn", href: base + "shot.png", target: "_blank" }, "Picture"),
          h("a", { class: "btn", href: base + "state.state", download: "" }, "⬇ .state"),
          h("a", { class: "btn", href: base + "report.json", target: "_blank" }, "report.json"),
          h("button", { class: "small", title: line, onclick: async () => { try { await navigator.clipboard.writeText(line); toast("fs7 task new line copied"); } catch { prompt("Copy", line); } } }, "Copy as task")),
        h("p", { class: "hint mono" }, `work/playtest/${r.id}/`)));
  }

  async function show() {
    const m = $("#playtest-main");
    let data;
    try { data = await (await fetch("/api/playtest")).json(); } catch (e) { m.innerHTML = ""; m.append(h("p", { class: "err" }, String(e))); return; }
    m.innerHTML = "";
    if (data.error) { m.append(h("p", { class: "err" }, data.error)); return; }
    m.append(h("h2", {}, "Playtest reports", h("span", { class: "hint" }, `  ${data.reports.length} in ${data.root} · from the play page's Report button (docs/PLAY.md)`)),
      h("div", { class: "actions" }, h("a", { class: "btn play", href: "/play/", target: "fs7-play" }, "▶ Play page (Playtest tour)"), h("button", { class: "small", onclick: show }, "Refresh")));
    if (!data.reports.length) m.append(h("p", { class: "hint" }, "No reports yet: in the play page, press Report (top right) when you see something, type a note and save."));
    let day = "";
    for (const r of data.reports) {
      const d = r.id.split("/")[0];
      if (d !== day) { day = d; m.append(h("h3", {}, d)); }
      m.append(card(r));
    }
    for (const s of data.sheets) {
      m.append(h("h3", {}, s.title || `Playtest tour on ${s.build}: every entry's hand-over frame`),
        h("p", { class: "hint" }, s.hint || "python -m fs7.play.tour sheet --build " + s.build + " (red boxes: not working, with why)"),
        h("a", { href: s.url, target: "_blank" }, h("img", { src: s.url, class: "cameo-sheet", loading: "lazy", alt: "tour contact sheet" })));
    }
  }

  window.FS7playtest = { show };
})();
