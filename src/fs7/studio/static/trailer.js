// FS7 studio: the Trailer tab (T624). The release trailer's published cut and every earlier cut kept
// beside it ($FS7_OUT/trailer/final-seinfeld-7-trailer[-T<task>].mp4), played in the page, phone first:
// a 720p phone copy by default (T627: the full 1080p cut stalls on mobile data), full quality one tap away.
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
  const when = (t) => new Date(t * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  const mb = (b) => `${(b / 1e6).toFixed(0)} MB`;
  const label = (c) => (c.task || c.file) + (c.published ? " · published" : "");
  const facts = (c) => [when(c.made), c.seconds ? `${Number(c.seconds).toFixed(1)} s` : null, c.shots ? `${c.shots} shots` : null].filter(Boolean).join(" · ");
  let full = false;          // the full 1080p cut instead of the phone copy
  let retry = null;

  async function show(pick) {
    const m = $("#trailer-main");
    clearTimeout(retry);
    let data;
    try { data = await (await fetch("/api/trailers")).json(); } catch (e) { m.innerHTML = ""; m.append(h("p", { class: "err" }, String(e))); return; }
    m.innerHTML = "";
    if (data.error) { m.append(h("p", { class: "err" }, data.error)); return; }
    m.append(h("h2", {}, "Trailer", h("span", { class: "hint" }, `  ${data.cuts.length} cuts in ${data.folder} · recut: docs/TRAILER.md`)));
    if (!data.cuts.length) { m.append(h("p", { class: "hint" }, "No cut published yet: uv run python tools/trailer/render.py")); return; }
    const cut = data.cuts.find((c) => c.task === pick || c.file === pick) || data.cuts[0];
    const phone = cut.phone_url && !full;
    const src = phone ? cut.phone_url : cut.url;
    const video = h("video", { class: "trailer-video", src, controls: true, playsinline: true, preload: "metadata" });
    const quality = h("div", { class: "seg trailer-quality" },
      h("button", { class: phone ? "on" : "", disabled: !cut.phone_url, onclick: () => { full = false; show(pick); } },
        cut.phone_url ? `Phone · 720p · ${mb(cut.phone_bytes)}` : "Phone · being made…"),
      h("button", { class: phone ? "" : "on", onclick: () => { full = true; show(pick); } }, `Full · 1080p · ${mb(cut.bytes)}`));
    m.append(h("p", { class: "trailer-now" }, label(cut), h("span", { class: "hint" }, "  " + facts(cut))), video, quality,
      h("div", { class: "actions" }, h("a", { class: "btn", href: src, download: cut.file }, "⬇ " + cut.file)));
    if (!cut.phone_url) retry = setTimeout(() => { if (location.hash.startsWith("#trailer")) show(pick); }, 15000);
    m.append(h("h3", {}, "Cuts"));
    for (const c of data.cuts) {
      m.append(h("div", { class: "report-card trailer-cut" + (c === cut ? " on" : "") },
        h("div", { class: "grow" },
          h("p", { class: "report-note" }, label(c)),
          h("p", { class: "hint" }, facts(c)),
          h("div", { class: "actions" },
            h("button", { class: "small", onclick: () => { location.hash = "trailer/" + (c.task || c.file); } }, c === cut ? "▶ playing above" : "▶ Watch")))));
    }
  }

  window.FS7trailer = { show };
})();
