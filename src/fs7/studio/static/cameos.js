// FS7 studio: the Cameos tab (T241). Every summon cast in the engine, FF7's next to the mod's:
// the recordings `fs7 summons record` makes (out/<branch>/cameos/<key>/), from any branch, and a
// button that records the Cameo again from the checkout the studio runs from.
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
  const VIEWS = [["compare.mp4", "FF7 | the mod"], ["mod.mp4", "The mod"], ["ff7.mp4", "FF7"]];
  let DATA = null, current = null, pick = 0, view = "compare.mp4", timer = null;

  const busy = (key) => DATA.jobs.find((j) => j.key === key && (j.state === "queued" || j.state === "running"));
  const when = (r) => (r.recorded || "").replace("T", " ").slice(0, 16);

  async function load() {
    DATA = await (await fetch("/api/cameos")).json();
    const ul = $("#cameo-list"); ul.innerHTML = "";
    for (const c of DATA.cameos) {
      const r = c.recordings[0];
      const state = busy(c.key) ? "recording…" : !r ? "not recorded" : r.stale ? "out of date" : when(r).slice(5);
      ul.append(h("li", { "data-key": c.key, class: current === c.key ? "on" : "", onclick: () => open(c.key) },
        h("span", {}, c.name || c.cameo, h("span", { class: "n" }, " " + c.ff7)),
        h("span", { class: "n" + (r && r.stale ? " warn" : "") }, state)));
    }
    clearTimeout(timer);
    if (DATA.jobs.some((j) => j.state === "queued" || j.state === "running")) {
      timer = setTimeout(async () => { const was = current && busy(current); await load(); if (current && was && !busy(current)) { pick = 0; render(); } else if (current) status(); }, 4000);
    }
  }

  async function show(key) {
    const hash = location.hash;
    const target = key || current || localStorage.getItem("cameos.key") || "shiva";
    if (target === "postage-due") open(target);
    await load();
    if (target !== "postage-due" && !panel.hidden && location.hash === hash) open(target);
  }

  async function open(key) {
    const boss = key === "postage-due";
    if (!boss && !DATA) await load();
    const c = boss ? null : DATA.cameos.find((x) => x.key === key || String(x.index) === key) || DATA.cameos[1];
    current = boss ? key : c.key;
    pick = 0;
    try { localStorage.setItem("cameos.key", current); } catch { /* private */ }
    history.replaceState(null, "", `#cameos/${current}`);
    for (const li of document.querySelectorAll("#cameo-list li")) li.classList.toggle("on", li.dataset.key === current);
    render();
  }

  function status() {
    const el = $("#cameo-job"); if (!el) return;
    const j = busy(current), last = [...DATA.jobs].reverse().find((x) => x.key === current);
    el.textContent = j ? (j.state === "running" ? `recording since ${j.started} (two casts, about a minute)…` : "queued behind another recording…")
      : last && last.state === "failed" ? "the last recording failed: " + (last.log || "").trim().split("\n").slice(-2).join(" ") : "";
    el.className = last && last.state === "failed" && !j ? "err" : "hint";
    const b = $("#cameo-record"); if (b) b.disabled = !!j;
  }

  async function again() {
    const r = await fetch(`/api/cameos/${current}/record`, { method: "POST" });
    if (!r.ok) { toast(await r.text()); return; }
    toast("Recording: it appears here when the two casts are done");
    await load(); status();
  }

  function render() {
    if (current === "postage-due") {
      const main = $("#cameo-main");
      main.replaceChildren($("#postage-due-review").content.cloneNode(true));
      const video = $("video", main);
      const base = "/files/cameos/main/postage-due/";
      $(".postage-take", main).onchange = (e) => {
        const second = video.currentTime, playing = !video.paused;
        video.onloadedmetadata = () => {
          video.currentTime = Math.min(second, video.duration);
          if (playing) video.play().catch(() => {});
        };
        video.src = base + e.target.value;
      };
      for (const b of main.querySelectorAll("[data-second]")) {
        b.onclick = () => { video.currentTime = Number(b.dataset.second); video.play().catch(() => {}); };
      }
      const replay = $("[data-replay]", main);
      fetch(base + "report.json").then((r) => r.ok ? r.json() : null).then((report) => {
        if (report?.replay) {
          replay.href = "/play/?" + new URLSearchParams(report.replay);
          replay.hidden = false;
        }
      }).catch(() => {});
      return;
    }
    const c = DATA.cameos.find((x) => x.key === current);
    const m = $("#cameo-main"); m.innerHTML = "";
    m.append(h("h2", {}, c.name || c.cameo, h("span", { class: "hint" }, `  ${c.ff7}'s summon` + (c.banner ? `, banner “${c.banner}”` : ""))));
    const made = c.hidden ? "the creature is hidden (the effect plays without it)"
      : c.model.length ? "creature model: " + c.model.join(", ") + " (mod/summons)" : "FF7's creature (no model in mod/summons)";
    m.append(h("div", { class: "actions" },
      h("button", { id: "cameo-record", class: "primary", onclick: again, title: `fs7 summons record ${c.key}: casts FF7's disc and this checkout's ${c.cameo} on the newest build` }, c.recordings.length ? "Record again" : "Record it"),
      h("span", { class: "chip" }, made),
      c.creatures.map((f) => h("a", { class: "btn", href: `#models/summon/${f}` }, `3D: ${f}`)),
      h("span", { id: "cameo-job", class: "hint" })));
    if (!c.recordings.length) {
      m.append(h("p", { class: "hint" }, `No recording yet. “Record it” casts ${c.ff7} on FF7's disc and ${c.cameo} on the newest build with this checkout's (${DATA.branch}) model, names and colours, about a minute; or run `, h("code", {}, `uv run fs7 summons record ${c.key}`), "."));
      status(); return;
    }
    const r = c.recordings[Math.min(pick, c.recordings.length - 1)];
    const base = `/files/cameos/${r.branch}/${c.key}/`, bust = "?t=" + encodeURIComponent(r.recorded || "");
    const sel = h("select", { onchange: (e) => { pick = Number(e.target.value); render(); } },
      c.recordings.map((x, i) => h("option", { value: i, selected: i === pick }, `${x.branch}  ${when(x)}${x.stale ? "  (out of date)" : ""}${x.wip_gltf ? "  (work-in-progress model)" : ""}`)));
    if (!r.files.includes(view)) view = r.files.includes("compare.mp4") ? "compare.mp4" : "mod.mp4";
    const video = h("video", { class: "cameo-video", controls: true, loop: true, playsinline: true, src: base + view + bust });
    const seg = h("span", { class: "seg" }, VIEWS.filter(([f]) => r.files.includes(f)).map(([f, label]) =>
      h("button", { class: f === view ? "on" : "", onclick: () => { view = f; render(); } }, label)));
    const speed = h("select", { title: "playback speed", onchange: (e) => { video.playbackRate = Number(e.target.value); } },
      [["1", "1×"], ["0.5", "½×"], ["0.25", "¼×"]].map(([v, t]) => h("option", { value: v }, t)));
    const step = (d) => () => { video.pause(); video.currentTime = Math.max(0, video.currentTime + d / 30); };
    m.append(h("div", { class: "actions" }, sel, seg, speed,
      h("button", { class: "small", onclick: step(-1), title: "one frame back" }, "◀ frame"),
      h("button", { class: "small", onclick: step(1), title: "one frame on" }, "frame ▶"),
      (r.moments || []).map((x) => h("button", { class: "small", onclick: () => { video.pause(); video.currentTime = x.second; }, title: "where FF7's cast and the mod's differ most" }, `${x.second.toFixed(1)} s`))));
    m.append(video);
    const hp = r.enemy_hp || {};
    const facts = [`recorded ${when(r)} on ${r.branch}${r.commit ? " @ " + r.commit : ""}`,
      r.build ? `on ${r.build.what || "a build"}${r.build.built ? " of " + r.build.built.replace("T", " ").slice(0, 16) : ""}` : null,
      r.patched && r.patched.files.length ? "put in from the checkout: " + r.patched.files.map((f) => `${f.file.split("/")[1]} (${f.what.join(", ")})`).join("; ") + (r.patched.text.length ? "; text: " + r.patched.text.join(", ") : "") : "nothing of this Cameo differs from the build",
      hp.mod ? `Guard Scorpion ${hp.mod[0]} → ${hp.mod[1]} HP` + (hp.ff7 ? ` (FF7: ${hp.ff7[0]} → ${hp.ff7[1]})` : "") : null,
      r.frames_that_differ != null ? `${r.frames_that_differ} of ${r.frames} frames differ from FF7's` : null];
    m.append(h("p", { class: "hint" }, facts.filter(Boolean).join(" · ")));
    if (r.stale) m.append(h("p", { class: "warn" }, `Out of date: this checkout's (${DATA.branch}) files or text for ${c.cameo} have changed since, or it was a work-in-progress model. Record again to see what is in mod/ now.`));
    for (const w of r.warnings || []) m.append(h("p", { class: "warn" }, w));
    if (r.files.includes("pairs.png")) m.append(h("h3", {}, "Where they differ most: FF7 | the mod"), h("img", { class: "cameo-sheet", src: base + "pairs.png" + bust, loading: "lazy" }));
    if (r.files.includes("sheet.png")) m.append(h("h3", {}, "Every second"), h("img", { class: "cameo-sheet", src: base + "sheet.png" + bust, loading: "lazy" }));
    status();
  }

  // A hidden Studio panel stays mounted. Stop the score when the reviewer changes tabs.
  const panel = $('[data-panel="cameos"]');
  new MutationObserver(() => {
    if (panel.hidden) $("#cameo-main video")?.pause();
  }).observe(panel, { attributes: true, attributeFilter: ["hidden"] });

  window.FS7cameos = { show, open };
})();
