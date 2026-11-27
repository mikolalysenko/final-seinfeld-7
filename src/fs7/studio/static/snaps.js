// FS7 studio: the Snaps tab (T315). Every party member's Snap!s (limit breaks) used in the engine, FF7's next to
// the mod's: the recordings `fs7 limits --record` makes (out/<branch>/snaps/<who>-<slot>/), from any branch, and a
// button that records the Snap! again from the checkout the studio runs from.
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
  const VIEWS = [["mod.mp4", "The mod"], ["compare.mp4", "FF7 | the mod"], ["ff7.mp4", "FF7"]];
  let DATA = null, current = null, pick = 0, view = "mod.mp4", timer = null;

  const busy = (key) => DATA.jobs.find((j) => j.key === key && (j.state === "queued" || j.state === "running"));
  const when = (r) => (r.recorded || "").replace("T", " ").slice(0, 16);
  const all = () => DATA.party.flatMap((p) => p.slots.map((s) => ({ ...s, who: p.who, person: p.name })));

  async function load() {
    DATA = await (await fetch("/api/snaps")).json();
    const ul = $("#snap-list"); ul.innerHTML = "";
    for (const p of DATA.party) {
      if (!p.slots.length) continue;
      ul.append(h("li", { class: "group" }, h("b", {}, p.name)));
      for (const s of p.slots) {
        const r = s.recordings[0];
        const state = busy(s.key) ? "recording…" : !r ? "not recorded" : r.stale ? "out of date" : when(r).slice(5);
        ul.append(h("li", { "data-key": s.key, class: current === s.key ? "on" : "", onclick: () => open(s.key) },
          h("span", {}, s.slot + " ", s.name || h("span", { class: "n" }, "(not recorded)")),
          h("span", { class: "n" + (r && r.stale ? " warn" : "") }, state)));
      }
    }
    clearTimeout(timer);
    if (DATA.jobs.some((j) => j.state === "queued" || j.state === "running")) {
      timer = setTimeout(async () => { const was = current && busy(current); await load(); if (current && was && !busy(current)) { pick = 0; render(); } else if (current) status(); }, 4000);
    }
  }

  async function show() { await load(); if (!current) open((location.hash.split("/")[1]) || localStorage.getItem("snaps.key") || "jerry-1-1"); }

  async function open(key) {
    if (!DATA) await load();
    const s = all().find((x) => x.key === key) || all()[0];
    if (!s) return;
    current = s.key; pick = 0;
    try { localStorage.setItem("snaps.key", s.key); } catch { /* private */ }
    if (location.hash !== `#snaps/${s.key}`) history.replaceState(null, "", `#snaps/${s.key}`);
    for (const li of document.querySelectorAll("#snap-list li")) li.classList.toggle("on", li.dataset.key === s.key);
    render();
  }

  function status() {
    const el = $("#snap-job"); if (!el) return;
    const j = busy(current), last = [...DATA.jobs].reverse().find((x) => x.key === current);
    el.textContent = j ? (j.state === "running" ? `recording since ${j.started} (two takes, about two minutes)…` : "queued behind another recording…")
      : last && last.state === "failed" ? "the last recording failed: " + (last.log || "").trim().split("\n").slice(-2).join(" ") : "";
    el.className = last && last.state === "failed" && !j ? "err" : "hint";
    const b = $("#snap-record"); if (b) b.disabled = !!j;
  }

  async function again() {
    const r = await fetch(`/api/snaps/${current}/record`, { method: "POST" });
    if (!r.ok) { toast(await r.text()); return; }
    toast("Recording: it appears here when the two takes are done");
    await load(); status();
  }

  function render() {
    const s = all().find((x) => x.key === current);
    const m = $("#snap-main"); m.innerHTML = "";
    const r0 = s.recordings[0];
    m.append(h("h2", {}, (r0 && r0.name) || s.slot, h("span", { class: "hint" }, `  ${s.person}'s Snap! in ${s.slot}` + (r0 && r0.limit != null ? ` (limit 0x${r0.limit.toString(16)})` : ""))));
    if (r0 && r0.help) m.append(h("p", { class: "hint" }, "Help: " + r0.help));
    m.append(h("div", { class: "actions" },
      h("button", { id: "snap-record", class: "primary", onclick: again, title: `fs7 limits --record ${s.who} ${s.slot}: FF7's disc and this checkout's Snap! on the newest build` }, s.recordings.length ? "Record again" : "Record it"),
      h("span", { id: "snap-job", class: "hint" })));
    if (!s.recordings.length) {
      m.append(h("p", { class: "hint" }, `No recording yet. “Record it” uses the Snap! on FF7's disc and on the newest build with this checkout's (${DATA.branch}) mod/limits, about two minutes; or run `, h("code", {}, `uv run fs7 limits --record ${s.who} ${s.slot}`), "."));
      status(); return;
    }
    const r = s.recordings[Math.min(pick, s.recordings.length - 1)];
    const base = `/files/snaps/${r.branch}/${s.key}/`, bust = "?t=" + encodeURIComponent(r.recorded || "");
    const sel = h("select", { onchange: (e) => { pick = Number(e.target.value); render(); } },
      s.recordings.map((x, i) => h("option", { value: i, selected: i === pick }, `${x.branch}  ${when(x)}${x.stale ? "  (out of date)" : ""}`)));
    if (!r.files.includes(view)) view = r.files.includes("mod.mp4") ? "mod.mp4" : "compare.mp4";
    const video = h("video", { class: "cameo-video", controls: true, loop: true, playsinline: true, src: base + view + bust });
    const seg = h("span", { class: "seg" }, VIEWS.filter(([f]) => r.files.includes(f)).map(([f, label]) =>
      h("button", { class: f === view ? "on" : "", onclick: () => { view = f; render(); } }, label)));
    const speed = h("select", { title: "playback speed", onchange: (e) => { video.playbackRate = Number(e.target.value); } },
      [["1", "1×"], ["0.5", "½×"], ["0.25", "¼×"]].map(([v, t]) => h("option", { value: v }, t)));
    const step = (d) => () => { video.pause(); video.currentTime = Math.max(0, video.currentTime + d / 30); };
    m.append(h("div", { class: "actions" }, sel, seg, speed,
      h("button", { class: "small", onclick: step(-1), title: "one frame back" }, "◀ frame"),
      h("button", { class: "small", onclick: step(1), title: "one frame on" }, "frame ▶"),
      (r.moments || []).map((x) => h("button", { class: "small", onclick: () => { video.pause(); video.currentTime = x; } }, `${x.toFixed(1)} s`))));
    m.append(video);
    const hp = r.enemy_hp || {};
    const looks = (r.patched && r.patched.looks) || [];
    const facts = [`recorded ${when(r)} on ${r.branch}${r.commit ? " @ " + r.commit : ""}`,
      r.build ? `on ${r.build.what || "a build"}` : null,
      looks.length ? "looks from the checkout: " + looks.join("; ") : "FF7's look (no [snap] for it in mod/limits)",
      hp.mod ? `enemy ${hp.mod[0]} → ${hp.mod[1]} HP` + (hp.ff7 ? ` (FF7: ${hp.ff7[0]} → ${hp.ff7[1]})` : "") : null,
      r.seconds != null ? `${r.seconds} s` : null];
    m.append(h("p", { class: "hint" }, facts.filter(Boolean).join(" · ")));
    if (r.stale) m.append(h("p", { class: "warn" }, `Out of date: this checkout's (${DATA.branch}) mod/limits or text has changed since. Record again to see what is in mod/ now.`));
    for (const w of r.warnings || []) m.append(h("p", { class: "warn" }, w));
    if (r.files.includes("pairs.png")) m.append(h("h3", {}, "Its moments"), h("img", { class: "cameo-sheet", src: base + "pairs.png" + bust, loading: "lazy" }));
    if (r.files.includes("sheet.png")) m.append(h("h3", {}, "Every half second"), h("img", { class: "cameo-sheet", src: base + "sheet.png" + bust, loading: "lazy" }));
    status();
  }

  window.FS7snaps = { show, open };
})();
