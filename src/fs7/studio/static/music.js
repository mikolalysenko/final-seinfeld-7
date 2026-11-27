// FS7 studio: the Music tab (T097). Every cue in mod/music with its score in an editor,
// instant playback from the game's own sounds (fs7.sampler), a one-line riff box, the show's
// reference clips for A/B, "in game" through the emulator, and save in a task worktree.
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
  const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private */ } } };

  let INFO = null, current = null, url = null;

  async function show() {
    INFO = await (await fetch("/api/music")).json();
    const ul = $("#music-list"); ul.innerHTML = "";
    ul.append(h("li", { onclick: () => open("riff") }, h("span", {}, "✎ new riff"), h("span", { class: "n" }, "scratch")));
    for (const c of INFO.cues) {
      ul.append(h("li", { "data-name": c.name, onclick: () => open(c.name) },
        h("span", {}, c.title || c.name, c.error ? h("span", { class: "bad" }, " !") : null),
        h("span", { class: "n" }, c.error ? "error" : `${c.seconds}s${c.loop != null ? " loop" : ""}${c.imports.length ? " +FF7" : ""}`)));
    }
    if (!current) open(store.get("music.cue") || "fanfare");
  }

  async function open(name) {
    if (!INFO) await show();
    store.set("music.cue", name);
    for (const li of document.querySelectorAll("#music-list li")) li.classList.toggle("on", li.dataset.name === name);
    const meta = INFO.cues.find((c) => c.name === name);
    let text = store.get("music.draft." + name);
    if (text === null) {
      text = name === "riff" ? "title: Riff\nuse: scratch (one-shot)\nbpm: 110\nswing: 60\n\n[bass] slap vol=2\n| E1 . E1' E1 G#1 . B1 . D2 . . . G#1 . G#1' A1 |\n\n[pops] kit\n| . . . . S . . P . . . . S . p . |\n"
        : (await (await fetch(`/api/music/${name}`)).json()).text;
    }
    current = { name, meta };
    if (location.hash !== `#music/${name}`) history.replaceState(null, "", `#music/${name}`);
    render(text);
  }

  function render(text) {
    const { name, meta } = current;
    const m = $("#music-main"); m.innerHTML = "";
    const ed = h("textarea", { id: "music-text", rows: 18, spellcheck: "false" }, text);
    ed.addEventListener("input", () => store.set("music.draft." + name, ed.value));
    const err = h("pre", { class: "music-err", hidden: true });
    const player = h("audio", { controls: true, id: "music-audio" });
    const refPlayer = h("audio", { controls: true, id: "music-ref" });
    const status = h("span", { class: "n" });
    const play = async (path, label) => {
      status.textContent = label + "…"; err.hidden = true;
      const t0 = performance.now();
      const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, text: ed.value }) });
      if (!r.ok) { err.textContent = await r.text(); err.hidden = false; status.textContent = ""; return; }
      if (url) URL.revokeObjectURL(url);
      url = URL.createObjectURL(await r.blob());
      player.src = url; player.play();
      status.textContent = `${label}: ${((performance.now() - t0) / 1000).toFixed(1)} s`;
    };
    // the riff box: one line of slap bass, wrapped into a score
    const riff = h("input", { class: "music-riff", value: store.get("music.riff") || "E1 . E1' E1 G#1 . B1 . D2 . . . G#1 . G#1' A1", "aria-label": "Riff" });
    const bpm = h("input", { type: "number", value: store.get("music.bpm") || "110", min: "40", max: "220", class: "music-num", "aria-label": "BPM" });
    const swing = h("input", { type: "number", value: store.get("music.swing") || "60", min: "50", max: "79", class: "music-num", "aria-label": "Swing %" });
    const inst = h("select", { "aria-label": "Instrument" }, ...INFO.instruments.filter((i) => i !== "kit").map((i) => h("option", { value: i }, i)));
    const playRiff = () => {
      store.set("music.riff", riff.value); store.set("music.bpm", bpm.value); store.set("music.swing", swing.value);
      const n = riff.value.trim().split(/\s+/).length;
      const bars = riff.value.includes("|") ? riff.value : `| ${riff.value} |`;
      const src = `title: Riff\nuse: scratch (one-shot)\nbpm: ${bpm.value}\nswing: ${swing.value}\n\n[riff] ${inst.value}${inst.value === "slap" ? " vol=2" : ""}\n${bars}\n`;
      if (![1, 2, 3, 4, 6, 8, 12, 16, 24, 32].includes(n) && !riff.value.includes("|")) { err.textContent = `${n} slots in the riff: use 4, 8, 12, 16, 24 or 32 (one bar), or | between bars`; err.hidden = false; return; }
      ed.value = src; store.set("music.draft." + name, src); play("/api/music/render", "sampler");
    };
    riff.addEventListener("keydown", (e) => { if (e.key === "Enter") playRiff(); });
    const refs = meta?.refs || [];
    const pick = h("select", { "aria-label": "Reference clip" }, h("option", { value: "" }, "reference clips…"),
      ...INFO.refs.map((r) => h("option", { value: r }, r.replace("myinstants/seinfeld-sitcom-transition-bass-", "").replace("soundtrack/", "soundtrack: "))));
    pick.onchange = () => { if (pick.value) { refPlayer.src = "/files/musicref/" + pick.value; refPlayer.play(); } };
    m.append(
      h("h2", {}, meta?.title || (name === "riff" ? "Scratch riff" : name)),
      meta?.use ? h("p", { class: "hint" }, meta.use) : null,
      meta && !meta.error ? h("p", { class: "n" }, `${meta.bpm} bpm${meta.swing !== 50 ? `, swing ${meta.swing}%` : ""} · ${meta.seconds} s · ${meta.voices} voices${meta.imports.length ? ` · FF7 song ${meta.imports.join(", ")} from the disc` : ""}`) : null,
      h("div", { class: "music-bar" },
        h("button", { class: "primary", onclick: () => play("/api/music/render", "sampler"), title: "Rendered from the game's samples and pitch tables (no reverb; envelopes approximate)" }, "▶ Play"),
        h("button", { onclick: () => player.pause() }, "■ Stop"),
        h("button", { onclick: () => play("/api/music/ingame", "in game"), disabled: !INFO.ingame, title: INFO.ingame ? "Recorded through the game's own sound driver in the emulator (~20 s)" : "needs a build of disc 1 in this checkout (make build1)" }, "In game"),
        h("button", { onclick: async () => { ed.value = name === "riff" ? ed.value : (await (await fetch(`/api/music/${name}`)).json()).text; localStorage.removeItem("music.draft." + name); }, title: "Back to the file on disk" }, "Revert"),
        name !== "riff" ? h("button", { disabled: !INFO.editable, title: INFO.editable ? `Write mod/music/${name}.score` : "read-only: run the studio in a task worktree", onclick: async () => {
          const r = await fetch(`/api/music/${name}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: ed.value }) });
          if (!r.ok) { err.textContent = await r.text(); err.hidden = false; return; }
          localStorage.removeItem("music.draft." + name); toast(`saved mod/music/${name}.score`); show();
        } }, "Save") : null,
        status),
      player,
      h("div", { class: "music-bar" }, h("b", {}, "Riff "), riff, bpm, h("span", { class: "n" }, "bpm"), swing, h("span", { class: "n" }, "% swing"), inst, h("button", { onclick: playRiff }, "▶ Riff")),
      err, ed,
      h("div", { class: "music-bar" }, h("b", {}, "The show "),
        ...refs.filter((r) => /\.(mp3|m4a|wav)$/.test(r)).map((r) => h("button", { onclick: () => { refPlayer.src = "/files/musicref/" + r; refPlayer.play(); } },
          "▶ " + (r.match(/riff-\d+/) || [r.split("/").pop().replace(/\.(it\.)?(mp3|m4a|wav)$/, "")])[0])),
        pick),
      refPlayer,
      (INFO.clips || []).length ? h("details", { class: "music-clips" }, h("summary", {}, `Review clips in game (${INFO.clips.length}, $FS7_WORK/music/review/)`),
        ...INFO.clips.map((f) => h("figure", {}, /\.mp4$/i.test(f) ? h("video", { controls: true, preload: "none", src: "/files/musicclip/" + encodeURIComponent(f), style: "max-width: 100%; width: 640px" })
          : h("img", { src: "/files/musicclip/" + encodeURIComponent(f), style: "max-width: 100%" }), h("figcaption", { class: "n" }, f)))) : null,
      h("p", { class: "hint" }, "Score syntax: docs/MUSIC.md (\"Writing and previewing cues\"). Kit: S/s dead-slap click, P/p lip pops, K thump, T rising pop. ",
        "Play uses the game's samples and pitch tables in Python; In game records the real sound driver. Drafts stay in this browser until you save."));
  }

  window.FS7music = { show, open };
})();
