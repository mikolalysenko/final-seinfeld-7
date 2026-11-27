// FS7 studio: the Combat tab (T098). Set up a battle on a build (formation, enemy or story boss; party
// presets or by hand; debug toggles), run it scripted (per-action log, HP/MP/condition timeline, contact
// sheet, clip with sound) or play it (the play stream, with a live battle-state panel), see the enemy's
// and attacks' data traced to mod/, and save the setup as tests/scenarios/<name>.toml.
(() => {
  const $ = (s, el = document) => el.querySelector(s);
  const h = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") el.className = v; else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (k === "value" && (tag === "input" || tag === "select" || tag === "textarea")) el.value = v ?? "";
      else if (v !== undefined && v !== null && v !== false) el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) el.append(kid.nodeType ? kid : String(kid));
    return el;
  };
  const toast = (msg) => { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove("show"), 4000); };
  const store = { get: (k) => { try { return localStorage.getItem(k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private */ } } };
  async function api(url, opts = {}) {
    const r = await fetch(url, opts.body !== undefined ? { ...opts, headers: { "Content-Type": "application/json" }, body: JSON.stringify(opts.body) } : opts);
    if (!r.ok) { const msg = await r.text(); toast(msg.slice(0, 300)); const e = new Error(msg); e.status = r.status; throw e; }
    return r.json();
  }
  const hex = (n, w = 4) => (n === null || n === undefined) ? "" : "0x" + Number(n).toString(16).padStart(w, "0");
  const secs = (frames) => (frames / 59.94).toFixed(1) + " s";
  const DO = { attack: "Attack", magic: "Bits (magic)", summon: "Cameo (summon)", item: "Item", limit: "Snap! (limit)", wait: "Wait (frames)",
    inflict: "Inflict condition", clear: "Clear condition", set_hp: "Set HP", finish: "Finish (kill, spoils)", raw: "Raw step" };
  const CONDITIONS = ["poison", "sleep", "sadness", "fury", "confusion", "silence", "haste", "slow", "stop", "frog", "small", "slow_numb", "petrify",
    "regen", "barrier", "mbarrier", "reflect", "shield", "death_sentence", "berserk", "peerless", "paralysis", "darkness"];
  const TOGGLES = { freeze: "Enemies hold still", immortal: "Party can't die", full_atb: "Full ATB" };

  let CAT = null, FORMS = [], NAMES = {}, image = null, spec = null, detail = null, side = "bosses", query = "";
  let runPoll = null, playPoll = null, lastRun = null, bossFilter = null;

  // ------------------------------------------------------------------ boot and side list
  async function show() {
    if (!CAT) {
      CAT = await api("/api/combat");
      const saved = store.get("combat.image");
      image = CAT.builds.some((b) => b.image === saved) ? saved : CAT.default_image;
      side = store.get("combat.side") || "bosses";
      await loadBuild();
    }
    renderSide();
    if (!spec) {
      const draft = store.get("combat.draft");
      if (draft) { try { spec = JSON.parse(draft); } catch { spec = null; } }
      if (spec && spec.battle !== undefined) await open(spec.battle, spec); else renderEmpty();
    }
  }
  async function loadBuild() {
    if (!image) { FORMS = []; NAMES = {}; return; }
    [FORMS, NAMES] = await Promise.all([api(`/api/combat/formations?image=${encodeURIComponent(image)}`), api(`/api/combat/names?image=${encodeURIComponent(image)}`)]);
    const dl = $("#cb-lists") || document.body.appendChild(h("div", { id: "cb-lists", hidden: true }));
    dl.innerHTML = "";
    for (const [kind, rows] of Object.entries(NAMES)) dl.append(h("datalist", { id: "cb-dl-" + kind }, rows.map((r) => h("option", { value: r.value }, r.label ? `${r.label}` : null))));
    dl.append(h("datalist", { id: "cb-dl-inventory" }, ["item", "weapon", "armor", "accessory"].flatMap((k) => (NAMES[k] || []).map((r) => h("option", { value: r.value }, r.label || null)))));
    dl.append(h("datalist", { id: "cb-dl-condition" }, CONDITIONS.map((c) => h("option", { value: c }))));
    dl.append(h("datalist", { id: "cb-dl-limit" }, ["1-1", "1-2", "1-3", "2-1", "2-2", "2-3", "3-1", "3-2", "3-3", "4-1"].map((c) => h("option", { value: c }))));
  }
  function renderSide() {
    const aside = $("#combat-side"); aside.innerHTML = "";
    const sel = h("select", { "aria-label": "Build", onchange: async (e) => { image = e.target.value; store.set("combat.image", image); if (spec) spec.image = image; await loadBuild(); renderList(); if (spec) await open(spec.battle, spec); } },
      CAT.builds.map((b) => h("option", { value: b.image, selected: b.image === image }, `${b.kind === "build" ? "▶" : "·"} ${b.name}${b.built ? "  " + b.built.replace("T", " ").slice(5, 16) : ""}`)));
    const q = h("input", { type: "search", placeholder: "Battle id, enemy, boss, map…", value: query, oninput: (e) => { query = e.target.value; renderList(); } });
    const seg = h("div", { class: "seg wrap" }, [["bosses", "Bosses"], ["battles", "Battles"], ["scenarios", "Saved"], ["runs", "Runs"]].map(([k, label]) =>
      h("button", { class: side === k ? "on" : "", onclick: () => { side = k; bossFilter = null; store.set("combat.side", k); renderSide(); } }, label)));
    aside.append(sel, q, seg, h("ul", { id: "combat-list", class: "list" }));
    renderList();
  }
  const fmEnemies = (f) => f.enemies.map((e) => e.name).filter((n, i, a) => a.indexOf(n) === i).join(", ");
  function matches(f, q) {
    if (!q) return true;
    q = q.toLowerCase();
    return String(f.id) === q || fmEnemies(f).toLowerCase().includes(q) || f.enemies.some((e) => (e.ff7 || "").toLowerCase().includes(q))
      || (f.boss && (f.boss.cameo.toLowerCase().includes(q) || f.boss.ff7.toLowerCase().includes(q))) || (f.where || []).some((w) => w.map.toLowerCase().includes(q));
  }
  async function renderList() {
    const ul = $("#combat-list"); if (!ul) return; ul.innerHTML = "";
    const li = (main, n, onclick, on) => h("li", { onclick, class: on ? "on" : "" }, h("span", {}, main), h("span", { class: "n" }, n));
    if (side === "bosses" && !bossFilter) {
      for (const b of CAT.bosses.filter((b) => !query || (b.cameo + " " + b.ff7).toLowerCase().includes(query.toLowerCase()))) {
        const ids = FORMS.filter((f) => f.enemies.some((e) => b.enemies.includes(e.id)));
        ul.append(li(h("span", {}, b.cameo, h("span", { class: "n" }, " " + b.ff7)), `${b.priority} · ${ids.length}`, () => {
          if (ids.length === 1) return open(ids[0].id);
          bossFilter = b; renderList();
        }));
      }
      return;
    }
    if (side === "bosses" || side === "battles") {
      let rows = FORMS;
      if (side === "bosses" && bossFilter) {
        ul.append(h("li", { onclick: () => { bossFilter = null; renderList(); } }, h("span", {}, "← ", bossFilter.cameo), h("span", { class: "n" }, "all bosses")));
        rows = FORMS.filter((f) => f.enemies.some((e) => bossFilter.enemies.includes(e.id)));
      }
      for (const f of rows.filter((f) => matches(f, query)).slice(0, 400))
        ul.append(li(h("span", {}, h("b", {}, f.id), " ", fmEnemies(f), f.boss ? h("span", { class: "chip mod" }, f.boss.cameo) : null),
          `${(f.where || [])[0]?.map || "arena " + f.arena}`, () => open(f.id), spec && spec.battle === f.id));
      return;
    }
    if (side === "scenarios") {
      for (const s of await api("/api/combat/scenarios")) ul.append(li(s.title, s.name, () => openScenario(s.name)));
      return;
    }
    for (const r of await api("/api/combat/runs")) {
      const mark = r.state ? "… " : r.ok ? "✓ " : "✗ ";
      ul.append(li(mark + (r.title || r.id), `${r.battle ?? ""} ${r.image ?? ""} ${r.seconds ? r.seconds + "s" : r.state || ""}`, () => openRun(r.id)));
    }
  }
  function renderEmpty() {
    $("#combat-main").innerHTML = "";
    $("#combat-main").append(h("p", { class: "hint" }, "Pick a boss or a battle (formation id, enemy or map), or a saved scenario. ",
      "Set the party up, add turns, then Run (headless, with a log, timeline, contact sheet and clip) or Play (the stream, your pad). docs/STUDIO.md \"Combat\"."));
  }

  // ------------------------------------------------------------------ the setup
  const preset = (key) => JSON.parse(JSON.stringify(CAT.presets.find((p) => p.key === key) || CAT.presets[0]));
  function newSpec(battle, keep) {
    const p = keep || preset(store.get("combat.preset") || "jerry-tough");
    return { battle, image, title: "", name: "", party: p.party, items: p.items || {}, debug: keep ? keep.debug || {} : { freeze: false },
      turns: keep ? keep.turns || [] : [{ do: "attack", who: 0, target: null }, { do: "wait", frames: 600 }, { do: "finish" }] };
  }
  async function open(battle, base) {
    battle = Number(battle);
    if (!base || base.battle !== battle) {
      const keep = spec ? { party: spec.party, items: spec.items, debug: { freeze: spec.debug?.freeze, immortal: spec.debug?.immortal, full_atb: spec.debug?.full_atb }, turns: spec.turns } : null;
      spec = newSpec(battle, keep);
    } else spec = base;
    spec.image = image;
    if (location.hash !== `#combat/${battle}`) history.replaceState(null, "", `#combat/${battle}`);
    detail = await api(`/api/combat/battle/${battle}?image=${encodeURIComponent(image)}`);
    if (!spec.title) spec.title = `${detail.bosses[0]?.cameo || detail.enemies.map((e) => e.name).filter((n, i, a) => a.indexOf(n) === i).join(", ")} (battle ${battle})`;
    if (!spec.name) spec.name = slug(`${detail.bosses[0]?.key || detail.enemies[0]?.name || "battle"}-${battle}`);
    render();
    renderList();
  }
  async function openScenario(name) {
    const s = await api(`/api/combat/scenarios/${name}`);
    s.image = image;
    spec = null;
    await open(s.battle, { ...s, name });
  }
  const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48) || "battle";
  const saveDraft = () => store.set("combat.draft", JSON.stringify(spec));

  function actorOptions(withDefault = true, sideOnly = null) {
    const opts = withDefault ? [h("option", { value: "" }, "default")] : [];
    if (sideOnly !== "enemy") spec.party.forEach((p, i) => opts.push(h("option", { value: String(i) }, `${i}: ${memberName(p.who)}`)));
    if (sideOnly !== "party") for (const e of detail?.enemies || []) opts.push(h("option", { value: String(e.actor) }, `${e.actor}: ${e.name}`));
    return opts;
  }
  const memberName = (key) => (CAT.party.find((m) => m.key === key) || { name: key }).name;
  function num(obj, key, attrs = {}) {
    return h("input", { type: "number", class: "cb-num", value: obj[key] ?? "", ...attrs, oninput: (e) => { const v = e.target.value; if (v === "") delete obj[key]; else obj[key] = Number(v); saveDraft(); } });
  }
  function txt(obj, key, attrs = {}) {
    return h("input", { value: obj[key] ?? "", ...attrs, oninput: (e) => { const v = e.target.value.trim(); if (v === "") delete obj[key]; else obj[key] = v; saveDraft(); } });
  }
  function chips(list, onchange, dl, placeholder) {
    const box = h("div", { class: "cb-chips" });
    const draw = () => {
      box.innerHTML = "";
      list.forEach((m, i) => box.append(h("span", { class: "chip" }, m, h("button", { class: "link", "aria-label": "remove " + m, onclick: () => { list.splice(i, 1); onchange(); draw(); } }, "×"))));
      const input = h("input", { list: dl, placeholder, class: "cb-add", onkeydown: (e) => { if (e.key === "Enter" && e.target.value.trim()) { list.push(e.target.value.trim()); onchange(); draw(); box.querySelector("input").focus(); } },
        onchange: (e) => { if (e.target.value.trim() && (NAMES.materia || []).some((r) => r.value === e.target.value.trim().split(":")[0])) { list.push(e.target.value.trim()); onchange(); draw(); } } });
      box.append(input);
    };
    draw();
    return box;
  }

  function render() {
    const m = $("#combat-main"); m.innerHTML = "";
    m.append(headerCard(), setupCard(), turnsCard(), actionBar(), h("div", { id: "cb-out" }), h("div", { id: "cb-play" }), dataCard());
    if (lastRun && lastRun.run && lastRun.run.spec && lastRun.run.spec.battle === spec.battle) renderRun(lastRun);
  }
  function headerCard() {
    const d = detail;
    const where = (d.where || []).slice(0, 6).map((w) => `${w.map} (${w.how})`).join(", ");
    return h("div", { class: "cb-head" },
      h("h2", {}, h("input", { class: "cb-title", value: spec.title, "aria-label": "Title", oninput: (e) => { spec.title = e.target.value; saveDraft(); } })),
      h("p", { class: "hint" }, `Battle ${d.id} · scene ${d.scene} formation ${d.formation} · arena ${d.arena} (${d.stage}) · ${d.layout}`,
        where ? ` · fought in ${where}` : " · not started by any map script or encounter table found", " · ",
        d.enemies.map((e) => `${e.actor}: ${e.name}`).join(", "),
        d.bosses.length ? h("span", {}, " · ", d.bosses.map((b) => h("span", { class: "chip mod" }, `${b.cameo} (${b.ff7})`))) : null));
  }
  function setupCard() {
    const party = h("div", { class: "cb-party" });
    const drawParty = () => {
      party.innerHTML = "";
      spec.party.forEach((p, i) => {
        p.materia = p.materia || [];
        const more = h("details", { class: "cb-more" }, h("summary", {}, "stats, Snap!, row, armor materia"),
          h("div", { class: "cb-grid" }, ...["str", "vit", "mag", "spr", "dex", "lck", "limit_level"].map((k) => h("label", {}, k, num(p, k, { min: 0, max: 255 }))),
            h("label", {}, "limit gauge", txt(p, "limit_gauge", { placeholder: "0-255 or full", size: 6 })),
            h("label", {}, "learned", h("input", { value: (p.learned || []).join(" "), placeholder: "1-1 1-2", size: 9, oninput: (e) => { const v = e.target.value.trim(); if (v) p.learned = v.split(/[\s,]+/); else delete p.learned; saveDraft(); } })),
            h("label", {}, "row", h("select", { onchange: (e) => { if (e.target.value) p.row = e.target.value; else delete p.row; saveDraft(); } }, ["", "front", "back"].map((r) => h("option", { value: r, selected: (p.row || "") === r }, r || "as saved"))))),
          h("label", { class: "cb-wide" }, "armor materia", chips(p.armor_materia = p.armor_materia || [], saveDraft, "cb-dl-materia", "+ materia")));
        party.append(h("div", { class: "cb-member" },
          h("div", { class: "cb-row" },
            h("b", {}, `${i}`),
            h("select", { "aria-label": "Party member", onchange: (e) => { p.who = e.target.value; saveDraft(); render(); } }, CAT.party.map((c) => h("option", { value: c.key, selected: c.key === p.who }, c.name))),
            h("label", {}, "Lv", num(p, "level", { min: 1, max: 99 })), h("label", {}, "HP", num(p, "hp", { min: 1, max: 9999 })), h("label", {}, "MP", num(p, "mp", { min: 0, max: 999 })),
            h("button", { class: "small", title: "remove", disabled: spec.party.length <= 1, onclick: () => { spec.party.splice(i, 1); saveDraft(); render(); } }, "×")),
          h("div", { class: "cb-row" },
            h("label", {}, "weapon", txt(p, "weapon", { list: "cb-dl-weapon", placeholder: "as saved", size: 12 })),
            h("label", {}, "armor", txt(p, "armor", { list: "cb-dl-armor", placeholder: "as saved", size: 12 })),
            h("label", {}, "accessory", txt(p, "accessory", { list: "cb-dl-accessory", placeholder: "as saved", size: 12 }))),
          h("label", { class: "cb-wide" }, "materia (Fire:master or Fire:12000 sets AP)", chips(p.materia, saveDraft, "cb-dl-materia", "+ materia")), more));
      });
      if (spec.party.length < 3) party.append(h("button", { class: "small", onclick: () => { spec.party.push({ who: CAT.party.find((c) => !spec.party.some((p) => p.who === c.key)).key }); saveDraft(); render(); } }, "+ member"));
    };
    drawParty();
    const items = h("div", { class: "cb-items" });
    const drawItems = () => {
      items.innerHTML = "";
      for (const [name, q] of Object.entries(spec.items || {})) {
        items.append(h("span", { class: "chip" }, `${name} ×`, h("input", { type: "number", min: 1, max: 99, value: q, class: "cb-qty", oninput: (e) => { spec.items[name] = Number(e.target.value) || 1; saveDraft(); } }),
          h("button", { class: "link", onclick: () => { delete spec.items[name]; saveDraft(); drawItems(); } }, "×")));
      }
      items.append(h("input", { list: "cb-dl-inventory", placeholder: "+ item (Enter)", class: "cb-add", onkeydown: (e) => { if (e.key === "Enter" && e.target.value.trim()) { spec.items = spec.items || {}; spec.items[e.target.value.trim()] = 3; saveDraft(); drawItems(); } } }));
    };
    drawItems();
    const dbg = spec.debug = spec.debug || {};
    dbg.enemy_hp = dbg.enemy_hp || {};
    dbg.conditions = dbg.conditions || [];
    const conds = h("div", {});
    const drawConds = () => {
      conds.innerHTML = "";
      dbg.conditions.forEach((c, i) => conds.append(h("div", { class: "cb-row" },
        txt(c, "what", { list: "cb-dl-condition", placeholder: "condition", size: 12 }),
        h("label", {}, "on", h("select", { onchange: (e) => { c.on = Number(e.target.value); saveDraft(); } }, actorOptions(false).map((o) => { o.selected = Number(o.value) === (c.on ?? 0); return o; }))),
        h("label", { class: "check" }, h("input", { type: "checkbox", checked: !!c.keep, onchange: (e) => { c.keep = e.target.checked; saveDraft(); } }), "hold it"),
        h("button", { class: "small", onclick: () => { dbg.conditions.splice(i, 1); saveDraft(); drawConds(); } }, "×"))));
      conds.append(h("button", { class: "small", onclick: () => { dbg.conditions.push({ what: "poison", on: 0 }); saveDraft(); drawConds(); } }, "+ condition at the start"));
    };
    drawConds();
    return h("details", { class: "row cb-card", open: true }, h("summary", {}, h("b", {}, "Setup"), h("span", { class: "hint" }, " party, items, debug toggles")),
      h("div", { class: "cb-row" }, h("label", {}, "preset ", h("select", { onchange: (e) => { if (!e.target.value) return; const p = preset(e.target.value); store.set("combat.preset", e.target.value); spec.party = p.party; spec.items = p.items || {}; saveDraft(); render(); } },
        h("option", { value: "" }, "load a preset…"), CAT.presets.map((p) => h("option", { value: p.key }, p.title))))),
      party, h("h3", {}, "Items (replace the inventory, in this order)"), items,
      h("h3", {}, "Debug"),
      h("div", { class: "cb-row" }, Object.entries(TOGGLES).map(([k, label]) => h("label", { class: "check" }, h("input", { type: "checkbox", checked: !!dbg[k], onchange: (e) => { dbg[k] = e.target.checked; saveDraft(); } }), label))),
      h("div", { class: "cb-row" }, h("span", { class: "hint" }, "enemy HP"), (detail?.enemies || []).map((e) => h("label", {}, `${e.actor} ${e.name}`,
        h("input", { type: "number", class: "cb-num", min: 1, placeholder: String(e.stats?.hp ?? ""), value: dbg.enemy_hp[e.actor] ?? "", oninput: (ev) => { if (ev.target.value) dbg.enemy_hp[e.actor] = Number(ev.target.value); else delete dbg.enemy_hp[e.actor]; saveDraft(); } })))),
      conds);
  }
  function turnsCard() {
    const list = h("div", { class: "cb-turns" });
    const draw = () => {
      list.innerHTML = "";
      spec.turns.forEach((t, i) => {
        const whatList = { magic: "cb-dl-magic", summon: "cb-dl-summon", item: "cb-dl-inventory", limit: "cb-dl-limit", inflict: "cb-dl-condition", clear: "cb-dl-condition" }[t.do];
        const row = h("div", { class: "cb-turn" },
          h("span", { class: "n" }, `${i + 1}`),
          h("select", { "aria-label": "Action", onchange: (e) => { t.do = e.target.value; saveDraft(); draw(); } }, Object.entries(DO).map(([k, label]) => h("option", { value: k, selected: k === t.do }, label))),
          ["attack", "magic", "summon", "item", "limit"].includes(t.do) ? h("select", { "aria-label": "Who", onchange: (e) => { t.who = e.target.value === "" ? null : Number(e.target.value); saveDraft(); } },
            h("option", { value: "" }, "whoever is ready"), spec.party.map((p, k) => h("option", { value: String(k), selected: t.who === k }, memberName(p.who)))) : null,
          whatList || t.do === "set_hp" ? h("input", { list: whatList, value: t.what ?? "", placeholder: t.do === "set_hp" ? "HP" : "what", size: 14, oninput: (e) => { t.what = e.target.value; saveDraft(); } }) : null,
          t.do === "wait" ? h("input", { type: "number", class: "cb-num", value: t.frames ?? 600, min: 1, oninput: (e) => { t.frames = Number(e.target.value); saveDraft(); } }) : null,
          ["attack", "magic", "summon", "item", "limit", "inflict", "clear", "set_hp"].includes(t.do) ? h("select", { "aria-label": "Target", onchange: (e) => { t.target = e.target.value === "" ? null : Number(e.target.value); saveDraft(); } },
            actorOptions(true).map((o) => { o.selected = o.value !== "" && Number(o.value) === t.target; return o; })) : null,
          t.do === "raw" ? h("code", {}, JSON.stringify(t.step)) : null,
          h("span", { class: "cb-tools" },
            h("button", { class: "small", title: "up", disabled: i === 0, onclick: () => { spec.turns.splice(i - 1, 0, spec.turns.splice(i, 1)[0]); saveDraft(); draw(); } }, "↑"),
            h("button", { class: "small", title: "remove", onclick: () => { spec.turns.splice(i, 1); saveDraft(); draw(); } }, "×")),
          h("details", { class: "cb-expect", open: (t.expect || []).length > 0 }, h("summary", {}, `expect${(t.expect || []).length ? ` (${t.expect.length})` : ""}`),
            h("textarea", { rows: 2, placeholder: "one Python expression per line, e.g. after[4]['hp'] < before[4]['hp'] (docs/TESTING.md)", oninput: (e) => { t.expect = e.target.value.split("\n").filter((x) => x.trim()); saveDraft(); } }, (t.expect || []).join("\n")),
            h("input", { placeholder: "screenshot name (optional)", value: t.shot ?? "", oninput: (e) => { t.shot = e.target.value; saveDraft(); } })));
        list.append(row);
      });
    };
    draw();
    const add = (t) => () => {   // before a trailing Finish, which ends the battle
      const at = spec.turns.length && spec.turns[spec.turns.length - 1].do === "finish" && t().do !== "finish" ? spec.turns.length - 1 : spec.turns.length;
      spec.turns.splice(at, 0, t()); saveDraft(); draw();
    };
    return h("details", { class: "row cb-card", open: true }, h("summary", {}, h("b", {}, "Turns"), h("span", { class: "hint" }, " run in order; each waits for that member's turn and for the action to land")),
      list, h("div", { class: "actions" },
        h("button", { class: "small", onclick: add(() => ({ do: "attack", who: 0, target: detail.enemies[0]?.actor ?? null })) }, "+ Attack"),
        h("button", { class: "small", onclick: add(() => ({ do: "magic", who: 0, what: "Fire", target: detail.enemies[0]?.actor ?? null })) }, "+ Bits"),
        h("button", { class: "small", onclick: add(() => ({ do: "summon", who: 0, what: "Shiva" })) }, "+ Cameo"),
        h("button", { class: "small", onclick: add(() => ({ do: "item", who: 0, what: "Potion", target: 0 })) }, "+ Item"),
        h("button", { class: "small", onclick: add(() => ({ do: "limit", who: 0, what: "1-1", target: detail.enemies[0]?.actor ?? null })) }, "+ Snap!"),
        h("button", { class: "small", onclick: add(() => ({ do: "wait", frames: 600 })) }, "+ Wait"),
        h("button", { class: "small", onclick: add(() => ({ do: "finish" })) }, "+ Finish")));
  }
  function actionBar() {
    const name = h("input", { value: spec.name || "", placeholder: "scenario-name", size: 18, "aria-label": "Scenario name", oninput: (e) => { spec.name = e.target.value; saveDraft(); } });
    const toml = h("pre", { class: "cb-toml", hidden: true });
    return h("div", { class: "cb-actions" },
      h("div", { class: "actions" },
        h("button", { class: "primary", id: "cb-run", onclick: startRun, title: "Headless, in a worker process: log, timeline, contact sheet, clip" }, "▶ Run"),
        h("button", { id: "cb-play-btn", onclick: startPlay, title: "The play stream from this setup (up to the first turn); your pad" }, "🎮 Play"),
        h("span", { class: "grow" }),
        name,
        h("button", { onclick: () => saveScenario(name.value, false), disabled: !CAT.editable, title: CAT.editable ? "Write tests/scenarios/<name>.toml" : "read-only: run the studio in a task worktree to save" }, "Save as scenario"),
        h("button", { onclick: async () => {
          if (!toml.hidden) { toml.hidden = true; return; }
          const r = await api("/api/combat/toml", { method: "POST", body: { spec } });
          toml.textContent = (r.problems.length ? "# problems:\n# " + r.problems.join("\n# ") + "\n\n" : "") + r.toml; toml.hidden = false;
        } }, "TOML")),
      toml);
  }
  async function saveScenario(name, overwrite) {
    name = slug(name || spec.name);
    try {
      const r = await api(`/api/combat/scenarios/${name}`, { method: "PUT", body: { spec, overwrite } });
      toast(`saved ${r.saved}; ${r.run}`);
    } catch (e) {
      if (e.status === 409 && confirm(`${e.message}\nOverwrite?`)) return saveScenario(name, true);
    }
  }

  // ------------------------------------------------------------------ scripted runs
  async function startRun() {
    spec.image = image;
    const { id } = await api("/api/combat/runs", { method: "POST", body: spec });
    toast("run queued");
    watchRun(id);
  }
  function watchRun(id) {
    clearTimeout(runPoll);
    const tick = async () => {
      let st;
      try { st = await api(`/api/combat/runs/${id}`); } catch { return; }
      if (st.state === "queued" || st.state === "running") { renderProgress(st); runPoll = setTimeout(tick, 700); return; }
      lastRun = st; renderRun(st); if (side === "runs") renderList();
    };
    tick();
  }
  async function openRun(id) {
    const st = await api(`/api/combat/runs/${id}`);
    if (st.run && st.run.spec) {
      if (location.hash !== `#combat/run/${id}`) history.replaceState(null, "", `#combat/run/${id}`);
      lastRun = st;
      if (!spec || spec.battle !== st.run.spec.battle) { spec = null; await open(st.run.spec.battle, { ...st.run.spec, image }); }
      renderRun(st);
      $("#cb-out")?.scrollIntoView({ behavior: "smooth" });
    } else watchRun(id);
  }
  function renderProgress(st) {
    const out = $("#cb-out"); if (!out) return;
    out.innerHTML = "";
    const last = st.progress[st.progress.length - 1];
    const live = st.live;
    out.append(h("div", { class: "row" }, h("b", {}, st.state === "queued" ? "queued (one run at a time)" : "running… "), last ? `${last.what} · ${last.t}s` : "",
      live ? h("div", { class: "cb-bars" }, Object.entries(live.actors).map(([k, [hp, mp]]) => h("span", { class: "chip" }, `${actorName(k)} ${hp} HP ${mp} MP`)),
        h("span", { class: "hint" }, ` frame ${live.frame}${live.acting ? " · acting " + hex(live.acting) : ""}${live.song ? " · song " + live.song : ""}`)) : null));
  }
  const actorName = (k) => {
    k = Number(k);
    if (k < 4) { const p = (lastRun?.run?.actors || {})[k]; return p || (spec.party[k] ? memberName(spec.party[k].who) : `party ${k}`); }
    return (detail?.enemies || []).find((e) => e.actor === k)?.name || `enemy ${k}`;
  };
  function effectText(e) {
    const parts = [];
    if (e.hp) parts.push(`${e.hp > 0 ? "+" : "−"}${Math.abs(e.hp)} HP`);
    if (e.mp) parts.push(`${e.mp > 0 ? "+" : "−"}${Math.abs(e.mp)} MP`);
    for (const c of e.gained || []) parts.push("+" + c);
    for (const c of e.lost || []) parts.push("−" + c);
    return `${e.name}: ${parts.join(", ")}`;
  }
  function renderRun(st) {
    const out = $("#cb-out"); if (!out) return;
    out.innerHTML = "";
    const r = st.run;
    if (!r) { out.append(h("div", { class: "row err" }, `run ${st.id} failed before writing a report`, h("pre", {}, (st.console || []).join("\n")))); return; }
    const url = st.url, t = r.timings || {};
    const fails = (r.checks || []).filter((c) => !c.ok);
    out.append(h("div", { class: "row" },
      h("div", { class: "cb-sum" }, h("b", { class: r.ok ? "ok" : "bad" }, r.ok ? "✓ ran" : "✗ " + (r.error || `${fails.length} expectation(s) failed`)),
        r.result ? h("span", { class: "chip" }, r.result) : null,
        h("span", { class: "hint" }, ` ${r.id} · ${r.channel} build ${r.build_key} · ${r.seconds} s wall: start ${t.start?.cached ? "cached" : (t.start?.seconds ?? "?") + " s"}, setup ${t.setup_s ?? "?"} s, battle on screen ${t.battle_on_s ?? "?"} s; ${r.frames} battle frames (${secs(r.frames || 0)} of game)`)),
      r.error && r.trace ? h("details", {}, h("summary", { class: "err" }, "trace"), h("pre", {}, r.trace)) : null,
      h("div", { class: "cb-media" },
        r.files?.clip ? h("video", { src: url + r.files.clip, controls: true, playsinline: true, preload: "metadata", class: "movie" }) : null,
        h("div", {}, r.files?.sheet ? h("a", { href: url + r.files.sheet, target: "_blank" }, h("img", { src: url + r.files.sheet, class: "cb-sheet", alt: "contact sheet" })) : null,
          r.files?.audio ? h("div", {}, h("span", { class: "hint" }, "the battle's sound "), h("audio", { src: url + r.files.audio, controls: true, preload: "none" })) : null,
          (r.shots || []).length ? h("div", { class: "hint" }, "shots: ", r.shots.map((s) => h("a", { href: url + s, target: "_blank" }, s + " "))) : null)),
      timeline(r), logTable(r), checksTable(r, st.suggest), boardBox(r)));
  }
  function logTable(r) {
    const rows = r.log || [];
    const tb = h("tbody");
    for (const row of rows) {
      const src = row.side === "enemy" && row.attack ? h("button", { class: "link", onclick: () => focusData(`atk-${row.attack}`) }, hex(row.attack))
        : row.kernel !== null && row.kernel !== undefined ? h("button", { class: "link", onclick: (e) => showSpell(row.kernel, e.target) }, `KERNEL ${row.kernel}`) : null;
      tb.append(h("tr", { class: "cb-" + row.side },
        h("td", { class: "mono" }, secs(row.frame)),
        h("td", {}, row.who_name || (row.side === "step" ? `step ${row.step}` : row.side)),
        h("td", {}, row.what || row.kind, row.target_name ? ` → ${row.target_name}` : "", row.error ? h("span", { class: "err" }, " " + row.error) : null, row.note ? h("span", { class: "hint" }, " " + row.note) : null),
        h("td", {}, (row.effects || []).map((e) => h("div", { class: e.hp < 0 ? "dmg" : e.hp > 0 ? "heal" : "" }, effectText(e))), (row.lines || []).map((l) => h("div", { class: "cb-line" }, `“${l}”`))),
        h("td", {}, src)));
    }
    return h("details", { open: true }, h("summary", {}, h("b", {}, `Log (${rows.length})`), h("span", { class: "hint" }, " party actions from the turns, enemy actions from the attack executing (RAM 0x800F83CE)")),
      h("div", { class: "cb-scroll" }, h("table", { class: "grid cb-log" }, h("thead", {}, h("tr", {}, ["time", "who", "action", "effect", "source"].map((x) => h("th", {}, x)))), tb)));
  }
  function timeline(r) {
    const tl = r.timeline || {}, samples = tl.samples || [];
    if (!samples.length) return null;
    const W = 900, H = 46, T = Math.max(1, samples[samples.length - 1][0]);
    const actors = [...new Set(samples.flatMap((s) => Object.keys(s[1])))].sort((a, b) => a - b);
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${actors.length * (H + 8) + 16}`); svg.setAttribute("class", "cb-tl");
    const el = (name, attrs) => { const e = document.createElementNS(svgNS, name); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
    actors.forEach((k, i) => {
      const y0 = i * (H + 8) + 4, max = (tl.max || {})[k] || [1, 1];
      const pts = (j, scale) => samples.filter((s) => s[1][k]).map((s) => `${(s[0] / T * W).toFixed(1)},${(y0 + H - s[1][k][j] / Math.max(1, scale) * H).toFixed(1)}`).join(" ");
      svg.append(el("rect", { x: 0, y: y0, width: W, height: H, class: "bg" }));
      svg.append(el("polyline", { points: pts(0, max[0]), class: k < 4 ? "hp party" : "hp enemy" }));
      if (max[1]) svg.append(el("polyline", { points: pts(1, max[1]), class: "mp" }));
      let last = 0;
      for (const s of samples) { const st = s[1][k]?.[2] ?? 0; if (st !== last && st & ~1) { const tx = el("text", { x: (s[0] / T * W).toFixed(1), y: y0 + 10, class: "cond" }); tx.textContent = "◆"; svg.append(tx); } last = st; }
      const lab = el("text", { x: 4, y: y0 + H - 4, class: "lab" }); lab.textContent = `${actorName(k)} ${max[0]} HP`; svg.append(lab);
    });
    for (const row of r.log || []) if (row.side === "party" || row.side === "enemy") svg.append(el("line", { x1: row.frame / T * W, x2: row.frame / T * W, y1: actors.length * (H + 8), y2: actors.length * (H + 8) + 12, class: row.side }));
    for (const sg of tl.songs || []) { const x = sg.frame / T * W; svg.append(el("line", { x1: x, x2: x, y1: 0, y2: actors.length * (H + 8), class: "song" })); }
    const songs = (tl.songs || []).map((s) => (r.log || []).find((x) => x.kind === "song" && x.frame === s.frame)?.what || `song ${s.song}`);
    return h("details", { open: true }, h("summary", {}, h("b", {}, "Timeline"), h("span", { class: "hint" }, ` HP (line) and MP (dashed) per fighter, ◆ conditions changed, ticks: actions (party gold, enemies red), song changes: ${songs.join(" → ") || "none"}`)), svg);
  }
  function checksTable(r, suggest) {
    const checks = r.checks || [];
    const useSuggest = () => {
      const pf = r.scenario.play_from;
      for (const [step, ex] of Object.entries(suggest || {})) {
        const i = Number(step) - pf - 1;
        if (spec.turns[i]) spec.turns[i].expect = ex;
      }
      saveDraft(); render(); toast("expectations from this run added to the turns: check them, then Save as scenario");
    };
    return h("details", { open: checks.length > 0 }, h("summary", {}, h("b", {}, `Expectations (${checks.filter((c) => c.ok).length}/${checks.length} hold)`)),
      checks.length ? h("table", { class: "grid" }, h("tbody", {}, checks.map((c) => h("tr", {}, h("td", {}, c.step), h("td", { class: "mono" }, c.expect), h("td", { class: c.ok ? "ok" : "bad" }, c.ok ? "ok" : "FAILED " + (c.error || c.value)))))) : h("p", { class: "hint" }, "none in this setup"),
      suggest && Object.keys(suggest).length ? h("div", { class: "actions" }, h("button", { onclick: useSuggest }, "Expect what happened"), h("span", { class: "hint" }, Object.values(suggest).flat().slice(0, 4).join(" · "), "…")) : null);
  }
  function boardBox(r) {
    const bosses = detail?.bosses || [];
    if (!r.ok || !r.files?.sheet) return null;
    const pick = h("select", {}, bosses.map((b) => h("option", { value: b.asset }, `${b.cameo} (${b.asset})`)));
    const note = h("input", { placeholder: "note (optional)", size: 30 });
    return h("details", {}, h("summary", {}, h("b", {}, "Review board"), h("span", { class: "hint" }, ` the sheet is in-game shot ${(r.board || []).join(", ") || "(not attached: no boss key)"} for the board automatically`)),
      bosses.length ? h("div", { class: "actions" }, pick, note, h("button", { onclick: async () => {
        const who = store.get("rv.who") || "";
        const res = await api(`/api/combat/runs/${r.id}/attach`, { method: "POST", body: { asset: pick.value, note: note.value, who } });
        toast(`attached to ${res.asset}`);
      } }, "Attach as a review note")) : h("p", { class: "hint" }, "no boss in this fight"));
  }

  // ------------------------------------------------------------------ interactive
  async function startPlay() {
    spec.image = image;
    const box = $("#cb-play"); box.innerHTML = "";
    box.append(h("div", { class: "row" }, "starting the play worker and setting the battle up…"));
    const r = await api("/api/combat/play", { method: "POST", body: spec });
    renderPlay(r);
  }
  function renderPlay(r) {
    const box = $("#cb-play"); box.innerHTML = "";
    const frame = h("iframe", { src: r.url + "?t=" + Date.now(), class: "cb-frame", allow: "fullscreen; gamepad; autoplay", title: "play stream" });
    const panel = h("div", { class: "cb-state" }, h("p", { class: "hint" }, "waiting for the battle…"));
    box.append(h("div", { class: "row" },
      h("div", { class: "actions" }, h("b", {}, "Play"), h("span", { class: "hint" }, ` the setup and its first ${r.play_from} steps ran; the pad is yours. `),
        h("a", { href: r.url, target: "_blank" }, "open full screen"), h("span", { class: "grow" }),
        h("button", { onclick: async () => { await api("/api/combat/play", { method: "DELETE" }); clearTimeout(playPoll); box.innerHTML = ""; } }, "■ Stop")),
      h("div", { class: "cb-playgrid" }, frame, panel)));
    pollPlay(panel);
  }
  function pollPlay(panel) {
    clearTimeout(playPoll);
    const tick = async () => {
      if (!document.body.contains(panel)) return;
      let st;
      try { st = await api("/api/combat/play"); } catch { playPoll = setTimeout(tick, 2000); return; }
      drawState(panel, st);
      if (st.running) playPoll = setTimeout(tick, $("#tabs button[data-tab=combat]")?.classList.contains("on") ? 500 : 3000);
    };
    tick();
  }
  function drawState(panel, st) {
    panel.innerHTML = "";
    const b = st.battle;
    panel.append(h("div", { class: "cb-row" }, Object.entries(TOGGLES).map(([k, label]) => h("label", { class: "check" },
      h("input", { type: "checkbox", checked: !!(st.toggles || {})[k], onchange: (e) => api("/api/combat/play/toggles", { method: "POST", body: { [k]: e.target.checked } }) }), label))));
    if (st.busy) panel.append(h("p", { class: "warn" }, st.busy));
    for (const m of (st.messages || []).slice(-2)) panel.append(h("p", { class: m.type === "error" ? "err" : "hint" }, m.message || (m.image ? "loaded " + m.image.split("/").pop() : "")));
    if (!b) { panel.append(h("p", { class: "hint" }, st.running ? `no battle loaded (${st.game?.module || "?"})` : "stopped")); return; }
    const acting = b.acting ? (detail?.attack_names || {})[hex(b.acting)] : null;
    // an action from RAM (T109): an enemy's scene attack, a party command with its item/spell id, or an enemy turn not decided yet
    const COMMANDS = { 1: "Attack", 2: "Bits", 3: "Cameo", 4: "Item", 20: "Snap!" };
    const actText = (a) => a.attack !== null && a.attack !== undefined ? `${(detail?.attack_names || {})[hex(a.attack)] || ""} ${hex(a.attack)}`
      : a.command === null ? "its turn (the AI picks when it starts)"
      : `${COMMANDS[a.command] || "command " + a.command}${a.action ? " #" + a.action : ""}`;
    const actChip = (label, a) => a ? h("span", { class: "chip", title: a.targets?.length ? "on " + a.targets.map(actorName).join(", ") : "" },
      `${label}: ${actorName(a.actor)} · ${actText(a)}${a.targets?.length ? " → " + a.targets.map(actorName).join(", ") : ""}`) : null;
    panel.append(h("p", {}, h("b", {}, `battle ${b.battle}`), b.menu ? ` · menu: ${b.menu}${b.menu_actor !== null ? " (" + actorName(b.menu_actor) + ")" : ""}` : "",
      b.acting ? h("span", { class: "chip" }, `acting: ${acting || ""} ${hex(b.acting)}`) : null),
      b.current || b.next ? h("p", {}, actChip("now", b.current), " ", actChip("next", b.next),
        (b.queue || []).length > 1 ? h("span", { class: "hint" }, ` +${b.queue.length - 1} waiting`) : null) : null,
      b.message ? h("p", { class: "cb-line" }, `“${b.message}”`) : null,
      h("p", { class: "hint" }, b.song_name || ""));
    for (const [k, a] of Object.entries(b.actors)) {
      const pct = (v, m) => `${Math.max(0, Math.min(100, m ? v / m * 100 : 0)).toFixed(0)}%`;
      panel.append(h("div", { class: "cb-fighter" + (Number(k) >= 4 ? " enemy" : "") },
        h("div", { class: "cb-row" }, h("b", {}, actorName(k)), h("span", { class: "hint" }, ` Lv ${a.level}`), h("span", { class: "grow" }), h("span", { class: "mono" }, `${a.hp}/${a.max_hp}`)),
        h("div", { class: "cb-bar hp" }, h("i", { style: `width:${pct(a.hp, a.max_hp)}` })),
        a.max_mp ? h("div", { class: "cb-bar mp" }, h("i", { style: `width:${pct(a.mp, a.max_mp)}` })) : null,
        h("div", { class: "cb-bar atb" + (a.atb === 65535 ? " ready" : "") }, h("i", { style: `width:${pct(a.atb, 65535)}` })),
        a.conditions.length ? h("div", {}, a.conditions.map((c) => h("span", { class: "chip" }, c))) : null));
    }
  }

  // ------------------------------------------------------------------ data
  function trace(rows) {
    return h("div", { class: "cb-scroll" }, h("table", { class: "grid cb-trace" }, h("thead", {}, h("tr", {}, ["field", "FF7", "build", "mod/", "source"].map((x) => h("th", {}, x)))),
      h("tbody", {}, rows.map((r) => h("tr", { class: r.warn ? "warnrow" : r.source ? "changed" : "" }, h("td", {}, r.field), h("td", { class: "mono" }, String(r.ff7 ?? "")), h("td", { class: "mono" }, String(r.build ?? "")),
        h("td", { class: "mono" }, r.mod !== undefined ? String(r.mod) : ""), h("td", { class: "hint" }, r.source || "", r.warn ? h("span", { class: "warn" }, " " + r.warn) : null))))));
  }
  function dataCard() {
    const d = detail;
    const box = h("details", { class: "row cb-card", id: "cb-data" }, h("summary", {}, h("b", {}, "Data"), h("span", { class: "hint" }, " the build's records next to FF7's and the mod/ file that sets them")));
    for (const e of d.enemies) {
      if (e.same_as !== undefined && e.same_as !== null) { box.append(h("p", { class: "hint" }, `${e.actor}: ${e.name}, the same record as ${e.same_as}`)); continue; }
      if (!e.trace) continue;
      box.append(h("details", { class: "cb-enemy", open: d.enemies.indexOf(e) === 0 }, h("summary", {}, h("b", {}, `${e.actor}: ${e.name}`), h("span", { class: "hint" }, ` enemy ${hex(e.id)}${e.ff7 && e.ff7 !== e.name ? " · FF7 " + e.ff7 : ""} · HP ${e.stats.hp} · Lv ${e.stats.level}`)),
        trace(e.trace),
        h("p", {}, h("b", {}, "elements "), e.elements.length ? e.elements.map((x) => h("span", { class: "chip" }, `${x.element}: ${x.rate}`)) : "none",
          h("b", {}, " · immune to "), e.immune.length ? e.immune.join(", ") : "nothing",
          h("b", {}, " · drops/steals "), e.drops.length ? e.drops.map((x) => `${x.steal ? "steal" : "drop"} ${x.name} (${x.chance}/64)`).join(", ") : "none"),
        h("h3", {}, "Attacks"), e.attacks.map((a) => h("details", { id: `atk-${a.id}` }, h("summary", {}, `${hex(a.id)} ${a.name || "(no name)"}`, h("span", { class: "hint" }, ` power ${a.record.power} · ${a.elements.join("/") || "no element"}${a.status.length ? " · " + a.status.join("/") : ""} · target ${a.target.join("+")}`)),
          trace(a.trace))),
        h("h3", {}, "AI"), e.ai.map((sc) => h("details", { open: sc.name === "main" }, h("summary", {}, `${sc.name} (${sc.ops.length} ops)`),
          h("ol", { class: "cb-ai" }, sc.ops.map((op) => h("li", { class: "k-" + op.kind, value: op.pos }, op.kind === "say" ? h("span", {}, "say ", h("b", {}, `“${op.text}”`),
            op.line !== null && op.line !== undefined ? h("span", { class: "hint" }, ` ${d.lines_file} ## ${op.line}${op.mod ? " (rewritten)" : ""}`) : null) : op.text)))))));
    }
    if (d.formation_ai?.length) box.append(h("h3", {}, "Formation AI lines"), h("ul", {}, d.formation_ai.flatMap((s) => s.lines.map((l) => h("li", {}, `${s.name}: “${l}”`)))));
    if (d.lines.length) box.append(h("h3", {}, `Battle lines (${d.lines_file})`), h("div", { class: "cb-scroll" }, h("table", { class: "grid" }, h("tbody", {}, d.lines.map((l) => h("tr", {},
      h("td", {}, l.index), h("td", {}, l.text), h("td", { class: "hint" }, l.mod ? "mod/ rewrite" : l.text !== l.ff7 ? `FF7: ${l.ff7}` : "FF7's"), h("td", { class: "hint" }, `${l.owner} ${l.script}`)))))));
    return box;
  }
  function focusData(id) {
    const d = $("#cb-data"); if (!d) return;
    d.open = true;
    const el = document.getElementById(id);
    if (el) { el.open = true; el.closest(".cb-enemy") && (el.closest(".cb-enemy").open = true); el.scrollIntoView({ behavior: "smooth", block: "center" }); el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 1500); }
  }
  async function showSpell(idx, anchor) {
    const d = await api(`/api/combat/spell/${idx}?image=${encodeURIComponent(image)}`);
    const box = h("div", { class: "row cb-spell" }, h("b", {}, `KERNEL attack ${idx}`), h("span", { class: "hint" }, ` power ${d.record.power} · ${d.elements.join("/") || "no element"} · ${d.sources.join(", ") || "no mod/ file sets it"}`), trace(d.trace));
    anchor.closest("tr").after(h("tr", {}, h("td", { colspan: 5 }, box)));
  }

  window.FS7combat = { show, open: async (rest) => {
    await show();
    if (rest[0] === "run" && rest[1]) return openRun(rest[1]);
    if (rest[0] === "scenario" && rest[1]) return openScenario(rest[1]);
    if (rest[0] && /^\d+$/.test(rest[0])) return open(Number(rest[0]), spec && spec.battle === Number(rest[0]) ? spec : null);
  } };
})();
