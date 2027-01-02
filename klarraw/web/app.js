"use strict";
const $ = (id) => document.getElementById(id);
const token = document.querySelector("meta[name=token]").content;
let init, files = [], outDir = "", models = [], devices = [], preview = null, spot = [0.5, 0.5], running = false, listKey = "", watchKey = "", comparing = 0;

async function call(name, data = {}) {
  let r;
  try {
    r = await fetch("/api/" + name, { method: "POST", headers: { "X-KlarRaw": token }, body: JSON.stringify(data) });
  } catch { throw new Error("KlarRaw antwortet nicht mehr. Bitte neu starten."); }
  const d = await r.json();
  if (!r.ok) throw new Error(d.error);
  return d;
}
const fail = (e) => { $("error").textContent = e ? e.message : ""; $("error").hidden = !e; };
const guard = (f) => async (...a) => { try { fail(); await f(...a); } catch (e) { fail(e); } };
function el(tag, props = {}, ...kids) { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; }
const time = (s) => s < 90 ? Math.round(s) + " s" : s < 5400 ? Math.round(s / 60) + " min" : (s / 3600).toFixed(1).replace(".", ",") + " h";

const denoisers = () => models.filter((m) => !m.enlarges);
const settings = () => ({
  model: $("model").value, auto_strength: $("auto_strength").checked, luma: +$("luma").value, chroma: +$("chroma").value,
  sharpen: $("sharpen").value, lens: $("lens").checked, hot_pixels: $("hot_pixels").checked, jpeg: $("jpeg").checked, device: $("device").value || "cpu", threads: +$("threads").value });
const request = () => ({ folder: $("folder").value.trim(), out: $("out").value.trim(), recursive: $("recursive").checked, existing: $("existing").value, settings: settings() });

function paint() {
  $("luma-out").textContent = $("luma").value + " %";
  $("chroma-out").textContent = $("chroma").value + " %";
  $("luma-row").hidden = $("auto_strength").checked;
  const m = models.find((m) => m.id === $("model").value);
  $("model-note").textContent = (m || init.choices.find((c) => c.id === $("model").value) || { note: "" }).note;
}

// ---- where to compute
async function loadDevices(wanted, watchDevice, enlargeDevice) {
  devices = (await call("devices")).devices;
  $("device").replaceChildren(...devices.map((d) => el("option", { value: d.id, textContent: d.ok ? d.name : d.name + " (nicht verfügbar)", disabled: !d.ok })));
  for (const id of ["wdevice", "udevice"]) $(id).replaceChildren(...[...$("device").options].map((o) => o.cloneNode(true)));
  for (const [id, w] of [["device", wanted], ["wdevice", watchDevice], ["udevice", enlargeDevice]]) {
    $(id).value = devices.some((d) => d.id === w && d.ok) ? w : "cpu"; $(id + "-row").hidden = devices.length < 2;
  }
  drawDevice();
}
function drawDevice() {
  const d = devices.find((d) => d.id === $("device").value), off = devices.filter((d) => !d.ok);
  $("device-note").textContent = [d && d.note, ...off.filter((o) => o.note).map((o) => `${o.name}: ${o.note}`)].filter(Boolean).join(" · ");
}
$("device").onchange = drawDevice;
$("measure").onclick = guard(async () => {
  $("measure").disabled = true; $("measured").replaceChildren();
  try {
    for (const d of devices.filter((d) => d.ok)) {
      const li = el("li", { textContent: `${d.name}: misst …` }); $("measured").append(li);
      try {
        const r = await call("measure", { settings: { ...settings(), device: d.id } });
        li.textContent = r.problem || `${d.name}: ${r.seconds.toFixed(2).replace(".", ",")} s je Kachel`;
      } catch (e) { li.remove(); throw e; }
    }
  } finally { $("measure").disabled = false; }
});

const TABS = ["batch", "watch", "compare", "enlarge", "bench", "models"];
function tab(name) {
  for (const t of TABS) {
    $("view-" + t).hidden = t !== name;
    $("tab-" + t).setAttribute("aria-selected", t === name);
  }
  $("settings").hidden = name === "enlarge" || name === "bench"; // it is about RAW files
  if (name === "compare" && files.length && !preview) guard(loadPreview)();
}
for (const t of TABS) $("tab-" + t).onclick = () => tab(t);

// ---- folder and list
let scanNo = 0;
async function scan() {
  const n = ++scanNo;
  files = []; preview = null; previewNo++; $("stage").hidden = true; $("results").replaceChildren(); $("compare").disabled = true;
  if ($("folder").value.trim()) {
    $("summary").textContent = "Ordner wird gelesen …";
    try {
      const d = await call("files", request());
      if (n !== scanNo) return;
      files = d.files; outDir = d.out;
    } catch (e) { $("summary").textContent = "Kein Ordner geladen"; $("go").disabled = true; $("cfile").replaceChildren(); throw e; }
  }
  $("cfile").replaceChildren(...files.map((f) => el("option", { value: f.path, textContent: f.name })));
  $("cinfo").textContent = files.length ? "" : "Zuerst links einen RAW-Ordner wählen.";
  if (!running) idle();
  if (!$("view-compare").hidden && files.length) await loadPreview();
}
function idle() {
  listKey = "";
  $("go").disabled = !files.length; $("go").hidden = false; $("stop").hidden = true; $("total").hidden = true;
  $("summary").textContent = files.length ? `${files.length} RAW-Datei${files.length > 1 ? "en" : ""} → ${outDir}` : $("folder").value.trim() ? "Keine RAW-Dateien in diesem Ordner" : "Noch kein Ordner gewählt";
  $("list").replaceChildren(...(files.length ? [table(files.map((f) => [f.name, f.mb + " MB"]), ["Datei", "Größe"])] : []));
}
function table(rows, head) {
  const cell = (tag, c, i) => c instanceof Node ? el(tag, {}, c) : el(tag, { textContent: c, className: i && i === head.length - 1 ? "num" : "" });
  return el("table", {}, el("thead", {}, el("tr", {}, ...head.map((h, i) => cell("th", h, i)))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((c, i) => cell("td", c, i))))));
}

$("go").onclick = guard(async () => {
  const need = (init.choices.find((c) => c.id === $("model").value) || { needs: [$("model").value] }).needs;
  if (models.some((m) => need.includes(m.id) && !m.ready)) { tab("models"); throw new Error("Bitte zuerst laden: " + models.filter((m) => need.includes(m.id) && !m.ready).map((m) => m.name).join(", ")); }
  await call("start", request()); running = true; await poll();
});
$("stop").onclick = guard(async () => { $("stop").disabled = true; await call("stop"); });
$("show").onclick = guard(() => call("open", { path: $("show").dataset.path }));

// by the clock, since two pictures can be in work at once; skipped ones cost nothing.
// `share`: from how much of a picture on there is an estimate; `size`: what counts a picture
function summary(b, now, share = 0.1, size = () => 1) {
  const count = (st) => b.items.filter((i) => i.state === st).length;
  const open = b.items.filter((i) => ["wartet", "läuft"].includes(i.state));
  const work = b.items.reduce((a, i) => a + size(i) * (i.seconds ? 1 : i.state === "läuft" ? i.progress : 0), 0);
  const per = work > share ? (now - b.started) / work : 0;
  const left = per * open.reduce((a, i) => a + size(i) * (1 - i.progress), 0);
  return b.message ? b.message : b.running
    ? `${b.items.length - open.length} von ${b.items.length} erledigt` + (per ? `, noch etwa ${time(left)}` : "")
    : [`${count("fertig")} fertig`, count("übersprungen") && `${count("übersprungen")} übersprungen`, count("Fehler") && `${count("Fehler")} mit Fehler`, count("abgebrochen") && `${count("abgebrochen")} abgebrochen`].filter(Boolean).join(", ") + (count("fertig") > 1 ? ` in ${time(b.finished - b.started)}` : "") + ` → ${b.out}`;
}
async function poll() {
  const s = await call("status"), b = s.batch, was = running;
  running = b.running;
  downloads(s.downloads); $("doing").textContent = s.doing; $("doing").hidden = !s.doing;
  drawWatch(s.watch); drawEnlarge(s); drawBench(s);
  if (!b.items.length || (!running && !was)) return;
  const done = b.items.reduce((a, i) => a + (["wartet", "läuft"].includes(i.state) ? i.progress : 1), 0);
  const count = (st) => b.items.filter((i) => i.state === st).length;
  $("go").hidden = running; $("stop").hidden = !running; if (!running) $("stop").disabled = false;
  $("total").hidden = !running; $("total").value = done / b.items.length;
  $("show").hidden = !init.local || !count("fertig"); $("show").dataset.path = b.out;
  $("summary").textContent = summary(b, s.now);
  const key = JSON.stringify(b.items);
  if (key !== listKey) {
    listKey = key;
    $("list").replaceChildren(table(b.items.map(row), ["Datei", "Status", "Modell, Stärke", "Zeit"]));
  }
  $("go").disabled = !files.length;
}
function row(i) {
  const st = el("span", { className: i.state, textContent: i.state === "läuft" ? `läuft, ${Math.round(i.progress * 100)} %` : i.state });
  const m = models.find((m) => m.id === i.model);
  const w = el("div", {}, st); if (i.note) w.append(el("span", { className: "note", textContent: i.note }));
  return [i.name, w, m ? `${m.name}, ${Math.round(i.luma * 100)} %` + (devices.length > 1 && i.device ? ", " + devices.find((d) => d.id === i.device).name.replace(/ \(.*/, "") : "") : "", i.seconds ? time(i.seconds) : ""];
}

// ---- watched folder
function drawWatch(w) {
  const key = JSON.stringify(w);
  if (key === watchKey) return;
  watchKey = key;
  $("won").textContent = w.on ? "Änderungen übernehmen" : "Einschalten"; $("woff").hidden = $("wnow").hidden = !w.on;
  $("tab-watch").textContent = w.on ? "Überwachung an" : "Überwachung";
  const busy = w.items.some((i) => i.state === "läuft");
  $("wstate").textContent = !w.on ? "Aus" : w.message || (busy ? "Verarbeitet neue Bilder" + (w.waiting ? `, ${w.waiting} warten` : "") : w.copying ? `${w.copying} neu, wartet auf das Ende des Kopierens` : w.looked ? "Wartet auf neue Bilder" : "Liest den Ordner …");
  $("wstate").className = w.on && w.message ? "Fehler" : w.on ? "fertig" : "";
  const s = w.settings, m = models.find((m) => m.id === s.model), d = devices.find((d) => d.id === w.device);
  $("wactive").textContent = !w.on ? "" : [`Überwacht ${w.folder}`, `Ergebnisse ${w.out ? "in " + w.out : "in KlarRaw neben den Bildern"}`, m ? m.name : "Modell " + (init.choices.find((c) => c.id === s.model) || { name: "Automatisch" }).name,
    "Schärfe " + ([...$("sharpen").options].find((o) => o.value === s.sharpen) || { textContent: s.sharpen }).textContent, d && devices.length > 1 && d.name, [...$("wevery").options].find((o) => +o.value === w.every)?.textContent,
    w.looked && "zuletzt nachgesehen " + new Date(w.looked * 1000).toLocaleTimeString("de-DE", { hour: "2-digit", minute: "2-digit" })].filter(Boolean).join(" · ");
  $("wlist").replaceChildren(...(w.items.length ? [table(w.items.slice().reverse().map((i) => [new Date(i.at * 1000).toLocaleString("de-DE", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" }), ...row(i)]), ["Beginn", "Datei", "Status", "Modell, Stärke", "Zeit"])] : []));
}
$("won").onclick = guard(async () => {
  $("won").disabled = true;
  try {
    await call("watch", { on: true, folder: $("wfolder").value.trim(), out: $("wout").value.trim(), device: $("wdevice").value || "cpu", every: +$("wevery").value, existing: $("wexisting").checked, settings: settings() });
    $("wexisting").checked = false; await poll();
  } finally { $("won").disabled = false; }
});
$("wnow").onclick = guard(async () => { await call("look"); await poll(); });
$("woff").onclick = guard(async () => { await call("watch", { on: false }); await poll(); });

// ---- enlarging
let pictures = [], enlarging = false, enlargeKey = "", pictureNo = 0;
const wantEnlarge = () => ({ source: $("usource").value.trim(), out: $("uout").value.trim(), existing: $("uexisting").value,
  settings: { model: $("umodel").value, scale: +$("uscale").value, format: $("uformat").value, device: $("udevice").value || "cpu", threads: +$("threads").value } });
const pixels = (s) => s ? `${s[0]} × ${s[1]}` : "";
async function readPictures() {
  const n = ++pictureNo, q = wantEnlarge();
  pictures = []; drawPictures();
  if (!q.source) return;
  if (!enlarging) $("usummary").textContent = "Bilder werden gelesen …";
  try {
    const d = await call("pictures", q);
    if (n !== pictureNo) return;
    pictures = d.files; pictures.out = d.out;
  } finally { if (n === pictureNo) drawPictures(); }
}
function drawPictures() {
  const m = models.find((m) => m.id === $("umodel").value), k = +$("uscale").value;
  $("umodel-note").textContent = m ? m.note.replace("Zum Vergrößern: ", "").replace(/^./, (c) => c.toUpperCase()) : "";
  if (enlarging) return;
  enlargeKey = "";
  $("ugo").disabled = !pictures.length; $("ushow").hidden = true;
  $("usummary").textContent = pictures.length ? `${pictures.length} Bild${pictures.length > 1 ? "er" : ""} → ${pictures.out}` : "Noch nichts gewählt";
  $("ulist").replaceChildren(...(pictures.length ? [table(pictures.map((p) => [p.name, pixels(p.size), p.size ? `${pixels(p.size.map((x) => x * k))} (${(p.size[0] * p.size[1] * k * k / 1e6).toFixed(p.size[0] * p.size[1] * k * k < 1e7 ? 1 : 0).replace(".", ",")} MP)` : ""]), ["Datei", "Jetzt", "Danach"])] : []));
}
function drawEnlarge(s) {
  const b = s.enlarge, was = enlarging;
  enlarging = b.running;
  if (!b.items.length || (!enlarging && !was)) return;
  $("ugo").hidden = enlarging; $("ustop").hidden = !enlarging; if (!enlarging) $("ustop").disabled = false;
  $("utotal").hidden = !enlarging; $("utotal").value = b.items.reduce((a, i) => a + (["wartet", "läuft"].includes(i.state) ? i.progress : 1), 0) / b.items.length;
  $("ushow").hidden = enlarging || !init.local || !b.items.some((i) => i.state === "fertig"); $("ushow").dataset.path = b.out;
  $("usummary").textContent = summary(b, s.now, 0.03);
  $("ugo").disabled = !pictures.length;
  const key = JSON.stringify(b.items);
  if (key === enlargeKey) return;
  enlargeKey = key;
  $("ulist").replaceChildren(table(b.items.map((i) => {
    const d = devices.length > 1 && devices.find((d) => d.id === i.device), m = models.find((m) => m.id === i.model);
    return [i.name, row(i)[1], m ? [m.name, pixels(i.size), d && d.name.replace(/ \(.*/, "")].filter(Boolean).join(", ") : "", i.seconds ? time(i.seconds) : ""];
  }), ["Datei", "Status", "Modell, Größe", "Zeit"]));
}
$("ugo").onclick = guard(async () => {
  const m = models.find((m) => m.id === $("umodel").value);
  if (!m.ready) { tab("models"); throw new Error("Bitte zuerst laden: " + m.name); }
  await call("enlarge", wantEnlarge()); enlarging = true; await poll();
});
$("ustop").onclick = guard(async () => { $("ustop").disabled = true; await call("stop", { what: "enlarge" }); });
$("ushow").onclick = guard(() => call("open", { path: $("ushow").dataset.path }));
for (const id of ["usource", "uout"]) $(id).onchange = guard(readPictures);
for (const id of ["umodel", "uscale"]) $(id).onchange = drawPictures;

// ---- benchmark
let benching = false, benchKey = "";
function drawBench(s) {
  const b = s.bench, key = JSON.stringify([b, s.doing]);
  benching = b.running;
  if (key === benchKey) return;
  benchKey = key;
  $("bgo").hidden = benching; $("bstop").hidden = !benching; if (!benching) $("bstop").disabled = false;
  $("btotal").hidden = !benching; $("bcopy").hidden = benching || !b.text; if (benching) $("btext").hidden = true;
  if (!b.items.length) return;
  const now = b.items.find((i) => i.state === "läuft"), over = b.items.filter((i) => !["wartet", "läuft"].includes(i.state)).length;
  const name = (id) => b.devices.find((d) => d.id === id).name.replace(/ \(.*/, "");
  $("btotal").value = over / b.items.length;
  $("bsummary").textContent = b.message || (now ? `${over + 1} von ${b.items.length}: ${now.name} auf ${name(now.device)}` : benching ? "Beginnt …" : b.items.some((i) => i.state === "abgebrochen") ? "Abgebrochen"
    : `Gemessen am ${new Date(b.finished * 1000).toLocaleString("de-DE", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })}, Dauer ${time(b.finished - b.started)}`);
  const rows = [...new Set(b.items.map((i) => i.name))].map((n) => {
    const own = b.items.filter((i) => i.name === n), best = Math.min(...own.map((i) => i.picture || Infinity));
    return [n, ...own.map((i) => {
      if (!i.picture) return el("span", { className: i.state, textContent: { wartet: "", "läuft": "misst …", abgebrochen: "–", Fehler: "geht nicht" }[i.state], title: i.problem || "" });
      const e = el(i.picture === best ? "strong" : "span", { textContent: time(i.picture) });
      return el("div", {}, e, el("span", { className: "note", textContent: `${String(i.seconds).replace(".", ",")} s je Kachel` }));
    })];
  });
  $("blist").replaceChildren(table(rows, ["Modell", ...b.devices.map((d) => name(d.id))]));
  const bad = b.items.filter((i) => i.state === "Fehler");
  $("blist").append(...bad.map((i) => el("p", { className: "hint", textContent: `${i.name}, ${name(i.device)}: ${i.problem}` })));
  $("bnote").hidden = !b.items.some((i) => i.picture); $("btext").value = b.text || "";
}
$("bgo").onclick = guard(async () => { await call("bench", { xtrans: $("bxtrans").checked, enlarge: $("benlarge").checked, threads: +$("threads").value }); await poll(); });
$("bstop").onclick = guard(async () => { $("bstop").disabled = true; await call("stop", { what: "bench" }); });
$("bcopy").onclick = () => { // without https the browser offers no clipboard: show the text as well
  $("btext").hidden = false; $("btext").select();
  $("bcopy").textContent = document.execCommand("copy") ? "Kopiert" : "Text ist markiert";
  setTimeout(() => { $("bcopy").textContent = "Als Text kopieren"; }, 2500);
};

// ---- comparison
let previewNo = 0, previewing = Promise.resolve();
async function loadPreview() {
  if (!$("cfile").value) return;
  const n = ++previewNo, before = previewing;
  let done;
  previewing = new Promise((r) => { done = r; });
  $("results").replaceChildren(); $("compare").disabled = true; $("stage").hidden = true; preview = null;
  $("cinfo").textContent = "Vorschau wird erzeugt …";
  let p;
  try {
    await before; // one at a time, and only the picture chosen last
    if (n !== previewNo || !$("cfile").value) return;
    p = await call("preview", { file: $("cfile").value, settings: settings() });
  } catch (e) { if (n === previewNo) $("cinfo").textContent = ""; throw e; } finally { done(); }
  if (n !== previewNo) return;
  preview = p; spot = [0.5, 0.5];
  $("preview").onload = mark; $("preview").src = p.image; $("stage").hidden = false; $("compare").disabled = false;
  $("cinfo").textContent = `${p.camera}, ISO ${p.iso || "unbekannt"}, ${p.kind === "bayer" ? "Bayer" : "X-Trans"}. ${p.lens || "Objektiv unbekannt"}: ${p.corrected ? "Korrekturdaten vorhanden" : "keine Korrekturdaten"}. ${(init.choices.find((c) => c.id === $("model").value) || init.choices[0]).name}: ${models.find((m) => m.id === p.auto).name}. Ins Bild klicken, um den Ausschnitt zu setzen.`;
}
function mark() {
  if (!preview) return;
  const w = $("preview").clientWidth, h = $("preview").clientHeight, fw = Math.min(1, preview.crop / preview.width), fh = Math.min(1, preview.crop / preview.height);
  const clamp = (v, f) => Math.min(Math.max(v - f / 2, 0), 1 - f);
  Object.assign($("frame").style, { width: fw * w + "px", height: fh * h + "px", left: clamp(spot[0], fw) * w + "px", top: clamp(spot[1], fh) * h + "px" });
}
addEventListener("resize", mark);
$("stage").onclick = (e) => { const r = $("preview").getBoundingClientRect(); spot = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; mark(); };
$("cfile").onchange = guard(loadPreview);
let pan = [0, 0];
function drag(view) {
  view.onpointerdown = (e) => {
    const s = [e.clientX - pan[0], e.clientY - pan[1]]; view.setPointerCapture(e.pointerId); e.preventDefault();
    view.onpointermove = (m) => { const lim = (v, d) => Math.max(Math.min(v, d), -d); const r = Math.max(0, (832 - view.clientWidth) / 2), q = Math.max(0, (832 - view.clientHeight) / 2);
      pan = [lim(m.clientX - s[0], r), lim(m.clientY - s[1], q)]; place(); };
    view.onpointerup = view.onpointercancel = () => { view.onpointermove = null; };
  };
}
const place = () => document.querySelectorAll("#results img").forEach((i) => { i.style.transform = `translate(${pan[0]}px,${pan[1]}px)`; });
$("compare").onclick = guard(async () => {
  const n = ++comparing; pan = [0, 0]; $("compare").disabled = true;
  const todo = [{ id: "original", name: "Original" }, ...denoisers().filter((m) => m.ready)];
  const views = todo.map((m) => { const v = el("div", { className: "view", textContent: "wartet" }), c = el("span"); drag(v); return { m, v, c, f: el("figure", {}, v, el("figcaption", {}, m.name, c)) }; });
  $("results").replaceChildren(...views.map((x) => x.f));
  try {
    for (const { m, v, c } of views) {
      v.textContent = "rechnet …";
      const r = await call("compare", { file: $("cfile").value, model: m.id, x: spot[0], y: spot[1], settings: settings() });
      if (n !== comparing) return;
      v.replaceChildren(el("img", { src: r.image, alt: m.name, draggable: false })); place();
      if (m.id !== "original") c.textContent = `Stärke ${r.luma} %, ${String(r.seconds).replace(".", ",")} s` + (devices.length > 1 ? `, ${r.device}` : "");
      if (r.problem) fail(new Error(r.problem));
    }
  } finally { $("compare").disabled = !preview; }
});

// ---- models
function downloads(d) {
  let changed = false;
  for (const m of models) {
    const s = d[m.id] || {}, was = m.dl || {};
    if (s.running !== was.running || s.progress !== was.progress || s.error !== was.error) { m.dl = s; changed = true; }
    if (was.running && !s.running) guard(async () => { const i = await call("init"); i.models.forEach((x) => Object.assign(models.find((m) => m.id === x.id) || {}, x)); drawModels(); })();
  }
  if (changed) drawModels();
}
function drawModels() {
  $("models").replaceChildren(...models.map((m) => {
    const d = m.dl || {};
    const info = el("div", {}, el("strong", { textContent: m.name }), el("span", { className: "note", textContent: m.note }), el("a", { href: m.source, target: "_blank", rel: "noreferrer", textContent: "Projektseite" }));
    if (d.error) info.append(el("span", { className: "note Fehler", textContent: d.error }));
    const act = m.ready ? el("span", { className: "fertig", textContent: "geladen" }) : d.running ? el("progress", { max: 1, value: d.progress })
      : el("button", { type: "button", textContent: `Laden (${m.mb} MB)`, onclick: guard(async () => { await call("download", { model: m.id }); await poll(); }) });
    return el("div", { className: "model" }, info, act);
  }));
}

// ---- folder browser
let target = "folder", here = null;
async function browse(path) {
  const d = await call("browse", { path, pictures: target === "usource" });
  here = d; $("bpath").textContent = d.path || (init.local ? "Dieser Computer" : "Eingebundene Ordner"); $("up").disabled = d.parent === null; $("bok").disabled = !d.path;
  $("braws").textContent = d.path ? target === "usource" ? `${d.pictures.length} Bilder hier. Eins anklicken oder den ganzen Ordner nehmen` : `${d.raws} RAW-Dateien hier` : "";
  $("dirs").replaceChildren(...(d.dirs.length ? d.dirs.map((x) => el("li", {}, el("button", { type: "button", textContent: x.name, onclick: guard(() => browse(x.path)) }))) : d.pictures.length ? [] : [el("li", { className: "hint", textContent: "Keine Unterordner" })]),
    ...d.pictures.map((x) => el("li", {}, el("button", { type: "button", className: "file", textContent: x.name, onclick: guard(() => take(x.path)) }))));
  $("dirs").scrollTop = 0;
}
document.querySelectorAll("[data-browse]").forEach((b) => b.onclick = guard(async () => {
  target = b.dataset.browse; $("btitle").textContent = { folder: "RAW-Ordner wählen", wfolder: "Ordner zum Überwachen wählen", usource: "Bild oder Ordner wählen" }[target] || "Zielordner wählen";
  const near = $(target).value.trim() || $({ w: "wfolder", u: "usource" }[target[0]] || "folder").value.trim();
  // of a picture its folder
  try { await browse(near); } catch { try { await browse(near.replace(/[\\/][^\\/]*$/, "") || ""); } catch { await browse(""); } }
  $("browser").showModal();
}));
$("up").onclick = guard(() => browse(here.parent));
$("bcancel").onclick = () => $("browser").close();
async function take(path) {
  $(target).value = path; $("browser").close();
  if (target[0] === "u") await readPictures(); else if (target[0] !== "w") await scan();
}
$("bok").onclick = guard(() => take(here.path));

$("settings").onsubmit = (e) => e.preventDefault();
$("settings").oninput = paint;
for (const id of ["folder", "out", "recursive"]) $(id).onchange = guard(scan);
$("lens").onchange = $("hot_pixels").onchange = () => { preview = null; if (!$("view-compare").hidden) guard(loadPreview)(); };
$("quit").onclick = guard(async () => {
  if ((running || enlarging || benching) && !confirm("Der Stapel läuft noch. Trotzdem beenden?")) return;
  if (!$("woff").hidden && !confirm("Danach werden neue Bilder erst beim nächsten Start von KlarRaw verarbeitet. Beenden?")) return;
  await call("quit"); document.body.replaceChildren(el("p", { textContent: "KlarRaw ist beendet. Dieses Fenster kann geschlossen werden.", style: "padding:20px" })); clearInterval(timer);
});

let timer;
guard(async () => {
  init = await call("init"); models = init.models;
  $("version").textContent = init.version; $("datadir").textContent = "Ablage: " + init.data; $("quit").hidden = !init.local;
  $("model").append(...[...init.choices, ...denoisers()].map((m) => el("option", { value: m.id, textContent: m.name })));
  $("umodel").append(...models.filter((m) => m.enlarges).map((m) => el("option", { value: m.id, textContent: m.name })));
  $("sharpen").append(...init.sharpeners.map((m) => el("option", { value: m.id, textContent: m.name })));
  $("threads").append(el("option", { value: 0, textContent: `Alle (${init.cores})` }));
  for (let i = 1; i < init.cores; i++) $("threads").append(el("option", { value: i, textContent: i }));
  const s = { ...init.defaults, ...(init.saved.settings || {}) };
  for (const [k, v] of Object.entries(s)) { const e = $(k); if (e) e.type === "checkbox" ? e.checked = v : e.value = v; }
  if (!$("threads").value) $("threads").value = 0;
  for (const id of ["model", "sharpen"]) if (!$(id).value) $(id).value = init.defaults[id]; // its file is gone
  $("folder").value = init.saved.folder || ""; $("out").value = init.saved.out || ""; $("recursive").checked = !!init.saved.recursive; $("existing").value = init.saved.existing || "skip";
  const st = await call("status");
  $("wfolder").value = st.watch.folder; $("wout").value = st.watch.out; $("wevery").value = st.watch.every;
  const u = { source: "", out: "", existing: "skip", ...(init.saved.enlarge || {}) }, us = { model: "nerve", scale: 2, format: "jpeg", ...u.settings };
  $("usource").value = u.source; $("uout").value = u.out; $("uexisting").value = u.existing; $("umodel").value = us.model; $("uscale").value = us.scale; $("uformat").value = us.format;
  await loadDevices(s.device, st.watch.device, us.device);
  paint(); drawPictures(); drawModels();
  running = st.batch.running; enlarging = st.enlarge.running;
  timer = setInterval(() => poll().catch(fail), 1000);
  if (!denoisers().some((m) => m.ready)) tab("models");
  if (!init.exiftool) fail(new Error("exiftool fehlt: Kameradaten werden nicht übernommen"));
  await scan().catch(fail);
  await readPictures().catch(() => {}); // it may be long gone
})();
