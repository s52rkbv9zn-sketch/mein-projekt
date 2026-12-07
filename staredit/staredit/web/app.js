// StarEdit – Web-Oberfläche. Jede Bearbeitung läuft über die Werkzeug-API des Servers (/api/p/<id>/tool).
'use strict';
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'on') for (const [ev, fn] of Object.entries(v)) e.addEventListener(ev, fn);
    else if (k === 'class') e.className = v;
    else if (k === 'html') e.innerHTML = v;
    else if (v !== undefined && v !== null) e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
};
const S = { pid: null, p: null, versions: [], sel: null, cut: null, T: 0, pps: 90, catalog: null, playing: false, gPath: null, drag: null };
const CURVES = ['linear', 'auto', 'hold', 'easeIn', 'easeOut', 'easeInOut', 'smooth', 'expoIn', 'expoOut', 'back', 'elastic', 'bounce', 'bezier'];

function toast(msg, ms = 2600) { const t = $('#toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('show'), ms); }
async function api(path, opts = {}) {
  const r = await fetch(path, Object.assign({ headers: { 'Content-Type': 'application/json' } }, opts));
  const j = await r.json().catch(() => ({ error: 'Antwort nicht lesbar' }));
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
const post = (path, body) => api(path, { method: 'POST', body: JSON.stringify(body || {}) });
async function tool(name, args = {}) {
  try {
    const r = await post(`/api/p/${S.pid}/tool`, { name, args });
    if (r.project) { S.p = r.project; if ($('#vid').dataset.prev && $('#use-video').checked) { $('#use-video').checked = false; $('#use-video').onchange(); } }
    redraw();
    return r.result;
  } catch (e) { toast('⚠ ' + e.message, 4000); throw e; }
}

// ------------------------------------------------------------------ Bibliothek
async function loadLibrary() {
  const r = await api('/api/projects');
  const list = $('#proj-list'); list.innerHTML = '';
  if (!r.projects.length) list.append(el('div', { class: 'muted' }, 'Noch keine Projekte.'));
  for (const p of r.projects) {
    list.append(el('div', { class: 'proj' },
      el('b', {}, p.name), el('span', { class: 'muted small' }, `${p.size} · ${p.fps} fps · ${p.duration} s · ${p.versions} Versionen${p.recoverable ? ' · ⚠ ungesicherte Änderungen' : ''}`),
      el('button', { class: 'primary', on: { click: () => openProject(p.id) } }, 'Öffnen'),
      el('button', { on: { click: async () => { const n = prompt('Neuer Name', p.name); if (n) { await post(`/api/projects/${p.id}/rename`, { name: n }); loadLibrary(); } } } }, 'Umbenennen'),
      el('button', { on: { click: async () => { await post(`/api/projects/${p.id}/duplicate`, {}); loadLibrary(); } } }, 'Duplizieren'),
      el('button', { on: { click: async () => { if (confirm('In den Papierkorb?')) { await post(`/api/projects/${p.id}/delete`); loadLibrary(); } } } }, 'Löschen')));
  }
  const tr = $('#trash-list'); tr.innerHTML = '';
  if (!r.trash.length) tr.textContent = 'leer';
  for (const t of r.trash) tr.append(el('div', { class: 'proj' }, el('b', {}, t.name), el('button', { on: { click: async () => { await post('/api/trash/restore', { entry: t.entry }); loadLibrary(); } } }, 'Wiederherstellen')));
}
$('#np-go').onclick = async () => {
  const [w, h] = $('#np-size').value.split('x').map(Number);
  const r = await post('/api/projects', { name: $('#np-name').value, width: w, height: h, fps: Number($('#np-fps').value) });
  openProject(r.project);
};
$('#back').onclick = () => { $('#editor').classList.add('hidden'); $('#library').classList.remove('hidden'); S.pid = null; loadLibrary(); };

async function openProject(pid) {
  S.pid = pid;
  const r = await api(`/api/p/${pid}`);
  S.p = r.project; S.versions = r.versions; S.sel = null; S.T = 0;
  if (r.recovered) toast('Ungesicherte Änderungen wurden wiederhergestellt.');
  if (!S.catalog) S.catalog = await api('/api/catalog');
  $('#library').classList.add('hidden'); $('#editor').classList.remove('hidden');
  buildLibs(); redraw(); showFrame();
}

// ------------------------------------------------------------------ Hilfen Projekt
const dur = () => { const s = S.p.settings; if (s.duration > 0) return s.duration; let e = 0; for (const t of S.p.tracks) for (const c of t.clips) e = Math.max(e, c.start + c.dur); return Math.max(e, 1); };
function findClip(id) { for (const t of S.p.tracks) for (const c of t.clips) if (c.id === id) return [t, c]; return [null, null]; }
const isAnim = (v) => v && typeof v === 'object' && !Array.isArray(v) && Array.isArray(v.keys);
function valAt(spec, t) {
  if (!isAnim(spec)) return spec;
  const k = spec.keys; if (!k.length) return 0;
  if (t <= k[0].t) return k[0].v; if (t >= k[k.length - 1].t) return k[k.length - 1].v;
  for (let i = 0; i < k.length - 1; i++) if (t <= k[i + 1].t) { const u = (t - k[i].t) / Math.max(k[i + 1].t - k[i].t, 1e-9); return typeof k[i].v === 'number' ? k[i].v + (k[i + 1].v - k[i].v) * u : k[i].v; }
  return k[k.length - 1].v;
}
const fmt = (x) => (typeof x === 'number' ? (Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(3).replace(/0+$/, '').replace(/\.$/, '')) : String(x));

// ------------------------------------------------------------------ Seitenleisten
document.querySelectorAll('.tabs button').forEach((b) => b.onclick = () => {
  b.parentElement.querySelectorAll('button').forEach((x) => x.classList.remove('on')); b.classList.add('on');
  b.closest('aside').querySelectorAll('.tab').forEach((t) => t.classList.toggle('on', t.id === b.dataset.tab));
});
function buildLibs() {
  const fl = $('#fx-lib'); fl.innerHTML = '';
  const labels = { color: 'Farbe', blur: 'Unschärfe', glow: 'Leuchten', distortion: 'Verzerrung', motion: 'Bewegung', image: 'Bild', overlay: 'Overlay', layout: 'Layout', turbulence: 'Turbulenz-Labor' };
  for (const [cat, list] of Object.entries(S.catalog.effects)) {
    fl.append(el('div', { class: 'cat' }, labels[cat] || cat));
    const ch = el('div', { class: 'chips' });
    for (const e of list) ch.append(el('button', { title: e.desc || '', on: { click: () => tool('add_effect', { target: S.sel || 'grade', type: e.type }).then(() => toast(`${e.label} hinzugefügt`)) } }, e.label));
    fl.append(ch);
  }
  const tl = $('#tr-lib'); tl.innerHTML = '';
  tl.append(el('button', { on: { click: () => S.sel && tool('set_transition', { clip: S.sel, type: 'none' }) } }, 'kein Übergang'));
  for (const t of S.catalog.transitions) tl.append(el('button', { on: { click: () => { if (!S.sel) return toast('Erst den späteren Clip auswählen'); tool('set_transition', { clip: S.sel, type: t.type, dur: 0.4 }); } } }, t.label));
  // Kombi-Übergänge: Keyframes auf beiden Clips (Zoom, Drehung, Wisch, Unschärfe, Blitz, Shake, RGB, Velocity) – danach im Graph änderbar
  for (const t of (S.catalog.combos || [])) tl.append(el('button', { title: 'Kombi: ' + t.parts.join(' + ') + ' (als Keyframes, bearbeitbar)', on: { click: () => {
    if (!S.sel) return toast('Erst den späteren Clip auswählen');
    tool('combo_transition', { clip: S.sel, recipe: t.name }).then((r) => r && toast('Kombi-Übergang: ' + t.label + ' – Keyframes auf beiden Clips'));
  } } }, '◆ ' + t.label));
  tl.append(el('button', { title: 'Kombi-Übergang am gewählten Clip entfernen', on: { click: () => S.sel && tool('remove_combo', { clip: S.sel }) } }, '◆ entfernen'));
  // aus Vorlagen gelernte Übergänge (Effektbibliothek)
  for (const t of (S.catalog.transition_presets || [])) tl.append(el('button', { title: t.labels.join(', '), on: { click: () => { if (!S.sel) return toast('Erst den späteren Clip auswählen'); tool('set_transition', { clip: S.sel, type: 'vorlage', params: { preset: t.name } }); } } }, '★ ' + t.name));
  buildPresets();
}
async function buildPresets() {
  const r = await api(`/api/p/${S.pid}/presets`);
  const box = $('#pre-lib'); box.innerHTML = '';
  const names = { effect: 'Effekte', stack: 'Effekt-Stapel', grade: 'Farblooks', curve: 'Kurven', anim: 'Animationen', transition: 'Übergänge', shake: 'Shake', text: 'Text', layout: 'Layouts', mask: 'Masken' };
  for (const [kind, list] of Object.entries(r)) {
    if (!list.length) continue;
    box.append(el('div', { class: 'cat' }, names[kind] || kind));
    const ch = el('div', { class: 'chips' });
    for (const p of list) ch.append(el('button', { title: p.builtin ? 'eingebaut' : 'eigenes Preset', on: { click: () => {
      const args = { kind, name: p.name, target: S.sel || (kind === 'grade' ? 'grade' : null) };
      if (kind === 'curve') { if (!S.gPath) return toast('Erst einen Wert im Graph-Editor wählen'); args.path = S.gPath; }
      if (!args.target) return toast('Erst einen Clip auswählen');
      tool('apply_preset', args).then(() => toast(`Preset „${p.name}“ angewendet`));
    } } }, p.name + (p.builtin ? '' : ' ★')),
      el('button', { class: 'qr-btn', title: 'Als QR-Code teilen', on: { click: () => shareQR(kind, p.name) } }, 'QR'));
    box.append(ch);
  }
  const inp = el('input', { type: 'file', accept: 'image/*', multiple: '' });
  inp.onchange = () => scanQR(inp.files);
  box.prepend(el('div', { class: 'row' }, el('label', { class: 'file' }, 'QR-Code scannen…', inp),
    el('span', { class: 'muted small' }, 'Foto/Screenshot; mehrteilige Codes: alle Bilder zusammen wählen')));
}
async function shareQR(kind, name) {
  try {
    const r = await tool('share_qr', { kind, name });
    const dlg = el('dialog', { class: 'qr-dlg' }, el('h3', {}, 'QR-Code: ' + name),
      el('div', { class: 'qr-imgs' }, r.files.map((f) => el('a', { href: `/api/p/${S.pid}/file?path=${encodeURIComponent(f)}`, download: f.split('/').pop() },
        el('img', { src: `/api/p/${S.pid}/file?path=${encodeURIComponent(f)}` })))),
      el('div', { class: 'muted small' }, r.codes > 1 ? `${r.codes} Codes – alle zusammen scannen` : 'Bild antippen zum Speichern'),
      el('button', { on: { click: () => { dlg.close(); dlg.remove(); } } }, 'Schließen'));
    document.body.append(dlg); dlg.showModal();
  } catch (e) { /* Meldung kommt von tool() */ }
}
async function scanQR(files) {
  if (!files || !files.length) return;
  const urls = await Promise.all([...files].map((f) => new Promise((res, rej) => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.onerror = rej; fr.readAsDataURL(f); })));
  try {
    const r = await post(`/api/p/${S.pid}/qr`, { images: urls, target: S.sel || null });
    if (r.project) S.p = r.project;
    toast(`Preset „${r.result.name}“ (${r.result.kind}) gespeichert` + (r.result.applied ? ' und angewendet' : ''));
    buildPresets(); redraw();
  } catch (e) { toast('⚠ ' + e.message, 7000); }
}
function renderMedia() {
  const ml = $('#media-list'); ml.innerHTML = '';
  for (const [id, m] of Object.entries(S.p.media)) {
    const pers = (m.tags && m.tags.person || []).join(', ');
    ml.append(el('div', { class: 'media' },
      el('img', { src: `/api/p/${S.pid}/thumb/${id}?t=0.5&s=200`, loading: 'lazy' }),
      el('div', { class: 'm-b' }, el('div', {}, m.name), el('div', { class: 'muted' }, `${m.kind} ${m.duration ? m.duration.toFixed(1) + ' s' : ''} ${pers ? '· ' + pers : ''}`),
        el('div', { class: 'row' },
          el('button', { on: { click: () => addMediaClip(id, m) } }, '+ Timeline'),
          el('button', { on: { click: () => { const n = prompt('Wer ist zu sehen? (Komma getrennt)', pers); if (n !== null) tool('tag_media', { media: id, person: n.split(',').map((x) => x.trim()).filter(Boolean) }); } } }, 'Person')))));
  }
  const song = $('#ai-song'), ref = $('#ai-ref');
  const keep = [song.value, ref.value];
  song.innerHTML = ''; ref.innerHTML = '';
  song.append(el('option', { value: '' }, 'Song: automatisch'));
  ref.append(el('option', { value: '' }, 'Vorlage: keine'));
  for (const [id, m] of Object.entries(S.p.media)) {
    if (m.kind === 'audio' || m.has_audio) song.append(el('option', { value: id }, 'Song: ' + m.name));
    if (m.kind === 'video') ref.append(el('option', { value: id }, 'Vorlage: ' + m.name));
  }
  song.value = keep[0]; ref.value = keep[1];
}
async function addMediaClip(id, m) {
  const kind = m.kind === 'audio' ? 'audio' : 'video';
  let tr = S.p.tracks.find((t) => t.kind === kind && !t.locked);
  if (!tr) tr = { id: (await tool('add_track', { kind })).track };
  const r = await tool('add_clip', { track: tr.id, media: id, start: S.T, dur: m.kind === 'image' ? 3 : null, snap: $('#snap').checked });
  S.sel = r.clip; redraw();
}
// Große Dateien: in Stücken hochladen, nach Abbruch automatisch fortsetzen (auch nach Neuladen der Seite)
async function uploadLarge(file, person, onProgress) {
  const key = `up:${S.pid}:${file.name}:${file.size}:${file.lastModified}`;
  let st = null;
  const known = localStorage.getItem(key);
  if (known) { try { const r = await fetch(`/api/p/${S.pid}/upload/${known}`); if (r.ok) st = await r.json(); } catch (e) { st = null; } }
  if (!st || st.error) {
    const r = await fetch(`/api/p/${S.pid}/upload/start`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: file.name, size: file.size, person }) });
    st = await r.json(); if (st.error) throw new Error(st.error);
    localStorage.setItem(key, st.upload);
  }
  let tries = 0;
  while (st.received < st.size) {
    const end = Math.min(st.size, st.received + st.chunk);
    try {
      const r = await fetch(`/api/p/${S.pid}/upload/${st.upload}?offset=${st.received}`, { method: 'PUT', body: file.slice(st.received, end) });
      const j = await r.json();
      if (j.error) throw new Error(j.error);
      st = j; tries = 0;
    } catch (e) {
      if (++tries > 8) throw new Error('Upload abgebrochen (' + e.message + '). Erneut wählen setzt an dieser Stelle fort.');
      await new Promise((res) => setTimeout(res, Math.min(15000, 500 * 2 ** tries)));
      try { st = await (await fetch(`/api/p/${S.pid}/upload/${st.upload}`)).json(); } catch (e2) { /* nächster Versuch */ }
    }
    onProgress(st.received / st.size);
  }
  const r = await fetch(`/api/p/${S.pid}/upload/${st.upload}/finish`, { method: 'POST' });
  const j = await r.json(); if (j.error) throw new Error(j.error);
  localStorage.removeItem(key);
  return j;
}
$('#up-files').onchange = async (ev) => {
  const files = [...ev.target.files]; if (!files.length) return;
  const person = $('#up-person').value;
  let n = 0;
  try {
    for (const [i, f] of files.entries()) {
      const label = `${f.name} (${(f.size / 1e6).toFixed(0)} MB)`;
      const j = await uploadLarge(f, person, (p) => { $('#up-status').textContent = `Datei ${i + 1}/${files.length}: ${label} – ${(100 * p).toFixed(0)} %`; });
      S.p = j.project; n += j.imported.length; redraw();
    }
    $('#up-status').textContent = `${n} importiert.`;
  } catch (e) { $('#up-status').textContent = '⚠ ' + e.message; }
  ev.target.value = '';
};

// ------------------------------------------------------------------ Vorschau & Abspielen
let frameTimer = null;
const cmpOn = () => $('#cmp').checked && !!refTrack();
function refTrack() { return S.p && S.p.tracks.find((t) => t.ref_part === 'source'); }
function showFrame() {
  clearTimeout(frameTimer);
  frameTimer = setTimeout(() => {
    $('#frame').src = `/api/p/${S.pid}/frame?t=${S.T.toFixed(3)}&w=360&r=${Date.now()}`;
    if (cmpOn()) $('#frame-ref').src = `/api/p/${S.pid}/frame?t=${S.T.toFixed(3)}&w=360&ref=1`;
  }, 60);
  $('#time').textContent = S.T.toFixed(2) + ' s';
  $('#scrub').max = dur().toFixed(2); $('#scrub').value = S.T;
}
function setT(t) { S.T = Math.max(0, Math.min(dur(), t)); showFrame(); drawTimeline(); drawGraph(); }
$('#scrub').oninput = (e) => setT(Number(e.target.value));
$('#cmp').onchange = () => {
  if ($('#cmp').checked && !refTrack()) { $('#cmp').checked = false; return toast('Dieses Projekt hat keine Vorlage zum Vergleichen.'); }
  const on = cmpOn(); $('#fig-ref').classList.toggle('hidden', !on); $('#cap-edit').classList.toggle('hidden', !on); $('#stage').classList.toggle('cmp', on); showFrame();
};
$('#step-b').onclick = () => setT(S.T - 1 / S.p.settings.fps);
$('#step-f').onclick = () => setT(S.T + 1 / S.p.settings.fps);
$('#use-video').onchange = () => {
  const v = $('#use-video').checked; $('#vid').classList.toggle('hidden', !v); $('#frame').classList.toggle('hidden', v);
  if (v) { delete $('#vid').dataset.prev; const last = [...S.versions].reverse().find((x) => x.preview); if (last) { $('#vid').src = `/api/p/${S.pid}/file?path=${encodeURIComponent(last.preview.split('/projects/' + S.pid + '/')[1] || '')}`; } else toast('Noch keine gerenderte Vorschau – erst KI-Edit oder Export.'); }
};
$('#play').onclick = async () => {
  if ($('#use-video').checked) { const v = $('#vid'); v.paused ? v.play() : v.pause(); return; }
  S.playing = !S.playing; $('#play').textContent = S.playing ? '❚❚' : '▶';
  while (S.playing) {
    const t0 = performance.now();
    const loads = [new Promise((res) => { const img = new Image(); img.onload = img.onerror = res; img.src = `/api/p/${S.pid}/frame?t=${S.T.toFixed(3)}&w=270`; $('#frame').src = img.src; })];
    if (cmpOn()) loads.push(new Promise((res) => { const img = new Image(); img.onload = img.onerror = res; img.src = `/api/p/${S.pid}/frame?t=${S.T.toFixed(3)}&w=270&ref=1`; $('#frame-ref').src = img.src; }));
    await Promise.all(loads);
    const step = Math.max(1 / 12, (performance.now() - t0) / 1000);
    S.T += step; if (S.T >= dur()) { S.T = 0; }
    $('#time').textContent = S.T.toFixed(2) + ' s'; $('#scrub').value = S.T; drawTimeline();
  }
};

// ------------------------------------------------------------------ Timeline
const TL = { head: 138, row: 38, ruler: 20 };
// alle Keyframe-Zeiten eines Clips (Transformation, Tempo, Effekte, Masken, Ton)
function clipKeyTimes(c) {
  const ts = new Set(), add = (v) => { if (isAnim(v)) for (const k of v.keys) ts.add(Math.round(k.t * 1000) / 1000); };
  for (const v of Object.values(c.transform || {})) add(v);
  add((c.time || {}).speed); add((c.time || {}).map);
  for (const e of c.effects || []) { add(e.mix); for (const v of Object.values(e.params || {})) add(v); }
  for (const m of c.masks || []) for (const v of Object.values(m)) add(v);
  add((c.audio || {}).volume);
  return [...ts].sort((a, b) => a - b);
}
const cutList = () => ((S.p && S.p.reference && S.p.reference.cuts) || []);
function drawTimeline() {
  if (!S.p) return;
  const cv = $('#tl'), ctx = cv.getContext('2d');
  const W = Math.max(cv.parentElement.clientWidth, TL.head + dur() * S.pps + 60), H = TL.ruler + S.p.tracks.length * TL.row + 4;
  const dpr = window.devicePixelRatio || 1;
  cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = '#0b0c10'; ctx.fillRect(0, 0, W, H);
  ctx.font = '11px system-ui'; ctx.fillStyle = '#8d93a5';
  for (let s = 0; s <= dur() + 1; s += S.pps > 60 ? 1 : 2) { const x = TL.head + s * S.pps; ctx.fillRect(x, 0, 1, 6); ctx.fillText(s + 's', x + 2, 12); }
  for (const m of S.p.markers || []) {
    const x = TL.head + m.t * S.pps; ctx.fillStyle = m.kind === 'drop' ? '#ff5fa2' : m.kind === 'downbeat' ? '#7a8cff' : '#3a3f55';
    ctx.fillRect(x, TL.ruler - (m.kind === 'beat' ? 5 : 9), m.kind === 'drop' ? 3 : 1, m.kind === 'beat' ? 5 : 9);
  }
  for (const ct of cutList()) { // Schnitte der Vorlage: antippen = Übergang ansehen, speichern, ersetzen
    const x = TL.head + ct * S.pps; ctx.fillStyle = S.cut !== null && Math.abs(S.cut - ct) < 1e-3 ? '#ff5fa2' : '#ffb347';
    ctx.beginPath(); ctx.moveTo(x - 5, TL.ruler - 9); ctx.lineTo(x + 5, TL.ruler - 9); ctx.lineTo(x, TL.ruler - 1); ctx.fill();
  }
  // Spuren: oben = oberste Ebene
  const order = [...S.p.tracks].reverse();
  order.forEach((tr, r) => {
    const y = TL.ruler + r * TL.row;
    ctx.fillStyle = r % 2 ? '#12141a' : '#101117'; ctx.fillRect(0, y, W, TL.row);
    ctx.fillStyle = '#171920'; ctx.fillRect(0, y, TL.head, TL.row);
    ctx.fillStyle = tr.visible ? (tr.ref_part ? '#ffb347' : '#e9eaf0') : '#555'; ctx.fillText((tr.locked ? '🔒' : '') + tr.name.slice(0, 21), 6, y + 15);
    ctx.fillStyle = '#8d93a5'; ctx.fillText((tr.visible ? '👁' : '—') + ' ' + ({ video: 'Video', audio: 'Ton', text: 'Text', adjust: 'Effekt-Ebene' }[tr.kind] || tr.kind), 6, y + 30);
    for (const c of tr.clips) {
      const x = TL.head + c.start * S.pps, w = Math.max(3, c.dur * S.pps);
      const col = { video: '#3a4a8f', audio: '#2f7a6b', text: '#7a5a2b', adjust: '#5b3f8f' }[tr.kind] || '#3a4a8f';
      ctx.fillStyle = c.id === S.sel ? '#ff5fa2' : col;
      ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, y + 4, w, TL.row - 8, 6) : ctx.rect(x, y + 4, w, TL.row - 8); ctx.fill();
      if (c.transition_in && c.transition_in.type) { ctx.fillStyle = '#ffffffaa'; ctx.beginPath(); ctx.moveTo(x - 6, y + TL.row - 5); ctx.lineTo(x + 6, y + 5); ctx.lineTo(x + 6, y + TL.row - 5); ctx.fill(); }
      ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, TL.row); ctx.clip();
      ctx.fillStyle = '#fff'; const m = S.p.media[c.media];
      ctx.fillText((c.name || (m ? m.name : c.kind)) + (c.effects.length ? ' ✦' + c.effects.length : ''), x + 6, y + 17);
      if (isAnim((c.time || {}).speed)) ctx.fillText('⏩ Velocity', x + 6, y + 30);
      // Keyframes: Rauten (wenige) oder feine Striche (dichte Bild-für-Bild-Kurven aus der Vorlage)
      const kts = clipKeyTimes(c); c._kts = kts;
      ctx.fillStyle = c.id === S.sel ? '#fff' : '#ffd27a';
      const dense = kts.length * 7 > w;
      for (const kt of kts) {
        const kx = x + kt * S.pps, ky = y + TL.row - 9;
        if (dense) ctx.fillRect(kx, ky - 2, 1, 5);
        else { ctx.beginPath(); ctx.moveTo(kx, ky - 4); ctx.lineTo(kx + 4, ky); ctx.lineTo(kx, ky + 4); ctx.lineTo(kx - 4, ky); ctx.fill(); }
      }
      ctx.restore();
    }
  });
  const px = TL.head + S.T * S.pps; ctx.fillStyle = '#ff5fa2'; ctx.fillRect(px, 0, 2, H);
}
function hitTimeline(x, y) {
  const r = Math.floor((y - TL.ruler) / TL.row); const order = [...S.p.tracks].reverse();
  if (r < 0 || r >= order.length) return { track: null };
  const tr = order[r];
  if (x < TL.head) return { track: tr, header: true };
  const t = (x - TL.head) / S.pps;
  for (const c of tr.clips) {
    const x0 = TL.head + c.start * S.pps, x1 = x0 + c.dur * S.pps;
    if (x >= x0 - 4 && x <= x1 + 4) return { track: tr, clip: c, edge: x - x0 < 7 ? 'start' : x1 - x < 7 ? 'end' : null, t };
  }
  return { track: tr, t };
}
const cvTl = $('#tl');
cvTl.addEventListener('pointerdown', (e) => {
  const rect = cvTl.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
  const h = hitTimeline(x, y);
  if (h.header && h.track) { // Kopf: Sichtbarkeit / Sperre
    if (x < 46) tool('set_track', { track: h.track.id, visible: !h.track.visible }); else tool('set_track', { track: h.track.id, locked: !h.track.locked });
    return;
  }
  if (y < TL.ruler && x > TL.head) { // Schnitt-Marke der Vorlage?
    const tt = (x - TL.head) / S.pps, near = cutList().find((ct) => Math.abs(ct - tt) * S.pps < 7);
    if (near !== undefined) { S.cut = near; S.sel = null; setT(near); renderInspector(); drawTimeline(); return; }
  }
  if (h.clip) {
    const rowBottom = TL.ruler + (Math.floor((y - TL.ruler) / TL.row) + 1) * TL.row;
    if (rowBottom - y < 14 && h.clip._kts) { // Keyframe antippen: Abspielkopf dorthin
      const kt = h.clip._kts.find((k) => Math.abs(TL.head + (h.clip.start + k) * S.pps - x) < 5);
      if (kt !== undefined) { S.sel = h.clip.id; S.cut = null; setT(h.clip.start + kt); renderInspector(); return; }
    }
    S.sel = h.clip.id; S.cut = null; renderInspector();
    S.drag = { clip: h.clip, edge: h.edge, x0: x, start0: h.clip.start, dur0: h.clip.dur };
    cvTl.setPointerCapture(e.pointerId);
  } else if (y < TL.ruler + 2 || !h.clip) { setT((x - TL.head) / S.pps); S.sel = null; S.cut = null; renderInspector(); }
  drawTimeline();
});
cvTl.addEventListener('pointermove', (e) => {
  if (!S.drag) return; const rect = cvTl.getBoundingClientRect(); const dx = (e.clientX - rect.left - S.drag.x0) / S.pps; const c = S.drag.clip;
  if (S.drag.edge === 'start') { c.start = S.drag.start0 + dx; c.dur = S.drag.dur0 - dx; }
  else if (S.drag.edge === 'end') c.dur = S.drag.dur0 + dx; else c.start = Math.max(0, S.drag.start0 + dx);
  S.drag.moved = Math.abs(dx) > 0.01; drawTimeline();
});
cvTl.addEventListener('pointerup', async () => {
  const d = S.drag; S.drag = null; if (!d || !d.moved) return;
  const c = d.clip; const snap = $('#snap').checked;
  try {
    if (d.edge === 'start') await tool('trim_clip', { clip: c.id, edge: 'start', amount: +(c.start - d.start0).toFixed(4) });
    else if (d.edge === 'end') await tool('trim_clip', { clip: c.id, edge: 'end', amount: +(d.dur0 - c.dur).toFixed(4) });
    else await tool('move_clip', { clip: c.id, start: +c.start.toFixed(4), snap });
  } catch (e) { const r = await api(`/api/p/${S.pid}`); S.p = r.project; redraw(); }
});
$('#tl-zoom').oninput = (e) => { S.pps = Number(e.target.value); drawTimeline(); };
$('#split').onclick = () => S.sel && tool('split_clip', { clip: S.sel, at: S.T });
$('#dup').onclick = () => S.sel && tool('duplicate_clip', { clip: S.sel });
$('#del').onclick = () => { if (S.sel) { tool('delete_clip', { clip: S.sel }); S.sel = null; } };
$('#add-track').onclick = () => tool('add_track', { kind: $('#add-track-kind').value });
$('#add-text').onclick = async () => { let tr = S.p.tracks.find((t) => t.kind === 'text'); if (!tr) tr = { id: (await tool('add_track', { kind: 'text' })).track }; const r = await tool('add_clip', { track: tr.id, kind: 'text', text: 'Text', start: S.T, dur: 3 }); S.sel = r.clip; redraw(); };
$('#add-null').onclick = async () => { let tr = S.p.tracks.find((t) => t.kind === 'video'); if (!tr) tr = { id: (await tool('add_track', { kind: 'video' })).track }; const r = await tool('add_clip', { track: tr.id, kind: 'null', start: S.T, dur: 3, props: { name: 'Nullebene' } }); S.sel = r.clip; redraw(); toast('Nullebene: bei anderen Clips unter „Eltern“ wählen, dann die Nullebene bewegen.'); };
$('#add-adjust').onclick = async () => { let tr = S.p.tracks.find((t) => t.kind === 'adjust'); if (!tr) tr = { id: (await tool('add_track', { kind: 'adjust' })).track }; const r = await tool('add_clip', { track: tr.id, kind: 'adjust', start: S.T, dur: 2 }); S.sel = r.clip; redraw(); };
$('#undo').onclick = () => tool('undo').then((r) => toast('Rückgängig: ' + r.undone));
$('#redo').onclick = () => tool('redo').then((r) => toast('Wiederholt: ' + r.redone));
document.addEventListener('keydown', (e) => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName) || !S.pid) return;
  if ((e.ctrlKey || e.metaKey) && e.key === 'z') { e.preventDefault(); e.shiftKey ? $('#redo').click() : $('#undo').click(); }
  else if (e.key === 's') $('#split').click(); else if (e.key === 'Delete' || e.key === 'Backspace') $('#del').click();
  else if (e.key === 'ArrowLeft') setT(S.T - 1 / S.p.settings.fps); else if (e.key === 'ArrowRight') setT(S.T + 1 / S.p.settings.fps);
  else if (e.key === ' ') { e.preventDefault(); $('#play').click(); }
});

// ------------------------------------------------------------------ Inspektor
const TF = [['x', -1, 1, 0.001], ['y', -1, 1, 0.001], ['scale', 0.1, 4, 0.001], ['rotation', -360, 360, 0.1], ['opacity', 0, 1, 0.01],
  ['anchor_x', 0, 1, 0.001], ['anchor_y', 0, 1, 0.001], ['scale_x', 0.1, 4, 0.01], ['scale_y', 0.1, 4, 0.01], ['skew_x', -60, 60, 0.1], ['skew_y', -60, 60, 0.1],
  ['persp_x', -80, 80, 0.1], ['persp_y', -80, 80, 0.1], ['crop_l', 0, 0.9, 0.001], ['crop_t', 0, 0.9, 0.001], ['crop_r', 0, 0.9, 0.001], ['crop_b', 0, 0.9, 0.001]];
const O3_SHAPES = [['cube', 'Würfel'], ['plate', 'Platte'], ['sphere', 'Kugel'], ['tube', 'Röhre']];
const O3_FACES = [['front', 'vorne'], ['right', 'rechts'], ['back', 'hinten'], ['left', 'links'], ['top', 'oben'], ['bottom', 'unten']];
const O3_PARAMS = [['rot_x', 'kippen', -360, 360, 0.5, 0], ['rot_y', 'drehen', -360, 360, 0.5, 0], ['rot_z', 'rollen', -360, 360, 0.5, 0],
  ['size', 'Größe', 0.05, 2, 0.01, 0.6], ['fov', 'Perspektive', 5, 120, 1, 40], ['light', 'Licht', 0, 1, 0.01, 0.35],
  ['depth', 'Dicke', 0, 0.5, 0.005, 0.04], ['height', 'Höhe', 0.1, 4, 0.01, 1.2], ['inside', 'innen', 0, 1, 0.01, 0.55], ['repeat', 'Wiederholen', 1, 8, 1, 2]];
const TF_DEF = { x: 0, y: 0, scale: 1, rotation: 0, opacity: 1, anchor_x: 0.5, anchor_y: 0.5, scale_x: 1, scale_y: 1, skew_x: 0, skew_y: 0, persp_x: 0, persp_y: 0, crop_l: 0, crop_t: 0, crop_r: 0, crop_b: 0 };
function paramRow(label, spec, def, lo, hi, step, onSet, path, c) {
  const t = S.T - c.start, v = isAnim(spec) ? valAt(spec, t) : (spec === undefined ? def : spec);
  const has = isAnim(spec) && spec.keys.some((k) => Math.abs(k.t - t) < 0.02);
  const num = el('input', { type: 'number', step, value: fmt(Number(v)) });
  const rng = el('input', { type: 'range', min: lo, max: hi, step, value: v });
  const commit = (val) => isAnim(spec) ? tool('set_keyframe', { clip: c.id, path, t: +t.toFixed(4), value: Number(val) }) : onSet(Number(val));
  rng.oninput = () => { num.value = rng.value; }; rng.onchange = () => commit(rng.value); num.onchange = () => commit(num.value);
  const kf = el('button', { class: 'kf' + (has ? ' has' : ''), title: isAnim(spec) ? 'Keyframe setzen/löschen · Graph öffnen' : 'Keyframe setzen (animieren)', on: { click: () => {
    if (has) tool('delete_keyframe', { clip: c.id, path, t: spec.keys.find((k) => Math.abs(k.t - t) < 0.02).t });
    else tool('set_keyframe', { clip: c.id, path, t: +t.toFixed(4), value: Number(num.value), curve: 'easeInOut' });
    S.gPath = path; $('#graph').classList.remove('hidden'); drawGraph();
  } } }, '◆');
  return el('div', { class: 'prm' }, el('span', { title: path }, label), rng, num, kf);
}
async function renderTransition(box) {
  const cut = S.cut;
  box.append(el('h3', {}, `Übergang bei ${cut.toFixed(2)} s`));
  const info = await post(`/api/p/${S.pid}/tool`, { name: 'transition_info', args: { t: cut } }).then((r) => r.result).catch((e) => { toast('⚠ ' + e.message); return null; });
  if (!info || S.cut !== cut) return;
  box.append(el('div', {}, ...(info.labels.length ? info.labels : ['harter Schnitt']).map((l) => el('span', { class: 'tag' }, l))));
  box.append(el('div', { class: 'muted small' }, `${info.frames.length} Bilder (${info.frames[0].d} … +${info.frames[info.frames.length - 1].d}) · Werte Bild für Bild aus den Vorlage-Ebenen`));
  const grid = el('div', { class: 'tr-frames' });
  for (const f of info.frames) {
    const cam = f.cam, mv = Math.hypot(cam[0], cam[1]) * 100, zm = (cam[2] - 1) * 100;
    const bits = [];
    if (mv > 0.3) bits.push(`↔ ${mv.toFixed(1)}%`); if (Math.abs(zm) > 0.3) bits.push(`⊕ ${zm > 0 ? '+' : ''}${zm.toFixed(1)}%`);
    if (Math.abs(cam[3]) > 0.2) bits.push(`⟳ ${cam[3].toFixed(1)}°`);
    if (Math.min(...f.rel) < 0.9) bits.push(`◌ ${Math.min(...f.rel).toFixed(2)}`);
    if (f.glitch) bits.push('⚡ ' + (f.glitch.kind || 'Glitch')); if (f.dark) bits.push('■ schwarz'); if (f.dL > 15) bits.push('☀ Blitz');
    if (f.flat) bits.push('≋ auflösen'); if (f.bars) bits.push('▤ Balken');
    grid.append(el('div', { class: f.d === 0 ? 'cut' : '', title: 'Bild ' + f.d, on: { click: () => setT(cut + f.d / info.fps) } }, el('b', {}, (f.d > 0 ? '+' : '') + f.d), el('br'), bits.join(' ') || '–'));
  }
  box.append(grid);
  box.append(el('div', { class: 'row' },
    el('button', { class: 'primary', on: { click: async () => { const n = prompt('Name des Übergangs-Presets', 'Mein Übergang'); if (!n) return;
      const r = await post(`/api/p/${S.pid}/tool`, { name: 'save_transition', args: { t: cut, name: n } }).catch((e) => toast('⚠ ' + e.message));
      if (r) { toast(`„${n}“ gespeichert (${r.result.labels.join(', ')})`); S.catalog = await api('/api/catalog'); buildLibs(); } } } }, '★ Als Preset speichern'),
    el('button', { on: { click: () => { $('#cmp').checked = true; $('#cmp').onchange(); setT(cut - 3 / (info.fps || 30)); } } }, 'Mit Vorlage vergleichen')));
  const sel = el('select', {}, ...(S.catalog.transition_presets || []).map((t) => el('option', { value: t.name }, t.name)));
  const st = el('input', { type: 'number', value: 1, step: 0.1, min: 0, max: 2, style: 'width:4.5em', title: 'Stärke' });
  box.append(el('div', { class: 'sec' }, el('b', {}, 'Anderen Übergang einsetzen'),
    el('div', { class: 'row small' }, sel, 'Stärke', st,
      el('button', { on: { click: () => sel.value && tool('apply_transition', { t: cut, preset: sel.value, strength: Number(st.value) }).then(() => toast('eingesetzt – als Keyframes in den Vorlage-Ebenen')) } }, 'Einsetzen')),
    el('div', { class: 'muted small' }, 'Danach ist alles normal änderbar: Blöcke und Keyframes in „Vorlage · …“ antippen.')));
}
function renderInspector() {
  const box = $('#inspector'); box.innerHTML = ''; box.className = 'insp';
  const [tr, c] = S.sel ? findClip(S.sel) : [null, null];
  if (!c && S.cut !== null) { renderTransition(box); return; }
  if (!c) {
    if (refTrack()) {
      box.append(el('h3', {}, 'Vorlage'));
      box.append(el('div', { class: 'muted small' }, `${cutList().length} Schnitte (orange Marken oben: antippen = Übergang ansehen, speichern, ersetzen) · Ebenen „Vorlage · …“ mit allen Keyframes`));
      box.append(el('div', { class: 'row' },
        el('button', { on: { click: () => { $('#cmp').checked = !$('#cmp').checked; $('#cmp').onchange(); } } }, 'Vergleich an/aus'),
        el('button', { class: 'primary', title: 'Edit und Vorlage je Szene messen und Helligkeit/Unschärfe nachstellen; lernt für den nächsten Nachbau', on: { click: calibrateRun } }, 'Mit Vorlage abgleichen')));
    }
    box.append(el('h3', {}, 'Ganzes Video (Farblook)'));
    box.append(effectStack('grade', S.p.grade || [], null));
    box.append(el('div', { class: 'muted small' }, 'Effekte aus der Bibliothek landen hier, wenn kein Clip ausgewählt ist.'));
    return;
  }
  const m = S.p.media[c.media];
  box.append(el('h3', {}, (c.name || (m ? m.name : c.kind)) + ` · ${c.start.toFixed(2)}–${(c.start + c.dur).toFixed(2)} s`));
  const general = el('div', { class: 'sec' });
  const blend = el('select', { on: { change: (e) => tool('set_clip', { clip: c.id, blend: e.target.value }) } }, ...['normal', 'screen', 'multiply', 'overlay', 'add', 'soft_light', 'hard_light', 'darken', 'lighten', 'difference', 'exclusion', 'hue', 'saturation', 'color', 'luminosity', 'subtract', 'color_dodge', 'color_burn', 'linear_light'].map((b) => el('option', { value: b }, b)));
  blend.value = c.blend || 'normal';
  const fit = el('select', { on: { change: (e) => tool('set_clip', { clip: c.id, fit: e.target.value }) } }, ...['cover', 'contain', 'stretch', 'none'].map((b) => el('option', { value: b }, b)));
  fit.value = c.fit || 'cover';
  general.append(el('div', { class: 'row small' }, 'Mischmodus', blend, 'Einpassen', fit,
    el('label', {}, el('input', { type: 'checkbox', ...(c.locked ? { checked: '' } : {}), on: { change: (e) => tool('set_clip', { clip: c.id, locked: e.target.checked }) } }), ' gesperrt')));
  box.append(general);
  if (tr && tr.ref_part) { // Block aus der Vorlage: zuerst die gemessenen Effekte zeigen
    box.append(el('div', { class: 'muted small' }, 'Aus der Vorlage gemessen. Alle Werte und Keyframes sind änderbar; Graph zeigt die Kurven.'));
    box.append(el('div', { class: 'sec' }, el('b', {}, 'Effekte (Reihenfolge = Wirkung)'), effectStack(c.id, c.effects, c)));
  }
  const tsec = el('div', { class: 'sec' }, el('b', {}, 'Transformation'));
  for (const [k, lo, hi, st] of TF) tsec.append(paramRow(k, (c.transform || {})[k], TF_DEF[k], lo, hi, st, (v) => tool('set_value', { clip: c.id, path: 'transform.' + k, value: v }), 'transform.' + k, c));
  tsec.append(el('div', { class: 'row small' }, el('button', { on: { click: () => tool('set_value', { clip: c.id, path: 'transform.flip_h', value: !(c.transform || {}).flip_h }) } }, '↔ Spiegeln'),
    el('button', { on: { click: () => tool('set_value', { clip: c.id, path: 'transform.flip_v', value: !(c.transform || {}).flip_v }) } }, '↕ Spiegeln')));
  box.append(tsec);
  if (['media', 'solid', 'shape', 'text'].includes(c.kind)) { // 3D-Objekt (Video Star „3D-Objekt“)
    const o3 = c.object3d;
    const sec = el('div', { class: 'sec' }, el('b', {}, '3D-Objekt'));
    const shp = el('select', { on: { change: (e) => tool('object3d', e.target.value ? { clip: c.id, shape: e.target.value } : { clip: c.id, off: true }) } },
      el('option', { value: '' }, '– flach –'), ...O3_SHAPES.map(([v, l]) => el('option', { value: v }, l)));
    shp.value = o3 ? (o3.shape || 'cube') : '';
    const spinBtn = el('button', { title: 'eine volle Drehung über die ganze Clip-Länge (Keyframes, danach frei änderbar)', on: { click: async () => {
      if (!o3) await tool('object3d', { clip: c.id, shape: 'cube' });
      await tool('set_keyframe', { clip: c.id, path: 'object3d.rot_y', t: 0, value: 0, curve: 'easeInOut' });
      await tool('set_keyframe', { clip: c.id, path: 'object3d.rot_y', t: +c.dur.toFixed(4), value: 360 }); } } }, '⟳ Drehung');
    sec.append(el('div', { class: 'row small' }, 'Form', shp, spinBtn));
    if (o3) {
      for (const [k, lab, lo, hi, st, def] of O3_PARAMS) {
        if ((k === 'depth' && o3.shape !== 'plate') || (k === 'height' && o3.shape !== 'tube') || (k === 'repeat' && !['sphere', 'tube'].includes(o3.shape)) || (k === 'inside' && o3.shape !== 'tube')) continue;
        sec.append(paramRow(lab, o3[k], def, lo, hi, st, (v) => tool('set_value', { clip: c.id, path: 'object3d.' + k, value: v }), 'object3d.' + k, c));
      }
      if (o3.shape === 'cube') {
        const faces = o3.faces || {};
        const fsel = el('select', {}, ...O3_FACES.map(([v, l]) => el('option', { value: v }, l + (faces[v] ? ' ●' : ''))));
        const msel = el('select', {}, el('option', { value: '' }, 'wie der Clip'),
          ...Object.entries(S.p.media).filter(([, mm]) => (mm.kind === 'video' || mm.kind === 'image') && mm.role !== 'reference').map(([id, mm]) => el('option', { value: id }, mm.name)));
        const upd = () => { const f = faces[fsel.value]; msel.value = f ? f.media : ''; };
        fsel.onchange = upd; upd();
        msel.onchange = () => tool('object3d', { clip: c.id, face: fsel.value, face_media: msel.value || null, face_src_in: 0 });
        sec.append(el('div', { class: 'row small' }, 'Seite', fsel, 'zeigt', msel));
      }
      sec.append(el('div', { class: 'muted small' }, '◆ = Keyframe (Drehen, Größe … animieren). Bewegungsunschärfe unten wirkt auch auf die 3D-Drehung.'));
    }
    box.append(sec);
  }
  if (c.kind === 'media') {
    const swap = el('select', { class: 'swap', on: { change: (e) => e.target.value && tool('replace_media', { clip: c.id, media: e.target.value }).then(() => toast('Clip getauscht – Keyframes, Effekte und Tempo bleiben')) } },
      el('option', { value: '' }, 'Clip tauschen gegen …'),
      ...Object.entries(S.p.media).filter(([id, mm]) => id !== c.media && (mm.kind === 'video' || mm.kind === 'image') && mm.role !== 'reference').map(([id, mm]) => el('option', { value: id }, mm.name)));
    box.append(el('div', { class: 'sec' }, el('b', {}, 'Clip'), el('div', { class: 'row small' }, swap)));
    const tm = c.time || {};
    const sp = el('div', { class: 'sec' }, el('b', {}, 'Tempo / Velocity'));
    sp.append(paramRow('Tempo', tm.speed, 1, 0, 4, 0.01, (v) => tool('set_speed', { clip: c.id, speed: v }), 'time.speed', c));
    const interp = el('select', { on: { change: (e) => tool('set_speed', { clip: c.id, interp: e.target.value }) } }, ...[['nearest', 'Bild halten'], ['blend', 'Überblenden'], ['flow', 'Optischer Fluss'], ['ai', 'KI (RIFE)']].map(([v, l]) => el('option', { value: v }, l)));
    interp.value = tm.interp || 'blend';
    sp.append(el('div', { class: 'row small' }, 'Zwischenbilder', interp,
      el('label', {}, el('input', { type: 'checkbox', ...(tm.reverse ? { checked: '' } : {}), on: { change: (e) => tool('set_speed', { clip: c.id, reverse: e.target.checked }) } }), ' rückwärts'),
      el('button', { on: { click: () => tool('apply_preset', { kind: 'anim', name: 'Velocity-Rampe', target: c.id }) } }, 'Velocity-Rampe'),
      el('button', { on: { click: () => tool('freeze_frame', { clip: c.id, at: +(S.T - c.start).toFixed(3), length: 0.5 }) } }, 'Standbild')));
    box.append(sp);
    const mb = c.motion_blur || {};
    box.append(el('div', { class: 'sec' }, el('b', {}, 'Bewegungsunschärfe'),
      el('div', { class: 'row small' }, el('label', {}, el('input', { type: 'checkbox', ...(mb.on ? { checked: '' } : {}), on: { change: (e) => tool('set_motion_blur', { clip: c.id, on: e.target.checked }) } }), ' an'),
        'Verschluss°', el('input', { type: 'number', value: mb.shutter || 180, style: 'width:5em', on: { change: (e) => tool('set_motion_blur', { clip: c.id, on: true, shutter: Number(e.target.value) }) } }),
        'Proben', el('input', { type: 'number', value: mb.samples || 12, style: 'width:4em', on: { change: (e) => tool('set_motion_blur', { clip: c.id, on: true, samples: Number(e.target.value) }) } }))));
    { // Pfad, Eltern-Ebene (Nullebene) und Keyframe-Werkzeuge
      const mp = c.motion_path || {};
      const others = S.p.tracks.flatMap((tr) => tr.clips).filter((x) => x.id !== c.id && x.kind !== 'adjust')
        .sort((a, b) => (b.kind === 'null') - (a.kind === 'null'));
      const par = el('select', { on: { change: (e) => tool('set_parent', { clip: c.id, parent: e.target.value || null }) } },
        el('option', { value: '' }, '– keine –'),
        ...others.map((x) => el('option', { value: x.id, ...(c.parent === x.id ? { selected: '' } : {}) }, (x.kind === 'null' ? '◇ ' : '') + (x.name || x.id))));
      const t0 = () => +(S.T - c.start).toFixed(4);
      const op = (args) => tool('keyframes_op', Object.assign({ clip: c.id, prefix: 'transform' }, args));
      box.append(el('div', { class: 'sec' }, el('b', {}, 'Bewegung: Pfad & Nullebene'),
        el('div', { class: 'row small' },
          el('label', { title: 'Position folgt einer weichen Bahn durch alle Positions-Keyframes (wie „Pfad“ in Video Star)' },
            el('input', { type: 'checkbox', ...(mp.on ? { checked: '' } : {}), on: { change: (e) => tool('motion_path', { clip: c.id, on: e.target.checked }) } }), ' Pfad (Bogen)'),
          'Eltern', par),
        el('div', { class: 'row small' }, 'Keyframes:',
          el('button', { title: 'Bewegung rückwärts (Kurven werden mit umgedreht)', on: { click: () => op({ op: 'reverse' }) } }, '↺ rückwärts'),
          el('button', { title: 'Abstände strecken/stauchen ab der Abspielposition', on: { click: () => { const f = Number(prompt('Faktor (z. B. 0.5 = doppelt so schnell, 2 = halb so schnell)', '0.5')); if (f > 0) op({ op: 'stretch', factor: f, pivot: Math.max(0, t0()) }); } } }, '⇔ Tempo'),
          el('button', { title: 'Bewegung wiederholen', on: { click: () => { const n = parseInt(prompt('Wie oft wiederholen?', '2'), 10); if (n > 0) op({ op: 'loop', count: n, pingpong: confirm('Hin und her (OK) oder immer gleich (Abbrechen)?') }); } } }, '⟳ Schleife'),
          el('button', { title: 'alle Bewegungs-Keyframes an die Abspielposition kopieren', on: { click: () => { const ks = clipKeyTimes(c); if (ks.length < 2) return toast('Erst zwei Keyframes setzen.'); op({ op: 'duplicate', t0: ks[0], t1: ks[ks.length - 1], at: Math.max(0, t0()) }); } } }, '⧉ hierher'),
          el('button', { title: 'alle Bewegungs-Keyframes auf weiche Auto-Kurve (Geschwindigkeit ohne Ruck durch die Keys)', on: { click: async () => {
            for (const k of ['x', 'y', 'scale', 'rotation']) { const v = (c.transform || {})[k]; if (v && v.keys) await tool('set_curve', { clip: c.id, path: 'transform.' + k, curve: 'auto', all: true }); } } } }, '〜 weich'))));
    }
    const au = c.audio || {};
    box.append(el('div', { class: 'sec' }, el('b', {}, 'Ton'),
      el('div', { class: 'row small' }, 'Lautst.', el('input', { type: 'number', step: 0.05, value: typeof au.volume === 'number' ? au.volume : 1, style: 'width:5em', on: { change: (e) => tool('set_audio', { clip: c.id, volume: Number(e.target.value) }) } }),
        'Ein', el('input', { type: 'number', step: 0.1, value: au.fade_in || 0, style: 'width:4em', on: { change: (e) => tool('set_audio', { clip: c.id, fade_in: Number(e.target.value) }) } }),
        'Aus', el('input', { type: 'number', step: 0.1, value: au.fade_out || 0, style: 'width:4em', on: { change: (e) => tool('set_audio', { clip: c.id, fade_out: Number(e.target.value) }) } }),
        'Halbtöne', el('input', { type: 'number', step: 1, value: au.pitch || 0, style: 'width:4em', on: { change: (e) => tool('set_audio', { clip: c.id, pitch: Number(e.target.value) }) } }),
        el('label', {}, el('input', { type: 'checkbox', ...(au.mute ? { checked: '' } : {}), on: { change: (e) => tool('set_audio', { clip: c.id, mute: e.target.checked }) } }), ' stumm'))));
  }
  if (c.kind === 'text') {
    const tx = c.text;
    const anim = el('select', { on: { change: (e) => tool('set_text', { clip: c.id, props: { anim_in: { type: e.target.value, dur: 0.6, stagger: 0.05 } } }) } },
      ...['none', 'fade', 'slide', 'drop', 'slide_left', 'slide_right', 'pop', 'scale', 'rotate', 'swing', 'bounce', 'reveal', 'typewriter', 'blur', 'tracking'].map((a) => el('option', { value: a }, a)));
    anim.value = (tx.anim_in || {}).type || 'none';
    box.append(el('div', { class: 'sec' }, el('b', {}, 'Text'),
      el('textarea', { rows: 2, on: { change: (e) => tool('set_text', { clip: c.id, props: { text: e.target.value } }) } }, typeof tx.text === 'string' ? tx.text : ''),
      el('div', { class: 'row small' }, 'Schrift', el('input', { value: tx.font, style: 'width:8em', on: { change: (e) => tool('set_text', { clip: c.id, props: { font: e.target.value } }) } }),
        'Größe', el('input', { type: 'number', value: typeof tx.size === 'number' ? tx.size : 96, style: 'width:5em', on: { change: (e) => tool('set_text', { clip: c.id, props: { size: Number(e.target.value) } }) } }),
        'Farbe', el('input', { type: 'color', value: rgbHex(tx.color), on: { change: (e) => tool('set_text', { clip: c.id, props: { color: hexRgb(e.target.value) } }) } }),
        'Kontur', el('input', { type: 'number', value: tx.stroke || 0, style: 'width:4em', on: { change: (e) => tool('set_text', { clip: c.id, props: { stroke: Number(e.target.value) } }) } }),
        'Animation', anim,
        el('label', {}, el('input', { type: 'checkbox', ...((tx.glow || {}).on ? { checked: '' } : {}), on: { change: (e) => tool('set_text', { clip: c.id, props: { glow: { on: e.target.checked } } }) } }), ' Leuchten'))));
  }
  if (!(tr && tr.ref_part)) box.append(el('div', { class: 'sec' }, el('b', {}, 'Effekte (Reihenfolge = Wirkung)'), effectStack(c.id, c.effects, c)));
  const ms = el('div', { class: 'sec' }, el('b', {}, 'Masken'));
  ms.append(el('div', { class: 'chips' }, ...[['circle', 'Kreis'], ['rect', 'Rechteck'], ['shape', 'Form'], ['linear', 'Verlauf'], ['radial', 'Radial'], ['freehand', 'Freihand'], ['subject', 'Person (KI)']].map(([t, l]) =>
    el('button', { on: { click: () => tool('add_mask', { clip: c.id, type: t, props: t === 'shape' ? { shape: 'heart' } : {} }) } }, '+ ' + l)),
    el('button', { class: 'accent', title: 'Mit Finger/Maus direkt ins Bild zeichnen', on: { click: () => startMaskDraw(c) } }, '✎ ins Bild zeichnen')));
  for (const mk of c.masks || []) {
    const row = el('div', { class: 'eff' }, el('div', { class: 'eff-h' }, el('b', {}, `${mk.type} (${mk.mode || 'add'})`),
      el('button', { on: { click: () => tool('set_mask', { clip: c.id, mask: mk.id, props: { invert: !mk.invert } }) } }, mk.invert ? 'umgekehrt' : 'umkehren'),
      el('button', { on: { click: () => tool('remove_mask', { clip: c.id, mask: mk.id }) } }, '✕')));
    for (const [k, lo, hi, st] of [['cx', 0, 1, 0.001], ['cy', 0, 1, 0.001], ['w', 0, 2, 0.001], ['h', 0, 2, 0.001], ['rotation', -180, 180, 0.5], ['feather', 0, 0.5, 0.001], ['expand', -0.2, 0.2, 0.001], ['opacity', 0, 1, 0.01]])
      row.append(paramRow(k, mk[k], 0, lo, hi, st, (v) => tool('set_mask', { clip: c.id, mask: mk.id, props: { [k]: v } }), `masks.${mk.id}.${k}`, c));
    ms.append(row);
  }
  box.append(ms);
  const trd = c.transition_in || {};
  const trSec = el('div', { class: 'sec' }, el('b', {}, 'Übergang hinein'), el('div', { class: 'row small' }, trd.type || 'keiner',
    trd.type ? el('input', { type: 'number', step: 0.05, value: trd.dur, style: 'width:5em', on: { change: (e) => tool('set_transition', { clip: c.id, type: trd.type, dur: Number(e.target.value), params: trd.params || {}, curve: trd.curve }) } }) : null,
    el('span', { class: 'muted' }, '(Liste: Übergänge)')));
  const tdef = trd.type && (S.catalog.transitions || []).find((t) => t.type === trd.type);
  if (tdef && Object.keys(tdef.params || {}).length) { // Einstellungen des Übergangs (z. B. Würfel: Richtung, Zurückweichen, Licht, Unschärfe)
    const cur = Object.assign({}, tdef.params, trd.params || {});
    const setP = (k, v) => tool('set_transition', { clip: c.id, type: trd.type, dur: trd.dur, curve: trd.curve, align: trd.align, params: Object.assign({}, trd.params || {}, { [k]: v }) });
    const row = el('div', { class: 'row small' });
    for (const [k, d] of Object.entries(tdef.params)) {
      const opts = TR_OPTIONS[k] && TR_OPTIONS[k].find((o) => o.includes(d));
      const lab = TR_PARAM_LABEL[k] || k;
      if (opts) { const sl = el('select', { on: { change: (e) => setP(k, e.target.value) } }, ...opts.map((o) => el('option', { value: o }, TR_LABEL[o] || o))); sl.value = cur[k]; row.append(lab, sl); }
      else if (typeof d === 'number') row.append(lab, el('input', { type: 'number', step: Math.abs(d) >= 10 ? 1 : 0.05, value: cur[k], style: 'width:4.5em', on: { change: (e) => setP(k, Number(e.target.value)) } }));
      else if (typeof d === 'boolean') row.append(el('label', {}, el('input', { type: 'checkbox', ...(cur[k] ? { checked: '' } : {}), on: { change: (e) => setP(k, e.target.checked) } }), ' ' + lab));
    }
    trSec.append(row);
  }
  box.append(trSec);
}
const TR_OPTIONS = { direction: [['left', 'right', 'up', 'down'], ['horizontal', 'vertical']], mode: [['flip', 'scale']], shape: [['star', 'heart', 'circle', 'diamond']] };
const TR_PARAM_LABEL = { direction: 'Richtung', zoom_out: 'zurückweichen', light: 'Licht', blur: 'Unschärfe', amount: 'Stärke', strength: 'Stärke',
  angle: 'Winkel', softness: 'Weichheit', zoom: 'Zoom', rotation: 'Drehung', count: 'Anzahl', distance: 'Weg', intensity: 'Stärke', radius: 'Radius',
  rows: 'Zeilen', cols: 'Spalten', mode: 'Art', shape: 'Form', rotate: 'Drehung', size: 'Größe', invert: 'umkehren' };
const TR_LABEL = { left: '← links', right: '→ rechts', up: '↑ hoch', down: '↓ runter', horizontal: 'waagerecht', vertical: 'senkrecht' };
function effectStack(target, effs, c) {
  const box = el('div', {});
  const byType = {}; for (const list of Object.values(S.catalog.effects)) for (const e of list) byType[e.type] = e;
  effs.forEach((e, i) => {
    const sch = byType[e.type] || { label: e.type, params: [] };
    const card = el('div', { class: 'eff' }, el('div', { class: 'eff-h' },
      el('input', { type: 'checkbox', ...(e.on !== false ? { checked: '' } : {}), on: { change: (ev) => tool('set_effect', { target, effect: e.id, on: ev.target.checked }) } }),
      el('b', {}, sch.label), el('button', { title: 'hoch', on: { click: () => tool('move_effect', { target, effect: e.id, index: Math.max(0, i - 1) }) } }, '▲'),
      el('button', { title: 'runter', on: { click: () => tool('move_effect', { target, effect: e.id, index: i + 1 }) } }, '▼'),
      el('button', { title: 'duplizieren', on: { click: () => tool('duplicate_effect', { target, effect: e.id }) } }, '⧉'),
      el('button', { title: 'als Preset', on: { click: () => { const n = prompt('Name des Presets'); if (n && c) post(`/api/p/${S.pid}/tool`, { name: 'save_preset', args: { kind: 'effect', name: n, clip: c.id, effect: e.id } }).then(() => { toast('gespeichert'); buildPresets(); }); } } }, '★'),
      el('button', { title: 'entfernen', on: { click: () => tool('remove_effect', { target, effect: e.id }) } }, '✕')));
    for (const p of sch.params) {
      const path = `effects.${e.id}.params.${p.name}`, spec = e.params[p.name];
      if (p.kind === 'float' || p.kind === 'int') {
        if (c) card.append(paramRow(p.label, spec, p.default, p.min ?? 0, p.max ?? 1, p.kind === 'int' ? 1 : ((p.max ?? 1) - (p.min ?? 0)) / 500, (v) => tool('set_effect', { target, effect: e.id, params: { [p.name]: v } }), path, c));
        else card.append(el('div', { class: 'prm' }, el('span', {}, p.label), el('input', { type: 'range', min: p.min ?? 0, max: p.max ?? 1, step: 'any', value: spec, on: { change: (ev) => tool('set_effect', { target, effect: e.id, params: { [p.name]: Number(ev.target.value) } }) } }), el('span', {}, fmt(Number(spec))), el('span')));
      } else if (p.kind === 'choice') {
        const s = el('select', { on: { change: (ev) => tool('set_effect', { target, effect: e.id, params: { [p.name]: ev.target.value } }) } }, ...p.choices.map((o) => el('option', { value: o }, o))); s.value = spec;
        card.append(el('div', { class: 'row small' }, p.label, s));
      } else if (p.kind === 'bool') {
        card.append(el('label', { class: 'small' }, el('input', { type: 'checkbox', ...(spec ? { checked: '' } : {}), on: { change: (ev) => tool('set_effect', { target, effect: e.id, params: { [p.name]: ev.target.checked } }) } }), ' ' + p.label));
      } else if (p.kind === 'color') {
        card.append(el('div', { class: 'row small' }, p.label, el('input', { type: 'color', value: rgbHex(spec), on: { change: (ev) => tool('set_effect', { target, effect: e.id, params: { [p.name]: hexRgb(ev.target.value) } }) } })));
      } else if (p.kind === 'data') {
        const n = isAnim(spec) ? spec.keys.filter((k) => k.v).length : (spec ? 1 : 0);
        card.append(el('div', { class: 'data' }, `${p.label}: ${n ? n + ' Bild' + (n > 1 ? 'er' : '') + ' (aus der Vorlage gemessen)' : 'leer'}`));
      } else {
        card.append(el('div', { class: 'row small' }, p.label, el('input', { value: JSON.stringify(spec), style: 'flex:1', on: { change: (ev) => { try { tool('set_effect', { target, effect: e.id, params: { [p.name]: JSON.parse(ev.target.value) } }); } catch (x) { toast('Ungültiger Wert'); } } } })));
      }
    }
    box.append(card);
  });
  return box;
}
const rgbHex = (c) => '#' + (Array.isArray(c) ? c : [1, 1, 1]).map((v) => Math.round(Math.max(0, Math.min(1, v)) * 255).toString(16).padStart(2, '0')).join('');
const hexRgb = (h) => [1, 3, 5].map((i) => parseInt(h.substr(i, 2), 16) / 255);

// ------------------------------------------------------------------ Graph-Editor
$('#graph-toggle').onclick = () => { $('#graph').classList.toggle('hidden'); drawGraph(); };
$('#g-curve').append(...CURVES.map((cv) => el('option', { value: cv }, cv)));
const G = { pad: 26, sel: null, handles: null, drag: null };
function graphData() {
  const [, c] = S.sel ? findClip(S.sel) : [null, null];
  if (!c || !S.gPath) return null;
  const parts = S.gPath.split('.'); let spec;
  if (parts[0] === 'transform') spec = (c.transform || {})[parts[1]];
  else if (parts[0] === 'time') spec = (c.time || {})[parts[1]];
  else if (parts[0] === 'effects') { const e = c.effects.find((x) => x.id === parts[1]); spec = e && e.params[parts[3]]; }
  else if (parts[0] === 'masks') { const m = (c.masks || []).find((x) => x.id === parts[1]); spec = m && m[parts[2]]; }
  else if (parts[0] === 'audio') spec = (c.audio || {})[parts[1]];
  return isAnim(spec) ? { c, spec } : null;
}
function easeJs(curve, x) {
  if (Array.isArray(curve)) { const [x1, y1, x2, y2] = curve; let lo = 0, hi = 1, s = x; for (let i = 0; i < 30; i++) { s = (lo + hi) / 2; const bx = 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s * s * x2 + s ** 3; if (bx < x) lo = s; else hi = s; } return 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s * s * y2 + s ** 3; }
  const B = { easeIn: [0.42, 0, 1, 1], easeOut: [0, 0, 0.58, 1], easeInOut: [0.42, 0, 0.58, 1], smooth: [0.4, 0, 0.2, 1], sineInOut: [0.37, 0, 0.63, 1] };
  if (B[curve]) return easeJs(B[curve], x);
  if (curve === 'hold') return x < 1 ? 0 : 1; if (curve === 'expoIn') return x <= 0 ? 0 : 2 ** (10 * x - 10); if (curve === 'expoOut') return x >= 1 ? 1 : 1 - 2 ** (-10 * x);
  if (curve === 'back') { const c1 = 1.70158, c3 = 2.70158; return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2; }
  if (curve === 'elastic') return x <= 0 ? 0 : x >= 1 ? 1 : 2 ** (-10 * x) * Math.sin((x * 10 - 0.75) * (2 * Math.PI / 3)) + 1;
  if (curve === 'bounce') { const n = 7.5625, d = 2.75; if (x < 1 / d) return n * x * x; if (x < 2 / d) return n * (x -= 1.5 / d) * x + 0.75; if (x < 2.5 / d) return n * (x -= 2.25 / d) * x + 0.9375; return n * (x -= 2.625 / d) * x + 0.984375; }
  if (curve && curve.points) return x; return x;
}
function drawGraph() {
  const cv = $('#gc'); if ($('#graph').classList.contains('hidden')) return;
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight; cv.width = W * dpr; cv.height = H * dpr;
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = '#0b0c10'; ctx.fillRect(0, 0, W, H);
  const d = graphData(); $('#g-title').textContent = 'Graph-Editor' + (S.gPath ? ': ' + S.gPath : '');
  if (!d) { ctx.fillStyle = '#8d93a5'; ctx.font = '12px system-ui'; ctx.fillText('Wert mit ◆ animieren, dann erscheint hier seine Kurve.', 12, 24); return; }
  const { c, spec } = d, keys = spec.keys, vals = keys.map((k) => k.v).filter((v) => typeof v === 'number');
  let lo = Math.min(...vals), hi = Math.max(...vals); if (hi - lo < 1e-6) { lo -= 1; hi += 1; } const pad = (hi - lo) * 0.15; lo -= pad; hi += pad;
  const X = (t) => G.pad + (t / Math.max(c.dur, 1e-3)) * (W - 2 * G.pad), Y = (v) => H - G.pad - (v - lo) / (hi - lo) * (H - 2 * G.pad);
  G.map = { X, Y, W, H, lo, hi, c, spec };
  ctx.strokeStyle = '#2b2f3a'; ctx.beginPath(); ctx.moveTo(G.pad, H - G.pad); ctx.lineTo(W - G.pad, H - G.pad); ctx.stroke();
  ctx.strokeStyle = '#7a8cff'; ctx.lineWidth = 2; ctx.beginPath();
  for (let i = 0; i <= 300; i++) {
    const t = c.dur * i / 300; let v;
    if (t <= keys[0].t) v = keys[0].v; else if (t >= keys[keys.length - 1].t) v = keys[keys.length - 1].v;
    else for (let j = 0; j < keys.length - 1; j++) if (t <= keys[j + 1].t) { const u = (t - keys[j].t) / Math.max(keys[j + 1].t - keys[j].t, 1e-9); v = keys[j].v + (keys[j + 1].v - keys[j].v) * easeJs(keys[j].i || 'linear', u); break; }
    i ? ctx.lineTo(X(t), Y(v)) : ctx.moveTo(X(t), Y(v));
  }
  ctx.stroke(); ctx.lineWidth = 1;
  G.handles = null;
  keys.forEach((k, i) => { ctx.fillStyle = i === G.sel ? '#ff5fa2' : '#e9eaf0'; ctx.beginPath(); ctx.arc(X(k.t), Y(k.v), 5, 0, 7); ctx.fill(); });
  if (G.sel !== null && G.sel < keys.length - 1 && Array.isArray(keys[G.sel].i)) {
    const a = keys[G.sel], b = keys[G.sel + 1], [x1, y1, x2, y2] = a.i;
    const h1 = [X(a.t + (b.t - a.t) * x1), Y(a.v + (b.v - a.v) * y1)], h2 = [X(a.t + (b.t - a.t) * x2), Y(a.v + (b.v - a.v) * y2)];
    ctx.strokeStyle = '#ff5fa2'; ctx.beginPath(); ctx.moveTo(X(a.t), Y(a.v)); ctx.lineTo(...h1); ctx.moveTo(X(b.t), Y(b.v)); ctx.lineTo(...h2); ctx.stroke();
    for (const h of [h1, h2]) { ctx.fillStyle = '#ff5fa2'; ctx.fillRect(h[0] - 4, h[1] - 4, 8, 8); }
    G.handles = [h1, h2];
  }
  const px = X(S.T - c.start); ctx.fillStyle = '#ff5fa2'; ctx.fillRect(px, 0, 1, H);
  if (G.sel !== null && keys[G.sel]) $('#g-curve').value = Array.isArray(keys[G.sel].i) ? 'bezier' : (keys[G.sel].i || 'linear');
}
const gc = $('#gc');
gc.addEventListener('pointerdown', (e) => {
  const d = G.map; if (!d) return; const r = gc.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  if (G.handles) for (let h = 0; h < 2; h++) if (Math.hypot(x - G.handles[h][0], y - G.handles[h][1]) < 8) { G.drag = { handle: h }; gc.setPointerCapture(e.pointerId); return; }
  const i = d.spec.keys.findIndex((k) => Math.hypot(d.X(k.t) - x, d.Y(k.v) - y) < 8);
  if (i >= 0) {
    if (e.button === 2) { tool('delete_keyframe', { clip: d.c.id, path: S.gPath, t: d.spec.keys[i].t }); G.sel = null; return; }
    G.sel = i; G.drag = { key: i, t0: d.spec.keys[i].t }; gc.setPointerCapture(e.pointerId); drawGraph();
  } else G.sel = null;
});
gc.addEventListener('contextmenu', (e) => e.preventDefault());
gc.addEventListener('pointermove', (e) => {
  const d = G.map; if (!G.drag || !d) return; const r = gc.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const t = Math.max(0, Math.min(d.c.dur, (x - G.pad) / (d.W - 2 * G.pad) * d.c.dur)), v = d.lo + (d.H - G.pad - y) / (d.H - 2 * G.pad) * (d.hi - d.lo);
  if (G.drag.handle !== undefined) {
    const a = d.spec.keys[G.sel], b = d.spec.keys[G.sel + 1], bz = [...a.i];
    const ux = Math.max(0, Math.min(1, (t - a.t) / Math.max(b.t - a.t, 1e-6))), uy = (v - a.v) / ((b.v - a.v) || 1);
    if (G.drag.handle === 0) { bz[0] = ux; bz[1] = uy; } else { bz[2] = ux; bz[3] = uy; } a.i = bz; G.drag.curve = bz;
  } else { const k = d.spec.keys[G.drag.key]; k.t = t; k.v = v; G.drag.moved = true; }
  drawGraph();
});
gc.addEventListener('pointerup', async () => {
  const d = G.map, dr = G.drag; G.drag = null; if (!dr || !d) return;
  if (dr.curve) return tool('set_curve', { clip: d.c.id, path: S.gPath, t: d.spec.keys[G.sel].t, curve: dr.curve.map((v) => +v.toFixed(3)) });
  if (dr.moved) { const k = d.spec.keys[dr.key]; await tool('move_keyframe', { clip: d.c.id, path: S.gPath, t: dr.t0, new_t: +k.t.toFixed(4) }); await tool('set_keyframe', { clip: d.c.id, path: S.gPath, t: +k.t.toFixed(4), value: +k.v.toFixed(4) }); }
});
gc.addEventListener('dblclick', (e) => {
  const d = G.map; if (!d) return; const r = gc.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  const t = (x - G.pad) / (d.W - 2 * G.pad) * d.c.dur, v = d.lo + (d.H - G.pad - y) / (d.H - 2 * G.pad) * (d.hi - d.lo);
  tool('set_keyframe', { clip: d.c.id, path: S.gPath, t: +t.toFixed(4), value: +v.toFixed(4), curve: 'easeInOut' });
});
$('#g-curve').onchange = (e) => { const d = G.map; if (!d || G.sel === null) return; const cv = e.target.value === 'bezier' ? [0.42, 0, 0.58, 1] : e.target.value; tool('set_curve', { clip: d.c.id, path: S.gPath, t: d.spec.keys[G.sel].t, curve: cv }); };
$('#g-copy').onclick = () => { const d = G.map; if (d && G.sel !== null) post(`/api/p/${S.pid}/tool`, { name: 'copy', args: { what: 'graph', clip: d.c.id, path: S.gPath, t: d.spec.keys[G.sel].t } }).then(() => toast('Kurve kopiert')); };
$('#g-paste').onclick = () => { const d = G.map; if (d) tool('paste', { what: 'graph', target: d.c.id, path: S.gPath, t: G.sel !== null ? d.spec.keys[G.sel].t : null }); };
$('#g-preset').onclick = () => { const d = G.map; const n = d && G.sel !== null && prompt('Name der Kurve'); if (n) post(`/api/p/${S.pid}/tool`, { name: 'save_preset', args: { kind: 'curve', name: n, clip: d.c.id, path: S.gPath, t: d.spec.keys[G.sel].t } }).then(() => { toast('Kurve gespeichert'); buildPresets(); }); };

// ------------------------------------------------------------------ KI & Versionen
function logLine(text, cls = '') { $('#ai-log').append(el('div', { class: cls }, text)); $('#ai-log').scrollTop = 1e9; }
async function runJob(path, body) {
  const { job } = await post(path, body); let seen = 0;
  for (;;) {
    await new Promise((r) => setTimeout(r, 1200));
    const j = await api(`/api/jobs/${job}`);
    for (; seen < j.log.length; seen++) logLine('… ' + j.log[seen]);
    if (j.status !== 'läuft') return j;
  }
}
async function ai(kind) {
  const text = $('#ai-text').value.trim(); if (!text) return toast('Bitte beschreiben, was die KI machen soll.');
  $('#ai-log').innerHTML = ''; logLine(kind === 'create' ? 'KI baut das Edit …' : 'KI ändert das Edit …');
  const body = kind === 'create' ? { prompt: text, song: $('#ai-song').value, reference: $('#ai-ref').value, duration: $('#ai-dur').value, rebuild: $('#ai-rebuild').checked } : { text };
  const j = await runJob(`/api/p/${S.pid}/ai/${kind === 'create' ? 'create' : 'instruct'}`, body);
  if (j.status !== 'fertig') { logLine('⚠ ' + (j.error || j.status), 'err'); return; }
  const r = j.result;
  if (!r.changed) { logLine(r.message, 'warn'); return; }
  for (const n of r.notes) logLine('• ' + n);
  if (r.qa) { logLine(`Prüfung: ${r.qa.score}/100`, r.qa.score >= 85 ? 'ok' : 'warn'); for (const f of r.qa.findings) logLine('  – ' + f.message, f.severity === 'error' ? 'err' : 'warn'); }
  logLine(`Version ${r.version} gespeichert (${r.seconds} s).`, 'ok');
  const p = await api(`/api/p/${S.pid}`); S.p = p.project; S.versions = p.versions; S.catalog = await api('/api/catalog'); buildLibs(); redraw(); showFrame();
}
async function calibrateRun() {
  $('#ai-log').innerHTML = ''; logLine('Abgleich mit der Vorlage: Edit und Vorlage werden Bild für Bild gemessen …');
  const j = await runJob(`/api/p/${S.pid}/calibrate`, { rounds: 2 });
  if (j.status !== 'fertig') { logLine('⚠ ' + (j.error || j.status), 'err'); return; }
  const r = j.result, f = (v) => (v === null || v === undefined ? '–' : v);
  logLine(`Helligkeit je Szene: ±${f(r.before.brightness_err)} → ±${f((r.after || r.before).brightness_err)} L · Unschärfe-Abweichung ${f(r.before.blur_err)} → ${f((r.after || r.before).blur_err)}`, 'ok');
  logLine(`${r.changes.darken.length} Szenen Helligkeit, ${r.changes.blur.length} Szenen Unschärfe nachgestellt (Rückgängig möglich)`);
  if (r.learned) logLine(`Gelernt für den nächsten Nachbau (${r.learned.n} ${r.learned.n === 1 ? 'Abgleich' : 'Abgleiche'} bisher)`);
  const p = await api(`/api/p/${S.pid}`); S.p = p.project; redraw(); showFrame();
}
$('#ai-create').onclick = () => ai('create');
$('#ai-change').onclick = () => ai('change');
function renderVersions() {
  const box = $('#versions'); box.innerHTML = '';
  for (const v of [...S.versions].reverse()) box.append(el('div', { class: 'ver' },
    el('b', {}, 'V' + v.v), el('span', {}, `${v.author === 'ki' ? '🤖' : '✋'} ${v.note || ''} ${v.qa ? '· Prüfung ' + v.qa.score : ''}`),
    v.preview ? el('button', { on: { click: () => { $('#use-video').checked = true; $('#vid').classList.remove('hidden'); $('#frame').classList.add('hidden'); $('#vid').src = `/api/p/${S.pid}/file?path=${encodeURIComponent(v.preview.split('/projects/' + S.pid + '/')[1] || '')}`; } } }, 'ansehen') : null,
    el('button', { on: { click: async () => { const d = await post(`/api/p/${S.pid}/tool`, { name: 'diff_versions', args: { a: v.v, b: 'aktuell' } }); alert('Unterschiede zu jetzt:\n' + d.result.join('\n')); } } }, 'vergleichen'),
    el('button', { on: { click: () => tool('restore_version', { v: v.v }).then(() => toast('Version ' + v.v + ' wiederhergestellt (Rückgängig möglich)')) } }, 'wiederherstellen')));
}
$('#save-version').onclick = async () => { const n = prompt('Notiz zur Version', ''); if (n === null) return; await post(`/api/p/${S.pid}/tool`, { name: 'save_version', args: { note: n } }); const p = await api(`/api/p/${S.pid}`); S.versions = p.versions; renderVersions(); toast('Version gespeichert'); };

// ------------------------------------------------------------------ Export
let exJob = null;
$('#export-open').onclick = () => { $('#ex-prog').value = 0; $('#ex-msg').textContent = ''; $('#export-dlg').showModal(); };
$('#ex-close').onclick = () => $('#export-dlg').close();
$('#ex-cancel').onclick = () => exJob && post(`/api/jobs/${exJob}/cancel`);
$('#ex-go').onclick = async () => {
  const { job } = await post(`/api/p/${S.pid}/export`, { resolution: $('#ex-res').value, fps: $('#ex-fps').value, codec: $('#ex-codec').value, container: $('#ex-cont').value, bitrate: $('#ex-br').value });
  exJob = job; $('#ex-msg').textContent = 'Rendert …';
  for (;;) {
    await new Promise((r) => setTimeout(r, 800)); const j = await api(`/api/jobs/${job}`);
    $('#ex-prog').value = j.progress || 0; if (j.eta) $('#ex-msg').textContent = `noch ca. ${Math.round(j.eta)} s`;
    if (j.status === 'fertig') { const f = j.result.file; $('#ex-msg').innerHTML = ''; $('#ex-msg').append('Fertig: ', el('a', { href: `/api/p/${S.pid}/file?path=${encodeURIComponent(f)}`, download: '' }, f.split('/').pop()), ` (${(j.result.bytes / 1e6).toFixed(1)} MB, ${j.result.seconds} s)`); break; }
    if (j.status !== 'läuft') { $('#ex-msg').textContent = '⚠ ' + (j.error || j.status); break; }
  }
  exJob = null;
};

// ------------------------------------------------------------------ Gesamt
function redraw() {
  if (!S.p) return;
  $('#p-name').textContent = S.p.name; renderMedia(); drawTimeline(); renderInspector(); renderVersions(); drawGraph(); showFrame();
}
window.addEventListener('resize', () => { drawTimeline(); drawGraph(); });
// ------------------------------------------------------------------ Direkt im Bild bearbeiten + Keyframe-Leiste
const isActive = (c, T) => T >= c.start - 1e-6 && T < c.start + c.dur - 1e-6;
function directClip() {
  if (!S.p) return null;
  const [, sel] = S.sel ? findClip(S.sel) : [null, null];
  if (sel && isActive(sel, S.T) && sel.kind !== 'audio') return sel;
  for (const tr of [...S.p.tracks].reverse()) {          // oberste sichtbare Bildspur
    if (tr.ref_part || tr.hidden || tr.visible === false || tr.kind === 'audio') continue;
    const c = tr.clips.find((x) => isActive(x, S.T) && !x.locked);
    if (c && !tr.locked) return c;
  }
  return null;
}
const tfNow = (c, k) => { const v = (c.transform || {})[k]; return Number(isAnim(v) ? valAt(v, S.T - c.start) : (v === undefined ? TF_DEF[k] : v)); };
const DM = { ptr: new Map(), start: null, live: { dx: 0, dy: 0, k: 1, dr: 0 }, clip: null, wheelT: null };
function dmApply() { const l = DM.live; $('#frame').style.transform = `translate(${l.dx}px,${l.dy}px) rotate(${l.dr}deg) scale(${l.k})`; }
function dmGeom() { const r = $('#frame').getBoundingClientRect(); return { r, cx: r.left + r.width / 2, cy: r.top + r.height / 2 }; }
async function dmCommit() {
  const c = DM.clip, l = DM.live; DM.clip = null;
  if (!c) return;
  const { r } = dmGeom(), v = {};
  if (Math.abs(l.dx) > 0.5 || Math.abs(l.dy) > 0.5) { v.x = +(tfNow(c, 'x') + l.dx / r.width).toFixed(4); v.y = +(tfNow(c, 'y') + l.dy / r.height).toFixed(4); }
  if (Math.abs(l.k - 1) > 1e-3) v.scale = +Math.max(0.05, tfNow(c, 'scale') * l.k).toFixed(4);
  if (Math.abs(l.dr) > 0.05) v.rotation = +(tfNow(c, 'rotation') + l.dr).toFixed(2);
  DM.live = { dx: 0, dy: 0, k: 1, dr: 0 };
  if (!Object.keys(v).length) { $('#frame').style.transform = ''; return; }
  $('#frame').onload = () => { $('#frame').style.transform = ''; $('#frame').onload = null; };
  try { await tool('set_transform', { clip: c.id, values: v, T: +S.T.toFixed(4), key: $('#autokey').checked }); }
  catch (e) { $('#frame').style.transform = ''; }
}
function dmBegin() {
  if ($('#use-video').checked || S.playing) return false;
  const c = directClip();
  if (!c) { toast('Hier liegt kein bearbeitbarer Clip.'); return false; }
  if (S.sel !== c.id) { S.sel = c.id; S.cut = null; renderInspector(); drawTimeline(); }
  DM.clip = c; return true;
}
const fr = $('#frame');
fr.classList.add('grab'); fr.draggable = false;
fr.addEventListener('pointerdown', (e) => {
  if (MD.on) return mdDown(e);
  if (!DM.ptr.size && !dmBegin()) return;
  fr.setPointerCapture(e.pointerId); fr.classList.add('grabbing');
  DM.ptr.set(e.pointerId, { x: e.clientX, y: e.clientY });
  const pts = [...DM.ptr.values()], g = dmGeom(), base = { ...DM.live };
  if (pts.length === 1) DM.start = { mode: e.shiftKey ? 'rot' : 'move', p: pts[0], a: Math.atan2(pts[0].y - g.cy, pts[0].x - g.cx), base };
  else { const [a, b] = pts; DM.start = { mode: 'pinch', d: Math.hypot(b.x - a.x, b.y - a.y) || 1, a: Math.atan2(b.y - a.y, b.x - a.x), m: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, base }; }
  e.preventDefault();
});
fr.addEventListener('pointermove', (e) => {
  if (MD.on) return mdMove(e);
  if (!DM.ptr.has(e.pointerId) || !DM.start) return;
  DM.ptr.set(e.pointerId, { x: e.clientX, y: e.clientY });
  const st = DM.start, b = st.base, pts = [...DM.ptr.values()], g = dmGeom();
  if (st.mode === 'move') { DM.live.dx = b.dx + pts[0].x - st.p.x; DM.live.dy = b.dy + pts[0].y - st.p.y; }
  else if (st.mode === 'rot') { DM.live.dr = b.dr + (Math.atan2(pts[0].y - g.cy, pts[0].x - g.cx) - st.a) * 180 / Math.PI; }
  else if (pts.length >= 2) {
    const [p, q] = pts, d = Math.hypot(q.x - p.x, q.y - p.y), a = Math.atan2(q.y - p.y, q.x - p.x);
    DM.live.k = b.k * d / st.d; DM.live.dr = b.dr + (a - st.a) * 180 / Math.PI;
    DM.live.dx = b.dx + (p.x + q.x) / 2 - st.m.x; DM.live.dy = b.dy + (p.y + q.y) / 2 - st.m.y;
  }
  dmApply();
});
const dmUp = (e) => {
  if (MD.on) return mdUp(e);
  if (!DM.ptr.delete(e.pointerId)) return;
  if (DM.ptr.size) { const p = [...DM.ptr.values()][0]; DM.start = { mode: 'move', p, base: { ...DM.live } }; return; }
  fr.classList.remove('grabbing'); DM.start = null; dmCommit();
};
fr.addEventListener('pointerup', dmUp); fr.addEventListener('pointercancel', dmUp);
fr.addEventListener('wheel', (e) => {
  if (!DM.clip && !dmBegin()) return;
  e.preventDefault();
  if (e.shiftKey) DM.live.dr += e.deltaY * 0.1; else DM.live.k *= Math.exp(-e.deltaY * 0.0015);
  dmApply(); clearTimeout(DM.wheelT); DM.wheelT = setTimeout(dmCommit, 400);
}, { passive: false });

// Freihand-Maske ins Bild zeichnen (Punkte werden in Ebenen-Koordinaten des Clips umgerechnet)
const MD = { on: false, clip: null, pts: [], cv: null };
function startMaskDraw(c) {
  if (!isActive(c, S.T)) setT(c.start + Math.min(c.dur / 2, 0.5));
  MD.on = true; MD.clip = c; MD.pts = [];
  const r = $('#frame').getBoundingClientRect(), fig = $('#fig-edit').getBoundingClientRect();
  MD.cv && MD.cv.remove();
  MD.cv = el('canvas', { class: 'mdraw', width: Math.round(r.width), height: Math.round(r.height), style: `left:${r.left - fig.left}px;top:${r.top - fig.top}px;width:${r.width}px;height:${r.height}px` });
  $('#fig-edit').append(MD.cv);
  toast('Umriss ins Bild zeichnen – loslassen = fertig (Esc = abbrechen)', 4000);
}
function mdStop() { MD.on = false; MD.pts = []; if (MD.cv) { MD.cv.remove(); MD.cv = null; } }
function mdDraw() {
  const g = MD.cv.getContext('2d'), r = $('#frame').getBoundingClientRect();
  g.clearRect(0, 0, MD.cv.width, MD.cv.height); g.lineWidth = 2; g.strokeStyle = '#ff4d6d'; g.fillStyle = '#ff4d6d33';
  g.beginPath(); MD.pts.forEach(([x, y], i) => (i ? g.lineTo : g.moveTo).call(g, x * r.width, y * r.height)); g.closePath(); g.fill(); g.stroke();
}
function mdPoint(e) { const r = $('#frame').getBoundingClientRect(); return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]; }
function mdDown(e) { fr.setPointerCapture(e.pointerId); MD.pts = [mdPoint(e)]; MD.down = true; e.preventDefault(); }
function mdMove(e) {
  if (!MD.down) return;
  const p = mdPoint(e), q = MD.pts[MD.pts.length - 1], r = $('#frame').getBoundingClientRect();
  if (Math.hypot((p[0] - q[0]) * r.width, (p[1] - q[1]) * r.height) >= 5) { MD.pts.push(p); mdDraw(); }
}
async function mdUp() {
  MD.down = false;
  const c = MD.clip, pts = MD.pts;
  if (pts.length < 4) { toast('Zu kurz – bitte einen Umriss zeichnen.'); return; }
  // Bildschirm -> Ebene: Verschiebung, Größe und Drehung des Clips herausrechnen
  const W = S.p.settings.width, H = S.p.settings.height;
  const dx = tfNow(c, 'x') * W, dy = tfNow(c, 'y') * H, sc = tfNow(c, 'scale') || 1, a = -tfNow(c, 'rotation') * Math.PI / 180;
  const ca = Math.cos(a), sa = Math.sin(a);
  let loc = pts.map(([u, v]) => { const px = u * W - W / 2 - dx, py = v * H - H / 2 - dy; return [((ca * px - sa * py) / sc + W / 2) / W, ((sa * px + ca * py) / sc + H / 2) / H]; });
  const step = Math.max(1, Math.floor(loc.length / 60)); loc = loc.filter((_, i) => i % step === 0);   // höchstens ~60 Punkte
  mdStop();
  await tool('add_mask', { clip: c.id, type: 'freehand', props: { points: loc.map(([x, y]) => [+x.toFixed(4), +y.toFixed(4)]), absolute: true, feather: 0.01 } });
  toast('Maske gesetzt – weich/umkehren im Inspektor');
}
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && MD.on) mdStop(); });

function curKeyClip() { const [, c] = S.sel ? findClip(S.sel) : [null, null]; return c && c.kind !== 'audio' ? c : null; }
function renderKfBar() {
  const strip = $('#kfstrip'); if (!strip) return; strip.innerHTML = '';
  const c = curKeyClip();
  $('#kfhint').classList.toggle('hidden', !!c);
  if (!c) return;
  const t = S.T - c.start;
  for (const kt of clipKeyTimes(c)) {
    strip.append(el('button', { class: 'kd' + (Math.abs(kt - t) < 0.02 ? ' on' : ''), style: `left:${(100 * kt / c.dur).toFixed(2)}%`, title: kt.toFixed(2) + ' s',
      on: { click: () => setT(c.start + kt) } }));
  }
  if (t >= 0 && t <= c.dur) strip.append(el('div', { class: 'ph', style: `left:${(100 * t / c.dur).toFixed(2)}%` }));
}
function kfJump(dir) {
  const c = curKeyClip(); if (!c) return toast('Erst einen Clip wählen.');
  const t = S.T - c.start, ks = clipKeyTimes(c);
  const k = dir > 0 ? ks.find((x) => x > t + 1e-3) : [...ks].reverse().find((x) => x < t - 1e-3);
  if (k === undefined) return toast(dir > 0 ? 'Kein Keyframe danach.' : 'Kein Keyframe davor.');
  setT(c.start + k);
}
$('#kf-prev').onclick = () => kfJump(-1);
$('#kf-next').onclick = () => kfJump(1);
$('#kf-add').onclick = () => { const c = curKeyClip(); if (!c) return toast('Erst einen Clip wählen.'); $('#autokey').checked = true; tool('keyframe_all', { clip: c.id, T: +S.T.toFixed(4) }); };
$('#kf-del').onclick = () => { const c = curKeyClip(); if (!c) return toast('Erst einen Clip wählen.'); tool('delete_keyframes_at', { clip: c.id, T: +S.T.toFixed(4) }); };
$('#kf-reset').onclick = () => { const c = curKeyClip(); if (!c) return toast('Erst einen Clip wählen.');
  tool('set_transform', { clip: c.id, values: { x: 0, y: 0, scale: 1, rotation: 0 }, T: +S.T.toFixed(4), key: $('#autokey').checked }); };
{ const _dt = drawTimeline; drawTimeline = function () { _dt(); renderKfBar(); }; }

// Flüssige Vorschau: kleines Video im Hintergrund rendern, dann mit Ton abspielen (Playhead läuft mit)
$('#smooth').onclick = async () => {
  if (!S.pid) return;
  const b = $('#smooth'); b.disabled = true; b.textContent = '⚡ …';
  try {
    const { job } = await post(`/api/p/${S.pid}/preview`, {});
    let j;
    for (;;) { await new Promise((r) => setTimeout(r, 700)); j = await api(`/api/jobs/${job}`); if (j.status !== 'läuft') break; b.textContent = `⚡ ${Math.round(100 * (j.progress || 0))} %`; }
    if (!j.result) throw new Error(j.error || 'Vorschau fehlgeschlagen');
    const v = $('#vid'); v.dataset.prev = j.result.rev; v.src = `/api/p/${S.pid}/file?path=${encodeURIComponent(j.result.file)}`;
    $('#use-video').checked = true; v.classList.remove('hidden'); $('#frame').classList.add('hidden');
    v.onloadedmetadata = () => { v.currentTime = Math.min(S.T, v.duration - 0.05); v.play(); };
  } catch (e) { toast('⚠ ' + e.message, 5000); }
  b.disabled = false; b.textContent = '⚡ flüssig';
};
$('#vid').addEventListener('timeupdate', () => { const v = $('#vid'); if (!v.dataset.prev || v.classList.contains('hidden')) return; S.T = v.currentTime; $('#time').textContent = S.T.toFixed(2) + ' s'; $('#scrub').value = S.T; drawTimeline(); });

$('#ai-plan').onclick = async () => {
  try {
    const r = await tool('blueprint', {});
    $('#ai-log').innerHTML = ''; logLine('Bauplan (auch als bauplan.txt im Projekt):');
    $('#ai-log').append(el('pre', { class: 'plan' }, r.text));
  } catch (e) { /* Meldung kommt von tool() */ }
};

loadLibrary();
