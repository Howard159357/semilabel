'use strict';
/* SemiLabel front end: plain JavaScript, no build step.
   Masks travel as COCO uncompressed RLE: run lengths over the mask in column-major order, zeros first. */

const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const ASSIST = new Set(['click', 'box']);
const IDLE_MS = 5000;   // no input for this long -> the clock stops (same rule for every tool)

const S = {
  info: null, set: null, model: 'zero-shot', cur: null, ann: null, objs: [], img: null,
  view: { s: 1, x: 0, y: 0 }, tool: 'click', cls: 1, draft: null, sel: null, hover: null, hist: [], redo: [],
  gt: null, mouse: null, drag: null, timeAcc: 0, lastInput: 0, lastTick: performance.now(), predMs: null, embedding: false,
};
const cv = $('#cv'), ctx = cv.getContext('2d');
const canvases = new Map();   // object id -> {canvas, bbox}

// ---------------------------------------------------------------- server
async function call(method, url, body) {
  const r = await fetch(url, { method, headers: body ? { 'Content-Type': 'application/json' } : {}, body: body ? JSON.stringify(body) : undefined });
  const data = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) { const e = new Error(data.error || r.statusText); e.status = r.status; e.gpu = data.gpu; e.unreadable = data.unreadable; throw e; }
  return data;
}
const get = url => call('GET', url);
const post = (url, body) => call('POST', url, body || {});
const q = o => new URLSearchParams(o).toString();

function toast(msg, isErr) {
  const t = $('#toast');
  t.textContent = msg; t.classList.toggle('err', !!isErr); t.hidden = false; liftToast();
  clearTimeout(toast.h); toast.h = setTimeout(() => { t.hidden = true; if (t.matches(':popover-open')) t.hidePopover(); t.removeAttribute('popover'); t.style.top = ''; }, isErr ? Math.min(20000, Math.max(6000, msg.length * 60)) : 2500);   // long messages stay long enough to read
}
// An open dialog sits in the browser's top layer, above everything else on the page, so a message
// shown while it is open would be hidden behind it. Showing the message as a popover puts it in the
// top layer too, above the dialog. Without a dialog it stays where it is, at the bottom of the image.
function liftToast() {
  const t = $('#toast');
  if (t.hidden || !t.showPopover) return;
  if (t.matches(':popover-open')) t.hidePopover();
  if (dlg.open) { t.popover = 'manual'; t.showPopover(); placeToast(); } else { t.removeAttribute('popover'); t.style.top = ''; }
}
// Over an open dialog, put the message in the free space below or above the dialog so it never covers
// the dialog's buttons; when the dialog fills the window, let it straddle the dialog's top edge.
function placeToast() {
  const t = $('#toast');
  if (!t.matches(':popover-open')) return;
  const r = dlg.getBoundingClientRect(), h = t.offsetHeight, gap = 8, below = innerHeight - r.bottom;
  let top;
  if (below >= h + 2 * gap) top = r.bottom + (below - h) / 2;
  else if (r.top >= h + 2 * gap) top = (r.top - h) / 2;
  else top = Math.max(gap, r.top - h / 2);
  t.style.top = Math.round(top) + 'px';
}
const fail = e => { if (e && e.stale) return; console.error(e); if (e && e.gpu) return gpuDialog(e.message, e.gpu); toast(e.message || String(e), true); if (e && e.unreadable) refreshUnreadable(); };
// An image turned out to be damaged (its thumbnail or its pixels could not be read): the server now lists it as
// unreadable, so fetch the list again, which shows the message, and leave the image if it was the open one.
let ftRefresh = null;   // set by the Fine-tune dialog: recount its images
function refreshUnreadable() {
  clearTimeout(refreshUnreadable.h);
  refreshUnreadable.h = setTimeout(async () => {
    try {
      await loadProject(true);
      if (ftRefresh && $('#ftCount')) ftRefresh();   // an open Fine-tune dialog counts the images that are left
      if (S.cur && !S.info.images.some(m => m.name === S.cur) && S.info.images.length) await openImage(S.info.images[0].name);
    } catch (e) { console.error(e); }
  }, 400);
}
const thumbFailed = new Set();   // asked once per image: a server that is down must not make the page ask again and again
document.addEventListener('error', ev => {
  const li = ev.target && ev.target.tagName === 'IMG' && ev.target.closest ? ev.target.closest('#imgList li') : null;
  if (li && !thumbFailed.has(li.dataset.name)) { thumbFailed.add(li.dataset.name); refreshUnreadable(); }
}, true);

// ---------------------------------------------------------------- masks
function rleDecode(rle) {
  const [h, w] = rle.size, m = new Uint8Array(h * w);
  let i = 0, v = 0;
  for (const c of rle.counts) {
    if (v) for (let k = i, e = i + c; k < e; k++) m[(k % h) * w + ((k / h) | 0)] = 1;
    i += c; v ^= 1;
  }
  return m;
}
function rleEncode(m, w, h) {
  const counts = []; let prev = 0, run = 0;
  for (let x = 0; x < w; x++) for (let y = 0; y < h; y++) {
    const v = m[y * w + x];
    if (v !== prev) { counts.push(run); run = 0; prev = v; }
    run++;
  }
  counts.push(run);
  return { size: [h, w], counts };
}
function hexRgb(hex) { return [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)); }
/* Tinted canvas for a mask: translucent inside, solid one-pixel edge. mode 'outline' draws the edge only.
   The canvas covers only the object's box (x, y = its corner), so a small object on a large image
   costs little memory. Draw it with blit(). */
function maskCanvas(m, w, h, hex, mode) {
  let x0 = w, y0 = h, x1 = -1, y1 = -1, area = 0;
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) {
    if (!m[i]) continue;
    area++;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  const c = document.createElement('canvas');
  if (!area) { c.width = c.height = 1; return { canvas: c, bbox: null, area, x: 0, y: 0 }; }
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
  c.width = bw; c.height = bh;
  const g = c.getContext('2d'), im = g.createImageData(bw, bh), d = im.data, [r, gg, b] = hexRgb(hex);
  for (let y = y0; y <= y1; y++) for (let x = x0, i = y * w + x0; x <= x1; x++, i++) {
    if (!m[i]) continue;
    const edge = x === 0 || y === 0 || x === w - 1 || y === h - 1 || !m[i - 1] || !m[i + 1] || !m[i - w] || !m[i + w];
    if (mode === 'outline' && !edge) continue;
    const p = ((y - y0) * bw + (x - x0)) * 4; d[p] = r; d[p + 1] = gg; d[p + 2] = b; d[p + 3] = edge ? 255 : 150;
  }
  g.putImageData(im, 0, 0);
  return { canvas: c, bbox: [x0, y0, x1 + 1, y1 + 1], area, x: x0, y: y0 };
}
const blit = e => ctx.drawImage(e.canvas, e.x || 0, e.y || 0);
const classOf = id => S.info.classes.find(c => c.id === id) || { id, name: '?', color: '#ffffff' };
function objCanvas(o) {
  let e = canvases.get(o.id);
  if (!e) { e = maskCanvas(rleDecode(o.rle), S.img.naturalWidth, S.img.naturalHeight, classOf(o.class_id).color); e.mask = null; canvases.set(o.id, e); }
  return e;
}

// ---------------------------------------------------------------- project / lists
// "stem<span class=ext>.png</span>": on a narrow window the list hides the extension (names are unique without it)
const nameParts = n => { const k = n.lastIndexOf('.'); return k > 0 ? `${esc(n.slice(0, k))}<span class="ext">${esc(n.slice(k))}</span>` : esc(n); };
async function loadProject(keepImage) {
  S.info = await get('/api/project');
  const i = S.info, prevSet = S.set;
  $('#projName').textContent = i.name; $('#projName').title = `Project: ${i.name}`;
  document.title = `${i.name} | SemiLabel`;
  // first visit: label in "assist" when SAM 2 is there, so clicks do not land in "manual" by accident
  if (!i.sets.includes(S.set)) S.set = i.sets.includes(localStorage.slSet) ? localStorage.slSet : i.assist && i.sets.includes('assist') ? 'assist' : i.sets[0];
  S.model = i.model;
  if (!i.classes.some(c => c.id === S.cls)) S.cls = i.classes[0].id;
  $('#setSel').innerHTML = i.sets.map(s => `<option ${s === S.set ? 'selected' : ''}>${esc(s)}</option>`).join('');
  $('#modelSel').innerHTML = i.assist ? i.models.map(m => `<option ${m === S.model ? 'selected' : ''}>${esc(m)}</option>`).join('')
      + (i.other_models || []).map(m => `<option disabled title="Trained from ${esc(m.base)}; choose that checkpoint in AI settings to use it">${esc(m.name)} (needs ${esc(shortCkpt(m.base))})</option>`).join('')
    : `<option>(${i.ai_state === 'loading' ? 'SAM 2 loading…' : 'AI off'})</option>`;
  $('#modelSel').disabled = !i.assist; $('#btnFinetune').disabled = !i.assist;
  for (const t of ASSIST) $(`#tools [data-tool=${t}]`).disabled = !i.assist;
  $('#oneClick').disabled = !i.assist;
  if (!i.assist && ASSIST.has(S.tool)) { S.tool = 'polygon'; updateUi(); }
  $('#delModel').disabled = !i.assist || S.model === 'zero-shot';
  $('#delSet').disabled = i.sets.length < 2;
  const note = !i.assist ? `Manual tools only: ${i.assist_error || 'SAM 2 is not loaded'}.`
    : i.device === 'cpu' ? 'SAM 2 is running on the CPU: reading a new image takes seconds, the hover preview is off and small objects get no zoomed-in second pass. README explains how to install the GPU build of PyTorch.' : '';
  $('#notice').hidden = !note; $('#notice').textContent = i.assist ? 'CPU mode' : 'Manual only'; $('#notice').title = note;
  if (i.training) watchFinetune();
  renderAiButton(i); renderCheck(i.env);
  if (i.ai_state === 'loading') pollAi();
  const bad = Object.entries(i.unreadable || {});
  if (bad.length && bad.map(b => b[0]).join() !== S.unreadableShown) {
    S.unreadableShown = bad.map(b => b[0]).join();
    toast(`Could not open ${bad.length} file${bad.length === 1 ? '' : 's'} in images/, left out: ${bad.map(([n, why]) => `${n} (${why})`).join('; ')}`, true);
  }
  if (i.skipped && i.skipped.length && i.skipped.join() !== S.skippedShown) {
    S.skippedShown = i.skipped.join();
    toast(`Left out ${i.skipped.length} file${i.skipped.length === 1 ? '' : 's'} with the same name as another image (labels are stored by name): ${i.skipped.join(', ')}. Rename to use ${i.skipped.length === 1 ? 'it' : 'them'}.`, true);
  }
  if (i.problems && i.problems.length > (S.problemsShown || 0)) {   // damaged files the server set aside
    toast(i.problems.slice(S.problemsShown || 0).join(' '), true);
    S.problemsShown = i.problems.length;
  }
  if (i.env && i.env.problems && S.envShown !== i.env.checked) {   // the system check found something: once per check
    S.envShown = i.env.checked;
    toast(`System check: ${envWords(i.env)}. Click ${$('#btnCheck').textContent} next to the AI button for details.`, !i.env.ai);
  }
  renderClasses(); renderImages();
  $('#empty').hidden = i.images.length > 0;
  if (!keepImage || !i.images.some(m => m.name === S.cur)) {
    const first = i.images.find(m => !m.sets[S.set].done) || i.images[0];
    if (first) await openImage(first.name); else { S.cur = null; S.img = null; S.ann = null; S.objs = []; renderObjs(); updateUi(); draw(); }
  } else if (prevSet && S.set !== prevSet) await openImage(S.cur);
}
function renderCount() {
  const imgs = S.info.images, done = imgs.filter(m => m.sets[S.set].done).length;
  $('#imgCount').textContent = `${done}/${imgs.length} done`;
  $('#imgCount').title = $('#imgProgress').title = `${done} of ${imgs.length} images marked done in set “${S.set}”. Each annotation set keeps its own labels.`;
  $('#imgProgress').firstElementChild.style.width = `${imgs.length ? 100 * done / imgs.length : 0}%`;
}
function renderImages() {
  const f = $('#imgFilter').value.trim().toLowerCase(), imgs = S.info.images;
  renderCount();
  const todo = $('#todoOnly').checked;   // the open image stays listed so the list does not jump while you work on it
  $('#imgList').innerHTML = imgs.filter(m => (!f || m.name.toLowerCase().includes(f)) && (!todo || !m.sets[S.set].done || m.name === S.cur)).map(m => {
    const st = m.sets[S.set];
    return `<li data-name="${esc(m.name)}" class="${m.name === S.cur ? 'cur' : ''}"><img loading="lazy" alt="" src="/api/thumb?${q({ name: m.name })}"><span class="nm" title="${esc(m.name)}">${nameParts(m.name)}</span><span class="n">${st.n || ''}</span><span class="ok">${st.done ? '✓' : ''}</span><button type="button" class="x" title="Remove this image from the project (moved to the removed folder)">✕</button></li>`;
  }).join('');
  const cur = $('#imgList li.cur'); if (cur) cur.scrollIntoView({ block: 'nearest' });
}
function renderClasses() {
  setTimeout(renderCurClass);
  $('#classFind').hidden = S.info.classes.length <= 9 && document.activeElement !== $('#classFind');
  $('#classList').innerHTML = S.info.classes.map((c, k) =>
    `<li data-id="${esc(c.id)}" class="${c.id === S.cls ? 'cur' : ''}"><input type="color" value="${esc(c.color)}" title="Colour"><input type="text" value="${esc(c.name)}" maxlength="40" spellcheck="false" readonly title="Double-click to rename">${k < 9 ? `<kbd>${k + 1}</kbd>` : ''}<button type="button" class="x" title="Remove this class (only when no object uses it)">✕</button></li>`).join('');
}
function renderObjs() {
  $('#objCount').textContent = S.objs.length || '';
  $('#objList').innerHTML = S.objs.map((o, k) => {
    const c = classOf(o.class_id);
    const meta = `${Number(o.time_s || 0).toFixed(1)}s · ${esc(o.clicks)} click${o.clicks === 1 ? '' : 's'}`;
    return `<li data-id="${esc(o.id)}" class="${o.id === S.sel ? 'sel' : ''}"><span class="dot" style="background:${esc(c.color)}"></span><span class="nm">${k + 1}. ${esc(c.name)}<span class="tool">${esc(o.tool)}</span></span><span class="meta">${meta}</span><button type="button" class="x" title="Delete">✕</button></li>`;
  }).join('');
  const m = S.ann && S.info.images.find(m => m.name === S.ann.image);
  if (m) {   // update this image's row only: rebuilding the whole list for every object is slow on large projects
    const st = m.sets[S.ann._set]; st.n = S.objs.length; st.done = !!S.ann.done;
    const li = [...$('#imgList').children].find(li => li.dataset.name === m.name);
    if (li) { li.querySelector('.n').textContent = st.n || ''; li.querySelector('.ok').textContent = st.done ? '✓' : ''; }
    renderCount();
  }
  $('#btnDone').textContent = S.ann && S.ann.done ? 'Done ✓ → next' : 'Done → next';
}

async function openImage(name) {
  await settleDraft();   // a half-drawn object is kept, not dropped
  await flushTime();
  // Until the new image has arrived there is no annotation: nothing can be saved, accepted or undone,
  // so the previous image's objects can never be written under the new name.
  S.ann = null; S.objs = []; S.hist = []; S.redo = [];
  S.draft = null; S.hover = null; S.sel = null; S.gt = null; canvases.clear(); pendingClicks.length = 0;
  S.cur = name;
  for (const li of $('#imgList').children) li.classList.toggle('cur', li.dataset.name === name);
  const set = S.set, img = new Image();
  const loaded = new Promise((ok, no) => { img.onload = ok; img.onerror = () => no(new Error(`cannot load ${name}`)); });
  img.src = '/api/image?' + q({ name });
  let ann;
  try { [ann] = await Promise.all([get('/api/ann?' + q({ set, name })), loaded]); }
  catch (e) { if (S.cur === name) { S.img = null; S.loadFailed = true; renderObjs(); updateUi(); draw(); } throw e; }
  S.loadFailed = false;
  if (S.cur !== name || S.set !== set) return;
  ann._set = set;
  const unsaved = pendingSaves.get(saveKey(set, name));   // changes not yet on the server win
  if (unsaved) { ann.objects = unsaved.objects; ann.done = unsaved.done; }
  S.img = img; S.ann = ann; S.objs = ann.objects; S.timeAcc = 0;
  const m = S.info.images.find(m => m.name === name);
  $('#gtWrap').style.display = m && m.gt ? '' : 'none';
  fit(); renderObjs(); updateUi();
  if ($('#showGt').checked) loadGt();
  if (S.info.assist) embed(name);
}
let gpuWatchShown = false, aiGen = 0;   // aiGen: answers asked for before a switch away from a failed GPU are dropped
function aiPost(url, body) {   // a SAM 2 call; on the GPU one that never comes back is a stuck driver, not a slow click
  const gen = aiGen;
  const p = post(url, body).then(r => { if (gen !== aiGen) throw Object.assign(new Error('answer from before the switch'), { stale: true }); return r; });
  if (S.info && String(S.info.device || '').startsWith('cuda')) {
    const t = setTimeout(async () => {
      let st; try { st = await get('/api/settings'); } catch (e) { return; }
      if (st.gpu_busy_s >= 15 && !gpuWatchShown && !dlg.open) {
        gpuWatchShown = true;
        gpuDialog(`The GPU has not answered for ${Math.round(st.gpu_busy_s)} s: its driver may have stopped responding.`, 'failed');
      }
    }, 20000);
    p.then(() => clearTimeout(t), () => clearTimeout(t));
  }
  return p;
}
async function embed(name) {
  S.embedding = true; updateStatus();
  try { await aiPost('/api/embed', { name }); } catch (e) { fail(e); }
  if (S.cur === name) { S.embedding = false; updateStatus(); }
  const imgs = S.info.images, k = imgs.findIndex(m => m.name === name);   // warm the next image while the user works
  if (S.cur === name && k >= 0 && k + 1 < imgs.length) aiPost('/api/embed', { name: imgs[k + 1].name }).catch(() => {});
}
async function loadGt() {
  const name = S.cur;
  if (!name) return;
  try {
    const r = await get('/api/gt?' + q({ name }));
    if (S.cur !== name) return;
    S.gt = r.classes.map(c => maskCanvas(rleDecode(c.rle), S.img.naturalWidth, S.img.naturalHeight, '#ffffff', 'outline'));
    draw();
  } catch (e) { fail(e); }
}

// ---------------------------------------------------------------- saving and time
/* Every change is sent at once. If the server cannot be reached the change is kept in the page and
   sent again every few seconds, and the header says so; a change the server refuses is reported and
   stays reported until dismissed. Leaving the page with unsent changes asks first. */
let saveChain = Promise.resolve();
const pendingSaves = new Map();   // "set\nimage" -> latest annotation not yet on the server
const pendingTime = new Map();    // "set\nimage" -> seconds not yet on the server
const refused = [];               // saves the server refused
let saveRetrying = false;         // the last attempt got no answer
const saveKey = (set, name) => `${set}\n${name}`;
function takeTime() { const t = S.timeAcc; S.timeAcc = 0; if (S.ann) S.ann.time_s += t; return t; }
function addTime(k, t) { if (t > 0) pendingTime.set(k, (pendingTime.get(k) || 0) + t); }
function save() {
  const a = S.ann;
  if (!a) return saveChain;
  const k = saveKey(a._set, a.image);
  addTime(k, takeTime());
  pendingSaves.set(k, {
    set: a._set, name: a.image, done: !!a.done,
    objects: S.objs.map(o => ({ id: o.id, class_id: o.class_id, tool: o.tool, model: o.model, time_s: o.time_s, clicks: o.clicks, rle: o.rle })),
  });
  return sendPending();
}
function flushTime() {
  const a = S.ann;
  if (!a || S.timeAcc < 0.2) return saveChain;
  addTime(saveKey(a._set, a.image), takeTime());
  return sendPending();
}
function sent(k, t) {   // t seconds of k reached the server; more may have been added meanwhile
  const left = (pendingTime.get(k) || 0) - t;
  if (left > 1e-6) pendingTime.set(k, left); else pendingTime.delete(k);
}
function sendPending() {
  saveChain = saveChain.then(async () => {
    for (const [k, body] of [...pendingSaves]) {
      const t = pendingTime.get(k) || 0;
      try {
        await post('/api/ann', { ...body, add_time_s: t });
        if (pendingSaves.get(k) === body) pendingSaves.delete(k);
        sent(k, t); saveRetrying = false;
      } catch (e) { if (!refusedSave(k, body, e)) { saveRetrying = true; break; } }
    }
    for (const [k, t] of [...pendingTime]) {
      if (pendingSaves.has(k)) continue;
      const [set, name] = k.split('\n');
      try { await post('/api/time', { set, name, seconds: t }); sent(k, t); } catch (e) { if (!refusedSave(k, null, e)) { saveRetrying = true; break; } }
    }
    showSaveState();
  });
  return saveChain;
}
/* true: the server answered and refused (retrying would not help); false: no answer, try again later */
function refusedSave(k, body, e) {
  if (!e.status || e.status >= 500) return false;
  if (body && pendingSaves.get(k) === body) pendingSaves.delete(k);
  if (!body) pendingTime.delete(k);
  refused.push(`${k.replace('\n', ' / ')}: ${e.message}`);
  console.error(e);
  return true;
}
function showSaveState() {
  const el = $('#saveState'), n = new Set([...pendingSaves.keys(), ...pendingTime.keys()]).size;
  if (refused.length) {
    el.hidden = false; el.className = 'savestate err';
    el.textContent = `Not saved: ${refused[refused.length - 1]}`;
    el.title = refused.join('\n') + '\n\nClick to dismiss.';
  } else if (pendingSaves.size && saveRetrying) {
    el.hidden = false; el.className = 'savestate warn';
    el.textContent = `${n} image${n === 1 ? '' : 's'} not saved yet, retrying…`;
    el.title = 'The server does not answer. Your changes are kept in this page and sent again every few seconds. Do not close the page.';
  } else el.hidden = true;
}
setInterval(() => {
  if (pendingSaves.size || pendingTime.size) sendPending();
  if (S.loadFailed && S.cur) { S.loadFailed = false; openImage(S.cur).catch(() => {}); }   // server back: show the image again
}, 3000);
const fmtClock = s => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
setInterval(() => {
  const now = performance.now(), dt = (now - S.lastTick) / 1000; S.lastTick = now;
  const active = S.cur && S.ann && !document.hidden && !$('#dlg').open && now - S.lastInput < IDLE_MS;
  if (active) S.timeAcc += Math.min(dt, 1);
  $('#timer').innerHTML = S.ann ? `<span class="${active ? 'on' : ''}" title="${active ? 'counting' : 'paused (no input, hidden tab or dialog open)'}">${active ? '●' : '❙❙'}</span><b>${fmtClock(S.ann.time_s + S.timeAcc)}</b><span class="lbl">this image</span>` : '';
}, 250);
setInterval(() => flushTime(), 5000);
for (const ev of ['mousemove', 'mousedown', 'keydown', 'wheel']) window.addEventListener(ev, () => { S.lastInput = performance.now(); }, { passive: true, capture: true });
window.addEventListener('beforeunload', e => {
  if (S.ann && S.timeAcc > 0.2) navigator.sendBeacon('/api/time', JSON.stringify({ set: S.ann._set, name: S.ann.image, seconds: takeTime() }));
  if (pendingSaves.size) { e.preventDefault(); e.returnValue = ''; }   // unsent labels: the browser asks before leaving
});

// ---------------------------------------------------------------- view
function resize() {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = Math.max(1, Math.round(r.width * dpr)); cv.height = Math.max(1, Math.round(r.height * dpr));
  render();   // at once: resizing a canvas clears it
  if (S.autoFit) fit();   // the image keeps filling the view until the user zooms or pans
}
function fit() {
  if (!S.img) return;
  const r = cv.getBoundingClientRect(), w = S.img.naturalWidth, h = S.img.naturalHeight;
  const s = Math.min((r.width - 16) / w, (r.height - 16) / h);
  S.view = { s, x: (r.width - w * s) / 2, y: (r.height - h * s) / 2 };
  S.autoFit = true;
  draw();
}
const toImg = (sx, sy) => [(sx - S.view.x) / S.view.s, (sy - S.view.y) / S.view.s];
const toScr = (x, y) => [x * S.view.s + S.view.x, y * S.view.s + S.view.y];
const inImage = (x, y) => S.img && x >= 0 && y >= 0 && x < S.img.naturalWidth && y < S.img.naturalHeight;
function zoomAt(sx, sy, factor) {
  const [ix, iy] = toImg(sx, sy), s = Math.min(64, Math.max(0.05, S.view.s * factor));
  S.view = { s, x: sx - ix * s, y: sy - iy * s };
  S.autoFit = false;
  draw();
}

let drawQueued = false;
function draw() {   // many events ask for a redraw; do one per frame
  if (drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => { drawQueued = false; render(); });
}
function render() {
  const dpr = window.devicePixelRatio || 1, v = S.view;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!S.img) return;
  const alpha = $('#opacity').value / 100, color = classOf(S.cls).color, d = S.draft;
  ctx.setTransform(dpr * v.s, 0, 0, dpr * v.s, dpr * v.x, dpr * v.y);
  ctx.imageSmoothingEnabled = v.s < 3;
  ctx.drawImage(S.img, 0, 0);
  ctx.globalAlpha = alpha;
  for (const o of S.objs) blit(objCanvas(o));
  if (d && d.mc) blit(d.mc);
  else if (d && d.canvas) ctx.drawImage(d.canvas, 0, 0);   // brush strokes: a full-size canvas
  if (!d && S.hover) { ctx.globalAlpha = alpha * 0.75; blit(S.hover); }
  ctx.globalAlpha = 1;
  if (S.gt && $('#showGt').checked) for (const g of S.gt) blit(g);

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);   // overlays in screen pixels: constant size at any zoom
  ctx.lineWidth = 1.5;
  const sel = S.objs.find(o => o.id === S.sel);
  if (sel && objCanvas(sel).bbox) {
    const [x0, y0, x1, y1] = objCanvas(sel).bbox, [a, b] = toScr(x0, y0), [c, e] = toScr(x1, y1);
    ctx.setLineDash([5, 4]); ctx.strokeStyle = '#fff'; ctx.strokeRect(a - 3, b - 3, c - a + 6, e - b + 6); ctx.setLineDash([]);
  }
  if (d && d.box) {
    const [a, b] = toScr(d.box[0], d.box[1]), [c, e] = toScr(d.box[2], d.box[3]);
    ctx.setLineDash([6, 4]); ctx.strokeStyle = color; ctx.strokeRect(a, b, c - a, e - b); ctx.setLineDash([]);
  }
  if (d && d.points) for (const [x, y, l] of d.points) {
    const [a, b] = toScr(x, y);
    ctx.beginPath(); ctx.arc(a, b, 7, 0, 6.3); ctx.fillStyle = l ? '#35d07f' : '#ff4d4f'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
  }
  for (const [x, y] of pendingClicks) {
    const [a, b] = toScr(x, y);
    ctx.beginPath(); ctx.arc(a, b, 6, 0, 6.3); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
  }
  if (d && d.tool === 'polygon') {
    ctx.beginPath();
    d.pts.forEach(([x, y], k) => { const [a, b] = toScr(x, y); k ? ctx.lineTo(a, b) : ctx.moveTo(a, b); });
    if (S.mouse) ctx.lineTo(S.mouse[0], S.mouse[1]);
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke();
    ctx.globalAlpha = 0.18; ctx.fillStyle = color; ctx.fill(); ctx.globalAlpha = 1;
    d.pts.forEach(([x, y], k) => {
      const [a, b] = toScr(x, y);
      ctx.beginPath(); ctx.arc(a, b, k ? 4.5 : 8, 0, 6.3); ctx.fillStyle = k ? '#fff' : color; ctx.fill(); ctx.strokeStyle = '#000'; ctx.lineWidth = 1; ctx.stroke();
    });
  }
  if (S.tool === 'brush' && S.mouse) {
    ctx.beginPath(); ctx.arc(S.mouse[0], S.mouse[1], Math.max(1, $('#brushSize').value / 2 * v.s), 0, 6.3);
    ctx.strokeStyle = '#000b'; ctx.lineWidth = 3; ctx.stroke();   // dark under white: visible on bright images and on the light theme
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1; ctx.stroke();
  }
}

// ---------------------------------------------------------------- tools
const HINTS = {
  click: 'Left click on the object. Right click removes a part. Tab: other candidate. Enter / Space: accept. Esc: cancel.',
  box: 'Drag a box around the object, then left / right click to refine. Enter / Space: accept.',
  polygon: 'Click along the outline. Right click or Backspace removes the last point. Enter or double-click closes.',
  brush: 'Paint with the left button, erase with the right. [ and ] change the size. Enter / Space: accept.',
  select: 'Click an object to select it (1–9 or / changes its class, Delete removes it). Drag to pan, wheel to zoom.',
};
async function setTool(t) {
  if (ASSIST.has(t) && S.info && !S.info.assist) return;
  S.aiTool = null;   // a tool picked by hand (Polygon included) is not replaced when AI assist comes back on
  if (S.draft && t !== 'select' && t !== S.draft.tool) await settleDraft();
  if (S.draft && t !== 'select' && t !== S.draft.tool) cancelDraft();
  S.tool = t; S.hover = null;
  updateUi(); draw();
}
/* Finish the object being drawn before leaving it: accept it when it is usable. */
async function settleDraft() {
  for (let i = 0; i < 200 && pendingClicks.length; i++) await new Promise(r => setTimeout(r, 50));   // one-click answers
  const d = S.draft;
  if (!d || !S.ann) return;
  S.drag = null;
  for (let i = 0; i < 100 && d.pending && S.draft === d; i++) await new Promise(r => setTimeout(r, 50));
  if (S.draft !== d) return;
  if (d.tool === 'polygon' && d.pts.length < 3) { cancelDraft(); return toast('Unfinished polygon (fewer than 3 points) discarded'); }
  accept();
}
function updateUi() {
  document.querySelectorAll('#tools [data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === S.tool));
  $('#brushWrap').classList.toggle('off', S.tool !== 'brush');
  $('#hint').textContent = S.tool === 'click' && $('#oneClick').checked ? 'One-click mode: every left click is an accepted object. Ctrl+Z undoes.' : HINTS[S.tool];
  $('#btnAccept').disabled = $('#btnCancel').disabled = !S.draft;
  cv.style.cursor = S.tool === 'select' ? 'default' : S.tool === 'brush' ? 'none' : 'crosshair';
  updateStatus();
}
function updateStatus() {
  if (!S.img) { $('#status').textContent = ''; return; }
  const parts = [`${S.img.naturalWidth}×${S.img.naturalHeight}`, `${Math.round(S.view.s * 100)}%`];
  if (S.embedding) parts.push('reading image…');
  else if (S.predMs != null && ASSIST.has(S.tool)) parts.push(`${S.predMs} ms`);
  if (S.draft && S.draft.score != null) parts.push(`confidence ${S.draft.score.toFixed(2)}`);
  $('#status').textContent = parts.join(' · ');
}
const uid = () => 'o' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
function newDraft(tool) {
  S.hover = null; S.sel = null;
  S.draft = { tool, t0: performance.now(), clicks: 0 };
  return S.draft;
}
function cancelDraft() { S.draft = null; S.drag = null; predSeq++; updateUi(); draw(); }

let predSeq = 0;
async function runPredict() {
  const d = S.draft, seq = ++predSeq, name = S.cur;
  d.pending = true;
  try {
    const r = await aiPost('/api/predict', { name, points: d.points, box: d.box, pick: d.pick, model: S.model });
    if (S.draft !== d || seq !== predSeq) return;
    d.pending = false; d.rle = r.rle; d.score = r.score; d.pick = d.points.length === 1 && !d.box ? r.pick : null; d.model = r.model;
    d.mc = maskCanvas(rleDecode(r.rle), r.rle.size[1], r.rle.size[0], classOf(S.cls).color);
    S.predMs = r.ms;
    if (d.auto) return accept();
    updateUi(); draw();
  } catch (e) { if (S.draft === d) { d.pending = false; d.auto = false; } fail(e); }
}
function addPoint(x, y, label) {
  let d = S.draft;
  if (!d) { d = newDraft('click'); d.points = []; d.box = null; }
  d.points.push([Math.round(x * 10) / 10, Math.round(y * 10) / 10, label]); d.clicks++; d.pick = null;
  draw(); runPredict();
}

/* One-click mode: each click is its own request and becomes an object when it returns,
   so clicking the next defect does not have to wait for the previous answer. */
const pendingClicks = [];
async function oneClick(x, y) {
  const ann = S.ann, cls = S.cls, t0 = performance.now(), mark = [x, y];
  if (!ann) return;
  S.hover = null; hoverNext = null; pendingClicks.push(mark); draw();
  try {
    const r = await aiPost('/api/predict', { name: ann.image, points: [[x, y, 1]], model: S.model });
    if (S.ann === ann) {
      if (r.rle.counts.length > 1) {
        addObj({ id: uid(), class_id: cls, tool: 'click', model: r.model, time_s: (performance.now() - t0) / 1000, clicks: 1, rle: r.rle });
        S.predMs = r.ms; save(); renderObjs();
      } else toast('Nothing found at that point');
    }
  } catch (e) { fail(e); }
  const k = pendingClicks.indexOf(mark); if (k >= 0) pendingClicks.splice(k, 1);
  updateUi(); draw();
}

let hoverBusy = false, hoverNext = null;
function requestHover(x, y) { hoverNext = [x, y]; if (!hoverBusy) pumpHover(); }
async function pumpHover() {
  hoverBusy = true;
  while (hoverNext) {
    const [x, y] = hoverNext, name = S.cur; hoverNext = null;
    try {
      // no close-up pass for a preview: it reads a new crop and would hold up real clicks on slow machines
      const r = await aiPost('/api/predict', { name, points: [[x, y, 1]], model: S.model, focus: false });
      if (S.cur === name && S.tool === 'click' && !S.draft && S.mouse && !hoverNext) {
        S.hover = maskCanvas(rleDecode(r.rle), r.rle.size[1], r.rle.size[0], classOf(S.cls).color); S.predMs = r.ms;
        updateStatus(); draw();
      }
    } catch (e) { /* hover is best effort */ }
  }
  hoverBusy = false;
}

function polygonMask(pts, w, h) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d'); g.beginPath();
  pts.forEach(([x, y], k) => k ? g.lineTo(x, y) : g.moveTo(x, y));
  g.closePath(); g.fillStyle = '#fff'; g.fill();
  return alphaMask(g, w, h);
}
function alphaMask(g, w, h) {
  const d = g.getImageData(0, 0, w, h).data, m = new Uint8Array(w * h);
  for (let i = 0; i < m.length; i++) m[i] = d[i * 4 + 3] >= 128 ? 1 : 0;
  return m;
}
function brushDraft() {
  let d = S.draft;
  if (!d) {
    d = newDraft('brush');
    d.canvas = document.createElement('canvas'); d.canvas.width = S.img.naturalWidth; d.canvas.height = S.img.naturalHeight;
    d.g = d.canvas.getContext('2d'); d.g.lineCap = d.g.lineJoin = 'round';
    updateUi();
  }
  return d;
}
function brushSeg(d, a, b, erase) {
  const g = d.g, size = +$('#brushSize').value;
  g.globalCompositeOperation = erase ? 'destination-out' : 'source-over';
  g.strokeStyle = g.fillStyle = classOf(S.cls).color; g.globalAlpha = erase ? 1 : 0.62; g.lineWidth = size;
  g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
}

function accept() {
  const d = S.draft;
  if (!d || !S.ann) return;
  const w = S.img.naturalWidth, h = S.img.naturalHeight;
  let rle;
  if (ASSIST.has(d.tool)) {
    if (d.pending) { d.auto = true; return; }
    if (!d.rle) return cancelDraft();
    rle = d.rle;
  } else if (d.tool === 'polygon') {
    if (d.pts.length < 3) return toast('A polygon needs at least 3 points');
    rle = rleEncode(polygonMask(d.pts, w, h), w, h);
  } else {
    rle = rleEncode(alphaMask(d.g, w, h), w, h);
  }
  if (rle.counts.length < 2) { toast('Nothing was marked'); return cancelDraft(); }
  addObj({ id: uid(), class_id: S.cls, tool: d.tool, model: ASSIST.has(d.tool) ? (d.model || S.model) : '', time_s: (performance.now() - d.t0) / 1000, clicks: d.clicks, rle });
  S.draft = null;
  save(); renderObjs(); updateUi(); draw();
}
/* Undo history of the open image: every change is an action that undo() reverses and redo() repeats. */
function record(a) { S.hist.push(a); S.redo = []; }
function addObj(o) { S.objs.push(o); record({ type: 'add', obj: o, index: S.objs.length - 1 }); }
function applyAction(a, reverse) {
  if (a.type === 'add' || a.type === 'del') {
    if ((a.type === 'add') !== reverse) S.objs.splice(Math.min(a.index, S.objs.length), 0, a.obj);
    else {
      const k = S.objs.findIndex(o => o.id === a.obj.id);
      if (k >= 0) S.objs.splice(k, 1);
      canvases.delete(a.obj.id); if (S.sel === a.obj.id) S.sel = null;
    }
  } else if (a.type === 'cls') {
    const o = S.objs.find(o => o.id === a.id);
    if (o) { o.class_id = reverse ? a.from : a.to; canvases.delete(o.id); }
  } else if (a.type === 'clear') {
    if (reverse) S.objs.unshift(...a.objs); else { S.objs.length = 0; canvases.clear(); S.sel = null; }
  }
}
function removeObj(id) {
  if (!S.ann) return;
  const k = S.objs.findIndex(o => o.id === id);
  if (k < 0) return;
  const a = { type: 'del', obj: S.objs[k], index: k };
  applyAction(a, false); record(a);
  save(); renderObjs(); draw();
}
function undo() {
  const d = S.draft;
  if (d && d.points && d.points.length > 1) { d.points.pop(); d.pick = null; draw(); return runPredict(); }
  if (d && d.tool === 'polygon' && d.pts.length > 1) { d.pts.pop(); return draw(); }
  if (d) return cancelDraft();
  if (!S.ann || !S.hist.length) return;
  const a = S.hist.pop(); applyAction(a, true); S.redo.push(a);
  save(); renderObjs(); draw();
}
function redo() {
  if (S.draft || !S.ann || !S.redo.length) return;
  const a = S.redo.pop(); applyAction(a, false); S.hist.push(a);
  save(); renderObjs(); draw();
}
function setClass(id) {
  S.cls = id;
  const o = S.ann && S.objs.find(o => o.id === S.sel);
  if (o && o.class_id !== id) { const a = { type: 'cls', id: o.id, from: o.class_id, to: id }; applyAction(a, false); record(a); save(); renderObjs(); }
  const d = S.draft;
  if (d && d.rle) d.mc = maskCanvas(rleDecode(d.rle), S.img.naturalWidth, S.img.naturalHeight, classOf(id).color);
  S.hover = null;
  // mark the row without rebuilding the list: a rebuild would swallow the double-click that renames
  for (const li of $('#classList').children) li.classList.toggle('cur', +li.dataset.id === id);
  const cur = $('#classList li.cur'); if (cur) cur.scrollIntoView({ block: 'nearest' });
  renderCurClass();
  draw();
}
function renderCurClass() {
  const b = $('#curClass'), c = S.info && classOf(S.cls);
  if (!c) return;
  b.style.setProperty('--cc', c.color); b.querySelector('span').textContent = c.name;
}
function objectAt(x, y) {
  const w = S.img.naturalWidth, xi = Math.floor(x), yi = Math.floor(y);
  for (let k = S.objs.length - 1; k >= 0; k--) {
    const e = objCanvas(S.objs[k]);
    if (!e.bbox) continue;
    const [x0, y0, x1, y1] = e.bbox;
    if (xi < x0 || yi < y0 || xi >= x1 || yi >= y1) continue;
    if (!e.mask) {   // only the box, not a full-image copy per object
      const m = rleDecode(S.objs[k].rle), bw = x1 - x0;
      e.mask = new Uint8Array(bw * (y1 - y0));
      for (let y = y0; y < y1; y++) e.mask.set(m.subarray(y * w + x0, y * w + x1), (y - y0) * bw);
    }
    if (e.mask[(yi - y0) * (x1 - x0) + (xi - x0)]) return S.objs[k];
  }
  return null;
}
async function go(step) {
  const imgs = S.info.images, k = imgs.findIndex(m => m.name === S.cur);
  if (k < 0) return;
  const n = imgs[Math.min(imgs.length - 1, Math.max(0, k + step))];
  if (n.name !== S.cur) await openImage(n.name).catch(fail);
}
let doneBusy = false;
async function doneNext() {
  if (!S.ann || doneBusy) return;
  doneBusy = true;
  try {
    await settleDraft();
    if (!S.ann) return;
    S.ann.done = true; save(); renderObjs();
    const imgs = S.info.images, k = imgs.findIndex(m => m.name === S.ann.image);
    const next = imgs.slice(k + 1).find(m => !m.sets[S.set].done) || imgs.find(m => !m.sets[S.set].done);
    if (next) await openImage(next.name).catch(fail); else toast(`Every image in “${S.set}” is done`);
  } finally { doneBusy = false; }
}

// ---------------------------------------------------------------- mouse
const mpos = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('mousedown', e => {
  if (!S.img || !S.ann) return;
  const [sx, sy] = mpos(e), [x, y] = toImg(sx, sy), left = e.button === 0, right = e.button === 2;
  if (e.button === 1 || (S.tool === 'select' && left)) {
    e.preventDefault();
    S.drag = { kind: 'pan', sx, sy, vx: S.view.x, vy: S.view.y, moved: false };
    return;
  }
  if (S.tool === 'click') {
    if (!inImage(x, y)) return;
    if (left && $('#oneClick').checked && !e.shiftKey) {
      if (S.draft) cancelDraft();
      oneClick(Math.round(x * 10) / 10, Math.round(y * 10) / 10);
    } else if (left) addPoint(x, y, e.shiftKey ? 0 : 1);
    else if (right && S.draft) addPoint(x, y, 0);
  } else if (S.tool === 'box') {
    if (S.draft && S.draft.rle) { if (inImage(x, y)) addPoint(x, y, left && !e.shiftKey ? 1 : 0); }
    else if (left) { const d = newDraft('box'); d.points = []; d.box = [x, y, x, y]; d.clicks = 1; S.drag = { kind: 'box', x, y }; updateUi(); }
  } else if (S.tool === 'polygon') {
    if (right) return undo();
    if (!left) return;
    let d = S.draft;
    if (!d) { d = newDraft('polygon'); d.pts = []; updateUi(); }
    if (d.pts.length >= 3) {   // a click near the first point closes the outline; on a small object "near" shrinks with it,
      const [a, b] = toScr(...d.pts[0]);   // so the points of a tiny outline are not swallowed by the close radius
      const span = Math.max(...d.pts.map(p => { const [u, v] = toScr(...p); return Math.hypot(u - a, v - b); }));
      if (Math.hypot(a - sx, b - sy) < Math.min(12, span / 3)) return accept();
    }
    const last = d.pts[d.pts.length - 1];
    if (!last || Math.hypot(last[0] - x, last[1] - y) * S.view.s > 2) { d.pts.push([x, y]); d.clicks++; }
    draw();
  } else if (S.tool === 'brush' && (left || right)) {
    const d = brushDraft(); d.clicks++;
    S.drag = { kind: 'brush', last: [x, y], erase: right || e.altKey };
    brushSeg(d, [x, y], [x + 0.01, y + 0.01], S.drag.erase); draw();
  }
});
window.addEventListener('mousemove', e => {
  if (!S.img) return;
  const [sx, sy] = mpos(e), [x, y] = toImg(sx, sy), g = S.drag, over = e.target === cv;
  S.mouse = over || g ? [sx, sy] : null;
  if (g && g.kind === 'pan') {
    if (Math.hypot(sx - g.sx, sy - g.sy) > 3) g.moved = true;
    if (g.moved) { S.view.x = g.vx + sx - g.sx; S.view.y = g.vy + sy - g.sy; S.autoFit = false; }
  } else if (g && g.kind === 'box') {
    S.draft.box = [Math.min(g.x, x), Math.min(g.y, y), Math.max(g.x, x), Math.max(g.y, y)];
  } else if (g && g.kind === 'brush') {
    brushSeg(S.draft, g.last, [x, y], g.erase); g.last = [x, y];
  } else if (over && S.tool === 'click' && !S.draft && S.info.assist && S.info.device !== 'cpu' && S.ann && e.buttons === 0) {
    if (inImage(x, y)) requestHover(Math.round(x), Math.round(y)); else if (S.hover) S.hover = null;
  }
  if (!over && S.hover) { S.hover = null; hoverNext = null; }
  draw();
});
window.addEventListener('mouseup', e => {
  const g = S.drag; S.drag = null;
  if (!g) return;
  if (g.kind === 'pan' && !g.moved && S.tool === 'select' && e.button === 0) {
    const [x, y] = toImg(...mpos(e)), o = inImage(x, y) ? objectAt(x, y) : null;
    S.sel = o ? o.id : null; renderObjs(); draw();
  } else if (g.kind === 'box') {
    const b = S.draft.box, w = S.img.naturalWidth, h = S.img.naturalHeight;
    S.draft.box = [Math.max(0, b[0]), Math.max(0, b[1]), Math.min(w, b[2]), Math.min(h, b[3])].map(v => Math.round(v * 10) / 10);
    if ((b[2] - b[0]) * S.view.s < 4 || (b[3] - b[1]) * S.view.s < 4) return cancelDraft();
    runPredict();
  }
});
cv.addEventListener('mouseleave', () => { if (!S.drag) { S.mouse = null; S.hover = null; hoverNext = null; draw(); } });
cv.addEventListener('dblclick', e => { if (S.tool === 'polygon' && S.draft) { e.preventDefault(); accept(); } });
cv.addEventListener('wheel', e => { e.preventDefault(); const [sx, sy] = mpos(e); zoomAt(sx, sy, e.deltaY < 0 ? 1.2 : 1 / 1.2); updateStatus(); }, { passive: false });

// ---------------------------------------------------------------- keyboard
// a drop-down keeps the keyboard after a choice; give it back so shortcuts work straight away
for (const id of ['#setSel', '#modelSel']) $(id).addEventListener('change', e => e.target.blur());
window.addEventListener('keydown', e => {
  if ($('#dlg').open || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName) && e.target.type !== 'checkbox' && e.target.type !== 'range') return;
  const k = e.key.toLowerCase(), mod = e.ctrlKey || e.metaKey;
  if (e.target.type === 'range' && k.startsWith('arrow')) return;   // a focused slider keeps its arrow keys; they do not also change the image
  const done = () => { e.preventDefault(); };
  if (e.repeat && ['f', 'delete', 'enter', ' ', 'q', 'tab'].includes(k)) return done();
  if (mod && k === 'z') { done(); return e.shiftKey ? redo() : undo(); }
  if (mod && k === 'y') { done(); return redo(); }
  if (mod || e.altKey) return;
  if (k === 'enter' || k === ' ') { done(); return accept(); }
  if (k === 'escape') { done(); if (S.draft) cancelDraft(); else { S.sel = null; renderObjs(); draw(); } return; }
  if (k === 'tab') {
    done();
    const d = S.draft;
    if (d && d.points && d.points.length === 1 && !d.box && d.pick != null) { d.pick = (d.pick + 1) % 3; runPredict(); }
    return;
  }
  if (k === 'backspace') { done(); return S.draft ? undo() : null; }
  if (k === 'delete') { done(); return S.sel ? removeObj(S.sel) : null; }
  if (k >= '1' && k <= '9') { const c = S.info.classes[+k - 1]; if (c) setClass(c.id); return; }
  const tools = { c: 'click', b: 'box', p: 'polygon', r: 'brush', v: 'select' };
  if (tools[k]) return setTool(tools[k]);
  if (k === 'q') { if (S.info.assist) { $('#oneClick').checked = !$('#oneClick').checked; setTool('click'); } return; }
  if (k === 'g') { $('#showGt').checked = !$('#showGt').checked; return $('#showGt').dispatchEvent(new Event('change')); }
  if (k === '[' || k === ']') { const b = $('#brushSize'); b.value = Math.max(1, Math.min(60, +b.value + (k === ']' ? 2 : -2))); $('#brushVal').textContent = b.value; return draw(); }
  if (k === '0') return fit();
  if (k === 'l') return toggleLeft();
  if (k === 'a' || k === 'arrowleft') return go(-1);
  if (k === 'd' || k === 'arrowright') return go(1);
  if (k === 'f' && e.shiftKey) return S.ann ? setDone(S.ann.image, !S.ann.done).catch(fail) : null;
  if (k === 'f') return doneNext().catch(fail);
  if (k === '?') return helpDialog();
  if (k === '/') { done(); return openClassFind(); }
});

// ---------------------------------------------------------------- find a class by typing (for long class lists)
// Best match: the id typed exactly, then the name typed exactly, then names starting with it, then containing it.
function classMatches(text) {
  const t = text.trim().toLowerCase();
  if (!t) return S.info.classes;
  const rank = c => { const n = c.name.toLowerCase();
    return String(c.id) === t ? 0 : n === t ? 1 : n.startsWith(t) ? 2 : n.includes(t) ? 3 : 9; };
  return S.info.classes.map(c => [rank(c), c]).filter(([r]) => r < 9).sort((a, b) => a[0] - b[0]).map(([, c]) => c);
}
function filterClasses() {
  const t = $('#classFind').value, hits = classMatches(t), ids = new Set(hits.map(c => c.id));
  for (const li of $('#classList').children) {
    li.classList.toggle('nomatch', !ids.has(+li.dataset.id));
    li.classList.toggle('best', !!t.trim() && hits.length > 0 && +li.dataset.id === hits[0].id);
  }
  const best = $('#classList li.best'); if (best) best.scrollIntoView({ block: 'nearest' });
}
function closeClassFind() {
  const f = $('#classFind'); f.value = ''; filterClasses(); f.blur();
  f.hidden = S.info.classes.length <= 9;
}
function openClassFind() {
  const f = $('#classFind'); f.hidden = false; f.focus(); f.select(); filterClasses();
}
$('#classFind').addEventListener('input', filterClasses);
$('#classFind').addEventListener('keydown', e => {
  if (e.key === 'Escape') { e.preventDefault(); return closeClassFind(); }
  if (e.key === 'Enter') {
    e.preventDefault();
    const hit = classMatches($('#classFind').value)[0];
    if (!hit) return toast(`No class matches “${$('#classFind').value}”.`, true);
    closeClassFind(); setClass(hit.id);
  }
});
$('#classFind').addEventListener('blur', () => setTimeout(() => { if (document.activeElement !== $('#classFind') && $('#classFind').value) closeClassFind(); }, 150));

// ---------------------------------------------------------------- wiring
$('#tools').addEventListener('click', e => { const t = e.target.closest('[data-tool]'); if (t) setTool(t.dataset.tool); });
$('#oneClick').addEventListener('change', () => { setTool('click'); cv.focus(); });
$('#brushSize').addEventListener('input', e => { $('#brushVal').textContent = e.target.value; });
$('#opacity').addEventListener('input', draw);
$('#showGt').addEventListener('change', () => { if ($('#showGt').checked && !S.gt) loadGt(); else draw(); });
$('#btnAccept').onclick = accept; $('#btnCancel').onclick = cancelDraft; $('#btnFit').onclick = fit;
$('#btnPrev').onclick = () => go(-1); $('#btnNext').onclick = () => go(1); $('#btnDone').onclick = () => doneNext().catch(fail);
$('#btnUndo').onclick = undo; $('#btnRedo').onclick = redo;
$('#btnClear').onclick = () => {
  if (!S.ann || !S.objs.length) return;
  const a = { type: 'clear', objs: S.objs.slice() };
  applyAction(a, false); record(a); save(); renderObjs(); draw();
  toast(`Deleted ${a.objs.length} object${a.objs.length === 1 ? '' : 's'}. Ctrl+Z brings them back.`);
};
$('#saveState').onclick = () => { refused.length = 0; showSaveState(); };
$('#imgFilter').addEventListener('input', renderImages);
$('#todoOnly').addEventListener('change', renderImages);
$('#imgList').addEventListener('click', e => {
  const li = e.target.closest('li'); if (!li) return;
  if (e.target.classList.contains('x')) return removeThing('image', li.dataset.name,
    `Remove “${li.dataset.name}” from the project?\n\nThe image, its labels in every set and its reference mask are moved to the project's “removed” folder, not deleted.`);
  if (e.target.classList.contains('ok') && e.target.textContent) return setDone(li.dataset.name, false).catch(fail);
  openImage(li.dataset.name).catch(fail);
});
/* Mark an image done or not done in the current set. A done image with no object is exported as a
   clean example, so a stray F must be easy to take back. */
async function setDone(name, done) {
  if (S.ann && S.ann.image === name) { S.ann.done = done; save(); renderObjs(); }
  else {
    await saveChain;
    const a = await get('/api/ann?' + q({ set: S.set, name }));
    await post('/api/ann', { set: S.set, name, done, add_time_s: 0,
      objects: a.objects.map(o => ({ id: o.id, class_id: o.class_id, tool: o.tool, model: o.model, time_s: o.time_s, clicks: o.clicks, rle: o.rle })) });
    const m = S.info.images.find(m => m.name === name);
    if (m) m.sets[S.set].done = done;
    renderImages();
  }
  toast(done ? `“${name}” marked done` : `“${name}” is no longer marked done`);
}
/* Removing moves things to <project>/removed/ on the server; nothing is deleted. */
async function removeThing(kind, name, question) {
  if (!confirm(question)) return;
  try {
    await settleDraft(); await flushTime(); await saveChain;
    const gone = k => (kind === 'image' && k.endsWith(`\n${name}`)) || (kind === 'set' && k.startsWith(`${name}\n`));
    const open = S.ann && ((kind === 'image' && S.ann.image === name) || (kind === 'set' && S.ann._set === name));
    if (open) { S.ann = null; S.objs = []; S.timeAcc = 0; }   // no edits to it while it is being removed
    try { await post('/api/remove', { kind, name }); }
    catch (e) { if (open && S.cur) await openImage(S.cur).catch(() => {}); throw e; }
    for (const m of [pendingSaves, pendingTime]) for (const k of [...m.keys()]) if (gone(k)) m.delete(k);
    if (kind === 'class') {   // undo must not bring back an object of a class that no longer exists
      const id = +name, uses = a => (a.obj && a.obj.class_id === id) || a.from === id || a.to === id || (a.objs && a.objs.some(o => o.class_id === id));
      S.hist = S.hist.filter(a => !uses(a)); S.redo = S.redo.filter(a => !uses(a));
    }
    showSaveState();
    await loadProject(true);
    if (!S.ann && S.cur && S.info.images.some(m => m.name === S.cur)) await openImage(S.cur);
    toast(kind === 'class' ? `Removed class ${name}` : `Removed ${kind} “${name}” (kept in the project's “removed” folder)`);
  } catch (e) { fail(e); }
}
$('#objList').addEventListener('click', e => {
  const li = e.target.closest('li'); if (!li) return;
  if (e.target.classList.contains('x')) return removeObj(li.dataset.id);
  S.sel = S.sel === li.dataset.id ? null : li.dataset.id; renderObjs(); draw();
});
$('#classList').addEventListener('click', e => {
  const li = e.target.closest('li');
  if (li && e.target.classList.contains('x')) {
    const c = classOf(+li.dataset.id);
    return removeThing('class', String(c.id), `Remove class “${c.name}” (id ${c.id})?\n\nOnly a class that no object in any set uses can be removed.`);
  }
  if (li && e.target.type !== 'color' && !(e.target.type === 'text' && !e.target.readOnly)) setClass(+li.dataset.id);
});
$('#classList').addEventListener('dblclick', e => { if (e.target.type === 'text') { e.target.readOnly = false; e.target.select(); } });
$('#classList').addEventListener('focusout', e => { if (e.target.type === 'text') e.target.readOnly = true; });
$('#classList').addEventListener('keydown', e => { if (e.target.type === 'text' && (e.key === 'Enter' || e.key === 'Escape')) e.target.blur(); });
$('#classList').addEventListener('change', async e => {
  const li = e.target.closest('li'); if (!li) return;
  const c = S.info.classes.find(c => c.id === +li.dataset.id);
  if (e.target.type === 'color') c.color = e.target.value; else c.name = e.target.value.trim() || c.name;
  try { S.info.classes = (await post('/api/classes', { classes: S.info.classes })).classes; canvases.clear(); renderClasses(); renderObjs(); draw(); } catch (err) { fail(err); }
});
$('#addClass').onclick = async () => {
  if (S.addingClass) return;   // a second click before the answer would add the same id again
  S.addingClass = true;
  const cs = S.info.classes, used = new Set(cs.map(c => c.id));
  let id = Math.max(0, ...used) + 1;
  if (id > 255) { id = 1; while (used.has(id)) id++; }   // ids stop at 255: reuse the lowest free one
  try { S.info.classes = (await post('/api/classes', { classes: [...cs, { id, name: `class ${id}`, color: '' }] })).classes; renderClasses(); setClass(id);
    const name = $(`#classList li[data-id="${id}"] input[type=text]`);  // start typing the new name straight away
    if (name) { name.readOnly = false; name.focus(); name.select(); } } catch (e) { fail(e); } finally { S.addingClass = false; }
};
$('#setSel').addEventListener('change', async e => {
  const set = e.target.value;
  await settleDraft(); await flushTime();
  S.set = set; localStorage.slSet = S.set;
  renderImages(); if (S.cur) openImage(S.cur).catch(fail);
  const n = S.info.images.filter(m => m.sets[S.set].done).length;
  toast(`Set “${S.set}”: ${n}/${S.info.images.length} images done. Each set keeps its own labels; the other sets are unchanged.`);
});
$('#delSet').onclick = () => removeThing('set', S.set, `Remove the annotation set “${S.set}”?\n\nIts labels are moved to the project's “removed” folder, not deleted.`);
$('#delModel').onclick = () => removeThing('model', S.model, `Remove the fine-tuned model “${S.model}”?\n\nIt is moved to the project's “removed” folder, not deleted.`);
$('#addSet').onclick = async () => {
  const name = prompt('Name of the new annotation set (a separate labelling pass over the same images):');
  if (!name) return;
  try { await post('/api/sets', { name: name.trim() }); S.set = name.trim(); localStorage.slSet = S.set; await loadProject(true); if (S.cur) await openImage(S.cur); } catch (e) { fail(e); }
};
$('#modelSel').addEventListener('change', async e => {
  try { S.model = (await post('/api/model', { name: e.target.value })).model; S.hover = null; $('#delModel').disabled = S.model === 'zero-shot'; if (S.draft && S.draft.points) runPredict(); toast(`Model: ${S.model}`); } catch (err) { fail(err); }
});
function toggleLeft(force) {
  const hide = force != null ? force : !document.body.classList.contains('noleft');
  document.body.classList.toggle('noleft', hide); $('#showLeft').hidden = !hide; localStorage.slNoLeft = hide ? '1' : '';
  resize(); fit();
}
$('#hideLeft').onclick = () => toggleLeft(true); $('#showLeft').onclick = () => toggleLeft(false);
if (localStorage.slNoLeft) toggleLeft(true);
window.addEventListener('resize', resize);
new ResizeObserver(resize).observe($('#canvasWrap'));

// drag and drop / file picker upload
async function upload(files) {
  const list = [...files].filter(f => /\.(png|jpe?g|bmp|tiff?)$/i.test(f.name));
  if (!list.length) return toast('No supported image files (png, jpg, bmp, tif)', true);
  let n = 0;
  const renamed = [], failed = [];
  for (const [k, f] of list.entries()) {
    toast(`Adding image ${k + 1} of ${list.length}: ${f.name}`);   // what is happening now, not what has finished
    try {
      const r = await fetch('/api/upload?' + q({ name: f.name }), { method: 'POST', body: f });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error);
      n++;
      if (d.name !== f.name) renamed.push(`${f.name} → ${d.name}`);
    } catch (e) { failed.push(`${f.name}: ${e.message}`); }
  }
  await loadProject(!!S.cur);
  if (!renamed.length && !failed.length) return toast(`Added ${n} image${n === 1 ? '' : 's'}`);
  // say what changed: names keep only A-Z a-z 0-9 _ . - (many training tools cannot open other paths), and must be unique
  openDialog(`<h2>Added ${n} of ${list.length} image${list.length === 1 ? '' : 's'}</h2>` +
    (renamed.length ? `<h3>Saved under a different name</h3><p class="note">File names keep only letters A–Z, digits and <code>_ . -</code>, because many training tools cannot open other paths; a name that is already taken gets <code>_2</code>, <code>_3</code>…</p><div class="path">${renamed.map(esc).join('<br>')}</div>` : '') +
    (failed.length ? `<h3>Not added</h3><div class="path">${failed.map(esc).join('<br>')}</div>` : '') +
    `<div class="actions">${closeBtn}</div>`);
}
$('#fileInput').addEventListener('change', e => { upload(e.target.files).catch(fail); e.target.value = ''; });
window.addEventListener('dragover', e => { e.preventDefault(); document.body.classList.add('drag'); });
window.addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('drag'); });
window.addEventListener('drop', e => { e.preventDefault(); document.body.classList.remove('drag'); if (e.dataTransfer.files.length) upload(e.dataTransfer.files).catch(fail); });

// ---------------------------------------------------------------- dialogs
const dlg = $('#dlg'), body = $('#dlgBody');
function openDialog(html) { flushTime(); body.innerHTML = html; if (!dlg.open) dlg.showModal(); }
// Watch the open attribute rather than the 'close' event: Chromium does not fire 'close' when a
// popover (a message shown above the dialog) is open at that moment.
new MutationObserver(() => { if (!dlg.open) S.lastInput = performance.now(); liftToast(); }).observe(dlg, { attributes: true, attributeFilter: ['open'] });
new ResizeObserver(placeToast).observe(dlg);
addEventListener('resize', placeToast);
dlg.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });
dlg.addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.tagName === 'INPUT') e.preventDefault(); });   // Enter in a field must not close the dialog
const closeBtn = '<button value="close">Close</button>';
const num = (v, d = 1) => v == null ? '–' : v.toFixed(d);
const dur = s => {
  if (s == null) return '–';
  if (s < 59.95) return `${s.toFixed(1)}s`;
  const r = Math.round(s);  // round first, so 239.6 s reads 4m 0s, not 3m 60s
  return `${Math.floor(r / 60)}m ${r % 60}s`;
};

// a fine-tuned model has an easier job on the images it was trained on: say so next to the comparison
function seenNote(c) {
  const part = (n, set) => n ? `${n} of the ${c.images} image${c.images === 1 ? '' : 's'} in “${esc(set)}”` : '';
  const parts = [part(c.seen_a, c.a), part(c.seen_b, c.b)].filter(Boolean);
  return parts.length ? `<p class="note warn">${parts.join(' and ')} ${parts.length === 1 && (c.seen_a + c.seen_b) === 1 ? 'was' : 'were'} labelled with a model fine-tuned on that same image, which flatters the model. Images it has not seen are the fairer test.</p>` : '';
}
function helpDialog() {
  const keys = [['C', 'Click tool (SAM 2)'], ['B', 'Box tool (SAM 2)'], ['P', 'Polygon tool'], ['R', 'Brush tool'], ['V', 'Select / pan'], ['Q', 'One-click mode'],
    ['Enter / Space', 'Accept object'], ['Esc', 'Cancel object'], ['Tab', 'Next candidate (1 click)'], ['Ctrl+Z / Ctrl+Y', 'Undo / redo'],
    ['1 – 9', 'Choose class'], ['/', 'Find a class by name or id (for more than 9)'], ['Delete', 'Delete selected object'], ['A / D', 'Previous / next image'], ['F', 'Done → next image'], ['Shift+F', 'Mark done / not done (or click the ✓ in the list)'],
    ['Wheel', 'Zoom'], ['Middle drag', 'Pan'], ['0', 'Fit to window'], ['L', 'Hide / show image list'], ['[ / ]', 'Brush size'], ['G', 'Reference outlines'], ['Right click', 'Remove from object / erase']];
  openDialog(`<h2>Shortcuts</h2><div class="keys">${keys.map(([k, t]) => `<kbd>${k}</kbd><span>${t}</span>`).join('')}</div>
    <div class="themerow"><span class="muted">Theme</span>${['dark', 'light'].map(t => `<button type="button" data-theme-set="${t}"${(localStorage.slTheme || 'dark') === t ? ' class="on"' : ''}>${t[0].toUpperCase() + t.slice(1)}</button>`).join('')}</div>
    <p class="note">The clock (top right) counts only while you are working on the image: it pauses after ${IDLE_MS / 1000} s without input, when the tab is hidden and while a dialog is open.</p>
    <p class="note">Full instructions: ${extLink(S.info.homepage + '#readme', 'README on GitHub')} · ${extLink(S.info.homepage + '/issues', 'Report a problem')} · <a href="#" id="helpAbout">About SemiLabel</a></p>
    <div class="actions">${closeBtn}</div>`);
  $('#helpAbout').onclick = e => { e.preventDefault(); aboutDialog(); };
  body.querySelector('.actions button').focus();   // not the first theme button: Enter closes, as before
  for (const b of body.querySelectorAll('[data-theme-set]')) b.onclick = () => {
    const t = b.dataset.themeSet; localStorage.slTheme = t === 'light' ? 'light' : '';
    if (t === 'light') document.documentElement.dataset.theme = 'light'; else delete document.documentElement.dataset.theme;
    for (const o of body.querySelectorAll('[data-theme-set]')) o.classList.toggle('on', o === b);
    draw();
  };
}

const extLink = (href, text, cls = '') => `<a href="${esc(href)}" target="_blank" rel="noopener noreferrer"${cls ? ` class="${cls}"` : ''}>${text}</a>`;
async function aboutDialog() {
  let a; try { a = await get('/api/about'); } catch (e) { return fail(e); }
  const s = a.system;
  const ai = s.device ? `${s.checkpoint} on ${s.device}` : { off: 'off (AI assist is switched off)', loading: 'loading', error: 'failed to load' }[s.ai] || s.ai || 'off';
  const details = [['SemiLabel', s.semilabel], ['Python', s.python], ['PyTorch', s.torch || 'not installed'], ['SAM 2', s.sam2 || 'not installed'],
    ['SAM 2 in use', ai], ['System', s.os]].map(([k, v]) => `${k}: ${v}`).join('\n');
  openDialog(`<div class="about-head"><span class="logo"></span><div><h2>Semi<b>Label</b> <span class="ver">${esc(a.version)}</span></h2>
      <p class="note">Label a few images by hand, fine-tune SAM 2 on them, then label the rest with one click, and export them in the format your model trains on.</p></div></div>
    <div class="about-links">${extLink(a.links.docs, 'How to use (README)', 'btn primary')}${extLink(a.links.issues, 'Report a problem', 'btn')}${extLink(a.links.source, 'Source code', 'btn')}</div>
    <h3>Licence</h3>
    <p><b>${esc(a.license)} License</b> · ${esc(a.copyright)}</p>
    <p class="note">You may use, change and share SemiLabel, also commercially, as long as the copyright notice and the licence text stay with it. It comes without any warranty. ${extLink(a.links.license, 'Full licence text')}</p>
    <h3>Built on</h3>
    <ul class="about-list"><li>${extLink('https://github.com/facebookresearch/sam2', 'SAM 2')} by Meta (Apache-2.0). The checkpoints, also Apache-2.0, are downloaded separately.</li>
      <li>PyTorch, NumPy, SciPy, scikit-image and Pillow.</li></ul>
    <h3>Data in this project</h3>
    ${a.attribution ? `<p class="note">From <code>ATTRIBUTION.md</code> in the project folder. It is copied into every export, so the data's terms stay with it.</p><pre class="guide">${esc(a.attribution)}</pre>`
      : `<p class="note">This project folder has no <code>ATTRIBUTION.md</code>. If your images come from a public dataset, write its citation and licence in that file: it will show here and be copied into every export.</p>`}
    <h3>For a bug report</h3>
    <pre class="guide" id="aboutSys">${esc(details)}</pre>
    <div class="actions"><button type="button" id="aboutCopy">Copy details</button>${closeBtn}</div>`);
  $('#aboutCopy').onclick = async () => {
    try { await navigator.clipboard.writeText(details); $('#aboutCopy').textContent = 'Copied ✓'; }
    catch { getSelection().selectAllChildren($('#aboutSys')); $('#aboutCopy').textContent = 'Selected: press Ctrl+C'; toast('The browser does not allow copying here: press Ctrl+C to copy the selected details'); }
  };
}

async function statsDialog(a, b) {
  await flushTime(); await saveChain;
  let st; try { st = await get('/api/stats?' + q({ a: a || '', b: b || '' })); } catch (e) { return fail(e); }
  const sets = S.info.sets, c = st.compare;
  const opt = sel => sets.map(s => `<option ${s === sel ? 'selected' : ''}>${esc(s)}</option>`).join('');
  let cmp = '<p class="note">Add a second annotation set to compare two ways of labelling the same images.</p>';
  if (c) {
    const A = c.stats_a, B = c.stats_b, mx = Math.max(A.s_per_image || 0, B.s_per_image || 0, 1e-9);
    const head = !c.images ? `<p class="note">Label the same images in “${esc(c.a)}” and in “${esc(c.b)}” to get a like-for-like comparison. None in common so far.</p>` : c.speedup ? `<div class="headline">${c.speedup >= 1 ? c.speedup.toFixed(1) : (1 / c.speedup).toFixed(1)}× <small>${c.speedup >= 1 ? `less time with “${esc(c.b)}” than with “${esc(c.a)}”` : `more time with “${esc(c.b)}” than with “${esc(c.a)}”`}, on the ${c.images} image${c.images === 1 ? '' : 's'} labelled in both sets</small></div>`
      : `<p class="note">Label the same images in both sets to get a like-for-like comparison (${c.images} in common so far).</p>`;
    const bar = (lbl, v, cls) => `<div class="bar"><span class="lbl">${esc(lbl)}</span><div class="track"><div class="fill ${cls}" style="width:${100 * (v || 0) / mx}%"></div></div><span class="val">${dur(v)}</span></div>`;
    const row = (t, f) => `<tr><td>${t}</td><td>${f(A)}</td><td>${f(B)}</td></tr>`;
    cmp = !c.images ? head : `${head}<div class="bars"><div class="note">Active time per image</div>${bar(c.a, A.s_per_image, '')}${bar(c.b, B.s_per_image, 'b')}</div>
      <table><tr><th>Same ${c.images} image${c.images === 1 ? "" : "s"}</th><th>${esc(c.a)}</th><th>${esc(c.b)}</th></tr>
      ${row('Objects', s => s.objects)}${row('Active time, total', s => dur(s.time_s))}${row('Time per image', s => dur(s.s_per_image))}
      ${row('Time per object', s => dur(s.s_per_object))}${row('Clicks per object', s => num(s.clicks_per_object))}
      ${row('IoU vs reference', s => num(s.iou, 3))}</table>${seenNote(c)}`;
  }
  const all = Object.entries(st.sets).map(([n, s]) => `<tr><td>${esc(n)}</td><td>${s.images}</td><td>${s.objects}</td><td>${dur(s.time_s)}</td><td>${dur(s.s_per_image)}</td><td>${dur(s.s_per_object)}</td><td>${num(s.clicks_per_object)}</td><td>${num(s.iou, 3)}</td></tr>`).join('');
  const tools = Object.entries(st.sets).flatMap(([n, s]) => Object.entries(s.by_tool).map(([t, v]) => `<tr><td>${esc(n)} · ${esc(t)}</td><td>${v.objects}</td><td>${dur(v.s_per_object)}</td><td>${num(v.clicks_per_object)}</td></tr>`)).join('');
  openDialog(`<h2>Labelling time</h2>
    <div class="row">Compare <select id="stA">${opt(c ? c.a : sets[0])}</select> with <select id="stB">${opt(c ? c.b : sets[1] || sets[0])}</select></div>
    ${cmp}
    <h3>Every set, all labelled images</h3>
    <table><tr><th>Set</th><th>Images</th><th>Objects</th><th>Time</th><th>/ image</th><th>/ object</th><th>Clicks / obj</th><th>IoU</th></tr>${all}</table>
    ${tools ? `<h3>By tool (first input → accept)</h3><table><tr><th>Set · tool</th><th>Objects</th><th>Drawing time / object</th><th>Clicks / object</th></tr>${tools}</table>` : ''}
    <p class="note">Time is the active time with an image open (looking, drawing, correcting); it pauses after ${IDLE_MS / 1000} s without input. “IoU vs reference” is the mean over classes against the masks in the project's <code>gt</code> folder, when present. One person on a handful of images is a demonstration, not a study.</p>
    <div class="actions"><a class="btn" href="/api/stats.csv" download>Download CSV</a>${closeBtn}</div>`);
  $('#stA').onchange = $('#stB').onchange = () => statsDialog($('#stA').value, $('#stB').value);
}

/* "I am training ..." -> the formats to tick. The guide written into the export explains each one. */
const PRESETS = [
  ['U-Net / DeepLab / SegFormer', ['semantic_png']],
  ['Mask R-CNN / Detectron2 / MMDetection', ['coco']],
  ['YOLO-seg (Ultralytics)', ['yolo_seg']],
  ['SAM / SAM 2 fine-tuning', ['coco', 'binary_png']],
  ['Review in LabelMe / X-AnyLabeling', ['labelme']],
];
function exportDialog() {
  const saved = JSON.parse(localStorage.slExport || '{"formats":["coco"]}');
  const pre = PRESETS.map(([t, f], i) => `<button type="button" class="preset" data-i="${i}">${esc(t)}</button>`).join('');
  const fm = Object.entries(S.info.formats).map(([k, f]) =>
    `<label class="fmt"><input type="checkbox" name="fmt" value="${k}" ${saved.formats.includes(k) ? 'checked' : ''}><span><b>${esc(f.title)}</b><small class="for">For: ${esc(f.for)}</small><small>${esc(f.what)}</small></span></label>`).join('');
  openDialog(`<h2>Export “${esc(S.set)}”</h2><p class="note">Pick what you are training, or tick the formats yourself. Every export also gets a README.md that says which folder to use, how the classes are numbered and how to load the files.</p>
    <h3>I am training…</h3><div class="presets">${pre}</div>
    <h3>Formats</h3>${fm}
    <h3>Options</h3>
    <div class="row"><label>Validation split <input id="exVal" type="number" min="0" max="90" step="5" value="${saved.val || 0}" style="width:60px"> %</label>
      <label>COCO masks as <select id="exSeg"><option value="polygon">polygons</option><option value="rle" ${saved.seg === 'rle' ? 'selected' : ''}>RLE (keeps holes)</option></select></label>
      <label title="How far a polygon may deviate from the mask edge, in pixels. 0 keeps every vertex.">Polygon tolerance <input id="exTol" type="number" min="0" max="5" step="0.25" value="${saved.tol ?? 0.5}" style="width:60px"> px</label></div>
    <div class="row"><label class="check"><input id="exDone" type="checkbox" ${saved.done ? 'checked' : ''}> Only images marked done</label>
      <label class="check"><input id="exZip" type="checkbox" ${saved.zip ? 'checked' : ''}> Also make a .zip</label>
      <label class="check" title="Images marked done with no object are clean examples (negatives): an all-zero mask, an empty YOLO label file, a COCO image without annotations."><input id="exEmpty" type="checkbox" ${saved.empty === false ? '' : 'checked'}> Include done images with no object</label></div>
    <div id="exOut"></div>
    <div class="actions">${closeBtn}<button type="button" id="exGo" class="primary">Export</button></div>`);
  body.querySelectorAll('.preset').forEach(b => b.onclick = () => {
    const want = PRESETS[+b.dataset.i][1];
    body.querySelectorAll('input[name=fmt]').forEach(i => { i.checked = want.includes(i.value); });
    body.querySelectorAll('.preset').forEach(x => x.classList.toggle('on', x === b));
    if (want.includes('yolo_seg') && !+$('#exVal').value) $('#exVal').value = 20;  // YOLO needs a val set
  });
  $('#exGo').onclick = async () => {
    const formats = [...body.querySelectorAll('input[name=fmt]:checked')].map(i => i.value);
    if (!formats.length) return void ($('#exOut').innerHTML = '<p class="note">Choose at least one format.</p>');
    const o = { formats, val: +$('#exVal').value, seg: $('#exSeg').value, tol: +$('#exTol').value, done: $('#exDone').checked, zip: $('#exZip').checked, empty: $('#exEmpty').checked };
    localStorage.slExport = JSON.stringify(o);
    $('#exGo').disabled = true; $('#exOut').innerHTML = '<p class="note">Exporting…</p>';
    try {
      await saveChain;
      const r = await post('/api/export', { set: S.set, formats, options: { val_fraction: o.val / 100, coco_segmentation: o.seg, tolerance: o.tol, only_done: o.done, include_empty: o.empty, zip: o.zip } });
      const split = Object.entries(r.split).map(([k, v]) => `${k}: ${v}`).join(', ');
      $('#exOut').innerHTML = `<h3>Written</h3><p>${r.images} images${r.empty ? ` (${r.empty} with no object)` : ''}, ${r.objects} objects (${esc(split)})</p>` +
        `<p><b>How to use it:</b> README.md in the export folder<div class="path">${esc(r.guide)}</div>` +
        `<button type="button" id="exGuide">Show the guide</button></p>` +
        Object.entries(r.formats).map(([k, p]) => `<p>${esc(S.info.formats[k].title)}<div class="path">${esc(p)}</div></p>`).join('') +
        (r.download ? `<p><a href="/api/export/download?id=${r.download}" download><button type="button">Download .zip</button></a></p>` : '');
      $('#exGuide').onclick = async () => {
        const text = await (await fetch(`/api/export/guide?id=${r.guide_id}`)).text();
        $('#exOut').insertAdjacentHTML('beforeend', `<pre class="guide">${esc(text)}</pre>`);
        $('#exGuide').remove();
      };
    } catch (e) { $('#exOut').innerHTML = `<p class="note err">${esc(e.message)}</p>`; }
    $('#exGo').disabled = false;
  };
}

async function finetuneDialog() {
  await saveChain;
  let st; try { st = await get('/api/finetune'); await loadProject(true); } catch (e) { return fail(e); }
  if (st.state === 'running') return ftProgress();
  const count = s => { const im = S.info.images.filter(m => m.sets[s].n > 0); return [im.length, im.reduce((a, m) => a + m.sets[s].n, 0)]; };
  const sets = S.info.sets, def = count(S.set)[1] ? S.set : (sets.find(s => count(s)[1]) || S.set);
  openDialog(`<h2>Fine-tune on your labels</h2>
    <p>Trains a copy of the SAM 2 mask decoder on the objects you have already labelled, so that one click selects <em>your</em> kind of object. The image encoder is not touched, so ${String(S.info.device || '').startsWith('cuda') ? 'this takes a few minutes on a GPU'
      : 'it works on the CPU too, but slowly. With tiny, 6–8 images and the default 400 steps it took about 1–3 minutes on desktop CPUs, 9 minutes on a 4-core laptop and 23 minutes on a 2-core laptop; fewer steps finish sooner, and 50 steps already help (about 5–7 minutes on the 2-core laptop, more than half of it reading the images)'}. The new model can be switched on and off instantly.</p>
    <div class="row"><label>Train on set <select id="ftSet">${sets.map(s => `<option ${s === def ? 'selected' : ''}>${esc(s)}</option>`).join('')}</select></label><span id="ftCount" class="muted"></span></div>
    <div class="row"><label>Steps <input id="ftSteps" type="number" min="50" max="5000" step="50" value="400" style="width:80px"></label>
      <label>Model name <input id="ftName" type="text" maxlength="40" style="width:180px"></label></div>
    <p class="note">5–10 labelled images with every object of interest marked is a good start. Labels from any tool count. More images and classes need more steps.</p>
    ${st.memory ? `<p class="note warn" id="ftMem"><b>Memory may run short.</b> ${st.memory.have} GB is free for SemiLabel; fine-tuning ${esc(st.memory.size)} needs about ${st.memory.need.toFixed(1)} GB here, plus ${st.memory.margin} GB to spare for the browser and other programs. ${esc(st.memory.fix)}
      ${st.memory.suggest ? `<button type="button" id="ftSmaller">Switch to ${esc(st.memory.suggest_size)}</button>` : ''}</p>` : ''}
    <div id="ftOut"></div>
    <div class="actions">${closeBtn}<button type="button" id="ftGo" class="primary">Start</button></div>`);
  const taken = new Set([...S.info.models, ...(S.info.other_models || []).map(m => m.name)]);   // models of every checkpoint share one folder
  const unique = b => { let n = b, k = 2; while (taken.has(n)) n = `${b}-${k++}`; return n; };   // never overwrite a model
  let auto = null;   // the name the dialog proposed: replaced on a recount only while the user has not typed their own
  const refresh = () => {
    const [ni, no] = count($('#ftSet').value);
    $('#ftCount').textContent = `${ni} image${ni === 1 ? '' : 's'}, ${no} object${no === 1 ? '' : 's'}`;
    if (auto === null || $('#ftName').value === auto) $('#ftName').value = auto = unique(`ft-${ni}img`);
    $('#ftGo').disabled = !no;
  };
  $('#ftSet').onchange = () => { auto = $('#ftName').value; refresh(); }; refresh(); ftRefresh = refresh;
  if (st.memory && st.memory.suggest) $('#ftSmaller').onclick = async () => {
    dlg.close();
    toast(`Loading ${st.memory.suggest_size}. Open Fine-tune again when AI is ready.`);
    applyAi({ assist: true, checkpoint: st.memory.suggest, device: st.memory.device });
  };
  $('#ftGo').onclick = async () => {
    try { await post('/api/finetune', { set: $('#ftSet').value, name: $('#ftName').value.trim(), steps: +$('#ftSteps').value }); ftProgress(); }
    catch (e) { $('#ftOut').innerHTML = `<p class="note" style="color:var(--danger)">${esc(e.message)}</p>`; }
  };
}
function ftProgress() {
  openDialog(`<h2>Fine-tuning…</h2><div id="ftStat"><p class="note">…</p></div><div class="actions"><button type="button" id="ftCancel">Cancel run</button><button value="close" title="Training goes on; the header shows its progress and the new model is selected when it is ready">Hide</button></div>`);
  $('#ftCancel').onclick = () => post('/api/finetune/cancel').catch(fail);
  watchFinetune();
}
/* Follows a fine-tuning run whether or not its dialog is open: progress in the header,
   and when it ends the new model is selected and a message says so. */
let ftPoll = 0;
function watchFinetune() {
  if (ftPoll) return;
  const tick = async () => {
    let st; try { st = await get('/api/finetune'); } catch (e) { return; }
    const chip = $('#ftChip'), el = dlg.open ? $('#ftStat') : null;   // a hidden dialog keeps its old content
    if (st.state === 'running') {
      const pct = st.step ? Math.round(100 * st.step / st.steps) : 0;
      const stuck = st.idle_s > 60;
      const rd = st.to_read ? ` ${st.read || 0} / ${st.to_read}` : '', reading = `reading the training images…${rd}`;
      chip.hidden = false; chip.textContent = (st.step ? `Training ${pct}%` : `Training: reading${st.to_read ? ` ${st.read || 0}/${st.to_read}` : '…'}`) + (stuck ? ' · no progress' : '');
      chip.title = `Fine-tuning “${st.name}” on ${st.images} images. Click to see the details.`;
      if (el) el.innerHTML = `<p>“${esc(st.name)}” on ${st.images} images / ${st.objects} objects from set “${esc(st.set)}”</p><progress max="${st.steps}" value="${st.step}"></progress>
        <p class="note">${st.step ? `step ${st.step} / ${st.steps} · loss ${num(st.loss, 3)} · first-click IoU on the training objects ${num(st.iou, 2)} · ${dur(st.elapsed)}` : `${reading} · ${dur(st.elapsed)}`}</p>${stuck ? `<p class="note ftwarn">No progress for ${dur(st.idle_s)}. If it stays like this, the GPU may have stopped responding.</p><p><button type="button" data-act="cpu">Switch to the CPU</button></p>` : ''}`;
      return;
    }
    clearInterval(ftPoll); ftPoll = 0; chip.hidden = true;
    const c = $('#ftCancel'); if (c) { c.remove(); body.querySelector('h2').textContent = 'Fine-tuning'; }
    if (st.state === 'done') {
      try { await post('/api/model', { name: st.name }); await loadProject(true); } catch (e) { fail(e); }
      S.hover = null;
      const left = (st.skipped || []).length ? `<p class="ftwarn">Left out, the file could not be read (damaged, or copied only in part): ${st.skipped.map(esc).join(', ')}</p>` : '';
      const mr = (st.info || {}).memory_retries;
      const short = mr && mr.length ? `<p class="note warn">The GPU ran out of memory at step ${mr.map(m => m.step).join(', ')}; the run went on with ${st.info.objects_per_step_end} object${st.info.objects_per_step_end > 1 ? 's' : ''} per step. Closing other programs, or a smaller checkpoint, avoids that.</p>` : '';
      if (el) el.innerHTML = `<p>Done in ${dur(st.elapsed)}. Model <b>${esc(st.name)}</b> is now selected; switch back to <b>zero-shot</b> in the Model menu at any time.</p>${left}${short}
        <p class="note">First-click IoU on the training objects: ${num(st.info.train_iou_first_click, 2)}. For an honest number on images the model has not seen, run <code>semilabel-bench</code>.</p>`;
      else toast(`Fine-tuning finished in ${dur(st.elapsed)}: model “${st.name}” is now selected` + ((st.skipped || []).length ? `; left out, could not be read: ${st.skipped.join(', ')}` : ''), !!(st.skipped || []).length);
    } else if (st.state === 'unavailable' || st.state === 'idle') {   // SAM 2 was reloaded (AI settings): the run went with it
      const msg = 'The fine-tuning run was stopped because SAM 2 was reloaded (AI settings). Nothing was saved from it; start it again when SAM 2 is ready.';
      if (el) el.innerHTML = `<p>${msg}</p>`; else toast(msg, true);
    } else if (el) el.innerHTML = `<p>${st.state === 'cancelled' ? 'Cancelled.' : `Failed: ${esc(st.error || st.state)}`}</p>${st.gpu ? '<p><button type="button" data-act="cpu">Switch to the CPU</button></p>' : ''}`;
    else if (st.state === 'error') { if (st.gpu) gpuDialog(st.error, st.gpu); else toast(`Fine-tuning failed: ${st.error}`, true); }
    else if (st.state === 'cancelled') toast('Fine-tuning cancelled');
    if (st.state === 'error' && (st.skipped || []).length) refreshUnreadable();   // the run found damaged images: list them now
  };
  ftPoll = setInterval(tick, 1000); tick();
}
$('#ftChip').onclick = ftProgress;

/* ---------------------------------------------------------------- AI settings
   Which SAM 2 checkpoint, AI assist on or off, GPU or CPU: switched while the page stays open.
   The server reloads SAM 2 in the background and remembers the choice in project.json. */
const shortCkpt = n => String(n || '').replace(/^sam2(\.1)?_hiera_/, '').replace(/\.pt$/, '');
function renderAiButton(i) {
  const b = $('#btnAI');
  const state = i.ai_state === 'loading' ? 'loading' : i.ai_state === 'error' ? 'error' : !i.assist ? 'off' : i.device === 'cpu' ? 'cpu' : 'gpu';
  b.className = `aibtn ${state}`;
  $('#aiLabel').textContent = state === 'loading' ? 'AI: loading…' : state === 'error' ? 'AI: error' : state === 'off' ? 'AI: off'
    : `AI: ${shortCkpt(i.checkpoint)} · ${state.toUpperCase()}`;
  b.title = `AI settings (SAM 2 checkpoint, AI assist on or off, GPU or CPU)${i.assist_error && state !== 'gpu' && state !== 'cpu' ? `\n${i.assist_error}` : ''}`
    + (state === 'cpu' ? '\nRunning on the CPU: a new image takes seconds to read and there is no hover preview.' : '');   // the CPU mode tag is hidden on narrow windows
}
let aiPolling = false;
async function pollAi(onDone) {
  if (aiPolling) return; aiPolling = true;
  try {
    for (;;) {
      await new Promise(r => setTimeout(r, 700));
      let st; try { st = await get('/api/settings'); } catch (e) { continue; }
      const out = dlg.open && $('#aiOut');
      if (st.state === 'loading') { if (out) out.innerHTML = `<p class="note">${esc(st.loading_note || 'Loading SAM 2')}…</p>`; continue; }
      S.hover = null;
      const had = S.model;
      await loadProject(true).catch(fail);
      if (S.cur && S.info.assist) embed(S.cur);
      const moved = st.state === 'ready' && had !== S.model && (S.info.other_models || []).some(m => m.name === had) ? ` · model “${had}” needs another checkpoint, so “${S.model}” is used` : '';
      const msg = st.state === 'ready' ? `SAM 2 ${shortCkpt(st.checkpoint)} ready on the ${st.device === 'cpu' ? 'CPU' : 'GPU'}${moved}${st.notice ? ` · ${st.notice}` : ''}` : st.state === 'off' ? 'AI assist is off: Polygon and Brush only' : `SAM 2 did not load: ${st.error}`;
      if (out && dlg.open && $('#aiOut')) {   // the AI settings dialog is still open: redraw it from the new state
        if (await aiDialog(true)) {            // (Apply usable again, the list of models from other checkpoints current)
          const o = $('#aiOut'); if (o) o.innerHTML = `<p class="note${st.state === 'error' ? ' ftwarn' : ''}">${esc(msg)}</p>`;
        }
      }
      const ftc = dlg.open && $('#ftCpu');   // switched from a failed fine-tuning run
      if (ftc) ftc.textContent = st.state === 'ready' ? `${msg}. To train again, press Fine-tune… in the top bar; on the CPU it takes longer.` : msg;
      if (st.state === 'error' && st.gpu && st.gpu.available && st.device === 'cuda') gpuDialog(st.error, 'failed');
      else toast(msg, st.state === 'error');
      if (onDone) onDone(st);
      return;
    }
  } finally { aiPolling = false; }
}
async function applyAi(settings) {
  await settleDraft();
  try { await post('/api/settings', settings); } catch (e) { toast(e.message, true); return false; }
  $('#aiLabel').textContent = 'AI: loading…'; $('#btnAI').className = 'aibtn loading';
  for (const t of ASSIST) $(`#tools [data-tool=${t}]`).disabled = true;
  // the AI tool in use comes back after loading; switching AI off keeps it in mind for when AI comes back on
  if (ASSIST.has(S.tool)) S.aiTool = S.tool;
  const back = settings.assist ? S.aiTool : null;
  if (ASSIST.has(S.tool)) { S.tool = 'polygon'; updateUi(); }
  pollAi(st => {
    if (back && st.state === 'ready' && S.tool === 'polygon' && !S.draft) setTool(back);
    if (st.state === 'ready') S.aiTool = null;
  });
  return true;
}
const ENV_MARK = { ok: '✓', warn: '!', fail: '✕', off: '–' };
function envWords(env) {   // "all passed", "1 failed", "1 failed, 1 to look at": failures named apart from warnings
  const fails = env.fails !== undefined ? env.fails : (env.items || []).filter(i => i.status === 'fail').length;
  const warns = env.problems - fails;
  return [fails ? `${fails} failed` : '', warns ? `${warns} to look at` : ''].filter(Boolean).join(', ') || 'all passed';
}
function renderCheck(env) {   // the mark next to the AI button: ✕ only when AI assist cannot run at all
  const state = !env ? 'none' : !env.ai ? 'fail' : env.problems ? 'warn' : 'ok';
  const b = $('#btnCheck');
  b.className = `icon chk ${state}`;
  b.textContent = { none: '–', ok: '✓', warn: '!', fail: '✕' }[state];
  b.title = !env ? 'System check: not run yet (it runs when AI assist is switched on). Click to open it; Check again runs it.'
    : `System check: ${envWords(env)}${!env.ai ? ' · AI assist cannot run' : ''}`
      + `\n${env.checked} · ${env.seconds} s\nClick for details`;
}
async function openCheck() {   // AI settings, scrolled to the system check and opened
  await aiDialog();
  const b = $('#envBox'); if (b) { b.open = true; b.scrollIntoView({ block: 'nearest' }); }
}
function envBlock(env) {   // the system check: what was tested, and what to do about anything that did not pass
  const head = !env ? 'not run yet: it runs when AI assist is switched on'
    : envWords(env);
  const rows = env ? env.items.map(i => `<li class="${i.status}"><b>${ENV_MARK[i.status]}</b><span><b>${esc(i.label)}</b> ${esc(i.detail)}`
    + `${i.fix && i.status !== 'ok' ? `<br><span class="muted">${esc(i.fix)}</span>` : ''}</span></li>`).join('') : '';
  return `<details id="envBox" class="env" ${env && env.problems ? 'open' : ''}><summary>System check: ${head}`
    + `${env ? ` <span class="muted">· ${esc(env.checked)} · ${env.seconds} s</span>` : ''}</summary>`
    + `<ul class="envlist">${rows}</ul><button type="button" id="envAgain">Check again</button></details>`;
}
async function aiDialog(redraw = false) {   // redraw === true: only if AI settings is still open once the state has arrived
  let st; try { st = await get('/api/settings'); } catch (e) { return redraw === true ? false : fail(e); }
  renderCheck(st.env);   // "Check again" and Apply rerun the check: keep the top-bar mark in step
  if (redraw === true && !(dlg.open && $('#aiOut'))) return false;   // closed (Esc, Close) while waiting: stay closed
  const gpu = st.gpu;
  openDialog(`<h2>AI settings</h2>
    <p>Choose what answers your clicks. Changes apply at once (SAM 2 reloads in a few seconds, longer on a CPU) and are remembered for this project. Options given on the command line win at the next start.</p>
    <label class="opt"><input type="checkbox" id="aiOn" ${st.assist ? 'checked' : ''}><span><b>AI assist</b><br><span class="muted">Off: SAM 2 is not loaded; label with Polygon and Brush. Turn it off when the GPU is unstable or short of memory.</span></span></label>
    <fieldset id="aiMore"><legend>SAM 2 checkpoint</legend>
      ${st.checkpoints.length ? st.checkpoints.map(c => `<label class="opt ${c.bad ? 'off' : ''}"><input type="radio" name="aiCk" value="${esc(c.name)}" ${c.name === st.checkpoint ? 'checked' : ''} ${c.bad ? 'disabled' : ''}><span><b>${esc(shortCkpt(c.name))}</b> <span class="muted">${c.bad ? esc(c.bad) : `${esc(c.name)} · ${c.mb} MB`}</span> <span class="sugg" data-ck="${esc(c.name)}" hidden>suggested</span></span></label>`).join('')
        : '<p class="note">No checkpoint found in the weights folder. README lists the downloads.</p>'}
      <p class="note" id="aiDl" hidden></p>
      ${st.other_models.length ? `<p class="note">Fine-tuned models from another checkpoint: ${st.other_models.map(m => `${esc(m.name)} (${esc(shortCkpt(m.base))})`).join(', ')}. They come back when you choose that checkpoint; nothing is deleted.</p>` : ''}
    </fieldset>
    <fieldset id="aiDev"><legend>Run on</legend>
      <label class="opt ${gpu.available ? '' : 'off'}"><input type="radio" name="aiDv" value="cuda" ${st.device === 'cuda' ? 'checked' : ''} ${gpu.available ? '' : 'disabled'}><span><b>GPU</b> <span class="muted">${gpu.available ? esc(gpu.name) + (gpu.failed ? ' · had an error in this session: restart SemiLabel before using it again' : gpu.tested ? '' : ' · tested when you apply') : esc(gpu.reason)}</span>${trialNote(st.trial, gpu.available && !gpu.failed)}</span></label>
      <label class="opt"><input type="radio" name="aiDv" value="cpu" ${st.device === 'cpu' ? 'checked' : ''}><span><b>CPU</b> <span class="muted">slower: a new image takes seconds to read; no hover preview, no zoomed pass on small objects</span></span></label>
    </fieldset>
    ${envBlock(st.env)}
    ${st.training ? '<p class="note ftwarn">A fine-tuning run is in progress: wait for it, or cancel it, before changing these settings.</p>' : ''}
    <div id="aiOut">${st.error ? `<p class="note ftwarn">${esc(st.error)}</p>` : ''}</div>
    <div class="actions">${closeBtn}<button type="button" id="aiGo" class="primary">Apply</button></div>`);
  const sync = () => { const on = $('#aiOn').checked; $('#aiMore').disabled = $('#aiDev').disabled = !on; };
  const sug = () => {   // the checkpoint the system check suggests for the device chosen below (not chosen for you)
    const dv = document.querySelector('input[name=aiDv]:checked'), want = (st.suggested || {})[dv ? dv.value : 'cpu'];
    for (const t of document.querySelectorAll('.sugg')) { t.hidden = t.dataset.ck !== want; t.title = `Suggested for this computer's ${dv && dv.value === 'cuda' ? 'GPU' : 'CPU'} by the system check`; }
    const dl = st.download || {}, box = $('#aiDl');   // a better checkpoint that is not downloaded
    const d = dl[dv ? dv.value : 'cpu'] || (st.checkpoints.length ? null : dl.cuda || dl.cpu);   // none at all: whichever is known
    if (box) {
      box.hidden = !d;
      const get = `<a href="${esc(d ? d.url : '')}" target="_blank" rel="noopener">Download ${esc(d ? d.name : '')}</a>, put it in the weights folder, then open AI settings again.`;
      box.innerHTML = !d ? '' : d.why === 'no checkpoint is downloaded yet'
        ? `To use SAM 2 on this computer's ${esc(d.device)}: <b>${esc(shortCkpt(d.name))}</b> (${esc(String(d.mb))} MB). ${get}`
        : `Better for this computer's ${esc(d.device)}: <b>${esc(shortCkpt(d.name))}</b> (${esc(String(d.mb))} MB; ${esc(d.why)}), not downloaded. ${get}`;
    }
    const again = $('#envAgain');   // the GPU is tested only when it is the device chosen: a weak or faulty GPU is left alone
    if (again) again.title = dv && dv.value === 'cuda' ? 'Checks PyTorch, SAM 2, the GPU, memory and disk'
      : 'Checks PyTorch, SAM 2, memory and disk; the GPU is not tested while the CPU is chosen';
  };
  for (const r of document.querySelectorAll('input[name=aiDv]')) r.onchange = sug;
  sug();
  $('#envAgain').onclick = async e => {
    e.target.disabled = true; e.target.textContent = 'Checking… (about 10 s)';
    const dv = document.querySelector('input[name=aiDv]:checked');
    try { await post('/api/envcheck', { gpu: !!dv && dv.value === 'cuda' }); } catch (err) { toast(err.message, true); }
    if (dlg.open && $('#envAgain')) {
      if (!(await aiDialog(true))) return;
      const b = $('#envBox'); if (b) b.open = true;
      const keep = dv && document.querySelector(`input[name=aiDv][value=${dv.value}]:not(:disabled)`);   // the device chosen stays chosen
      if (keep && !keep.checked) { keep.checked = true; keep.dispatchEvent(new Event('change')); }
    }
  };
  $('#aiOn').onchange = sync; sync();
  $('#aiGo').onclick = async () => {
    const ck = document.querySelector('input[name=aiCk]:checked'), dv = document.querySelector('input[name=aiDv]:checked');
    const t = st.trial;
    if ($('#aiOn').checked && dv && dv.value === 'cuda' && st.device !== 'cuda' && t && t.status === 'fail'
        && !confirm(`The GPU trial of ${t.when} found the GPU unsafe on this computer: ${t.reason}.\n\n`
          + 'Using it may make the display driver reset again (on some laptops the computer restarts). Save your work elsewhere first.\n\n'
          + 'Use the GPU anyway?')) return;
    const checking = $('#aiOn').checked && ((dv && dv.value === 'cuda' && !st.gpu.tested) || !st.env || !st.env.ai);
    if (checking) { $('#aiOut').innerHTML = '<p class="note">Checking this computer first (PyTorch, SAM 2' + (dv && dv.value === 'cuda' ? ', the GPU' : '') + '): about 10 s…</p>'; $('#aiGo').disabled = true; }
    const ok = await applyAi({ assist: $('#aiOn').checked, checkpoint: ck ? ck.value : null, device: dv ? dv.value : 'cpu' });
    if (!ok && checking && dlg.open && $('#aiOut') && await aiDialog(true)) { const b = $('#envBox'); if (b) b.open = true; }
    if (ok) { $('#aiOut').innerHTML = '<p class="note">Loading SAM 2…</p>'; $('#aiGo').disabled = true; }
  };
  return true;
}
function trialNote(t, wouldRun) {   // the GPU trial's verdict next to the GPU option
  if (!t) return wouldRun ? '<br><span class="muted">The first time, a GPU trial (half a minute to a few minutes) runs before SAM 2 loads on it.</span>' : '';
  const cls = t.status === 'fail' || t.status === 'memory' ? 'note ftwarn' : 'muted';
  const what = t.status === 'fail' ? `GPU trial (${t.when}): ${t.reason}. The CPU is safer on this computer.`
    : t.status === 'slow' ? `GPU trial (${t.when}): ${t.reason}; the CPU is enough.`
    : t.status === 'memory' ? `GPU trial (${t.when}): ${t.reason}. ${t.fix || ''}`
    : `GPU trial (${t.when}): ${t.reason}.` + (t.stepped && t.best ? ` Largest checkpoint that passed: ${shortCkpt(t.best)}` + (t.stopped ? ` (${t.stopped}).` : '.') : '');
  return `<br><span class="${cls}">${esc(what)}</span>`;
}
function gpuDialog(msg, kind) {
  openDialog(`<h2>${kind === 'oom' ? 'The GPU is out of memory' : 'The GPU stopped responding'}</h2>
    <p>${esc(msg)}</p>
    <p>${kind === 'oom' ? 'Switching to the CPU keeps you labelling, more slowly. A smaller checkpoint (AI settings) may also fit.'
      : 'Switching to the CPU reloads SAM 2 there and keeps your labels. If the page still does not respond, close SemiLabel and start it again: it starts on the CPU, as remembered.'}</p>
    <div id="aiOut"></div>
    <div class="actions">${closeBtn}<button type="button" class="primary" data-act="cpu">Switch to the CPU</button></div>`);
}
async function switchToCpu(btn) {
  const inFt = btn && btn.closest('#ftStat');
  aiGen++;   // a click still waiting on the stuck GPU must not turn into an object when its answer comes late
  pendingClicks.length = 0;
  if (S.draft && S.draft.pending) cancelDraft();
  if (!(await applyAi({ assist: true, checkpoint: S.info.checkpoint || null, device: 'cpu' }))) { if (btn) btn.disabled = false; return; }
  if (dlg.open && $('#aiOut')) $('#aiOut').innerHTML = '<p class="note">Loading SAM 2 on the CPU…</p>';
  else if (inFt && btn.isConnected) btn.closest('p').outerHTML = '<p class="note" id="ftCpu">Loading SAM 2 on the CPU…</p>';   // fine-tune dialog: say what happens next
}
$('#btnAI').onclick = () => aiDialog();   // not the click event: aiDialog(true) means "redraw only"
$('#btnCheck').onclick = openCheck;
body.addEventListener('click', e => { if (e.target.dataset && e.target.dataset.act === 'cpu') { e.preventDefault(); e.target.disabled = true; switchToCpu(e.target); } });
$('#curClass').onclick = () => {   // with a long list, stepping through it is slow: open the search instead
  const cs = S.info.classes, k = cs.findIndex(c => c.id === S.cls);
  if (cs.length > 9) return openClassFind();
  setClass(cs[(k + 1) % cs.length].id);
};
$('#btnStats').onclick = () => statsDialog(); $('#btnExport').onclick = exportDialog; $('#btnFinetune').onclick = finetuneDialog; $('#btnHelp').onclick = helpDialog;
for (const e of document.querySelectorAll('.brand .logo, .brand .word')) e.onclick = aboutDialog;

resize();
loadProject(false).then(updateUi).catch(fail);

// Images copied into the project's images folder show up when you come back to this window, no reload needed.
window.addEventListener('focus', async () => {
  if (!S.info || dlg.open) return;
  try {
    const i = await get('/api/project');
    const names = x => x.images.map(m => m.name).join('\n');
    if (names(i) === names(S.info)) return;
    const n = i.images.length - S.info.images.length;
    await loadProject(!!S.cur);
    if (n > 0) toast(`Found ${n} new image${n === 1 ? '' : 's'} in the images folder`);
  } catch (e) { /* the server may be restarting; the next focus tries again */ }
});
