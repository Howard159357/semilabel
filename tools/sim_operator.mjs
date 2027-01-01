// Scripted demo operator: drives the SemiLabel UI in headless Chrome with human-like mouse
// movement and records the screen. Needs Node 22+ and Chrome; nothing to install.
//
//   node tools/sim_operator.mjs --url http://127.0.0.1:8767/ --targets targets.json --frames DIR
//        [--train 0] [--compare 8] [--extra 8] [--chrome PATH] [--port 9333] [--trial]
//
// With --train N the first N images are outlined in a set of their own and the model is fine-tuned on
// those, so the hand-versus-click comparison runs on images the model has not seen. Without it the
// model is fine-tuned on the compared images themselves, which flatters it.
//
// What is simulated, and what is not:
//   * The pointer follows minimum-jerk paths whose duration follows Fitts's law; every click, key and
//     wait is sent to the page as real input, in real time, so the tool's own clock measures it.
//   * Pass 1 ("manual"): the operator traces the reference outline of each defect as a polygon,
//     with a little positional noise. Pass 2 ("assist"): one click inside the defect, then
//     corrective clicks while the mask still differs visibly from the reference (IoU < 0.85).
//   * The pacing constants below are assumptions, not measurements of a person. The resulting times
//     describe this script. They are not a user study.
import { spawn } from 'node:child_process';
import { mkdirSync, writeFileSync, readFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : (process.argv[i + 1] ?? true); };
const URL0 = arg('url', 'http://127.0.0.1:8767/'), FRAMES = arg('frames'), PORT = +arg('port', 9333);
const TARGETS = JSON.parse(readFileSync(arg('targets'), 'utf8'));
const N_COMPARE = +arg('compare', 8), N_EXTRA = +arg('extra', 8), TRIAL = process.argv.includes('--trial');
const N_TRAIN = TRIAL ? Math.min(2, +arg('train', 0)) : +arg('train', 0);
const CHROME = arg('chrome', 'C:/Program Files/Google/Chrome/Application/chrome.exe');
const W = 1920, H = 1080, FPS_CAP = 25;

// ---- pacing assumptions (seconds) -------------------------------------------------------------
const PACE = {
  look: [0.9, 1.4],          // looking at a new image before acting
  fittsA: 0.20, fittsB: 0.13, // movement time = a + b * log2(distance / targetWidth + 1)
  targetPx: 10,              // how precisely a polygon vertex or a click is aimed (screen px)
  vertexDwell: [0.10, 0.30], // settling on the outline before each polygon click
  check: [0.5, 0.9],         // judging a proposed mask
  key: [0.25, 0.45],         // reaching for a shortcut key
  aimNoise: 1.2,             // positional noise of a traced vertex (image px, 1 sigma)
  goodEnough: 0.85,          // the mask is accepted once it matches the reference this well
  maxClicks: 6,
};

let seed = 12345;
const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
const uni = ([a, b]) => a + (b - a) * rnd();
const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
const sleep = s => new Promise(r => setTimeout(r, s * 1000));

// ---- Chrome over the DevTools protocol ----------------------------------------------------------
mkdirSync(FRAMES, { recursive: true });
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), 'semilabel-sim-'))}`,
  `--window-size=${W},${H}`, '--hide-scrollbars', '--force-device-scale-factor=1', '--no-first-run', '--disable-extensions', 'about:blank'], { stdio: 'ignore' });
let wsUrl;
for (let i = 0; i < 60 && !wsUrl; i++) {
  await sleep(0.25);
  try { wsUrl = (await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()).find(t => t.type === 'page').webSocketDebuggerUrl; } catch { /* not up yet */ }
}
if (!wsUrl) throw new Error('Chrome did not start');
const ws = new WebSocket(wsUrl);
await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
let msgId = 0; const waiting = new Map(), handlers = {};
ws.onmessage = ev => {
  const m = JSON.parse(ev.data);
  if (m.id) { const w = waiting.get(m.id); waiting.delete(m.id); m.error ? w.rej(new Error(m.error.message)) : w.res(m.result); }
  else if (handlers[m.method]) handlers[m.method](m.params);
};
const send = (method, params = {}) => new Promise((res, rej) => { const id = ++msgId; waiting.set(id, { res, rej }); ws.send(JSON.stringify({ id, method, params })); });
const js = async expr => {
  const r = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
const until = async (expr, timeout = 30, what = expr) => {
  for (const t0 = Date.now(); Date.now() - t0 < timeout * 1000; await sleep(0.05)) if (await js(expr)) return;
  throw new Error('timed out waiting for ' + what);
};

// ---- recording ----------------------------------------------------------------------------------
const frames = []; let lastKept = -1;
handlers['Page.screencastFrame'] = p => {
  send('Page.screencastFrameAck', { sessionId: p.sessionId }).catch(() => {});
  const t = p.metadata.timestamp;
  if (t - lastKept < 1 / FPS_CAP) return;
  lastKept = t;
  const file = `f${String(frames.length).padStart(6, '0')}.jpg`;
  writeFileSync(join(FRAMES, file), Buffer.from(p.data, 'base64'));
  frames.push({ file, t });
};
const marks = [];
const mark = label => { marks.push({ label, t: Date.now() / 1000 }); console.log(`[${new Date().toISOString().slice(11, 19)}] ${label}`); };

// ---- input --------------------------------------------------------------------------------------
const mouse = { x: W / 2, y: H / 2 };
const mouseEv = (type, extra = {}) => send('Input.dispatchMouseEvent', { type, x: mouse.x, y: mouse.y, button: 'none', ...extra });
async function moveTo(x, y, targetPx = PACE.targetPx) {
  const x0 = mouse.x, y0 = mouse.y, d = Math.hypot(x - x0, y - y0);
  if (d < 0.5) return;
  const T = (PACE.fittsA + PACE.fittsB * Math.log2(d / targetPx + 1)) * (0.85 + 0.3 * rnd());
  const bend = d * 0.07 * (rnd() * 2 - 1), nx = -(y - y0) / d, ny = (x - x0) / d;
  const t0 = Date.now();
  for (;;) {
    const u = Math.min(1, (Date.now() - t0) / 1000 / T), s = u * u * u * (10 - 15 * u + 6 * u * u), b = Math.sin(Math.PI * s) * bend;
    mouse.x = x0 + (x - x0) * s + nx * b; mouse.y = y0 + (y - y0) * s + ny * b;
    await mouseEv('mouseMoved');
    if (u >= 1) break;
    await sleep(0.012);
  }
}
async function click(button = 'left') {
  const buttons = button === 'left' ? 1 : 2;
  await mouseEv('mousePressed', { button, buttons, clickCount: 1 });
  await sleep(0.06 + 0.05 * rnd());
  await mouseEv('mouseReleased', { button, buttons: 0, clickCount: 1 });
}
const KEYS = { Enter: [13, 'Enter'], Escape: [27, 'Escape'] };
async function key(k) {
  await sleep(uni(PACE.key));
  const [vk, code] = KEYS[k] || [k.toUpperCase().charCodeAt(0), /\d/.test(k) ? 'Digit' + k : 'Key' + k.toUpperCase()];
  const base = { key: k, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk };
  await send('Input.dispatchKeyEvent', { type: 'rawKeyDown', ...base });
  await sleep(0.05);
  await send('Input.dispatchKeyEvent', { type: 'keyUp', ...base });
  await js(`__sim.key(${JSON.stringify(k)})`);
}
const centreOf = sel => js(`(() => { const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()`);
async function clickOn(sel) { const [x, y] = await centreOf(sel); await moveTo(x, y, 24); await sleep(0.15); await click(); }
const imgToScr = async (x, y) => js(`(() => { const r = cv.getBoundingClientRect(), p = toScr(${x}, ${y}); return [r.x + p[0], r.y + p[1]]; })()`);
async function choose(sel, value) {   // a native drop-down list is not drawn in a headless screencast: point at it, then set it
  const [x, y] = await centreOf(sel); await moveTo(x, y, 24); await sleep(0.4);
  await js(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); e.value = ${JSON.stringify(value)}; e.dispatchEvent(new Event('change', { bubbles: true })); })()`);
  await sleep(0.6);
}

// ---- helpers that live in the page ----------------------------------------------------------------
const PAGE_HELPERS = `
window.__sim = (() => {
  const css = document.createElement('style');
  css.textContent = \`
    #simCur, #simKey { position: fixed; margin: 0; border: 0; padding: 0; background: none; overflow: visible; pointer-events: none; inset: auto; }
    #simCur { left: 0; top: 0; width: 0; height: 0; }
    #simCur svg { position: absolute; left: -2px; top: -2px; filter: drop-shadow(0 1px 2px #000a); }
    #simCur i { position: absolute; left: -16px; top: -16px; width: 32px; height: 32px; border-radius: 50%; border: 2px solid #fff; opacity: 0; }
    #simCur i.go { animation: simPing .35s ease-out; }
    #simCur i.r { border-color: #ff6b6b; }
    @keyframes simPing { from { opacity: .9; transform: scale(.3); } to { opacity: 0; transform: scale(1.1); } }
    #simKey { left: 50%; bottom: 74px; transform: translateX(-50%); font: 600 20px ui-monospace, Consolas, monospace; color: #fff; background: #000c; border: 1px solid #fff5; border-radius: 10px; padding: 8px 18px; opacity: 0; transition: opacity .25s; }
    #simKey.on { opacity: 1; transition: none; }
    #simBadge { display: flex; align-items: center; gap: 10px; font-size: 14px; color: #ffd591; background: #3a2a10; border: 1px solid #7a5a1e; border-radius: 999px; padding: 5px 14px; white-space: nowrap; }
    #simBadge b { color: #fff; font-weight: 600; }
  \`;
  document.head.append(css);
  const cur = Object.assign(document.createElement('div'), { id: 'simCur', popover: 'manual' });
  cur.innerHTML = '<i></i><svg width="26" height="26" viewBox="0 0 24 24"><path d="M3 2l15 11.500-6.600 1.100 3.800 7.200-3 1.500-3.700-7.300L3 20z" fill="#fff" stroke="#000" stroke-width="1.300" stroke-linejoin="round"/></svg>';
  const keyEl = Object.assign(document.createElement('div'), { id: 'simKey', popover: 'manual' });
  const badge = Object.assign(document.createElement('div'), { id: 'simBadge' });
  document.body.append(cur, keyEl);
  document.querySelector('header .spacer').after(badge);
  const top = () => { for (const e of [keyEl, cur]) { if (e.matches(':popover-open')) e.hidePopover(); e.showPopover(); } };
  top();
  new MutationObserver(top).observe(document.querySelector('#dlg'), { attributes: true, attributeFilter: ['open'] });
  window.addEventListener('mousemove', e => { cur.style.left = e.clientX + 'px'; cur.style.top = e.clientY + 'px'; }, true);
  window.addEventListener('mousedown', e => { const i = cur.firstChild; i.className = e.button === 2 ? 'r' : ''; void i.offsetWidth; i.classList.add('go'); }, true);
  let keyTimer = 0, gt = null, gtName = null;
  const erodeDeepest = m => {   // a pixel deep inside the mask: peel it until nothing is left
    const w = S.img.naturalWidth, h = S.img.naturalHeight; let a = m, last = null;
    for (let it = 0; it < 400; it++) {
      const idx = []; for (let i = 0; i < a.length; i++) if (a[i]) idx.push(i);
      if (!idx.length) break;
      last = idx;
      const b = new Uint8Array(a.length);
      for (const i of idx) { const x = i % w, y = (i / w) | 0; if (x > 0 && x < w - 1 && y > 0 && y < h - 1 && a[i - 1] && a[i + 1] && a[i - w] && a[i + w]) b[i] = 1; }
      a = b;
    }
    if (!last) return null;
    let cx = 0, cy = 0; for (const i of last) { cx += i % w; cy += (i / w) | 0; } cx /= last.length; cy /= last.length;
    let best = last[0], bd = 1e9; for (const i of last) { const d = (i % w - cx) ** 2 + (((i / w) | 0) - cy) ** 2; if (d < bd) { bd = d; best = i; } }
    return [best % w + 0.5, ((best / w) | 0) + 0.5];
  };
  return {
    badge: html => { badge.innerHTML = html; },
    key: k => { keyEl.textContent = k === ' ' ? 'Space' : k.length === 1 ? k.toUpperCase() : k; keyEl.classList.add('on'); clearTimeout(keyTimer); keyTimer = setTimeout(() => keyEl.classList.remove('on'), 450); },
    async loadGt(name) {
      if (gtName === name) return;
      const r = await get('/api/gt?' + q({ name })), n = S.img.naturalWidth * S.img.naturalHeight;
      gt = new Uint8Array(n);
      for (const c of r.classes) { const d = rleDecode(c.rle); for (let i = 0; i < n; i++) if (d[i]) gt[i] = 1; }
      gtName = name;
    },
    // how well the proposed mask matches the reference, and where the next corrective click would go
    judge() {
      const m = rleDecode(S.draft.rle), n = gt.length, fn = new Uint8Array(n), fp = new Uint8Array(n);
      let inter = 0, uni = 0, nfn = 0, nfp = 0;
      for (let i = 0; i < n; i++) { if (m[i] && gt[i]) inter++; if (m[i] || gt[i]) uni++; if (gt[i] && !m[i]) { fn[i] = 1; nfn++; } if (m[i] && !gt[i]) { fp[i] = 1; nfp++; } }
      const add = nfn >= nfp, p = erodeDeepest(add ? fn : fp);
      return { iou: uni ? inter / uni : 0, add, point: p };
    },
  };
})();`;

// ---- the session --------------------------------------------------------------------------------
await send('Page.enable'); await send('Runtime.enable');
await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await send('Page.navigate', { url: URL0 });
await until(`typeof S !== 'undefined' && S.cur && S.img && S.img.complete && S.ann`, 60, 'the project to load');
await js(PAGE_HELPERS);
await js(`localStorage.removeItem('slNoLeft'); 0`);
const ready = name => until(`S.cur === ${JSON.stringify(name)} && S.img && S.img.complete && S.ann && !S.draft`, 30, name);
const badge = (phase, detail) => js(`__sim.badge(${JSON.stringify(`<b>${phase}</b><span>${detail}</span><span>· scripted operator, real time</span>`)})`);
const openInList = async name => {
  const sel = `#imgList li[data-name="${name}"]`;
  await js(`document.querySelector(${JSON.stringify(sel)}).scrollIntoView({ block: 'center' })`);
  await clickOn(sel);
};

const train = TARGETS.slice(0, N_TRAIN), nc = TRIAL ? 2 : N_COMPARE;
const compare = TARGETS.slice(N_TRAIN, N_TRAIN + nc), extra = TRIAL ? [] : TARGETS.slice(N_TRAIN + nc, N_TRAIN + nc + N_EXTRA);
if (N_TRAIN) await js(`post('/api/sets', { name: 'train' }).catch(() => 0).then(() => loadProject(true))`);
await mouseEv('mouseMoved');
await send('Page.startScreencast', { format: 'jpeg', quality: 82, everyNthFrame: 1 });
mark('start');

async function outline(images, label) {
  for (const im of images) {
    await ready(im.name); mark(`${label} ${im.name}`);
    await sleep(uni(PACE.look));
    await key(String(im.class_id));
    for (const o of im.objects) {
      for (const [px, py] of o.polygon) {
        const [sx, sy] = await imgToScr(px + gauss() * PACE.aimNoise, py + gauss() * PACE.aimNoise);
        await moveTo(sx, sy); await sleep(uni(PACE.vertexDwell)); await click();
      }
      await key('Enter');
      await until(`!S.draft`, 5, 'the polygon to be accepted');
    }
    await sleep(0.4);
    await key('f');
  }
  await sleep(1.2);
}
async function fineTune(n) {
  mark('fine-tune');
  await badge('Fine-tune', `on the ${n} images just outlined`);
  await clickOn('#btnFinetune');
  await until(`document.querySelector('#ftGo') && !document.querySelector('#ftGo').disabled`, 15, 'the fine-tune dialog');
  await sleep(2.5);
  await clickOn('#ftGo');
  await until(`S.model !== 'zero-shot' && document.querySelector('#ftStat') && /Done in/.test(document.querySelector('#ftStat').textContent)`, 600, 'fine-tuning to finish');
  const model = await js('S.model');
  mark(`fine-tuned model ${model}`);
  await sleep(3);
  await clickOn('#dlg button[value=close]');
  await sleep(0.8);
  return model;
}

let model;
if (N_TRAIN) {   // labels for training, then the comparison on other images
  await badge('Training labels · by hand', 'polygon tool');
  await choose('#setSel', 'train');
  await openInList(train[0].name);
  await key('p');
  await outline(train, 'train');
  model = await fineTune(train.length);
  await badge('Pass 1 · by hand', 'polygon tool, images not used for training');
  await choose('#setSel', 'manual');
  await openInList(compare[0].name);
  await outline(compare, 'manual');
} else {
  await badge('Pass 1 · by hand', 'polygon tool');
  await choose('#setSel', 'manual');
  await openInList(compare[0].name);
  await key('p');
  await outline(compare, 'manual');
  model = await fineTune(compare.length);
}

// Pass 2: one click, corrected when needed
await badge('Pass 2 · click', `fine-tuned SAM 2 (${model})`);
await choose('#setSel', 'assist');
await openInList(compare[0].name);
await key('c');
for (const [k, im] of [...compare, ...extra].entries()) {
  await ready(im.name); mark(`assist ${im.name}`);
  if (k === compare.length) await badge('Pass 2 · click', N_TRAIN ? 'further images' : 'images the model has not seen');
  await js(`__sim.loadGt(${JSON.stringify(im.name)})`);
  await sleep(uni(PACE.look));
  await key(String(im.class_id));
  let [px, py] = im.inner, button = 'left', iou = 0;
  for (let n = 1; n <= PACE.maxClicks; n++) {
    const [sx, sy] = await imgToScr(px + gauss() * PACE.aimNoise, py + gauss() * PACE.aimNoise);
    await js(`window.__prev = S.draft && S.draft.rle; 0`);
    await moveTo(sx, sy); await sleep(0.12); await click(button);
    await until(`S.draft && S.draft.rle && S.draft.rle !== window.__prev && !S.draft.pending`, 15, 'a mask');
    await sleep(uni(PACE.check));
    const j = await js(`__sim.judge()`); iou = j.iou;
    if (iou >= PACE.goodEnough || !j.point) break;
    [px, py] = j.point; button = j.add ? 'left' : 'right';
  }
  mark(`  accepted at IoU ${iou.toFixed(2)}`);
  await key('Enter');
  await until(`!S.draft`, 5, 'the object to be accepted');
  await sleep(0.4);
  await key('f');
}
await sleep(1.2);

// The comparison
mark('stats');
await badge('Result', 'same images, both passes');
await clickOn('#btnStats');
await until(`document.querySelector('#dlg').open && document.querySelector('.headline')`, 15, 'the stats dialog');
const stats = await js(`get('/api/stats?' + q({ a: 'manual', b: 'assist' }))`);
await sleep(7);
mark('end');
await send('Page.stopScreencast');
await sleep(0.5);
writeFileSync(join(FRAMES, 'frames.json'), JSON.stringify({ width: W, height: H, frames, marks, pace: PACE, stats }));
console.log(`${frames.length} frames, ${(frames.at(-1).t - frames[0].t).toFixed(1)} s`);
ws.close(); chrome.kill();
