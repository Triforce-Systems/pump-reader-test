// Pump reader, in the browser: a digit detector (ONNX) runs on this device,
// then reader.js applies the app's rules. Photos never leave the device.
'use strict';

// The models on offer; each downloads (about 11 MB) only when chosen.
const MODELS = [
  { key: 'r5', label: 'Round 5 (newest, best)', url: 'model/pump_digits_r5.onnx', size: 10830080 },
  { key: 'r4', label: 'Round 4', url: 'model/pump_digits_r4.onnx', size: 10830241 },
];
const IN_W = 736, IN_H = 1280;          // the model's input, portrait
const CONF = 0.25, NMS_IOU = 0.7, MAX_DET = 300;
const MIN_LITERS = 8;
const RETRY_SCALES = [0.6, 0.45];       // close-ups are read again, shrunk
const RETRY_MIN_CONF = 0.4;             // ...and trusted only when sure
const TOO_CLOSE = 0.12;                 // digits this tall: a close-up
// Real pump prices seen in production orders (SAR / litre).
const PRICES = [1.79, 1.80, 1.82, 2.18, 2.19, 2.20, 2.21, 2.22, 2.23, 2.24, 2.33];
const NAMES = { '2.18': '91', '2.33': '95', '1.79': 'Diesel' };

const $ = (id) => document.getElementById(id);
const sessions = {};     // model key -> ready ONNX session
const loading = {};      // model key -> promise of its session
const modelOf = (key) => MODELS.find((m) => m.key === key) || MODELS[0];

async function loadModel(key) {
  const m = modelOf(key);
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  // One thread: GitHub Pages can't enable the cross-origin isolation that
  // threads need, and some phones fail to start otherwise.
  ort.env.wasm.numThreads = 1;
  const t0 = performance.now();
  const status = $('status');
  status.className = '';
  // Download with progress: 11 MB takes a while on mobile data.
  const res = await fetch(m.url);
  if (!res.ok) throw new Error(`the model did not download (HTTP ${res.status})`);
  const total = Number(res.headers.get('content-length')) || m.size;
  const chunks = [];
  let got = 0;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      status.textContent = `Downloading ${m.label}… ${Math.min(99, Math.round((got / total) * 100))}% (about 11 MB, once)`;
    }
  } else {
    chunks.push(new Uint8Array(await res.arrayBuffer()));
  }
  const bytes = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
  let at = 0;
  for (const c of chunks) { bytes.set(c, at); at += c.length; }
  status.textContent = `Starting ${m.label}…`;
  sessions[key] = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  status.textContent = `${m.label} ready (${(Math.round(performance.now() - t0) / 1000).toFixed(1)} s to load). Choose the fuel price, then take or upload photos.`;
  return sessions[key];
}

// The session for [key], loading it once; a failed load can be retried.
function ensureModel(key) {
  if (sessions[key]) return Promise.resolve(sessions[key]);
  if (!loading[key]) {
    loading[key] = loadModel(key).catch((e) => {
      delete loading[key];
      const status = $('status');
      status.className = 'error';
      status.innerHTML = '';
      status.append(`${modelOf(key).label} could not start on this device: ${e && e.message ? e.message : e}. `);
      const retry = document.createElement('button');
      retry.type = 'button';
      retry.className = 'retry';
      retry.textContent = 'Retry';
      retry.onclick = () => ensureModel(key).catch(() => {});
      status.append(retry);
      throw e;
    });
  }
  return loading[key];
}

// As the app does: the photo upright, shrunk to 1280 px on its long side.
async function loadPhoto(file) {
  const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const s = Math.min(1, 1280 / Math.max(bmp.width, bmp.height));
  const c = document.createElement('canvas');
  c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  return c;
}

// Digit boxes in photo coordinates. [scale] < 1 reads the photo shrunk
// inside a grey frame of its own size (a close-up's digits come back to the
// size the model knows).
async function detect(session, photo, scale = 1) {
  const W = photo.width, H = photo.height;
  // Letterbox into the model's input, grey (114) around, as in training.
  const r = Math.min(IN_W / W, IN_H / H) * scale;
  const w = Math.round(W * r), h = Math.round(H * r);
  const dx = (IN_W - w) / 2, dy = (IN_H - h) / 2;
  const c = document.createElement('canvas');
  c.width = IN_W; c.height = IN_H;
  const g = c.getContext('2d');
  g.fillStyle = 'rgb(114,114,114)';
  g.fillRect(0, 0, IN_W, IN_H);
  g.drawImage(photo, Math.round(dx - 0.1), Math.round(dy - 0.1), w, h);
  const px = g.getImageData(0, 0, IN_W, IN_H).data;
  const n = IN_W * IN_H;
  const input = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    input[i] = px[i * 4] / 255;
    input[n + i] = px[i * 4 + 1] / 255;
    input[2 * n + i] = px[i * 4 + 2] / 255;
  }
  const out = await session.run({ images: new ort.Tensor('float32', input, [1, 3, IN_H, IN_W]) });
  const o = out.output0.data;               // [1, 14, A]: cx, cy, w, h, 10 scores
  const A = out.output0.dims[2];
  const cand = [];
  let strongest = 0;                         // for the diagnostic line
  for (let a = 0; a < A; a++) {
    let best = 0, cls = -1;
    for (let k = 0; k < 10; k++) {
      const s = o[(4 + k) * A + a];
      if (s > best) { best = s; cls = k; }
    }
    if (best > strongest) strongest = best;
    if (best < CONF) continue;
    const cx = o[a], cy = o[A + a], bw = o[2 * A + a], bh = o[3 * A + a];
    const ox = Math.round(dx - 0.1), oy = Math.round(dy - 0.1);
    cand.push([(cx - bw / 2 - ox) / r, (cy - bh / 2 - oy) / r, (cx + bw / 2 - ox) / r, (cy + bh / 2 - oy) / r, cls, best]);
  }
  // Non-maximum suppression, per digit, as the model's exporter does.
  cand.sort((p, q) => q[5] - p[5]);
  const keep = [];
  const iou = (a, b) => {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
  };
  for (const d of cand) {
    if (keep.length >= MAX_DET) break;
    if (keep.every((k) => k[4] !== d[4] || iou(k, d) <= NMS_IOU)) keep.push(d);
  }
  keep.strongest = strongest;
  return keep;
}

function chosenPrices() {
  const typed = parseFloat($('customPrice').value);
  if (typed >= 0.3 && typed <= 50) return { prices: [Math.round(typed * 1000) / 1000], label: typed.toFixed(2) };
  const v = $('price').value;
  return v === 'any' ? { prices: PRICES, label: '' } : { prices: [parseFloat(v)], label: v };
}

// The display around the number rows found so far, as round 5 crops it:
// wide to the sides (a price beside the litres) and below (rows under the
// amount). Null when there is nothing to zoom on or it is most of the photo.
function zoomBox(dets, W, H) {
  const num = PumpReader.groupRows(dets).filter((r) => r.dets.length >= 3);
  if (!num.length) return null;
  const ds = num.flatMap((r) => r.dets);
  const hs = ds.map((d) => d[3] - d[1]).sort((a, b) => a - b);
  const mh = hs[Math.floor(hs.length / 2)];
  const x1 = Math.max(0, Math.min(...ds.map((d) => d[0])) - 3.5 * mh), x2 = Math.min(W, Math.max(...ds.map((d) => d[2])) + 3.5 * mh);
  const y1 = Math.max(0, Math.min(...ds.map((d) => d[1])) - 2.5 * mh), y2 = Math.min(H, Math.max(...ds.map((d) => d[3])) + 4.0 * mh);
  if ((x2 - x1) * (y2 - y1) > 0.6 * W * H) return null;
  return [Math.floor(x1), Math.floor(y1), Math.floor(x2), Math.floor(y2)];
}

// The photo read again zoomed on its digits (enlarged up to 4x, 1280 px on
// the long side); boxes come back in photo coordinates. On 3,209 held-out
// photos this read 42 more with round 5 and none wrong.
async function detectZoomed(session, photo, seen) {
  const box = zoomBox(seen, photo.width, photo.height);
  if (!box) return null;
  const [x1, y1, x2, y2] = box;
  const cw = x2 - x1, ch = y2 - y1;
  const s = Math.min(1280 / Math.max(cw, ch), 4.0);
  if (cw <= 0 || ch <= 0 || s < 1.15) return null;
  const c = document.createElement('canvas');
  c.width = Math.round(cw * s); c.height = Math.round(ch * s);
  const g = c.getContext('2d');
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = 'high';
  g.drawImage(photo, x1, y1, cw, ch, 0, 0, c.width, c.height);
  const dets = await detect(session, c);
  return dets.map((d) => [d[0] / s + x1, d[1] / s + y1, d[2] / s + x1, d[3] / s + y1, d[4], d[5]]);
}

async function readPhoto(photo, session) {
  const { prices, label } = chosenPrices();
  const t0 = performance.now();
  const first = await detect(session, photo);
  const strongest = first.strongest;
  let rows = PumpReader.groupRows(first);
  const plain = PumpReader.readDisplay(rows, { prices });
  let reading = PumpReader.readDisplay(rows, { prices, rejectAmbiguous: true });
  const twoScreens = plain !== null && reading === null;
  let small = null;
  if (reading && reading.liters < MIN_LITERS) { small = reading; reading = null; }
  const hs = rows.filter((r) => r.dets.length >= 3).flatMap((r) => r.dets.map((d) => d[3] - d[1])).sort((a, b) => a - b);
  const digitShare = hs.length ? hs[Math.floor(hs.length / 2)] / photo.height : 0;
  let zoomed = null, zoomedIn = false;
  if (!reading && !twoScreens) {
    const d2 = await detectZoomed(session, photo, first);
    if (d2) {
      const rows2 = PumpReader.groupRows(d2);
      const r2 = PumpReader.readDisplay(rows2, { prices, rejectAmbiguous: true, minLiters: MIN_LITERS });
      if (r2) { rows = rows2; reading = r2; small = null; zoomedIn = true; }
    }
  }
  if (!reading && !twoScreens) {
    for (const sc of RETRY_SCALES) {
      const rows2 = PumpReader.groupRows(await detect(session, photo, sc));
      const r2 = PumpReader.readDisplay(rows2, { prices, rejectAmbiguous: true, minLiters: MIN_LITERS });
      if (r2 && r2.rows.filter((i) => i >= 0).every((i) => rows2[i].minConf >= RETRY_MIN_CONF)) {
        rows = rows2; reading = r2; small = null; zoomed = sc;
        break;
      }
    }
  }
  const ms = Math.round(performance.now() - t0);
  let why = '';
  if (!reading) {
    if (twoScreens) why = 'Two different readings add up (two pump screens in the photo?), so the photo doesn\'t say which is the driver\'s.';
    else if (small) why = `The rows add up (${small.amount} = ${small.liters} L × ${small.price}) but under ${MIN_LITERS} L: likely a dropped digit.`;
    else if (!rows.length) why = 'No digits found.';
    else why = `No rows add up (amount = litres × price ${label ? 'at ' + label : 'at a real price'}).`;
    why += ' The app would ask the AI.';
  }
  const hint = !reading && digitShare > TOO_CLOSE
    ? `Too close: the digits are ${Math.round(digitShare * 100)}% of the photo's height (usually about 6%). Step back so the whole screen is inside the frame.`
    : '';
  return { rows, reading, why, hint, zoomed, zoomedIn, ms, single: prices.length === 1, strongest, size: `${photo.width}×${photo.height}` };
}

const COLORS = { amount: '#16a34a', liters: '#2563eb', price: '#ea580c' };
const ROLE_NAMES = { amount: 'Amount', liters: 'Litres', price: 'Price', ignored: 'Ignored (too few digits to be a number)' };

function draw(photo, rows, roles) {
  const c = document.createElement('canvas');
  const s = Math.min(1, 900 / Math.max(photo.width, photo.height));
  c.width = Math.round(photo.width * s); c.height = Math.round(photo.height * s);
  const g = c.getContext('2d');
  g.drawImage(photo, 0, 0, c.width, c.height);
  g.font = `bold ${Math.max(12, Math.round(c.width / 40))}px system-ui, sans-serif`;
  rows.forEach((row, i) => {
    const lone = row.dets.length < 3 && !(i in roles);
    const color = lone ? '#cbd5e1' : (COLORS[roles[i]] || '#94a3b8');
    g.strokeStyle = color; g.fillStyle = color;
    g.lineWidth = lone ? 1 : Math.max(2, c.width / 300);
    for (const d of row.dets) {
      g.strokeRect(d[0] * s, d[1] * s, (d[2] - d[0]) * s, (d[3] - d[1]) * s);
      if (!lone) g.fillText(String(d[4]), d[0] * s, Math.max(12, d[1] * s - 4));
    }
  });
  return c;
}

let done = 0, trusted = 0;
const fmt = (v) => Number(v).toFixed(2);

async function readOne(file) {
  const card = document.createElement('div');
  card.className = 'card';
  const key = $('model').value;
  card.innerHTML = `<div class="pic"></div><div class="info"><div class="name"></div><span class="badge wait">${sessions[key] ? 'Reading…' : 'Waiting for the model…'}</span></div>`;
  card.querySelector('.name').textContent = file.name;
  $('results').prepend(card);
  try {
    const session = await ensureModel(key);
    card.querySelector('.badge').textContent = 'Reading…';
    const photo = await loadPhoto(file);
    const r = await readPhoto(photo, session);
    const roles = {};
    if (r.reading) r.reading.rows.forEach((i, k) => { if (i >= 0) roles[i] = ['amount', 'liters', 'price'][k]; });
    card.querySelector('.pic').appendChild(draw(photo, r.rows, roles));
    const rowsHtml = r.rows.map((row, i) => {
      const role = roles[i] || (row.dets.length < 3 ? 'ignored' : '');
      return `<tr><td><i class="dot" style="background:${COLORS[role] || (role === 'ignored' ? '#cbd5e1' : '#94a3b8')}"></i>${ROLE_NAMES[role] || 'Other'}</td><td><b>${row.text}</b></td><td>lowest confidence ${row.minConf.toFixed(2)}</td></tr>`;
    }).join('');
    const rd = r.reading;
    card.querySelector('.info').innerHTML = `
      <div class="name"></div>
      ${rd
        ? `<span class="badge ok">✅ Trusted: amount = litres × price</span>
           <div class="nums">
             <div class="num"><span>Amount</span><b>${fmt(rd.amount)}</b><span>SAR</span></div>
             <div class="num"><span>Litres</span><b>${fmt(rd.liters)}</b><span>L</span></div>
             <div class="num"><span>Price</span><b>${fmt(rd.price)}</b><span>${rd.rows[2] !== -1 ? 'SAR/L' : r.single ? 'from the app (not on screen)' : 'a real price (not on screen)'}</span></div>
           </div>`
        : `<span class="badge no">❌ Not trusted</span><div class="why">${r.why}</div>`}
      ${r.zoomedIn ? '<div class="meta ok-text">🔍 Read on a second look, zoomed in on the digits.</div>' : ''}
      ${r.zoomed ? `<div class="meta ok-text">🔍 Read on a second try, with the photo shrunk to ${Math.round(r.zoomed * 100)}% (a close-up).</div>` : ''}
      ${r.hint ? `<div class="why hint">📏 ${r.hint}</div>` : ''}
      <table>${rowsHtml || '<tr><td>No digits found</td></tr>'}</table>
      <div class="meta">${modelOf(key).label} · ${r.ms} ms on this device · photo read at ${r.size} · strongest digit ${r.strongest.toFixed(2)}</div>`;
    card.querySelector('.name').textContent = file.name;
    done++; if (rd) trusted++;
    $('summary').textContent = `${done} photo${done > 1 ? 's' : ''}: ${trusted} trusted (read on the phone), ${done - trusted} would go to the AI`;
  } catch (e) {
    const b = card.querySelector('.badge');
    b.className = 'badge no';
    b.textContent = 'Error: ' + e.message;
  }
}

async function readAll(files) {
  for (const f of files) await readOne(f);
}

// The camera. A phone opens its own camera app (full-quality photo); a
// computer shows the webcam live, with a capture button.
const isPhone = () => matchMedia('(pointer: coarse)').matches;
let stream = null;

async function openLiveCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $('camera').click();
    return;
  }
  $('live').classList.add('open');
  $('liveMsg').textContent = 'Starting the camera…';
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
    $('liveVideo').srcObject = stream;
    $('liveMsg').textContent = 'Fit the whole pump screen in the picture, then capture.';
  } catch (e) {
    $('liveMsg').textContent = 'The camera could not start (' + (e.name || e.message) + '). Allow camera access for this page, or upload a photo instead.';
  }
}

function closeLiveCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  $('liveVideo').srcObject = null;
  $('live').classList.remove('open');
}

async function captureLive() {
  const v = $('liveVideo');
  if (!stream || !v.videoWidth) return;
  const c = document.createElement('canvas');
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  const blob = await new Promise((res) => c.toBlob(res, 'image/jpeg', 0.92));
  closeLiveCamera();
  const stamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  readAll([new File([blob], `camera ${stamp}.jpg`, { type: 'image/jpeg' })]);
}

window.addEventListener('DOMContentLoaded', () => {
  $('cameraBtn').onclick = () => (isPhone() ? $('camera').click() : openLiveCamera());
  $('camera').onchange = (e) => { readAll([...e.target.files]); e.target.value = ''; };
  $('liveShot').onclick = captureLive;
  $('liveClose').onclick = closeLiveCamera;
  $('price').innerHTML = '<option value="any">Any real pump price (looser than the app)</option>' +
    PRICES.map((p) => `<option value="${p}">${p.toFixed(2)} SAR/L${NAMES[p.toFixed(2)] ? ' (' + NAMES[p.toFixed(2)] + ')' : ''}</option>`).join('');
  $('files').onchange = (e) => { readAll([...e.target.files]); e.target.value = ''; };
  const drop = $('drop');
  ['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.style.opacity = 0.7; }));
  ['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.style.opacity = 1; }));
  drop.addEventListener('drop', (e) => readAll([...e.dataTransfer.files].filter((f) => f.type.startsWith('image/'))));
  $('model').innerHTML = MODELS.map((m) => `<option value="${m.key}">${m.label}</option>`).join('');
  $('model').onchange = () => ensureModel($('model').value).catch(() => {});
  ensureModel($('model').value).catch(() => {});
});
