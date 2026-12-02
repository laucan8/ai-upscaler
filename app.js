/* AI Upscaler Foto — 100% client-side Real-ESRGAN x4plus (ONNX Runtime Web).
 * Tidak ada backend, tidak ada upload. Lihat README.md untuk detail.
 */
(() => {
  'use strict';

  // ---------------------------------------------------------------- config
  const APP_VERSION = '1.0.0';
  const ORT_VERSION = '1.31.1';
  const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  const MODEL_URL = 'models/realesrgan-x4plus.onnx';
  const MODEL_CACHE = 'ai-upscaler-model-x4plus-fp32-v1';
  const MODEL_BYTES_HINT = 67051618;
  const TARGET_PIXELS_16MP = 16000000;
  const UA = navigator.userAgent || '';
  const IS_IOS = /iP(hone|ad|od)/.test(UA) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  const IS_MOBILE = IS_IOS || /Android|Mobile/i.test(UA);
  const MAX_CANVAS_AREA = IS_IOS ? 16777216 : 268435456;
  const MAX_CANVAS_SIDE = IS_IOS ? 16384 : 32767;

  // Reference output of the official model for a fixed 16x16 pattern (computed with
  // PyTorch/onnxruntime from the official weights). Used to reject backends that load
  // the model but compute garbage (e.g. broken GPU drivers / low-precision WebGL).
  const SELFTEST = {
    means: [0.45088, 0.48724, 0.57608],
    samples: [[0, 5, 9, 0.48247], [0, 20, 40, 0.64815], [0, 33, 17, 0.51354], [0, 50, 60, 0.43312], [0, 63, 0, 0.61212],
      [1, 5, 9, 0.49388], [1, 20, 40, 0.60254], [1, 33, 17, 0.44911], [1, 50, 60, 0.52762], [1, 63, 0, 0.4976],
      [2, 5, 9, 0.53139], [2, 20, 40, 0.58739], [2, 33, 17, 0.53547], [2, 50, 60, 0.58042], [2, 63, 0, 0.58336]],
    tol: 0.03,
  };

  // ------------------------------------------------------------ URL params
  const params = new URLSearchParams(location.search);
  const intParam = (k, lo, hi) => {
    const v = parseInt(params.get(k), 10);
    return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : null;
  };
  const cfg = {
    backend: (params.get('backend') || 'auto').toLowerCase(), // auto|webgpu|webgl|wasm|fallback
    tile: intParam('tile', 64, 512),
    pad: intParam('pad', 4, 32) ?? 12,
    maxAiPixels: (() => {
      const v = parseFloat(params.get('maxai'));
      return (Number.isFinite(v) && v > 0 ? v : (IS_MOBILE ? 2.2 : 4.2)) * 1e6;
    })(),
    autostart: params.get('autostart') === '1',
  };

  // --------------------------------------------------------------- elements
  const $ = (id) => document.getElementById(id);
  const el = {
    body: document.body,
    input: $('file-input'), drop: $('dropzone'), mode: $('scale-select'), quality: $('quality-input'),
    color: $('color-check'), start: $('start-btn'), cancel: $('cancel-btn'), clear: $('clear-btn'),
    status: $('status'), engineInfo: $('engine-info'), results: $('results'), empty: $('results-empty'),
    zip: $('download-all-btn'), bar: $('progress-bar'), pct: $('progress-text'), elapsed: $('elapsed'), eta: $('eta'),
  };

  // apply URL presets: ?scale=2|4  ?mode=16mp|scale  ?quality=95  ?color=0|1
  (() => {
    const mode = (params.get('mode') || '').toLowerCase();
    const scale = params.get('scale');
    if (mode === '16mp' || mode === 'target' || scale === '16mp') el.mode.value = '16mp';
    else if (scale === '2' || scale === '4') el.mode.value = scale;
    const q = intParam('quality', 50, 100);
    if (q) el.quality.value = String(q);
    if (params.get('color') === '0') el.color.checked = false;
  })();

  // ----------------------------------------------------------------- utils
  const fmtBytes = (n) => n >= 1e6 ? `${(n / 1e6).toFixed(2)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`;
  const fmtTime = (ms) => {
    const s = Math.max(0, Math.round(ms / 1000));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    return h ? `${h}:${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}` : `${m}:${String(r).padStart(2, '0')}`;
  };
  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const BACKEND_LABEL = { webgpu: 'WebGPU', webgl: 'WebGL', wasm: 'CPU/WASM' };
  class CancelError extends Error { constructor() { super('Dibatalkan'); this.name = 'CancelError'; } }

  // Yield to the event loop without timer throttling (MessageChannel is not clamped in background tabs).
  const yieldUI = (() => {
    const ch = new MessageChannel(); const q = [];
    ch.port1.onmessage = () => { const r = q.shift(); if (r) r(); };
    return () => new Promise((r) => { q.push(r); ch.port2.postMessage(0); });
  })();

  function withTimeout(promise, ms, msg) {
    let t;
    return Promise.race([promise, new Promise((_, rej) => { t = setTimeout(() => rej(new Error(msg)), ms); })])
      .finally(() => clearTimeout(t));
  }

  function setStatus(msg, isError = false) {
    el.status.textContent = msg;
    el.status.classList.toggle('error', !!isError);
  }

  function loadScript(src, timeoutMs) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      const t = setTimeout(() => { s.remove(); reject(new Error(`timeout memuat ${src}`)); }, timeoutMs);
      s.src = src; s.async = true; s.crossOrigin = 'anonymous';
      s.onload = () => { clearTimeout(t); resolve(); };
      s.onerror = () => { clearTimeout(t); s.remove(); reject(new Error(`gagal memuat ${src}`)); };
      document.head.appendChild(s);
    });
  }

  // ------------------------------------------------------------ resampling
  // Separable resampler with proper antialiasing (kernel stretched when downscaling).
  function kCubic(x) { // Keys a = -0.5 (Catmull-Rom), the classic "high-quality bicubic"
    x = Math.abs(x);
    if (x < 1) return 1.5 * x * x * x - 2.5 * x * x + 1;
    if (x < 2) return -0.5 * x * x * x + 2.5 * x * x - 4 * x + 2;
    return 0;
  }
  function kLanczos3(x) {
    x = Math.abs(x);
    if (x < 1e-7) return 1;
    if (x >= 3) return 0;
    const px = Math.PI * x;
    return (3 * Math.sin(px) * Math.sin(px / 3)) / (px * px);
  }
  const CUBIC = { fn: kCubic, r: 2 };
  const LANCZOS3 = { fn: kLanczos3, r: 3 };

  function makeTable(srcN, dstN, kernel) {
    const off = new Int32Array(dstN + 1), minI = new Int32Array(dstN), maxI = new Int32Array(dstN);
    const idx = [], wts = [];
    if (srcN === dstN) {
      for (let i = 0; i < dstN; i++) { off[i] = i; idx.push(i); wts.push(1); minI[i] = maxI[i] = i; }
      off[dstN] = dstN;
      return { off, idx: Int32Array.from(idx), w: Float32Array.from(wts), minI, maxI };
    }
    const scale = dstN / srcN, f = Math.max(1, 1 / scale), support = kernel.r * f;
    for (let i = 0; i < dstN; i++) {
      const center = (i + 0.5) / scale - 0.5;
      const lo = Math.ceil(center - support), hi = Math.floor(center + support);
      off[i] = idx.length;
      let sum = 0, mn = srcN, mx = 0;
      const start = idx.length;
      for (let j = lo; j <= hi; j++) {
        const w = kernel.fn((j - center) / f);
        if (Math.abs(w) < 1e-9) continue;
        const jj = j < 0 ? 0 : j >= srcN ? srcN - 1 : j;
        idx.push(jj); wts.push(w); sum += w;
        if (jj < mn) mn = jj; if (jj > mx) mx = jj;
      }
      if (idx.length === start) { const jj = clamp(Math.round(center), 0, srcN - 1); idx.push(jj); wts.push(1); sum = 1; mn = mx = jj; }
      for (let k = start; k < idx.length; k++) wts[k] /= sum;
      minI[i] = mn; maxI[i] = mx;
    }
    off[dstN] = idx.length;
    return { off, idx: Int32Array.from(idx), w: Float32Array.from(wts), minI, maxI };
  }

  // Streaming resampler: accepts source rows in order (Float32 RGB interleaved), emits destination
  // rows in order as soon as all source rows they depend on have arrived. Memory = a few rows.
  class StreamResampler {
    constructor(sw, sh, dw, dh, kernel, onRow) {
      this.sw = sw; this.dw = dw; this.dh = dh; this.onRow = onRow;
      this.h = makeTable(sw, dw, kernel); this.v = makeTable(sh, dh, kernel);
      this.rows = new Map(); this.next = 0; this.out = new Float32Array(dw * 3);
    }
    push(y, src) {
      const { off, idx, w } = this.h, dw = this.dw, row = new Float32Array(dw * 3);
      for (let i = 0; i < dw; i++) {
        let r = 0, g = 0, b = 0;
        for (let k = off[i], e = off[i + 1]; k < e; k++) {
          const j = idx[k] * 3, ww = w[k];
          r += src[j] * ww; g += src[j + 1] * ww; b += src[j + 2] * ww;
        }
        const o = i * 3; row[o] = r; row[o + 1] = g; row[o + 2] = b;
      }
      this.rows.set(y, row);
      const v = this.v;
      while (this.next < this.dh && v.maxI[this.next] <= y) this.emit(this.next++);
      if (this.next < this.dh) {
        const m = v.minI[this.next];
        for (const k of this.rows.keys()) if (k < m) this.rows.delete(k);
      } else this.rows.clear();
    }
    emit(dy) {
      const { off, idx, w } = this.v, out = this.out, n = out.length;
      out.fill(0);
      for (let k = off[dy], e = off[dy + 1]; k < e; k++) {
        const row = this.rows.get(idx[k]), ww = w[k];
        for (let i = 0; i < n; i++) out[i] += row[i] * ww;
      }
      this.onRow(dy, out);
    }
  }

  // Resample a full RGBA8 image into a destination RGBA8 buffer.
  async function resampleRGBA(src, sw, sh, dst, dw, dh, kernel, onProgress) {
    const rs = new StreamResampler(sw, sh, dw, dh, kernel, (dy, row) => {
      let p = dy * dw * 4;
      for (let i = 0, n = dw * 3; i < n; i += 3, p += 4) {
        dst[p] = row[i]; dst[p + 1] = row[i + 1]; dst[p + 2] = row[i + 2]; dst[p + 3] = 255;
      }
    });
    const tmp = new Float32Array(sw * 3);
    for (let y = 0; y < sh; y++) {
      for (let x = 0, p = y * sw * 4, o = 0; x < sw; x++, p += 4, o += 3) { tmp[o] = src[p]; tmp[o + 1] = src[p + 1]; tmp[o + 2] = src[p + 2]; }
      rs.push(y, tmp);
      if ((y & 63) === 63) { if (onProgress) onProgress(y / sh); await yieldUI(); }
    }
  }

  // Unsharp mask on luma only (keeps colours), processed in strips to bound memory.
  async function unsharpLuma(rgba, w, h, sigma, amount, threshold) {
    const r = Math.ceil(sigma * 3), kn = 2 * r + 1, kern = new Float32Array(kn);
    let s = 0;
    for (let i = 0; i < kn; i++) { const x = i - r; kern[i] = Math.exp(-(x * x) / (2 * sigma * sigma)); s += kern[i]; }
    for (let i = 0; i < kn; i++) kern[i] /= s;
    const Y = new Float32Array(w * h);
    for (let i = 0, p = 0; i < w * h; i++, p += 4) Y[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
    const STRIP = 256, tmp = new Float32Array((STRIP + 2 * r) * w);
    for (let s0 = 0; s0 < h; s0 += STRIP) {
      const s1 = Math.min(h, s0 + STRIP), a0 = Math.max(0, s0 - r), a1 = Math.min(h, s1 + r);
      for (let y = a0; y < a1; y++) { // horizontal blur
        const base = y * w, tb = (y - a0) * w;
        for (let x = 0; x < w; x++) {
          let acc = 0;
          for (let k = -r; k <= r; k++) { const xx = x + k < 0 ? 0 : x + k >= w ? w - 1 : x + k; acc += Y[base + xx] * kern[k + r]; }
          tmp[tb + x] = acc;
        }
      }
      for (let y = s0; y < s1; y++) { // vertical blur + apply
        for (let x = 0; x < w; x++) {
          let acc = 0;
          for (let k = -r; k <= r; k++) { const yy = clamp(y + k, a0, a1 - 1); acc += tmp[(yy - a0) * w + x] * kern[k + r]; }
          const i = y * w + x, d = Y[i] - acc;
          if (Math.abs(d) <= threshold) continue;
          const delta = amount * d, p = i * 4;
          rgba[p] += delta; rgba[p + 1] += delta; rgba[p + 2] += delta;
        }
      }
      await yieldUI();
    }
  }

  // --------------------------------------------------------------- engine
  let enginePromise = null;
  let engine = null; // resolved engine
  let modelInfo = '';

  // Software GPU emulation (SwiftShader, llvmpipe, Microsoft Basic Render) is far slower than WASM: skip it.
  const SOFTWARE_GPU = /swiftshader|llvmpipe|softpipe|software|basic render|lavapipe/i;
  const skipped = [];

  function webglInfo() {
    try {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2') || c.getContext('webgl');
      if (!gl) return null;
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      const renderer = String(dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
      const ext = gl.getExtension('WEBGL_lose_context'); if (ext) ext.loseContext();
      return { renderer };
    } catch { return null; }
  }

  async function backendPlan() {
    if (cfg.backend !== 'auto') return [cfg.backend];
    const plan = [];
    try {
      if (navigator.gpu) {
        const a = await withTimeout(navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }), 10000, 'timeout adapter');
        if (a) {
          const info = a.info || {};
          const desc = `${info.vendor || ''} ${info.architecture || ''} ${info.description || ''}`;
          if (a.isFallbackAdapter || info.isFallbackAdapter || SOFTWARE_GPU.test(desc)) skipped.push(`WebGPU (emulasi software: ${desc.trim()})`);
          else plan.push('webgpu');
        }
      }
    } catch { /* no WebGPU */ }
    const gl = webglInfo();
    if (gl) {
      if (SOFTWARE_GPU.test(gl.renderer)) skipped.push(`WebGL (emulasi software: ${gl.renderer})`);
      else plan.push('webgl');
    }
    plan.push('wasm');
    return plan;
  }

  async function fetchModel(onProgress) {
    const abs = new URL(MODEL_URL, location.href).href;
    let cache = null;
    try { if ('caches' in self) cache = await caches.open(MODEL_CACHE); } catch { cache = null; }
    if (cache) {
      try {
        const hit = await cache.match(abs);
        if (hit) {
          const buf = new Uint8Array(await hit.arrayBuffer());
          if (buf.byteLength > 1e6 && buf[0] === 0x08) return { buf, cached: true };
        }
      } catch { /* ignore cache errors */ }
    }
    const ctrl = new AbortController();
    let stall;
    const kick = () => { clearTimeout(stall); stall = setTimeout(() => ctrl.abort(), 60000); };
    kick();
    try {
      const res = await fetch(MODEL_URL, { signal: ctrl.signal, cache: 'default' });
      if (!res.ok) throw new Error(`HTTP ${res.status} untuk ${MODEL_URL}`);
      const total = Number(res.headers.get('content-length')) || MODEL_BYTES_HINT;
      let buf;
      if (res.body && res.body.getReader) {
        const reader = res.body.getReader(); const chunks = []; let got = 0;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          kick(); chunks.push(value); got += value.byteLength; onProgress(got, Math.max(total, got));
        }
        buf = new Uint8Array(got); let o = 0;
        for (const c of chunks) { buf.set(c, o); o += c.byteLength; }
      } else {
        buf = new Uint8Array(await res.arrayBuffer());
      }
      if (buf.byteLength < 1e6 || buf[0] !== 0x08) {
        throw new Error(`file model tidak valid (${fmtBytes(buf.byteLength)}). Jika memakai Git LFS, upload file aslinya.`);
      }
      if (cache) { try { await cache.put(abs, new Response(buf, { headers: { 'Content-Type': 'application/octet-stream' } })); } catch { /* quota */ } }
      return { buf, cached: false };
    } catch (e) {
      if (e.name === 'AbortError') throw new Error('unduhan model macet > 60 detik');
      throw e;
    } finally { clearTimeout(stall); }
  }

  async function selfTest(session) {
    const n = 16, x = new Float32Array(3 * n * n);
    for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) x[c * n * n + i * n + j] = ((i * 7 + j * 13 + c * 29) % 64) / 63;
    const res = await withTimeout(session.run({ [session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, n, n]) }), 180000, 'self-test timeout');
    const t = res[session.outputNames[0]];
    const d = typeof t.getData === 'function' ? await t.getData() : t.data;
    if (t.dims.join('x') !== '1x3x64x64') throw new Error(`dimensi output salah ${t.dims}`);
    let worst = 0;
    for (let c = 0; c < 3; c++) {
      let s = 0; for (let k = 0; k < 4096; k++) s += d[c * 4096 + k];
      worst = Math.max(worst, Math.abs(s / 4096 - SELFTEST.means[c]));
    }
    for (const [c, yy, xx, v] of SELFTEST.samples) worst = Math.max(worst, Math.abs(d[c * 4096 + yy * 64 + xx] - v));
    if (t.dispose) t.dispose();
    if (!(worst <= SELFTEST.tol)) throw new Error(`self-test gagal (selisih ${worst.toFixed(4)})`);
    return worst;
  }

  function defaultTile(backend) {
    if (cfg.tile) return cfg.tile;
    if (backend === 'webgpu') return IS_MOBILE ? 128 : 192;
    return 128;
  }

  async function initEngine() {
    if (cfg.backend === 'fallback') return { ok: false, reason: 'mode non-AI dipaksa lewat parameter URL (backend=fallback)' };
    try {
      if (!window.ort) { setStatus('Memuat ONNX Runtime…'); await loadScript(ORT_BASE + 'ort.all.min.js', 45000); }
      if (!window.ort) throw new Error('objek ort tidak tersedia');
    } catch (e) {
      return { ok: false, reason: `ONNX Runtime gagal dimuat dari CDN (${e.message})` };
    }
    let model;
    try {
      model = await fetchModel((got, total) => setStatus(`Mengunduh model AI (sekali saja)… ${fmtBytes(got)} / ${fmtBytes(total)} (${Math.min(100, Math.round(got / total * 100))}%)`));
    } catch (e) {
      return { ok: false, reason: `model AI gagal diunduh: ${e.message}` };
    }
    modelInfo = `${fmtBytes(model.buf.byteLength)}${model.cached ? ', dari cache' : ''}`;
    const plan = await backendPlan();
    try {
      ort.env.logLevel = 'error';
      ort.env.wasm.wasmPaths = ORT_BASE;
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      // Run CPU inference in a worker so the page stays responsive — only possible when WASM is the first choice.
      ort.env.wasm.proxy = plan[0] === 'wasm';
      if (ort.env.webgpu) ort.env.webgpu.powerPreference = 'high-performance';
    } catch { /* env not configurable */ }
    const errors = [];
    for (let i = 0; i < plan.length; i++) {
      const b = plan[i];
      if (!BACKEND_LABEL[b]) { errors.push(`backend tidak dikenal: ${b}`); continue; }
      setStatus(`Menyiapkan mesin AI (${BACKEND_LABEL[b]})…`);
      let session = null;
      try {
        const bytes = i === plan.length - 1 ? model.buf : model.buf.slice(0);
        session = await withTimeout(ort.InferenceSession.create(bytes, { executionProviders: [b], graphOptimizationLevel: 'all' }), 180000, 'timeout membuat sesi');
        const err = await selfTest(session);
        return { ok: true, session, backend: b, tile: defaultTile(b), selftestErr: err, failures: 0 };
      } catch (e) {
        errors.push(`${BACKEND_LABEL[b]}: ${e && e.message ? e.message : e}`);
        try { if (session) await session.release(); } catch { /* ignore */ }
      }
    }
    return { ok: false, reason: `semua backend AI gagal — ${errors.join(' | ')}` };
  }

  function ensureEngine() {
    if (!enginePromise) {
      enginePromise = initEngine().then((e) => {
        engine = e;
        el.body.dataset.engine = e.ok ? e.backend : 'fallback';
        el.engineInfo.textContent = (e.ok
          ? `Mesin AI: ${BACKEND_LABEL[e.backend]} · RealESRGAN_x4plus (${modelInfo}) · tile ${e.tile}px`
          : `Mesin AI tidak tersedia → memakai fallback (non-AI). Alasan: ${e.reason}`)
          + (skipped.length ? ` · dilewati: ${skipped.join(', ')}` : '')
          + (e.ok && e.backend === 'wasm' ? ' · Mode CPU: sangat lambat (bisa puluhan menit per foto). Pakai Chrome/Edge/Safari terbaru dengan GPU untuk hasil cepat.' : '');
        return e;
      });
    }
    return enginePromise;
  }

  // --------------------------------------------------------- AI inference
  function ramp(t, a, b, pad, hasPrev, hasNext) {
    let w = 1;
    if (hasPrev) w *= clamp((t - (a - pad)) / (2 * pad), 0, 1);
    if (hasNext) w *= clamp(((b + pad) - t) / (2 * pad), 0, 1);
    return w;
  }
  const bounds = (n, parts) => Array.from({ length: parts + 1 }, (_, i) => Math.round((i * n) / parts));

  async function runTile(session, data, w, h, timeoutMs) {
    const input = new ort.Tensor('float32', data, [1, 3, h, w]);
    const res = await withTimeout(session.run({ [session.inputNames[0]]: input }), timeoutMs,
      `inferensi satu tile > ${Math.round(timeoutMs / 1000)} dtk (timeout)`);
    const t = res[session.outputNames[0]];
    const d = typeof t.getData === 'function' ? await t.getData() : t.data;
    if (t.dims[2] !== h * 4 || t.dims[3] !== w * 4) throw new Error(`output tile berdimensi salah ${t.dims}`);
    return { d, dispose: () => { try { if (t.dispose) t.dispose(); } catch { /* ignore */ } } };
  }

  // Tiled 4x inference with linear feather blending in the overlaps. Rows of the 4x result are
  // streamed (in order) into `sink.push(y, rgbFloatRow)` as soon as no later tile can touch them.
  async function tiledInference(eng, src, W, H, tile, pad, sink, onTile, checkCancel) {
    const nx = Math.ceil(W / tile), ny = Math.ceil(H / tile);
    const bx = bounds(W, nx), by = bounds(H, ny);
    let maxSx = 0, maxSy = 0;
    for (let i = 0; i < nx; i++) maxSx = Math.max(maxSx, bx[i + 1] - bx[i]);
    for (let i = 0; i < ny; i++) maxSy = Math.max(maxSy, by[i + 1] - by[i]);
    const winW = Math.min(W, maxSx + 2 * pad), winH = Math.min(H, maxSy + 2 * pad); // fixed window → one shape
    const OW = 4 * W, ow = 4 * winW, oh = 4 * winH, plane = ow * oh;
    const total = nx * ny; let done = 0, emitNext = 0, sumMs = 0;
    const rows = new Map(), pool = [];
    const getRow = (y) => {
      let r = rows.get(y);
      if (!r) { r = pool.pop() || new Float32Array(OW * 3); r.fill(0); rows.set(y, r); }
      return r;
    };
    const wxArr = new Float32Array(ow);
    for (let r = 0; r < ny; r++) {
      const y0 = by[r], y1 = by[r + 1], wy0 = clamp(y0 - pad, 0, H - winH);
      for (let c = 0; c < nx; c++) {
        checkCancel();
        const x0 = bx[c], x1 = bx[c + 1], wx0 = clamp(x0 - pad, 0, W - winW);
        const data = new Float32Array(3 * winW * winH), pl = winW * winH;
        for (let yy = 0; yy < winH; yy++) {
          let p = ((wy0 + yy) * W + wx0) * 4, o = yy * winW;
          for (let xx = 0; xx < winW; xx++, p += 4, o++) {
            data[o] = src[p] / 255; data[pl + o] = src[p + 1] / 255; data[2 * pl + o] = src[p + 2] / 255;
          }
        }
        const t0 = performance.now();
        liveTile = { k: done + 1, total, start: t0, backend: eng.backend };
        const avg = done ? sumMs / done : 0;
        const timeout = eng.backend === 'wasm' ? Math.max(900000, avg * 6) : Math.max(180000, avg * 10);
        let out;
        try { out = await runTile(eng.session, data, winW, winH, timeout); } finally { liveTile = null; }
        const ms = performance.now() - t0; sumMs += ms;
        const ox0 = 4 * wx0, oy0 = 4 * wy0, d = out.d;
        for (let k = 0; k < ow; k++) wxArr[k] = ramp((ox0 + k + 0.5) / 4, x0, x1, pad, c > 0, c < nx - 1);
        for (let ry = 0; ry < oh; ry++) {
          const Y = oy0 + ry, wy = ramp((Y + 0.5) / 4, y0, y1, pad, r > 0, r < ny - 1);
          if (wy <= 0) continue;
          const acc = getRow(Y), base = ry * ow;
          for (let k = 0; k < ow; k++) {
            const wgt = wxArr[k] * wy;
            if (wgt <= 0) continue;
            const j = (ox0 + k) * 3, i = base + k;
            acc[j] += wgt * d[i]; acc[j + 1] += wgt * d[plane + i]; acc[j + 2] += wgt * d[2 * plane + i];
          }
        }
        out.dispose();
        done++;
        onTile(done, total, ms, sumMs / done);
        await yieldUI();
      }
      const limit = r === ny - 1 ? 4 * H : 4 * (y1 - pad);
      while (emitNext < limit) {
        const row = rows.get(emitNext);
        if (!row) throw new Error(`internal: baris ${emitNext} tidak terisi`);
        sink.push(emitNext, row);
        rows.delete(emitNext); pool.push(row); emitNext++;
      }
      await yieldUI();
    }
  }

  // Y from the AI result, Cb/Cr from the bicubic upscale already in `dst` (BT.601 full range, as JPEG).
  function mergeRow(dst, TW, dy, row, preserveColor) {
    let p = dy * TW * 4;
    for (let i = 0, n = TW * 3; i < n; i += 3, p += 4) {
      const r = row[i] * 255, g = row[i + 1] * 255, b = row[i + 2] * 255;
      if (preserveColor) {
        const Y = 0.299 * r + 0.587 * g + 0.114 * b;
        const br = dst[p], bg = dst[p + 1], bb = dst[p + 2];
        const cb = -0.168736 * br - 0.331264 * bg + 0.5 * bb;
        const cr = 0.5 * br - 0.418688 * bg - 0.081312 * bb;
        dst[p] = Y + 1.402 * cr; dst[p + 1] = Y - 0.344136 * cb - 0.714136 * cr; dst[p + 2] = Y + 1.772 * cb;
      } else { dst[p] = r; dst[p + 1] = g; dst[p + 2] = b; }
    }
  }

  // ------------------------------------------------------------ JPEG out
  async function stripJpegMetadata(blob) {
    const b = new Uint8Array(await blob.arrayBuffer());
    if (b[0] !== 0xFF || b[1] !== 0xD8) return blob;
    const parts = [b.subarray(0, 2)];
    let i = 2;
    while (i + 3 < b.length) {
      if (b[i] !== 0xFF) return blob; // unexpected layout: keep encoder output untouched
      const m = b[i + 1];
      if (m === 0xFF) { i++; continue; }
      if (m === 0xDA) { parts.push(b.subarray(i)); return new Blob(parts, { type: 'image/jpeg' }); }
      if (m === 0x01 || (m >= 0xD0 && m <= 0xD8)) { parts.push(b.subarray(i, i + 2)); i += 2; continue; }
      const len = (b[i + 2] << 8) | b[i + 3], seg = b.subarray(i, i + 2 + len);
      const isJfif = m === 0xE0 && seg[4] === 0x4A && seg[5] === 0x46 && seg[6] === 0x49 && seg[7] === 0x46;
      const drop = (m >= 0xE0 && m <= 0xEF && !isJfif) || m === 0xFE; // APPn (EXIF/ICC/XMP…) and comments
      if (!drop) parts.push(seg);
      i += 2 + len;
    }
    return blob;
  }

  async function encodeJpeg(rgba, w, h, quality) {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    const ctx = c.getContext('2d');
    if (!ctx) throw new Error('kanvas tidak bisa dibuat (memori tidak cukup)');
    ctx.putImageData(new ImageData(rgba, w, h), 0, 0);
    const blob = await new Promise((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error('encode JPEG gagal (kanvas terlalu besar/memori habis)'))), 'image/jpeg', quality / 100));
    const tw = 144, th = Math.max(1, Math.round((144 * h) / w));
    const t = document.createElement('canvas'); t.width = tw; t.height = th;
    const tctx = t.getContext('2d'); tctx.imageSmoothingQuality = 'high'; tctx.drawImage(c, 0, 0, tw, th);
    const thumb = t.toDataURL('image/jpeg', 0.8);
    c.width = c.height = 0; t.width = t.height = 0; // free memory early (important on iOS)
    return { blob: await stripJpegMetadata(blob), thumb };
  }

  // ------------------------------------------------------------- decoding
  async function decodeImage(file) {
    let src = null;
    try { src = await createImageBitmap(file, { imageOrientation: 'from-image', colorSpaceConversion: 'default' }); } catch { /* try next */ }
    if (!src) { try { src = await createImageBitmap(file); } catch { /* try next */ } }
    if (!src) {
      const url = URL.createObjectURL(file);
      try {
        src = await new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = () => rej(new Error('format gambar tidak didukung browser')); im.src = url; });
        await (src.decode ? src.decode().catch(() => {}) : Promise.resolve());
      } finally { setTimeout(() => URL.revokeObjectURL(url), 1000); }
    }
    const w = src.naturalWidth || src.width, h = src.naturalHeight || src.height;
    if (!w || !h) throw new Error('gambar kosong / tidak terbaca');
    if (w * h > MAX_CANVAS_AREA || w > MAX_CANVAS_SIDE || h > MAX_CANVAS_SIDE) throw new Error(`gambar input ${w}×${h} melebihi batas kanvas browser ini`);
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, w, h); // flatten transparency onto white (JPEG has no alpha)
    ctx.drawImage(src, 0, 0);
    const data = ctx.getImageData(0, 0, w, h).data;
    if (src.close) src.close();
    c.width = c.height = 0;
    return { data, w, h };
  }

  function computeTarget(mode, w, h) {
    if (mode === '2') return [2 * w, 2 * h];
    if (mode === '4') return [4 * w, 4 * h];
    const ar = w / h; // keep aspect: smallest WxH with W*H >= 16,000,000 (4000x4000 for 1:1, 4899x3266 for 3:2)
    for (let W = Math.ceil(Math.sqrt(TARGET_PIXELS_16MP * ar)); ; W++) {
      const H = Math.round(W / ar);
      if (W * H >= TARGET_PIXELS_16MP) return [W, H];
    }
  }

  // ------------------------------------------------------------ the queue
  const items = [];
  let liveTile = null, currentName = '';
  let running = false, cancelRequested = false, cancelReject = null, runStart = 0, tick = null, wakeLock = null;
  let runTotal = 0, runDone = 0;

  function addFiles(list) {
    const files = Array.from(list || []).filter((f) => (f.type && f.type.startsWith('image/')) || /\.(jpe?g|png|webp|avif|gif|bmp|tiff?|heic|heif)$/i.test(f.name));
    if (!files.length) { setStatus('Tidak ada file gambar yang valid.', true); return; }
    for (const f of files) items.push(makeItem(f));
    refreshButtons();
    setStatus(`${files.length} file ditambahkan. Total antrean: ${items.filter((i) => i.state === 'queued').length}. Klik "Mulai Upscale".`);
    if (cfg.autostart && !running) start();
  }

  function makeItem(file) {
    const li = document.createElement('li');
    li.className = 'item';
    li.innerHTML = '<img class="thumb" alt=""><div class="item-body"><div class="item-name"></div><div class="item-state"></div><div class="item-meta"></div><progress class="item-progress" max="100" value="0" hidden></progress><div class="item-actions"></div></div>';
    const item = {
      file, li, state: 'queued', progress: 0, result: null,
      nameEl: li.querySelector('.item-name'), stateEl: li.querySelector('.item-state'), metaEl: li.querySelector('.item-meta'),
      barEl: li.querySelector('.item-progress'), actEl: li.querySelector('.item-actions'), thumbEl: li.querySelector('.thumb'),
    };
    item.nameEl.textContent = file.name;
    item.metaEl.textContent = fmtBytes(file.size);
    item.previewUrl = URL.createObjectURL(file);
    item.thumbEl.decoding = 'async'; item.thumbEl.loading = 'lazy'; item.thumbEl.src = item.previewUrl;
    item.thumbEl.onerror = () => { item.thumbEl.removeAttribute('src'); };
    li.dataset.filename = file.name;
    const rm = document.createElement('button');
    rm.type = 'button'; rm.className = 'btn btn-ghost remove-btn'; rm.textContent = 'Hapus';
    rm.setAttribute('aria-label', `Hapus ${file.name} dari antrean`);
    rm.addEventListener('click', () => { if (item.state === 'processing') return; const k = items.indexOf(item); if (k >= 0) items.splice(k, 1); if (item.result) URL.revokeObjectURL(item.result.url); if (item.previewUrl) URL.revokeObjectURL(item.previewUrl); li.remove(); refreshButtons(); });
    item.actEl.appendChild(rm);
    setItemState(item, 'queued');
    el.results.appendChild(li);
    el.empty.hidden = true;
    return item;
  }

  function setItemState(item, state, text) {
    item.state = state;
    item.li.dataset.state = state;
    const labels = { queued: 'Antre', processing: 'Memproses', done: 'Selesai', failed: 'Gagal', cancelled: 'Dibatalkan' };
    item.stateEl.textContent = text || labels[state];
    item.barEl.hidden = state !== 'processing';
  }

  function setItemProgress(item, frac, text) {
    item.progress = clamp(frac, 0, 1);
    const pct = Math.floor(item.progress * 100);
    item.li.dataset.progress = String(pct);
    item.barEl.value = pct;
    item.stateEl.textContent = `Memproses ${pct}%${text ? ' — ' + text : ''}`;
    updateOverall(item.progress);
  }

  function updateOverall(current) {
    const overall = runTotal ? clamp((runDone + current) / runTotal, 0, 1) : 0;
    el.bar.value = Math.floor(overall * 100);
    el.pct.textContent = `${Math.floor(overall * 100)}%`;
  }

  function refreshButtons() {
    const queued = items.some((i) => i.state === 'queued');
    el.start.disabled = running || !queued;
    el.cancel.disabled = !running;
    el.clear.disabled = running || !items.length;
    el.zip.disabled = !items.some((i) => i.state === 'done');
    el.empty.hidden = items.length > 0;
  }

  function checkCancel() { if (cancelRequested) throw new CancelError(); }

  async function processItem(item) {
    const t0 = performance.now();
    const mode = el.mode.value, quality = clamp(parseInt(el.quality.value, 10) || 95, 50, 100), preserveColor = el.color.checked;
    setItemState(item, 'processing'); setItemProgress(item, 0, 'membaca gambar');
    const img = await decodeImage(item.file);
    const [TW, TH] = computeTarget(mode, img.w, img.h);
    if (TW * TH > MAX_CANVAS_AREA || TW > MAX_CANVAS_SIDE || TH > MAX_CANVAS_SIDE) {
      throw new Error(`hasil ${TW}×${TH} melebihi batas kanvas browser ini (${(MAX_CANVAS_AREA / 1e6).toFixed(1)} MP). Pakai mode 2× atau Target 16 MP.`);
    }
    item.metaEl.textContent = `${img.w}×${img.h} → ${TW}×${TH} px`;
    const dst = new Uint8ClampedArray(TW * TH * 4);
    const notes = [];
    let method;
    const upscale = TW * TH > img.w * img.h;
    const P_BASE = 0.03, P_AI = 0.9; // progress budget

    const base = async () => resampleRGBA(img.data, img.w, img.h, dst, TW, TH, upscale ? CUBIC : LANCZOS3, (f) => setItemProgress(item, f * P_BASE, 'interpolasi bikubik'));

    if (!upscale) {
      await base();
      method = 'resize'; notes.push('gambar sudah ≥ target: hanya diperkecil (tanpa AI)');
    } else {
      await base(); checkCancel();
      setItemProgress(item, P_BASE, 'menyiapkan model AI');
      const eng = await Promise.race([ensureEngine(), new Promise((_, rej) => { cancelReject = rej; })]);
      checkCancel();
      let aiError = null;
      if (eng.ok && eng.failures < 2) {
        try {
          await runAI(eng, img, dst, TW, TH, preserveColor, item, notes, P_BASE, P_AI);
          method = 'ai'; eng.failures = 0;
        } catch (e) {
          if (e instanceof CancelError) throw e;
          aiError = e; eng.failures++;
        }
      } else aiError = new Error(eng.ok ? 'AI dinonaktifkan setelah 2 kegagalan berturut-turut' : eng.reason);
      if (aiError) {
        method = 'fallback';
        notes.push(`AI tidak dipakai: ${aiError.message}`);
        await base(); // restore a clean bicubic base
        setItemProgress(item, 0.85, 'unsharp mask (fallback)');
        const s = TW / img.w;
        await unsharpLuma(dst, TW, TH, clamp(0.45 * s, 0.8, 1.8), 0.65, 2);
      }
    }
    checkCancel();
    setItemProgress(item, 0.95, 'encode JPEG');
    await yieldUI();
    const { blob, thumb } = await encodeJpeg(dst, TW, TH, quality);
    const name = item.file.name.replace(/\.[^./\\]+$/, '') + '_upscaled.jpg';
    const url = URL.createObjectURL(blob);
    const ms = performance.now() - t0;
    item.result = { blob, url, name, w: TW, h: TH, method, ms, backend: method === 'ai' ? engine.backend : null, notes };
    return item.result;
  }

  async function runAI(eng, img, dst, TW, TH, preserveColor, item, notes, pBase, pAI) {
    let src = img.data, W = img.w, H = img.h;
    if (W * H > cfg.maxAiPixels) {
      const f = Math.sqrt(cfg.maxAiPixels / (W * H));
      const w2 = Math.max(16, Math.round(W * f)), h2 = Math.max(16, Math.round(H * f));
      const small = new Uint8ClampedArray(w2 * h2 * 4);
      await resampleRGBA(src, W, H, small, w2, h2, LANCZOS3);
      notes.push(`input diperkecil ke ${w2}×${h2} sebelum AI (batas ${(cfg.maxAiPixels / 1e6).toFixed(1)} MP, ubah via ?maxai=)`);
      src = small; W = w2; H = h2;
    }
    let tile = eng.tile;
    for (let attempt = 0; ; attempt++) {
      const SW = 4 * W, SH = 4 * H;
      const sink = new StreamResampler(SW, SH, TW, TH, TW < SW ? LANCZOS3 : CUBIC, (dy, row) => mergeRow(dst, TW, dy, row, preserveColor));
      try {
        await tiledInference(eng, src, W, H, tile, cfg.pad, sink, (done, total, ms, avg) => {
          const eta = avg * (total - done);
          setItemProgress(item, pBase + pAI * (done / total), `tile ${done}/${total} (${BACKEND_LABEL[eng.backend]}) · ±${fmtTime(eta)} lagi`);
          el.eta.textContent = `Perkiraan sisa: ${fmtTime(eta + avg * 0.1)}`;
          setStatus(`Memproses ${item.file.name}: tile ${done}/${total} · rata-rata ${(avg / 1000).toFixed(1)} dtk/tile (${BACKEND_LABEL[eng.backend]})`);
        }, checkCancel);
        el.eta.textContent = '';
        if (tile !== eng.tile) notes.push(`tile diperkecil ke ${tile}px karena keterbatasan memori GPU`);
        return;
      } catch (e) {
        if (e instanceof CancelError) throw e;
        const msg = String(e && e.message || e);
        const timeout = /timeout/i.test(msg);
        if (!timeout && tile > 64 && attempt < 2) {
          tile = Math.max(64, Math.floor(tile / 2));
          setStatus(`Inferensi gagal (${msg}). Mencoba ulang dengan tile ${tile}px…`);
          await resampleRGBA(img.data, img.w, img.h, dst, TW, TH, CUBIC); // reset base (chroma source)
          continue;
        }
        if (timeout) eng.failures = 2; // a hung GPU session cannot be trusted any more
        throw e;
      }
    }
  }

  function renderDone(item) {
    const r = item.result;
    setItemState(item, 'done');
    item.li.dataset.width = String(r.w); item.li.dataset.height = String(r.h);
    item.li.dataset.bytes = String(r.blob.size); item.li.dataset.method = r.method;
    item.li.dataset.output = r.name;
    const badge = r.method === 'ai' ? `<span class="badge badge-ai">AI · ${BACKEND_LABEL[r.backend]}</span>`
      : r.method === 'fallback' ? '<span class="badge badge-fallback">fallback (non-AI)</span>'
        : '<span class="badge badge-resize">resize (tanpa AI)</span>';
    item.stateEl.innerHTML = `Selesai ${badge}`;
    item.thumbEl.src = r.thumb;
    if (item.previewUrl) { URL.revokeObjectURL(item.previewUrl); item.previewUrl = null; }
    item.metaEl.textContent = `${r.name} · ${r.w}×${r.h} px · ${fmtBytes(r.blob.size)} · ${fmtTime(r.ms)}`;
    if (r.notes.length) {
      const n = document.createElement('div'); n.className = 'item-meta item-notes'; n.textContent = 'Catatan: ' + r.notes.join('; ');
      item.metaEl.after(n);
    }
    item.actEl.innerHTML = '';
    const a = document.createElement('a');
    a.className = 'btn btn-primary download-link'; a.href = r.url; a.download = r.name; a.textContent = 'Unduh';
    a.setAttribute('aria-label', `Unduh ${r.name}`);
    item.actEl.appendChild(a);
  }

  async function start() {
    if (running) return;
    if (!items.some((i) => i.state === 'queued')) return;
    running = true; cancelRequested = false;
    if (engine && !engine.ok && cfg.backend !== 'fallback') { enginePromise = null; engine = null; } // retry a failed load
    el.body.dataset.state = 'running';
    runStart = performance.now(); runDone = 0; runTotal = items.filter((i) => i.state === 'queued').length;
    el.bar.value = 0; el.pct.textContent = '0%'; el.eta.textContent = '';
    clearInterval(tick);
    tick = setInterval(() => {
      const now = performance.now();
      el.elapsed.textContent = fmtTime(now - runStart);
      if (liveTile && now - liveTile.start > 1500 && !cancelRequested) { // never look frozen during a long tile
        setStatus(`Memproses ${currentName}: tile ${liveTile.k}/${liveTile.total} sedang berjalan (${BACKEND_LABEL[liveTile.backend]}) · ${fmtTime(now - liveTile.start)}`
          + (liveTile.k === 1 ? ' — tile pertama lebih lama (kompilasi shader/pemanasan)' : ''));
      }
    }, 500);
    try { if (navigator.wakeLock) wakeLock = await navigator.wakeLock.request('screen'); } catch { wakeLock = null; }
    refreshButtons();
    let ok = 0, failed = 0, cancelled = false, item;
    while (!cancelRequested && (item = items.find((i) => i.state === 'queued'))) {
      runTotal = Math.max(runTotal, runDone + items.filter((i) => i.state === 'queued').length);
      currentName = item.file.name;
      try {
        await processItem(item);
        renderDone(item); ok++;
      } catch (e) {
        if (e instanceof CancelError || cancelRequested) {
          setItemState(item, 'cancelled'); cancelled = true;
        } else {
          console.error(e);
          setItemState(item, 'failed', `Gagal: ${e && e.message ? e.message : e}`); failed++;
        }
      }
      runDone++;
      updateOverall(0);
      refreshButtons();
      await yieldUI();
    }
    clearInterval(tick);
    el.elapsed.textContent = fmtTime(performance.now() - runStart);
    el.eta.textContent = '';
    if (wakeLock) { try { await wakeLock.release(); } catch { /* ignore */ } wakeLock = null; }
    running = false;
    el.body.dataset.state = cancelled ? 'cancelled' : 'done';
    if (!cancelled) { el.bar.value = 100; el.pct.textContent = '100%'; }
    const eng = engine && engine.ok ? ` · mesin: ${BACKEND_LABEL[engine.backend]}` : (engine ? ' · mode fallback (non-AI)' : '');
    setStatus(cancelled ? `Dibatalkan. ${ok} selesai, ${failed} gagal. Sisa antrean bisa dilanjutkan dengan "Mulai Upscale".`
      : `Selesai: ${ok} berhasil, ${failed} gagal dalam ${fmtTime(performance.now() - runStart)}${eng}.`, failed > 0 && ok === 0);
    refreshButtons();
  }

  function cancel() {
    if (!running) return;
    cancelRequested = true;
    if (cancelReject) { cancelReject(new CancelError()); cancelReject = null; }
    el.cancel.disabled = true;
    setStatus('Membatalkan… (menunggu tile yang sedang berjalan selesai)');
  }

  async function downloadAll() {
    const done = items.filter((i) => i.state === 'done');
    if (!done.length) return;
    if (!window.JSZip) { setStatus('JSZip gagal dimuat dari CDN — unduh file satu per satu dengan tombol "Unduh".', true); return; }
    el.zip.disabled = true;
    try {
      const zip = new window.JSZip(); const used = new Set();
      for (const it of done) {
        let n = it.result.name, k = 2;
        while (used.has(n)) n = it.result.name.replace(/_upscaled\.jpg$/, `_upscaled (${k++}).jpg`);
        used.add(n);
        zip.file(n, it.result.blob, { binary: true });
      }
      setStatus(`Membuat ZIP (${done.length} file)…`);
      const blob = await zip.generateAsync({ type: 'blob', compression: 'STORE' }, (m) => setStatus(`Membuat ZIP… ${Math.round(m.percent)}%`));
      const d = new Date(), pad2 = (x) => String(x).padStart(2, '0');
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `upscaled_${d.getFullYear()}${pad2(d.getMonth() + 1)}${pad2(d.getDate())}-${pad2(d.getHours())}${pad2(d.getMinutes())}.zip`;
      a.id = 'zip-link'; a.hidden = true;
      const old = $('zip-link'); if (old) { URL.revokeObjectURL(old.href); old.remove(); }
      document.body.appendChild(a); a.click();
      setStatus(`ZIP siap: ${done.length} file, ${fmtBytes(blob.size)}.`);
    } catch (e) {
      setStatus(`Gagal membuat ZIP: ${e.message}`, true);
    } finally { refreshButtons(); }
  }

  // ---------------------------------------------------------------- wiring
  el.input.addEventListener('change', () => { addFiles(el.input.files); el.input.value = ''; });
  ['dragenter', 'dragover'].forEach((t) => el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.add('dragover'); }));
  ['dragleave', 'drop'].forEach((t) => el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.remove('dragover'); }));
  el.drop.addEventListener('drop', (e) => { if (e.dataTransfer) addFiles(e.dataTransfer.files); });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => { e.preventDefault(); if (e.dataTransfer && !el.drop.contains(e.target)) addFiles(e.dataTransfer.files); });
  el.start.addEventListener('click', start);
  el.cancel.addEventListener('click', cancel);
  el.zip.addEventListener('click', downloadAll);
  el.clear.addEventListener('click', () => {
    if (running) return;
    for (const it of items) if (it.result) URL.revokeObjectURL(it.result.url);
    items.length = 0; el.results.innerHTML = ''; refreshButtons(); setStatus('Daftar dikosongkan.');
  });
  window.addEventListener('beforeunload', (e) => { if (running) { e.preventDefault(); e.returnValue = ''; } });

  // Small read-only API for automation / debugging.
  window.aiUpscaler = {
    version: APP_VERSION,
    get state() { return el.body.dataset.state; },
    get engine() { return engine ? (engine.ok ? engine.backend : 'fallback') : null; },
    results: () => items.filter((i) => i.state === 'done').map((i) => ({ input: i.file.name, output: i.result.name, width: i.result.w, height: i.result.h, bytes: i.result.blob.size, method: i.result.method, backend: i.result.backend, ms: Math.round(i.result.ms), notes: i.result.notes })),
    items: () => items.map((i) => ({ name: i.file.name, state: i.state, progress: Math.round(i.progress * 100) })),
    computeTarget,
  };

  refreshButtons();
  if (cfg.backend !== 'auto') el.engineInfo.textContent = `Backend dipaksa: ${cfg.backend}`;
})();
