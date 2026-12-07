/* tiny-neural-field
   A small neural network that learns one picture: (x, y) -> (r, g, b).
   A multi-resolution feature grid feeds a three-layer network, and Adam trains both.
   The forward pass, the backward pass and the optimiser are written out by hand.
   Plain JavaScript, no libraries. The same file runs as a Web Worker in the browser
   and as a module in Node. Nothing here is precomputed.

   The grid follows the multiresolution hash encoding of Mueller, Evans, Schied and Keller,
   "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding" (2022), cut down to two dimensions.

   MIT licence. Muhammad Mughees Ul Haq, https://mugheesulhaq.online */
(function (root) {
  'use strict';

  function rng32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function createField(cfg) {
    const L = cfg.levels || 10;
    const F = cfg.features || 2;
    const H = cfg.hidden || 32;
    const T = 1 << (cfg.log2T || 14);
    const aspect = cfg.aspect || 1; // height / width
    const minRes = cfg.minRes || 4;
    const maxRes = cfg.maxRes || 128;
    const gridInit = cfg.gridInit == null ? 1e-4 : cfg.gridInit;
    const rand = rng32(cfg.seed || 1);
    const D = L * F;

    // Per-level grid layout. Coarse levels are dense, fine levels are hashed into T slots.
    const rx = new Int32Array(L), ry = new Int32Array(L), dense = new Uint8Array(L), off = new Int32Array(L);
    const growth = L > 1 ? Math.exp(Math.log(maxRes / minRes) / (L - 1)) : 1;
    let slots = 0;
    for (let l = 0; l < L; l++) {
      rx[l] = Math.max(1, Math.round(minRes * Math.pow(growth, l)));
      ry[l] = Math.max(1, Math.round(rx[l] * aspect));
      const verts = (rx[l] + 1) * (ry[l] + 1);
      dense[l] = verts <= T ? 1 : 0;
      off[l] = slots;
      slots += dense[l] ? verts : T;
    }
    const G = slots * F;                       // grid parameters
    const oW1 = G, oB1 = oW1 + H * D;
    const oW2 = oB1 + H, oB2 = oW2 + H * H;
    const oW3 = oB2 + H, oB3 = oW3 + 3 * H;
    const N = oB3 + 3;

    const p = new Float32Array(N);             // every parameter lives here
    const g = new Float32Array(N);             // gradients
    const m = new Float32Array(N);             // Adam first moment
    const v = new Float32Array(N);             // Adam second moment
    const stamp = new Int32Array(slots);
    let touched = new Int32Array(1024);
    let nTouched = 0;
    let step = 0;

    function init() {
      for (let i = 0; i < G; i++) p[i] = (rand() * 2 - 1) * gridInit;
      const he = (fanIn) => Math.sqrt(6 / fanIn);
      for (let i = oW1; i < oB1; i++) p[i] = (rand() * 2 - 1) * he(D);
      for (let i = oB1; i < oW2; i++) p[i] = 0;
      for (let i = oW2; i < oB2; i++) p[i] = (rand() * 2 - 1) * he(H);
      for (let i = oB2; i < oW3; i++) p[i] = 0;
      for (let i = oW3; i < oB3; i++) p[i] = (rand() * 2 - 1) * he(H) * 0.5;
      for (let i = oB3; i < N; i++) p[i] = 0;
      m.fill(0); v.fill(0); g.fill(0); stamp.fill(-1);
      step = 0;
    }
    init();

    // Scratch space for one sample.
    const enc = new Float32Array(D);
    const cIdx = new Int32Array(L * 4);
    const cW = new Float32Array(L * 4);
    const h1 = new Float32Array(H), h2 = new Float32Array(H);
    const d1 = new Float32Array(H), d2 = new Float32Array(H);
    const out = new Float32Array(3), dEnc = new Float32Array(D);
    const mask = T - 1;

    function encode(x, y) {
      for (let l = 0; l < L; l++) {
        const fx = x * rx[l], fy = y * ry[l];
        let x0 = Math.floor(fx), y0 = Math.floor(fy);
        if (x0 >= rx[l]) x0 = rx[l] - 1;
        if (y0 >= ry[l]) y0 = ry[l] - 1;
        if (x0 < 0) x0 = 0;
        if (y0 < 0) y0 = 0;
        const tx = fx - x0, ty = fy - y0;
        const b = l * 4, o = off[l];
        let i00, i10, i01, i11;
        if (dense[l]) {
          const w = rx[l] + 1;
          i00 = o + y0 * w + x0; i10 = i00 + 1; i01 = i00 + w; i11 = i01 + 1;
        } else {
          const hy0 = Math.imul(y0, 0x9E3779B1), hy1 = Math.imul(y0 + 1, 0x9E3779B1);
          i00 = o + ((x0 ^ hy0) & mask); i10 = o + (((x0 + 1) ^ hy0) & mask);
          i01 = o + ((x0 ^ hy1) & mask); i11 = o + (((x0 + 1) ^ hy1) & mask);
        }
        const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
        cIdx[b] = i00; cIdx[b + 1] = i10; cIdx[b + 2] = i01; cIdx[b + 3] = i11;
        cW[b] = w00; cW[b + 1] = w10; cW[b + 2] = w01; cW[b + 3] = w11;
        for (let f = 0; f < F; f++) {
          enc[l * F + f] = w00 * p[i00 * F + f] + w10 * p[i10 * F + f] + w01 * p[i01 * F + f] + w11 * p[i11 * F + f];
        }
      }
    }

    function forward() {
      for (let j = 0; j < H; j++) {
        let s = p[oB1 + j];
        const r = oW1 + j * D;
        for (let k = 0; k < D; k++) s += p[r + k] * enc[k];
        h1[j] = s > 0 ? s : 0;
      }
      for (let j = 0; j < H; j++) {
        let s = p[oB2 + j];
        const r = oW2 + j * H;
        for (let k = 0; k < H; k++) s += p[r + k] * h1[k];
        h2[j] = s > 0 ? s : 0;
      }
      for (let c = 0; c < 3; c++) {
        let s = p[oB3 + c];
        const r = oW3 + c * H;
        for (let k = 0; k < H; k++) s += p[r + k] * h2[k];
        out[c] = 1 / (1 + Math.exp(-s));
      }
    }

    /* Backward pass for the sample that encode() and forward() have just run.
       Adds the gradient of scale/2 * (squared error) to g and returns the squared error summed over the three channels. */
    function backward(target, ti, scale) {
      let loss = 0;
      // output layer
      d2.fill(0);
      for (let c = 0; c < 3; c++) {
        const e = out[c] - target[ti + c];
        loss += e * e;
        const d = e * scale * out[c] * (1 - out[c]);
        g[oB3 + c] += d;
        const r = oW3 + c * H;
        for (let k = 0; k < H; k++) { g[r + k] += d * h2[k]; d2[k] += d * p[r + k]; }
      }
      // second hidden layer
      d1.fill(0);
      for (let j = 0; j < H; j++) {
        if (h2[j] <= 0) continue;
        const d = d2[j];
        g[oB2 + j] += d;
        const r = oW2 + j * H;
        for (let k = 0; k < H; k++) { g[r + k] += d * h1[k]; d1[k] += d * p[r + k]; }
      }
      // first hidden layer
      dEnc.fill(0);
      for (let j = 0; j < H; j++) {
        if (h1[j] <= 0) continue;
        const d = d1[j];
        g[oB1 + j] += d;
        const r = oW1 + j * D;
        for (let k = 0; k < D; k++) { g[r + k] += d * enc[k]; dEnc[k] += d * p[r + k]; }
      }
      // feature grid
      for (let l = 0; l < L; l++) {
        const b = l * 4;
        for (let c = 0; c < 4; c++) {
          const i = cIdx[b + c], wt = cW[b + c];
          if (stamp[i] !== step) { stamp[i] = step; touched[nTouched++] = i; }
          for (let f = 0; f < F; f++) g[i * F + f] += wt * dEnc[l * F + f];
        }
      }
      return loss;
    }

    /* One optimiser step on `batch` random pixels of `target` (Float32 RGB in 0..1, w*h*3).
       Returns the mean squared error of that batch, measured before the update. */
    function train(target, w, h, batch, lr) {
      const scale = 2 / (3 * batch);
      let loss = 0;
      nTouched = 0;
      if (touched.length < batch * L * 4) touched = new Int32Array(batch * L * 4);
      for (let s = 0; s < batch; s++) {
        const px = Math.floor(rand() * w), py = Math.floor(rand() * h);
        encode((px + 0.5) / w, (py + 0.5) / h);
        forward();
        loss += backward(target, (py * w + px) * 3, scale);
      }
      // Adam. Grid slots that saw no gradient this step are left alone.
      step++;
      const b1 = 0.9, b2 = 0.99, eps = 1e-10;
      const c1 = 1 - Math.pow(b1, step), c2 = 1 - Math.pow(b2, step);
      const a = lr * Math.sqrt(c2) / c1;
      for (let n = 0; n < nTouched; n++) {
        const base = touched[n] * F;
        for (let f = 0; f < F; f++) {
          const i = base + f, gi = g[i];
          m[i] = b1 * m[i] + (1 - b1) * gi;
          v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          p[i] -= a * m[i] / (Math.sqrt(v[i]) + eps);
          g[i] = 0;
        }
      }
      for (let i = G; i < N; i++) {
        const gi = g[i];
        m[i] = b1 * m[i] + (1 - b1) * gi;
        v[i] = b2 * v[i] + (1 - b2) * gi * gi;
        p[i] -= a * m[i] / (Math.sqrt(v[i]) + eps);
        g[i] = 0;
      }
      return loss / (3 * batch);
    }

    /* Run the network on a w*h picture and write RGBA bytes.
       start and stride let the caller refresh every stride-th row, beginning at row start. */
    function render(rgba, w, h, start, stride) {
      for (let y = start || 0; y < h; y += stride || 1) {
        for (let x = 0; x < w; x++) {
          encode((x + 0.5) / w, (y + 0.5) / h);
          forward();
          const o = (y * w + x) * 4;
          rgba[o] = out[0] * 255 + 0.5; rgba[o + 1] = out[1] * 255 + 0.5; rgba[o + 2] = out[2] * 255 + 0.5; rgba[o + 3] = 255;
        }
      }
    }

    /* Mean squared error over the whole picture (every `stride`-th pixel). */
    function evaluate(target, w, h, stride) {
      let loss = 0, n = 0;
      const st = stride || 1;
      for (let y = 0; y < h; y += st) for (let x = 0; x < w; x += st) {
        encode((x + 0.5) / w, (y + 0.5) / h);
        forward();
        const ti = (y * w + x) * 3;
        for (let c = 0; c < 3; c++) { const e = out[c] - target[ti + c]; loss += e * e; }
        n += 3;
      }
      return loss / n;
    }

    /* The colour the network gives for one point. Coordinates are 0..1. */
    function predict(x, y) {
      encode(x, y);
      forward();
      return [out[0], out[1], out[2]];
    }

    /* The gradient of the mean squared error at one point, for every parameter, without training on it.
       rgb is the wanted colour. The tests compare this with finite differences.
       It leaves the gradient buffer, the touched list and the random stream as it found them. */
    function gradient(x, y, rgb) {
      nTouched = 0;
      if (touched.length < L * 4) touched = new Int32Array(L * 4);
      encode(x, y);
      forward();
      backward(rgb, 0, 2 / 3);
      const copy = g.slice();
      for (let n = 0; n < nTouched; n++) {
        const i = touched[n];
        stamp[i] = -1;
        for (let f = 0; f < F; f++) g[i * F + f] = 0;
      }
      for (let i = G; i < N; i++) g[i] = 0;
      nTouched = 0;
      return copy;
    }

    function scramble(amount) {
      // Add noise to every weight. Training has to find its way back.
      for (let i = 0; i < N; i++) p[i] += (rand() * 2 - 1) * amount * (i < G ? 1 : 0.5);
    }

    /* Overwrite the grid features within radius r of (x, y) with noise. Coordinates are 0..1. */
    function wreck(x, y, r, amount) {
      for (let l = 0; l < L; l++) {
        const xa = Math.max(0, Math.floor((x - r) * rx[l])), xb = Math.min(rx[l], Math.ceil((x + r) * rx[l]));
        const ya = Math.max(0, Math.floor((y - r) * ry[l])), yb = Math.min(ry[l], Math.ceil((y + r) * ry[l]));
        for (let yi = ya; yi <= yb; yi++) for (let xi = xa; xi <= xb; xi++) {
          const dx = xi / rx[l] - x, dy = yi / ry[l] - y;
          if (dx * dx + dy * dy > r * r) continue;
          const i = off[l] + (dense[l] ? yi * (rx[l] + 1) + xi : ((xi ^ Math.imul(yi, 0x9E3779B1)) & mask));
          for (let f = 0; f < F; f++) { p[i * F + f] = (rand() * 2 - 1) * amount; m[i * F + f] = 0; v[i * F + f] = 0; }
        }
      }
    }

    function healthy() {
      for (let i = G; i < N; i++) if (p[i] !== p[i] || p[i] === Infinity || p[i] === -Infinity) return false;
      return true;
    }

    return {
      train, render, evaluate, predict, gradient, scramble, wreck, healthy, reset: init,
      weights: p,
      snapshot: () => ({ p: p.slice(), m: m.slice(), v: v.slice(), step }),
      restore: (s) => { p.set(s.p); m.set(s.m); v.set(s.v); step = s.step; g.fill(0); stamp.fill(-1); },
      get step() { return step; },
      params: N, gridParams: G, mlpParams: N - G, levels: L, hidden: H,
    };
  }

  root.NeuralField = { createField: createField };
  if (typeof module !== 'undefined' && module.exports) module.exports = root.NeuralField;

  /* ---------- Web Worker: trains one field per picture and posts frames back ---------- */
  if (typeof WorkerGlobalScope === 'undefined' || !(root instanceof WorkerGlobalScope)) return;

  const jobs = new Map();
  const BATCH = 512, TICK_MS = 33, TRAIN_BUDGET_MS = 11, RENDER_BUDGET_MS = 13;
  let timer = null;

  function post(job, extra) {
    const msg = Object.assign({ type: 'frame', id: job.id, step: job.f.step, loss: job.ema, lr: job.lr, running: job.running, w: job.w, h: job.h }, extra || {});
    const copy = job.rgba.slice();
    msg.rgba = copy.buffer;
    root.postMessage(msg, [copy.buffer]);
  }

  function fresh(job) {
    job.since = 0; job.ema = null; job.best = Infinity; job.bestStep = 0; job.snap = null; job.stale = 0; job.k = 1; job.phase = 0;
  }

  function tick() {
    timer = null;
    const t0 = performance.now();
    let any = false;
    jobs.forEach(function (job) {
      if (!job.running || !job.target) return;
      any = true;
      const f = job.f;
      let event = null;
      // Pace: start slowly so the first steps can be watched, then speed up to the time budget.
      const want = Math.min(48, 1 + Math.floor(job.since / 40));
      const tt = performance.now();
      let done = 0;
      while (done < want && (done === 0 || performance.now() - tt < TRAIN_BUDGET_MS)) {
        const l = f.train(job.target, job.w, job.h, BATCH, job.lr);
        job.ema = job.ema == null || !(l === l) ? l : job.ema * 0.92 + l * 0.08;
        done++; job.since++;
      }
      // Health: a learning rate that is too high either produces NaN or switches every unit off.
      // Neither recovers by itself, so put back the last good copy and say so.
      const finite = job.ema === job.ema && job.ema !== Infinity && f.healthy();
      if (finite && job.ema < job.best * 0.98) { job.best = job.ema; job.bestStep = f.step; job.stale = 0; } else job.stale += done;
      if (finite && job.since > 60 && job.ema <= job.best * 1.5 && (!job.snap || f.step - job.snap.step >= 120)) job.snap = f.snapshot();
      const dead = !finite || (job.snap && job.stale > 220 && job.ema > job.best * 8 && job.ema > 0.02)
        || (!job.snap && job.since > 300 && job.stale > 250 && job.ema > 0.03);
      if (dead && job.snap) {
        const was = job.lr;
        f.restore(job.snap); job.lr = job.baseLr; job.ema = job.best; job.stale = 0; job.since = 400; job.k = 1;
        event = { name: 'restored', lr: was, step: job.snap.step, nan: !finite };
      } else if (dead) {
        const was = job.lr;
        f.reset(); job.lr = job.baseLr; fresh(job);
        event = { name: 'restarted', lr: was, nan: !finite };
      }
      // Draw the whole picture at one step. Slow devices draw it every k-th tick instead of every tick,
      // so the picture never mixes rows from different steps.
      let drew = false;
      if (event || job.phase % job.k === 0) {
        const tr = performance.now();
        f.render(job.rgba, job.w, job.h, 0, 1);
        const rms = performance.now() - tr;
        job.k = Math.max(1, Math.min(8, Math.ceil(rms / RENDER_BUDGET_MS)));
        drew = true;
      }
      job.phase++;
      if (job.stopAt && f.step >= job.stopAt && !event) {
        job.running = false;
        if (!drew) f.render(job.rgba, job.w, job.h, 0, 1);
        drew = true;
        event = { name: 'rested' };
      }
      if (drew) post(job, event ? { event: event } : null);
    });
    if (any) timer = setTimeout(tick, Math.max(0, TICK_MS - (performance.now() - t0)));
  }
  function wake() { if (timer == null) timer = setTimeout(tick, 0); }

  root.onmessage = function (ev) {
    const d = ev.data;
    let job = jobs.get(d.id);
    if (d.type === 'target') {
      const cfg = Object.assign({ aspect: d.h / d.w, seed: (Math.random() * 1e9) | 0 }, d.cfg || {});
      job = { id: d.id, f: createField(cfg), w: d.w, h: d.h, target: new Float32Array(d.rgb), rgba: new Uint8ClampedArray(d.w * d.h * 4),
        lr: d.lr || 0.01, baseLr: d.lr || 0.01, running: d.run !== false, rest: d.rest || 2600 };
      fresh(job);
      if (d.since) job.since = d.since; // headings start at full pace instead of the slow warm-up
      job.stopAt = job.rest;
      jobs.set(d.id, job);
      job.f.render(job.rgba, job.w, job.h, 0, 1);
      post(job, { event: { name: 'ready', params: job.f.params } });
      wake();
      return;
    }
    if (!job) return;
    const f = job.f;
    const more = function (n) { job.stopAt = f.step + n; job.running = true; wake(); };
    if (d.type === 'run') { job.running = !!d.on && (!job.stopAt || f.step < job.stopAt); if (job.running) wake(); }
    else if (d.type === 'lr') { job.lr = d.value; if (d.kick) more(1200); }
    else if (d.type === 'reset') { f.reset(); job.lr = job.baseLr; fresh(job); more(job.rest); }
    else if (d.type === 'scramble') { f.scramble(d.amount || 0.7); job.since = 0; job.best = Infinity; job.stale = 0; job.snap = null; more(1800); }
    else if (d.type === 'wreck') {
      // Damage done by the visitor is not a training failure, so give the health check a grace period.
      f.wreck(d.x, d.y, d.r || 0.05, 0.6); job.stale = Math.min(job.stale, -260);
      if (!job.running || job.stopAt - f.step < 500) more(700);
    }
    else if (d.type === 'more') more(d.steps || 2000);
    else if (d.type === 'retarget') {
      // Same weights, new picture: the network has to unlearn the old one.
      job.target = new Float32Array(d.rgb); job.since = 30; job.ema = null; job.best = Infinity; job.stale = 0; job.snap = null;
      more(d.steps || 1600);
    }
  };
})(typeof self !== 'undefined' ? self : globalThis);
