'use strict';
/* Tests for the network and the optimiser. Run with: node --test
   FIELD_JS lets tools/mutants.js point the tests at a broken copy. */
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

const { createField } = require(process.env.FIELD_JS || path.join(__dirname, '..', 'field.js'));

// Small enough to check every parameter, and with 16 hash slots so the three finest levels are hashed and collide.
const TINY = { levels: 4, features: 2, hidden: 8, log2T: 4, minRes: 2, maxRes: 32, gridInit: 0.5 };

function picture(w, h) {
  // Smooth colour with one hard edge, so there is something to learn at more than one scale.
  const t = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 3, u = x / w, v = y / h;
    const inside = (u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5) < 0.09;
    t[i] = inside ? 0.95 : u;
    t[i + 1] = inside ? 0.33 : v;
    t[i + 2] = inside ? 0.25 : 0.5 + 0.5 * Math.sin(u * 9);
  }
  return t;
}

function pointLoss(f, x, y, rgb) {
  const o = f.predict(x, y);
  let s = 0;
  for (let c = 0; c < 3; c++) s += (o[c] - rgb[c]) * (o[c] - rgb[c]);
  return s / 3;
}

function sameArray(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

test('the layout matches a count done by hand', () => {
  // Defaults: 10 levels from 4 to 128 cells, 2 features, 32 hidden units, 2^14 hash slots.
  const L = 10, F = 2, H = 32, T = 1 << 14;
  const growth = Math.exp(Math.log(128 / 4) / (L - 1));
  let slots = 0, hashed = 0;
  for (let l = 0; l < L; l++) {
    const r = Math.round(4 * Math.pow(growth, l));
    const verts = (r + 1) * (r + 1);
    if (verts > T) hashed++;
    slots += Math.min(verts, T);
  }
  const f = createField({ seed: 1 });
  assert.equal(f.gridParams, slots * F);
  assert.equal(f.mlpParams, (L * F * H + H) + (H * H + H) + (3 * H + 3));
  assert.equal(f.params, f.gridParams + f.mlpParams);
  assert.equal(f.weights.length, f.params);
  assert.ok(hashed >= 1, 'the default layout should hash its finest level');
});

test('the hand-written gradient matches finite differences for every parameter', () => {
  const points = [[0.13, 0.71, [0.9, 0.1, 0.4]], [0.5, 0.5, [0, 1, 0.5]], [0.97, 0.03, [0.3, 0.3, 0.8]]];
  const eps = 1e-3;
  let checked = 0, nonzero = 0;
  for (let seed = 1; seed <= 5; seed++) {
    const f = createField(Object.assign({ seed }, TINY));
    const w = f.weights;
    for (const [x, y, rgb] of points) {
      const g = f.gradient(x, y, rgb);
      for (let i = 0; i < f.params; i++) {
        const keep = w[i];
        w[i] = keep + eps; const up = w[i], a = pointLoss(f, x, y, rgb);
        w[i] = keep - eps; const down = w[i], b = pointLoss(f, x, y, rgb);
        w[i] = keep;
        const numeric = (a - b) / (up - down);
        const tolerance = 2e-4 + 0.02 * Math.max(Math.abs(numeric), Math.abs(g[i]));
        assert.ok(Math.abs(numeric - g[i]) <= tolerance,
          `seed ${seed}, point (${x}, ${y}), parameter ${i}: analytic ${g[i]}, numeric ${numeric}`);
        checked++;
        if (g[i] !== 0) nonzero++;
      }
    }
  }
  assert.ok(nonzero > checked / 4, 'most of the comparison should be on non-zero gradients');
});

test('asking for a gradient does not disturb training', () => {
  const t = picture(24, 16);
  const a = createField(Object.assign({ seed: 9, aspect: 16 / 24 }, TINY));
  const b = createField(Object.assign({ seed: 9, aspect: 16 / 24 }, TINY));
  for (let s = 0; s < 60; s++) {
    if (s % 7 === 3) { b.gradient(0.4, 0.6, [0.2, 0.4, 0.6]); b.predict(0.1, 0.9); }
    a.train(t, 24, 16, 32, 0.01);
    b.train(t, 24, 16, 32, 0.01);
  }
  assert.ok(sameArray(a.weights, b.weights));
});

test('the same seed gives the same network, a different seed a different one', () => {
  const t = picture(24, 24);
  const run = (seed) => {
    const f = createField(Object.assign({ seed }, TINY));
    for (let s = 0; s < 40; s++) f.train(t, 24, 24, 32, 0.01);
    return f.weights.slice();
  };
  assert.ok(sameArray(run(5), run(5)));
  assert.ok(!sameArray(run(5), run(6)));
});

test('training learns the picture', () => {
  const w = 48, h = 32, t = picture(w, h);
  const f = createField({ seed: 3, aspect: h / w, levels: 8, hidden: 24, log2T: 12, maxRes: 64, gridInit: 0.6 });
  const before = f.evaluate(t, w, h);
  let first = 0, last = 0;
  for (let s = 0; s < 600; s++) {
    const l = f.train(t, w, h, 128, 0.01);
    if (s < 20) first += l / 20;
    if (s >= 580) last += l / 20;
  }
  const after = f.evaluate(t, w, h);
  assert.equal(f.step, 600);
  assert.ok(f.healthy());
  assert.ok(after < before / 50, `whole-picture error went from ${before} to ${after}`);
  assert.ok(last < first / 20, `batch error went from ${first} to ${last}`);
});

test('one step moves only the grid slots it touched', () => {
  const f = createField(Object.assign({ seed: 2 }, TINY));
  const before = f.weights.slice();
  f.train(new Float32Array([0.2, 0.9, 0.5]), 1, 1, 1, 0.01);
  let grid = 0, mlp = 0;
  for (let i = 0; i < f.params; i++) if (f.weights[i] !== before[i]) { if (i < f.gridParams) grid++; else mlp++; }
  assert.ok(grid > 0, 'some grid features should move');
  assert.ok(grid <= TINY.levels * 4 * TINY.features, `at most 4 corners per level can move, ${grid} did`);
  assert.ok(mlp > 0);
});

test('the first Adam step is one learning rate in the direction against the gradient', () => {
  const f = createField(Object.assign({ seed: 4 }, TINY));
  const rgb = [0.2, 0.9, 0.5], lr = 0.003;
  const g = f.gradient(0.5, 0.5, rgb);          // a 1 x 1 picture is sampled at its centre
  const before = f.weights.slice();
  f.train(new Float32Array(rgb), 1, 1, 1, lr);
  let moved = 0;
  for (let i = 0; i < f.params; i++) {
    if (Math.abs(g[i]) < 1e-6) continue;
    const delta = f.weights[i] - before[i];
    assert.ok(Math.abs(delta + Math.sign(g[i]) * lr) < lr * 0.02, `parameter ${i} moved ${delta} for gradient ${g[i]}`);
    moved++;
  }
  assert.ok(moved > 50);
});

test('render, predict and evaluate agree', () => {
  const w = 12, h = 8, t = picture(w, h);
  const f = createField(Object.assign({ seed: 8, aspect: h / w }, TINY));
  for (let s = 0; s < 30; s++) f.train(t, w, h, 16, 0.01);
  const rgba = new Uint8ClampedArray(w * h * 4);
  f.render(rgba, w, h);
  let mse = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const o = f.predict((x + 0.5) / w, (y + 0.5) / h), i = (y * w + x) * 4;
    for (let c = 0; c < 3; c++) {
      assert.ok(Math.abs(rgba[i + c] - o[c] * 255) <= 1);
      const e = o[c] - t[(y * w + x) * 3 + c];
      mse += e * e;
    }
    assert.equal(rgba[i + 3], 255);
  }
  mse /= w * h * 3;
  assert.ok(Math.abs(f.evaluate(t, w, h) - mse) < 1e-9);

  // start and stride refresh some rows and leave the rest alone
  const part = new Uint8ClampedArray(w * h * 4);
  f.render(part, w, h, 1, 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w * 4; x++) {
    const i = y * w * 4 + x;
    assert.equal(part[i], y % 3 === 1 ? rgba[i] : 0);
  }
});

test('the edges of the picture are safe to ask for', () => {
  const f = createField(Object.assign({ seed: 1 }, TINY));
  for (const [x, y] of [[0, 0], [1, 1], [1, 0], [0, 1], [0.999999, 0.999999]]) {
    for (const c of f.predict(x, y)) assert.ok(c > 0 && c < 1, `(${x}, ${y}) gave ${c}`);
    const g = f.gradient(x, y, [1, 0, 1]);
    for (let i = 0; i < g.length; i++) assert.ok(g[i] === g[i]);
  }
});

test('snapshot and restore bring back the weights and the step', () => {
  const t = picture(16, 16);
  const f = createField(Object.assign({ seed: 6 }, TINY));
  for (let s = 0; s < 25; s++) f.train(t, 16, 16, 16, 0.01);
  const snap = f.snapshot(), kept = f.weights.slice();
  for (let s = 0; s < 25; s++) f.train(t, 16, 16, 16, 0.01);
  assert.equal(f.step, 50);
  assert.ok(!sameArray(f.weights, kept));
  f.restore(snap);
  assert.equal(f.step, 25);
  assert.ok(sameArray(f.weights, kept));
  // a snapshot is a copy: training after it must not change it
  f.train(t, 16, 16, 16, 0.01);
  assert.ok(sameArray(snap.p, kept));
  // and training still works after a restore
  const before = f.evaluate(t, 16, 16);
  for (let s = 0; s < 200; s++) f.train(t, 16, 16, 16, 0.01);
  assert.ok(f.evaluate(t, 16, 16) < before);
});

test('reset starts again from the first weights', () => {
  const t = picture(16, 16);
  const f = createField(Object.assign({ seed: 6 }, TINY));
  for (let s = 0; s < 10; s++) f.train(t, 16, 16, 16, 0.01);
  f.reset();
  assert.equal(f.step, 0);
  // same grid layout and scale, new random draw
  for (const c of f.predict(0.5, 0.5)) assert.ok(c > 0 && c < 1);
  assert.ok(f.healthy());
});

test('wreck damages the grid near the pointer and nowhere else', () => {
  // 2^14 slots, so every level here is dense and damage cannot leak through hash collisions.
  const f = createField({ seed: 7, levels: 5, hidden: 8, log2T: 14, minRes: 4, maxRes: 64, gridInit: 0.5 });
  const mlpBefore = f.weights.slice(f.gridParams);
  const near = f.predict(0.2, 0.2), far = f.predict(0.8, 0.8);
  f.wreck(0.2, 0.2, 0.05, 0.6);
  assert.ok(!sameArray(f.predict(0.2, 0.2), near), 'the wrecked spot should change');
  assert.deepEqual(f.predict(0.8, 0.8), far);
  assert.ok(sameArray(f.weights.slice(f.gridParams), mlpBefore), 'the network layers are left alone');
});

test('scramble moves every kind of weight and training recovers', () => {
  const w = 24, h = 24, t = picture(w, h);
  const f = createField({ seed: 3, levels: 6, hidden: 16, log2T: 10, maxRes: 48, gridInit: 0.6 });
  for (let s = 0; s < 300; s++) f.train(t, w, h, 64, 0.01);
  const learned = f.evaluate(t, w, h);
  f.scramble(0.7);
  const broken = f.evaluate(t, w, h);
  assert.ok(broken > learned * 5, `scramble took the error from ${learned} to ${broken}`);
  for (let s = 0; s < 400; s++) f.train(t, w, h, 64, 0.01);
  assert.ok(f.evaluate(t, w, h) < broken / 5);
});

test('healthy notices weights that are not numbers', () => {
  const f = createField(Object.assign({ seed: 1 }, TINY));
  assert.ok(f.healthy());
  f.weights[f.gridParams + 3] = NaN;
  assert.ok(!f.healthy());
  f.weights[f.gridParams + 3] = Infinity;
  assert.ok(!f.healthy());
});

/* An independent forward pass, written from the description of the layout and not from field.js:
   every level's four corners, bilinear weights, the hash, then three plain matrix layers. */
function referencePredict(w, cfg, x, y) {
  const L = cfg.levels, F = cfg.features, Hn = cfg.hidden, T = 1 << cfg.log2T;
  const growth = Math.exp(Math.log(cfg.maxRes / cfg.minRes) / (L - 1));
  const enc = [];
  let slot = 0;
  for (let l = 0; l < L; l++) {
    const rx = Math.max(1, Math.round(cfg.minRes * Math.pow(growth, l)));
    const ry = Math.max(1, Math.round(rx * (cfg.aspect || 1)));
    const verts = (rx + 1) * (ry + 1), dense = verts <= T;
    const x0 = Math.min(rx - 1, Math.max(0, Math.floor(x * rx))), y0 = Math.min(ry - 1, Math.max(0, Math.floor(y * ry)));
    const tx = x * rx - x0, ty = y * ry - y0;
    const at = (xi, yi) => slot + (dense ? yi * (rx + 1) + xi : ((xi ^ Math.imul(yi, 0x9E3779B1)) & (T - 1)));
    for (let f = 0; f < F; f++) {
      enc.push(Math.fround(
        (1 - tx) * (1 - ty) * w[at(x0, y0) * F + f] + tx * (1 - ty) * w[at(x0 + 1, y0) * F + f]
        + (1 - tx) * ty * w[at(x0, y0 + 1) * F + f] + tx * ty * w[at(x0 + 1, y0 + 1) * F + f]));
    }
    slot += dense ? verts : T;
  }
  let o = slot * F;
  const layer = (input, rows, act) => {
    const weights = o, bias = o + rows * input.length, outv = [];
    for (let j = 0; j < rows; j++) {
      let s = w[bias + j];
      for (let k = 0; k < input.length; k++) s += w[weights + j * input.length + k] * input[k];
      outv.push(Math.fround(act(s)));
    }
    o = bias + rows;
    return outv;
  };
  const relu = (s) => (s > 0 ? s : 0), sigmoid = (s) => 1 / (1 + Math.exp(-s));
  const result = layer(layer(layer(enc, Hn, relu), Hn, relu), 3, sigmoid);
  assert.equal(o, w.length, 'the reference should use every parameter exactly once');
  return result;
}

test('predict matches a forward pass written separately, on dense and hashed levels', () => {
  // 2^8 slots: the levels with 4, 7 and 12 cells are dense, the ones with 21, 37 and 64 are hashed.
  const cfg = { levels: 6, features: 2, hidden: 12, log2T: 8, minRes: 4, maxRes: 64, gridInit: 0.7, aspect: 0.75, seed: 21 };
  const f = createField(cfg);
  const t = picture(32, 24);
  for (let s = 0; s < 40; s++) f.train(t, 32, 24, 64, 0.01);   // so the weights are not a special case
  const inside = [[0.02, 0.03], [0.31, 0.77], [0.5, 0.5], [0.66, 0.12], [0.999, 0.4], [0.25, 1], [1, 1], [0, 0.6]];
  // Positions past the edge stay in the edge cell. Training never asks for them, but predict can be handed one.
  const outside = [[1.3, 0.5], [-0.2, 0.4], [0.5, 1.7], [0.5, -0.6]];
  for (const [x, y] of inside.concat(outside)) {
    const got = f.predict(x, y), want = referencePredict(f.weights, cfg, x, y);
    for (let c = 0; c < 3; c++) assert.ok(Math.abs(got[c] - want[c]) < 1e-4, `(${x}, ${y}) channel ${c}: ${got[c]} against ${want[c]}`);
  }
});

test('three training steps match Adam written separately', () => {
  const f = createField(Object.assign({ seed: 12 }, TINY));
  const rgb = [0.15, 0.6, 0.95], lr = 0.02, b1 = 0.9, b2 = 0.99;
  const w = Float64Array.from(f.weights), m = new Float64Array(f.params), v = new Float64Array(f.params);
  for (let step = 1; step <= 3; step++) {
    const g = f.gradient(0.5, 0.5, rgb);            // a 1 x 1 picture is always sampled at its centre
    const before = pointLoss(f, 0.5, 0.5, rgb);
    const reported = f.train(new Float32Array(rgb), 1, 1, 1, lr);
    assert.ok(Math.abs(reported - before) < 1e-7, `step ${step}: train reported ${reported}, the error before the update was ${before}`);
    for (let i = 0; i < f.params; i++) {
      m[i] = b1 * m[i] + (1 - b1) * g[i];
      v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
      const mHat = m[i] / (1 - Math.pow(b1, step)), vHat = v[i] / (1 - Math.pow(b2, step));
      if (g[i] !== 0 || m[i] !== 0) w[i] -= lr * mHat / (Math.sqrt(vHat) + 1e-10);
      assert.ok(Math.abs(f.weights[i] - w[i]) < 2e-5, `step ${step}, parameter ${i}: ${f.weights[i]} against ${w[i]}`);
      w[i] = f.weights[i];                           // follow the real weights so rounding does not pile up
    }
  }
});
