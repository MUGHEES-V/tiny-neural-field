'use strict';
/* Tests for the Web Worker half of field.js: pacing, resting, and recovery from a bad learning rate.
   The file is loaded into a fake worker with a clock and a timer queue the test controls. */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const SOURCE = fs.readFileSync(process.env.FIELD_JS || path.join(__dirname, '..', 'field.js'), 'utf8');

function fakeWorker() {
  function WorkerGlobalScope() {}
  const self = Object.create(WorkerGlobalScope.prototype);
  const frames = [];
  let timers = [];
  let now = 0;
  self.postMessage = (msg) => frames.push(msg);
  const sandbox = {
    self, WorkerGlobalScope,
    performance: { now: () => now },
    setTimeout: (fn) => { timers.push(fn); return timers.length; },
  };
  vm.createContext(sandbox);
  vm.runInContext(SOURCE, sandbox);
  return {
    frames,
    send: (data) => self.onmessage({ data }),
    /* Run queued timers. Each tick the clock moves on 33 ms, and never inside a tick, so the step count per tick is exact. */
    pump(ticks) {
      let ran = 0;
      while (ran < ticks && timers.length) {
        const fn = timers.shift();
        now += 33;
        fn();
        ran++;
      }
      return ran;
    },
    get pending() { return timers.length; },
    last: () => frames[frames.length - 1],
    events: () => frames.filter((f) => f.event).map((f) => f.event.name),
  };
}

function picture(w, h, shift) {
  const t = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 3, u = x / w, v = y / h;
    t[i] = (u + (shift || 0)) % 1; t[i + 1] = v; t[i + 2] = u > 0.5 ? 0.9 : 0.1;
  }
  return t;
}

const CFG = { seed: 5, levels: 6, hidden: 16, log2T: 10, minRes: 4, maxRes: 32, gridInit: 0.6 };
const W = 16, H = 16;

function start(extra) {
  const wk = fakeWorker();
  wk.send(Object.assign({ type: 'target', id: 'a', w: W, h: H, rgb: picture(W, H).buffer, cfg: CFG, lr: 0.01, rest: 100000 }, extra || {}));
  return wk;
}

test('a new target answers with a ready frame', () => {
  const wk = start();
  assert.equal(wk.frames.length, 1);
  const f = wk.frames[0];
  assert.equal(f.type, 'frame');
  assert.equal(f.id, 'a');
  assert.equal(f.step, 0);
  assert.equal(f.event.name, 'ready');
  assert.ok(f.event.params > 1000);
  assert.equal(new Uint8ClampedArray(f.rgba).length, W * H * 4);
  assert.equal(wk.pending, 1, 'training should be scheduled');
});

test('training starts one step at a time and speeds up to 48 steps a tick', () => {
  const wk = start();
  wk.pump(1);
  assert.equal(wk.last().step, 1);
  wk.pump(39);
  assert.equal(wk.last().step, 40, 'the first 40 ticks train one step each');
  wk.pump(1);
  assert.equal(wk.last().step, 42);
  // One more step per tick for every 40 steps done, so the pace climbs and then holds at 48.
  let biggest = 0, prev = wk.last().step, since = prev;
  for (let i = 0; i < 160; i++) {
    const want = Math.min(48, 1 + Math.floor(since / 40));
    wk.pump(1);
    const did = wk.last().step - prev;
    assert.equal(did, want, `tick ${i}`);
    biggest = Math.max(biggest, did); prev = wk.last().step; since += did;
  }
  assert.equal(biggest, 48);
});

test('the loss falls and every frame carries a full picture', () => {
  const wk = start();
  wk.pump(30);
  const early = wk.last().loss;
  wk.pump(60);
  const late = wk.last().loss;
  assert.ok(late < early / 4, `loss went from ${early} to ${late}`);
  for (const f of wk.frames) assert.equal(new Uint8ClampedArray(f.rgba).length, W * H * 4);
});

test('it rests at the step limit and carries on when asked', () => {
  const wk = start({ rest: 300 });
  wk.pump(1000);
  assert.equal(wk.pending, 0, 'no timer should be left once it rests');
  const end = wk.last();
  assert.equal(end.event.name, 'rested');
  assert.equal(end.running, false);
  assert.ok(end.step >= 300 && end.step < 300 + 48);
  wk.send({ type: 'more', id: 'a', steps: 100 });
  assert.equal(wk.pending, 1);
  wk.pump(1000);
  assert.ok(wk.last().step >= end.step + 100);
  assert.equal(wk.last().event.name, 'rested');
});

test('pausing stops the timers and resuming starts them', () => {
  const wk = start();
  wk.pump(10);
  wk.send({ type: 'run', id: 'a', on: false });
  wk.pump(5);
  const at = wk.last().step;
  assert.equal(wk.pending, 0);
  wk.send({ type: 'run', id: 'a', on: true });
  wk.pump(5);
  assert.ok(wk.last().step > at);
});

test('a learning rate that is far too high is caught and undone', () => {
  const wk = start({ rest: 100000 });
  wk.pump(120);                                  // long enough to learn something and keep a good copy
  const good = wk.last().loss;
  wk.send({ type: 'lr', id: 'a', value: 30, kick: true });
  let caught = null;
  for (let i = 0; i < 400 && !caught; i++) {
    wk.pump(1);
    const f = wk.last();
    if (f.event && (f.event.name === 'restored' || f.event.name === 'restarted')) caught = f;
  }
  assert.ok(caught, 'the health check should fire');
  assert.equal(caught.event.lr, 30, 'the event names the rate that broke it');
  assert.equal(caught.lr, 0.01, 'the rate goes back to the one it started with');
  wk.pump(200);
  const after = wk.last().loss;
  assert.ok(after === after && after < Math.max(good * 3, 0.01), `loss after recovery ${after}, before the damage ${good}`);
});

test('weights that stop being numbers are caught and reported as such', () => {
  const wk = start();
  wk.pump(120);
  wk.send({ type: 'lr', id: 'a', value: 1e39, kick: true });   // too large for a 32-bit float
  let caught = null;
  for (let i = 0; i < 20 && !caught; i++) {
    wk.pump(1);
    const f = wk.last();
    if (f.event && (f.event.name === 'restored' || f.event.name === 'restarted')) caught = f;
  }
  assert.ok(caught, 'the health check should fire within a few ticks');
  assert.equal(caught.event.nan, true);
  assert.equal(caught.lr, 0.01);
  wk.pump(100);
  const after = wk.last().loss;
  assert.ok(after === after && after < 0.05, `loss after recovery: ${after}`);
});

test('a new picture keeps the weights and has to be learned again', () => {
  const wk = start({ rest: 100000 });
  wk.pump(150);
  const learned = wk.last();
  wk.send({ type: 'retarget', id: 'a', rgb: picture(W, H, 0.5).buffer, steps: 2000 });
  wk.pump(3);
  const shocked = wk.last();
  assert.ok(shocked.step > learned.step, 'the step count carries on');
  assert.ok(shocked.loss > learned.loss * 3, `loss should jump: ${learned.loss} to ${shocked.loss}`);
  wk.pump(150);
  assert.ok(wk.last().loss < shocked.loss / 4);
});

test('reset goes back to step zero and trains again', () => {
  const wk = start();
  wk.pump(60);
  wk.send({ type: 'reset', id: 'a' });
  wk.pump(1);
  assert.equal(wk.last().step, 1);
});

test('wreck and scramble keep the network training', () => {
  const wk = start({ rest: 100000 });
  wk.pump(120);
  const learned = wk.last().loss;
  wk.send({ type: 'wreck', id: 'a', x: 0.5, y: 0.5, r: 0.2 });
  wk.send({ type: 'scramble', id: 'a', amount: 0.7 });
  wk.pump(4);
  assert.ok(wk.last().loss > learned * 2);
  wk.pump(300);
  const names = wk.events();
  assert.ok(!names.includes('restarted'), 'damage done by the visitor is not a training failure');
  assert.ok(wk.last().loss < learned * 3);
});

test('two pictures train side by side', () => {
  const wk = start({ rest: 100000 });
  wk.send({ type: 'target', id: 'b', w: W, h: H, rgb: picture(W, H, 0.3).buffer, cfg: CFG, lr: 0.01, rest: 100000 });
  wk.pump(50);
  const ids = new Set(wk.frames.map((f) => f.id));
  assert.deepEqual([...ids].sort(), ['a', 'b']);
  const lastOf = (id) => wk.frames.filter((f) => f.id === id).pop();
  assert.ok(lastOf('a').step > 40 && lastOf('b').step > 40);
});

test('messages for a picture that was never sent are ignored', () => {
  const wk = fakeWorker();
  wk.send({ type: 'more', id: 'nobody' });
  wk.send({ type: 'lr', id: 'nobody', value: 1 });
  assert.equal(wk.frames.length, 0);
  assert.equal(wk.pending, 0);
});
