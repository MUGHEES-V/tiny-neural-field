'use strict';
/* Do the tests notice when the maths is wrong?

     node tools/mutants.js

   Each entry below breaks field.js in one small way. The script writes the broken copy to a temporary
   folder, runs the whole test suite against it, and expects at least one test to fail.
   A break that every test still passes is a hole in the tests, and the script exits with an error. */
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const ROOT = path.join(__dirname, '..');
const SOURCE = fs.readFileSync(path.join(ROOT, 'field.js'), 'utf8');
const TESTS = fs.readdirSync(path.join(ROOT, 'test')).filter((f) => f.endsWith('.test.js')).map((f) => path.join(ROOT, 'test', f));

const MUTANTS = [
  ['backward: the sigmoid slope is left out',
    'const d = e * scale * out[c] * (1 - out[c]);', 'const d = e * scale;'],
  ['backward: the second layer ignores which units were switched off',
    'if (h2[j] <= 0) continue;', ''],
  ['backward: the first layer ignores which units were switched off',
    'if (h1[j] <= 0) continue;', ''],
  ['backward: the grid gradient loses its interpolation weight',
    'g[i * F + f] += wt * dEnc[l * F + f];', 'g[i * F + f] += dEnc[l * F + f];'],
  ['backward: the first layer sends back the wrong weight',
    'g[r + k] += d * enc[k]; dEnc[k] += d * p[r + k];', 'g[r + k] += d * enc[k]; dEnc[k] += d * p[r + j];'],
  ['forward: the hash gives the bottom corners the same slots as the top corners',
    'hy1 = Math.imul(y0 + 1, 0x9E3779B1);', 'hy1 = Math.imul(y0, 0x9E3779B1);'],
  ['forward: a dense level reads the wrong corner below',
    'i01 = i00 + w; i11 = i01 + 1;', 'i01 = i00 + w - 1; i11 = i01 + 1;'],
  ['forward: the right edge of the picture is not clamped',
    'if (x0 >= rx[l]) x0 = rx[l] - 1;', ''],
  ['forward: the second layer has no switch-off',
    'h2[j] = s > 0 ? s : 0;', 'h2[j] = s;'],
  ['Adam: no bias correction',
    'const a = lr * Math.sqrt(c2) / c1;', 'const a = lr;'],
  ['Adam: the network gradients are never cleared',
    'p[i] -= a * m[i] / (Math.sqrt(v[i]) + eps);\n        g[i] = 0;\n      }\n      return loss', 'p[i] -= a * m[i] / (Math.sqrt(v[i]) + eps);\n      }\n      return loss'],
  ['Adam: a grid slot touched twice in a step is updated twice',
    'if (stamp[i] !== step) { stamp[i] = step; touched[nTouched++] = i; }', 'touched[nTouched++] = i;'],
  ['train: the reported loss is not divided by the three channels',
    'return loss / (3 * batch);', 'return loss / batch;'],
  ['render: red and blue are swapped',
    'rgba[o] = out[0] * 255 + 0.5; rgba[o + 1] = out[1] * 255 + 0.5; rgba[o + 2] = out[2] * 255 + 0.5;', 'rgba[o] = out[2] * 255 + 0.5; rgba[o + 1] = out[1] * 255 + 0.5; rgba[o + 2] = out[0] * 255 + 0.5;'],
  ['restore: the step count is not put back',
    'p.set(s.p); m.set(s.m); v.set(s.v); step = s.step;', 'p.set(s.p); m.set(s.m); v.set(s.v);'],
  ['wreck: the damage also hits the network layers',
    'p[i * F + f] = (rand() * 2 - 1) * amount; m[i * F + f] = 0;', 'p[i * F + f] = (rand() * 2 - 1) * amount; p[N - 1 - f] += 0.01; m[i * F + f] = 0;'],
  ['worker: the health check never fires',
    'const dead = !finite ||', 'const dead = false; const unused = !finite ||'],
  ['worker: weights that are not numbers go unnoticed',
    'const dead = !finite ||', 'const dead = false && !finite ||'],
  ['worker: no pace limit',
    'const want = Math.min(48, 1 + Math.floor(job.since / 40));', 'const want = 1 + Math.floor(job.since / 40);'],
  ['worker: it never rests',
    'if (job.stopAt && f.step >= job.stopAt && !event) {', 'if (false) {'],
  ['worker: a new picture throws the weights away',
    "job.target = new Float32Array(d.rgb); job.since = 30;", "job.target = new Float32Array(d.rgb); f.reset(); job.since = 30;"],
];

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'field-mutants-'));
const file = path.join(dir, 'field.js');
let caught = 0, missed = 0, unapplied = 0;

for (const [name, from, to] of MUTANTS) {
  const parts = SOURCE.split(from);
  if (parts.length !== 2) { console.log(`NOT APPLIED  ${name} (the text was found ${parts.length - 1} times)`); unapplied++; continue; }
  fs.writeFileSync(file, parts.join(to));
  const run = spawnSync(process.execPath, ['--test'].concat(TESTS), { env: Object.assign({}, process.env, { FIELD_JS: file }), encoding: 'utf8' });
  if (run.status !== 0) {
    const failed = (run.stdout.match(/^(?:ℹ|#) fail (\d+)/m) || [])[1] || '?';
    console.log(`caught       ${name}  (${failed} of the tests failed)`);
    caught++;
  } else {
    console.log(`MISSED       ${name}`);
    missed++;
  }
}
fs.rmSync(dir, { recursive: true, force: true });

console.log(`\n${caught} of ${MUTANTS.length} breaks caught, ${missed} missed, ${unapplied} not applied`);
process.exit(missed || unapplied ? 1 : 0);
