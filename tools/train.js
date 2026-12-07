'use strict';
/* Train on one picture from the command line, with the same settings as the demo page.

     node tools/train.js picture.ppm out-folder [--steps 3000] [--seed 1] [--frames 0,10,100,1000]

   The picture is a binary PPM (P6, 8 bits a channel), because that format needs no decoder.
   Writes one PPM per frame step, plus log.json with the error over the whole picture at each of those steps. */
const fs = require('node:fs');
const path = require('node:path');
const { createField } = require('../field.js');

function readPPM(file) {
  const buf = fs.readFileSync(file);
  let pos = 0;
  const token = () => {
    for (;;) {
      while (buf[pos] === 32 || buf[pos] === 10 || buf[pos] === 13 || buf[pos] === 9) pos++;
      if (buf[pos] !== 35) break;                       // '#' starts a comment line
      while (pos < buf.length && buf[pos] !== 10) pos++;
    }
    const start = pos;
    while (pos < buf.length && buf[pos] > 32) pos++;
    return buf.toString('latin1', start, pos);
  };
  if (token() !== 'P6') throw new Error(file + ' is not a binary PPM (P6)');
  const w = Number(token()), h = Number(token()), max = Number(token());
  if (!(w > 0 && h > 0) || max !== 255) throw new Error(file + ': expected 8 bits a channel');
  pos++;                                                // one whitespace byte ends the header
  if (buf.length - pos < w * h * 3) throw new Error(file + ' is cut short');
  const rgb = new Float32Array(w * h * 3);
  for (let i = 0; i < rgb.length; i++) rgb[i] = buf[pos + i] / 255;
  return { w, h, rgb };
}

function writePPM(file, rgba, w, h) {
  const head = Buffer.from(`P6\n${w} ${h}\n255\n`, 'latin1');
  const body = Buffer.alloc(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) { body[j++] = rgba[i]; body[j++] = rgba[i + 1]; body[j++] = rgba[i + 2]; }
  fs.writeFileSync(file, Buffer.concat([head, body]));
}

function main() {
  const args = process.argv.slice(2);
  const opt = (name, fallback) => { const i = args.indexOf('--' + name); return i < 0 ? fallback : args.splice(i, 2)[1]; };
  const steps = Number(opt('steps', 3000));
  const seed = Number(opt('seed', 1));
  const frames = String(opt('frames', '0,10,30,100,300,1000,' + steps)).split(',').map(Number).filter((n) => n <= steps);
  const [input, outDir] = args;
  if (!input || !outDir) { console.error('usage: node tools/train.js picture.ppm out-folder [--steps N] [--seed N] [--frames a,b,c]'); process.exit(2); }

  const { w, h, rgb } = readPPM(input);
  // The demo page's settings: 512 pixels a step, learning rate 0.01.
  const config = { levels: 10, features: 2, hidden: 32, log2T: 14, minRes: 4, maxRes: 160, gridInit: 0.6, aspect: h / w, seed };
  const BATCH = 512, LR = 0.01;
  const f = createField(config);
  fs.mkdirSync(outDir, { recursive: true });
  const rgba = new Uint8ClampedArray(w * h * 4);
  const want = new Set(frames), rows = [];
  let trainMs = 0;

  const record = () => {
    const mse = f.evaluate(rgb, w, h);
    f.render(rgba, w, h);
    writePPM(path.join(outDir, `step_${String(f.step).padStart(5, '0')}.ppm`), rgba, w, h);
    const row = { step: f.step, mse, psnr: -10 * Math.log10(mse), seconds: trainMs / 1000 };
    rows.push(row);
    console.log(`step ${String(row.step).padStart(5)}   error ${mse.toFixed(5)}   PSNR ${row.psnr.toFixed(1)} dB   ${row.seconds.toFixed(1)} s of training`);
  };

  if (want.has(0)) record();
  while (f.step < steps) {
    const t0 = performance.now();
    f.train(rgb, w, h, BATCH, LR);
    trainMs += performance.now() - t0;
    if (want.has(f.step)) record();
  }
  fs.writeFileSync(path.join(outDir, 'log.json'), JSON.stringify({
    picture: path.basename(input), width: w, height: h, batch: BATCH, learningRate: LR, config,
    parameters: f.params, gridParameters: f.gridParams, networkParameters: f.mlpParams, node: process.version, rows,
  }, null, 2) + '\n');
}

main();
