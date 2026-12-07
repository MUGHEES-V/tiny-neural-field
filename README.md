# tiny-neural-field

A neural network that learns one picture, training live in your browser tab. Plain JavaScript, one file, no library.

<p align="center">
  <a href="https://mughees-v.github.io/tiny-neural-field/"><img src="media/training.gif" width="540" alt="On the left, a painting. On the right, the network's picture of it, going from grey noise at step 0 to a close copy at step 3,000."></a>
</p>

<p align="center"><b><a href="https://mughees-v.github.io/tiny-neural-field/">Open the live demo</a></b> · nothing to install, nothing uploaded</p>

<p align="center"><a href="https://github.com/MUGHEES-V/tiny-neural-field/actions/workflows/test.yml"><img src="https://github.com/MUGHEES-V/tiny-neural-field/actions/workflows/test.yml/badge.svg" alt="Test status on GitHub Actions"></a></p>

The network starts from random numbers. It is shown 512 random pixels at a time and corrected, step after step, until it can draw the whole picture. The forward pass, the backward pass and the Adam optimiser are written out by hand in [field.js](field.js). There is no TensorFlow, no WebGL and no WebGPU.

In the demo you can:

- **Drop in your own picture.** It is read by the page and never leaves the tab.
- **Type a word** and watch the network learn to write it.
- **Change the picture and keep the weights**, so the network has to unlearn the old one first.
- **Push the learning rate too high.** The loss blows up, the trainer notices, puts the last good weights back and says what happened.
- **Drag across the picture** to overwrite the weights under the pointer with noise, then watch the hole heal.

![Three pictures, each shown as the network draws it at steps 0, 15, 64, 360 and 3,000, next to the real picture](media/steps.png)

## Results

Measured on 8 December 2026 with `python tools/media.py`: Node 26.13 on a Ryzen 9 9950X, one thread. Each picture is cropped to 256 × 256, the seed is 1, each step uses 512 pixels, and the learning rate is 0.01. The network has 75,997 parameters. PSNR is over every pixel of the picture it trained on.

| Picture | Step 0 | Step 64 | Step 360 | Step 1,150 | Step 3,000 | Training time for 3,000 steps |
|---|---|---|---|---|---|---|
| Study of a Young Woman (Vermeer) | 8.5 dB | 22.2 dB | 30.3 dB | 35.3 dB | 38.6 dB | 3.7 s |
| Under the Wave off Kanagawa (Hokusai) | 8.9 dB | 15.7 dB | 19.6 dB | 23.5 dB | 26.8 dB | 3.5 s |
| Wheat Field with Cypresses (van Gogh) | 13.5 dB | 20.5 dB | 23.7 dB | 26.1 dB | 28.6 dB | 3.4 s |

The portrait is mostly smooth and dark, so it is easy. The print and the brushwork are full of fine detail, and at step 3,000 they are 10 to 12 dB behind. The full numbers are in [media/runs.json](media/runs.json).

In the browser the page reported between 190 and 280 steps a second on the same machine, in headless Chrome 158, with the whole picture redrawn every tick.

These numbers say how well the network memorised one picture. There is no test set here, because there is nothing to generalise to. See [Limits](#limits).

## How it works

**The picture is a function.** The network takes a position `(x, y)` and answers with a colour `(r, g, b)`. Training asks for random pixels, compares the answers with the real picture, and moves every weight a little to make the squared error smaller.

**Ten grids, coarse to fine.** A small network given raw coordinates learns a blur. So the position first goes through ten grids of learned numbers, with 4, 6, 9, 14, 21, 31, 47, 70, 106 and 160 cells across. At each grid the four corners around the position are blended, which gives two numbers per grid and twenty in all. The first nine grids are stored whole. The finest has 25,921 corners and only 16,384 slots, so corners share slots through a hash, and training sorts out the clashes. This is the multiresolution hash encoding of Müller, Evans, Schied and Keller (2022), cut down to two dimensions.

**A small network on top.** Twenty numbers in, two hidden layers of 32 units with ReLU, three sigmoid outputs. That is 1,827 of the 75,997 parameters. The other 74,170 are the grids.

**Adam, with a sparse update.** A step touches at most 4 corners per grid per pixel. Grid slots that saw no gradient in a step are left alone, moments included, so a step costs what it touched and not the size of the table.

**A health check.** The worker keeps a copy of the last good weights. If the loss stops being a number, or jumps and stays up, it puts that copy back, returns the learning rate to where it started and reports it. The thresholds are in the `tick` function.

| Part | Where |
|---|---|
| Grid layout, encoding, forward pass | [field.js](field.js), `createField`, `encode`, `forward` |
| Backward pass | `backward` |
| Adam and the sparse grid update | `train` |
| Pacing, resting and the health check | the worker half of the same file, `tick` |
| The page | [index.html](index.html) |

`field.js` is 420 lines: 309 for the network and the optimiser, the rest for the Web Worker loop.

## Use it

In Node, or anywhere that can load a script:

```js
const { createField } = require('./field.js');

const field = createField({ levels: 10, features: 2, hidden: 32, log2T: 14, minRes: 4, maxRes: 160, gridInit: 0.6, seed: 1 });

// target: Float32Array of r, g, b in 0..1, width * height * 3 long
for (let step = 0; step < 3000; step++) field.train(target, width, height, 512, 0.01);

field.predict(0.5, 0.5);                 // [r, g, b] at the centre
field.render(rgba, width, height);       // fill a Uint8ClampedArray, at any size
field.evaluate(target, width, height);   // mean squared error over the whole picture
```

`tools/train.js` does this from the command line for a PPM picture and writes the frames.

In a page, the same file is the worker:

```js
const worker = new Worker('field.js');
worker.onmessage = (ev) => {
  const { step, loss, rgba, w, h, event } = ev.data;   // one frame: the whole picture at one step
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
};
worker.postMessage({ type: 'target', id: 'a', w: 256, h: 256, rgb: target.buffer, lr: 0.01 }, [target.buffer]);
```

Other messages: `run` (pause and resume), `lr`, `reset`, `scramble`, `wreck`, `more` and `retarget`. Events on a frame: `ready`, `rested`, `restored` and `restarted`.

To run the demo on your own machine, serve the folder over HTTP, because a browser will not start a worker from a `file://` address:

```
python -m http.server 8000
```

## Tests

```
node --test             # 28 tests
node tools/mutants.js   # breaks the code 21 ways and expects the tests to fail each time
```

What the tests check:

- **The gradient.** For a small network with hashed levels that collide, the hand-written gradient of every parameter is compared with a finite difference, at three points for five seeds.
- **The forward pass.** `predict` is compared with a second forward pass written separately inside the test, on dense and hashed levels and at positions past the edge.
- **The optimiser.** Three training steps are compared with Adam written separately.
- **Learning.** The error over a whole test pattern falls by more than 50 times in 600 steps.
- **The worker loop**, run in a fake worker with a clock the test controls: the pace per tick, resting at the step limit, pause and resume, recovery from a learning rate of 30 and from one too large for a 32-bit float, changing the picture with the weights kept, two pictures at once.

A test suite that passes proves little by itself, so `tools/mutants.js` breaks `field.js` in one small way at a time and runs the whole suite against the broken copy. On the first run the tests caught 18 of 20 breaks. The two they missed were a missing clamp for positions past the edge of the picture, and a health check that ignored weights that were no longer numbers. I added a test for each and one more break. The tests now catch 21 of 21.

## What was run

All on 8 December 2026, on Windows 11 with Node 26.13 unless a line says otherwise:

- `node --test`: 28 of 28 pass.
- `node tools/mutants.js`: 21 of 21 breaks caught.
- `python tools/media.py`: made the animation, the strip and the table above.
- The page, served locally and driven in headless Chrome 158 by script. The step counter ran. A learning rate of 10 produced the "weights were put back" message. Changing the picture, typing a word, pausing, starting over and scrambling all worked. A picture given through the file button and one dropped on the page were both learned, with the centre and corner pixels within 1 of the right colour, and a text file was refused with a message. A drag across the picture left a visible patch of noise that healed. With reduced motion set, training waited for the button. At a phone-sized window, 390 wide, nothing overflowed sideways. The console showed no errors or failed requests.
- The published demo, driven the same way after it went live: training, the learning-rate recovery, a change of picture, a typed word and the reduced-motion start all worked, with no console errors.
- On GitHub Actions, on Linux with Node 22 and Node 24: the 28 tests passed and the 21 breaks were caught, on the first run there and on the second. Every push that touches the code runs both again. The tests take under a minute on GitHub's machines. The mutation step took between 14 and 22 minutes in those two runs.
- For the gradient test I moved the backward pass into its own function. To check that this changed nothing, I trained this file and the original from my site side by side on two set-ups. After 400 steps every weight was identical.

Not run: any browser other than Chrome, any real phone, and any touch screen.

## Limits

- **It memorises one picture.** Nothing here generalises, and every error figure is on the picture it trained on.
- **It is not compression.** 75,997 parameters at 32 bits are 304,000 bytes. The 256 × 256 picture is 197,000 bytes before any compression.
- **One CPU thread.** The demo is fixed at 256 × 256. I have not measured larger pictures.
- **Two dimensions only.** The paper this follows is about 3D scenes. This is the 2D picture case and nothing more.
- **The health check thresholds were chosen by hand** for a starting learning rate of 0.01.
- **The command-line tool reads PPM only**, so that Node needs no picture decoder.

## Where it came from

This is the trainer behind the live portrait and the learned page titles on [my site](https://mugheesulhaq.online). I pulled it out into its own repo in December 2026 and added the demo page, the tests and the mutation check.

## Credits

- The grid is from Thomas Müller, Alex Evans, Christoph Schied and Alexander Keller, "Instant Neural Graphics Primitives with a Multiresolution Hash Encoding", ACM Transactions on Graphics 41(4), article 102, 2022. [arXiv:2201.05989](https://arxiv.org/abs/2201.05989). The code here is written from scratch and shares none of theirs.
- The optimiser is Adam: Diederik Kingma and Jimmy Ba, "Adam: A Method for Stochastic Optimization", 2014. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).
- The three pictures are public-domain works from The Metropolitan Museum of Art's Open Access collection, scaled down: [Study of a Young Woman](https://www.metmuseum.org/art/collection/search/437879) by Johannes Vermeer, [Under the Wave off Kanagawa](https://www.metmuseum.org/art/collection/search/45434) by Katsushika Hokusai, and [Wheat Field with Cypresses](https://www.metmuseum.org/art/collection/search/436535) by Vincent van Gogh.

## Licence

The code is under the [MIT licence](LICENSE). The pictures in `pictures/` are in the public domain.

Made by [Muhammad Mughees Ul Haq](https://mugheesulhaq.online), a machine learning engineer in Lahore.
