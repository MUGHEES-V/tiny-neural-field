"""Build the README animation and the share picture from real training runs.

    python tools/media.py

Needs Node and Pillow. For each sample picture it crops a 256 x 256 square the way the demo page does,
runs tools/train.js on it, and lays the frames out. Nothing is drawn by hand: every network frame is
what field.js rendered at that step. The numbers it prints are the ones quoted in the README.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SIDE = 256
STEPS = 3000
SEED = 1
FRAMES = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36, 48, 64, 85, 115, 150, 200, 270, 360, 480, 640, 850, 1150, 1500, 2000, 2500, 3000]
PICTURES = [("woman", "Study of a Young Woman"), ("wave", "Under the Wave off Kanagawa"), ("wheat", "Wheat Field with Cypresses")]
BG, INK, DIM, HOT = (11, 10, 9), (236, 231, 225), (154, 146, 138), (246, 84, 65)


def font(size, bold=False):
    for name in (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def square(path):
    im = Image.open(path).convert("RGB")
    side = min(im.size)
    left, top = (im.width - side) // 2, (im.height - side) // 2
    return im.crop((left, top, left + side, top + side)).resize((SIDE, SIDE), Image.LANCZOS)


def train(name, work):
    target = square(ROOT / "pictures" / f"{name}.jpg")
    ppm = work / f"{name}.ppm"
    target.save(ppm)
    out = work / name
    subprocess.run(["node", str(ROOT / "tools" / "train.js"), str(ppm), str(out), "--steps", str(STEPS), "--seed", str(SEED),
                    "--frames", ",".join(map(str, FRAMES))], check=True)
    log = json.loads((out / "log.json").read_text())
    frames = {row["step"]: Image.open(out / f"step_{row['step']:05d}.ppm").convert("RGB") for row in log["rows"]}
    return target, frames, log


def gif_frame(target, shot, row):
    pad, gap, foot = 14, 12, 46
    w, h = pad * 2 + SIDE * 2 + gap, pad * 2 + SIDE + foot
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    im.paste(target, (pad, pad))
    im.paste(shot, (pad + SIDE + gap, pad))
    y = pad + SIDE + 8
    d.text((pad, y), "the picture", font=font(15), fill=DIM)
    d.text((pad + SIDE + gap, y), f"the network at step {row['step']:,}", font=font(15, True), fill=INK)
    label = f"{row['psnr']:.1f} dB"
    d.text((w - pad - d.textlength(label, font=font(15, True)), y), label, font=font(15, True), fill=HOT)
    return im


def main():
    media = ROOT / "media"
    media.mkdir(exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, _ in PICTURES:
            print(f"--- {name}")
            results[name] = train(name, work)

    # The animation: one picture, every frame step, with a hold on the last frame.
    target, frames, log = results["woman"]
    shots = [gif_frame(target, frames[row["step"]], row) for row in log["rows"]]
    palette = shots[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantised = [s.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG) for s in shots]
    durations = [600] + [150] * (len(shots) - 2) + [3200]
    quantised[0].save(media / "training.gif", save_all=True, append_images=quantised[1:], duration=durations, loop=0, optimize=False)
    print("training.gif", (media / "training.gif").stat().st_size, "bytes,", len(shots), "frames")

    # The share picture: title on the left, the same run at five steps on the right, the other two pictures below.
    W, H = 1280, 640
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((60, 54), "tiny-neural-field", font=font(22, True), fill=HOT)
    d.text((60, 92), "A neural network that learns", font=font(54, True), fill=INK)
    d.text((60, 156), "a picture in your browser tab.", font=font(54, True), fill=INK)
    d.text((60, 236), "Plain JavaScript. No library, no server. Tests check the gradient.", font=font(24), fill=DIM)
    picks = [0, 15, 64, 360, 3000]
    cell, gap = 216, 20
    x0 = 60
    for i, step in enumerate(picks):
        x = x0 + i * (cell + gap)
        im.paste(frames[step].resize((cell, cell), Image.LANCZOS), (x, 320))
        d.text((x, 320 + cell + 10), f"step {step:,}", font=font(20, True), fill=INK if step else DIM)
    d.text((60, 590), "Muhammad Mughees Ul Haq  ·  mugheesulhaq.online", font=font(18), fill=DIM)
    im.save(media / "share.png", optimize=True)
    print("share.png", (media / "share.png").stat().st_size, "bytes")

    # A strip for the README: each picture at five steps.
    cell, gap, label = 150, 6, 22
    strip = Image.new("RGB", (len(picks) * cell + (len(picks) - 1) * gap + cell + gap * 3, len(PICTURES) * (cell + gap) - gap + label), BG)
    d = ImageDraw.Draw(strip)
    for c, step in enumerate(picks):
        d.text((c * (cell + gap) + 2, 2), f"step {step:,}", font=font(13, True), fill=INK)
    d.text((len(picks) * (cell + gap) + gap * 2 + 2, 2), "the picture", font=font(13), fill=DIM)
    for r, (name, _) in enumerate(PICTURES):
        tgt, frs, _ = results[name]
        y = label + r * (cell + gap)
        for c, step in enumerate(picks):
            strip.paste(frs[step].resize((cell, cell), Image.LANCZOS), (c * (cell + gap), y))
        strip.paste(tgt.resize((cell, cell), Image.LANCZOS), (len(picks) * (cell + gap) + gap * 2, y))
    strip.save(media / "steps.png", optimize=True)
    print("steps.png", (media / "steps.png").stat().st_size, "bytes")

    summary = {name: {"parameters": log["parameters"], "node": log["node"],
                      "rows": [r for r in log["rows"] if r["step"] in (0, 15, 64, 360, 1150, 3000)]}
               for name, (_, _, log) in results.items()}
    (media / "runs.json").write_text(json.dumps(summary, indent=2) + "\n", newline="\n")
    for name, s in summary.items():
        print(name, " ".join(f"{r['step']}:{r['psnr']:.1f}dB/{r['seconds']:.1f}s" for r in s["rows"]))


if __name__ == "__main__":
    sys.exit(main())
