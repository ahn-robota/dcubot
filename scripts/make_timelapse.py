"""Extracts frames from a walking video at a fixed time interval and tiles
them into one timelapse composite image, for the paper's gait-sequence
figure. Needs ffmpeg on PATH (just the CLI binary, not a Python package).

Usage:
    uv run python scripts/make_timelapse.py walk.mp4 --interval 0.5 \
        --start 2.0 --end 6.0 --out_prefix data/paper_logs/timelapse_fwd
    (0.5s apart, trimmed to the 2.0-6.0s span of the source video)
"""
import argparse
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

DPI = 300


def extract_frames(video_path, interval, start, end, frame_width, tmp_dir):
    cmd = ["ffmpeg", "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if end is not None:
        cmd += ["-to", str(end)]
    cmd += ["-i", str(video_path)]
    vf = f"fps=1/{interval}"
    if frame_width:
        vf += f",scale={frame_width}:-1"
    cmd += ["-vf", vf, str(Path(tmp_dir) / "frame_%04d.png")]
    subprocess.run(cmd, check=True, capture_output=True)
    return sorted(Path(tmp_dir).glob("frame_*.png"))


def tile_frames(frame_paths, interval, start, cols, label):
    images = [Image.open(p) for p in frame_paths]
    if not images:
        raise SystemExit("ffmpeg produced no frames -- check --interval/--start/--end against the video's length")
    w, h = images[0].size
    cols = cols or len(images)
    rows = math.ceil(len(images) / cols)

    label_h = 24 if label else 0
    canvas = Image.new("RGB", (w * cols, (h + label_h) * rows), "white")
    draw = ImageDraw.Draw(canvas) if label else None
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        x, y = c * w, r * (h + label_h)
        canvas.paste(img, (x, y))
        if label:
            t = (start or 0.0) + i * interval
            draw.text((x + 4, y + h + 2), f"t={t:.1f}s", fill="black")
    return canvas


def save_outputs(canvas, out_prefix):
    png_path = f"{out_prefix}.png"
    canvas.save(png_path)
    print(f"saved: {png_path}")

    fig, ax = plt.subplots(figsize=(canvas.width / 150, canvas.height / 150))
    ax.imshow(canvas)
    ax.axis("off")
    pdf_path = f"{out_prefix}.pdf"
    fig.savefig(pdf_path, dpi=DPI, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"saved: {pdf_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_path")
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between frames")
    parser.add_argument("--start", type=float, default=None, help="trim: start time into the video, s")
    parser.add_argument("--end", type=float, default=None, help="trim: end time into the video, s")
    parser.add_argument("--frame_width", type=int, default=320, help="each tile's width, px (height scales to match)")
    parser.add_argument("--cols", type=int, default=None, help="tiles per row (default: all in one row)")
    parser.add_argument("--label", action=argparse.BooleanOptionalAction, default=True,
                         help="print t=<seconds>s under each tile (default on)")
    parser.add_argument("--out_prefix", required=True)
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")

    with tempfile.TemporaryDirectory() as tmp_dir:
        frames = extract_frames(args.video_path, args.interval, args.start, args.end, args.frame_width, tmp_dir)
        print(f"{len(frames)} frames extracted")
        canvas = tile_frames(frames, args.interval, args.start, args.cols, args.label)
        save_outputs(canvas, args.out_prefix)


if __name__ == "__main__":
    main()
