"""Play one 30-swap rollout at its native resolution, with accelerated swaps."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def save_gif(video, out):
    if video.shape != (657, 192, 256, 3):
        raise ValueError("Expected a 30-swap RGB rollout (657 frames)")
    schedule = [(f, 70) for f in range(0, 37, 2)]
    for i in range(30):
        start = 37 + 20 * i
        schedule.extend((f, 40) for f in range(start, start + 20, 3))
    schedule.extend((f, 60) for f in range(637, 657))
    schedule[-1] = (656, 2200)
    frames = [Image.fromarray(video[f]) for f, _ in schedule]
    palette = frames[-1].quantize(255)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=[t for _, t in schedule],
                   loop=0, optimize=False, disposal=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path, help="n30_free.npz from evaluate --save-example")
    parser.add_argument("--out", type=Path, default=Path("outputs/pointer.gif"))
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with np.load(args.example) as data:
        save_gif(data["generated"], args.out)
