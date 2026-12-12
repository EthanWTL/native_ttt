"""Score decoded last frames after 5, 10, 20 or 30 swaps."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .checkpoints import load_model
from .config import RECIPES
from .data import Episodes
from .rollout import rollout
from .vae import VAE, WAN, ball_slot


def pixels(frames):
    return (frames * 255).round().byte().cpu().numpy()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=RECIPES, default="regen")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--vae", default=WAN)
    parser.add_argument("--modes", nargs="+", choices=["tf", "free"], default=["tf", "free"])
    parser.add_argument("--swaps", type=int, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--num", type=int, default=64)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--save-example", action="store_true", help="Save the first rollout of each split as RGB arrays")
    args = parser.parse_args()
    if min(args.batch, args.num, args.steps) < 1 or not all(5 <= n <= 30 for n in args.swaps):
        parser.error("Require positive batch, num and steps, and 5 to 30 swaps")
    recipe = RECIPES[args.recipe]
    path = args.ckpt or Path(f"runs/{args.recipe}/ema_{recipe.steps:06d}.pt")
    model = load_model(args.recipe, path, args.device)
    vae = VAE(args.vae, args.device)
    out = args.out or Path("outputs") / args.recipe
    out.mkdir(exist_ok=True, parents=True)
    scores = {}
    for n in args.swaps:
        ds = Episodes(args.root, f"ShellGame/test/n{n:02d}")
        if len(ds) < args.num:
            parser.error(f"Requested {args.num} episodes but only {len(ds)} available")
        loader = DataLoader(Subset(ds, range(args.num)), batch_size=args.batch)
        for mode in args.modes:
            hits = 0
            for i, (z, acts, ball) in enumerate(loader):
                save = args.save_example and i == 0
                z, acts = z.to(args.device), acts.to(args.device)
                with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
                    x, video = rollout(model, z, acts, mode, args.steps, i * args.batch, save)
                frames = vae.decode(x)[:, -1]
                # The original pointer detector uses RGB8, the regen detector uses [0,1].
                frames = frames.cpu().numpy() if recipe.regenerate else pixels(frames)
                hits += sum(ball_slot(f) == slot for f, slot in zip(frames, ball[:, -1].tolist()))
                if save:
                    np.savez_compressed(out / f"n{n:02d}_{mode}.npz",
                                        gt=pixels(vae.decode(z[:1]))[0],
                                        generated=pixels(vae.decode(video.to(args.device)))[0])
            key = f"n{n:02d}_{mode}"
            scores[key] = hits / args.num
            print(f"{key}  {hits}/{args.num}  {scores[key]:.2%}", flush=True)
    report = dict(recipe=args.recipe, steps=args.steps, episodes=args.num, batch=args.batch, accuracy=scores)
    (out / "short.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
