"""Encode complete episodes so the causal VAE cache spans all swaps."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from datagen.generate import datasets
from native_ttt.vae import VAE, WAN, ball_slot


def read_video(path, ep):
    cap = cv2.VideoCapture(str(path))
    frames = np.empty((ep["num_frames"], 192, 256, 3), dtype=np.uint8)
    try:
        for frame in frames:
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Missing or truncated video {path}")
            frame[:] = bgr[..., ::-1]
        if cap.read()[0]:
            raise ValueError(f"Unexpected frames in {path}")
    finally:
        cap.release()
    if ball_slot(frames[16]) != ep["start"] or ball_slot(frames[-1]) != ep["final"]:
        raise ValueError(f"Rendered ball disagrees with metadata in {path}")
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--sets", nargs="+", choices=datasets(), default=list(datasets()))
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--vae", default=WAN)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch size must be positive")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    vae = VAE(args.vae, args.device)
    for name in args.sets:
        metas = sorted((args.root / name).rglob("meta.jsonl"))
        if not metas:
            raise FileNotFoundError(f"Generate {name} first")
        for meta in metas:
            groups = defaultdict(list)
            for line in meta.read_text().splitlines()[rank::world]:
                ep = json.loads(line)
                video = meta.parent / ep["video"]
                out = meta.parent / "latents" / video.parent.name / (video.stem + ".npy")
                if not out.exists():
                    groups[ep["num_frames"]].append((ep, video, out))
            for frames, items in groups.items():
                batch = 1 if frames > 1000 else args.batch
                for i in range(0, len(items), batch):
                    chunk = items[i:i + batch]
                    rgb = np.empty((len(chunk), frames, 192, 256, 3), dtype=np.uint8)
                    for j, (ep, path, _) in enumerate(chunk):
                        rgb[j] = read_video(path, ep)
                    z = vae.encode(rgb)
                    del rgb
                    for (ep, _, out), latent in zip(chunk, z):
                        if latent.shape != (16, 5 * len(ep["actions"]), 24, 32):
                            raise ValueError(f"Unexpected latent shape {latent.shape}")
                        out.parent.mkdir(parents=True, exist_ok=True)
                        tmp = out.with_suffix(".tmp")
                        with tmp.open("wb") as f:
                            np.save(f, latent)
                        tmp.replace(out)
                    if i % (50 * batch) == 0 or i + batch >= len(items):
                        print(f"[rank {rank}] {meta.parent} {frames} frames, {i + len(chunk)}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
