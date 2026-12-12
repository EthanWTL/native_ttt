"""Probe a 1,000-swap rollout without writing evaluation reveals back to memory."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .checkpoints import load_model
from .config import RECIPES
from .data import Episodes
from .metrics import belief, probe_steps, summarize
from .rollout import commit_swap, sample


def reveal_templates(root, device):
    """The five centroids are exclusively for scoring, from a separate 30-swap split."""
    ds = Episodes(root, "ShellGame/test/n30")
    groups = [[] for _ in range(5)]
    for i, ep in enumerate(ds.episodes):
        groups[ep["final"]].append(torch.tensor(ds.latent(i, mmap=True)[:, -5:]).float())
    if not all(groups):
        raise ValueError("Generate the full n30 split to cover all five template positions")
    return torch.stack([torch.stack(g).mean(0) for g in groups]).to(device)


@torch.no_grad()
def run_shard(model, ds, ids, templates, mode, steps, horizon, seed):
    device = templates.device
    acts = torch.tensor([ds.episodes[i]["actions"] for i in ids], device=device)
    labels = np.array([ds.episodes[i]["ball"][1:horizon + 2] for i in ids])
    videos = [ds.latent(i, mmap=True) for i in ids]

    def observed(c):
        batch = np.stack([z[:, 5 * c:5 * (c + 1)] for z in videos])
        return torch.from_numpy(batch).to(device).float()

    size = len(ids)
    shape = (size, 16, 5, 24, 32)
    gen = torch.Generator(device=device).manual_seed(seed)
    lift, lower = acts[:, 0], acts[:, 1]
    probes = probe_steps(horizon)
    scores, distances = [], []
    state = model.init_state(size)
    for c in range(2):
        state = model.commit(observed(c), acts[:, c], state)
    for k in range(horizon + 1):
        probe = k in probes
        generate = mode == "free" and k < horizon
        if k < horizon:
            action = acts[:, k + 2]
        if probe or generate:
            # The extra reveal is a read-only branch. Batch it with the next
            # action to reproduce the exact noise stream of the four shards.
            both = probe and generate
            commands = torch.cat((lift, action)) if both else (lift if probe else action)
            branch = state.repeat(2) if both else state
            result, first = sample(model, branch, commands, (len(commands), *shape[1:]), steps, gen)
            if probe:
                # Keep the least-squares solve and its Gram matrix in FP32.
                with torch.autocast(device.type, enabled=False):
                    scores.append(belief(first[:size], templates).cpu().numpy())
                dist = (result[:size, None] - templates[None]).square().mean((2, 3, 4, 5))
                distances.append(dist.cpu().numpy())
        if k < horizon:
            swap = result[-size:] if generate else observed(k + 2)
            state = commit_swap(model, state, swap, action, lift, lower, gen)
        if k % 100 == 0 or k == horizon:
            print(f"{mode}  episodes {ids.start}–{ids.stop - 1}  {k}/{horizon} swaps", flush=True)
    return dict(k_done=horizon, probe_k=np.array(probes), gt=labels, belief=np.stack(scores, 1),
                hdist=np.stack(distances, 1), ids=np.array(ids), seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=["regen", "pointer"], default="regen")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", default="free", choices=["free", "tf"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--num", type=int, default=64)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-k", type=int, default=1000)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    ds = Episodes(args.root, "ShellGameLong/test/n1000")
    if min(args.num, args.batch, args.steps, args.max_k) < 1 or args.max_k > 1000 or args.num > len(ds):
        parser.error("Check episode count, horizon, batch and steps")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        torch.distributed.init_process_group("nccl" if args.device == "cuda" else "gloo")
    cfg = RECIPES[args.recipe]
    path = args.ckpt or Path(f"runs/{args.recipe}/ema_{cfg.steps:06d}.pt")
    out = (args.out or Path("outputs") / args.recipe) / f"long_{args.mode}"
    out.mkdir(exist_ok=True, parents=True)
    model = load_model(args.recipe, path, args.device)
    templates = reveal_templates(args.root, args.device)
    paths = []
    for seed, start in enumerate(range(0, args.num, args.batch)):
        dest = out / f"shard_{seed:02d}.npz"
        paths.append(dest)
        if seed % world != rank:
            continue
        ids = range(start, min(start + args.batch, args.num))
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
            rec = run_shard(model, ds, ids, templates, args.mode, args.steps, args.max_k, seed)
        np.savez(dest, **rec)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if rank == 0:
        report = dict(recipe=args.recipe, mode=args.mode, steps=args.steps, batch=args.batch, **summarize(paths))
        (out / "summary.json").write_text(json.dumps(report) + "\n")
        for key in ("read_correct", "sample_correct"):
            print(f"{key}  {report[key]}/{report['total']}  {report[key] / report['total']:.4%}")


if __name__ == "__main__":
    main()
