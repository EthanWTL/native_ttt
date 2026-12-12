"""Pretrain the chunk-causal DiT or fine-tune the two native Q-TTT recipes."""

import argparse
import copy
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .checkpoints import initialize
from .config import RECIPES
from .data import training_batches
from .model import WorldModel
from .normuon import NorMuon
from .rollout import commit_swap


def sigma(shape, device):
    u = torch.rand(shape, device=device)
    return 3 * u / (1 + 2 * u)


def base_loss(model, z, actions):
    batch, chunks = actions.shape
    sig = sigma((batch, chunks), z.device)
    use_prefix = torch.rand(batch, device=z.device) < 0.5
    prefix = torch.randint(1, chunks, (batch,), device=z.device) * use_prefix
    clean = torch.arange(chunks, device=z.device)[None] < prefix[:, None]
    sig = sig.masked_fill(clean, 0)
    scale = sig.repeat_interleave(5, dim=1)[:, None, :, None, None]
    noise = torch.randn_like(z)
    velocity = model((1 - scale) * z + scale * noise, sig * 1000, actions)
    error = (velocity - (noise - z)).square().mean((1, 3, 4)).view(batch, chunks, 5).mean(-1)
    return (error * ~clean).sum() / (~clean).sum()


def unroll_loss(model, z, actions):
    """Teacher-forced clean commits and noisy reads. No position labels enter the loss."""
    batch, chunks = actions.shape
    state = model.init_state(batch)
    losses = []
    for c, action in enumerate(actions.unbind(1)):
        x = z[:, :, 5 * c:5 * (c + 1)]
        if c:
            sig = sigma((batch,), z.device)
            noise = torch.randn_like(x)
            s = sig[:, None, None, None, None]
            pred = model((1 - s) * x + s * noise, sig * 1000, action, state)
            losses.append((pred.float() - (noise - x)).square().mean((1, 2, 3, 4)))
        if c < 2:
            state = model.commit(x, action, state)
        elif c < chunks - 1:
            state = commit_swap(model, state, x, action, actions[:, 0], actions[:, 1])
    losses = torch.stack(losses, 1)
    if model.recipe.regenerate:
        return losses.sum(1).mean() / (chunks - 1)
    return losses.mean()


class Objective(nn.Module):
    """Wrap the whole unroll in a single distributed forward pass."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, z, actions):
        loss = unroll_loss if self.model.rows else base_loss
        return loss(self.model, z, actions)


def optimizer(model, recipe):
    eta = [p for n, p in model.named_parameters() if ".memory.eta." in n]
    excluded = {id(p) for p in eta}
    mats = [m.weight for m in model.modules() if isinstance(m, nn.Linear) and id(m.weight) not in excluded]
    excluded.update(id(m) for m in mats)
    opt = NorMuon(mats, [p for p in model.parameters() if id(p) not in excluded], lr=recipe.lr)
    if eta:
        opt.add_param_group(dict(params=eta, muon=False, lr=recipe.eta_lr, weight_decay=0.0))
    for group in opt.param_groups:
        group["base_lr"] = group["lr"]
    return opt


def save(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=RECIPES, required=True)
    parser.add_argument("--base", type=Path, help="Override the recipe's base EMA")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, help="Default runs/<recipe>")
    parser.add_argument("--resume", action="store_true", help="Resume last.pt from --out")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch", type=int, help="Global batch size")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA. Run python -m unittest discover -s tests for CPU checks.")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    gpu = int(os.environ.get("LOCAL_RANK", 0))
    cfg = RECIPES[args.recipe]
    cfg = replace(cfg, **{k: v for k, v in vars(args).items() if k in ("steps", "batch") and v is not None})
    if cfg.batch < world or cfg.batch % world or cfg.steps < 1 or args.log_every < 1:
        parser.error("Use positive steps, log interval and a batch divisible by the number of GPUs")
    if not cfg.fast_heads and args.base:
        parser.error("The base model trains from scratch")
    out = args.out or Path("runs") / args.recipe
    last = out / "last.pt"
    if last.exists() and not args.resume:
        parser.error(f"{last} exists. Use --resume or a new --out")
    torch.cuda.set_device(gpu)
    if world > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(cfg.seed)
    model = WorldModel(args.recipe, grad_checkpoint=bool(cfg.fast_heads))
    if cfg.fast_heads and not args.resume:
        initialize(model, args.base or Path(f"runs/base/ema_{cfg.base_step:06d}.pt"))
    model.cuda()
    obj = Objective(model)
    if world > 1:
        obj = DistributedDataParallel(obj, device_ids=[gpu], broadcast_buffers=False)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opt = optimizer(model, cfg)
    step = 0
    if args.resume:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["recipe"] != args.recipe:
            raise ValueError("Checkpoint recipe mismatch")
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        del ck
    torch.manual_seed(cfg.seed + rank + step)
    batches = training_batches(args.root, cfg, cfg.batch // world, args.workers, rank, world, step)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "recipe.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    while step < cfg.steps:
        z, acts, _ = next(batches)
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] * min(1.0, (step + 1) / cfg.warmup)
        opt.zero_grad(set_to_none=True)
        # A detached imagined read must never cache detached BF16 weights for a later write.
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=not cfg.regenerate):
            loss = obj(z.cuda(non_blocking=True), acts.cuda(non_blocking=True))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for avg, param in zip(ema.parameters(), model.parameters()):
                avg.lerp_(param, 1 - cfg.ema)
        step += 1
        if rank == 0:
            if step % args.log_every == 0 or step == cfg.steps:
                record = {"step": step, "loss": loss.item(), "grad_norm": norm.item(), "lr": opt.param_groups[0]["lr"]}
                print(json.dumps(record), flush=True)
                with (out / "train.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
            if step % cfg.save_every == 0 or step == cfg.steps:
                save(last, dict(model=model.state_dict(), ema=ema.state_dict(), step=step,
                                opt=opt.state_dict(), recipe=args.recipe))
            if step % cfg.keep_every == 0 or step == cfg.steps:
                save(out / f"ema_{step:06d}.pt", ema.state_dict())
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
