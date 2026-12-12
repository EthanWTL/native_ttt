"""Latent episode access and length-bucketed curriculum sampling."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, DistributedSampler, Sampler


class Episodes(Dataset):
    def __init__(self, root, split="ShellGame/train"):
        self.path = Path(root) / split
        with (self.path / "meta.jsonl").open() as f:
            self.episodes = [json.loads(line) for line in f]
        if not self.episodes:
            raise ValueError(f"Empty split {self.path}")

    def __len__(self):
        return len(self.episodes)

    def latent(self, i, mmap=False):
        ep = self.episodes[i]
        video = Path(ep["video"])
        path = self.path / "latents" / video.parent.name / (video.stem + ".npy")
        z = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
        if z.shape != (16, 5 * len(ep["actions"]), 24, 32) or z.dtype != np.float16:
            raise ValueError(f"Invalid Wan latent {path}, {z.shape} {z.dtype}")
        return z

    def __getitem__(self, i):
        ep = self.episodes[i]
        return torch.from_numpy(self.latent(i)).float(), torch.tensor(ep["actions"]), torch.tensor(ep["ball"])


class Curriculum(Sampler):
    """Choose one N uniformly, then sample a whole batch with replacement."""

    def __init__(self, episodes, batch, seed, multinomial):
        self.buckets = [torch.tensor([i for i, ep in enumerate(episodes) if len(ep["actions"]) == n + 3])
                        for n in range(6)]
        if not all(len(bucket) for bucket in self.buckets):
            raise ValueError("Expected training episodes at every horizon from 0 to 5")
        self.batch, self.seed, self.multinomial = batch, seed, multinomial

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed)
        while True:
            # Preserve the distinct sampling streams of the two experiments.
            if self.multinomial:
                n = torch.multinomial(torch.ones(6), 1, generator=rng)
            else:
                n = torch.randint(6, (1,), generator=rng)
            bucket = self.buckets[n.item()]
            yield bucket[torch.randint(len(bucket), (self.batch,), generator=rng)].tolist()


def training_batches(root, recipe, batch, workers, rank, world, step):
    kwargs = dict(num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
    ds = Episodes(root)
    if recipe.fast_heads:
        curr = Episodes(root, "ShellGameCurr/train")
        sampler = Curriculum(ds.episodes + curr.episodes, batch, recipe.seed + step + 7919 * rank, recipe.regenerate)
        yield from DataLoader(ConcatDataset([ds, curr]), batch_sampler=sampler, **kwargs)
    else:
        sampler = DistributedSampler(ds, world, rank, seed=recipe.seed + step, drop_last=True)
        if len(sampler) < batch:
            raise ValueError("Training split smaller than global batch")
        loader = DataLoader(ds, batch_size=batch, sampler=sampler, drop_last=True, **kwargs)
        epoch = 0
        while True:
            sampler.set_epoch(epoch)
            yield from loader
            epoch += 1
