"""Training recipes for the released experiments. Batch sizes are global."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    run: str
    base_step: int | None
    fast_heads: int
    steps: int = 12_000
    batch: int = 8
    lr: float = 1e-4
    warmup: int = 200
    ema: float = 0.999
    seed: int = 0
    write_blocks: int = 4
    eta_init: float = 1e-3
    eta_lr: float = 1e-3
    regenerate: bool = False
    save_every: int = 500
    keep_every: int = 2_000


RECIPES = {
    "base": Recipe("shellgame_normuon", None, 0, steps=200_000, batch=16, lr=2e-4,
                   warmup=1_000, ema=0.9999, save_every=5_000, keep_every=10_000),
    "pointer": Recipe("a1_fast2", 200_000, 2, keep_every=4_000),
    "regen": Recipe("wk8_regen", 160_000, 4, regenerate=True),
}
