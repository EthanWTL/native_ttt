"""One learned delta-rule step on the last rows of a native query projection."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class QueryMemory(nn.Module):
    """Pointer stores the delta. Regeneration stores the effective fast rows.

    The representations are equivalent in exact arithmetic. The two read paths
    preserve the original checkpoints' matmul and rounding order under BF16.
    """

    def __init__(self, dim, rows, recipe):
        super().__init__()
        self.rows = rows
        self.regen = recipe.regenerate
        self.target = nn.Linear(dim, rows, bias=False)
        self.eta = nn.Linear(dim, 1)
        nn.init.zeros_(self.target.weight)
        nn.init.zeros_(self.eta.weight)
        nn.init.constant_(self.eta.bias, math.log(math.expm1(recipe.eta_init)))
        blocks = recipe.write_blocks
        if rows % blocks or dim % blocks:
            raise ValueError("The write blocks must divide both matrix dimensions")
        mask = torch.block_diag(*[torch.ones(rows // blocks, dim // blocks)] * blocks)
        self.register_buffer("mask", mask, persistent=False)

    def read(self, x, q, state):
        if state is None:
            return q(x)
        if self.regen:
            slow = F.linear(x, q.weight[:-self.rows], q.bias[:-self.rows])
            fast = x @ state.mT + q.bias[-self.rows:]
            return torch.cat((slow, fast), dim=-1)
        return q(x) + F.pad(x @ state.mT, (x.shape[-1] - self.rows, 0))

    def write(self, key, target_input, q, state):
        slow = q.weight[-self.rows:]
        target = self.target(target_input)
        eta = F.softplus(self.eta(key).float())
        n = key.shape[1]
        if self.regen:
            delta = None if state is None else state - slow
            error = (0 if delta is None else (key @ delta.mT).float()) - target
            gradient = (error.float() / n * eta).mT @ key
            fast = (slow if state is None else state) - gradient * self.mask
        else:
            error = (key @ state.mT).float() - target.float()
            gradient = (error * eta / n).mT @ key
            fast = slow + (state - gradient * self.mask)
        # Restore each row's original norm after the masked gradient step.
        fast = fast * (slow.norm(dim=-1, keepdim=True) / fast.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        return fast if self.regen else fast - slow
