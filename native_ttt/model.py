"""Action-conditioned video DiT with per-episode fast query weights."""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import RECIPES
from .memory import QueryMemory


class State(NamedTuple):
    weights: tuple
    start: int = 0
    cache: tuple = ()  # Only the base model uses cross-chunk K/V.

    def repeat(self, copies):
        if self.cache:
            raise ValueError("Batched readout requires a Q-TTT model")
        return State(tuple(w.repeat(copies, 1, 1) if w is not None else None for w in self.weights), self.start)


def time_features(t, dim):
    half = dim // 2
    angles = torch.outer(t.double(), torch.pow(10000, -torch.arange(half).to(t.double()).div(half)))
    return torch.cat((angles.cos(), angles.sin()), dim=1).float()


def rope_angles(dim):
    return torch.outer(torch.arange(1024), 1.0 / torch.pow(10000, torch.arange(0, dim, 2).double().div(dim)))


def rotary_table(angles, grid, start, real_pairs):
    f, h, w = grid
    c = angles.size(1)
    t, y, x = angles.split((c - 2 * (c // 3), c // 3, c // 3), dim=1)
    theta = torch.cat([
        t[start:start + f, None, None].expand(f, h, w, -1),
        y[None, :h, None].expand(f, h, w, -1),
        x[None, None, :w].expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, c)
    if real_pairs:
        return theta.cos().float(), theta.sin().float()
    return torch.polar(torch.ones_like(theta), theta)


def rotate(x, table):
    # Retain the arithmetic of each original RoPE implementation.
    if isinstance(table, tuple):
        cos, sin = table
        a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        out = torch.stack((a * cos - b * sin, a * sin + b * cos), -1)
    else:
        z = torch.view_as_complex(x.double().unflatten(-1, (-1, 2)))
        out = torch.view_as_real(z * table)
    return out.flatten(-2).type_as(x)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).type_as(x) * self.weight


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q, self.norm_k = RMSNorm(dim), RMSNorm(dim)

    def forward(self, x, table, chunks, memory, weight, past):
        query = memory.read(x, self.q, weight) if memory else self.q(x)
        shape = (*x.shape[:2], self.heads, -1)
        q = rotate(self.norm_q(query).view(shape), table).transpose(1, 2)
        k = rotate(self.norm_k(self.k(x)).view(shape), table).transpose(1, 2)
        v = self.v(x).view(shape).transpose(1, 2)
        if chunks > 1:
            # Base pretraining attends to each complete chunk and its prefix.
            size = q.shape[2] // chunks
            out = torch.cat([
                F.scaled_dot_product_attention(part, k[:, :, :end], v[:, :, :end])
                for part, end in zip(q.chunk(chunks, 2), range(size, q.size(2) + 1, size))
            ], 2)
        else:
            if past:
                k = torch.cat((past[0], k), 2)
                v = torch.cat((past[1], v), 2)
            out = F.scaled_dot_product_attention(q, k, v)
        return self.o(out.transpose(1, 2).flatten(2)), (k, v)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.self_attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.memory = None

    def forward(self, x, e, table, chunks, weight, past, write):
        shift, scale, gate, shift2, scale2, gate2 = (self.modulation.unsqueeze(0) + e).unbind(2)
        key = self.norm1(x) * (1 + scale) + shift
        if write and self.memory and not self.memory.regen:
            weight = self.memory.write(key, key, self.self_attn.q, weight)
        attn, kv = self.self_attn(key, table, chunks, self.memory, weight, past)
        x = x + attn * gate
        x = x + self.ffn(self.norm2(x) * (1 + scale2) + shift2) * gate2
        if write and self.memory and self.memory.regen:
            weight = self.memory.write(key, F.layer_norm(x, x.shape[-1:]), self.self_attn.q, weight)
        return x, weight, kv


class Head(nn.Module):
    def __init__(self, dim, patch):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.head = nn.Linear(dim, math.prod(patch) * 16)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        shift, scale = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).unbind(2)
        return self.head(self.norm(x) * (1 + scale) + shift)


class WorldModel(nn.Module):
    """Call forward to read, commit to write. Each action spans five latent frames."""

    def __init__(self, recipe="regen", dim=1152, heads=16, layers=12, grad_checkpoint=False):
        super().__init__()
        self.recipe = RECIPES[recipe]
        self.grad_checkpoint = grad_checkpoint
        self.dim = dim
        self.rows = self.recipe.fast_heads * (dim // heads)
        patch = (1, 2, 2)
        self.patch_embedding = nn.Conv3d(16, dim, kernel_size=patch, stride=patch)
        self.head = Head(dim, patch)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        d = dim // heads
        if dim % heads or d % 2 or d < 6 or self.recipe.fast_heads >= heads:
            raise ValueError("Use even head dimensions >= 6 and leave at least one slow head")
        angles = torch.cat([rope_angles(d - (d // 6) * 4), rope_angles((d // 6) * 2),
                            rope_angles((d // 6) * 2)], dim=1)
        self.register_buffer("angles", angles, persistent=False)
        self.time_embedding = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.action_embedding = nn.Embedding(13, 72)
        self.action_proj = nn.Linear(72, dim)
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.head.head.weight)
        if self.rows:
            for block in self.blocks:
                block.memory = QueryMemory(dim, self.rows, self.recipe)

    def init_state(self, batch):
        if self.rows and not self.recipe.regenerate:
            ref = self.patch_embedding.weight
            return State(tuple(ref.new_zeros(batch, self.rows, self.dim) for _ in self.blocks))
        return State((None,) * len(self.blocks))

    def forward(self, x, t, actions, state=None, write=False):
        batch = x.size(0)
        if state is None:
            state = self.init_state(batch)
        chunks = 1 if actions.ndim == 1 else actions.shape[1]
        if (chunks > 1 and (write or self.rows or state.cache)) or x.size(2) != 5 * chunks:
            raise ValueError("Only base training accepts multiple chunks. Use five latent frames per action.")
        x = self.patch_embedding(x)
        f, h, w = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)
        e = self.time_embedding(time_features(t.flatten(), 256)).view(batch, chunks, -1)
        e = e + self.action_proj(self.action_embedding(actions.view(batch, chunks)))
        if chunks > 1:
            e = e.repeat_interleave(x.size(1) // chunks, dim=1)
        mod = self.time_projection(e).unflatten(2, (6, self.dim))
        table = rotary_table(self.angles, (f, h, w), state.start, self.recipe.regenerate)
        weights, cache = [], []
        for i, block in enumerate(self.blocks):
            past = state.cache[i] if state.cache else None
            args = (x, mod, table, chunks, state.weights[i], past, write)
            if self.grad_checkpoint and torch.is_grad_enabled():
                x, weight, kv = checkpoint(block, *args, use_reentrant=False)
            else:
                x, weight, kv = block(*args)
            weights.append(weight)
            if write and not self.rows:
                cache.append(tuple(z[:, :, -7 * f * h * w:].contiguous() for z in kv))
        if write:
            # Q-TTT has no cross-chunk attention. Relative positions are unchanged on wrap.
            start = (state.start + f) % 1000 if self.rows else state.start + f
            return State(tuple(weights), start, tuple(cache))
        out = self.head(x, e).view(batch, f, h, w, 1, 2, 2, 16)
        return torch.einsum("bfhwpqrc->bcfphqwr", out).reshape(batch, 16, f, h * 2, w * 2)

    def commit(self, clean, actions, state):
        return self(clean, torch.zeros(len(actions), device=clean.device), actions, state, write=True)
