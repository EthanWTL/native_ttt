"""Frozen Wan2.1 VAE and last-frame ball detection."""

import numpy as np
import torch

WAN = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


class VAE:
    def __init__(self, source=WAN, device="cuda"):
        from diffusers import AutoencoderKLWan

        self.device = device
        self.model = AutoencoderKLWan.from_pretrained(
            source, subfolder="vae", torch_dtype=torch.float32
        ).to(device).eval()
        cfg = self.model.config
        self.mean = torch.tensor(cfg.latents_mean, device=device).view(1, 16, 1, 1, 1)
        self.std = torch.tensor(cfg.latents_std, device=device).view(1, 16, 1, 1, 1)

    @torch.no_grad()
    def encode(self, rgb):
        x = torch.from_numpy(rgb).to(self.device).permute(0, 4, 1, 2, 3).float() / 127.5 - 1
        z = self.model.encode(x).latent_dist.mode()
        return ((z - self.mean) / self.std).half().cpu().numpy()

    @torch.no_grad()
    def decode(self, latent):
        x = self.model.decode(latent.float() * self.std + self.mean).sample
        return ((x.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 4, 1)


def ball_slot(frame):
    """Return the zero-based region with most red pixels, or -1 if none."""
    f = np.asarray(frame, dtype=np.float32)
    if f.max() > 1.5:
        f = f / 255.0
    red = f[..., 0] - np.maximum(f[..., 1], f[..., 2]) > 0.18
    counts = [region.sum() for region in np.array_split(red, 5, axis=1)]
    return int(np.argmax(counts)) if max(counts) else -1
