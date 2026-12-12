"""Shared read, regenerate and commit order for training and evaluation."""

import torch


@torch.no_grad()
def predict_once(model, state, action, shape, generator=None):
    """A one-step estimate of the clean latent at sigma=1."""
    z = torch.randn(shape, device=action.device, generator=generator)
    return z - model(z, torch.full_like(action, 1000.0, dtype=torch.float32), action, state).float()


def commit_swap(model, state, swap, action, lift, lower, generator=None):
    """Refresh from two imagined observations before committing a completed swap.

    Predict the swap from the old state first. During training the two reads
    are detached, but the commits into the new state remain differentiable.
    """
    if model.recipe.regenerate:
        reveal = predict_once(model, state, lift, swap.shape, generator)
        state = model.commit(reveal, lift, model.init_state(len(lift)))
        cover = predict_once(model, state, lower, swap.shape, generator)
        state = model.commit(cover, lower, state)
    return model.commit(swap, action, state)


@torch.no_grad()
def sample(model, state, action, shape, steps, generator):
    """Euler sampling with shift 3. Also return the first clean estimate."""
    u = torch.linspace(1, 0, steps + 1, device=action.device)
    sig = 3 * u / (1 + 2 * u)
    x = torch.randn(shape, device=action.device, generator=generator)
    for i in range(steps):
        velocity = model(x, sig[i].expand(len(action)) * 1000, action, state).float()
        if i == 0:
            first = x - velocity
        x = x + (sig[i + 1] - sig[i]) * velocity
    return x, first


@torch.no_grad()
def rollout(model, z, actions, mode, steps, seed, save_video=False):
    """Generate the last reveal. Free mode receives only the first two clean chunks."""
    generator = torch.Generator(device=z.device).manual_seed(seed)
    batch, chunks = actions.shape
    state = model.init_state(batch)
    shape = (batch, 16, 5, *z.shape[-2:])
    video = []
    for c in range(chunks - 1):
        action = actions[:, c]
        if c < 2 or mode == "tf":
            x = z[:, :, 5 * c:5 * (c + 1)]
        else:
            x, _ = sample(model, state, action, shape, steps, generator)
        if save_video:
            video.append(x[:1].cpu())
        if c < 2:
            state = model.commit(x, action, state)
        else:
            state = commit_swap(model, state, x, action, actions[:, 0], actions[:, 1], generator)
    # The short protocol draws independent diagnostic noise before the final sample.
    torch.randn(shape, device=z.device, generator=generator)
    final, _ = sample(model, state, actions[:, -1], shape, steps, generator)
    if save_video:
        video.append(final[:1].cpu())
    return final, torch.cat(video, 2) if save_video else None
