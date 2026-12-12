# Native TTT

[![Project Page](https://img.shields.io/badge/Project%20Page-AC2A23?style=for-the-badge)](https://ethanwtl.github.io/native_ttt/) [![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/EthanWTL81/native-ttt-shellgame) [![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/EthanWTL81/native-ttt)

Our work builds on the controlled Shell Game experiment in [*Can Video World Models Track Unobserved World States?*](https://arxiv.org/abs/2608.30692) by Shin et al. (2026). We chose their setup because it isolates what the model has to remember. If we hide the ball under a different cup and replay the same swaps, the cups move exactly as before, but the ball must end up somewhere else.

Their results with test-time training (TTT) led us to ask whether a video model could use its own attention query weights as a pointer to the hidden ball. Could it keep that pointer accurate over much longer rollouts by rebuilding its memory from its own predictions?

<p align="center">
  <img src="docs/assets/pointer.gif" width="384" alt="A generated Shell Game rollout. The ball starts under the fourth cup and appears under the first after 30 swaps.">
</p>

- **State as a pointer.** Test-time training on the DiT’s own query weights lets the model track which cup hides the ball. It gets **63 of 64** final reveals right after **30 swaps**, with no cross-chunk KV cache. The GIF shows the first test episode.
- **State consistency.** Before writing each swap, the model imagines lifting and lowering the cups and rebuilds its memory from those predictions. Across **1,000 swaps**, it achieves **100% hidden-state readout accuracy** on 64 free rollouts (17,984/17,984 probes). Sampled reveals score 99.97%.

Both models train on at most five swaps. At test time, we show the model the opening reveal and cover. Given only the swap commands from then on, it generates the rest of the video. See the [evaluation protocol and recorded results](docs/evaluation.md) for the distinction between a memory read and a sampled reveal.

## Run the 30-swap demo

Use Python 3.11 and a CUDA build of PyTorch 2.8. The demo downloads the pointer checkpoint and the 30-swap test latents (1.07 GB total). The first run also downloads the [Wan2.1 VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) to decode the video.

```bash
git clone https://github.com/EthanWTL/native_ttt.git
cd native_ttt
python -m pip install -r requirements.txt
hf download EthanWTL81/native-ttt pointer.safetensors --local-dir release
hf download EthanWTL81/native-ttt-shellgame \
  ShellGame/test/n30/meta.jsonl ShellGame/test/n30/latents-000.tar --repo-type dataset --local-dir data
tar -xf data/ShellGame/test/n30/latents-000.tar -C data
python -m native_ttt.evaluate --recipe pointer --ckpt release/pointer.safetensors \
  --swaps 30 --num 16 --modes free --save-example
python tools/make_gif.py outputs/pointer/n30_free.npz
```

The GIF is saved to `outputs/pointer.gif`. See the [reproduction guide](docs/evaluation.md) for the full 64-episode evaluation and the [1,000-swap experiment](docs/evaluation.md#long-rollouts).

## Train from scratch

Follow the [data guide](docs/data.md) to download the training latents or render and encode the videos locally. Train the base once, then choose either [Q-TTT recipe](native_ttt/config.py).

```bash
torchrun --standalone --nproc_per_node=2 -m native_ttt.train --recipe base

python -m native_ttt.train --recipe pointer
torchrun --standalone --nproc_per_node=2 -m native_ttt.train --recipe regen
```

Run the CPU tests with `python -m unittest discover -s tests`.

## How the memory works

Each episode gets its own fast rows in the query projection of every attention block. Denoising reads those rows. A clean chunk updates them with a learned [delta rule](native_ttt/memory.py). The size of this state stays fixed throughout a rollout.

The [regeneration step](native_ttt/rollout.py) uses two one-step predictions to start a fresh state before committing the next swap. The model never sees the true ball position during this update.

## Acknowledgments

The renderer adapts [Tiedong Liu and Wee Sun Lee’s Shell Game](https://github.com/liutiedong/shellgame). See [third-party notices](THIRD_PARTY.md).
