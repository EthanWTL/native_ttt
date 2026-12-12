# Native TTT

Our work builds on the controlled Shell Game experiment in [*Can Video World Models Track Unobserved World States?*](https://arxiv.org/abs/2608.30692) by Shin et al. (2026). We chose their setup because it isolates what the model has to remember. If we hide the ball under a different cup and replay the same swaps, the cups move exactly as before, but the ball must end up somewhere else.

Their results with test-time training (TTT) led us to ask whether a video model could use its own attention query weights as a pointer to the hidden ball. Could it keep that pointer accurate over much longer rollouts by rebuilding its memory from its own predictions?

<p align="center">
  <img src="assets/pointer.gif" width="384" alt="A generated Shell Game rollout. The ball starts under the fourth cup and appears under the first after 30 swaps.">
</p>

- **State as a pointer.** Test-time training on the DiT’s own query weights lets the model track which cup hides the ball. It gets **63 of 64** final reveals right after **30 swaps**, with no cross-chunk KV cache. The GIF shows the first test episode.
- **State consistency.** Before writing each swap, the model imagines lifting and lowering the cups and rebuilds its memory from those predictions. Across **1,000 swaps**, it achieves **100% hidden-state readout accuracy** on 64 free rollouts (17,984/17,984 probes). Sampled reveals score 99.97%.

Both models train on at most five swaps. At test time, we show the model the opening reveal and cover. Given only the swap commands from then on, it generates the rest of the video. See the [evaluation protocol and recorded results](docs/evaluation.md) for the distinction between a memory read and a sampled reveal.

## Run it

Use Python 3.11 and a CUDA build of PyTorch 2.8 for training. The renderer needs Node.js, npm and Chromium. The [data guide](docs/data.md) includes a five-video check and the full generation commands.

```bash
git clone https://github.com/EthanWTL/native_ttt.git
cd native_ttt
python -m pip install -r requirements.txt
npm ci --prefix datagen
python -m unittest discover -s tests
```

Generate the videos and encode them with the [Wan2.1 VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers). The dataset is synthetic and can be built locally.

```bash
python -m datagen.generate --chrome-args="--use-angle=swiftshader --enable-unsafe-swiftshader"
python -m datagen.encode
```

Train the base once, then choose either [Q-TTT recipe](native_ttt/config.py). The commands below use the original global batch sizes.

```bash
torchrun --standalone --nproc_per_node=2 -m native_ttt.train --recipe base

# 30 swaps
python -m native_ttt.train --recipe pointer
python -m native_ttt.evaluate --recipe pointer --swaps 30 --modes free --save-example

# 1,000 swaps
torchrun --standalone --nproc_per_node=2 -m native_ttt.train --recipe regen
python -m native_ttt.long_eval --recipe regen --mode free
```

With pretrained weights, skip training and pass `--ckpt path/to/weights.safetensors` to the matching evaluation command. The [reproduction guide](docs/evaluation.md) covers checkpoints, multi-GPU evaluation and GIF export.

## How the memory works

Each episode gets its own fast rows in the query projection of every attention block. Denoising reads those rows. A clean chunk updates them with a learned [delta rule](native_ttt/memory.py). The size of this state stays fixed throughout a rollout.

The [regeneration step](native_ttt/rollout.py) uses two one-step predictions to start a fresh state before committing the next swap. The model never sees the true ball position during this update.

## Acknowledgments

The renderer adapts [Tiedong Liu and Wee Sun Lee’s Shell Game](https://github.com/liutiedong/shellgame). See [third-party notices](THIRD_PARTY.md).
