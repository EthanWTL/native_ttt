# Shell Game data

## Download the training latents

The [Hugging Face dataset](https://huggingface.co/datasets/EthanWTL81/native-ttt-shellgame) contains the original MP4 videos, precomputed Wan2.1 latents and episode metadata. Training only needs the latent archives and metadata (36.3 GB to download, about 73 GB with both archives and extracted files). After installing [requirements.txt](../requirements.txt), run these commands from the repository root.

```bash
hf download EthanWTL81/native-ttt-shellgame --repo-type dataset --local-dir data \
  --include 'ShellGame/train/meta.jsonl' 'ShellGame/train/latents-*.tar' \
            'ShellGameCurr/train/meta.jsonl' 'ShellGameCurr/train/latents-*.tar'
for archive in data/ShellGame/train/latents-*.tar data/ShellGameCurr/train/latents-*.tar; do
  tar -xf "$archive" -C data
done
```

Each archive preserves the directory structure relative to `data/`. For the test splits, follow the [30-swap demo](../README.md#run-the-30-swap-demo) and [long evaluation](evaluation.md#long-rollouts). The [dataset card](https://huggingface.co/datasets/EthanWTL81/native-ttt-shellgame#full-download) includes full download and checksum commands.

## Generate the data locally

The renderer drives headless Chromium over a temporary loopback server. Install the pinned JavaScript modules with `npm ci --prefix datagen`. Chromium needs WebGL and WebCodecs with VP9 support. Set `CHROME` or pass `--chrome /path/to/chromium` if the browser is outside your search path. The Python dependencies are in [requirements.txt](../requirements.txt).

### A five-video check

Run these commands from the repository root. They produce one episode at each length from zero to four swaps. Use a separate directory for this check so the full dataset has its own metadata.

```bash
python -m datagen.generate --root data/preview --sets ShellGameCurr --limit 1 --workers 1 \
  --chrome-args="--use-angle=swiftshader --enable-unsafe-swiftshader"
python -m datagen.encode --root data/preview --sets ShellGameCurr --batch 1 --device cpu
```

The encoder checks the frame count and the ball positions in the opening and final reveals. The first encode downloads just the VAE from [Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers). To use a local Diffusers directory containing `vae/`, pass `--vae /path/to/model` to the encoder and short evaluation.

### Full dataset

Allow about 60 GiB for the videos, latents and metadata, plus space for the VAE and training checkpoints. The full render can take hours. The three sets share one parent directory, which defaults to `data/`.

```bash
python -m datagen.generate --root data --workers 8 \
  --chrome-args="--use-angle=swiftshader --enable-unsafe-swiftshader"
torchrun --standalone --nproc_per_node=2 -m datagen.encode --root data --batch 4
```

For a single GPU, use `python -m datagen.encode --root data`. Both stages skip completed outputs. The encoder groups episodes by frame count and encodes the longest episodes one at a time. To distribute rendering across CPU hosts, give each process a different `--shard` from 0 to `--num-shards` minus one and use the same options and shared output folder. Shard 0 writes the metadata.

For a metadata-only check, run `python -m datagen.generate --root data --metadata-only`. This requires NumPy alone. The same deterministic sampler is used for rendering.

### Splits

**ShellGame** uses seed 0. Training contains 30,000 five-swap episodes. Each of the 26 test splits, `test/n05` through `test/n30`, contains 64 episodes. A shared set of sampled sequences keeps the five-swap train and test episodes disjoint.

**ShellGameCurr** uses seed 1. Its training split contains 5, 50, 500, 4,000 and 4,000 episodes for zero through four swaps respectively. Q-TTT samples a length uniformly from zero through five, then samples a batch with replacement at that length. Five-swap examples come from the main training split.

**ShellGameLong** uses seed 0. Its only split is `test/n1000` with 64 episodes of 20,057 frames each. The long evaluator also needs `ShellGame/test/n30` for the five scoring templates.

To build just the short tasks, pass `--sets ShellGame ShellGameCurr` to both stages. To add the long test later, use `--sets ShellGameLong`.

### Format

Each split contains a `meta.jsonl` record per episode. Its `video` field points to a relative file such as `videos/00/000000.mp4`. The corresponding latent is `latents/00/000000.npy`.

Cups are indexed from 0 to 4, left to right. Action IDs 0–9 enumerate the ten unordered pairs in lexicographic order. Actions 10, 11 and 12 mean lift, lower and no-op. Each episode has a lift, a lower, N swaps and a final lift. The `ball` field records the slot at the end of each chunk.

Videos are 256 × 192 at 16 fps. The first chunk has 17 frames and each subsequent chunk has 20. The encoder uses the frozen VAE posterior mean, normalized channelwise by the model’s latent mean and standard deviation. Each file contains a float16 array of shape `[16, 5 * (N + 3), 24, 32]`. Browser, codec and hardware versions can affect pixel and latent values.
