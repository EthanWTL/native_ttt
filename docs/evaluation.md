# Reproducing the experiments

All commands run from the repository root. The default data directory is `data/`. Pass `--root` to the data, training and evaluation commands if you use a different path. Test episodes and swap sequences are deterministic. Sampling seeds, batch sizes and numerical precision can affect the measured scores.

## One example with pretrained weights

The [README demo](../README.md#run-the-30-swap-demo) uses precomputed latents. To render just the first test episode yourself, install Chromium and the renderer dependencies as described in the [data guide](data.md). The following example uses a separate scratch directory and one GPU.

```bash
hf download EthanWTL81/native-ttt pointer.safetensors --local-dir release
python -m datagen.generate --root data/demo --test-only 30 --limit 1 --workers 1 \
  --chrome-args="--use-angle=swiftshader --enable-unsafe-swiftshader"
python -m datagen.encode --root data/demo --sets ShellGame --batch 1
python -m native_ttt.evaluate --root data/demo --recipe pointer --ckpt release/pointer.safetensors \
  --swaps 30 --num 1 --modes free --save-example --out outputs/demo
python tools/make_gif.py outputs/demo/n30_free.npz --out outputs/demo.gif
```

The README uses episode 0 from the original 16-episode evaluation batch. Running that episode alone changes the noise stream. To reproduce the original batch, use `--limit 16` and `--num 16`. The GIF plays back the model output at 256 × 192 with accelerated swaps and a hold on the final reveal.

## Training

The [recipe definitions](../native_ttt/config.py) contain the original hyperparameters. The base is a 12-block, 1,152-dimensional DiT with 16 attention heads, trained from scratch on five-swap videos with chunk-causal attention and diffusion forcing. Pretraining uses NorMuon and AdamW for 200,000 steps, global batch 16, learning rate 0.0002, 1,000 warmup steps and EMA decay 0.9999.

```bash
torchrun --standalone --nproc_per_node=2 -m native_ttt.train --recipe base
python -m native_ttt.train --recipe pointer
torchrun --standalone --nproc_per_node=2 -m native_ttt.train --recipe regen
```

**Pointer** (`a1_fast2`) starts from `runs/base/ema_200000.pt`. The last two query heads in each layer carry the state. On a clean commit, the layer uses its attention input to form a target, updates the fast weights and reads with the updated weights.

**Regeneration** (`wk8_regen`) starts from `runs/base/ema_160000.pt`. The last four query heads in each layer carry the state. Each layer first reads, then projects its normalized block output to form the write target. The key remains the attention input. During both training and inference, the model predicts a swap from the old state. Before committing that swap, it imagines a reveal, writes the reveal into an empty state, then imagines and writes a cover. Both imagined chunks use one denoising step at σ = 1. Training stops gradients through the imagined observations and differentiates through the writes.

Both runs update all 12 layers. Each query write uses four diagonal blocks, a learned tokenwise step size initialized to 0.001 and row-norm restoration. Outer training uses 12,000 steps, global batch 8, learning rate 0.0001, step-size parameter learning rate 0.001, 200 warmup steps and EMA decay 0.999. The curriculum samples zero to five swaps. No ball labels enter the model loss.

Use `--base` to supply a different base EMA, `--out` to select a run directory or `--resume` to reload `last.pt`. Resume restores weights, optimizer and step count and starts a new sampling stream. Evaluation uses the final EMA by default. A single GPU can run either recipe if memory permits. Changing the global batch or number of workers can alter the training trajectory.

## Short rollouts

For all four evaluation lengths, download the two checkpoints and test latents. Remove the `--ckpt` options to use the locally trained EMAs instead.

```bash
hf download EthanWTL81/native-ttt pointer.safetensors regen.safetensors --local-dir release
for n in 05 10 20 30; do
  split="ShellGame/test/n$n"
  hf download EthanWTL81/native-ttt-shellgame "$split/meta.jsonl" "$split/latents-000.tar" \
    --repo-type dataset --local-dir data
  tar -xf "data/$split/latents-000.tar" -C data
done
python -m native_ttt.evaluate --recipe pointer --ckpt release/pointer.safetensors --save-example
python -m native_ttt.evaluate --recipe regen --ckpt release/regen.safetensors
python tools/make_gif.py outputs/pointer/n30_free.npz
```

Each split has 64 episodes. The evaluator uses batches of 16, the batch offset as the seed, 50 Euler steps per generated chunk and a noise schedule with shift 3. Free rollouts get the initial lift and cover from the video, then generate every swap and the last reveal. Teacher forcing (`tf`) supplies the swap clips and generates only the last reveal. The score is the fraction of final frames with a red ball in the correct fifth of the image. A missing ball counts as an error.

At 5, 10, 20 and 30 swaps, the [pointer run](../results/pointer_short.json) gets 64, 64, 64 and 63 free rollouts right. The [regeneration run](../results/regen_short.json) gets 64 at each length. The two recipes also differ in base checkpoint and fast-head count, so this comparison does not isolate the effect of regeneration.

## Long rollouts

The long experiment uses the [regeneration checkpoint](https://huggingface.co/EthanWTL81/native-ttt) and two splits. The 30-swap split supplies scoring templates and the 1,000-swap split supplies the test episodes. The commands below also work in a fresh checkout after installing the Python dependencies.

```bash
hf download EthanWTL81/native-ttt regen.safetensors --local-dir release
hf download EthanWTL81/native-ttt-shellgame --repo-type dataset --local-dir data \
  --include 'ShellGame/test/n30/meta.jsonl' 'ShellGame/test/n30/latents-*.tar' \
            'ShellGameLong/test/n1000/meta.jsonl' 'ShellGameLong/test/n1000/latents-*.tar'
for archive in data/ShellGame/test/n30/latents-*.tar data/ShellGameLong/test/n1000/latents-*.tar; do
  tar -xf "$archive" -C data
done
python -m native_ttt.long_eval --recipe regen --ckpt release/regen.safetensors --mode free
python -m native_ttt.long_eval --recipe regen --ckpt release/regen.safetensors --mode tf
```

To run the four shards concurrently, replace `python` with `torchrun --standalone --nproc_per_node=4`. The default evaluation runs four batches of 16 episodes with seeds 0, 1, 2 and 3, even on a single GPU. Each swap and sampled reveal uses 20 Euler steps. For a quick check, add `--num 1 --max-k 5 --steps 2`. Smaller settings change the protocol.

After the initial cover, the evaluator takes a read-only branch to ask the model to reveal the ball. It repeats this after every swap through 100, then every fifth swap through 1,000. That gives 281 probes per episode, including step zero. Probe outputs never enter the rollout. The [readout](../native_ttt/metrics.py) uses five latent reveal templates averaged by final slot over the separate 30-swap test split. These templates are used only for scoring.

**Hidden-state readout** fits the one-step clean estimate as a linear combination of the five templates with coefficients summing to one. The largest coefficient selects the slot. The coefficients are unconstrained in sign. **Sampled reveal accuracy** selects the template closest in mean squared error to the complete 20-step sample. Neither metric measures pixel-perfect video generation.

In [free rollouts](../results/regen_free.json), all 17,984 hidden-state reads and 17,978 sampled reveals were correct. With [teacher forcing](../results/regen_tf.json), the counts were 17,984 and 17,971. At swap 1,000 both metrics were 64/64 in both modes. Probes from a single rollout are correlated.

New runs write shard arrays and a summary to `outputs/regen/long_free/` or `outputs/regen/long_tf/`. The committed JSON files contain aggregate counts from the original runs.

## Checkpoints

The evaluation scripts accept an EMA state dict, a training checkpoint with an `ema` field, or an exported SafeTensors file. Match the `--recipe` to the checkpoint. The exporter writes only the model tensors and recipe identifier.

```bash
python -m native_ttt.checkpoints --recipe pointer --ckpt runs/pointer/ema_012000.pt --out release/pointer.safetensors
python -m native_ttt.checkpoints --recipe regen --ckpt runs/regen/ema_012000.pt --out release/regen.safetensors
```
