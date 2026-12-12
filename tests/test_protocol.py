import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from datagen.generate import COUNTS, build_curriculum, build_long, episode
from native_ttt.data import training_batches
from native_ttt.config import RECIPES
from native_ttt.metrics import belief, probe_steps, summarize
from native_ttt.vae import ball_slot


class ProtocolTests(unittest.TestCase):
    def test_actions(self):
        ep = episode(0, [0, 4, 9])
        self.assertEqual(ep["ball"], [0, 0, 1, 2, 2, 2])
        self.assertEqual(ep["actions"], [10, 11, 0, 4, 9, 10])
        self.assertEqual(ep["num_frames"], 117)
        self.assertEqual(build_long([1000], 0, 1)["test/n1000"][0]["num_frames"], 20057)
        eps = build_curriculum()["train"]
        self.assertEqual(Counter(len(e["swaps"]) for e in eps), dict(enumerate(COUNTS)))
        self.assertEqual(len(set((e["start"], *e["actions"]) for e in eps)), sum(COUNTS))

    def test_dataset(self):
        with tempfile.TemporaryDirectory() as root:
            for name, lengths in (("ShellGame", [5, 5]), ("ShellGameCurr", range(5))):
                split = Path(root) / name / "train"
                folder = split / "latents" / "00"
                folder.mkdir(parents=True)
                with (split / "meta.jsonl").open("w") as f:
                    for i, n in enumerate(lengths):
                        row = dict(id=i, **episode(0, [0] * n), video=f"videos/00/{i:06d}.mp4")
                        print(json.dumps(row), file=f)
                        np.save(folder / f"{i:06d}.npy", np.zeros((16, 5 * (n + 3), 24, 32), np.float16))
            for cfg in RECIPES.values():
                z, actions, ball = next(training_batches(root, cfg, 2, 0, 0, 1, 0))
                self.assertEqual(z.shape[2], actions.shape[1] * 5)
                self.assertEqual(actions.shape, ball.shape)

    def test_detector(self):
        rgb = np.zeros((10, 256, 3), np.uint8)
        self.assertEqual(ball_slot(rgb), -1)
        for i in range(5):
            rgb.fill(0)
            rgb[5, 25 + 51*i, 0] = 255
            self.assertEqual(ball_slot(rgb), i)
            self.assertEqual(ball_slot(rgb / 255.0), i)

    def test_readout(self):
        templates = torch.eye(5)
        scores = torch.tensor([[0.1, 0., 0.7, 0., 0.2]])
        torch.testing.assert_close(belief(scores @ templates, templates), scores)
        grid = probe_steps(1000)
        self.assertEqual(grid, list(range(101)) + list(range(105, 1001, 5)))
        self.assertEqual(64 * len(grid), 17984)

    def test_incomplete_shards_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "shard.npz"
            b = np.eye(5)[[0, 1]][None]
            for done in (0, 1):
                np.savez(p, k_done=done, gt=[[0, 1]], probe_k=[0, 1], belief=b, hdist=1 - b)
                if not done:
                    with self.assertRaises(ValueError):
                        summarize([p])
                else:
                    self.assertEqual(summarize([p])["read_correct"], 2)

    def test_published_counts(self):
        for mode, count in (("free", 17978), ("tf", 17971)):
            path = Path(__file__).resolve().parents[1] / "results" / f"regen_{mode}.json"
            stats = json.loads(path.read_text())
            self.assertEqual(stats["probe_k"], probe_steps(1000))
            self.assertEqual(sum(stats["sample_hits"]), count)
            self.assertEqual(stats["read_hits"], [64] * 281)
            self.assertEqual(stats["sample_hits"][-1], 64)
