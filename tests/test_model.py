import unittest

import torch

from native_ttt.checkpoints import convert_keys
from native_ttt.config import RECIPES
from native_ttt.model import WorldModel
from native_ttt.rollout import commit_swap, rollout
from native_ttt.train import Objective, optimizer


def tiny(recipe):
    net = WorldModel(recipe, dim=96, heads=8, layers=2, grad_checkpoint=True)
    # The production model starts from a nonzero base and a learned writer.
    with torch.no_grad():
        net.head.head.weight.normal_(std=0.02)
        for block in net.blocks:
            if block.memory:
                block.memory.target.weight.normal_(std=0.02)
    return net


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.z = torch.randn(2, 16, 20, 4, 4)
        self.a = torch.tensor([[10, 11, 3, 10], [10, 11, 7, 10]])

    def test_training_step(self):
        for recipe, cfg in RECIPES.items():
            with self.subTest(recipe=recipe):
                model = tiny(recipe)
                opt = optimizer(model, cfg)
                loss = Objective(model)(self.z, self.a)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for name, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, name)
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                if cfg.fast_heads:
                    self.assertGreater(model.blocks[-1].memory.target.weight.grad.norm().item(), 0)
                opt.step()
                self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    @torch.no_grad()
    def test_reads_are_pure_and_writes_are_per_episode(self):
        for recipe in ("pointer", "regen"):
            model = tiny(recipe)
            act, x = self.a[:, 0], self.z[:, :, :5]
            old = model.init_state(2)
            new = model.commit(x, act, old)
            self.assertEqual(new.start, 5)
            self.assertFalse(new.cache)
            self.assertTrue(all(w is None or torch.count_nonzero(w) == 0 for w in old.weights))
            solo = model.commit(x[:1], act[:1], model.init_state(1))
            stored = [w.clone() for w in new.weights]
            model(x, torch.ones(2), act, new)
            for i, block in enumerate(model.blocks):
                q = block.self_attn.q.weight[-model.rows:]
                w = new.weights[i]
                fast = w if recipe == "regen" else w + q
                torch.testing.assert_close(fast.norm(dim=-1), q.norm(dim=-1).expand(2, -1))
                torch.testing.assert_close(w, stored[i], rtol=0, atol=0)
                torch.testing.assert_close(w[:1], solo.weights[i])

    @torch.no_grad()
    def test_free_rollout_only_reads_prefix(self):
        for recipe in RECIPES:
            model = tiny(recipe)
            full, _ = rollout(model, self.z, self.a, "free", 2, 17)
            prefix, _ = rollout(model, self.z[:, :, :10], self.a, "free", 2, 17)
            torch.testing.assert_close(full, prefix, rtol=0, atol=0)

    @torch.no_grad()
    def test_regeneration_resets_before_each_swap(self):
        for recipe, expected in (("pointer", 20), ("regen", 15)):
            model = tiny(recipe)
            s = model.init_state(2)
            for c in range(2):
                s = model.commit(self.z[:, :, 5*c:5*c+5], self.a[:, c], s)
            for _ in range(2):
                s = commit_swap(model, s, self.z[:, :, 10:15], self.a[:, 2], self.a[:, 0], self.a[:, 1])
            self.assertEqual(s.start, expected)
            self.assertFalse(s.cache)

    @torch.no_grad()
    def test_base_stream_matches_causal_training(self):
        model = tiny("base")
        expected = model(self.z, torch.zeros_like(self.a), self.a)
        state, parts = model.init_state(2), []
        for x, a in zip(self.z.split(5, 2), self.a.unbind(1)):
            parts.append(model(x, torch.zeros(2), a, state))
            state = model.commit(x, a, state)
        torch.testing.assert_close(torch.cat(parts, 2), expected, atol=1e-5, rtol=1e-5)

    def test_historical_names(self):
        names = {"mems.1.q.target.weight": 1, "blocks.0.ttt_attn.t.q.weight": 2,
                 "blocks.0.ttt_attn.lr.bias": 3, "blocks.0.self_attn.q.weight": 4}
        self.assertEqual(convert_keys(names), {"blocks.1.memory.target.weight": 1,
                         "blocks.0.memory.target.weight": 2, "blocks.0.memory.eta.bias": 3,
                         "blocks.0.self_attn.q.weight": 4})
