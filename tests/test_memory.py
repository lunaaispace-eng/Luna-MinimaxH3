"""Luna memory mode (`luna_memory.py`) on ComfyUI's real MiniMax H3 block, CPU only."""

import functools
import logging
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import av_latent, empty_cond, sampler, sigmas, tiny_h3_model  # noqa: E402  (sets CPU first)

import torch  # noqa: E402

import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
from comfy.ldm.minimax import model as h3  # noqa: E402

import luna_memory  # noqa: E402


def sample_once(patcher, seed=0, steps=2):
    latent = av_latent(t=2, h=4, w=4, seed=seed)
    noise = comfy.sample.prepare_noise(latent["samples"], seed)
    return comfy.samplers.sample(patcher, noise, empty_cond(), empty_cond(), 1.0, patcher.load_device,
                                 sampler("euler"), sigmas(steps), patcher.model_options,
                                 latent_image=latent["samples"], disable_pbar=True, seed=seed)


def capture_block_args(patcher):
    """The arguments ComfyUI hands block 0 in one real forward."""
    block = patcher.model.diffusion_model.blocks[0]
    captured = {}

    def spy(x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        if not captured:
            captured.update(x=x.clone(), t_emb=t_emb.clone(), mod_segments=list(mod_segments),
                            rope_freqs=rope_freqs, transformer_options=dict(transformer_options))
        return h3.DiTBlock.forward(block, x, t_emb, mod_segments, rope_freqs,
                                   transformer_options=transformer_options, attention=attention)

    block.forward = spy
    try:
        sample_once(patcher, steps=1)
    finally:
        del block.forward
    return block, captured


def stock(block, args, segments=None):
    return h3.DiTBlock.forward(block, args["x"].clone(), args["t_emb"], segments or args["mod_segments"],
                               args["rope_freqs"], transformer_options=dict(args["transformer_options"]))


def ours(block, args, chunk, segments=None, attention=None):
    return luna_memory.patched_block_forward(
        block, args["x"].clone(), args["t_emb"], segments or args["mod_segments"], args["rope_freqs"],
        transformer_options=dict(args["transformer_options"]), attention=attention, chunk=chunk)


def is_ours(value):
    return isinstance(value, types.MethodType) and getattr(value.__func__, "func", None) is luna_memory.patched_block_forward


class FakePatcher:
    """Only what apply_memory_saving touches, for a model that is not MiniMax H3."""

    def __init__(self, diffusion_model):
        self.diffusion_model = diffusion_model
        self.object_patches = {}

    def get_model_object(self, name):
        return self.diffusion_model if name == "diffusion_model" else None

    def add_object_patch(self, name, value):
        self.object_patches[name] = value


class PatchedBlockTests(unittest.TestCase):
    def setUp(self):
        self.patcher = tiny_h3_model()
        self.block, self.args = capture_block_args(self.patcher)
        self.assertGreater(self.args["x"].shape[0], 6)

    def test_dense_block_equals_stock(self):
        expected = stock(self.block, self.args)
        for chunk in (1, 3, 10 ** 6):
            with self.subTest(chunk=chunk):
                torch.testing.assert_close(ours(self.block, self.args, chunk), expected, atol=1e-6, rtol=1e-5)

    def test_tensor_rows_across_slice_edges(self):
        n = self.args["x"].shape[0]
        rows = sorted({row for _a, _b, row in self.args["mod_segments"] if not torch.is_tensor(row)})
        per_token = torch.tensor([rows[i % len(rows)] for i in range(n)], dtype=torch.long)
        segments = [(0, 2, rows[0]), (2, n, per_token[2:])]
        expected = stock(self.block, self.args, segments)
        for chunk in (1, 3, 4):
            with self.subTest(chunk=chunk):
                torch.testing.assert_close(ours(self.block, self.args, chunk, segments), expected, atol=1e-6, rtol=1e-5)

    def test_slice_segments_rebases_and_cuts_tensor_rows(self):
        rows = torch.arange(10)
        segments = [(0, 4, 1), (4, 10, rows[4:])]
        self.assertEqual(luna_memory.slice_segments(segments, 2, 3), [(0, 1, 1)])
        cut = luna_memory.slice_segments(segments, 3, 7)
        self.assertEqual(cut[0], (0, 1, 1))
        self.assertEqual(cut[1][:2], (1, 4))
        self.assertTrue(torch.equal(cut[1][2], torch.tensor([4, 5, 6])))

    def test_apply_memory_saving_patches_every_block(self):
        before = id(self.patcher)
        self.assertTrue(luna_memory.apply_memory_saving(self.patcher, chunk=3))
        self.assertEqual(id(self.patcher), before)
        blocks = self.patcher.model.diffusion_model.blocks
        for i in range(len(blocks)):
            self.assertTrue(is_ours(self.patcher.object_patches[f"diffusion_model.blocks.{i}.forward"]))

    def test_patched_model_samples_like_stock(self):
        expected = sample_once(tiny_h3_model(), steps=2)
        patched = tiny_h3_model()
        luna_memory.apply_memory_saving(patched, chunk=3)
        result = sample_once(patched, steps=2)
        for got, want in zip(result.unbind(), expected.unbind()):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)

    def test_signature_mismatch_leaves_model_unpatched(self):
        def old_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}):
            return x

        with patch.object(h3.DiTBlock, "forward", old_forward), self.assertLogs(level=logging.INFO) as logs:
            self.assertFalse(luna_memory.apply_memory_saving(self.patcher))
        self.assertEqual(self.patcher.object_patches, {})
        self.assertEqual(len([line for line in logs.output if "memory" in line.lower()]), 1)

    def test_not_h3_leaves_model_unpatched(self):
        fake = FakePatcher(torch.nn.Linear(2, 2))
        self.assertFalse(luna_memory.apply_memory_saving(fake))
        self.assertEqual(fake.object_patches, {})

    def test_composes_with_existing_block_and_mlp_patches(self):
        block = self.patcher.model.diffusion_model.blocks[0]

        def other_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
            return h3.DiTBlock.forward(self, x, t_emb, mod_segments, rope_freqs,
                                       transformer_options=transformer_options, attention=attention)

        def halved_mlp(self, x):
            return torch.cat([h3.MLP.forward(self, part) for part in torch.chunk(x, 2, dim=0)])

        self.patcher.add_object_patch("diffusion_model.blocks.0.forward", types.MethodType(other_block_forward, block))
        self.patcher.add_object_patch("diffusion_model.blocks.0.mlp.forward", types.MethodType(halved_mlp, block.mlp))
        expected = sample_once(tiny_h3_model(), steps=2)
        self.assertTrue(luna_memory.apply_memory_saving(self.patcher, chunk=3))
        self.assertTrue(is_ours(self.patcher.object_patches["diffusion_model.blocks.0.forward"]))
        self.assertIn("diffusion_model.blocks.0.mlp.forward", self.patcher.object_patches)
        result = sample_once(self.patcher, steps=2)
        for got, want in zip(result.unbind(), expected.unbind()):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
