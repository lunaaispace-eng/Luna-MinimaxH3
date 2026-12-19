"""Luna memory mode (`luna_memory.py`) on ComfyUI's real MiniMax H3 block, CPU only."""

import functools
import logging
import sys
import types
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import av_latent, empty_cond, sampler, sigmas, tiny_h3_model  # noqa: E402  (sets CPU first)

import torch  # noqa: E402

import comfy.memory_management  # noqa: E402
import comfy.patcher_extension  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
from comfy.ldm.minimax import model as h3  # noqa: E402
from comfy.ldm.modules import attention as comfy_attention  # noqa: E402

try:
    from comfy_extras import nodes_sparse_attention as nsa  # noqa: E402
except Exception:  # comfy_kitchen missing
    nsa = None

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


def stock(block, args, segments=None, attention=None):
    return h3.DiTBlock.forward(block, args["x"].clone(), args["t_emb"], segments or args["mod_segments"],
                               args["rope_freqs"], transformer_options=dict(args["transformer_options"]),
                               attention=attention)


def ours(block, args, chunk, segments=None, attention=None, state=None):
    return luna_memory.patched_block_forward(
        block, args["x"].clone(), args["t_emb"], segments or args["mod_segments"], args["rope_freqs"],
        transformer_options=dict(args["transformer_options"]), attention=attention, chunk=chunk, state=state)


def out_of_memory():
    return torch.cuda.OutOfMemoryError("CUDA out of memory (test)")


def is_ours(value):
    return isinstance(value, types.MethodType) and getattr(value.__func__, "func", None) is luna_memory.patched_block_forward


def tiny_multihead_model(heads=3, seed=0):
    """The harness's tiny H3 model with several attention heads (head_dim 6, as the rope axes need)."""
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models

    config = comfy.supported_models.MiniMaxH3({
        "image_model": "minimax_h3", "hidden_size": 6, "num_layers": 1, "token_refiner_num_layers": 1,
        "num_attention_heads": heads, "attention_head_dim": 6, "ffn_hidden_size": 6, "text_dim": 8,
        "timestep_input_dim": 2, "time_embed_hidden_size": 6, "time_embed_dim": 6, "rope_inv_freq_len": 1,
        "sigma_shift_video": 12.0, "sigma_shift_audio": 3.0, "dtype": torch.float32})
    config.sampling_settings.update(shift=12.0, audio_shift=3.0)
    cpu = torch.device("cpu")
    model = comfy.model_base.MiniMaxH3(config, device=cpu)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.diffusion_model.named_parameters():
            if parameter.ndim == 1:
                parameter.fill_(1.0 if name.endswith("weight") else 0.0)
            else:
                parameter.normal_(mean=0.0, std=0.02, generator=generator)
        model.diffusion_model.rope.inv_freq.fill_(1.0)
    model.model_sampling.set_parameters(shift=12.0, audio_shift=3.0)
    model.eval()
    return comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)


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

        def minimax_block_lowmem_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={},
                                         attention=None):  # KJ Low VRAM Attention's block forward: the same math
            return h3.DiTBlock.forward(self, x, t_emb, mod_segments, rope_freqs,
                                       transformer_options=transformer_options, attention=attention)

        def halved_mlp(self, x):
            return torch.cat([h3.MLP.forward(self, part) for part in torch.chunk(x, 2, dim=0)])

        self.patcher.add_object_patch("diffusion_model.blocks.0.forward",
                                      types.MethodType(minimax_block_lowmem_forward, block))
        self.patcher.add_object_patch("diffusion_model.blocks.0.mlp.forward", types.MethodType(halved_mlp, block.mlp))
        expected = sample_once(tiny_h3_model(), steps=2)
        self.assertTrue(luna_memory.apply_memory_saving(self.patcher, chunk=3))
        self.assertTrue(is_ours(self.patcher.object_patches["diffusion_model.blocks.0.forward"]))
        self.assertIn("diffusion_model.blocks.0.mlp.forward", self.patcher.object_patches)
        result = sample_once(self.patcher, steps=2)
        for got, want in zip(result.unbind(), expected.unbind()):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)

    def test_foreign_block_patch_leaves_model_unpatched(self):
        block = self.patcher.model.diffusion_model.blocks[0]

        def hyperflow_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
            return x  # another pack's block forward with its own math (T8 HyperFlow remaps t_emb and mod_segments)

        foreign = types.MethodType(hyperflow_block_forward, block)
        self.patcher.add_object_patch("diffusion_model.blocks.0.forward", foreign)
        with self.assertLogs(level=logging.INFO) as logs:
            self.assertFalse(luna_memory.apply_memory_saving(self.patcher))
        self.assertIs(self.patcher.object_patches["diffusion_model.blocks.0.forward"], foreign)
        self.assertEqual(len([k for k in self.patcher.object_patches if k.endswith(".forward")]), 1)
        self.assertEqual(len([line for line in logs.output if "memory" in line.lower()]), 1)

    def test_applying_twice_keeps_ours(self):
        self.assertTrue(luna_memory.apply_memory_saving(self.patcher, chunk=3))
        self.assertTrue(luna_memory.apply_memory_saving(self.patcher, chunk=3))
        self.assertTrue(is_ours(self.patcher.object_patches["diffusion_model.blocks.0.forward"]))


class MiniMaxFFNChunkPatch:
    """KJ Chunk FeedForward's patch as KJNodes writes it: the MLP in two halves."""

    def __init__(self):
        self.calls = 0

    def __get__(self, obj, objtype=None):
        def wrapped_forward(self_module, x):
            self.calls += 1
            return torch.cat([h3.MLP.forward(self_module, part) for part in torch.chunk(x, 2, dim=0)])
        return types.MethodType(wrapped_forward, obj)


class FeedForwardSizeTests(unittest.TestCase):
    """The feed-forward runs as large as ComfyUI runs it; only a real out-of-memory makes it small, for the run.
    Always in 8 slices it cost 2-3 s a step: each call of a weight off the card applies the LoRA again (2026-12-19)."""

    def setUp(self):
        self.patcher = tiny_h3_model()
        self.block, self.args = capture_block_args(self.patcher)
        self.n = self.args["x"].shape[0]
        self.assertGreater(self.n, 8)
        self.expected = stock(self.block, self.args)
        self.half = -(-self.n // 2)
        self.small = -(-self.n // 8)

    def rows_of(self, state=None, fail_at=(), limit=4):
        """The rows of every MLP call of one block; the calls numbered in `fail_at` run out of memory."""
        rows = []
        real = h3.MLP.forward

        def spy(mlp_self, x):
            rows.append(x.shape[0])
            if len(rows) in fail_at:
                raise out_of_memory()
            return real(mlp_self, x)

        with patch.object(h3, "MLP_CHUNK_TOKENS", limit), patch.object(h3.MLP, "forward", spy):
            result = ours(self.block, self.args, 1, state=state)
        torch.testing.assert_close(result, self.expected, atol=1e-6, rtol=1e-5)
        return rows

    def test_feed_forward_in_two_halves_first(self):
        self.assertEqual(self.rows_of(state={}), [self.half, self.n - self.half])

    def test_feed_forward_whole_when_short(self):
        self.assertEqual(self.rows_of(state={}, limit=8192), [self.n])

    def test_feed_forward_out_of_memory_goes_small_for_the_run(self):
        state = {}
        with self.assertLogs(level=logging.INFO) as logs:
            rows = self.rows_of(state=state, fail_at=(2,))  # the first half is already added to the block's rows
        self.assertEqual(rows[:2], [self.half, self.n - self.half])
        self.assertEqual(sum(rows[2:]), self.n - self.half)
        self.assertLessEqual(max(rows[2:]), self.small)
        self.assertEqual(len([line for line in logs.output if "feed-forward" in line]), 1)
        again = self.rows_of(state=state)
        self.assertLessEqual(max(again), self.small)  # the run keeps its small slices
        self.assertLessEqual(len(again), 8)
        state.clear()  # the run's cleanup
        self.assertEqual(self.rows_of(state=state), [self.half, self.n - self.half])

    def test_feed_forward_out_of_memory_without_run_state_still_goes_small(self):
        rows = self.rows_of(state=None, fail_at=(1,))
        self.assertEqual(sum(rows[1:]), self.n)

    def test_feed_forward_out_of_memory_at_the_smallest_slice_raises(self):
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            self.rows_of(state={}, fail_at=range(1, 100))

    def test_kj_chunk_feed_forward_is_not_sliced_twice(self):
        kj = MiniMaxFFNChunkPatch()
        self.block.mlp.forward = kj.__get__(self.block.mlp)
        try:
            self.assertEqual(self.rows_of(state={}), [self.half, self.n - self.half])
        finally:
            del self.block.mlp.forward
        self.assertEqual(kj.calls, 0)

    def test_another_mlp_patch_still_runs(self):
        seen = []

        def other_forward(mlp_self, x):
            seen.append(x.shape[0])
            return h3.MLP.forward(mlp_self, x)

        self.block.mlp.forward = types.MethodType(other_forward, self.block.mlp)
        try:
            self.rows_of(state={})
        finally:
            del self.block.mlp.forward
        self.assertEqual(seen, [self.half, self.n - self.half])


def native_attention_for(block, args, fake):
    """The attention closure ComfyUI's sol-attn block patch hands `block` on an eligible call."""
    captured = {}
    block_patch = nsa.make_h3_block_patch(block, 0, fake)
    with patch.object(nsa, "h3_eligible", lambda *a, **k: True):
        block_patch({"img": args["x"], "t_emb": args["t_emb"], "mod_segments": args["mod_segments"],
                     "rope_freqs": args["rope_freqs"], "transformer_options": {}},
                    {"original_block": lambda a: captured.update(a) or {"img": a["img"]}})
    return captured["attention"]


class FakeSparsePatch:
    """ComfyUI's SparseAttnPatch as the H3 producer path calls it; the kernel is a fixed function of q, k and v."""

    def __init__(self, vsa=False, spark_attn=False, sink_conditioning="exact_kv_and_rows"):
        self.vsa = vsa
        self.spark_attn = spark_attn
        self.sink_conditioning = sink_conditioning
        self.calls = []
        self.pooled = {}  # as ComfyUI's: replaced by reset() when a sampling run ends

    def sinks(self, transformer_options, tokens):
        return (0, 1), (0, 1)

    def log_once(self, key, message):
        pass

    def sol_attn_chunked(self, key, chunks, n, heads, freqs, qk_norm_weights, **kwargs):
        parts = list(chunks())
        qkv = torch.cat(parts)
        self.calls.append({"key": key, "rows": [p.shape[0] for p in parts], "n": n, "heads": heads, "kwargs": kwargs})
        inner = qkv.shape[1] // 3
        q, k, v = qkv.split(inner, dim=-1)
        return (q * 1.5 + v - 0.25 * k.mean(0, keepdim=True)).reshape(n, heads, inner // heads)


class OomFakeSparsePatch(FakeSparsePatch):
    """Runs out of GPU memory when given `fail_heads` or more heads at once."""

    def __init__(self, fail_heads):
        super().__init__()
        self.fail_heads = fail_heads
        self.failures = 0

    def sol_attn_chunked(self, key, chunks, n, heads, freqs, qk_norm_weights, **kwargs):
        if heads >= self.fail_heads:
            self.failures += 1
            raise out_of_memory()
        return super().sol_attn_chunked(key, chunks, n, heads, freqs, qk_norm_weights, **kwargs)


@unittest.skipIf(nsa is None, "ComfyUI's sparse attention needs comfy_kitchen")
class StreamedSparseTests(unittest.TestCase):
    def setUp(self):
        self.patcher = tiny_h3_model()
        self.block, self.args = capture_block_args(self.patcher)

    def native_attention(self, fake):
        """The attention closure ComfyUI's sol-attn block patch hands the block on an eligible call."""
        captured = {}
        block_patch = nsa.make_h3_block_patch(self.block, 0, fake)
        with patch.object(nsa, "h3_eligible", lambda *a, **k: True):
            block_patch({"img": self.args["x"], "t_emb": self.args["t_emb"], "mod_segments": self.args["mod_segments"],
                         "rope_freqs": self.args["rope_freqs"], "transformer_options": {}},
                        {"original_block": lambda args: captured.update(args) or {"img": args["img"]}})
        return captured["attention"]

    def test_streamed_equals_native(self):
        native, streamed = FakeSparsePatch(), FakeSparsePatch()
        with patch.object(nsa, "PRODUCER_CHUNK", 3):
            expected = stock(self.block, self.args, attention=self.native_attention(native))
            attention = self.native_attention(streamed)
            with patch.object(nsa, "h3_sparse_attention", side_effect=AssertionError("ComfyUI's full-h path ran")):
                result = ours(self.block, self.args, 3, attention=attention)
        torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(len(streamed.calls), 1)
        self.assertEqual(streamed.calls[0]["key"], native.calls[0]["key"])
        self.assertEqual(streamed.calls[0]["rows"], native.calls[0]["rows"])
        self.assertGreater(len(streamed.calls[0]["rows"]), 2)
        self.assertEqual(streamed.calls[0]["kwargs"], native.calls[0]["kwargs"])

    def test_native_sparse_recognises_comfy_closure(self):
        fake = FakeSparsePatch()
        found = luna_memory.native_sparse(self.native_attention(fake))
        self.assertIsNotNone(found)
        self.assertIs(found[0], fake)
        self.assertEqual(found[1], 0)

    def test_unrecognised_attention_runs_as_given(self):
        seen = []

        def attention(h, rope_freqs=None, transformer_options={}):
            seen.append(h.shape[0])
            return self.block.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)

        self.assertIsNone(luna_memory.native_sparse(attention))
        expected = stock(self.block, self.args)
        torch.testing.assert_close(ours(self.block, self.args, 3, attention=attention), expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(seen, [self.args["x"].shape[0]])

    def test_vsa_patch_runs_native(self):
        self.assertIsNone(luna_memory.native_sparse(self.native_attention(FakeSparsePatch(vsa=True))))

    def test_spark_and_text_and_audio_run_native(self):
        """ComfyUI reorders or regroups rows for these two; the streamed path does not, so they stay ComfyUI's."""
        for name, fake in (("spark-attn", FakeSparsePatch(spark_attn=True)),
                           ("text_and_audio", FakeSparsePatch(sink_conditioning="text_and_audio"))):
            with self.subTest(name):
                self.assertIsNone(luna_memory.native_sparse(self.native_attention(fake)))

    def test_has_native_sparse(self):
        plain = tiny_h3_model()
        self.assertFalse(luna_memory.has_native_sparse(plain))
        sparse = nsa.apply_block_sparse_attention(
            plain, tau=1.3, topk_ratio=0.0, vsa=False, spark_attn=False, start_percent=0.2, end_percent=1.0, min_tokens=12288,
            dense_blocks=set(), sink_conditioning="exact_kv_and_rows", extra_tokens=256, verbose=False)
        self.assertTrue(luna_memory.has_native_sparse(sparse))


@unittest.skipIf(nsa is None, "ComfyUI's sparse attention needs comfy_kitchen")
class HeadGroupTests(unittest.TestCase):
    def setUp(self):
        self.patcher = tiny_multihead_model(heads=3)
        self.block, self.args = capture_block_args(self.patcher)
        self.assertEqual(self.block.attn.heads, 3)

    def streamed(self, head_group):
        fake = FakeSparsePatch()
        x = self.args["x"].clone()
        shift, scale = self.block.adaln_proj(self.args["t_emb"])[:2]
        out = luna_memory.streamed_sparse_attention(self.block, x, shift, scale, self.args["mod_segments"],
                                                    self.args["rope_freqs"], {}, fake, 0, 3, head_group=head_group)
        torch.testing.assert_close(x, self.args["x"], atol=0, rtol=0)  # the block's rows change only afterwards
        return out, fake

    def test_head_groups_equal_all_heads(self):
        expected, whole = self.streamed(0)
        self.assertEqual([call["heads"] for call in whole.calls], [3])
        for group, heads in ((1, [1, 1, 1]), (2, [2, 1]), (3, [3])):
            with self.subTest(group=group):
                result, fake = self.streamed(group)
                torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)
                self.assertEqual([call["heads"] for call in fake.calls], heads)
                self.assertEqual(len({call["key"] for call in fake.calls}), len(heads))

    def test_all_heads_keep_comfy_key(self):
        _, fake = self.streamed(3)
        self.assertEqual(fake.calls[0]["key"], (0, self.args["x"].shape[0], ()))

    def test_all_heads_even_when_free_memory_looks_short(self):
        """No estimate decides: a 2 MP render grouped heads from one and ran pass 2 at 3 min a step (2026-12-14)."""
        fake = FakeSparsePatch()
        attention = native_attention_for(self.block, self.args, fake)
        with patch.object(luna_memory, "_free_bytes", return_value=0):
            ours(self.block, self.args, 3, attention=attention, state={})
        self.assertEqual([call["heads"] for call in fake.calls], [3])

    def test_out_of_memory_falls_back_to_groups_for_the_run(self):
        expected, _ = self.streamed(0)
        expected_block = stock(self.block, self.args, attention=native_attention_for(self.block, self.args,
                                                                                     FakeSparsePatch()))
        fake = OomFakeSparsePatch(fail_heads=3)
        attention = native_attention_for(self.block, self.args, fake)
        state = {}
        first = ours(self.block, self.args, 3, attention=attention, state=state)
        torch.testing.assert_close(first, expected_block, atol=1e-6, rtol=1e-5)
        self.assertEqual(fake.failures, 1)
        self.assertTrue(all(call["heads"] < 3 for call in fake.calls))
        second = ours(self.block, self.args, 3, attention=attention, state=state)
        torch.testing.assert_close(second, first, atol=0, rtol=0)
        self.assertEqual(fake.failures, 1)  # the run keeps its groups: all heads are not tried again
        state.clear()  # the run's cleanup: the next run tries all heads first
        ours(self.block, self.args, 3, attention=attention, state=state)
        self.assertEqual(fake.failures, 2)

    def test_out_of_memory_with_one_head_raises(self):
        fake = OomFakeSparsePatch(fail_heads=1)
        attention = native_attention_for(self.block, self.args, fake)
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            ours(self.block, self.args, 3, attention=attention, state={})

    def projection_rows(self, state, fail_at=()):
        """The rows of every `out_proj` call of one sparse block; the calls numbered in `fail_at` run out of memory."""
        rows = []
        real = self.block.attn.out_proj.forward

        def spy(value):
            rows.append(value.shape[0])
            if len(rows) in fail_at:
                raise out_of_memory()
            return real(value)

        expected = stock(self.block, self.args,
                         attention=native_attention_for(self.block, self.args, FakeSparsePatch()))
        fake = FakeSparsePatch()
        attention = native_attention_for(self.block, self.args, fake)
        with patch.object(self.block.attn.out_proj, "forward", spy), patch.object(nsa, "PRODUCER_CHUNK", 1):
            result = ours(self.block, self.args, 1, attention=attention, state=state)
        torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(len(fake.calls), 1)  # the attention itself is never run again for the projection
        self.assertEqual(fake.calls[0]["rows"], [1] * self.args["x"].shape[0])  # sol-attn gets its own slices
        return rows

    def test_out_proj_whole_first(self):
        self.assertEqual(self.projection_rows({}), [self.args["x"].shape[0]])

    def test_out_proj_out_of_memory_goes_small_for_the_run(self):
        n = self.args["x"].shape[0]
        self.assertGreater(n, 8)
        state = {}
        rows = self.projection_rows(state, fail_at=(1,))
        self.assertEqual(sum(rows[1:]), n)
        self.assertLessEqual(max(rows[1:]), -(-n // 8))
        again = self.projection_rows(state)
        self.assertLessEqual(len(again), 8)
        self.assertGreater(len(again), 1)

    def test_heads_per_group_from_free_memory(self):
        per_head = luna_memory.carrier_bytes(1000, 1, 128)
        self.assertGreater(per_head, 0)
        self.assertEqual(luna_memory.heads_per_group(1000, 56, 128, free_bytes=None), 56)
        self.assertEqual(luna_memory.heads_per_group(1000, 56, 128, free_bytes=10 ** 15), 56)
        result_buffer = 1000 * 56 * 128 * 2  # the full attention result, kept whole while the groups run
        some = luna_memory.heads_per_group(1000, 56, 128,
                                           free_bytes=luna_memory.MARGIN_BYTES + result_buffer + 10 * per_head)
        self.assertEqual(some, 10)
        self.assertEqual(luna_memory.heads_per_group(1000, 56, 128, free_bytes=0), 1)


class SlicedDenseTests(unittest.TestCase):
    """Dense calls (no sol-attn closure): K and V whole, the queries and their output slice by slice."""

    def setUp(self):
        self.patcher = tiny_multihead_model(heads=3)
        self.block, self.args = capture_block_args(self.patcher)
        self.expected = stock(self.block, self.args)
        sliced = patch.object(luna_memory, "_dense_sliced", return_value=True)  # as after a real out-of-memory
        sliced.start()
        self.addCleanup(sliced.stop)

    def test_sliced_dense_equals_stock_without_full_attention_call(self):
        with patch.object(h3.Attention, "forward", side_effect=AssertionError("full-size attention input built")):
            for chunk in (1, 3, 5):
                with self.subTest(chunk=chunk):
                    torch.testing.assert_close(ours(self.block, self.args, chunk), self.expected, atol=1e-6, rtol=1e-5)

    def test_one_slice_runs_stock(self):
        seen = []
        real = h3.Attention.forward

        def spy(attn_self, h, rope_freqs=None, transformer_options={}):
            seen.append(h.shape[0])
            return real(attn_self, h, rope_freqs=rope_freqs, transformer_options=transformer_options)

        with patch.object(h3.Attention, "forward", spy):
            torch.testing.assert_close(ours(self.block, self.args, 10 ** 6), self.expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(seen, [self.args["x"].shape[0]])

    def test_other_attention_patch_runs_as_given(self):
        seen = []

        def foreign(h, rope_freqs=None, transformer_options={}):
            seen.append(h.shape[0])
            return h3.Attention.forward(self.block.attn, h, rope_freqs=rope_freqs, transformer_options=transformer_options)

        self.block.attn.forward = foreign
        try:
            torch.testing.assert_close(ours(self.block, self.args, 3), self.expected, atol=1e-6, rtol=1e-5)
        finally:
            del self.block.attn.forward
        self.assertEqual(seen, [self.args["x"].shape[0]])

    def test_kj_low_vram_attention_still_slices(self):
        def minimax_attn_lowmem_forward(attn_self, h, rope_freqs=None, transformer_options={}):
            raise AssertionError("the KJ forward is math-identical; the sliced path replaces it")

        self.block.attn.forward = types.MethodType(minimax_attn_lowmem_forward, self.block.attn)
        try:
            torch.testing.assert_close(ours(self.block, self.args, 3), self.expected, atol=1e-6, rtol=1e-5)
        finally:
            del self.block.attn.forward

    def test_restored_stock_forward_still_slices(self):
        # what ComfyUI's unpatch leaves after a KJ or other attention patch: the stock bound method in __dict__
        self.block.attn.forward = types.MethodType(h3.Attention.forward, self.block.attn)
        try:
            self.assertTrue(luna_memory.can_slice_dense(self.block, {}))
            torch.testing.assert_close(ours(self.block, self.args, 3), self.expected, atol=1e-6, rtol=1e-5)
        finally:
            del self.block.attn.forward

    def test_foreign_backend_function_runs_full_size(self):
        def router(q, k, v, heads, **kwargs):  # a position-routing backend such as T8's Prompt Relay
            return comfy_attention.attention_pytorch(q, k, v, heads, **kwargs)

        routed = tiny_h3_model()
        routed.set_model_optimized_attention(router)
        override = routed.model_options["transformer_options"]["optimized_attention_override"]
        self.assertFalse(luna_memory._override_takes_slices(override))
        comfy_own = tiny_h3_model()
        comfy_own.set_model_optimized_attention(comfy_attention.attention_pytorch)
        self.assertTrue(luna_memory._override_takes_slices(
            comfy_own.model_options["transformer_options"]["optimized_attention_override"]))

    def test_unknown_attention_override_runs_stock(self):
        seen = []

        def override(func, *args, **kwargs):
            seen.append(args[0].shape)
            return func(*args, **kwargs)

        args = dict(self.args, transformer_options={"optimized_attention_override": override})
        expected = stock(self.block, args)
        seen.clear()
        torch.testing.assert_close(ours(self.block, args, 3), expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(len(seen), 1)


class FreeBytesTests(unittest.TestCase):
    """GPU memory Luna can use, measured once per step before the model runs (ON_PREPARE_STATE), all at one moment:
    the driver's free memory, PyTorch's unused reserve and the weight memory dynamic VRAM (aimdo) would give back.
    Never inside a block: aimdo warns once per busy page there (2026-12-14), and a live driver figure next to an aimdo
    figure from before the weights loaded undercounts, which split dense attention at 1 MP on 24 GB (2026-12-14)."""

    GIB = 2 ** 30

    def aimdo(self, aimdo_enabled, vbars_analyze):
        vbar = types.ModuleType("comfy_aimdo.model_vbar")
        vbar.vbars_analyze = vbars_analyze
        aimdo = types.ModuleType("comfy_aimdo")
        aimdo.model_vbar = vbar
        return (patch.dict(sys.modules, {"comfy_aimdo": aimdo, "comfy_aimdo.model_vbar": vbar}),
                patch.object(comfy.memory_management, "aimdo_enabled", aimdo_enabled))

    def torch_figures(self):
        return (patch.object(torch.cuda, "mem_get_info", return_value=(2 * self.GIB, 24 * self.GIB)),
                patch.object(torch.cuda, "memory_reserved", return_value=3 * self.GIB),
                patch.object(torch.cuda, "memory_allocated", return_value=self.GIB))

    def record(self, aimdo_enabled, vbars_analyze):
        modules, enabled = self.aimdo(aimdo_enabled, vbars_analyze)
        info, reserved, allocated = self.torch_figures()
        options = {"transformer_options": {}}
        with modules, enabled, info, reserved, allocated:
            luna_memory.record_free(types.SimpleNamespace(load_device=torch.device("cuda", 0)), None, options)
        return options["transformer_options"][luna_memory.FREE_KEY]

    def test_prepare_state_records_everything_at_one_moment(self):
        self.assertEqual(self.record(True, lambda index: 7 * self.GIB if index == 0 else 0), 11 * self.GIB)

    def test_without_aimdo_records_the_driver_figure(self):
        self.assertEqual(self.record(False, lambda index: 7 * self.GIB), 4 * self.GIB)

    def test_aimdo_failure_is_ignored(self):
        def broken(index):
            raise RuntimeError("aimdo unavailable")

        self.assertEqual(self.record(True, broken), 4 * self.GIB)

    def test_free_bytes_uses_the_step_figure_and_asks_nothing(self):
        def never(*args, **kwargs):
            raise AssertionError("asked inside a block")

        modules, enabled = self.aimdo(True, never)
        with modules, enabled, patch.object(torch.cuda, "mem_get_info", side_effect=never):
            self.assertEqual(luna_memory._free_bytes(torch.device("cuda", 0), {luna_memory.FREE_KEY: 11 * self.GIB}),
                             11 * self.GIB)

    def test_free_bytes_without_a_step_figure_is_the_driver_figure(self):
        def never(index):
            raise AssertionError("aimdo asked inside a block")

        modules, enabled = self.aimdo(True, never)
        info, reserved, allocated = self.torch_figures()
        with modules, enabled, info, reserved, allocated:
            self.assertEqual(luna_memory._free_bytes(torch.device("cuda", 0), {}), 4 * self.GIB)

    def test_apply_registers_the_prepare_state_callback(self):
        model = tiny_h3_model()
        self.assertTrue(luna_memory.apply_memory_saving(model))
        callbacks = model.get_all_callbacks(comfy.patcher_extension.CallbacksMP.ON_PREPARE_STATE)
        self.assertIn(luna_memory.record_free, callbacks)

    def test_off_cuda_is_none(self):
        self.assertIsNone(luna_memory._free_bytes(torch.device("cpu"), {}))


def minimax_attn_lowmem_forward(self, x, rope_freqs=None, transformer_options={}):
    """KJ Low VRAM Attention's forward as KJNodes writes it: takes the input in a list and drops it early."""
    if isinstance(x, list):
        x = x.pop()
    qkv = self.qkv_proj(x)
    del x
    inner = self.heads * self.head_dim
    q, k, v = (part.view(-1, self.heads, self.head_dim) for part in qkv.split(inner, dim=-1))
    q, k = q[None].contiguous(), k[None].contiguous()
    luna_memory.comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, self.q_norm.weight, self.k_norm.weight,
                                                        epsilon=self.q_norm.eps, rot_dim=rope_freqs.shape[-3] * 2)
    q, k, v = (part.transpose(0, 1).unsqueeze(0) for part in (q[0], k[0], v))
    out = h3.optimized_attention(q, k, v, self.heads, mask=None, skip_reshape=True,
                                 transformer_options=transformer_options)
    return self.out_proj(out.squeeze(0))


class DenseInputTests(unittest.TestCase):
    """A dense step drops the attention's input once Q, K and V exist: it was 0.9 GB of pass 1's peak (2026-12-19)."""

    def setUp(self):
        self.patcher = tiny_multihead_model(heads=3)
        self.block, self.args = capture_block_args(self.patcher)
        self.expected = stock(self.block, self.args)

    def alive_at_the_attention(self, args=None):
        """Whether the input `qkv_proj` was given still exists when the attention itself starts."""
        given, alive = [], []
        project, attention = self.block.attn.qkv_proj.forward, h3.optimized_attention

        def spy_project(h):
            given.append(weakref.ref(h))
            return project(h)

        def spy_attention(*args, **kwargs):
            alive.append(given[-1]() is not None)
            return attention(*args, **kwargs)

        with patch.object(self.block.attn.qkv_proj, "forward", spy_project), \
                patch.object(h3, "optimized_attention", spy_attention):
            result = ours(self.block, args or self.args, 3, state={})
        torch.testing.assert_close(result, self.expected, atol=1e-6, rtol=1e-5)
        self.assertEqual(len(given), 1)  # full size: one projection
        return alive

    def test_dense_input_is_freed_before_the_attention(self):
        self.assertEqual(self.alive_at_the_attention(), [False])

    def test_dense_input_is_freed_with_kj_low_vram_attention(self):
        self.block.attn.forward = types.MethodType(minimax_attn_lowmem_forward, self.block.attn)
        try:
            self.assertEqual(self.alive_at_the_attention(), [False])
        finally:
            del self.block.attn.forward

    def test_dense_input_is_freed_under_an_unknown_attention_override(self):
        """KJ's Patch Sage Attention and others put an override on the hook: the early release does not depend on it."""
        def override(func, *args, **kwargs):
            return func(*args, **kwargs)

        args = dict(self.args, transformer_options={"optimized_attention_override": override})
        self.assertEqual(self.alive_at_the_attention(args), [False])
        self.block.attn.forward = types.MethodType(minimax_attn_lowmem_forward, self.block.attn)
        try:
            self.assertEqual(self.alive_at_the_attention(args), [False])
        finally:
            del self.block.attn.forward

    def test_unknown_override_out_of_memory_is_raised_not_sliced(self):
        args = dict(self.args, transformer_options={"optimized_attention_override": lambda f, *a, **k: f(*a, **k)})
        with patch.object(luna_memory, "dense_attention", side_effect=out_of_memory()), \
                patch.object(luna_memory, "sliced_dense_attention", side_effect=AssertionError("sliced")):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                ours(self.block, args, 3, state={})

    def test_attention_replaced_in_comfy_module_is_used(self):
        """A pack that replaces `optimized_attention` in ComfyUI's H3 module (MAINodes' Sol) is not passed over."""
        seen = []
        real = h3.optimized_attention

        def replaced(q, k, v, heads, **kwargs):
            seen.append(heads)
            return real(q, k, v, heads, **kwargs)

        with patch.object(h3, "optimized_attention", replaced):
            ours(self.block, self.args, 3, state={})
            ours(self.block, self.args, 3, state={("dense", self.args["x"].shape[0]): True})
        self.assertEqual(set(seen), {3})
        self.assertGreater(len(seen), 2)  # the full-size call, and every query slice

    def test_seamless_tiling_is_never_cut_into_slices(self):
        """ComfyUI's seamless tiling reads a slice as the first rows of the clip."""
        self.assertTrue(luna_memory.can_slice_dense(self.block, {}))
        self.assertFalse(luna_memory.can_slice_dense(self.block, {"torus": [object()]}))

    def test_out_of_memory_while_adding_the_result_is_not_retried(self):
        with patch.object(h3, "_mod_gate", side_effect=out_of_memory()), \
                patch.object(luna_memory, "sliced_dense_attention", side_effect=AssertionError("counted twice")):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                ours(self.block, self.args, 3, state={})


class DenseRunMemoTests(unittest.TestCase):
    """Dense attention runs full-size; only a real out-of-memory switches it to query slices, for the rest of the run.
    No estimate decides (a 2 MP render's estimate flipped dense steps to slices at 221 s a step, 2026-12-14)."""

    def setUp(self):
        self.patcher = tiny_multihead_model(heads=3)
        self.block, self.args = capture_block_args(self.patcher)
        self.expected = stock(self.block, self.args)
        self.calls = 0
        self.fail = 0

    def run_call(self, state):
        real = luna_memory.dense_attention

        def spy(*args):
            self.calls += 1
            if self.fail:
                self.fail -= 1
                raise out_of_memory()
            return real(*args)

        with patch.object(luna_memory, "dense_attention", spy):
            got = luna_memory.patched_block_forward(
                self.block, self.args["x"].clone(), self.args["t_emb"], self.args["mod_segments"],
                self.args["rope_freqs"], transformer_options=dict(self.args["transformer_options"]), chunk=3,
                state=state)
        torch.testing.assert_close(got, self.expected, atol=1e-6, rtol=1e-5)

    def test_full_size_even_when_free_memory_looks_short(self):
        with patch.object(luna_memory, "_free_bytes", return_value=0):
            self.run_call({})
        self.assertEqual(self.calls, 1)

    def test_out_of_memory_falls_back_to_slices_for_the_run(self):
        state = {}
        self.fail = 1
        self.run_call(state)
        self.assertEqual(self.calls, 1)
        self.run_call(state)
        self.assertEqual(self.calls, 1)  # the run keeps its slices: full-size is not tried again
        state.clear()
        self.run_call(state)
        self.assertEqual(self.calls, 2)

    def test_out_of_memory_without_run_state_still_falls_back(self):
        self.fail = 1
        self.run_call(None)
        self.assertEqual(self.calls, 1)

    def test_cleanup_clears_the_run_state(self):
        model = tiny_multihead_model(heads=3)
        self.assertTrue(luna_memory.apply_memory_saving(model))
        state = model.object_patches["diffusion_model.blocks.0.forward"].__func__.keywords["state"]
        state[("dense", 5)] = True
        callbacks = model.get_all_callbacks(comfy.patcher_extension.CallbacksMP.ON_CLEANUP)
        self.assertTrue(callbacks)
        for callback in callbacks:
            callback(model)
        self.assertEqual(state, {})

    def test_sliced_dense_hands_contiguous_queries_keys_and_values(self):
        layouts = []
        real = h3.optimized_attention

        def spy(q, k, v, heads, **kwargs):
            layouts.append(tuple(container.peek().is_contiguous() for container in (q, k, v)))
            return real(q, k, v, heads, **kwargs)

        with patch.object(luna_memory, "_dense_sliced", return_value=True), \
                patch.object(h3, "optimized_attention", spy):
            torch.testing.assert_close(ours(self.block, self.args, 3), self.expected, atol=1e-6, rtol=1e-5)
        self.assertTrue(layouts)
        self.assertTrue(all(all(layout) for layout in layouts), layouts)


if __name__ == "__main__":
    unittest.main()
