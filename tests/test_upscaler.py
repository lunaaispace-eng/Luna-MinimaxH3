"""Synthetic checkpoints only: never load installed weights or initialize CUDA."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h3_harness  # noqa: E402,F401 -- selects CPU before any ComfyUI import
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import luna_upscaler as up  # noqa: E402
import luna_upscaler_2d as up2  # noqa: E402
from safetensors.torch import save_file


NAME = "minimax_h3_latent_upscaler_3d_fp16.safetensors"


def small_model(**kwargs):
    config = dict(channels=32, in_blocks=2, out_blocks=2, temporal_every=2,
                  temporal_kernel=3, dropout=0.0)
    config.update(kwargs)
    return up.LatentResizer3D(**config).eval()


class UpscalerTests(unittest.TestCase):
    def setUp(self):
        up.MODEL_CACHE.clear()

    def tearDown(self):
        up.MODEL_CACHE.clear()

    def test_model_list_starts_with_none_and_merges_folders(self):
        def names(folder):
            return ([NAME, "nested/" + NAME, "unrelated.safetensors"]
                    if folder == "latent_upscale_models" else [NAME, NAME.replace("fp16", "bf16")])
        with patch.object(up.folder_paths, "get_filename_list", side_effect=names), \
                patch.object(up, "model_kind", side_effect=lambda n: None if n == "unrelated.safetensors" else "3d"):
            models = up.list_upscaler_models()
        self.assertEqual(models[0], "none")
        self.assertEqual(len(models), 4)
        self.assertIn(NAME, models)
        self.assertIn("nested/" + NAME, models)
        self.assertNotIn("unrelated.safetensors", models)

    def test_network_uses_comfy_conv3d(self):
        """Every 3D conv is ComfyUI's Conv3d, which carries the cuDNN memory workaround (torch 2.9-2.10)."""
        import comfy.ops
        model = small_model(in_blocks=4, temporal_every=2)
        convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv3d)]
        self.assertTrue(convs)
        for module in convs:
            self.assertIsInstance(module, comfy.ops.disable_weight_init.Conv3d)

    def test_cpu_output_unchanged_by_conv_class(self):
        import comfy.ops
        state = small_model(in_blocks=4, temporal_every=2).state_dict()
        x = torch.randn(1, 24, 35, 2, 3)
        with patch.object(up, "Conv3d", torch.nn.Conv3d):
            plain = up._model_from_state_dict(state)
        self.assertFalse(any(isinstance(m, comfy.ops.disable_weight_init.Conv3d) for m in plain.modules()))
        comfy_built = up._model_from_state_dict(state)
        with torch.inference_mode():
            expected = plain(x, scale=2, target_size=(35, 4, 6))
            result = comfy_built(x, scale=2, target_size=(35, 4, 6))
        self.assertTrue(torch.equal(expected, result))

    def test_model_list_with_missing_folders(self):
        with patch.object(up.folder_paths, "get_filename_list", side_effect=KeyError):
            self.assertEqual(up.list_upscaler_models(), ["none"])

    def test_build_from_synthetic_state_dict_and_keep_time(self):
        for temporal_every in (0, 1, 2, 3):
            with self.subTest(temporal_every=temporal_every):
                state = small_model(in_blocks=4, temporal_every=temporal_every).state_dict()
                restored = up._model_from_state_dict(state)
                with torch.inference_mode():
                    result = restored(torch.randn(2, 24, 3, 2, 3), scale=2,
                                      target_size=(3, 4, 6))
                self.assertEqual(result.shape, (2, 24, 3, 4, 6))
                self.assertTrue(torch.isfinite(result).all())
                self.assertFalse(restored.training)

    def test_scale_only_keeps_time_and_chunked_video_keeps_time(self):
        model = small_model(in_blocks=1, out_blocks=1)
        with torch.inference_mode():
            result = model(torch.randn(1, 24, 3, 2, 2), scale=2)
            chunked = model(torch.randn(1, 24, 35, 2, 2), scale=2,
                            target_size=(35, 3, 5))
        self.assertEqual(result.shape, (1, 24, 3, 4, 4))
        self.assertEqual(chunked.shape, (1, 24, 35, 3, 5))
        self.assertTrue(torch.isfinite(chunked).all())

    def test_prefixed_and_wrapped_state_dict(self):
        state = small_model(temporal_every=0).state_dict()
        wrapped = {"model": {"upscaler." + k: v for k, v in state.items()}}
        wrapped["model"]["unrelated.weight"] = torch.zeros(1)
        model = up._model_from_state_dict(wrapped)
        self.assertEqual(set(model.state_dict()), set(state))

    def test_incompatible_weights_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "3D H3"):
            up._model_from_state_dict({"conv_in.weight": torch.zeros(32, 24, 3, 3)})

    def test_loads_once_on_cpu_and_returns_exact_requested_grid(self):
        state = small_model().state_dict()
        z = torch.randn(1, 24, 3, 2, 3, dtype=torch.float64)
        original = z.clone()
        with patch.object(up.folder_paths, "get_full_path", return_value="synthetic.safetensors"), \
                patch.object(up.comfy.utils, "load_torch_file", return_value=state) as load, \
                patch.object(up.mm, "get_torch_device", return_value=torch.device("cpu")), \
                patch.object(up.mm, "soft_empty_cache") as empty:
            for hw in ((5, 7), (3, 4)):
                result = up.learned_latent_lift(z, hw, NAME)
                self.assertEqual(result.shape, (1, 24, 3, *hw))
                self.assertEqual(result.device, z.device)
                self.assertEqual(result.dtype, z.dtype)
                self.assertTrue(torch.isfinite(result).all())
                self.assertFalse(result.requires_grad)
            load.assert_called_once_with("synthetic.safetensors", safe_load=True,
                                         device=torch.device("cpu"))
            self.assertEqual(empty.call_count, 2)
        self.assertTrue(torch.equal(z, original))
        self.assertEqual(next(up.MODEL_CACHE[NAME].parameters()).device.type, "cpu")

    def test_vae_normalization_and_final_resize(self):
        class Echo(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.marker = torch.nn.Parameter(torch.zeros(()))

            def forward(self, x, **kwargs):
                seen.append(x.clone())
                return x

        seen = []
        up.MODEL_CACHE[NAME] = Echo()
        z = torch.randn(1, 24, 3, 2, 3)
        with patch.object(up.mm, "get_torch_device", return_value=torch.device("cpu")), \
                patch.object(up.mm, "soft_empty_cache"):
            result = up.learned_latent_lift(z, (5, 7), NAME)
        mean = torch.tensor(up.LATENTS_MEAN).view(1, 24, 1, 1, 1)
        std = torch.tensor(up.LATENTS_STD).view(1, 24, 1, 1, 1)
        torch.testing.assert_close(seen[0], (z - mean) / std)
        torch.testing.assert_close(result, F.interpolate(z, (3, 5, 7), mode="trilinear", align_corners=False))

    def test_cleanup_even_when_inference_fails(self):
        model = small_model()
        up.MODEL_CACHE[NAME] = model
        with patch.object(up.mm, "get_torch_device", return_value=torch.device("cpu")), \
                patch.object(up.mm, "soft_empty_cache") as empty, \
                patch.object(model, "forward", side_effect=RuntimeError("synthetic failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                up.learned_latent_lift(torch.randn(1, 24, 2, 2, 2), (4, 4), NAME)
        empty.assert_called_once()
        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_invalid_input_and_missing_model(self):
        with self.assertRaisesRegex(ValueError, "24"):
            up.learned_latent_lift(torch.zeros(1, 4, 2, 2, 2), (4, 4), NAME)
        with self.assertRaisesRegex(ValueError, "positive"):
            up.learned_latent_lift(torch.zeros(1, 24, 2, 2, 2), (0, 4), NAME)
        with patch.object(up.folder_paths, "get_full_path", return_value=None):
            with self.assertRaises(FileNotFoundError):
                up.learned_latent_lift(torch.zeros(1, 24, 2, 2, 2), (4, 4), NAME)


NAME_2D = "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"


def small_2d(seed=0, **kwargs):
    config = dict(channels=32, in_blocks=3, out_blocks=2, embed_dim=16)
    config.update(kwargs)
    torch.manual_seed(seed)
    return up2.LatentResizer2D(**config).eval()


class CausalTests(unittest.TestCase):
    def setUp(self):
        up.MODEL_CACHE.clear()
        self.addCleanup(up.MODEL_CACHE.clear)
        self.state = small_2d().state_dict()

    def test_discovery_by_contents_and_native_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file(self.state, root / "renamed.safetensors")
            save_file(small_2d(1).state_dict(), root / "other.safetensors")
            save_file(small_model().state_dict(), root / "3.sft")
            save_file({"conv_in.weight": torch.ones(8, 24, 1, 1)}, root / NAME)
            (root / "broken.safetensors").write_bytes(b"partial")
            digest = hashlib.sha256(self.state["temporal_blocks.0.dwconv.weight"].half().numpy().tobytes()).hexdigest()
            with patch.object(up.folder_paths, "get_filename_list", return_value=[p.name for p in root.iterdir()]), \
                    patch.object(up.folder_paths, "get_full_path", side_effect=lambda folder, name: str(root / name)), \
                    patch.object(up.mm, "get_torch_device", return_value=torch.device("cpu")), \
                    patch.object(up.mm, "soft_empty_cache"), \
                    patch.object(up, "CAUSAL_FILTER", digest):
                self.assertEqual(up.list_upscaler_models(), ["none", "3.sft", "other.safetensors", "renamed.safetensors"])
                self.assertTrue(up.is_causal("renamed.safetensors"))
                self.assertFalse(up.is_causal("other.safetensors"))
                with self.assertRaisesRegex(ValueError, "exactly 2"):
                    up.learned_latent_lift(torch.zeros(1, 24, 1, 2, 3), (4, 5), "renamed.safetensors")
                x = torch.randn(1, 24, 1, 2, 3)
                out = up.learned_latent_lift(x, (4, 6), "renamed.safetensors", sharpness=6)
                expected = up2.model_from_state_dict(self.state, causal=True).eval()(x)
                torch.testing.assert_close(out, expected)

    def test_legacy_and_replaced_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.pt"
            torch.save({"model": self.state}, path)
            with patch.object(up.folder_paths, "get_full_path", return_value=str(path)):
                self.assertEqual(up.model_kind(path.name), "2d")
                self.assertIsInstance(up._load_model(path.name), up2.LatentResizer2D)
                torch.save(small_model().state_dict(), path)
                self.assertEqual(up.model_kind(path.name), "3d")
                self.assertIsInstance(up._load_model(path.name), up.LatentResizer3D)

    def test_stream_equivalence_no_lookahead_and_reset(self):
        net = up2.model_from_state_dict(self.state, causal=True).eval()
        x = torch.randn(2, 24, 11, 2, 3)
        with torch.inference_mode():
            y = net(x)
            self.assertEqual(y.shape, (2, 24, 11, 4, 6))
            for chunk in (1, 5, 11):
                torch.testing.assert_close(y, net(x, chunk_size=chunk), atol=2e-5, rtol=2e-5)
            changed = x.clone()
            changed[:, :, 4:] += 1
            torch.testing.assert_close(y[:, :, :4], net(changed)[:, :, :4])
            self.assertFalse(torch.allclose(y[:, :, 5:], net(x[:, :, 5:])))
            torch.testing.assert_close(y, net(x))


class Upscaler2DTests(unittest.TestCase):
    """The 2D network (2D Conv v1). Against LBH's own code on the real weights it is bit-identical (2026-11-30)."""

    def setUp(self):
        up.MODEL_CACHE.clear()

    tearDown = setUp

    def test_list_puts_the_3d_files_first(self):
        names = [NAME_2D, "b/" + NAME, NAME, "minimax_h3_other.safetensors"]
        kinds = {NAME: "3d", "b/" + NAME: "3d", NAME_2D: "2d"}
        with patch.object(up.folder_paths, "get_filename_list", return_value=names), \
                patch.object(up, "model_kind", side_effect=kinds.get):
            self.assertEqual(up.list_upscaler_models(), ["none", "b/" + NAME, NAME, NAME_2D])

    def test_build_from_a_checkpoint_and_keep_time(self):
        for width in (up2.SCALE_WIDTH, up2.SCALE_WIDTH + up2.SHARPNESS_WIDTH):
            with self.subTest(width=width):
                model = small_2d(embed_width=width)
                state = {"upscaler." + k: v.to(torch.float16) for k, v in model.state_dict().items()}
                back = up._model_from_state_dict(state)
                self.assertIsInstance(back, up2.LatentResizer2D)
                self.assertEqual(back.file_dtype, torch.float16)
                self.assertFalse(back.training)
                self.assertEqual(back.sharpness_levels, 6 if width > up2.SCALE_WIDTH else 1)
                with torch.inference_mode():
                    out = back.float()(torch.randn(2, 24, 3, 4, 6), target_size=(3, 5, 9))
                self.assertEqual(out.shape, (2, 24, 3, 5, 9))
                self.assertTrue(torch.isfinite(out).all())

    def test_a_video_in_pieces_is_the_video_in_one_pass(self):
        model = small_2d(in_blocks=4, out_blocks=4)
        self.assertEqual(model.context, 2 * 4)
        frames = up2.CHUNK * 2 + 7
        self.assertEqual(model.window(frames), up2.CHUNK + 16)
        self.assertEqual(model.window(9), 9)
        x = torch.randn(1, 24, frames, 2, 3)
        with torch.inference_mode():
            whole = model(x, target_size=(frames, 3, 5), enable_chunking=False)
            pieces = model(x, target_size=(frames, 3, 5))
        torch.testing.assert_close(pieces, whole, rtol=1e-4, atol=1e-5)

    def test_one_image_and_two_scales(self):
        model = small_2d()
        with torch.inference_mode():
            out = model(torch.randn(1, 24, 1, 4, 6), target_size=(1, 7, 8))
        self.assertEqual(out.shape, (1, 24, 1, 7, 8))

    def test_one_frame_reaches_every_convolution_with_standard_strides(self):
        # A transposed one-frame tensor is "contiguous" with an odd stride on time; cuDNN's depthwise Conv3d reads outside
        # it and ComfyUI dies (2026-11-30). The CPU does not mind, so the strides themselves are checked.
        model = small_2d()
        seen = []
        for module in model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
                module.register_forward_pre_hook(lambda m, args: seen.append((type(m).__name__, args[0])))
        odd = torch.randn(1, 1, 24, 4, 6).movedim(2, 1)
        self.assertNotEqual(odd.stride(), torch.empty(odd.shape).stride())
        for x in (odd, torch.randn(2, 24, 3, 4, 6)):
            with torch.inference_mode():
                seen.append(("output", model(x, target_size=(x.shape[2], 6, 9))))
        self.assertIn("Conv3d", {name for name, _ in seen})
        for name, tensor in seen:
            self.assertEqual(tensor.stride(), torch.empty(tensor.shape).stride(), name)

    def test_sharpness_is_heard_and_held_to_its_levels(self):
        x = torch.randn(1, 24, 2, 4, 4)
        model = small_2d()
        with torch.inference_mode():
            run = lambda s: model(x, target_size=(2, 6, 6), sharpness=s)
            self.assertFalse(torch.equal(run(1), run(5)))
            self.assertTrue(torch.equal(run(6), run(60)))
            self.assertTrue(torch.equal(run(1), run(0)))
            plain = small_2d(embed_width=up2.SCALE_WIDTH)
            self.assertTrue(torch.equal(plain(x, target_size=(2, 6, 6), sharpness=1),
                                        plain(x, target_size=(2, 6, 6), sharpness=6)))

    def test_lift_passes_sharpness_and_returns_the_exact_grid(self):
        up.MODEL_CACHE[NAME_2D] = model = small_2d()
        z = torch.randn(1, 24, 3, 4, 6, dtype=torch.float64)
        with patch.object(up.mm, "get_torch_device", return_value=torch.device("cpu")), \
                patch.object(up.mm, "soft_empty_cache"), patch.object(model, "forward", wraps=model.forward) as ran:
            out = up.learned_latent_lift(z, (5, 9), NAME_2D, 3)
            self.assertEqual(ran.call_args.kwargs["sharpness"], 3)
        self.assertEqual((out.shape, out.dtype), ((1, 24, 3, 5, 9), torch.float64))

    def test_other_layouts_are_refused_by_name(self):
        good = small_2d().state_dict()
        self.assertIsInstance(up._model_from_state_dict(dict(good)), up2.LatentResizer2D)
        for change, words in (({"resizer.in_blocks.0.se.fc.2.weight": torch.zeros(1)}, "not known"),
                              ({"resizer.embed.linear.0.weight": torch.zeros(16, 1)}, "older 2D release"),
                              ({"resizer.conv_in.weight": torch.zeros(32, 26, 3, 3)}, "24 input")):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                up._model_from_state_dict({**good, **change})
        for lost, words in (("resizer.norm_out.weight", "missing"), ("temporal_blocks.0.dwconv.weight", "temporal")):
            with self.subTest(lost=lost), self.assertRaisesRegex(ValueError, words):
                up._model_from_state_dict({k: v for k, v in good.items() if k != lost})
        with self.assertRaisesRegex(ValueError, "3D or 2D"):
            up._model_from_state_dict({"other.weight": torch.zeros(1)})


class TemporalPadTests(unittest.TestCase):
    """The chunk path's halos mirror the clip instead of repeating frame 0 (selflift-Avatar issue #5)."""

    def clip(self, frames):
        return torch.arange(frames, dtype=torch.float32).view(1, 1, frames, 1, 1).expand(1, 2, frames, 2, 2).clone()

    def test_head_is_mirrored_not_a_hold_of_frame_0(self):
        padded = up.temporal_pad(self.clip(72), 5)
        self.assertEqual(padded[0, 0, :7, 0, 0].tolist(), [5, 4, 3, 2, 1, 0, 1])
        self.assertEqual(padded[0, 0, -6:, 0, 0].tolist(), [71, 70, 69, 68, 67, 66])

    def test_frame_0_appears_once_in_the_head(self):
        head = up.temporal_pad(self.clip(72), 5)[0, 0, :10, 0, 0]
        self.assertEqual(int((head == 0).sum()), 1)

    def test_clip_shorter_than_the_overlap_falls_back_to_replicate(self):
        padded = up.temporal_pad(self.clip(4), 5)
        self.assertEqual(padded.shape[2], 14)
        self.assertEqual(padded[0, 0, :5, 0, 0].tolist(), [0, 0, 0, 0, 0])

    def test_no_overlap_is_unchanged(self):
        x = self.clip(10)
        self.assertTrue(torch.equal(up.temporal_pad(x, 0), x))

    def test_chunk_path_uses_the_mirror(self):
        calls = []
        real = up.temporal_pad

        def spy(x, overlap):
            calls.append((x.shape[2], overlap))
            return real(x, overlap)

        with patch.object(up, "temporal_pad", spy):
            model = small_model(in_blocks=1, out_blocks=1)
            with torch.no_grad():
                model(torch.randn(1, 24, 40, 2, 2), scale=2)
        self.assertTrue(calls and calls[0][0] == 40)


class PrecisionTests(unittest.TestCase):
    """The upscaler runs in its checkpoint's own precision on a GPU (2026-11-10)."""

    def test_file_dtype_is_kept_through_the_load(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                state = {k: v.to(dtype) for k, v in small_model().state_dict().items()}
                self.assertEqual(up._model_from_state_dict(state).file_dtype, dtype)

    def test_fp8_file_counts_as_fp16(self):
        state = {k: v.to(torch.float8_e4m3fn) for k, v in small_model().state_dict().items()}
        self.assertEqual(up._model_from_state_dict(state).file_dtype, torch.float16)

    def test_run_dtype(self):
        cuda = torch.device("cuda")
        self.assertEqual(up._run_dtype(torch.bfloat16, torch.device("cpu")), torch.float32)
        self.assertEqual(up._run_dtype(torch.float16, cuda), torch.float16)
        self.assertEqual(up._run_dtype(torch.float32, cuda), torch.float32)
        with patch.object(up.torch.cuda, "is_bf16_supported", return_value=True):
            self.assertEqual(up._run_dtype(torch.bfloat16, cuda), torch.bfloat16)
        with patch.object(up.torch.cuda, "is_bf16_supported", return_value=False):
            self.assertEqual(up._run_dtype(torch.bfloat16, cuda), torch.float16)


class TemporalWindowTests(unittest.TestCase):
    """Each chunk reads `overlap` frames of context on both sides of the frames it writes."""

    def test_every_window_has_context_on_both_sides(self):
        T, chunk, overlap = 72, 32, 5
        windows = list(up.temporal_windows(T, chunk, overlap))
        self.assertEqual([w[:2] for w in windows], [(0, 32), (32, 64), (64, 72)])
        for seg_start, seg_end, out_start, out_end, lo, hi in windows:
            # padded index p is clip frame p - overlap
            self.assertEqual(out_start - (lo - overlap), overlap)
            self.assertEqual((hi - overlap) - out_end, overlap)
        self.assertEqual(windows[-1][5], T + 2 * overlap)  # the tail reads its mirrored halo

    def test_written_frames_cover_the_clip(self):
        covered = set()
        for _, _, out_start, out_end, _, _ in up.temporal_windows(72, 32, 5):
            covered.update(range(out_start, out_end))
        self.assertEqual(covered, set(range(72)))

    def test_chunked_equals_one_pass_for_a_local_operator(self):
        """With an operator that sees one frame either side, chunking must give the same frames as one pass."""
        def local_seg(x, scale, size):
            kernel = torch.full((x.shape[1], 1, 3, 1, 1), 1.0 / 3, dtype=x.dtype)
            x = F.conv3d(x, kernel, padding=(1, 0, 0), groups=x.shape[1])
            return F.interpolate(x, size=size, mode="nearest")

        model = small_model(in_blocks=1, out_blocks=1)
        overlap = model.in_blocks[1].dwconv.weight.shape[2]
        x = torch.randn(1, 24, 72, 2, 2)
        with patch.object(model, "_forward_seg", side_effect=local_seg), torch.no_grad():
            chunked = model(x, scale=2, target_size=(72, 4, 4))
            whole = local_seg(up.temporal_pad(x, overlap), 1.0, (72 + 2 * overlap, 4, 4))[:, :, overlap:-overlap]
        torch.testing.assert_close(chunked, whole)


if __name__ == "__main__":
    unittest.main()
