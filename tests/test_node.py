import gc
import os
import re
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import FakeVAE, av_latent, empty_cond, sampler, tiny_h3_model  # noqa: E402

import torch  # noqa: E402

import comfy.model_management  # noqa: E402
import comfy.model_sampling  # noqa: E402
import comfy.samplers  # noqa: E402
import luna_drafts  # noqa: E402
import luna_render  # noqa: E402
import luna_sampler  # noqa: E402
from comfy_api.latest._io import WidgetInput  # noqa: E402
from luna_render import LunaH3Render  # noqa: E402
from luna_sampler import LunaH3Sampler  # noqa: E402

DMAD = "MiniMaxH3/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"

INPUT_ORDER = [
    "model", "positive", "negative", "vae", "latent_image",
    "lora_low", "strength_low", "shift_low", "audio_shift_low", "sampler_low", "cfg_low", "scheduler_low",
    "lora_high", "strength_high", "shift_high", "audio_shift_high", "sampler_high", "cfg_high", "scheduler_high",
    "total_steps", "transition", "highres_denoise", "noise_seed",
    "lowres_scale", "upscaler_model", "rho", "w_min", "w_max",
    "low_res_head", "sigmas_low", "sigmas_high", "high_res_model", "positive_low", "negative_low", "handover_sigma",
    "upscaler_sharpness", "keep_shape", "audio_from_pass_1", "memory_saving", "render",
]
# What pass 2 alone takes from a draft: asked for only when pass 1 runs.
LAZY = {"positive", "negative", "latent_image", "positive_low", "negative_low", "low_res_head"}
DMAD_8 = "MiniMaxH3/minimax_h3_DMAD_8step_full_lora_avg_rank_58_bf16.safetensors"


def streams(latent):
    return latent["samples"].unbind()


class NodeTests(unittest.TestCase):
    def schema(self):
        return LunaH3Sampler.define_schema()

    def test_the_simple_and_the_advanced_view_hold_every_field_once(self):
        text = (Path(__file__).resolve().parents[1] / "web" / "luna_sampler_fold.mjs").read_text(encoding="utf8")
        names = []
        for group in ("BASIC", "ADVANCED"):
            block = text[text.index(f"export const {group} = ["):]
            names += re.findall(r'"([a-z0-9_]+)"', block[:block.index("]")])
        fields = [item.id for item in self.schema().inputs if isinstance(item, WidgetInput)]
        self.assertEqual(sorted(names), sorted(fields + ["control_after_generate"]))

    def test_schema_names_order_defaults_and_tooltips(self):
        schema = self.schema()
        self.assertEqual(schema.node_id, "Luna-H3-Sampler")
        self.assertEqual(schema.display_name, "Luna-H3-Sampler")
        self.assertEqual(schema.category, "Luna-MinimaxH3")
        self.assertIn("one trajectory", schema.description)
        self.assertIn("finishes in pass 2", schema.description)
        self.assertIn("locked song", schema.description)
        self.assertIn("low_res_head", schema.description)

        self.assertEqual([item.id for item in schema.inputs], INPUT_ORDER)
        for item in schema.inputs:
            self.assertIsInstance(item.tooltip, str)
            self.assertTrue(item.tooltip.strip(), item.id)
        self.assertEqual([item.id for item in schema.outputs], ["latent", "low_res_latent"])
        for item in schema.outputs:
            self.assertTrue(item.tooltip.strip(), item.id)

        by_id = {item.id: item for item in schema.inputs}
        self.assertEqual(by_id["lora_low"].options[0], "none")
        self.assertEqual(by_id["lora_low"].default, "none")
        self.assertEqual(by_id["lora_high"].default, "none")
        self.assertEqual(by_id["strength_low"].default, 0.8)
        self.assertEqual((by_id["strength_low"].min, by_id["strength_low"].max), (0.0, 2.0))
        self.assertEqual(by_id["strength_high"].default, 0.8)
        self.assertEqual(by_id["shift_low"].default, 12.0)
        self.assertEqual(by_id["audio_shift_low"].default, 3.0)
        self.assertEqual(by_id["shift_high"].default, 12.0)
        self.assertEqual(by_id["audio_shift_high"].default, 3.0)
        self.assertEqual(by_id["cfg_low"].default, 1.0)
        self.assertEqual(by_id["cfg_high"].default, 1.0)
        for name in ("scheduler_low", "scheduler_high"):
            self.assertEqual(by_id[name].options, list(comfy.samplers.SCHEDULER_NAMES))
            self.assertEqual(by_id[name].default, "simple")
        self.assertEqual(by_id["total_steps"].default, 12)
        self.assertEqual((by_id["total_steps"].min, by_id["total_steps"].max), (1, 200))
        self.assertEqual(by_id["transition"].default, 8)
        self.assertEqual((by_id["transition"].min, by_id["transition"].max), (1, 199))
        self.assertEqual(by_id["highres_denoise"].default, 1.0)
        self.assertEqual((by_id["highres_denoise"].min, by_id["highres_denoise"].max), (0.01, 1.0))
        self.assertEqual(by_id["lowres_scale"].default, 0.5)
        self.assertEqual((by_id["lowres_scale"].min, by_id["lowres_scale"].max), (0.25, 1.0))
        self.assertEqual(by_id["rho"].default, 0.0)
        self.assertEqual(by_id["w_min"].default, 0.5)
        self.assertEqual(by_id["w_max"].default, 1.0)
        self.assertTrue(by_id["low_res_head"].optional)
        self.assertTrue(by_id["low_res_head"].lazy)
        self.assertTrue(by_id["sigmas_low"].optional)
        self.assertTrue(by_id["sigmas_high"].optional)
        self.assertFalse(by_id["sigmas_low"].lazy)
        self.assertTrue(by_id["high_res_model"].optional)
        self.assertFalse(by_id["high_res_model"].lazy)
        self.assertTrue(by_id["positive_low"].optional)
        self.assertTrue(by_id["negative_low"].optional)
        self.assertTrue(by_id["handover_sigma"].optional)
        self.assertEqual(by_id["handover_sigma"].default, 0.0)
        self.assertEqual((by_id["handover_sigma"].min, by_id["handover_sigma"].max), (0.0, 0.95))
        self.assertIn("handover_sigma", schema.description)
        self.assertTrue(by_id["upscaler_sharpness"].optional)
        self.assertEqual(by_id["upscaler_sharpness"].default, 1)
        self.assertEqual((by_id["upscaler_sharpness"].min, by_id["upscaler_sharpness"].max), (1, 6))
        self.assertTrue(by_id["keep_shape"].optional)
        self.assertIs(by_id["keep_shape"].default, True)
        self.assertTrue(by_id["audio_from_pass_1"].optional)
        self.assertIs(by_id["audio_from_pass_1"].default, False)
        self.assertTrue(by_id["memory_saving"].optional)
        self.assertIs(by_id["memory_saving"].default, True)
        self.assertIn("pass 1", by_id["memory_saving"].tooltip)
        self.assertIn("pass 2", by_id["memory_saving"].tooltip)
        self.assertTrue(by_id["render"].optional)
        self.assertEqual(by_id["render"].get_io_type(), "LUNA_H3_RENDER")
        self.assertEqual({item.id for item in schema.inputs if getattr(item, "lazy", None)}, LAZY)

    def test_low_res_head_is_lazy_only_when_connected(self):
        self.assertEqual(LunaH3Sampler.check_lazy_status(low_res_head=None), ["low_res_head"])
        self.assertEqual(LunaH3Sampler.check_lazy_status(), [])
        self.assertEqual(LunaH3Sampler.check_lazy_status(low_res_head={"samples": None}), [])

    def test_upscaler_widget_default_with_and_without_model(self):
        name = "minimax_h3_latent_upscaler_3d_fp16.safetensors"
        for names, expected in ((["none"], "none"), (["none", name], name)):
            with self.subTest(names=names), patch("luna_sampler.list_upscaler_models", return_value=names):
                widget = next(item for item in self.schema().inputs if item.id == "upscaler_model")
                self.assertEqual(widget.options, names)
                self.assertEqual(widget.default, expected)
                self.assertTrue(widget.tooltip)

    def test_upscaler_none_passes_none_and_name_passes_callable(self):
        name = "minimax_h3_latent_upscaler_3d_fp16.safetensors"
        seen = []
        z = torch.zeros(1, 24, 2, 2, 2)

        def sample(*args, **kwargs):
            lifter = kwargs["latent_lifter"]
            seen.append(lifter)
            if lifter is not None:
                self.assertIs(lifter(z, (4, 4)), z)
            return args[4], args[4]

        with patch("luna_sampler.two_pass_sample", sample), \
                patch("luna_sampler.learned_latent_lift", return_value=z) as learned:
            plain = LunaH3Sampler.execute(**self.kwargs(upscaler_model="none"))
            learned.assert_not_called()
            selected = LunaH3Sampler.execute(**self.kwargs(upscaler_model=name))
            learned.assert_called_once_with(z, (4, 4), name, 1)
        self.assertIsNone(seen[0])
        self.assertTrue(callable(seen[1]))
        self.assertIn("upscaler: none (nearest)", plain.ui.as_dict()["text"][0])
        self.assertIn("upscaler: " + name, selected.ui.as_dict()["text"][0])

    def test_upscaler_sharpness_reaches_the_lift_and_the_readout(self):
        name = "renamed.safetensors"
        z = torch.zeros(1, 24, 2, 2, 2)

        def sample(*args, **kwargs):
            kwargs["latent_lifter"](z, (4, 4))
            return args[4], args[4]

        with patch("luna_sampler.two_pass_sample", sample), \
                patch("luna_sampler.model_kind", return_value="2d"), \
                patch("luna_sampler.learned_latent_lift", return_value=z) as learned:
            text = LunaH3Sampler.execute(**self.kwargs(upscaler_model=name, upscaler_sharpness=4)).ui.as_dict()["text"][0]
            learned.assert_called_once_with(z, (4, 4), name, 4)
            self.assertIn(f"upscaler: {name}, sharpness 4", text)
            args = self.kwargs(upscaler_model=name)
            args.pop("upscaler_sharpness", None)  # an API prompt saved before the widget
            self.assertIn("sharpness 1", LunaH3Sampler.execute(**args).ui.as_dict()["text"][0])

    def test_default_upscaler_is_a_3d_file_when_there_is_one(self):
        three = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
        two = "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
        for names, expected in ((["none", three, two], three), (["none", two], two)):
            with self.subTest(names=names), patch("luna_sampler.list_upscaler_models", return_value=names):
                widget = next(item for item in self.schema().inputs if item.id == "upscaler_model")
                self.assertEqual(widget.default, expected)

    def test_keep_shape_is_on_in_a_fresh_node_and_off_in_a_call_without_it(self):
        seen = []

        def sample(*args, **kwargs):
            seen.append(kwargs["keep_shape"])
            return args[4], args[4]

        with patch("luna_sampler.two_pass_sample", sample):
            args = self.kwargs()
            args.pop("keep_shape", None)  # an API prompt saved before the widget, Luna-Director-Suite's Builder
            LunaH3Sampler.execute(**args)
            LunaH3Sampler.execute(**self.kwargs(keep_shape=True))
        self.assertEqual(seen, [False, True])

    def test_memory_saving_is_off_in_a_call_without_it_and_patches_both_passes_when_on(self):
        seen = []

        def patched(model):
            return any(key.startswith("diffusion_model.blocks.") and key.endswith(".forward") and ".mlp." not in key
                       for key in model.object_patches)

        def sample(*args, **kwargs):
            seen.append((patched(args[0]), patched(kwargs["high_res_model"])))
            return args[4], args[4]

        with patch("luna_sampler.two_pass_sample", sample):
            args = self.kwargs()
            args.pop("memory_saving", None)  # an API prompt saved before the switch, Luna-Director-Suite's Builder
            off = LunaH3Sampler.execute(**args).ui.as_dict()["text"][0]
            on = LunaH3Sampler.execute(**self.kwargs(memory_saving=True)).ui.as_dict()["text"][0]
        self.assertEqual(seen, [(False, False), (True, True)])
        self.assertIn("memory saving: off", off)
        self.assertNotIn("sol-attn: none", off)
        self.assertIn("memory saving: on", on)
        self.assertIn("sol-attn: none on the model", on)

    def test_peak_memory_reaches_the_readout(self):
        def sample(*args, **kwargs):
            kwargs["memory_log"].update(pass_1=11.24, lift=3.21, pass_2=12.5)
            return args[4], args[4]

        with patch("luna_sampler.two_pass_sample", sample):
            text = LunaH3Sampler.execute(**self.kwargs(memory_saving=True)).ui.as_dict()["text"][0]
        self.assertIn("peak GPU memory: pass 1 11.2 GB, lift 3.2 GB, pass 2 12.5 GB", text)

    def test_audio_from_pass_1_is_off_unless_asked_and_named_in_the_readout(self):
        seen = []

        def sample(*args, **kwargs):
            seen.append(kwargs["audio_from_pass_1"])
            return args[4], args[4]

        with patch("luna_sampler.two_pass_sample", sample):
            args = self.kwargs()
            args.pop("audio_from_pass_1", None)  # an API prompt saved before the switch
            plain = LunaH3Sampler.execute(**args).ui.as_dict()["text"][0]
            kept = LunaH3Sampler.execute(**self.kwargs(audio_from_pass_1=True)).ui.as_dict()["text"][0]
        self.assertEqual(seen, [False, True])
        self.assertIn("sound: both passes", plain)
        self.assertIn("sound: pass 1, kept", kept)

    def test_readout_names_pass_1_size(self):
        text = LunaH3Sampler.execute(**self.kwargs()).ui.as_dict()["text"][0]
        self.assertRegex(text, r"pass 1 size \d+x\d+, final \d+x\d+, stretch [+-]\d+\.\d %")

    def test_causal_grid_checked_before_sampling_and_audio_preserved(self):
        import luna_upscaler as up
        import luna_upscaler_2d as up2
        model = up2.CausalResizer(channels=32, in_blocks=2, out_blocks=2).eval()
        source = av_latent(audio_mask=torch.zeros(1, 1, 2, 8))
        with patch.dict(up.MODEL_CACHE, {"custom": model}):
            with patch("luna_two_pass._pass_1") as first, self.assertRaisesRegex(ValueError, "exactly 2"):
                LunaH3Sampler.execute(**self.kwargs(upscaler_model="custom", lowres_scale=1.0))
            first.assert_not_called()
            result = LunaH3Sampler.execute(**self.kwargs(upscaler_model="custom", latent_image=source))
            video, audio = streams(result[0])
            self.assertTrue(torch.isfinite(video).all())
            self.assertTrue(torch.equal(audio, streams(source)[1]))

    def test_learned_upscaler_runs_between_real_cpu_passes(self):
        import luna_upscaler

        name = "minimax_h3_latent_upscaler_3d_fp16.safetensors"
        upscaler = luna_upscaler.LatentResizer3D(
            channels=32, in_blocks=1, out_blocks=1, temporal_kernel=3).eval().requires_grad_(False)
        source = av_latent(audio_mask=torch.zeros(1, 1, 2, 8))
        with patch.dict(luna_upscaler.MODEL_CACHE, {name: upscaler}, clear=True), \
                patch("luna_sampler.learned_latent_lift", wraps=luna_upscaler.learned_latent_lift) as learned:
            result = LunaH3Sampler.execute(**self.kwargs(latent_image=source, upscaler_model=name))
        learned.assert_called_once()
        self.assertEqual(learned.call_args.args[1:], ((4, 4), name, 1))
        video, audio = streams(result[0])
        low_video, low_audio = streams(result[1])
        self.assertEqual(video.shape, streams(source)[0].shape)
        self.assertEqual(low_video.shape[-2:], (2, 2))
        self.assertTrue(torch.isfinite(video).all())
        self.assertTrue(torch.equal(audio, streams(source)[1]))
        self.assertTrue(torch.equal(low_audio, audio))

    def kwargs(self, model=None, **overrides):
        args = dict(
            model=model if model is not None else tiny_h3_model(),
            positive=empty_cond(),
            negative=empty_cond(),
            vae=FakeVAE(),
            latent_image=av_latent(),
            lora_low="none",
            strength_low=0.8,
            shift_low=12.0,
            audio_shift_low=3.0,
            sampler_low=sampler("euler"),
            cfg_low=1.0,
            lora_high="none",
            strength_high=0.8,
            shift_high=12.0,
            audio_shift_high=3.0,
            sampler_high=sampler("euler"),
            cfg_high=1.0,
            scheduler_low="simple",
            scheduler_high="simple",
            total_steps=4,
            transition=2,
            highres_denoise=1.0,
            noise_seed=0,
            lowres_scale=0.5,
            rho=0.0,
            w_min=0.5,
            w_max=1.0,
            handover_sigma=0.0,  # the step split; the hand-over tests set it
        )
        args.update(overrides)
        return args

    def test_execute_returns_two_latents_and_readout(self):
        model = tiny_h3_model()
        source = av_latent()
        with patch("luna_sampler.comfy.utils.load_torch_file") as load_file, \
                patch("luna_sampler.comfy.sd.load_lora_for_models") as load_lora:
            result = LunaH3Sampler.execute(**self.kwargs(model=model, latent_image=source, shift_high=5.0, audio_shift_high=2.0))
        load_file.assert_not_called()
        load_lora.assert_not_called()
        self.assertEqual(streams(result[0])[0].shape, streams(source)[0].shape)
        self.assertEqual(streams(result[0])[1].shape, streams(source)[1].shape)
        self.assertEqual(tuple(streams(result[1])[0].shape[-2:]), (2, 2))
        self.assertTrue(torch.isfinite(streams(result[0])[0]).all())
        self.assertTrue(torch.isfinite(streams(result[0])[1]).all())
        text = result.ui.as_dict()["text"][0]
        self.assertIn("pass 1: steps 1-2 (low) / pass 2: steps 3-4 (high)", text)
        self.assertIn("pass 1: none × 0.80, simple, shift 12.0 / 3.0, sigmas", text)
        self.assertIn("pass 2: none × 0.80, simple, shift 5.0 / 2.0, sigmas", text)
        self.assertIn("hand-over sigma", text)
        self.assertNotIn("no recipe", text)
        self.assertEqual(model.get_model_object("model_sampling").shift, 12.0)
        self.assertEqual(model.get_model_object("model_sampling").audio_shift, 3.0)

    def test_per_arm_shift_lands_on_that_arm(self):
        seen = {}
        real = luna_sampler.two_pass_sample

        def spy(*args, **kwargs):
            seen["low"] = args[0]
            seen["high"] = kwargs["high_res_model"]
            seen["denoise"] = kwargs["highres_denoise"]
            return real(*args, **kwargs)

        with patch("luna_sampler.two_pass_sample", spy):
            LunaH3Sampler.execute(**self.kwargs(shift_low=7.0, audio_shift_low=4.0, shift_high=5.0, audio_shift_high=2.0))

        for arm, shift, audio in ((seen["low"], 7.0, 4.0), (seen["high"], 5.0, 2.0)):
            sampling = arm.get_model_object("model_sampling")
            self.assertIsInstance(sampling, comfy.model_sampling.CONST)
            self.assertEqual(sampling.shift, shift)
            self.assertEqual(sampling.audio_shift, audio)
            options = arm.model_options["transformer_options"]
            self.assertEqual(options["minimax_h3_sigma_shift_video"], shift)
            self.assertEqual(options["minimax_h3_sigma_shift_audio"], audio)
        self.assertIsNone(seen["denoise"])
        self.assertIsNot(seen["low"], seen["high"])

    def test_each_pass_takes_its_sigmas_from_its_own_scheduler(self):
        seen = {}
        real = luna_sampler.two_pass_sample

        def spy(*args, **kwargs):
            seen["low_model"], seen["high_model"] = args[0], kwargs["high_res_model"]
            seen["scheduler_high"] = kwargs["scheduler_high"]
            return real(*args, **kwargs)

        with patch("luna_sampler.two_pass_sample", spy):
            result = LunaH3Sampler.execute(**self.kwargs(
                scheduler_low="linear_quadratic", scheduler_high="beta", total_steps=8, transition=5))
        text = result.ui.as_dict()["text"][0]
        self.assertEqual(seen["scheduler_high"], "beta")
        expected_low = luna_sampler.arm_sigmas(seen["low_model"], "linear_quadratic", 8, 5, low=True)
        expected_high = luna_sampler.arm_sigmas(seen["high_model"], "beta", 8, 5, low=False)
        self.assertIn("pass 1: none × 0.80, linear_quadratic, shift", text)
        self.assertIn("pass 2: none × 0.80, beta, shift", text)
        self.assertIn("sigmas " + luna_sampler._sigma_text(expected_low), text)
        self.assertIn("sigmas " + luna_sampler._sigma_text(expected_high), text)
        simple_high = luna_sampler.arm_sigmas(seen["high_model"], "simple", 8, 5, low=False)
        self.assertFalse(torch.equal(expected_high, simple_high))

    def test_recipe_scheduler_is_checked_per_pass(self):
        with patch("luna_sampler.check_values", return_value=([], [])) as check, \
                patch("luna_sampler.two_pass_sample", lambda *a, **k: (a[4], a[4])):
            LunaH3Sampler.execute(**self.kwargs(scheduler_low="linear_quadratic", scheduler_high="beta"))
        passes = check.call_args.args[0]["passes"]
        self.assertEqual([arm["scheduler"] for arm in passes], ["linear_quadratic", "beta"])
        self.assertNotIn("scheduler", check.call_args.args[0])

    def test_high_res_model_builds_pass_2_and_empty_uses_model(self):
        real = luna_sampler.two_pass_sample

        def run(**overrides):
            seen = {}

            def spy(*args, **kwargs):
                seen["low"] = args[0]
                seen["high"] = kwargs["high_res_model"]
                return real(*args, **kwargs)

            with patch("luna_sampler.two_pass_sample", spy):
                result = LunaH3Sampler.execute(**self.kwargs(**overrides))
            return seen, result.ui.as_dict()["text"][0]

        base, second = tiny_h3_model(), tiny_h3_model()
        seen, text = run(model=base, high_res_model=second, shift_high=5.0, audio_shift_high=2.0)
        self.assertTrue(seen["low"].is_clone(base))
        self.assertTrue(seen["high"].is_clone(second))
        self.assertFalse(seen["high"].is_clone(base))
        sampling = seen["high"].get_model_object("model_sampling")
        self.assertEqual((sampling.shift, sampling.audio_shift), (5.0, 2.0))
        self.assertIn("pass 2 model: high_res_model", text)
        self.assertEqual(second.get_model_object("model_sampling").shift, 12.0)

        seen, text = run(model=base)
        self.assertTrue(seen["high"].is_clone(base))
        self.assertIn("pass 2 model: model", text)

    def test_named_lora_loads_and_none_does_not(self):
        calls = []

        def fake_load(path, safe_load=True):
            calls.append(("file", path, safe_load))
            return {"lora": True}

        def fake_apply(model, clip, lora, strength, strength_clip):
            calls.append(("apply", clip, strength, strength_clip))
            return model, None

        def fake_sample(*args, **kwargs):
            return args[4], args[4]

        with patch("luna_sampler.folder_paths.get_full_path_or_raise", return_value="D:/fake/lora.safetensors"), \
                patch("luna_sampler.comfy.utils.load_torch_file", fake_load), \
                patch("luna_sampler.comfy.sd.load_lora_for_models", fake_apply), \
                patch("luna_sampler.two_pass_sample", fake_sample):
            result = LunaH3Sampler.execute(**self.kwargs(
                lora_low="none", lora_high=DMAD, total_steps=12, transition=8,
                sampler_high=sampler("er_sde"), audio_shift_high=2.0))
            warned = LunaH3Sampler.execute(**self.kwargs(
                lora_low="none", lora_high=DMAD, total_steps=12, transition=8, sampler_high=sampler("er_sde")))
        self.assertEqual(calls, [
            ("file", "D:/fake/lora.safetensors", True), ("apply", None, 0.8, 0),
            ("file", "D:/fake/lora.safetensors", True), ("apply", None, 0.8, 0),
        ])
        self.assertNotIn("no recipe", result.ui.as_dict()["text"][0])
        self.assertIn(f"pass 2 {DMAD} recipe: audio_shift 2.0, set 3.0", warned.ui.as_dict()["text"][0])

    def test_highres_denoise_one_is_none_and_overrides_pass_through(self):
        seen = {}

        def fake_sample(*args, **kwargs):
            seen["denoise"] = kwargs["highres_denoise"]
            seen["sigmas_low"] = kwargs["sigmas_low"]
            seen["sigmas_high"] = kwargs["sigmas_high"]
            return args[4], args[4]

        custom = torch.tensor([1.0, 0.5, 0.0])
        with patch("luna_sampler.two_pass_sample", fake_sample):
            LunaH3Sampler.execute(**self.kwargs(highres_denoise=1.0, sigmas_low=custom, sigmas_high=custom))
        self.assertIsNone(seen["denoise"])
        self.assertTrue(torch.equal(seen["sigmas_low"], custom))
        self.assertTrue(torch.equal(seen["sigmas_high"], custom))

        with patch("luna_sampler.two_pass_sample", fake_sample):
            text = LunaH3Sampler.execute(**self.kwargs(highres_denoise=0.5)).ui.as_dict()["text"][0]
        self.assertEqual(seen["denoise"], 0.5)
        self.assertIn("highres_denoise 0.50", text)

    def test_handover_sigma_splits_both_passes_at_that_noise_level(self):
        seen = {}
        real = luna_sampler.two_pass_sample

        def spy(*args, **kwargs):
            seen["low_model"], seen["high_model"] = args[0], kwargs["high_res_model"]
            seen["handover"] = kwargs["handover_sigma"]
            return real(*args, **kwargs)

        with patch("luna_sampler.two_pass_sample", spy):
            text = LunaH3Sampler.execute(**self.kwargs(
                scheduler_low="linear_quadratic", scheduler_high="linear_quadratic", total_steps=12, transition=9,
                handover_sigma=0.6, highres_denoise=0.5)).ui.as_dict()["text"][0]
        self.assertEqual(seen["handover"], 0.6)
        low = luna_sampler.arm_sigmas(seen["low_model"], "linear_quadratic", 12, 9, low=True, handover=0.6)
        high = luna_sampler.arm_sigmas(seen["high_model"], "linear_quadratic", 12, 9, low=False, handover=0.6)
        self.assertEqual((low.numel(), high.numel()), (10, 4))
        self.assertIn("sigmas " + luna_sampler._sigma_text(low), text)
        self.assertIn("sigmas " + luna_sampler._sigma_text(high), text)
        self.assertIn("handover_sigma 0.60 (highres_denoise ignored)", text)
        self.assertIn("hand-over sigma 0.6000 -> 0.6000", text)
        self.assertIn(f"pass 1 last estimate from sigma {float(low[-2]):.4f}", text)

    def test_handover_sigma_not_named_when_both_lists_are_wired(self):
        custom = torch.tensor([1.0, 0.5, 0.0])
        with patch("luna_sampler.two_pass_sample", lambda *a, **k: (a[4], a[4])):
            text = LunaH3Sampler.execute(**self.kwargs(handover_sigma=0.6, sigmas_low=torch.tensor([1.0, 0.5]),
                                                       sigmas_high=torch.tensor([0.5, 0.0]))).ui.as_dict()["text"][0]
        self.assertNotIn("handover_sigma", text)
        self.assertIn("hand-over sigma 0.5000 -> 0.5000", text)

    def test_handover_sigma_default_and_zero(self):
        seen = {}

        def fake_sample(*args, **kwargs):
            seen["handover"] = kwargs["handover_sigma"]
            return args[4], args[4]

        args = self.kwargs()
        del args["handover_sigma"]  # an API prompt saved before the widget
        with patch("luna_sampler.two_pass_sample", fake_sample):
            LunaH3Sampler.execute(**args)
        self.assertIsNone(seen["handover"])  # default 0: the step split
        with patch("luna_sampler.two_pass_sample", fake_sample):
            LunaH3Sampler.execute(**self.kwargs(handover_sigma=0.0))
        self.assertIsNone(seen["handover"])

    def test_impossible_transition_raises(self):
        with patch("luna_sampler.two_pass_sample") as sample:
            with self.assertRaisesRegex(ValueError, "transition 4 is not in \\[1, 3\\]"):
                LunaH3Sampler.execute(**self.kwargs(total_steps=4, transition=4))
            with self.assertRaisesRegex(ValueError, "pass 1 strength 2.5 is outside \\[0, 2\\]"):
                LunaH3Sampler.execute(**self.kwargs(strength_low=2.5))
        sample.assert_not_called()

    def test_cancelled_arm_hands_its_loaded_entry_back_to_the_input_model(self):
        """A cancelled run frees the arm's clones in one collection; ComfyUI's entry must not be orphaned."""
        base = tiny_h3_model()
        gc.collect()
        gc.disable()
        try:
            arm = luna_sampler._arm_model(base, "none", 0.0, 12.0, 3.0, {})
            entry = comfy.model_management.LoadedModel(arm)
            entry.real_model = weakref.ref(base.model)
            run = {"arm": arm}
            run["self"] = run  # the reference cycle a dead run leaves behind
            del arm, run
        finally:
            gc.enable()
        gc.collect()
        self.assertFalse(entry.is_dead())
        self.assertIs(entry.model, base)


class RenderTests(unittest.TestCase):
    """Luna-H3-Render and the sampler's Draft and Finalize (plans/2026-12-20-draft-finalize-plan.md)."""

    kwargs = NodeTests.kwargs

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("LUNA_TEST_TEMP"))
        self.addCleanup(self.temp.cleanup)
        patcher = patch.object(luna_drafts, "_output_dir", lambda: self.temp.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def render(self, mode, draft="newest", strength=0.5, prompt_text="She waits."):
        out = LunaH3Render.execute(mode=mode, draft=draft, finalize_strength=strength, prompt_text=prompt_text)
        return out[0]

    def run_node(self, mode=None, **overrides):
        draft = overrides.pop("draft", "newest")
        if mode is not None:
            overrides["render"] = self.render(mode, draft)
        return LunaH3Sampler.execute(**self.kwargs(**overrides))

    def text(self, result):
        return result.ui.as_dict()["text"][0]

    def test_the_render_node_names_its_sockets(self):
        schema = LunaH3Render.define_schema()
        self.assertEqual((schema.node_id, schema.display_name, schema.category),
                         ("Luna-H3-Render", "Luna-H3-Render", "Luna-MinimaxH3"))
        self.assertEqual([item.id for item in schema.inputs], ["mode", "draft", "finalize_strength", "prompt_text"])
        self.assertEqual([(item.id, item.get_io_type()) for item in schema.outputs],
                         [("render", "LUNA_H3_RENDER"), ("prompt_text", "STRING")])
        by_id = {item.id: item for item in schema.inputs}
        self.assertEqual((by_id["mode"].options, by_id["mode"].default), (["full", "draft", "finalize"], "full"))
        self.assertEqual(by_id["draft"].default, "newest")
        strength = by_id["finalize_strength"]
        self.assertEqual((strength.default, strength.min, strength.max, strength.step), (0.3, 0.05, 1.0, 0.05))
        self.assertTrue(by_id["prompt_text"].optional and by_id["prompt_text"].lazy and by_id["prompt_text"].force_input)
        for item in schema.inputs + schema.outputs:
            self.assertTrue(item.tooltip and item.tooltip.strip(), item.id)

    def test_full_render_wired_is_the_same_as_not_wired(self):
        plain, full = self.run_node(), self.run_node("full")
        for a, b in zip(streams(plain[0]) + streams(plain[1]), streams(full[0]) + streams(full[1])):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(self.text(plain), self.text(full))
        self.assertEqual(luna_drafts.list_drafts(), [])

    def test_draft_then_finalize_on_the_real_cpu_model(self):
        draft = self.run_node("draft", noise_seed=7)
        self.assertEqual(tuple(streams(draft[0])[0].shape), (1, 24, 2, 2, 2))
        for a, b in zip(streams(draft[0]), streams(draft[1])):
            self.assertTrue(torch.equal(a, b))
        item = luna_drafts.list_drafts()[0]
        self.assertEqual({k: item[k] for k in ("frames", "width", "height", "final_width", "final_height", "seed", "prompt_text")},
                         {"frames": 5, "width": 32, "height": 32, "final_width": 64, "final_height": 64, "seed": 7,
                          "prompt_text": "She waits."})
        self.assertIn(f"DRAFT {item['id']} saved", self.text(draft))
        self.assertIn("pass 1 size 32x32, final 64x64", self.text(draft))

        nothing = dict(positive=None, negative=None, latent_image=None)     # ComfyUI hands None for what was not asked
        final = self.run_node("finalize", noise_seed=99, **nothing)
        self.assertEqual(tuple(streams(final[0])[0].shape), (1, 24, 2, 4, 4))
        self.assertTrue(torch.equal(streams(final[0])[1], streams(draft[0])[1]))
        for a, b in zip(streams(final[1]), streams(draft[0])):
            self.assertTrue(torch.equal(a, b))
        self.assertIn(f"FINAL of draft {item['id']}: its prompt, pictures, seed 7, size and sound", self.text(final))
        self.assertIn("finalize_strength 0.50", self.text(final))

    def test_a_draft_says_what_made_it(self):
        """The list on Luna-H3-Render tells drafts apart by pass 1's sampler and LoRA."""
        self.run_node("draft", sampler_low=sampler("lcm"), sampler_high=sampler("euler"))
        with patch("luna_sampler.folder_paths.get_full_path_or_raise", return_value="x"), \
                patch("luna_sampler.comfy.utils.load_torch_file", return_value={}), \
                patch("luna_sampler.comfy.sd.load_lora_for_models", side_effect=lambda model, *_: (model, None)):
            self.run_node("draft", lora_low="H3/pika.safetensors", strength_low=1.0)
            self.run_node("draft", lora_low="H3/pika.safetensors", strength_low=0.0)
        found = [(item["sampler"], item["lora"]) for item in reversed(luna_drafts.list_drafts())]
        self.assertEqual(found, [("lcm", ""), ("euler", "H3/pika.safetensors"), ("euler", "")])

    def test_a_draft_holds_pass_1s_settings(self):
        self.run_node("draft", sampler_low=sampler("lcm"), strength_low=0.0, shift_low=9.0)
        self.assertEqual(luna_drafts.list_drafts()[0]["pass_1"],
                         {"lora": "none", "strength": 0.0, "shift": 9.0, "audio_shift": 3.0, "sampler": "lcm", "cfg": 1.0,
                          "scheduler": "simple", "steps": 2, "lowres_scale": 0.5})

    def test_a_draft_and_its_final_are_one_run_at_the_same_steps(self):
        """Over the disk, through the node: what two_pass_sample gives with a finished pass 1 and the same pass 2."""
        self.run_node("draft", noise_seed=7)
        final = self.run_node("finalize", positive=None, negative=None, latent_image=None)
        high = luna_sampler.finalize_sigmas(luna_sampler._apply_shift(tiny_h3_model(), 12.0, 3.0), "simple", 2, 0.5)
        low = luna_sampler.draft_sigmas(luna_sampler._apply_shift(tiny_h3_model(), 12.0, 3.0), "simple", 2)
        low[-1] = 1e-9      # the one run refuses a pass 1 that ends at 0
        whole = LunaH3Sampler.execute(**self.kwargs(noise_seed=7, sigmas_low=low, sigmas_high=high, audio_from_pass_1=True))
        for a, b in zip(streams(final[0]), streams(whole[0])):
            self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_finalize_asks_for_no_prompt_pictures_or_latent(self):
        asked = dict.fromkeys(LAZY)
        clip = dict.fromkeys(LAZY - {"low_res_head"})
        self.assertEqual(LunaH3Sampler.check_lazy_status(render={"mode": "finalize"}, **clip), [])
        self.assertEqual(set(LunaH3Sampler.check_lazy_status(render={"mode": "draft"}, **clip)), set(clip))
        self.assertEqual(set(LunaH3Sampler.check_lazy_status(render={"mode": "full"}, **asked)), LAZY)
        self.assertEqual(set(LunaH3Sampler.check_lazy_status(**asked)), LAZY)
        self.assertEqual(LunaH3Sampler.check_lazy_status(**{**asked, **dict.fromkeys(LAZY, 1)}), [])

    def test_finalize_uses_the_drafts_prompt_and_seed_not_the_canvas(self):
        mine, other = empty_cond(), empty_cond()
        mine[0][0] = mine[0][0] + 1.0
        self.run_node("draft", positive=mine, noise_seed=7)
        with patch("luna_sampler.finalize_pass", side_effect=luna_sampler.finalize_pass) as ran:
            self.run_node("finalize", positive=other, noise_seed=99, latent_image=av_latent(h=8, w=8))
        args = ran.call_args.args
        self.assertTrue(torch.equal(args[1][0][0], mine[0][0]))
        self.assertEqual(tuple(args[4]["samples"].unbind()[0].shape[-2:]), (4, 4))
        self.assertEqual(args[8], 7)

    def test_pass_2_comes_from_the_canvas(self):
        self.run_node("draft")
        model, high = tiny_h3_model(), tiny_h3_model(seed=5)
        with patch("luna_sampler.finalize_pass", side_effect=luna_sampler.finalize_pass) as ran:
            self.run_node("finalize", model=model, high_res_model=high, shift_high=5.0, audio_shift_high=2.0, total_steps=5)
        used, sigmas = ran.call_args.args[0], ran.call_args.args[7]
        self.assertIs(used.model, high.model)
        self.assertEqual(used.get_model_object("model_sampling").shift, 5.0)
        self.assertEqual(len(sigmas), 4)        # total_steps 5 - transition 2 = 3 steps

    def test_a_draft_that_cannot_be_saved_still_comes_out_with_a_warning(self):
        with patch.object(luna_drafts, "save_draft", side_effect=OSError("no space left on device")):
            draft = self.run_node("draft")
        self.assertEqual(tuple(streams(draft[0])[0].shape), (1, 24, 2, 2, 2))
        self.assertIn("DRAFT not saved (no space left on device). The video is whole, but Finalize cannot use it.",
                      self.text(draft))

    def test_a_prompt_a_draft_cannot_hold_stops_before_sampling(self):
        cond = empty_cond()
        cond[0][1]["hooks"] = object()
        with patch("luna_sampler.draft_pass") as ran, self.assertRaisesRegex(ValueError, "a draft cannot hold"):
            self.run_node("draft", positive=cond)
        ran.assert_not_called()

    def test_a_chain_is_refused_in_draft(self):
        with patch("luna_sampler.draft_pass") as ran, self.assertRaisesRegex(ValueError, "one clip.*press Full render"):
            self.run_node("draft", low_res_head=av_latent())
        ran.assert_not_called()

    def test_a_chain_is_refused_on_its_first_clip_too(self):
        """Luna-H3-ChainContinue gives no low_res_head on clip 1: the wire alone has to count, before anything runs."""
        for mode in ("draft", "finalize"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "one clip.*press Full render"):
                LunaH3Sampler.check_lazy_status(render={"mode": mode}, positive=None, low_res_head=None)

    def test_draft_runs_again_after_a_save_that_failed(self):
        """ComfyUI hands out the last result when nothing changed: then the take could never be kept."""
        ask = dict(mode="draft", draft="newest", finalize_strength=0.3)
        self.run_node("draft")
        before = LunaH3Render.fingerprint_inputs(**ask)
        self.assertEqual(before, LunaH3Render.fingerprint_inputs(**ask))
        with patch("safetensors.torch.save_file", side_effect=OSError("no space left on device")):
            self.assertIn("DRAFT not saved", self.text(self.run_node("draft")))
        self.assertNotEqual(before, LunaH3Render.fingerprint_inputs(**ask))
        self.assertEqual(LunaH3Render.fingerprint_inputs(**{**ask, "mode": "full"}), "")

    def test_wired_steps_it_does_not_use_are_named(self):
        steps = torch.tensor([1.0, 0.6, 0.3])
        draft = self.text(self.run_node("draft", sigmas_low=steps))
        self.assertIn("not used here: sigmas_low", draft)
        final = self.text(self.run_node("finalize", sigmas_high=steps, highres_denoise=0.5))
        self.assertIn("not used here: sigmas_high, highres_denoise", final)
        self.assertNotIn("not used here", self.text(self.run_node("draft", handover_sigma=0.923)))

    def test_each_run_prepares_only_the_model_it_uses(self):
        with patch("luna_sampler._arm_model", side_effect=luna_sampler._arm_model) as armed:
            self.run_node("draft", shift_low=9.0, shift_high=5.0)
            self.run_node("finalize", shift_low=9.0, shift_high=5.0)
        self.assertEqual([call.args[3] for call in armed.call_args_list], [9.0, 5.0])

    def test_a_draft_uses_the_loras_own_points(self):
        with patch("luna_sampler._load_lora", side_effect=lambda model, *_: model), \
                patch("luna_sampler.draft_pass", side_effect=luna_sampler.draft_pass) as ran:
            own = self.text(self.run_node("draft", lora_low=DMAD_8, strength_low=1.0, audio_shift_low=2.0))
            plain = self.text(self.run_node("draft"))
        sigmas = [round(float(v), 4) for v in ran.call_args_list[0].args[5]]
        self.assertEqual(sigmas, [1.0, 0.9882, 0.973, 0.9524, 0.9231, 0.878, 0.8, 0.6316, 0.0])
        self.assertIn("8 steps, the LoRA's own", own)
        self.assertIn("2 steps", plain)
        self.assertEqual(len(ran.call_args_list[1].args[5]), 3)

    def test_render_node_resolves_newest_and_changes_with_it(self):
        ask = dict(mode="finalize", draft="newest", finalize_strength=0.3)
        self.run_node("draft", noise_seed=1)
        first = LunaH3Render.fingerprint_inputs(**ask)
        self.assertEqual(first, LunaH3Render.fingerprint_inputs(**ask))
        self.assertEqual(self.render("finalize")["draft"], first)
        self.run_node("draft", noise_seed=2)
        second = LunaH3Render.fingerprint_inputs(**ask)
        self.assertNotEqual(first, second)
        self.assertEqual(self.render("finalize", first)["draft"], first)
        self.assertEqual(self.render("full")["draft"], "")

    def test_finalize_without_a_draft_says_so(self):
        LunaH3Render.fingerprint_inputs(mode="finalize", draft="newest", finalize_strength=0.3)
        with self.assertRaisesRegex(ValueError, "there is no draft yet. Press Draft first."):
            self.render("finalize")

    def test_finalize_gives_the_drafts_prompt_text_and_does_not_ask_for_it(self):
        self.run_node("draft")
        out = LunaH3Render.execute(mode="finalize", draft="newest", finalize_strength=0.3, prompt_text=None)
        self.assertEqual(out[1], "She waits.")
        self.assertEqual(LunaH3Render.check_lazy_status(mode="finalize", prompt_text=None), [])
        for mode in ("full", "draft"):
            self.assertEqual(LunaH3Render.check_lazy_status(mode=mode, prompt_text=None), ["prompt_text"])
            self.assertEqual(LunaH3Render.check_lazy_status(mode=mode), [])
            self.assertEqual(LunaH3Render.execute(mode=mode, draft="newest", finalize_strength=0.3)[1], "")
            self.assertEqual(LunaH3Render.execute(mode=mode, draft="newest", finalize_strength=0.3, prompt_text="x")[1], "x")


if __name__ == "__main__":
    unittest.main()
