import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import FakeVAE, av_latent, empty_cond, sampler, tiny_h3_model  # noqa: E402  (sets CPU first)

import torch  # noqa: E402

import comfy.nested_tensor  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import luna_memory  # noqa: E402
import luna_two_pass  # noqa: E402
from luna_two_pass import (arm_sigmas, audio_handover, draft_pass, draft_sigmas, finalize_pass,  # noqa: E402
                           finalize_sigmas, two_pass_sample)


def nearest_lift(z0_low, vae, out_hw, rho, w_min, w_max, latent_format, latent_lifter=None, mask=None):
    return torch.nn.functional.interpolate(z0_low, size=(z0_low.shape[2],) + tuple(out_hw), mode="nearest")


def streams(latent):
    return latent["samples"].unbind()


class TwoPassTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_h3_model()
        self.vae = FakeVAE()

    def run_two_pass(self, latent=None, low="euler", high="euler", total=4, transition=2, scale=0.5, **kw):
        latent = latent if latent is not None else av_latent()
        return two_pass_sample(self.model, empty_cond(), empty_cond(), self.vae, latent, sampler(low), sampler(high),
                               "simple", total, transition, 0, 1.0, 1.0, scale, 0.0, 0.5, 1.0, lift=nearest_lift, **kw)

    def spy_sigmas(self, **kw):
        seen = []
        real = luna_two_pass._sample

        def spy(model, noise, latent, masks, nested, positive, negative, cfg, smp, sigmas, seed, on_x0=None):
            seen.append((model, sigmas.clone(), latent.unbind()[0].clone()))
            return real(model, noise, latent, masks, nested, positive, negative, cfg, smp, sigmas, seed, on_x0)

        with patch.object(luna_two_pass, "_sample", spy):
            result = self.run_two_pass(**kw)
        return seen, result

    def test_any_sampler_both_passes(self):
        source = streams(av_latent())
        for low, high in (("euler", "euler"), ("res_multistep", "er_sde"), ("er_sde", "res_multistep")):
            with self.subTest(low=low, high=high):
                latent, low_latent = self.run_two_pass(low=low, high=high)
                self.assertEqual(streams(latent)[0].shape, source[0].shape)
                self.assertEqual(streams(latent)[1].shape, source[1].shape)
                self.assertTrue(torch.isfinite(streams(latent)[0]).all())
                self.assertTrue(torch.isfinite(streams(latent)[1]).all())

    def test_one_schedule_split_at_transition(self):
        seen, _ = self.spy_sigmas(total=8, transition=5)
        full = comfy.samplers.calculate_sigmas(self.model.get_model_object("model_sampling"), "simple", 8)
        self.assertTrue(torch.equal(seen[0][1], full[:6]))
        self.assertTrue(torch.equal(seen[1][1], full[5:]))

    def test_each_arm_on_its_own_shift(self):
        high = tiny_h3_model(shift=5.0, audio_shift=2.0)
        seen, (latent, low_latent) = self.spy_sigmas(total=8, transition=5, high_res_model=high)
        own = comfy.samplers.calculate_sigmas(high.get_model_object("model_sampling"), "simple", 8)
        self.assertTrue(torch.equal(seen[1][1], own[5:]))
        self.assertTrue(torch.isfinite(streams(latent)[1]).all())

    def test_highres_denoise_sets_the_start(self):
        seen, _ = self.spy_sigmas(total=8, transition=5, highres_denoise=0.5)
        expected = arm_sigmas(self.model, "simple", 8, 5, low=False, denoise=0.5)
        self.assertEqual(seen[1][1].numel(), 4)
        self.assertTrue(torch.equal(seen[1][1], expected))

    def test_highres_denoise_one_is_the_transition_slice(self):
        a = arm_sigmas(self.model, "simple", 8, 5, low=False, denoise=1.0)
        b = arm_sigmas(self.model, "simple", 8, 5, low=False)
        self.assertTrue(torch.equal(a, b))
        lower = arm_sigmas(self.model, "simple", 8, 5, low=False, denoise=0.5)
        self.assertLess(float(lower[0]), float(b[0]))

    def test_handover_sigma_meets_exactly_and_keeps_the_step_counts(self):
        for sched in ("simple", "linear_quadratic", "beta", "normal"):
            for total, transition, h in ((12, 9, 0.6), (8, 5, 0.6), (6, 3, 0.8), (4, 1, 0.3)):
                with self.subTest(sched=sched, total=total, transition=transition, h=h):
                    low = arm_sigmas(self.model, sched, total, transition, low=True, handover=h)
                    high = arm_sigmas(self.model, sched, total, transition, low=False, handover=h)
                    self.assertEqual(low.numel(), transition + 1)
                    self.assertEqual(high.numel(), total - transition + 1)
                    self.assertEqual(float(low[0]), 1.0)
                    self.assertAlmostEqual(float(low[-1]), h, places=6)
                    self.assertEqual(float(low[-1]), float(high[0]))
                    self.assertEqual(float(high[-1]), 0.0)
                    self.assertTrue(bool((low[1:] < low[:-1]).all()))
                    self.assertTrue(bool((high[1:] < high[:-1]).all()))

    def test_handover_sigma_values_for_the_decided_schedule(self):
        # 12 steps, transition 9, linear_quadratic, shift 12 (the harness model's shift): plan handover-sigma.md.
        low = arm_sigmas(self.model, "linear_quadratic", 12, 9, low=True, handover=0.6)
        high = arm_sigmas(self.model, "linear_quadratic", 12, 9, low=False, handover=0.6)
        self.assertEqual([round(float(x), 3) for x in low],
                         [1.0, 0.994, 0.989, 0.984, 0.978, 0.943, 0.864, 0.768, 0.677, 0.6])
        self.assertEqual([round(float(x), 3) for x in high], [0.6, 0.527, 0.193, 0.0])

    def test_handover_sigma_reaches_both_passes_and_wins_over_denoise(self):
        seen, (latent, _) = self.spy_sigmas(total=8, transition=5, handover_sigma=0.6, highres_denoise=0.5)
        self.assertTrue(torch.equal(seen[0][1], arm_sigmas(self.model, "simple", 8, 5, low=True, handover=0.6)))
        self.assertTrue(torch.equal(seen[1][1], arm_sigmas(self.model, "simple", 8, 5, low=False, handover=0.6)))
        self.assertTrue(torch.isfinite(streams(latent)[0]).all())
        self.assertTrue(torch.isfinite(streams(latent)[1]).all())

    def test_no_handover_sigma_is_todays_split_bit_for_bit(self):
        full = comfy.samplers.calculate_sigmas(self.model.get_model_object("model_sampling"), "linear_quadratic", 8)
        self.assertTrue(torch.equal(arm_sigmas(self.model, "linear_quadratic", 8, 5, low=True, handover=None), full[:6]))
        self.assertTrue(torch.equal(arm_sigmas(self.model, "linear_quadratic", 8, 5, low=False, handover=None), full[5:]))

    def test_handover_sigma_with_one_kl_optimal_step(self):
        low = arm_sigmas(self.model, "kl_optimal", 4, 1, low=True, handover=0.6)
        self.assertEqual(float(low[0]), 1.0)
        self.assertAlmostEqual(float(low[-1]), 0.6, places=6)
        self.assertEqual(low.numel(), 2)
        high = arm_sigmas(self.model, "kl_optimal", 2, 1, low=False, handover=0.6)
        self.assertTrue(torch.isfinite(high).all())
        self.assertAlmostEqual(float(high[0]), 0.6, places=6)
        self.assertEqual(float(high[-1]), 0.0)

    def test_bad_handover_sigma_refused(self):
        for bad in (0.0, 1.0, 1.5, -0.1):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "handover_sigma"):
                    self.run_two_pass(handover_sigma=bad)

    def test_soft_video_mask_stays_soft_in_pass_1(self):
        mask = torch.full((1, 1, 2, 4, 4), 0.25)
        _, low_latent = self.run_two_pass(av_latent(video_mask=mask))
        self.assertTrue(torch.allclose(low_latent["noise_mask"].unbind()[0], torch.full((1, 24, 2, 2, 2), 0.25)))

    def test_bad_overrides_refused(self):
        for bad in (torch.tensor([1.0, 1.0]), torch.tensor([1.0, float("nan")]), torch.tensor([[1.0, 0.5]]),
                    torch.tensor([0.5, 0.8])):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "sigmas_high"):
                    self.run_two_pass(sigmas_high=bad)

    def test_audio_noise_divided_by_noise_scale(self):
        def pass2_audio_noise(scale):
            high = tiny_h3_model()
            high.get_model_object("model_sampling").noise_scale = scale
            seen = []
            real = luna_two_pass._sample

            def spy(model, noise, *args, **kwargs):
                seen.append(noise.unbind()[1].clone())
                return real(model, noise, *args, **kwargs)

            with patch.object(luna_two_pass, "_sample", spy):
                self.run_two_pass(high_res_model=high)
            return seen[1]

        self.assertTrue(torch.allclose(pass2_audio_noise(2.0) * 2.0, pass2_audio_noise(1.0), atol=1e-6))

    def pass2_noise(self, sigma_end):
        seen = []
        real = luna_two_pass._sample

        def spy(model, noise, *args, **kwargs):
            seen.append(noise)
            return real(model, noise, *args, **kwargs)

        with patch.object(luna_two_pass, "_sample", spy):
            self.run_two_pass(sigmas_low=torch.tensor([1.0, 0.6, sigma_end]))
        return seen[1].unbind()

    def test_finished_pass_1_gets_native_noise(self):
        native = comfy.sample.prepare_noise(av_latent()["samples"], 1).unbind()
        video, audio = self.pass2_noise(0.001)
        self.assertTrue(torch.equal(video, native[0]))
        self.assertTrue(torch.equal(audio, native[1]))

    def test_unfinished_pass_1_keeps_its_audio_noise(self):
        native = comfy.sample.prepare_noise(av_latent()["samples"], 1).unbind()
        video, audio = self.pass2_noise(0.3)
        self.assertTrue(torch.equal(video, native[0]))
        self.assertFalse(torch.equal(audio, native[1]))

    FINISHED = torch.tensor([1.0, 0.6, 0.001])

    def spy_pass_2(self, **kw):
        """The latent and masks each pass got, and the node's result."""
        seen = []
        real = luna_two_pass._sample

        def spy(model, noise, latent, masks, nested, *args, **kwargs):
            seen.append(([s.clone() for s in latent.unbind()], None if masks is None else [m.clone() for m in masks]))
            return real(model, noise, latent, masks, nested, *args, **kwargs)

        with patch.object(luna_two_pass, "_sample", spy):
            result = self.run_two_pass(**kw)
        return seen, result

    def test_audio_from_pass_1_is_pass_1s_sound_bit_for_bit(self):
        seen, (latent, low_latent) = self.spy_pass_2(sigmas_low=self.FINISHED, audio_from_pass_1=True)
        (_, sound), masks = seen[1]
        self.assertTrue(torch.equal(streams(latent)[1], sound))       # what pass 2 was given is what comes out
        self.assertTrue(torch.equal(streams(low_latent)[1], sound))
        self.assertTrue((masks[0] == 1).all() and (masks[1] == 0).all())
        self.assertIsNone(seen[0][1])                                 # pass 1 still makes the sound
        self.assertNotIn("noise_mask", latent)
        redrawn = self.run_two_pass(sigmas_low=self.FINISHED)[0]      # off: pass 2 redraws it
        self.assertFalse(torch.equal(streams(redrawn)[1], sound))

    def test_audio_from_pass_1_is_what_pass_1_ended_on(self):
        ends = []
        real = luna_two_pass._sample

        def spy(*args, **kwargs):
            inner = kwargs.get("on_x0")
            if inner is not None:
                kwargs["on_x0"] = lambda x0: (ends.append([s.clone() for s in x0.unbind()]), inner(x0))
            return real(*args, **kwargs)

        with patch.object(luna_two_pass, "_sample", spy):
            latent, _ = self.run_two_pass(sigmas_low=self.FINISHED, audio_from_pass_1=True)
        scale = float(getattr(self.model.get_model_object("model_sampling"), "audio_scale", 1.0))
        self.assertTrue(torch.allclose(streams(latent)[1], ends[-1][1] / scale, atol=1e-6))

    def test_audio_from_pass_1_still_lets_pass_2_draw_the_video(self):
        seen, (latent, _) = self.spy_pass_2(sigmas_low=self.FINISHED, audio_from_pass_1=True)
        self.assertFalse(torch.equal(streams(latent)[0], seen[1][0][0]))

    def test_audio_from_pass_1_needs_a_finished_pass_1(self):
        for kw in ({}, {"sigmas_low": torch.tensor([1.0, 0.6, 0.3])}):
            with self.subTest(kw=kw), patch.object(luna_two_pass, "_sample") as sample:
                with self.assertRaisesRegex(ValueError, "audio_from_pass_1"):
                    self.run_two_pass(audio_from_pass_1=True, **kw)
                sample.assert_not_called()                            # said before anything is rendered

    def test_audio_from_pass_1_keeps_a_locked_song_and_kept_video(self):
        mask = torch.ones((1, 1, 2, 4, 4))
        mask[:, :, 0] = 0
        source = av_latent(video_mask=mask, audio_mask=torch.zeros((1, 1, 2, 8)))
        video, song = (s.clone() for s in streams(source))
        latent, low_latent = self.run_two_pass(source, sigmas_low=self.FINISHED, audio_from_pass_1=True)
        self.assertTrue(torch.equal(streams(latent)[1], song))
        self.assertTrue(torch.equal(streams(low_latent)[1], song))
        self.assertTrue(torch.equal(streams(latent)[0][:, :, 0], video[:, :, 0]))
        self.assertFalse(torch.equal(streams(latent)[0][:, :, 1], video[:, :, 1]))

    def test_audio_from_pass_1_keeps_a_carried_sound_head(self):
        head = torch.ones((1, 1, 2, 8))
        head[..., :3] = 0
        source = av_latent(audio_mask=head)
        carried = streams(source)[1][..., :3].clone()
        seen, (latent, _) = self.spy_pass_2(latent=source, sigmas_low=self.FINISHED, audio_from_pass_1=True)
        self.assertTrue(torch.equal(streams(latent)[1][..., :3], carried))
        self.assertTrue(torch.equal(streams(latent)[1], seen[1][0][1]))
        self.assertTrue((seen[1][1][1] == 0).all())

    def test_transition_must_be_part_way(self):
        for t in (0, 4):
            with self.assertRaisesRegex(ValueError, "transition"):
                self.run_two_pass(total=4, transition=t)

    def test_audio_handover_same_arm_is_identity(self):
        g = torch.Generator().manual_seed(1)
        x0, eps = torch.randn(1, 32, 2, 8, generator=g), torch.randn(1, 32, 2, 8, generator=g)
        sigma, scale = 0.4, 4.0
        state = (1 - sigma) * x0 + sigma * eps
        x0_vae, eps_out = audio_handover(state, x0, sigma, sigma, scale, scale)
        rebuilt = (1 - sigma) * (x0_vae * scale) + sigma * eps_out
        self.assertTrue(torch.allclose(rebuilt, state, atol=1e-6))

    def test_low_res_latent_carries_final_audio(self):
        latent, low_latent = self.run_two_pass()
        self.assertTrue(torch.equal(streams(latent)[1], streams(low_latent)[1]))

    def test_locked_song_kept_in_both_outputs(self):
        source = av_latent(audio_mask=torch.zeros((1, 1, 2, 8)))
        song = streams(source)[1].clone()
        latent, low_latent = self.run_two_pass(source)
        self.assertTrue(torch.equal(streams(latent)[1], song))
        self.assertTrue(torch.equal(streams(low_latent)[1], song))

    def test_low_res_latent_grid_and_mask(self):
        latent, low_latent = self.run_two_pass(av_latent(video_mask=torch.ones((1, 1, 2, 4, 4))))
        h = max(2, round(4 * 0.5 / 2) * 2)
        self.assertEqual(tuple(streams(low_latent)[0].shape[-2:]), (h, h))
        self.assertEqual(tuple(low_latent["noise_mask"].unbind()[0].shape[-2:]), (h, h))

    def test_kept_video_exact_with_locked_song(self):
        mask = torch.ones((1, 1, 2, 4, 4))
        mask[:, :, 0] = 0
        source = av_latent(video_mask=mask, audio_mask=torch.zeros((1, 1, 2, 8)))
        video, song = (s.clone() for s in streams(source))
        latent, _ = self.run_two_pass(source)
        self.assertTrue(torch.equal(streams(latent)[0][:, :, 0], video[:, :, 0]))
        self.assertFalse(torch.equal(streams(latent)[0][:, :, 1], video[:, :, 1]))
        self.assertTrue(torch.equal(streams(latent)[1], song))

    def run_with_keyframes(self, **kw):
        """Conditioning as MiniMaxH3ImageToVideo builds it; returns the keyframe latent each pass saw."""
        seen = []
        real = luna_two_pass._sample

        def spy(model, noise, latent, masks, nested, positive, negative, cfg, smp, sigmas, seed, on_x0=None):
            seen.append((positive[0][1]["minimax_keyframes"][0]["latent"].clone(),
                         negative[0][1]["minimax_keyframes"][0]["latent"].clone()))
            return real(model, noise, latent, masks, nested, empty_cond(), empty_cond(), cfg, smp, sigmas, seed, on_x0)

        def cond(value, grid):
            kf = {"resolved_frame_index": 0, "latent": torch.full((1, 24, 1, grid, grid), value)}
            return [[torch.zeros((1, 4, 8)), {"minimax_keyframes": [kf]}]]

        with patch.object(luna_two_pass, "_sample", spy):
            two_pass_sample(self.model, cond(1.0, 4), cond(2.0, 4), self.vae, av_latent(), sampler("euler"),
                            sampler("euler"), "simple", 4, 2, 0, 1.0, 1.0, 0.5, 0.0, 0.5, 1.0, lift=nearest_lift,
                            **{k: cond(v, 2) for k, v in kw.items()})
        return seen

    def test_low_conditioning_reaches_pass_1_only(self):
        seen = self.run_with_keyframes(positive_low=3.0, negative_low=4.0)
        self.assertTrue(torch.equal(seen[0][0], torch.full((1, 24, 1, 2, 2), 3.0)))
        self.assertTrue(torch.equal(seen[0][1], torch.full((1, 24, 1, 2, 2), 4.0)))
        self.assertTrue(torch.equal(seen[1][0], torch.full((1, 24, 1, 4, 4), 1.0)))
        self.assertTrue(torch.equal(seen[1][1], torch.full((1, 24, 1, 4, 4), 2.0)))

    def test_without_low_conditioning_pass_1_shrinks_the_keyframes(self):
        seen = self.run_with_keyframes()
        self.assertTrue(torch.allclose(seen[0][0], torch.full((1, 24, 1, 2, 2), 1.0)))
        self.assertEqual(tuple(seen[1][0].shape[-2:]), (4, 4))

    def test_high_model_defaults_to_low(self):
        a, _ = self.run_two_pass()
        b, _ = self.run_two_pass(high_res_model=self.model)
        self.assertTrue(torch.equal(streams(a)[0], streams(b)[0]))
        self.assertTrue(torch.equal(streams(a)[1], streams(b)[1]))

    def test_sigma_overrides(self):
        with self.assertRaisesRegex(ValueError, "sigmas_low"):
            self.run_two_pass(sigmas_low=torch.tensor([1.0]))
        with self.assertRaisesRegex(ValueError, "sigmas_high"):
            self.run_two_pass(sigmas_high=torch.tensor([0.5]))
        with self.assertRaisesRegex(ValueError, "above sigma 0"):
            self.run_two_pass(sigmas_low=torch.tensor([1.0, 0.0]))

    def test_lowres_scale_one(self):
        latent, low_latent = self.run_two_pass(scale=1.0)
        self.assertEqual(streams(low_latent)[0].shape, streams(latent)[0].shape)

    def test_pass_1_keeps_the_final_shape(self):
        # 54x96 cells at 0.5 rounds to 28x48, 3.7 % off; another even size is taken.
        seen, (_, low_latent) = self.spy_sigmas(latent=av_latent(t=1, h=54, w=96), keep_shape=True)
        self.assertEqual(tuple(seen[0][2].shape[-2:]), luna_two_pass.low_grid(54, 96, 0.5))
        self.assertNotEqual(tuple(seen[0][2].shape[-2:]), (28, 48))
        self.assertEqual(streams(low_latent)[0].shape[-2:], seen[0][2].shape[-2:])

    def test_a_call_without_keep_shape_is_the_plain_rounding(self):
        # Luna-Director-Suite's Builder computes this size itself and wires a head only when it matches.
        seen, _ = self.spy_sigmas(latent=av_latent(t=1, h=54, w=96))
        self.assertEqual(tuple(seen[0][2].shape[-2:]), (28, 48))

    def test_a_chain_stays_on_its_heads_size(self):
        mask = torch.ones((1, 1, 2, 54, 96))
        mask[:, :, 0] = 0
        source = av_latent(h=54, w=96, video_mask=mask)
        head = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros(1, 24, 1, 28, 48), streams(source)[1]))}
        seen, _ = self.spy_sigmas(latent=source, low_res_head=head, keep_shape=True)
        self.assertEqual(tuple(seen[0][2].shape[-2:]), (28, 48))

    def test_conditioning_built_at_pass_1_size_keeps_that_size(self):
        cond = [[c, {**extra, "minimax_keyframes": [{"latent": torch.zeros(1, 24, 1, 28, 48)}]}]
                for c, extra in empty_cond()]
        self.assertEqual(luna_two_pass._low_sizes(None, cond), {(28, 48)})
        self.assertEqual(luna_two_pass._low_sizes(None, None), set())
        audio_only = [[c, {**extra, "minimax_keyframes": [{"audio_latent": torch.zeros(1)}]}] for c, extra in empty_cond()]
        self.assertEqual(luna_two_pass._low_sizes(None, audio_only), set())

    def test_pass_1_memory_is_given_back_once_before_the_lift_and_changes_nothing(self):
        order = []

        def lift(*args, **kwargs):
            order.append("lift")
            return nearest_lift(*args, **kwargs)

        plain, plain_low = self.run_two_pass()
        with patch.object(luna_two_pass, "_release_pass_1_memory", side_effect=lambda: order.append("release")):
            got, got_low = two_pass_sample(self.model, empty_cond(), empty_cond(), self.vae, av_latent(), sampler("euler"),
                                           sampler("euler"), "simple", 4, 2, 0, 1.0, 1.0, 0.5, 0.0, 0.5, 1.0, lift=lift)
        self.assertEqual(order, ["release", "lift"])
        for a, b in ((plain, got), (plain_low, got_low)):
            for x, y in zip(streams(a), streams(b)):
                self.assertTrue(torch.equal(x, y))

    def test_release_uses_comfyuis_own_cleanup_and_survives_without_it(self):
        import threading

        import comfy.model_prefetch as prefetch

        class Plan:
            physical_bytes = 3 * 10**9

        with patch.object(prefetch, "cleanup_malloc_graph") as cleanup, \
                patch.dict(prefetch.MALLOC_GRAPHS, {threading.get_ident(): Plan()}, clear=True):
            luna_two_pass._release_pass_1_memory()
            cleanup.assert_called_once_with()
        with patch.object(prefetch, "cleanup_malloc_graph") as cleanup, patch.dict(prefetch.MALLOC_GRAPHS, {}, clear=True):
            luna_two_pass._release_pass_1_memory()
            cleanup.assert_not_called()
        with patch.object(prefetch, "MALLOC_GRAPHS", {threading.get_ident(): Plan()}), \
                patch.object(prefetch, "cleanup_malloc_graph", None):
            luna_two_pass._release_pass_1_memory()  # an older or newer ComfyUI without it

    # Draft and Finalize: the two halves on their own (plans/2026-12-20-draft-finalize-plan.md).

    def run_draft(self, latent=None, sigmas=None, scale=0.5, smp="euler", **kw):
        latent = latent if latent is not None else av_latent()
        sigmas = sigmas if sigmas is not None else draft_sigmas(self.model, "simple", 2)
        return draft_pass(self.model, empty_cond(), empty_cond(), latent, sampler(smp), sigmas, 0, 1.0, scale, **kw)

    def run_finalize(self, draft, latent=None, sigmas=None, smp="euler", **kw):
        latent = latent if latent is not None else av_latent()
        sigmas = sigmas if sigmas is not None else finalize_sigmas(self.model, "simple", 2, 0.5)
        return finalize_pass(self.model, empty_cond(), empty_cond(), self.vae, latent, draft, sampler(smp), sigmas, 0, 1.0,
                             0.0, 0.5, 1.0, lift=nearest_lift, **kw)

    def test_half_strength_is_todays_pass_2(self):
        model = tiny_h3_model(shift=12.0, audio_shift=2.0)
        today = arm_sigmas(model, "simple", 12, 8, low=False, handover=0.923077)
        self.assertTrue(torch.allclose(finalize_sigmas(model, "simple", 4, 0.5), today, atol=1e-4))
        self.assertAlmostEqual(float(finalize_sigmas(model, "simple", 4, 0.3)[0]), 0.8423, places=3)
        self.assertEqual(len(finalize_sigmas(model, "simple", 4, 0.3)), 5)

    def test_a_strength_outside_its_range_is_refused(self):
        for strength in (0.0, -0.1, 1.1):
            with self.subTest(strength=strength), self.assertRaisesRegex(ValueError, "finalize_strength"):
                finalize_sigmas(self.model, "simple", 4, strength)

    def test_draft_sigmas_end_at_zero_and_take_a_loras_own_points(self):
        self.assertEqual(float(draft_sigmas(self.model, "simple", 8)[-1]), 0.0)
        self.assertEqual(len(draft_sigmas(self.model, "simple", 8)), 9)
        self.assertEqual(draft_sigmas(self.model, "simple", 8, points=[1.0, 0.5, 0.0]).tolist(), [1.0, 0.5, 0.0])

    def test_a_draft_and_its_final_are_the_one_run_with_a_finished_pass_1(self):
        # FINISHED ends at 0.001, so today's two_pass_sample can run it too.
        high = arm_sigmas(self.model, "simple", 4, 2, low=False)
        for smp in ("euler", "er_sde", "res_multistep", "lcm"):
            with self.subTest(sampler=smp):
                whole, _ = self.run_two_pass(low=smp, high=smp, sigmas_low=self.FINISHED, audio_from_pass_1=True)
                draft = self.run_draft(sigmas=self.FINISHED, smp=smp)
                final = self.run_finalize(draft, sigmas=high, smp=smp)
                for got, want in zip(streams(final), streams(whole)):
                    self.assertTrue(torch.equal(got, want))

    def test_a_draft_is_small_and_finished(self):
        source = av_latent()
        draft = self.run_draft(source)
        self.assertEqual(tuple(streams(draft)[0].shape), (1, 24, 2, 2, 2))
        self.assertEqual(streams(draft)[1].shape, streams(source)[1].shape)
        for stream in streams(draft):
            self.assertTrue(torch.isfinite(stream).all())
        self.assertNotIn("noise_mask", draft)

    def test_the_final_has_the_size_of_the_latent_and_the_sound_of_the_draft(self):
        draft = self.run_draft()
        final = self.run_finalize(draft)
        self.assertEqual(tuple(streams(final)[0].shape), (1, 24, 2, 4, 4))
        self.assertTrue(torch.equal(streams(final)[1], streams(draft)[1]))
        self.assertNotIn("noise_mask", final)

    def test_a_draft_of_an_unfinished_pass_1_is_refused(self):
        with patch.object(luna_two_pass, "_sample") as sample:
            with self.assertRaisesRegex(ValueError, "finish"):
                self.run_draft(sigmas=torch.tensor([1.0, 0.6, 0.3]))
            sample.assert_not_called()

    def test_a_draft_that_does_not_fit_the_latent_is_refused(self):
        draft = self.run_draft()
        with patch.object(luna_two_pass, "_sample") as sample:
            with self.assertRaisesRegex(ValueError, "draft"):
                self.run_finalize(draft, latent=av_latent(t=7))
            sample.assert_not_called()

    def test_a_locked_song_and_kept_frames_come_through_draft_and_final_bit_for_bit(self):
        mask = torch.ones((1, 1, 2, 4, 4))
        mask[:, :, 0] = 0
        source = av_latent(video_mask=mask, audio_mask=torch.zeros((1, 1, 2, 8)))
        video, song = (s.clone() for s in streams(source))
        draft = self.run_draft(source)
        final = self.run_finalize(draft, latent=source)
        self.assertTrue(torch.equal(streams(draft)[1], song))
        self.assertTrue(torch.equal(streams(final)[1], song))
        self.assertTrue(torch.equal(streams(final)[0][:, :, 0], video[:, :, 0]))
        self.assertFalse(torch.equal(streams(final)[0][:, :, 1], video[:, :, 1]))
        self.assertEqual(tuple(draft["noise_mask"].unbind()[0].shape[-2:]), (2, 2))

    def test_the_halves_name_their_memory(self):
        low, high = {}, {}
        with patch.object(luna_two_pass, "_peak_gb", side_effect=[11.0, 3.0, 12.0]), \
                patch.object(luna_two_pass, "_peak_reset"):
            self.run_finalize(self.run_draft(memory_log=low), memory_log=high)
        self.assertEqual((low, high), ({"pass_1": 11.0}, {"lift": 3.0, "pass_2": 12.0}))

    def low_head_setup(self, protect=True, grid=2):
        mask = torch.ones((1, 1, 2, 4, 4))
        if protect:
            mask[:, :, 0] = 0
        source = av_latent(video_mask=mask)
        head_video = torch.full((1, 24, 1, grid, grid), 0.25)
        head = {"samples": comfy.nested_tensor.NestedTensor((head_video, streams(source)[1]))}
        return source, head, head_video

    def test_low_head_lands_in_low_prefix(self):
        source, head, head_video = self.low_head_setup()
        seen, _ = self.spy_sigmas(latent=source, low_res_head=head)
        self.assertTrue(torch.equal(seen[0][2][:, :, :1], head_video))

    def test_two_pass_same_with_memory_saving(self):
        """A chained scene (protected head, low-grid head) with a locked song: the same latents with the mode on."""
        source, head, _ = self.low_head_setup()
        audio = streams(source)[1]
        source["noise_mask"] = comfy.nested_tensor.NestedTensor(
            (source["noise_mask"].unbind()[0], torch.zeros((1, 1, *audio.shape[2:]))))
        expected = self.run_two_pass(source, low_res_head=head)
        self.model = tiny_h3_model()
        self.assertTrue(luna_memory.apply_memory_saving(self.model, chunk=3))
        result = self.run_two_pass(source, low_res_head=head)
        for got, want in zip(streams(result[0]) + streams(result[1]), streams(expected[0]) + streams(expected[1])):
            torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)

    def test_memory_log_skipped_on_cpu(self):
        log = {}
        self.run_two_pass(memory_log=log)
        self.assertEqual(log, {})

    def test_memory_log_names_each_stage(self):
        log = {}
        with patch.object(luna_two_pass, "_peak_gb", side_effect=[11.0, 3.0, 12.0]), \
                patch.object(luna_two_pass, "_peak_reset"):
            self.run_two_pass(memory_log=log)
        self.assertEqual(log, {"pass_1": 11.0, "lift": 3.0, "pass_2": 12.0})

    def test_peak_counts_the_working_memory_comfy_planned(self):
        """ComfyUI's dynamic VRAM plans a pass's working memory outside PyTorch's counters: pass 1 of a 1 MP, 20 s render
        read 0.87 GB from PyTorch while its plan held 8.34 GB (2026-12-14). The readout adds the plan."""
        import threading
        import types
        import comfy.model_prefetch as prefetch
        graphs = {threading.get_ident(): types.SimpleNamespace(physical_bytes=8.34e9)}
        with patch.object(prefetch, "MALLOC_GRAPHS", graphs, create=True), \
                patch.object(torch.cuda, "max_memory_allocated", return_value=0.87e9):
            self.assertAlmostEqual(luna_two_pass._peak_gb(torch.device("cuda", 0)), 9.21, places=6)
        with patch.object(prefetch, "MALLOC_GRAPHS", {}, create=True), \
                patch.object(torch.cuda, "max_memory_allocated", return_value=0.87e9):
            self.assertAlmostEqual(luna_two_pass._peak_gb(torch.device("cuda", 0)), 0.87, places=6)

    def test_low_head_refused_when_wrong(self):
        source, head, _ = self.low_head_setup(grid=4)
        with self.assertRaisesRegex(ValueError, "low_res_head"):
            self.run_two_pass(source, low_res_head=head)
        source, head, _ = self.low_head_setup(protect=False)
        with self.assertRaisesRegex(ValueError, "protected"):
            self.run_two_pass(source, low_res_head=head)


class ShrinkKeyframeTests(unittest.TestCase):
    """Pass 1 keyframes: spatial-only shrink that keeps every frame's per-channel mean (no colour cast)."""

    def test_keeps_frames_and_per_frame_channel_means(self):
        torch.manual_seed(3)
        lat = torch.rand(1, 24, 3, 9, 13) ** 3  # skewed values, so a plain bilinear shrink moves the means
        plain = torch.nn.functional.interpolate(lat, size=(3, 4, 6), mode="trilinear", align_corners=False)
        drift = (plain.mean(dim=(-2, -1)) - lat.mean(dim=(-2, -1))).abs().max()
        self.assertGreater(float(drift), 1e-4)
        small = luna_two_pass._shrink_keyframe(lat, 4, 6)
        self.assertEqual(small.shape, (1, 24, 3, 4, 6))
        torch.testing.assert_close(small.mean(dim=(-2, -1)), lat.mean(dim=(-2, -1)))
        for f in range(3):  # each frame is its own image: no blending across time
            one = luna_two_pass._shrink_keyframe(lat[:, :, f:f + 1], 4, 6)
            torch.testing.assert_close(small[:, :, f:f + 1], one)

    def test_image_keyframe_and_dtype(self):
        lat = torch.rand(1, 24, 8, 8, dtype=torch.float16)
        small = luna_two_pass._shrink_keyframe(lat, 4, 4)
        self.assertEqual(small.shape, (1, 24, 4, 4))
        self.assertEqual(small.dtype, torch.float16)


class RecipeMenuPointTests(unittest.TestCase):
    """The menu's sigma points come from ComfyUI's calculate_sigmas, so these run with ComfyUI loaded."""

    def test_dmad_points_and_todays_recommendation(self):
        import luna_recipes

        recipes = luna_recipes.load_recipes()
        d8 = "minimax_h3_DMAD_8step_full_lora_avg_rank_58_bf16.safetensors"
        d4 = "elsewhere/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"
        points = [round(p, 4) for p in luna_recipes.sigma_points(luna_recipes.recipe_for(d8, recipes))]
        self.assertEqual(points, [1.0, 0.9882, 0.973, 0.9524, 0.9231, 0.878, 0.8, 0.6316, 0.0])
        out = luna_recipes.recommend(d8, d4, 1920, 1088, recipes)
        v = out["values"]
        self.assertEqual(v["handover_sigma"], 0.923077)
        self.assertEqual((v["total_steps"], v["transition"], v["lowres_scale"]), (12, 8, 0.7))
        self.assertEqual((v["scheduler_low"], v["scheduler_high"]), ("simple", "simple"))

    def test_custom_gives_the_shipped_recipe_of_each_8_and_4_step_pair(self):
        import luna_recipes

        for pair in luna_recipes.load_pair_recipes()[:2]:
            v = luna_recipes.recommend(pair["low"]["lora"], pair["high"]["lora"], 1920, 1088)["values"]
            for key in ("handover_sigma", "total_steps", "transition", "lowres_scale"):
                self.assertEqual(v[key], pair[key], (pair["name"], key))
            for side in ("low", "high"):
                for key in ("strength", "sampler", "scheduler", "shift", "audio_shift", "cfg"):
                    self.assertEqual(v[f"{key}_{side}"], pair[side][key], (pair["name"], side, key))

    def test_a_pika_turbo_draft_runs_the_same_sigmas_as_before_its_entry(self):
        import luna_recipes

        armed = luna_sampler_shift(tiny_h3_model())
        own = luna_recipes.sigma_points(luna_recipes.recipe_for("pika_h3_flex_turbo_8step_hd_ref2va.safetensors", luna_recipes.load_recipes()))
        with_entry, without = draft_sigmas(armed, "simple", 8, own), draft_sigmas(armed, "simple", 8)
        self.assertEqual(len(own), 9)
        self.assertTrue(torch.allclose(with_entry, without.float(), atol=1e-6))

    def test_handover_lands_on_both_dmad_grids(self):
        # The existing hand-over placement, at 0.923077 with 4 / 2 on shift 12 `simple`, gives the LoRAs' own points.
        model = tiny_h3_model()
        armed = luna_sampler_shift(model)
        low = arm_sigmas(armed, "simple", 6, 4, True, handover=0.923077)
        high = arm_sigmas(armed, "simple", 6, 4, False, handover=0.923077)
        self.assertEqual([round(float(s), 3) for s in low], [1.0, 0.988, 0.973, 0.952, 0.923])
        self.assertEqual([round(float(s), 3) for s in high], [0.923, 0.8, 0.0])


class ChainThroughTheSamplerTests(unittest.TestCase):
    """The chain nodes around the real two-pass code and the real H3 code: what ChainContinue makes, the Sampler takes."""

    FRAMES = 73             # 22 video latents

    def setUp(self):
        import tempfile

        import h3_chain
        self.chain_module = h3_chain
        self.tmp = tempfile.TemporaryDirectory()
        self.old = h3_chain._output_dir
        h3_chain._output_dir = lambda: self.tmp.name
        self.model = tiny_h3_model()

    def tearDown(self):
        self.chain_module._output_dir = self.old
        self.tmp.cleanup()

    def empty(self, locked):
        steps, sound = self.chain_module.video_steps(self.FRAMES), self.chain_module.audio_steps(self.FRAMES)
        latent = av_latent(t=steps, h=4, w=8, audio_t=sound, seed=5)
        video, audio = streams(latent)
        out = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(video), audio if locked
                                                            else torch.zeros_like(audio)))}
        if locked:
            out["noise_mask"] = comfy.nested_tensor.NestedTensor(
                (torch.ones((1, 1, steps, 4, 8)), torch.zeros((1, 1, 2, sound))))
        return out

    def chain(self, clip, locked):
        class Manager:
            has_closed_inputs = False
        return {"clip": clip, "first_clip": 0, "song_locked": locked, "frames": self.FRAMES, "manager": Manager(),
                "name": "film", "reuse": False, "clips": 2}

    def sample(self, latent, positive, seed, **kw):
        return two_pass_sample(self.model, positive, empty_cond(), FakeVAE(), latent, sampler("euler"), sampler("euler"),
                               "simple", 4, 2, seed, 1.0, 1.0, 0.5, 0.0, 0.5, 1.0, lift=nearest_lift, keep_shape=True, **kw)

    def two_clips(self, locked, picture=None, **kw):
        m = self.chain_module
        first, low_1 = self.sample(self.empty(locked), empty_cond(), 1)
        m.LunaH3ChainRemember().remember(self.chain(0, locked), first, "film", low_1, True, 39)
        chain = dict(self.chain(1, locked), picture=0 if picture is None else 2)
        latent, low_head, _, positive, _ = m.LunaH3ChainContinue().continue_clip(
            chain, self.empty(locked), "film", False, overlap=39, positive=empty_cond(), first_image=picture, vae=FakeVAE())
        second, low_2 = self.sample(latent, positive, 2, low_res_head=low_head, **kw)
        m.LunaH3ChainRemember().remember(self.chain(1, locked), second, "film", low_2, True, 39)
        return first, second, latent

    def test_the_lock_goes_through_both_passes(self):
        for locked in (True, False):
            with self.subTest(locked=locked):
                first, second, latent = self.two_clips(locked)
                (video_1, audio_1), (video_2, audio_2) = streams(first), streams(second)
                self.assertTrue(torch.isfinite(video_2).all() and torch.isfinite(audio_2).all())
                # All 39 frames, bit for bit; H3 draws from the 40th.
                self.assertTrue(torch.equal(video_2[:, :, :12], video_1[:, :, -12:]))
                self.assertFalse(torch.equal(video_2[:, :, 12:], streams(latent)[0][:, :, 12:]))
                if locked:
                    self.assertTrue(torch.equal(audio_2, streams(self.empty(True))[1]))
                else:
                    # Held to 45 steps, bit for bit; then let go: near the clip before's sound first, then H3's own.
                    off = (audio_2[..., :65] - audio_1[..., -65:]).abs().mean(dim=(0, 1, 2))
                    self.assertTrue(torch.all(off[:45] == 0) and torch.all(off[45:] > 0))
                    self.assertLess(float(off[45:50].mean()), float(off[60:65].mean()))

    def test_the_sound_of_pass_1_keeps_the_release(self):
        ends = dict(sigmas_low=torch.tensor([1.0, 0.8, 0.4, 0.001]), sigmas_high=torch.tensor([0.7, 0.4, 0.0]),
                    audio_from_pass_1=True)
        first, second, _ = self.two_clips(False, **ends)
        off = (streams(second)[1][..., :65] - streams(first)[1][..., -65:]).abs().mean(dim=(0, 1, 2))
        self.assertTrue(torch.all(off[:45] == 0) and torch.all(off[45:] > 0))

    def test_the_start_picture_reaches_the_model_and_the_lock_stays(self):
        with_picture = self.two_clips(True, picture=torch.full((1, 64, 128, 3), 0.9))
        without = self.two_clips(True)
        self.assertFalse(torch.equal(streams(with_picture[1])[0], streams(without[1])[0]))
        self.assertTrue(torch.equal(streams(with_picture[1])[0][:, :, :12], streams(with_picture[0])[0][:, :, -12:]))


def luna_sampler_shift(model):
    import luna_sampler

    return luna_sampler._apply_shift(model, 12.0, 2.0)


if __name__ == "__main__":
    unittest.main()
