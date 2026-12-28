"""Clips in context windows (plans/2026-12-28-window-settle-plan.md): pass 1 finishes the picture before the lift."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import av_latent, empty_cond, tiny_h3_model  # noqa: E402

import torch  # noqa: E402

import comfy.context_windows as context_windows  # noqa: E402
import luna_drafts  # noqa: E402
import luna_sampler  # noqa: E402
import test_node  # noqa: E402
from comfy.patcher_extension import WrappersMP  # noqa: E402
from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode  # noqa: E402
from luna_two_pass import arm_sigmas, draft_sigmas  # noqa: E402
from luna_windows import clip_windows, one_by_one, set_windows, windows_line  # noqa: E402

LONG = 17   # latent rows: three windows of 7 that share 2


# Every way the node's two fields can stand. The node leaves ComfyUI's sampler wrapper out for the last one.
SETTINGS = ((True, 0), (True, 6), (False, 6), (False, 3), (False, 0))
WRAPPERS = ((WrappersMP.SAMPLER_SAMPLE, "ContextWindows_sampler_sample"),
            (WrappersMP.PREPARE_SAMPLING, "ContextWindows_prepare_sampling"))


def windowed(model, freenoise=True, sequential=0):
    """`model` behind ComfyUI's own MiniMax H3 Context Windows node; the defaults are the node's."""
    return MiniMaxH3ContextWindowsNode.execute(model, 22, 5, "pyramid", freenoise, sequential_steps=sequential)[0]


class WindowRulesTests(unittest.TestCase):
    def test_only_a_clip_longer_than_a_window_counts(self):
        model = windowed(tiny_h3_model())
        self.assertIs(clip_windows(model, av_latent(t=LONG)), model.model_options["context_handler"])
        self.assertIsNone(clip_windows(model, av_latent(t=7)))
        self.assertIsNone(clip_windows(tiny_h3_model(), av_latent(t=LONG)))

    def test_windows_of_another_kind_are_left_alone(self):
        class Theirs(context_windows.IndexListContextHandler):
            pass

        model = windowed(tiny_h3_model())
        model.model_options["context_handler"].__class__ = Theirs
        self.assertIsNone(clip_windows(model, av_latent(t=LONG)))
        model.model_options["context_handler"] = object()
        self.assertIsNone(clip_windows(model, av_latent(t=LONG)))
        looped = windowed(tiny_h3_model())
        looped.model_options["context_handler"].context_schedule = context_windows.get_matching_context_schedule("looped_uniform")
        self.assertIsNone(clip_windows(looped, av_latent(t=LONG)))

    def test_blending_starts_at_0_8_and_one_step_is_always_blended(self):
        model = tiny_h3_model(shift=12.0)
        got = {steps: one_by_one(draft_sigmas(model, "simple", steps)) for steps in (1, 2, 4, 6, 8, 12)}
        self.assertEqual(got, {1: 0, 2: 1, 4: 3, 6: 5, 8: 6, 12: 9})

    def test_the_users_model_keeps_its_own_windows(self):
        source = windowed(tiny_h3_model())
        arm = source.clone()
        set_windows(arm, source.model_options["context_handler"], 6)
        own, ours = (model.model_options["context_handler"] for model in (source, arm))
        self.assertEqual((own.sequential_steps, own.freenoise), (0, True))
        self.assertEqual((ours.sequential_steps, ours.freenoise, ours.sequential_carry), (6, False, 2))

    def test_the_wrappers_are_there_once(self):
        handler = windowed(tiny_h3_model()).model_options["context_handler"]
        arms = {"no windows": tiny_h3_model(), "two nodes in a row": windowed(windowed(tiny_h3_model()))}
        arms.update({f"node at {own}": windowed(tiny_h3_model(), *own) for own in SETTINGS})
        for name, source in arms.items():
            before = {key: len(source.wrappers.get(kind, {}).get(key, [])) for kind, key in WRAPPERS}
            arm = source.clone()
            set_windows(arm, handler, 6)
            for kind, key in WRAPPERS:
                with self.subTest(arm=name, wrapper=key):
                    self.assertEqual(len(arm.wrappers[kind][key]), 1)
                    self.assertEqual(len(source.wrappers.get(kind, {}).get(key, [])), before[key])

    def test_the_line_names_frames_and_where_blending_starts(self):
        handler = windowed(tiny_h3_model()).model_options["context_handler"]
        sigmas = draft_sigmas(tiny_h3_model(shift=12.0), "simple", 8)
        self.assertEqual(windows_line(handler, sigmas, 6),
                         "windows: 22 frames, overlap 5; one by one to sigma 0.80, then blended")
        self.assertEqual(windows_line(handler, sigmas, 0), "windows: 22 frames, overlap 5; blended in every step")


def streams(latent):
    return latent["samples"].unbind()


class WindowedRenderTests(unittest.TestCase):
    """Luna-H3-Sampler on a clip in context windows."""

    kwargs = test_node.NodeTests.kwargs
    render = test_node.RenderTests.render
    text = test_node.RenderTests.text

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("LUNA_TEST_TEMP"))
        self.addCleanup(self.temp.cleanup)
        patcher = patch.object(luna_drafts, "_output_dir", lambda: self.temp.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_node(self, mode=None, **overrides):
        overrides.setdefault("latent_image", av_latent(t=LONG))
        overrides.setdefault("model", windowed(tiny_h3_model()))
        if mode is not None:
            overrides["render"] = self.render(mode)
        return luna_sampler.LunaH3Sampler.execute(**self.kwargs(**overrides))

    def assertSame(self, got, want):
        self.assertEqual(len(got), len(want))
        for a, b in zip(got, want):
            self.assertTrue(torch.equal(a, b))

    def test_a_full_render_is_a_draft_and_its_final(self):
        full = self.run_node()
        self.assertEqual(luna_drafts.list_drafts(), [])  # and it leaves no draft behind
        self.run_node("draft")
        with patch("luna_sampler.finalize_sigmas",      # the full render's own start, which no strength hits exactly
                   lambda model, scheduler, steps, strength: arm_sigmas(model, scheduler, 4, 2, low=False, handover=0.8)):
            final = self.run_node("finalize")
        self.assertSame(streams(full[0]) + streams(full[1]), streams(final[0]) + streams(final[1]))
        self.assertEqual(tuple(streams(full[0])[0].shape), (1, 24, LONG, 4, 4))
        self.assertEqual(tuple(streams(full[1])[0].shape), (1, 24, LONG, 2, 2))

    def test_pass_1_really_goes_one_by_one_whatever_the_node_says(self):
        real = context_windows.IndexListContextHandler.sample_sequential
        for mode in (None, "draft"):
            results = []
            for own in SETTINGS:
                ran = []

                def spy(handler, *args, **kwargs):
                    ran.append(handler.sequential_steps)
                    return real(handler, *args, **kwargs)

                with patch.object(context_windows.IndexListContextHandler, "sample_sequential", spy):
                    results.append(streams(self.run_node(mode, model=windowed(tiny_h3_model(), *own), total_steps=12,
                                                         transition=8)[0]))
                with self.subTest(mode=mode, node=own):
                    self.assertEqual(ran, [6])      # pass 1 once, six steps; pass 2 never
                    self.assertSame(results[-1], results[0])

    def test_two_windows_nodes_in_a_row_render(self):
        once, twice = (self.run_node(model=model) for model in (windowed(tiny_h3_model()), windowed(windowed(tiny_h3_model()))))
        self.assertSame(streams(once[0]), streams(twice[0]))

    def test_pass_2_starts_at_0_8_with_every_scheduler(self):
        for scheduler in ("simple", "linear_quadratic", "beta", "karras", "exponential"):
            with self.subTest(scheduler=scheduler):
                text = self.text(self.run_node(scheduler_high=scheduler, total_steps=12, transition=8))
                self.assertIn("pass 2 adds detail from sigma 0.8000, 4 steps", text)

    def test_settings_pass_2_cannot_take_stop_before_pass_1(self):
        with patch("luna_two_pass._pass_1") as first, self.assertRaisesRegex(ValueError, "w_min <= w_max"):
            self.run_node(w_min=0.9, w_max=0.5)
        first.assert_not_called()

    def test_every_setting_of_pass_1_and_the_memory_saving_come_along(self):
        low = {"positive_low": empty_cond(), "negative_low": empty_cond()}
        with patch("luna_sampler.draft_pass", side_effect=luna_sampler.draft_pass) as first, \
                patch("luna_sampler.apply_memory_saving", side_effect=luna_sampler.apply_memory_saving) as saving:
            self.run_node(keep_shape=True, memory_saving=True, **low)
        given = first.call_args.kwargs
        self.assertIs(given["positive_low"], low["positive_low"])
        self.assertIs(given["negative_low"], low["negative_low"])
        self.assertIs(given["keep_shape"], True)
        self.assertEqual(saving.call_count, 2)

    def test_a_clip_that_fits_in_one_window_is_todays_render(self):
        plain = self.run_node(model=tiny_h3_model(), latent_image=av_latent(t=7))
        fits = self.run_node(latent_image=av_latent(t=7))
        self.assertSame(streams(plain[0]) + streams(plain[1]), streams(fits[0]) + streams(fits[1]))
        self.assertEqual(self.text(plain), self.text(fits))

    def test_a_locked_song_and_kept_frames_come_through_bit_for_bit(self):
        mask = torch.ones((1, 1, LONG, 4, 4))
        mask[:, :, 0] = 0
        song_mask = torch.zeros((1, 1, 2, streams(av_latent(t=LONG))[1].shape[-1]))
        source = av_latent(t=LONG, video_mask=mask, audio_mask=song_mask)
        video, song = (stream.clone() for stream in streams(source))
        got = streams(self.run_node(latent_image=source)[0])
        self.assertTrue(torch.equal(got[1], song))
        self.assertTrue(torch.equal(got[0][:, :, 0], video[:, :, 0]))
        self.assertFalse(torch.equal(got[0][:, :, 1], video[:, :, 1]))

    def pass_windows(self, **overrides):
        """(pass 1's handler, pass 2's handler) of one run."""
        seen = []

        def spy(real):
            return lambda model, *args, **kwargs: (seen.append(model.model_options.get("context_handler")),
                                                   real(model, *args, **kwargs))[1]

        with patch("luna_sampler.draft_pass", spy(luna_sampler.draft_pass)), \
                patch("luna_sampler.finalize_pass", spy(luna_sampler.finalize_pass)):
            self.run_node(**overrides)
        return seen

    def test_pass_1_ends_blended_and_pass_2_is_blended_throughout(self):
        first, second = self.pass_windows(total_steps=12, transition=8)
        self.assertEqual((first.sequential_steps, second.sequential_steps), (6, 0))

    def test_a_pass_2_model_without_windows_gets_them(self):
        _, second = self.pass_windows(high_res_model=tiny_h3_model())
        self.assertEqual((second.context_length, second.sequential_steps), (7, 0))
        self.run_node("draft")
        second, = self.pass_windows(mode="finalize", high_res_model=tiny_h3_model())
        self.assertEqual((second.context_length, second.sequential_steps), (7, 0))

    def test_a_pass_2_model_keeps_windows_of_its_own(self):
        own = windowed(tiny_h3_model(), True, 3)
        own.model_options["context_handler"].context_length = 12
        _, second = self.pass_windows(high_res_model=own)
        self.assertEqual((second.context_length, second.sequential_steps), (12, 0))
        self.assertEqual(own.model_options["context_handler"].sequential_steps, 3)
        whole = windowed(tiny_h3_model(), True, 3)
        whole.model_options["context_handler"].context_length = LONG     # the clip fits in one of its windows
        _, second = self.pass_windows(high_res_model=whole)
        self.assertEqual((second.context_length, second.sequential_steps), (LONG, 3))
        self.assertIn("pass 2 windows: high_res_model's own, unchanged", self.text(self.run_node(high_res_model=whole)))
        self.assertIn("pass 2 windows: 39 frames", self.text(self.run_node(high_res_model=own)))

    def test_wired_sigmas_and_a_chain_keep_todays_route_and_say_so(self):
        sigmas = torch.tensor([1.0, 0.6, 0.3])
        for wired in ({"sigmas_low": sigmas}, {"sigmas_high": sigmas}, {"low_res_head": av_latent(t=2)}):
            ran = []

            def today(*args, **kwargs):
                ran.extend(m.model_options["context_handler"] for m in (args[0], kwargs["high_res_model"]))
                return args[4], args[4]

            with self.subTest(wired=list(wired)), patch("luna_sampler.draft_pass") as settled, \
                    patch("luna_sampler.two_pass_sample", today), self.assertLogs(level="WARNING") as log:
                text = self.text(self.run_node(model=windowed(tiny_h3_model(), True, 3), **wired))
                settled.assert_not_called()
                self.assertEqual([(h.sequential_steps, h.freenoise) for h in ran], [(3, True)] * 2)
                self.assertIn("windows: the hand-over is as wired; the windows may ghost or jump", text)
                self.assertIn("the windows may ghost or jump", " ".join(log.output))

    def test_a_grid_the_causal_upscaler_cannot_take_stops_before_sampling(self):
        import luna_upscaler
        import luna_upscaler_2d
        causal = luna_upscaler_2d.CausalResizer(channels=32, in_blocks=2, out_blocks=2).eval()
        with patch.dict(luna_upscaler.MODEL_CACHE, {"custom": causal}), patch("luna_two_pass._pass_1") as first:
            with self.assertRaisesRegex(ValueError, "exactly 2"):
                self.run_node(upscaler_model="custom", lowres_scale=1.0)
            first.assert_not_called()

    def test_the_readout_names_the_route_and_what_it_leaves_out(self):
        with self.assertLogs(level="INFO") as log:      # the node draws no text on the canvas, so the console says it too
            text = self.text(self.run_node(total_steps=12, transition=8, handover_sigma=0.923077))
        self.assertIn("one by one to sigma 0.80, then blended", " ".join(log.output))
        for part in ("windows: 22 frames, overlap 5; one by one to sigma 0.80, then blended",
                     "pass 1 finishes the picture; pass 2 adds detail from sigma 0.8000, 4 steps",
                     "sound: pass 1, kept", "not used here: handover_sigma", "pass 1 size 32x32, final 64x64"):
            self.assertIn(part, text)
        self.assertNotIn("highres_denoise", text)

    def test_draft_and_finalize_name_their_windows(self):
        self.assertIn("then blended", self.text(self.run_node("draft")))
        self.assertIn("blended in every step", self.text(self.run_node("finalize")))


if __name__ == "__main__":
    unittest.main()
