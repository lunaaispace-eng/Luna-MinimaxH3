"""Clips in context windows (plans/2026-12-28-window-settle-plan.md): pass 1 finishes the picture before the lift."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import av_latent, tiny_h3_model  # noqa: E402

import comfy.context_windows as context_windows  # noqa: E402
from comfy.patcher_extension import WrappersMP  # noqa: E402
from luna_two_pass import draft_sigmas  # noqa: E402
from luna_windows import clip_windows, one_by_one, set_windows, windows_line  # noqa: E402

LONG = 17   # latent rows: three windows of 7 that share 2


def windowed(model, sequential=0, freenoise=True, schedule="standard_static"):
    """`model` behind ComfyUI's context windows node; the defaults are the node's own."""
    model = model.clone()
    model.model_options["context_handler"] = context_windows.IndexListContextHandler(
        context_windows.get_matching_context_schedule(schedule), context_windows.get_matching_fuse_method("pyramid"),
        context_length=7, context_overlap=2, dim=2, freenoise=freenoise, causal_window_fix=False,
        sequential_steps=sequential, sequential_carry=2)
    context_windows.create_prepare_sampling_wrapper(model)
    context_windows.create_sampler_sample_wrapper(model)
    return model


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
        self.assertIsNone(clip_windows(windowed(tiny_h3_model(), schedule="looped_uniform"), av_latent(t=LONG)))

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
        source = windowed(tiny_h3_model())
        for arm in (source.clone(), tiny_h3_model()):
            set_windows(arm, source.model_options["context_handler"], 0)
            for kind, key in ((WrappersMP.SAMPLER_SAMPLE, "ContextWindows_sampler_sample"),
                              (WrappersMP.PREPARE_SAMPLING, "ContextWindows_prepare_sampling")):
                self.assertEqual(len(arm.wrappers[kind][key]), 1)

    def test_the_line_names_frames_and_where_blending_starts(self):
        handler = windowed(tiny_h3_model()).model_options["context_handler"]
        sigmas = draft_sigmas(tiny_h3_model(shift=12.0), "simple", 8)
        self.assertEqual(windows_line(handler, sigmas, 6),
                         "windows: 22 frames, overlap 5; one by one to sigma 0.80, then blended")
        self.assertEqual(windows_line(handler, sigmas, 0), "windows: 22 frames, overlap 5; blended in every step")


if __name__ == "__main__":
    unittest.main()
