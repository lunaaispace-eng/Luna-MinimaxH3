"""The two-canvas engine, Luna-H3-ImageSampler on it and Luna-H3-ImageStudy (plans/h3-image-painter.md), on a tiny real H3
Image model, CPU only. The learned lift is replaced by a plain resize. Expected pictures come from the stock nodes wired by
hand (`by_hand`), not from the code under test.

Runs with the harness group (it needs ComfyUI in CPU mode, see AGENTS.md, Commands).
"""

import inspect
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import H3_IMAGE_GRID as GRID, empty_cond, image_latent, sampler, tiny_h3_image_model, tiny_h3_model  # noqa: E402

import torch  # noqa: E402

import comfy.ldm.minimax.model as h3  # noqa: E402
import comfy.patcher_extension  # noqa: E402
import comfy.samplers  # noqa: E402
import nodes  # noqa: E402
from comfy.k_diffusion import sampling as k_sampling  # noqa: E402
from comfy_execution.graph import ExecutionBlocker  # noqa: E402
from comfy_extras.nodes_custom_sampler import (BasicScheduler, Guider_Basic, Noise_RandomNoise,  # noqa: E402
                                               SamplerCustomAdvanced)

import h3_image_canvas as canvas  # noqa: E402
from h3_image_sampler import STUDY_ONLY, LunaH3ImageSampler  # noqa: E402
from h3_image_study import LunaH3ImageStudy  # noqa: E402

FINAL = (12, 8)          # latent cells; with study_mp below the study is 6 x 4
STUDY = (6, 4)
STUDY_MP = 6 * 4 * 256 / 1024 / 1024
UP = "a learned upscaler"
OUTER = comfy.patcher_extension.WrappersMP.OUTER_SAMPLE


def resize(z, hw):
    return torch.nn.functional.interpolate(z[:, :, 0].float(), size=tuple(hw), mode="bilinear")[:, :, None]


def plain_lift(z, hw, name):
    assert name == UP
    return resize(z, hw)


def custom(model, smp, sigmas, latent, seed):
    guider = Guider_Basic(model)
    guider.set_conds(empty_cond())
    return SamplerCustomAdvanced.execute(Noise_RandomNoise(seed), guider, smp, sigmas, latent).args


def simple(model):
    return BasicScheduler.execute(model, "simple", 6, 1.0).args[0]


def by_hand(model, name, stage, shift_study=1.0, shift_paint=1.0, final=FINAL, study=STUDY, seed=7, paint_seed=8):
    """The two passes on stock nodes: the study's denoised output, resized, then the rest of the painting's schedule."""
    low, high = canvas.shifted(model, shift_study), canvas.shifted(model, shift_paint)
    low_grid, high_grid = canvas.image_grid(low), canvas.image_grid(high)
    low_sigmas = torch.cat([simple(low)[:stage], torch.FloatTensor([low_grid[stage]])])
    high_sigmas = torch.cat([torch.FloatTensor([high_grid[stage]]), simple(high)[stage + 1:]])
    estimate = custom(low, sampler(name), low_sigmas, image_latent(*study), seed)[1]["samples"]
    lifted = lift(estimate, final, high)
    return custom(high, sampler(name), high_sigmas, {"samples": lifted}, paint_seed)[0]["samples"], estimate


def lift(estimate, final, model):
    """The lift in the model's own space, as luna_lift does it, with the plain resize."""
    fmt = model.get_model_object("latent_format")
    return fmt.process_out(resize(fmt.process_in(estimate), final)).to(estimate)


def paint(model, name="euler", stage="stage 2", final=FINAL, **kw):
    kw = {"noise_seed": 7, "upscaler_model": UP, "study_mp": STUDY_MP, **kw}
    return LunaH3ImageSampler.execute(model, empty_cond(), image_latent(*final), handover=stage, sampler_paint=name,
                                      sampler_study=name, **kw)


def study(model, name="euler", stage="stage 2", final=FINAL, **kw):
    kw = {"noise_seed": 7, "sampler_study": name, "shift_study": 1.0, "noise_study": 1.0, "shift_paint": 1.0,
          "upscaler_model": UP, "study_mp": STUDY_MP, "scheduler": "simple", "steps": 6, "rho": 0.0, "w_min": 0.5,
          "w_max": 1.0, **kw}
    return LunaH3ImageStudy.execute(model, empty_cond(), kw.pop("latent", image_latent(*final)), stage, **kw)


def ksampler(model, latent, name="euler", seed=8, steps=6, denoise=1.0):
    return nodes.KSampler().sample(model, seed, steps, 1.0, name, "simple", empty_cond(), empty_cond(), latent,
                                   denoise)[0]["samples"]


class HeadSpy:
    """Records every model call as (sigma, heads) while it is open."""

    def __enter__(self):
        self.calls, self._real, spy = [], h3.FinalLayer.forward, self

        def forward(layer, x, t, video, audio, sigma, schedule, grids):
            i = int((schedule - sigma).abs().argmin())
            following = schedule[min(i + 1, len(schedule) - 1)]
            start, stop = (min(range(len(grids[0])), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, following))
            start = min(start, len(grids[0]) - 2)
            spy.calls.append((sigma, list(range(start, max(stop, start + 1)))))
            return spy._real(layer, x, t, video, audio, sigma, schedule, grids)

        h3.FinalLayer.forward = forward
        return self

    def __exit__(self, *_):
        h3.FinalLayer.forward = self._real


class Base(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(canvas, "learned_latent_lift", plain_lift)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model = tiny_h3_image_model()


class StudySizeTests(unittest.TestCase):
    def px(self, w, h, mp=4.0):
        rows, cols = canvas.study_cells((h // 16, w // 16), mp)
        return cols * 16, rows * 16

    def test_every_size_of_a_shape_has_one_study(self):
        for w, h in ((3360, 5024), (2304, 3456), (2816, 4224), (3264, 4896)):
            self.assertEqual(self.px(w, h), (1664, 2496))
        for w, h in ((5472, 3072), (3840, 2176)):
            self.assertEqual(self.px(w, h), (2720, 1536))
        self.assertEqual(self.px(3072, 5472), (1536, 2720))
        self.assertEqual(self.px(4096, 4096), (2048, 2048))

    def test_the_makers_sizes_stretch_under_one_percent(self):
        for w, h in ((4096, 4096), (4736, 3552), (5024, 3360), (5472, 3072), (6272, 2688), (4576, 3648)):
            for a, b in ((w, h), (h, w)):
                sw, sh = self.px(a, b)
                self.assertEqual((sw % 32, sh % 32), (0, 0))
                self.assertLess(abs((a / sw) / (b / sh) - 1), 0.01)

    def test_an_unnamed_shape_keeps_its_own_ratio(self):
        w, h = self.px(1888, 4000)
        self.assertLess(abs((w / h) / (1888 / 4000) - 1), 0.03)

    def test_a_final_no_larger_than_the_study_needs_none(self):
        self.assertFalse(canvas.needs_study((156, 104), (156, 104)))
        self.assertFalse(canvas.needs_study((200, 104), (156, 104)))
        self.assertTrue(canvas.needs_study((216, 144), (156, 104)))


class PartTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_h3_image_model()

    def test_the_grid_splits_exactly(self):
        schedule = canvas.schedule_for(self.model, canvas.H3_GRID, 99, GRID)
        for k in range(1, 6):
            self.assertTrue(torch.equal(canvas.study_part(schedule, GRID, k), torch.FloatTensor(GRID[:k + 1])))
            self.assertTrue(torch.equal(canvas.paint_part(schedule, GRID, k), torch.FloatTensor(GRID[k:])))

    def test_simple_keeps_its_six_strokes_under_every_shift(self):
        for shift in (0.5, 1.0, 1.4, 1.75, 3.0, 5.0):
            model = canvas.shifted(self.model, shift)
            grid = canvas.image_grid(model)
            schedule = canvas.schedule_for(model, "simple", 6, grid)
            for k in range(1, 6):
                low, high = canvas.study_part(schedule, grid, k), canvas.paint_part(schedule, grid, k)
                self.assertEqual((len(low) - 1, len(high) - 1), (k, 6 - k), (shift, k))
                self.assertAlmostEqual(float(low[-1]), grid[k], places=6)
                self.assertAlmostEqual(float(high[0]), grid[k], places=6)
                self.assertEqual(float(high[-1]), 0.0)

    def test_other_schedules_keep_to_their_own_side(self):
        for name in ("beta", "sgm_uniform", "normal", "ddim_uniform", "linear_quadratic", "kl_optimal"):
            for steps in (6, 8, 20):
                schedule = canvas.schedule_for(self.model, name, steps, GRID)
                for k in (2, 3):
                    low, high = canvas.study_part(schedule, GRID, k), canvas.paint_part(schedule, GRID, k)
                    self.assertTrue(canvas.descends(low.tolist()) and canvas.descends(high.tolist()), (name, steps, k))
                    self.assertAlmostEqual(float(low[-1]), GRID[k], places=6)
                    self.assertAlmostEqual(float(high[0]), GRID[k], places=6)

    def test_grid_position(self):
        for k, g in enumerate(GRID):
            self.assertAlmostEqual(canvas.grid_position(g, GRID), k, places=9)
        self.assertAlmostEqual(canvas.grid_position((GRID[3] + GRID[4]) / 2, GRID), 3.5, places=9)

    def test_a_pass_without_strokes_is_refused(self):
        with self.assertRaises(ValueError):
            canvas.paint_part([1.0, 0.95, 0.9], GRID, 4)
        with self.assertRaises(ValueError):
            canvas.study_part([0.5, 0.2, 0.0], GRID, 2)
        with self.assertRaises(ValueError):
            canvas.study_part([1.0, 0.9, 0.9, 0.0], GRID, 2)

    def test_stage_names(self):
        self.assertEqual([canvas.stage_number(h) for h in canvas.HANDOVERS], [0, 1, 2, 3, 4, 5])
        self.assertEqual(canvas.stage_number(None), 0)
        for bad in ("stage 6", "stage 0", "soon"):
            with self.assertRaises(ValueError):
                canvas.stage_number(bad)


class ShiftTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_h3_image_model()

    def test_one_is_the_model_itself(self):
        self.assertIs(canvas.shifted(self.model, 1.0), self.model)

    def test_the_grid_and_the_heads_move_together(self):
        model = canvas.shifted(self.model, 1.75)
        grid = canvas.image_grid(model)
        for got, want in zip(grid, (1.0, 0.98119, 0.93249, 0.84, 0.66615, 0.34581, 0.0)):
            self.assertAlmostEqual(got, want, places=4)
        self.assertEqual(canvas.image_grid(self.model), GRID)                      # the model it came from is untouched
        sigmas = canvas.schedule_for(model, "simple", 6, grid)
        with HeadSpy() as spy:
            canvas.sample(model, empty_cond(), image_latent(8, 8), sampler("euler"), sigmas, 7)
        self.assertEqual([heads for _, heads in spy.calls], [[0], [1], [2], [3], [4], [5]])

    def test_a_shift_replaces_another_never_stacks(self):
        twice = canvas.shifted(canvas.shifted(self.model, 3.0), 1.75)
        self.assertEqual(canvas.image_grid(twice), canvas.image_grid(canvas.shifted(self.model, 1.75)))

    def test_one_keeps_another_nodes_shift(self):
        other = canvas.shifted(self.model, 3.0)
        self.assertEqual(canvas.image_grid(canvas.shifted(other, 1.0)), canvas.image_grid(other))

    def test_a_video_model_is_refused(self):
        with self.assertRaises(ValueError):
            canvas.shifted(tiny_h3_model(), 1.75)


class NoiseTests(unittest.TestCase):
    def test_the_list_is_what_the_samplers_do(self):
        model = tiny_h3_image_model()
        sigmas = canvas.schedule_for(model, "simple", 6, GRID)
        found = []
        for name in comfy.samplers.KSAMPLER_NAMES:
            function = getattr(k_sampling, f"sample_{name}")
            if name == "dpm_fast" or "s_noise" not in inspect.signature(function).parameters:
                continue
            a, b = (canvas.sample(model, empty_cond(), image_latent(8, 8), comfy.samplers.ksampler(name, {"s_noise": v}),
                                  sigmas, 7)["samples"] for v in (1.0, 0.5))
            if not torch.equal(a, b):
                found.append(name)
        self.assertEqual(sorted(found), sorted(canvas.NOISE_SAMPLERS))

    def test_one_is_the_stock_sampler_and_the_dial_works(self):
        model = tiny_h3_image_model()
        sigmas = canvas.schedule_for(model, "simple", 6, GRID)
        run = lambda s: canvas.sample(model, empty_cond(), image_latent(8, 8), s, sigmas, 7)["samples"]  # noqa: E731
        for name in comfy.samplers.KSAMPLER_NAMES:
            stock = run(sampler(name))
            self.assertTrue(torch.equal(run(canvas.named_sampler(name, 1.0)), stock), name)
            self.assertEqual(torch.equal(run(canvas.named_sampler(name, 0.8)), stock), not canvas.adds_noise(name), name)


class FrontendTests(unittest.TestCase):
    def test_the_frontend_knows_the_same_samplers(self):
        text = (Path(__file__).resolve().parents[1] / "web" / "luna_h3_image_canvas.mjs").read_text(encoding="utf8")
        block = text[text.index("NOISE_SAMPLERS = ["):]
        self.assertEqual(re.findall(r'"([a-z0-9_]+)"', block[:block.index("]")]), list(canvas.NOISE_SAMPLERS))


class SamplerTests(Base):
    def test_it_is_the_two_passes_wired_by_hand(self):
        for name in ("euler", "lcm", "euler_ancestral", "dpmpp_2m", "res_multistep"):
            for stage, low, high in ((2, 1.0, 1.0), (3, 1.75, 1.0), (2, 1.4, 1.75)):
                want, estimate = by_hand(self.model, name, stage, low, high)
                out = paint(self.model, name, f"stage {stage}", shift_study=low, shift_paint=high)
                self.assertTrue(torch.equal(out.args[0]["samples"], want), (name, stage, low, high))
                self.assertTrue(torch.equal(out.args[1]["samples"], estimate), (name, stage, low, high))

    def test_every_stroke_gets_one_head_at_every_handover(self):
        for k in range(1, 6):
            for low, high in ((1.0, 1.0), (1.75, 1.0), (1.0, 1.75), (1.4, 2.5)):
                with HeadSpy() as spy:
                    paint(self.model, "euler", f"stage {k}", shift_study=low, shift_paint=high)
                self.assertEqual([heads for _, heads in spy.calls], [[i] for i in range(6)], (k, low, high))

    def test_the_study_does_not_depend_on_the_final_size(self):
        first = paint(self.model, "lcm", final=(12, 8)).args[1]["samples"]
        second = paint(self.model, "lcm", final=(18, 12)).args[1]["samples"]
        self.assertEqual(tuple(first.shape[-2:]), STUDY)
        self.assertTrue(torch.equal(first, second))

    def test_a_call_from_before_the_study_is_one_canvas_as_stock(self):
        old = LunaH3ImageSampler.execute(self.model, empty_cond(), image_latent(*FINAL), sampler("euler"), "simple", 6, 7, "core")
        stock = custom(self.model, sampler("euler"), simple(self.model), image_latent(*FINAL), 7)[0]["samples"]
        self.assertTrue(torch.equal(old.args[0]["samples"], stock))
        self.assertIsInstance(old.args[1], ExecutionBlocker)

    def test_off_is_stock_and_needs_no_upscaler(self):
        stock = custom(self.model, sampler("euler"), simple(self.model), image_latent(*FINAL), 7)[0]["samples"]
        with mock.patch.object(canvas, "learned_latent_lift", side_effect=AssertionError("loaded")):
            out = paint(self.model, "euler", "off", upscaler_model="none")
        self.assertTrue(torch.equal(out.args[0]["samples"], stock))

    def test_the_old_ids_are_there_and_only_the_wires_are_required(self):
        inputs = LunaH3ImageSampler.GET_SCHEMA().inputs
        self.assertEqual([i.id for i in inputs if not i.optional], ["model", "positive", "latent"])
        self.assertTrue({"sampler", "scheduler", "steps", "noise_seed", "head_rule", "lcm_noise"} <= {i.id for i in inputs})

    def test_the_frontend_knows_the_order_and_what_is_advanced(self):
        text = (Path(__file__).resolve().parents[1] / "web" / "luna_h3_image_canvas.mjs").read_text(encoding="utf8")
        for cls in (LunaH3ImageSampler, LunaH3ImageStudy):
            schema = cls.GET_SCHEMA()
            block = text[text.index(f'"{schema.node_id}": ['):]
            listed = re.findall(r'"([a-z_]+)"', block[block.index("["):block.index("]")])
            self.assertEqual(listed, [i.id for i in schema.inputs if getattr(i, "advanced", None)])

    def test_a_small_final_is_one_canvas(self):
        out = paint(self.model, "euler", final=STUDY)
        self.assertTrue(torch.equal(out.args[0]["samples"],
                                    custom(self.model, sampler("euler"), simple(self.model), image_latent(*STUDY), 7)[0]["samples"]))

    def test_study_only_finishes_the_small_canvas(self):
        out = paint(self.model, "euler", mode=STUDY_ONLY, shift_study=1.75)
        low = canvas.shifted(self.model, 1.75)
        want = custom(low, sampler("euler"), simple(low), image_latent(*STUDY), 7)[0]["samples"]
        self.assertTrue(torch.equal(out.args[0]["samples"], want))
        self.assertTrue(out.args[1][canvas.STUDY_KEY]["finished"])

    def test_a_wired_study_gives_the_same_painting(self):
        whole = paint(self.model, "lcm", "stage 3")
        again = paint(self.model, "lcm", "stage 3", study_in=whole.args[1])
        self.assertTrue(torch.equal(whole.args[0]["samples"], again.args[0]["samples"]))
        loaded = {"samples": whole.args[1]["samples"]}                             # Save Latent drops what it says of itself
        self.assertTrue(torch.equal(paint(self.model, "lcm", "stage 3", study_in=loaded).args[0]["samples"],
                                    whole.args[0]["samples"]))
        other = paint(self.model, "lcm", "stage 3", study_in=whole.args[1], noise_seed=99)
        self.assertFalse(torch.equal(other.args[0]["samples"], whole.args[0]["samples"]))

    def test_a_study_that_does_not_fit_is_refused(self):
        made = paint(self.model, "euler", "stage 3").args[1]
        for kw in ({"stage": "stage 2", "study_in": made}, {"stage": "off", "study_in": made},
                   {"study_in": paint(self.model, "euler", mode=STUDY_ONLY).args[1]},
                   {"study_in": {"samples": torch.zeros(1, 24, 1, *FINAL)}},
                   {"study_in": {"samples": torch.zeros(1, 16, 6, 4)}},
                   {"mode": STUDY_ONLY, "study_in": made}):
            with self.assertRaises(ValueError, msg=str(list(kw))):
                paint(self.model, "euler", **kw)

    def test_what_two_canvases_cannot_take_is_refused(self):
        run = lambda latent, **kw: LunaH3ImageSampler.execute(  # noqa: E731
            self.model, empty_cond(), latent, handover="stage 2", study_mp=STUDY_MP, **{"upscaler_model": UP, **kw})
        with self.assertRaises(ValueError):
            run({**image_latent(*FINAL), "noise_mask": torch.ones(1, 1, *FINAL)})
        with self.assertRaises(ValueError):
            run({"samples": torch.ones(1, 24, 1, *FINAL)})
        for kw in ({"upscaler_model": "none"}, {"upscaler_model": None}, {"rho": 0.5}):
            with self.assertRaises(ValueError):
                run(image_latent(*FINAL), **kw)

    def test_the_noise_dials_reach_their_own_pass(self):
        base = paint(self.model, "lcm", "stage 2")
        low = paint(self.model, "lcm", "stage 2", noise_study=0.8)
        high = paint(self.model, "lcm", "stage 2", lcm_noise=0.8)
        self.assertFalse(torch.equal(base.args[1]["samples"], low.args[1]["samples"]))
        self.assertTrue(torch.equal(base.args[1]["samples"], high.args[1]["samples"]))
        self.assertFalse(torch.equal(base.args[0]["samples"], high.args[0]["samples"]))

    def test_wired_samplers_take_the_menus_place(self):
        want = paint(self.model, "euler", "stage 2").args[0]["samples"]
        got = paint(self.model, "lcm", "stage 2", sampler=sampler("euler"), sampler_for_study=sampler("euler"), lcm_noise=0.5)
        self.assertTrue(torch.equal(got.args[0]["samples"], want))
        self.assertIn("set by wired sampler", got.ui.as_dict()["text"][0])

    def test_a_study_prompt_is_the_studys_alone(self):
        other = [[torch.ones((1, 2, 8)), {}]]
        base, changed = paint(self.model, "euler"), paint(self.model, "euler", positive_study=other)
        self.assertFalse(torch.equal(base.args[1]["samples"], changed.args[1]["samples"]))
        got = paint(self.model, "euler", positive_study=other, study_in=base.args[1])
        self.assertTrue(torch.equal(got.args[0]["samples"], base.args[0]["samples"]))

    def test_by_stage_runs_both_passes_and_matches_on_the_grid(self):
        kw = {"scheduler": canvas.H3_GRID, "scheduler_study": canvas.H3_GRID, "shift_study": 1.75}
        a = paint(self.model, "euler", "stage 3", head_rule="core", **kw).args[0]["samples"]
        b = paint(self.model, "euler", "stage 3", head_rule="by stage", **kw).args[0]["samples"]
        self.assertTrue(torch.equal(a, b))

    def test_a_rerun_and_the_model_afterwards(self):
        before = custom(self.model, sampler("euler"), simple(self.model), image_latent(*FINAL), 7)[0]["samples"]
        a = paint(self.model, "lcm", "stage 3", shift_study=1.75).args[0]["samples"]
        b = paint(self.model, "lcm", "stage 3", shift_study=1.75).args[0]["samples"]
        self.assertTrue(torch.equal(a, b))
        after = custom(self.model, sampler("euler"), simple(self.model), image_latent(*FINAL), 7)[0]["samples"]
        self.assertTrue(torch.equal(before, after))

    def test_the_readout_shows_both_sigmas_and_every_head(self):
        text = paint(self.model, "euler", "stage 2", shift_study=1.75).ui.as_dict()["text"][0]
        for part in ("0.9325 -> 0.8875", "1.0000 h1", "h2", "0.8875 h3", "0.7500 h4", "h6", "its noise has no dial"):
            self.assertIn(part, text)


class StudyNodeTests(Base):
    def test_a_plain_ksampler_paints_the_rest(self):
        for name in ("euler", "lcm", "euler_ancestral", "dpmpp_2m", "res_multistep"):
            for stage, low, high in ((2, 1.0, 1.0), (3, 1.75, 1.0), (2, 1.4, 1.75)):
                want, _ = by_hand(self.model, name, stage, low, high)
                model, positive, latent, sigmas, made = study(self.model, name, f"stage {stage}", shift_study=low,
                                                              shift_paint=high).args
                self.assertTrue(torch.equal(ksampler(model, latent, name), want), (name, stage, low, high))
                self.assertTrue(torch.equal(custom(model, sampler(name), sigmas, latent, 8)[0]["samples"], want))
                self.assertTrue(torch.equal(custom(model, sampler(name), simple(model), latent, 8)[0]["samples"], want))

    def test_it_is_the_samplers_own_painting(self):
        whole = paint(self.model, "lcm", "stage 3", shift_study=1.75)
        model, _, latent, _, made = study(self.model, "lcm", "stage 3", shift_study=1.75).args
        self.assertTrue(torch.equal(made["samples"], whole.args[1]["samples"]))
        self.assertTrue(torch.equal(ksampler(model, latent, "lcm"), whole.args[0]["samples"]))

    def test_the_ksampler_runs_only_the_remaining_strokes(self):
        for k in range(1, 6):
            model, _, latent, _, _ = study(self.model, "euler", f"stage {k}", shift_study=1.75).args
            with HeadSpy() as spy:
                ksampler(model, latent)
            self.assertEqual([heads for _, heads in spy.calls], [[i] for i in range(k, 6)])
            self.assertAlmostEqual(spy.calls[0][0], GRID[k], places=6)

    def test_ksampler_advanced_and_a_later_pass_are_left_alone(self):
        model, _, latent, _, _ = study(self.model, "euler", "stage 2").args
        with HeadSpy() as spy:
            nodes.KSamplerAdvanced().sample(model, "enable", 8, 6, 1.0, "euler", "simple", empty_cond(), empty_cond(), latent,
                                            2, 10000, "disable")
        self.assertEqual([heads for _, heads in spy.calls], [[2], [3], [4], [5]])
        with HeadSpy() as spy:
            ksampler(model, {"samples": torch.ones(1, 24, 1, *FINAL)}, steps=2, denoise=0.33)
        self.assertEqual(len(spy.calls), 2)

    def test_what_cannot_work_says_so(self):
        model, _, latent, _, _ = study(self.model, "euler", "stage 3").args
        with self.assertRaises(ValueError):
            ksampler(model, image_latent(*FINAL))                                  # the empty canvas wired by mistake
        with self.assertRaises(ValueError):
            ksampler(model, latent, steps=5, denoise=5 / 6)                        # starts between the top and the handover
        with self.assertRaises(ValueError):
            study(model, "euler", "stage 2")                                       # a study on a model that has one
        with self.assertRaises(ValueError):
            paint(model, "euler", "stage 2")

    def test_the_steps_shown_count_the_whole_schedule(self):
        model, _, latent, _, _ = study(self.model, "euler", "stage 2").args
        seen = []
        guider = Guider_Basic(model)
        guider.set_conds(empty_cond())
        guider.sample(torch.randn(1, 24, 1, *FINAL), latent["samples"], sampler("euler"), simple(model),
                      callback=lambda i, x0, x, total: seen.append((i, total)), seed=8)
        self.assertEqual(seen, [(2, 6), (3, 6), (4, 6), (5, 6)])

    def test_off_and_a_small_final_pass_everything_through(self):
        for kw in ({"stage": "off"}, {"final": STUDY}):
            model, positive, latent, sigmas, made = study(self.model, "euler", **kw).args
            self.assertIs(model, self.model)
            self.assertEqual(int(torch.count_nonzero(latent["samples"])), 0)
            self.assertTrue(torch.equal(sigmas, simple(self.model)))
            self.assertIsInstance(made, ExecutionBlocker)

    def test_the_models_that_came_in_are_untouched(self):
        study(self.model, "euler", "stage 2", shift_study=1.75, shift_paint=1.4)
        self.assertEqual(self.model.get_wrappers(OUTER, canvas.START_KEY), [])
        self.assertEqual(canvas.image_grid(self.model), GRID)

    def test_a_wired_study(self):
        first = study(self.model, "lcm", "stage 3").args
        again = study(self.model, "lcm", "stage 3", study_in=first[4]).args
        self.assertTrue(torch.equal(first[2]["samples"], again[2]["samples"]))
        with self.assertRaises(ValueError):
            study(self.model, "lcm", "stage 2", study_in=first[4])


if __name__ == "__main__":
    unittest.main()
