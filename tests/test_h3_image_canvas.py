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


class CausalImageTests(unittest.TestCase):
    def test_both_image_nodes_require_exact_double_and_lift_one_frame(self):
        import luna_upscaler as up
        import luna_upscaler_2d as up2
        model = up2.CausalResizer(channels=32, in_blocks=2, out_blocks=2).eval()
        with mock.patch.dict(up.MODEL_CACHE, {UP: model}):
            for node in (paint, study):
                with mock.patch.object(canvas, "paint_study") as first, self.assertRaisesRegex(ValueError, "exactly 2"):
                    node(tiny_h3_image_model(), final=(18, 12))
                first.assert_not_called()
                with mock.patch.object(canvas, "learned_latent_lift", wraps=up.learned_latent_lift) as lift_call:
                    node(tiny_h3_image_model())
                    lift_call.assert_called_once()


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

    def test_a_call_that_names_nothing_still_runs_on_lcm_simple_and_no_shift(self):
        old = LunaH3ImageSampler.execute(self.model, empty_cond(), image_latent(*FINAL), noise_seed=7)
        stock = custom(self.model, sampler("lcm"), simple(self.model), image_latent(*FINAL), 7)[0]["samples"]
        self.assertTrue(torch.equal(old.args[0]["samples"], stock))

    def test_both_nodes_open_on_the_kept_settings(self):
        kept = {"handover": "stage 2", "sampler_study": "euler", "sampler_paint": "euler", "shift_study": 1.75, "shift_paint": 1.75,
                "study_mp": 8.0, "scheduler_study": "h3 grid", "scheduler": "h3 grid", "head_rule": "core", "rho": 0.0}
        for cls, least in ((LunaH3ImageSampler, 10), (LunaH3ImageStudy, 7)):
            opens = {i.id: i.default for i in cls.GET_SCHEMA().inputs if i.id in kept}
            self.assertGreaterEqual(len(opens), least, cls.__name__)
            self.assertEqual(opens, {k: kept[k] for k in opens}, cls.__name__)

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


DM = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
GRID_175 = [1.75 * g / (1 + 0.75 * g) for g in GRID]
ALEX = {3: 0.25, 4: 0.49, 5: 0.05}                                                 # H3-ImageSigmaFix's defaults, step from 0
KEPT = {"scheduler": canvas.H3_GRID, "scheduler_study": canvas.H3_GRID, "shift_study": 1.75, "shift_paint": 1.75}


def alex(grid, calm=1.0):
    """Alex240z's formula on a grid, step by step: what the model is told."""
    return [g + calm * ALEX.get(k, 0.0) * (grid[k - 1] - g) if k else g for k, g in enumerate(grid[:-1])]


class ToldSpy:
    """Records the sigma the model's blocks are told, call by call."""

    def __enter__(self):
        self.calls, self._real, spy = [], h3.MiniMaxH3ImageModel._forward, self

        def forward(model, x, timestep, *args, **kwargs):
            spy.calls.append(float(timestep.flatten()[0]) / 1000.0)
            return spy._real(model, x, timestep, *args, **kwargs)

        h3.MiniMaxH3ImageModel._forward = forward
        return self

    def __exit__(self, *_):
        h3.MiniMaxH3ImageModel._forward = self._real


def told_by_table(model, grid, told):
    """A stock clone told `told[k]` on stroke k, made without the code under test. For amounts under half, where core's
    own head choice stays."""
    patched = model.clone()

    def tell(executor, x, timestep, *args, **kwargs):
        k = min(range(len(grid)), key=lambda j: abs(grid[j] - float(timestep.flatten()[0]) / 1000.0))
        return executor(x, torch.full_like(timestep, told[k] * 1000.0) if k in ALEX else timestep, *args, **kwargs)

    patched.add_wrapper_with_key(DM, "table", tell)
    return patched


class CalmTests(Base):
    def setUp(self):
        super().setUp()
        # The tiny model hardly looks at its timestep (a picture moves by 6e-6): make it look, or no picture proves anything.
        generator = torch.Generator(device="cpu").manual_seed(3)
        with torch.no_grad():
            for name, parameter in self.model.model.diffusion_model.named_parameters():
                if name.startswith("time_embedder") or "adaln_proj" in name:
                    parameter.normal_(mean=0.0, std=0.7, generator=generator)

    def near(self, got, want, places=6):
        self.assertEqual(len(got), len(want), (got, want))
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, places=places, msg=(got, want))

    def test_on_the_grid_it_is_alexs_formula(self):
        for grid in (GRID, GRID_175):
            for calm in (0.3, 1.0, 1.5, 2.0):
                self.near([canvas.told_sigma(g, grid, calm) for g in grid[:-1]], alex(grid, calm), 12)
        for told, readme in zip((canvas.told_sigma(g, GRID_175, 1.0) for g in GRID_175[3:6]), (0.863, 0.751, 0.362)):
            self.assertAlmostEqual(told, readme, delta=0.0006)                     # the numbers Alex240z's README gives

    def test_the_first_strokes_the_end_and_zero_are_untouched(self):
        for grid in (GRID, GRID_175):
            for g in (*grid[:3], 0.0):
                for s in (g, float(torch.tensor(g, dtype=torch.float32) * 1000.0) / 1000.0):
                    self.assertEqual(canvas.told_sigma(s, grid, 2.0), s)
            for i in range(101):
                self.assertEqual(canvas.told_sigma(i / 100, grid, 0.0), i / 100)

    def test_between_grid_points_it_is_never_cleaner_and_keeps_the_order(self):
        for grid in (GRID, GRID_175):
            for calm in (0.5, 1.0, 2.0):
                last = -1.0
                for i in range(2001):
                    s = i / 2000
                    told = canvas.told_sigma(s, grid, calm)
                    self.assertTrue(s <= told <= 1.0, (s, told))
                    self.assertGreaterEqual(told, last - 2e-3, (s, calm))           # the snap to a grid point is a tiny step
                    last = told
        half = (GRID[3] + GRID[4]) / 2                                             # half-way between 0.25 and 0.49: 0.37
        self.assertAlmostEqual(canvas.told_sigma(half, GRID, 1.0), GRID[3] + (0.5 - 0.37) * (GRID[4] - GRID[3]), places=12)

    def test_the_strokes_are_told_by_stage_at_every_handover(self):
        for handover in canvas.HANDOVERS:
            with ToldSpy() as spy:
                paint(self.model, "euler", handover, calm=1.0, **KEPT)
            self.near(spy.calls, alex(GRID_175))
        with ToldSpy() as spy:
            paint(self.model, "euler", mode=STUDY_ONLY, calm=1.0, **KEPT)
        self.near(spy.calls, alex(GRID_175))

    def test_simple_at_six_steps_is_told_the_same(self):
        with ToldSpy() as spy:
            paint(self.model, "euler", "stage 2", calm=1.0, shift_study=1.75, shift_paint=1.75)
        self.near(spy.calls, alex(GRID_175), 2)

    def test_each_pass_goes_by_its_own_shift(self):
        with ToldSpy() as spy:
            paint(self.model, "euler", "stage 4", calm=1.0, **{**KEPT, "shift_paint": 1.0})
        self.near(spy.calls, alex(GRID_175)[:4] + alex(GRID)[4:])

    def test_the_picture_is_the_stock_passes_told_by_a_table(self):
        low = told_by_table(canvas.shifted(self.model, 1.75), GRID_175, alex(GRID_175))
        for name in ("euler", "lcm", "euler_ancestral"):
            want = custom(low, sampler(name), torch.FloatTensor(GRID_175), image_latent(*FINAL), 7)[0]["samples"]
            got = paint(self.model, name, "off", calm=1.0, **KEPT).args[0]["samples"]
            self.assertTrue(torch.allclose(got, want, rtol=0, atol=1e-5), name)    # float32 on values up to 9
            plain = paint(self.model, name, "off", **KEPT).args[0]["samples"]
            self.assertGreater(float((got - plain).abs().max()), 1e-2, name)       # and it does something

    def test_the_heads_are_the_true_sigmas(self):
        for rule in ("core", "by stage"):
            for calm in (1.0, 2.0):                                                # at 2 the told sigma is nearer the stroke before
                with HeadSpy() as spy:
                    paint(self.model, "euler", "stage 2", head_rule=rule, calm=calm, **KEPT)
                self.assertEqual([heads for _, heads in spy.calls], [[i] for i in range(6)], (rule, calm))

    def test_by_stage_and_core_agree_on_the_grid(self):
        for calm in (1.0, 2.0):
            a, b = (paint(self.model, "euler", "stage 2", head_rule=r, calm=calm, **KEPT).args[0]["samples"]
                    for r in ("core", "by stage"))
            self.assertTrue(torch.equal(a, b), calm)

    def test_by_stage_off_the_grid_weighs_the_true_stroke(self):
        kw = {"scheduler": "simple", "steps": 10, "scheduler_study": "simple", "steps_study": 10, "shift_paint": 1.75,
              "shift_study": 1.75}
        for handover, mode in (("off", "paint"), ("stage 2", "paint"), ("stage 5", "paint"), ("off", STUDY_ONLY)):
            runs = []
            for calm in (0.0, 2.0):
                with HeadSpy() as spy:
                    paint(self.model, "euler", handover, mode=mode, head_rule="by stage", calm=calm, **kw)
                runs.append([heads for _, heads in spy.calls])
            self.assertGreater(len(runs[0]), 10)                                   # some strokes take two heads
            self.assertEqual(runs[0], runs[1], (handover, mode))

    def test_zero_is_the_picture_without_the_dial(self):
        self.assertIs(canvas.calmed(self.model, 0.0), self.model)
        for handover in ("off", "stage 2"):
            a = paint(self.model, "lcm", handover, **KEPT)
            b = paint(self.model, "lcm", handover, calm=0.0, **KEPT)
            self.assertTrue(torch.equal(a.args[0]["samples"], b.args[0]["samples"]))
            self.assertNotIn("calm", b.ui.as_dict()["text"][0])

    def test_on_the_six_strokes_the_study_does_not_change_until_the_handover_is_past_stage_3(self):
        for stage, same in (("stage 1", True), ("stage 2", True), ("stage 3", True), ("stage 4", False), ("stage 5", False)):
            a, b = (paint(self.model, "euler", stage, calm=c, **KEPT).args for c in (0.0, 1.0))
            self.assertEqual(torch.equal(a[1]["samples"], b[1]["samples"]), same, stage)
            self.assertFalse(torch.equal(a[0]["samples"], b[0]["samples"]), stage)

    def test_at_stage_1_and_2_no_scheduler_or_sampler_changes_the_study(self):
        for stage in ("stage 1", "stage 2"):
            for name, scheduler, steps in (("euler", "simple", 10), ("euler", "beta", 20), ("dpm_2", canvas.H3_GRID, 6)):
                kw = {**KEPT, "scheduler_study": scheduler, "steps_study": steps}
                a, b = (paint(self.model, name, stage, calm=c, **kw).args[1]["samples"] for c in (0.0, 2.0))
                self.assertTrue(torch.equal(a, b), (stage, name, scheduler, steps))

    def test_the_study_node_carries_it_to_any_sampler(self):
        for handover, start in (("off", 0), ("stage 2", 2), ("stage 4", 4)):
            kw = {"scheduler": canvas.H3_GRID, "shift_study": 1.75, "shift_paint": 1.75}
            model, _, latent, sigmas, _ = study(self.model, "euler", handover, calm=1.0, **kw).args
            with ToldSpy() as spy:
                custom(model, sampler("euler"), sigmas, latent, 8)
            self.near(spy.calls, alex(GRID_175)[start:])
            with ToldSpy() as spy:
                ksampler(model, latent)
            self.near(spy.calls, alex(GRID_175)[start:], 2)

    def test_the_study_node_tells_its_own_study(self):
        kw = {"scheduler": canvas.H3_GRID, "shift_study": 1.75, "shift_paint": 1.75}
        with ToldSpy() as spy:
            study(self.model, "euler", "stage 5", calm=1.0, **kw)
        self.near(spy.calls, alex(GRID_175)[:5])

    def test_the_study_node_is_the_samplers_own_painting(self):
        whole = paint(self.model, "lcm", "stage 4", calm=1.0, shift_study=1.75, shift_paint=1.75)
        model, _, latent, _, made = study(self.model, "lcm", "stage 4", calm=1.0, shift_study=1.75, shift_paint=1.75).args
        self.assertTrue(torch.equal(made["samples"], whole.args[1]["samples"]))
        self.assertTrue(torch.equal(ksampler(model, latent, "lcm"), whole.args[0]["samples"]))

    def test_it_replaces_never_stacks_and_zero_keeps_what_is_there(self):
        once = canvas.calmed(self.model, 0.5)
        twice = canvas.calmed(once, 1.0)
        self.assertEqual([w.calm for w in twice.get_wrappers(DM, canvas.CALM_KEY)], [1.0])
        self.assertEqual([w.calm for w in canvas.calmed(once, 0.0).get_wrappers(DM, canvas.CALM_KEY)], [0.5])
        self.assertEqual(canvas.calm_of(once), 0.5)
        self.assertEqual(self.model.get_wrappers(DM, canvas.CALM_KEY), [])         # the model it came from is untouched

    def test_a_model_from_the_study_node_into_the_sampler_by_stage(self):
        model = study(self.model, "euler", "off", calm=2.0, scheduler=canvas.H3_GRID, shift_paint=1.75).args[0]
        with HeadSpy() as heads, ToldSpy() as told:
            out = paint(model, "euler", "off", head_rule="by stage", **{**KEPT, "shift_paint": 1.0})
        self.assertEqual([h for _, h in heads.calls], [[i] for i in range(6)])
        self.near(told.calls, alex(GRID_175, 2.0))
        self.assertIn("calm 2.00", out.ui.as_dict()["text"][0])

    def test_the_model_afterwards_and_after_an_error(self):
        layer = self.model.model.diffusion_model.final_layer
        before = custom(self.model, sampler("euler"), simple(self.model), image_latent(*FINAL), 7)[0]["samples"]
        paint(self.model, "euler", "stage 2", calm=1.0, head_rule="by stage", **KEPT)
        self.assertNotIn("forward", layer.__dict__)
        real, calls = h3.FinalLayer.forward, []

        def stops_on_stroke_four(*args):
            calls.append(1)
            if len(calls) == 4:
                raise RuntimeError("stop")
            return real(*args)

        with mock.patch.object(h3.FinalLayer, "forward", stops_on_stroke_four):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                paint(self.model, "euler", "off", calm=1.0, **KEPT)
        self.assertNotIn("forward", layer.__dict__)
        after = custom(self.model, sampler("euler"), simple(self.model), image_latent(*FINAL), 7)[0]["samples"]
        self.assertTrue(torch.equal(before, after))

    def test_a_patch_that_hides_the_heads_is_refused(self):
        patched = self.model.clone()
        patched.add_object_patch("diffusion_model.final_layer.forward", object())
        with self.assertRaisesRegex(ValueError, "calm cannot reach"):
            paint(patched, "euler", "off", calm=0.5)
        with self.assertRaisesRegex(ValueError, "calm cannot reach"):
            study(patched, "euler", "off", calm=0.5)

    def test_another_number_of_strokes_is_refused(self):
        five = tiny_h3_image_model(grid=[1.0, 0.9, 0.75, 0.5, 0.2, 0.0])
        with self.assertRaisesRegex(ValueError, "six strokes"):
            canvas.calmed(five, 1.0)

    def test_the_readout_says_what_the_strokes_are_told(self):
        want = [f"{g:.4f} told {t:.4f}" for g, t in list(zip(GRID_175, alex(GRID_175)))[3:]]
        one = paint(self.model, "euler", "stage 2", calm=1.0, **KEPT).ui.as_dict()["text"][0]
        two = study(self.model, "euler", "stage 2", calm=1.0, scheduler=canvas.H3_GRID, shift_paint=1.75).ui.as_dict()["text"][0]
        for text in (one, two):
            for part in ("calm 1.00: no stroke of this pass", "calm 1.00: " + ", ".join(want)):
                self.assertIn(part, text)

    def test_the_field_is_the_last_one_off_by_default_and_an_older_call_works_without_it(self):
        for cls in (LunaH3ImageSampler, LunaH3ImageStudy):
            fields = [i for i in cls.GET_SCHEMA().inputs if hasattr(i, "default")]
            self.assertEqual((fields[-1].id, fields[-1].default, fields[-1].optional, fields[-1].advanced),
                             ("calm", 0.0, True, True), cls.__name__)
            self.assertEqual(inspect.signature(cls.execute).parameters["calm"].default, 0.0)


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
