"""Luna-H3-ImageSampler, Step 3 (plans/h3-image-painter.md): the stage rule, the head switch on a real six-head H3 Image
layer, the patch's lifetime, and the node sampling end to end on a tiny real H3 Image model, CPU only.

Runs with the harness group (it needs ComfyUI in CPU mode, see AGENTS.md › Commands).
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import H3_IMAGE_GRID, empty_cond, image_latent, sampler, tiny_h3_image_model, tiny_h3_model  # noqa: E402

import torch  # noqa: E402

import comfy.ldm.minimax.model as h3  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.patcher_extension  # noqa: E402
from comfy_extras.nodes_custom_sampler import (BasicScheduler, Guider_Basic, ManualSigmas, Noise_RandomNoise,  # noqa: E402
                                               SamplerCustomAdvanced)

import h3_image_sampler as his  # noqa: E402
from h3_image_sampler import (BY_STAGE, CORE, H3_GRID, LunaH3ImageSampler, StageHeads, core_heads,  # noqa: E402
                              image_grid, overlap_weights, stage_weights, stroke_of, with_stage_heads)

GRID = H3_IMAGE_GRID
SAMPLERS = ["euler", "euler_ancestral", "lcm", "heun", "dpmpp_2m", "dpmpp_2m_sde", "res_multistep"]


def model_sigmas(patcher, scheduler, steps):
    return his.schedule_for(patcher, scheduler, steps, GRID)


def by_hand(a, b):
    """The overlap shares of a -> b, computed directly from the grid, for comparison."""
    out = {}
    for k in range(6):
        part = min(a, GRID[k]) - max(b, GRID[k + 1])
        if part > 0:
            out[k] = part / (a - b)
    return out


class StageRuleTests(unittest.TestCase):
    def test_each_grid_stroke_is_one_whole_stage(self):
        for k in range(6):
            self.assertEqual(stage_weights(GRID[k], GRID, GRID), {k: 1.0})

    def test_float32_rounding_of_a_grid_point_is_still_that_point(self):
        sigma = float(torch.tensor(GRID[1] * 1000.0, dtype=torch.float32)) / 1000.0
        self.assertNotEqual(sigma, GRID[1])
        self.assertEqual(stage_weights(sigma, GRID, GRID), {1: 1.0})

    def test_the_beta_crossing_from_step_1(self):
        # 8-step beta: 0.98889309 -> 0.96304512 is 82.67% stage 0 and 17.33% stage 1 (Astra's plan review, 6).
        w = overlap_weights(0.9888930916786194, 0.9630451202392578, GRID)
        self.assertEqual(sorted(w), [0, 1])
        self.assertAlmostEqual(w[0], 0.8267, places=4)
        self.assertAlmostEqual(w[1], 0.1733, places=4)

    def test_a_coarse_stroke_spans_several_stages(self):
        w = overlap_weights(1.0, 0.5, GRID)
        expected = by_hand(1.0, 0.5)
        self.assertEqual(sorted(w), [0, 1, 2, 3, 4])
        for k in expected:
            self.assertAlmostEqual(w[k], expected[k], places=12)
        self.assertAlmostEqual(sum(w.values()), 1.0, places=12)

    def test_a_partial_stroke_inside_one_stage(self):
        self.assertEqual(overlap_weights(0.85, 0.80, GRID), {2: 1.0})

    def test_which_stroke_a_call_serves(self):
        schedule = [1.0, 0.9, 0.6, 0.3, 0.0]
        self.assertEqual(stroke_of(0.9, schedule), (0.9, 0.6))          # on the schedule: the step it starts
        self.assertEqual(stroke_of(0.75, schedule), (0.9, 0.6))         # between: the step that brackets it
        self.assertIsNone(stroke_of(0.0, schedule))                     # the last entry starts no step
        self.assertIsNone(stroke_of(1.2, schedule))                     # above the schedule: left to core
        self.assertIsNone(stroke_of(0.3, [0.3, 0.6, 0.0]))              # not descending there: left to core

    def test_core_heads_restates_comfyui(self):
        # simple 12 at 0.9676535725593567: core snaps to 0.9675 and takes head 1 (Step 1 trace).
        simple12 = [1.0, 0.9838268160820007, 0.9676535725593567, 0.927536129951477, 0.8877084255218506]
        self.assertEqual(core_heads(0.9676535725593567, simple12, GRID), [1])
        self.assertEqual(core_heads(1.0, [1.0, 0.5, 0.0], GRID), [0, 1, 2, 3])


def final_layer(seed=0):
    torch.manual_seed(seed)
    layer = h3.FinalLayer(8, 4, 4, None, 1e-6, pdd_steps=6, dtype=torch.float32, device="cpu",
                          operations=comfy.ops.disable_weight_init)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0.0, 0.5, generator=generator)
    return layer


class HeadSwitchLayerTests(unittest.TestCase):
    """The patched forward against untouched stock and an independent oracle on a real six-head layer."""

    def setUp(self):
        self.layer = final_layer()
        self.stage = StageHeads(self.layer)
        g = torch.Generator().manual_seed(1)
        self.x = torch.randn(10, 8, generator=g)
        self.t_emb = torch.randn(2, 4, generator=g)
        self.seg = (3, 10, 1)

    def call(self, fn, sigma, schedule):
        return fn(self.x, self.t_emb, self.seg, None, sigma, torch.tensor(schedule, dtype=torch.float32), (GRID,))[0]

    def oracle(self, weights):
        """The clipped-width projection, built straight from the head bank: row 0 a full head, rows 1-5 offsets."""
        layer = self.layer
        shift, scale = layer.adaln_proj(self.t_emb)
        h = layer._modulate(self.x, shift, scale, self.seg)
        w = layer.video_out.weight.reshape(6, 4, 8)
        b = layer.video_out.bias.reshape(6, 4)
        weight, bias = w[0].clone(), b[0].clone()
        for k, share in weights.items():
            if k >= 1:
                weight += share * w[k]
                bias += share * b[k]
        return h @ weight.T + bias

    def test_on_the_grid_by_stage_is_stock_bit_for_bit(self):
        for k in range(6):
            self.assertTrue(torch.equal(self.call(self.stage, GRID[k], GRID), self.call(self.layer.forward, GRID[k], GRID)), k)

    def test_where_both_rules_pick_one_and_the_same_head_they_agree_bit_for_bit(self):
        simple12 = [1.0, 0.9838268160820007, 0.9676535725593567, 0.927536129951477, 0.8877084255218506,
                    0.8193244338035583, 0.75]
        sigma = 0.8193244338035583   # stage 2 under both rules
        self.assertEqual(core_heads(sigma, simple12, GRID), [2])
        self.assertEqual(stage_weights(sigma, simple12, GRID), {2: 1.0})
        self.assertTrue(torch.equal(self.call(self.stage, sigma, simple12), self.call(self.layer.forward, sigma, simple12)))

    def test_off_the_grid_the_mix_matches_the_clipped_projection(self):
        # The two methods of the plan review (2): mixing stock outputs (built) against projecting once with clipped
        # widths (the oracle). Equal in exact arithmetic; here within float32 rounding.
        cases = [
            (0.9888930916786194, [1.0, 0.9888930916786194, 0.9630451202392578, 0.0]),   # the beta crossing
            (1.0, [1.0, 0.5, 0.0]),                                                    # a coarse stroke
            (0.85, [1.0, 0.85, 0.80, 0.0]),                                            # inside one stage
            (0.80, [1.0, 0.887548506, 0.75, 0.0]),                                     # between two scheduled sigmas
        ]
        for sigma, schedule in cases:
            weights = stage_weights(sigma, schedule, GRID)
            got = self.call(self.stage, sigma, schedule)
            want = self.oracle(weights)
            self.assertTrue(torch.allclose(got, want, rtol=0, atol=1e-5), (sigma, (got - want).abs().max()))

    def test_a_wrong_core_choice_is_corrected(self):
        # 0.80 lies in stage 2; ComfyUI snaps it to 0.75 and takes head 3 (FINDINGS, head choice).
        schedule = [0.887548506, 0.80, 0.75]
        self.assertEqual(core_heads(0.80, schedule, GRID), [3])
        got = self.call(self.stage, 0.80, schedule)
        self.assertTrue(torch.allclose(got, self.oracle({2: 1.0}), rtol=0, atol=1e-6))
        self.assertFalse(torch.allclose(got, self.call(self.layer.forward, 0.80, schedule), rtol=0, atol=1e-3))

    def test_calls_it_cannot_place_go_to_stock(self):
        self.assertTrue(torch.equal(self.call(self.stage, 1.0, [0.9, 0.5, 0.0]), self.call(self.layer.forward, 1.0, [0.9, 0.5, 0.0])))


def run_node(patcher, sampler_name, scheduler, steps, rule, seed=7):
    out = LunaH3ImageSampler.execute(patcher, empty_cond(), image_latent(), sampler(sampler_name), scheduler, steps,
                                     seed, rule)
    return out.args[0]["samples"]


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_h3_image_model()

    def test_the_grid_comes_from_the_checkpoint(self):
        self.assertEqual(image_grid(self.model), GRID)
        self.assertTrue(torch.equal(model_sigmas(self.model, H3_GRID, 99), torch.FloatTensor(GRID)))

    def test_a_video_model_is_refused(self):
        with self.assertRaisesRegex(ValueError, "H3 Image"):
            image_grid(tiny_h3_model())

    def test_by_stage_patches_a_clone_only(self):
        kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
        patched = with_stage_heads(self.model)
        self.assertEqual(len(patched.get_wrappers(kind, his.WRAPPER_KEY)), 1)
        self.assertEqual(self.model.get_wrappers(kind, his.WRAPPER_KEY), [])
        self.assertNotIn(his.PATCH_KEY, patched.object_patches)

    def test_a_clone_holding_another_model_uses_that_models_heads(self):
        # The reviewer's case: ComfyUI clones a patcher onto another model object (low-VRAM delegate, several GPUs,
        # model_patcher.py clone with model_override). The switch must use the running model's own final layer.
        other = tiny_h3_image_model(seed=1)
        moved = with_stage_heads(self.model).clone(model_override=other.get_clone_model_override())
        latent = image_latent()
        got = his.sample(moved, empty_cond(), latent, sampler("euler"), model_sigmas(other, "simple", 20), 7)["samples"]
        want = his.sample(with_stage_heads(other), empty_cond(), latent, sampler("euler"),
                          model_sigmas(other, "simple", 20), 7)["samples"]
        self.assertTrue(torch.equal(got, want))

    def test_another_patch_on_the_same_place_is_refused(self):
        self.model.add_object_patch("diffusion_model.final_layer", object())
        with self.assertRaisesRegex(ValueError, "already patches"):
            with_stage_heads(self.model)

    def test_stock_patched_stock(self):
        stock = run_node(self.model, "euler", "simple", 20, CORE)
        staged = run_node(self.model, "euler", "simple", 20, BY_STAGE)
        again = run_node(self.model, "euler", "simple", 20, CORE)
        self.assertTrue(torch.equal(stock, again))
        self.assertFalse(torch.equal(stock, staged))
        layer = self.model.get_model_object("diffusion_model.final_layer")
        self.assertNotIsInstance(layer.__dict__.get("forward"), StageHeads)


class NodeTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_h3_image_model()

    def stock(self, sampler_name, sigmas, seed=7):
        guider = Guider_Basic(self.model)
        guider.set_conds(empty_cond())
        out = SamplerCustomAdvanced.execute(Noise_RandomNoise(seed), guider, sampler(sampler_name), sigmas, image_latent())
        return out.args[0]["samples"]

    def test_core_is_stock_sampling_bit_for_bit(self):
        # Stock sigmas from the stock nodes: ManualSigmas with the grid typed as in the EasyFix graph, BasicScheduler.
        grid_text = ", ".join(repr(g) for g in GRID)
        stock_sigmas = {(H3_GRID, 6): ManualSigmas.execute(grid_text).args[0],
                        ("simple", 12): BasicScheduler.execute(self.model, "simple", 12, 1.0).args[0],
                        ("beta", 8): BasicScheduler.execute(self.model, "beta", 8, 1.0).args[0]}
        for name in ("euler", "euler_ancestral", "lcm", "dpmpp_2m_sde"):
            for (scheduler, steps), sigmas in stock_sigmas.items():
                got = run_node(self.model, name, scheduler, steps, CORE)
                self.assertTrue(torch.equal(got, self.stock(name, sigmas)), (name, scheduler))

    def test_on_the_grid_by_stage_equals_core_where_every_call_is_on_the_schedule(self):
        # Every sampler ComfyUI offers. A sampler that evaluates only on the scheduled sigmas must give core's
        # pixels bit for bit; one that also evaluates between them may differ, because by stage gives that
        # evaluation the stage of the step it serves (the reviewer's finding 1).
        real = his.stage_weights
        off_schedule, differing = set(), set()
        for name in comfy.samplers.KSampler.SAMPLERS:
            gaps = []

            def spy(sigma, schedule, grid, gaps=gaps):
                gaps.append(min(abs(sigma - s) for s in schedule))
                return real(sigma, schedule, grid)

            his.stage_weights = spy
            try:
                staged = run_node(self.model, name, H3_GRID, 6, BY_STAGE)
            finally:
                his.stage_weights = real
            if any(g > his.TOLERANCE for g in gaps):
                off_schedule.add(name)
            if not torch.equal(staged, run_node(self.model, name, H3_GRID, 6, CORE)):
                differing.add(name)
        self.assertTrue(differing <= off_schedule, differing - off_schedule)
        for name in ("euler", "euler_ancestral", "lcm", "heun", "dpmpp_2m", "res_multistep"):
            self.assertNotIn(name, differing)
        print(f"\nh3 grid: {len(off_schedule)} samplers evaluate between scheduled sigmas; differing from core: "
              f"{sorted(differing)}")

    def test_a_rerun_gives_the_same_pixels(self):
        self.assertTrue(torch.equal(run_node(self.model, "euler_ancestral", "simple", 20, BY_STAGE),
                                    run_node(self.model, "euler_ancestral", "simple", 20, BY_STAGE)))


class CompatibilityTests(unittest.TestCase):
    """Every sampler from Step 1 runs under both rules on four schedules; the heads each call gets are recorded."""

    def test_all_samplers_run_and_record_their_heads(self):
        model = tiny_h3_image_model()
        record = []
        real = his.stage_weights

        def spy(sigma, schedule, grid):
            weights = real(sigma, schedule, grid)
            record.append((round(sigma, 6), core_heads(sigma, schedule, grid), weights))
            return weights

        his.stage_weights = spy
        try:
            for scheduler, steps in ((H3_GRID, 6), ("simple", 12), ("simple", 20), ("beta", 8)):
                for name in SAMPLERS:
                    for rule in (CORE, BY_STAGE):
                        before = len(record)
                        out = run_node(model, name, scheduler, steps, rule)
                        self.assertTrue(torch.isfinite(out).all(), (name, scheduler, rule))
                        if rule == BY_STAGE:
                            self.assertGreater(len(record), before, (name, scheduler))
        finally:
            his.stage_weights = real
        placed = [r for r in record if r[2] is not None]
        for _, _, weights in placed:
            self.assertTrue(set(weights) <= set(range(6)), weights)
            self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)
        main_moved = [r for r in placed if len(r[1]) == 1 and max(r[2], key=r[2].get) != r[1][0]]
        share_added = [r for r in placed if r not in main_moved and sorted(r[2]) != r[1]]
        print(f"\n{len(record)} by-stage calls: {len(record) - len(placed)} left to core, "
              f"{len(main_moved)} with another main head than core, {len(share_added)} with a mix where core "
              f"has one head or a different set, the rest identical to core")

    def test_simple_20_euler_routing(self):
        # The five strokes Claude's recount found (Step 1 review): core gives the next stage's head; by stage gives
        # each the stage it mostly crosses, plus its share of any other.
        sigmas = [float(s) for s in model_sigmas(tiny_h3_image_model(), "simple", 20)]
        moved = []
        for i in range(20):
            weights = stage_weights(sigmas[i], sigmas, GRID)
            dominant = max(weights, key=weights.get)
            if core_heads(sigmas[i], sigmas, GRID) != [dominant]:
                moved.append((round(sigmas[i], 4), dominant))
        self.assertEqual([k for _, k in moved], [0, 1, 2, 3, 4], moved)


if __name__ == "__main__":
    unittest.main()
