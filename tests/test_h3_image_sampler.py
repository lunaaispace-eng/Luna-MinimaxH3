"""Luna-H3-ImageSampler, Step 3 (plans/h3-image-painter.md): the stage rule, the head switch on a real six-head H3 Image
layer, the wrapper's lifetime and composition, the heads ComfyUI actually uses per call, and the node sampling end to
end on a tiny real H3 Image model, CPU only. Expected values come from `by_hand` and the stock nodes, not from the code
under test.

Runs with the harness group (it needs ComfyUI in CPU mode, see AGENTS.md › Commands).
"""

import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import H3_IMAGE_GRID, empty_cond, image_latent, sampler, tiny_h3_image_model, tiny_h3_model  # noqa: E402

import torch  # noqa: E402

import comfy.ldm.minimax.model as h3  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.patcher_extension  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import latent_preview  # noqa: E402
from comfy_extras.nodes_custom_sampler import (BasicScheduler, Guider_Basic, ManualSigmas, Noise_RandomNoise,  # noqa: E402
                                               SamplerCustomAdvanced)

import h3_image_sampler as his  # noqa: E402
from h3_image_sampler import (BY_STAGE, CORE, H3_GRID, LunaH3ImageSampler, StageHeads, StageHeadsWrapper,  # noqa: E402
                              UNIT_ROUNDOFF, core_heads, image_grid, overlap_weights, same_point, stage_weights,
                              stroke_of, with_stage_heads)

GRID = H3_IMAGE_GRID
SAMPLERS = ["euler", "euler_ancestral", "lcm", "heun", "dpmpp_2m", "dpmpp_2m_sde", "res_multistep"]
DM = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL


def by_hand(a, b, grid=GRID):
    """The overlap shares of a -> b, computed directly from the grid, for comparison (no snapping)."""
    out = {}
    for k in range(len(grid) - 1):
        part = min(a, grid[k]) - max(b, grid[k + 1])
        if part > 0:
            out[k] = part / (a - b)
    return out


def model_sigmas(patcher, scheduler, steps):
    if scheduler == H3_GRID:
        return ManualSigmas.execute(", ".join(repr(g) for g in GRID)).args[0]
    return BasicScheduler.execute(patcher, scheduler, steps, 1.0).args[0]


def run_node(patcher, sampler_name, scheduler, steps, rule, seed=7):
    out = LunaH3ImageSampler.execute(patcher, empty_cond(), image_latent(), sampler(sampler_name), scheduler, steps,
                                     seed, rule)
    return out.args[0]["samples"]


def run_sample(patcher, sampler_name, sigmas, seed=7):
    return his.sample(patcher, empty_cond(), image_latent(), sampler(sampler_name), sigmas, seed)["samples"]


def counter():
    return {"calls": 0, "reached": 0, "staged": 0}


class StageRuleTests(unittest.TestCase):
    def test_each_grid_stroke_is_one_whole_stage(self):
        for k in range(6):
            self.assertEqual(overlap_weights(GRID[k], GRID[k + 1], GRID), {k: 1.0})

    def test_one_rule_on_the_grid_too(self):
        # The user, 2026-11-28: by stage follows one rule everywhere; on the grid each call takes its own stage.
        for schedule in (GRID, [float(torch.tensor(g)) for g in GRID]):   # float32 copies too
            for k in range(6):
                self.assertEqual(stage_weights(model_sigma(schedule[k]), schedule, GRID), {k: 1.0})
        coarse = [1.0, GRID[2], GRID[4], 0.0]
        self.assertEqual(stage_weights(1.0, coarse, GRID), by_hand(1.0, GRID[2]))

    def test_the_tolerance_is_float32_rounding(self):
        # Derived, not chosen: every comparison meets one float32 rounding of at most |value| * 2^-24; the tolerance is
        # twice that. Checked on 200 000 sigmas: the call against its schedule entry, the entry against float64.
        g = torch.Generator().manual_seed(0)
        sigmas = torch.rand(200_000, generator=g, dtype=torch.float64).tolist() + GRID
        for s in sigmas:
            s32 = float(torch.tensor(s, dtype=torch.float32))
            self.assertTrue(same_point(model_sigma(s32), s32), s)
            self.assertTrue(same_point(s32, s), s)
        for s in (1.0, 0.9675236940383911, 0.5, 0.25):   # four unit roundoffs apart is a real difference
            self.assertFalse(same_point(s, s * (1 + 4 * UNIT_ROUNDOFF)))

    def test_a_call_matches_its_scheduled_sigma_from_either_side(self):
        schedule = [1.0, 0.9, 0.6, 0.3, 0.0]
        for off in (2e-8, -2e-8):                        # the float32 timestep round trip
            self.assertEqual(stroke_of(0.6 + off, schedule), (0.6, 0.3))
        self.assertEqual(stroke_of(0.6 + 5e-6, schedule), (0.9, 0.6))   # a real gap: the step that brackets it
        self.assertEqual(stroke_of(0.6 - 5e-6, schedule), (0.6, 0.3))

    def test_a_grid_end_snaps_only_within_rounding(self):
        self.assertEqual(overlap_weights(GRID[1] + 2e-8, 0.9, GRID), {1: 1.0})
        self.assertEqual(sorted(overlap_weights(GRID[1] + 5e-6, 0.9, GRID)), [0, 1])

    def test_a_share_just_past_a_grid_point_is_kept(self):
        # Karras at 153 steps ends a stroke at 0.232005805, just below the grid point 0.232008874 (Astra, Step 3 review 7).
        w = overlap_weights(0.25, 0.232005805, GRID)
        self.assertEqual(sorted(w), [4, 5])
        self.assertAlmostEqual(w[5], (GRID[5] - 0.232005805) / (0.25 - 0.232005805), places=12)

    def test_the_nearest_scheduled_sigma_wins(self):
        schedule = [1.0, 0.8, 0.799995, 0.4, 0.0]
        self.assertEqual(stroke_of(0.799995, schedule), (0.799995, 0.4))
        self.assertEqual(stroke_of(0.8, schedule), (0.8, 0.799995))

    def test_schedules_that_do_not_strictly_descend_go_to_core(self):
        self.assertIsNone(stroke_of(0.7, [1.0, 0.6, 0.8, 0.4, 0.0]))
        for sigma in (0.7, 0.9, 1.0):
            self.assertIsNone(stroke_of(sigma, [1.0, 0.9, 0.9, 0.5, 0.0]))

    def test_which_stroke_a_call_serves(self):
        schedule = [1.0, 0.9, 0.6, 0.3, 0.0]
        self.assertEqual(stroke_of(0.9, schedule), (0.9, 0.6))          # on the schedule: the step it starts
        self.assertEqual(stroke_of(0.75, schedule), (0.9, 0.6))         # between: the step that brackets it
        self.assertIsNone(stroke_of(0.0, schedule))                     # the last entry starts no step
        self.assertIsNone(stroke_of(1.2, schedule))                     # above the schedule: left to core

    def test_the_beta_crossing_from_step_1(self):
        # 8-step beta: 0.98889309 -> 0.96304512 is 82.67% stage 0 and 17.33% stage 1 (Astra's plan review, 6).
        w = overlap_weights(0.9888930916786194, 0.9630451202392578, GRID)
        self.assertEqual(sorted(w), [0, 1])
        self.assertAlmostEqual(w[0], 0.8267, places=4)
        self.assertAlmostEqual(w[1], 0.1733, places=4)

    def test_coarse_and_partial_strokes(self):
        w = overlap_weights(1.0, 0.5, GRID)
        expected = by_hand(1.0, 0.5)
        self.assertEqual(sorted(w), sorted(expected))
        for k in expected:
            self.assertAlmostEqual(w[k], expected[k], places=12)
        self.assertEqual(overlap_weights(0.85, 0.80, GRID), {2: 1.0})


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
    """The stand-in forward against untouched stock and an independent oracle on a real six-head layer."""

    def setUp(self):
        self.layer = final_layer()
        self.stage = StageHeads(self.layer.forward, counter())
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

    def test_on_the_grid_it_is_stock_bit_for_bit(self):
        for k in range(6):
            self.assertTrue(torch.equal(self.call(self.stage, GRID[k], GRID), self.call(self.layer.forward, GRID[k], GRID)), k)

    def test_where_both_rules_pick_one_and_the_same_head_they_agree_bit_for_bit(self):
        simple12 = [1.0, 0.9838268160820007, 0.9676535725593567, 0.927536129951477, 0.8877084255218506,
                    0.8193244338035583, 0.75]
        sigma = 0.8193244338035583   # stage 2 under both rules
        self.assertEqual(core_heads(sigma, simple12, GRID), [2])
        self.assertEqual(by_hand(sigma, 0.75), {2: 1.0})
        self.assertTrue(torch.equal(self.call(self.stage, sigma, simple12), self.call(self.layer.forward, sigma, simple12)))

    def test_off_the_grid_the_mix_matches_the_clipped_projection(self):
        # (call sigma, schedule, the stroke it serves): the shares come from by_hand on the stated stroke, not from the
        # code under test. Mixing stock outputs against projecting once with clipped widths (plan review 2).
        cases = [
            (0.9888930916786194, [1.0, 0.9888930916786194, 0.9630451202392578, 0.0], (0.9888930916786194, 0.9630451202392578)),
            (1.0, [1.0, 0.5, 0.0], (1.0, 0.5)),
            (0.85, [1.0, 0.85, 0.80, 0.0], (0.85, 0.80)),
            (0.80, [1.0, 0.887548506, 0.75, 0.0], (0.887548506, 0.75)),
        ]
        for sigma, schedule, (a, b) in cases:
            weights = by_hand(a, b)
            self.assertEqual(sorted(stage_weights(sigma, schedule, GRID)), sorted(weights))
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


class _Executor:
    """Stands in for ComfyUI's WrapperExecutor: a class_obj holding the layer, and a body to run."""

    def __init__(self, layer, body):
        self.class_obj = types.SimpleNamespace(final_layer=layer)
        self.body = body

    def __call__(self, *args, **kwargs):
        return self.body()


class WrapperLifetimeTests(unittest.TestCase):
    def raising(self):
        raise RuntimeError("downstream failure")

    def test_an_exception_restores_an_inherited_forward(self):
        layer = final_layer()
        with self.assertRaises(RuntimeError):
            StageHeadsWrapper()(_Executor(layer, self.raising))
        self.assertNotIn("forward", layer.__dict__)

    def test_an_exception_restores_an_instance_forward(self):
        layer = final_layer()
        own = layer.forward
        layer.forward = own
        with self.assertRaises(RuntimeError):
            StageHeadsWrapper()(_Executor(layer, self.raising))
        self.assertIs(layer.__dict__["forward"], own)


def counting_wrapper(counts):
    """Another node's DIFFUSION_MODEL wrapper: puts a counting forward on the final layer that delegates."""
    def wrapper(executor, *args, **kwargs):
        layer = executor.class_obj.final_layer
        had_own, own, inner = "forward" in layer.__dict__, layer.__dict__.get("forward"), layer.forward

        def counted(*a, **k):
            counts["n"] += 1
            return inner(*a, **k)
        layer.forward = counted
        try:
            return executor(*args, **kwargs)
        finally:
            if had_own:
                layer.forward = own
            else:
                del layer.forward
    return wrapper


def bypassing_wrapper(executor, *args, **kwargs):
    """A wrapper that puts the class's own forward back on the layer, skipping anything installed before it."""
    layer = executor.class_obj.final_layer
    had_own, own = "forward" in layer.__dict__, layer.__dict__.get("forward")
    layer.forward = type(layer).forward.__get__(layer, type(layer))
    try:
        return executor(*args, **kwargs)
    finally:
        if had_own:
            layer.forward = own
        else:
            layer.__dict__.pop("forward", None)


def model_sigma(s):
    """Sigma as the H3 Image model sees it: a float32 timestep of sigma * 1000, divided back (model.py, _forward)."""
    return float(torch.tensor(s, dtype=torch.float32) * 1000) / 1000.0


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_h3_image_model()
        self.sigmas = model_sigmas(self.model, "simple", 20)
        staged, _ = with_stage_heads(self.model)
        self.plain_staged = run_sample(staged, "euler", self.sigmas)

    def test_another_wrapper_outside_the_switch_keeps_its_work(self):
        counts = {"n": 0}
        outer = self.model.clone()
        outer.add_wrapper_with_key(DM, "count", counting_wrapper(counts))
        staged, wrapper = with_stage_heads(outer)
        got = run_sample(staged, "euler", self.sigmas)
        self.assertGreater(counts["n"], 0)
        self.assertGreater(wrapper.counter["staged"], 0)
        self.assertTrue(torch.equal(got, self.plain_staged))

    def test_another_wrapper_inside_the_switch_keeps_its_work(self):
        counts = {"n": 0}
        staged, wrapper = with_stage_heads(self.model)
        staged.add_wrapper_with_key(DM, "count", counting_wrapper(counts))
        got = run_sample(staged, "euler", self.sigmas)
        self.assertGreater(counts["n"], 0)
        self.assertGreater(wrapper.counter["staged"], 0)
        self.assertTrue(torch.equal(got, self.plain_staged))

    def test_a_bypass_is_reported(self):
        real = his.with_stage_heads

        def bypassed(model):
            staged, wrapper = real(model)
            staged.add_wrapper_with_key(DM, "bypass", bypassing_wrapper)
            return staged, wrapper

        his.with_stage_heads = bypassed
        try:
            with self.assertLogs(level="WARNING") as logs:
                run_node(self.model, "euler", "simple", 20, BY_STAGE)
        finally:
            his.with_stage_heads = real
        self.assertTrue(any("had no effect" in line for line in logs.output))

    def test_patches_that_hide_the_final_layer_are_refused_through_the_node(self):
        for key in ("diffusion_model.final_layer.forward", "diffusion_model.final_layer", "diffusion_model",
                    "diffusion_model._forward", "diffusion_model.forward"):
            patched = self.model.clone()
            patched.add_object_patch(key, object())
            with self.assertRaisesRegex(ValueError, "already patches", msg=key):
                run_node(patched, "euler", "simple", 20, BY_STAGE)

    def test_unrelated_patches_stay(self):
        patched = self.model.clone()
        block = patched.get_model_object("diffusion_model.blocks.0.mlp")
        patched.add_object_patch("diffusion_model.blocks.0.mlp.forward", block.forward)
        staged, _ = with_stage_heads(patched)
        self.assertIn("diffusion_model.blocks.0.mlp.forward", staged.object_patches)
        self.assertTrue(torch.equal(run_sample(staged, "euler", self.sigmas), self.plain_staged))

    def test_sampling_uses_the_guiders_own_patcher(self):
        # With hooked conditioning ComfyUI can hand the guider another patcher in set_conds (Astra, Step 3 review 6).
        seen = {}
        real_set, real_fix, real_cb = his._PromptGuider.set_conds, comfy.sample.fix_empty_latent_channels, latent_preview.prepare_callback

        def set_conds(guider, positive):
            real_set(guider, positive)
            guider.model_patcher = seen.setdefault("delegate", guider.model_patcher.clone())

        def fix(patcher, *a, **k):
            seen["fix"] = patcher
            return real_fix(patcher, *a, **k)

        def cb(patcher, *a, **k):
            seen["callback"] = patcher
            return real_cb(patcher, *a, **k)

        his._PromptGuider.set_conds, comfy.sample.fix_empty_latent_channels, latent_preview.prepare_callback = set_conds, fix, cb
        try:
            run_sample(self.model, "euler", self.sigmas)
        finally:
            his._PromptGuider.set_conds, comfy.sample.fix_empty_latent_channels, latent_preview.prepare_callback = real_set, real_fix, real_cb
        self.assertIs(seen["fix"], seen["delegate"])
        self.assertIs(seen["callback"], seen["delegate"])


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_h3_image_model()

    def test_the_grid_comes_from_the_checkpoint(self):
        self.assertEqual(image_grid(self.model), GRID)
        self.assertTrue(torch.equal(his.schedule_for(self.model, H3_GRID, 99, GRID), torch.FloatTensor(GRID)))

    def test_h3_grid_follows_the_selected_clone_before_and_after_a_shifted_run(self):
        shifted_grid = [1.75 * s / (1 + 0.75 * s) for s in GRID]
        shifted = self.model.clone()
        shifted.add_object_patch("diffusion_model.pdd_sigmas", shifted_grid)
        self.assertEqual(image_grid(shifted), shifted_grid)
        shifted.patch_model(load_weights=False)
        try:
            self.assertEqual(image_grid(self.model), GRID)
            self.assertEqual(image_grid(shifted), shifted_grid)
        finally:
            shifted.unpatch_model(unpatch_weights=False)

    def test_a_video_model_or_a_broken_grid_is_refused(self):
        with self.assertRaisesRegex(ValueError, "H3 Image"):
            image_grid(tiny_h3_model())
        dm = self.model.get_model_object("diffusion_model")
        for broken in (list(reversed(GRID)), GRID[:-1]):
            dm.pdd_sigmas = broken
            with self.assertRaisesRegex(ValueError, "H3 Image"):
                image_grid(self.model)
        dm.pdd_sigmas = list(GRID)

    def test_another_valid_grid(self):
        grid = [1.0, 0.95, 0.85, 0.7, 0.5, 0.25, 0.0]
        model = tiny_h3_image_model(grid=grid)
        self.assertEqual(image_grid(model), grid)
        self.assertTrue(torch.equal(run_node(model, "euler", H3_GRID, 6, CORE), run_node(model, "euler", H3_GRID, 6, BY_STAGE)))
        self.assertFalse(torch.equal(run_node(model, "euler", "simple", 20, CORE), run_node(model, "euler", "simple", 20, BY_STAGE)))

    def test_by_stage_patches_a_clone_only(self):
        patched, _ = with_stage_heads(self.model)
        self.assertEqual(len(patched.get_wrappers(DM, his.WRAPPER_KEY)), 1)
        self.assertEqual(self.model.get_wrappers(DM, his.WRAPPER_KEY), [])
        again, _ = with_stage_heads(patched)
        self.assertEqual(len(again.get_wrappers(DM, his.WRAPPER_KEY)), 1)

    def test_a_clone_holding_another_model_uses_that_models_heads(self):
        # The reviewer's case: ComfyUI clones a patcher onto another model object (low-VRAM delegate, several GPUs,
        # model_patcher.py clone with model_override). The switch must use the running model's own final layer.
        other = tiny_h3_image_model(seed=1)
        sigmas = model_sigmas(other, "simple", 20)
        moved = with_stage_heads(self.model)[0].clone(model_override=other.get_clone_model_override())
        self.assertTrue(torch.equal(run_sample(moved, "euler", sigmas), run_sample(with_stage_heads(other)[0], "euler", sigmas)))

    def test_stock_staged_stock_across_unload_and_reload(self):
        stock = run_node(self.model, "euler", "simple", 20, CORE)
        comfy.model_management.unload_all_models()
        staged = run_node(self.model, "euler", "simple", 20, BY_STAGE)
        comfy.model_management.unload_all_models()
        again = run_node(self.model, "euler", "simple", 20, CORE)
        self.assertTrue(torch.equal(stock, again))
        self.assertFalse(torch.equal(stock, staged))
        layer = self.model.get_model_object("diffusion_model.final_layer")
        self.assertNotIn("forward", layer.__dict__)


class HeadUseTests(unittest.TestCase):
    """The heads ComfyUI's own `_pdd_head` actually receives per call, against independent expectations."""

    def setUp(self):
        self.model = tiny_h3_image_model()
        self.used = []
        self.real = h3._pdd_head

        def spy(head, h, grid, start, stop):
            self.used.append((start, stop))
            return self.real(head, h, grid, start, stop)
        h3._pdd_head = spy

    def tearDown(self):
        h3._pdd_head = self.real

    def expected_staged(self, calls, schedule):
        out = []
        for sigma in calls:
            i = schedule.index(sigma)
            out.extend((k, k + 1) for k in sorted(by_hand(sigma, schedule[i + 1])))
        return out

    def test_euler_simple_20_core_and_by_stage(self):
        sched = [float(s) for s in model_sigmas(self.model, "simple", 20)]
        run_node(self.model, "euler", "simple", 20, CORE)
        core_used = list(self.used)
        want_core = []
        for s in sched[:-1]:
            heads = core_heads(model_sigma(s), sched, GRID)
            want_core.append((heads[0], heads[-1] + 1))
        self.assertEqual(core_used, want_core)
        # The tie: 0.38239 -> 0.29216 lies wholly in stage 4, its start 0.150382 from both grid points; core takes head 5.
        tie = next(i for i, s in enumerate(sched) if abs(s - 0.38239) < 1e-5)
        self.assertEqual(by_hand(sched[tie], sched[tie + 1]), {4: 1.0})
        self.assertEqual(core_used[tie], (5, 6))
        self.used.clear()
        run_node(self.model, "euler", "simple", 20, BY_STAGE)
        self.assertEqual(self.used, self.expected_staged(sched[:-1], sched))
        # Strokes whose core head is not the stage each mostly crosses: the five near grid points that Claude's Step 1
        # recount found (in float64), plus the midpoint tie above, which float32 tips the wrong way. MEASURED: 6 of 20.
        moved = [s for s, (a, _) in zip(sched, core_used) if a != max(by_hand(s, sched[sched.index(s) + 1]).items(), key=lambda kv: kv[1])[0]]
        self.assertEqual(len(moved), 6)

    def test_heun_off_the_grid_trace(self):
        # Heun evaluates each step's end too; that call sits on a scheduled sigma and takes the step starting there
        # (outgoing). The last step has no second evaluation. Pinned, not judged.
        sched = [float(s) for s in model_sigmas(self.model, "simple", 12)]
        calls = []
        for i in range(12):
            calls.append(sched[i])
            if sched[i + 1] > 0:
                calls.append(sched[i + 1])
        run_node(self.model, "heun", "simple", 12, BY_STAGE)
        self.assertEqual(self.used, self.expected_staged(calls, sched))


class NodeTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_h3_image_model()

    def stock(self, sampler_name, sigmas, seed=7):
        guider = Guider_Basic(self.model)
        guider.set_conds(empty_cond())
        out = SamplerCustomAdvanced.execute(Noise_RandomNoise(seed), guider, sampler(sampler_name), sigmas, image_latent())
        return out.args[0]["samples"]

    def test_core_is_stock_sampling_bit_for_bit(self):
        for name in ("euler", "euler_ancestral", "lcm", "dpmpp_2m_sde", "dpm_2"):
            for scheduler, steps in ((H3_GRID, 6), ("simple", 12), ("simple", 20), ("beta", 8)):
                got = run_node(self.model, name, scheduler, steps, CORE)
                self.assertTrue(torch.equal(got, self.stock(name, model_sigmas(self.model, scheduler, steps))), (name, scheduler))

    def test_on_the_grid_by_stage_equals_stock_where_the_rules_agree(self):
        # Every sampler ComfyUI offers. One that evaluates only on the scheduled sigmas must give stock's latent bit for
        # bit; one that also evaluates between them differs, because by stage gives that evaluation the stage of the
        # step around it (one rule everywhere, the user 2026-11-28).
        real = his.stage_weights
        off_schedule, differing = set(), set()
        for name in comfy.samplers.KSampler.SAMPLERS:
            calls = []

            def spy(sigma, schedule, grid, calls=calls):
                calls.append(any(same_point(sigma, s) for s in schedule))
                return real(sigma, schedule, grid)

            his.stage_weights = spy
            try:
                staged = run_node(self.model, name, H3_GRID, 6, BY_STAGE)
            finally:
                his.stage_weights = real
            if not all(calls):
                off_schedule.add(name)
            if not torch.equal(staged, self.stock(name, model_sigmas(self.model, H3_GRID, 6))):
                differing.add(name)
        self.assertTrue(differing <= off_schedule, differing - off_schedule)
        for name in ("euler", "euler_ancestral", "lcm", "heun", "dpmpp_2m", "res_multistep"):
            self.assertNotIn(name, off_schedule | differing)
        self.assertIn("dpm_2", differing)
        print(f"\nh3 grid: {len(off_schedule)} samplers evaluate between scheduled sigmas; differing from stock: "
              f"{sorted(differing)}")

    def test_a_run_of_grid_points_takes_the_same_rule(self):
        arm = torch.FloatTensor(GRID[:3])
        staged, wrapper = with_stage_heads(self.model)
        self.assertTrue(torch.equal(run_sample(staged, "euler", arm), self.stock("euler", arm)))
        self.assertGreater(wrapper.counter["staged"], 0)
        self.assertFalse(torch.equal(run_sample(with_stage_heads(self.model)[0], "dpm_2", arm), self.stock("dpm_2", arm)))

    def test_off_the_grid_a_two_call_sampler_is_corrected(self):
        # simple 6 sits about 1.3e-4 off the grid: dpm_2's in-between evaluations take the stage of their step.
        self.assertFalse(torch.equal(run_node(self.model, "dpm_2", "simple", 6, CORE),
                                     run_node(self.model, "dpm_2", "simple", 6, BY_STAGE)))

    def test_a_rerun_gives_the_same_latent(self):
        self.assertTrue(torch.equal(run_node(self.model, "euler_ancestral", "simple", 20, BY_STAGE),
                                    run_node(self.model, "euler_ancestral", "simple", 20, BY_STAGE)))


class CompatibilityTests(unittest.TestCase):
    """Every sampler from Step 1 runs under both rules on four schedules, staged on every one of them."""

    def test_all_samplers_run(self):
        model = tiny_h3_image_model()
        real = his.with_stage_heads
        wrappers = []

        def keep(m):
            staged, wrapper = real(m)
            wrappers.append(wrapper)
            return staged, wrapper

        his.with_stage_heads = keep
        try:
            for scheduler, steps in ((H3_GRID, 6), ("simple", 12), ("simple", 20), ("beta", 8)):
                for name in SAMPLERS:
                    for rule in (CORE, BY_STAGE):
                        out = run_node(model, name, scheduler, steps, rule)
                        self.assertTrue(torch.isfinite(out).all(), (name, scheduler, rule))
                        if rule == BY_STAGE:
                            self.assertGreater(wrappers[-1].counter["staged"], 0, (name, scheduler))
        finally:
            his.with_stage_heads = real


if __name__ == "__main__":
    unittest.main()
