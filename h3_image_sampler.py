"""Luna-H3-ImageSampler — the painter's sampler for MiniMax H3 Image (plans/h3-image-painter.md).

Any sampler, any scheduler (plus "h3 grid", the checkpoint's own six-stage grid), any step count, and the head switch.
With the sampler socket empty it is lcm, with a dial on the noise lcm puts back (the user's recipe, 2026-11-28).

H3 Image is distilled to six strokes with six trained output heads, one per stage of its own sigma grid. ComfyUI
gives a model call the heads between the grid points nearest the call's sigma and the next scheduled sigma
(comfy/ldm/minimax/model.py, FinalLayer.forward). `by stage` gives each stroke the heads of the stages it actually
passes through, weighted by how much of the stroke lies in each. It works by calling the layer's forward once per
stage, with the stage's two grid points in place of the call's sigma and schedule, so ComfyUI itself picks that
head, then mixing the outputs. The head bank is linear in its weights, so mixing outputs is mixing heads; no core
code is copied. The rule is the same on every schedule, the checkpoint's own grid included.

The switch is a DIFFUSION_MODEL wrapper on a clone of the model: at each call it finds the final layer of the model
object actually running (a clone ComfyUI makes for low VRAM, hooks or several GPUs can hold another one) and stands
in for whatever forward that layer has at that moment, for that call only.
"""

from __future__ import annotations

import logging

import torch

import comfy.model_management
import comfy.patcher_extension
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview
from comfy_api.latest import io


H3_GRID = "h3 grid"
SCHEDULERS = [H3_GRID, *comfy.samplers.SCHEDULER_NAMES]
CORE, BY_STAGE = "core", "by stage"
HEAD_RULES = [CORE, BY_STAGE]
DEFAULT_SCHEDULER = "simple"   # with lcm and 6 steps: the recipe the user chose for H3 Image (2026-11-28)
WRAPPER_KEY = "luna_h3_image_stage_heads"
# Object patches that would hide the final layer from the switch, or bypass it: refused under `by stage`.
GUARDED_PATCHES = ("diffusion_model.final_layer.forward", "diffusion_model.forward", "diffusion_model._forward")
# Two sigmas count as the same point when they differ by no more than float32 rounding can explain. Every comparison
# here meets one float32 rounding: the call's sigma against its scheduled value (the model sees float32(sigma * 1000)
# / 1000, model.py MiniMaxH3ImageModel._forward), or a float32 schedule entry against the checkpoint's float64 grid.
# Each is at most |value| * 2^-24, float32's unit roundoff (MEASURED 2026-11-28 over two million sigmas in [0, 1]:
# 3.05e-8 and 2.98e-8 at most, both near 1). The tolerance is twice that bound, relative to the values compared.
UNIT_ROUNDOFF = 2.0 ** -24


def same_point(a: float, b: float) -> bool:
    """True when a and b differ by no more than twice float32's unit roundoff of the larger."""
    return abs(a - b) <= 2.0 * UNIT_ROUNDOFF * max(abs(a), abs(b))


# --- The stage rule. Plain floats, no torch, so the tests can check it on its own. ---

def descends(schedule: list[float]) -> bool:
    """True when every scheduled sigma is strictly below the one before."""
    return len(schedule) >= 2 and all(a > b for a, b in zip(schedule, schedule[1:]))


def stroke_of(sigma: float, schedule: list[float]) -> tuple[float, float] | None:
    """The stroke a model call at `sigma` serves, as (from, to); None when it cannot be told.

    A call on a scheduled sigma (the nearest one, within rounding) serves the step that starts there. A call between
    two scheduled sigmas (an SDE, second-order or adaptive evaluation) is taken to serve the step that brackets it; the
    outer schedule is all the model sees, so for solvers with their own inner steps this is an estimate. A call above
    the schedule, on its last entry, or on a schedule that does not strictly descend is left to ComfyUI's own choice.
    """
    if not descends(schedule):
        return None
    i = min(range(len(schedule)), key=lambda j: abs(schedule[j] - sigma))
    if same_point(schedule[i], sigma):
        return (schedule[i], schedule[i + 1]) if i + 1 < len(schedule) else None
    for hi, lo in zip(schedule, schedule[1:]):
        if hi > sigma > lo:
            return hi, lo
    return None


def overlap_weights(a: float, b: float, grid: list[float]) -> dict[int, float] | None:
    """Stage index -> the share of the stroke a -> b (a > b) that lies in that stage of the descending grid.

    An end that is a grid point within rounding is taken as that point, so a stroke that runs between two grid points
    lies in one stage only.
    """
    a = next((g for g in grid if same_point(g, a)), a)
    b = next((g for g in grid if same_point(g, b)), b)
    shares = {}
    for k in range(len(grid) - 1):
        part = min(a, grid[k]) - max(b, grid[k + 1])
        if part > 0:
            shares[k] = part
    total = sum(shares.values())
    if total <= 0:
        return None
    return {k: part / total for k, part in shares.items()}


def stage_weights(sigma: float, schedule: list[float], grid: list[float]) -> dict[int, float] | None:
    """The heads a call at `sigma` takes under `by stage`; None leaves the call to ComfyUI's own choice.

    One rule on every schedule, the checkpoint's own grid included (the user, 2026-11-28).
    """
    stroke = stroke_of(sigma, schedule)
    return None if stroke is None else overlap_weights(stroke[0], stroke[1], grid)


def core_heads(sigma: float, schedule: list[float], grid: list[float]) -> list[int]:
    """ComfyUI's own choice, restated for tests and readouts: the heads from the grid point nearest `sigma` to the one
    nearest the next scheduled sigma, at least one (model.py, FinalLayer.forward).

    Pass `sigma` as the model sees it (float32 timestep round trip): midway between two grid points the choice flips on
    that rounding (MEASURED: simple 20 at 0.38239, 0.150382 from both grid points, core took head 5 for a stroke that
    lies wholly in stage 4)."""
    def nearest(s):
        return min(range(len(grid)), key=lambda k: abs(grid[k] - s))
    i = min(range(len(schedule)), key=lambda j: abs(schedule[j] - sigma))
    start = min(nearest(sigma), len(grid) - 2)
    stop = max(nearest(schedule[min(i + 1, len(schedule) - 1)]), start + 1)
    return list(range(start, stop))


# --- The head switch on the model. ---

class StageHeads:
    """Stands in for one final layer's forward, for one model call (set by `StageHeadsWrapper`)."""

    def __init__(self, forward, counter: dict):
        self._forward = forward      # the layer's forward at that moment: the class's own, or another node's
        self._counter = counter

    def __call__(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        self._counter["reached"] += 1
        weights = None
        if sample_sigmas is not None and grids:
            schedule = [float(s) for s in torch.as_tensor(sample_sigmas).flatten().tolist()]
            weights = stage_weights(float(sigma), schedule, [float(g) for g in grids[0]])
        if not weights:
            return self._forward(x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)
        self._counter["staged"] += 1
        grid = grids[0]
        like = torch.as_tensor(sample_sigmas)
        mixed = None
        for k, share in weights.items():
            points = torch.tensor([float(grid[k]), float(grid[k + 1])], dtype=like.dtype, device=like.device)
            part = self._forward(x, t_emb, video_seg, audio_seg, float(grid[k]), points, grids)
            if len(weights) == 1:
                return part
            mixed = [share * p for p in part] if mixed is None else [m + share * p for m, p in zip(mixed, part)]
        return mixed


class StageHeadsWrapper:
    """DIFFUSION_MODEL wrapper: the running model's final layer takes its heads by stage for this call, then is restored.

    Counts its calls and the calls that reached the final layer, so the node can say when another patch kept the
    switch from working.
    """

    def __init__(self):
        self.counter = {"calls": 0, "reached": 0, "staged": 0}

    def __call__(self, executor, *args, **kwargs):
        self.counter["calls"] += 1
        layer = executor.class_obj.final_layer
        had_own = "forward" in layer.__dict__
        own = layer.__dict__.get("forward")
        layer.forward = StageHeads(layer.forward, self.counter)
        try:
            return executor(*args, **kwargs)
        finally:
            if had_own:
                layer.forward = own
            else:
                layer.__dict__.pop("forward", None)   # an inner wrapper may already have removed it


def image_grid(model) -> list[float]:
    """The checkpoint's own sigma grid; raises when the model is not H3 Image with its stacked heads."""
    dm = model.get_model_object("diffusion_model")
    # A clone can override just the grid while another clone is still loaded.
    # Comfy resolves both pending leaf patches and their saved originals by exact path.
    grid_path = "diffusion_model.pdd_sigmas"
    if grid_path in model.object_patches or grid_path in model.object_patches_backup:
        grid = model.get_model_object(grid_path)
    else:
        grid = getattr(dm, "pdd_sigmas", None)
    layer = getattr(dm, "final_layer", None)
    heads = getattr(layer, "pdd_steps", 1) if layer is not None else 1
    if not grid or heads < 2 or len(grid) != heads + 1 or not descends([float(s) for s in grid]):
        raise ValueError("Luna-H3-ImageSampler needs a MiniMax H3 Image checkpoint with its stacked output heads and "
                         "their descending sigma grid; this model has none.")
    return [float(s) for s in grid]


def refuse_hidden_layer(model):
    """Raises when another object patch would hide the final layer from `by stage` or bypass it."""
    for key in model.object_patches:
        if any(key == guarded or guarded.startswith(key + ".") for guarded in GUARDED_PATCHES):
            raise ValueError(f"Luna-H3-ImageSampler: another node already patches '{key}', so head_rule 'by stage' "
                             "cannot reach the model's final layer. Use 'core', or remove that patch.")


def with_stage_heads(model) -> tuple:
    """A clone of `model` whose final layer takes its heads by stage, and the wrapper (for its counter)."""
    refuse_hidden_layer(model)
    patched = model.clone()
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    patched.remove_wrappers_with_key(kind, WRAPPER_KEY)
    wrapper = StageHeadsWrapper()
    patched.add_wrapper_with_key(kind, WRAPPER_KEY, wrapper)
    return patched, wrapper


def schedule_for(model, scheduler: str, steps: int, grid: list[float]) -> torch.Tensor:
    """`h3 grid`: the checkpoint's six strokes. Any other name: ComfyUI's scheduler, as BasicScheduler at denoise 1."""
    if scheduler == H3_GRID:
        return torch.FloatTensor(grid)
    return comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, steps).cpu()


class _PromptGuider(comfy.samplers.CFGGuider):
    """The plain prompt alone at CFG 1, as ComfyUI's BasicGuider: H3 Image is distilled without guidance."""

    def set_conds(self, positive):
        self.inner_set_conds({"positive": positive})


def sample(model, positive, latent: dict, sampler, sigmas: torch.Tensor, noise_seed: int) -> dict:
    """One sampler call, the way SamplerCustomAdvanced makes it with RandomNoise and BasicGuider."""
    guider = _PromptGuider(model)
    guider.set_conds(positive)
    patcher = guider.model_patcher   # with hooked conditioning, set_conds can hand over to another patcher
    latent = latent.copy()
    samples = comfy.sample.fix_empty_latent_channels(patcher, latent["samples"], latent.get("downscale_ratio_spacial"),
                                                     latent.get("downscale_ratio_temporal"))
    latent["samples"] = samples
    noise = comfy.sample.prepare_noise(samples, noise_seed, latent.get("batch_index"))
    callback = latent_preview.prepare_callback(patcher, sigmas.shape[-1] - 1, {})
    result = guider.sample(noise, samples, sampler, sigmas, denoise_mask=latent.get("noise_mask"), callback=callback,
                           disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=noise_seed)
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = result.to(comfy.model_management.intermediate_device())
    return out


def lcm_sampler(noise: float):
    """KSampler's lcm, with `noise` times the noise it puts back after each step but the last."""
    return comfy.samplers.ksampler("lcm", {"s_noise": float(noise), "s_noise_end": float(noise), "noise_clip_std": 0.0})


DESCRIPTION = """\
The painter's sampler for MiniMax H3 Image. Any sampler, any scheduler, any step count.

With nothing in the sampler socket it uses lcm, which takes the harshness off H3 Image's light and skin. lcm_noise is how much noise lcm puts back after each step: 1 is KSampler's lcm, below 1 starts each step a little cleaner. A sampler wired to the socket takes lcm's place, and lcm_noise is then off.

scheduler "h3 grid" runs the checkpoint's own six strokes, the grid its six output heads were trained on; steps is then ignored. Any other scheduler makes its own strokes.

head_rule chooses which trained head each stroke gets. core is ComfyUI's own choice: the grid points nearest the stroke's start and end. by stage gives each stroke the heads of the stages it passes through, weighted by how much of the stroke lies in each; a sampler's extra evaluation between two scheduled sigmas (dpm_2, dpmpp_sde and other two-call samplers) is taken to serve the step around it.

core reproduces ComfyUI exactly. by stage follows its one rule on every schedule, so the two give the same pixels only where their rules agree: on "h3 grid" with a sampler that evaluates only on the scheduled sigmas (euler, euler_ancestral, lcm, heun, dpmpp_2m, res_multistep and most others). Off the grid, by stage mixes in each stroke's share of a neighbouring stage; from about 16 steps on it also changes the main head of the strokes nearest each grid point.
"""


class LunaH3ImageSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Luna-H3-ImageSampler",
            display_name="Luna-H3-ImageSampler",
            category="Luna-MinimaxH3",
            description=DESCRIPTION,
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 Image model, from Load Diffusion Model (or after LoRA and "
                                                "patch nodes)."),
                io.Conditioning.Input("positive", tooltip="The prompt, from Luna-H3-ImageConditioning's positive."),
                io.Latent.Input("latent", tooltip="The canvas, from Luna-H3-ImageConditioning's latent."),
                io.Sampler.Input("sampler", optional=True,
                                 tooltip="Any sampler, from KSamplerSelect or another sampler node. Nothing wired: lcm."),
                io.Combo.Input("scheduler", options=SCHEDULERS, default=DEFAULT_SCHEDULER,
                               tooltip="h3 grid: the checkpoint's own six strokes, steps ignored. Any other: "
                                       "ComfyUI's scheduler asked for steps strokes."),
                io.Int.Input("steps", default=6, min=1, max=10000,
                             tooltip="Strokes asked of the scheduler; a few schedulers return one more or one less. "
                                     "Ignored by h3 grid, which has six."),
                io.Int.Input("noise_seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True,
                             tooltip="Seed of the starting noise and of the sampler's own noise."),
                io.Combo.Input("head_rule", options=HEAD_RULES, default=CORE,
                               tooltip="core: ComfyUI's own head choice. by stage: each stroke takes the heads of "
                                       "the stages it passes through, weighted by its share in each."),
                io.Float.Input("lcm_noise", default=1.0, min=0.0, max=2.0, step=0.01, optional=True,
                               tooltip="How much noise lcm puts back after each step. 1: KSampler's lcm. Used when the "
                                       "sampler socket is empty."),
            ],
            outputs=[
                io.Latent.Output("latent", tooltip="The finished picture's latent. Connect it to VAE Decode's samples."),
            ],
        )

    @classmethod
    def execute(cls, model, positive, latent, sampler=None, scheduler=DEFAULT_SCHEDULER, steps=6, noise_seed=0,
                head_rule=CORE, lcm_noise=1.0) -> io.NodeOutput:
        wrapper = None
        if sampler is None:
            sampler = lcm_sampler(lcm_noise)
        if head_rule == BY_STAGE:
            refuse_hidden_layer(model)
        grid = image_grid(model)
        sigmas = schedule_for(model, scheduler, steps, grid)
        if head_rule == BY_STAGE:
            model, wrapper = with_stage_heads(model)
        out = sample(model, positive, latent, sampler, sigmas, noise_seed)
        if wrapper is not None and wrapper.counter["calls"] and not wrapper.counter["reached"]:
            logging.warning("Luna-H3-ImageSampler: head_rule 'by stage' had no effect: the model ran %d times but never "
                            "reached its final layer through the switch (another patch or wrapper replaces it).",
                            wrapper.counter["calls"])
        return io.NodeOutput(out)
