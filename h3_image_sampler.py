"""Luna-H3-ImageSampler — the painter's sampler for MiniMax H3 Image (plans/h3-image-painter.md).

Step 3, the skeleton: any sampler, any scheduler (plus "h3 grid", the checkpoint's own six-stage grid), any step
count, and the head switch. The dials (picture weight, noise pressure, refine passes) come in Step 5.

H3 Image is distilled to six strokes with six trained output heads, one per stage of its own sigma grid. ComfyUI
gives a model call the heads between the grid points nearest the call's sigma and the next scheduled sigma
(comfy/ldm/minimax/model.py, FinalLayer.forward). `by stage` gives each stroke the heads of the stages it actually
passes through, weighted by how much of the stroke lies in each. It works by calling ComfyUI's own forward once per
stage, with the stage's two grid points in place of the call's sigma and schedule, so ComfyUI itself picks that
head, then mixing the outputs. The head bank is linear in its weights, so mixing outputs is mixing heads; no core
code is copied.

The switch is a DIFFUSION_MODEL wrapper on a clone of the model: at each call it finds the final layer of the model
object actually running (a clone ComfyUI makes for low VRAM, hooks or several GPUs can hold another one) and stands
in for its forward for that call only.
"""

from __future__ import annotations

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
PATCH_KEY = "diffusion_model.final_layer.forward"   # the place the switch stands in for; another patch there is refused
WRAPPER_KEY = "luna_h3_image_stage_heads"
# The model sees sigma as float(timestep) / 1000 from a float32 timestep (model.py, MiniMaxH3ImageModel._forward), so a
# grid point arrives about 1e-7 off. Values this close count as the same point.
TOLERANCE = 1e-5


# --- The stage rule. Plain floats, no torch, so the tests can check it on its own. ---

def stroke_of(sigma: float, schedule: list[float], tol: float = TOLERANCE) -> tuple[float, float] | None:
    """The stroke a model call at `sigma` serves, as (from, to); None when it cannot be told.

    A call on a scheduled sigma serves the step that starts there. A call between two scheduled sigmas (an SDE or
    second-order evaluation) serves the step that brackets it. A call above the schedule, on its last entry, or on a
    schedule that does not descend is left to ComfyUI's own choice.
    """
    for i, s in enumerate(schedule):
        if abs(s - sigma) <= tol:
            if i + 1 < len(schedule) and schedule[i + 1] < s:
                return s, schedule[i + 1]
            return None
    for hi, lo in zip(schedule, schedule[1:]):
        if hi > sigma > lo:
            return hi, lo
    return None


def overlap_weights(a: float, b: float, grid: list[float], tol: float = TOLERANCE) -> dict[int, float] | None:
    """Stage index -> the share of the stroke a -> b (a > b) that lies in that stage of the descending grid.

    Ends within `tol` of a grid point are taken as that point, so a stroke on the grid lies in one stage only.
    """
    a = next((g for g in grid if abs(g - a) <= tol), a)
    b = next((g for g in grid if abs(g - b) <= tol), b)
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
    """The heads a call at `sigma` takes under `by stage`; None leaves the call to ComfyUI's own choice."""
    stroke = stroke_of(sigma, schedule)
    return None if stroke is None else overlap_weights(stroke[0], stroke[1], grid)


def core_heads(sigma: float, schedule: list[float], grid: list[float]) -> list[int]:
    """ComfyUI's own choice, restated for tests and readouts: the heads from the grid point nearest `sigma` to the one
    nearest the next scheduled sigma, at least one (model.py, FinalLayer.forward)."""
    def nearest(s):
        return min(range(len(grid)), key=lambda k: abs(grid[k] - s))
    i = min(range(len(schedule)), key=lambda j: abs(schedule[j] - sigma))
    start = min(nearest(sigma), len(grid) - 2)
    stop = max(nearest(schedule[min(i + 1, len(schedule) - 1)]), start + 1)
    return list(range(start, stop))


# --- The head switch on the model. ---

class StageHeads:
    """Stands in for one final layer's forward, for one model call (set by `_stage_heads_wrapper`)."""

    def __init__(self, layer):
        # The class's own forward, bound to this layer: never an earlier patch left on the instance.
        self._forward = type(layer).forward.__get__(layer, type(layer))

    def __call__(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        weights = None
        if sample_sigmas is not None and grids:
            schedule = [float(s) for s in torch.as_tensor(sample_sigmas).flatten().tolist()]
            weights = stage_weights(float(sigma), schedule, [float(g) for g in grids[0]])
        if not weights:
            return self._forward(x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)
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


def image_grid(model) -> list[float]:
    """The checkpoint's own sigma grid; raises when the model is not H3 Image with its stacked heads."""
    dm = model.get_model_object("diffusion_model")
    grid = getattr(dm, "pdd_sigmas", None)
    layer = getattr(dm, "final_layer", None)
    heads = getattr(layer, "pdd_steps", 1) if layer is not None else 1
    if not grid or heads < 2 or len(grid) != heads + 1:
        raise ValueError("Luna-H3-ImageSampler needs a MiniMax H3 Image checkpoint with its stacked output heads; "
                         "this model has none.")
    return [float(s) for s in grid]


def _stage_heads_wrapper(executor, *args, **kwargs):
    """DIFFUSION_MODEL wrapper: the running model's final layer takes its heads by stage for this call, then is restored."""
    layer = executor.class_obj.final_layer
    had_own = "forward" in layer.__dict__
    own = layer.__dict__.get("forward")
    layer.forward = StageHeads(layer)
    try:
        return executor(*args, **kwargs)
    finally:
        if had_own:
            layer.forward = own
        else:
            del layer.forward


def with_stage_heads(model):
    """A clone of `model` whose final layer takes its heads by stage. Refuses when another patch holds that place."""
    for key in model.object_patches:
        if key == PATCH_KEY or PATCH_KEY.startswith(key + "."):
            raise ValueError(f"Luna-H3-ImageSampler: another node already patches '{key}', so head_rule 'by stage' "
                             "cannot be applied. Use 'core', or remove that patch.")
    patched = model.clone()
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, _stage_heads_wrapper)
    return patched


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
    latent = latent.copy()
    samples = comfy.sample.fix_empty_latent_channels(model, latent["samples"], latent.get("downscale_ratio_spacial"),
                                                     latent.get("downscale_ratio_temporal"))
    latent["samples"] = samples
    noise = comfy.sample.prepare_noise(samples, noise_seed, latent.get("batch_index"))
    callback = latent_preview.prepare_callback(model, sigmas.shape[-1] - 1, {})
    result = guider.sample(noise, samples, sampler, sigmas, denoise_mask=latent.get("noise_mask"), callback=callback,
                           disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=noise_seed)
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = result.to(comfy.model_management.intermediate_device())
    return out


DESCRIPTION = """\
The painter's sampler for MiniMax H3 Image. Any sampler, any scheduler, any step count.

scheduler "h3 grid" runs the checkpoint's own six strokes, the grid its six output heads were trained on; steps is then ignored. Any other scheduler makes its own strokes.

head_rule chooses which trained head each stroke gets. core is ComfyUI's own choice: the grid points nearest the stroke's start and end. by stage gives each stroke the heads of the stages it passes through, weighted by how much of the stroke lies in each; a sampler's extra evaluation between two scheduled sigmas (dpm_2, dpmpp_sde and other two-call samplers) gets the stage of the step it serves.

On "h3 grid" with a sampler that evaluates only on the scheduled sigmas (euler, euler_ancestral, lcm, heun, dpmpp_2m, res_multistep and most others) both give the same pixels. Off the grid, by stage mixes in each stroke's share of a neighbouring stage; from about 16 steps on it also changes the main head of the strokes nearest each grid point.

The picture weight, noise pressure and refine dials come in a later step.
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
                io.Conditioning.Input("positive", tooltip="The prompt, from MiniMaxH3ImageConditioning's positive."),
                io.Latent.Input("latent", tooltip="The canvas, from MiniMaxH3ImageConditioning's LATENT."),
                io.Sampler.Input("sampler", tooltip="Any sampler, from KSamplerSelect or another sampler node."),
                io.Combo.Input("scheduler", options=SCHEDULERS, default=H3_GRID,
                               tooltip="h3 grid: the checkpoint's own six strokes, steps ignored. Any other: "
                                       "ComfyUI's scheduler with steps strokes."),
                io.Int.Input("steps", default=6, min=1, max=200,
                             tooltip="Number of strokes. Ignored by h3 grid, which has six."),
                io.Int.Input("noise_seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True,
                             tooltip="Seed of the starting noise and of the sampler's own noise."),
                io.Combo.Input("head_rule", options=HEAD_RULES, default=CORE,
                               tooltip="core: ComfyUI's own head choice. by stage: each stroke takes the heads of "
                                       "the stages it passes through, weighted by its share in each."),
            ],
            outputs=[
                io.Latent.Output("latent", tooltip="The finished picture's latent. Connect it to VAE Decode's samples."),
            ],
        )

    @classmethod
    def execute(cls, model, positive, latent, sampler, scheduler, steps, noise_seed, head_rule) -> io.NodeOutput:
        grid = image_grid(model)
        sigmas = schedule_for(model, scheduler, steps, grid)
        if head_rule == BY_STAGE:
            model = with_stage_heads(model)
        return io.NodeOutput(sample(model, positive, latent, sampler, sigmas, noise_seed))
