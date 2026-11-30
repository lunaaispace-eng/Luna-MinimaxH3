"""The two-canvas engine for MiniMax H3 Image: a study on a small canvas, our lift, the painting at full size.

Used by Luna-H3-ImageSampler (runs both passes) and Luna-H3-ImageStudy (runs the study and the lift, and hands the
painting to any sampler). Design: plans/h3-image-painter.md.

The study's noise lives on its own small grid, so nothing continuous crosses to the full canvas. What crosses is the
clean picture the study's last stroke predicted; the painting starts from it plus new full-size noise, at its own sigma
for the handover stage. Each pass keeps to its own grid, so on the checkpoint's six strokes every stroke gets one head.

The shift is the rectified-flow shift applied to the checkpoint's grid with the output heads moved along with it. The
idea of shifting H3 Image's own grid is Alex240z's (github.com/Alex240z/H3-ImageSigmaFix); the code is ours.
"""

from __future__ import annotations

import copy
import logging
import math

import torch

import comfy.ldm.minimax.model as h3_model
import comfy.model_management
import comfy.patcher_extension
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview

if __package__:
    from .luna_lift import lift_video
    from .luna_upscaler import learned_latent_lift, list_upscaler_models
else:
    from luna_lift import lift_video
    from luna_upscaler import learned_latent_lift, list_upscaler_models


H3_GRID = "h3 grid"
SCHEDULERS = [H3_GRID, *comfy.samplers.SCHEDULER_NAMES]
DEFAULT_SCHEDULER = "simple"   # with lcm and 6 steps: the recipe the user chose for H3 Image (2026-11-28)
DEFAULT_SAMPLER = "lcm"
STAGES = 6
OFF = "off"
HANDOVERS = [OFF, *(f"stage {k}" for k in range(1, STAGES))]
DEFAULT_HANDOVER = "stage 2"
DEFAULT_STUDY_MP = 4.0          # the reference pipeline's default minimum generation area, 2048 x 2048
CELL = 16                       # pixels per latent cell
PATCH = 2                       # latent cells per model patch: canvas sides are multiples of 32 px
TABLE = 1000                    # ComfyUI's schedulers read sigmas from a table of this many steps
STUDY_KEY = "luna_h3_study"     # what an intermediate study latent says about itself
START_KEY = "luna_h3_image_handover"
DEFAULT_UPSCALER = "minimax_h3_latent_upscaler_3d_bf16.safetensors"
# Named shapes: a final canvas within 1% of one takes its study from the exact ratio, so every final size of a shape
# has the same study (3360 x 5024 is 0.6688, 2304 x 3456 is 0.6667).
RATIOS = (1.0, 5 / 4, 4 / 3, 7 / 5, 3 / 2, 8 / 5, 5 / 3, 16 / 9, 2.0, 21 / 9)
RATIO_TOLERANCE = 0.01


# --- The model's own grid, and the shift. ---

def descends(schedule: list[float]) -> bool:
    """True when every scheduled sigma is strictly below the one before."""
    return len(schedule) >= 2 and all(a > b for a, b in zip(schedule, schedule[1:]))


def image_grid(model) -> list[float]:
    """The sigma grid the model's heads sit on; raises when the model is not H3 Image with its stacked heads."""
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


def shifted(model, shift: float):
    """A clone on the checkpoint's grid shifted by `shift`, the heads moved with it. 1 returns the model as it came.

    The shift starts from the checkpoint's own grid, so another node's shift is replaced, never stacked.
    """
    image_grid(model)
    if float(shift) == 1.0:
        return model
    own = model.model.model_config.unet_config.get("pdd_sigmas")
    grid = [float(h3_model.time_shift_sigma(float(s), 1.0, float(shift))) for s in own]
    patched = model.clone()
    sampling = copy.deepcopy(patched.get_model_object("model_sampling"))
    sampling.register_buffer("grid", torch.tensor(grid[::-1], dtype=sampling.grid.dtype, device=sampling.grid.device))
    sampling.set_parameters()
    patched.add_object_patch("model_sampling", sampling)
    patched.add_object_patch("diffusion_model.pdd_sigmas", grid)
    return patched


def schedule_for(model, scheduler: str, steps: int, grid: list[float]) -> torch.Tensor:
    """`h3 grid`: the checkpoint's six strokes. Any other name: ComfyUI's scheduler, as BasicScheduler at denoise 1."""
    if scheduler == H3_GRID:
        return torch.FloatTensor(grid)
    return comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, steps).cpu()


# --- Stages and the two parts of a schedule. ---

def stage_number(handover) -> int:
    """`stage 3` -> 3; `off` and nothing -> 0."""
    if handover in (None, "", OFF):
        return 0
    text = str(handover)
    number = int(text.split()[-1]) if text.split()[-1].isdigit() else -1
    if not 1 <= number < STAGES:
        raise ValueError(f"handover {handover!r} is not one of {HANDOVERS}")
    return number


def grid_position(sigma: float, grid: list[float]) -> float:
    """Where sigma lies on the descending grid, in stages: 0 at the top, 1 at its first inner point, and so on."""
    if sigma >= grid[0]:
        return 0.0
    for k, (hi, lo) in enumerate(zip(grid, grid[1:])):
        if sigma >= lo:
            return k + (hi - sigma) / (hi - lo)
    return float(len(grid) - 1)


def _notch(grid: list[float]) -> float:
    # One entry of ComfyUI's table, in stages, and a little for float32: `simple` lands up to this far off the grid.
    return (len(grid) - 1) / TABLE + 1e-4


def study_part(schedule, grid: list[float], stage: int) -> torch.Tensor:
    """The strokes above the stage boundary, ending exactly on it."""
    values = [float(s) for s in schedule]
    if not descends(values):
        raise ValueError("the study's schedule must descend; this scheduler repeats a noise level")
    part = [s for s in values if grid_position(s, grid) < stage - _notch(grid)]
    if not part:
        raise ValueError(f"the study has no stroke before stage {stage}")
    return torch.FloatTensor([*part, grid[stage]])


def paint_part(schedule, grid: list[float], stage: int) -> torch.Tensor:
    """The strokes from exactly the stage boundary down."""
    values = [float(s) for s in schedule]
    if not descends(values):
        raise ValueError("the painting's schedule must descend; this scheduler repeats a noise level")
    part = [s for s in values if grid_position(s, grid) > stage + _notch(grid)]
    if not part:
        raise ValueError(f"the painting has no stroke after stage {stage}")
    return torch.FloatTensor([grid[stage], *part])


def study_cells(final_hw: tuple[int, int], study_mp: float) -> tuple[int, int]:
    """The study's latent height and width: `study_mp` (1 = 1024 x 1024 px) in the final canvas's shape, on 32 px."""
    ratio = final_hw[1] / final_hw[0]
    named = [r for base in RATIOS for r in (base, 1 / base) if abs(ratio / r - 1) <= RATIO_TOLERANCE]
    if named:
        ratio = min(named, key=lambda r: abs(ratio / r - 1))
    area = float(study_mp) * 1024 * 1024
    unit = CELL * PATCH
    width, height = math.sqrt(area * ratio) / unit, math.sqrt(area / ratio) / unit
    sizes = [(h, w) for w in {math.floor(width + 1e-9), math.ceil(width - 1e-9)}
             for h in {math.floor(height + 1e-9), math.ceil(height - 1e-9)} if h >= 1 and w >= 1]
    h, w = min(sizes, key=lambda s: (abs(s[1] / s[0] / ratio - 1), abs(s[0] * s[1] - width * height)))
    return h * PATCH, w * PATCH


def needs_study(final_hw: tuple[int, int], cells: tuple[int, int]) -> bool:
    """A final canvas no larger than the study is painted directly."""
    return final_hw[0] > cells[0] and final_hw[1] > cells[1]


# --- Samplers. ---

# Samplers whose added noise `s_noise` scales, MEASURED on the test model (tests/test_h3_image_canvas.py checks the list).
NOISE_SAMPLERS = (
    "euler_ancestral", "euler_ancestral_cfg_pp", "exp_heun_2_x0_sde", "dpm_2_ancestral", "dpmpp_2s_ancestral",
    "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m_sde", "dpmpp_2m_sde_gpu",
    "dpmpp_2m_sde_heun", "dpmpp_2m_sde_heun_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu", "lcm",
    "res_multistep_ancestral", "res_multistep_ancestral_cfg_pp", "er_sde", "seeds_2", "seeds_3", "sa_solver",
    "sa_solver_pece",
)


def adds_noise(name: str) -> bool:
    return name in NOISE_SAMPLERS


def named_sampler(name: str, noise: float = 1.0):
    """KSampler's `name`; `noise` scales what it puts back after each stroke, where it puts any back."""
    options = {}
    if name == "lcm":
        options = {"s_noise": float(noise), "s_noise_end": float(noise), "noise_clip_std": 0.0}
    elif adds_noise(name) and float(noise) != 1.0:
        options = {"s_noise": float(noise)}
    return comfy.samplers.ksampler(name, options)


def wired_name(sampler) -> str:
    function = getattr(sampler, "sampler_function", None)
    name = getattr(function, "__name__", "") or type(sampler).__name__
    return name[len("sample_"):] if name.startswith("sample_") else name


class PromptGuider(comfy.samplers.CFGGuider):
    """The plain prompt alone at CFG 1, as ComfyUI's BasicGuider: H3 Image is distilled without guidance."""

    def set_conds(self, positive):
        self.inner_set_conds({"positive": positive})


def sample(model, positive, latent: dict, sampler, sigmas: torch.Tensor, noise_seed: int, on_x0=None) -> dict:
    """One sampler call, the way SamplerCustomAdvanced makes it with RandomNoise and BasicGuider.

    `on_x0` gets each stroke's clean prediction, in VAE space.
    """
    guider = PromptGuider(model)
    guider.set_conds(positive)
    patcher = guider.model_patcher   # with hooked conditioning, set_conds can hand over to another patcher
    latent = latent.copy()
    samples = comfy.sample.fix_empty_latent_channels(patcher, latent["samples"], latent.get("downscale_ratio_spacial"),
                                                     latent.get("downscale_ratio_temporal"))
    latent["samples"] = samples
    noise = comfy.sample.prepare_noise(samples, noise_seed, latent.get("batch_index"))
    preview = latent_preview.prepare_callback(patcher, sigmas.shape[-1] - 1, {})
    last = {}

    def callback(step, x0, x, total_steps):
        if on_x0 is not None:
            last["x0"] = x0
        return preview(step, x0, x, total_steps)

    result = guider.sample(noise, samples, sampler, sigmas, denoise_mask=latent.get("noise_mask"), callback=callback,
                           disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=noise_seed)
    if on_x0 is not None:
        if "x0" not in last:
            raise RuntimeError("this sampler reported no prediction, so there is no study to hand over")
        on_x0(patcher.model.process_latent_out(last["x0"].cpu()))
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out["samples"] = result.to(comfy.model_management.intermediate_device())
    return out


# --- The study, the lift, and the painting's start. ---

def canvas_of(latent: dict) -> tuple[int, int]:
    """The final canvas in latent cells; refuses what a study cannot honour."""
    samples = latent["samples"]
    if samples.ndim < 4 or samples.shape[0] != 1:
        raise ValueError("the two-canvas painting takes one empty H3 Image latent")
    if latent.get("noise_mask") is not None:
        raise ValueError("the two-canvas painting does not take a noise mask; set handover to off")
    if int(torch.count_nonzero(samples)) > 0:
        raise ValueError("the latent input is the empty final canvas; this one already holds a picture. "
                         "Set handover to off, or wire a study to study_in")
    return int(samples.shape[-2]), int(samples.shape[-1])


def empty_study(cells: tuple[int, int]) -> dict:
    return {"samples": torch.zeros((1, 24, 1, *cells), device=comfy.model_management.intermediate_device())}


def paint_study(model, positive, sampler, schedule, grid, stage: int, cells, noise_seed: int) -> tuple[dict, torch.Tensor]:
    """The study up to the handover. Returns its last clean prediction as a labelled latent, and the sigmas it ran."""
    sigmas = study_part(schedule, grid, stage)
    seen = {}
    sample(model, positive, empty_study(cells), sampler, sigmas, noise_seed, on_x0=lambda x0: seen.__setitem__("x0", x0))
    estimate = seen["x0"].to(comfy.model_management.intermediate_device())
    return {"samples": estimate, STUDY_KEY: {"stage": stage, "finished": False}}, sigmas


def take_study(study: dict, stage: int, final_hw: tuple[int, int]) -> torch.Tensor:
    """A wired study, checked against the handover the node is set to."""
    info = study.get(STUDY_KEY)
    samples = study["samples"]
    if info is not None and info.get("finished"):
        raise ValueError("study_in holds a finished small picture. Decode it and use it as a picture in "
                         "Luna-H3-ImageConditioning's Edit; only a study taken at a handover can be painted on")
    if info is not None and int(info["stage"]) != stage:
        raise ValueError(f"study_in was taken at stage {info['stage']} and handover says stage {stage}; "
                         f"set handover to stage {info['stage']}")
    if samples.ndim != 5 or samples.shape[:3] != (1, 24, 1):
        raise ValueError(f"study_in must be one H3 Image latent, got {tuple(samples.shape)}")
    if not needs_study(final_hw, tuple(samples.shape[-2:])):
        raise ValueError("study_in is not smaller than the final canvas")
    return samples


def lift_study(estimate: torch.Tensor, final_hw, model, upscaler: str, vae=None, rho: float = 0.0, w_min: float = 0.0,
               w_max: float = 0.0) -> torch.Tensor:
    """The study at the final size: Luna's lift with the learned upscaler. Nearest is not offered, it tears faces."""
    if not upscaler or upscaler == "none":
        raise ValueError("no H3 latent upscaler found. Put a minimax_h3_latent_upscaler_3d file in "
                         "models/latent_upscale_models, or set handover to off")
    if float(rho) > 0.0 and float(w_max) > 0.0 and vae is None:
        raise ValueError("rho above 0 corrects the lift through the VAE: wire vae, or set rho to 0")
    with torch.no_grad():
        return lift_video(estimate, vae, tuple(final_hw), float(rho), float(w_min), float(w_max),
                          model.get_model_object("latent_format"),
                          latent_lifter=lambda z, hw: learned_latent_lift(z, hw, upscaler)).detach()


def upscalers() -> tuple[list[str], str]:
    """The learned upscalers found, and the one to start on."""
    names = [n for n in list_upscaler_models() if n != "none"] or ["none"]
    default = next((n for n in names if n.rsplit("/", 1)[-1] == DEFAULT_UPSCALER), names[0])
    return names, default


class HandoverStart:
    """OUTER_SAMPLE wrapper: any sampler on this model starts at the handover.

    A sampler that comes with a whole schedule (a plain KSampler) runs only its strokes from the stage boundary down.
    One that already starts there (the node's sigmas, KSampler Advanced) is left as it is, and so is a later pass that
    starts below it.
    """

    def __init__(self, grid: list[float], stage: int):
        self.grid, self.stage = list(grid), stage

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                 disable_pbar=False, seed=None, **kwargs):
        position = grid_position(float(sigmas[0]), self.grid)
        if position >= self.stage - _notch(self.grid):
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, **kwargs)
        if position > _notch(self.grid):
            raise ValueError("Luna-H3-ImageStudy: the sampler starts part-way above the handover. Run it at denoise 1, "
                             "or wire the node's sigmas")
        if int(torch.count_nonzero(latent_image)) == 0:
            raise ValueError("Luna-H3-ImageStudy: the sampler got an empty latent. Wire the node's latent to it")
        cut = paint_part(sigmas, self.grid, self.stage).to(sigmas)
        skipped = len(sigmas) - len(cut)

        def shown(step, x0, x, total_steps):
            return callback(step + skipped, x0, x, total_steps + skipped)

        return executor(noise, latent_image, sampler, cut, denoise_mask, shown if callback is not None else None,
                        disable_pbar, seed, **kwargs)


def with_handover(model, grid: list[float], stage: int):
    """A clone of `model` on which any sampler starts at the handover."""
    patched = model.clone()
    kind = comfy.patcher_extension.WrappersMP.OUTER_SAMPLE
    patched.remove_wrappers_with_key(kind, START_KEY)
    patched.add_wrapper_with_key(kind, START_KEY, HandoverStart(grid, stage))
    return patched


# --- The readout. ---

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


def strokes_text(sigmas, grid: list[float]) -> str:
    """Every scheduled stroke with the head ComfyUI gives it, counted from 1: `0.8875 h3, 0.7500 h4`."""
    values = [float(s) for s in sigmas]
    parts = []
    for s in values[:-1]:
        seen = float(torch.tensor(s, dtype=torch.float32) * 1000.0) / 1000.0
        heads = "+".join(str(h + 1) for h in core_heads(seen, values, grid))
        parts.append(f"{s:.4f} h{heads}")
    return ", ".join(parts)


def size_text(cells: tuple[int, int]) -> str:
    h, w = cells[0] * CELL, cells[1] * CELL
    return f"{w}x{h} ({w * h / 1e6:.1f} MP)"


def log(text: str) -> None:
    logging.info("[Luna-H3-Image] %s", text.replace("\n", " | "))
