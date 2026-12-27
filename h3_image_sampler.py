"""Luna-H3-ImageSampler — the painter's sampler for MiniMax H3 Image: a study, our lift, the painting.

One node, the way Luna-H3-Sampler runs a video: the study on a small canvas decides light, layout and the woman, the lift
carries its clean prediction to the final canvas, the painting finishes it there. Each pass has its own sampler, shift and
noise. The engine is h3_image_canvas.py; Luna-H3-ImageStudy uses the same one. Design: plans/h3-image-painter.md.

With handover off the node paints one canvas, exactly as it did before the study existed.

The head switch: H3 Image is distilled to six strokes with six trained output heads, one per stage of its own sigma grid.
ComfyUI gives a model call the heads between the grid points nearest the call's sigma and the next scheduled sigma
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

import comfy.patcher_extension
import comfy.samplers
from comfy_api.latest import io, ui
from comfy_execution.graph import ExecutionBlocker

if __package__:
    from . import h3_image_canvas as canvas
    from .h3_image_canvas import (CALL_SAMPLER, CALL_SCHEDULER, CALL_SHIFT, CALL_STUDY_MP, DEFAULT_HANDOVER,
                                  DEFAULT_SAMPLER, DEFAULT_SCHEDULER, DEFAULT_SHIFT, DEFAULT_STUDY_MP, H3_GRID,
                                  HANDOVERS, OFF, SCHEDULERS, STUDY_KEY, core_heads, descends, image_grid,
                                  named_sampler, sample, schedule_for, stage_number)
else:
    import h3_image_canvas as canvas
    from h3_image_canvas import (CALL_SAMPLER, CALL_SCHEDULER, CALL_SHIFT, CALL_STUDY_MP, DEFAULT_HANDOVER,
                                 DEFAULT_SAMPLER, DEFAULT_SCHEDULER, DEFAULT_SHIFT, DEFAULT_STUDY_MP, H3_GRID,
                                 HANDOVERS, OFF, SCHEDULERS, STUDY_KEY, core_heads, descends, image_grid,
                                 named_sampler, sample, schedule_for, stage_number)

_PromptGuider = canvas.PromptGuider
CORE, BY_STAGE = "core", "by stage"
HEAD_RULES = [CORE, BY_STAGE]
PAINT, STUDY_ONLY = "paint", "study only"
MODES = [PAINT, STUDY_ONLY]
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
        with canvas.stand_in(layer, StageHeads(layer.forward, self.counter)):
            return executor(*args, **kwargs)


def refuse_hidden_layer(model, dial="head_rule 'by stage'", instead="Use 'core'"):
    """Raises when another object patch would hide the final layer from a dial that needs it, or bypass it."""
    for key in model.object_patches:
        if any(key == guarded or guarded.startswith(key + ".") for guarded in GUARDED_PATCHES):
            raise ValueError(f"Luna-H3-Image: another node already patches '{key}', so {dial} cannot reach the model's "
                             f"final layer. {instead}, or remove that patch.")


def calm_for(model, calm: float) -> float:
    """The calm a pass on `model` runs with: the dial's, or at 0 what is already on the model."""
    amount = float(calm) or canvas.calm_of(model)
    if amount:
        refuse_hidden_layer(model, "calm", "Take calm off this model")
    return amount


def with_stage_heads(model) -> tuple:
    """A clone of `model` whose final layer takes its heads by stage, and the wrapper (for its counter)."""
    refuse_hidden_layer(model)
    patched = model.clone()
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    patched.remove_wrappers_with_key(kind, WRAPPER_KEY)
    wrapper = StageHeadsWrapper()
    patched.add_wrapper_with_key(kind, WRAPPER_KEY, wrapper)
    return patched, wrapper


def lcm_sampler(noise: float):
    """KSampler's lcm, with `noise` times the noise it puts back after each step but the last."""
    return named_sampler("lcm", noise)


class _Heads:
    """Puts the chosen head rule on a model, and reports a switch that never reached the final layer."""

    def __init__(self, rule: str):
        self.rule, self.wrappers = rule, []

    def on(self, model):
        if self.rule != BY_STAGE:
            return model
        model, wrapper = with_stage_heads(model)
        self.wrappers.append(wrapper)
        return model

    def report(self):
        for wrapper in self.wrappers:
            if wrapper is not None and wrapper.counter["calls"] and not wrapper.counter["reached"]:
                logging.warning("Luna-H3-ImageSampler: head_rule 'by stage' had no effect: the model ran %d times but "
                                "never reached its final layer through the switch (another patch or wrapper replaces "
                                "it).", wrapper.counter["calls"])


def calm_lines(sigmas, grid, calm: float) -> list[str]:
    """The readout's line on calm; nothing when it is off."""
    return [f"  calm {float(calm):.2f}: " + canvas.calm_text(sigmas, grid, calm)] if calm else []


def choose_sampler(wired, name: str, noise: float):
    """The sampler of a pass and what the readout says about it."""
    if wired is not None:
        return wired, f"{canvas.wired_name(wired)} (wired), noise set by wired sampler"
    if canvas.adds_noise(name):
        return named_sampler(name, noise), f"{name}, noise put back {float(noise):.2f}"
    return named_sampler(name, 1.0), f"{name}, its noise has no dial"


CALM_TIP = ("Calms the late strokes: strokes 4 to 6 are told the picture is noisier than it is, so they invent fewer "
            "moles, specks and crust. Off the six strokes it fades in over stage 3. Made for words only; leave it at 0 with "
            "a picture. 0: off, or the calm already on the model. 1: Alex240z's amounts.")

DESCRIPTION = """\
The painter's sampler for MiniMax H3 Image: a study on a small canvas, a lift, the painting at full size.

The study runs H3 Image's first strokes on a canvas of study_mp, 8 MP by default, in the final canvas's shape. Light, layout and the person are decided there. Its size does not depend on the final size, so the same seed, shape and prompt give the same study at any resolution. At the handover its clean prediction is lifted to the final canvas and the painting runs the remaining strokes there, on new noise.

handover is the H3 Image stage where the study stops, 1 to 5 of its six strokes. off paints one canvas with the painting's settings. A final canvas no larger than the study is painted directly.

mode "study only" finishes all six strokes on the small canvas: sketch seeds cheaply, then paint the one you like, or decode it and use it as a picture in Luna-H3-ImageConditioning's Edit for another shape.

Each pass has its own sampler, shift and noise put back. A sampler wired to a pass takes the menu's place and keeps its own noise. The shift moves H3 Image's own grid and its output heads together: above 1 the late strokes run at higher noise. Noise put back is how much noise a sampler that adds noise puts back after each stroke (lcm, the ancestral and SDE samplers); on the others it does nothing.

calm tells strokes 4 to 6 that the picture is noisier than it is, so the model invents less fine detail there: fewer moles and specks. The strokes keep their length and their heads. It goes by stage, in both passes, so at stage 1 and 2 the study does not change.

study is the clean prediction the study handed over, soft and unfinished. Wire a study to study_in to paint it again with another seed or sampler. After Save Latent and Load Latent, set handover to the stage it was taken at.

scheduler and steps belong to the painting; scheduler_study and steps_study to the study. "h3 grid" and "simple" at 6 steps are the checkpoint's own strokes, one trained head each. head_rule core is ComfyUI's own head choice; by stage gives each stroke the heads of the stages it passes through, weighted by how much of the stroke lies in each. The readout shows every stroke with the head core gives it.
"""


class LunaH3ImageSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        upscalers, upscaler = canvas.upscalers()
        samplers = comfy.samplers.KSAMPLER_NAMES
        return io.Schema(
            node_id="Luna-H3-ImageSampler",
            display_name="Luna-H3-ImageSampler",
            category="Luna-MinimaxH3",
            description=DESCRIPTION,
            # The ids are what older graphs and scripts know; the frontend reads older orders (openOldGraph).
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 Image model, from Load Diffusion Model (or after LoRA and "
                                                "patch nodes)."),
                io.Conditioning.Input("positive", tooltip="The prompt, from Luna-H3-ImageConditioning's positive. Both "
                                                          "passes use it."),
                io.Latent.Input("latent", tooltip="The final canvas, from Luna-H3-ImageConditioning's latent."),
                io.Sampler.Input("sampler", optional=True,
                                 tooltip="The painting's sampler, from KSamplerSelect or another sampler node. Nothing "
                                         "wired: sampler_paint."),
                io.Combo.Input("mode", options=MODES, default=PAINT, optional=True,
                               tooltip="paint: the whole picture. study only: all six strokes on the small canvas."),
                io.Combo.Input("handover", options=HANDOVERS, default=DEFAULT_HANDOVER, optional=True,
                               tooltip="The H3 Image stage where the study stops and the painting starts. off: one "
                                       "canvas."),
                io.Int.Input("noise_seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True, optional=True,
                             tooltip="Seed of the study. The painting's new noise is this seed plus 1. With handover "
                                     "off it is the painting's seed."),
                io.Combo.Input("sampler_study", options=samplers, default=DEFAULT_SAMPLER, optional=True,
                               tooltip="The study's sampler. A sampler wired to sampler_for_study takes its place."),
                io.Float.Input("shift_study", default=DEFAULT_SHIFT, min=0.2, max=5.0, step=0.05, optional=True,
                               tooltip="The study's shift of H3 Image's grid. 1: the checkpoint's own, or the shift "
                                       "already on the model."),
                io.Float.Input("noise_study", default=1.0, min=0.0, max=2.0, step=0.01, optional=True,
                               tooltip="Noise put back in the study: how much noise sampler_study puts back after each "
                                       "stroke."),
                io.Combo.Input("sampler_paint", options=samplers, default=DEFAULT_SAMPLER, optional=True,
                               tooltip="The painting's sampler. A sampler wired to sampler takes its place."),
                io.Float.Input("shift_paint", default=DEFAULT_SHIFT, min=0.2, max=5.0, step=0.05, optional=True,
                               tooltip="The painting's shift of H3 Image's grid. 1: the checkpoint's own, or the shift "
                                       "already on the model."),
                io.Float.Input("lcm_noise", display_name="noise_paint", default=1.0, min=0.0, max=2.0, step=0.01, optional=True,
                               tooltip="Noise put back in the painting: how much noise sampler_paint puts back after "
                                       "each stroke. 1: as KSampler. Off for samplers whose noise has no dial and for a "
                                       "wired sampler."),
                io.Combo.Input("upscaler_model", options=upscalers, default=upscaler, optional=True, advanced=True,
                               tooltip="The learned H3 latent upscaler that lifts the study, from "
                                       "models/latent_upscale_models. H3 Causal needs a study exactly half the final "
                                       "width and height. Not loaded with handover off."),
                io.Float.Input("study_mp", default=DEFAULT_STUDY_MP, min=1.0, max=16.0, step=0.25, optional=True,
                               advanced=True, tooltip="The study's size, 1 = 1024 x 1024 pixels, in the final shape."),
                io.Combo.Input("scheduler_study", options=SCHEDULERS, default=DEFAULT_SCHEDULER, optional=True,
                               advanced=True, tooltip="The study's scheduler. It runs its strokes above the handover."),
                io.Int.Input("steps_study", default=6, min=1, max=10000, optional=True, advanced=True,
                             tooltip="Strokes of the study's whole schedule. Ignored by h3 grid."),
                io.Combo.Input("scheduler", display_name="scheduler_paint", options=SCHEDULERS, default=DEFAULT_SCHEDULER, optional=True, advanced=True,
                               tooltip="The painting's scheduler. h3 grid: the checkpoint's own six strokes, steps "
                                       "ignored. Any other: ComfyUI's scheduler asked for steps strokes. The painting "
                                       "runs its strokes below the handover."),
                io.Int.Input("steps", display_name="steps_paint", default=6, min=1, max=10000, optional=True, advanced=True,
                             tooltip="Strokes of the painting's whole schedule; a few schedulers return one more or one "
                                     "less. Ignored by h3 grid, which has six."),
                io.Combo.Input("head_rule", options=HEAD_RULES, default=CORE, optional=True, advanced=True,
                               tooltip="core: ComfyUI's own head choice. by stage: each stroke takes the heads of "
                                       "the stages it passes through, weighted by its share in each."),
                io.Float.Input("rho", default=0.0, min=0.0, max=1.0, step=0.01, optional=True, advanced=True,
                               tooltip="Share of the lifted study corrected through the VAE, where the two lifts "
                                       "disagree most. 0: the learned lift alone."),
                io.Float.Input("w_min", default=0.5, min=0.0, max=1.0, step=0.01, optional=True, advanced=True,
                               tooltip="Weakest correction inside rho's share."),
                io.Float.Input("w_max", default=1.0, min=0.0, max=1.0, step=0.01, optional=True, advanced=True,
                               tooltip="Strongest correction inside rho's share."),
                io.Float.Input("calm", default=0.0, min=0.0, max=2.0, step=0.05, optional=True, advanced=True,
                               tooltip=CALM_TIP),
                io.Conditioning.Input("positive_study", optional=True,
                                      tooltip="A prompt for the study alone. Nothing wired: positive."),
                io.Sampler.Input("sampler_for_study", optional=True,
                                 tooltip="The study's sampler, from any sampler node. Nothing wired: sampler_study."),
                io.Latent.Input("study_in", optional=True,
                                tooltip="A study to paint again, from this node's study output. The study is then not "
                                        "run."),
                io.Vae.Input("vae", optional=True, tooltip="H3 Image VAE, used by rho alone."),
            ],
            outputs=[
                io.Latent.Output("latent", tooltip="The finished picture's latent. Connect it to VAE Decode's samples."),
                io.Latent.Output("study", tooltip="The study's clean prediction at the handover, soft and unfinished; "
                                                  "in study only, the finished small picture. Nothing comes out with "
                                                  "one canvas."),
            ],
        )

    @classmethod
    def execute(cls, model, positive, latent, sampler=None, scheduler=CALL_SCHEDULER, steps=6, noise_seed=0,
                head_rule=CORE, lcm_noise=1.0, mode=PAINT, handover=OFF, sampler_paint=CALL_SAMPLER, shift_paint=CALL_SHIFT,
                sampler_study=CALL_SAMPLER, shift_study=CALL_SHIFT, noise_study=1.0, upscaler_model=None,
                study_mp=CALL_STUDY_MP, scheduler_study=CALL_SCHEDULER, steps_study=6, rho=0.0, w_min=0.5,
                w_max=1.0, positive_study=None, sampler_for_study=None, study_in=None, vae=None,
                calm=0.0) -> io.NodeOutput:
        if head_rule == BY_STAGE:
            refuse_hidden_layer(model)
        calm = calm_for(model, calm)
        stage = stage_number(handover)
        heads = _Heads(head_rule)
        paint_sampler, paint_says = choose_sampler(sampler, sampler_paint, lcm_noise)
        study_sampler, study_says = choose_sampler(sampler_for_study, sampler_study, noise_study)
        study_prompt = positive if positive_study is None else positive_study
        lines = []

        if mode == STUDY_ONLY:
            if study_in is not None:
                raise ValueError("Luna-H3-ImageSampler: study only paints its own study; unwire study_in")
            refuse_handed_over(model)
            cells = canvas.study_cells(tuple(latent["samples"].shape[-2:]), study_mp)
            study_model = canvas.shifted(model, shift_study)
            grid = image_grid(study_model)
            sigmas = schedule_for(study_model, scheduler_study, steps_study, grid)
            out = sample(canvas.calmed(heads.on(study_model), calm), study_prompt, canvas.empty_study(cells), study_sampler,
                         sigmas, noise_seed)
            heads.report()
            out[STUDY_KEY] = {"stage": len(grid) - 1, "finished": True}
            lines = [f"study only, finished: {canvas.size_text(cells)}",
                     f"sampler: {study_says}, shift {float(shift_study):.2f}",
                     "strokes: " + canvas.strokes_text(sigmas, grid), *calm_lines(sigmas, grid, calm)]
            return cls._done(out, dict(out), lines)

        paint_model = canvas.shifted(model, shift_paint)
        grid = image_grid(paint_model)
        schedule = schedule_for(paint_model, scheduler, steps, grid)

        if stage:
            final = canvas.canvas_of(latent)
            cells = canvas.study_cells(final, study_mp) if study_in is None else tuple(study_in["samples"].shape[-2:])
            if study_in is None and not canvas.needs_study(final, cells):
                lines.append(f"the final canvas is no larger than the study, {canvas.size_text(cells)}")
                stage = 0
        if not stage:
            if study_in is not None:
                raise ValueError("Luna-H3-ImageSampler: study_in is wired but handover is off; set handover to the "
                                 "stage the study was taken at")
            out = sample(canvas.calmed(heads.on(paint_model), calm), positive, latent, paint_sampler, schedule, noise_seed)
            heads.report()
            out.pop(STUDY_KEY, None)
            lines += [f"one canvas: {canvas.size_text(tuple(out['samples'].shape[-2:]))}",
                      f"sampler: {paint_says}, shift {float(shift_paint):.2f}",
                      "strokes: " + canvas.strokes_text(schedule, grid), *calm_lines(schedule, grid, calm)]
            return cls._done(out, ExecutionBlocker(None), lines)

        refuse_handed_over(model)
        canvas.check_causal_size(upscaler_model, cells, final)
        if study_in is None:
            study_model = canvas.shifted(model, shift_study)
            study_grid = image_grid(study_model)
            study, study_sigmas = canvas.paint_study(
                canvas.calmed(heads.on(study_model), calm), study_prompt, study_sampler,
                schedule_for(study_model, scheduler_study, steps_study, study_grid), study_grid, stage, cells, noise_seed)
            lines += [f"study {canvas.size_text(cells)}: {study_says}, shift {float(shift_study):.2f}",
                      "  " + canvas.strokes_text(study_sigmas, study_grid), *calm_lines(study_sigmas, study_grid, calm)]
            sigma_study = f"{study_grid[stage]:.4f}"
        else:
            canvas.take_study(study_in, stage, final)
            study = study_in
            lines.append(f"study {canvas.size_text(cells)}: wired to study_in")
            sigma_study = "wired"
        lifted = canvas.lift_study(study["samples"], final, paint_model, upscaler_model, vae, rho, w_min, w_max)
        sigmas = canvas.paint_part(schedule, grid, stage)
        out = sample(canvas.calmed(heads.on(paint_model), calm), positive, {**latent, "samples": lifted}, paint_sampler,
                     sigmas, (int(noise_seed) + 1) % (1 << 64))
        heads.report()
        lines += [f"handover stage {stage}: sigma {sigma_study} -> {grid[stage]:.4f}, lift {upscaler_model}"
                  + (f", rho {float(rho):.2f}" if float(rho) > 0 else ""),
                  f"painting {canvas.size_text(final)}: {paint_says}, shift {float(shift_paint):.2f}",
                  "  " + canvas.strokes_text(sigmas, grid), *calm_lines(sigmas, grid, calm)]
        return cls._done(out, study, lines)

    @staticmethod
    def _done(latent, study, lines) -> io.NodeOutput:
        text = "\n".join(lines)
        canvas.log(text)
        return io.NodeOutput(latent, study, ui=ui.PreviewText(text))


def refuse_handed_over(model):
    """A model from Luna-H3-ImageStudy starts every sampler at its handover; a second study on it would be cut short."""
    if model.get_wrappers(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, canvas.START_KEY):
        raise ValueError("this model comes from Luna-H3-ImageStudy, which already made a study. Wire the model from "
                         "before it, or set handover to off")
