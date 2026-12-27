"""Luna-H3-ImageStudy — between the conditioning and any sampler: the study and the lift, the painting left to the sampler.

The node paints the study on a small canvas, lifts it to the final one, and hands on everything the painting needs. The
model it hands on makes any sampler start at the handover (h3_image_canvas.HandoverStart), so a plain KSampler paints only
the remaining strokes; SamplerCustomAdvanced can take the node's sigmas instead. Same engine as Luna-H3-ImageSampler.
"""

from __future__ import annotations

import comfy.samplers
from comfy_api.latest import io, ui
from comfy_execution.graph import ExecutionBlocker

if __package__:
    from . import h3_image_canvas as canvas
    from .h3_image_canvas import (DEFAULT_HANDOVER, DEFAULT_SAMPLER, DEFAULT_SCHEDULER, DEFAULT_SHIFT, DEFAULT_STUDY_MP,
                                  HANDOVERS, SCHEDULERS, image_grid, schedule_for, stage_number)
    from .h3_image_sampler import CALM_TIP, calm_for, calm_lines, choose_sampler, refuse_handed_over
else:
    import h3_image_canvas as canvas
    from h3_image_canvas import (DEFAULT_HANDOVER, DEFAULT_SAMPLER, DEFAULT_SCHEDULER, DEFAULT_SHIFT, DEFAULT_STUDY_MP,
                                 HANDOVERS, SCHEDULERS, image_grid, schedule_for, stage_number)
    from h3_image_sampler import CALM_TIP, calm_for, calm_lines, choose_sampler, refuse_handed_over


DESCRIPTION = """\
A study for any sampler. It sits between Luna-H3-ImageConditioning and your sampler: it paints the study on a small canvas, lifts it to the final canvas, and hands on the model, the prompt and the lifted latent. Your sampler paints the rest.

Wire model, positive and latent into KSampler and leave it at 6 steps, cfg 1, simple, denoise 1: the model starts it at the handover, so it runs only the remaining strokes. SamplerCustomAdvanced works the same way, or with the node's sigmas. A sampler that already starts at the handover, or below it, is left as it is.

The sampler you use sets the painting's sampler and seed. This node sets the study's sampler, shift and noise, the handover and the painting's shift. ComfyUI keeps the study while you change only the painting.

calm tells strokes 4 to 6 that the picture is noisier than it is, so the model invents less fine detail there: fewer moles and specks. The model carries it to your sampler. It goes by stage, so at stage 1 and 2 the study does not change.

handover off passes everything through with the painting's shift and calm: the one-canvas control. A final canvas no larger than the study is passed through the same way.

The study's size does not depend on the final size: the same seed, shape and prompt give the same study at any resolution. study is its clean prediction, soft and unfinished; wire one to study_in to use it again.
"""


class LunaH3ImageStudy(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        upscalers, upscaler = canvas.upscalers()
        return io.Schema(
            node_id="Luna-H3-ImageStudy",
            display_name="Luna-H3-ImageStudy",
            category="Luna-MinimaxH3",
            description=DESCRIPTION,
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 Image model, from Load Diffusion Model (or after LoRA and "
                                                "patch nodes)."),
                io.Conditioning.Input("positive", tooltip="The prompt, from Luna-H3-ImageConditioning's positive."),
                io.Latent.Input("latent", tooltip="The final canvas, from Luna-H3-ImageConditioning's latent."),
                io.Combo.Input("handover", options=HANDOVERS, default=DEFAULT_HANDOVER,
                               tooltip="The H3 Image stage where the study stops and your sampler starts. off: no study."),
                io.Int.Input("noise_seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True,
                             tooltip="Seed of the study. Your sampler has its own."),
                io.Combo.Input("sampler_study", options=comfy.samplers.KSAMPLER_NAMES, default=DEFAULT_SAMPLER,
                               tooltip="The study's sampler. A sampler wired to sampler_for_study takes its place."),
                io.Float.Input("shift_study", default=DEFAULT_SHIFT, min=0.2, max=5.0, step=0.05,
                               tooltip="The study's shift of H3 Image's grid. 1: the checkpoint's own, or the shift "
                                       "already on the model."),
                io.Float.Input("noise_study", default=1.0, min=0.0, max=2.0, step=0.01,
                               tooltip="Noise put back in the study: how much noise sampler_study puts back after each "
                                       "stroke. Off for samplers whose noise has no dial."),
                io.Float.Input("shift_paint", default=DEFAULT_SHIFT, min=0.2, max=5.0, step=0.05,
                               tooltip="The shift your sampler paints on."),
                io.Combo.Input("upscaler_model", options=upscalers, default=upscaler, advanced=True,
                               tooltip="The learned H3 latent upscaler that lifts the study, from "
                                       "models/latent_upscale_models. H3 Causal needs a study exactly half the final "
                                       "width and height. Not loaded with handover off."),
                io.Float.Input("study_mp", default=DEFAULT_STUDY_MP, min=1.0, max=16.0, step=0.25, advanced=True,
                               tooltip="The study's size, 1 = 1024 x 1024 pixels, in the final shape."),
                io.Combo.Input("scheduler", options=SCHEDULERS, default=DEFAULT_SCHEDULER, advanced=True,
                               tooltip="Scheduler of the study and of the sigmas output. KSampler has its own."),
                io.Int.Input("steps", default=6, min=1, max=10000, advanced=True,
                             tooltip="Strokes of the whole schedule, for the study and the sigmas output. Ignored by "
                                     "h3 grid."),
                io.Float.Input("rho", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Share of the lifted study corrected through the VAE, where the two lifts "
                                       "disagree most. 0: the learned lift alone."),
                io.Float.Input("w_min", default=0.5, min=0.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Weakest correction inside rho's share."),
                io.Float.Input("w_max", default=1.0, min=0.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Strongest correction inside rho's share."),
                io.Float.Input("calm", default=0.0, min=0.0, max=2.0, step=0.05, optional=True, advanced=True,
                               tooltip=CALM_TIP),
                io.Conditioning.Input("positive_study", optional=True,
                                      tooltip="A prompt for the study alone. Nothing wired: positive."),
                io.Sampler.Input("sampler_for_study", optional=True,
                                 tooltip="The study's sampler, from any sampler node. Nothing wired: sampler_study."),
                io.Latent.Input("study_in", optional=True,
                                tooltip="A study to use again, from a study output. The study is then not run."),
                io.Vae.Input("vae", optional=True, tooltip="H3 Image VAE, used by rho alone."),
            ],
            outputs=[
                io.Model.Output("model", tooltip="The model on the painting's shift, starting any sampler at the "
                                                 "handover. Connect it to KSampler's model or a guider's model."),
                io.Conditioning.Output("positive", tooltip="The prompt, unchanged. Connect it to KSampler's positive."),
                io.Latent.Output("latent", tooltip="The lifted study on the final canvas. Connect it to KSampler's "
                                                   "latent_image."),
                io.Sigmas.Output("sigmas", tooltip="The painting's remaining strokes. Connect it to "
                                                   "SamplerCustomAdvanced's sigmas. KSampler does not need it."),
                io.Latent.Output("study", tooltip="The study's clean prediction at the handover, soft and unfinished. "
                                                  "Nothing comes out with handover off."),
            ],
        )

    @classmethod
    def execute(cls, model, positive, latent, handover, noise_seed, sampler_study, shift_study, noise_study, shift_paint,
                upscaler_model, study_mp, scheduler, steps, rho, w_min, w_max, positive_study=None,
                sampler_for_study=None, study_in=None, vae=None, calm=0.0) -> io.NodeOutput:
        stage = stage_number(handover)
        refuse_handed_over(model)
        calm = calm_for(model, calm)
        paint_model = canvas.calmed(canvas.shifted(model, shift_paint), calm)
        grid = image_grid(paint_model)
        schedule = schedule_for(paint_model, scheduler, steps, grid)
        lines = []
        if stage:
            final = canvas.canvas_of(latent)
            cells = canvas.study_cells(final, study_mp) if study_in is None else tuple(study_in["samples"].shape[-2:])
            if study_in is None and not canvas.needs_study(final, cells):
                lines.append(f"the final canvas is no larger than the study, {canvas.size_text(cells)}")
                stage = 0
        if not stage:
            if study_in is not None:
                raise ValueError("Luna-H3-ImageStudy: study_in is wired but handover is off; set handover to the stage "
                                 "the study was taken at")
            lines += ["no study: one canvas", f"your sampler, shift {float(shift_paint):.2f}",
                      *calm_lines(schedule, grid, calm)]
            return cls._done(paint_model, positive, latent, schedule, ExecutionBlocker(None), lines)

        canvas.check_causal_size(upscaler_model, cells, final)
        if study_in is None:
            sampler, says = choose_sampler(sampler_for_study, sampler_study, noise_study)
            study_model = canvas.calmed(canvas.shifted(model, shift_study), calm)
            study_grid = image_grid(study_model)
            study, study_sigmas = canvas.paint_study(
                study_model, positive if positive_study is None else positive_study, sampler,
                schedule_for(study_model, scheduler, steps, study_grid), study_grid, stage, cells, noise_seed)
            lines += [f"study {canvas.size_text(cells)}: {says}, shift {float(shift_study):.2f}",
                      "  " + canvas.strokes_text(study_sigmas, study_grid), *calm_lines(study_sigmas, study_grid, calm)]
            sigma_study = f"{study_grid[stage]:.4f}"
        else:
            canvas.take_study(study_in, stage, final)
            study = study_in
            lines.append(f"study {canvas.size_text(cells)}: wired to study_in")
            sigma_study = "wired"
        lifted = canvas.lift_study(study["samples"], final, paint_model, upscaler_model, vae, rho, w_min, w_max)
        sigmas = canvas.paint_part(schedule, grid, stage)
        lines += [f"handover stage {stage}: sigma {sigma_study} -> {grid[stage]:.4f}, lift {upscaler_model}"
                  + (f", rho {float(rho):.2f}" if float(rho) > 0 else ""),
                  f"your sampler paints {canvas.size_text(final)}, shift {float(shift_paint):.2f}",
                  "  sigmas output: " + canvas.strokes_text(sigmas, grid), *calm_lines(sigmas, grid, calm)]
        return cls._done(canvas.with_handover(paint_model, grid, stage), positive, {**latent, "samples": lifted}, sigmas,
                         study, lines)

    @staticmethod
    def _done(model, positive, latent, sigmas, study, lines) -> io.NodeOutput:
        text = "\n".join(lines)
        canvas.log(text)
        return io.NodeOutput(model, positive, latent, sigmas, study, ui=ui.PreviewText(text))
