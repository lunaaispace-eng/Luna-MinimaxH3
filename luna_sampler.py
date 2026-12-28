"""Luna-H3-Sampler — one node for both passes.

The base model arrives with its memory patches already applied. This node clones
it twice. Each clone gets that pass's LoRA and that pass's video/audio shift,
then `two_pass_sample` runs the shared schedule: the first `transition` steps at
the low grid, the rest at the full grid.
"""

from __future__ import annotations

import logging

import comfy.model_sampling
import comfy.samplers
import comfy.sd
import comfy.utils
import folder_paths
from comfy_api.latest import io, ui

if __package__:
    from . import luna_drafts
    from .luna_lift import lift_video
    from .luna_memory import apply_memory_saving, has_native_sparse
    from .luna_recipes import CELL, check_values, load_recipes, recipe_for, sigma_points, stretch
    from .luna_two_pass import (arm_sigmas, check_final, draft_pass, draft_sigmas, finalize_pass, finalize_sigmas,
                                two_pass_sample)
    from .luna_upscaler import check_causal_size, learned_latent_lift, list_upscaler_models, model_kind
    from .luna_windows import BLEND_SIGMA, clip_windows, one_by_one, set_windows, windows_line
else:
    import luna_drafts
    from luna_lift import lift_video
    from luna_memory import apply_memory_saving, has_native_sparse
    from luna_recipes import CELL, check_values, load_recipes, recipe_for, sigma_points, stretch
    from luna_two_pass import (arm_sigmas, check_final, draft_pass, draft_sigmas, finalize_pass, finalize_sigmas,
                               two_pass_sample)
    from luna_upscaler import check_causal_size, learned_latent_lift, list_upscaler_models, model_kind
    from luna_windows import BLEND_SIGMA, clip_windows, one_by_one, set_windows, windows_line


DESCRIPTION = """\
Pass 1 runs the first transition steps of one schedule at the low grid. Pass 2 runs the remaining steps at the full grid. Each pass clones the base model (pass 2 clones high_res_model when it is connected), loads its own LoRA and sets its own video and audio shift, then samples with its own sampler and CFG.

Pass 1 inputs are lora_low, strength_low, shift_low, audio_shift_low, sampler_low, cfg_low and scheduler_low. Pass 2 inputs are lora_high, strength_high, shift_high, audio_shift_high, sampler_high, cfg_high and scheduler_high. total_steps, transition, highres_denoise and noise_seed belong to the one shared schedule: pass 1 takes its first transition steps from its own scheduler, pass 2 the rest from its own. lowres_scale, upscaler_model, rho, w_min and w_max belong to the lift. upscaler_model selects LBH 3D, LBH 2D or H3 Causal (exactly 2×). none uses nearest. upscaler_sharpness is the 2D upscaler's own control, 1 to 6. With keep_shape on, pass 1's size moves a little when plain rounding would stretch people by more than 1 %. low_res_head is the previous scene's low-grid tail. sigmas_low and sigmas_high replace the computed schedules when they are connected.

handover_sigma splits the schedule at a noise level instead of a step number: pass 1 runs its transition steps from 1 down to it, pass 2 runs the remaining steps from it to 0, each with its own scheduler's shape on its own shift. 0 splits by step number as before. While it is set, highres_denoise is ignored.

Audio is one trajectory across both passes and finishes in pass 2, next to the full-size video. A locked song (audio mask 0) stays exact in both outputs. When sigmas_low ends at 0.01 or below, pass 1 has finished and pass 2 draws fresh noise for the audio too, as a native second pass does.

audio_from_pass_1 keeps that finished pass 1 sound instead: pass 2 gets it clean and locked and only draws the video to it. It needs a sigmas_low that ends at 0.01 or below; otherwise the node stops and says so. Off, the sound goes through both passes as before.

positive_low and negative_low are optional: conditioning built at pass 1's size, used by pass 1 only.

memory_saving (on) lets both passes use less GPU memory with the same math: each H3 block feeds sol-attn slice by slice (its spark-attn, VSA and text_and_audio run as ComfyUI runs them) and frees its attention input early, and everything else runs full size, so it costs no speed; only if the GPU actually runs out of memory, sol-attn takes the heads in groups and the dense steps, the feed-forward and the projection run in slices, for the rest of the run. The KJNodes memory nodes are not needed with it; sol-attn (BlockSparseAttention) is still needed for high resolution and length. The readout shows each stage's peak GPU memory.

latent is the full-grid result. Connect it to a save node, or to the next scene as latent_image. low_res_latent is the low-grid video with that same finished audio. Connect it to the next scene's low_res_head.

A clip longer than one window of a MiniMax H3 Context Windows node on model is finished first and enlarged after: pass 1 runs to its end (a LoRA's own steps when its recipe has them, else transition steps), its windows one after the other down to sigma 0.80 and blended from there; pass 2 then adds detail with every window blended, total_steps minus transition steps from sigma 0.80, and keeps pass 1's sound. handover_sigma and highres_denoise are not used, and the windows node's own sequential_steps and freenoise do not matter; its length, overlap and carry_frames do. For more or less detail use Draft, then Finalize with its finalize_strength. With sigmas_low, sigmas_high or a clip's low_res_head the passes run as wired. ComfyUI's console names what a windowed clip did; the line on the node always shows the recipe's own split.

render is optional: the choice of Luna-H3-Render. Draft runs pass 1 alone to its end (a LoRA's own steps when its recipe has them, else transition steps), gives that small video with its finished sound on both outputs and saves it. Finalize runs pass 2 alone on a saved draft, total_steps minus transition steps from finalize_strength, with the draft's prompt, pictures, seed, size and sound; latent is then the final and low_res_latent the draft. Without it, or with Full render, both passes run as described above.
"""


# The hand-over by noise level (2026-11-10, SPEC › Decisions log). Default 0, the step split: a node does what its
# steps say; the recipe menu (⚙) sets the hand-over a LoRA pair needs (PROPOSED by Claude 2026-11-10; the user left the choice to it).
HANDOVER_DEFAULT = 0.0
# A fresh node keeps the shape. A call that leaves the field out, a graph or program from before it, keeps its pass 1 size:
# Luna-Director-Suite's Builder works that size out itself and matches saved heads against it (2026-11-30).
KEEP_SHAPE_CALL = False
# A fresh node saves memory. A call that leaves the field out keeps the blocks as ComfyUI runs them, so
# Luna-Director-Suite's calls and graphs from before it are unchanged (2026-12-14).
MEMORY_SAVING_CALL = False
# What only pass 1 needs, or what Finalize takes from the draft: asked for when the run uses it.
FROM_THE_DRAFT = ("positive", "negative", "latent_image", "positive_low", "negative_low", "low_res_head")
ONE_CLIP = "Luna-H3-Sampler: Draft and Finalize are for one clip. With a chain of clips press Full render."
AS_WIRED = "windows: the hand-over is as wired; the windows may ghost or jump"
RenderType = io.Custom("LUNA_H3_RENDER")


def _lora_names():
    try:
        names = [name.replace("\\", "/") for name in folder_paths.get_filename_list("loras")]
    except Exception:
        names = []
    if "none" in names:
        names = [name for name in names if name != "none"]
    return ["none", *names]


def _sampler_name(sampler):
    function = getattr(sampler, "sampler_function", None)
    name = getattr(function, "__name__", "")
    if isinstance(name, str) and name.startswith("sample_"):
        return name[len("sample_"):]
    return None


def _sigma_text(sigmas):
    return ", ".join(f"{float(item):.4f}" for item in sigmas)


def _apply_shift(model, shift, audio_shift):
    """Core MiniMaxH3SigmaShift: clone, ModelSamplingAV + CONST, both transformer keys."""
    shifted = model.clone()

    class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
        pass

    original = shifted.get_model_object("model_sampling")
    model_sampling = ModelSamplingAdvanced(shifted.model.model_config)
    model_sampling.set_parameters(shift=shift, audio_shift=audio_shift)
    if hasattr(original, "noise_scale"):
        model_sampling.set_noise_scale(original.noise_scale)
    shifted.add_object_patch("model_sampling", model_sampling)
    options = shifted.model_options["transformer_options"] = shifted.model_options.get("transformer_options", {}).copy()
    options["minimax_h3_sigma_shift_video"] = shift
    options["minimax_h3_sigma_shift_audio"] = audio_shift
    return shifted


def _load_lora(model, lora_name, strength, loaded):
    """Core LoraLoaderModelOnly. `none` and strength 0 load nothing."""
    if not lora_name or lora_name == "none" or float(strength) == 0.0:
        return model
    if lora_name not in loaded:
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        loaded[lora_name] = comfy.utils.load_torch_file(path, safe_load=True)
    patched, _clip = comfy.sd.load_lora_for_models(model, None, loaded[lora_name], float(strength), 0)
    return patched


def _arm_model(model, lora_name, strength, shift, audio_shift, loaded):
    cloned = model.clone()
    cloned = _load_lora(cloned, lora_name, strength, loaded)
    armed = _apply_shift(cloned, float(shift), float(audio_shift))
    # ComfyUI hands a loaded entry to `parent` when a clone dies. A cancelled run frees these clones in one
    # collection, so the parent must be the cached input, or the entry is orphaned and never unloaded.
    armed.luna_clones, armed.parent = armed.parent, model
    return armed


def _arm_line(label, arm, sigmas):
    return (f"{label}: {arm['lora']} × {float(arm['strength']):.2f}, {arm['scheduler']}, "
            f"shift {float(arm['shift']):.1f} / {float(arm['audio_shift']):.1f}, "
            f"sigmas {_sigma_text(sigmas)}")


def _readout(low, high, sigmas_low, sigmas_high, total_steps, transition, highres_denoise, warnings, handover=None):
    lines = [f"pass 1: steps 1-{transition} (low) / pass 2: steps {transition + 1}-{total_steps} (high)"]
    if handover is not None:
        lines.append(f"handover_sigma {float(handover):.2f}"
                     + (" (highres_denoise ignored)" if highres_denoise is not None and float(highres_denoise) < 1.0 else ""))
    elif highres_denoise is not None and float(highres_denoise) < 1.0:
        lines.append(f"highres_denoise {float(highres_denoise):.2f}")
    lines += [_arm_line("pass 1", low, sigmas_low), _arm_line("pass 2", high, sigmas_high)]
    lines.append(f"hand-over sigma {float(sigmas_low[-1]):.4f} -> {float(sigmas_high[0]):.4f}")
    if len(sigmas_low) >= 2:
        lines.append(f"pass 1 last estimate from sigma {float(sigmas_low[-2]):.4f}")
    lines.extend(warnings)
    return "\n".join(lines)


def _size_line(latent, low_latent):
    """`pass 1 size 1344x768, final 1920x1088, stretch +0.8 %`, read from what came out."""
    (height, width), (low_h, low_w) = (tuple(item["samples"].unbind()[0].shape[-2:]) for item in (latent, low_latent))
    return (f"\npass 1 size {low_w * CELL}x{low_h * CELL}, final {width * CELL}x{height * CELL}, "
            f"stretch {100 * stretch((height, width), (low_h, low_w)):+.1f} %")


def _upscaler_line(name, sharpness):
    kind = model_kind(name)
    return (f"upscaler: {name}" + (" (nearest)" if name == "none" else "")
            + (f", sharpness {sharpness}" if kind == "2d" else "")
            + (" (H3 Causal 2×)" if kind == "causal" else ""))


def _memory_lines(saving, model, label, memory_log):
    lines = ["memory saving: " + ("on" if saving else "off")]
    if saving and not has_native_sparse(model):
        lines.append(f"sol-attn: none on the model; {label} attention runs dense (slow and heavy at high resolution)")
    if memory_log:
        names = (("pass_1", "pass 1"), ("lift", "lift"), ("pass_2", "pass 2"))
        lines.append("peak GPU memory: " + ", ".join(f"{name} {memory_log[key]:.1f} GB" for key, name in names if key in memory_log))
    return lines


def _blend_pass_2(high_model, high_base, latent_image, windows):
    """Every window of pass 2 blended: `high_base`'s own windows, else pass 1's. Returns what its clip runs in, or None."""
    own = clip_windows(high_base, latent_image)
    if own is None and high_base.model_options.get("context_handler") is not None:
        return None     # its windows hold the whole clip, or are another pack's: they stay as they are
    own = own if own is not None else windows
    if own is not None:
        set_windows(high_model, own, 0)
    return own


def _unused(**fields):
    """A wired list of steps, or a set field, that a draft or a final does not use: named, never silent."""
    names = [name for name, given in fields.items() if given]
    return ["not used here: " + ", ".join(names)] if names else []


def _save_draft(source, draft, seed, prompt_text, arm, scene=None):
    """Save the draft and say so. A full disk must not cost the video that was just made. `arm`: pass 1's settings.
    `scene`: the scene of a ShotList film it was made for."""
    low, final = (item["samples"].unbind()[0].shape for item in (draft, source["latent_image"]))
    frames = sum(4 if i % 5 else 1 for i in range(final[2]))
    info = {"frames": frames, "width": low[4] * CELL, "height": low[3] * CELL, "final_width": final[4] * CELL,
            "final_height": final[3] * CELL, "seed": seed, "prompt_text": prompt_text, "sampler": arm["sampler"],
            "lora": arm["lora"] if arm["lora"] != "none" and float(arm["strength"]) else "", "pass_1": arm}
    try:
        return f"DRAFT {luna_drafts.save_draft(luna_drafts.pack({**source, 'draft': draft}), info, scene)} saved"
    except Exception as error:  # safetensors reports a full disk with its own error class
        logging.warning("[Luna-H3-Sampler] the draft could not be saved: %s", error)
        return f"DRAFT not saved ({error}). The video is whole, but Finalize cannot use it."


class LunaH3Sampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        upscalers = list_upscaler_models()
        default_upscaler = next(
            (name for name in upscalers if name.rsplit("/", 1)[-1] == "minimax_h3_latent_upscaler_3d_fp16.safetensors"),
            next((name for name in upscalers if name != "none"), "none"),
        )
        return io.Schema(
            node_id="Luna-H3-Sampler",
            display_name="Luna-H3-Sampler",
            category="Luna-MinimaxH3",
            description=DESCRIPTION,
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="Base MiniMax H3 model. Memory patches are already on this chain. Each pass clones it.",
                ),
                io.Conditioning.Input("positive", lazy=True, tooltip="Positive conditioning, shared by both passes."),
                io.Conditioning.Input("negative", lazy=True, tooltip="Negative conditioning, shared by both passes."),
                io.Vae.Input(
                    "vae",
                    tooltip="Video VAE. The lift uses it for the pixel route when rho is above 0.",
                ),
                io.Latent.Input(
                    "latent_image",
                    lazy=True,
                    tooltip="H3 audio+video latent at the final size. Mask 0 keeps that region. An audio mask of 0 locks the song.",
                ),
                io.Combo.Input(
                    "lora_low",
                    options=_lora_names(),
                    default="none",
                    tooltip="Pass 1 LoRA, or none. Picking a LoRA that has a recipe fills this pass's strength, steps and shifts.",
                ),
                io.Float.Input(
                    "strength_low",
                    default=0.8,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    tooltip="Pass 1 LoRA strength. 0 loads no LoRA. 2 is the maximum.",
                ),
                io.Float.Input(
                    "shift_low",
                    default=12.0,
                    min=0.01,
                    max=100.0,
                    step=0.01,
                    tooltip="Pass 1 video sigma shift. This pass's sigmas are built on it.",
                ),
                io.Float.Input(
                    "audio_shift_low",
                    default=3.0,
                    min=0.01,
                    max=100.0,
                    step=0.01,
                    tooltip="Pass 1 audio sigma shift. The audio level follows this and the video shift.",
                ),
                io.Sampler.Input("sampler_low", tooltip="Pass 1 sampler. Any sampler, including er_sde."),
                io.Float.Input(
                    "cfg_low",
                    default=1.0,
                    min=0.0,
                    max=100.0,
                    step=0.1,
                    tooltip="Pass 1 CFG. 1.0 is the distilled H3 setting.",
                ),
                io.Combo.Input(
                    "scheduler_low",
                    options=list(comfy.samplers.SCHEDULER_NAMES),
                    default="simple",
                    tooltip="Pass 1 scheduler. Pass 1 runs the first transition steps of a total_steps schedule built with this scheduler on its own shift.",
                ),
                io.Combo.Input(
                    "lora_high",
                    options=_lora_names(),
                    default="none",
                    tooltip="Pass 2 LoRA, or none. It may be a different file from pass 1.",
                ),
                io.Float.Input(
                    "strength_high",
                    default=0.8,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    tooltip="Pass 2 LoRA strength. 0 loads no LoRA. 2 is the maximum.",
                ),
                io.Float.Input(
                    "shift_high",
                    default=12.0,
                    min=0.01,
                    max=100.0,
                    step=0.01,
                    tooltip="Pass 2 video sigma shift. Pass 2's sigmas are built on this shift, not pass 1's.",
                ),
                io.Float.Input(
                    "audio_shift_high",
                    default=3.0,
                    min=0.01,
                    max=100.0,
                    step=0.01,
                    tooltip="Pass 2 audio sigma shift. The hand-over moves the audio onto this shift.",
                ),
                io.Sampler.Input("sampler_high", tooltip="Pass 2 sampler. It can differ from pass 1."),
                io.Float.Input(
                    "cfg_high",
                    default=1.0,
                    min=0.0,
                    max=100.0,
                    step=0.1,
                    tooltip="Pass 2 CFG. 1.0 is the distilled H3 setting.",
                ),
                io.Combo.Input(
                    "scheduler_high",
                    options=list(comfy.samplers.SCHEDULER_NAMES),
                    default="simple",
                    tooltip="Pass 2 scheduler. Pass 2 runs its steps of a total_steps schedule built with this scheduler on its own shift.",
                ),
                io.Int.Input(
                    "total_steps",
                    default=12,
                    min=1,
                    max=200,
                    step=1,
                    tooltip="Length of the one schedule. Pass 1 runs the first transition steps; pass 2 runs the rest.",
                ),
                io.Int.Input(
                    "transition",
                    default=8,
                    min=1,
                    max=199,
                    step=1,
                    tooltip="Number of low-resolution steps. It has to be at least 1 and below total_steps.",
                ),
                io.Float.Input(
                    "highres_denoise",
                    default=1.0,
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    tooltip="Where pass 2 starts. 1.0 starts at the transition sigma. Lower starts pass 2 at a lower sigma: it changes the lifted video less.",
                ),
                io.Int.Input(
                    "noise_seed",
                    default=0,
                    min=0,
                    max=0xffffffffffffffff,
                    step=1,
                    control_after_generate=True,
                    tooltip="Pass 1 noise seed. Pass 2's fresh video noise uses the next seed.",
                ),
                io.Float.Input(
                    "lowres_scale",
                    default=0.5,
                    min=0.25,
                    max=1.0,
                    step=0.01,
                    tooltip="Pass 1 grid relative to the final grid. 0.5 is half size. 1.0 keeps the full grid. keep_shape may move the size a little.",
                ),
                io.Combo.Input(
                    "upscaler_model",
                    options=upscalers,
                    default=default_upscaler,
                    tooltip="H3 Causal requires exactly 2× (lowres_scale 0.5 on a compatible grid). 3D supports 2× and other scales. Try 2D for 0.7. none uses nearest-neighbor resizing. Audio is unchanged by the lift.",
                ),
                io.Float.Input(
                    "rho",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="How much of the lift may come from the pixel route. 0 keeps the latent route only.",
                ),
                io.Float.Input(
                    "w_min",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Lowest blend toward the pixel route inside the region the lift corrects.",
                ),
                io.Float.Input(
                    "w_max",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Highest blend toward the pixel route inside the region the lift corrects.",
                ),
                io.Latent.Input(
                    "low_res_head",
                    optional=True,
                    lazy=True,
                    tooltip="Previous scene's low_res_latent tail, video only, already on the low grid. Evaluated only when connected.",
                ),
                io.Sigmas.Input(
                    "sigmas_low",
                    optional=True,
                    tooltip="Replaces pass 1's computed sigmas. Leave it disconnected to use the schedule.",
                ),
                io.Sigmas.Input(
                    "sigmas_high",
                    optional=True,
                    tooltip="Replaces pass 2's computed sigmas. Leave it disconnected to use the schedule.",
                ),
                io.Model.Input(
                    "high_res_model",
                    optional=True,
                    tooltip="Pass 2 model, for example another fine-tune or its own LoRA stack. Pass 2 adds lora_high and its shifts to it. Leave it disconnected to use model.",
                ),
                io.Conditioning.Input(
                    "positive_low",
                    optional=True,
                    lazy=True,
                    tooltip="Pass 1 positive, from a second MiniMaxH3ImageToVideo.positive at pass 1's size, as a native two-stage graph does. Leave it disconnected to use positive.",
                ),
                io.Conditioning.Input(
                    "negative_low",
                    optional=True,
                    lazy=True,
                    tooltip="Pass 1 negative, built from positive_low. Used only when cfg_low is above 1. Leave it disconnected to use negative.",
                ),
                io.Float.Input(
                    "handover_sigma",
                    default=HANDOVER_DEFAULT,
                    min=0.0,
                    max=0.95,
                    step=0.01,
                    optional=True,
                    tooltip="Noise level where pass 1 hands over to pass 2. Pass 1 runs its transition steps from 1 down to it, pass 2 the rest from it to 0. 0 splits by step number. While set, highres_denoise is ignored.",
                ),
                io.Int.Input(
                    "upscaler_sharpness",
                    default=1,
                    min=1,
                    max=6,
                    step=1,
                    optional=True,
                    tooltip="Sharpness of the 2D latent upscaler in upscaler_model. 1 is the most faithful, 6 the sharpest. 3D, H3 Causal and none ignore it.",
                ),
                io.Boolean.Input(
                    "keep_shape",
                    default=True,
                    optional=True,
                    tooltip="On: pass 1 keeps the final shape, so its size moves a little (the area by -10 to +20 %) when plain rounding would stretch people by more than 1 %. A size that fits does not move. Off: plain rounding. A low_res_head decides the size of its chain.",
                ),
                io.Boolean.Input(
                    "audio_from_pass_1",
                    default=False,
                    optional=True,
                    tooltip="On: the sound is pass 1's own, kept whole; pass 2 only draws the video to it. Needs a pass 1 that finishes: sigmas_low ending at 0.01 or below. Off: the sound goes through both passes.",
                ),
                io.Boolean.Input(
                    "memory_saving",
                    default=True,
                    optional=True,
                    tooltip="On: pass 1 and pass 2 use less GPU memory with the same math (sol-attn fed slice by slice, the attention input freed early; small slices only when the GPU runs out of memory), so longer and larger videos fit; KJNodes memory nodes are not needed. Keep sol-attn on the model. Off: the blocks run as ComfyUI runs them.",
                ),
                RenderType.Input(
                    "render",
                    optional=True,
                    tooltip="Optional: Luna-H3-Render.render, its choice of Full render, Draft or Finalize. Leave it disconnected for both passes.",
                ),
            ],
            outputs=[
                io.Latent.Output(
                    "latent",
                    tooltip="Full-grid AV latent: pass 2 video and the audio finished in pass 2. Connect it to a save node, or to the next scene as latent_image.",
                ),
                io.Latent.Output(
                    "low_res_latent",
                    tooltip="Low-grid video from pass 1 with that same finished audio. Connect it to the next scene's low_res_head.",
                ),
            ],
        )

    @classmethod
    def check_lazy_status(cls, **kwargs):
        # Unconnected optional inputs are absent. None means connected but not evaluated yet.
        mode = (kwargs.get("render") or {}).get("mode", "full")
        if mode != "full" and "low_res_head" in kwargs:     # wired: a chain, also on a clip that gets no head
            raise ValueError(ONE_CLIP)
        if mode == "finalize":
            return []
        return [name for name in FROM_THE_DRAFT if name in kwargs and kwargs[name] is None]

    @classmethod
    def execute(
        cls,
        model,
        positive,
        negative,
        vae,
        latent_image,
        lora_low,
        strength_low,
        shift_low,
        audio_shift_low,
        sampler_low,
        cfg_low,
        scheduler_low,
        lora_high,
        strength_high,
        shift_high,
        audio_shift_high,
        sampler_high,
        cfg_high,
        scheduler_high,
        total_steps,
        transition,
        highres_denoise,
        noise_seed,
        lowres_scale,
        rho,
        w_min,
        w_max,
        low_res_head=None,
        sigmas_low=None,
        sigmas_high=None,
        high_res_model=None,
        upscaler_model="none",
        positive_low=None,
        negative_low=None,
        handover_sigma=HANDOVER_DEFAULT,
        upscaler_sharpness=1,
        keep_shape=KEEP_SHAPE_CALL,
        audio_from_pass_1=False,
        memory_saving=MEMORY_SAVING_CALL,
        render=None,
    ):
        low_arm = {
            "lora": lora_low,
            "strength": strength_low,
            "shift": shift_low,
            "audio_shift": audio_shift_low,
            "sampler": _sampler_name(sampler_low),
            "cfg": cfg_low,
            "scheduler": scheduler_low,
        }
        high_arm = {
            "lora": lora_high,
            "strength": strength_high,
            "shift": shift_high,
            "audio_shift": audio_shift_high,
            "sampler": _sampler_name(sampler_high),
            "cfg": cfg_high,
            "scheduler": scheduler_high,
        }
        errors, warnings = check_values({
            "total_steps": total_steps,
            "transition": transition,
            "passes": [low_arm, high_arm],
        })
        if errors:
            raise ValueError("Luna-H3-Sampler: " + "; ".join(errors))
        for warning in warnings:
            logging.warning("[Luna-H3-Sampler] %s", warning)

        total_steps = int(total_steps)
        transition = int(transition)
        denoise = None if float(highres_denoise) >= 1.0 else float(highres_denoise)
        handover = float(handover_sigma) if handover_sigma is not None and float(handover_sigma) > 0.0 else None
        sharpness = min(6, max(1, int(upscaler_sharpness)))
        loaded = {}
        lifter = None if upscaler_model == "none" else (
            lambda z, hw: learned_latent_lift(z, hw, upscaler_model, sharpness))
        upscaler = _upscaler_line(upscaler_model, sharpness)
        high_base = model if high_res_model is None else high_res_model
        mode = (render or {}).get("mode", "full")
        if mode == "draft":
            if low_res_head is not None:
                raise ValueError(ONE_CLIP)
            scene = latent_image.get("luna_scene")
            latent_image = {key: value for key, value in latent_image.items() if key != "luna_scene"}
            source = {"positive": positive, "negative": negative, "latent_image": latent_image}
            luna_drafts.pack(source)    # says now, not after the render, what a draft cannot hold
            low_model = _arm_model(model, lora_low, strength_low, shift_low, audio_shift_low, loaded)
            saving = bool(memory_saving) and apply_memory_saving(low_model)
            points = sigma_points(recipe_for(lora_low, load_recipes())) if float(strength_low) else None
            sigmas, memory_log = draft_sigmas(low_model, scheduler_low, transition, points), {}
            windows = clip_windows(model, latent_image)
            if windows is not None:
                set_windows(low_model, windows, one_by_one(sigmas))
            draft = draft_pass(low_model, positive, negative, latent_image, sampler_low, sigmas, int(noise_seed),
                               float(cfg_low), float(lowres_scale), keep_shape=bool(keep_shape), positive_low=positive_low,
                               negative_low=negative_low, memory_log=memory_log)
            made_with = {**low_arm, "steps": len(sigmas) - 1, "lowres_scale": float(lowres_scale)}
            lines = [_save_draft(source, draft, int(noise_seed), render.get("prompt_text", ""), made_with, scene),
                     f"pass 1: {len(sigmas) - 1} steps" + (", the LoRA's own" if points else "") + " to the end",
                     _arm_line("pass 1", low_arm, sigmas), *warnings,
                     _size_line(latent_image, draft).strip()]
            if windows is not None:
                lines.append(windows_line(windows, sigmas, one_by_one(sigmas)))
            lines += _unused(sigmas_low=sigmas_low is not None)
            lines += _memory_lines(saving, low_model, "pass 1", memory_log)
            return io.NodeOutput(draft, draft, ui=ui.PreviewText("\n".join(lines)))
        if mode == "finalize":
            tree, info = luna_drafts.load_draft(render["draft"])
            high_model = _arm_model(high_base, lora_high, strength_high, shift_high, audio_shift_high, loaded)
            saving = bool(memory_saving) and apply_memory_saving(high_model)
            strength = float(render["strength"])
            sigmas, memory_log = finalize_sigmas(high_model, scheduler_high, total_steps - transition, strength), {}
            windows = _blend_pass_2(high_model, high_base, tree["latent_image"], clip_windows(model, tree["latent_image"]))
            latent = finalize_pass(high_model, tree["positive"], tree["negative"], vae, tree["latent_image"], tree["draft"],
                                   sampler_high, sigmas, int(info["seed"]), float(cfg_high), float(rho), float(w_min),
                                   float(w_max), latent_lifter=lifter, lift=lift_video, memory_log=memory_log)
            lines = [f"FINAL of draft {info['id']}: its prompt, pictures, seed {info['seed']}, size and sound",
                     f"finalize_strength {strength:.2f}: pass 2 starts at sigma {float(sigmas[0]):.4f}, {len(sigmas) - 1} steps",
                     _arm_line("pass 2", high_arm, sigmas), *warnings,
                     "pass 2 model: " + ("model" if high_res_model is None else "high_res_model"), upscaler,
                     _size_line(latent, tree["draft"]).strip()]
            if windows is not None:
                lines.append(windows_line(windows, sigmas, 0))
            lines += _unused(sigmas_high=sigmas_high is not None, highres_denoise=denoise is not None)
            lines += _memory_lines(saving, high_model, "pass 2", memory_log)
            return io.NodeOutput(latent, tree["draft"], ui=ui.PreviewText("\n".join(lines)))
        if mode != "full":
            raise ValueError(f"Luna-H3-Sampler: render has no mode {mode!r}")
        low_model = _arm_model(model, lora_low, strength_low, shift_low, audio_shift_low, loaded)
        high_model = _arm_model(high_base, lora_high, strength_high, shift_high, audio_shift_high, loaded)
        saving = bool(memory_saving) and apply_memory_saving(low_model) and apply_memory_saving(high_model)
        memory_log = {}
        windows = clip_windows(model, latent_image)
        as_wired = sigmas_low is not None or sigmas_high is not None or low_res_head is not None
        if windows is not None and not as_wired:    # the picture is finished before the lift (luna_windows.py)
            points = sigma_points(recipe_for(lora_low, load_recipes())) if float(strength_low) else None
            used_low = draft_sigmas(low_model, scheduler_low, transition, points)
            used_high = arm_sigmas(high_model, scheduler_high, total_steps, transition, low=False, handover=BLEND_SIGMA)
            check_final(used_high, float(rho), float(w_min), float(w_max))      # now, not after pass 1
            set_windows(low_model, windows, one_by_one(used_low))
            second = _blend_pass_2(high_model, high_base, latent_image, windows)
            route = [windows_line(windows, used_low, one_by_one(used_low)),
                     f"pass 1 finishes the picture; pass 2 adds detail from sigma {float(used_high[0]):.4f}, {len(used_high) - 1} steps"]
            if second is None:
                route.append("pass 2 windows: high_res_model's own, unchanged")
            elif second is not windows and high_res_model is not None:
                route.append("pass 2 " + windows_line(second, used_high, 0))
            logging.info("[Luna-H3-Sampler] %s", "; ".join(route))
            low_latent = draft_pass(
                low_model, positive, negative, latent_image, sampler_low, used_low, int(noise_seed), float(cfg_low),
                float(lowres_scale), keep_shape=bool(keep_shape), positive_low=positive_low, negative_low=negative_low,
                memory_log=memory_log, check_lift_size=lambda low, high: check_causal_size(upscaler_model, low, high))
            latent = finalize_pass(
                high_model, positive, negative, vae, latent_image, low_latent, sampler_high, used_high, int(noise_seed),
                float(cfg_high), float(rho), float(w_min), float(w_max), latent_lifter=lifter, lift=lift_video,
                memory_log=memory_log)
            lines = [*route,
                     _arm_line("pass 1", low_arm, used_low), _arm_line("pass 2", high_arm, used_high), *warnings,
                     "pass 1 conditioning: " + ("positive" if positive_low is None else "positive_low"),
                     "sound: pass 1, kept",
                     "pass 2 model: " + ("model" if high_res_model is None else "high_res_model"), upscaler,
                     _size_line(latent, low_latent).strip()]
            lines += _unused(handover_sigma=handover is not None, highres_denoise=denoise is not None)
            lines += _memory_lines(saving, high_model, "pass 2", memory_log)
            return io.NodeOutput(latent, low_latent, ui=ui.PreviewText("\n".join(lines)))
        if windows is not None:
            logging.warning("[Luna-H3-Sampler] %s", AS_WIRED)
        used_low = sigmas_low if sigmas_low is not None else arm_sigmas(
            low_model, scheduler_low, total_steps, transition, low=True, handover=handover)
        used_high = sigmas_high if sigmas_high is not None else arm_sigmas(
            high_model, scheduler_high, total_steps, transition, low=False, denoise=denoise, handover=handover)
        latent, low_latent = two_pass_sample(
            low_model,
            positive,
            negative,
            vae,
            latent_image,
            sampler_low,
            sampler_high,
            scheduler_low,
            total_steps,
            transition,
            int(noise_seed),
            float(cfg_low),
            float(cfg_high),
            float(lowres_scale),
            float(rho),
            float(w_min),
            float(w_max),
            high_res_model=high_model,
            scheduler_high=scheduler_high,
            low_res_head=low_res_head,
            highres_denoise=denoise,
            sigmas_low=sigmas_low,
            sigmas_high=sigmas_high,
            lift=lift_video,
            latent_lifter=lifter,
            check_lift_size=lambda low, high: check_causal_size(upscaler_model, low, high),
            positive_low=positive_low,
            negative_low=negative_low,
            handover_sigma=handover,
            keep_shape=bool(keep_shape),
            audio_from_pass_1=bool(audio_from_pass_1),
            memory_log=memory_log,
        )
        both_wired = sigmas_low is not None and sigmas_high is not None
        text = _readout(low_arm, high_arm, used_low, used_high, total_steps, transition, denoise, warnings,
                        None if both_wired else handover)
        if windows is not None:
            text += "\n" + AS_WIRED
        text += "\npass 1 conditioning: " + ("positive" if positive_low is None else "positive_low")
        text += "\nsound: " + ("pass 1, kept" if audio_from_pass_1 else "both passes")
        text += "\npass 2 model: " + ("model" if high_res_model is None else "high_res_model")
        text += "\n" + upscaler
        text += _size_line(latent, low_latent)
        text += "".join("\n" + line for line in _memory_lines(saving, high_model, "pass 2", memory_log))
        return io.NodeOutput(latent, low_latent, ui=ui.PreviewText(text))
