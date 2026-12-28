"""Context windows for Luna-H3-Sampler: when a clip runs in them, and how each pass uses them.

A clip longer than one of ComfyUI's context windows is drawn window by window. The recipes hand over to pass 2 at sigma
0.923, where the picture is still open, so each window redrew the room from its own reference and words: blended, they
ghosted; one after the other, they jumped (MEASURED on nine takes of one 20 s shot, 2026-12-28). So pass 1 finishes the
picture first: its windows go one by one down to BLEND_SIGMA and are blended from there, which is the schedule of
Jalen-Brunson's ComfyUI-HybridWindows. Pass 2 then only adds detail, every window blended, from BLEND_SIGMA again.
MEASURED 2026-12-28 on that shot: no window boundary moved more than its surroundings, 5 to 11 % more fine detail.
"""

from __future__ import annotations

import copy

import comfy.context_windows as context_windows
from comfy.patcher_extension import WrappersMP

BLEND_SIGMA = 0.8
_WRAPPERS = ((WrappersMP.PREPARE_SAMPLING, "ContextWindows_prepare_sampling", context_windows.create_prepare_sampling_wrapper),
             (WrappersMP.SAMPLER_SAMPLE, "ContextWindows_sampler_sample", context_windows.create_sampler_sample_wrapper))


def clip_windows(model, latent_image):
    """The model's context windows when this clip is longer than one of them, else None.

    Only ComfyUI's own handler with even windows (its MiniMax H3 Context Windows node) counts: another pack's windows
    keep their own way of sampling."""
    handler = model.model_options.get("context_handler")
    if type(handler) is not context_windows.IndexListContextHandler or not hasattr(handler, "sequential_steps"):
        return None
    if handler.dim != 2 or handler.context_schedule.name != context_windows.ContextSchedules.STATIC_STANDARD:
        return None
    samples = latent_image["samples"]
    video = samples.unbind()[0] if getattr(samples, "is_nested", False) else samples
    return handler if video.ndim == 5 and video.shape[2] > handler.context_length else None


def one_by_one(sigmas):
    """How many steps of a finishing pass 1 go window by window: those that start above BLEND_SIGMA.

    The last step is always blended. Without one, the clean estimate the lift takes would hold the next window's version
    of an overlap and the first window's end side by side."""
    steps = len(sigmas) - 1
    return min(sum(float(sigma) > BLEND_SIGMA + 1e-4 for sigma in sigmas[:-1]), steps - 1)


def set_windows(model, handler, sequential_steps):
    """Put `handler`'s windows on `model`, a ModelPatcher the caller owns, with that many steps window by window.

    A copy: the handler belongs to the user's cached model. FreeNoise would repeat noise between windows that are to stay
    on one finished picture. Each of ComfyUI's two wrappers has to be there once: its node leaves the sampler's out with
    FreeNoise off and no sequential steps, and then no step would go window by window; two nodes in a row add them twice,
    and then the run stops."""
    handler = copy.copy(handler)
    handler.sequential_steps, handler.freenoise = int(sequential_steps), False
    model.model_options["context_handler"] = handler
    for kind, key, create in _WRAPPERS:
        if len(model.get_wrappers(kind, key)) != 1:
            model.remove_wrappers_with_key(kind, key)
            create(model)


def windows_line(handler, sigmas, steps):
    """The readout: `windows: 158 frames, overlap 39; one by one to sigma 0.80, then blended`."""
    length, overlap = (sum(4 if i % 5 else 1 for i in range(rows)) for rows in (handler.context_length, handler.context_overlap))
    how = f"one by one to sigma {float(sigmas[steps]):.2f}, then blended" if steps else "blended in every step"
    return f"windows: {length} frames, overlap {overlap}; {how}"
