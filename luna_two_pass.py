"""SelfLift two-resolution sampling for MiniMax H3, on one schedule split at the transition.

`total_steps` is one schedule. The first `transition` steps run at low resolution (pass 1), the rest at high
resolution (pass 2). With `handover_sigma` the split is a noise level instead: pass 1 runs `transition` steps from 1 down to
it, pass 2 the remaining steps from it to 0. Each arm computes that schedule on its own model chain (its LoRA and shift node), so each pass
runs on sigmas built for its own shift. Both passes run inside ComfyUI's own sampler, so any SAMPLER works.

The hand-over between the passes is exact flow arithmetic, not a sampler step:
- video: pass 1's last clean estimate is lifted to the high grid and re-noised with fresh noise to pass 2's first sigma;
- audio: keeps its own trajectory. Its clean estimate and its noise are recovered from pass 1's final state, then
  re-combined at pass 2's first sigma, in each arm's own audio scale. The audio is never cut short: it finishes in
  pass 2, next to the full-size video. A locked song (audio mask 0) is restored bit for bit.
  With `audio_from_pass_1` a finished pass 1 gives the sound: pass 2 gets it clean and locked, and draws the video to it.
  A pass 1 that stopped at FINISHED_SIGMA or below has no noise left to recover (dividing by that sigma magnifies the
  sampler's own error), so pass 2 draws fresh noise for video and audio from one seed, as a native second pass does.
"""

import logging
import math
import threading

import torch

import comfy.model_management
import comfy.model_sampling
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils

if __package__:
    from .luna_recipes import low_grid, plain_grid, stretch
else:
    from luna_recipes import low_grid, plain_grid, stretch

FINISHED_SIGMA = 0.01


def _split(samples):
    if getattr(samples, "is_nested", False):
        return list(samples.unbind()), True
    return [samples], False


def _pack(streams, nested):
    return comfy.nested_tensor.NestedTensor(streams) if nested else streams[0]


def _check_sigmas(sigmas, name):
    if not isinstance(sigmas, torch.Tensor) or sigmas.ndim != 1 or sigmas.numel() < 2:
        raise ValueError(f"Luna-H3-Sampler: {name} needs at least 2 values (one step), as a 1-D tensor")
    if not torch.isfinite(sigmas).all() or not bool((sigmas[1:] < sigmas[:-1]).all()):
        raise ValueError(f"Luna-H3-Sampler: {name} must be finite and strictly descending")
    if float(sigmas[0]) > 1.0 or float(sigmas[-1]) < 0.0:
        raise ValueError(f"Luna-H3-Sampler: {name} must lie in [0, 1] (rectified flow)")


def _model_sampling(model, name):
    ms = model.get_model_object("model_sampling")
    if not isinstance(ms, comfy.model_sampling.CONST):
        raise ValueError(f"Luna-H3-Sampler: {name} must be a rectified-flow model (MiniMax H3)")
    return ms


def handover_sigmas(ms, scheduler, steps, sigma_from, sigma_to):
    """`steps` steps of `scheduler` from `sigma_from` down to `sigma_to`, keeping the scheduler's shape on this shift.

    The scheduler's own full schedule is taken to timestep space (the inverse of the shift), placed between the two ends
    there, and shifted back. The ends are exact, so pass 1 and pass 2 meet at the same sigma.
    """
    base = comfy.samplers.calculate_sigmas(ms, scheduler, steps).cpu().double()
    shift = float(getattr(ms, "shift", 1.0))
    unshift = lambda s: comfy.model_sampling.time_snr_shift(1.0 / shift, s)
    t = unshift(base)
    span = float(t[0] - t[-1])
    if span <= 0.0:
        raise ValueError(f"Luna-H3-Sampler: scheduler {scheduler} gives no range to place the hand-over in")
    t_from = float(unshift(torch.tensor(float(sigma_from), dtype=torch.float64)))
    t_to = float(unshift(torch.tensor(float(sigma_to), dtype=torch.float64)))
    t = t_to + (t_from - t_to) * (t - t[-1]) / span
    out = comfy.model_sampling.time_snr_shift(shift, t)
    out[0], out[-1] = float(sigma_from), float(sigma_to)
    return out.float()


def arm_sigmas(model, scheduler, total_steps, transition, low, denoise=None, handover=None):
    """The arm's share of one `total_steps` schedule, computed on the arm's own model_sampling (its shift).

    low=True: sigmas[0 .. transition]. low=False: sigmas[transition .. end], or, with `denoise`, the last
    `total_steps - transition` steps of the whole schedule stretched to `int(total_steps / denoise)` steps, so 1.0 is
    exactly the transition slice and lower values start pass 2 at a lower sigma (it changes the lifted video less).
    With `handover` (a sigma in (0, 1)), pass 1 runs `transition` steps from the schedule's first sigma down to it and
    pass 2 runs `total_steps - transition` steps from it to 0; `denoise` is then ignored.
    """
    ms = model.get_model_object("model_sampling")
    if handover is not None:
        if not 0.0 < float(handover) < 1.0:
            raise ValueError("Luna-H3-Sampler: handover_sigma must be above 0 and below 1 (0 turns it off)")
        if low:
            start = float(comfy.samplers.calculate_sigmas(ms, scheduler, transition)[0])
            if not math.isfinite(start):  # kl_optimal divides by steps - 1, so 1 step gives NaN
                start = float(ms.sigma_max)
            if not float(handover) < start:
                raise ValueError("Luna-H3-Sampler: handover_sigma must be below the schedule's first sigma")
            return handover_sigmas(ms, scheduler, transition, start, float(handover))
        return handover_sigmas(ms, scheduler, total_steps - transition, float(handover), 0.0)
    if low:
        return comfy.samplers.calculate_sigmas(ms, scheduler, total_steps).cpu()[: transition + 1]
    steps = total_steps - transition
    if denoise is None:
        return comfy.samplers.calculate_sigmas(ms, scheduler, total_steps).cpu()[transition:]
    if not 0.0 < denoise <= 1.0:
        raise ValueError("Luna-H3-Sampler: highres_denoise must be in (0, 1]")
    return comfy.samplers.calculate_sigmas(ms, scheduler, int(total_steps / denoise)).cpu()[-(steps + 1):]


def audio_handover(state, x0, sigma_from, sigma_to, scale_from, scale_to):
    """Move the audio from pass 1's final state to pass 2's first sigma; returns (x0 in VAE units, noise).

    `state` and `x0` are in pass 1's model space (audio carried at `scale_from`). Flow: x = (1 - s) * x0 + s * eps.
    Pass 2's sampler rebuilds `(1 - sigma_to) * process_in(x0_vae) + sigma_to * eps` with `process_in` scaling the
    audio by `scale_to`, which is exactly the audio's own trajectory at pass 2's noise level.
    """
    sigma_from = float(sigma_from)
    eps = (state - (1.0 - sigma_from) * x0) / sigma_from
    return x0 / scale_from, eps


def _full_masks(noise_mask, streams):
    """One full-shape float mask per stream (1 = generate, 0 = keep), or None when the latent has no mask."""
    if noise_mask is None:
        return None
    parts = list(noise_mask.unbind()) if getattr(noise_mask, "is_nested", False) else [noise_mask]
    masks = []
    for i, stream in enumerate(streams):
        if i < len(parts) and parts[i] is not None:
            masks.append(comfy.utils.reshape_mask(parts[i].float(), stream.shape).to(stream.device))
        else:
            masks.append(torch.ones(stream.shape, device=stream.device))
    return masks


def _resize_video(x, size, mode):
    return torch.nn.functional.interpolate(x.float(), size=size, mode=mode).to(x.dtype)


def _shrink_keyframe(lat, h, w):
    """Resize a keyframe latent to (h, w) in space only, keeping each frame's per-channel mean.

    Bilinear shrinking shifts a latent's channel means a little, and a mean shift in an H3 latent is a colour cast.
    The low grid cannot hold the fine detail anyway, so only the means are put back, frame by frame.
    """
    size = (lat.shape[2], h, w) if lat.ndim == 5 else (h, w)
    mode = "trilinear" if lat.ndim == 5 else "bilinear"  # T is kept, so trilinear is bilinear on each frame
    src = lat.float()
    small = torch.nn.functional.interpolate(src, size=size, mode=mode, align_corners=False)
    small = small + (src.mean(dim=(-2, -1), keepdim=True) - small.mean(dim=(-2, -1), keepdim=True))
    return small.to(lat.dtype)


def _keyframes_at(conditioning, h, w):
    """Keyframe latents share the generation grid on H3; pass 1 needs them at the low grid."""
    out = []
    for cond, extra in conditioning:
        keyframes = extra.get("minimax_keyframes")
        if keyframes:
            extra = dict(extra)
            resized = []
            for kf in keyframes:
                kf = dict(kf)
                lat = kf.get("latent")
                if lat is not None and lat.ndim in (4, 5) and tuple(lat.shape[-2:]) != (h, w):
                    kf["latent"] = _shrink_keyframe(lat, h, w)
                resized.append(kf)
            extra["minimax_keyframes"] = resized
        out.append([cond, extra])
    return out


def _keyframe_sizes(conditioning):
    return {tuple(kf["latent"].shape[-2:]) for _, extra in conditioning or []
            for kf in extra.get("minimax_keyframes") or [] if kf.get("latent") is not None}


def _low_sizes(low_res_head, positive_low):
    """The sizes pass 1 already has: the chain's head decides, else conditioning built at pass 1's size."""
    if low_res_head is not None:
        return {tuple(_split(low_res_head["samples"])[0][0].shape[-2:])}
    return _keyframe_sizes(positive_low)


def _release_pass_1_memory():
    """Give back the working memory pass 1 planned on the GPU, before the lift and pass 2 need it.

    ComfyUI keeps that plan for the next step of the same size and drops it when a node ends (execution.py), so a graph
    with two KSamplers starts its second pass without it. Both our passes run inside one node. Pass 2 has another size
    and cannot use the plan. Weights and attention statistics are not touched. The idea is Fish4AI's
    (comfyui-SelfLift-Fish 06a98b9, which reports 6 GB given back and a bit-identical video); the code is ours.
    Pass 1's results must already be copies: the pages behind them may go.
    """
    try:
        import comfy.model_prefetch as prefetch
    except ImportError:
        return
    graph = getattr(prefetch, "MALLOC_GRAPHS", {}).get(threading.get_ident())
    cleanup = getattr(prefetch, "cleanup_malloc_graph", None)
    if graph is None or cleanup is None:
        return
    held = getattr(graph, "physical_bytes", 0) or 0
    cleanup()
    logging.info("[Luna-H3-Sampler] between the passes: %.2f GB of pass 1's working memory given back", held / 1e9)


def _peak_reset(device):
    if getattr(device, "type", None) == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _planned_bytes():
    """The working memory ComfyUI's dynamic VRAM planned for this thread's model calls (its malloc graph), or 0."""
    try:
        import comfy.model_prefetch as prefetch
    except ImportError:
        return 0
    graph = getattr(prefetch, "MALLOC_GRAPHS", {}).get(threading.get_ident())
    return int(getattr(graph, "physical_bytes", 0) or 0)


def _peak_gb(device):
    """Peak GPU working memory since the last reset, in GB: PyTorch's own peak plus what dynamic VRAM planned outside
    PyTorch's counters (pass 1 of a 1 MP, 20 s render: PyTorch 0.87 GB, the plan 8.34 GB, 2026-12-14). None off CUDA."""
    if getattr(device, "type", None) != "cuda":
        return None
    return (torch.cuda.max_memory_allocated(device) + _planned_bytes()) / 1e9


def _record_peak(memory_log, stage, device):
    if memory_log is None:
        return
    peak = _peak_gb(device)
    if peak is not None:
        memory_log[stage] = peak
        logging.info("[Luna-H3-Sampler] peak GPU memory, %s: %.2f GB", stage.replace("_", " "), peak)
    _peak_reset(device)


def _restore_exact(outputs, anchors, masks):
    """Exact keep: where a mask is 0 the anchor comes back bit for bit (soft masks are the sampler's business)."""
    return [torch.where(m.to(o.device) == 0, a.to(o), o) for o, a, m in zip(outputs, anchors, masks)]


def _write_low_head(low_video, low_mask, head_latent):
    head = _split(head_latent["samples"])[0][0]
    b, c, t, h, w = low_video.shape
    if head.ndim != 5 or head.shape[:2] != (b, c) or tuple(head.shape[-2:]) != (h, w) or not 0 < head.shape[2] <= t:
        raise ValueError("Luna-H3-Sampler: low_res_head must match the low grid, batch and channels "
                         "and be no longer than the video")
    k = head.shape[2]
    if low_mask is None or not torch.all(low_mask[:, :, :k] == 0):
        raise ValueError("Luna-H3-Sampler: low_res_head needs a protected video prefix (mask 0) in latent_image")
    low_video = low_video.clone()
    low_video[:, :, :k] = head.to(low_video)
    return low_video


def _sample(model, noise, latent, masks, nested, positive, negative, cfg, sampler, sigmas, seed, on_x0=None):
    preview = None
    try:
        import latent_preview
        preview = latent_preview.prepare_callback(model, sigmas.shape[-1] - 1)
    except Exception:  # previews are optional (tests, headless runs)
        pass

    def callback(step, x0, x, total):
        if on_x0 is not None:
            on_x0(x0)
        if preview is not None:
            return preview(step, x0, x, total)

    mask = _pack(masks, nested) if masks is not None else None
    return comfy.samplers.sample(model, noise, positive, negative, cfg, model.load_device, sampler, sigmas,
                                 model.model_options, latent_image=latent, denoise_mask=mask, callback=callback,
                                 disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)


def draft_sigmas(model, scheduler, steps, points=None):
    """A pass 1 that finishes: a LoRA's own `points` (1 down to 0) when it has them, else `steps` steps of `scheduler`."""
    if points is not None:
        return torch.tensor([float(value) for value in points])
    return comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, int(steps)).cpu()


def finalize_sigmas(model, scheduler, steps, strength):
    """Pass 2 on a finished draft: the last `steps` steps of a schedule of `steps / strength`, as KSampler's denoise.

    0.5 is where the decided DMAD pair starts its pass 2 (sigma 0.923 at shift 12); `highres_denoise` is another scale,
    a share of the steps after the transition.
    """
    if not 0.0 < float(strength) <= 1.0:
        raise ValueError("Luna-H3-Sampler: finalize_strength must be above 0 and at most 1")
    ms = model.get_model_object("model_sampling")
    return comfy.samplers.calculate_sigmas(ms, scheduler, int(steps / float(strength))).cpu()[-(int(steps) + 1):]


def _av_streams(model, latent_image):
    """The latent's streams, [video, audio, ...], on ComfyUI's working device."""
    samples = comfy.sample.fix_empty_latent_channels(
        model, latent_image["samples"], latent_image.get("downscale_ratio_spacial", None),
        latent_image.get("downscale_ratio_temporal", None))
    streams, nested = _split(samples)
    if not nested or len(streams) < 2 or streams[0].ndim != 5:
        raise ValueError("Luna-H3-Sampler: latent_image must be an H3 audio+video latent")
    device = comfy.model_management.intermediate_device()
    return [s.to(device) for s in streams]


def _pass_1(model, positive, negative, streams, masks, size, sampler, sigmas, noise_seed, cfg, batch_index, low_res_head,
            memory_log):
    """Pass 1 at the low grid. Returns (its clean estimate per stream, its final state, its video input, its masks)."""
    video, audio = streams[0], streams[1:]
    T, (h, w) = video.shape[2], size
    peak_device = getattr(model, "load_device", None)
    if memory_log is not None:
        _peak_reset(peak_device)
    low_video = _resize_video(video, (T, h, w), "trilinear")
    low_masks = None
    if masks is not None:
        low_masks = [_resize_video(masks[0], (T, h, w), "nearest")] + masks[1:]
    if low_res_head is not None:
        low_video = _write_low_head(low_video, low_masks[0] if low_masks else None, low_res_head)
    low_latent = _pack([low_video] + audio, True)
    last_x0 = {}
    state_vae = _sample(model, comfy.sample.prepare_noise(low_latent, noise_seed, batch_index), low_latent,
                        low_masks, True, _keyframes_at(positive, h, w), _keyframes_at(negative, h, w), cfg,
                        sampler, sigmas, noise_seed, on_x0=lambda x0: last_x0.__setitem__("x0", x0))
    if "x0" not in last_x0:
        raise RuntimeError("Luna-H3-Sampler: pass 1 gave no clean estimate (the sampler reported no step)")
    device = comfy.model_management.intermediate_device()
    x0_streams = [s.to(device=device, dtype=torch.float32, copy=True) for s in _split(last_x0.pop("x0"))[0]]
    state_streams = [s.clone() for s in _split(state_vae)[0]]
    _record_peak(memory_log, "pass_1", peak_device)
    _release_pass_1_memory()
    return x0_streams, state_streams, low_video, low_masks


def _clean_video(x0, latent_format, low_video, low_masks):
    """Pass 1's clean video in VAE space, its kept regions exact."""
    z0_low = latent_format.process_out(x0).to(low_video.dtype)
    if low_masks is not None:
        z0_low = torch.where(low_masks[0] == 0, low_video, z0_low)
    return z0_low


def _lift_low(z0_low, vae, video, masks, rho, w_min, w_max, latent_format, lift, latent_lifter):
    """The low video on the full grid, its kept regions exact."""
    if lift is None:
        from .luna_lift import lift_video as lift
    lifted = lift(z0_low, vae, tuple(video.shape[-2:]), rho, w_min, w_max, latent_format, latent_lifter=latent_lifter,
                  mask=masks[0] if masks is not None else None).to(video)
    return lifted if masks is None else torch.where(masks[0] == 0, video, lifted)


def _pass_2(model, positive, negative, lifted, audio_x0, audio_eps, video, audio, masks, keep_sound, sampler, sigmas,
            noise_seed, cfg, batch_index, memory_log):
    """Pass 2 at the full grid. `audio_eps` None: pass 1 was finished, so every stream gets fresh noise."""
    device = comfy.model_management.intermediate_device()
    high_masks, kept = masks, [video] + audio
    if keep_sound:  # all of it: what pass 1 kept (a song, a carried head) is in audio_x0 already, bit for bit
        video_mask = masks[0] if masks is not None else torch.ones(video.shape, device=device)
        high_masks, kept = [video_mask] + [torch.zeros(a.shape, device=device) for a in audio_x0], [video] + audio_x0
    high_in = _pack([lifted] + audio_x0, True)
    seed = (noise_seed + 1) % (1 << 64)
    if audio_eps is None:
        high_noise = comfy.sample.prepare_noise(high_in, seed, batch_index)
    else:
        video_noise = comfy.sample.prepare_noise(lifted, seed, batch_index)
        high_noise = _pack([video_noise] + [e.to(video_noise) for e in audio_eps], True)
    out = _sample(model, high_noise, high_in, high_masks, True, positive, negative, cfg, sampler, sigmas, seed)
    _record_peak(memory_log, "pass_2", getattr(model, "load_device", None))
    dtype = comfy.model_management.intermediate_dtype()
    out_streams = [s.to(device=device, dtype=dtype) for s in _split(out)[0]]
    logging.info("[Luna-H3-Sampler] check: video mask %s; lifted std %.4f; pass 2 changed the video by %.4f "
                 "(mean abs); sigmas_high %s",
                 "none" if masks is None else "mean %.3f min %.3f" % (float(masks[0].mean()), float(masks[0].min())),
                 float(lifted.float().std()), float((out_streams[0].float() - lifted.float()).abs().mean()),
                 [round(float(s), 4) for s in sigmas])
    if high_masks is not None:  # after the last cast, so a kept value is not rounded again
        out_streams = _restore_exact(out_streams, kept, high_masks)
    return out_streams


def two_pass_sample(low_res_model, positive, negative, vae, latent_image, sampler_low, sampler_high, scheduler,
                    total_steps, transition, noise_seed, cfg_low, cfg_high, lowres_scale, rho, w_min, w_max,
                    latent_lifter=None, high_res_model=None, low_res_head=None, highres_denoise=None,
                    sigmas_low=None, sigmas_high=None, lift=None, positive_low=None, negative_low=None,
                    scheduler_high=None, handover_sigma=None, keep_shape=False, audio_from_pass_1=False,
                    memory_log=None, check_lift_size=None):
    """Return (latent, low_res_latent), both ComfyUI LATENT dicts in VAE space.

    `scheduler` builds pass 1's sigmas; `scheduler_high` builds pass 2's and defaults to `scheduler`.
    `sigmas_low` / `sigmas_high` override the computed schedules. `lift` defaults to `luna_lift.lift_video`.
    `positive_low` / `negative_low` replace `positive` / `negative` in pass 1 only: conditioning built at pass 1's size.
    `handover_sigma` (None or a sigma in (0, 1)) splits the schedule at that noise level instead of at `transition`.
    `keep_shape` lets pass 1's size move so the lift does not stretch people (`low_grid`); off is the plain rounding.
    `audio_from_pass_1` keeps pass 1's finished sound, locked in pass 2; it needs a pass 1 that ends at FINISHED_SIGMA or below.
    `memory_log` (a dict) receives the peak PyTorch-allocated GPU memory of `pass_1`, `lift` and `pass_2` in GB, on CUDA.
    """
    if not 1 <= transition < total_steps:
        raise ValueError("Luna-H3-Sampler: transition must be at least 1 and below total_steps")
    if not 0.25 <= lowres_scale <= 1.0:
        raise ValueError("Luna-H3-Sampler: lowres_scale must be between 0.25 and 1")
    if not 0.0 <= rho <= 1.0 or not 0.0 <= w_min <= w_max <= 1.0:
        raise ValueError("Luna-H3-Sampler: need 0 <= rho <= 1 and 0 <= w_min <= w_max <= 1")
    high_model = high_res_model if high_res_model is not None else low_res_model
    ms_low = _model_sampling(low_res_model, "low_res_model")
    ms_high = _model_sampling(high_model, "high_res_model")
    if sigmas_low is None:
        sigmas_low = arm_sigmas(low_res_model, scheduler, total_steps, transition, low=True, handover=handover_sigma)
    if sigmas_high is None:
        sigmas_high = arm_sigmas(high_model, scheduler_high or scheduler, total_steps, transition, low=False,
                                 denoise=highres_denoise, handover=handover_sigma)
    _check_sigmas(sigmas_low, "sigmas_low")
    _check_sigmas(sigmas_high, "sigmas_high")
    if not 0.0 < float(sigmas_low[-1]) < 1.0:
        raise ValueError("Luna-H3-Sampler: pass 1 must stop above sigma 0 and below 1 (the transition is part-way)")
    if audio_from_pass_1 and float(sigmas_low[-1]) > FINISHED_SIGMA:
        raise ValueError("Luna-H3-Sampler: audio_from_pass_1 needs a pass 1 that finishes its sound: wire sigmas_low ending at "
                         f"{FINISHED_SIGMA} or below (pass 1 stops at {float(sigmas_low[-1]):.4f}), or turn it off")
    noise_scale_high = float(getattr(ms_high, "noise_scale", 1.0))
    if noise_scale_high == 0.0:
        raise ValueError("Luna-H3-Sampler: high_res_model has noise_scale 0")
    streams = _av_streams(low_res_model, latent_image)
    video, audio = streams[0], streams[1:]
    _, _, T, H, W = video.shape
    if keep_shape:
        h, w = low_grid(H, W, lowres_scale, keep=_low_sizes(low_res_head, positive_low))
    else:
        h, w = plain_grid(H, W, lowres_scale)
    if check_lift_size is not None:
        check_lift_size((h, w), (H, W))
    masks = _full_masks(latent_image.get("noise_mask"), streams)
    batch_index = latent_image.get("batch_index", None)
    latent_format = low_res_model.get_model_object("latent_format")
    scale_low = float(getattr(ms_low, "audio_scale", 1.0))
    scale_high = float(getattr(ms_high, "audio_scale", 1.0))
    logging.info("[Luna-H3-Sampler] low=%s high=%s stretch %+.2f %% steps=%d+%d sigma %.4f -> %.4f",
                 (T, h, w), (T, H, W), 100 * stretch((H, W), (h, w)), sigmas_low.numel() - 1, sigmas_high.numel() - 1,
                 float(sigmas_low[-1]), float(sigmas_high[0]))

    x0_streams, state_streams, low_video, low_masks = _pass_1(
        low_res_model, positive if positive_low is None else positive_low,
        negative if negative_low is None else negative_low, streams, masks, (h, w), sampler_low, sigmas_low, noise_seed,
        cfg_low, batch_index, low_res_head, memory_log)
    sigma_k = float(sigmas_low[-1])
    sigma_s = float(sigmas_high[0])

    # Video: pass 1's clean estimate, lifted to the high grid.
    z0_low = _clean_video(x0_streams[0], latent_format, low_video, low_masks)
    lifted = _lift_low(z0_low, vae, video, masks, rho, w_min, w_max, latent_format, lift, latent_lifter)
    _record_peak(memory_log, "lift", getattr(low_res_model, "load_device", None))

    # Audio: its own trajectory, moved from pass 1's sigma to pass 2's. The sampler returned
    # process_out(state / (1 - sigma_k)); undo that to get pass 1's model-space state.
    audio_x0, audio_eps = [], []
    for state_a, x0_a in zip(state_streams[1:], x0_streams[1:]):
        x0_vae, eps = audio_handover(state_a.to(x0_a) * scale_low * (1.0 - sigma_k), x0_a, sigma_k, sigma_s,
                                     scale_low, scale_high)
        audio_x0.append(x0_vae.to(audio[0].dtype))
        audio_eps.append(eps / noise_scale_high)  # the sampler multiplies its noise by noise_scale
    if masks is not None:  # a locked song stays the song
        audio_x0 = [torch.where(m == 0, a, x) for x, a, m in zip(audio_x0, audio, masks[1:])]

    # Pass 2: the rest of the schedule at the high grid.
    out_streams = _pass_2(high_model, positive, negative, lifted, audio_x0, None if sigma_k <= FINISHED_SIGMA else audio_eps,
                          video, audio, masks, audio_from_pass_1, sampler_high, sigmas_high, noise_seed, cfg_high,
                          batch_index, memory_log)
    latent = latent_image.copy()
    latent["samples"] = _pack(out_streams, True)

    # low_res_latent: pass 1's clean video on the low grid (the continuation head) with the final audio.
    low_res_latent = latent_image.copy()
    low_res_latent["samples"] = _pack([z0_low.to(dtype=comfy.model_management.intermediate_dtype())] + out_streams[1:], True)
    if low_masks is not None:
        low_res_latent["noise_mask"] = _pack(low_masks, True)
    return latent, low_res_latent


def draft_pass(low_res_model, positive, negative, latent_image, sampler_low, sigmas, noise_seed, cfg_low, lowres_scale,
               keep_shape=False, positive_low=None, negative_low=None, memory_log=None, check_lift_size=None):
    """Pass 1 alone, run to its end: a LATENT with its clean video on the low grid and its own finished sound.

    The same pass 1 as `two_pass_sample` with a finishing `sigmas_low`, so `finalize_pass` carries it on as that does.
    `check_lift_size` as there: asked before sampling, when the lift follows in the same run.
    """
    if not 0.25 <= lowres_scale <= 1.0:
        raise ValueError("Luna-H3-Sampler: lowres_scale must be between 0.25 and 1")
    ms = _model_sampling(low_res_model, "low_res_model")
    _check_sigmas(sigmas, "the draft's sigmas")
    if float(sigmas[-1]) > FINISHED_SIGMA:
        raise ValueError(f"Luna-H3-Sampler: a draft has to finish pass 1: its sigmas must end at {FINISHED_SIGMA} or below, "
                         f"not at {float(sigmas[-1]):.4f}")
    streams = _av_streams(low_res_model, latent_image)
    video, audio = streams[0], streams[1:]
    _, _, T, H, W = video.shape
    h, w = low_grid(H, W, lowres_scale, keep=_keyframe_sizes(positive_low)) if keep_shape else plain_grid(H, W, lowres_scale)
    if check_lift_size is not None:
        check_lift_size((h, w), (H, W))
    masks = _full_masks(latent_image.get("noise_mask"), streams)
    logging.info("[Luna-H3-Sampler] draft low=%s for high=%s, %d steps", (T, h, w), (T, H, W), sigmas.numel() - 1)
    x0_streams, _state, low_video, low_masks = _pass_1(
        low_res_model, positive if positive_low is None else positive_low,
        negative if negative_low is None else negative_low, streams, masks, (h, w), sampler_low, sigmas, noise_seed,
        cfg_low, latent_image.get("batch_index", None), None, memory_log)
    scale = float(getattr(ms, "audio_scale", 1.0))
    sound = [(x / scale).to(audio[0].dtype) for x in x0_streams[1:]]
    if masks is not None:  # a locked song stays the song
        sound = [torch.where(m == 0, a, x) for x, a, m in zip(sound, audio, masks[1:])]
    dtype = comfy.model_management.intermediate_dtype()
    z0_low = _clean_video(x0_streams[0], low_res_model.get_model_object("latent_format"), low_video, low_masks)
    draft = {k: v for k, v in latent_image.items() if k != "noise_mask"}
    draft["samples"] = _pack([s.to(dtype=dtype) for s in [z0_low] + sound], True)
    if low_masks is not None:
        draft["noise_mask"] = _pack(low_masks, True)
    return draft


def check_final(sigmas, rho, w_min, w_max):
    """What `finalize_pass` refuses, for a caller that wants to know before it runs pass 1."""
    if not 0.0 <= rho <= 1.0 or not 0.0 <= w_min <= w_max <= 1.0:
        raise ValueError("Luna-H3-Sampler: need 0 <= rho <= 1 and 0 <= w_min <= w_max <= 1")
    _check_sigmas(sigmas, "the final's sigmas")


def finalize_pass(high_res_model, positive, negative, vae, latent_image, draft, sampler_high, sigmas, noise_seed, cfg_high,
                  rho, w_min, w_max, latent_lifter=None, lift=None, memory_log=None):
    """Pass 2 alone, on what `draft_pass` gave: the video lifted and redrawn from `sigmas[0]`, the draft's sound kept whole.

    `latent_image` is the full-size latent the draft was made for; `noise_seed` is the draft's.
    """
    check_final(sigmas, rho, w_min, w_max)
    if float(getattr(_model_sampling(high_res_model, "high_res_model"), "noise_scale", 1.0)) == 0.0:
        raise ValueError("Luna-H3-Sampler: high_res_model has noise_scale 0")
    streams = _av_streams(high_res_model, latent_image)
    video, audio = streams[0], streams[1:]
    low = [s.to(a) for s, a in zip(_split(draft["samples"])[0], streams)]
    if len(low) != len(streams) or low[0].shape[:3] != video.shape[:3] or \
            any(s.shape != a.shape for s, a in zip(low[1:], audio)):
        raise ValueError("Luna-H3-Sampler: this draft does not fit its latent (another length or sound)")
    masks = _full_masks(latent_image.get("noise_mask"), streams)
    peak_device = getattr(high_res_model, "load_device", None)
    if memory_log is not None:
        _peak_reset(peak_device)
    logging.info("[Luna-H3-Sampler] finalize low=%s high=%s, %d steps from sigma %.4f", tuple(low[0].shape[2:]),
                 tuple(video.shape[2:]), sigmas.numel() - 1, float(sigmas[0]))
    lifted = _lift_low(low[0], vae, video, masks, rho, w_min, w_max, high_res_model.get_model_object("latent_format"), lift,
                       latent_lifter)
    _record_peak(memory_log, "lift", peak_device)
    out_streams = _pass_2(high_res_model, positive, negative, lifted, low[1:], None, video, audio, masks, True, sampler_high,
                          sigmas, noise_seed, cfg_high, latent_image.get("batch_index", None), memory_log)
    latent = latent_image.copy()
    latent["samples"] = _pack(out_streams, True)
    return latent
