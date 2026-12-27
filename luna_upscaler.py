"""Built-in learned MiniMax H3 video latent upscaler.

Network and normalization adapted from:
https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler
nodes/minimax_h3_latent_upscaler_3d.py (retrieved 2026-10-28).

MIT License

Copyright (c) 2026 LBH-123-AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import gc
import hashlib
from functools import lru_cache
import logging
import os
import re
import zipfile
from threading import Lock

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from safetensors import safe_open

import comfy.model_management as mm
import comfy.ops
import comfy.utils
import folder_paths

if __package__:
    from . import luna_upscaler_2d as two_d
else:
    import luna_upscaler_2d as two_d

LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264
]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523
]

class Conv3d(comfy.ops.disable_weight_init.Conv3d):
    """ComfyUI's Conv3d, so fp16/bf16 convs on CUDA take its cuDNN memory workaround (torch 2.9-2.10 with cuDNN
    9.10.2-9.14, `comfy.ops.NVIDIA_MEMORY_CONV_BUG_WORKAROUND`): plain `nn.Conv3d` skips it, and large H3 windows can
    then take many GB of cuDNN workspace. torch's own initialisation is kept, so a network built without a
    checkpoint is random, not empty."""

    reset_parameters = nn.Conv3d.reset_parameters


def _make_norm_tensors(device, dtype):
    mean = torch.tensor(LATENTS_MEAN, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(LATENTS_STD, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    return mean, std

def normalization(channels):
    return nn.GroupNorm(32, channels)

def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module


def temporal_pad(x, overlap):
    """Mirror-pad the temporal halos of the chunked path (dim 2 of [B, C, T, H, W]).

    Replicate padding repeated H3's causal first latent frame into a six-frame hold (five halo copies plus frame 0),
    and the 3D upscaler turned that still context into invented detail at the clip's start: a grid of glyph-like
    marks on some seeds. Our own fix: opened with the fix in slmonker/selflift-Avatar issue #5, merged there as f1fdfa9 (2026-10-25); the LBH-123-AI
    original this file comes from still pads with replicate, so keep this when updating from it;
    reimplemented here. Reflect needs the overlap to be shorter than the clip, so replicate stays as the fallback.
    """
    if overlap <= 0:
        return x
    mode = "reflect" if overlap < x.shape[2] else "replicate"
    return F.pad(x, (0, 0, 0, 0, overlap, overlap), mode=mode)


def temporal_windows(length, chunk, overlap):
    """Yield (seg_start, seg_end, out_start, out_end, lo, hi) for the chunked path.

    [seg_start, seg_end) is the chunk, [out_start, out_end) the frames it writes (the chunk plus `overlap` on each side,
    cross-faded with the neighbours), and [lo, hi) the slice of the padded clip it reads: the written frames plus `overlap`
    of context on BOTH sides. The LBH-123-AI original read [out_start - 2*overlap, out_end) instead, so the last written
    frames of every window sat on the slice's edge with no future context, and the clip's tail never used its mirrored
    halo. Indices lo and hi are in the padded clip (`temporal_pad`, `overlap` frames longer at each end).
    """
    for seg_start in range(0, length, chunk):
        seg_end = min(length, seg_start + chunk)
        out_start = max(0, seg_start - overlap)
        out_end = min(length, seg_end + overlap)
        yield seg_start, seg_end, out_start, out_end, out_start, out_end + 2 * overlap

class AttnBlock3D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.norm = normalization(in_channels)
        self.q = Conv3d(in_channels, in_channels, 1)
        self.k = Conv3d(in_channels, in_channels, 1)
        self.v = Conv3d(in_channels, in_channels, 1)
        self.proj_out = Conv3d(in_channels, in_channels, 1)

    def forward(self, x):
        h = self.norm(x)
        q = rearrange(self.q(h), "b c t h w -> b 1 (t h w) c")
        k = rearrange(self.k(h), "b c t h w -> b 1 (t h w) c")
        v = rearrange(self.v(h), "b c t h w -> b 1 (t h w) c")
        h = F.scaled_dot_product_attention(q, k, v)
        h = rearrange(h, "b 1 (t h w) c -> b c t h w", t=x.shape[2], h=x.shape[3], w=x.shape[4])
        return x + self.proj_out(h)

class ResBlockEmb3D(nn.Module):
    def __init__(self, channels, emb_channels, dropout=0, out_channels=None):
        super().__init__()
        self.out_channels = out_channels or channels
        self.in_layers = nn.Sequential(
            normalization(channels), nn.SiLU(),
            Conv3d(channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(), nn.Linear(emb_channels, 2 * self.out_channels),
        )
        self.out_norm = normalization(self.out_channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(), nn.Dropout(p=dropout),
            zero_module(Conv3d(self.out_channels, self.out_channels, 3, padding=1)),
        )
        self.skip = (
            Conv3d(channels, self.out_channels, 1)
            if self.out_channels != channels else nn.Identity()
        )

    def forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        h = self.out_layers(h)
        return self.skip(x) + h

class TemporalConv(nn.Module):
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        padding = kernel_size // 2
        self.norm = normalization(channels)
        self.dwconv = Conv3d(channels, channels,
                                kernel_size=(kernel_size, 1, 1),
                                padding=(padding, 0, 0),
                                groups=channels)
        self.pwconv = Conv3d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.pwconv.weight)
        nn.init.zeros_(self.pwconv.bias)

    def forward(self, x):
        identity = x
        h = self.norm(x)
        h = F.silu(h)
        h = self.dwconv(h)
        h = self.pwconv(h)
        return identity + h

# ==========================================
# Pure-3D backbone with Temporal Chunking
# ==========================================
class LatentResizer3D(nn.Module):
    def __init__(self, in_channels=24, in_blocks=12, out_blocks=12,
                 channels=512, dropout=0.1, attn=False,
                 temporal_every=2, temporal_kernel=5):
        super().__init__()
        self.conv_in = Conv3d(in_channels, channels, 3, padding=1)
        embed_dim = 64
        self.embed = nn.Sequential(
            nn.Linear(1, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

        self.in_blocks = nn.ModuleList()
        for b in range(in_blocks):
            if (b == 1 or b == in_blocks - 1) and attn:
                self.in_blocks.append(AttnBlock3D(channels))
            self.in_blocks.append(ResBlockEmb3D(channels, embed_dim, dropout))
            if temporal_every > 0 and b % temporal_every == 0:
                self.in_blocks.append(TemporalConv(channels, temporal_kernel))

        self.out_blocks = nn.ModuleList()
        for b in range(out_blocks):
            if (b == 1 or b == out_blocks - 1) and attn:
                self.out_blocks.append(AttnBlock3D(channels))
            self.out_blocks.append(ResBlockEmb3D(channels, embed_dim, dropout))
            if temporal_every > 0 and b % temporal_every == 0:
                self.out_blocks.append(TemporalConv(channels, temporal_kernel))

        self.norm_out = normalization(channels)
        self.conv_out = Conv3d(channels, in_channels, 3, padding=1)

    def forward(self, x, scale=None, target_size=None, enable_chunking=True):
        if target_size is not None:
            size = target_size
        elif scale is not None:
            size = (x.shape[2], *(int(round(s * scale)) for s in x.shape[-2:]))
        else:
            return x

        if size == x.shape[-3:]:
            return x

        B, C, T, H, W = x.shape

        tk = 0
        for b in self.in_blocks:
            if isinstance(b, TemporalConv):
                tk = b.dwconv.weight.shape[2]
                break

        overlap = tk
        chunk = 32

        if not enable_chunking or T <= chunk:
            return self._forward_seg(x, scale, size)

        print(f"[MinimaxH3-3D] temporal chunking: T={T} chunks={(T + chunk - 1) // chunk} overlap={overlap}")

        x_padded = temporal_pad(x, overlap)

        out_full = torch.zeros(B, C, T, size[-2], size[-1], device=x.device, dtype=x.dtype)
        weight_full = torch.zeros(1, 1, T, 1, 1, device=x.device, dtype=x.dtype)

        for index, (seg_start, seg_end, out_start, out_end, lo, hi) in enumerate(temporal_windows(T, chunk, overlap)):
            seg = x_padded[:, :, lo:hi].contiguous()
            seg_size = (hi - lo, size[-2], size[-1])
            seg_out = self._forward_seg(seg, scale, seg_size)

            s0 = (out_start + overlap) - lo
            s1 = s0 + (out_end - out_start)
            valid_out = seg_out[:, :, s0:s1]
            n_valid = out_end - out_start

            weight = torch.ones(n_valid, device=x.device, dtype=x.dtype)
            if seg_start > out_start:
                blend_len = seg_start - out_start
                weight[:blend_len] = torch.arange(1, blend_len + 1, device=x.device, dtype=x.dtype) / (blend_len + 1)
            if out_end > seg_end:
                blend_len = out_end - seg_end
                weight[-blend_len:] = torch.arange(blend_len, 0, -1, device=x.device, dtype=x.dtype) / (blend_len + 1)

            out_full[:, :, out_start:out_end] += valid_out * weight.view(1, 1, n_valid, 1, 1)
            weight_full[:, :, out_start:out_end] += weight.view(1, 1, n_valid, 1, 1)

            del seg, seg_out, valid_out
            if (index + 1) % 4 == 0:
                gc.collect()

        out_full = out_full / weight_full.clamp(min=1e-8)
        return out_full

    def _forward_seg(self, x, scale, size):
        scale_emb = torch.tensor(
            [scale - 1 if scale is not None else 0.0],
            dtype=x.dtype, device=x.device).unsqueeze(0)
        emb = self.embed(scale_emb)

        x = self.conv_in(x)
        for b in self.in_blocks:
            if isinstance(b, ResBlockEmb3D):
                emb_t = emb.expand(x.shape[0], -1)
                x = b(x, emb_t)
            else:
                x = b(x)

        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)

        for b in self.out_blocks:
            if isinstance(b, ResBlockEmb3D):
                emb_t = emb.expand(x.shape[0], -1)
                x = b(x, emb_t)
            else:
                x = b(x)

        x = self.norm_out(x)
        x = F.silu(x)
        x = self.conv_out(x)
        return x


# ComfyUI integration. Cached models stay on CPU between calls.
MODEL_CACHE: dict[str, nn.Module] = {}
_MODEL_LOCK = Lock()
_MODEL_FOLDERS = ("latent_upscale_models", "upscale_models")
# The published yunfengWu/H3_Causal_Upsampler has exactly the same keys and shapes as LBH 2D.
# Identify its first temporal filter in fp16 (6 KiB), independently of the filename or container.
CAUSAL_FILTER = "b5b488108c0e3b81eb2215561e17ce52e1dd0eb3df3e04461df8a73244f6e1cd"
_TEMPORAL = "temporal_blocks.0.dwconv.weight"


def _causal_filter(state):
    weight = state.get(_TEMPORAL)
    if weight is None or weight.ndim != 5:
        return False
    return hashlib.sha256(weight.detach().cpu().half().numpy().tobytes()).hexdigest() == CAUSAL_FILTER


def _model_path(name):
    for folder in _MODEL_FOLDERS:
        try:
            path = folder_paths.get_full_path(folder, name)
        except KeyError:
            continue
        if path:
            return path
    return None


@lru_cache(maxsize=512)
def _probe(path, mtime_ns, size):
    """Cache only the architecture. Don't load full safetensors or keep file handles for a menu."""
    try:
        if path.lower().endswith((".safetensors", ".sft")):
            with safe_open(path, framework="pt", device="cpu") as f:
                keys = _extract_upscaler_sd({k: k for k in f.keys()})
                if "conv_in.weight" not in keys and "resizer.conv_in.weight" not in keys:
                    return None
                state = {k: torch.empty(f.get_slice(v).get_shape(), device="meta") for k, v in keys.items()}
                if _TEMPORAL in keys:
                    if state[_TEMPORAL].numel() > 65536:
                        return None
                    state[_TEMPORAL] = f.get_tensor(keys[_TEMPORAL])
        else:
            # Map modern PyTorch files lazily. Old non-zip files have no memory-mapped format.
            mapped = zipfile.is_zipfile(path)
            state = _extract_upscaler_sd(torch.load(path, weights_only=True, mmap=mapped,
                                                    map_location="cpu" if mapped else "meta"))
            if not mapped and two_d.is_2d(state) and _TEMPORAL in state:
                # Only a legacy 2D checkpoint needs actual values to distinguish the two architectures.
                state = _extract_upscaler_sd(torch.load(path, weights_only=True, map_location="cpu"))
        if two_d.is_2d(state):
            causal = _causal_filter(state)
            two_d.model_from_state_dict(state, causal=causal)
            return "causal" if causal else "2d"
        if "conv_in.weight" in state and "conv_out.weight" in state:
            with torch.device("meta"):
                model = LatentResizer3D(**_detect_arch(state))
            model.load_state_dict(state, strict=True, assign=True)
            return "3d"
    except Exception as exc:
        # A partial download or another model family must not take all three menus offline.
        logging.debug("Skipping H3 upscaler candidate %s: %s", path, exc)
    return None


def _stamp(path):
    if path:
        try:
            stat = os.stat(path)
            return str(path), stat.st_mtime_ns, stat.st_size
        except OSError:
            pass
    return None


def model_kind(name):
    if not name or name == "none":
        return None
    stamp = _stamp(_model_path(name))
    if stamp:
        return _probe(*stamp)
    if isinstance(MODEL_CACHE.get(name), two_d.CausalResizer):
        return "causal"
    return None


def is_causal(name):
    return model_kind(name) == "causal"


def check_causal_size(name, low_hw, final_hw):
    if tuple(final_hw) != tuple(2 * side for side in low_hw) and is_causal(name):
        raise ValueError(f"H3 Causal needs exactly 2× in both dimensions. Got {low_hw[1]}×{low_hw[0]} → "
                         f"{final_hw[1]}×{final_hw[0]} latent cells. Use low-res scale 0.5 or an image study "
                         "half as wide and tall, or choose another upscaler. Check grid rounding.")


def list_upscaler_models() -> list[str]:
    """List compatible H3 checkpoints in the existing preference order, with Causal last."""
    names = {}
    for folder in _MODEL_FOLDERS:
        try:
            files = folder_paths.get_filename_list(folder)
        except (KeyError, FileNotFoundError):
            continue
        for name in files:
            name = name.replace("\\", "/")
            if name not in names and name.lower().endswith((".safetensors", ".sft", ".pth", ".pt")):
                kind = model_kind(name)
                if kind:
                    names[name] = ("3d", "2d", "causal").index(kind)
    return ["none", *sorted(names, key=lambda name: (names[name], name))]


def _extract_upscaler_sd(state):
    for wrapper in ("state_dict", "model"):
        if wrapper in state and isinstance(state[wrapper], dict):
            state = state[wrapper]
    if any(key.startswith("upscaler.") for key in state):
        state = {key[len("upscaler."):]: value for key, value in state.items()
                 if key.startswith("upscaler.")}
    return state


def _detect_arch(state):
    """Infer channels, residual counts and temporal layout from checkpoint keys.

    The upstream checkpoint uses temporal_every=2. Infer other compatible layouts
    too, rather than silently forcing that value or disabling attention weights.
    """
    conv = state.get("conv_in.weight")
    if conv is None or conv.ndim != 5 or conv.shape[1] != 24:
        raise ValueError("Expected a 3D H3 upscaler checkpoint with 24 input channels")
    channels = conv.shape[0]
    if channels % 32:
        raise ValueError("3D H3 upscaler channels must be divisible by 32")
    observed = {}
    temporal_kernels = set()
    for prefix in ("in_blocks", "out_blocks"):
        observed[prefix] = {"res": set(), "temporal": set(), "attn": set()}
        for key, value in state.items():
            match = re.fullmatch(rf"{prefix}\.(\d+)\.(in_layers\.2|dwconv|q)\.weight", key)
            if match:
                index, layer = match.groups()
                kind = {"in_layers.2": "res", "dwconv": "temporal", "q": "attn"}[layer]
                observed[prefix][kind].add(int(index))
                if kind == "temporal":
                    temporal_kernels.add(value.shape[2])
    counts = {prefix: len(layout["res"]) for prefix, layout in observed.items()}
    attn = any(layout["attn"] for layout in observed.values())
    has_temporal = any(layout["temporal"] for layout in observed.values())
    if temporal_kernels and (len(temporal_kernels) != 1 or next(iter(temporal_kernels)) % 2 == 0):
        raise ValueError("Unsupported 3D H3 temporal kernels")
    candidates = range(1, max(counts.values()) + 1) if has_temporal else (0,)
    for every in candidates:
        matches = True
        for prefix, count in counts.items():
            expected = {"res": set(), "temporal": set(), "attn": set()}
            index = 0
            for block in range(count):
                if attn and (block == 1 or block == count - 1):
                    expected["attn"].add(index)
                    index += 1
                expected["res"].add(index)
                index += 1
                if every and block % every == 0:
                    expected["temporal"].add(index)
                    index += 1
            matches &= expected == observed[prefix]
        if matches:
            return dict(in_channels=24, channels=channels, in_blocks=counts["in_blocks"],
                        out_blocks=counts["out_blocks"], dropout=0.1, attn=attn,
                        temporal_every=every, temporal_kernel=next(iter(temporal_kernels), 5))
    raise ValueError("Unsupported 3D H3 upscaler block layout")


def _model_from_state_dict(state) -> nn.Module:
    state = _extract_upscaler_sd(state)
    file_dtype = _file_dtype(state)
    state = {key: value.to(torch.float16) if value.dtype == torch.float8_e4m3fn else value
             for key, value in state.items()}
    if two_d.is_2d(state):
        model = two_d.model_from_state_dict(state, causal=_causal_filter(state))
    else:
        config = _detect_arch(state)
        # Avoid allocating a second full float32 copy of a large fp16 checkpoint.
        with torch.device("meta"):
            model = LatentResizer3D(**config)
        model.load_state_dict(state, strict=True, assign=True)
    model.file_dtype = file_dtype  # the cached model is cast for each run, so keep the checkpoint's own precision
    return model.eval().requires_grad_(False)


def _file_dtype(state) -> torch.dtype:
    """The checkpoint's precision, read from conv_in (fp8 files are loaded as fp16)."""
    weight = state.get("resizer.conv_in.weight", state.get("conv_in.weight"))
    if weight is None:
        raise ValueError("Expected a 3D or 2D H3 upscaler checkpoint: it has no conv_in.weight")
    dtype = weight.dtype
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        return dtype
    return torch.float32 if dtype == torch.float64 else torch.float16


def _run_dtype(file_dtype: torch.dtype, device: torch.device) -> torch.dtype:
    """Run in the checkpoint's own precision on a GPU (2026-11-10); fp32 on the CPU.

    The 10-29 build always ran fp16 on a GPU (LBH-123-AI's default), so a bf16 file was converted on load.
    A bf16 file falls back to fp16 only on a GPU without bf16.
    """
    if device.type == "cpu":
        return torch.float32
    if file_dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return file_dtype


def _load_model(name: str) -> nn.Module:
    path = _model_path(name)
    stamp = _stamp(path)
    cached = MODEL_CACHE.get(name)
    if cached is not None and getattr(cached, "source_stamp", stamp) == stamp:
        return cached
    if path is None:
        raise FileNotFoundError(f"H3 latent upscaler not found in {_MODEL_FOLDERS}: {name}")
    state = comfy.utils.load_torch_file(path, safe_load=True, device=torch.device("cpu"))
    model = _model_from_state_dict(state)
    model.source_stamp = stamp
    MODEL_CACHE[name] = model
    return model


def learned_latent_lift(z: torch.Tensor, out_hw: tuple[int, int], model_name: str, sharpness: int = 1) -> torch.Tensor:
    """VAE-space [B,24,T,h,w] -> [B,24,T,H,W], preserving dtype/device and T.

    Causal takes H3 samples directly and doubles both dimensions. For LBH 2D and 3D:
    Normalize for the learned space, infer with temporal chunking, and denormalize
    back to H3 VAE space. No audio enters this function. `sharpness` (1 to 6) reaches
    a 2D checkpoint trained with it; the 3D network has no such control.
    """
    if z.ndim != 5 or z.shape[1] != 24 or not z.is_floating_point():
        raise ValueError("learned_latent_lift expects floating [B,24,T,h,w] H3 video")
    if len(out_hw) != 2 or any(int(size) != size or size < 1 for size in out_hw):
        raise ValueError("out_hw must contain two positive integer dimensions")
    out_hw = tuple(int(size) for size in out_hw)
    check_causal_size(model_name, z.shape[-2:], out_hw)
    if min(z.shape) < 1:
        raise ValueError("H3 latent dimensions must be positive")
    if out_hw == tuple(z.shape[-2:]):
        return z
    with _MODEL_LOCK:
        model = _load_model(model_name)
        causal = isinstance(model, two_d.CausalResizer)
        if causal and tuple(2 * side for side in z.shape[-2:]) != out_hw:
            raise ValueError("H3 Causal needs exactly 2× in both dimensions")
        device = mm.get_torch_device()
        dtype = _run_dtype(getattr(model, "file_dtype", torch.float16), device)
        bf16 = causal and device.type in ("cuda", "npu") and mm.should_use_bf16(device)
        precision = "bfloat16 autocast" if bf16 else str(dtype).replace("torch.", "")
        logging.info("[Luna-H3-Sampler] upscaler %s runs in %s on %s", model_name, precision, device)
        normalized = output = mean = std = None
        try:
            if device.type != "cpu":
                parameter_bytes = sum(p.numel() for p in model.parameters()) * torch.empty((), dtype=dtype).element_size()
                # Reserve working space for several high-grid feature tensors.
                if causal:
                    # Five new frames, plus six four-frame histories on each side of the 2x lift.
                    features, window, size, tensors = model.features, 5 + 6, 4, 11
                elif isinstance(model, two_d.LatentResizer2D):
                    features, window = model.features, model.window(z.shape[2])
                    # 11 feature tensors cover the measured peaks: 4.1, 5.5 and 7.2 GB for 37, 62 and 107 latents of 68x120
                    # (RTX 4090, 2026-11-30).
                    size, tensors = torch.empty((), dtype=dtype).element_size(), 11
                else:
                    features = getattr(getattr(model, "conv_in", None), "out_channels", 512)
                    window, size, tensors = min(z.shape[2], 48), 4, 8
                activation_bytes = z.shape[0] * features * window * out_hw[0] * out_hw[1] * size * tensors
                mm.free_memory(parameter_bytes + activation_bytes, device)
            model.to(device=device, dtype=dtype)
            with torch.inference_mode():
                if causal:
                    # The author's ComfyUI path consumes H3 samples directly. No LBH mean/std transform.
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                        output = model(z.to(device=device, dtype=torch.bfloat16 if bf16 else dtype))
                    return output.to(device=z.device, dtype=z.dtype)
                mean, std = _make_norm_tensors(device, dtype)
                normalized = (z.to(device=device, dtype=dtype) - mean) / std
                scale = (out_hw[0] / z.shape[-2] + out_hw[1] / z.shape[-1]) / 2
                control = {"sharpness": int(sharpness)} if isinstance(model, two_d.LatentResizer2D) else {}
                output = model(normalized, scale=scale, target_size=(z.shape[2], *out_hw), enable_chunking=True, **control)
                if output.ndim != 5 or tuple(output.shape[:3]) != tuple(z.shape[:3]):
                    raise ValueError("H3 upscaler changed batch, channel or temporal dimensions")
                if tuple(output.shape[-2:]) != out_hw:
                    output = F.interpolate(output, size=(z.shape[2], *out_hw), mode="trilinear", align_corners=False)
                output = output * std + mean
                result = output.to(device=z.device, dtype=z.dtype)
            return result
        finally:
            model.to(device="cpu")
            normalized = output = mean = std = None
            gc.collect()
            mm.soft_empty_cache()

