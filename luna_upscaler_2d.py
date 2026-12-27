"""The 2D H3 latent upscaler network (LBH-123-AI, `minimax_h3_latent_upscaler_2d_conv_v1`).

Network adapted from:
https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler
nodes/minimax_h3_latent_upscaler_2d.py (commit 87d8822, 2026-11-10, retrieved 2026-11-30).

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

What differs from the 3D network in `luna_upscaler.py`: every frame is enlarged by 2D convolutions and the frames meet
only in two shared temporal convolutions, the height and width scales are told separately, and a sharpness from 1 (most
faithful) to 6 is told too. Because a frame sees exactly `context` frames on each side, a long clip cut into pieces with
that much context gives the same values as one pass.
"""

from __future__ import annotations

import re

import torch
import torch.nn as nn
import torch.nn.functional as F

FREQUENCIES = 16
SCALE_WIDTH = 4 * FREQUENCIES        # sin and cos of the height scale and of the width scale
SHARPNESS_WIDTH = 2 * FREQUENCIES    # sin and cos of sharpness - 1
SHARPNESS_LEVELS = 6
TEMPORAL_EVERY = 2                   # fixed by the training; the shared blocks leave no trace of it in the weights
CHUNK = 32                           # latent frames written per piece of a long clip


def _plain(x):
    """A copy with the standard strides on every axis, the axes of size 1 too.

    A one-frame clip that comes out of a transpose keeps an odd stride on its time axis. PyTorch calls such a tensor
    contiguous, so `.contiguous()` leaves it, and cuDNN's depthwise Conv3d then reads outside it: an illegal memory access
    that ends ComfyUI (MEASURED 2026-11-30, RTX 4090, torch 2.9.1+cu130, cuDNN 9.12; correct with standard strides, and at
    two frames or more). A clip of several frames is copied inside the convolution anyway.
    """
    return x.clone(memory_format=torch.contiguous_format)


def _norm(channels):
    return nn.GroupNorm(32, channels)


class ScaleEmbedding(nn.Module):
    """The height scale, the width scale and (when trained with it) the sharpness, as one vector."""

    def __init__(self, width, embed_dim):
        super().__init__()
        self.linear = nn.Sequential(nn.Linear(width, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

    @property
    def has_sharpness(self):
        return self.linear[0].in_features == SCALE_WIDTH + SHARPNESS_WIDTH

    def forward(self, scale_h, scale_w, sharpness):
        weight = self.linear[0].weight
        values = [float(scale_h), float(scale_w)]
        if self.has_sharpness:
            values.append(float(sharpness) - 1.0)  # 1 is the training's zero point
        # The waves are computed in float32 whatever the weights are: their phases reach scale * 2^15.
        octaves = 2.0 ** torch.arange(FREQUENCIES, device=weight.device, dtype=torch.float32)
        parts = []
        for value in values:
            phase = torch.tensor(value, device=weight.device, dtype=torch.float32) * octaves
            parts += [torch.sin(phase), torch.cos(phase)]
        return self.linear(torch.cat(parts)[None].to(weight.dtype))


class ResBlock2D(nn.Module):
    def __init__(self, channels, embed_dim):
        super().__init__()
        self.in_layers = nn.Sequential(_norm(channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(embed_dim, 2 * channels))
        self.out_norm = _norm(channels)
        # The Dropout layer is kept so the checkpoint's `out_layers.2` finds its place; it never acts in eval mode.
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Dropout(0.0), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x, emb):
        h = self.in_layers(x)
        scale, shift = self.emb_layers(emb).type(h.dtype)[..., None, None].chunk(2, dim=1)
        return x + self.out_layers(self.out_norm(h) * (1 + scale) + shift)


class TemporalConv2D(nn.Module):
    """Along time only, normalized frame by frame, on frames stacked as a batch."""

    def __init__(self, channels, kernel_size):
        super().__init__()
        self.norm = _norm(channels)
        self.dwconv = nn.Conv3d(channels, channels, (kernel_size, 1, 1), padding=(kernel_size // 2, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, x, batch):
        h = _plain(F.silu(self.norm(x)).unflatten(0, (batch, -1)).movedim(2, 1))  # [B*T, C, H, W] -> [B, C, T, H, W]
        return x + self.pwconv(self.dwconv(h)).movedim(1, 2).flatten(0, 1)


class _Frames(nn.Module):
    """Holds the per-frame layers under the checkpoint's name `resizer`."""

    def __init__(self, in_channels, channels, in_blocks, out_blocks, embed_width, embed_dim):
        super().__init__()
        self.embed = ScaleEmbedding(embed_width, embed_dim)
        self.conv_in = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.in_blocks = nn.ModuleList(ResBlock2D(channels, embed_dim) for _ in range(in_blocks))
        self.out_blocks = nn.ModuleList(ResBlock2D(channels, embed_dim) for _ in range(out_blocks))
        self.norm_out = _norm(channels)
        self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)


class LatentResizer2D(nn.Module):
    def __init__(self, in_channels=24, channels=640, in_blocks=12, out_blocks=12, embed_width=SCALE_WIDTH + SHARPNESS_WIDTH,
                 embed_dim=128, temporal_kernel=5):
        super().__init__()
        self.resizer = _Frames(in_channels, channels, in_blocks, out_blocks, embed_width, embed_dim)
        self.temporal_blocks = nn.ModuleList(TemporalConv2D(channels, temporal_kernel) for _ in range(2))

    @property
    def features(self):
        return self.resizer.conv_in.out_channels

    @property
    def sharpness_levels(self):
        return SHARPNESS_LEVELS if self.resizer.embed.has_sharpness else 1

    @property
    def context(self):
        """How many frames on each side reach one frame: the kernel's half, once per temporal step."""
        radius = self.temporal_blocks[0].dwconv.weight.shape[2] // 2
        steps = sum((len(blocks) + TEMPORAL_EVERY - 1) // TEMPORAL_EVERY
                    for blocks in (self.resizer.in_blocks, self.resizer.out_blocks))
        return radius * steps

    def window(self, frames):
        """Latent frames in memory at once for a clip of `frames`."""
        return min(frames, CHUNK + 2 * self.context)

    def forward(self, x, scale=None, target_size=None, enable_chunking=True, sharpness=1):
        """[B, C, T, h, w] -> [B, C, T, H, W]. `scale` is only used when there is no `target_size`."""
        frames, h, w = x.shape[-3:]
        size = tuple(target_size[-2:]) if target_size is not None else tuple(int(round(n * scale)) for n in (h, w))
        if size == (h, w):
            return x
        if not enable_chunking or frames <= self.window(frames):
            return self._frames(x, size, sharpness)
        out = x.new_empty((*x.shape[:3], *size))
        for start in range(0, frames, CHUNK):
            end = min(frames, start + CHUNK)
            lo, hi = max(0, start - self.context), min(frames, end + self.context)
            piece = self._frames(x[:, :, lo:hi], size, sharpness)
            out[:, :, start:end] = piece[:, :, start - lo:end - lo]
            del piece
        return out

    def _frames(self, x, size, sharpness, history=None):
        batch = x.shape[0]
        net = self.resizer
        emb = net.embed(size[0] / x.shape[-2], size[1] / x.shape[-1], min(max(1, sharpness), self.sharpness_levels))
        out = net.conv_in(_plain(x.movedim(2, 1).flatten(0, 1)))
        emb = emb.expand(out.shape[0], -1)
        out = self._blocks(net.in_blocks, self.temporal_blocks[0], out, emb, batch, history)
        out = F.interpolate(out, size=size, mode="bilinear")
        out = self._blocks(net.out_blocks, self.temporal_blocks[1], out, emb, batch, history)
        out = net.conv_out(F.silu(net.norm_out(out)))
        return _plain(out.unflatten(0, (batch, -1)).movedim(2, 1))

    @staticmethod
    def _blocks(blocks, temporal, out, emb, batch, history):
        for index, block in enumerate(blocks):
            out = block(out, emb)
            if index % TEMPORAL_EVERY == 0:
                if history is None:
                    out = temporal(out, batch)
                else:
                    # The convolution is shared. Its history belongs to this particular residual block.
                    h = F.silu(temporal.norm(out)).unflatten(0, (batch, -1)).movedim(2, 1)
                    if block in history:
                        h = torch.cat((history[block], h), dim=2)
                    else:
                        h = F.pad(h, (0, 0, 0, 0, 4, 0))
                    history[block] = _plain(h[:, :, -4:])
                    delta = temporal.pwconv(temporal.dwconv(h.contiguous()))
                    out = out + delta.movedim(1, 2).flatten(0, 1)
        return out


class CausalResizer(LatentResizer2D):
    """Yunfeng Wu's H3 Causal 2× model. Each call starts a new clip, including a one-frame image."""

    def __init__(self, **config):
        super().__init__(**config)
        for temporal in self.temporal_blocks:
            if temporal.dwconv.kernel_size[0] != 5:
                raise ValueError("H3 Causal needs five temporal taps")
            temporal.dwconv.padding = (0, 0, 0)  # all four taps precede the current frame

    def forward(self, x, chunk_size=5):
        batch, channels, frames, h, w = x.shape
        out = x.new_empty(batch, channels, frames, 2 * h, 2 * w)
        history = {}
        for start in range(0, frames, chunk_size):
            part = x[:, :, start:start + chunk_size]
            out[:, :, start:start + chunk_size] = self._frames(part, (2 * h, 2 * w), 1, history)
        return out


def is_2d(state) -> bool:
    return "resizer.conv_in.weight" in state


def model_from_state_dict(state, *, causal=False) -> LatentResizer2D:
    """The network for a 2D checkpoint, with its weights. Another layout is refused by name, never half loaded."""
    conv = state["resizer.conv_in.weight"]
    if conv.ndim != 4 or conv.shape[1] != 24 or conv.shape[0] % 32:
        raise ValueError("Expected a 2D H3 upscaler checkpoint with 24 input channels")
    counts = {}
    for prefix in ("in_blocks", "out_blocks"):
        found = {int(m.group(1)) for m in (re.match(rf"resizer\.{prefix}\.(\d+)\.", key) for key in state) if m}
        if not found or found != set(range(len(found))):
            raise ValueError("Unsupported 2D H3 upscaler block layout")
        counts[prefix] = len(found)
    embed = state.get("resizer.embed.linear.0.weight")
    temporal = state.get("temporal_blocks.0.dwconv.weight")
    if embed is None or embed.shape[1] not in (SCALE_WIDTH, SCALE_WIDTH + SHARPNESS_WIDTH):
        raise ValueError("Unsupported 2D H3 upscaler scale embedding (an older 2D release?)")
    if temporal is None or temporal.ndim != 5 or temporal.shape[2] % 2 == 0:
        raise ValueError("Unsupported 2D H3 upscaler temporal layers (an older 2D release?)")
    with torch.device("meta"):
        cls = CausalResizer if causal else LatentResizer2D
        model = cls(channels=conv.shape[0], embed_width=embed.shape[1], embed_dim=embed.shape[0],
                                temporal_kernel=temporal.shape[2], **counts)
    missing, unexpected = set(model.state_dict()) - set(state), set(state) - set(model.state_dict())
    if missing or unexpected:
        raise ValueError(f"Unsupported 2D H3 upscaler: {len(missing)} weights missing, {len(unexpected)} not known "
                         f"({', '.join(sorted(missing | unexpected)[:3])})")
    model.load_state_dict(state, strict=True, assign=True)
    return model
