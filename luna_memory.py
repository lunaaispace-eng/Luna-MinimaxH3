"""Luna memory mode for MiniMax H3: Luna-H3-Sampler's `memory_saving`.

Every DiT block of a pass model gets a forward that keeps no full-size buffer longer than it must:
- the feed-forward runs `chunk` rows at a time (norm, modulation, MLP and the gated residual are row by row);
- any attention call keeps ComfyUI's own attention, and its input is freed as soon as the attention has it.
The math and the kernels are ComfyUI's own (`comfy/ldm/minimax/model.py`, `DiTBlock.forward`). A block this module
does not recognise is left to ComfyUI, with one log line.
"""

from __future__ import annotations

import functools
import inspect
import logging
import types

import torch

from comfy.ldm.minimax import model as h3

try:  # sol-attn's own slice size, so a streamed call hands the kernel the same slices ComfyUI does
    from comfy_extras import nodes_sparse_attention as _sparse
except Exception:  # an older ComfyUI, or comfy_kitchen missing
    _sparse = None

CHUNK = int(getattr(_sparse, "PRODUCER_CHUNK", 4096))

# ComfyUI's `DiTBlock.forward` parameters, as of ComfyUI e99239bf3 (2026-12-05).
_BLOCK_PARAMS = ("self", "x", "t_emb", "mod_segments", "rope_freqs", "transformer_options", "attention")
_LOG = "[Luna-H3-Sampler] memory saving"


def slice_segments(segments: list, start: int, end: int) -> list:
    """`(a, b, row)` modulation segments cut to rows [start, end) and re-based to 0; a per-token row tensor is cut too."""
    out = []
    for a, b, row in segments:
        lo, hi = max(a, start), min(b, end)
        if lo >= hi:
            continue
        if torch.is_tensor(row) and row.ndim:
            row = row[lo - a:hi - a]
        out.append((lo - start, hi - start, row))
    return out


def _sliced_feed_forward(block, x, shift, scale, gate, mod_segments, chunk):
    """The block's MLP half, `chunk` rows at a time, written into `x` in place."""
    n = x.shape[0]
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        segments = slice_segments(mod_segments, start, end)
        rows = x[start:end]
        h = h3._mod_scale_shift(block.norm2(rows), shift, scale, segments)
        h3._mod_gate(rows, gate, block.mlp(h), segments)
        del h


def patched_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None, *,
                          chunk=CHUNK):
    """ComfyUI's H3 block with the feed-forward in slices and the attention input freed early. Returns `x`."""
    chunk = max(1, int(chunk))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    h = h3._mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
    out = (self.attn if attention is None else attention)(h, rope_freqs=rope_freqs,
                                                          transformer_options=transformer_options)
    del h
    h3._mod_gate(x, gate_msa, out, mod_segments)
    del out
    _sliced_feed_forward(self, x, shift_mlp, scale_mlp, gate_mlp, mod_segments, chunk)
    return x


def apply_memory_saving(model, chunk: int = CHUNK) -> bool:
    """Patch every DiT block of `model` (a ModelPatcher the caller owns: no clone here). True when applied."""
    diffusion_model = model.get_model_object("diffusion_model")
    if not isinstance(diffusion_model, h3.MiniMaxH3Model):
        logging.info("%s: not a MiniMax H3 model, left as it is", _LOG)
        return False
    blocks = getattr(diffusion_model, "blocks", None)
    if not blocks:
        logging.info("%s: the model has no DiT blocks, left as it is", _LOG)
        return False
    params = tuple(inspect.signature(type(blocks[0]).forward).parameters)
    if params != _BLOCK_PARAMS:
        logging.warning("%s off: ComfyUI's H3 block takes %s; this pack knows %s", _LOG, params, _BLOCK_PARAMS)
        return False
    forward = functools.partial(patched_block_forward, chunk=max(1, int(chunk)))
    for index, block in enumerate(blocks):
        model.add_object_patch(f"diffusion_model.blocks.{index}.forward", types.MethodType(forward, block))
    return True
