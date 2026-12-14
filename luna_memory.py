"""Luna memory mode for MiniMax H3: Luna-H3-Sampler's `memory_saving`.

Every DiT block of a pass model gets a forward that keeps no full-size buffer longer than it must:
- the feed-forward runs `chunk` rows at a time (norm, modulation, MLP and the gated residual are row by row);
- a sparse call that ComfyUI's sol-attn hands the block (`comfy_extras/nodes_sparse_attention.py`) is fed slice by
  slice: each slice's input is built from the block's input rows straight into sol-attn's producer, and the result
  is projected back slice by slice, so neither the full attention input nor its full projection ever exists;
- any other attention call keeps ComfyUI's own attention, and its input is freed as soon as the attention has it.
The math and the kernels are ComfyUI's own (`comfy/ldm/minimax/model.py`, `DiTBlock.forward`;
`h3_sparse_attention`, GPL-3.0, adapted in `streamed_sparse_attention`). Anything this module does not recognise is
left to ComfyUI, with one log line.
"""

from __future__ import annotations

import functools
import inspect
import logging
import sys
import types

import torch

import comfy.model_management
from comfy.ldm.minimax import model as h3

_SPARSE_MODULE = "nodes_sparse_attention"
_SPARSE_ATTENTION = "make_h3_block_patch.<locals>.attention"
_SPARSE_BLOCK_PATCH = "make_h3_block_patch.<locals>.block_patch"


def _is_sparse_module(name) -> bool:
    return str(name or "").replace("\\", "/").endswith(_SPARSE_MODULE)


def _loaded_sparse_module():
    """ComfyUI's sol-attn module as ComfyUI loaded it (it loads extras under their file path, not as a package)."""
    for name, module in list(sys.modules.items()):
        if _is_sparse_module(name) and hasattr(module, "PRODUCER_CHUNK"):
            return module
    return None


# sol-attn's own slice size: the feed-forward uses it too, and a streamed call must hand the kernel the same slices.
CHUNK = int(getattr(_loaded_sparse_module(), "PRODUCER_CHUNK", 4096))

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


def native_sparse(attention):
    """`(patch, block_index)` when `attention` is ComfyUI's sol-attn closure for an H3 block (VSA off), else None."""
    if attention is None or getattr(attention, "__qualname__", "") != _SPARSE_ATTENTION:
        return None
    if not _is_sparse_module(getattr(attention, "__module__", "")):
        return None
    try:
        names = inspect.getclosurevars(attention).nonlocals
    except (TypeError, ValueError):
        return None
    patch, block_index = names.get("patch"), names.get("block_index")
    if patch is None or not isinstance(block_index, int) or getattr(patch, "vsa", True):
        return None
    if not callable(getattr(patch, "sol_attn_chunked", None)) or not callable(getattr(patch, "sinks", None)):
        return None
    return patch, block_index


def has_native_sparse(model) -> bool:
    """Whether ComfyUI's sol-attn block patch (BlockSparseAttention) is on this H3 model."""
    options = model.model_options.get("transformer_options", {})
    patch = options.get("patches_replace", {}).get("dit", {}).get(("double_block", 0))
    return (patch is not None and getattr(patch, "__qualname__", "") == _SPARSE_BLOCK_PATCH
            and _is_sparse_module(getattr(patch, "__module__", "")))


def streamed_sparse_attention(block, x, shift, scale, gate, mod_segments, rope_freqs, transformer_options, patch,
                              block_index, chunk) -> None:
    """The block's attention half through sol-attn's producer, `chunk` rows at a time, written into `x` in place.

    Adapted from ComfyUI's `h3_sparse_attention` (non-VSA path): the same key, sinks, rope and statistics, the same
    slices; each slice's input is made from `x` here instead of being cut from a full-size `h`. All slices are
    consumed before `x` changes.
    """
    attn = block.attn
    n = x.shape[0]
    heads, head_dim = attn.heads, attn.head_dim
    qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
    kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
    sink, sink_q = patch.sinks(transformer_options, n)
    key = (block_index, n, tuple(transformer_options.get("uuids", ())))

    def chunks():
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            h = h3._mod_scale_shift(block.norm1(x[start:end]), shift, scale, slice_segments(mod_segments, start, end))
            yield attn.qkv_proj(h)

    out = patch.sol_attn_chunked(key, chunks, n, heads, rope_freqs, (qw, kw), sink_blocks=list(sink),
                                 sink_q=list(sink_q), rope_eps=attn.q_norm.eps)
    out = out.view(n, heads * head_dim)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        h3._mod_gate(x[start:end], gate, attn.out_proj(out[start:end]), slice_segments(mod_segments, start, end))
    del out


def patched_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None, *,
                          chunk=CHUNK):
    """ComfyUI's H3 block with the feed-forward in slices, sol-attn calls streamed, other attention input freed early.

    Returns `x`, updated in place as ComfyUI's block does.
    """
    chunk = max(1, int(chunk))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    sparse = native_sparse(attention)
    if sparse is not None:
        rows = int(getattr(sys.modules.get(attention.__module__), "PRODUCER_CHUNK", CHUNK))
        streamed_sparse_attention(self, x, shift_msa, scale_msa, gate_msa, mod_segments, rope_freqs,
                                  transformer_options, sparse[0], sparse[1], rows)
    else:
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
