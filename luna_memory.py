"""Luna memory mode for MiniMax H3: Luna-H3-Sampler's `memory_saving`.

Every DiT block of a pass model gets a forward that keeps no full-size buffer longer than it must:
- the feed-forward runs in at most `FEED_SLICES` slices of at least `chunk` rows (norm, modulation, MLP and the gated
  residual are row by row);
- a sparse call that ComfyUI's sol-attn hands the block (`comfy_extras/nodes_sparse_attention.py`) is fed slice by
  slice: each slice's input is built from the block's input rows straight into sol-attn's producer, and the result
  is projected back slice by slice, so neither the full attention input nor its full projection ever exists;
- everything runs full-size first: only a real out-of-memory error moves a sparse call to groups of heads, or a
  dense call (no sol-attn closure) to query slices (K and V whole, the queries, their attention and its projection
  slice by slice), and the run keeps that choice; no estimate decides (estimates misfired twice, 2026-12-14). A dense
  call that another attention patch or override owns keeps ComfyUI's own attention; every attention input is freed
  as soon as the attention has it.
The math and the kernels are ComfyUI's own (`comfy/ldm/minimax/model.py`, `DiTBlock.forward`;
`h3_sparse_attention`, GPL-3.0, adapted in `streamed_sparse_attention`). Anything this module does not recognise is
left to ComfyUI, with one log line.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import sys
import types

import torch

import comfy.model_management
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.minimax import model as h3
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

_SPARSE_MODULE = "nodes_sparse_attention"
_SPARSE_ATTENTION = "make_h3_block_patch.<locals>.attention"
_SPARSE_BLOCK_PATCH = "make_h3_block_patch.<locals>.block_patch"
_SPARSE_OVERRIDE = "make_attention_override.<locals>.override"
_BACKEND_OVERRIDE = "ModelPatcher.set_model_optimized_attention.<locals>.optimized_attention_override"
_KJ_ATTENTION = "minimax_attn_lowmem_forward"  # KJNodes Low VRAM Attention: the same math, head groups only
_KJ_BLOCK = "minimax_block_lowmem_forward"  # its block forward: ComfyUI's, with the attention input freed early
_STOCK_ATTENTION_FORWARD = h3.Attention.forward  # ComfyUI's unpatch leaves this bound in the instance's __dict__
_COMFY_ATTENTION = "comfy.ldm.modules.attention"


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

# ESTIMATED, not measured (GPU measurement stopped by the user, 2026-12-14): sol-attn's working memory per token and
# head is taken as its int8 q, k and v (3 x head_dim bytes) and its bf16 result (2 x head_dim bytes), times a margin
# for the kernel's own temporaries. Heads go in groups only when all of them at once would not fit in free memory.
CARRIER_FACTOR = 1.5
MARGIN_BYTES = 512 * 1024 ** 2
# The feed-forward and the attention projection go in at most this many slices: every call of a LoRA-patched weight
# that dynamic VRAM keeps off the card dequantises it and applies the LoRA again, so fewer calls cost less. At 2 MP x
# 362 frames (~218k tokens) a slice is ~27k rows, ~2.6 GB of feed-forward working memory (ESTIMATED).
FEED_SLICES = 8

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


def feed_rows(n: int, chunk: int) -> int:
    """Rows per feed-forward or projection slice: at least `chunk`, and no more than `FEED_SLICES` slices."""
    return max(1, int(chunk), -(-int(n) // FEED_SLICES))


def _sliced_feed_forward(block, x, shift, scale, gate, mod_segments, chunk):
    """The block's MLP half, `feed_rows` rows at a time, written into `x` in place."""
    n = x.shape[0]
    rows_per_slice = feed_rows(n, chunk)
    for start in range(0, n, rows_per_slice):
        end = min(n, start + rows_per_slice)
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


def carrier_bytes(n: int, heads: int, head_dim: int) -> int:
    """ESTIMATED sol-attn working memory for one call over `heads` heads and `n` tokens."""
    return int(n * heads * head_dim * 5 * CARRIER_FACTOR)


def heads_per_group(n: int, heads: int, head_dim: int, free_bytes) -> int:
    """How many heads one sol-attn call takes: all of them when they fit in `free_bytes`, else the most that fit
    next to the full result buffer (at least 1). `free_bytes` None (not CUDA) means all."""
    if free_bytes is None:
        return heads
    usable = free_bytes - MARGIN_BYTES
    if carrier_bytes(n, heads, head_dim) <= usable:
        return heads
    room = usable - n * heads * head_dim * 2
    return max(1, min(heads, int(room // max(1, carrier_bytes(n, 1, head_dim)))))


def _is_comfy_attention(function) -> bool:
    """Whether `function` is one of ComfyUI's own attention functions (`comfy.ldm.modules.attention.attention_*`)."""
    module = sys.modules.get(_COMFY_ATTENTION)
    name = getattr(function, "__name__", "")
    return module is not None and name.startswith("attention") and getattr(module, name, None) is function


def _override_takes_slices(override) -> bool:
    """Whether every attention override on the hook works on query slices: none, ComfyUI's backend selector holding
    one of ComfyUI's own attention functions, or ComfyUI's sol-attn override (which sends a slice to its dense
    fallback) over one of those. A backend selector holding another function (a router that reads positions from the
    query length) does not."""
    if override is None:
        return True
    name = getattr(override, "__qualname__", "")
    if name == _BACKEND_OVERRIDE:
        try:
            function = inspect.getclosurevars(override).nonlocals.get("optimized_attention")
        except (TypeError, ValueError):
            return False
        return _is_comfy_attention(function)
    if name == _SPARSE_OVERRIDE and _is_sparse_module(getattr(override, "__module__", "")):
        try:
            previous = inspect.getclosurevars(override).nonlocals.get("previous")
        except (TypeError, ValueError):
            return False
        return _override_takes_slices(previous)
    return False


def can_slice_dense(block, transformer_options) -> bool:
    """A dense call can run in query slices: the block's attention is ComfyUI's (or KJ's identical one) and no
    other override would see a different query shape."""
    forward = block.attn.__dict__.get("forward")
    if forward is not None:
        function = getattr(forward, "__func__", forward)
        if function is not _STOCK_ATTENTION_FORWARD and getattr(function, "__name__", "") != _KJ_ATTENTION:
            return False
    return _override_takes_slices(transformer_options.get("optimized_attention_override"))


def sliced_dense_attention(block, x, shift, scale, gate, mod_segments, rope_freqs, transformer_options,
                           chunk) -> None:
    """The block's dense attention half, written into `x` in place: K and V of all rows first, then per `chunk`
    rows the queries, their attention against all keys, the projection and the gated residual. Each slice's input is
    built from `x`; a row is updated only after its own query was taken, and K and V come from the unchanged input.
    The projection runs twice (once for K and V, once for the queries)."""
    attn = block.attn
    n = x.shape[0]
    heads, head_dim = attn.heads, attn.head_dim
    inner = heads * head_dim
    # In the layout the attention call takes, (1, heads, n, head_dim), contiguous: a transposed view would make the
    # backend copy all of K and V again for every query slice (2.5x slower steps at 154k tokens, 2026-12-14).
    keys = torch.empty((1, heads, n, head_dim), dtype=x.dtype, device=x.device)
    values = torch.empty_like(keys)

    def project(start, end):
        rows = end - start
        h = h3._mod_scale_shift(block.norm1(x[start:end]), shift, scale, slice_segments(mod_segments, start, end))
        q, k, v = attn.qkv_proj(h).split(inner, dim=-1)
        del h
        v = v.view(rows, heads, head_dim)
        if rope_freqs is not None:
            q = q.view(1, rows, heads, head_dim)
            k = k.view(1, rows, heads, head_dim)
            qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
            comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs[:, start:end], qw, kw, epsilon=attn.q_norm.eps,
                                                    rot_dim=rope_freqs.shape[-3] * 2)
            q, k = q[0], k[0]
        else:
            q = attn.q_norm(q.view(rows, heads, head_dim))
            k = attn.k_norm(k.view(rows, heads, head_dim))
        return q, k, v

    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        _q, k, v = project(start, end)
        keys[0, :, start:end] = k.transpose(0, 1)
        values[0, :, start:end] = v.transpose(0, 1)
        del _q, k, v
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        q = project(start, end)[0].transpose(0, 1).unsqueeze(0).contiguous()
        out = optimized_attention(AttentionTensorContainer(q), AttentionTensorContainer(keys),
                                  AttentionTensorContainer(values), heads,
                                  preferred_attention=attn.comfy_attention, mask=None, skip_reshape=True,
                                  transformer_options=transformer_options)
        del q
        h3._mod_gate(x[start:end], gate, attn.out_proj(out.squeeze(0)), slice_segments(mod_segments, start, end))
        del out
    del keys, values


def _aimdo_bytes(device) -> int:
    """Weight memory ComfyUI's dynamic VRAM (aimdo) would give back, counted as ComfyUI's own
    `ModelPatcher.get_free_memory` counts it; 0 when aimdo is off, missing or fails."""
    try:
        import comfy.memory_management as memory_management
        if not getattr(memory_management, "aimdo_enabled", False):
            return 0
        vbar = importlib.import_module("comfy_aimdo.model_vbar")
        index = device.index if getattr(device, "type", None) == "cuda" else None
        return max(0, int(vbar.vbars_analyze(index) or 0))
    except Exception:
        return 0


FREE_KEY = "luna_memory_free_bytes"


def _driver_free_bytes(device) -> int:
    """The driver's free memory plus what PyTorch holds unused."""
    free, _total = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def record_free(model_patcher, timestep, model_options):
    """ON_PREPARE_STATE: measure, once per step and before the model runs, the GPU memory Luna can use: the driver's
    free memory, PyTorch's unused reserve and the weight memory dynamic VRAM would give back, all at the same moment.

    Inside a block aimdo warns once per busy page (2026-12-14), and a live driver figure (weights loaded since) next to
    an aimdo figure from before they loaded undercounts: dense attention was split at 1 MP on 24 GB (2026-12-14)."""
    device = getattr(model_patcher, "load_device", None)
    if getattr(device, "type", None) != "cuda":
        return
    options = model_options.setdefault("transformer_options", {})
    options[FREE_KEY] = _driver_free_bytes(device) + _aimdo_bytes(device)


def _free_bytes(device, transformer_options=None):
    """GPU memory Luna can use: this step's figure from `record_free`; without one, the driver's figure alone (aimdo is
    never asked inside a block). None off CUDA."""
    if getattr(device, "type", None) != "cuda":
        return None
    recorded = (transformer_options or {}).get(FREE_KEY)
    if recorded is not None:
        return int(recorded)
    return _driver_free_bytes(device)


def _smaller_group(n: int, attn, group: int, device, transformer_options) -> int:
    """The next head-group size after sol-attn ran out of memory with `group` heads: from all heads, what free memory
    suggests (below all heads); from a group, half of it. 0 when there is nothing smaller."""
    if group <= 1:
        return 0
    if group >= attn.heads:
        estimate = heads_per_group(n, attn.heads, attn.head_dim, _free_bytes(device, transformer_options))
        return max(1, min(attn.heads - 1, estimate))
    return max(1, group // 2)


def streamed_sparse_attention(block, x, shift, scale, gate, mod_segments, rope_freqs, transformer_options, patch,
                              block_index, chunk, head_group: int = 0) -> None:
    """The block's attention half through sol-attn's producer, `chunk` rows at a time, written into `x` in place.

    Adapted from ComfyUI's `h3_sparse_attention` (non-VSA path): the same key, sinks, rope and statistics, the same
    slices; each slice's input is made from `x` here instead of being cut from a full-size `h`. All slices are
    consumed before `x` changes.

    `head_group` 1..heads-1 runs sol-attn once per group of heads, so its int8 carriers exist for one group at a time:
    each slice is projected by ComfyUI's own `qkv_proj` and only the group's q, k and v columns go to the kernel
    (exact; the projection runs once per group). Each group keeps its own statistics key. 0 or `heads`: one call.
    """
    attn = block.attn
    n = x.shape[0]
    heads, head_dim = attn.heads, attn.head_dim
    qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
    kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
    sink, sink_q = patch.sinks(transformer_options, n)
    key = (block_index, n, tuple(transformer_options.get("uuids", ())))

    inner = heads * head_dim
    group = heads if head_group <= 0 else min(heads, int(head_group))

    def chunks(columns=None):
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            h = h3._mod_scale_shift(block.norm1(x[start:end]), shift, scale, slice_segments(mod_segments, start, end))
            qkv = attn.qkv_proj(h)
            yield qkv if columns is None else qkv.index_select(1, columns)

    if group >= heads:
        out = patch.sol_attn_chunked(key, chunks, n, heads, rope_freqs, (qw, kw), sink_blocks=list(sink),
                                     sink_q=list(sink_q), rope_eps=attn.q_norm.eps)
        out = out.view(n, inner)
    else:
        out = torch.empty((n, inner), dtype=x.dtype, device=x.device)
        for first in range(0, heads, group):
            last = min(heads, first + group)
            columns = torch.cat([torch.arange(part * inner + first * head_dim, part * inner + last * head_dim)
                                 for part in range(3)]).to(x.device)
            result = patch.sol_attn_chunked(key + (first, last), functools.partial(chunks, columns), n, last - first,
                                            rope_freqs, (qw, kw), sink_blocks=list(sink), sink_q=list(sink_q),
                                            rope_eps=attn.q_norm.eps)
            out[:, first * head_dim:last * head_dim] = result.reshape(n, (last - first) * head_dim)
            del result
    rows_per_slice = feed_rows(n, chunk)  # the projection's rows are independent: sol-attn's slices are not needed
    for start in range(0, n, rows_per_slice):
        end = min(n, start + rows_per_slice)
        h3._mod_gate(x[start:end], gate, attn.out_proj(out[start:end]), slice_segments(mod_segments, start, end))
    del out


def _dense_sliced(state, n) -> bool:
    """Whether this run already ran out of memory on a full-size dense call of `n` tokens (then it stays sliced)."""
    return bool(state is not None and state.get(("dense", int(n))))


def _out_of_memory_cleanup():
    """After an out-of-memory error: give ComfyUI's cached blocks back before the smaller retry."""
    try:
        comfy.model_management.soft_empty_cache()
    except Exception:
        pass


def _reset_run_state(state, model_patcher):
    """ON_CLEANUP: the sampling run has ended; the next run decides afresh."""
    state.clear()


def patched_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None, *,
                          chunk=CHUNK, state=None):
    """ComfyUI's H3 block with the feed-forward in slices, sol-attn calls streamed, other attention input freed early.

    `state`: the per-run memo `apply_memory_saving` shares between the blocks of one patcher. Returns `x`, updated in
    place as ComfyUI's block does.
    """
    chunk = max(1, int(chunk))
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    n = x.shape[0]
    sparse = native_sparse(attention)
    if sparse is not None:
        rows = int(getattr(sys.modules.get(attention.__module__), "PRODUCER_CHUNK", CHUNK))
        attn = self.attn
        memo = ("heads", int(n))
        group = (state or {}).get(memo, attn.heads)  # all heads, unless this run already ran out of memory
        while True:
            try:
                streamed_sparse_attention(self, x, shift_msa, scale_msa, gate_msa, mod_segments, rope_freqs,
                                          transformer_options, sparse[0], sparse[1], rows, head_group=group)
                break
            except torch.cuda.OutOfMemoryError:
                smaller = _smaller_group(n, attn, group, x.device, transformer_options)
                if not smaller:
                    raise
                _out_of_memory_cleanup()
                logging.info("%s: out of GPU memory with %d heads; sol-attn in groups of %d heads (of %d) for %d "
                             "tokens", _LOG, group, smaller, attn.heads, n)
                group = smaller
                if state is not None:
                    state[memo] = group
    elif attention is None and n > chunk and can_slice_dense(self, transformer_options):
        if not _dense_sliced(state, n):
            try:
                h = h3._mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
                out = self.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
                del h
                h3._mod_gate(x, gate_msa, out, mod_segments)
                del out
            except torch.cuda.OutOfMemoryError:
                h = out = None
                _out_of_memory_cleanup()
                logging.info("%s: out of GPU memory for full-size dense attention; query slices of %d for %d tokens",
                             _LOG, chunk, n)
                if state is not None:
                    state[("dense", int(n))] = True
                sliced_dense_attention(self, x, shift_msa, scale_msa, gate_msa, mod_segments, rope_freqs,
                                       transformer_options, chunk)
        else:
            sliced_dense_attention(self, x, shift_msa, scale_msa, gate_msa, mod_segments, rope_freqs,
                                   transformer_options, chunk)
    else:
        h = h3._mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        out = (self.attn if attention is None else attention)(h, rope_freqs=rope_freqs,
                                                              transformer_options=transformer_options)
        del h
        h3._mod_gate(x, gate_msa, out, mod_segments)
        del out
    _sliced_feed_forward(self, x, shift_mlp, scale_mlp, gate_mlp, mod_segments, chunk)
    return x


def _replaceable_block_forward(value) -> bool:
    """A block-forward object patch ours may replace: ours, or KJ Low VRAM Attention's (ComfyUI's math)."""
    function = getattr(value, "__func__", value)
    return (getattr(function, "func", None) is patched_block_forward
            or getattr(function, "__name__", "") == _KJ_BLOCK)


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
    patches = getattr(model, "object_patches", {}) or {}
    for index in range(len(blocks)):
        existing = patches.get(f"diffusion_model.blocks.{index}.forward")
        if existing is not None and not _replaceable_block_forward(existing):
            function = getattr(existing, "__func__", existing)
            logging.info("%s off: another node patches the H3 blocks (%s); left as it is", _LOG,
                         getattr(function, "__qualname__", None) or type(function).__name__)
            return False
    state = {}
    forward = functools.partial(patched_block_forward, chunk=max(1, int(chunk)), state=state)
    for index, block in enumerate(blocks):
        model.add_object_patch(f"diffusion_model.blocks.{index}.forward", types.MethodType(forward, block))
    model.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_PREPARE_STATE, "luna_memory", record_free)
    model.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "luna_memory",
                                functools.partial(_reset_run_state, state))
    return True
