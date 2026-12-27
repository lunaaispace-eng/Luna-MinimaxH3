# Third-party notices

- Luna-MinimaxH3 is licensed under GPL-3.0 (see `LICENSE`).
- This file lists code adapted from other projects, with its source, licence and where it lives here.

| Source | Licence | Adapted into | What |
|---|---|---|---|
| [WillWu111/H3-Causal-Upsampler](https://github.com/WillWu111/H3-Causal-Upsampler), `h3_causal/model.py` | MIT, Copyright (c) 2026 WillWu111 and LBH-123-AI | `luna_upscaler_2d.py`, `CausalResizer` | Temporal history and fixed 2× processing, notice below |
| ComfyUI-MiniMaxH3-Context-Loop (ethanfel), `chain_nodes.py` MiniMaxH3ChainLoopEnd; its recursion adapted from Ethanfel's SxCP loop nodes | GPL-3.0, Copyright (C) 2026 NikoDemon80 | `h3_loop.py`: `_explore_dependencies`, `_collect_contained`, `find_body` / `expand_body` (from `_recurse`), `release_between_scenes` (shape of `_release_loop_boundary_resources`) | Loop body detection, GraphBuilder clone for the next scene, memory release between scenes |
| ComfyUI core (comfy_extras/nodes_minimax_h3.py: MiniMaxH3AddGuide, MiniMaxH3ImageToVideo, MiniMaxH3ReferenceToVideo) | GPL-3.0 | `h3_loop_guide.py`: `make_keyframe`, `valid_clip_length`, `_resize`, `vlm_items` / `insert_guide_items` | The keyframe-row construction of Add Guide, the FL2VA keyframe-image pairing, and core's 2 fps video item layout for the VLM |
| ComfyUI core (comfy_extras/nodes_sparse_attention.py: `h3_sparse_attention`, its non-VSA path; comfy/ldm/minimax/model.py: `DiTBlock.forward`) at `e99239bf3` (2026-12-05); model.py: `Attention.forward` at v0.49.1 | GPL-3.0 | `luna_memory.py` (Luna-H3-Sampler `memory_saving`): `streamed_sparse_attention`, `patched_block_forward`, `dense_attention`, `sliced_dense_attention` | The H3 block's steps and its attention through sol-attn's chunked producer, with the same key, sinks and slices; here each slice's input is built from the block's input rows, a dense call drops its input once Q, K and V exist, and what runs out of GPU memory goes on in slices |
| ComfyUI-Pixaroma (c) 2026 pixaroma, `LoadImageMini` state and resize helpers (`nodes/_resize_helpers.py`), `node_panel.mjs`, and Load Audio / Load Video (frame-rate handling, audio silence/loop choice) | MIT | Luna-H3-AssetLoader, Luna-H3-ReferenceLoader and their media code: the per-image state schema, the resize model, the settings panel idea, the audio loading rules; the rest is this pack's own. Luna-H3-Sampler's recipe menu: the panel's placement (pinned to the node's right edge, following pan and zoom, closed by ⚙, ✕, Done or Escape), by way of Luna-LLM-Tools `web/llm_prompt_panel.mjs` | `asset_images.py`, `asset_loader.py`, `media_io.py`, `web/luna_asset_loader.js`, `web/luna_sampler.js` |
| LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler, `nodes/minimax_h3_latent_upscaler_3d.py` (retrieved 2026-10-28) | MIT, Copyright (c) 2026 LBH-123-AI | `luna_upscaler.py` (Luna-H3-Sampler): `AttnBlock3D`, `ResBlockEmb3D`, `TemporalConv`, `LatentResizer3D`, normalization helpers, H3 latent statistics | The H3 latent upscaler network; full notice below |
| LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler, `nodes/minimax_h3_latent_upscaler_2d.py` (commit `87d8822`, retrieved 2026-11-30) | MIT, Copyright (c) 2026 LBH-123-AI | `luna_upscaler_2d.py` (Luna-H3-Sampler, Luna-H3-ImageSampler, Luna-H3-ImageStudy): the network of 2D Conv v1 (`FourierScaleEmbedding2D`, `ResBlockEmb`, `TemporalConv`, `LatentResizer`, `VideoLatentResizer`) and its time context for pieces of a clip | The 2D H3 latent upscaler network; full notice below |
| ComfyUI-KJNodes (kijai), `nodes/minimax_nodes.py` MiniMaxH3PromptWeight, mode "text with empty image" | GPL-3.0 | `h3_image_conditioning.py` (Luna-H3-ImageConditioning): `black_rows`, `with_rows` | The black picture's rows in front of the prompt's on a range of the schedule |
| ComfyUI-H3-Motion-Context (NikoDemon80), `nodes.py` `_masked`, `sound_release`, at `81f782e` (0.8.0, read 2026-12-01) | GPL-3.0 | `h3_chain.py`: Luna-H3-ChainContinue, the audio mask at the end of the lock | Letting the held sound go over its last steps, the mask rising from 0 towards 1; own code |
| TrentNodes (Trent), `nodes/h3_video_chain.py`, `nodes/h3_chain_batch.py` (H3ChainStep), `nodes/h3_keystone_graft.py`, at `3d80a9d` (2026-10-31) | MIT, Copyright (c) 2025 Trent | `h3_chain.py`: Luna-H3-Chain, -ChainContinue, -ChainRemember, -ChainJoin | The clip loop on a VHS Meta Batch Manager, the saved tails, the copied and locked head, the clip-1 frame graft, the join; full notice below |

## Licence of the shared frontend kit

- `web/luna_theme.mjs`, `web/luna_help.mjs` and `web/luna_collapse.mjs` (and `web/luna_pack_theme.js`, which uses them) are
  Apache-2.0, Copyright 2026 Luna AI Space.
- They stay Apache-2.0 inside this GPL-3.0 pack; Apache-2.0 code may be combined into a GPL-3.0 work.
- Copy them into another pack under Apache-2.0.

## What each licence asks

- GPL-3.0 (Context Loop, ComfyUI core, KJNodes, Motion Context): the combined work is GPL-3.0 and its source stays available.
- MIT (Pixaroma): keep the copyright notice and permission notice. The headers of `asset_images.py`,
  `asset_loader.py` and `media_io.py` say what was taken and what is this pack's own.
- MIT (LBH-123-AI, Trent): keep the copyright notice and permission notice, given in full below.
- No DaSiWa code is in this pack.

## MiniMax H3 latent upscaler (LBH-123-AI and WillWu111, MIT)

- Source: the network classes (`AttnBlock3D`, `ResBlockEmb3D`, `TemporalConv`, `LatentResizer3D`), normalization helpers
  and H3 latent statistics in `luna_upscaler.py` are adapted from
  [LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler),
  [`nodes/minimax_h3_latent_upscaler_3d.py`](https://raw.githubusercontent.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler/main/nodes/minimax_h3_latent_upscaler_3d.py),
  retrieved 2026-10-28. [Upstream licence](https://raw.githubusercontent.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler/main/LICENSE).
- Adaptations:
  - preserve temporal length in scale-only calls;
  - ComfyUI folder discovery, safe CPU checkpoint loading and architecture inference;
  - cache on CPU;
  - exact target size, original dtype/device restoration, and unconditional offload/cleanup after inference.
- The 2D network in `luna_upscaler_2d.py` is adapted from
  [`nodes/minimax_h3_latent_upscaler_2d.py`](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler/blob/87d8822/nodes/minimax_h3_latent_upscaler_2d.py),
  commit `87d8822`, retrieved 2026-11-30. Adaptations: only the layers 2D Conv v1 has; another layout is refused; one pass
  when the clip fits one window; no output differs from the source (bit-identical on the real weights, CPU, 2026-11-30).
- Model weights are not bundled or relicensed by this notice.
- The upstream LICENSE has a literal `/n/n` between paragraphs; it is rendered below as a blank line.

MIT License

Copyright (c) 2026 WillWu111 (H3 Causal Upsampler)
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

## Scene chain (TrentNodes, MIT)

- Source: `h3_chain.py` adapts the clip loop of TrentNodes' Video Chain, Continue From Last Clip, Remember Clip Ending and
  Join Clips (`nodes/h3_video_chain.py`), its H3 Chain Step (`nodes/h3_chain_batch.py`) and H3 Keystone Graft
  (`nodes/h3_keystone_graft.py`), at TrentNodes `3d80a9d`.
- Adaptations:
  - overlap 22 with the song locked;
  - a mask already on the latent is kept;
  - the pass 1 tail for Luna-H3-Sampler's `low_res_head`;
  - one Remember for both sampler outputs;
  - `shot`, `overlap`, `frames` and `seconds` outputs.

MIT License

Copyright (c) 2025 Trent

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
