# Example workflows

Four generation examples, a scene-queue example and a complete ShotList film workflow. For the generation examples, pick your model files once and queue.
ComfyUI lists them under Templates › Custom Nodes › Luna-MinimaxH3.

| Workflow | What it makes | Time, RTX 4090 |
|---|---|---|
| `Luna-H3-ImageSampler - Text to Image.json` | A woman at a window by the sea, 5472x3072 (16 MP) | 34 s |
| `Luna-H3-ImageStudy - Text to Image.json` | The same words, the painting by KSampler | 27 s |
| `Luna-H3-Sampler - Image to Video.json` | That picture comes alive: 5 s, 1344x768, with sound | 87 s |
| `Luna-H3-Sampler - Reference to Video.json` | The same woman in another scene: 5 s, 1344x768, with sound | 78 s |

- Times are whole runs on 2026-11-30, with 64 GB RAM; the first includes loading the models.
- Each workflow has a note with the file for every loader. A red loader only means the file sits under another name or folder.
- The picture is `assets/luna_h3_example_woman.jpg`, painted by Text to Image. Load Image reads ComfyUI's `input` folder only, so
  at start the pack copies the picture there if it is not there yet. A file already there is never replaced.
- Nodes used: ComfyUI core, this pack, and `MiniMaxChunkFeedForward` of
  [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) in the video ones (memory saving; without it, connect
  `Load Diffusion Model` straight to `model`).

## Queue one scene or the whole script

Open the [ShotList queue example](Luna-H3-ShotList%20-%20Queue%20one%20scene%20or%20whole%20script.json). It uses the real Luna-MetaBatch and Luna-SaveVideo from Luna-Media-Tools and solid colours so it can run on CPU without model files.

The example opens on row 2 (scene B). Keep batch count at 1. Set **make** to **This scene** and click **Run** for one green 136-frame clip. Set it to **Whole script** and click **Run** for one 401-frame film in red, green and blue. Look in the ComfyUI output folder for the `ShotList_scene` or `ShotList_film` MP4. [Canvas screenshot](shotlist-queue.jpg) · [Wiring and scene contract](../docs/shotlist-scene-row.md#queue-one-scene-or-the-whole-script)

## Review takes and finish a film

The [complete H3 workflow](Luna-H3-ShotList%20-%20Review%20and%20finish%20film.json) pairs the included portrait with three ShotList rows and Long Video 2 sampling settings. Queue a scene, review and select takes, then assemble the selected picture and sound in one MP4. [Setup, wiring and canvas image](../docs/shotlist-review/README.md)

## Text to Image

```
UNETLoader -> model ┐
CLIPLoader -> Luna-H3-ImageConditioning -> positive, latent ┘-> Luna-H3-ImageSampler -> latent
latent -> VAEDecode (H3 Image VAE) -> SaveImage
```

- Text only; euler and shift 1.75 on both passes, `h3 grid`, handover stage 2, study 8 MP, `calm` 0.
- Moles, grain or an older face: first take the skin and texture words out of the prompt; H3 Image paints every word. Then `calm` (▸ advanced)
  0.5, on the same seed: it cleans the skin and takes detail from the rest.
- Every field: [docs/Luna-H3-Image.md](../docs/Luna-H3-Image.md).

## Text to Image with KSampler

```
UNETLoader -> model ┐
CLIPLoader -> Luna-H3-ImageConditioning -> positive, latent ┘-> Luna-H3-ImageStudy -> model, positive, latent -> KSampler
KSampler -> VAEDecode (H3 Image VAE) -> SaveImage
```

- euler and shift 1.75 for the study; `euler_ancestral`, `simple`, 6 steps, cfg 1, denoise 1 on KSampler. `calm` goes with the
  model to KSampler.
- Low VRAM Attention and Model Sparse Attention are in the graph, switched off; the note beside them says when to use them.

## Image to Video and Reference to Video

```
UNETLoader -> MiniMaxChunkFeedForward -> model ┐
CLIPLoader -> MiniMaxH3ReferenceToVideo / ImageToVideo -> positive, latent_image ┤
                 └-> ConditioningZeroOut -> negative ┤
VAELoader (video) -> vae ┤
KSamplerSelect x2 -> sampler_low, sampler_high ┘-> Luna-H3-Sampler -> latent
latent -> VAEDecode (video VAE) + VAEDecodeAudio (audio VAE) -> CreateVideo -> SaveVideo
```

- The conditioning node builds the latent at the final size; the sampler makes the small pass itself.
- `negative` is `ConditioningZeroOut` of the positive: with CFG 1 it is not used, but the input needs one.
- Two `KSamplerSelect` nodes, so each pass can take its own sampler (for example `er_sde`, or a Detail Daemon sampler).
- The sampler settings are the recipe **Natural skin** from the ⚙ menu: DMAD 8-step in pass 1 and DMAD 4-step in pass 2, both
  at 1.0; `lcm` then `er_sde`, `simple`, 6 steps, transition 4, `handover_sigma` 0.923077, shift 12 / 2.
- `lowres_scale` is 0.5 at 1344x768; at 1920x1088 set it to 0.7. 124 frames are 5 s at 24 fps.
- Every setting: [Luna-H3-Sampler in the README](../README.md#luna-h3-sampler).

## Models

| File | Folder | Where | Used by |
|---|---|---|---|
| `minimax_h3_image_pruned_int8_convrot` | `diffusion_models` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | Text to Image |
| `qwen3vl_32b_minimax_h3_int8_convrot` | `text_encoders` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | Text to Image |
| `minimax_h3_image_vae_fp16` | `vae` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | Text to Image |
| `minimax_h3_fl2va_pruned_int8_convrot` | `diffusion_models` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | Image to Video |
| `minimax_h3_ref2va_pruned_int8_convrot` | `diffusion_models` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | Reference to Video |
| `qwen3vl_32b_minimax_h3_nvfp4_awq` | `text_encoders` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | both videos |
| `minimax_h3_video_vae_int8_convrot` | `vae` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | both videos |
| `minimax_h3_audio_vae_fp32` | `vae` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | both videos |
| `minimax_h3_DMAD_8step_full_lora_avg_rank_58_bf16` (pass 1) | `loras` | [Kijai/MiniMax-H3-experimental](https://huggingface.co/Kijai/MiniMax-H3-experimental) | both videos |
| `minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16` (pass 2) | `loras` | [Kijai/MiniMax-H3-experimental](https://huggingface.co/Kijai/MiniMax-H3-experimental) | both videos |
| `minimax_h3_latent_upscaler_3d_conv_v1_bf16` | `latent_upscale_models` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | all three; in the videos `none` works too |

## Credits

- **MiniMax**: the H3 and H3 Image models. **ZhengmingYu**: the [DMAD](https://huggingface.co/ZhengmingYu/DMAD) speed LoRAs.
- **Kijai** ([github.com/kijai](https://github.com/kijai)): the DMAD LoRAs used here, and KJNodes.
- **LBH-123-AI**: the H3 latent upscaler model and code
  ([Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)).
- **Alex240z**: the ideas of shifting H3 Image's own grid and of `calm` ([H3-ImageSigmaFix](https://github.com/Alex240z/H3-ImageSigmaFix)).
- These workflows contain settings, not code, from those projects.
