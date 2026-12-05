# Example workflows

Four generation examples, a scene-queue example and a complete ShotList film workflow. For the generation examples, pick your model files once and queue.
ComfyUI lists them under Templates › Custom Nodes › Luna-MinimaxH3.

| Workflow | What it makes | Time, RTX 4090 |
|---|---|---|
| `Luna-H3-ImageSampler - Text to Image.json` | A woman at a window by the sea, 5472x3072 (16 MP) | 34 s |
| `Luna-H3-ImageStudy - Text to Image.json` | The same words, the painting by KSampler | 27 s |
| `Luna-H3-Sampler - Image to Video.json` | That picture comes alive: 12 s, 1920x1088, native sound or your song | 489 s |
| `Luna-H3-Sampler - Reference to Video.json` | The same woman in another scene: 12 s, 1920x1088, native sound or your song | 466 s |

- Times are whole runs with 64 GB RAM: the pictures on 2026-11-30, the first including loading the models; the videos on
  2026-12-05, Audio OFF.
- Each workflow has a note with the file for every loader. A red loader only means the file sits under another name or folder.
  The video ones' note also lists every node pack with its link and install, the sound switch, the Sampler and its recipes, and
  which system prompt writes the words for which video.
- The picture is `assets/luna_h3_example_woman.jpg`, painted by Text to Image. Load Image and Luna-ImageLoader read ComfyUI's `input` folder
  only, so at start the pack copies the picture there if it is not there yet. A file already there is never replaced.
- Nodes used in the pictures: ComfyUI core and this pack. The videos also use
  [Luna-Media-Tools](https://github.com/lunaaispace-eng/Luna-Media-Tools) (Luna-ImageLoader, Luna-StatusSwitch, Luna-SaveVideo),
  [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) (Chunk Feed Forward, Low VRAM Attention),
  [ComfyUI-Easy-Use](https://github.com/yolain/ComfyUI-Easy-Use) (easy positive),
  [ComfyUI-Pixaroma](https://gitlab.com/pixaroma/ComfyUI-Pixaroma) (Load Audio Pixaroma) and
  [ComfyUI_LayerStyle](https://github.com/chflame163/ComfyUI_LayerStyle) (Purge VRAM).
- This pack and Luna-Media-Tools are not in ComfyUI Manager: `git clone` each inside `ComfyUI/custom_nodes`, then restart
  ComfyUI. The other four install from the Manager.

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

Both are the same graph; only the model and the conditioning node differ. [Reference to Video](sampler-reference-to-video.jpg) ·
[Image to Video](sampler-image-to-video.jpg)

```
UNETLoader -> ModelAttentionBackend -> MiniMaxLowVRAMAttention -> MiniMaxChunkFeedForward -> BlockSparseAttention -> model
Luna-ImageLoader -> ref_image_0..2 (Reference) / first_frame (Image)
Luna-H3-Canvas -> width, height, length
CLIPLoader + easy positive -> MiniMaxH3ReferenceToVideo / MiniMaxH3ImageToVideo
   positive -> Purge VRAM -> positive, and -> ConditioningZeroOut -> negative
   latent -> song lock (Audio ON) -> latent_image
KSamplerSelect x2 -> sampler_low, sampler_high
model, positive, negative, latent_image, samplers -> Luna-H3-Sampler -> latent
latent -> VAEDecode (video VAE) + VAEDecodeAudio (audio VAE) -> Luna-SaveVideo
```

- Reference to Video: the `ref2va` model; the picture is who she is, `<Picture 1>` in the prompt, and the scene is new.
  Image to Video: the `fl2va` model; the picture is the first frame.
- Luna-H3-Canvas sets the size and the length: 1920x1088, 12 s, 294 frames at 24 fps.
- The conditioning node builds the latent at the final size; the sampler makes the small pass itself.
- **Purge VRAM**, before the Sampler, unloads the 32B text encoder, so sampling gets the VRAM.
- `negative` is `ConditioningZeroOut` of the positive: with CFG 1 it is not used, but the input needs one.
- Two `KSamplerSelect` nodes, so each pass can take its own sampler (for example `er_sde`, or a Detail Daemon sampler).
- The sampler settings are the recipe **DMAD Quality** from the ⚙ menu: DMAD 8-step in pass 1 and DMAD 4-step in pass 2,
  both at 1.0; `lcm` then `er_sde`, `simple`, 12 steps, transition 8, `handover_sigma` 0.923077, shift 12 / 2.
- `lowres_scale` is 0.7 at 1920x1088, with the 2D upscaler; at 1344x768 set it to 0.5 and pick the 3D upscaler.
- **Audio** is the one toggle. OFF: H3 makes the sound. ON: the song in Load Audio Pixaroma is locked as the soundtrack,
  from **START AT** for the Canvas `seconds`, and the video is saved with the song file itself. Reference to Video also
  gives the song to H3 as `ref_audio_0`, `<Audio 1>` in the prompt. Two Luna-StatusSwitch nodes mute the song nodes and
  bypass the song lock when it is OFF.
- Every setting: [Luna-H3-Sampler in the README](../README.md#luna-h3-sampler).

## Models

| File | Folder | Where | Used by |
|---|---|---|---|
| `minimax_h3_image_pruned_int8_convrot` | `diffusion_models` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | Text to Image |
| `qwen3vl_32b_minimax_h3_int8_convrot` | `text_encoders` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | Text to Image |
| `minimax_h3_image_vae_fp16` | `vae` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image) | Text to Image |
| `minimax_h3_fl2va_pruned_int8_convrot` | `diffusion_models` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | Image to Video |
| `minimax_h3_ref2va_pruned_int8_convrot` | `diffusion_models` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | Reference to Video |
| `qwen3vl_32b_minimax_h3_int8_convrot` | `text_encoders` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | both videos |
| `minimax_h3_video_vae_int8_convrot` | `vae` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | both videos |
| `minimax_h3_audio_vae_fp32` | `vae` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) | both videos |
| `minimax_h3_DMAD_8step_full_lora_avg_rank_58_bf16` (pass 1) | `loras` | [Kijai/MiniMax-H3-experimental](https://huggingface.co/Kijai/MiniMax-H3-experimental) | both videos |
| `minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16` (pass 2) | `loras` | [Kijai/MiniMax-H3-experimental](https://huggingface.co/Kijai/MiniMax-H3-experimental) | both videos |
| `minimax_h3_latent_upscaler_3d_conv_v1_bf16` | `latent_upscale_models` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | the pictures; the videos at 1 MP (`lowres_scale` 0.5) |
| `minimax_h3_latent_upscaler_2d_conv_v1_fp16` | `latent_upscale_models` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) | both videos, as set (2 MP, `lowres_scale` 0.7) |

## Credits

- **MiniMax**: the H3 and H3 Image models. **ZhengmingYu**: the [DMAD](https://huggingface.co/ZhengmingYu/DMAD) speed LoRAs.
- **Kijai** ([github.com/kijai](https://github.com/kijai)): the DMAD LoRAs used here, and KJNodes.
- **LBH-123-AI**: the H3 latent upscaler model and code
  ([Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)).
- **Alex240z**: the ideas of shifting H3 Image's own grid and of `calm` ([H3-ImageSigmaFix](https://github.com/Alex240z/H3-ImageSigmaFix)).
- These workflows contain settings, not code, from those projects.
