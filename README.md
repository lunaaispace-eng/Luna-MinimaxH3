# Luna-MinimaxH3

The nodes for **MiniMax H3** and **MiniMax H3 Image** in ComfyUI, twenty-one in one pack:
- the canvas and AV-latent nodes H3 needs and does not ship;
- one loader for every H3 reference (and a lighter loader for pictures and a song);
- a shot list that plans scenes over one song;
- a scene loop that renders a whole music video in one queue with guide keyframes;
- a two-resolution sampler (low-resolution pass, lift, full-resolution pass) in one node;
- three buttons for it: the full render, a quick draft, or the final of a draft;
- a clip chain where every clip continues the one before over 22 to 192 locked frames;
- a two-canvas sampler for H3 Image: a small study, a lift, the painting at full size.

## Guides

| Nodes | Guide |
|---|---|
| **Luna-H3-ImageSampler** and **Luna-H3-ImageStudy** (pictures) | **[docs/Luna-H3-Image.md](docs/Luna-H3-Image.md)**: files, wiring, the values to set, every field |
| **Luna-H3-Sampler** (video) | [Set it up, step by step](#set-it-up-step-by-step) |
| Working examples | [example_workflows](example_workflows/README.md): text to image (two), image to video, reference to video |

## Every node

- has its display name as its id;
- sits in the category `Luna-MinimaxH3`;
- has an (i) help button and a chevron that folds the settings away.

## Install

- Clone into `ComfyUI/custom_nodes/` (`git clone https://github.com/lunaaispace-eng/Luna-MinimaxH3`), then restart ComfyUI.
- Dependencies are in `requirements.txt`: Pillow, numpy. PyAV, OpenCV and einops come with ComfyUI.
- The loop's scene builder also uses the Beta 2.0 workflow nodes (comfyui-vrgamedevgirl); the other nodes need nothing else.

## Node tree

- **Luna-H3-Canvas**: H3 resolution, frame count (`frames`) and fps from ratio and seconds; an optional `image` sets the aspect.
  Its `preset` list (0.2 to 2.2 MP) holds every H3 video size the loaders and Luna-ImageResolution name.
  Frame count: whole frames at 24 fps, rounded up onto 17k+5 (5.0 s is 124); past 362 frames `info` warns and nothing is cut.
  Every Luna node that makes an H3 frame count uses this one rule.
- **Luna-H3-ConcatAVLatent**: Merges a video and an audio latent into H3's AV latent.
- **Luna-H3-ReferenceLoader**: Every H3 reference in one node: 9 images, 3 clips, 3 audio.
- **Luna-H3-AssetLoader**: Up to 9 ordered reference images, clips and a song; outputs include `video`, `frames` and `start_picture` (the card a chain clip opens on), and it runs empty. Each card shows its @ name (@image2, @video1, @audio1: the card number) and the tag H3 receives; `asset_brief` ends its references with the @ names line (`@image2 = <Picture 1>`), and `refs` carries the map.
  - Size › H3 video on a picture card: the picture filled and cropped to an exact H3 video size, such as
    `16:9 2 MP (1920x1088)`, never stretched. For opening and ending frames and locations; a character sheet stays on Off.
  - `frames`: the shot length rounded up onto the Target's grid (H3 17k+5, LTX 8k+1); past 362 frames on H3 the brief warns and
    nothing is cut. `fps` (after `image_9`): the rate of the clip on `video`. All nine `image_N` outputs are always there.
  - Overlap: one row on the node (22, 39, 90, 141, 192 frames), with or without a song; it moves the song, the vocal stem and
    the clip cards set to By shot number along a chain. Old workflows take sound card 1's overlap.
  - Sound card 1 can carry a vocal stem, cut to the song's window: `vocals` (last output) for H3's lip-sync lock; `audio` stays
    the full mix.
  - `refs` also carries `roles`, the keyframe pictures (`keyframes`) and `vocals`.
- **Luna-H3-RefsOut**: Unpacks the loader refs into every H3 reference socket; per-category on/off switches, a rebuilt `asset_brief` with the @ names line recounted for the switches, and the song as `audio`. `refs` (last output): the bundle as this node delivers it, filtered by the switches, for a writer's `refs`; the loaders' warnings stay in its brief.
- **Luna-H3-ShotList**: Plan scenes of different lengths with fresh starts or carried frames. Legacy scripts keep their single-scene controls. In the [review workflow](docs/shotlist-review/README.md), audition and select takes, resume an interrupted film, or use Join only to finish the selected picture and sound. Lengths round up to the H3 grid; use visible frames to set the exact edit.
- **Luna-H3-LoopStart**: Starts a scene loop from a JSON scene list.
- **Luna-H3-LoopScene**: The current scene's settings, audio window, seeds and refs. `seconds` (last output): render frames /
  24. A scene past 362 render frames runs with a warning; a scene overlap off the list snaps; 22, or 0 on a carried scene,
  stops the run.
- **Luna-H3-LoopProfile**: Model, LoRAs, steps and shifts for the scene's profile.
- **Luna-H3-GuideApply**: Adds the scene's guide keyframes to the positive conditioning.
- **Luna-H3-GuideClip**: A CLIP that also shows the guide frames, or a chain clip's start picture (`image`), to the VLM.
- **Luna-H3-LoopEnd**: Saves the scene's frames, audio and latent; runs the next scene. Its `fps` must be 24 (its trims are at
  24 fps); any other value stops the run.
- **Luna-H3-Sampler**: Two-resolution H3 audio+video sampling in one node (see below).
- **Luna-H3-Render**: Three buttons for Luna-H3-Sampler that start the run: Full render, Draft (a small finished video with
  sound, saved), Finalize (the full-size final of a draft). See [Draft first, then finalize](#draft-first-then-finalize).
- **Luna-H3-ImageConditioning**: The prompt and canvas for MiniMax H3 Image. `mode` switches Text only, T2I and Edit with
  every wire left in place. Text only is the prompt alone. T2I puts a black picture in front of the prompt by itself (`start`
  0.25 to `end` 1: steps 3 to 6; the two fields show only in T2I). Edit uses the wired pictures and VAE on every step.
  `width` and `height` from Luna-ImageResolution.
- **Luna-H3-ImageSampler**: MiniMax H3 Image on two canvases. A small study (`study_mp`, 8 MP) decides light, layout and the
  person, the learned H3 latent upscaler lifts it, and the painting finishes it at full size. `handover` is the stage where one
  becomes the other; `off` paints one canvas. Each pass has its sampler, shift and noise; the readout shows every stroke. `calm`
  (off by default) is for moles and specks: strokes 4 to 6 are told a noisier level; it takes detail from the rest, so look at
  **[the words first](docs/Luna-H3-Image.md#5-what-to-change-when)**: H3 Image paints every one. `study only` finishes the small picture. The
  study has the same size for every final size of a shape. A fresh node opens on the settings we kept.
  **[Guide: how to set it](docs/Luna-H3-Image.md#2-luna-h3-imagesampler-step-by-step)**
- **Luna-H3-ImageStudy**: The same study and lift for any sampler. Wire its model, positive and latent into KSampler (6 steps,
  cfg 1, simple, denoise 1) and KSampler paints the remaining strokes, with this node's shift and `calm`; SamplerCustomAdvanced
  can also take its sigmas.
  **[Guide: how to set it](docs/Luna-H3-Image.md#3-luna-h3-imagestudy-step-by-step)**
- Both need a `minimax_h3_latent_upscaler_3d` or `_2d` file in `models/latent_upscale_models`. The shift of H3 Image's own grid
  and `calm` follow ideas of Alex240z's [H3-ImageSigmaFix](https://github.com/Alex240z/H3-ImageSigmaFix).
- **Luna-H3-Chain**: A long video from many clips in one queue, with a song or without one, on a Luna-MetaBatch
  (Luna-Media-Tools). `prompts` holds one prompt per clip; the line of dashes before it says how the clip starts: `---` carries
  on, `--- fresh` is a new scene with a cut, `--- picture 2` carries on into picture card 2 of Luna-H3-AssetLoader,
  `--- fresh, picture 2` cuts to it. `carry_on` goes on after a stop: the clips on disk are not made again, and the file holds
  the whole video.
- **Luna-H3-ChainContinue**: Puts the end of the clip before at the start of this clip's latent, locked to its very end. H3's own
  sound is locked too and let go over the last half second. `first_image` (Luna-H3-AssetLoader `start_picture`) is the clip's
  start picture: on frame 0 of a fresh clip, right after the lock on a clip that carries on; `positive` goes through the node for
  it, and the references in it stay.
- **Luna-H3-ChainRemember**: Saves the end of this clip, full size and pass 1, for the next clip, and the whole clip for
  `carry_on`. Decode from its `latent`.
- **Luna-H3-ChainJoin**: Cuts the shared frames, 17 frames inside the lock, where both clips have the same picture, and gathers
  the sound into one video. `clip_audio` is each clip's own sound, for a Luna-SaveVideo that shows every clip when it is done.
  Interpolated frames are taken.
- The chain nodes take an `overlap` of 22, 39, 90, 141 or 192 frames; another value snaps to the nearest with a console
  warning, one that snaps to 0 stops the run, and 22 needs `song_locked`.

## Replaces

- Luna-MinimaxH3 replaces ComfyUI-LunaMiniMaxH3 and the H3 nodes of ComfyUI-SaveSimple (Luna Asset Loader, Luna H3 Reference
  Loader, Luna H3 Refs Out, Luna Shot List).
- Node ids changed with the rename: in workflows saved with the old nodes, swap those nodes for the new ones.
- Remove the old folders from `custom_nodes` when you install this pack.
- It also replaces the separate Luna-H3-Sampler pack. That node keeps its id `Luna-H3-Sampler`, so saved workflows load
  unchanged.
- Remove the `Luna-H3-Sampler` folder from `custom_nodes`: two packs with the same node id collide.

## Luna-H3-Sampler

- One node for MiniMax H3 audio+video: a low-resolution pass, a lift of the video to full size, and a full-resolution pass.
- Each pass has its own LoRA, shift, sampler and CFG.
- The audio runs as one trajectory through both passes.
- Protected regions (a video prefix with mask 0, a locked song) come out exactly as they went in, so scenes can be chained.
- Own code, written from the SelfLift paper (arXiv:2609.02036).
- The learned latent upscaler is optional (`upscaler_model: none` lifts with nearest). Luna checks the weights in
  `models/latent_upscale_models` and `models/upscale_models`. You can rename the files.
- LBH 3D supports 2× and other scales. LBH 2D has a sharpness control and is a good choice at 0.7 (about 1.43×).
- [H3 Causal](https://huggingface.co/yunfengWu/H3_Causal_Upsampler) needs **exactly 2×** on both axes.
  Use `lowres_scale` 0.5 on a compatible grid, for example 672×384 to 1344×768. Check the actual pass sizes
  after rounding. Luna processes five latent frames at a time and clears the history for every new lift.
  The published checkpoint shares LBH 2D's layout. Luna identifies it by its first temporal filter.

### Set it up, step by step

**1. What you need**
- ComfyUI 0.43 nightly (2026-10-28) or newer: MiniMax H3 is in ComfyUI core from then on.
- This node pack, [Luna-MinimaxH3](https://github.com/lunaaispace-eng/Luna-MinimaxH3): in ComfyUI's `custom_nodes` folder run
  `git clone https://github.com/lunaaispace-eng/Luna-MinimaxH3`, then restart ComfyUI. The Sampler needs no other node pack.
- The model files, in these `ComfyUI/models` folders:

| File | Folder | Where |
|---|---|---|
| `minimax_h3_ref2va_pruned_int8_convrot` (or a fine-tune) | `diffusion_models` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/diffusion_models) |
| `qwen3vl_32b_minimax_h3_int8_convrot` | `text_encoders` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/text_encoders) |
| `minimax_h3_video_vae_int8_convrot` | `vae` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) |
| `minimax_h3_audio_vae_fp32` | `vae` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) |
| A speed LoRA pair (see step 4) | `loras` | DMAD: [ZhengmingYu/DMAD](https://huggingface.co/ZhengmingYu/DMAD); Pika Turbo: [Pika-Labs/Pika-H3-Flex-Turbo-LoRA](https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA); Pika: [Pika-Labs/Pika-H3-Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex); lightx: [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) |
| `minimax_h3_latent_upscaler_3d_conv_v1_fp16`, optional (the same file as `..._3d_fp16` below) | `latent_upscale_models` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/tree/main/minimax_h3_latent_upscaler_3d_conv_v1) |
| `minimax_h3_latent_upscaler_2d_conv_v1_fp16`, optional, for a `lowres_scale` other than 0.5 | `latent_upscale_models` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/tree/main/minimax_h3_latent_upscaler_2d_conv_v1) |

**2. Start from an example**
- In ComfyUI open Templates › Custom Nodes › Luna-MinimaxH3 › `Luna-H3-Sampler - Reference to Video`.
- In each loader pick your files from step 1. A red node means a file or a node is missing.

**3. Or wire it yourself** (the same graph, ComfyUI core nodes only)
1. `Load Diffusion Model` (UNETLoader): the H3 model.
2. `Load CLIP` (CLIPLoader), type `minimax`: the text encoder.
3. Two `Load VAE`: the video VAE and the audio VAE.
4. The H3 conditioning node, for example `MiniMaxH3ReferenceToVideo`: prompt, `width`, `height`, `length`, reference
   pictures. Its `positive` and `latent` go to the Sampler. Size and length are the final video's.
5. `ConditioningZeroOut` on that `positive` gives the `negative` (CFG 1 with a speed LoRA).
6. Two `KSamplerSelect` nodes, one into `sampler_low`, one into `sampler_high`. The ⚙ menu sets their sampler names.
7. **Luna-H3-Sampler**: `model`, `positive`, `negative`, `vae` (the video VAE), `latent_image` (from the H3 node, never an
   Empty Latent Image: it must be H3's audio+video latent).
8. Its `latent` output into `VAE Decode` (video VAE) for the frames and `VAE Decode Audio` (audio VAE) for the sound, both
   into `Create Video` (24 fps), then `Save Video`.

**4. Set the values with the ⚙ menu**
1. Click the ⚙ on the Sampler's title bar.
2. Tab **Recipes**, pick one:
   - **Pika Turbo · 2 MP**: Pika's 8-step HD LoRA in pass 1, its 4-step in pass 2, `euler` in both. Follows the prompt closely,
     clean small faces; the sound is quieter.
   - **DMAD Quality · 2 MP**: DMAD 8-step LoRA in pass 1, DMAD 4-step in pass 2. Truer faces and shadows.
   - **Smooth · 2 MP**: the two first Pika LoRAs. Smoother motion, a little washed out.
   - A recipe whose LoRA file is not in `models/loras` shows "missing" and cannot be applied.
3. **Validate**, then **Apply**. Apply sets the LoRAs, strengths, shifts, steps, `transition`, `handover_sigma`,
   `lowres_scale` and the two KSamplerSelect sampler names.
4. The readout under the node now names the recipe. Change a widget and it says "custom (changed from …)".
- Other LoRAs: tab **Custom**. Pick the two LoRAs and the final size; the node recommends the rest; **Apply**.

**5. The settings of each recipe** (what Apply writes; set them by hand if you do not use the ⚙ menu)

| Setting | Pika Turbo | DMAD Quality | Smooth |
|---|---|---|---|
| `lora_low`, strength | Pika turbo 8-step HD ref2va, 1.0 | DMAD 8-step rank 58, 1.0 | Pika ref2va rank 55, 1.0 |
| `lora_high`, strength | Pika turbo 4-step ref2va, 1.0 | DMAD 4-step rank 39, 1.0 | Pika fl2va, 1.0 |
| sampler pass 1 / pass 2 (KSamplerSelect) | `euler` / `euler` | `lcm` / `er_sde` | `lcm` / `lcm` |
| `scheduler_low`, `scheduler_high` | `simple` | same | `linear_quadratic` |
| `shift_low`, `shift_high` | 12 | 12 | 12 |
| `audio_shift_low`, `audio_shift_high` | 3 | 2 | 3 |
| `cfg_low`, `cfg_high` | 1 | 1 | 1 |
| `total_steps` / `transition` | 12 / 8 | 12 / 8 | 8 / 5 |
| `handover_sigma` | 0.923077 | 0.923077 | 0 |
| `highres_denoise` | 1 | 1 | 1 |
| `lowres_scale` | by size, step 6 | same | same |
| `upscaler_model` | `minimax_h3_latent_upscaler_3d_fp16`, or `none` | same | same |
| `rho`, `w_min`, `w_max` | 0, 0.5, 1 | same | same |

- These values do not change with the resolution: only `lowres_scale` does (step 6).
- A LoRA made for 8 steps runs 8, one made for 4 runs 4: `total_steps` 12, `transition` 8.
- Pika Turbo is tested at 1920x1088 (2 MP), 12 s, one seed. Draft then Finalize (0.3) held more fine detail; Full render had the cleaner sound. DMAD Quality is tested on a music video.
- Smooth is tested at 1920x1088 (2 MP), 5 s, once, and at 1344x768 (1 MP) with `lowres_scale` 0.5.

**6. Size and length**
- Only `lowres_scale` changes with the size; the recipe's other settings (step 5) stay the same.

| Final size | MP | `lowres_scale` | Pass 1 | Tested |
|---|---|---|---|---|
| 1344x768 | 1.0 | 0.5 | 672x384 | yes: clean, with the Smooth settings (Pika, `lcm`, `linear_quadratic`, 8 / 5) and the upscaler |
| 1920x1088 | 2.0 | 0.7 | about 1 MP | yes: clean, all three recipes. 0.5 (pass 1 960x544): a fast draft, see below |
| 1280x720, 960x544 | 0.9, 0.5 | 0.5 | a quarter of the area | no; 0.5 as at 1 MP |
| 1536x864 | 1.3 | 0.85 | about 1 MP | no |
| 2560x1440 | 3.5 | 0.5 | about 1 MP | no |
| 3840x2176 | 8.0 | 0.35 | about 1 MP | no |

- `keep_shape` (on): where plain rounding would stretch people by more than 1 %, pass 1's size moves a little (the area by
  -10 to +20 %), for example 1536x864 at 0.5. 1344x768 at 0.5 and 1920x1088 at 0.7 do not move. The readout names pass 1's
  size and the stretch. A chain keeps the size of its `low_res_head`. A call that leaves the field out keeps the plain
  rounding.
- Up to 1 MP: `lowres_scale` 0.5. Above 1 MP: pass 1 at about 1 MP, `lowres_scale` = √(1 MP ÷ final MP) in steps of 0.05.
  The ⚙ **Custom** tab computes that second rule from the final size.
- 0.5 or 0.7 at 2 MP, measured on an RTX 4090 with the same seed (12 s, 1920x1088, DMAD 8+4, 12 / 8): 0.5 took
  7 min 8 s against 9 min 56 s (28 % faster) but held about 2.5 times less fine detail (leaf edges, hair strands, skin
  pores); nothing broken. Pass 1 decides the framing, so the two settings do not give the same shots. Use 0.5 for drafts
  and trying prompts, 0.7 for the final take. In November 0.5 at 2 MP drew letters; the December takes did not.
- What 20 s (481 frames, past H3's trained 15 s) took on an RTX 4090 24 GB with `memory_saving` on, DMAD 8+4, 12 / 8
  (14 December 2026, before `memory_saving` was made faster on 19 December):

  | Final size | `lowres_scale` | Time | Peak working memory, pass 2 |
  |---|---|---|---|
  | 1344x768 | 0.5 | 4 min 35 s | 10.6 GB |
  | 1344x768 | 0.7 | 6 min 36 s | 10.6 GB |
  | 1920x1088 | 0.5 | 14 min 27 s | 22.6 GB |
  | 1920x1088 | 0.7 | 19 min 31 s | 22.6 GB |

  Reference pictures at `max` instead of `match` cost about 4 % more time at 2 MP.
- For a 2K or 4K video: render at 1344x768 with 0.5, then upscale the video (tested: Luna-RelayVSR x2 to 2688x1536,
  178 s for the whole graph). Far faces are smaller at 1 MP, so they keep less detail than a 2 MP render.
- Memory grows with the final size and the length. `memory_saving` (on in a fresh node) lowers the GPU memory each step
  needs, so higher resolutions and longer clips fit: each H3 block feeds sol-attn slice by slice (BlockSparseAttention on `sol-attn`; `spark-attn`,
  VSA and `text_and_audio` run as ComfyUI runs them) and frees its attention input early. Everything runs full-size first; only if the GPU actually runs out of memory does sol-attn take the heads
  in groups, or a dense step, the feed-forward or the projection run in slices, for the rest of that render (the console
  says so). Same math as ComfyUI's own block. The KJNodes memory nodes (Low VRAM Attention, Chunk
  FeedForward) are not needed with it and do no harm. Keep sol-attn (BlockSparseAttention) on the model: without it the
  readout says pass 2 runs dense, which is slow and heavy at high resolution.
- The readout shows the peak GPU memory of pass 1, the lift and pass 2.
- The 3D upscaler uses ComfyUI's cuDNN memory workaround (torch 2.9-2.10 with cuDNN 9.10-9.14). Measured on an RTX 4090,
  lifting a 15 s 2 MP clip: 180 s and 13.3 GB before, 6.3 s and 3.2 GB after.
- Width and height are multiples of 32. H3 lengths are 17·k + 5 frames: 124 frames = 5 s at 24 fps.
- Close other GPU programs first.

**7. Run**
- Queue. The readout shows which steps run small and which at full size, and the hand-over sigma.

**8. If it stops with an error**

| Message | Fix |
|---|---|
| `latent_image must be an H3 audio+video latent` | Wire `latent_image` from the H3 conditioning node, not an Empty Latent Image. |
| `low_res_model must be a rectified-flow model (MiniMax H3)` | `model` is not an H3 model. Load the H3 diffusion model. |
| `transition N is not in [1, M]` | `transition` must be at least 1 and below `total_steps`. |
| A recipe shows "missing" | Put that LoRA file in `models/loras` and reopen the ⚙ menu. |
| Apply says `sampler_low is not connected` | Wire a `KSamplerSelect` into `sampler_low` and `sampler_high`. |
| A red node, "missing node type" | Update ComfyUI to a nightly with H3, install this pack, restart. |
| `audio_from_pass_1 needs a pass 1 that finishes its sound` | Wire a `sigmas_low` that ends at 0.01 or below, or turn the switch off. |
| `upscaler_model` lists only `none` | Optional: put the upscaler file in `models/latent_upscale_models` and restart. |

### Draft first, then finalize

Luna-H3-Render lets you see a take before you pay for its second pass. It is optional: without it the Sampler runs both passes.

| Button | Runs | You get |
|---|---|---|
| **Full render** | both passes | the final, as without the node |
| **Draft** | pass 1, to its end | a small video with its finished sound, saved as a draft |
| **Finalize** | pass 2, on a draft | that take at full size, with the draft's sound |

- A click starts the run. The lit button is also what ComfyUI's own Run does. Drafts follow ComfyUI's batch count.
- The line under the buttons is the draft Finalize uses: the newest, or the one you pick from the list.

**Connect it**

| From | To |
|---|---|
| Luna-H3-Render `render` | Luna-H3-Sampler `render` |
| your prompt as text | Luna-H3-Render `prompt_text` (optional) |
| Luna-H3-Render `prompt_text` | Luna-SaveVideo `prompt_text` (optional) |

- The last two keep the text file beside a final right: it gets the draft's own prompt.

**What Finalize takes from where**
- From the draft: the prompt, the pictures, the seed, the size, the length, the sound. The canvas may have changed since.
- From the canvas: the model, pass 2's LoRA, sampler, shifts and number of steps (`total_steps` minus `transition`), the
  upscaler, the VAE.
- The text encoder and the pictures are not run again; nor is an LLM node, when the save node takes its text from
  Luna-H3-Render.

**`finalize_strength`**: how much Finalize may change the draft, as denoise on a KSampler.
- 0.3 stays close to the draft; 0.5 is where pass 2 starts in the DMAD recipes: more new detail, and faces and small
  movements may move away from the draft.

**Good to know**
- Pass 1 of a draft runs a LoRA's own steps when its recipe has them (DMAD 8-step: 8), else `transition` steps.
- Drafts are files in ComfyUI's `output/luna_h3_drafts`, so they are still there after a restart. The newest 20 are kept;
  saving one more deletes the oldest.
- A 4K upscale (Luna-RelayVSR) is left out of a draft, even when it is switched on.
- With an external song, keep the same song and start between a draft and its final: the save node takes the song from your
  loader.
- For one clip. In a chain of clips (`low_res_head` connected) use Full render.
- In a Luna-H3-ShotList film it works for a scene that starts fresh: a final is a take like any other, a draft never is.
  See [Draft and Finalize in a film](docs/shotlist-scene-row.md#draft-and-finalize-in-a-film).

### Long shots in windows

For one continuous shot that is too long to render in one piece. Connect ComfyUI's **MiniMax H3 Context Windows** node to
`model`; the Sampler does the rest.

- When the clip is longer than one window, pass 1 finishes the whole picture first. It is then enlarged, and pass 2 adds the
  detail with all windows blended. With the usual early hand-over each window redraws the room for itself, and the shot
  ghosts or jumps where two windows meet.
- `context_length`, `context_overlap` and `carry_frames` on the windows node are yours. Its `sequential_steps` and `freenoise`
  do not matter: the Sampler sets them for each pass. For a prompt per window, turn `split_conds_to_windows` on.
- The sound is pass 1's own. `handover_sigma` and `highres_denoise` are not used. The line on the node still shows the
  recipe's own split; ComfyUI's console names what a windowed clip did.
- For more or less new detail use [Draft, then Finalize](#draft-first-then-finalize): `finalize_strength` 0.25 is about what a
  full render does here (shift 12, `simple`).
- Give every window the same reference picture, or crops that show the same things, and describe a prop in the same words in
  every prompt.
- A clip that fits in one window renders as it does without the node. With `sigmas_low` or `sigmas_high` connected, or on a
  clip that continues another (`low_res_head`), the passes run as wired, and the console warns that windows may ghost or jump.
- Tested on one 20 s shot at 1344x736: four windows of 158 frames that share 39, Pika Turbo 8 + 4, one seed.

### How it works

- One schedule of `total_steps`.
- Pass 1 runs the first `transition` steps on a grid of `lowres_scale` (0.5 = half size); pass 2 runs the rest at full size.
- Each pass clones the model, adds its own LoRA and video and audio sigma shift.
- Between the passes the video is lifted to full size (learned upscaler, optionally blended with the pixel route by `rho`,
  `w_min`, `w_max`; the pixel route enlarges with bicubic) and re-noised; the audio is handed over, not re-noised. When pass 1
  has finished (`sigmas_low` ends at 0.01 or below) the audio is re-noised too, unless `audio_from_pass_1` is on: then the sound
  is pass 1's own, locked in pass 2.
- The working memory pass 1 planned on the GPU is given back before the lift.
- With `memory_saving` on, every H3 block of both passes hands sol-attn its input slice by slice and frees a dense step's
  input early, with ComfyUI's own math.
- Mask-0 regions of `latent_image` are restored exactly after each pass.
- Measured on DOJO2 (12 steps, transition 9): pass 1 sets motion, face and skin; pass 2 refines detail.

### Main inputs and outputs

- `model`, `positive`, `negative`, `vae`, `latent_image` (H3 AV latent at final size; mask 0 keeps a region, an audio
  mask of 0 locks the song).
- Per pass: `lora_*`, `strength_*`, `shift_*`, `audio_shift_*`, `sampler_*`, `cfg_*`, `scheduler_*` (`low` = pass 1,
  `high` = pass 2). Samplers come in as `SAMPLER` sockets, so each pass can use any sampler. Pass 1 takes its first
  `transition` steps from a schedule built with `scheduler_low`, pass 2 the rest from one built with `scheduler_high`.
  A workflow saved with the older single `scheduler` opens with that scheduler in both.
- Shared: `total_steps`, `transition`, `highres_denoise`, `noise_seed`, `lowres_scale`, `upscaler_model`, `rho`, `w_min`,
  `w_max`.
- Optional: `low_res_head` (previous scene's `low_res_latent`), `sigmas_low`, `sigmas_high`, `high_res_model`,
  `positive_low`, `negative_low`, `handover_sigma` (a widget, default 0), `upscaler_sharpness` (a widget, 1 to 6, default 1:
  the 2D upscaler's sharpness; 1 is the most faithful), `keep_shape` (a switch, on in a fresh node),
  `audio_from_pass_1` (a switch, off), `memory_saving` (a switch, on in a fresh node; off in a call or graph from before it),
  `render` (Luna-H3-Render's choice).
- Outputs: `latent` (full size) and `low_res_latent` (pass 1 on the low grid, for the next scene's `low_res_head`).

### Settings in detail

**Where pass 2 starts**
- `handover_sigma` above 0 (default 0, the step split; the ⚙ menu sets it per LoRA pair): the hand-over is a noise level. Pass 1 runs its `transition` steps from 1 down to it,
  pass 2 runs the remaining steps from it to 0, each with its own scheduler's shape on its own shift. `highres_denoise` is then
  ignored. 0 splits the schedule by step number, as below. A workflow saved before this widget opens with 0.
- `handover_sigma` 0, `sigmas_high` empty and `highres_denoise` 1: pass 2 continues the same schedule from the transition.
- `highres_denoise` below 1: pass 2 restarts lower and keeps more of pass 1's picture.
- `sigmas_high` connected (ManualSigmas): pass 2 runs exactly that list; `highres_denoise` and `scheduler_high` are not used,
  although the readout still shows the denoise. `sigmas_low` does the same for pass 1 and must end above 0 (for example 0.001).
- With lists connected, keep `total_steps` and `transition` equal to their step counts: the node still checks them.
- `linear_quadratic` is a fixed curve that ignores shift. With many steps its last steps are all low, so it suits pass 2 only with
  few steps (8 steps, transition 5: pass 2 starts at 0.909).

**LoRAs**
- One speed LoRA per pass, in `lora_low` / `lora_high`. Pika at 1.0.
- `lora_high` loads on top of `high_res_model`: a LoRA in both loads twice.
- Pass 1's LoRA sets the motion. Without a speed LoRA, a few steps in pass 1 break the picture.

**Custom sigmas**

| List | Use |
|---|---|
| `1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.001` | Pika's 6 trained steps in pass 1 |
| `0.8, 0.571429, 0.333333, 0.0` | Pika's last 3 steps in pass 2 |
| `0.7, 0.494118, 0.0` | refiner pass (Kijai, Trent) |
| `0.909375, 0.857143, 0.666667, 0.0` | refiner pass (NVlabs) |

**Song recipe** (tested on one scene, 1920x1088, 8.7 s, about 200 s on an RTX 4090)
- Pass 1 `pika_h3_flex_ref2va_v1_avg_rank_55` at 1.0, pass 2 `pika_h3_flex_fl2va_v1` at 1.0.
- `lcm` and `linear_quadratic` in both, `total_steps` 8, `transition` 5, `lowres_scale` 0.5, Sol-Attn tau 1.0.
- For generated sound, `lowres_scale` 0.7 at 1920x1088.

**Recipes per LoRA**
- `luna_recipes.json` holds tested values per LoRA; picking a LoRA fills that pass's strength, steps and shifts.
- A LoRA is matched by its file name, in whatever folder ComfyUI finds it.

**Simple and advanced view**

- The node opens with the fields that change from run to run: both LoRAs and their strengths, `total_steps`, `transition`,
  `noise_seed` and `lowres_scale`. The **▸ advanced** button under them shows every other field; click it again to fold them.
- The button says when a folded field is not as the applied recipe or the defaults have it (`▸ advanced · 2 changed`); hover
  it for their names. Folded fields work as before, and the ⚙ menu sets them too. A field with a wire always stays in sight.

**Recipe menu (⚙ on the title bar)**
- **Recipes**: the tested pairs (`luna_pair_recipes.json`) and your own. Pick one to see every value it sets; **Validate**
  checks it, **Apply** writes the widgets and the `sampler_name` of the KSamplerSelect nodes wired into `sampler_low` and
  `sampler_high`. A recipe whose LoRA is not installed says "missing" and cannot be applied.
- **Custom**: pick the two LoRAs, strengths, samplers and the final size. The node recommends the hand-over sigma (the
  lowest sigma point both LoRAs' schedulers make that leaves pass 2 two of its own steps), each LoRA's own step count and a
  `lowres_scale` that puts pass 1 at about 1 MP (the size is read from Luna-H3-Canvas, or typed). A LoRA with no known
  sigma points, or with a custom list (Pika), gets the step split (`handover_sigma` 0). Every value can be changed; a
  changed one is marked "yours ↺".
- **Save as recipe**: after a clip you judged, save what the node runs now, with what it was tested on and your verdict.
  Saved recipes live in ComfyUI's `user\default\luna_sampler_recipes.json`, so a pack update never touches them.
- The readout names the recipe while the widgets still match it.
- Red lines in the readout: a value is not what that LoRA's own entry (`luna_recipes.json`) says. A value the applied recipe
  asks for is never red, even where the LoRA's entry says otherwise.

**`high_res_model`** (optional)
- Not connected: pass 2 uses `model`.
- Connected: pass 2 clones it and adds its own LoRA and shifts; pass 1 still uses `model`.
- Both must be MiniMax H3. Use it for a LoRA that only one pass should get.
- Tested 2026-10-29 (DOJO2, 2 MP): v1.3 unet plus Kijai's Singularity V2 LoRA on `model` and plain v1.3 on `high_res_model`
  gave about 70 % of V2's extra motion at no extra time.

**`positive_low`, `negative_low`** (optional)
- Conditioning for pass 1 only.
- Not connected: pass 1 uses `positive` and `negative`, with their keyframe latents shrunk to the low grid.
- Connected: build it with a second `MiniMaxH3ImageToVideo` at pass 1's size, as a native two-stage graph does.
- `negative_low` is used only when `cfg_low` is above 1.

**Finished pass 1**
- `sigmas_low` ending at 0.01 or below means pass 1 has finished.
- Pass 2 then draws fresh noise for the audio too, from the same seed as the video, as a native second pass does.
- This works with any sampler in pass 1.

### Example workflows and tools

- `example_workflows/` holds four working examples, each with its words and a guide inside: pick your model files and queue.
  - **Text to Image**: Luna-H3-ImageSampler, 5472x3072.
  - **Text to Image with KSampler**: Luna-H3-ImageStudy, the same picture size, painted by KSampler.
  - **Image to Video** and **Reference to Video**: Luna-H3-Sampler, 12 s at 1920x1088, native sound or your song. Their
    guide note lists every node pack with its link and every model with its download.
- ComfyUI lists them under Templates › Custom Nodes › Luna-MinimaxH3.
- Their picture is in `example_workflows/assets`. At start the pack copies it into ComfyUI's `input` folder if it is not there.
- Details and credits: `example_workflows/README.md`.
- `tools/` holds scripts that build and test workflows; ComfyUI does not load them.

## Tests

- With ComfyUI's Python: `python -m unittest discover -s tests` and `node --test tests/test_luna_sampler_ui.mjs`.
- The Sampler tests run on a tiny CPU H3 harness; no GPU needed.
- The registration test needs a ComfyUI folder (`COMFYUI_DIR`).

## Licence

- GPL-3.0, see [LICENSE](LICENSE).
- Derived code and its licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The three `luna_*.mjs` frontend kit files are Apache-2.0.
