# Review takes and finish a film

Open [Luna-H3-ShotList – Review and finish film](../../example_workflows/Luna-H3-ShotList%20-%20Review%20and%20finish%20film.json) in ComfyUI. The example uses the included portrait and native H3 sound. The first shot starts at the window, the second continues it with 39 overlapping frames, and the third opens a fresh view of the room. Their 124, 175 and 124 generated frames yield 384 visible frames, or 16 seconds at 24 fps. Sound fades over the final 24 frames.

[Open the full-resolution canvas image](canvas.jpg)

## Run the example

1. Install Luna-MinimaxH3 with the standalone Asset Loader and Refs Out, Luna-Media-Tools and ComfyUI-KJNodes. Match your diffusion model, text encoder, video VAE, audio VAE, both DMAD LoRAs and latent upscaler in the loaders. The Asset Loader should show the woman at the window. The pack supplies `luna_h3_example_woman.jpg` in the ComfyUI input folder.
2. Keep the queue batch count at **1**. On **Luna-H3-ShotList**, choose the first scene and **This scene**, then click **Run**. Open **Review takes**, choose that scene, play a candidate and select the take to keep. **Accept and continue** selects it and queues the next row for review. A rerender saves another candidate. A fixed seed repeats the same sampling noise. Clear the scene seed for a new one on each rerender.
3. Use **Resume** to reuse the current selected prefix and render the remaining rows. **Whole script** starts a fresh render at row 1 and automatically selects each completed take. For a change midway, **From this scene on** keeps the earlier selections and renders from the chosen row to the end. A carried row needs a current selected predecessor. If changing the predecessor makes its continuation stale, rerender the continuation and select the new take.
4. Once every row has a current selection, choose **Join only** and **Run** to assemble the selected picture and sound. **Luna-SaveVideo** writes the finished H.264 MP4 with AAC audio in the ComfyUI output folder under `ShotList/Window_at_the_sea…mp4`.

The workflow stores its film ID. Keep the saved workflow together with `output/h3_takes/<film_id>/`, including the index, previews and take data. Opening a copy with the same ID opens the same take library. To start a separate film from this template, remove the top-level `film_id` from the script and save the film through **Edit film** to assign a fresh ID.

## How the canvas is wired

| From | To | Purpose |
|---|---|---|
| ShotList row prompt, frame count and seed | MiniMaxH3ReferenceToVideo, Luna-H3-Sampler | The row controls content, duration and noise. |
| ShotList chain, seconds and song start | Luna-H3-AssetLoader → Luna-H3-RefsOut | Resolve the named pictures, audio and guides for this row. |
| H3 reference latent, row overlap and chain | Luna-H3-ChainContinue → Luna-H3-GuideApply → Luna-H3-Sampler | A continuation can reuse the selected predecessor. Guides condition the positive input. |
| Sampled final and low-resolution latents | Luna-H3-ChainRemember | Save the take and retain the continuation data. |
| Remembered take, decoded picture and row audio | Luna-H3-ChainJoin | Save the take preview. During assembly apply visible-frame and overlap decisions to picture and sound together. |
| ChainJoin images and audio, ShotList film fps, shared Luna-MetaBatch | Luna-SaveVideo | Write one finished film at the script's rate. The same MetaBatch connects to ShotList. |

With an external soundtrack, give the Asset Loader's sound an ID, assign it to the row and choose external sound. The two switches use that row's timed audio for H3 conditioning and for the joined film. With native sound they use the H3 audio latent and its decode.

## Long Video 2 settings

| Control | Saved setting |
|---|---|
| Luna-H3-Canvas | Landscape 16:9, megapixels mode, 1 MP, multiple of 32. The 15-second canvas control is stored for the preset. The wired ShotList supplies each row's actual frame count. Interpolation is off. |
| Low pass | DMAD 8-step LoRA, strength 1, LCM sampler, simple scheduler, video shift 12, audio shift 2, CFG 1. |
| High pass | DMAD 4-step LoRA, strength 1, ER SDE sampler, simple scheduler, video shift 12, audio shift 2, CFG 1. |
| Handover | 12 total steps, transition 8, low-resolution scale 0.5, handover sigma 0.923077, high-resolution denoise 1, 3D H3 latent upscaler, sharpness 1, Keep Shape on. |
| Output | 24 fps, H.264 MP4, quality 14, AAC at 192 kb/s. |
