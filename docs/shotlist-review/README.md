# Review takes and finish a film

Open [Luna-H3-ShotList – Review and finish film](../../example_workflows/Luna-H3-ShotList%20-%20Review%20and%20finish%20film.json) in ComfyUI. The example uses the included portrait and native H3 sound. The first shot starts at the window, the second continues it with 39 overlapping frames, and the third opens a fresh view of the room. Their 124, 175 and 124 generated frames yield 384 visible frames, or 16 seconds at 24 fps. Sound fades over the final 24 frames.

[Open the full-resolution canvas image](canvas.jpg)

## Start a fresh scene or continue the previous one

Open **Luna-H3-ShotList → Edit film**. Select the scene **you are cutting to** and find **Carry frames · 0 = fresh**. For the transition from scene 1 into scene 2, change **row 2**. The first row always uses **0**.

| What you want on screen | Carry frames on that row |
|---|---|
| Open on a guitarist in a medium shot | **0** on row 1. Set the performer, guitar and room references for the opening. |
| Stay with her as the camera moves closer and she finishes picking the phrase | **39** on row 2. H3 uses the end of row 1’s selected take to continue the movement. |
| Cut to a new angle on the fretting hand while the song keeps playing | **0** on row 3. Set the new angle in the prompt. Keep the same external song assigned and its timing on the film timeline. |

Click **Save scenes**. The **ovl** column shows each row’s carry. With ShotList connected, that row supplies the overlap to Asset Loader. **H3 input** is a separate choice. A fresh row can still use the same performer and room references.

The available carry lengths are **22, 39, 90, 141 and 192 frames**. For **Native** sound, choose **39, 90, 141 or 192**. The carry must be shorter than both scenes’ render lengths. Shared frames are counted once in the finished film.

If you replace the selected take for scene 1 after making this example, rerender scene 2 against the new take. Its continuation depends on how scene 1 ended.

## Run the example

Click a picture in **Luna-H3-AssetLoader** and choose its **Image function**. The music-video shortcuts are **Performer** (Character / person), **Instrument** (Prop) and **Setting** (Location). The same picker includes the general Builder reference types. After choosing an instrument, select its performer under **Used by**. For clothing, use **Worn by**. Older cards open with the function unset so you can choose it yourself. Save the workflow to keep the assignments.

The function stays with the card. In **ShotList → Edit film**, choose which cards each scene uses and in which order. The prompt writer can read the card’s stable asset ID, function, Builder type and holder from the library catalog. The reference brief uses the picture numbers for the current scene. A guitar stored third in the library can become **<Picture 1>** when a scene uses it as its only reference.

Click a row number to inspect a scene. Its song card shows the source interval, including frames used for generation and trimmed from the finished film. Play auditions that interval. Click the card to expand or collapse the same selection. With ShotList disconnected, the card uses its own timing controls.

During a run, ShotList and Asset Loader show **Rendering** or **Using selected take** with the scene number and total. The marked running row follows the queue. The row you chose for editing returns to view when execution ends. After the final save, the nodes show **Finished** and the scene count.

Set the scene length, overlap and sound in **Luna-H3-ShotList**. Click the sound in a scene row to open its editor. **External** uses the assigned master recording. **Native** uses H3 audio. **Silent** delivers silence. The table shows both the generated frames and the frames kept in the film.

**Luna-H3-AssetLoader** supplies the files and shows the selected scene’s timing. For external sound, its master and optional vocal stem follow the same song window. **Luna-H3-RefsOut** sends the full mix to the film. **Use vocal stem for H3** chooses the signal sent to **H3 audio lock**. With the switch on and the stem missing, H3 uses the full mix when available.

**Luna-H3-Canvas** sets picture dimensions here. **Luna-H3-ShotList** advances the queue one scene per execution. Its **film batch** output connects directly to the final **Luna-SaveVideo**.

1. Install Luna-MinimaxH3 with the standalone Asset Loader and Refs Out, plus Luna-Media-Tools. The current template uses Memory Saving in Luna-H3-Sampler and keeps Model Sparse Attention on `sol-attn`. Older templates that include Chunk Feed Forward or Low VRAM Attention still require ComfyUI-KJNodes. Match your diffusion model, text encoder, video VAE, audio VAE, both DMAD LoRAs and latent upscaler in the loaders. The Asset Loader should show the woman at the window. The pack supplies `luna_h3_example_woman.jpg` in the ComfyUI input folder.
2. Keep the queue batch count at **1**. On **Luna-H3-ShotList**, choose the first scene and **This scene**, then click **Run**. Open **Review takes**, choose that scene, play a candidate and select the take to keep. **Accept and continue** selects it and queues the next row for review. A rerender saves another candidate. A fixed seed repeats the same sampling noise. Clear the scene seed for a new one on each rerender.
3. Use **Resume** to reuse the current selected prefix and render the remaining rows. **Whole script** starts a fresh render at row 1 and automatically selects each completed take. For a change midway, **From this scene on** keeps the earlier selections and renders from the chosen row to the end. A carried row needs a current selected predecessor. If changing the predecessor makes its continuation stale, rerender the continuation and select the new take.
4. Once every row has a current selection, choose **Join only** and **Run** to assemble the selected picture and sound. **Luna-SaveVideo** writes the finished H.264 MP4 with AAC audio in the ComfyUI output folder under `ShotList/Window_at_the_sea…mp4`.

The workflow stores its film ID. Keep the saved workflow together with `output/h3_takes/<film_id>/`, including the index, previews and take data. Opening a copy with the same ID opens the same take library. To start a separate film from this template, remove the top-level `film_id` from the script and save the film through **Edit film** to assign a fresh ID.

## How the canvas is wired

In **Review takes**, click **Check film** to see the selected take for every scene and where Resume would start. This reads the saved selections without queueing anything. **Join only** checks them again before submitting. If any selection is stale or missing, the dialog lists those scenes and leaves the queue alone.

On the review workflow, a Director film or a film mixing frame and reference setups checks each selected take against its own scene’s H3 conditioner and image sockets. **Resume** reuses the current prefix and starts at the first missing or stale take. **Join only** requires current selections throughout, including the selected predecessor of a carried scene.

| From | To | Purpose |
|---|---|---|
| ShotList row prompt, frame count and seed | MiniMaxH3ReferenceToVideo, Luna-H3-Sampler | The row controls content, duration and noise. |
| ShotList scene data | Luna-H3-AssetLoader → Luna-H3-RefsOut | The row supplies the scene number, render length, overlap, song window and asset assignments. Disconnect scene data to edit the song card’s own scene number and timing. |
| H3 reference latent, row overlap and chain | Luna-H3-ChainContinue → Luna-H3-GuideApply → Luna-H3-Sampler | A continuation can reuse the selected predecessor. Guides condition the positive input. |
| Sampled final and low-resolution latents | Luna-H3-ChainRemember | Save the take and retain the continuation data. |
| Remembered take, decoded picture and row audio | Luna-H3-ChainJoin | Save the take preview. During assembly apply visible-frame and overlap decisions to picture and sound together. |
| ChainJoin images and audio, ShotList film fps and film batch | Luna-SaveVideo | Write one finished film at the script's rate. The saver requests the next row until ShotList reaches the last scene. |

With an external soundtrack, give the Asset Loader's sound an ID, assign it to the row and choose external sound. The two switches use that row's timed audio for H3 conditioning and for the joined film. With native sound they use the H3 audio latent and its decode.

## Long Video 2 settings

| Control | Saved setting |
|---|---|
| Luna-H3-Canvas | Landscape 16:9, megapixels mode, 1 MP, multiple of 32. The 15-second canvas control is stored for the preset. The wired ShotList supplies each row's actual frame count. Interpolation is off. |
| Low pass | DMAD 8-step LoRA, strength 1, LCM sampler, simple scheduler, video shift 12, audio shift 2, CFG 1. |
| High pass | DMAD 4-step LoRA, strength 1, ER SDE sampler, simple scheduler, video shift 12, audio shift 2, CFG 1. |
| Handover | 12 total steps, transition 8, low-resolution scale 0.5, handover sigma 0.923077, high-resolution denoise 1, 3D H3 latent upscaler, sharpness 1, Keep Shape on. |
| Output | 24 fps, H.264 MP4, quality 14, AAC at 192 kb/s. |
