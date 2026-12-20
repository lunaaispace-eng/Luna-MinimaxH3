# ShotList → AssetLoader, scene row v1

The media interface for tasks 1–3. One execution selects one scene. Connect the appended **ShotList.chain** output (index 8, `LUNA_H3_CHAIN`) to **AssetLoader.chain**. Detect the new payload by `chain.get("schema") == "luna.scene-row/v1"` before accessing legacy Chain keys. This is the scene-media contract. The queue controls below use this same record. The review workflow below can save and join selected takes.

- ShotList serializes a script with `schema: "luna.shotlist/v1"`, `story`, `video_type`, optional `master_start_frame` (default 0), and ordered `scenes`. The [three-scene input](../tests/fixtures/shotlist_courier.json) and [exact output for scene B](../tests/fixtures/shotlist_courier_B.json) are executable examples. All three are H3 render lengths on the 24 fps grid.
- Scene fields: stable `scene_id`, render `frames`, incoming `overlap` (0=fresh), `direction`, multiline `prompt`, `mode` (text, image, reference, source_clip), `sound` (external, native, silent), optional nonnegative integer `seed`, and ordered `assets`. For v1 a carried row continues the immediately preceding scene. Its stable ID is emitted as `predecessor_id`; fresh rows emit null. Reordering recomputes timing and predecessor.
- Each assignment has `asset_id` and `role`. Use `reference` for image, video or standalone audio, `opening` or `ending` for an image, `guide` for timed media, `master` for the delivery mix and `vocals` for the optional lock stem. `guide` requires `visible_frame` (zero-based, relative to this visible scene). Optional `purpose` is a string such as character, location or prop. AssetLoader owns file lookup, media kind, retained clip sound, aliases, defaults and applicable role/kind checks. Order determines reference ordering within each media kind. IDs differ from aliases and H3 tag numbers. Reusing an asset in another role is explicit.
- A versioned row always has an assets list. Empty means select nothing. Existing unversioned scripts still supply their original eight outputs. Their new chain output is `None` (unassigned); old Chain dictionaries have their existing meaning. No file paths or tensors travel upstream.
- `frames` = rounded render count; `overlap` = incoming locked context. `visible_start` (inclusive) and `visible_end` (exclusive) are indices **inside the render**. `film_start` is the zero-based first visible frame on the assembled film. `master_start_frame` on the **output** is the absolute media position of render frame 0, including its hidden head. The emitted `song_start` output is that same position in seconds; use it ONCE. Read `frames / fps` seconds for generation. The delivery interval starts at `master_start_frame + visible_start` and lasts `visible_end - visible_start` frames. A guide targets render frame `visible_start + visible_frame`; GuideApply owns that conversion. An ordinary carried cut starts 17 frames inside the overlap; an independent carried opening uses the first unlocked frame. This pictured boundary remains subject to render review.
- Authoring only: the connected loader exposes `node.lunaAssetCatalog()`, returning metadata records `{asset_id, kind, name, alias}` with kind image/video/audio. ShotList reads this for picking. Headless execution needs only the two nodes’ saved widgets and the one forward wire. Keep IDs stable when files are reordered. The row can be imported and exercised before either UI is deployed.

## Verification on 2 December 2026

The isolated ComfyUI executor queued the three ShotList selections and passed their records to core PreviewAny. The first visible film frames were 0, 124 and 260. B’s seven assignments and its timing matched the published fixture. Its master window starts at frame 85, and its visible guide at 48 corresponds to render frame 87. In the actual ComfyUI window the courier JSON imported, a multiline prompt edit survived closing and reopening a saved workflow, and copying an assignment from B to C left A untouched. The focused ShotList suite passed 28 tests. The production installation was unchanged. Loading the selected assets, seeing them arrive in the writer and H3, and judging the pictured cut on rendered frames are subsequent integration checks.

## Queue one scene or the whole script

On Luna-H3-ShotList, leave the scene control on **fixed**, select a row, choose **make**, and press **Run** once with batch count 1.

| make | What runs | What gets written |
|---|---|---|
| This scene | Only the selected row | One clip with that row's visible frames |
| Whole script | Every row in order, starting at the first | One film. The managed saver appends each row and closes on the last |

Use one Luna-MetaBatch. Connect its output directly to both ShotList.meta_batch and the film Luna-SaveVideo.meta_batch. ShotList supplies each scene's render length. Connect ShotList.preview_fps to the separate scene saver's frame_rate and leave its meta_batch empty. Connect ShotList.film_fps to the film saver's frame_rate. Switching **make** activates the corresponding saver.

The [runnable canvas](../example_workflows/Luna-H3-ShotList%20-%20Queue%20one%20scene%20or%20whole%20script.json) uses core ImageFromBatch to cut the rendered image batch once. Connect ShotList.visible_start to batch_index and visible_frames to length. Feed the resulting frames to both savers. A renderer or joiner that already returns the visible slice feeds the savers directly.

With the courier script set to row 2, the isolated ComfyUI queue wrote only B in single mode (136 frames). In whole-script mode one submission wrote a 401-frame MP4. At 24 fps the colour changes landed exactly at frames 124 and 260. Alternating both modes twice verified a fresh start on each submission. The saved example also ran from the ComfyUI canvas in both modes. These checks cover queueing, trimming and video delivery. The review workflow adds stored takes and supplies the selected predecessor when rendering a carried scene.

## Review and finish a film

Open [Review and finish film](../example_workflows/Luna-H3-ShotList%20-%20Review%20and%20finish%20film.json). Connect ShotList.chain directly to ChainRemember.chain and ChainJoin.chain. Keep the delivery mix on ChainJoin.audio, its decoded picture on images, and the same Luna-MetaBatch on ShotList and the film saver. Connect ShotList.seed to the sampler. Start a film in the editor and save the workflow so its film ID and scene IDs travel with it. Existing simple queue workflows can still be edited and run.

| Queue mode | Result |
|---|---|
| This scene | Saves a playable candidate with its seed and sound. Rerunning the row keeps its siblings. Use the editor to select the preferred take. |
| Whole script | Renders every row in order and writes the finished film. |
| From this scene on | Reuses the selected prefix and renders from the chosen row to the end. |
| Resume | Reuses the completed, current prefix and continues at the first missing or stale scene. |
| Join only | Finishes the film from the selected takes without running the H3 sampler. Selections are fixed when the job is queued. |

A row with an explicit seed repeats that seed. Leaving the seed blank gives a rerender a new seed, recorded with the take. Changing a selected predecessor makes carried takes that use it stale. A fresh row can keep its own take if its inputs and absolute timing still match. The film library under `output/h3_takes/<film_id>` holds the selections, previews with sound, saved latents and audio. Keep this folder with the workflow to reopen the same takes on this installation.

For exact length, set each row’s optional `keep_frames` to the number of frames it contributes to the final picture. H3 renders its full grid length. For a carried row the cut can move inside the shared head, keeping the picture aligned with absolute master time. Set the top-level `audio_fade_frames` for one fade at the end of the finished film. At 24 fps a value of 60 gives a 2.5-second fade. Per-scene previews keep their original audio. The managed Luna-SaveVideo stages the film privately and publishes the numbered MP4 after the audio mux succeeds. A cancelled encode preserves previously finished films.

## Draft and Finalize in a film

**Luna-H3-Render** makes a scene in two goes: a draft to look at, then the final of the draft you choose. In a film this works for a fresh scene (`overlap` 0) with **make** on This scene.

| | What is queued | What comes of it |
|---|---|---|
| Draft | The scene's normal graph without the wire on Luna-H3-Sampler.low_res_head, and Luna-H3-Render (`mode` draft) on the sampler's `render`. To see it, connect a Luna-SaveVideo of its own to ChainJoin `images` and `clip_audio`, with `preview_fps` on its frame_rate. | A small video with its sound and a file in `output/luna_h3_drafts`. No take: the film, its selections and its saved endings stay as they are. With a blank seed each draft gets a new one. |
| Finalize | The same graph with `mode` finalize, the draft's own name in `draft` and the `finalize_strength`. | A candidate take like any other. Select it, continue from it, resume or join with it. It does not need the draft any more. |

- A take belongs to the scene, however it was made. A final and a full render of the same scene are both current, whichever of the graphs asks. Changing the prompt, the media, the timing, the size or a sampler setting makes both stale.
- The final has to be made with the sampler settings the film's normal graph has. `finalize_strength` is free.
- Finalize takes a draft only for the scene it was made for, as that scene is now. If the prompt, direction, media, timing, sound, size, model or a pass 1 setting changed since, it stops and names what changed. Pass 2's settings and where the scene is cut may change. A fixed scene seed has to be the draft's; a blank one takes any.
- The newest 20 drafts of all films and workflows stay on disk. A draft that is gone, one from another scene, and `newest` are refused.
- A continued scene, and every **make** but This scene, needs Full render.

### Request contract

`POST /lunasave/shot-list/takes` takes `script`, `workflow_prompt` (the normal graph or any of the two above), `unique_id` (the ShotList node), `scene` (from 1) and `action`.

`action: "drafts"` lists the scene's drafts, newest first, and makes nothing:

```json
{"drafts": [{"id": "20261220-111614-s12345", "film_id": "…", "scene_id": "scene-1", "made": 1766222174, "seed": 12345,
             "frames": 294, "width": 1344, "height": 768, "final_width": 1920, "final_height": 1088,
             "sampler": "euler", "lora": "pika_8step.safetensors", "pass_1": {"steps": 8, "lowres_scale": 0.7, "…": "…"},
             "usable": true, "reason": ""}]}
```

`usable` false comes with the sentence a Finalize would stop with. `action: "list"` and `"select"` answer as before; every take also has `final`, null for a full render:

```json
{"final": {"draft": "20261220-111614-s12345", "strength": 0.3,
           "pass_1": {"lora": "…", "strength": 1.0, "shift": 12.0, "audio_shift": 3.0, "sampler": "euler", "cfg": 1.0,
                      "scheduler": "simple", "steps": 8, "lowres_scale": 0.7},
           "pass_2": {"lora": "…", "strength": 1.0, "shift": 12.0, "audio_shift": 3.0, "sampler": "euler", "cfg": 1.0,
                      "scheduler": "simple", "steps": 4, "upscaler": "…"}}}
```

The two nodes a request adds or changes, here for Finalize:

```json
{"11": {"class_type": "Luna-H3-Sampler", "inputs": {"…": "as in the film, without low_res_head", "render": ["900", 0]}},
 "900": {"class_type": "Luna-H3-Render", "inputs": {"mode": "finalize", "draft": "20261220-111614-s12345", "finalize_strength": 0.3}}}
```

Draft has `"mode": "draft", "draft": "newest"`, and the scene's prompt on `prompt_text` if the draft should keep it as text. The sampler's text output names the draft it saved: `DRAFT 20261220-111614-s12345 saved`. ChainRemember and ChainJoin stay in the graph in both. Run a Draft for its preview saver, a Finalize for ChainJoin.

## Carry a saved ending from A into B

Use the same film name on **Luna-H3-ChainContinue** and **Luna-H3-ChainRemember**. Both take ShotList.chain and ShotList.overlap. ChainContinue takes the current, unsampled AV latent (with its song lock when the row asks for external sound). Connect its latent and low_res_head to Luna-H3-Sampler.latent_image and low_res_head. Send the sampler's latent and low_res_latent into ChainRemember. Decode from ChainRemember.latent so saving the ending is on the execution path. For a scene opening, connect AssetLoader.start_picture and the video VAE to ChainContinue, and pass the H3 positive conditioning through it.

A fresh row starts without a saved ending. A carried row reads its named predecessor's saved ending, validates its scene ID and timeline position, and copies the requested overlap into the new latent. The row chooses its incoming overlap. ChainRemember saves enough of the outgoing tail for any allowed overlap that fits. The film name selects the output folder. Row endings are isolated from legacy Chain files in its shotlist subfolder.

Verified on 2 December 2026 in an isolated GPU ComfyUI instance. The two original courier rows ran as separate submissions, A before B, with Claude's real AssetLoader and RefsOut, the actual H3 text encoder, VAEs, two-pass sampler and this worktree's chain nodes. The test used the courier fixture's labelled media cards and external mix. A rendered 124 frames and B rendered 175. B copied A frames 85–123 to B frames 0–38, with the doorway opening conditioning on B frame 39. The 12 full-grid and low-grid video latent steps matched exactly before and after B's sampler. After decoding, B frames 5–34 matched A frames 90–119 pixel for pixel. Independent VAE decodes differed slightly on the first five and last four shared frames. GuideApply and ChainJoin were outside this check.

- [Courier frame comparison](shotlist-continuation/courier-overlap.jpg) and [the two prompts from ComfyUI's queue history](shotlist-continuation/courier-queued-prompts.json).
- [Window frame comparison](shotlist-continuation/window-overlap.jpg) and [10.83-second visual playback](shotlist-continuation/window-continuation.mp4). This second A/B render uses native sound during generation. The silent review MP4 combines the decoded frames at the ordinary ShotList cut, A 0–106 then B 22–174.

The original window preview has a visible downward jump at frame 127 (5.29 s). The edit starts B at film frame 107 (4.46 s) and the first unlocked B frame is film frame 124 (5.17 s). Tracking fixed features on the window confirmed a 13.5-pixel step in a repeat of the original render. The earlier overlap check ended before that jump.

[Window preview with the H3 2D latent upscaler](shotlist-continuation/window-continuation-2d.mp4). B was rerendered from the same A, with the same seed, prompt, 0.75 first-pass scale, overlap, low-resolution head and edit. The only sampler change was switching upscaler_model from none (nearest neighbour) to minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors. The protected video latents still matched on both grids. In the exported MP4 the largest measured one-frame movement of the window between 5 and 6 seconds was 0.20 pixels. This check covers this shot and seed.

## Joining a ShotList film

Wire ShotList.chain and overlap, ChainRemember.saved, the full decoded picture batch and the render's delivery audio into ChainJoin. Wire its images and audio to the film's Luna-SaveVideo with ShotList.film_fps and the same Luna-MetaBatch. ChainJoin cuts the half-open visible range once for both streams. Its images and clip_audio also feed a single-scene saver. Each whole-script submission gets its own run identifier so an older scene's sound cannot complete a new film. This path expects the decoded render at the ShotList rate.

On 2 December 2026 one GPU queue rendered the three original courier rows using the root Long Video 2 workflow's sampler settings, 8 + 4 steps, scale 0.5 and the learned 3D upscaler, at its 1344 × 736 canvas. All three rows requested external sound. RefsOut.song_lock fed the audio encoder and RefsOut.audio supplied the delivery mix. GuideApply received the scene-aware AssetLoader timeline. B's key guide landed at visible frame 48, render frame 87, film frame 172.

The finished H.264 MP4 contains 401 frames at 24 fps. Comparison with the three scene encodes confirmed the last A and first B frames at 123 and 124, and the last B and first C frames at 259 and 260. The decoded stereo mix contains 802,000 samples per channel at 48 kHz. Correlation with the input mix measured zero sample offset around both cuts. The fixture uses labelled reference cards and a test tone. Native and silent delivery were outside this GPU run.

[Frame review](shotlist-continuation/courier-film-frames.jpg) · [Queued API graph](shotlist-continuation/courier-film-queued-prompt.json).

### Mixing external music, native H3 sound and silence

Connect ShotList.external_sound to two ComfySwitchNode switches. For the input to ChainContinue, connect the original AV latent to on_false and the song-locked AV latent to on_true. Feed RefsOut.song_lock into the lock's audio VAE encoder. For ChainJoin.audio, connect the rendered audio VAE decode to on_false and RefsOut.audio (delivery mix) to on_true. The switches evaluate only the selected branch. A silent row tells ChainJoin to produce silence for its visible interval, so it requests neither delivery branch.

A carried scene keeps the preceding picture. A native row copies the preceding audio head when the saved predecessor was native. Whole scripts with more than one sound mode deliver at 48 kHz, with mono sources expanded to stereo. The source window is converted before its visible interval is cut. Single-mode external and native films retain their source rate.

Verified in one isolated GPU queue with a character sheet, room, guitar and song on 2 December 2026. A used music from 42 seconds in the source AAC, B carried the picture and generated its own audio, and C delivered silence. The saved Long Video 2 settings rendered 401 frames at 1344 × 736, 24 fps. The encoded picture cuts matched frames 107 and 260. Only A evaluated the song encoder branch. Only B evaluated the native delivery audio decoder. The song and native segments measured zero sample offset against their sources at the checked positions. The pre-mux C waveform was all zero. The MP3 decoder showed a brief residual at the cut (peak 0.00055 full scale) and digital zero after 50 ms. The decoded film has 802,000 stereo samples at 48 kHz. A separate unit test covers a carried native row reading a predecessor ending saved before sound-mode metadata existed.

## Five-scene music video verification

On 2 December 2026 the isolated ComfyUI queue rendered the five original ShotList prompts with the performer, room and guitar references, the existing Long Video 2 settings and the song mix. The workflow exported 1,440 frames at 24 fps and 1344 × 736, with a continuous 44.1 kHz stereo AAC track. The five scenes contributed 296, 286, 292, 285 and 281 visible frames. The source song and the delivery measured zero sample offset at all four scene joins. The fade ran from 57.5 to 60.0 seconds. Correlation with the source after applying the planned fade measured 0.999748.

Rerendering scene three called the sampler once with the row’s original fixed seed. Selecting the new take preserved its sibling and the other four selections. Join only ran all five rows with zero H3 sampler calls. The first and last decoded frames of each selected preview matched the final encode within 0.786 levels of mean pixel difference on a 0–255 scale. The take library contains six complete candidates and five selections.

A separate native queue check interrupted scene B after A had published. Resume retained A, then rendered B and C. Removing a selected audio artifact made Join only stop before publishing and preserved the earlier finished film. Two delayed submissions on each of two films with a linked script used the takes selected at queue time. Browser checks covered playing, selecting and reopening alternate takes. This test covers a reference-driven music video with external master audio. Source-clip motion transfer, camera transfer, performance transfer, editing and extension require their own checks.

## 30-scene queue verification

The 2 December 2026 scale check used isolated ComfyUI on CPU, the standalone ShotList and chain nodes, Luna-MetaBatch and Luna-SaveVideo. A lightweight source generated uniquely numbered color cards with a moving frame marker and a continuous 24 kHz test signal. Each of the 30 rows opened fresh and contributed 56-68 visible frames. This test exercises the queue, take store and final export. The earlier real H3 film and carried-scene checks cover model generation and latent continuation separately.

The running job was interrupted in scene 23. Its 22 earlier selected takes were complete and the public film folder was empty. Resume generated only scenes 23 through 30. A single-scene rerender of scene 24 preserved the earlier film byte for byte. Explicit selection changed only that row, leaving 31 complete candidates. Join only executed 30 rows with zero sampler calls and zero source-master reads.

Independent FFmpeg decoding verified the scene number, original or alternate marker, and moving frame marker on every frame of both exports. Scene 24 spans frames 1426 through 1493, zero-based. The 1,854-frame H.264/AAC film runs 77.25 seconds at 24 fps. The 58 separately measured audio windows before and after the 29 cuts all had zero sample lag. The maximum absolute gain error across ten windows in the one-second linear ending fade was 0.00043.
