# Luna-H3-ImageSampler and Luna-H3-ImageStudy

Two nodes for **MiniMax H3 Image** in ComfyUI. Both paint a picture on two canvases:

1. **The study.** The first strokes run on a small canvas. They decide light, layout, pose and the person.
2. **The lift.** A learned H3 upscaler enlarges that small picture to the final size.
3. **The painting.** The remaining strokes run at full size. They make skin, hair and cloth.

H3 Image always paints in six strokes. `handover` says after which stroke the small picture goes to the big canvas.

**Use one of the two nodes, never both in one graph:**

| Node | What it is | Use it when |
|---|---|---|
| **Luna-H3-ImageSampler** | The whole thing in one node: study, lift, painting. | You want one node. |
| **Luna-H3-ImageStudy** | Study and lift only. It sits before your own sampler. | You want to paint with KSampler or SamplerCustomAdvanced. |

With the same settings both give the same picture (section 3, step 3).

---

## 1. What you need

- ComfyUI with MiniMax H3 Image in core (tested on v0.45.4), and this pack.
- These files, in the `ComfyUI/models` folders:

| File | Folder | Where |
|---|---|---|
| `minimax_h3_image_pruned_int8_convrot` | `diffusion_models` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/diffusion_models) |
| `qwen3vl_32b_minimax_h3_int8_convrot` | `text_encoders` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/text_encoders) |
| `minimax_h3_image_vae_fp16` | `vae` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/main/vae) |
| `minimax_h3_latent_upscaler_3d_conv_v1_fp16` | `latent_upscale_models` | [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/tree/main/minimax_h3_latent_upscaler_3d_conv_v1) |

- One upscaler file is enough. `..._3d_fp16`, `..._3d_fp16_V2` and `..._3d_conv_v1_fp16` are the same file under three names;
  `..._3d_bf16` and `..._3d_conv_v1_bf16` are the same weights in bf16. LBH 2D also works.
- [H3 Causal](https://huggingface.co/yunfengWu/H3_Causal_Upsampler) works in ImageSampler and ImageStudy
  when the study is exactly half the final width and height, for example 1024×1024 to 2048×2048.
  For other ratios choose LBH 2D or 3D. A still image starts with empty temporal history.
- The video H3 models do not work here: the nodes need the H3 **Image** model.

---

## 2. Luna-H3-ImageSampler, step by step

### Step 1. Wire it

```
Load Diffusion Model ── model ─────────────────────────────┐
Load CLIP (type minimax) ─ clip ─ Luna-H3-ImageConditioning │
                                   ├─ positive ─────────────┤
                                   └─ latent ───────────────┤
                                                 Luna-H3-ImageSampler
                                                            └─ latent ─ VAE Decode ─ Save Image
Load VAE (H3 Image VAE) ─────────────────────────────────────────────── vae ─┘
```

**Only three wires go in: `model`, `positive`, `latent`.** Leave the other five sockets empty.

### Step 2. Set Luna-H3-ImageConditioning

- `mode`: **Text only**
- `prompt`: your words
- `width`, `height`: the final size, for example 3360 x 5024 (section 4). Type it, or wire Luna-ImageResolution (Luna-Media-Tools).

### Step 3. Set Luna-H3-ImageSampler

A fresh node opens on these values. Check the seed and, under ▸ advanced, your upscaler file:

| Field | Set to | The node opens on |
|---|---|---|
| `mode` | **paint** | paint |
| `handover` | **stage 2** | stage 2 |
| `noise_seed` | any number, `control after generate` **fixed** | 0 |
| `sampler_study` | **euler** | euler |
| `shift_study` | **1.75** | 1.75 |
| `noise_study` | grey with euler, leave it | 1.00 |
| `sampler_paint` | **euler** | euler |
| `shift_paint` | **1.75** | 1.75 |
| `noise_paint` | grey with euler, leave it | 1.00 |

Open **▸ advanced**:

| Field | Set to | The node opens on |
|---|---|---|
| `upscaler_model` | **your fp16 file** | the bf16 file, or the first one found |
| `study_mp` | **8** for a 16 MP picture | 8 |
| `scheduler_study` | **h3 grid** | h3 grid |
| `steps_study` | 6 (h3 grid ignores it) | 6 |
| `scheduler_paint` | **h3 grid** | h3 grid |
| `steps_paint` | 6 (h3 grid ignores it) | 6 |
| `head_rule` | **core** | core |
| `rho`, `w_min`, `w_max` | **0**, 0.5, 1 | 0, 0.5, 1 |
| `calm` | **0**. Moles or specks left: the words first (section 5), then 0.5 | 0 |

### Step 4. Queue and read the readout

The box at the bottom of the node should say this (3360 x 5024):

```
study 2368x3552 (8.4 MP): euler, its noise has no dial, shift 1.75
  1.0000 h1, 0.9812 h2
handover stage 2: sigma 0.9325 -> 0.9325, lift minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors
painting 3360x5024 (16.9 MP): euler, its noise has no dial, shift 1.75
  0.9325 h3, 0.8400 h4, 0.6662 h5, 0.3458 h6
```

- Two strokes on the study, four on the painting, each with its own head `h1` to `h6`. That is right.
- `one canvas` means no study was made. The line above it says why.

---

## 3. Luna-H3-ImageStudy, step by step

### Step 1. Wire it

```
Load Diffusion Model ── model ───────────┐
Luna-H3-ImageConditioning ── positive ───┤
                          └─ latent ─────┤
                              Luna-H3-ImageStudy
                                 ├─ model ────── KSampler model
                                 ├─ positive ─── KSampler positive  AND  KSampler negative
                                 └─ latent ───── KSampler latent_image
                                                    └─ LATENT ─ VAE Decode ─ Save Image
```

- The negative socket must be filled, but at cfg 1 it is never read. The same `positive` is fine.
- `sigmas` and `study` stay empty with KSampler.

### Step 2. Set Luna-H3-ImageStudy

| Field | Set to | The node opens on |
|---|---|---|
| `handover` | **stage 2** | stage 2 |
| `noise_seed` | any number, **fixed** | 0 |
| `sampler_study` | **euler** | euler |
| `shift_study` | **1.75** | 1.75 |
| `noise_study` | grey with euler, leave it | 1.00 |
| `shift_paint` | **1.75** | 1.75 |
| ▸ `upscaler_model` | **your file** | the bf16 file, or the first one found |
| ▸ `study_mp` | **8** for a 16 MP picture | 8 |
| ▸ `scheduler`, `steps` | **h3 grid**, 6 (h3 grid ignores it) | h3 grid, 6 |
| ▸ `rho`, `w_min`, `w_max` | **0**, 0.5, 1 | 0, 0.5, 1 |
| ▸ `calm` | **0**. Moles or specks left: the words first (section 5), then 0.5. It goes with the model to your sampler | 0 |

### Step 3. Set KSampler

| Field | Set to |
|---|---|
| `seed` | the study's `noise_seed` **plus 1** gives Luna-H3-ImageSampler's painting (same sampler, both on simple); any other seed is a new painting of the same study |
| `steps` | **6** |
| `cfg` | **1** |
| `sampler_name` | **euler**, or **euler_ancestral** |
| `scheduler` | **simple** |
| `denoise` | **1** |

- KSampler has no `h3 grid`; its `simple` at 6 steps is the same grid to the third decimal, so the two go together.
- **Leave `steps` at 6 and `denoise` at 1.** The model coming out of ImageStudy starts KSampler at the handover by itself, so KSampler
  runs only the remaining four strokes. Its progress bar starts at stroke 3 of 6.
- While the study fields do not change, ComfyUI keeps the study and repaints only. That is this node's advantage: try another
  KSampler seed or sampler without paying for the study again.

### With SamplerCustomAdvanced

- `model` and `positive` into BasicGuider, `latent` into `latent_image`, `sigmas` into `sigmas`, plus RandomNoise and KSamplerSelect.
- A BasicScheduler at 6 steps, denoise 1, on ImageStudy's `model`, works in place of `sigmas`.

---

## 4. Sizes

| Shape | Final, 16 MP | Study at `study_mp` 8 | Study at `study_mp` 4 |
|---|---|---|---|
| 2:3 | 3360x5024 | 2368x3552 | 1664x2496 |
| 3:4 | 3552x4736 | 2496x3328 | 1760x2336 |
| 4:5 | 3648x4576 | 2592x3232 | 1824x2272 |
| 1:1 | 4096x4096 | 2912x2912 | 2048x2048 |
| 16:9 | 5472x3072 | 3872x2176 | 2720x1536 |

- 3:2, 4:3, 5:4 and 9:16 are the same numbers turned. On Luna-ImageResolution they are the `MiniMax H3 Image` presets.
- The node computes the study's size. You set only `study_mp` (1 = 1024 x 1024 pixels).
- **The final must be larger than the study on both sides.** If it is not, the picture is painted on one canvas and the readout
  says `the final canvas is no larger than the study`. A 1360x768 final with `study_mp` 8 does that.
- The study depends on shape, seed and prompt, not on the final size. The same seed in 2:3 at 8 MP and at 16 MP starts from the
  same study, as long as `study_mp` is the same.
- Another shape is another study: the same seed gives another person in 16:9 than in 2:3.
- Use sides that are multiples of 32 (`snap` 32 on Luna-ImageResolution). Other sides run too; the model pads them.

---

## 5. What to change when

**First the words.** H3 Image is extremely literal: it paints every word, and a word about texture is an order. "A fine natural grain" comes out as
grain, "one small mole" as moles, "visible pores" as an older, rougher face, "a low door" as a door for a cat. No dial takes out what the
words ask for.

- **Take the word out.** Do not deny it: a word after "no" or "without" is painted too.
- **Skin by its tone and the light on it**: "warm ivory skin, the window light lying softly on the cheek". Not its grain, its pores, its softness
  or its perfection; smooth and flawless paint plastic.
- **Say each thing once**, as it looks. What is said twice grows.
- **One job for a small figure.** "Shoppers choosing produce, a boy carrying a crate" gave one boy both jobs, and an arm too many. The crowd
  goes in one sentence.
- If a language model writes your prompt, read what it wrote: it likes to add these words.

Then the dials, on a fixed seed, so you can compare.

| You see, or you want | Change |
|---|---|
| Hard skin, specks, dirty eyes or hair, an older face | The words. Then `shift_paint` up, 1.6 to 1.85. 1.75 is the usual value. |
| Moles on skin, dots on a plain wall, specks in dark hair, with none of it in the words, at `shift_paint` 1.75 | ▸ `calm` **0.5**. It cleans the skin and takes fine detail from the rest of the picture (section 6). |
| Flaky skin, specks or moles close up, and you like the composition | `mode` **T2I** in Luna-H3-ImageConditioning, `start` 0.25, `end` 1, same seed (section 8). |
| Skin smooth like plastic | `calm` back to 0. Then `sampler_paint` **euler** instead of lcm. Then `shift_paint` lower, towards 1.0. |
| The pose, face and light held more firmly | `handover` **stage 3** |
| The big canvas freer to add its own detail | `handover` **stage 1** |
| Try many seeds quickly | `mode` **study only** |
| See what the study gives you | Wire `study` to a VAE Decode (H3 Image VAE) and a Preview Image. It looks soft and woven: it is not finished. |
| Keep a study, paint it differently | ImageStudy: change only KSampler. ImageSampler: wire `study` into `study_in` of a second Luna-H3-ImageSampler with the same `handover`. |
| Compare with no study at all | `handover` **off** |
| Another picture | `noise_seed` |

**Sketching with `study only`.** All six strokes run on the small canvas, with the study's own settings, and you get a finished small
picture. When you like a seed, set `mode` back to **paint**: with `h3 grid` the painting starts from the same first strokes.

---

## 6. Luna-H3-ImageSampler, every field

### The fields on the face

| Field | Range | What it does |
|---|---|---|
| `mode` | paint, study only | **paint**: study, lift, painting. **study only**: all six strokes on the small canvas, nothing at full size. |
| `handover` | off, stage 1 to 5 | How many of the six strokes run on the small canvas (table below). **off**: no study, all six at full size. |
| `noise_seed` | | The study's seed. The painting uses this seed plus 1. With handover off it is the painting's own seed. |
| `sampler_study` | KSampler's list | The study's sampler. |
| `shift_study` | 0.2 to 5 | The study's shift (below). 1 is off. |
| `noise_study` | 0 to 2 | How much noise the study's sampler puts back after each stroke. 1 is normal. Grey when the sampler has no such dial. |
| `sampler_paint` | KSampler's list | The painting's sampler. |
| `shift_paint` | 0.2 to 5 | The painting's shift. 1 is off. |
| `noise_paint` | 0 to 2 | As `noise_study`, for the painting. |

**Handover**

| `handover` | Strokes on the study | Strokes on the painting |
|---|---|---|
| off | 0 | 6 |
| stage 1 | 1 | 5 |
| **stage 2** | **2** | **4** |
| stage 3 | 3 | 3 |
| stage 4 | 4 | 2 |
| stage 5 | 5 | 1 |

- A low number: the big canvas decides more, so more real detail, but she can change more.
- A high number: the small picture decides more, so she is more fixed, but more of what you see is the enlarged small picture.
- The counts hold for `h3 grid` and for `simple` at 6 steps.

**Shift**

- H3 Image goes from pure noise to the picture in six strokes at fixed noise levels. With words only it leaves noise behind on the
  late strokes: specks, hard skin, dirty hair. The shift moves the strokes between the first and the end to a higher noise level, so
  the model repaints more there. The output heads move with the strokes.

| Shift | The six noise levels |
|---|---|
| 1.00 | 1.000, 0.968, 0.888, 0.750, 0.533, 0.232 |
| 1.30 | 1.000, 0.975, 0.911, 0.796, 0.597, 0.282 |
| **1.75** | **1.000, 0.981, 0.932, 0.840, 0.666, 0.346** |

- Too much of it takes skin texture away.
- 1 leaves the model as it came, so a shift from another node stays. Any other value replaces that shift; the two never add up.
- It needs a scheduler that follows H3's grid (section 9).

**Calm** (under ▸ advanced)

- The shift moves the strokes. What words alone still leave behind after it is small: a mole, a dot on a wall, a speck in dark hair.
- `calm` tells the model, on strokes 4 to 6, that the picture is noisier than it is, so it invents less fine detail there. The stroke
  keeps its true length and its true head; only what the model is told changes.
- **0**: off. **1**: Alex240z's amounts, 0.25, 0.49 and 0.05 of the way to the stroke before. Up to 2.

| Shift 1.75 | Stroke 4 | Stroke 5 | Stroke 6 |
|---|---|---|---|
| true noise level, and `calm` 0 | 0.840 | 0.666 | 0.346 |
| told at `calm` 0.5 | 0.852 | 0.709 | 0.354 |
| told at `calm` 1 | 0.863 | 0.751 | 0.362 |
| told at `calm` 2 | 0.886 | 0.837 | 0.378 |

- It goes by stage, in both passes, so the amounts are right at every `handover`, scheduler and step count. At `handover` stage 1 and 2
  the study does not change, only the painting. Strokes 1 to 3 are never touched on the six strokes; with more steps, or with a sampler
  that looks between the strokes, it fades in over stage 3.
- Made for words only. With a picture in the conditioning (T2I, Edit) leave it at 0.
- 0 leaves the model as it came: a `calm` already on it (from ImageStudy, with `handover` off here) stays. Any other value replaces it.
- Use it in place of the lying sigmas of H3-ImageSigmaFix: that node counts strokes from where the sampler starts, and the painting
  starts at the handover, so its amounts would land on other strokes. With both on (its heads locked, as it opens), our node stops and
  says so.
- **Its price:** it repairs the skin and lowers the detail of everything else, cloth, hair and the place. Judged on real pictures on
  2026-11-30. Alex240z's advice is a lower shift when it is on, or less of it; we have not tried that yet.
- It does not take out what the words ask for (section 5).

**Noise put back**

- Only some samplers put noise back: lcm, the ancestral ones, the SDE ones, er_sde, seeds_2, seeds_3, sa_solver. For those the field is
  live.
- For the others (euler, heun, dpmpp_2m, res_multistep, deis and the rest) the field is grey and does nothing.

### The fields under ▸ advanced

| Field | Range | What it does |
|---|---|---|
| `upscaler_model` | the files found | The learned H3 upscaler that lifts the study. Not loaded with handover off. |
| `study_mp` | 1 to 16 | The study's size in megapixels, in the final shape. |
| `scheduler_study`, `steps_study` | | The study's scheduler and steps. The study runs its strokes above the handover. `h3 grid` ignores steps. |
| `scheduler_paint`, `steps_paint` | | The painting's. The painting runs its strokes below the handover. |
| `head_rule` | core, by stage | Which of H3's six output heads a stroke uses. **core**: ComfyUI's own choice. **by stage**: each stroke takes the heads of the stages it passes through, by its share in each. With euler on `h3 grid` both give the same picture. |
| `rho` | 0 to 1 | Corrects the share of the lifted study where the upscaler and the VAE disagree most. **0: off.** Above 0, wire `vae`. |
| `w_min`, `w_max` | 0 to 1 | Weakest and strongest correction inside `rho`'s share. Grey at `rho` 0. `w_min` must not be above `w_max`. |
| `calm` | 0 to 2 | Strokes 4 to 6 told a noisier level than the true one: fewer moles and specks (above). **0: off.** |

The fold says when something inside is not at its default: `▸ advanced · 2 changed`.

In API workflows four names differ: `noise_paint` is `lcm_noise`, `scheduler_paint` is `scheduler`, `steps_paint` is `steps`,
`sampler_for_paint` is `sampler`.

### The sockets

| Socket | Needed | What it is for |
|---|---|---|
| `model` | yes | The H3 Image model. LoRA and patch nodes go before it. |
| `positive` | yes | From Luna-H3-ImageConditioning. Both passes use it. There is no negative: H3 Image runs without guidance. |
| `latent` | yes | The empty final canvas, from Luna-H3-ImageConditioning. |
| `sampler_for_paint` | no | A painting sampler that is not in the menu, from any sampler node. It takes the menu's place and keeps its own noise. |
| `sampler_for_study` | no | The same for the study. |
| `positive_study` | no | Another prompt for the study alone. |
| `study_in` | no | A saved study to paint again. The study is then not run, `noise_seed` plus 1 is the painting's seed, and `handover` must be the stage it was taken at. After Save Latent and Load Latent the stage is not remembered, so set it yourself. |
| `vae` | no | The H3 Image VAE, only for `rho` above 0. |

| Output | What it is |
|---|---|
| `latent` | The finished picture. To VAE Decode. |
| `study` | The study at the handover, soft and unfinished. In `study only`, the finished small picture. Nothing comes out with one canvas. |

### Fields that disappear or go grey

- `handover` off: the study's and the lift's fields are hidden.
- `mode` study only: `handover`, the painting's and the lift's fields are hidden.
- A sampler wired to a pass: that pass's menu and noise go grey.
- A field with a wire on it always stays visible.

---

## 7. Luna-H3-ImageStudy, every field

| Field | What it does |
|---|---|
| `handover` | As in the sampler. **off**: everything passes through on `shift_paint` and `calm`, for one canvas. |
| `noise_seed` | The study's seed. Your sampler has its own. |
| `sampler_study`, `shift_study`, `noise_study` | As in the sampler. |
| `shift_paint` | The shift your sampler paints on. It is put on the `model` output. |
| ▸ `upscaler_model`, `study_mp`, `rho`, `w_min`, `w_max` | As in the sampler. |
| ▸ `scheduler`, `steps` | For the study and for the `sigmas` output. KSampler has its own. |
| ▸ `calm` | As in the sampler. It is put on the `model` output too, so any sampler paints with it. |

- The painting's sampler, seed and noise are set on your sampler, so this node has no `sampler_paint`, `noise_paint` or `head_rule`.
- Inputs `model`, `positive`, `latent`, `positive_study`, `sampler_for_study`, `study_in`, `vae`: as in the sampler.

| Output | Goes to |
|---|---|
| `model` | KSampler `model`, or a guider's. On the painting's shift and `calm`, and it starts any sampler at the handover. |
| `positive` | KSampler `positive`. Unchanged. |
| `latent` | KSampler `latent_image`. The lifted study on the final canvas. |
| `sigmas` | SamplerCustomAdvanced `sigmas`. The remaining strokes. KSampler does not need it. |
| `study` | The study at the handover, for a VAE Decode or for `study_in`. |

- KSampler Advanced that already starts at the handover, and a later pass with a lower denoise, are left as they are.
- Do not wire ImageStudy's `model` into Luna-H3-ImageSampler: the node refuses it.

---

## 8. Luna-H3-ImageConditioning, what these nodes need from it

| `mode` | What it does | `shift_study`, `shift_paint` | `calm` |
|---|---|---|---|
| **Text only** | The prompt alone. | 1.75 | 0, or up to 1 |
| T2I | The prompt with a black picture in front on the late strokes (`start` 0.25, `end` 1 is strokes 3 to 6, where a fresh node opens). | 1.75 | 0 |
| T2I, `start` 0, `end` 0.25 | The same on strokes 1 and 2: another picture than the words alone give. | Start at 1. | 0 |
| Edit | The wired pictures, with the VAE, on every stroke. | 1.75 (section 11). | 0 |

- The fault the shift and `calm` mend belongs to words alone. In Edit, and in T2I at 0.25 to 1, 1.75 painted clean (section 11). `calm` stays at 0
  with a picture.
- T2I at 0.25 to 1 keeps the words' own composition: the first two strokes run without the black picture, so at `handover` stage 2 the study is the
  study of Text only. The black picture then cleans the skin. The idea is Alex240z's.
- Its price: cheeks redden where the words ask for color in them, shadows go a little darker, hair in shadow and small prints on cloth lose some
  detail, and a small thing in the distance can change.
- In Edit give another seed than the one that painted the reference at the same size, or the picture breaks: hard outlines, cracked skin.
- When an edit is fed back as the next edit's picture, its color drifts a step towards pink each time. ComfyUI's Color Transfer (`mkl_lab`, the
  picture before as `image_ref`) held it over five pictures. Never describe the face of a person who is on a reference picture: the words are
  painted on top of it.

---

## 9. Schedulers

At 6 steps, `handover` stage 2:

| Scheduler | Follows H3's strokes | Follows the shift | Use |
|---|---|---|---|
| **h3 grid** | exactly | yes | Recommended. H3's own six strokes. Not in KSampler's list. |
| **simple**, sgm_uniform | yes, to about 0.003 | yes | Same as h3 grid in practice. For KSampler. |
| ddim_uniform | yes, plus a seventh tiny stroke | yes | Works, adds nothing. |
| beta, normal | no | yes | Strokes between H3's own; heads no longer one per stroke. |
| linear_quadratic | no | **no** | Strokes stay where they are. Leave both shifts at 1. The study gets four strokes instead of two. |
| karras, exponential, kl_optimal | no | hardly | The study gets one stroke. Not for these nodes. |

More steps than 6 is possible with any scheduler except `h3 grid`. H3 Image was trained for six, so the extra strokes share heads.

---

## 10. Reading the readout

```
study 2368x3552 (8.4 MP): euler, its noise has no dial, shift 1.75     the study: size, sampler, shift
  1.0000 h1, 0.9812 h2                                                 its strokes: noise level, and the head
handover stage 2: sigma 0.9325 -> 0.9325, lift ...                     where the study stopped -> where the painting starts
painting 3360x5024 (16.9 MP): euler, ...                               the painting
  0.9325 h3, 0.8400 h4, 0.6662 h5, 0.3458 h6                           its strokes
```

- With `calm` on, each pass has one more line: `calm 1.00: no stroke of this pass` under the study, and
  `calm 1.00: 0.8400 told 0.8631, 0.6662 told 0.7513, 0.3458 told 0.3619` under the painting: the true level, and what the model is told.
- `h1` to `h6` are H3's six heads. One head per stroke is right. `h3+h4` means a stroke runs over two stages.
- Two different numbers after `sigma` are normal when `shift_study` and `shift_paint` differ.
- The same text is in ComfyUI's console, marked `[Luna-H3-Image]`.

---

## 11. What was tested

- Painted 2026-11-29 on an RTX 4090 with these nodes: 78 pictures, seed 999, nearly all in Text only.
- **The settings in section 2** are the ones kept at the end: 16 MP in 2:3, 16:9 and 4:5, on a queen's close-up (several wordings) and a
  car selfie. `handover` stage 3 was painted with them too.
- **The settings in section 3** (with euler_ancestral on KSampler, simple) gave one picture.
- Seen on the way:
  - euler on both passes with shift 1: hard, older skin, specks at the eye.
  - lcm on both passes with `shift_paint` 1.75: smooth like plastic, no skin texture.
  - `study_mp` 4, 6, 8 and 16 were tried for a 16 MP picture; 8 was kept.
- Checked by tests on a small CPU model: both nodes give the same picture; the study is the same for every final size; every stroke gets
  one head at every handover; handover off is ComfyUI's own sampler, bit for bit; `calm` tells each stroke Alex240z's amount at every
  handover and under both head rules, and at 0 the picture is the one without the dial, bit for bit.

- Painted 2026-11-30, 5024 x 3360, with the settings of section 2:
  - **The words.** One portrait prompt with "a fine natural grain, soft down along the jaw, one small mole": eight pictures, eight seeds, `calm` 0,
    0.5 and 1, crusty skin in all eight. The same prompt with "her ivory skin is alive" in its place: four pictures on one other seed, `calm` 1,
    clean. The two groups do not share a seed.
  - **Edit with a study.** The last picture and one or two references (a person's sheet, an empty room), `handover` stage 2, shift 1.75 on both
    passes, `calm` 0, a new seed each time: the same woman, the same room and clean skin over five pictures, once with the camera turned around.
    What an edit had changed in the room, a door left open, fell back to the room's reference.
  - **The black picture in T2I.** Three prompts (the queen's close-up; a woman at a window and a market at 5472 x 3072), one seed each, shift 1.75 on both passes: words only,
    0 to 0.25 and 0.25 to 1. At 0.25 to 1 the composition and the person held in all three, and the skin of the two close faces came clean; in the
    market, whose words ask for creases, little changed. At 0 to 0.25 all three were other pictures: the queen's skin rougher, the market's woman
    cut at the feet, light and objects often richer.

Not tested yet: T2I at 0.25 to 1 on other seeds, with lcm, at shift 1, or against `calm`; `calm` against 0 on one seed, `calm` with a lower shift, finals other than about 16 MP, `rho` above 0, a LoRA, a picture from another model (VAE Encode) in
`study_in`. On 2026-11-29 only one seed was used.

---

## 12. If it stops

| Message | Fix |
|---|---|
| `no H3 latent upscaler found` | Put the upscaler file in `models/latent_upscale_models` and restart, or set `handover` to off. The file name must start with `minimax_h3_latent_upscaler_3d` or `minimax_h3_latent_upscaler_2d`. |
| `needs a MiniMax H3 Image checkpoint` | The model is not H3 **Image**. Load `minimax_h3_image_...`. |
| `takes one empty H3 Image latent` | One picture at a time, from Luna-H3-ImageConditioning. No batch. |
| `does not take a noise mask` | Set `handover` to off. |
| `this one already holds a picture` | `latent` must be the empty canvas. A study goes to `study_in`. |
| `study_in was taken at stage N and handover says stage M` | Set `handover` to stage N. |
| `study_in is wired but handover is off` | Set `handover` to the study's stage, or unwire `study_in`. |
| `study_in holds a finished small picture` | It came from `study only`. Decode it and use it in Luna-H3-ImageConditioning's Edit. |
| `study_in is not smaller than the final canvas` | Make the final larger. |
| `study only paints its own study; unwire study_in` | Unwire it, or set `mode` to paint. |
| `rho above 0 corrects the lift through the VAE` | Wire `vae`, or set `rho` to 0. |
| `this model comes from Luna-H3-ImageStudy` | Wire the model from before ImageStudy. Use one node or the other. |
| `the sampler starts part-way above the handover` | KSampler `denoise` back to 1. |
| `the sampler got an empty latent` | Wire ImageStudy's `latent` into KSampler, not the conditioning's. |
| `the study's schedule must descend`, `the painting's schedule must descend` | That scheduler repeats a noise level at this step count. Use `h3 grid` or `simple` at 6. |
| `the study has no stroke before stage N`, `the painting has no stroke after stage N` | Too few steps for that handover. Use `h3 grid`, or 6 steps. |
| `this sampler reported no prediction` | Choose another `sampler_study`. |
| `head_rule 'by stage' cannot reach the model's final layer` | Set `head_rule` to core. |
| `calm cannot reach the model's final layer` | Another node patches the model's output layer (H3-ImageSigmaFix with its lies on does). Set `calm` to 0, or remove that node. |
| `Take calm off this model` | The model carries `calm` from a Luna-H3-ImageStudy before it, and another node patches the output layer. Remove one of the two. |
| `calm is for H3 Image's six strokes` | The checkpoint has another number of strokes. Set `calm` to 0. |
| The readout says `one canvas` and you wanted a study | The final is not larger than the study. Lower `study_mp` or raise the size. |

---

## Credits

- The shift of H3 Image's own grid, and `calm` (the per-step lying sigmas and their amounts): the ideas of Alex240z's
  [H3-ImageSigmaFix](https://github.com/Alex240z/H3-ImageSigmaFix). The code is ours.
- The latent upscaler: [LBH-123-AI](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler).
- The lift: the SelfLift paper, arXiv:2609.02036.
- The black picture on the late strokes: Alex240z's idea. The black picture of the T2I mode itself: Kijai's "text with empty image", from [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) (see `THIRD_PARTY_NOTICES.md`).
- The H3 Image model: MiniMax.
