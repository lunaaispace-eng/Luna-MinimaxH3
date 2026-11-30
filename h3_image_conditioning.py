"""Luna-H3-ImageConditioning — the prompt and canvas for MiniMax H3 Image, text to image and editing, on one switch.

Text only is ComfyUI's own MiniMaxH3ImageConditioning with no picture, which is MiniMax's own text to image.

T2I puts a black picture's rows in front of the prompt's rows on a range of the six steps. MEASURED 2026-11-28 on one
portrait prompt at 16 MP, same seed, size and words, steps 1 and 2: the bare prompt came out harder, and the rows alone
took that away (moving the prompt to their place, or keeping only the words that have read the picture, gave the hard
picture back). The node makes those rows itself and nothing is wired for them.

The range opens on steps 3 to 6 (the user, 2026-11-30; the idea is Alex240z's): steps 1 and 2 are words only and decide
the composition and the person. MEASURED 2026-11-30 on three prompts, one seed each, 16 MP, Luna-H3-ImageSampler at
handover stage 2, euler, shift 1.75: the study is words only bit for bit, the composition held, and the skin of the two
close faces came clean. On steps 1 and 2 the same three came out as other pictures.

Edit hands the real pictures to ComfyUI's own MiniMaxH3ImageConditioning and changes nothing in it.

The black rows follow Kijai's "text with empty image" (ComfyUI-KJNodes, MiniMaxH3PromptWeight; THIRD_PARTY_NOTICES.md):
a 512 x 512 picture encoded alone, its rows put in front of the separately encoded prompt, on a range of the schedule.
The encoder reads left to right, so those rows are the same in front of any prompt.
"""

from __future__ import annotations

import torch

from comfy_api.latest import io
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning

TEXT, T2I, EDIT = "Text only", "T2I", "Edit"   # saved graphs and Luna Studio hold these names
MODES = [TEXT, T2I, EDIT]
BLACK_SIZE = 512
T2I_SIZE = 4096            # H3 Image's own square, about 16 MP, when width or height is 0 (Text only and T2I)
STEPS = 6                  # H3 Image's steps; a range point p is the step p * 6 (MiniMaxH3ImageModelSampling)
DEFAULT_START, DEFAULT_END = 0.25, 1.0   # steps 3 to 6 (the user, 2026-11-30)
MISSING = object()


def steps_in(start: float, end: float) -> list[int]:
    """The steps, counted from 1, that lie in the range."""
    return [i + 1 for i in range(STEPS) if start - 1e-9 <= i / STEPS <= end + 1e-9]


def range_text(start: float, end: float) -> str:
    inside = steps_in(start, end) if end > start else []
    if not inside:
        return "no black picture, plain prompt on all 6 steps"
    steps = f"step {inside[0]}" if len(inside) == 1 else f"steps {inside[0]} to {inside[-1]}"
    return f"black picture on {steps} of 6"


def black_rows(clip):
    """The black picture's rows and their tags, as (rows [1, N, C], tags [N])."""
    tokens = clip.tokenize("", images=[torch.zeros(1, BLACK_SIZE, BLACK_SIZE, 3)], picture_label="Picture %d: ")
    rows, extra = clip.encode_from_tokens_scheduled(tokens)[0]
    return rows, extra["minimax_token_tags"]


def with_rows(cond, rows, tags, start: float, end: float) -> list:
    """The prompt with the black rows in front on start -> end, and the plain prompt on the rest of the schedule."""
    out = []
    for c, d in cond:
        both = torch.cat([rows.to(device=c.device, dtype=c.dtype), c], dim=1)
        both_tags = torch.cat([tags, d["minimax_token_tags"]])
        out.append([both, {**d, "minimax_token_tags": both_tags, "start_percent": start, "end_percent": end}])
        if start > 0.0:
            out.append([c, {**d, "start_percent": 0.0, "end_percent": start}])
        if end < 1.0:
            out.append([c, {**d, "start_percent": end, "end_percent": 1.0}])
    return out


def wired_pictures(images) -> dict:
    """The pictures that arrived, under their socket names; an empty or bypassed loader sends none."""
    return {name: image for name, image in (images or {}).items() if image is not None}


def wired_names(images) -> list[str]:
    """The execution keys of the picture sockets whose wire has not run yet. check_lazy_status gets the group as
    {name: (value, key)}, and as ({}, key) when nothing is wired."""
    if not isinstance(images, dict):
        return []
    return [pair[1] for pair in images.values() if isinstance(pair, tuple) and len(pair) == 2 and pair[0] is None]


DESCRIPTION = """\
The prompt and the canvas for MiniMax H3 Image, for text to image and for editing. The wires stay plugged in; mode chooses.

Text only: the prompt alone, on every step, the way MiniMax's own text to image works. Pictures and VAE stay wired and are not read.

T2I: the prompt, with a black picture in front of it on part of the steps. The node makes that picture itself. start and end set the range. 0.25 to 1, where it opens, is steps 3 to 6: the first two steps decide the composition and the person from the words alone, and the late steps paint cleaner skin. In its test at 16 MP the skin of close faces came clean; the price was redder cheeks where the words ask for color in them, darker shadows, and some fine detail in hair and cloth. 0 to 0.25 is steps 1 and 2: another picture than the words alone give, often darker and richer. 0 to 1 is all six. end at or below start is the plain prompt. Pictures and VAE stay wired and are not read.

Edit: the wired pictures, read by the text encoder and held as reference latents by the VAE, on every step. The prompt names them <Picture 1>, <Picture 2> and so on. The black picture and the range are off. Give the edit another seed than the one that painted a reference of the same size: on that same noise H3 Image breaks the picture.

Set width and height from Luna-ImageResolution. Sample with Luna-H3-ImageSampler, or KSampler with lcm, simple, 6 steps, cfg 1.
"""


class LunaH3ImageConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Luna-H3-ImageConditioning",
            display_name="Luna-H3-ImageConditioning",
            category="Luna-MinimaxH3",
            description=DESCRIPTION,
            inputs=[
                io.Clip.Input("clip", tooltip="The MiniMax H3 text encoder, from Load CLIP (type minimax)."),
                io.Combo.Input("mode", options=MODES, default=T2I,
                               tooltip="Text only: the prompt alone. T2I: the prompt with the node's own black picture "
                                       "in front. Edit: the wired pictures. Nothing has to be unplugged to change it."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True,
                                tooltip="The words. In Edit they name the pictures, <Picture 1>, <Picture 2>."),
                io.Int.Input("width", default=0, min=0, max=16384, step=32,
                             tooltip="From Luna-ImageResolution's width. 0: 4096 in Text only and T2I, image 1's own "
                                     "width in Edit."),
                io.Int.Input("height", default=0, min=0, max=16384, step=32,
                             tooltip="From Luna-ImageResolution's height. 0: 4096 in Text only and T2I, image 1's own "
                                     "height in Edit."),
                io.Float.Input("start", default=DEFAULT_START, min=0.0, max=1.0, step=0.01,
                               tooltip="T2I: where the black picture comes in, as a part of the schedule. 0.25: from "
                                       "step 3, after the composition is set. 0: from step 1."),
                io.Float.Input("end", default=DEFAULT_END, min=0.0, max=1.0, step=0.01,
                               tooltip="T2I: where the black picture goes out. 1: after the last step. 0.25: after step "
                                       "2."),
                io.Vae.Input("vae", optional=True, lazy=True,
                             tooltip="Edit: the H3 Image VAE, from Load VAE. It holds the pictures as reference "
                                     "latents."),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("image", lazy=True, tooltip="Edit: a picture, <Picture n> in the prompt; the "
                                                                     "first is the picture to edit."),
                    prefix="image_", min=0, max=16)),
            ],
            outputs=[
                io.Conditioning.Output("positive", tooltip="To Luna-H3-ImageSampler's positive, or KSampler's."),
                io.Latent.Output("latent", tooltip="The empty canvas. To Luna-H3-ImageSampler's latent, or KSampler's "
                                                   "latent_image."),
                io.String.Output("info", tooltip="What the node is doing: Text only, T2I with its range, or Edit "
                                                 "with its pictures."),
            ],
        )

    @classmethod
    def check_lazy_status(cls, clip, mode, prompt, width, height, start, end, vae=MISSING, images=None):
        if mode != EDIT:
            return []                       # the wired pictures and VAE are not even loaded
        return (["vae"] if vae is None else []) + wired_names(images)

    @classmethod
    def execute(cls, clip, mode, prompt, width, height, start, end, vae=None, images=None) -> io.NodeOutput:
        if mode == EDIT:
            pictures = wired_pictures(images)
            if not pictures:
                raise ValueError("Luna-H3-ImageConditioning: mode is Edit but no picture arrives. Wire a picture that "
                                 "is not bypassed, or set mode to Text only or T2I.")
            if vae is None:
                raise ValueError("Luna-H3-ImageConditioning: Edit needs the VAE wired, so H3 Image holds the pictures.")
            cond, latent = MiniMaxH3ImageConditioning.execute(clip, prompt, width, height, vae=vae,
                                                              images=pictures).result
            info = f"Edit, {len(pictures)} picture{'s' if len(pictures) > 1 else ''}"
            if "<picture" not in prompt.lower():
                info += ". The prompt names no <Picture 1>, so H3 Image is not told what to keep."
            return io.NodeOutput(cond, latent, info)
        cond, latent = MiniMaxH3ImageConditioning.execute(clip, prompt, width or T2I_SIZE, height or T2I_SIZE).result
        if mode == TEXT:
            return io.NodeOutput(cond, latent, "Text only, the plain prompt on all 6 steps")
        if end > start:
            cond = with_rows(cond, *black_rows(clip), start, end)
        return io.NodeOutput(cond, latent, "T2I, " + range_text(start, end))
