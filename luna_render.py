"""Luna-H3-Render — what the next run does: both passes, a draft, or the final of a draft.

The choice goes to Luna-H3-Sampler over one wire; the three buttons and the list of drafts are web/luna_h3_render.js.
The drafts are files (luna_drafts.py).
"""

from __future__ import annotations

from comfy_api.latest import io

if __package__:
    from . import luna_drafts
else:
    import luna_drafts

MODES = ["full", "draft", "finalize"]
RenderType = io.Custom("LUNA_H3_RENDER")

DESCRIPTION = """\
Three buttons for Luna-H3-Sampler. A click sets the choice and starts the run; the lit button is also what ComfyUI's own Run does.

Full render: both passes, as without this node.

Draft: pass 1 alone, run to its end. It gives a small video with its finished sound, in the save node you already have, in about the time pass 1 takes. The draft is saved with its prompt, pictures, seed, size and length, and stays after ComfyUI restarts. The newest 20 are kept; saving one more deletes the oldest. A 4K upscale (Luna-RelayVSR) is left out of a draft, even when its switch is on.

Finalize: pass 2 alone, on the draft named under the buttons: the newest, or the one you pick from the list. Prompt, pictures, seed, size, length and sound come from the draft, whatever the canvas says now. The model, pass 2's LoRA, sampler, steps and shifts, the upscaler and the VAE come from the canvas. The text encoder and the pictures are not run again, nor is an LLM node when the save node takes its prompt_text from here.

finalize_strength is how much Finalize may change the draft, as denoise on a KSampler. 0.3 stays close to the draft. 0.5 is where pass 2 starts in the DMAD recipes: more new detail, and faces and small movements may move away from the draft.

Connect render to Luna-H3-Sampler.render. For the text file beside the video, connect your prompt text to prompt_text, and prompt_text here to Luna-SaveVideo.prompt_text: a final then gets its draft's own prompt. With an external song, keep the same song and start between a draft and its final.

For one clip. In a chain of clips (low_res_head connected) use Full render. In a Luna-H3-ShotList film: a scene that starts fresh, on This scene, with the draft picked by name; the final is a take of that scene, a draft never is.
"""


class LunaH3Render(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Luna-H3-Render",
            display_name="Luna-H3-Render",
            category="Luna-MinimaxH3",
            description=DESCRIPTION,
            inputs=[
                io.Combo.Input(
                    "mode",
                    options=MODES,
                    default="full",
                    tooltip="What the run does. full: both passes. draft: pass 1 alone, finished and saved. finalize: pass 2 alone, on a saved draft. The buttons set it.",
                ),
                io.String.Input(
                    "draft",
                    default=luna_drafts.NEWEST,
                    tooltip="The draft Finalize uses: newest, or a draft's name. The list under the buttons sets it.",
                ),
                io.Float.Input(
                    "finalize_strength",
                    default=0.3,
                    min=0.05,
                    max=1.0,
                    step=0.05,
                    tooltip="How much Finalize may change the draft, as denoise on a KSampler. 0.3 stays close to it, 0.5 is where pass 2 starts in the DMAD recipes. Full render and Draft ignore it.",
                ),
                io.String.Input(
                    "prompt_text",
                    optional=True,
                    lazy=True,
                    force_input=True,
                    tooltip="Optional: the prompt as text, from the node that gives it to the save node now. It is saved with a draft. Finalize does not ask for it.",
                ),
            ],
            outputs=[
                RenderType.Output("render", tooltip="The choice. Connect it to Luna-H3-Sampler.render."),
                io.String.Output(
                    "prompt_text",
                    tooltip="The prompt of this video: what came in, or in Finalize the draft's own. Connect it to Luna-SaveVideo.prompt_text.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, mode="full", draft=luna_drafts.NEWEST, **_kwargs):
        """`newest` is another draft after each Draft, so ComfyUI must not hand out the last final again; nor the last
        draft when its file was never saved or is gone."""
        if mode == "draft":
            return f"lost {luna_drafts.lost()}"
        if mode != "finalize":
            return ""
        try:
            return luna_drafts.resolve(draft)
        except ValueError as error:     # said when the node runs
            return str(error)

    @classmethod
    def check_lazy_status(cls, mode="full", **kwargs):
        # An unconnected input is absent; None means connected and not evaluated yet.
        if mode != "finalize" and "prompt_text" in kwargs and kwargs["prompt_text"] is None:
            return ["prompt_text"]
        return []

    @classmethod
    def execute(cls, mode, draft, finalize_strength, prompt_text=None):
        if mode not in MODES:
            raise ValueError(f"Luna-H3-Render: mode must be one of {', '.join(MODES)}, got {mode!r}")
        text, name = prompt_text or "", ""
        if mode == "finalize":
            name = luna_drafts.resolve(draft)
            text = luna_drafts.draft_info(name).get("prompt_text") or ""
        choice = {"mode": mode, "draft": name, "strength": float(finalize_strength), "prompt_text": text}
        return io.NodeOutput(choice, text)
