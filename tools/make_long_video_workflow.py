"""Make `H3 Luna Long Video.json` from the user's `H3 Luna Sampler_Main.json`.

    python tools\\make_long_video_workflow.py <Main.json> <out.json> [--force]

Reads Main, never writes it. The long video is the clip chain (Luna-MetaBatch, Luna-H3-Chain, -ChainContinue, -ChainRemember,
-ChainJoin) around Main's own models, LoRAs, loader, writer, Reference to Video, song lock and Sampler, with Main's values:
  Canvas frames -> Luna-MetaBatch -> Luna-H3-Chain (clips, prompts, name, carry_on) -> everything that changes per clip
  Audio switch -> Luna-H3-Chain song_locked, RefsOut song and both If/Else nodes, so one switch is song or H3's own sound
  reference cards -> RefsOut -> Reference to Video, in every clip; the clip's start picture (Luna-H3-AssetLoader
  start_picture) -> Luna-H3-GuideClip (the text encoder sees it) and ChainContinue (it stands after the lock, or on frame 0)
  If/Else latent -> ChainContinue -> Luna-H3-Sampler -> ChainRemember -> decode -> ChainJoin -> two Luna-SaveVideo: the
  long video (meta_batch) and each clip when it is done
Left out of Main: RefMods, interpolation, watermark, RelayVSR and their switches (they run on the finished video) and the
rgthree Seed (Luna-H3-Chain has the seed). Main's prompt text, pictures and sounds are not copied: the Asset Loader is
empty and the prompts are one example.
Nodes of Main are found by type and title, not by number. Prints what it did.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import uuid
from pathlib import Path

NAME = "long video"
SECONDS, CLIPS, OVERLAP = 8, 4, 39
PROMPTS = """Clip 1: what happens, who, where.
---
Clip 2: it carries on from clip 1.
--- fresh
Clip 3: a new scene, cut to.
---
Clip 4: it carries on from clip 3."""
NOTE = """## Long video

1. **Luna-H3-Canvas**: the size, and the length of one clip.
2. **easy positive**: one prompt per clip, with a line of dashes before each:
   - `---` the clip carries on from the clip before
   - `--- fresh` a new scene, cut to
   - `--- picture 2` carries on, and goes to picture card 2 right after the join: the card sets the new scene
   - `--- fresh, picture 2` cuts to picture card 2
3. **Luna-H3-AssetLoader**: the reference cards (she, the place) stay in every clip. A start picture that is not a reference: set its card to keyframe. A song if you want one.
4. **Prompt** OFF: H3 gets your prompts word for word. ON: the LLM writes each clip from your text, the clips before and the last frame. Write times from the first frame that is seen of a clip.
5. **Luna-H3-Chain**: `clips` (how many) and `name` (a new name for a new video).
6. **Audio**: ON = the song, OFF = H3's own sound.
7. Queue once.

Stopped, or one clip failed? Turn `carry_on` on in Luna-H3-Chain and queue again. The clips already made are not made again.

To make clip 4 and everything after it again: `carry_on` on, `clips_already_made` 3. Set it back to 0 after.

Saved in `output/MMH3_Long`: the whole video. In `output/MMH3_Long/clips`: each clip as it is made.

H3's own sound joins exactly at 5.9, 8, 10.1, 12.3 and 14.4 s; other lengths move it 8 ms per join.

Clip length x clips, minus the 39 shared frames of every clip that carries on: 3 clips of 8 s give 20.8 s."""

KEEP = [  # (type, title) of Main's nodes that go over, by the name used below
    ("unet", "UNETLoader", None, "MiniMaxH3"), ("attention", "ModelAttentionBackend", None, None),
    ("chunk", "MiniMaxChunkFeedForward", None, None), ("lowvram", "MiniMaxLowVRAMAttention", None, None),
    ("sparse", "BlockSparseAttention", None, None), ("preview", "ModelPreviewOverrideKJ", None, None),
    ("loras", "Lora Loader (LoraManager)", None, None), ("triggers", "TriggerWord Toggle (LoraManager)", None, None),
    ("clip", "CLIPLoader", None, None), ("video_vae", "VAELoader", None, "video_vae"),
    ("audio_vae", "VAELoader", None, "audio_vae"), ("canvas", "Luna-H3-Canvas", None, None),
    ("loader", "Luna-H3-AssetLoader", None, None), ("refs", "Luna-H3-RefsOut", None, None),
    ("text", "easy positive", None, None), ("writer_on", "PrimitiveBoolean", "Prompt:", None),
    ("audio_on", "PrimitiveBoolean", "Audio:", None), ("writer", "Luna-LLMPrompt", None, None),
    ("text_sw", "ComfySwitchNode", "LLM/Manual", None), ("join_text", "JoinStrings", None, None),
    ("shown", "ShowText|pysssss", None, None), ("r2v", "MiniMaxH3ReferenceToVideo", None, None),
    ("purge", "LayerUtility: PurgeVRAM V2", None, None), ("zero", "ConditioningZeroOut", None, None),
    ("split_empty", "LTXVSeparateAVLatent", None, "r2v"), ("encode", "LTXVAudioVAEEncode", None, None),
    ("mask", "SolidMask", None, None), ("set_mask", "SetLatentNoiseMask", None, None),
    ("concat", "LTXVConcatAVLatent", None, None), ("latent_sw", "ComfySwitchNode", "If/Else: latent", None),
    ("sampler_low", "KSamplerSelect", None, "sampler_low"), ("sampler_high", "KSamplerSelect", None, "sampler_high"),
    ("sampler", "Luna-H3-Sampler", None, None), ("split", "LTXVSeparateAVLatent", None, "sampler"),
    ("decode", "VAEDecode", None, None), ("decode_audio", "VAEDecodeAudio", None, None),
    ("audio_sw", "ComfySwitchNode", "If/Else: saved audio", None), ("save", "Luna-SaveVideo", None, None),
    ("timer", "PixaromaRunTimer", None, None),
]


class Graph:
    """A workflow being built: nodes by a name of ours, links made by socket name."""

    def __init__(self, main):
        self.main = main
        self.main_by_id = {n["id"]: n for n in main["nodes"]}
        self.nodes, self.links, self.groups = {}, [], []
        self.log = []

    # ------------------------------------------------------------------ taking nodes out of Main
    def feeds(self, node):
        """The socket names a Main node's outputs go to."""
        ids = {i for o in node.get("outputs") or [] for i in o.get("links") or []}
        return {self.main_by_id[l[3]]["inputs"][l[4]]["name"] for l in self.main["links"] if l[0] in ids}

    def source_types(self, node):
        ids = {i.get("link") for i in node.get("inputs") or []}
        return {self.main_by_id[l[1]]["type"] for l in self.main["links"] if l[0] in ids}

    def find(self, type_, title, hint):
        found = [n for n in self.main["nodes"] if n["type"] == type_
                 and (title is None or str(n.get("title") or "").startswith(title))]
        if hint == "MiniMaxH3":
            found = [n for n in found if str(n["widgets_values"][0]).startswith("MiniMaxH3")]
        elif hint in ("video_vae", "audio_vae"):
            found = [n for n in found if hint in str(n["widgets_values"][0])]
        elif hint in ("sampler_low", "sampler_high"):
            found = [n for n in found if hint in self.feeds(n)]
        elif hint == "r2v":
            found = [n for n in found if "MiniMaxH3ReferenceToVideo" in self.source_types(n)]
        elif hint == "sampler":
            found = [n for n in found if "Luna-H3-Sampler" in self.source_types(n)]
        if len(found) != 1:
            sys.exit(f"Main: expected one {type_} {title or hint or ''}, found {len(found)}")
        return found[0]

    def take(self, name, type_, title, hint):
        node = copy.deepcopy(self.find(type_, title, hint))
        for i in node.get("inputs") or []:
            i["link"] = None
        for o in node.get("outputs") or []:
            o["links"] = []
        node["flags"] = {k: v for k, v in (node.get("flags") or {}).items() if k != "pinned"}
        self.nodes[name] = node

    # ------------------------------------------------------------------ new nodes
    def add(self, name, type_, sockets, widgets, outputs, source=None):
        """sockets: (name, type, optional). widgets: (name, type, value), in the order the node shows them; a seed's
        control_after_generate is a value of its own without a socket (type None)."""
        node = {"id": max([n["id"] for n in self.nodes.values()] + [self.main["last_node_id"]]) + 1, "type": type_,
                "pos": [0, 0], "size": [300, 100], "flags": {}, "order": 0, "mode": 0,
                "inputs": [dict({"localized_name": n, "name": n, "type": t, "link": None}, **({"shape": 7} if opt else {}))
                           for n, t, opt in sockets]
                + [{"localized_name": n, "name": n, "type": t, "widget": {"name": n}, "link": None}
                   for n, t, _ in widgets if t],
                "outputs": [{"localized_name": n, "name": n, "type": t, "links": []} for n, t in outputs],
                "properties": {"Node name for S&R": type_}, "widgets_values": [v for _, _, v in widgets],
                "widgets_values_named": {n: v for n, _, v in widgets}}
        self.nodes[name] = node
        self.log.append(f"added {type_} #{node['id']}")
        return node

    def values(self, name, **values):
        """Set widget values by name, in both copies the frontend keeps."""
        node = self.nodes[name]
        named = node.setdefault("widgets_values_named", {})
        names = list(named)
        for key, value in values.items():
            if key not in named:
                # A widget the node gained after Main was saved: it comes last, as it does on the node.
                names.append(key)
                node["widgets_values"].append(value)
            else:
                node["widgets_values"][names.index(key)] = value
            named[key] = value

    def wire(self, src, out, dst, inp, **kw):
        a, b = self.nodes[src], self.nodes[dst]
        slot = next((k for k, o in enumerate(a["outputs"]) if o["name"] == out), None)
        if slot is None:
            sys.exit(f"{a['type']} has no output {out}")
        target = next((i for i in b["inputs"] if i["name"] == inp), None)
        if target is None:
            if kw.get("new") is None:
                sys.exit(f"{b['type']} has no input {inp}")
            target = {"localized_name": inp, "name": inp, "type": kw["new"], "shape": 7, "link": None}
            b["inputs"].insert(sum(1 for i in b["inputs"] if not i.get("widget")), target)
            for l in self.links:
                if l[3] == b["id"]:
                    l[4] = next(k for k, i in enumerate(b["inputs"]) if i["link"] == l[0])
        if target["link"] is not None:
            sys.exit(f"{b['type']} {inp} is wired twice")
        n = len(self.links) + 1
        self.links.append([n, a["id"], slot, b["id"], b["inputs"].index(target), a["outputs"][slot]["type"]])
        a["outputs"][slot]["links"].append(n)
        target["link"] = n

    def place(self, title, color, box, **nodes):
        x, y, w, h = box
        self.groups.append({"id": len(self.groups) + 1, "title": title, "bounding": [x, y, w, h], "color": color,
                            "font_size": 24, "flags": {}})
        for name, (dx, dy, *size) in nodes.items():
            node = self.nodes[name]
            node["pos"] = [x + dx, y + dy]
            if size:
                node["size"] = list(size)

    def finish(self):
        """Execution order for the frontend, and the file."""
        ids = {n["id"] for n in self.nodes.values()}
        need = {i: {l[1] for l in self.links if l[3] == i} for i in ids}
        order, done = 0, set()
        while len(done) < len(ids):
            ready = sorted(i for i in ids - done if need[i] <= done)
            if not ready:
                sys.exit("the graph has a cycle")
            for i in ready:
                next(n for n in self.nodes.values() if n["id"] == i)["order"] = order
                order += 1
            done |= set(ready)
        extra = {k: v for k, v in self.main.get("extra", {}).items() if k in ("frontendVersion", "VHS_latentpreview",
                                                                               "VHS_latentpreviewrate", "VHS_MetadataImage",
                                                                               "VHS_KeepIntermediate")}
        extra["ds"] = {"scale": 0.3, "offset": [200, 600]}
        return {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, "luna-h3-long-video")), "revision": 0,
                "last_node_id": max(ids), "last_link_id": len(self.links), "nodes": list(self.nodes.values()),
                "links": self.links, "groups": self.groups, "config": {}, "extra": extra,
                "version": self.main.get("version", 0.4)}


def build(main, pictures=()):
    g = Graph(main)
    for entry in KEEP:
        g.take(*entry)

    g.add("note", "MarkdownNote", [], [("text", None, NOTE)], [])
    g.add("batch", "Luna-MetaBatch", [], [("frames_per_batch", "INT", 192)], [("meta_batch", "VHS_BatchManager")])
    g.add("chain", "Luna-H3-Chain",
          [("meta_batch", "VHS_BatchManager", False), ("first_prompt", "STRING", True), ("later_prompt", "STRING", True)],
          [("clips", "INT", CLIPS), ("seed", "INT", 12345), ("control_after_generate", None, "fixed"),
           ("song_locked", "BOOLEAN", False), ("clips_already_made", "INT", 0), ("prompts", "STRING", ""),
           ("name", "STRING", NAME), ("carry_on", "BOOLEAN", False)],
          [("chain", "LUNA_H3_CHAIN"), ("seed", "INT"), ("clip", "INT"), ("frames", "INT"), ("seconds", "FLOAT"),
           ("prompt", "STRING"), ("is_first_clip", "BOOLEAN"), ("context", "STRING"), ("last_frame", "IMAGE"),
           ("fresh", "BOOLEAN"), ("scene", "INT")])
    g.add("continue", "Luna-H3-ChainContinue",
          [("chain", "LUNA_H3_CHAIN", False), ("overlap", "INT", False), ("latent", "LATENT", False),
           ("first_image", "IMAGE", True), ("vae", "VAE", True), ("positive", "CONDITIONING", True),
           ("positive_low", "CONDITIONING", True)],
          [("name", "STRING", "chain"), ("keep_look_of_clip_1", "BOOLEAN", False), ("picture_after", "INT", 0)],
          [("latent", "LATENT"), ("low_res_head", "LATENT"), ("start_image", "IMAGE"), ("positive", "CONDITIONING"),
           ("positive_low", "CONDITIONING")])
    g.add("remember", "Luna-H3-ChainRemember",
          [("chain", "LUNA_H3_CHAIN", False), ("overlap", "INT", False), ("latent", "LATENT", False),
           ("low_res_latent", "LATENT", True)],
          [("name", "STRING", "chain"), ("save_whole_clip", "BOOLEAN", True)],
          [("saved", "LUNA_H3_CHAIN_SAVED"), ("latent", "LATENT")])
    g.add("join", "Luna-H3-ChainJoin",
          [("chain", "LUNA_H3_CHAIN", False), ("overlap", "INT", False), ("images", "IMAGE", False),
           ("audio", "AUDIO", False), ("saved", "LUNA_H3_CHAIN_SAVED", False)], [],
          [("images", "IMAGE"), ("audio", "AUDIO"), ("clip_audio", "AUDIO")])
    g.add("guide_clip", "Luna-H3-GuideClip",
          [("clip", "CLIP", False), ("guide", "LUNA_H3_GUIDE", True), ("image", "IMAGE", True)],
          [("width", "INT", 1920), ("height", "INT", 1088)], [("clip", "CLIP")])
    g.nodes["save_clip"] = copy.deepcopy(g.nodes["save"])
    g.nodes["save_clip"]["id"] = max(n["id"] for n in g.nodes.values()) + 1
    outs = g.nodes["loader"]["outputs"]   # a Main saved before start_picture
    if outs[-1]["name"] != "start_picture":
        outs.append({"localized_name": "start_picture", "name": "start_picture", "type": "IMAGE", "links": []})

    # --- settings that differ from Main
    g.values("canvas", duration_seconds=SECONDS, interpolation_enabled=False)
    media = json.loads(g.nodes["loader"]["widgets_values_named"].get("media_state") or "{}")
    media = {"settings": dict(media.get("settings") or {}, overlap=OVERLAP)}   # the cards stay with Main's video
    g.values("loader", media_state=json.dumps(media, separators=(",", ":")), image_paths="\n".join(pictures), asset_state="",
             image_count=max(1, len(pictures)))
    g.values("text", positive=PROMPTS)
    g.values("audio_on", value=False)
    for name in ("audio_sw", "latent_sw"):
        g.values(name, switch=False)
    g.nodes["shown"]["widgets_values"], g.nodes["shown"]["widgets_values_named"] = [""], {"text_0": ""}
    g.values("sampler", control_after_generate="fixed")
    g.values("save", pingpong=False, filename_prefix="Long", output_path="MMH3_Long")
    g.values("save_clip", pingpong=False, filename_prefix="Clip", output_path="MMH3_Long/clips", save_first_frame=False,
             save_last_frame=False)

    # --- models, as in Main
    for a, b in (("unet", "attention"), ("attention", "chunk"), ("chunk", "lowvram"), ("lowvram", "sparse"),
                 ("sparse", "preview"), ("preview", "loras"), ("loras", "sampler")):
        out = next(o["name"] for o in g.nodes[a]["outputs"] if o["type"] == "MODEL")
        g.wire(a, out, b, "model")
    g.wire("canvas", "frames", "preview", "preview_frames")
    g.wire("loras", "trigger_words", "triggers", "trigger_words")
    # --- the clips
    g.wire("canvas", "frames", "batch", "frames_per_batch")
    g.wire("batch", "meta_batch", "chain", "meta_batch")
    g.wire("text", "positive", "chain", "prompts")
    g.wire("audio_on", "BOOLEAN", "chain", "song_locked")
    # --- pictures and song
    g.wire("canvas", "seconds", "loader", "seconds")
    g.wire("chain", "chain", "loader", "chain")
    g.wire("loader", "refs", "refs", "refs")
    g.wire("audio_on", "BOOLEAN", "refs", "song")
    # --- the prompt of this clip
    g.wire("chain", "prompt", "writer", "user_prompt")
    g.wire("chain", "context", "writer", "context")
    g.wire("chain", "last_frame", "writer", "image")
    for a, b in (("width", "width"), ("height", "height"), ("frames", "frames")):
        g.wire("canvas", a, "writer", b)
    g.wire("loader", "refs", "writer", "refs")
    g.wire("writer_on", "BOOLEAN", "text_sw", "switch")
    g.wire("chain", "prompt", "text_sw", "on_false")
    g.wire("writer", "positive", "text_sw", "on_true")
    g.wire("triggers", "filtered_trigger_words", "join_text", "string1")
    g.wire("text_sw", "output", "join_text", "string2")
    g.wire("join_text", "STRING", "shown", "text")
    # --- conditioning: the references in every clip, and this clip's start picture
    g.wire("clip", "CLIP", "guide_clip", "clip")
    g.wire("loader", "start_picture", "guide_clip", "image")
    g.wire("guide_clip", "clip", "r2v", "clip")
    g.wire("video_vae", "VAE", "r2v", "vae")
    g.wire("audio_vae", "VAE", "r2v", "audio_vae")
    g.wire("shown", "STRING", "r2v", "prompt")
    for a, b in (("width", "width"), ("height", "height"), ("frames", "length")):
        g.wire("canvas", a, "r2v", b)
        if b != "length":
            g.wire("canvas", a, "guide_clip", b)
    for k in range(9):
        g.wire("refs", f"ref_image_{k}", "r2v", f"ref_images.ref_image_{k}", new="IMAGE")
    for k in range(3):
        g.wire("refs", f"ref_video_{k}", "r2v", f"ref_videos.ref_video_{k}", new="IMAGE")
        g.wire("refs", f"ref_video_audio_{k}", "r2v", f"ref_video_audios.ref_video_audio_{k}", new="AUDIO")
        g.wire("refs", f"ref_audio_{k}", "r2v", f"ref_audios.ref_audio_{k}", new="AUDIO")
    # --- the song lock
    g.wire("r2v", "LATENT", "split_empty", "av_latent")
    g.wire("refs", "audio", "encode", "audio")
    g.wire("audio_vae", "VAE", "encode", "audio_vae")
    g.wire("encode", "Audio Latent", "set_mask", "samples")
    g.wire("mask", "MASK", "set_mask", "mask")
    g.wire("split_empty", "video_latent", "concat", "video_latent")
    g.wire("set_mask", "LATENT", "concat", "audio_latent")
    g.wire("audio_on", "BOOLEAN", "latent_sw", "switch")
    g.wire("r2v", "LATENT", "latent_sw", "on_false")
    g.wire("concat", "latent", "latent_sw", "on_true")
    # --- carry on and sample
    for name in ("continue", "remember", "join"):
        g.wire("chain", "chain", name, "chain")
        g.wire("loader", "overlap", name, "overlap")
    g.wire("latent_sw", "output", "continue", "latent")
    g.wire("loader", "start_picture", "continue", "first_image")
    g.wire("video_vae", "VAE", "continue", "vae")
    g.wire("r2v", "positive", "continue", "positive")
    g.wire("continue", "positive", "purge", "anything")
    g.wire("purge", "any", "zero", "conditioning")
    g.wire("purge", "any", "sampler", "positive")
    g.wire("zero", "CONDITIONING", "sampler", "negative")
    g.wire("video_vae", "VAE", "sampler", "vae")
    g.wire("continue", "latent", "sampler", "latent_image")
    g.wire("continue", "low_res_head", "sampler", "low_res_head")
    g.wire("sampler_low", "SAMPLER", "sampler", "sampler_low")
    g.wire("sampler_high", "SAMPLER", "sampler", "sampler_high")
    g.wire("chain", "seed", "sampler", "noise_seed")
    g.wire("sampler", "latent", "remember", "latent")
    g.wire("sampler", "low_res_latent", "remember", "low_res_latent")
    # --- decode and join
    g.wire("remember", "latent", "split", "av_latent")
    g.wire("split", "video_latent", "decode", "samples")
    g.wire("video_vae", "VAE", "decode", "vae")
    g.wire("split", "audio_latent", "decode_audio", "samples")
    g.wire("audio_vae", "VAE", "decode_audio", "vae")
    g.wire("audio_on", "BOOLEAN", "audio_sw", "switch")
    g.wire("decode_audio", "AUDIO", "audio_sw", "on_false")
    g.wire("refs", "audio", "audio_sw", "on_true")
    g.wire("decode", "IMAGE", "join", "images")
    g.wire("audio_sw", "output", "join", "audio")
    g.wire("remember", "saved", "join", "saved")
    # --- save
    g.wire("join", "images", "save", "images")
    g.wire("join", "audio", "save", "audio")
    g.wire("text", "positive", "save", "prompt_text")
    g.wire("batch", "meta_batch", "save", "meta_batch")
    g.wire("canvas", "fps", "save", "frame_rate")
    g.wire("join", "images", "save_clip", "images")
    g.wire("join", "clip_audio", "save_clip", "audio")
    g.wire("text_sw", "output", "save_clip", "prompt_text")
    g.wire("canvas", "fps", "save_clip", "frame_rate")

    # --- where everything stands: left to right, in the order the work happens
    g.nodes["note"].update(pos=[30, -440], size=[860, 400])
    g.place("1 · Models and LoRAs", "#b06634", (30, 0, 1310, 1300),
            unet=(25, 60, 480, 96), attention=(25, 200, 480, 86), chunk=(25, 330, 480, 82), lowvram=(25, 455, 480, 58),
            clip=(25, 560, 480, 116), video_vae=(25, 720, 480, 70), audio_vae=(25, 835, 480, 70),
            preview=(545, 60, 320, 420), loras=(905, 60, 380, 439), triggers=(905, 566, 380, 284),
            sparse=(25, 950, 480, 308))
    g.place("2 · Size of one clip, how many clips", "#3f789e", (1370, 0, 830, 600),
            canvas=(25, 60, 320, 386), batch=(25, 490, 320, 60), chain=(385, 60, 420, 480))
    g.place("3 · Prompts: one per clip, a line --- between two", "#3f789e", (1370, 630, 830, 640), text=(25, 60, 780, 550))
    g.place("4 · Pictures and song (Audio ON = song, OFF = H3's own sound)", "#3f789e", (2230, 0, 1030, 1710),
            audio_on=(25, 60, 400, 58), loader=(25, 150, 707, 1537), refs=(770, 60, 235, 554))
    g.place("5 · Prompt of this clip (Prompt ON = LLM writes it)", "#3f789e", (3290, 0, 920, 1090),
            writer_on=(25, 60, 400, 58), writer=(25, 150, 400, 900), text_sw=(465, 60, 220, 78),
            join_text=(465, 180, 220, 78), shown=(465, 300, 430, 750))
    g.place("6 · H3 conditioning: the references, and this clip's start picture", "#a1309b", (4240, 0, 700, 1010),
            guide_clip=(25, 60, 300, 130), r2v=(375, 60, 300, 920))
    g.place("7 · Song lock (Audio ON)", "#8888AA", (4970, 0, 290, 780), split_empty=(25, 60, 240, 46),
            encode=(25, 160, 240, 46), mask=(25, 260, 240, 107), set_mask=(25, 420, 240, 46), concat=(25, 520, 240, 46),
            latent_sw=(25, 630, 240, 79))
    g.place("8 · Carry on from the clip before, sample, keep the clip", "#3f789e", (5290, 0, 1000, 1340),
            **{"continue": (25, 60, 380, 290), "purge": (25, 390, 380, 82), "zero": (25, 530, 380, 26),
               "sampler_low": (25, 620, 380, 58), "sampler_high": (25, 730, 380, 58),
               "sampler": (445, 60, 530, 1040), "remember": (445, 1150, 530, 150)})
    g.place("9 · Decode and join", "#88AA88", (6320, 0, 390, 780), split=(25, 60, 340, 47), decode=(25, 160, 340, 46),
            decode_audio=(25, 260, 340, 46), audio_sw=(25, 360, 340, 78), join=(25, 500, 340, 200))
    g.place("10 · The long video", "#88AA88", (6740, 0, 900, 1200), save=(25, 60, 850, 1000), timer=(25, 1100, 218, 77))
    g.place("11 · Each clip, as it is made", "#88AA88", (7670, 0, 900, 1180), save_clip=(25, 60, 850, 1000))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("main", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pictures", nargs="*", default=[], help="picture files in ComfyUI's input folder, in the story's order")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = ap.parse_args()
    if args.out.resolve() == args.main.resolve():
        sys.exit("the output is Main itself")
    if args.out.exists() and not args.force:
        sys.exit(f"{args.out} exists; --force overwrites it")
    g = build(json.loads(args.main.read_text(encoding="utf-8")), args.pictures)
    wf = g.finish()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(wf, f, ensure_ascii=False)
    print("\n".join(g.log))
    print(f"{len(wf['nodes'])} nodes, {len(wf['links'])} links, {len(wf['groups'])} groups -> {args.out}")


if __name__ == "__main__":
    main()
