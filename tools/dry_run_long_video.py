"""Run `H3 Luna Long Video.json` on the CPU, without ComfyUI's server, a GPU or a model file.

    E:\\ComfyUI-Easy-Install\\python_embeded\\python.exe tools\\dry_run_long_video.py "<H3 Luna Long Video.json>" [keep folder]

What is real: ComfyUI's executor, its validation and its queue; Luna-MetaBatch and Luna-SaveVideo (Luna-Media-Tools);
every node of this pack in the workflow, the Sampler included, on ComfyUI's real H3 code with one tiny random block; the
core latent, mask, audio, switch and reference nodes. What stands in: the model files, the LoRA and memory nodes, the
prompt writer, the text encoder and the VAEs (tests\\h3_harness.py). So it proves the wiring, the queueing, the locks, the
sound and the files. It proves nothing about the picture.

Every check prints one line. Files go to a temporary folder (or the one named), never into ComfyUI. Software encoders only.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
import uuid
import wave
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]
MEDIA_TOOLS = next((p / "Luna-Media-Tools" for p in PACK.parents if (p / "Luna-Media-Tools").is_dir()), None)
sys.dont_write_bytecode = True
sys.path.insert(0, str(PACK / "tests"))

import h3_harness  # noqa: E402  (ComfyUI in CPU mode, first)
import numpy as np  # noqa: E402
import torch  # noqa: E402

WORKFLOW_ONLY = {"MarkdownNote", "Note", "PixaromaRunTimer"}
UI_ONLY = {"control_after_generate", "video_preview", "preview", "upload"}
FAILED = []


def check(what, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + what + (f"  [{detail}]" if detail != "" else ""))
    if not ok:
        FAILED.append(what)


# ------------------------------------------------------------------ stand-ins

class FakeClip:
    def __init__(self):
        self.seen, self.pictures = [], []

    def clone(self):
        return copy.copy(self)   # the same two lists

    def tokenize(self, text, return_word_ids=False, **kw):
        if self.seen[-1:] != [text]:
            self.seen.append(text)
        # The references first; the clip's start picture is the last one (Luna-H3-GuideClip).
        self.pictures.append([tuple(i["data"].shape[1:3]) for i in kw.get("minimax_ref_items") or [] if i["type"] == "image"]
                             or [tuple(i.shape[1:3]) for i in kw.get("images") or []])
        return text

    def encode_from_tokens_scheduled(self, tokens):
        value = float(sum(map(ord, tokens)) % 97) / 97
        return [[torch.full((1, 2, 8), value), {}]]


class FakeAudioVAE:
    audio_sample_rate = audio_sample_rate_output = 32000
    latent_channels = 32

    def decode(self, z, **kw):
        steps = z.shape[-1]
        tone = torch.sin(torch.arange(steps * 800) * 2 * np.pi * 220 / 32000) * 0.1
        level = z[0, :2, 0].float().abs().mean(dim=0).clamp(0.2, 1.0).repeat_interleave(800)
        return (tone * level).reshape(1, -1, 1).expand(1, -1, 2).clone()

    def encode(self, wave_in, **kw):
        steps = round(wave_in.shape[1] / 800)
        return torch.full((1, 32, 2, steps), 0.25)


STATE = {"clip": FakeClip(), "writer": [], "sampled": 0, "stop_at": None, "song": None}


def stub(ui_node):
    """A class with the sockets this node has in the workflow, so ComfyUI's validation checks the links."""
    kind = ui_node["type"]
    named = {k: v for k, v in (ui_node.get("widgets_values_named") or {}).items() if k not in UI_ONLY}
    linked = {i["name"]: i["type"] for i in ui_node["inputs"] if i.get("link") is not None}
    fields = {n: ((t.upper() if t != "COMBO" else "STRING"), {"forceInput": True}) for n, t in linked.items()}
    for key, value in named.items():
        if key not in fields and isinstance(value, (str, int, float, bool)):
            fields[key] = ({bool: "BOOLEAN", int: "INT", float: "FLOAT"}.get(type(value), "STRING"), {})
    returns = tuple(o["type"] for o in ui_node["outputs"]) or ()

    def run(self, **kw):
        if kind == "UNETLoader":
            return (STATE["model"],)
        if kind == "CLIPLoader":
            return (STATE["clip"],)
        if kind == "VAELoader":
            return (FakeAudioVAE() if "audio" in kw["vae_name"] else h3_harness.FakeVAE(),)
        if kind == "easy positive":
            return (kw["positive"],)
        if kind == "Luna-LLMPrompt":
            STATE["writer"].append((kw["user_prompt"], kw["context"]))
            STATE.setdefault("seen", []).append(kw["image"] is not None)
            return ("LLM: " + kw["user_prompt"],) + (None,) * (len(returns) - 1)
        if kind == "JoinStrings":
            return ((kw["string1"] + " " + kw["string2"]).strip(),)
        if kind == "ShowText|pysssss":
            return {"ui": {"text": [kw["text"]]}, "result": (kw["text"],)}
        if kind == "LayerUtility: PurgeVRAM V2":
            return (kw["anything"],)
        first = kw.get("model", "")
        return tuple(first if t == "MODEL" else "" for t in returns)

    return type("Stub", (), {
        "INPUT_TYPES": classmethod(lambda cls: {"required": fields}), "RETURN_TYPES": returns, "FUNCTION": "run",
        "RETURN_NAMES": tuple(o["name"] for o in ui_node["outputs"]), "run": run, "CATEGORY": "stub",
        "OUTPUT_NODE": kind == "ShowText|pysssss"})


# ------------------------------------------------------------------ ComfyUI without its server

def package(name, folder):
    spec = importlib.util.spec_from_file_location(name, str(folder / "__init__.py"),
                                                  submodule_search_locations=[str(folder)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    return spec, mod


def media_tools():
    """meta_batch and video_nodes of Luna-Media-Tools as a package, without the pack's other nodes."""
    name = "luna_media_tools_dry"
    mod = types.ModuleType(name)
    mod.__path__ = [str(MEDIA_TOOLS)]
    sys.modules[name] = mod
    return importlib.import_module(name + ".meta_batch"), importlib.import_module(name + ".video_nodes")


class Server:
    """What the nodes and the executor ask of PromptServer."""

    def __init__(self):
        from aiohttp import web
        self.routes = web.RouteTableDef()
        self.client_id, self.last_node_id, self.number = None, None, 0
        self.prompt_queue = None
        self.sockets_metadata = {}
        self.errors = []

    def send_sync(self, event, data=None, sid=None):
        if event == "execution_error":   # a blocked node tells only the browser
            self.errors.append(str(data.get("exception_message")))

    def queue_updated(self):
        pass


def set_up(folder):
    import folder_paths
    for kind in ("output", "input", "temp"):
        (folder / kind).mkdir(parents=True, exist_ok=True)
        getattr(folder_paths, f"set_{kind}_directory")(str(folder / kind))
    import server
    fake = Server()
    server.PromptServer.instance = fake
    import execution
    import nodes
    fake.prompt_queue = execution.PromptQueue(fake)
    # The core nodes the workflow uses, from the files ComfyUI loads them from.
    for name in ("nodes_lt", "nodes_lt_audio", "nodes_audio", "nodes_mask", "nodes_logic", "nodes_primitive",
                 "nodes_minimax_h3", "nodes_custom_sampler", "nodes_images"):
        mod = importlib.import_module("comfy_extras." + name)
        ext = asyncio.run(mod.comfy_entrypoint()) if hasattr(mod, "comfy_entrypoint") else None
        for cls in (asyncio.run(ext.get_node_list()) if ext else []):
            nodes.NODE_CLASS_MAPPINGS[cls.GET_SCHEMA().node_id] = cls
        nodes.NODE_CLASS_MAPPINGS.update(getattr(mod, "NODE_CLASS_MAPPINGS", {}))
    spec, pack = package("luna_minimaxh3_dry", PACK)
    spec.loader.exec_module(pack)
    nodes.NODE_CLASS_MAPPINGS.update(pack.NODE_CLASS_MAPPINGS)
    meta, video = media_tools()
    nodes.NODE_CLASS_MAPPINGS.update(meta.NODE_CLASS_MAPPINGS)
    nodes.NODE_CLASS_MAPPINGS["Luna-SaveVideo"] = next(
        c for c in vars(video).values() if isinstance(c, type) and hasattr(c, "combine") and hasattr(c, "INPUT_TYPES"))
    video._ENCODER_NAMES = {k: tuple(e for e in v if e.startswith("lib")) for k, v in video._ENCODER_NAMES.items()}

    sampler = sys.modules["luna_minimaxh3_dry.luna_sampler"]
    real = sampler.two_pass_sample

    def counted(*a, **k):
        STATE["sampled"] += 1
        STATE.setdefault("conds", []).append([kf["resolved_frame_index"] for kf in a[1][0][1].get("minimax_keyframes") or []])
        if STATE["stop_at"] == STATE["sampled"]:
            import comfy.model_management
            raise comfy.model_management.InterruptProcessingException()
        return real(*a, **k)

    sampler.two_pass_sample = counted
    mux = video._mux_audio

    def seen(path, audio, *a, **k):
        STATE["track"] = (audio["waveform"].clone(), int(audio["sample_rate"]))
        return mux(path, audio, *a, **k)

    video._mux_audio = seen
    STATE["model"] = h3_harness.tiny_h3_model()
    return fake, execution, nodes


def to_api(ui, changes):
    """The workflow as ComfyUI queues it. changes: {node type: {widget: value}}."""
    source = {l[0]: [str(l[1]), l[2]] for l in ui["links"]}
    api = {}
    for n in ui["nodes"]:
        if n["type"] in WORKFLOW_ONLY or n.get("mode", 0) != 0:
            continue
        inputs = {k: v for k, v in (n.get("widgets_values_named") or {}).items() if k not in UI_ONLY}
        key = n["type"] + (":" + str(n["title"]).split(":")[0] if n["type"] == "PrimitiveBoolean" else "")
        inputs.update(changes.get(key, {}))
        for i in n["inputs"]:
            if i.get("link") is not None:
                inputs[i["name"]] = source[i["link"]]
        api[str(n["id"])] = {"class_type": n["type"], "inputs": inputs}
    return api


REAL = {"Luna-H3-Canvas", "Luna-MetaBatch", "Luna-H3-Chain", "Luna-H3-AssetLoader", "Luna-H3-RefsOut", "PrimitiveBoolean",
        "ComfySwitchNode", "MiniMaxH3ReferenceToVideo", "ConditioningZeroOut", "LTXVSeparateAVLatent",
        "LTXVAudioVAEEncode", "SolidMask", "SetLatentNoiseMask", "LTXVConcatAVLatent", "KSamplerSelect", "ManualSigmas",
        "Luna-H3-GuideClip", "Luna-H3-ChainContinue", "Luna-H3-Sampler", "Luna-H3-ChainRemember", "VAEDecode", "VAEDecodeAudio",
        "Luna-H3-ChainJoin", "Luna-SaveVideo"}


class Runner:
    def __init__(self, ui, folder):
        self.ui, self.folder = ui, folder
        self.server, self.execution, self.nodes = set_up(folder)
        for n in ui["nodes"]:
            if n["type"] not in REAL and n["type"] not in WORKFLOW_ONLY:
                self.nodes.NODE_CLASS_MAPPINGS[n["type"]] = stub(n)
        self.executor = self.execution.PromptExecutor(
            self.server, cache_type=self.execution.CacheType.CLASSIC,
            cache_args={"lru": 0, "ram": 0.0, "ram_inactive": 0.0})

    def queue(self, changes):
        """One press of Queue: every run it makes, until the queue is empty. -> (runs, error text)."""
        api = to_api(self.ui, changes)
        ok, error, outputs, node_errors = asyncio.run(self.execution.validate_prompt("dry", api, None))
        if not ok or node_errors:
            return 0, json.dumps([error, node_errors], indent=1, default=str)
        q = self.server.prompt_queue
        self.server.number += 1
        q.put((self.server.number, str(uuid.uuid4()), api, {}, list(outputs), {}))
        runs, failed = 0, ""
        self.server.errors.clear()
        while q.queue:
            item, i = q.get()
            self.executor.execute(item[2], item[1], item[3], item[4])
            runs += 1
            if not self.executor.success:
                failed = "; ".join(str(d.get("exception_message") or e) for e, d in self.executor.status_messages
                                   if e in ("execution_error", "execution_interrupted"))
            q.task_done(i, {}, None)
        return runs, failed or "; ".join(self.server.errors)

    def files(self, sub):
        return sorted((self.folder / "output" / sub).glob("*.mp4"))


def probe(path):
    """(frames, seconds of picture, seconds of sound, has sound)."""
    import av
    with av.open(str(path)) as f:
        frames = sum(1 for _ in f.decode(video=0))
    with av.open(str(path)) as f:
        samples = rate = 0
        if f.streams.audio:
            for a in f.decode(audio=0):
                samples, rate = samples + a.samples, a.sample_rate
    return frames, frames / 24, samples / rate if rate else 0.0


def settings(**kw):
    """The workflow's own settings, with a small size and few steps."""
    chain = {"clips": kw.get("clips", 3), "name": kw.get("name", "dry"), "carry_on": kw.get("carry_on", False),
             "clips_already_made": kw.get("already", 0)}
    media = json.loads(kw["media"])
    if kw.get("song"):
        media["audio"] = [{"file": "song.wav", "role": "lock", "start": kw.get("start", 1.5), "fill": "silence"}]
    if kw.get("pictures"):
        media["pictures"] = kw["pictures"]
    return {"Luna-H3-Canvas": {"resolution": kw["resolution"], "ratio": kw["ratio"], "size_mode": kw["size_mode"],
                               "duration_seconds": 73 / 24},
            "Luna-H3-Chain": chain,
            "Luna-H3-AssetLoader": {"image_paths": "a.png\nb.png", "image_count": 2, "media_state": json.dumps(media)},
            "Luna-H3-Sampler": {"total_steps": 3, "transition": 2, "upscaler_model": "none", "lowres_scale": 0.5,
                                "handover_sigma": 0.6, "lora_low": "none", "lora_high": "none"},
            "PrimitiveBoolean:Audio": {"value": bool(kw.get("song"))},
            "PrimitiveBoolean:Prompt": {"value": bool(kw.get("writer", True))},
            "Luna-SaveVideo": {"codec": "H.264", "container": "MP4"},
            "easy positive": {"positive": kw.get("text", "ONE\n---\nTWO\n---\nTHREE\n---\nFOUR")}}


def make_inputs(folder):
    from PIL import Image
    for name, size in (("a.png", (96, 64)), ("b.png", (64, 96))):
        Image.new("RGB", size, (120, 90, 60)).save(folder / "input" / name)
    sr = 48000
    t = np.arange(sr * 30) / sr
    song = np.stack([np.sin(t * 2 * np.pi * (200 + 10 * t)), np.sin(t * 2 * np.pi * (300 + 7 * t))]) * 0.5
    with wave.open(str(folder / "input" / "song.wav"), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((song.T * 32767).round().astype("<i2").tobytes())
    return song, sr


def main():
    ui = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    keep = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    folder = keep or Path(tempfile.mkdtemp(prefix="luna-dry-"))
    by_type = {n["type"]: n for n in ui["nodes"]}
    canvas = by_type["Luna-H3-Canvas"]["widgets_values_named"]
    base = {"media": by_type["Luna-H3-AssetLoader"]["widgets_values_named"].get("media_state") or "{}",
            "ratio": canvas["ratio"], "size_mode": "H3 canvas", "resolution": canvas["resolution"]}
    run = Runner(ui, folder)
    song, sr = make_inputs(folder)
    schema = run.nodes.NODE_CLASS_MAPPINGS["Luna-H3-Canvas"].INPUT_TYPES()
    options = {k: (v[0] if isinstance(v[0], list) else v[1].get("options")) for k, v in schema["required"].items()}
    small = [x for x in (options.get("resolution") or []) if "0.2" in x]
    base["resolution"] = small[0] if small else base["resolution"]
    print("canvas:", base["size_mode"], "|", base["resolution"])

    frames, shared = 73, 39
    total = lambda clips: frames + (clips - 1) * (frames - shared)

    print("\n--- as the file is: its own prompts and clips, no song (only the size and the steps are small)")
    count = by_type["Luna-H3-Chain"]["widgets_values_named"]["clips"]
    plain = settings(**base)
    runs, error = run.queue({k: plain[k] for k in ("Luna-H3-Canvas", "Luna-H3-Sampler")})
    check("one queue runs it once per clip", runs == count and not error, error or runs)
    joins = by_type["easy positive"]["widgets_values_named"]["positive"].count("\n---\n")
    check("one long video, the fresh clip cut to", [probe(f)[0] for f in run.files("MMH3_Long")] ==
          [count * frames - joins * shared], [probe(f)[0] for f in run.files("MMH3_Long")])
    check("each clip has its own prompt", len(set(STATE["clip"].seen)) == count, len(set(STATE["clip"].seen)))
    for done in ("MMH3_Long", "luna_h3_chain"):
        shutil.rmtree(folder / "output" / done)
    STATE.update(sampled=0, writer=[])
    STATE["clip"].seen.clear()
    STATE["clip"].pictures.clear()

    print("\n--- 4 clips with the song: a start picture, a carry on into one, a fresh clip on one, a carry on")
    STATE["conds"] = []
    cards = [{}, {"role": "key", "at": 0}]
    said = settings(**base, clips=4, name="pictures", song=True, writer=False, pictures=cards,
                    text="--- picture 2\nONE\n--- picture 2\nTWO\n--- fresh, picture 2\nTHREE\n---\nFOUR")
    runs, error = run.queue(said)
    check("one queue runs the graph four times", runs == 4 and not error, error or runs)
    got = probe(run.files("MMH3_Long")[-1])
    check("every frame once, two joins and one cut", got[0] == 4 * frames - 2 * shared, f"{got[0]} of {4 * frames - 2 * shared}")
    check("the reference in every clip, the start picture after it where there is one",
          [len(x) for x in STATE["clip"].pictures] == [2, 2, 2, 1], STATE["clip"].pictures)
    check("it stands on frame 0, after the lock, on frame 0, nowhere", STATE["conds"] == [[0], [shared], [0], []], STATE["conds"])
    track, rate = STATE["track"]
    start = round(1.5 * sr)
    want = torch.tensor(song[:, start:start + track.shape[-1]], dtype=torch.float32)
    check("the song runs on over the joins and the cut, sample for sample", rate == sr and
          float((track[0] - want).abs().max()) < 2e-3, f"largest difference {float((track[0] - want).abs().max()):.5f}")
    for done in ("MMH3_Long", "luna_h3_chain"):
        shutil.rmtree(folder / "output" / done)
    STATE.update(sampled=0, writer=[])
    STATE["clip"].seen.clear()

    print("\n--- 3 clips, no song, the LLM writes")
    runs, error = run.queue(settings(**base, clips=3, name="nosong"))
    check("one queue runs the graph three times", runs == 3 and not error, error or runs)
    check("the Sampler ran three times", STATE["sampled"] == 3, STATE["sampled"])
    check("each clip had its own idea", [u for u, _ in STATE["writer"]] == ["ONE", "TWO", "THREE"], [u for u, _ in STATE["writer"]])
    check("the writer knew the clip before", "Clip 1: ONE" in STATE["writer"][1][1])
    check("it saw the last frame of the clip before", STATE["seen"][-3:] == [False, True, True], STATE["seen"][-3:])
    check("each clip was encoded with its own prompt", STATE["clip"].seen == ["LLM: ONE", "LLM: TWO", "LLM: THREE"],
          STATE["clip"].seen)
    long, clips = run.files("MMH3_Long"), run.files("MMH3_Long/clips")
    check("one long video and three clips on disk", (len(long), len(clips)) == (1, 3), (len(long), len(clips)))
    got = probe(long[-1])
    check("the long video has every frame once", got[0] == total(3), f"{got[0]} of {total(3)}")
    check("its sound is as long as its picture", abs(STATE["track"][0].shape[-1] / STATE["track"][1] - got[1]) < 0.001,
          f"{STATE['track'][0].shape[-1] / STATE['track'][1]:.4f} s / {got[1]:.4f} s; in the file {got[2]:.3f} s")
    check("the clips together are the long video", sum(probe(c)[0] for c in clips) == total(3), [probe(c)[0] for c in clips])
    check("the whole prompt is beside the long video", "THREE" in long[-1].with_suffix(".txt").read_text(encoding="utf-8"))
    check("each clip has its own prompt beside it", [c.with_suffix(".txt").read_text(encoding="utf-8") for c in clips] ==
          ["LLM: ONE", "LLM: TWO", "LLM: THREE"])

    print("\n--- 3 clips, with the song, own text")
    STATE.update(sampled=0, writer=[], clip=STATE["clip"])
    STATE["clip"].seen.clear()
    runs, error = run.queue(settings(**base, clips=3, name="song", song=True, writer=False))
    check("one queue runs the graph three times", runs == 3 and not error, error or runs)
    check("the writer was not asked", not STATE["writer"] and STATE["clip"].seen == ["ONE", "TWO", "THREE"], STATE["clip"].seen)
    long = run.files("MMH3_Long")
    got = probe(long[-1])
    check("the long video has every frame once", got[0] == total(3), f"{got[0]} of {total(3)}")
    track, rate = STATE["track"]
    start = round(1.5 * sr)
    want = torch.tensor(song[:, start:start + track.shape[-1]], dtype=torch.float32)
    check("the sound is the song, sample for sample, over every join", rate == sr and
          float((track[0] - want).abs().max()) < 2e-3, f"largest difference {float((track[0] - want).abs().max()):.5f}")
    check("it is as long as the picture", abs(track.shape[-1] / rate - got[1]) < 0.001)

    print("\n--- 4 clips, no song, stopped while clip 3 samples, then carried on")
    STATE.update(sampled=0, stop_at=3, writer=[])
    STATE["clip"].seen.clear()
    runs, error = run.queue(settings(**base, clips=4, name="stopped"))
    check("the run stopped at clip 3", runs == 3 and STATE["sampled"] == 3, (runs, STATE["sampled"], error[:80]))
    before = len(run.files("MMH3_Long"))
    STATE.update(sampled=0, stop_at=None, writer=[])
    STATE["clip"].seen.clear()
    runs, error = run.queue(settings(**base, clips=4, name="stopped", carry_on=True))
    check("carry on runs four times", runs == 4 and not error, error or runs)
    check("only clips 3 and 4 were made", STATE["sampled"] == 2 and STATE["clip"].seen == ["LLM: THREE", "LLM: FOUR"],
          (STATE["sampled"], STATE["clip"].seen))
    long = run.files("MMH3_Long")
    got = probe(long[-1])
    check("one file with the whole video", got[0] == total(4), f"{got[0]} of {total(4)}")
    check("with the whole sound", abs(STATE["track"][0].shape[-1] / STATE["track"][1] - got[1]) < 0.001)

    print("\n--- the same video joined again, nothing made")
    STATE.update(sampled=0, writer=[])
    runs, error = run.queue(settings(**base, clips=4, name="stopped", carry_on=True))
    check("no clip was made", runs == 4 and not error and STATE["sampled"] == 0, error or STATE["sampled"])
    check("the whole video again", probe(run.files("MMH3_Long")[-1])[0] == total(4))

    print("\n--- clip 3 and 4 made again")
    STATE.update(sampled=0, writer=[])
    runs, error = run.queue(settings(**base, clips=4, name="stopped", carry_on=True, already=2))
    check("two clips were made", runs == 4 and not error and STATE["sampled"] == 2, error or STATE["sampled"])

    print("\n--- a new video under a used name, and a song too short")
    STATE.update(sampled=0, writer=[])
    runs, error = run.queue(settings(**base, clips=1, name="stopped"))
    check("one clip is a video too", runs == 1 and not error and probe(run.files("MMH3_Long")[-1])[0] == frames, error)
    kept = folder / "output" / "luna_h3_chain" / "stopped.previous"
    check("the old clips are kept aside", (kept / "whole_0003.latent").is_file())
    STATE.update(sampled=0, stop_at=1, writer=[])
    run.queue(settings(**base, clips=2, name="stopped"))
    STATE.update(sampled=0, stop_at=None)
    runs, error = run.queue(settings(**base, clips=2, name="stopped", carry_on=True))
    check("a new video stopped in clip 1 does not bring the old clips back", runs == 2 and STATE["sampled"] == 2,
          error or (runs, STATE["sampled"]))
    STATE.update(sampled=0)
    empty = settings(**base, clips=2, name="empty")
    empty["easy positive"] = {"positive": ""}
    runs, error = run.queue(empty)
    check("an empty prompt box says so", "no prompt for clip 1" in error and STATE["sampled"] == 0, error[:120])
    STATE.update(sampled=0)
    runs, error = run.queue(settings(**base, clips=2, name="missing", writer=False, text="ONE\n--- picture 7\nTWO"))
    check("a picture that is not there is said before anything is made", runs == 1 and "name picture 7" in error
          and STATE["sampled"] == 0, error[:120])
    STATE.update(sampled=0)
    runs, error = run.queue(settings(**base, clips=40, name="short", song=True))
    check("a song too short is said before anything is made", runs == 1 and "too short" in error and STATE["sampled"] == 0,
          error[:120])

    print(f"\n{'ALL OK' if not FAILED else str(len(FAILED)) + ' FAILED: ' + '; '.join(FAILED)}")
    if keep is None:
        shutil.rmtree(folder, ignore_errors=True)
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
