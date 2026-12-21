"""Luna-H3-Chain, -ChainContinue, -ChainRemember, -ChainJoin — many H3 clips in one queue, each continuing the one before.

One Luna-MetaBatch (Luna-Media-Tools) runs the graph once per clip. Clip 1 is a normal generation. Every later clip copies
the last `overlap` frames of the clip before into its own start and locks them (noise mask 0), so the picture carries on
where that clip ended. Join cuts the shared frames off again and gathers the sound, and Luna-SaveVideo on the same
meta_batch writes one video, closed on the last clip with the whole soundtrack. With a song or without one: without a
song H3 makes the sound, and the head carries it on as well.

The song settings live on Luna-H3-AssetLoader's sound card (2026-11-03: the settings are set
in the asset loader, not in the chain): Luna-H3-Chain -> the loader's `chain` input gives only the clip number; the card's Start, Shot and
overlap stay the user's. The loader's `overlap` output feeds ChainContinue, ChainRemember and ChainJoin, song or no song.

Overlap: 22, 39, 90, 141 or 192 frames (the shared list, luna_units.OVERLAPS; any other value snaps to the nearest with
a warning, and one that snaps to 0 stops the run), all 5 + 17k, so the copied run is 2 + 5k whole video latents starting on a
one-frame latent. 39 + 51k frames also land on whole 40 Hz audio steps (39 frames = 65); 22 frames are 36.67, so 22 is
allowed only with the song locked, when the previous clip's sound is not copied. A mask already on the latent (a
locked song) is kept outside the head.

The join (2026-12-01), the Builder's way (Luna-Director-Suite `builder/minimax/latent_manager.py`, plan_masked_context).
The lock runs to the very end of the clip before and the cut lies CUT (17) frames inside it: the clip before is shown up to
17 frames before its end, the new clip from there. Both clips decode those frames from the same latents, so the pictures on
the two sides of the cut are the same pictures (measured 2026-12-01: 0.00 of 255 from the 6th locked frame to the 5th last;
H3's decoder blends the first five frames of a block with the block before, and a clip's end has no next block). H3 takes
over 17 frames after the cut, inside one clip. Nothing is dissolved and no colour is moved. No frame is lost: what the clip
before does not show, the new clip shows. A later clip's song starts clip length minus overlap after the one before, as it
always did. H3's own sound is locked as far as the picture and let go over its last 20 steps (half a second, after the
cut), so H3 does not start from nothing (the release is NikoDemon80's, ComfyUI-H3-Motion-Context, GPL-3.0).

A clip carries on, or starts fresh (`--- fresh` in prompts): no lock, a plain cut, the song straight on. Either can have a
start picture (`--- picture 2`): a fresh clip opens on it; a clip that carries on goes to it right after the lock, at the
first free frame, because at frame 0 it would stand against the locked frames.

Carrying on (2026-11-30). With `save_whole_clip` every finished clip is on disk. `carry_on` starts the run over those clips
without sampling them again (ChainRemember hands out the saved latent and never asks for the sampler), so after a stop
one queue gives the whole video.

Endings are saved under output/luna_h3_chain/<name>/clip_NNNN.latent: the video and audio tail of `latent`, and the
video tail of Luna-H3-Sampler's `low_res_latent` when it is connected, for the next clip's `low_res_head`. A new video
under a used name moves the old folder to <name>.previous; only the one before that is deleted.

Adapted from TrentNodes `nodes/h3_video_chain.py`, `h3_chain_batch.py` and `h3_keystone_graft.py`
(MIT, Copyright (c) 2025 Trent; see THIRD_PARTY_NOTICES.md).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path

import torch

import comfy.nested_tensor
import comfy.utils

try:
    from comfy_execution.graph import ExecutionBlocker
except ImportError:   # imported outside ComfyUI (tests)
    class ExecutionBlocker:
        def __init__(self, message):
            self.message = message

try:
    from .luna_units import OVERLAPS as _UNIT_OVERLAPS, snap_overlap
except ImportError:  # imported flat by the unit tests
    from luna_units import OVERLAPS as _UNIT_OVERLAPS, snap_overlap

LOG = "[Luna-H3-Chain]"
FPS = 24
AUDIO_HZ = 40
# The shared overlap list (luna_units.OVERLAPS) without 0: 0 is the first clip's, and a chain needs an overlap.
OVERLAPS = tuple(str(o) for o in _UNIT_OVERLAPS if o > 0)
LOCKED_ONLY = 22   # not a whole number of audio steps
CHUNK = 17         # H3's 5-latent chunk, in frames
CUT = 17           # the cut lies this many frames before the end of the lock
RELEASE = 20       # H3's own sound is let go over this many steps (half a second) at the end of the lock
CROSSFADE = 0.020       # seconds of the sound's crossfade at a join
CUT_FADE = 0.005        # seconds H3's own sound fades out and in at a fresh clip's cut
LOUDNESS = (0.25, 4.0)  # the loudness match of H3's own sound never changes a clip's level by more than this
OVERLAP_TIP = ("Frames shared with the previous clip. Use ShotList.overlap for a film or AssetLoader.overlap for a standalone clip chain. One of "
               "22, 39, 90, 141, 192; any other value snaps to the nearest with a warning in the console; one that "
               "snaps to 0 stops the run. 22 only with song_locked on (Luna-H3-Chain).")
FOLDER = "luna_h3_chain"
CHAIN = "LUNA_H3_CHAIN"
SAVED = "LUNA_H3_CHAIN_SAVED"


def video_steps(frames: int) -> int:
    """Video latents of a 17k+5 frame run: 1, 4, 4, 4, 4 frames each, so 5k+2."""
    return 2 + 5 * ((int(frames) - 5) // CHUNK)


def frames_of(steps: int) -> int:
    """The frames of a run of that many video latents (video_steps backwards)."""
    return 5 + CHUNK * ((int(steps) - 2) // 5)


def audio_steps(frames: int) -> int:
    return round(int(frames) / FPS * AUDIO_HZ)


def on_grid(frames: int) -> bool:
    return int(frames) >= 5 and (int(frames) - 5) % CHUNK == 0


def _output_dir() -> str:
    import folder_paths
    return folder_paths.get_output_directory()


def _clean_name(name: str) -> str:
    text = (name or "").strip()
    if not text or len(text) > 64 or not re.fullmatch(r"[A-Za-z0-9._ -]+", text) or text.strip(".") == "":
        raise ValueError(f"{LOG} name '{name}': use 1-64 letters, digits, spaces, dots, dashes or underscores.")
    return text


def _folder(name: str) -> str:
    return os.path.join(_output_dir(), FOLDER, _clean_name(name))


def ending_path(name: str, clip: int) -> str:
    return os.path.join(_folder(name), "clip_%04d.latent" % int(clip))


def _scene_path(name, index, whole=False):
    # Separate from legacy numbered chains, even if both use the same video name.
    prefix = "whole" if whole else "clip"
    return os.path.join(_folder(name), "shotlist", f"{prefix}_{index:04d}.latent")


def _take_store():
    if __package__:
        from . import shotlist_takes
    else:
        import shotlist_takes
    return shotlist_takes


def _projects():
    if __package__:
        from . import project_media
    else:
        import project_media
    return project_media


def _take_folder(take, key="id"):
    if take.get("project_id"):
        _projects().require_binding(take["film_id"], take["project_id"])
    return _take_store().folder(take["film_id"], take[key])


def _scene_overlap(row, wired, who):
    n = row["overlap"]
    if wired != n:
        raise ValueError(f"{LOG} {who}: scene {row['scene_id']} specifies {n} overlap frames, got {wired}. "
                         "Wire ShotList.overlap or the scene-aware AssetLoader.overlap.")
    return n


def whole_path(name: str, clip: int) -> str:
    return os.path.join(_folder(name), "whole_%04d.latent" % int(clip))


def made_clips(name: str) -> int:
    """How many clips of `name` are whole on disk, counted from the first one."""
    n = 0
    while os.path.isfile(ending_path(name, n)) and os.path.isfile(whole_path(name, n)):
        n += 1
    return n


def _shown_short(name, clip) -> bool:
    """Whether ChainJoin showed clip `clip` only up to CUT frames before its end (its next clip was to carry on)."""
    path = os.path.join(_folder(name), "sound_%04d.safetensors" % clip)
    return os.path.isfile(path) and int(_metadata(path).get("held") or 0) > 0


def _cut_inside(chain, name) -> bool:
    """Whether this clip's cut lies inside its lock. Always, but for the first clip of a run that adds clips in a file of
    its own after a finished video: the clip before was shown to its end there."""
    return chain["clip"] > chain["first_clip"] or (chain["clip"] > 0 and _shown_short(name, chain["clip"] - 1))


def _video_name(chain, name) -> str:
    """The video's name: Luna-H3-Chain's when it has one, else the node's own."""
    return chain.get("name") or name


def _load(path):
    import safetensors.torch
    return safetensors.torch.load_file(path, device="cpu")


def _save(tensors, path, **metadata):
    """Written beside and moved into place, so a run killed while saving leaves no half file."""
    import safetensors.torch
    part = path + ".part"
    safetensors.torch.save_file(tensors, part, metadata={k: str(v) for k, v in metadata.items()})
    os.replace(part, path)


def _metadata(path) -> dict:
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        return f.metadata() or {}


def _put_aside(folder):
    """A new video under a used name: the old clips stay, one generation back."""
    if not os.path.isdir(folder):
        return
    previous = folder + ".previous"
    try:
        if os.path.isdir(previous):
            shutil.rmtree(previous)
        os.replace(folder, previous)
    except OSError as error:
        raise ValueError(f"{LOG} the clips of the last video in {folder} could not be moved aside ({error}). Close "
                         f"whatever has them open, or set another name on Luna-H3-Chain.") from None
    logging.info("%s the last video's clips are now in %s", LOG, previous)


def _replace_from(folder, clip):
    """Clip `clip` is made again: its old version and the clips made after it, which carried on from that version, must
    not be taken for clips of this video. They are kept in <folder>/replaced, the last such set."""
    numbered = re.compile(r"(clip|whole)_([0-9]{4,})\.latent")
    for file in sorted(os.listdir(folder)):
        m = numbered.fullmatch(file)
        if m and int(m.group(2)) >= clip:
            os.makedirs(os.path.join(folder, "replaced"), exist_ok=True)
            os.replace(os.path.join(folder, file), os.path.join(folder, "replaced", file))


def _streams(latent, who):
    samples = latent["samples"]
    if not getattr(samples, "is_nested", False) or len(samples.unbind()) < 2:
        raise ValueError(f"{LOG} {who}: this is not a MiniMax H3 audio+video latent.")
    video, audio = samples.unbind()[:2]
    return video, audio


def _masks(latent, video, audio):
    """Full-length masks (1 = generate, 0 = keep) for both streams, keeping any mask already on the latent."""
    mask = latent.get("noise_mask")
    parts = list(mask.unbind()) if getattr(mask, "is_nested", False) else ([mask] if mask is not None else [])
    out = []
    for i, stream in enumerate((video, audio)):
        shape = (stream.shape[0], 1) + tuple(stream.shape[2:])
        if i < len(parts) and parts[i] is not None:
            out.append(comfy.utils.reshape_mask(parts[i].float(), shape).to(stream.device).clone())
        else:
            out.append(torch.ones(shape, device=stream.device))
    return out


def _overlap(chain, overlap, who):
    """The overlap from Luna-H3-AssetLoader, checked against this chain."""
    if overlap is None:
        raise ValueError(f"{LOG} {who}: connect Luna-H3-AssetLoader overlap to overlap.")
    try:
        n, warning = snap_overlap(overlap)
    except (TypeError, ValueError):
        raise ValueError(f"{LOG} {who}: the overlap {ascii(overlap)} is not a number of frames; connect "
                         f"Luna-H3-AssetLoader overlap to overlap.") from None
    if n == 0:
        # 0 is the first clip's overlap; every later clip copies a head, and video_steps(0) would be negative.
        raise ValueError(f"{LOG} {who}: the overlap is {overlap} frames, which is 0 on the overlap list; a chain "
                         f"needs an overlap. Set the overlap row on Luna-H3-AssetLoader to one of "
                         f"{', '.join(OVERLAPS)}.")
    if warning:
        print(f"{LOG} {who}: WARNING: {warning}")
    if n >= chain["frames"]:
        raise ValueError(f"{LOG} {who}: the overlap ({n} frames) must be shorter than a clip ({chain['frames']} frames).")
    if n == LOCKED_ONLY and not chain["song_locked"]:
        raise ValueError(f"{LOG} {who}: 22 frames are 36.67 audio steps, so the previous clip's sound cannot be copied "
                         f"exactly. Lock the song (song_locked on) or set the overlap to 39, 90, 141 or 192.")
    return n


def _step(prompt, unique_id):
    """(the batch manager's node id, how many runs it has queued) (TrentNodes H3ChainStep)."""
    source = prompt[str(unique_id)]
    uid = str(unique_id) if source.get("class_type") == "Luna-H3-ShotListV2" and "meta_batch" not in source["inputs"] else str(source["inputs"]["meta_batch"][0])
    return uid, int(prompt[uid]["inputs"].get("requeue", 0))


def _advance(manager, clips, prompt, unique_id):
    """This run's clip index, from the batch manager's requeue count (TrentNodes H3ChainStep)."""
    uid, step = _step(prompt, unique_id)
    if not 0 <= step < clips:
        raise ValueError(f"{LOG} the run went past {clips} clips; queue a fresh run.")
    if getattr(manager, "inputs", None):
        raise ValueError(f"{LOG} the batch manager drives the clips here; disconnect other batch loaders from it.")
    if step == 0:
        # The manager resets its id after finishing, and its cached output can outlive the run.
        manager.reset()
        manager.unique_id = uid
    elif manager.unique_id != uid:
        raise ValueError(f"{LOG} the batch state was lost; queue a fresh run.")
    manager.total_frames = clips * manager.frames_per_batch
    manager.has_closed_inputs = step == clips - 1
    return step


_BREAK = re.compile(r"(?m)^[ \t]*-{3,}[ \t]*(.*?)[ \t\r]*$")
_MARK = re.compile(r"(fresh)|picture\s*([0-9]+)", re.IGNORECASE)


def _marks(words) -> dict:
    """What a line of dashes says about the clip after it: "fresh", "picture 2", both, or nothing."""
    if _MARK.sub(" ", words).replace(",", " ").strip():
        raise ValueError(f"{LOG} prompts: the line '--- {words}' is not understood. Between two clips write one of: "
                         f"---   --- fresh   --- picture 2   --- fresh, picture 2.")
    marks = _MARK.findall(words)
    return {"fresh": any(f for f, _ in marks), "picture": next((int(n) for _, n in marks if n), 0)}


def parse_script(text) -> list:
    """One text -> one {text, fresh, picture} per clip. A line of three or more dashes ends a clip's prompt and may say how
    the next clip starts; empty blocks are skipped, so a first line "--- picture 1" belongs to clip 1."""
    text, blocks, at, marks = text or "", [], 0, _marks("")
    for line in _BREAK.finditer(text):
        block, new = text[at:line.start()].strip(), _marks(line.group(1))
        if block:
            blocks.append({"text": block, **marks})
        else:   # two lines of dashes with nothing between them: both speak of the next clip
            new = {"fresh": new["fresh"] or marks["fresh"], "picture": new["picture"] or marks["picture"]}
        at, marks = line.end(), new
    if text[at:].strip():
        blocks.append({"text": text[at:].strip(), **marks})
    return blocks


def parse_prompts(text) -> list:
    """The prompts of parse_script."""
    return [b["text"] for b in parse_script(text)]


_TIMES = re.compile(r"<d>[\s\S]*?</d>"
                    r"|(?P<a>in sync with <Audio 1> from )(?P<from>[0-9]+(?:\.[0-9]+)?)(?P<b> s to )(?P<to>[0-9]+(?:\.[0-9]+)?)(?= s)"
                    r"|(?P<c>\[Shot [0-9]+\] At )(?P<min>[0-9]+):(?P<sec>[0-9]{2}(?:\.[0-9]+)?)")


def shift_times(prompt, seconds) -> str:
    """The prompt with its sung times and shot cuts moved on by `seconds`, as the Builder does (prompt_with_render_lead_in).
    The user counts from the first frame that is seen of a clip; a clip that carries on is made with the end of the clip
    before in front of that. Lines inside <d> are words to be sung and stay."""
    if not prompt or not seconds:
        return prompt

    def moved(m):
        if m["from"]:
            return f"{m['a']}{float(m['from']) + seconds:.3f}{m['b']}{float(m['to']) + seconds:.3f}"
        if m["min"]:
            ms = round((int(m["min"]) * 60 + float(m["sec"]) + seconds) * 1000)
            return f"{m['c']}{ms // 60000:02d}:{ms % 60000 // 1000:02d}.{ms % 1000:03d}"
        return m[0]

    return _TIMES.sub(moved, prompt)


def _loader_overlap(prompt, unique_id) -> int:
    """The overlap row of the Luna-H3-AssetLoader this Luna-H3-Chain drives, read from the queued graph: the loader comes
    after this node, so no wire can bring it here. 0 when it cannot be read (the prompt then keeps its times)."""
    for node in (prompt or {}).values():
        inputs = node.get("inputs") or {}
        source = inputs.get("chain")
        if node.get("class_type") not in ("Luna-H3-AssetLoader", "Luna-H3-AssetLoaderV2") or not isinstance(source, list) or source[0] != str(unique_id):
            continue
        try:
            media = json.loads(inputs.get("media_state") or "{}")
            raw = (media.get("settings") or {}).get("overlap")
            if raw is None:   # a save from before the overlap row: sound card 1's
                raw = next((c.get("overlap") for c in media.get("audio") or [] if c.get("file")), None)
            return snap_overlap(LOCKED_ONLY if raw is None else raw)[0]
        except (TypeError, ValueError, AttributeError):
            return 0
    return 0


def _check_decode(prompt, unique_id):
    """carry_on hands a clip from disk out of Luna-H3-ChainRemember latent. Decoded from the sampler instead, such a clip
    would be blocked without a word."""
    for key, node in (prompt or {}).items():
        source = (node.get("inputs") or {}).get("chain")
        if node.get("class_type") != "Luna-H3-ChainRemember" or not isinstance(source, list) or source[0] != str(unique_id):
            continue
        if not any(link == [str(key), 1] for other in prompt.values() for link in (other.get("inputs") or {}).values()):
            raise ValueError(f"{LOG} carry_on takes the clips on disk out of Luna-H3-ChainRemember latent: wire it to the decode "
                             f"(in place of Luna-H3-Sampler latent).")


def clip_context(clip, total, seconds, before, seen, fresh=False, picture=0, shared=0, cut=CUT, locked=True,
                 goes_on=True) -> str:
    """What a prompt writer has to know about this clip's place in the video, for Luna-LLMPrompt context. before: the
    texts of every clip before this one; seen: whether the last frame of the clip before goes with it (last_frame);
    shared: the overlap in frames (0 = not known); goes_on: the next clip carries on from this one."""
    if total < 2:
        return ""
    last = clip == total - 1
    end = "" if last else (" The next clip carries straight on from its last frame, so end in the middle of the action: no "
                           "fade out, no closing shot." if goes_on else " The next clip is a new scene.")
    text = (f"This is clip {clip + 1} of {total} of one continuous video. It is {seconds:.2f} seconds long and one single "
            f"shot: no cut inside it unless the text for it asks for one.{end}")
    if goes_on and not last and not locked:
        text += f" End every spoken word before {seconds - CUT / FPS:.2f} s: the sound after that runs into the next clip."
    opens = (" It opens, at 0.00 s, exactly on its own start picture (the last <Picture>, after the references)."
             if picture else "")
    if clip == 0:
        return text + opens
    if fresh:
        text += (" It starts a new scene with a cut: nothing of the clip before is in its picture. Whoever is in both looks "
                 "the same: face, hair, clothes." + opens)
    else:
        text += (" Picture and sound carry straight on from the clip before: the same people, faces, hair, clothes, place "
                 "and light, already in motion. Its first moments repeat the end of the clip before, so no new establishing "
                 "shot, no fade in, no title; the new action follows. Never change or re-invent how anyone or anything "
                 "looks.")
        if shared:
            text += (f" Its first {shared / FPS:.2f} s are the end of the clip before, already filmed and fixed, and it is "
                     f"seen from {(shared - cut) / FPS:.2f} s. Every time in the text for it counts from its own start. New "
                     f"action, cuts and words come after {shared / FPS:.2f} s.")
        if picture:
            text += (" Right after that it goes to its own start picture (the last <Picture>, after the references), which "
                     "sets the new scene: the same take runs on into it, and from there everything is as in that picture.")
        if seen:
            text += (" The first picture sent with this is the last frame of the clip before: describe the people, clothes, "
                     "place and light exactly as they are in it. It is not a reference picture and gets no <Picture> tag.")
    blocks = [f"Clip {k + 1}: {t[:1500]}" for k, t in enumerate(before) if t]
    while len(blocks) > 2 and sum(map(len, blocks)) > 3000:   # the first says who and where, the last what is going on
        blocks.pop(1)
    return text + ("\nThe clips before:\n" + "\n".join(blocks) if blocks else "")


class LunaH3Chain:
    DESCRIPTION = (
        "Makes one video from several H3 clips in one queue, with a song or without one. Connect a Luna-MetaBatch (its "
        "frames_per_batch is every clip's length, on the 17k+5 grid), write one prompt per clip in prompts, set how "
        "many clips, and queue once. Every clip after the first starts with the last frames of the clip before, "
        "locked, so the picture carries on.\n\n"
        "How a clip starts stands on the line of dashes before its prompt: --- carries on from the clip before, --- fresh "
        "starts a new scene with a cut, --- picture 2 carries on into picture card 2 of Luna-H3-AssetLoader (the card sets "
        "the new scene, the take runs on into it), --- fresh, picture 2 cuts to it. The reference cards stay in every "
        "clip.\n\n"
        "The song start and the overlap are set on Luna-H3-AssetLoader. Wire chain -> Luna-H3-AssetLoader chain, "
        "Luna-H3-ChainContinue, Luna-H3-ChainRemember and Luna-H3-ChainJoin; the loader's overlap -> the same three; "
        "seed -> Luna-H3-Sampler noise_seed; prompt -> the prompt writer (or the H3 node's prompt), context -> "
        "Luna-LLMPrompt context and last_frame -> Luna-LLMPrompt image.\n\n"
        "Stopped halfway? Turn carry_on on and queue again: the clips already made are not made again."
    )
    CATEGORY = "Luna-MinimaxH3"
    FUNCTION = "run"
    RETURN_TYPES = (CHAIN, "INT", "INT", "INT", "FLOAT", "STRING", "BOOLEAN", "STRING", "IMAGE", "BOOLEAN", "INT")
    RETURN_NAMES = ("chain", "seed", "clip", "frames", "seconds", "prompt", "is_first_clip", "context", "last_frame",
                    "fresh", "scene")
    OUTPUT_TOOLTIPS = (
        "Connect to Luna-H3-AssetLoader chain, Luna-H3-ChainContinue, Luna-H3-ChainRemember and Luna-H3-ChainJoin.",
        "Seed of this clip: seed + clip index. Connect to Luna-H3-Sampler noise_seed.",
        "This clip's number in the chain, from 1.",
        "Every clip's length in frames, from the batch manager.",
        "Every clip's length in seconds, frames / 24. Connect to Luna-H3-AssetLoader seconds.",
        "This clip's prompt: its block of prompts, else first_prompt on clip 1 and later_prompt on every other clip. "
        "Write sung times (in sync with <Audio 1> from 1.20 s to 3.40 s) and cuts ([Shot 2] At 00:03.000) from the first "
        "frame that is seen of the clip; on a clip that carries on they come out moved by the hidden start. Nothing on a "
        "clip that carry_on takes from disk, so no prompt is written for it.",
        "True on clip 1 only.",
        "This clip's place in the video, and the prompts of the clips before, for Luna-LLMPrompt context. Empty when the "
        "video is one clip.",
        "The last frame of the clip before, for Luna-LLMPrompt image: the prompt of this clip is then written again from "
        "what is really there. Empty on clip 1, on a fresh clip, and when name is empty.",
        "True on clip 1 and on every clip that starts fresh (--- fresh in prompts).",
        "Which scene this clip is in, from 1: one more at every fresh clip.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "meta_batch": ("VHS_BatchManager", {"forceInput": True,
                    "tooltip": "Luna-MetaBatch.meta_batch. It reruns the graph once per clip; its frames_per_batch is "
                               "every clip's length. Wire the same meta_batch into the Luna-SaveVideo that takes "
                               "Luna-H3-ChainJoin's images and audio."}),
                "clips": ("INT", {"default": 3, "min": 1, "max": 1000,
                    "tooltip": "How many clips the video has. With clips_already_made and carry_on off: how many clips "
                               "this run adds."}),
                "seed": ("INT", {"default": 12345, "min": 0, "max": 0xffffffffffffffff,
                    "tooltip": "Seed of clip 1; each later clip adds 1."}),
                "song_locked": ("BOOLEAN", {"default": True,
                    "tooltip": "On: the song is locked in every clip's latent (audio mask 0), so the previous clip's sound "
                               "is not copied; the overlap may be 22. Off: H3 makes the sound, the head copies the "
                               "previous clip's sound too, and the overlap must be 39 or more. Wire the switch that "
                               "chooses between the song and H3's own sound."}),
            },
            "optional": {
                "first_prompt": ("STRING", {"forceInput": True, "tooltip": "Prompt for clip 1, when prompts is empty."}),
                "later_prompt": ("STRING", {"forceInput": True,
                    "tooltip": "Prompt for every later clip, when prompts is empty. Not connected: first_prompt for all "
                               "clips."}),
                "clips_already_made": ("INT", {"default": 0, "min": 0, "max": 1000,
                    "tooltip": "With carry_on on: 0 keeps every clip on disk; another number keeps only that many and "
                               "makes the rest again, so set it back to 0 after that run. With carry_on off: 0 starts a new video; another number adds "
                               "clips after that many, in a file of their own."}),
                "prompts": ("STRING", {"multiline": True, "default": "",
                    "tooltip": "One prompt per clip, with a line of three dashes between two clips. The line says how the "
                               "next clip starts: --- carries on; --- fresh is a new scene with a cut; --- picture 2 "
                               "carries on into picture card 2; --- fresh, picture 2 cuts to it. A first line --- picture "
                               "1 is for clip 1. Fewer prompts than clips: the last one is used for the rest, which carry "
                               "on. Empty: first_prompt and later_prompt."}),
                "name": ("STRING", {"default": "",
                    "tooltip": "Name of this video: its clips are kept in output/luna_h3_chain/<name>/. Set here, "
                               "Luna-H3-ChainContinue and Luna-H3-ChainRemember use it instead of their own name. A new "
                               "video under a used name moves the old clips to <name>.previous."}),
                "carry_on": ("BOOLEAN", {"default": False,
                    "tooltip": "Off: a new video. On: carry on with the video of this name: its clips on disk are decoded "
                               "and saved again without being made again, and the missing ones are made, so the file "
                               "holds the whole video. Needs name here and save_whole_clip on Luna-H3-ChainRemember."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, meta_batch, clips, seed, song_locked, prompt=None, unique_id=None, first_prompt=None,
            later_prompt=None, clips_already_made=0, prompts="", name="", carry_on=False):
        frames = int(meta_batch.frames_per_batch)
        if not on_grid(frames):
            raise ValueError(f"{LOG} the batch manager's frames_per_batch is {frames}; H3 clips are 17k+5 frames "
                             f"(124, 141, 209, 243, 328, 362 ...).")
        name = _clean_name(name) if (name or "").strip() else ""
        clips, already, made = int(clips), int(clips_already_made), 0
        if carry_on:
            if not name:
                raise ValueError(f"{LOG} carry_on needs name on Luna-H3-Chain: the video whose clips it carries on.")
            # Counted once: this run's own clips land on the same disk and must not count as made.
            if _step(prompt, unique_id)[1] == 0:
                found = made_clips(name)
                if already > found:
                    raise ValueError(f"{LOG} clips_already_made is {already}, but only {found} whole clip(s) of "
                                     f"'{name}' are on disk (save_whole_clip on Luna-H3-ChainRemember keeps them).")
                meta_batch.luna_chain_made = min(already or found, clips)
                if meta_batch.luna_chain_made:
                    _check_decode(prompt, unique_id)
                print(f"{LOG} '{name}': {meta_batch.luna_chain_made} of {clips} clips are on disk; "
                      f"{clips - meta_batch.luna_chain_made} to make.")
            made = int(getattr(meta_batch, "luna_chain_made", 0))
        first_clip = 0 if carry_on else already
        blocks = parse_script(prompts)
        step = _advance(meta_batch, clips, prompt, unique_id)
        clip, total = first_clip + step, first_clip + clips
        if name and not carry_on and clip == 0:
            # Before anything is made: a new video stopped in its first clip leaves no old clips to carry on from.
            _put_aside(_folder(name))
        reuse = bool(carry_on) and clip < made

        def text_of(k):
            if blocks:
                return blocks[min(k, len(blocks) - 1)]["text"]
            return first_prompt if k == 0 or later_prompt is None else later_prompt

        def starts(k):
            """(starts fresh, its picture card or 0) of clip k. A prompt used again for the clips after it only carries on."""
            own = blocks[k] if k < len(blocks) else {"fresh": False, "picture": 0}
            return k == 0 or own["fresh"], own["picture"]

        fresh, picture = starts(clip)
        # joins: how many of the clips up to this one carry on, so the song knows where this clip starts.
        chain = {"clip": clip, "first_clip": first_clip, "song_locked": bool(song_locked), "frames": frames,
                 "manager": meta_batch, "name": name, "reuse": reuse, "clips": total, "fresh": fresh, "picture": picture,
                 "picture_max": max(starts(k)[1] for k in range(total)),
                 "all_fresh": [starts(k)[0] for k in range(total)],
                 "joins": sum(not starts(k)[0] for k in range(clip + 1)),
                 "joins_total": sum(not starts(k)[0] for k in range(total)),
                 "next_carries": clip + 1 < total and not starts(clip + 1)[0]}

        if step == 0 and not song_locked and total > 1 and frames % 3:
            print(f"{LOG} {frames} frames are {frames / FPS * AUDIO_HZ:.2f} steps of H3's sound, so each join moves H3's own "
                  f"sound by 8 ms. 141, 192, 243, 294 and 345 frames join exactly.")
        if step == 0 and blocks and len(blocks) != total:
            print(f"{LOG} {len(blocks)} prompt(s) for {total} clip(s): "
                  + (f"the last prompt is used for clips {len(blocks)} to {total}." if len(blocks) < total else
                     f"prompts {total + 1} to {len(blocks)} are not used."))
        text = text_of(clip)
        # The last frame of the clip before, for a writer that sees pictures (ChainJoin keeps the last frames on disk).
        last_frame, tail = None, os.path.join(_folder(name), "tail_%04d.safetensors" % (clip - 1)) if name else ""
        if not fresh and not reuse and os.path.isfile(tail):
            last_frame = _load(tail)["images"][-1:].float()
        shared = 0 if fresh else _loader_overlap(prompt, unique_id)
        cut = CUT if not name or _cut_inside(chain, name) else 0
        context = clip_context(clip, total, frames / FPS, [text_of(k) for k in range(clip)], last_frame is not None,
                               fresh, picture, shared, cut, bool(song_locked), chain["next_carries"])
        logging.info("%s clip %d of %d%s%s%s", LOG, clip + 1, total, " (from disk)" if reuse else "",
                     ", fresh" if fresh and clip else "", f", picture card {picture}" if picture else "")
        if reuse:
            text = ExecutionBlocker(None)
        elif text is None:
            text = ExecutionBlocker(f"{LOG} no prompt for clip {clip + 1}: write one in prompts, or wire first_prompt.")
        elif shared:
            text = shift_times(text, (shared - cut) / FPS)
        scene = sum(starts(k)[0] for k in range(clip + 1))
        return (chain, (int(seed) + clip) % (1 << 64), clip + 1, frames, frames / FPS, text, clip == 0, context, last_frame,
                fresh, scene)


def _guided(positive, latent, frame_index):
    """The conditioning with one more keyframe, as core's MiniMaxH3AddGuide writes it."""
    out = []
    for cond, extra in positive:
        extra = dict(extra)
        extra["minimax_keyframes"] = list(extra.get("minimax_keyframes") or []) + [
            {"resolved_frame_index": int(frame_index), "latent": latent}]
        out.append([cond, extra])
    return out


def _is_first_frame(kf) -> bool:
    """A keyframe as MiniMax H3 Image to Video sets its first frame: one picture on frame 0."""
    return isinstance(kf, dict) and kf.get("latent") is not None and "audio_latent" not in kf \
        and kf.get("resolved_frame_index") == 0 and (kf["latent"].ndim < 5 or kf["latent"].shape[2] == 1)


def _with_start(positive, frame_index, latent=None):
    """The conditioning with the clip's start picture on frame_index: `latent`, in place of any first frame that is there, or
    without one the first frame that is there, moved. The same conditioning when nothing changes. Other guides stay."""
    if latent is None and (frame_index == 0 or not any(map(_is_first_frame, positive[0][1].get("minimax_keyframes") or []))):
        return positive
    out = []
    for cond, extra in positive:
        keyframes = list(extra.get("minimax_keyframes") or [])
        if latent is None:
            keyframes = [dict(kf, resolved_frame_index=int(frame_index)) if _is_first_frame(kf) else kf for kf in keyframes]
        else:
            keyframes = [kf for kf in keyframes if not _is_first_frame(kf)]
        out.append([cond, dict(extra, minimax_keyframes=keyframes)])
    return out if latent is None else _guided(out, latent, frame_index)


def _picture(vae, image, video):
    """One picture as a keyframe latent at the clip's size, fitted as core's MiniMaxH3AddGuide fits it (centre crop)."""
    height, width = video.shape[-2] * 16, video.shape[-1] * 16
    pixels = comfy.utils.common_upscale(image[:1, ..., :3].movedim(-1, 1), width, height, "lanczos", "center")
    return vae.encode(pixels.movedim(1, -1))


class LunaH3ChainContinue:
    DESCRIPTION = (
        "On clip 1 and on a fresh clip this hands the latent on unchanged. On every other clip it copies the saved end of the "
        "clip before into the start of this latent and locks it (noise mask 0), right up to that clip's end; the cut lies "
        "17 frames inside the lock (Luna-H3-ChainJoin), so both sides of it are the same picture. A locked song stays as it "
        "is. H3's own sound is locked too, and let go over the last half second of the lock.\n\n"
        "Wire the clip's latent before sampling (after the song lock) into latent, then latent -> Luna-H3-Sampler "
        "latent_image and low_res_head -> Luna-H3-Sampler low_res_head. For a start picture: Luna-H3-AssetLoader "
        "start_picture -> first_image, the video VAE -> vae, and the H3 node's positive through this node (positive -> "
        "positive -> Luna-H3-Sampler positive). The references stay in positive."
    )
    CATEGORY = "Luna-MinimaxH3"
    FUNCTION = "continue_clip"
    RETURN_TYPES = ("LATENT", "LATENT", "IMAGE", "CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("latent", "low_res_head", "start_image", "positive", "positive_low")
    OUTPUT_TOOLTIPS = (
        "Latent for Luna-H3-Sampler latent_image. Clip 1 and fresh clips: unchanged. Other clips: starts with the end of the clip "
        "before, locked.",
        "The clip before's pass 1 tail, for Luna-H3-Sampler low_res_head. Empty on clip 1 and on fresh clips, or when no "
        "low_res_latent was saved.",
        "first_image on clip 1 and on fresh clips; empty on a clip that carries on, whose first frames are locked. For "
        "first_frame of MiniMax H3 Image to Video, when the positive does not go through this node.",
        "positive for Luna-H3-Sampler positive, with this clip's start picture: on frame 0 of a fresh clip, right after the lock "
        "on a clip that carries on. A first frame set by MiniMax H3 Image to Video is moved there too.",
        "The same for Luna-H3-Sampler positive_low. Empty when positive_low is not wired; the Sampler then takes positive.",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "chain": (CHAIN, {"tooltip": "From Luna-H3-ShotList.chain or Luna-H3-Chain.chain. For ShotList, use the "
                    "same film name on ChainContinue and ChainRemember."}),
                "overlap": ("INT", {"forceInput": True,
                    "tooltip": OVERLAP_TIP}),
                "latent": ("LATENT", {"tooltip": "This clip's H3 audio+video latent before sampling, after the song lock."}),
                "name": ("STRING", {"default": "chain",
                    "tooltip": "Same name as on Luna-H3-ChainRemember. The endings sit in output/luna_h3_chain/<name>/. "
                               "Not used when Luna-H3-Chain has a name."}),
                "keep_look_of_clip_1": ("BOOLEAN", {"default": False,
                    "tooltip": "Puts one frame of clip 1 into the hidden first frame of every clip that carries on, so colour "
                               "and faces may drift less over a long chain. That frame is another moment than the frames "
                               "after it. Join cuts it away, so it never shows."}),
            },
            "optional": {
                "first_image": ("IMAGE", {"tooltip": "The start picture of this clip: Luna-H3-AssetLoader start_picture "
                    "(empty on a clip without one). Any other picture is clip 1's."}),
                "vae": ("VAE", {"tooltip": "Video VAE. Needed for a start picture."}),
                "positive": ("CONDITIONING", {"tooltip": "The H3 node's positive. Wired through for a start picture."}),
                "positive_low": ("CONDITIONING", {"tooltip": "A second conditioning built at pass 1's size (with pictures "
                    "as first or last frame it keeps H3's own sound full). Unwired: positive."}),
                "picture_after": ("INT", {"default": 0, "min": 0, "max": 345,
                    "tooltip": "On a clip that carries on: how many frames after the lock its start picture stands. 0: right "
                               "after it. More: the take has that long to get there."}),
            },
        }

    @staticmethod
    def _same_song(chain, name, n, who):
        """A run that adds clips puts the song where the clips on disk leave it: they must have been made with this overlap
        and these fresh clips, or it starts somewhere else."""
        for k in range(1, chain["clip"]):
            path = ending_path(name, k)
            about = _metadata(path) if os.path.isfile(path) else {}
            if "head" not in about:
                continue
            fresh, made = chain["all_fresh"][k], int(about["head"])
            if bool(made) == fresh or (made and made != n):
                raise ValueError(f"{LOG} {who}: clip {k + 1} on disk "
                                 + (f"carries on with an overlap of {made} frames" if made else "starts fresh")
                                 + f", now it is {'a fresh clip' if fresh else f'{n} frames'}: the song would not start where "
                                   f"that video ends. Keep the overlap and the prompts of the clips already made.")

    def continue_clip(self, chain, latent, name, keep_look_of_clip_1, first_image=None, vae=None, overlap=None,
                      positive=None, positive_low=None, picture_after=0):
        who = "Luna-H3-ChainContinue"
        name = _video_name(chain, name)
        row = chain.get("schema") == "luna.scene-row/v1"
        n = _scene_overlap(chain, overlap, who) if row else _overlap(chain, overlap, who)
        clip = chain["scene"] - 1 if row else chain["clip"]
        fresh = n == 0 if row else chain.get("fresh", clip == 0)
        song_locked = chain["sound"] == "external" if row else chain["song_locked"]
        picture = any(a["role"] == "opening" for a in chain["assets"]) if row else chain.get("picture")
        path_for = _scene_path if row else ending_path
        video, audio = _streams(latent, who)
        if row and video.shape[2] != video_steps(chain["frames"]):
            raise ValueError(f"{LOG} {who}: scene {chain['scene_id']} needs an H3 latent for {chain['frames']} frames.")
        video_mask, audio_mask = _masks(latent, video, audio)
        # The latent says whether its sound is locked; the switch on Luna-H3-Chain is only checked against it.
        locked = bool(torch.all(audio_mask == 0))
        if song_locked and not locked:
            if row:
                raise ValueError(f"{LOG} {who}: scene {chain['scene_id']} requests external sound. "
                                 "Connect the song-locked AV latent to latent.")
            raise ValueError(f"{LOG} {who}: Luna-H3-Chain says the song is locked, but this latent's sound is not "
                             f"(its audio mask is not 0). Lock the song, or turn song_locked off and set the overlap "
                             f"to 39 or more.")
        if locked and not song_locked:
            print(f"{LOG} {who}: WARNING: song_locked is off on Luna-H3-Chain, but this latent's sound is locked: the "
                  f"song stays, the clip before's sound is not copied over it.")
        # A picture wired here for good is clip 1's; a later clip has the one its prompt names.
        image = first_image if picture or clip == 0 else None
        if picture and first_image is None:
            request = f"clip {clip + 1} requests an opening picture" if row else f"the prompt of clip {clip + 1} names picture {picture}"
            print(f"{LOG} {who}: WARNING: {request}, but no "
                  f"picture came in: wire Luna-H3-AssetLoader start_picture to first_image.")

        def placed(cond, index):
            """The conditioning with this clip's start picture on that frame."""
            if cond is None or image is None:
                return cond if cond is None else _with_start(cond, index)
            if vae is None:
                raise ValueError(f"{LOG} {who}: connect the video VAE to vae: the start picture needs it.")
            return _with_start(cond, index, _picture(vae, image, video))

        if fresh:
            if row and (chain.get("take") or {}).get("mode") == "draft":    # the draft's file says which scene it is
                latent = {**latent, "luna_scene": chain["take"]["made_for"]}
            return (latent, None, image, placed(positive, 0), placed(positive_low, 0))

        take = chain.get("take") if row else None
        path = str(_take_folder(take, "predecessor") / "ending.latent") if take else path_for(name, clip - 1)
        if not os.path.isfile(path):
            if row:
                raise ValueError(f"{LOG} {who}: scene {chain['scene_id']} needs the saved ending of "
                                 f"{chain['predecessor_id']}. Run that scene through ChainRemember with name '{name}'.")
            raise ValueError(f"{LOG} {who}: no saved ending at {path}. Use the same name on Luna-H3-ChainRemember "
                             f"and queue a fresh run.")
        if row:
            about = _metadata(path)
            if (about.get("scene_id") != chain["predecessor_id"] or
                    about.get("render_end") != str(chain["master_start_frame"] + n)):
                raise ValueError(f"{LOG} {who}: the saved ending does not match predecessor "
                                 f"{chain['predecessor_id']} at the expected time. Queue that scene again.")
        elif clip == chain["first_clip"] and song_locked:
            self._same_song(chain, name, n, who)
        data = _load(path)
        v_n, a_n = video_steps(n), audio_steps(n)
        src_video = data["video"]
        if src_video.shape[2] < v_n or v_n >= video.shape[2]:
            raise ValueError(f"{LOG} {who}: an overlap of {n} frames does not fit this clip or the saved ending.")
        if tuple(src_video.shape[:2]) + tuple(src_video.shape[3:]) != tuple(video.shape[:2]) + tuple(video.shape[3:]):
            raise ValueError(f"{LOG} {who}: the saved ending {tuple(src_video.shape)} and this latent "
                             f"{tuple(video.shape)} differ in size. Keep every clip at one size.")
        video = video.clone()
        video[:, :, :v_n] = src_video[:, :, -v_n:].to(video)
        video_mask[:, :, :v_n] = 0.0
        carry_audio = not row or (chain["sound"] == "native" and about.get("sound", chain.get("predecessor_sound", "native")) == "native")
        if carry_audio and not torch.all(audio_mask[..., :a_n] == 0):
            if a_n >= audio.shape[-1] or data["audio"].shape[-1] < a_n:
                raise ValueError(f"{LOG} {who}: an overlap of {n} frames does not fit this clip's sound.")
            audio = audio.clone()
            audio[..., :a_n] = data["audio"][..., -a_n:].to(audio)
            audio_mask[..., :a_n] = 0.0
            cut_inside = chain["visible_start"] < n if row else _cut_inside(chain, name)
            if cut_inside:
                audio_mask[..., a_n - RELEASE:a_n] = torch.arange(1, RELEASE + 1).to(audio_mask) / (RELEASE + 1)

        low_head = None
        if "low_video" in data:
            low_head = {"samples": data["low_video"][:, :, -v_n:].clone()}

        if keep_look_of_clip_1:
            first = _load(str(_take_folder(take, "first_id") / "ending.latent") if take else path_for(name, 0))
            # Each saved tail starts on a one-frame latent (overlap 5 + 17k -> 2 + 5k latents), so index 0 is one frame.
            video[:, :, :1] = first["video"][:, :, -v_n:][:, :, :1].to(video)
            # A chain begun before keep_shape (2026-11-30) can hold two pass 1 sizes; then the look frame stays full-size only.
            if low_head is not None and "low_video" in first and \
                    first["low_video"].shape[-2:] == low_head["samples"].shape[-2:]:
                low_head["samples"][:, :, :1] = first["low_video"][:, :, -v_n:][:, :, :1]

        out = latent.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor((video, audio))
        out["noise_mask"] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))

        at = n + max(0, int(picture_after))
        if image is not None and at >= frames_of(video.shape[2]):
            raise ValueError(f"{LOG} {who}: the start picture would stand on frame {at}, past the end of the clip. Lower "
                             f"picture_after.")
        if image is not None and positive is None:
            print(f"{LOG} {who}: WARNING: the start picture of clip {clip + 1} is not used: on a clip that carries on "
                  f"the H3 node's positive must go through this node.")
        logging.info("%s clip %d continues from %s (%d frames locked%s%s)", LOG, clip + 1, path, n,
                     f", start picture on frame {at}" if image is not None and positive is not None else "",
                     ", low-res head" if low_head is not None else "")
        return (out, low_head, None, placed(positive, at), placed(positive_low, at))


def _ending(video, audio, low, n):
    """The tail the next clip starts from: whole video and audio steps of the last n frames."""
    tensors = {"video": video[:, :, -video_steps(n):].detach().cpu().contiguous(),
               "audio": audio[..., -audio_steps(n):].detach().cpu().contiguous()}
    if low is not None:
        tensors["low_video"] = low[:, :, -video_steps(n):].detach().cpu().contiguous()
    return tensors


class LunaH3ChainRemember:
    DESCRIPTION = (
        "Saves the end of this clip so the next clip can continue from it: the video and audio tail of latent, and "
        "the video tail of low_res_latent when it is connected. Clip 1 of a new video moves the clips of an earlier one "
        "of the same name to <name>.previous.\n\nWire Luna-H3-Sampler latent -> latent and low_res_latent -> "
        "low_res_latent, saved -> Luna-H3-ChainJoin saved, and this node's latent -> the decode. With carry_on on "
        "Luna-H3-Chain a clip already on disk comes out of latent without being sampled again."
    )
    CATEGORY = "Luna-MinimaxH3"
    FUNCTION = "remember"
    OUTPUT_NODE = True
    RETURN_TYPES = (SAVED, "LATENT")
    RETURN_NAMES = ("saved", "latent")
    OUTPUT_TOOLTIPS = (
        "Connect to Luna-H3-ChainJoin saved, so the next clip starts only after this ending is on disk.",
        "This clip's latent: the sampled one, or the saved one when carry_on takes the clip from disk. Connect to the "
        "decode (Separate AV Latent).",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "chain": (CHAIN, {"tooltip": "From Luna-H3-ShotList.chain or Luna-H3-Chain.chain. Wire the sampler's "
                    "output here to save the ending for the next scene's ChainContinue."}),
                "overlap": ("INT", {"forceInput": True,
                    "tooltip": OVERLAP_TIP}),
                "latent": ("LATENT", {"lazy": True, "tooltip": "The sampled latent of this clip: Luna-H3-Sampler latent. "
                    "Not asked for when carry_on takes the clip from disk."}),
                "name": ("STRING", {"default": "chain", "tooltip": "Same name as on Luna-H3-ChainContinue. Not used when "
                    "Luna-H3-Chain has a name."}),
            },
            "optional": {
                "low_res_latent": ("LATENT", {"lazy": True,
                    "tooltip": "Luna-H3-Sampler low_res_latent. Saved, it becomes the next clip's low_res_head."}),
                "save_whole_clip": ("BOOLEAN", {"default": False,
                    "tooltip": "Also save this clip's whole latent (video, audio, low-res video) as whole_NNNN.latent "
                               "beside the endings, about 60 MB per 8 s clip at 2 MP. carry_on on Luna-H3-Chain needs "
                               "it."}),
            },
        }

    def check_lazy_status(self, chain, **kwargs):
        # Unconnected optional inputs are absent; None means connected and not evaluated yet.
        if chain.get("reuse") or (chain.get("take") or {}).get("mode") == "reuse":
            return []
        return [k for k in ("latent", "low_res_latent") if k in kwargs and kwargs[k] is None]

    def remember(self, chain, latent=None, name="chain", low_res_latent=None, save_whole_clip=False, overlap=None):
        who = "Luna-H3-ChainRemember"
        name = _video_name(chain, name)
        if chain.get("schema") == "luna.scene-row/v1":
            n = _scene_overlap(chain, overlap, who)
            clip = chain["scene"] - 1
            take = chain.get("take")
            drafting = bool(take) and take["mode"] == "draft"
            if take and not drafting:
                root = _take_folder(take)
                if take["mode"] == "reuse":
                    data = _load(str(root / "whole.latent"))
                    av = comfy.nested_tensor.NestedTensor((data["video"], data["audio"]))
                    return ([str(root / "ending.latent")], {"samples": av})
                if (root / "take.json").exists():
                    raise ValueError(f"{LOG} {who}: take {take['id']} is already published; queue a new candidate.")
            video, audio = _streams(latent, who)
            frames = chain["frames"]
            if video.shape[2] != video_steps(frames):
                raise ValueError(f"{LOG} {who}: scene {chain['scene_id']} needs an H3 latent for {frames} frames.")
            if drafting:        # only a look: the film keeps its takes and their endings
                return ([], latent)
            low = low_res_latent["samples"] if low_res_latent is not None else None
            if getattr(low, "is_nested", False):
                low = low.unbind()[0]
            path = str(root / "ending.latent") if take else _scene_path(name, clip)
            folder = os.path.dirname(path)
            os.makedirs(folder, exist_ok=True)
            if not take:
                _replace_from(folder, clip)
            about = dict(scene_id=chain["scene_id"], sound=chain["sound"], frames=frames, head=n,
                         render_end=chain["master_start_frame"] + frames)
            # A fresh scene has no incoming overlap. The next scene chooses how much to read.
            if take or save_whole_clip:
                streams = {"video": video, "audio": audio}
                if low is not None:
                    streams["low_video"] = low
                _save({key: value.detach().cpu().contiguous() for key, value in streams.items()},
                      str(root / "whole.latent") if take else _scene_path(name, clip, whole=True), **about)
            _save(_ending(video, audio, low, min(frames, max(_UNIT_OVERLAPS))), path, **about)
            return ([path], latent)
        n = _overlap(chain, overlap, who)
        path = ending_path(name, chain["clip"])
        folder = os.path.dirname(path)
        if chain.get("reuse"):
            whole = whole_path(name, chain["clip"])
            if not os.path.isfile(whole):
                raise ValueError(f"{LOG} {who}: clip {chain['clip'] + 1} is not on disk ({whole}).")
            data = _load(whole)
            video, audio = data["video"], data["audio"]
            # Written again from the whole clip: the overlap may have changed since.
            about = _metadata(whole)
            made = int(about.get("overlap") or n)
            if chain["clip"] > 0:
                again = f"Set clips_already_made to {chain['clip']} on Luna-H3-Chain to make it again"
                if "head" not in about:
                    raise ValueError(f"{LOG} {who}: clip {chain['clip'] + 1} on disk was made for another kind of join (before "
                                     f"2026-12-01). {again}, or start a new video (carry_on off).")
                if bool(int(about["head"])) == bool(chain.get("fresh")):
                    raise ValueError(f"{LOG} {who}: clip {chain['clip'] + 1} on disk "
                                     + ("carries on, its prompt now says --- fresh. " if chain.get("fresh") else
                                        "starts fresh, its prompt now says it carries on. ") + again + ".")
            if made != n and chain["clip"] > 0 and chain["song_locked"]:
                raise ValueError(f"{LOG} {who}: clip {chain['clip'] + 1} on disk was made with an overlap of {made} frames, "
                                 f"now it is {n}: the song would not fit. Set the overlap on Luna-H3-AssetLoader back to "
                                 f"{made}, or start a new video (carry_on off).")
            _save(_ending(video, audio, data.get("low_video"), n), path, frames=frames_of(video.shape[2]), overlap=made,
                  head=0 if chain["clip"] == 0 else int(about["head"]))
            return ([path], {"samples": comfy.nested_tensor.NestedTensor((video, audio))})
        video, audio = _streams(latent, who)
        if chain["clip"] == chain["first_clip"] == 0 and not chain.get("name"):   # with a name Luna-H3-Chain did it
            _put_aside(folder)
        os.makedirs(folder, exist_ok=True)
        _replace_from(folder, chain["clip"])
        low = None
        if low_res_latent is not None:
            low = low_res_latent["samples"]
            low = low.unbind()[0] if getattr(low, "is_nested", False) else low
        # head: how many frames of the clip before this clip starts with, so ChainJoin cuts what is really there.
        about = {"frames": frames_of(video.shape[2]), "overlap": n,
                 "head": 0 if chain.get("fresh", chain["clip"] == 0) else n}
        if save_whole_clip:
            whole = {"video": video.detach().cpu().contiguous(), "audio": audio.detach().cpu().contiguous()}
            if low is not None:
                whole["low_video"] = low.detach().cpu().contiguous()
            _save(whole, whole_path(name, chain["clip"]), **about)
        # Last, so a clip counts as made (made_clips) only when both are there.
        _save(_ending(video, audio, low, n), path, **about)
        return ([path], latent)


def cut_of(count, frames, n):
    """`count` delivered frames of a clip of `frames` frames, the first n shared with the clip before -> (how many
    delivered frames one H3 frame became, where the new frames start), or None when the count is not a multiple.
    An interpolator puts m - 1 frames into each gap, (frames - 1) * m + 1 in all, so H3 frame i is delivered frame i * m
    and the clip before ended on frame (n - 1) * m; a plain repeat gives frames * m."""
    if frames > 1 and count > 1 and (count - 1) % (frames - 1) == 0:
        m = (count - 1) // (frames - 1)
        return m, ((n - 1) * m + 1 if n > 0 else 0)
    if count % frames == 0 and count:
        m = count // frames
        return m, n * m
    return None


def _rms(wave):
    return float(wave.double().square().mean().sqrt()) if wave.numel() else 0.0


def _scene_audio(row, audio):
    who = "Luna-H3-ChainJoin"
    start, end = row["visible_start"], row["visible_end"]
    silent = row["sound"] == "silent"
    if not silent and audio is None:
        raise ValueError(f"{LOG} {who}: missing {row['sound']} sound for scene {row['scene_id']}.")
    rate = 48000 if silent or row.get("mixed_audio") else int(audio["sample_rate"])
    fps = row["fps"]
    origin = row["master_start_frame"]
    begin = round((origin + start) * rate / fps) - round(origin * rate / fps)
    length = round((origin + end) * rate / fps) - round((origin + start) * rate / fps)
    if silent:
        wave = torch.zeros(1, 2, length)
    else:
        whole = audio["waveform"].detach().to(device="cpu", dtype=torch.float32)
        source_rate = int(audio["sample_rate"])
        if source_rate != rate:
            from torchaudio.functional import resample
            whole = resample(whole, source_rate, rate)
        if row.get("mixed_audio") and whole.shape[1] == 1:
            whole = whole.expand(-1, 2, -1)
        wave = whole[..., begin:begin + length]
        short = length - wave.shape[-1]
        if short:
            wave = torch.nn.functional.pad(wave, (0, short), mode="reflect" if short < wave.shape[-1] else "constant")
    return {"waveform": wave, "sample_rate": rate}


def _preview_take(folder, images, audio, fps):
    import nodes
    saver = nodes.NODE_CLASS_MAPPINGS.get("Luna-SaveVideo")
    if saver is None:
        raise ValueError(f"{LOG} Take previews require Luna-SaveVideo from Luna-Media-Tools.")
    result = saver().combine(images=images, frame_rate=fps, codec="H.264", container="MP4",
                             bit_depth="Auto", quality=16, pingpong=False, save_metadata=False,
                             filename_prefix="preview", output_path=str(folder), save_output=True,
                             pass_frames=False, audio=audio, audio_codec="AAC", save_prompt=False)
    encoded = Path(result["result"][1])
    if encoded.parent.resolve() != folder.resolve() or encoded.suffix.lower() != ".mp4":
        raise ValueError(f"{LOG} Preview encoder returned an unexpected file: {encoded}")
    encoded.replace(folder / "preview.mp4")


def _film_audio(row, clip_audio, folder):
    """Spool each run separately. Only the final row gives the saver a faded master."""
    run = row["film_run"]
    if not isinstance(run, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", run):
        raise ValueError(f"{LOG} Invalid ShotList film run ID.")
    rate, wave = clip_audio["sample_rate"], clip_audio["waveform"]
    scratch = folder / run
    if scratch.resolve() != scratch.absolute():
        raise ValueError("Unexpected link in the ShotList audio spool.")
    step = row["scene"] - 1
    if row["scene"] < row["scenes"]:
        scratch.mkdir(parents=True, exist_ok=True)
        _save({"waveform": wave.clone().contiguous()}, str(scratch / f"sound_{step}.safetensors"), rate=rate)
        return clip_audio
    parts = []
    for index in range(step):
        path = scratch / f"sound_{index}.safetensors"
        if not path.is_file():
            raise ValueError(f"{LOG} Luna-H3-ChainJoin: missing sound for scene {index + 1} of this film run.")
        part = _load(str(path))["waveform"]
        if _metadata(str(path)).get("rate") != str(rate) or part.shape[:-1] != wave.shape[:-1]:
            raise ValueError(f"{LOG} Luna-H3-ChainJoin: audio format changed between film scenes.")
        parts.append(part)
    track = torch.cat([*parts, wave], dim=-1) if parts else wave
    fade = round(row.get("audio_fade_frames", 0) * rate / row["fps"])
    if not 0 <= fade <= track.shape[-1]:
        raise ValueError(f"{LOG} The ending fade must fit inside the finished soundtrack.")
    if fade:
        if not parts:
            track = track.clone()  # A single-scene preview keeps the unfaded delivery audio.
        ramp = torch.linspace(1., 0., fade, dtype=track.dtype) if fade > 1 else track.new_zeros(1)
        track[..., -fade:] *= ramp
    if parts:
        parts.clear()
        del part
        for index in range(step):
            (scratch / f"sound_{index}.safetensors").unlink()
        scratch.rmdir()
    return {"waveform": track, "sample_rate": rate}


def _join_scene(row, images, audio, saved, overlap):
    who = "Luna-H3-ChainJoin"
    _scene_overlap(row, overlap, who)
    frames, start, end = row["frames"], row["visible_start"], row["visible_end"]
    if images.shape[0] != frames or not 0 <= start < end <= frames:
        raise ValueError(f"{LOG} {who}: scene {row['scene_id']} needs its {frames} decoded frames before trimming.")
    take = row.get("take")
    if take and take["mode"] == "draft":
        clip_audio = _scene_audio(row, audio)
        return images[start:end], clip_audio, clip_audio
    ending = Path(saved[-1])
    made = _metadata(str(ending))
    if (made.get("scene_id") != row["scene_id"] or made.get("frames") != str(frames)
            or made.get("render_end") != str(row["master_start_frame"] + frames)):
        raise ValueError(f"{LOG} {who}: saved ending does not match scene {row['scene_id']}.")
    if take:
        folder = _take_folder(take)
        if ending.resolve() != (folder / "ending.latent").resolve():
            raise ValueError(f"{LOG} {who}: saved ending does not match take {take['id']}.")
        sound_path = str(folder / "audio.safetensors")
    if take and take["mode"] == "reuse":
        clip_audio = {"waveform": _load(sound_path)["waveform"], "sample_rate": int(_metadata(sound_path)["rate"])}
    else:
        clip_audio = _scene_audio(row, audio)
        if take:
            if (folder / "take.json").exists():
                raise ValueError(f"{LOG} {who}: take {take['id']} was already published.")
            _save({"waveform": clip_audio["waveform"].clone().contiguous()}, sound_path, rate=clip_audio["sample_rate"])
            _preview_take(folder, images[start:end], clip_audio, row["fps"])
            _take_store().publish(take, row)
    track = clip_audio
    if row.get("film_run"):
        if take and take.get("project_id"):
            spool = _projects().join_folder(take["film_id"], take["project_id"])
        elif take:
            import folder_paths
            spool = Path(folder_paths.get_temp_directory()) / "luna_h3_join" / take["film_id"]
        else:
            spool = ending.parent / "joins"
        track = _film_audio(row, clip_audio, spool)
    logging.info("%s scene %s: render [%d,%d) -> film [%d,%d)", who, row["scene_id"], start, end,
                 row["film_start"], row["film_start"] + end - start)
    return images[start:end], track, clip_audio


class LunaH3ChainJoin:
    DESCRIPTION = (
        "ShotList rows: wire the full decoded scene, its delivery audio and ChainRemember.saved. "
        "The row selects the visible picture and sound. Whole script delivers the complete soundtrack. "
        "For Luna-H3-Chain: cuts the frames a clip shares with the one before, so every frame is there once, and keeps each clip's sound for "
        "the end: the batch manager's Luna-SaveVideo gets one continuous video and one soundtrack. The cut lies 17 frames "
        "before the end of the clip before, inside the frames both clips have, so it is between two equal pictures. A fresh "
        "clip starts with a plain cut.\n\nWire the "
        "decoded frames into images, the clip's sound (the song window from Luna-H3-AssetLoader audio, or the decoded "
        "audio) into audio, Luna-H3-ChainRemember saved into saved; images and audio -> Luna-SaveVideo with meta_batch. "
        "To watch every clip when it is done: images and clip_audio -> a second Luna-SaveVideo without meta_batch. "
        "Interpolated frames (Luna-RTXFrameGen before this node) are taken; save them at their own frame rate."
    )
    CATEGORY = "Luna-MinimaxH3"
    FUNCTION = "join"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "AUDIO", "AUDIO")
    RETURN_NAMES = ("images", "audio", "clip_audio")
    OUTPUT_TOOLTIPS = (
        "This clip without the shared frames. Connect to Luna-SaveVideo images (the one with meta_batch).",
        "The whole soundtrack on the last clip. Connect to the same Luna-SaveVideo audio.",
        "This clip's own sound, cut to images, on every clip. Connect to a per-clip Luna-SaveVideo (no meta_batch).",
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "chain": (CHAIN, {"tooltip": "From Luna-H3-ShotList.chain or Luna-H3-Chain.chain."}),
                "overlap": ("INT", {"forceInput": True,
                    "tooltip": OVERLAP_TIP}),
                "images": ("IMAGE", {"tooltip": "Decoded frames of this clip."}),
                "audio": ("AUDIO", {"lazy": True, "tooltip": "Sound of this clip: the song window or the decoded audio."}),
                "saved": (SAVED, {"tooltip": "From Luna-H3-ChainRemember. The next clip starts only after the ending is saved."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def check_lazy_status(self, chain, audio=None, **kwargs):
        if chain.get("schema") == "luna.scene-row/v1" and (
                chain["sound"] == "silent" or (chain.get("take") or {}).get("mode") == "reuse"):
            return []
        return ["audio"] if audio is None else []

    def join(self, chain, images, audio, saved, overlap=None):
        if chain.get("schema") == "luna.scene-row/v1":
            return _join_scene(chain, images, audio, saved, overlap)
        who = "Luna-H3-ChainJoin"
        clip, manager = chain["clip"], chain["manager"]
        n = _overlap(chain, overlap, who)
        folder = os.path.dirname(saved[-1])
        # What the clip itself says: its length, and how much of the clip before it starts with (a clip from disk may have
        # been made with another overlap).
        made = _metadata(saved[-1])
        frames = int(made.get("frames") or chain["frames"])
        fresh = chain.get("fresh", clip == 0)
        head = int(made["head"]) if "head" in made else (0 if fresh else n)
        last, joined = bool(manager.has_closed_inputs), clip > chain["first_clip"]
        # The first clip of a file of its own starts after all it shares: the clip before was shown to its end.
        inside = bool(head) and _cut_inside(chain, os.path.basename(folder))
        fits = cut_of(images.shape[0], frames, head - CUT if inside else head)
        if fits is None:
            raise ValueError(f"{LOG} {who}: the clip has {images.shape[0]} frames, the chain makes {frames} at 24 fps. "
                             f"Interpolation may multiply them (2x, 3x ...), but nothing may cut or add frames "
                             f"before this node.")
        times, start = fits
        rate = FPS * times
        carries = not last and chain.get("next_carries", True)
        end = images.shape[0] - (CUT * times if carries else 0)
        if end <= start:
            raise ValueError(f"{LOG} {who}: the clip ({frames} frames) is too short for an overlap of {n} frames.")

        # The last frame, for the prompt of the next clip: the one it really goes on from.
        tails = os.path.join(folder, "tail_%04d.safetensors")
        if carries:
            _save({"images": images[-1:].to(device="cpu", dtype=torch.float16).contiguous()}, tails % clip)
        elif os.path.isfile(tails % clip):   # left by an earlier run
            os.remove(tails % clip)
        if joined and clip >= 2 and os.path.isfile(tails % (clip - 2)):   # done with
            os.remove(tails % (clip - 2))
        images = images[start:end]
        if not last and not carries and times > 1 and (start + images.shape[0]) % times == 1:
            # Interpolated frames end on the clip's last frame, so the next clip would come times - 1 frames too early.
            images = torch.cat((images, images[-1:].expand(times - 1, *images.shape[1:])))

        # The sound, cut and padded to the picture's length, so small offsets cannot add up down the chain. H3's own sound
        # can be a few milliseconds short of the picture; that gap is filled with the clip's last sound mirrored, not
        # silence, so the join does not click.
        sr = int(audio["sample_rate"])
        whole = audio["waveform"].detach().to(device="cpu", dtype=torch.float32)
        if chain.get("reuse") and chain["song_locked"] and abs(whole.shape[-1] / sr - frames / FPS) > 1.5 / FPS:
            raise ValueError(f"{LOG} {who}: clip {clip + 1} on disk is {frames / FPS:.2f} s long, the song window "
                             f"{whole.shape[-1] / sr:.2f} s: it was made with another clip length. Set the length it was "
                             f"made with, or start a new video (carry_on off).")
        begin, length = round(start / rate * sr), round(images.shape[0] / rate * sr)
        sound = os.path.join(folder, "sound_%04d.safetensors")
        before = sound % (clip - 1)
        if joined and head and not chain["song_locked"] and os.path.isfile(before):
            # Core's audio decode sets each clip's level by itself; both clips hold the same sound up to the cut.
            part = _load(before)["waveform"]
            common = min(part.shape[-1], begin, sr)
            ref, now = _rms(part[..., part.shape[-1] - common:]), _rms(whole[..., begin - common:begin])
            if ref > 1e-3 and now > 1e-3:
                gain = min(max(ref / now, LOUDNESS[0]), LOUDNESS[1])
                if abs(gain - 1.0) > 0.01:
                    whole = whole * gain
                    logging.info("%s clip %d loudness match: %.3f", LOG, clip + 1, gain)
        wave = whole[..., begin:begin + length]
        short = length - wave.shape[-1]
        if 0 < short < wave.shape[-1] and wave.ndim == 3:
            wave = torch.nn.functional.pad(wave, (0, short), mode="reflect")
        else:
            wave = torch.nn.functional.pad(wave, (0, max(0, short)))
        wave = wave.contiguous()
        # A little of the sound before the cut travels with the clip, for the crossfade.
        lead = min(round(CROSSFADE * sr), begin) if joined else 0
        _save({"waveform": torch.cat((whole[..., begin - lead:begin], wave), dim=-1).contiguous(),
               "sample_rate": torch.tensor(sr)}, sound % clip, lead=lead, held=CUT if carries else 0)
        clip_audio = {"waveform": wave, "sample_rate": sr}
        out = clip_audio
        if last:
            # The meta-batch save ignores the sound until the last clip, then muxes the whole track.
            chunks = []
            for k in range(chain["first_clip"], clip + 1):
                part_path = sound % k
                if not os.path.isfile(part_path):
                    raise ValueError(f"{LOG} {who}: the sound of clip {k + 1} is missing ({part_path}). "
                                     f"Queue a fresh run.")
                part, fade = _load(part_path), int(_metadata(part_path).get("lead") or 0)
                if int(part["sample_rate"]) != sr or part["waveform"].shape[:-1] != wave.shape[:-1]:
                    raise ValueError(f"{LOG} {who}: the sample rate or the channels changed between clips.")
                piece = part["waveform"]
                if fade and chunks and chunks[-1].shape[-1] >= fade:
                    ramp = (torch.arange(fade, dtype=torch.float32) + 1) / (fade + 1)
                    chunks[-1][..., -fade:] = chunks[-1][..., -fade:] * (1 - ramp) + piece[..., :fade] * ramp
                elif chunks and not chain["song_locked"]:
                    # A fresh clip brings its own sound: the two meet at nothing, so the cut does not click.
                    edge = min(round(CUT_FADE * sr), chunks[-1].shape[-1], piece.shape[-1])
                    ramp = (torch.arange(edge, dtype=torch.float32) + 1) / (edge + 1)
                    piece = piece.clone()
                    chunks[-1][..., chunks[-1].shape[-1] - edge:] *= ramp.flip(0)
                    piece[..., :edge] *= ramp
                chunks.append(piece[..., fade:].clone())
            track = torch.cat(chunks, dim=-1)
            if not chain["song_locked"]:   # matched levels may go past full scale; the save would clip them
                track = track / max(1.0, float(track.abs().max()))
            out = {"waveform": track, "sample_rate": sr}
        logging.info("%s clip %d joined after %s", LOG, clip + 1, ", ".join(saved))
        return (images, out, clip_audio)


NODE_CLASS_MAPPINGS = {
    "Luna-H3-Chain": LunaH3Chain,
    "Luna-H3-ChainContinue": LunaH3ChainContinue,
    "Luna-H3-ChainRemember": LunaH3ChainRemember,
    "Luna-H3-ChainJoin": LunaH3ChainJoin,
}
NODE_DISPLAY_NAME_MAPPINGS = {k: k for k in NODE_CLASS_MAPPINGS}
