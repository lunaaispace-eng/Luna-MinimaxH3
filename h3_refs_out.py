"""Luna-H3-RefsOut — one wire in, every MiniMax H3 reference socket out.

The Luna-H3-AssetLoader already knows what each thing it loaded is and what number
the model will give it. Carrying that across the canvas as eighteen wires throws
that knowledge away and makes you re-establish it by hand every time the loader
moves. This node takes the loader's single `refs` output and fans it back out
into sockets named exactly like H3's own, so the wiring is mechanical.

Deliberately NOT a generic bundle. The pattern this is modelled on
(PlagueKind's Bundle In / Bundle Out) uses `"*"` wildcard sockets on both ends
and maps them positionally, which works but throws type checking away with it —
nothing stops an AUDIO landing in `ref_image_3`, and nothing complains until the
sampler does. Here the payload's shape is known, so every socket carries its
real type and a mis-wire is refused by the frontend.

There is no Bundle In: the Luna-H3-AssetLoader IS the bundle in. A second node to
assemble what one node already assembled would only add a place for the order to
go wrong.

Switches. One per category (pictures, clips, clip sound, sounds, song). An off
category delivers nothing: its sockets return None, and H3 skips a socket that
delivers nothing (core nodes_minimax_h3.py skips None values). The brief is then
REBUILT from the loader's per-item descriptions (`refs["items"]`) with H3's numbering
recounted for what is still on: switch a clip's sound off and the standalone sounds
move down to <Audio 1>. Wire this node's `asset_brief`, not the loader's, into the
prompt writer. Refs without `items` (older data) fall back to the loader's own brief
when every switch is on, else a brief built from the counts.

The @ names. When `refs` carries `naming` (luna_naming.make), the brief gets the names line
recounted for the switches (luna_naming.remake), written in the minimax row. Without `naming`
the brief is exactly what it was before the names existed.

The brief is luna_naming.inventory of the loader's items, the one text the Asset Loader writes too, so
the loaders' warnings (`items["extra"]`) stay whatever is switched off. The `refs` output, appended last,
is the input bundle filtered the same way: what this node delivers, its items and naming remade, and its
brief this node's asset_brief, so luna_naming.inventory(refs["items"], refs["naming"]) gives that brief.
(`song_lock` comes after it, in slot 21, so no saved link moves.)

The song lock. `audio` is the song, the full mix, always. `song_lock`, appended last, feeds the audio VAE
encode of the song lock: the same full mix, or with the `vocals` switch on the vocal stem (`refs["vocals"]`)
when the bundle has one. Song switch off: both deliver nothing. The vocals switch is the last widget and
defaults off, so a saved node opens as it was.

A scene's bundle (Luna-H3-AssetLoader on a ShotList scene) carries a `naming` made by
asset_library.scene_naming: it numbers by the scene's own order and the stored @ numbers, so the switches
recount it with asset_library.remake_scene, not luna_naming.remake. The opening, the ending and the timed
guides are never references: this node adds none, their lines stay in `items["extra"]` and their @ names
read "not sent", whatever is switched. The note this node adds (what the song lock carries) goes into the
filtered bundle's `items["extra"]` too, so the brief is always luna_naming.inventory of what it delivers.

Socket names are 0-based to match H3's (`ref_image_0`), while the prompt tags in
`asset_brief` are 1-based (`<Picture 1>`), because that is H3's own
inconsistency — its Autogrow sockets count from 0 and its tokenizer counts from
1. Absorbing it here is better than renumbering silently and having the brief
disagree with the graph.
"""

from __future__ import annotations

from . import asset_library
from .luna_naming import from_refs, inventory, put_names_line, remake

# Refs Out feeds MiniMax H3 and its inventory lines are MiniMax tags, so its @ names line is always written in
# the minimax row, whatever row the loader named its items for (a Qwen-target Luna-ImageLoader included).
ROW = "minimax"
TAG = "[Luna-H3-RefsOut] "
MAX_IMAGES = 9
MAX_VIDEOS = 3
MAX_AUDIOS = 3


def _slot(items, i):
    """Item i, or None when fewer were loaded. Never a black frame — an empty
    socket leaves H3's Autogrow slot unconnected, which is what "not supplied"
    means; a zero tensor would be a silent black reference."""
    if not items or i >= len(items):
        return None
    return items[i]


class LunaH3RefsOut:
    DEPRECATED = True
    DESCRIPTION = (
        "Unpacks the Luna-H3-AssetLoader's `refs` output into every MiniMax H3 reference "
        "socket. Park it beside the H3 node and the loader stays one wire away, wherever "
        "you move it. Socket names match H3's own, so each one drags straight across. "
        "Sockets past what was loaded stay empty.\n\n"
        "Five switches (ref_image, ref_video, ref_video_audio, ref_audio, audio) turn a category off: its sockets "
        "then deliver nothing, which H3 skips, and `asset_brief` is rebuilt for what is left with "
        "the numbering recounted, the @ names line included. Wire this node's `asset_brief` to the prompt "
        "writer. `audio` is the "
        "song (always the full mix), for the save node and the film. `song_lock` feeds the audio VAE "
        "encode of the song lock: the full mix, or with `vocals` on the vocal stem. `refs` is the bundle as "
        "this node delivers it, for a writer's refs."
    )
    CATEGORY = "Luna-MinimaxH3"
    FUNCTION = "unpack"

    RETURN_TYPES = (
        ("IMAGE",) * MAX_IMAGES
        + ("IMAGE",) * MAX_VIDEOS
        + ("AUDIO",) * MAX_VIDEOS
        + ("AUDIO",) * MAX_AUDIOS
        + ("STRING",)
        + ("AUDIO",)     # saved links keep their slots
        + ("LUNA_H3_REFS",)   # appended after audio
        + ("AUDIO",)     # LAST: song_lock, appended after refs
    )
    RETURN_NAMES = (
        tuple(f"ref_image_{i}" for i in range(MAX_IMAGES))
        + tuple(f"ref_video_{i}" for i in range(MAX_VIDEOS))
        + tuple(f"ref_video_audio_{i}" for i in range(MAX_VIDEOS))
        + tuple(f"ref_audio_{i}" for i in range(MAX_AUDIOS))
        + ("asset_brief",)
        + ("audio",)
        + ("refs",)
        + ("song_lock",)
    )
    OUTPUT_TOOLTIPS = (
        tuple(
            f"Picture {i + 1} at its original size, for H3's ref_image_{i} socket."
            for i in range(MAX_IMAGES)
        )
        + tuple(
            f"Video {i + 1} as a 24 fps frame batch on H3's 17k+5 grid, for ref_video_{i}."
            for i in range(MAX_VIDEOS)
        )
        + tuple(
            f"The soundtrack of video {i + 1}, trimmed to the same window, for "
            f"ref_video_audio_{i}. Empty if that clip had no audio or none was wanted."
            for i in range(MAX_VIDEOS)
        )
        + tuple(
            f"Standalone reference audio {i + 1}, for ref_audio_{i}."
            for i in range(MAX_AUDIOS)
        )
        + (
            "The inventory string, rebuilt for the categories switched on, with H3's numbering "
            "recounted, and the @ names line rebuilt the same way ('@ names: @image1 = <Picture 1>; "
            "@audio2 = <Audio 1>; ...', 'not sent' for a card that is off or on the shot), always in MiniMax "
            "tags. For Luna-LLMPrompt's or Luna-LLMPromptAPI's asset_brief: the writer takes its @ names map "
            "from this line, so it matches what the ref sockets deliver.",
            "The song window, always the full mix (the loader's `audio`), when the song switch is on; else "
            "empty. For Luna-SaveVideo's audio (the film's sound). Never for the song lock: that is song_lock, which is "
            "empty in a scene whose sound is H3's own or silent while this still carries the film's mix.",
            "The refs bundle as this node delivers it: images and roles, videos, video_audios, audios, song and "
            "vocals (the vocal stem follows the song switch) filtered by the switches, items and the @ names "
            "remade for them, brief = this node's asset_brief; every other key (keyframes, width, height) kept. "
            "For Luna-LLMPrompt's or Luna-LLMPromptAPI's refs, so the writer sees what H3 receives.",
            "The song lock, for the audio VAE encode that makes the song lock's latent: the full mix, or with "
            "the vocals switch on the vocal stem (the voices alone). Song switch off: empty. Vocals on and the "
            "song has no stem: the full mix, with a WARNING in the console and in asset_brief.",
        )
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "refs": ("LUNA_H3_REFS", {
                    "tooltip": "The `refs` output of Luna-H3-AssetLoader (or Luna-ImageLoader). Its @ names map "
                               "(`naming`) is recounted for the switches into asset_brief's @ names line.",
                }),
                "pictures": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Off: the nine ref_image sockets deliver nothing (H3 skips an empty socket) and "
                               "the pictures leave asset_brief.",
                }),
                "clips": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Off: the three ref_video sockets deliver nothing, and so do the clip "
                               "soundtracks (they ride with their clip). The clips leave asset_brief.",
                }),
                "clip_sound": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Off: the three ref_video_audio sockets deliver nothing (H3 skips them). "
                               "The standalone sounds then count from <Audio 1> in asset_brief.",
                }),
                "sounds": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Off: the three ref_audio sockets deliver nothing and the standalone "
                               "sounds leave asset_brief.",
                }),
                "song": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Off: the `audio` and `song_lock` outputs deliver nothing, and the song line "
                               "(and the vocal stem's) leaves asset_brief.",
                }),
            },
            "optional": {
                "vocals": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Chooses what `song_lock` carries, which feeds the audio VAE encode of the song lock. "
                               "Off: the full mix. On: the vocal stem, the voices alone, and asset_brief says so. "
                               "`audio` is the full mix either way. A song with no stem: the full mix, with a WARNING "
                               "that names the scene and the song. Needs the song switch on.",
                }),
            },
        }

    def unpack(self, refs, pictures=True, clips=True, clip_sound=True, sounds=True, song=True, vocals=False):
        refs = refs if isinstance(refs, dict) else {}
        # An off category hands back None for every socket of it; clips off also silences
        # the clip soundtracks, which belong to their clip.
        images = (refs.get("images") or []) if pictures else []
        videos = (refs.get("videos") or []) if clips else []
        video_audios = (refs.get("video_audios") or []) if clips and clip_sound else []
        audios = (refs.get("audios") or []) if sounds else []
        brief = build_brief(refs, pictures, clips, clip_sound, sounds, song, vocals)
        lock, note, missing = song_lock(refs, song, vocals)
        if missing:
            print(TAG + note)
        return (
            tuple(_slot(images, i) for i in range(MAX_IMAGES))
            + tuple(_slot(videos, i) for i in range(MAX_VIDEOS))
            + tuple(_slot(video_audios, i) for i in range(MAX_VIDEOS))
            + tuple(_slot(audios, i) for i in range(MAX_AUDIOS))
            + (brief, _film_audio(refs) if song else None)
            + (switched_refs(refs, brief, pictures, clips, clip_sound, sounds, song, vocals),)
            + (lock,)
        )


VOCALS_NOTE = "The song lock is the vocal stem, the voices alone, not the full mix."
MIX_NOTE = "The song lock is the full mix."


def song_lock(refs, song=True, vocals=False):
    """(the `song_lock` AUDIO or None, the line it adds to the brief or "", True when that line is the missing-stem warning).

    Song switch off, or no song in the bundle: nothing, and nothing to say (no song, so no missing stem).
    Vocals off: the full mix, no line. Vocals on: the stem (`refs["vocals"]`), and a line saying so.
    PROPOSED, not decided by the user: vocals on and the song has no stem -> the full mix, and a WARNING that names the
    scene and the song, printed and in the brief. When the user decides, only this branch changes."""
    mix = refs.get("song") if song else None
    stem = refs.get("vocals") if song else None
    if vocals and stem is not None:
        return stem, VOCALS_NOTE, False
    if mix is None or not vocals:
        # A scene's loader leaves the lock's job to this node's switch, so the brief says it here, in both states.
        scene = refs.get("scene") if song and refs.get("sound") == "external" else None
        if isinstance(scene, dict) and mix is not None:
            return mix, MIX_NOTE, False
        if isinstance(scene, dict) and stem is not None:
            return None, (f"WARNING: {asset_library.scene_label(scene)} has a vocal stem and no full mix, and the vocals switch is "
                          f"off: song_lock is empty."), True
        return mix, "", False
    scene = refs.get("scene")
    where = asset_library.scene_label(scene) if isinstance(scene, dict) else "this bundle"
    note = (f"WARNING: the vocals switch is on, but {where} has no vocal stem for {_song_name(refs)}; "
            f"song_lock carries the full mix instead.")
    return mix, note.encode("ascii", "replace").decode("ascii"), True


def _film_audio(refs):
    """The full mix for the finished film: the song H3 is locked to, else a scene's master that is for the film only
    (`delivery`: the scene's sound is H3's own, or silent)."""
    return refs["song"] if refs.get("song") is not None else refs.get("delivery")


def _song_name(refs) -> str:
    """The song as the bundle names it: `song_source` (name, file), else the loader's song line, else plainly."""
    source = refs.get("song_source")
    if isinstance(source, dict):
        name = asset_library.one_line(source.get("name"))
        file = asset_library.one_line(str(source.get("file") or "").replace("\\", "/").rsplit("/", 1)[-1])
        if name and file and name != file:
            return f'the song "{name}" ({file})'
        if name or file:
            return f'the song "{name or file}"'
    items = refs.get("items")
    line = str(items.get("song") or "") if isinstance(items, dict) else ""
    line = asset_library.one_line(line.removeprefix("Song:")).rstrip(".")
    return f"the song ({line})" if line else "the song"


def _with_note(items, note):
    """`items` with the note added to its `extra` lines: a copy, the caller's dict and list stay as they are."""
    return dict(items, extra=list(items.get("extra") or []) + [note]) if note else items


def switched_refs(refs, brief, pictures=True, clips=True, clip_sound=True, sounds=True, song=True, vocals=False) -> dict:
    """The `refs` bundle after the switches: an off category is empty (a clip sound off keeps its clip's slot as
    None, so videos and video_audios stay paired by index), the vocal stem goes with the song, `items` and
    `naming` are remade for what is on, `brief` is this node's asset_brief; every other key is kept as it came. The song
    lock's note joins `items["extra"]` (so inventory(items, naming) still gives the brief); `vocals` changes nothing else."""
    out = dict(refs)
    n_videos = len(refs.get("videos") or []) if clips else 0
    out["images"] = list(refs.get("images") or []) if pictures else []
    out["roles"] = list(refs.get("roles") or []) if pictures else []
    out["videos"] = list(refs.get("videos") or []) if clips else []
    out["video_audios"] = (list(refs.get("video_audios") or []) if clip_sound else [None] * n_videos) if clips else []
    out["audios"] = list(refs.get("audios") or []) if sounds else []
    out["song"] = refs.get("song") if song else None
    out["vocals"] = refs.get("vocals") if song else None
    if "delivery" in refs:
        out["delivery"] = refs["delivery"] if song else None
    items = refs.get("items")
    if isinstance(items, dict):
        it = dict(items)
        if not pictures:
            it["images"] = []
            it.pop("picture_warning", None)
        if not clips:
            it["videos"], it["video_audios"] = [], []
        elif not clip_sound:
            it["video_audios"] = [False] * len(items.get("video_audios") or [])
        if not sounds:
            it["audios"] = []
        if not song:
            it["song"], it["vocals"] = "", ""
        out["items"] = _with_note(it, song_lock(refs, song, vocals)[1])
    naming = _switched_naming(refs, pictures, clips, clip_sound, sounds)
    if naming is not None or "naming" in refs:
        out["naming"] = naming
    out["brief"] = brief
    return out


def build_brief(refs, pictures=True, clips=True, clip_sound=True, sounds=True, song=True, vocals=False) -> str:
    """The inventory for what is switched on, numbered the way H3 numbers it.

    H3 gives each type its own 1-based count. A clip's soundtrack takes an <Audio>
    number IMMEDIATELY BEFORE its clip, and standalone sounds continue the count after
    every clip, so the numbers depend on which switches are on. Vocals on adds one line
    after the loaders' own (what the song lock carries); off, the brief is what it always was.
    """
    items = refs.get("items")
    at_naming = _switched_naming(refs, pictures, clips, clip_sound, sounds)
    note = song_lock(refs, song, vocals)[1]
    if not isinstance(items, dict):
        brief = " ".join(x for x in (_fallback_brief(refs, pictures, clips, clip_sound, sounds, song), note) if x)
        return put_names_line(brief, at_naming, ROW) if at_naming else brief
    return inventory(_with_note(items, note), at_naming, ROW, pictures=pictures, clips=clips, clip_sound=clip_sound, sounds=sounds,
                     song=song)


def _switched_naming(refs, pictures, clips, clip_sound, sounds):
    """The loader's @ names after this node's switches, or None when `refs` carries no naming (older loaders,
    Luna-H3-ReferenceLoader). A scene's naming (it holds its own `scene` lists, its `cards` is None) is recounted by
    asset_library.remake_scene; one with cards by luna_naming.remake. Any other cannot be recounted: it is kept as it
    is only when every switch is on, else there is no names line."""
    naming = from_refs(refs)
    if naming is None:
        return None
    if isinstance(naming.get("scene"), dict):
        return asset_library.remake_scene(naming, pictures, clips, clip_sound, sounds)
    if isinstance(naming.get("cards"), dict):
        return remake(naming, pictures, clips, clip_sound, sounds)
    return naming if pictures and clips and clip_sound and sounds else None


def _fallback_brief(refs, pictures, clips, clip_sound, sounds, song) -> str:
    """Refs from an older loader have no per-item descriptions: keep its brief when
    nothing is switched off, else say what is left from the counts alone."""
    if pictures and clips and clip_sound and sounds and song:
        return refs.get("brief", "")
    parts = []
    n_img = len(refs.get("images") or []) if pictures else 0
    if n_img:
        parts.append("Reference images, in order: " + "; ".join(f"<Picture {i}>" for i in range(1, n_img + 1)) + ".")
    n_audio = 0
    v_audio = refs.get("video_audios") or []
    for k in range(1, (len(refs.get("videos") or []) if clips else 0) + 1):
        if clip_sound and k - 1 < len(v_audio) and v_audio[k - 1] is not None:
            n_audio += 1
            parts.append(f"<Audio {n_audio}> = the soundtrack of <Video {k}>.")
        parts.append(f"<Video {k}>.")
    for _ in range(len(refs.get("audios") or []) if sounds else 0):
        n_audio += 1
        parts.append(f"<Audio {n_audio}>.")
    return " ".join(parts)


if __package__:
    from .film_ports import REFS, ORDER
else:
    from film_ports import REFS, ORDER


class LunaRefsOut(LunaH3RefsOut):
    DEPRECATED = False
    RETURN_NAMES = tuple(LunaH3RefsOut.RETURN_NAMES[i] for i in ORDER[REFS])
    RETURN_TYPES = tuple(LunaH3RefsOut.RETURN_TYPES[i] for i in ORDER[REFS])
    OUTPUT_TOOLTIPS = tuple(LunaH3RefsOut.OUTPUT_TOOLTIPS[i] for i in ORDER[REFS])

    def unpack(self, refs, pictures=True, clips=True, clip_sound=True, sounds=True, song=True, vocals=False):
        if isinstance(refs, dict) and refs.get("scene"):
            song = True
        values = super().unpack(refs, pictures, clips, clip_sound, sounds, song, vocals)
        return tuple(values[i] for i in ORDER[REFS])


NODE_CLASS_MAPPINGS = {"Luna-H3-RefsOut": LunaH3RefsOut, REFS: LunaRefsOut}
NODE_DISPLAY_NAME_MAPPINGS = {"Luna-H3-RefsOut": "Luna-H3-RefsOut (legacy sockets)", REFS: "Luna-H3-RefsOut"}
