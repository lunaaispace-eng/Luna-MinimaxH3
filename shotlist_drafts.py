"""What a ShotList film knows of its drafts (luna_drafts.py): the scene each was made for.

A draft is not a take: it is never in the film's take store, and the newest twenty of all of them stay on disk.
"""
from __future__ import annotations

from importlib import import_module
import json
from uuid import uuid4

if __package__:
    from . import shotlist_takes as takes
else:
    import shotlist_takes as takes


# The fields of a row in the words of the one who reads why a draft no longer fits. A field without one is named as it is.
_WORDS = {"prompt": "prompt", "direction": "direction", "mode": "mode", "sound": "sound", "assets": "media",
          "media_revision": "media", "render_revision": "size or pass 1 settings", **dict.fromkeys((
              "frames", "fps", "overlap", "visible_start", "film_start", "master_start_frame", "predecessor_id"), "timing")}
# Read only after pass 1 (where the scene is cut, how its sound is joined), or checked on its own (the seed).
_APART = {"visible_end", "keep_frames", "mixed_audio", "keep_look_of_clip_1", "seed"}


def _files():
    # Keep ShotList planning importable without loading ComfyUI's model code.
    return import_module(".luna_drafts", __package__) if __package__ else import_module("luna_drafts")


def _of_scene(film_id, scene_id):
    if __package__:
        from . import project_media
    else:
        import project_media
    files = _files()
    drafts = files.list_drafts(film_id=film_id) if project_media.film_directory(film_id) is not None else files.list_drafts()
    return [item for item in drafts if item.get("film_id") == film_id and item.get("scene_id") == scene_id]


def continues(number):
    return f"Scene {number} continues the scene before it. Continue needs Full render."


def begin(film_id, rows, index):
    """What a Draft run carries in place of a take. `rows` are shotlist_revision.draft_rows."""
    row = rows[index]
    scene = row["scene_id"]
    used = {item["seed"] for item in _of_scene(film_id, scene)}
    return {"mode": "draft", "film_id": film_id, "scene_id": scene,
            "render_seed": takes.draft_seed(film_id, rows, index, used),
            "made_for": {"film_id": film_id, "scene_id": scene, "row": takes.content(row)}}


def mismatch(draft_id, film_id, row):
    """Why this draft cannot be finished as this scene, or "". `row` is one of shotlist_revision.draft_rows."""
    files = _files()
    made_for = files.draft_scene(draft_id)
    if not made_for or (made_for["film_id"], made_for["scene_id"]) != (film_id, row["scene_id"]):
        return f"Draft {draft_id} was not made for this scene of this film. Press Draft on this scene."
    then, now = made_for["row"], json.loads(json.dumps(takes.content(row)))
    differ = {field for field in {*then, *now} - _APART if then.get(field) != now.get(field)}
    words = [word for word in dict.fromkeys(_WORDS.values()) if any(_WORDS.get(field) == word for field in differ)]
    words += sorted(differ - _WORDS.keys())
    if words:
        named = " and ".join(filter(None, (", ".join(words[:-1]), words[-1])))
        return f"Draft {draft_id} no longer fits this scene: its {named} changed since. Restore that, or press Draft."
    seed = files.draft_info(draft_id)["seed"]
    if row.get("seed", seed) != seed:
        return (f"Draft {draft_id} has seed {seed}, the scene is set to {row['seed']}. "
                f"Set the scene's seed to {seed} or to Auto.")
    return ""


def final(choice, film_id, row, pass_2):
    """How this final is made, for its take. Refuses a draft that is gone or that is not this scene as it is now."""
    files, draft_id = _files(), choice["draft"]
    if draft_id == files.NEWEST:
        raise ValueError("Name the draft to finalize. In a film the newest one is not taken by itself.")
    files.resolve(draft_id)
    reason = mismatch(draft_id, film_id, row)
    if reason:
        raise ValueError(reason)
    info = files.draft_info(draft_id)
    return {"draft": draft_id, "strength": choice["strength"], "seed": info["seed"], "pass_1": info["pass_1"], "pass_2": pass_2}


def for_scene(film_id, rows, index):
    """This scene's drafts, newest first, each with whether it can be finished now and why not."""
    row, found = rows[index], []
    for item in _of_scene(film_id, row["scene_id"]):
        reason = continues(index + 1) if row["overlap"] else mismatch(item["id"], film_id, row)
        found.append({**item, "usable": not reason, "reason": reason})
    return found
