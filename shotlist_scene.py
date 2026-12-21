"""Versioned ShotList scene rows exchanged with AssetLoader. All intervals are half-open."""
from __future__ import annotations

import re

try:
    from .luna_units import OVERLAPS, frames_up, frames_warning
except ImportError:
    from luna_units import OVERLAPS, frames_up, frames_warning

FILM_SCHEMA = "luna.shotlist/v1"
ROW_SCHEMA = "luna.scene-row/v1"
MODES = ("text", "image", "reference", "source_clip")
SOUNDS = ("external", "native", "silent")
ROLES = ("reference", "opening", "ending", "guide", "master", "vocals")
CUT_INSIDE = 17


def _integer(value, field, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer of at least {minimum}")
    return value


def _text(value, field, required=False):
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f"{field} needs {'non-empty ' if required else ''}text")
    return value


def _assignments(items):
    if not isinstance(items, list):
        raise ValueError("assets must be an ordered list (use [] for none)")
    singles = set()
    result = []
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"asset {i} must be an object")
        asset_id = _text(item.get("asset_id"), f"asset {i} ID", True)
        role = item.get("role")
        if role not in ROLES:
            raise ValueError(f"asset {asset_id}: unknown role {role!r}")
        assignment = {"asset_id": asset_id, "role": role}
        if role in ("opening", "ending", "master", "vocals"):
            if role in singles:
                raise ValueError(f"only one {role} may be selected")
            singles.add(role)
        if role == "guide":
            assignment["visible_frame"] = _integer(item.get("visible_frame"), "guide visible_frame", 0)
        elif "visible_frame" in item:
            raise ValueError(f"asset {asset_id}: only a guide takes a visible_frame")
        if "purpose" in item:
            assignment["purpose"] = _text(item["purpose"], "purpose")
        result.append(assignment)
    return result


def _row(source):
    if not isinstance(source, dict):
        raise ValueError("expected an object")
    asked = _integer(source.get("frames"), "frames", 1)
    overlap = _integer(source.get("overlap", 0), "overlap", 0)
    if overlap not in OVERLAPS:
        raise ValueError(f"overlap must be one of {OVERLAPS}")
    mode, sound = source.get("mode"), source.get("sound")
    if mode not in MODES or sound not in SOUNDS:
        raise ValueError(f"mode must be one of {MODES} and sound one of {SOUNDS}")
    row = {
        "scene_id": _text(source.get("scene_id"), "scene_id", True),
        "frames": frames_up(asked, "h3"), "overlap": overlap,
        "mode": mode, "sound": sound,
        "direction": _text(source.get("direction", ""), "direction"),
        "prompt": _text(source.get("prompt", ""), "prompt"),
        "assets": _assignments(source.get("assets")),
    }
    if source.get("director_loras"):
        receipt = source["director_loras"]
        if not isinstance(receipt,list) or len(receipt)>16 or not all(isinstance(item,dict) for item in receipt):
            raise ValueError("Invalid Director LoRA receipt.")
        row["director_loras"] = receipt
    if "keep_frames" in source:
        row["keep_frames"] = _integer(source["keep_frames"], "keep_frames", 1)
    if "seed" in source:
        row["seed"] = _integer(source["seed"], "seed", 0)
    return row


def film_plan(film, grid):
    if film["schema"] != FILM_SCHEMA:
        raise ValueError(f"unknown ShotList schema {film['schema']!r}")
    if grid != "h3":
        raise ValueError("versioned H3 scene rows require the H3 grid")
    source = film.get("scenes")
    if not isinstance(source, list) or not source:
        raise ValueError("the film needs at least one scene")
    origin = _integer(film.get("master_start_frame", 0), "master_start_frame", 0)
    story = _text(film.get("story", ""), "story")
    video_type = _text(film.get("video_type", ""), "video_type")
    rows, seen = [], set()
    for i, raw in enumerate(source):
        try:
            row = _row(raw)
            if row["scene_id"] in seen:
                raise ValueError(f"duplicate scene_id {row['scene_id']!r}")
            shared = row["overlap"]
            if shared and (not i or shared >= min(rows[-1]["frames"], row["frames"])):
                raise ValueError("carry requires a predecessor and overlap shorter than both renders")
            if shared == 22 and row["sound"] == "native":
                raise ValueError("native audio carry needs overlap 39, 90, 141 or 192")
            predecessor = rows[-1]["scene_id"] if shared else None
            if "predecessor_id" in raw and raw["predecessor_id"] != predecessor:
                raise ValueError(f"this row expects predecessor_id {predecessor!r}")
        except ValueError as exc:
            raise ValueError(f"scene {i + 1}: {exc}") from None
        seen.add(row["scene_id"])
        rows.append(row)

    cursor = 0
    scenes = []
    # An ordinary carry gives 17 frames of the shared interval to the incoming shot.
    # An independently pictured carry gives the entire shared interval to its predecessor.
    trims = [CUT_INSIDE if r["overlap"] and not any(a["role"] == "opening" for a in r["assets"])
             else 0 for r in rows] + [0]
    for i, row in enumerate(rows):
        frames = row["frames"]
        head = row["overlap"] - trims[i]
        end = frames - trims[i + 1]
        if "keep_frames" in row:
            wanted_end = head + row["keep_frames"]
            if wanted_end > end:
                raise ValueError(f"scene {row['scene_id']}: keep_frames exceeds the available visible frames")
            if wanted_end < end and i + 1 < len(rows) and rows[i + 1]["overlap"]:
                # Preserve the physical end of the predecessor latent and its song clock.
                # Moving the cut earlier gives more of the shared interval to the incoming shot.
                tail = frames - wanted_end
                incoming = rows[i + 1]
                if tail > incoming["overlap"] or any(a["role"] == "opening" for a in incoming["assets"]):
                    raise ValueError(f"scene {row['scene_id']}: the requested trim would cut outside the "
                                     "usable continuation head; adjust render frames or use a fresh cut")
                trims[i + 1] = tail
            end = wanted_end
        visible = end - head
        if visible <= 0:
            raise ValueError(f"scene {row['scene_id']}: cuts leave no visible frames")
        for a in row["assets"]:
            if a["role"] == "guide" and a["visible_frame"] >= visible:
                raise ValueError(f"scene {row['scene_id']}: guide {a['asset_id']} outside {visible} visible frames")
        absolute = origin + cursor - head
        record = {**row, "schema": ROW_SCHEMA, "story": story, "video_type": video_type,
                  "scene": i + 1, "scenes": len(rows), "fps": 24,
                  "predecessor_id": rows[i - 1]["scene_id"] if row["overlap"] else None,
                  "visible_start": head, "visible_end": end, "film_start": cursor,
                  "master_start_frame": absolute}
        warning = frames_warning(frames, "h3")
        scenes.append({"scene": i + 1, "line": None, "auto_start": True, "start": absolute / 24,
                       "seconds": frames / 24, "frames": frames, "asked": source[i]["frames"],
                       "unit": "frames", "prompt": row["prompt"], "overlap": row["overlap"],
                       "warnings": [warning] if warning else [], "chain": record})
        cursor += visible
    delivery = {}
    if __package__:
        from .shotlist_conditioning import uses_scene_routes
    else:
        from shotlist_conditioning import uses_scene_routes
    if uses_scene_routes(film):
        delivery["scene_routing"] = True
    if "film_id" in film:
        uid = film["film_id"]
        if not isinstance(uid, str) or not re.fullmatch(r"[a-f0-9]{32}", uid):
            raise ValueError("film_id must be a 32-character lowercase UUID hex string")
        delivery["film_id"] = uid
        if "project_id" in film:
            if not isinstance(film["project_id"], str) or not re.fullmatch(r"[a-f0-9]{32}", film["project_id"]):
                raise ValueError("Invalid Director project ID.")
            delivery["project_id"] = film["project_id"]
    if "audio_fade_frames" in film:
        fade = _integer(film["audio_fade_frames"], "audio_fade_frames", 0)
        if fade > cursor:
            raise ValueError("audio_fade_frames exceeds the finished film length")
        delivery["audio_fade_frames"] = fade
    return {**delivery, "scenes": scenes, "fps": 24, "overlap": 0, "warnings": [], "end": (origin + cursor) / 24,
            "film_frames": cursor}
