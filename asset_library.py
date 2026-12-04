"""The film library of Luna-H3-AssetLoader, and what one scene takes from it. Pure Python, no ComfyUI imports.

The library is what the loader's two fields already hold: `image_paths` (one picture per line) and `media_state` (clip
cards, sound cards, picture roles). Each card is one ENTRY with

  id      a stable ID, stored with the card; a card from before IDs has "image-3", "video-1", "audio-2" (kind, card number)
  name    the display name; the file's name without its ending when none is stored
  alias   the user's @ name (@image12). Stored, it stays with the card wherever the card moves; else it is the card number
  kind    "image", "video" or "audio"
  file    the file, as the card has it
  role    the card's default role, in the words below
  card    its place in its kind's row, from 1

`catalog(image_paths, media_state)` gives the entries without opening a file. web/luna_asset_loader.js mirrors it.

A SCENE is the row Luna-H3-ShotList puts on the loader's existing `chain` input, schema "luna.scene-row/v1" (its contract:
docs/shotlist-scene-row.md, its maker: shotlist_scene.py). What is read of it here:

  schema               the marker, "luna.scene-row/v1"
  scene_id, scene      the scene's stable ID and its number, for messages
  frames, fps          the render length, hidden head included
  overlap              frames shared with the scene before (0 = fresh)
  visible_start, _end  the part of the render that is seen, half open; visible_start is the hidden head
  master_start_frame   where in the master render frame 0 sits, in frames, hidden head included: used once, as it is
  sound                external (the master is locked), native or silent (a master is for the finished film only)
  assets               ordered [{"asset_id", "role", "visible_frame" (guides), "purpose" (optional)}, ...]; [] = none

The order of the references is the order H3 numbers them in. `visible_frame` counts from the first frame that is seen; the
loader moves nothing, Luna-H3-GuideApply adds visible_start. A chain without the marker is an older workflow: every card
plays its default role.

Roles: a picture is a reference, the opening, the ending or a guide (timed); a clip a reference or a guide; a sound a
reference, a guide, the master (the delivery mix) or the vocals (the lock stem). The master's card may carry its own stem
file; a `vocals` asset goes before it. A card's own words are ref / key / lock.
"""

from __future__ import annotations

import json
import re

try:
    from . import luna_naming
except ImportError:   # imported flat by the unit tests
    import luna_naming

KINDS = luna_naming.KINDS
ROW_FAMILY, ROW_SCHEMA = "luna.scene-row/", "luna.scene-row/v1"
SOUNDS = ("external", "native", "silent")
ROLES = {"image": ("reference", "opening", "ending", "guide"), "video": ("reference", "guide"),
         "audio": ("reference", "guide", "master", "vocals")}
# The words on the loader's cards -> the scene's words.
CARD_ROLES = {"image": {"ref": "reference", "key": "guide"}, "video": {"ref": "reference", "guide": "guide"},
              "audio": {"ref": "reference", "lock": "master", "guide": "guide"}}
ONE_ONLY = ("opening", "ending", "master", "vocals")     # a scene has at most one of each
LIMITS = {"image": 9, "video": 3, "audio": 3}   # MiniMax H3's reference sockets, per scene
NOUNS = luna_naming.NOUNS
_ALIAS = re.compile(r"@(image|video|audio)([1-9][0-9]*)")


def alias_number(alias, kind: str) -> int:
    """The number of an @ name of that kind, or 0."""
    m = _ALIAS.fullmatch(str(alias or "").strip().lower())
    return int(m.group(2)) if m and m.group(1) == kind else 0


def one_line(text) -> str:
    """A display name fit for a brief: one line, no tag brackets, at most 80 characters."""
    return re.sub(r"[\s<>]+", " ", str(text or "")).strip()[:80].strip()


def _stem(file) -> str:
    base = re.sub(r"\s*\[(input|output|temp)\]\s*$", "", str(file)).replace("\\", "/").rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[0] or base


def picture_cards(paths: list, stored) -> list:
    """One stored picture card per path, in path order. A card knows its file: a line typed into or taken out of
    image_paths by hand does not move the cards after it. A card without a file (an older save) goes by its place, and so does one whose
    file is on no line: another file on its own line is the same card with a new file."""
    stored = [p if isinstance(p, dict) else {} for p in (stored or [])]
    taken, out = set(), [None] * len(paths)

    def take(i, k):
        taken.add(k)
        out[i] = stored[k]

    for i, path in enumerate(paths):
        if i < len(stored) and stored[i].get("file") in (None, "", path):
            take(i, i)
    for i, path in enumerate(paths):
        if out[i] is None:
            k = next((k for k, p in enumerate(stored) if k not in taken and p.get("file") == path), None)
            if k is not None:
                take(i, k)
    for i in range(min(len(paths), len(stored))):
        if out[i] is None and i not in taken:
            take(i, i)
    return [c if c is not None else {} for c in out]


_IMAGE_TYPES = {v: v for v in ("character", "prop", "object", "vehicle", "creature", "outfit",
                               "style", "environment", "location", "other")}
_IMAGE_TYPES.update(performer="character", instrument="prop", setting="location")


def picture_function(card):
    function = card.get("image_function")
    if not isinstance(function, str) or function not in _IMAGE_TYPES:
        return {}
    kind = _IMAGE_TYPES[function]
    fields = {"image_function": function, "reference_type": kind}
    if kind in ("outfit", "prop", "object", "vehicle", "other") and isinstance(card.get("holder_id"), str) and card["holder_id"]:
        fields.update(holder_id=card["holder_id"], relationship="worn_by" if kind == "outfit" else "used_by")
    return fields


def directing_note(entry, library):
    if not entry.get("image_function"):
        return ""
    words = [entry["image_function"]]
    if entry["reference_type"] != words[0]:
        words.append(entry["reference_type"])
    if entry.get("holder_id"):
        owner = next((e for e in library if e["kind"] == "image" and e["id"] == entry["holder_id"]), None)
        if owner and owner.get("reference_type") in ("character", "creature"):
            words.append(f"{entry['relationship'].replace('_', ' ')} {owner['name']} ({owner['alias']})")
    return " [" + ", ".join(words) + "]"


def _identify(kind: str, cards: list) -> list:
    """Cards [(file, stored card, default role)] -> entries with a unique id and a unique alias each."""
    ids, numbers = [], []
    for _, c, _ in cards:
        stored = c.get("id")
        ids.append(stored if isinstance(stored, str) and stored.strip() and stored not in ids else None)
        n = alias_number(c.get("alias"), kind)
        numbers.append(n if n and n not in numbers else 0)
    for i, got in enumerate(ids):
        if got is None:
            new, k = f"{kind}-{i + 1}", 1
            while new in ids:
                k += 1
                new = f"{kind}-{i + 1}-{k}"
            ids[i] = new
    for i, n in enumerate(numbers):
        if not n:
            numbers[i] = i + 1 if i + 1 not in numbers else max(max(numbers), len(numbers)) + 1
    return [{"id": ids[i], "kind": kind, "name": one_line(c.get("name")) or one_line(_stem(file)),
             "alias": f"@{kind}{numbers[i]}", "file": file, "role": role, "card": i + 1,
             **(picture_function(c) if kind == "image" else {})}
            for i, (file, c, role) in enumerate(cards)]


def entries(paths: list, data: dict) -> list:
    """Every entry of the library, pictures then clips then sounds. data: the parsed media_state."""
    data = data if isinstance(data, dict) else {}
    pics = [(path, c, CARD_ROLES["image"].get(c.get("role"), "reference"))
            for path, c in zip(paths, picture_cards(paths, data.get("pictures")))]
    clips = [(c["file"], c, "guide" if c.get("role") == "guide" else "reference")
             for c in data.get("video") or [] if isinstance(c, dict) and c.get("file")]
    sounds = []
    for c in data.get("audio") or []:
        if isinstance(c, dict) and c.get("file"):
            first = not sounds
            # A later sound asked to lock is a guide (asset_timeline.normalize_sound_role).
            role = CARD_ROLES["audio"].get(c.get("role"), "master" if first else "reference")
            sounds.append((c["file"], c, "guide" if role == "master" and not first else role))
    images = _identify("image", pics)
    holders = {e["id"] for e in images if e.get("reference_type") in ("character", "creature")}
    for image in images:
        if "holder_id" in image and image["holder_id"] not in holders:
            del image["holder_id"], image["relationship"]
    return images + _identify("video", clips) + _identify("audio", sounds)


def catalog(image_paths: str, media_state: str = "") -> list:
    """The library from the loader's two fields, for a scene editor or an agent: one record per asset, `asset_id` being what
    a scene names. Opens no file."""
    paths = [s for s in (line.strip().strip('"') for line in (image_paths or "").replace("\r", "\n").split("\n")) if s]
    try:
        data = json.loads(media_state or "{}")
    except (TypeError, ValueError):
        data = {}
    return [{"asset_id": e["id"], **{k: v for k, v in e.items() if k != "id"}} for e in entries(paths, data)]


# --------------------------------------------------------------------------- one scene

def scene_of(chain) -> dict | None:
    """The scene row on a `chain` value, or None: no chain, or a record of the older Luna-H3-Chain."""
    schema = chain.get("schema") if isinstance(chain, dict) else None
    if not isinstance(schema, str) or not schema.startswith(ROW_FAMILY):
        return None
    if schema != ROW_SCHEMA:
        raise ValueError(f"the chain carries a {ascii(schema)} row, and this node reads {ROW_SCHEMA}. Use a Luna-H3-ShotList "
                         f"and a Luna-H3-AssetLoader of the same version.")
    return chain


def scene_label(row: dict) -> str:
    """`Scene 2 "B"`, for a message."""
    number, name = row.get("scene"), one_line(row.get("scene_id"))
    label = "Scene" if number is None else f"Scene {number}"
    return f'{label} "{name}"' if name else label


def timing(row: dict) -> dict:
    """The row's own numbers, checked: {"frames", "fps", "overlap", "start", "end", "master_start" (seconds)}. Nothing is
    worked out again here; visible_start and master_start_frame come from the row."""
    where, out = scene_label(row), {}
    for key, least in (("frames", 1), ("fps", 1), ("overlap", 0), ("visible_start", 0), ("visible_end", 1), ("master_start_frame", None)):
        v = row.get(key)
        if isinstance(v, bool) or not isinstance(v, int) or (least is not None and v < least):
            raise ValueError(f"{where}: {key} is {ascii(v)}, not a whole number" + (f" from {least}." if least is not None else "."))
        out[key] = v
    if not out["visible_start"] < out["visible_end"] <= out["frames"]:
        raise ValueError(f"{where}: the visible frames {out['visible_start']} to {out['visible_end']} do not lie in its "
                         f"{out['frames']} frames.")
    if row.get("sound") not in SOUNDS:
        raise ValueError(f"{where}: sound is {ascii(row.get('sound'))}; it is one of {', '.join(SOUNDS)}.")
    return {"frames": out["frames"], "fps": out["fps"], "overlap": out["overlap"], "start": out["visible_start"],
            "end": out["visible_end"], "master_start": out["master_start_frame"] / out["fps"], "sound": row["sound"]}


def resolve(row: dict, library: list) -> list:
    """A scene's assets in its own order -> [{"entry", "role", "at" (visible frame or None), "purpose"}].

    Every fault is said at once, with the scene and the asset: an ID that is not in the library, a role its kind does not
    have, a guide without a visible frame, a second opening, ending, master or vocals, the same reference twice, and more
    references than H3 has sockets for."""
    where, faults, out = scene_label(row), [], []
    by_id = {e["id"]: e for e in library}
    assets = row.get("assets")
    if not isinstance(assets, (list, tuple)):
        raise ValueError(f"{where}: assets is not a list. An empty list means no assets.")
    for a in assets:
        a = a if isinstance(a, dict) else {"asset_id": a}
        asset_id = a.get("asset_id")
        entry = by_id.get(asset_id) if isinstance(asset_id, str) else None
        if entry is None:
            faults.append(f"asset {ascii(asset_id)} ({one_line(a.get('role')) or 'no role'}) is not in the library; add its file "
                          f"again or take it out of the scene.")
            continue
        kind, who = entry["kind"], f'{entry["alias"]} "{entry["name"]}" ({entry["id"]})'
        raw = a.get("role") or entry["role"]
        role = CARD_ROLES[kind].get(raw, raw) if isinstance(raw, str) else raw
        if role not in ROLES[kind]:
            faults.append(f"{who}: {ascii(raw)} is not a role of a {NOUNS[kind]}; it is one of {', '.join(ROLES[kind])}.")
            continue
        at = a.get("visible_frame")
        if role != "guide":
            at = None
        elif isinstance(at, bool) or not isinstance(at, (int, float)) or at != int(at) or at < 0:
            faults.append(f"{who} is a guide and needs its visible_frame: a whole number from 0, not {ascii(at)}.")
            continue
        else:
            at = int(at)
        if any(o["entry"] is entry and o["role"] == role and o["at"] == at for o in out):
            faults.append(f"{who} is in the scene twice as {role}.")
            continue
        out.append({"entry": entry, "role": role, "at": at, "purpose": one_line(a.get("purpose"))})
    for role in ONE_ONLY:
        same = [o["entry"]["alias"] for o in out if o["role"] == role]
        if len(same) > 1:
            faults.append(f"{len(same)} assets are its {role} ({', '.join(same)}); a scene has one.")
    for kind, most in LIMITS.items():
        n = sum(o["role"] == "reference" and o["entry"]["kind"] == kind for o in out)
        if n > most:
            faults.append(f"{n} reference {NOUNS[kind]}s; MiniMax H3 takes at most {most} in one render.")
    if faults:
        raise ValueError(f"{where}: " + " ".join(faults))
    return out


def scene_naming(names: dict, row: str = "minimax", pictures=True, clips=True, clip_sound=True, sounds=True) -> dict:
    """The `naming` payload of a scene: each of its @ names -> the tag H3 gives it, after Luna-H3-RefsOut's switches.

    names: {"pictures": [alias, ...], "clips": [{"alias", "sound": bool}, ...], "sounds": [alias, ...]} = the references in
    H3's order, and "placed": [alias, ...] = what the scene holds but does not send as a reference (the opening, the
    ending, the guides, the master, the stem), read as "not sent". Only the scene's own assets have a name in it. Positions come from
    luna_naming.assign, so clip sounds and standalone sounds count as everywhere else. `cards` is None, as in a names line
    that was read back: luna_naming.remake counts by card number, a scene by its own order, so this function remakes it."""
    n_pics, n_clips, n_sounds = names.get("pictures") or [], names.get("clips") or [], names.get("sounds") or []
    got = luna_naming.assign(row, ["ref" if pictures else None] * len(n_pics),
                             [{"sent": bool(clips), "sound": bool(c.get("sound")) and bool(clip_sound)} for c in n_clips],
                             [bool(sounds)] * len(n_sounds))
    found = {}
    for kind, aliases in (("image", n_pics), ("video", [c["alias"] for c in n_clips]), ("audio", n_sounds)):
        for i, alias in enumerate(aliases):
            found[alias] = (kind, got[kind][i]) if i in got[kind] else None
    for alias in names.get("placed") or []:
        found.setdefault(alias, None)
    order = sorted(found, key=lambda a: (KINDS.index(_ALIAS.fullmatch(a).group(1)), int(_ALIAS.fullmatch(a).group(2))))
    counts = {k: sum(a.startswith(f"@{k}") for a in order) for k in KINDS}
    return {"row": row, "map": {a: found[a] for a in order}, "counts": counts, "order": list(got["order"]), "cards": None,
            "scene": names}


def remake_scene(naming: dict, pictures=True, clips=True, clip_sound=True, sounds=True) -> dict:
    """A scene's naming with categories switched off (what luna_naming.remake is for a naming with cards). A switch that was
    off before stays off: what the naming did not send is not sent again."""
    names = naming["scene"]
    was = naming.get("map") or {}
    kept_pics = [a for a in names.get("pictures") or [] if was.get(a) is not None]
    kept_clips = [c for c in names.get("clips") or [] if was.get(c["alias"]) is not None]
    kept_sounds = [a for a in names.get("sounds") or [] if was.get(a) is not None]
    left = {"pictures": kept_pics if pictures else [], "sounds": kept_sounds if sounds else [],
            "clips": [dict(c, sound=bool(c.get("sound")) and bool(clip_sound)) for c in kept_clips] if clips else []}
    kept = set(left["pictures"]) | {c["alias"] for c in left["clips"]} | set(left["sounds"])
    left["placed"] = [a for a in was if a not in kept]
    return scene_naming(left, naming.get("row") or "minimax")
