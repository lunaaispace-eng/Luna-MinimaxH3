"""Drafts of Luna-H3-Sampler on disk: a finished pass 1 with everything pass 2 needs later, after a restart too.

One safetensors file per draft in ComfyUI's output folder, `luna_h3_drafts/<day>-<time>-s<seed>.safetensors`. The tensors
are the file's own; the shape they came in (conditioning lists, nested latents) and what the draft is stand in its header,
so the list is read without loading a draft. The newest KEEP stay; saving one more deletes the oldest.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import stat
import time

import torch

import comfy.nested_tensor

FOLDER = "luna_h3_drafts"
KEEP = 20
NEWEST = "newest"
_NAME = re.compile(r"\d{8}-\d{6}-s\d+")
_PROJECT_NAME = re.compile(r"([0-9a-f]{32})--(\d{8}-\d{6}-s\d+)")
_FILM_ID = re.compile(r"[0-9a-f]{32}")
_ZEROS_FROM = 1024      # an empty 2 MP latent is 56 MB of zeros: from this many values on, only its size is kept
_ROUTE_READY = False
_made_here = set()      # the drafts this ComfyUI saved since it started, and how often it could not
_failed = 0


def _output_dir():
    import folder_paths
    return folder_paths.get_output_directory()


def _now():
    return time.time()


def _checked(path):
    """Reject links, including Windows junctions, before accessing a draft."""
    path = Path(path).absolute()
    for part in reversed((path, *path.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Luna-H3-Render: a draft path contains a link or junction.")
    return str(path)


def _project_directory(film_id):
    if not isinstance(film_id, str) or not _FILM_ID.fullmatch(film_id):
        raise ValueError("Luna-H3-Render: invalid film ID.")
    if __package__:
        from . import project_media
    else:
        import project_media
    directory = project_media.film_directory(film_id)
    if directory is None:
        return None
    directory = Path(directory)
    if not directory.is_absolute() or ".." in directory.parts:
        raise ValueError("Luna-H3-Render: invalid project film directory.")
    _checked(directory)
    if not directory.is_dir():
        raise FileNotFoundError("Luna-H3-Render: the project film directory is unavailable.")
    return directory


def _film_of_id(draft_id):
    if not isinstance(draft_id, str):
        raise ValueError("Luna-H3-Render: invalid draft ID.")
    match = _PROJECT_NAME.fullmatch(draft_id)
    if match:
        return match[1]
    if not _NAME.fullmatch(draft_id):
        raise ValueError("Luna-H3-Render: invalid draft ID.")
    return None


def _folder(film_id=None):
    if film_id is not None:
        directory = _project_directory(film_id)
        if directory is not None:
            return _checked(directory / "Drafts")
    return _checked(Path(_output_dir()) / FOLDER)


def _path(draft_id):
    film_id = _film_of_id(draft_id)
    if film_id is not None:
        directory = _project_directory(film_id)
        if directory is None:
            raise ValueError("Luna-H3-Render: this project draft's film is unavailable.")
        folder = directory / "Drafts"
    else:
        folder = Path(_folder())
    return _checked(folder / f"{draft_id}.safetensors")


def _names(film_id=None):
    """Every draft's name, newest first. A name starts with its day and time, so names sort by age."""
    folder = _folder(film_id)
    try:
        files = os.listdir(folder)
    except OSError:
        return []
    names = [file[: -len(".safetensors")] for file in files if file.endswith(".safetensors")]
    project = film_id is not None and _project_directory(film_id) is not None
    valid = ([name for name in names if _PROJECT_NAME.fullmatch(name) and name.startswith(film_id + "--")]
             if project else [name for name in names if _NAME.fullmatch(name)])
    for name in valid:
        _path(name)
    return sorted(valid, reverse=True)


def pack(tree):
    """(what the tree looks like, its tensors), ready for `save_draft`. Says what a draft cannot hold, and where it is."""
    tensors, seen = {}, {}

    def walk(value, where):
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, torch.Tensor):
            if value.numel() >= _ZEROS_FROM and not torch.any(value):
                return {"$": "zeros", "shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}
            if id(value) not in seen:
                key = f"t{len(tensors)}"
                tensors[key] = value.detach().cpu().contiguous().clone()
                seen[id(value)] = (key, value)
            return {"$": "tensor", "key": seen[id(value)][0]}
        if getattr(value, "is_nested", False):
            return {"$": "nested", "of": [walk(item, where) for item in value.unbind()]}
        if isinstance(value, dict) and all(isinstance(key, str) for key in value):
            return {"$": "dict", "of": [[key, walk(item, key)] for key, item in value.items()]}
        if isinstance(value, tuple):
            return {"$": "tuple", "of": [walk(item, where) for item in value]}
        if isinstance(value, list):
            return [walk(item, where) for item in value]
        raise ValueError(f"Luna-H3-Render: a draft cannot hold {type(value).__name__} ({where})")

    return walk(tree, "draft"), tensors


def unpack(skeleton, tensors):
    if isinstance(skeleton, list):
        return [unpack(item, tensors) for item in skeleton]
    if not isinstance(skeleton, dict):
        return skeleton
    kind = skeleton["$"]
    if kind == "tensor":
        return tensors[skeleton["key"]]
    if kind == "zeros":
        return torch.zeros(skeleton["shape"], dtype=getattr(torch, skeleton["dtype"]))
    if kind == "dict":
        return {key: unpack(item, tensors) for key, item in skeleton["of"]}
    items = [unpack(item, tensors) for item in skeleton["of"]]
    return comfy.nested_tensor.NestedTensor(items) if kind == "nested" else tuple(items)


def save_draft(packed, info, scene=None):
    """Save what `pack` gave. Returns the draft's name. Written beside and moved into place: never half a draft.

    `scene`: the scene of a ShotList film it is made for (shotlist_drafts.py). The list names its film and scene."""
    global _failed
    try:
        draft_id = _write(packed, info, scene)
    except BaseException:
        _failed += 1
        raise
    _made_here.add(draft_id)
    for old in _names(_film_of_id(draft_id))[KEEP:]:
        try:
            os.remove(_path(old))
        except OSError as error:
            logging.warning("[Luna-H3-Render] the old draft %s could not be deleted: %s", old, error)
    return draft_id


def _stamp(made):
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(made))


def _write(packed, info, scene):
    import safetensors.torch
    skeleton, tensors = packed
    film_id = scene["film_id"] if scene else None
    directory = _project_directory(film_id) if isinstance(film_id,str) and _FILM_ID.fullmatch(film_id) else None
    if scene and scene.get("project_id") and (not directory or
            not directory.parents[1].name.endswith("--"+scene["project_id"])):
        raise ValueError("The draft's original project is unavailable.")
    project = directory is not None
    scope = film_id if project else None
    folder = _folder(scope)
    os.makedirs(folder, exist_ok=True)
    _checked(folder)
    # Always later than the newest name there: two in one second, or a clock that went back, must not put it behind others.
    newest = "".join(_names(scope)[:1])
    made, last = int(_now()), newest.split("--")[-1][:15]
    if _stamp(made) <= last:
        made = max(made, int(time.mktime(time.strptime(last, "%Y%m%d-%H%M%S"))))
        while _stamp(made) <= last:
            made += 1
    draft_id = f"{_stamp(made)}-s{int(info['seed'])}"
    if project:
        draft_id = f"{film_id}--{draft_id}"
    part = _checked(Path(folder) / f"{draft_id}.part")
    info = {**info, "id": draft_id, "made": made}
    if scene:
        info.update(film_id=scene["film_id"], scene_id=scene["scene_id"])
    header = {"info": json.dumps(info), "tree": json.dumps(skeleton), **({"scene": json.dumps(scene)} if scene else {})}
    try:
        safetensors.torch.save_file(tensors, part, metadata=header)
        _checked(part)
        os.replace(part, _path(draft_id))
    except BaseException:
        if os.path.exists(_checked(part)):
            os.remove(part)
        raise
    return draft_id


def lost():
    """How many drafts of this session are not on disk: the save failed, or the file went. ComfyUI gives the last result
    again when nothing changed, so a Draft pressed again after one was lost has to count as a change."""
    def missing(name):
        try:
            return not os.path.isfile(_path(name))
        except (OSError, ValueError):
            return True
    return _failed + sum(missing(name) for name in _made_here)


def _header(draft_id):
    from safetensors import safe_open
    with safe_open(_path(draft_id), framework="pt") as file:
        header = file.metadata()
    film_id = _film_of_id(draft_id)
    if film_id is not None:
        info = json.loads(header["info"])
        scene = json.loads(header.get("scene", "null"))
        if (info.get("film_id") != film_id or info.get("id") != draft_id
                or not isinstance(scene, dict) or scene.get("film_id") != film_id):
            raise ValueError("Luna-H3-Render: the draft does not belong to this film.")
    return header


def draft_info(draft_id):
    """What the draft is, without loading it."""
    return {**json.loads(_header(draft_id)["info"]), "id": draft_id}


def draft_scene(draft_id):
    """The scene of a ShotList film the draft was made for, or None."""
    return json.loads(_header(draft_id).get("scene", "null"))


def load_draft(draft_id):
    """(the tree as it was, what the draft is)."""
    import safetensors.torch
    draft_id = resolve(draft_id)
    header = _header(draft_id)
    return unpack(json.loads(header["tree"]), safetensors.torch.load_file(_path(draft_id))), {**json.loads(header["info"]), "id": draft_id}


def list_drafts(film_id=None):
    """What each draft is, newest first. A file that cannot be read is not in the list."""
    found = []
    for name in _names(film_id):
        try:
            found.append(draft_info(name))
        except Exception as error:
            logging.warning("[Luna-H3-Render] %s is not a draft that can be read: %s", name, error)
    return found


def resolve(name):
    """The draft's own name: `newest` is the newest one now. Never another draft than the one asked for."""
    if name == NEWEST:
        drafts = list_drafts()
        if not drafts:
            raise ValueError("Luna-H3-Render: there is no draft yet. Press Draft first.")
        return drafts[0]["id"]
    if (not isinstance(name, str) or not (_NAME.fullmatch(name) or _PROJECT_NAME.fullmatch(name))
            or not os.path.isfile(_path(name))):
        raise ValueError(f"Luna-H3-Render: the draft {name} is no longer on disk (the newest {KEEP} are kept). "
                         "Pick another, or press Draft.")
    if _film_of_id(name) is not None:
        _header(name)
    return name


def register_routes():
    """GET /luna_h3/drafts: `list_drafts()`, for the list on the node. Safe to call once."""
    global _ROUTE_READY
    if _ROUTE_READY:
        return
    try:
        from aiohttp import web
        from server import PromptServer
        server = PromptServer.instance
    except Exception as error:
        logging.warning("[Luna-H3-Render] the list of drafts is not served: %s", error)
        return
    if server is None:
        return

    @server.routes.get("/luna_h3/drafts")
    async def luna_h3_drafts(_request):
        return web.json_response(list_drafts())

    _ROUTE_READY = True
