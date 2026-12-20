"""Drafts of Luna-H3-Sampler on disk: a finished pass 1 with everything pass 2 needs later, after a restart too.

One safetensors file per draft in ComfyUI's output folder, `luna_h3_drafts/<day>-<time>-s<seed>.safetensors`. The tensors
are the file's own; the shape they came in (conditioning lists, nested latents) and what the draft is stand in its header,
so the list is read without loading a draft. The newest KEEP stay; saving one more deletes the oldest.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time

import torch

import comfy.nested_tensor

FOLDER = "luna_h3_drafts"
KEEP = 20
NEWEST = "newest"
_NAME = re.compile(r"\d{8}-\d{6}-s\d+")
_ZEROS_FROM = 1024      # an empty 2 MP latent is 56 MB of zeros: from this many values on, only its size is kept
_ROUTE_READY = False
_made_here = set()      # the drafts this ComfyUI saved since it started, and how often it could not
_failed = 0


def _output_dir():
    import folder_paths
    return folder_paths.get_output_directory()


def _now():
    return time.time()


def _folder():
    return os.path.join(_output_dir(), FOLDER)


def _path(draft_id):
    return os.path.join(_folder(), f"{draft_id}.safetensors")


def _names():
    """Every draft's name, newest first. A name starts with its day and time, so names sort by age."""
    try:
        files = os.listdir(_folder())
    except OSError:
        return []
    names = [file[: -len(".safetensors")] for file in files if file.endswith(".safetensors")]
    return sorted((name for name in names if _NAME.fullmatch(name)), reverse=True)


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
    for old in _names()[KEEP:]:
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
    os.makedirs(_folder(), exist_ok=True)
    # Always later than the newest name there: two in one second, or a clock that went back, must not put it behind others.
    made, last = int(_now()), "".join(_names()[:1])[:15]
    if _stamp(made) <= last:
        made = max(made, int(time.mktime(time.strptime(last, "%Y%m%d-%H%M%S"))))
        while _stamp(made) <= last:
            made += 1
    draft_id = f"{_stamp(made)}-s{int(info['seed'])}"
    part = os.path.join(_folder(), f"{draft_id}.part")
    info = {**info, "id": draft_id, "made": made}
    if scene:
        info.update(film_id=scene["film_id"], scene_id=scene["scene_id"])
    header = {"info": json.dumps(info), "tree": json.dumps(skeleton), **({"scene": json.dumps(scene)} if scene else {})}
    try:
        safetensors.torch.save_file(tensors, part, metadata=header)
        os.replace(part, _path(draft_id))
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise
    return draft_id


def lost():
    """How many drafts of this session are not on disk: the save failed, or the file went. ComfyUI gives the last result
    again when nothing changed, so a Draft pressed again after one was lost has to count as a change."""
    return _failed + sum(not os.path.isfile(_path(name)) for name in _made_here)


def _header(draft_id):
    from safetensors import safe_open
    with safe_open(_path(draft_id), framework="pt") as file:
        return file.metadata()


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


def list_drafts():
    """What each draft is, newest first. A file that cannot be read is not in the list."""
    found = []
    for name in _names():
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
    if not isinstance(name, str) or not _NAME.fullmatch(name) or not os.path.isfile(_path(name)):
        raise ValueError(f"Luna-H3-Render: the draft {name} is no longer on disk (the newest {KEEP} are kept). "
                         "Pick another, or press Draft.")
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
