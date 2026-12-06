"""Resolve per-scene render revisions from the saved Comfy graph and assigned media."""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=256)
def _file_digest(path, size, mtime_ns, ctime_ns):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _stream_digest(f)


def _stream_digest(f):
    digest = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _media_file(value):
    if not value or not isinstance(value, str):
        return None
    import folder_paths
    roots = {"input": folder_paths.get_input_directory()}
    for kind in ("output", "temp"):
        getter = getattr(folder_paths, f"get_{kind}_directory", None)
        if getter:
            roots[kind] = getter()
    kind = "input"
    for label in roots:
        suffix = f" [{label}]"
        if value.endswith(suffix):
            value, kind = value[:-len(suffix)], label
            break
    root = Path(roots[kind]).resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return (value, "unavailable")
    stat = path.stat()
    return (value, _file_digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def _library(inputs):
    if __package__:
        from .asset_library import catalog, picture_cards
    else:
        from asset_library import catalog, picture_cards
    media = inputs.get("media_state", "")
    images = inputs.get("image_paths", "")
    if not isinstance(media, str) or not isinstance(images, str):
        raise ValueError("Take review needs the saved file library on Luna-H3-AssetLoader")
    raw = json.loads(media or "{}")
    entries = catalog(images, media)
    paths = [e["file"] for e in entries if e["kind"] == "image"]
    cards = {"image": picture_cards(paths, raw.get("pictures")),
             "audio": [c for c in raw.get("audio", []) if c.get("file")],
             "video": [c for c in raw.get("video", []) if c.get("file")]}
    states = []
    default_state = None
    if inputs.get("asset_state"):
        if __package__:
            from .asset_loader import _parse_state
        else:
            from asset_loader import _parse_state
        states = _parse_state(inputs["asset_state"], len(paths))
        default_state = _parse_state("", 1)[0]
    library = {}
    for entry in entries:
        kind, index = entry["kind"], entry["card"] - 1
        card = cards[kind][index] or {}
        if kind == "image" and states and states[index] != default_state:
            card = dict(card, image_adjustments=states[index])
        library[entry["asset_id"]] = (entry, card)
    return library


def _render_inputs(kind, inputs):
    """Match Comfy's widget coercion when an unvalidated browser graph is used for review."""
    values = dict(inputs)
    registry = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {})
    cls = registry.get(kind)
    if cls is None or not any(type(v) in (int, float) for v in values.values()):
        return values
    schema = cls.INPUT_TYPES()
    for group in ("required", "optional"):
        for key, spec in schema.get(group, {}).items():
            if type(values.get(key)) in (int, float):
                if spec[0] == "FLOAT":
                    values[key] = float(values[key])
                elif spec[0] == "INT":
                    values[key] = int(values[key])
    return values


def _standard_picture(graph, link, remember_id, sampled_nodes):
    """The original saved-take revision already covers this exact native decode and its VAE."""
    def source(value, slot, kind):
        if not (isinstance(value, list) and len(value) == 2 and value[1] == slot):
            return {}
        node = graph.get(value[0], {})
        return node.get("inputs", {}) if node.get("class_type") == kind else {}

    decode = source(link, 0, "VAEDecode")
    if set(decode) != {"samples", "vae"}:
        return False
    separate = source(decode["samples"], 0, "LTXVSeparateAVLatent")
    vaes = [graph[n]["inputs"].get("vae") for n in sampled_nodes
            if graph[n]["class_type"] == "MiniMaxH3ReferenceToVideo"]
    return (separate == {"av_latent": [remember_id, 1]} and bool(vaes) and
            all(vae == decode["vae"] for vae in vaes))


def take_rows(plan, graph, uid):
    """Fingerprint just the render route plus each row's own library assignments."""
    uid = str(uid)
    graph = graph or {}
    remember = [n for n in graph.values() if n.get("class_type") == "Luna-H3-ChainRemember"
                and n.get("inputs", {}).get("chain") == [uid, 8]]
    if len(remember) != 1:
        raise ValueError("Connect ShotList.chain directly to one Luna-H3-ChainRemember for saved takes")
    joined = [n for n in graph.values() if n.get("class_type") == "Luna-H3-ChainJoin"
              and n.get("inputs", {}).get("chain") == [uid, 8]]
    if len(joined) != 1:
        raise ValueError("Connect ShotList.chain directly to one Luna-H3-ChainJoin to finish each saved take")
    seen, active, libraries = {}, set(), {}
    first_look = False

    def upstream(value):
        if not (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                and isinstance(value[1], int) and value[0] in graph):
            return value
        key, slot = value
        if key == uid:
            return ("ShotList", slot)
        if key in active:
            raise ValueError("Cyclic render graph while preparing take review")
        if key not in seen:
            nonlocal first_look
            active.add(key)
            node = graph[key]
            kind = node["class_type"]
            inputs = _render_inputs(kind, node.get("inputs", {}))
            if kind == "Luna-H3-AssetLoader":
                libraries[key] = _library(inputs)
                if "asset_state" in inputs:
                    inputs["asset_state"] = ""
                raw = json.loads(inputs.pop("media_state", "") or "{}")
                inputs.pop("image_paths", None)
                inputs.pop("image_count", None)
                inputs["library_settings"] = raw.get("settings", {})
            elif kind in ("LoadImage", "LoadAudio"):
                field = "image" if kind == "LoadImage" else "audio"
                if isinstance(inputs.get(field), str):
                    inputs[field] = _media_file(inputs[field])
            elif kind == "Luna-H3-ChainContinue":
                first_look = first_look or bool(inputs.get("keep_look_of_clip_1"))
            seen[key] = _digest([kind, {k: upstream(v) for k, v in inputs.items()}])
            active.remove(key)
        return (seen[key], slot)

    render = {k: upstream(v) for k, v in remember[0]["inputs"].items() if k in ("latent", "low_res_latent")}
    picture = joined[0]["inputs"].get("images")
    remember_id = next(k for k, node in graph.items() if node is remember[0])
    if not _standard_picture(graph, picture, remember_id, seen):
        render["picture"] = upstream(picture)
    render["delivery"] = upstream(joined[0]["inputs"].get("audio"))
    rows = []
    mixed = len({s["chain"]["sound"] for s in plan["scenes"]}) > 1
    for s in plan["scenes"]:
        row = dict(s["chain"])
        assets = []
        for library in libraries.values():
            for assignment in row["assets"]:
                entry, card = library.get(assignment["asset_id"], ({}, {}))
                assets.append((assignment["asset_id"], entry.get("alias"), card, _media_file(entry.get("file")),
                               _media_file(card.get("vocals")) if assignment["role"] == "master" else None))
        row["render_revision"] = _digest([render, assets])
        if first_look:
            row["keep_look_of_clip_1"] = True
        if mixed:
            row["mixed_audio"] = True
        if row["overlap"]:
            row["predecessor_sound"] = rows[-1]["sound"]
        rows.append(row)
    return rows

