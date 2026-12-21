"""Resolve per-scene render revisions from the saved Comfy graph and assigned media."""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from itertools import combinations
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


def _card_times(card, browser=False):
    """The browser writes whole seconds as integers; the loader reads seconds as floats."""
    values = dict(card)
    for field in ("start", "duration", "song_start"):
        value = values.get(field)
        if type(value) in (int, float):
            seconds = float(value)
            values[field] = int(seconds) if browser and seconds.is_integer() else seconds
    return values


def _media_file(value):
    if not value or not isinstance(value, str):
        return None
    if value.startswith("luna-project/"):
        from importlib import import_module
        media = import_module(".project_media", __package__) if __package__ else import_module("project_media")
        path = media.asset_path(value)
        stat = path.stat()
        return (value, _file_digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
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


# Earlier workflows serialized these optional, neutral inputs in either form.
# Positive picture offsets and first-pass-only audio change the generated take.
_NEUTRAL_INPUTS = {
    "Luna-H3-Sampler": ("audio_from_pass_1", False),
    "Luna-H3-ChainContinue": ("picture_after", 0),
}


def _render_inputs(kind, inputs):
    """Match Comfy's widget coercion when an unvalidated browser graph is used for review."""
    values = dict(inputs)
    if kind in _NEUTRAL_INPUTS:
        field, default = _NEUTRAL_INPUTS[kind]
        value = values.get(field)
        if type(value) is type(default) and value == default:
            del values[field]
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


SAMPLER = "Luna-H3-Sampler"
_DIRECT = "Connect Luna-H3-Render directly to Luna-H3-Sampler.render, with its mode and draft set on the node."


def _link(value, graph):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] in graph


def _film_node(graph, uid, kind, why):
    """The one node of this kind that takes ShotList.chain."""
    found = [key for key, node in graph.items() if node.get("class_type") == kind
             and node.get("inputs", {}).get("chain") == [uid, 8]]
    if len(found) != 1:
        raise ValueError(f"Connect ShotList.chain directly to one {kind} {why}")
    return found[0]


def _remember(graph, uid):
    return _film_node(graph, uid, "Luna-H3-ChainRemember", "for saved takes")


def _choices(graph, remember_id):
    """What Luna-H3-Render tells each sampler on the way to this film's ChainRemember."""
    found, seen, waiting = {}, set(), [remember_id]
    while waiting:
        key = waiting.pop()
        if key in seen:
            continue
        seen.add(key)
        inputs = graph[key].get("inputs", {})
        waiting += [value[0] for value in inputs.values() if _link(value, graph)]
        if graph[key].get("class_type") != SAMPLER or inputs.get("render") is None:
            continue
        node = graph[inputs["render"][0]] if _link(inputs["render"], graph) else {}
        values = node.get("inputs", {})
        mode, draft, strength = (values.get(name) for name in ("mode", "draft", "finalize_strength"))
        if (node.get("class_type") != "Luna-H3-Render" or not isinstance(mode, str) or not isinstance(draft, str)
                or type(strength) not in (int, float)):
            raise ValueError(_DIRECT)
        found[key] = {"mode": mode, "draft": draft, "strength": float(strength), "sampler": key}
    return found


def render_choice(graph, uid):
    """Draft or Finalize of this film's sampler, or None when both passes run."""
    if __package__:
        from .film_ports import render_graph
    else:
        from film_ports import render_graph
    graph = render_graph(graph) or {}
    picked = [choice for choice in _choices(graph, _remember(graph, str(uid))).values() if choice["mode"] != "full"]
    if len(picked) > 1:
        raise ValueError("Draft and Finalize need one Luna-H3-Sampler in the scene.")
    return picked[0] if picked else None


def final_settings(graph, sampler_id):
    """Pass 2 as it is set on the sampler: what a final is finished with."""
    inputs = graph[sampler_id]["inputs"]

    def setting(name):
        value = inputs.get(name)
        if not _link(value, graph):
            return value
        source = graph[value[0]]        # a wired KSamplerSelect, or whatever else stands there
        name = source.get("inputs", {}).get("sampler_name")
        return name if isinstance(name, str) else source["class_type"]

    steps = [setting("total_steps"), setting("transition")]
    return {**{name: setting(f"{name}_high") for name in ("lora", "strength", "shift", "audio_shift", "sampler", "cfg", "scheduler")},
            "steps": steps[0] - steps[1] if all(type(n) is int for n in steps) else None, "upscaler": setting("upscaler_model")}


def _chain_head(graph, inputs):
    """The small ending that belongs to this sampler's latent, when both come from ChainContinue."""
    link = inputs.get("latent_image")
    if _link(link, graph) and link[1] == 0 and graph[link[0]].get("class_type") == "Luna-H3-ChainContinue":
        return [link[0], 1]
    return None


def _ordinary(graph, remember_id):
    """The full render this graph stands for: how a take is made is recorded with it, not part of which scene it is."""
    graph = dict(graph)
    for key, choice in _choices(graph, remember_id).items():
        inputs = {name: value for name, value in graph[key]["inputs"].items() if name != "render"}
        head = _chain_head(graph, inputs)
        if choice["mode"] != "full" and head and "low_res_head" not in inputs:
            inputs["low_res_head"] = head   # Draft and Finalize run only without this wire
        graph[key] = {**graph[key], "inputs": inputs}
    return graph


# What a draft does not read: the lift, pass 2, and how much GPU memory a run takes. The head wire is off in a draft.
# A sampler field that is not here counts, so a new one is never forgotten silently.
NOT_IN_A_DRAFT = frozenset((
    "vae", "lora_high", "strength_high", "shift_high", "audio_shift_high", "sampler_high", "cfg_high", "scheduler_high",
    "total_steps", "highres_denoise", "upscaler_model", "upscaler_sharpness", "rho", "w_min", "w_max", "low_res_head",
    "sigmas_low", "sigmas_high", "high_res_model", "handover_sigma", "audio_from_pass_1", "memory_saving"))


def draft_rows(plan, graph, uid):
    """The rows as a draft sees them: `render_revision` covers what reaches pass 1, `media_revision` the scene's files."""
    return take_rows(plan, graph, uid, pass_1=True)


def take_rows(plan, graph, uid, *, as_wired=False, pass_1=False):
    """Fingerprint just the render route plus each row's own library assignments."""
    if not plan.get("scene_routing") or as_wired:
        return _wired_rows(plan, graph, uid, range(len(plan["scenes"])), pass_1)
    if __package__:
        from .shotlist_conditioning import bind_scene
    else:
        from shotlist_conditioning import bind_scene
    groups = {}
    for i, scene in enumerate(plan["scenes"]):
        row = scene["chain"]
        wiring = (row["mode"], tuple((a["asset_id"], a["role"]) for a in row["assets"]))
        groups.setdefault(wiring, []).append(i)
    rows = [None] * len(plan["scenes"])
    for indices in groups.values():
        routed = bind_scene(graph, uid, plan["scenes"][indices[0]]["chain"])
        for i, row in zip(indices, _wired_rows(plan, routed, uid, indices, pass_1)):
            rows[i] = row
    return rows


def _wired_rows(plan, graph, uid, indices, pass_1=False):
    uid = str(uid)
    if __package__:
        from .film_ports import render_graph
    else:
        from film_ports import render_graph
    graph = render_graph(graph) or {}
    remember_id = _remember(graph, uid)
    graph = _ordinary(graph, remember_id)
    remember = graph[remember_id]["inputs"]
    joined = graph[_film_node(graph, uid, "Luna-H3-ChainJoin", "to finish each saved take")]["inputs"]
    seen, active, libraries = {}, set(), {}
    first_look = False

    prepared = {}
    neutral_kinds = set()

    def prepare(key):
        nonlocal first_look
        node = graph[key]
        kind = node["class_type"]
        inputs = _render_inputs(kind, node.get("inputs", {}))
        if kind == "Luna-H3-AssetLoader":
            # The row already selects this exact scene. Drawing its ordinal wire
            # explicitly must preserve takes approved before the wire was shown.
            if inputs.get("chain") == [uid, 8] and inputs.get("shot") == [uid, 0]:
                inputs.pop("shot")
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
        elif kind == SAMPLER and pass_1:
            inputs = {name: value for name, value in inputs.items() if name not in NOT_IN_A_DRAFT}
        if kind in _NEUTRAL_INPUTS and _NEUTRAL_INPUTS[kind][0] not in inputs:
            neutral_kinds.add(kind)
        return kind, inputs

    def upstream(value, explicit, other_head):
        if not (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                and isinstance(value[1], int) and value[0] in graph):
            return value
        key, slot = value
        if key == uid:
            return ("ShotList", slot)
        if key in active:
            raise ValueError("Cyclic render graph while preparing take review")
        if key not in seen:
            active.add(key)
            if key not in prepared:
                prepared[key] = prepare(key)
            kind, inputs = prepared[key]
            if other_head and kind == SAMPLER and (head := _chain_head(graph, inputs)):
                if inputs.get("low_res_head") == head:
                    inputs = {k: v for k, v in inputs.items() if k != "low_res_head"}
                elif "low_res_head" not in inputs:
                    inputs = {**inputs, "low_res_head": head}
            hashed = {k: upstream(v, explicit, other_head) for k, v in inputs.items()}
            if kind in explicit:
                field, default = _NEUTRAL_INPUTS[kind]
                hashed.setdefault(field, default)
            seen[key] = _digest([kind, hashed])
            active.remove(key)
        return (seen[key], slot)

    def render_path(explicit, other_head=False):
        seen.clear()
        if pass_1:
            return upstream(remember.get("latent"), explicit, other_head)
        path = {k: upstream(v, explicit, other_head) for k, v in remember.items() if k in ("latent", "low_res_latent")}
        picture = joined.get("images")
        if not _standard_picture(graph, picture, remember_id, seen):
            path["picture"] = upstream(picture, explicit, other_head)
        path["delivery"] = upstream(joined.get("audio"), explicit, other_head)
        return path

    render = render_path(())
    # Card functions annotate the prompt writer's brief. A film with a saved prompt
    # and only image/audio outputs wired renders exactly the same take after tagging.
    # A custom consumer of the complete refs bundle can also read that brief.
    uses_card_text = False
    for consumer in seen:
        target = graph[consumer]
        for wire in target.get("inputs", {}).values():
            if not isinstance(wire, list) or len(wire) != 2 or not isinstance(wire[0], str):
                continue
            source = graph.get(wire[0], {}).get("class_type")
            if source == "Luna-H3-RefsOut" and wire[1] in (18, 20):
                uses_card_text = True
            if source == "Luna-H3-AssetLoader" and (wire[1] == 3 or
                    wire[1] == 5 and target["class_type"] != "Luna-H3-RefsOut"):
                uses_card_text = True
    # At most three legacy encodings. Decode media and inspect node schemas only once.
    kinds = sorted(neutral_kinds)
    encodings = [] if pass_1 else [explicit for size in range(len(kinds) + 1) for explicit in combinations(kinds, size)]
    equivalents = [render_path(explicit) for explicit in encodings[1:]]
    # ChainContinue has no ending to give a fresh row, so there the head wire makes no difference.
    other_heads = [render_path(explicit, True) for explicit in encodings]
    rows = []
    mixed = len({s["chain"]["sound"] for s in plan["scenes"]}) > 1
    for index in indices:
        s = plan["scenes"][index]
        row = dict(s["chain"])
        assets = []
        for library in libraries.values():
            for assignment in row["assets"]:
                entry, card = library.get(assignment["asset_id"], ({}, {}))
                if entry.get("kind") == "image" and not uses_card_text:
                    card = {k: v for k, v in card.items() if k not in ("image_function", "holder_id")}
                assets.append((assignment["asset_id"], entry.get("alias"), card, _media_file(entry.get("file")),
                               _media_file(card.get("vocals")) if assignment["role"] == "master" else None))
        masters = {a["asset_id"] for a in row["assets"] if a["role"] == "master"}

        def timed_assets(browser, scene_timing=False):
            values = []
            for asset, alias, card, file, vocals in assets:
                if scene_timing and asset in masters:
                    # _load_scene takes the master's timing, placement and role from
                    # the row. The same card keeps its editable standalone values.
                    card = {k: v for k, v in card.items()
                            if k not in ("position", "shot", "song_start", "overlap", "role", "at")}
                    card.update(start=0.0, duration=0.0)
                values.append((asset, alias, _card_times(card, browser), file, vocals))
            return values

        canonical = timed_assets(False, scene_timing=True)
        if pass_1:
            rows.append({**row, "render_revision": _digest(render), "media_revision": _digest(canonical)})
            continue
        row["render_revision"] = _digest([render, canonical])
        paths = [render, *equivalents, *([] if row["overlap"] else other_heads)]
        revisions = dict.fromkeys(_digest([path, data]) for path in paths
                                  for data in [canonical, assets, timed_assets(False), timed_assets(True),
                                               timed_assets(True, scene_timing=True)])
        revisions.pop(row["render_revision"])
        if revisions:
            row["compatible_render_revisions"] = list(revisions)
        if first_look:
            row["keep_look_of_clip_1"] = True
        if mixed:
            row["mixed_audio"] = True
        if row["overlap"]:
            row["predecessor_sound"] = plan["scenes"][index - 1]["chain"]["sound"]
        rows.append(row)
    return rows

