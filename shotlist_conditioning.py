"""Build the H3 graph for a specific ShotList row from the film's review template."""
from collections import Counter
import json

if __package__:
    from .asset_library import catalog, resolve
else:
    from asset_library import catalog, resolve


def one_node(graph, kind):
    matches = [uid for uid, node in graph.items() if node["class_type"] == kind]
    if len(matches) != 1:
        raise ValueError(f"The Long Video review workflow needs one {kind}.")
    return matches[0]


def route_conditioning(graph, row, loader, outputs):
    fields = graph[loader]["inputs"]
    cards = catalog(fields["image_paths"], fields["media_state"])
    assets = resolve(row, [dict(card, id=card["asset_id"]) for card in cards])
    roles = {asset["role"] for asset in assets}
    frames = roles.intersection(("opening", "ending"))
    mode = row["mode"]
    kind = conditioner_kind(graph)
    uid = one_node(graph, kind)
    base = graph[uid]["inputs"]

    if mode in ("reference", "source_clip"):
        if kind != "MiniMaxH3ReferenceToVideo":
            raise ValueError("This film needs the review workflow's reference conditioner for its reference scene.")
        if "ending" in frames:
            raise ValueError("Choose image mode to bind an ending frame.")
        if mode == "reference" and "reference" not in roles:
            raise ValueError("Assign reference media to the reference scene.")
        splitter = one_node(graph, "Luna-H3-RefsOutV2")
        sockets = outputs("Luna-H3-RefsOutV2")
        inputs = dict(base)
        counts = Counter(a["entry"]["kind"] for a in assets if a["role"] == "reference")
        for kind, count in counts.items():
            groups = ("video", "video_audio") if kind == "video" else (kind,)
            for group in groups:
                for index in range(count):
                    name = f"ref_{group}_{index}"
                    inputs[f"ref_{group}s.{name}"] = [splitter, sockets.index(name)]
        graph[uid] = {**graph[uid], "inputs": inputs}
        return

    if mode not in ("text", "image"):
        raise ValueError(f"Unknown video conditioning mode {mode!r}.")
    if "reference" in roles or (mode == "image") != bool(frames):
        raise ValueError("Use text with no frame, image with an opening or ending frame, or reference with reference media.")
    if kind == "MiniMaxH3ImageToVideo":
        inputs = {key: value for key, value in base.items() if key not in ("first_frame", "last_frame")}
    else:
        inputs = {key: base[key] for key in ("clip", "vae", "prompt", "width", "height", "length")}
        guide = one_node(graph, "Luna-H3-GuideClip")
        inputs["clip"] = graph[guide]["inputs"]["clip"]
    chain = one_node(graph, "Luna-H3-ChainContinue")
    # Native I2V tokenizes and VAE-encodes each bound frame itself. Keep timed
    # guides downstream and let Continue move the native anchor on a carry.
    chain_inputs = dict(graph[chain]["inputs"])
    chain_inputs.pop("first_image", None)
    graph[chain] = {**graph[chain], "inputs": chain_inputs}
    for role, output, socket in (("opening", "start_picture", "first_frame"),
                                 ("ending", "end_picture", "last_frame")):
        if role in frames:
            inputs[socket] = [loader, outputs("Luna-H3-AssetLoaderV2").index(output)]
    graph[uid] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": inputs}


# Retain the two template nodes that routing rewires. Comfy's requeue keeps the
# active graph; the next row must start from the original wiring, even after I2V.
TEMPLATE = "luna_h3_conditioning_template"


def conditioner_kind(graph):
    kinds = [n["class_type"] for n in graph.values()
             if n["class_type"] in ("MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo")]
    if len(kinds) != 1:
        raise ValueError("The film review workflow needs one H3 video conditioner.")
    return kinds[0]


def uses_scene_routes(film):
    if not isinstance(film, dict) or film.get("schema") != "luna.shotlist/v1":
        return False
    if isinstance(film.get("director"), dict):
        return True
    # Uniform standalone workflows retain their explicit canvas wiring.
    def setup(row):
        return row.get("mode"), tuple(sorted(a["role"] for a in row.get("assets", [])
                                            if a["role"] in ("opening", "ending", "reference")))
    return len({setup(row) for row in film["scenes"]}) > 1


def filmscript(inputs):
    script = inputs.get("script")
    if isinstance(script, str) and script.lstrip().startswith("{"):
        film = json.loads(script)
        if uses_scene_routes(film):
            return film
    return None


def route_template(graph, uid):
    graph = dict(graph)
    saved = graph[str(uid)].get("_meta", {}).get(TEMPLATE)
    if saved is not None:
        for kind, (key, inputs) in saved.items():
            active_kinds = ("MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo") if kind in (
                "MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo") else ("Luna-H3-ChainContinue",)
            if kind not in active_kinds:
                raise ValueError("Invalid film routing template.")
            if graph[key]["class_type"] not in active_kinds:
                raise ValueError(f"Film routing template does not match {kind}.")
            graph[key] = {**graph[key], "class_type": kind, "inputs": inputs}
    return graph


def installed_outputs(kind):
    from nodes import NODE_CLASS_MAPPINGS
    return NODE_CLASS_MAPPINGS[kind].RETURN_NAMES


def bind_scene(graph, uid, row, outputs=installed_outputs):
    uid = str(uid)
    base = route_template(graph, uid)
    owner = base[uid]
    template = {}
    for kind in (conditioner_kind(base), "Luna-H3-ChainContinue"):
        key = one_node(base, kind)
        template[kind] = [key, base[key]["inputs"]]
    route_conditioning(base, row, one_node(base, "Luna-H3-AssetLoaderV2"), outputs)
    base[uid] = {**owner, "_meta": {**owner.get("_meta", {}), TEMPLATE: template}}
    return base


def route_batch(graph, uid):
    """Use the same binding on initial submission and on each internal requeue."""
    inputs = graph[uid]["inputs"]
    film = filmscript(inputs)
    if not film:
        return graph
    if inputs.get("make", "This scene") == "This scene":
        number = inputs.get("scene", 1)
    else:
        manager_id = inputs.get("meta_batch", [uid])[0]
        number = 1 + graph[manager_id]["inputs"].get("requeue", 0)
    if type(number) is not int or not 1 <= number <= len(film["scenes"]):
        raise ValueError("The film scene number is outside its saved ShotList.")
    return bind_scene(graph, uid, film["scenes"][number - 1])
