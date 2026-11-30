"""Build the two H3 Image test workflows, one per solution, with strictly the nodes the picture needs.

  Luna-H3-ImageSampler test.json   loaders, Luna-H3-ImageConditioning, Luna-H3-ImageSampler, VAEDecode, SaveImage
  Luna-H3-ImageStudy test.json     loaders, Luna-H3-ImageConditioning, Luna-H3-ImageStudy, KSampler, VAEDecode, SaveImage

The fields, their order and every wire's type come from the nodes themselves, and ComfyUI's own validation runs on the
result before it is written. Existing files are not replaced without --force.

    E:/ComfyUI-Easy-Install/python_embeded/python.exe tools/make_h3_image_tests.py <folder> [--force]
"""

import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]
COMFY = Path(os.environ.get("COMFYUI_DIR", r"E:\ComfyUI-Easy-Install\ComfyUI"))
WIDGETS = ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")
COLOR, BACK = "#af3535", "#070707"      # as in the user's graphs

# The first painting (design-joint-2026-11-29.md): the words of H3Edit _00158, seed 999, text only, euler, 16 MP 2:3.
PROMPT = (
    "A photograph of a young woman, 20 years old, standing in a quiet studio space, seen from the chest up and turned in "
    "front three-quarter toward screen-left, her head well inside the frame with clear space above it. A tall window at "
    "screen-right, close to her, lays soft directional daylight over her face and the front of her shoulders, and the side "
    "at screen-left passes slowly into a deeper shade where her cheekbone, jawline and hair are still easy to see. She has "
    "an oval face with full cheeks and a soft jawline, straight dark brows, blue eyes, fair, even skin, and long blonde "
    "wavy hair falling past her shoulders. She wears a simple black knit sweater with a rounded neckline. Her weight rests "
    "on the foot at screen-right and the other leg is slightly bent. The hand at screen-left rests lightly on her "
    "collarbone, fingers relaxed; her other arm hangs easily at her side. She looks toward the window, lips closed, one "
    "corner of the mouth resting naturally. Behind her a wall of pale warm gray, the same tone from edge to edge, softly "
    "out of focus. Pale warm gray, fair skin, blonde, blue and black."
)
SEED, WIDTH, HEIGHT = 999, 3360, 5024

LOADERS = [
    ("UNETLoader", (0, 0), (440, 82), {"unet_name": "MinimaxH3Image\\minimax_h3_image_pruned_int8_convrot.safetensors"}, {}),
    ("CLIPLoader", (0, 130), (440, 106),
     {"clip_name": "MiniMaxH3\\qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax"}, {}),
    ("VAELoader", (0, 284), (440, 58), {"vae_name": "MiniMaxH3\\minimax_h3_image_vae_fp16.safetensors"}, {}),
    ("Luna-H3-ImageConditioning", (490, 0), (460, 620),
     {"mode": "Text only", "prompt": PROMPT, "width": WIDTH, "height": HEIGHT}, {"clip": ("CLIPLoader", 0)}),
]
COND = "Luna-H3-ImageConditioning"


def sampler_test():
    return LOADERS + [
        ("Luna-H3-ImageSampler", (1000, 0), (460, 860),
         {"noise_seed": SEED, "handover": "stage 2", "sampler_paint": "euler", "sampler_study": "euler"},
         {"model": ("UNETLoader", 0), "positive": (COND, 0), "latent": (COND, 1)}),
        ("VAEDecode", (1510, 0), (220, 46), {}, {"samples": ("Luna-H3-ImageSampler", 0), "vae": ("VAELoader", 0)}),
        ("SaveImage", (1510, 100), (620, 900), {"filename_prefix": "H3ImageTest/sampler"}, {"images": ("VAEDecode", 0)}),
    ]


def study_test():
    return LOADERS + [
        ("Luna-H3-ImageStudy", (1000, 0), (460, 700),
         {"noise_seed": SEED, "handover": "stage 2", "sampler_study": "euler"},
         {"model": ("UNETLoader", 0), "positive": (COND, 0), "latent": (COND, 1)}),
        # seed + 1: the painting noise Luna-H3-ImageSampler uses, so both tests paint the same picture.
        # cfg 1 never reads the negative, so the same prompt fills its socket.
        ("KSampler", (1510, 0), (320, 262),
         {"seed": SEED + 1, "steps": 6, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0},
         {"model": ("Luna-H3-ImageStudy", 0), "positive": ("Luna-H3-ImageStudy", 1), "negative": ("Luna-H3-ImageStudy", 1),
          "latent_image": ("Luna-H3-ImageStudy", 2)}),
        ("VAEDecode", (1510, 320), (220, 46), {}, {"samples": ("KSampler", 0), "vae": ("VAELoader", 0)}),
        ("SaveImage", (1880, 0), (620, 900), {"filename_prefix": "H3ImageTest/study"}, {"images": ("VAEDecode", 0)}),
    ]


def load_nodes():
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(COMFY), str(PACK / "tests")]
    sys.argv = sys.argv[:1]
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    import nodes
    import comfy_extras.nodes_custom_sampler                                        # noqa: F401  (registers nothing, loads core)
    from utils.extra_config import load_extra_path_config
    for config in (COMFY / "extra_model_paths.yaml",):
        if config.is_file():
            load_extra_path_config(str(config))
    from test_registration import load_pack
    nodes.NODE_CLASS_MAPPINGS.update(load_pack().NODE_CLASS_MAPPINGS)
    return nodes.NODE_CLASS_MAPPINGS


def fields(cls):
    """Every input in the frontend's order: name, type, options, optional."""
    types = cls.INPUT_TYPES()
    for group in ("required", "optional"):
        for name, spec in (types.get(group) or {}).items():
            kind = spec[0]
            options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if isinstance(kind, (list, tuple)):
                options, kind = {**options, "options": list(kind)}, "COMBO"
            yield name, kind, options, group == "optional"


def build(spec, classes):
    ids = {entry[0]: i + 1 for i, entry in enumerate(spec)}
    ui, api, links, sinks = [], {}, [], {}
    for order, (kind, pos, size, values, wires) in enumerate(spec):
        cls, inputs, widgets, named, prompt = classes[kind], [], [], {}, {}
        known = set()
        for name, type_name, options, optional in fields(cls):
            known.add(name)
            if type_name in WIDGETS and not options.get("forceInput"):
                value = values.get(name, options.get("default", (options.get("options") or [""])[0]))
                if type_name == "COMBO" and value not in options["options"]:
                    raise SystemExit(f"{kind}.{name}: {value!r} is not offered")
                widgets.append(value)
                named[name] = prompt[name] = value
                if options.get("control_after_generate") or (type_name == "INT" and name in ("seed", "noise_seed")):
                    widgets.append("fixed")
                    named["control_after_generate"] = "fixed"
                continue
            if type_name.startswith("COMFY_"):          # a growing socket group: the frontend adds its slots
                continue
            link = None
            if name in wires:
                source, slot = wires[name]
                given = classes[source].RETURN_TYPES[slot]
                if given != type_name:
                    raise SystemExit(f"{source}.{slot} is {given}, {kind}.{name} takes {type_name}")
                link = len(links) + 1
                links.append([link, ids[source], slot, ids[kind], len(inputs), type_name])
                sinks.setdefault((source, slot), []).append(link)
                prompt[name] = [str(ids[source]), slot]
            elif not optional:
                raise SystemExit(f"{kind}.{name} is not wired")
            inputs.append({"name": name, **({"shape": 7} if optional else {}), "type": type_name, "link": link})
        unknown = (set(values) | set(wires)) - known
        if unknown:
            raise SystemExit(f"{kind} has no {sorted(unknown)}")
        ui.append({"id": ids[kind], "type": kind, "pos": list(pos), "size": list(size), "flags": {}, "order": order,
                   "mode": 0, "inputs": inputs, "outputs": [], "properties": {"Node name for S&R": kind},
                   "widgets_values": widgets, "widgets_values_named": named, "color": COLOR, "bgcolor": BACK})
        api[str(ids[kind])] = {"class_type": kind, "inputs": prompt}
    for node in ui:
        cls = classes[node["type"]]
        names = getattr(cls, "RETURN_NAMES", None) or cls.RETURN_TYPES
        node["outputs"] = [{"name": n, "type": t, "links": sinks.get((node["type"], i)) or None}
                           for i, (n, t) in enumerate(zip(names, cls.RETURN_TYPES))]
    graph = {"id": str(uuid.uuid4()), "revision": 0, "last_node_id": len(ui), "last_link_id": len(links), "nodes": ui,
             "links": links, "groups": [], "config": {}, "extra": {}, "version": 0.4}
    return graph, api


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    classes = load_nodes()
    import execution
    for name, spec in (("Luna-H3-ImageSampler test", sampler_test()), ("Luna-H3-ImageStudy test", study_test())):
        graph, api = build(spec, classes)
        valid, error, _, node_errors = asyncio.run(execution.validate_prompt("test", api, None))
        if not valid or node_errors:
            raise SystemExit(f"{name}: {error} {json.dumps(node_errors, default=str)[:800]}")
        path = args.folder / f"{name}.json"
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists; use --force to replace it")
        with path.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(graph, f, indent=1, ensure_ascii=False)
        print(f"{path}: {len(graph['nodes'])} nodes, {len(graph['links'])} wires, valid")


if __name__ == "__main__":
    main()
