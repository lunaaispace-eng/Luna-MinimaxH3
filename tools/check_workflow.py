"""Check a workflow file offline: node types, sockets, links, widget values.

    E:\\ComfyUI-Easy-Install\\python_embeded\\python.exe tools\\check_workflow.py <workflow.json> <Main.json>

Nodes of this pack, of Luna-Media-Tools (Luna-MetaBatch, Luna-SaveVideo) and of ComfyUI's core are compared with their real
classes, loaded on the CPU without a server. A node of another pack is compared with the same node in Main, which the
frontend wrote and the user runs, and its type has to be registered in a pack under ComfyUI\\custom_nodes.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dry_run_long_video as dry  # noqa: E402  (ComfyUI in CPU mode, first)

COMFY = Path(os.environ.get("COMFYUI_ROOT", "E:/ComfyUI-Easy-Install/ComfyUI"))
FRONTEND = {"MarkdownNote", "Note", "Reroute", "PrimitiveNode"}
PRIMITIVE = ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")
PROBLEMS = []


def bad(node, text):
    PROBLEMS.append(f"#{node['id']} {node['type']}: {text}")


def definition(cls):
    """-> (sockets and widgets in order {name: (type, options)}, required names, output types, output names)."""
    spec = cls.INPUT_TYPES()
    fields, required = {}, set()
    for group in ("required", "optional"):
        for name, entry in spec.get(group, {}).items():
            kind, opts = entry[0], (entry[1] if len(entry) > 1 and isinstance(entry[1], dict) else {})
            if isinstance(kind, (list, tuple)):
                kind, opts = "COMBO", dict(opts, options=list(kind))
            fields[name] = (str(kind), opts)
            if group == "required":
                required.add(name)
    outs = list(cls.RETURN_TYPES)
    names = list(getattr(cls, "RETURN_NAMES", None) or outs)
    return fields, required, [str(getattr(o, "io_type", o)) for o in outs], [str(n) for n in names]


def is_widget(kind, opts):
    return kind in PRIMITIVE and not opts.get("forceInput") and not opts.get("rawLink")


def widget_names(fields):
    out = []
    for name, (kind, opts) in fields.items():
        if is_widget(kind, opts):
            out.append(name)
            if opts.get("control_after_generate") or (kind == "INT" and name in ("seed", "noise_seed")):
                out.append("control_after_generate")
            if opts.get("image_upload") or opts.get("video_upload"):
                out.append("upload")
    return out


def check_value(node, name, kind, opts, value):
    if kind == "COMBO":
        options = opts.get("options")
        if isinstance(options, list) and value not in options and str(value).replace("/", "\\") not in options:
            bad(node, f"{name} = {value!r} is not among its {len(options)} options")
    elif kind in ("INT", "FLOAT"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            bad(node, f"{name} = {value!r} is not a number")
        elif (opts.get("min") is not None and value < opts["min"]) or (opts.get("max") is not None and value > opts["max"]):
            bad(node, f"{name} = {value} is outside {opts.get('min')} to {opts.get('max')}")
    elif kind == "BOOLEAN" and not isinstance(value, bool):
        bad(node, f"{name} = {value!r} is not true or false")
    elif kind == "STRING" and not isinstance(value, str):
        bad(node, f"{name} = {value!r} is not text")


def fits(a, b):
    """A link's two ends: the same type, any, or one of a list of types."""
    a, b = {x.strip().upper() for x in str(a).split(",")}, {x.strip().upper() for x in str(b).split(",")}
    return bool(a & b) or bool({"*", "COMFY_MATCHTYPE_V3"} & (a | b))


def check_class(node, cls, twin):
    fields, required, outs, names = definition(cls)
    for i in node["inputs"]:
        base = i["name"].split(".")[0]
        if base not in fields:
            bad(node, f"input {i['name']} does not exist")
            continue
        kind = fields[base][0]
        if "." in i["name"]:
            continue   # an autogrow socket: its own type stands in the file
        if not fits(i["type"], kind) and not (i["type"] == "COMBO" or kind.startswith("COMFY")):
            bad(node, f"input {i['name']} is {i['type']} in the file, {kind} on the node")
        if bool(i.get("widget")) != is_widget(*fields[base]) and not kind.startswith("COMFY"):
            bad(node, f"input {i['name']} is {'a widget' if i.get('widget') else 'a socket'} in the file only")
    got = [(o["name"], o["type"]) for o in node["outputs"]]
    want = list(zip(names, outs))
    if [n for n, _ in got] != [n for n, _ in want][:len(got)] or not all(fits(a[1], b[1]) for a, b in zip(got, want)):
        bad(node, f"outputs {got} are not the node's {want[:len(got)]}")
    linked = {i["name"] for i in node["inputs"] if i.get("link") is not None}
    for name in sorted(required):
        if not is_widget(*fields[name]) and name not in linked and not fields[name][0].startswith("COMFY"):
            bad(node, f"required input {name} is not wired")
    named = dict(node.get("widgets_values_named") or {})
    known = set((twin or {}).get("widgets_values_named") or {})
    values = node.get("widgets_values") or []
    if len(named) != len(values) and node.get("widgets_values_named") is not None:
        bad(node, f"{len(values)} widget values, {len(named)} names")
    if list(named.values()) != list(values) and node.get("widgets_values_named") is not None:
        bad(node, "the two copies of the widget values differ")
    order = [n for n in widget_names(fields)]
    shown = [n for n in named if n in order]
    if shown != [n for n in order if n in named]:
        bad(node, f"widget order {shown} is not the node's {order}")
    positions = [n for n in order if n in named]
    if order[:len(positions)] != positions:
        bad(node, f"a widget is missing in the middle: file {positions}, node {order}")
    for name in named:
        if name not in order and name not in known:   # a widget the frontend adds is in Main too
            bad(node, f"widget {name} does not exist")
    for name, value in named.items():
        if name in fields and name not in linked:
            check_value(node, name, *fields[name], value)


def registered(types):
    """The node types found as text in an installed pack's Python files."""
    missing = set(types)
    for path in (COMFY / "custom_nodes").rglob("*.py"):
        if not missing:
            break
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        missing -= {t for t in missing if f'"{t}"' in text or f"'{t}'" in text}
    return missing


def main():
    wf = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    main_wf = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="luna-check-") as folder:
        import folder_paths
        real_input = folder_paths.get_input_directory()
        _, _, nodes = dry.set_up(Path(folder))
        folder_paths.set_input_directory(real_input)
        import importlib
        import asyncio
        from utils.extra_config import load_extra_path_config
        if (COMFY / "extra_model_paths.yaml").is_file():   # where the model files are
            load_extra_path_config(str(COMFY / "extra_model_paths.yaml"))
        for name in ("nodes_model_advanced", "nodes_sparse_attention", "nodes_textgen", "nodes_attention_multiply"):
            try:
                ext = asyncio.run(importlib.import_module("comfy_extras." + name).comfy_entrypoint())
            except (ImportError, AttributeError):
                continue
            for cls in asyncio.run(ext.get_node_list()):
                nodes.NODE_CLASS_MAPPINGS[cls.GET_SCHEMA().node_id] = cls
        mapping = nodes.NODE_CLASS_MAPPINGS
        by_id = {n["id"]: n for n in wf["nodes"]}
        if len(by_id) != len(wf["nodes"]):
            PROBLEMS.append("two nodes have the same id")
        main_types = {}
        for n in main_wf["nodes"]:
            main_types.setdefault(n["type"], n)
        real, other = 0, []
        for n in wf["nodes"]:
            if n["type"] in FRONTEND:
                continue
            if n["type"] in mapping:
                real += 1
                check_class(n, mapping[n["type"]], main_types.get(n["type"]))
            else:
                other.append(n)
                twin = main_types.get(n["type"])
                if twin is None:
                    bad(n, "is not in Main and not a node checked here")
                    continue
                for part in ("inputs", "outputs"):
                    a = [(x["name"], x["type"]) for x in n[part]]
                    b = [(x["name"], x["type"]) for x in twin[part]]
                    if a != b:
                        bad(n, f"{part} differ from Main's")
        for t in sorted(registered({n["type"] for n in other})):
            PROBLEMS.append(f"{t}: registered in no installed pack")

        # links
        seen = set()
        for lid, src, slot, dst, at, kind in wf["links"]:
            a, b = by_id.get(src), by_id.get(dst)
            if a is None or b is None or slot >= len(a["outputs"]) or at >= len(b["inputs"]):
                PROBLEMS.append(f"link {lid} ends nowhere")
                continue
            out, inp = a["outputs"][slot], b["inputs"][at]
            if lid in seen or lid not in (out.get("links") or []) or inp.get("link") != lid:
                PROBLEMS.append(f"link {lid}: {a['type']}.{out['name']} -> {b['type']}.{inp['name']} is not written on both ends")
            if not fits(out["type"], inp["type"]) or not fits(kind, out["type"]):
                PROBLEMS.append(f"link {lid}: {a['type']}.{out['name']} {out['type']} -> {b['type']}.{inp['name']} {inp['type']}")
            seen.add(lid)
        for n in wf["nodes"]:
            for i in n["inputs"]:
                if i.get("link") is not None and i["link"] not in seen:
                    bad(n, f"input {i['name']} names a link that is not there")
            for o in n["outputs"]:
                for lid in o.get("links") or []:
                    if lid not in seen:
                        bad(n, f"output {o['name']} names a link that is not there")

        # what it needs on disk
        for n in wf["nodes"]:
            if n["type"] == "Luna-H3-AssetLoader":
                for name in filter(None, n["widgets_values_named"]["image_paths"].splitlines()):
                    if not os.path.isfile(os.path.join(real_input, name)):
                        bad(n, f"picture {name} is not in ComfyUI's input folder")

        # nodes on top of each other, nodes outside every group
        boxes = [(n, n["pos"][0], n["pos"][1], n["pos"][0] + n["size"][0], n["pos"][1] + n["size"][1]) for n in wf["nodes"]]
        for k, (n, x0, y0, x1, y1) in enumerate(boxes):
            for m, u0, v0, u1, v1 in boxes[k + 1:]:
                if x0 < u1 and u0 < x1 and y0 - 30 < v1 and v0 - 30 < y1:
                    bad(n, f"overlaps #{m['id']} {m['type']}")
            inside = [g for g in wf["groups"] if g["bounding"][0] <= x0 and g["bounding"][1] <= y0
                      and x1 <= g["bounding"][0] + g["bounding"][2] and y1 <= g["bounding"][1] + g["bounding"][3]]
            if n["type"] not in FRONTEND and len(inside) != 1:
                bad(n, f"stands in {len(inside)} groups")
    print(f"{len(wf['nodes'])} nodes ({real} against their classes, {len(other)} against Main), {len(wf['links'])} links, "
          f"{len(wf['groups'])} groups")
    print("\n".join(PROBLEMS) if PROBLEMS else "no problem found")
    sys.exit(1 if PROBLEMS else 0)


if __name__ == "__main__":
    main()
