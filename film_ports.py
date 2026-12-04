"""Ordered public sockets. Legacy node IDs keep their original positional API."""

LOADER = "Luna-H3-AssetLoaderV2"
REFS = "Luna-H3-RefsOutV2"
LIST = "Luna-H3-ShotListV2"

# Optional standalone outputs follow the everyday sockets, so a saved graph can
# expose just the prefix it uses without changing any backend output indices.
ORDER = {
    LOADER: (5, 6, 21, 22, 8, 9, 1, 2, 19, 0, 7),
    REFS: (19, 21, 0, 1, 2, 9, 12, 15, 3, 4, 5, 6, 7, 8, 10, 13, 11, 14, 16, 17, 18, 20),
    LIST: (15, 8, 2, 5, 6, 13, 14, 12, 0, 1, 3, 4, 7, 9, 10, 11),
}
BASE = {LOADER: "Luna-H3-AssetLoader", REFS: "Luna-H3-RefsOut", LIST: "Luna-H3-ShotList"}


def render_graph(graph):
    """Translate equivalent sockets for reviewing takes made under either schema."""
    if not graph or not any(n.get("class_type") in BASE for n in graph.values()):
        return graph
    result = {}
    for uid, node in graph.items():
        kind = node.get("class_type")
        inputs = {}
        for key, value in node.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                order = ORDER.get(graph.get(value[0], {}).get("class_type"))
                if order and isinstance(value[1], int) and 0 <= value[1] < len(order):
                    value = [value[0], order[value[1]]]
            inputs[key] = value
        if kind == LOADER and isinstance(inputs.get("chain"), list):
            owner, slot = inputs["chain"]
            if slot == 8 and graph.get(owner, {}).get("class_type") in (LIST, BASE[LIST]):
                # The row itself supplies both values; the former film graph also
                # carried these exact outputs separately to validate the same row.
                inputs.setdefault("seconds", [owner, 3])
                inputs.setdefault("song_start", [owner, 4])
        result[uid] = {**node, "class_type": BASE.get(kind, kind), "inputs": inputs}
    return result
