"""The sizes the Luna nodes share: one calculation from ratio, megapixels or longest side, and snap, and the 18 named MiniMax
H3 video sizes.

- One file, hand-copied and identical in Luna-Media-Tools and Luna-MinimaxH3, with its JavaScript twin
  `web/luna_sizes.mjs`. Each pack's `tests/test_luna_sizes.py` compares the copies and the twin. Pure Python.
- Luna-ImageResolution makes a picture at a named size; Luna-ImageLoader and Luna-H3-AssetLoader bring a loaded one to it;
  Luna-H3-Canvas offers every one of them. So a picture made for a video has the video's exact shape: H3 stretches a first
  frame of any other shape.
- "H3 default" is the canvas H3 itself picks for the ratio (`h3_canvas.h3_canvas`). "2 MP" is the size near 2 x 1024 x 1024
  pixels with the exact ratio and both sides on H3's /32 grid. At 16:9 there is none near 2 MP, so it is 1920x1088.
- The names are saved in workflows: ASCII, and never renamed.
- `snap`, `by_area`, `by_longest`: Luna-ImageResolution makes its sizes with them, and `card_size` a loader card's, so the same
  ratio, MP and snap give the same size on both (the user, 2026-12-28).
"""

from __future__ import annotations

import math

MP = 1024 * 1024    # 1 MP, as core ResolutionSelector and MOSS-Image count it
GRID = 32           # H3 video's own grid

CATEGORY = "MiniMax H3 Video"
# A loader card stores the preset in its existing `mode` setting: MODE + the name. Not in a setting of its own: a film take's
# fingerprint (Luna-MinimaxH3 `shotlist_revision.py`) holds every resize setting, so one more marks finished takes changed.
MODE = "h3:"

_TIERS = ("2 MP", "H3 default")
_ROWS = (  # ratio, 2 MP, H3 default
    ("16:9", (1920, 1088), (1344, 768)),
    ("9:16", (1088, 1920), (768, 1344)),
    ("21:9", (2240, 960), (1536, 672)),
    ("4:3", (1664, 1248), (1024, 768)),
    ("3:4", (1248, 1664), (768, 1024)),
    ("1:1", (1440, 1440), (768, 768)),
    ("4:5", (1280, 1600), (768, 960)),
    ("2:3", (1152, 1728), (768, 1152)),
    ("3:2", (1728, 1152), (1152, 768)),
)

# Name -> (width, height): the nine 2 MP sizes, then the nine H3 defaults. The first is every node's default.
H3_VIDEO = {f"{row[0]} {tier} ({row[i][0]}x{row[i][1]})": row[i] for i, tier in enumerate(_TIERS, 1) for row in _ROWS}


def size_of(name: str) -> tuple[int, int]:
    """The size of a name on the list. Any other name raises: a wrong size would go unseen."""
    if name not in H3_VIDEO:
        raise ValueError(f"{ascii(name)} is not a MiniMax H3 video size; one of: {', '.join(H3_VIDEO)}")
    return H3_VIDEO[name]


def preset_of(mode) -> str:
    """A card's `mode` -> the name it holds, or "" for every other mode."""
    if not isinstance(mode, str) or not mode.startswith(MODE):
        return ""
    name = mode[len(MODE):]
    size_of(name)
    return name


def fit(w: int, h: int, name: str, upscale: bool = False) -> tuple[int, int]:
    """The size a picture of w x h goes out at. The listed size when the picture covers it to within one grid step (1920x1080
    is 8 px short of 1920x1088: rounding, not an upscale), or with `upscale`; else the largest size of exactly that shape
    inside the picture. A picture smaller than one step of the shape stays as it is."""
    tw, th = size_of(name)
    if upscale or (w > tw - GRID and h > th - GRID):
        return tw, th
    g = math.gcd(tw, th)
    a, b = tw // g, th // g
    k = min(w // a, h // b)
    return (a * k, b * k) if k else (w, h)


def nearest(w: int, h: int, name: str) -> str:
    """The name whose shape is nearest to w x h, in the same column (2 MP or H3 default) as `name`."""
    size_of(name)
    names = list(H3_VIDEO)
    start = names.index(name) // len(_ROWS) * len(_ROWS)
    shape = math.log(w / h)
    return min(names[start:start + len(_ROWS)], key=lambda n: abs(math.log(H3_VIDEO[n][0] / H3_VIDEO[n][1]) - shape))


# --- ratio, megapixels or longest side, and snap -----------------------------------------------------

def snap(v: float, step: int) -> int:
    """The nearest multiple of step, at least one step."""
    return max(step, int(round(v / step)) * step)


def by_area(ratio: float, mp: float, step: int) -> tuple[int, int]:
    area = mp * MP
    return snap(math.sqrt(area * ratio), step), snap(math.sqrt(area / ratio), step)


def by_longest(ratio: float, longest: float, step: int) -> tuple[int, int]:
    w, h = (longest, longest / ratio) if ratio >= 1 else (longest * ratio, longest)
    return snap(w, step), snap(h, step)


def ratio_of(text) -> float:
    """"16:9" -> 1.777...; "" or anything that is no ratio -> 0.0."""
    try:
        a, b = (float(x) for x in str(text or "").strip().split(":", 1))
        ratio = a / b
    except (ValueError, ZeroDivisionError):
        return 0.0
    return ratio if 0 < ratio < math.inf else 0.0


def card_size(w: int, h: int, st: dict) -> tuple[int, int]:
    """The size a loader card's settings give a picture of w x h: what Luna-ImageResolution gives for the same ratio (the
    picture's own when none is chosen), megapixels or longest side, and snap. With Upscale off a picture that is too small for
    the size asked for keeps its own, but for the rounding to the grid; a grid wider than the picture is then left out."""
    ratio = ratio_of(st.get("ratio")) or w / h
    fw = min(float(w), h * ratio)        # the largest frame of the ratio inside the picture
    fh = fw / ratio
    mode, up = st.get("mode"), bool(st.get("allow_upscale"))
    mp, longest = float(st.get("max_mp") or 0), float(st.get("longest_side") or 0)
    step = int(st.get("snap") or 0) or 1
    if mode == "max_mp" and mp > 0 and (up or mp * MP <= fw * fh):
        small = min(math.sqrt(mp * MP * ratio), math.sqrt(mp * MP / ratio)) < step
        return by_area(ratio, mp, 1 if small and not up else step)
    if mode == "longest_side" and longest > 0 and (up or longest <= max(fw, fh)):
        small = min(longest, longest * ratio, longest / ratio) < step
        return by_longest(ratio, longest, 1 if small and not up else step)
    scale = float(st.get("scale_factor") or 1) if mode == "scale_factor" else 1.0
    if not up:
        scale = min(1.0, scale)
        if min(fw * scale, fh * scale) < step:
            step = 1
    return snap(fw * scale, step), snap(fh * scale, step)
