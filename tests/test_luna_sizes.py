"""luna_sizes.py: the MiniMax H3 video sizes, the fitting rule, the JavaScript twin and the copy check.

Identical in Luna-Media-Tools and Luna-MinimaxH3 (`tests/test_luna_sizes.py`), like `luna_sizes.py` and
`web/luna_sizes.mjs`. The copy check reads the sibling pack from env LUNA_PACKS_DIR (default D:\\Claude) and skips it when
it is not there.
"""

import ast
import filecmp
import json
import os
import shutil
import subprocess
import sys
import unittest

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PACK)
import luna_sizes as ls  # noqa: E402

PACKS_DIR = os.environ.get("LUNA_PACKS_DIR", r"D:\Claude")
PACKS = ("Luna-Media-Tools", "Luna-MinimaxH3")
SHARED = ("luna_sizes.py", os.path.join("web", "luna_sizes.mjs"), os.path.join("tests", "test_luna_sizes.py"))

WIDE = "16:9 2 MP (1920x1088)"
TALL = "9:16 2 MP (1088x1920)"

# The approved table (plans/2026-12-28-h3-size-preset-design.md), written out: ratio, 2 MP, H3 default.
TABLE = (
    ("16:9", (1920, 1088), (1344, 768)), ("9:16", (1088, 1920), (768, 1344)), ("21:9", (2240, 960), (1536, 672)),
    ("4:3", (1664, 1248), (1024, 768)), ("3:4", (1248, 1664), (768, 1024)), ("1:1", (1440, 1440), (768, 768)),
    ("4:5", (1280, 1600), (768, 960)), ("2:3", (1152, 1728), (768, 1152)), ("3:2", (1728, 1152), (1152, 768)),
)

# (picture, name, upscale) -> what goes out
FITS = (
    ((3840, 2176), WIDE, False, (1920, 1088)),
    ((4096, 2304), WIDE, False, (1920, 1088)),
    ((1920, 1088), WIDE, False, (1920, 1088)),
    ((1920, 1080), WIDE, False, (1920, 1088)),     # 8 px short is rounding, not an upscale
    ((1889, 1088), WIDE, False, (1920, 1088)),
    ((1888, 1088), WIDE, False, (1860, 1054)),     # a whole grid step short is a smaller picture
    ((1600, 900), WIDE, False, (1560, 884)),
    ((1000, 1000), WIDE, False, (990, 561)),
    ((20, 20), WIDE, False, (20, 20)),
    ((20, 20), WIDE, True, (1920, 1088)),
    ((3840, 2176), TALL, False, (1088, 1920)),
)


# A card's settings on a picture -> what goes out: Luna-ImageResolution's own answer for the same ratio, MP or side, and snap.
SYNC = (
    ((3840, 2176), {"ratio": "16:9", "mode": "longest_side", "longest_side": 1920, "snap": 32}, (1920, 1088)),
    ((3840, 2176), {"ratio": "16:9", "mode": "max_mp", "max_mp": 2.0, "snap": 32}, (1920, 1088)),
    ((3840, 2176), {"ratio": "9:16", "mode": "longest_side", "longest_side": 1920, "snap": 32}, (1088, 1920)),
    ((3840, 2176), {"mode": "longest_side", "longest_side": 1344, "snap": 32}, (1344, 768)),
    ((3840, 2176), {"ratio": "16:9", "mode": "longest_side", "longest_side": 1920}, (1920, 1080)),
    ((3840, 2176), {"ratio": "4:5", "mode": "longest_side", "longest_side": 1350}, (1080, 1350)),
    ((1920, 1080), {"ratio": "16:9", "mode": "longest_side", "longest_side": 1920, "snap": 32}, (1920, 1088)),
    ((1280, 720), {"snap": 32}, (1280, 704)),       # 22.5 steps go to the even one, as on Luna-ImageResolution
    ((1000, 700), {"snap": 64}, (1024, 704)),
    ((3000, 2000), {"mode": "scale_factor", "scale_factor": 0.5, "snap": 16}, (1504, 992)),
    ((3840, 2176), {}, (3840, 2176)),
    # Upscale off: a smaller picture stays at its own size (then the grid); on: it goes to the size asked for.
    ((1000, 500), {"mode": "longest_side", "longest_side": 2000}, (1000, 500)),
    ((1000, 500), {"mode": "longest_side", "longest_side": 2000, "allow_upscale": True}, (2000, 1000)),
    ((1000, 500), {"mode": "max_mp", "max_mp": 4.0, "snap": 32}, (992, 512)),
    ((32, 24), {"snap": 64}, (32, 24)),             # a grid wider than the picture is left out with Upscale off
    ((1920, 1080), {"mode": "max_mp", "max_mp": 0}, (1920, 1080)),
    ((1600, 900), {"ratio": "broken", "snap": 32}, (1600, 896)),
)


class ListTests(unittest.TestCase):
    def test_the_list(self):
        want = [(f"{r} 2 MP ({w}x{h})", (w, h)) for r, (w, h), _ in TABLE]
        want += [(f"{r} H3 default ({w}x{h})", (w, h)) for r, _, (w, h) in TABLE]
        self.assertEqual(list(ls.H3_VIDEO.items()), want)
        self.assertEqual(next(iter(ls.H3_VIDEO)), WIDE)

    def test_every_side_is_on_h3s_grid(self):
        for name, (w, h) in ls.H3_VIDEO.items():
            self.assertEqual((w % 32, h % 32), (0, 0), name)
            self.assertTrue(name.isascii(), name)

    def test_size_of(self):
        self.assertEqual(ls.size_of(TALL), (1088, 1920))
        with self.assertRaisesRegex(ValueError, "nonsense"):
            ls.size_of("nonsense")


class ModeTests(unittest.TestCase):
    def test_a_preset_mode_gives_its_name(self):
        self.assertEqual(ls.preset_of("h3:" + WIDE), WIDE)

    def test_every_other_mode_is_no_preset(self):
        for mode in ("off", "max_mp", "longest_side", "scale_factor", "", None):
            self.assertEqual(ls.preset_of(mode), "", mode)

    def test_an_unknown_name_raises_and_is_named(self):
        with self.assertRaisesRegex(ValueError, "nonsense"):
            ls.preset_of("h3:nonsense")


class FitTests(unittest.TestCase):
    def test_fit(self):
        for (w, h), name, upscale, want in FITS:
            self.assertEqual(ls.fit(w, h, name, upscale), want, (w, h, name, upscale))

    def test_nearest_shape_in_the_same_column(self):
        default = "1:1 H3 default (768x768)"
        for size, name, want in (((3840, 2176), TALL, WIDE), ((2176, 3840), WIDE, TALL),
                                 ((1000, 1000), WIDE, "1:1 2 MP (1440x1440)"),
                                 ((3840, 2176), default, "16:9 H3 default (1344x768)"),
                                 ((2176, 3840), default, "9:16 H3 default (768x1344)")):
            self.assertEqual(ls.nearest(*size, name), want, (size, name))


class SyncTests(unittest.TestCase):
    def test_a_card_gives_the_resolution_nodes_size(self):
        for (w, h), st, want in SYNC:
            self.assertEqual(ls.card_size(w, h, st), want, (w, h, st))

    def test_ratio_mp_and_snap_from_a_big_picture_are_by_area(self):
        for ratio, value in (("16:9", 16 / 9), ("4:5", 4 / 5), ("1:1", 1.0), ("21:9", 21 / 9), ("2:3", 2 / 3)):
            for mp in (0.5, 1.0, 1.5, 2.0):
                for step in (8, 16, 32, 64):
                    st = {"ratio": ratio, "mode": "max_mp", "max_mp": mp, "snap": step}
                    self.assertEqual(ls.card_size(6000, 6000, st), ls.by_area(value, mp, step), st)


class TwinTests(unittest.TestCase):
    def test_the_javascript_twin_gives_the_same(self):
        if not shutil.which("node"):
            self.skipTest("node not on PATH")
        url = "file:///" + os.path.join(PACK, "web", "luna_sizes.mjs").replace("\\", "/")
        script = ("const k = await import(process.argv[1]); const { readFileSync } = await import('node:fs'); const c = JSON.parse(readFileSync(0, 'utf8'));"
                  "console.log(JSON.stringify({mode: k.MODE, list: k.H3_VIDEO,"
                  " fits: c.fits.map(([s, n, u]) => k.fit(s[0], s[1], n, u)), sizes: c.names.map(k.sizeOf),"
                  " modes: c.modes.map(k.presetOf), sync: c.sync.map(([s, st]) => k.cardSize(s[0], s[1], st)), unknown: k.fit(100, 100, 'nonsense', false)}));")
        modes = ["h3:" + WIDE, "off", "max_mp", "", None]
        many = [((w, h), {"ratio": r, "mode": m, "max_mp": 1.3, "longest_side": 1350, "scale_factor": 0.37, "snap": s,
                          "allow_upscale": up}) for w, h in ((3840, 2176), (833, 1217), (1281, 719))
                for r in ("", "1:1", "16:9", "4:5", "21:9") for m in ("off", "max_mp", "longest_side", "scale_factor")
                for s in (0, 8, 16, 32, 64) for up in (False, True)]
        sync = [c[:2] for c in SYNC] + many
        cases = {"fits": [f[:3] for f in FITS], "names": list(ls.H3_VIDEO), "modes": modes, "sync": sync}
        out = subprocess.run(["node", "--input-type=module", "-e", script, url], input=json.dumps(cases),
                             capture_output=True, text=True, check=True).stdout
        js = json.loads(out)
        self.assertEqual(js["mode"], ls.MODE)
        self.assertEqual(js["list"], [[n, w, h] for n, (w, h) in ls.H3_VIDEO.items()])
        self.assertEqual([tuple(x) for x in js["fits"]], [f[3] for f in FITS])
        self.assertEqual([tuple(x) for x in js["sizes"]], list(ls.H3_VIDEO.values()))
        self.assertEqual(js["modes"], [ls.preset_of(m) for m in modes])
        self.assertEqual([tuple(x) for x in js["sync"]], [ls.card_size(*size, st) for size, st in sync])
        self.assertEqual(js["unknown"], [0, 0])      # a panel shows 0x0, it never throws


class CopyTests(unittest.TestCase):
    def test_module_imports_only_the_standard_library(self):
        with open(os.path.join(PACK, "luna_sizes.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        self.assertLessEqual(names, {"__future__", "math"})

    def test_copies_are_identical_in_every_pack(self):
        checked = 0
        for pack in PACKS:
            other = os.path.join(PACKS_DIR, pack)
            if not os.path.isdir(other) or os.path.normcase(os.path.abspath(other)) == os.path.normcase(PACK):
                continue
            for rel in SHARED:
                self.assertTrue(filecmp.cmp(os.path.join(PACK, rel), os.path.join(other, rel), shallow=False), rel)
            checked += 1
        if not checked:
            self.skipTest("no sibling pack here")


if __name__ == "__main__":
    unittest.main()
