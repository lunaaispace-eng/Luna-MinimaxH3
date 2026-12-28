"""Asset Loader / Refs Out / Reference Loader / Canvas wiring (plans/asset-loader-connect.md):
the loader's new outputs, no continuation, an empty loader that runs, the canvas size passed on,
refs["song"] and refs["items"], and Refs Out's switches, rebuilt brief and `audio` output; Build 2
(SPEC § 1, § 2): one frame count and shot rate per run, the overlap row, the vocal stem, the refs contract and
Refs Out's `refs` output; and a film library with one scene's selection from it (tests/scene_rows.json).

    E:\\ComfyUI-Easy-Install\\python_embeded\\python.exe -m unittest discover -s tests -v
Loads the whole pack through ComfyUI's modules, like test_registration.py.
"""

import copy
import json
import os
import re
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_registration  # noqa: E402

PACKNAME = "Luna_MinimaxH3_under_test"


def _module(name):
    if f"{PACKNAME}.{name}" not in sys.modules:
        test_registration.load_pack()
    return sys.modules[f"{PACKNAME}.{name}"]


AL = _module("asset_loader")
RO = _module("h3_refs_out")
RL = _module("h3_reference_loader")
Loader = AL.LunaAssetLoader
RefsOut = RO.LunaH3RefsOut

IMAGE_NAMES = tuple(f"image_{i}" for i in range(1, 10))
SONG = {"waveform": torch.zeros(1, 2, 100), "sample_rate": 48000}
# Luna-H3-RefsOut's output slots: 0-17 the H3 sockets, then asset_brief, audio, refs, song_lock.
BRIEF, AUDIO, REFS, SONG_LOCK = 18, 19, 20, 21


def fake_load(path, st=None):
    w, h = {"a.png": (640, 480), "b.png": (480, 640)}.get(path, (320, 320))
    return torch.zeros(1, h, w, 3), (w, h), None


def clip_stub(sound):
    return [{"batch": torch.zeros(5, 8, 8, 3), "sound": sound, "info": {"name": "c.mp4", "fps": 24.0},
             "line": "c.mp4 from 0:00.00, 5 frames (0.21 s) at 24 fps, 8x8"}]


def probe_stub(clips):
    return [{"video": True, "fps": 24.0, "width": 8, "height": 8, "duration": 10.0, "audio": True} for _ in clips]


class LoaderOutputTests(unittest.TestCase):
    def test_return_names_and_types(self):
        self.assertEqual(Loader.RETURN_NAMES[:10], ("images", "width", "height", "asset_brief", "audio", "refs",
                                                    "timeline", "video", "frames", "overlap"))
        self.assertEqual(Loader.RETURN_NAMES[10:19], IMAGE_NAMES)   # all nine, always
        self.assertEqual(Loader.RETURN_NAMES[19:], ("fps", "vocals", "start_picture", "end_picture"))   # appended after image_9
        self.assertEqual(Loader.RETURN_TYPES[7:10], ("IMAGE", "INT", "INT"))
        self.assertEqual(len(Loader.RETURN_TYPES), len(Loader.RETURN_NAMES))
        self.assertEqual(len(Loader.OUTPUT_TOOLTIPS), len(Loader.RETURN_NAMES))
        self.assertIn("Luna-LLMPrompt", Loader.OUTPUT_TOOLTIPS[7])
        self.assertIn("Luna-LLMPrompt", Loader.OUTPUT_TOOLTIPS[8])

    def test_resize_settings_are_the_ten_a_take_stores(self):
        # shotlist_revision._library writes every one of these into the fingerprint of a take with a resized picture, so an
        # eleventh marks all those finished takes as changed. The H3 video size is a value of "mode" for that reason.
        self.assertEqual(set(AL._DEFAULT_ITEM), {"mode", "max_mp", "longest_side", "scale_factor", "ratio", "ratio_action",
                                                 "crop_anchor", "pad_color", "snap", "allow_upscale"})

    def test_only_a_card_changed_since_carries_the_sync_mark(self):
        old = {"mode": "max_mp", "max_mp": 2.2, "ratio": "16:9", "snap": 64, "allow_upscale": True}
        self.assertEqual(set(AL._parse_state(json.dumps({"all": old}), 1)[0]), set(AL._DEFAULT_ITEM))
        both = AL._parse_state(json.dumps({"items": [old, {**old, "sync": True}, {**old, "sync": False}]}), 3)
        self.assertEqual([st.get("sync") for st in both], [None, True, None])
        # A card tried and set back to Off is an untouched card again, for a take too.
        self.assertEqual(AL._parse_state(json.dumps({"items": [{"mode": "off", "sync": True}]}), 1)[0], AL._DEFAULT_ITEM)

    def test_h3_video_size_survives_the_saved_state(self):
        mode = "h3:16:9 2 MP (1920x1088)"
        self.assertEqual(AL._parse_state(json.dumps({"items": [{"mode": mode}]}), 1)[0]["mode"], mode)

    def test_no_continuation_left(self):
        self.assertFalse(hasattr(Loader, "_continuation"))
        self.assertFalse(hasattr(AL, "_output_newest"))
        self.assertNotIn("previous_frames", Loader.INPUT_TYPES()["optional"])

    def test_old_media_state_with_a_continuation_key_is_read_and_ignored(self):
        media = AL._parse_media('{"continuation": {"on": true, "from": "folder"}, "shot": {"frames": 39}}')
        self.assertNotIn("continuation", media)
        self.assertEqual(media["shot_frames"], 39)
        self.assertIsNotNone(Loader.IS_CHANGED("", 2, media_state='{"continuation": {"on": true}}'))

    def test_empty_loader_runs(self):
        out = Loader().load("", 2)["result"]
        self.assertEqual(len(out), len(Loader.RETURN_NAMES))
        self.assertIsNone(out[0])                    # images
        self.assertEqual(out[1:3], (0, 0))
        self.assertEqual(out[3], "Nothing loaded.")
        self.assertIsNone(out[4])                    # audio
        self.assertEqual(out[5]["images"], [])
        self.assertIsNone(out[7])                    # video
        self.assertEqual(out[8], 124)                # frames: the card default
        self.assertEqual(out[9], 22)                 # overlap: the node's setting, 22 by default, song or none
        self.assertTrue(all(x is None for x in out[10:19]))       # image_1..9
        self.assertEqual(out[19], 24.0)                             # fps: the shot's rate, no clip
        self.assertIsNone(out[20])                                  # vocals

    def test_empty_loader_hands_on_the_canvas_and_the_seconds(self):
        out = Loader().load("", 2, seconds=5.0, width=832, height=480)["result"]
        self.assertEqual((out[1], out[2], out[8]), (832, 480, 124))

    def test_frames_is_on_the_h3_grid(self):
        # One count: seconds x 24 in whole frames, rounded UP onto 17k+5 (luna_units.frames_for), because it feeds
        # H3's length. The canvas's seconds (frames / 24) is already on it.
        with patch.object(AL, "_load", fake_load):
            self.assertEqual(Loader().load("a.png", 1)["result"][8], 124)
            self.assertEqual(Loader().load("a.png", 1, seconds=243 / 24)["result"][8], 243)
            self.assertEqual(Loader().load("a.png", 1, seconds=5.0)["result"][8], 124)

    def test_width_height_picture_1_unless_the_canvas_is_wired(self):
        with patch.object(AL, "_load", fake_load):
            r = Loader().load("a.png\nb.png", 2)["result"]
            self.assertEqual(r[1:3], (640, 480))
            r = Loader().load("a.png\nb.png", 2, width=1344, height=768)["result"]
            self.assertEqual(r[1:3], (1344, 768))
            r = Loader().load("a.png\nb.png", 2, width=1344)["result"]       # only one wired: not the canvas
            self.assertEqual(r[1:3], (640, 480))
            r = Loader().load("a.png\nb.png", 2, width=0, height=0)["result"]
            self.assertEqual(r[1:3], (640, 480))

    def test_video_is_clip_1_whatever_its_role(self):
        media = '{"video": [{"file": "c.mp4", "role": "guide"}]}'
        with patch.object(AL, "_load", fake_load), patch.object(Loader, "_clips", staticmethod(
                lambda *a, **k: clip_stub(None))), patch.object(Loader, "_probe", staticmethod(probe_stub)):
            r = Loader().load("a.png", 1, media_state=media)["result"]
        self.assertEqual(tuple(r[7].shape), (5, 8, 8, 3))

    def test_no_clip_means_no_video(self):
        with patch.object(AL, "_load", fake_load):
            self.assertIsNone(Loader().load("a.png", 1)["result"][7])

    def test_refs_carry_song_and_items(self):
        media = '{"audio": [{"file": "s.mp3"}], "video": [{"file": "c.mp4", "role": "ref"}]}'
        song_line = "Song: s.mp3 0:00.00-0:00.02 (0.02 s)."
        with patch.object(AL, "_load", fake_load), \
                patch.object(Loader, "_clips", staticmethod(lambda *a, **k: clip_stub(SONG))), \
                patch.object(Loader, "_probe", staticmethod(probe_stub)), \
                patch.object(Loader, "_song", staticmethod(lambda *a, **k: (SONG, {"name": "s.mp3", "start": 0.0, "seconds": 0.02}, song_line))), \
                patch.object(Loader, "_sounds", staticmethod(lambda *a, **k: {})):
            r = Loader().load("a.png\nb.png", 2, media_state=media)["result"]
        refs = r[5]
        self.assertIs(refs["song"], SONG)
        items = refs["items"]
        self.assertEqual(len(items["images"]), 2)
        self.assertNotIn("<Picture", items["images"][0])             # no tags
        self.assertEqual(len(items["videos"]), 1)
        self.assertNotIn("<Video", items["videos"][0])
        self.assertEqual(items["video_audios"], [True])
        self.assertEqual(items["audios"], [])
        self.assertEqual(items["song"], song_line)
        self.assertIn("different aspect ratios", items["picture_warning"])
        self.assertFalse(any("different aspect ratios" in x for x in items["extra"]))
        self.assertNotIn("different aspect ratios", RO.build_brief(refs, pictures=False))   # goes with the pictures
        self.assertIn("different aspect ratios", RO.build_brief(refs))
        self.assertIn("<Picture 1>", refs["brief"])                    # brief as before
        self.assertIn("<Video 1>", refs["brief"])

    def test_pictures_only_has_no_song(self):
        with patch.object(AL, "_load", fake_load):
            refs = Loader().load("a.png", 1)["result"][5]
        self.assertIsNone(refs["song"])
        self.assertEqual(refs["items"]["song"], "")
        self.assertEqual(refs["items"]["video_audios"], [])


def refs_with(pictures=2, clip_sounds=(True,), sounds=2, song=True):
    return {
        "images": [f"img{i}" for i in range(pictures)],
        "videos": [f"vid{k}" for k in range(len(clip_sounds))],
        "video_audios": [f"snd{k}" if on else None for k, on in enumerate(clip_sounds)],
        "audios": [f"aud{j}" for j in range(sounds)],
        "brief": "THE LOADER BRIEF",
        "song": SONG if song else None,
        "items": {"images": [f"pic desc {i}" for i in range(pictures)],
                  "videos": [f"vid desc {k}" for k in range(len(clip_sounds))],
                  "video_audios": list(clip_sounds),
                  "audios": [f"aud desc {j}" for j in range(sounds)],
                  "song": "Song: x." if song else "",
                  "extra": ["On the shot (124 frames, 5.17 s): frame 0: card 1."]},
    }


class RefsOutTests(unittest.TestCase):
    def test_outputs_and_inputs(self):
        self.assertEqual(RefsOut.RETURN_NAMES[BRIEF:], ("asset_brief", "audio", "refs", "song_lock"))   # song_lock last
        self.assertEqual(RefsOut.RETURN_TYPES[BRIEF:], ("STRING", "AUDIO", "LUNA_H3_REFS", "AUDIO"))
        self.assertEqual(len(RefsOut.RETURN_NAMES), 9 + 3 + 3 + 3 + 4)
        self.assertEqual(len(RefsOut.OUTPUT_TOOLTIPS), len(RefsOut.RETURN_NAMES))
        req = RefsOut.INPUT_TYPES()["required"]
        self.assertEqual(list(req), ["refs", "pictures", "clips", "clip_sound", "sounds", "song"])
        for k in ("pictures", "clips", "clip_sound", "sounds", "song"):
            self.assertEqual(req[k][0], "BOOLEAN")
            self.assertIs(req[k][1]["default"], True)
            self.assertTrue(req[k][1]["tooltip"])
        opt = RefsOut.INPUT_TYPES()["optional"]          # a call from before it still validates; the last widget
        self.assertEqual((list(opt), opt["vocals"][0], opt["vocals"][1]["default"]), (["vocals"], "BOOLEAN", False))

    def test_all_on_delivers_everything(self):
        out = RefsOut().unpack(refs_with())
        self.assertEqual(out[0], "img0")
        self.assertIsNone(out[2])
        self.assertEqual(out[9], "vid0")
        self.assertEqual(out[12], "snd0")
        self.assertEqual(out[15], "aud0")
        self.assertIs(out[AUDIO], SONG)

    def test_each_switch_silences_its_sockets(self):
        n = RefsOut()
        out = n.unpack(refs_with(), pictures=False)
        self.assertTrue(all(x is None for x in out[0:9]))
        self.assertEqual(out[9], "vid0")
        out = n.unpack(refs_with(), clips=False)
        self.assertTrue(all(x is None for x in out[9:15]))     # clip sound goes with its clip
        self.assertEqual(out[15], "aud0")
        out = n.unpack(refs_with(), clip_sound=False)
        self.assertEqual(out[9], "vid0")
        self.assertTrue(all(x is None for x in out[12:15]))
        out = n.unpack(refs_with(), sounds=False)
        self.assertTrue(all(x is None for x in out[15:18]))
        out = n.unpack(refs_with(), song=False)
        self.assertIsNone(out[AUDIO])

    def test_brief_numbering_all_on(self):
        brief = RefsOut().unpack(refs_with())[BRIEF]
        order = [brief.index(t) for t in ("<Picture 1>", "<Picture 2>", "<Audio 1> = the soundtrack of <Video 1>",
                                           "<Video 1> =", "<Audio 2> = aud desc 0", "<Audio 3> = aud desc 1",
                                           "Song: x.", "On the shot")]
        self.assertEqual(order, sorted(order))
        self.assertNotIn("THE LOADER BRIEF", brief)

    def test_clip_sound_off_recounts_the_standalone_sounds(self):
        brief = RefsOut().unpack(refs_with(), clip_sound=False)[BRIEF]
        self.assertNotIn("soundtrack", brief)
        self.assertIn("<Audio 1> = aud desc 0", brief)
        self.assertIn("<Audio 2> = aud desc 1", brief)

    def test_two_clips_one_silent(self):
        brief = RefsOut().unpack(refs_with(clip_sounds=(False, True), sounds=1))[BRIEF]
        self.assertNotIn("soundtrack of <Video 1>", brief)
        self.assertLess(brief.index("<Audio 1> = the soundtrack of <Video 2>"), brief.index("<Video 2> ="))
        self.assertIn("<Audio 2> = aud desc 0", brief)

    def test_switched_off_categories_leave_the_brief(self):
        n = RefsOut()
        self.assertNotIn("<Picture", n.unpack(refs_with(), pictures=False)[BRIEF])
        b = n.unpack(refs_with(), clips=False)[BRIEF]
        self.assertNotIn("<Video", b)
        self.assertNotIn("soundtrack", b)
        self.assertIn("<Audio 1> = aud desc 0", b)
        self.assertNotIn("Song:", n.unpack(refs_with(), song=False)[BRIEF])
        self.assertNotIn("<Audio", n.unpack(refs_with(), sounds=False, clip_sound=False)[BRIEF])

    def test_sounds_without_picture_or_clip_warn(self):
        warn = "MiniMax H3 does not accept reference sounds without a reference picture or clip"
        b = RefsOut().unpack(refs_with(), pictures=False, clips=False)[BRIEF]
        self.assertIn(warn, b)
        self.assertNotIn(warn, RefsOut().unpack(refs_with())[BRIEF])
        self.assertNotIn(warn, RefsOut().unpack(refs_with(), pictures=False, clips=False, sounds=False)[BRIEF])

    def test_old_refs_without_items(self):
        old = {"images": ["i"], "videos": ["v"], "video_audios": ["a"], "audios": ["x"], "brief": "OLD BRIEF"}
        out = RefsOut().unpack(old)
        self.assertEqual(out[BRIEF], "OLD BRIEF")
        self.assertIsNone(out[AUDIO])                       # no song in old refs
        b = RefsOut().unpack(old, clip_sound=False)[BRIEF]
        self.assertNotEqual(b, "OLD BRIEF")
        self.assertIn("<Audio 1>.", b)                   # the standalone sound counts from 1
        self.assertNotIn("soundtrack", b)

    def test_not_a_dict(self):
        out = RefsOut().unpack(None)
        self.assertEqual(len(out), len(RefsOut.RETURN_NAMES))


LN = _module("luna_naming")

# Acceptance case A: picture cards [key, ref, ref]; clip V1 a reference with its sound kept; sound card 1 the
# song, locked; sound card 2 a reference sound.
CASE_A = json.dumps({"pictures": [{"role": "key", "at": 0}, {}, {}],
                     "video": [{"file": "c.mp4", "role": "ref"}],
                     "audio": [{"file": "s.mp3", "role": "lock"}, {"file": "b.wav", "role": "ref"}]})
SONG_LINE = "Song: s.mp3 0:00.00-0:00.02 (0.02 s)."
SOUND_LINE = "b.wav 0:00.00-0:01.00 (1.00 s)"
NAMES_A = ("@ names: @image1 = not sent; @image2 = <Picture 1>; @image3 = <Picture 2>; @video1 = <Video 1>; "
           "@audio1 = not sent; @audio2 = <Audio 2>.")


def load_case(media=CASE_A, paths="a.png\nb.png\nc.png"):
    with patch.object(AL, "_load", fake_load), \
            patch.object(Loader, "_clips", staticmethod(lambda *a, **k: clip_stub(SONG))), \
            patch.object(Loader, "_probe", staticmethod(probe_stub)), \
            patch.object(Loader, "_song", staticmethod(lambda *a, **k: (SONG, {"name": "s.mp3", "start": 0.0, "seconds": 0.02}, SONG_LINE))), \
            patch.object(Loader, "_sounds", staticmethod(lambda cards, *a: {1: (SONG, SOUND_LINE)})):
        return Loader().load(paths, len(paths.split("\n")), media_state=media)["result"]


class NamingTests(unittest.TestCase):
    """The @ names (SPEC § 2, Naming): refs["naming"], the loader's names line, Refs Out's recounted one."""

    def test_a_map(self):
        refs = load_case()[5]
        self.assertEqual(refs["naming"]["row"], "minimax")
        self.assertEqual(refs["naming"]["map"], {"@image1": None, "@image2": ("image", 1), "@image3": ("image", 2),
                                                 "@video1": ("video", 1), "@audio1": None, "@audio2": ("audio", 2)})
        # The lists say exactly what refs carries: two pictures, one clip with its sound, one standalone sound.
        self.assertEqual((len(refs["images"]), len(refs["videos"]), len(refs["audios"])), (2, 1, 1))
        self.assertIsNotNone(refs["video_audios"][0])

    def test_a_map_agrees_with_the_brief_tags(self):
        out = load_case()
        refs, brief = out[5], out[3]
        for key, entry in refs["naming"]["map"].items():
            if entry is not None:
                self.assertIn(f"{LN.tag('minimax', *entry)} = ", brief, key)
        self.assertIn("<Picture 1> = 480x640", brief)          # card 2 (b.png) is <Picture 1>
        self.assertIn("<Audio 2> = " + SOUND_LINE, brief)

    def test_a_brief_has_the_names_line_after_the_references(self):
        brief = load_case()[3]
        self.assertIn(NAMES_A, brief)
        self.assertIn("@image2 = <Picture 1>", brief)
        self.assertIn("@audio2 = <Audio 2>", brief)
        at = brief.index(NAMES_A)
        self.assertLess(brief.index("<Audio 2> = " + SOUND_LINE), at)
        self.assertLess(at, brief.index("On the shot"))
        self.assertLess(at, brief.index(SONG_LINE))
        self.assertEqual(load_case()[5]["brief"], brief)
        self.assertNotIn("@", " ".join(load_case()[5]["items"]["extra"]))   # Refs Out writes its own line

    def test_b_refs_out_recounts_the_names(self):
        refs = load_case()[5]
        b_sound = RO.build_brief(refs, clip_sound=False)
        self.assertIn("@audio2 = <Audio 1>", b_sound)
        self.assertIn("<Audio 1> = " + SOUND_LINE, b_sound)      # the inventory says the same
        b_pics = RO.build_brief(refs, pictures=False)
        self.assertIn("@image2 = not sent", b_pics)
        self.assertNotIn("<Picture", b_pics)
        self.assertIn(NAMES_A, RO.build_brief(refs))            # all on: the loader's own line
        # B2: a writer reading the line back gets the switched map.
        self.assertEqual(LN.read_names_line(b_sound)["map"]["@audio2"], ("audio", 1))
        self.assertIsNone(LN.read_names_line(b_pics)["map"]["@image2"])
        self.assertEqual(RefsOut().unpack(refs, clip_sound=False)[BRIEF], b_sound)

    def test_b3_a_qwen_payload_is_written_in_minimax_tags(self):
        refs = {"images": ["i0", "i1"],
                "items": {"images": ["1:1", "16:9"], "videos": [], "video_audios": [], "audios": [], "song": "",
                          "extra": []},
                "naming": LN.make("qwen", ["ref", "edit"])}
        brief = RO.build_brief(refs)
        self.assertIn("Reference images, in order: <Picture 1> = 1:1; <Picture 2> = 16:9.", brief)
        self.assertIn("@ names: @image1 = <Picture 2>; @image2 = <Picture 1>.", brief)

    def test_c_refs_without_naming_give_todays_brief(self):
        refs = load_case()[5]
        old = {k: v for k, v in refs.items() if k != "naming"}
        for switches in ({}, {"pictures": False}, {"clip_sound": False}, {"clips": False}, {"sounds": False},
                         {"song": False}):
            with_names = RO.build_brief(refs, **switches)
            without = RO.build_brief(old, **switches)
            self.assertNotIn("@ names", without)
            self.assertEqual(without, with_names.replace(" " + LN.names_line(
                LN.remake(refs["naming"], **{k: v for k, v in switches.items() if k != "song"}), "minimax"), ""))

    def test_c_old_refs_without_items_keep_their_brief_and_get_the_line(self):
        refs = load_case()[5]
        old = {k: v for k, v in refs.items() if k != "items"}
        self.assertEqual(RO.build_brief(old), refs["brief"])                 # its line is already the minimax one
        b = RO.build_brief(old, clip_sound=False)
        self.assertIn("@audio2 = <Audio 1>", b)
        self.assertEqual(b.count("@ names:"), 1)

    def test_d_nothing_loaded(self):
        refs = Loader().load("", 2)["result"][5]
        naming = refs["naming"]
        self.assertEqual(naming["map"], {})
        self.assertEqual(naming["counts"], {"image": 0, "video": 0, "audio": 0})
        self.assertIs(LN.from_refs(refs), naming)
        self.assertEqual(RO.build_brief(refs), "")
        self.assertEqual(RefsOut().unpack(refs)[BRIEF], "")

    def test_keyframe_only_names_every_card_not_sent(self):
        media = json.dumps({"pictures": [{"role": "key", "at": 0}]})
        out = load_case(media, "a.png")
        self.assertEqual(out[5]["naming"]["map"], {"@image1": None})
        self.assertIn("@ names: @image1 = not sent.", out[3])


class ReferenceLoaderRefsTests(unittest.TestCase):
    INFO = {"seconds": 5.17, "frames": 124, "width": 768, "height": 432, "source_size": (768, 432),
            "source_fps": 24.0, "start": 0.0, "name": "c.mp4"}

    def test_items_and_song(self):
        a = {"seconds": 3.0, "sample_rate": 48000, "channels": 2, "start": 0.0, "short": False,
             "asked": 3.0, "name": "a.wav"}
        items = RL._build_items([(640, 480), (480, 640)], [self.INFO], [None], [a])
        self.assertEqual(len(items["images"]), 2)
        self.assertEqual(items["video_audios"], [False])
        self.assertEqual(len(items["videos"]), 1)
        self.assertEqual(len(items["audios"]), 1)
        self.assertEqual(items["song"], "")
        self.assertIn("different aspect ratios", items["picture_warning"])
        self.assertNotIn("<", "".join(items["images"] + items["videos"] + items["audios"]))

    def test_refs_out_works_on_it(self):
        items = RL._build_items([(640, 480)], [self.INFO], ["snd"], [])
        refs = {"images": ["i"], "videos": ["v"], "video_audios": ["snd"], "audios": [], "song": None,
                "items": items, "brief": "b"}
        out = RefsOut().unpack(refs)
        self.assertIn("<Audio 1> = the soundtrack of <Video 1>.", out[BRIEF])
        self.assertIsNone(out[AUDIO])


class CanvasRegisteredTests(unittest.TestCase):
    def test_frames_replaces_length_in_the_registered_node(self):
        pack = sys.modules[PACKNAME]
        cls = pack.NODE_CLASS_MAPPINGS["Luna-H3-Canvas"]
        self.assertEqual(list(cls.RETURN_NAMES[:3]), ["width", "height", "frames"])
        self.assertEqual(cls.RETURN_TYPES[2], "INT")
        self.assertEqual(len(cls.RETURN_NAMES), 8)
        # V3 gives an id-less output the id "_{slot}_{type}_", so the rename moves no link.
        schema = cls.GET_SCHEMA()
        self.assertEqual(schema.outputs[2].id, "_2_INT_")
        self.assertEqual(schema.inputs[-1].id, "image")
        self.assertTrue(schema.inputs[-1].optional)



class LoaderChainTests(unittest.TestCase):
    """2026-11-03: the song start, the segment and the overlap are set on the Asset Loader's card."""

    CARD = {"file": "song.wav", "start": 0.0, "duration": 5.0, "fill": "silence", "position": "shot",
            "song_start": 87.44, "shot": 2, "overlap": 22, "role": "lock"}

    def window(self, chain, card=None, song_start=None):
        seen = {}

        def fake_window(path, start, want, fill, describe, **k):
            seen["start"], seen["want"] = start, want
            return SONG, {"name": "song.wav", "start": start, "seconds": want, "total": 300.0, "filled": 0.0,
                          "taken": want}

        with patch.object(AL, "_media_file", lambda f: "song.wav"), patch.object(AL, "load_audio_window", fake_window):
            _, info, _ = Loader._song([dict(card or self.CARD)], 124 / 24, None, song_start, chain)
        return seen, info

    def test_clip_moves_the_cards_shot_on(self):
        for clip in (0, 1, 2):
            seen, info = self.window({"clip": clip})
            self.assertEqual(info["shot"], 2 + clip)
            self.assertAlmostEqual(seen["start"], 87.44 + (1 + clip) * (124 - 22) / 24)
            self.assertAlmostEqual(seen["want"], 124 / 24)

    def test_a_free_card_moves_on_from_its_start(self):
        free = dict(self.CARD, position="free", start=12.5, song_start=99.0, shot=7)
        for clip in (0, 1, 2):
            seen, info = self.window({"clip": clip}, card=free)
            self.assertEqual(info["shot"], 1 + clip)
            self.assertAlmostEqual(seen["start"], 12.5 + clip * (124 - 22) / 24)

    def test_a_wired_song_start_places_the_song_of_a_chain(self):
        seen, info = self.window({"clip": 3}, song_start=10.0)
        self.assertEqual(seen["start"], 10.0)
        self.assertTrue(info["start_wired"])

    def test_a_reference_sound_does_not_move(self):
        card = dict(self.CARD, role="ref", position="free", start=4.0)
        seen, _ = self.window({"clip": 5, "clips": 900}, card=card)
        self.assertEqual(seen["start"], 4.0)
        # With the song locked in the chain the card is the song, whatever its role says.
        seen, info = self.window({"clip": 2, "clips": 3, "song_locked": True}, card=card)
        self.assertAlmostEqual(seen["start"], 4.0 + 2 * (124 - 22) / 24)

    def test_a_chain_without_a_song(self):
        self.assertEqual(Loader._song([], 5.0, None, None, {"clip": 2, "clips": 3}), (None, None, ""))

    def test_a_song_too_short_for_the_chain_is_said_at_the_first_clip(self):
        # 300 s of song from 87.44 s, shot 2 first: 50 windows of 4.25 s start inside it, so 49 clips.
        self.window({"clip": 0, "clips": 49, "song_locked": True})
        with self.assertRaisesRegex(RuntimeError, "too short for this chain"):
            self.window({"clip": 0, "clips": 51, "song_locked": True})
        self.window({"clip": 0, "clips": 51, "song_locked": False})   # H3's own sound: the song is not needed

    def test_the_song_may_end_when_h3_makes_the_sound(self):
        def past_the_end(path, start, want, fill, describe, **k):
            raise RuntimeError(describe(20.0))

        chain = {"clip": 9, "clips": 10, "song_locked": False}
        with patch.object(AL, "_media_file", lambda f: "song.wav"), patch.object(AL, "load_audio_window", past_the_end):
            self.assertEqual(Loader._song([dict(self.CARD)], 124 / 24, None, None, chain), (None, None, ""))
            with self.assertRaisesRegex(RuntimeError, "lower clips on Luna-H3-Chain"):
                Loader._song([dict(self.CARD)], 124 / 24, None, None, dict(chain, song_locked=True))

    def test_a_fresh_clip_takes_the_song_from_the_end_of_the_clip_before(self):
        # Clips 1, 2 (carries on), 3 (fresh), 4 (carries on): 124 frames each, 22 shared where a clip carries on.
        for clip, joins, frame in ((0, 0, 0), (1, 1, 102), (2, 1, 226), (3, 2, 328)):
            chain = {"clip": clip, "clips": 4, "joins": joins, "joins_total": 2, "fresh": clip in (0, 2),
                     "song_locked": True}
            _, info = self.window(dict(chain), card=dict(self.CARD, position="free", start=4.0))
            self.assertAlmostEqual(info["start"], 4.0 + frame / 24, places=6)
            self.assertEqual(info["overlap"], 0 if clip in (0, 2) else 22)
        starts = Loader._clip_starts([{"file": "a", "start": 1.0, "position": "shot", "shot": 1}], 124 / 24,
                                     chain={"clip": 3, "joins": 2})
        self.assertAlmostEqual(starts[0], 1.0 + 328 / 24)
        # 300 s of song from 4 s: 57 fresh clips of 5.17 s start inside it, and no more.
        chain = {"clip": 0, "joins": 0, "joins_total": 0, "fresh": True, "song_locked": True}
        card = dict(self.CARD, position="free", start=4.0)
        self.window(dict(chain, clips=58), card=card)
        with self.assertRaisesRegex(RuntimeError, "clip 59 of 59 would start"):
            self.window(dict(chain, clips=59), card=card)

    def test_clips_of_another_length_need_a_song_start(self):
        chain = {"clip": 1, "clips": 2, "frames": 192, "joins": 1, "joins_total": 1, "song_locked": True}
        with self.assertRaisesRegex(RuntimeError, "The shot is 124 frames, every clip of Luna-H3-Chain is 192"):
            self.window(chain)
        self.window(chain, song_start=10.0)
        self.window(dict(chain, frames=124))

    def test_the_start_picture_is_the_card_the_prompt_names(self):
        media = {"pictures": [{}, {"role": "key", "at": 0}], "settings": {"overlap": 39}}
        chain = {"clip": 1, "clips": 3, "picture": 2}
        out = FakeMedia().run(media, "a.png\nb.png", seconds=124 / 24, chain=chain)
        self.assertIs(out["start_picture"], out["image_2"])
        self.assertIn("picture card 2", out["asset_brief"])
        self.assertEqual(len(out["refs"]["images"]), 1, "a keyframe card is the start picture and no reference")
        for other in ({"clip": 1, "clips": 3, "picture": 0}, dict(chain, reuse=True), None):
            self.assertIsNone(FakeMedia().run(media, "a.png\nb.png", seconds=124 / 24, chain=other)["start_picture"])
        with self.assertRaisesRegex(RuntimeError, "name picture 3, but there are 2 picture cards"):
            FakeMedia().run(media, "a.png\nb.png", seconds=124 / 24, chain=dict(chain, picture=3))
        with self.assertRaisesRegex(RuntimeError, "are 0 picture cards"):
            FakeMedia().run({}, "", seconds=124 / 24, chain=chain)
        with self.assertRaisesRegex(RuntimeError, "name picture 4"):   # at clip 1, hours before the clip that needs it
            FakeMedia().run(media, "a.png\nb.png", seconds=124 / 24, chain={"clip": 0, "clips": 9, "picture_max": 4})

    def test_another_failure_is_never_hidden(self):
        def broken(*a, **k):
            raise RuntimeError("cannot decode")

        with patch.object(AL, "_media_file", lambda f: "song.wav"), patch.object(AL, "load_audio_window", broken):
            with self.assertRaisesRegex(RuntimeError, "cannot decode"):
                Loader._song([dict(self.CARD)], 124 / 24, None, None, {"clip": 0, "clips": 1, "song_locked": False})

    def test_a_chain_without_a_song_loads_pictures_and_hands_on_the_overlap(self):
        out = FakeMedia().run({"settings": {"overlap": 39}}, "a.png", seconds=124 / 24, chain={"clip": 1, "clips": 3})
        self.assertIsNone(out["audio"])
        self.assertEqual((out["overlap"], out["frames"]), (39, 124))


# --- Build 2: one frame count, one shot rate, the overlap row, the vocal stem, the refs contract -------------------

MIO = _module("media_io")
LU = _module("luna_units")
SR = 48000


def song_wave(sign=1.0):
    """60 s of stereo whose sample k holds k (sign -1: -k), so a window's first sample says where it starts."""
    ramp = torch.arange(60 * SR, dtype=torch.float64) * sign
    return torch.stack([ramp, ramp]), SR


class FakeMedia:
    """The real Asset Loader path (_probe, _clips, _song, _vocals, _sounds, media_io's windows) on fake files:
    probe_media, decode_clip, clip_soundtrack and media_io._decode_audio are the stubbed boundaries."""

    def __init__(self, src_fps=30.0, sound=None):
        self.src_fps, self.sound, self.decodes = src_fps, sound, []

    def decode(self, path, start, frames, fps, size, fit, nth, precision, grid, who=None):
        n = -(-int(frames) // int(nth))
        self.decodes.append({"start": start, "frames": frames, "fps": fps, "nth": nth})
        return torch.zeros(n, 8, 8, 3), {
            "name": os.path.basename(path), "frames": n, "asked": int(frames), "short": False,
            "seconds": frames / fps, "fps": fps / nth, "source_fps": self.src_fps, "width": 8, "height": 8,
            "source_size": (8, 8), "start": start, "nth": nth}

    def probe(self, path):
        return {"name": os.path.basename(path), "video": True, "audio": self.sound is not None, "fps": self.src_fps,
                "width": 1920, "height": 1080, "duration": 60.0}

    def audio(self, path):
        return song_wave(-1.0 if "vocals" in path else 1.0)

    def run(self, media, paths="", **kw):
        with patch.object(AL, "_media_file", lambda f: f), patch.object(AL, "probe_media", self.probe), \
                patch.object(AL, "decode_clip", self.decode), \
                patch.object(AL, "clip_soundtrack", lambda *a: self.sound), \
                patch.object(MIO, "_decode_audio", self.audio), patch.object(AL, "_load", fake_load):
            result = Loader().load(paths, max(1, len(paths.split("\n")) if paths else 1),
                                   media_state=json.dumps(media) if isinstance(media, dict) else media, **kw)["result"]
        # Every value read from the declared outputs, by socket name.
        self.assert_declared(result)
        return dict(zip(Loader.RETURN_NAMES, result))

    @staticmethod
    def assert_declared(result):
        assert len(result) == len(Loader.RETURN_NAMES) == len(Loader.RETURN_TYPES) == 23


def target(name, **extra):
    return {"settings": {"target": name, **extra}}


def clip(**card):
    return {"video": [{"file": "c.mp4", **card}]}


class FrameCountTests(unittest.TestCase):
    """SPEC § 1: one count per run, rounded UP onto the target's grid; 362 is a warning, not a cut."""

    def test_h3_5_seconds_is_124_frames_at_24(self):
        out = FakeMedia().run(target("h3"), "a.png", seconds=5.0)
        self.assertEqual((out["frames"], out["fps"]), (124, 24.0))
        self.assertEqual(out["timeline"]["frames"], 124)
        self.assertEqual(out["timeline"]["fps"], 24.0)

    def test_h3_16_seconds_is_396_with_the_warning_and_nothing_cut(self):
        out = FakeMedia().run(target("h3"), "a.png", seconds=16)
        self.assertEqual(out["frames"], 396)
        self.assertIn("396 frames is past the 362 frames H3 was trained on", out["asset_brief"])
        self.assertIn("396 frames is past", out["refs"]["brief"])
        self.assertTrue(any("396 frames is past" in x for x in out["refs"]["items"]["extra"]))

    def test_ltx_5_seconds_is_129_frames_at_25(self):
        out = FakeMedia().run(target("ltx"), "a.png", seconds=5.0)
        self.assertEqual((out["frames"], out["fps"]), (129, 25.0))

    def test_general_takes_clip_1s_delivered_rate(self):
        out = FakeMedia(30.0).run({**target("general"), **clip()}, seconds=5.0)
        self.assertEqual((out["fps"], out["frames"]), (30.0, 150))
        out = FakeMedia(30.0).run({**target("general"), **clip(nth=2, count="free")}, seconds=5.0)
        self.assertEqual((out["fps"], out["frames"]), (15.0, 75))

    def test_h3_clip_at_its_30_fps_source_warns_and_keeps_124(self):
        out = FakeMedia(30.0).run({**target("h3"), **clip(fps="source")}, seconds=5.0)
        self.assertEqual((out["frames"], out["fps"]), (124, 30.0))
        self.assertIn("Clip V1 (c.mp4) is delivered at 30 fps, not the shot's 24 fps", out["asset_brief"])
        out = FakeMedia(30.0).run({**target("h3"), **clip(fps="target")}, seconds=5.0)
        self.assertEqual((out["frames"], out["fps"]), (124, 24.0))
        self.assertNotIn("is delivered at", out["asset_brief"])

    def test_a_clip_cards_own_count_past_362_warns(self):
        # The card's own length (380 -> 396 on the H3 grid), not the shot's: warned in the console and the brief,
        # and kept by Refs Out (items["extra"]). Nothing is cut.
        import contextlib
        import io
        fm = FakeMedia(24.0)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            out = fm.run({**target("h3"), **clip(frames=380)}, seconds=5.0)
        self.assertEqual(fm.decodes[0]["frames"], 396)
        self.assertIn("Clip V1 (c.mp4): 396 frames is past the 362 frames H3 was trained on", out["asset_brief"])
        self.assertTrue(any("Clip V1 (c.mp4): 396 frames is past" in x for x in out["refs"]["items"]["extra"]))
        self.assertIn("Clip V1 (c.mp4): 396 frames is past", RO.build_brief(out["refs"], clips=False))
        self.assertIn("Clip V1 (c.mp4): 396 frames is past", printed.getvalue())
        out = FakeMedia(24.0).run({**target("h3"), **clip(frames=124)}, seconds=5.0)
        self.assertNotIn("frames is past", out["asset_brief"])

    def test_unwired_takes_the_stored_length_up_onto_the_grid(self):
        out = FakeMedia().run({"shot": {"frames": 380}}, "a.png")
        self.assertEqual(out["frames"], 396)
        self.assertIn("396 frames is past", out["asset_brief"])
        self.assertEqual(FakeMedia().run({"shot": {"frames": 120}, **target("ltx")}, "a.png")["frames"], 121)

    def test_the_brief_and_the_placements_use_the_same_count(self):
        # A keyframe at frame 123 fits a 124-frame shot (5.0 s); the old ungridded 120 refused it.
        media = {"pictures": [{"role": "key", "at": 123}]}
        out = FakeMedia().run(media, "a.png", seconds=5.0)
        self.assertIn("On the shot (124 frames, 5.17 s)", out["asset_brief"])
        with self.assertRaisesRegex(RuntimeError, "fits from frame 0 to 123"):
            FakeMedia().run({"pictures": [{"role": "key", "at": 124}]}, "a.png", seconds=5.0)


class SongWindowTests(unittest.TestCase):
    """SPEC § 2: the song and the vocal stem follow the shot length, from the same start."""

    SONG = {"file": "s.wav", "start": 10.0, "duration": 30.0, "fill": "silence"}

    def test_free_song_is_exactly_the_shot_from_its_start(self):
        out = FakeMedia().run({"audio": [self.SONG]}, "a.png", seconds=5.0)
        wave = out["audio"]["waveform"]
        self.assertEqual(wave.shape[-1], round(124 / 24 * SR))       # 124/24 s to the sample, not the card's 30 s
        self.assertEqual(float(wave[0, 0, 0]), 10.0 * SR)            # from 10 s
        self.assertIsNone(out["vocals"])
        self.assertIsNone(out["refs"]["vocals"])
        self.assertEqual(out["refs"]["items"]["vocals"], "")

    def test_the_vocal_stem_has_the_same_start_and_length(self):
        out = FakeMedia().run({"audio": [dict(self.SONG, vocals="s_vocals.wav")]}, "a.png", seconds=5.0)
        song, voc = out["audio"]["waveform"], out["vocals"]["waveform"]
        self.assertEqual(voc.shape, song.shape)
        self.assertEqual(float(voc[0, 0, 0]), -10.0 * SR)            # the stem file, from the same 10 s
        self.assertIs(out["refs"]["vocals"], out["vocals"])
        line = out["refs"]["items"]["vocals"]
        self.assertIn("for the lip-sync lock", line)
        self.assertNotIn("<Audio", line)                              # no number baked in (inventory renders it)
        self.assertNotIn("<Audio", out["refs"]["items"]["song"])
        self.assertIn("for the saved video", out["refs"]["items"]["song"])
        self.assertLess(out["asset_brief"].index("Song:"), out["asset_brief"].index("Vocal stem:"))
        lock = [it for it in out["timeline"]["items"] if it["kind"] == "audio"][0]
        self.assertIs(lock["vocals"], out["vocals"])                 # the lock carries the stem

    def test_reference_sounds_are_at_most_the_shot(self):
        media = {"audio": [self.SONG, {"file": "r.wav", "role": "ref", "duration": 0},
                           {"file": "q.wav", "role": "ref", "duration": 2.0}]}
        out = FakeMedia().run(media, "a.png", seconds=5.0)
        lengths = [a["waveform"].shape[-1] for a in out["refs"]["audios"]]
        self.assertEqual(lengths, [round(124 / 24 * SR), 2 * SR])


class OverlapTests(unittest.TestCase):
    """SPEC § 2: one overlap setting on the node; old saves take sound card 1's; off the list snaps with a warning."""

    def test_old_save_takes_sound_card_1s_overlap(self):
        media = {"audio": [{"file": "s.wav", "overlap": 39}]}
        self.assertEqual(AL._parse_media(json.dumps(media))["settings"]["overlap"], 39)
        self.assertEqual(FakeMedia().run(media, "a.png", seconds=5.0)["overlap"], 39)

    def test_the_setting_without_a_song(self):
        self.assertEqual(FakeMedia().run({"settings": {"overlap": 90}}, "a.png")["overlap"], 90)
        self.assertEqual(Loader().load("", 2, media_state='{"settings": {"overlap": 90}}')["result"][9], 90)

    def test_off_the_list_snaps_with_a_warning(self):
        out = FakeMedia().run({"settings": {"overlap": 50}}, "a.png")
        self.assertEqual(out["overlap"], 39)
        self.assertIn("Overlap 50 is not on the list", out["asset_brief"])
        self.assertIn("Overlap 50 is not on the list", RO.build_brief(out["refs"], pictures=False))

    def test_the_migrated_overlap_outlives_the_song(self):
        # The text the frontend writes once the song is removed from an old save (tests/test_asset_frames.mjs,
        # AFTER_REMOVAL), and the old save itself: both 39.
        self.assertEqual(FakeMedia().run('{"settings":{"overlap":39}}', "a.png")["overlap"], 39)
        self.assertEqual(FakeMedia().run('{"audio":[{"file":"song.wav","overlap":39}],"settings":{}}', "a.png",
                                         seconds=5.0)["overlap"], 39)

    def test_the_setting_wins_over_the_card(self):
        media = {"audio": [{"file": "s.wav", "overlap": 39}], "settings": {"overlap": 141}}
        self.assertEqual(FakeMedia().run(media, "a.png")["overlap"], 141)


class ChainShiftTests(unittest.TestCase):
    """SPEC § 2: clip cards by shot number move with the chain's clip like the song; a free card stays."""

    def test_clip_1_moves_song_and_shot_clip_cards_by_one_step(self):
        step = 124 / 24 - 22 / 24
        media = {"audio": [{"file": "s.wav", "position": "shot", "song_start": 10.0, "shot": 1}],
                 "video": [{"file": "a.mp4", "start": 2.0, "position": "shot", "shot": 1},
                           {"file": "b.mp4", "start": 2.0}],
                 "settings": {"overlap": 22}}
        fm = FakeMedia(24.0)
        out = fm.run(media, "a.png", seconds=124 / 24, chain={"clip": 1})
        self.assertAlmostEqual(out["timeline"]["frames"] / 24, 124 / 24)
        song_start = float(out["audio"]["waveform"][0, 0, 0]) / SR
        self.assertAlmostEqual(song_start, 10.0 + step, places=4)
        self.assertAlmostEqual(fm.decodes[0]["start"], 2.0 + step)   # by shot number: the same step
        self.assertAlmostEqual(fm.decodes[1]["start"], 2.0)          # free: stays

    def test_clip_card_by_shot_follows_the_wired_shot_without_a_chain(self):
        starts = Loader._clip_starts([{"file": "a", "start": 1.0, "position": "shot", "shot": 1}], 124 / 24, shot=3)
        self.assertAlmostEqual(starts[0], 1.0 + 2 * (124 - 22) / 24)


class RefsContractTests(unittest.TestCase):
    """SPEC § 2, refs: the keys, roles, keyframes and the one brief text."""

    KEYS = {"images", "roles", "videos", "video_audios", "audios", "song", "vocals", "song_source", "keyframes", "brief", "items",
            "naming", "width", "height"}

    def test_keys_roles_and_keyframes(self):
        media = {"pictures": [{}, {"role": "key", "at": 0}, {}]}
        refs = FakeMedia().run(media, "a.png\nb.png\nc.png", seconds=5.0)["refs"]
        self.assertEqual(set(refs), self.KEYS)
        self.assertEqual(refs["roles"], ["reference"] * len(refs["images"]))
        self.assertEqual(len(refs["images"]), 2)
        self.assertEqual([(k["card"], k["at"]) for k in refs["keyframes"]], [(2, 0)])
        self.assertEqual(tuple(refs["keyframes"][0]["image"].shape), (1, 640, 480, 3))
        self.assertEqual(set(Loader().load("", 2)["result"][5]), self.KEYS)       # the empty loader too

    def test_the_loader_brief_is_the_inventory(self):
        refs = FakeMedia().run({"audio": [{"file": "s.wav", "vocals": "s_vocals.wav"}], **clip()},
                               "a.png\nb.png", seconds=5.0)["refs"]
        self.assertEqual(refs["brief"], LN.inventory(refs["items"], refs["naming"]))
        self.assertEqual(RO.build_brief(refs), refs["brief"])

    def test_a_clip_kept_with_no_track_says_so_in_both_briefs(self):
        out = FakeMedia(24.0, sound=None).run(clip(sound="keep"), "a.png", seconds=5.0)
        self.assertIn("it has no sound", out["asset_brief"])
        self.assertIn("it has no sound", out["refs"]["items"]["videos"][0])
        self.assertIn("it has no sound", RefsOut().unpack(out["refs"])[BRIEF])

    def test_fps_and_vocals_are_sockets_19_and_20(self):
        result = Loader().load("", 2, seconds=5.0, media_state='{"settings": {"target": "ltx"}}')["result"]
        self.assertEqual((result[19], result[20]), (25.0, None))


class RefsOutRefsTests(unittest.TestCase):
    """Luna-H3-RefsOut's `refs` output: the bundle filtered by the switches, its brief = asset_brief."""

    def loaded(self):
        media = {"audio": [{"file": "s.wav", "vocals": "s_vocals.wav"}, {"file": "r.wav", "role": "ref"}],
                 **clip(), "pictures": [{}, {"role": "key", "at": 0}]}
        return FakeMedia(24.0, sound=SONG).run(media, "a.png\nb.png\nc.png", seconds=5.0)["refs"]

    def test_all_on_keeps_every_item(self):
        refs = self.loaded()
        out = RefsOut().unpack(refs)
        r = out[REFS]
        for key in ("images", "roles", "videos", "video_audios", "audios"):
            self.assertEqual(len(r[key]), len(refs[key]), key)
        self.assertIs(r["song"], refs["song"])
        self.assertIs(r["vocals"], refs["vocals"])
        self.assertEqual(r["keyframes"], refs["keyframes"])
        self.assertEqual(r["brief"], out[BRIEF])
        self.assertEqual(r["brief"], refs["brief"])

    def test_every_switch_set_gives_the_brief_back_from_its_own_items(self):
        import itertools
        refs = self.loaded()
        for flags in itertools.product((True, False), repeat=5):
            sw = dict(zip(("pictures", "clips", "clip_sound", "sounds", "song"), flags))
            out = RefsOut().unpack(refs, **sw)
            r = out[REFS]
            self.assertEqual(r["brief"], out[BRIEF], sw)
            self.assertEqual(LN.inventory(r["items"], r["naming"]), out[BRIEF], sw)
            self.assertEqual(set(r), set(refs), sw)

    def test_pictures_off(self):
        out = RefsOut().unpack(self.loaded(), pictures=False)
        r = out[REFS]
        self.assertEqual((r["images"], r["roles"]), ([], []))
        self.assertNotIn("<Picture", r["brief"])
        self.assertEqual(r["brief"], out[BRIEF])

    def test_song_off_takes_the_vocal_stem_too(self):
        out = RefsOut().unpack(self.loaded(), song=False)
        self.assertIsNone(out[REFS]["song"])
        self.assertIsNone(out[REFS]["vocals"])
        self.assertNotIn("Vocal stem:", out[BRIEF])

    def test_clip_sound_off_keeps_the_pairing(self):
        r = RefsOut().unpack(self.loaded(), clip_sound=False)[REFS]
        self.assertEqual(len(r["videos"]), 1)
        self.assertEqual(r["video_audios"], [None])

    def test_old_refs_without_items_or_naming(self):
        old = {"images": ["i"], "videos": [], "video_audios": [], "audios": [], "brief": "OLD BRIEF"}
        r = RefsOut().unpack(old)[REFS]
        self.assertEqual(r["brief"], "OLD BRIEF")
        self.assertNotIn("naming", r)


LIB = _module("asset_library")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene_rows.json"), encoding="utf8") as _f:
    ROWS = json.load(_f)


def row(key, **changes):
    """A row of the fixture (Luna-H3-ShotList's own), with fields changed."""
    return {**copy.deepcopy(ROWS["rows"][key]), **changes}


def ref(asset_id, role="reference", **more):
    return {"asset_id": asset_id, "role": role, **more}


class SceneCase(unittest.TestCase):
    """The film library of tests/scene_rows.json on real files: 20 pictures told apart by their pixels, three sounds told
    apart by their level, one clip (FakeMedia's stubbed decode)."""

    LEVELS = {"lib_master.wav": 0.25, "lib_master_vocals.wav": -0.5, "lib_bell.wav": 0.75}

    @classmethod
    def setUpClass(cls):
        import folder_paths
        import tempfile
        from PIL import Image
        cls.dir = tempfile.TemporaryDirectory(prefix="luna-scene-")
        cls.was, cls.folder_paths = folder_paths.get_input_directory(), folder_paths
        folder_paths.set_input_directory(cls.dir.name)
        cls.paths = ROWS["library"]["image_paths"].split("\n")
        for i, name in enumerate(cls.paths):
            Image.new("RGB", (64 + i, 48), (10 * i, 255 - 10 * i, 128)).save(os.path.join(cls.dir.name, name))
        for name in list(cls.LEVELS) + ["lib_walk.mp4"]:
            open(os.path.join(cls.dir.name, name), "wb").close()

    @classmethod
    def tearDownClass(cls):
        cls.folder_paths.set_input_directory(cls.was)
        cls.dir.cleanup()

    def setUp(self):
        self.opened, self.clip_sound, self.decoded = [], SONG, []

    def library(self, **media):
        lib = copy.deepcopy(ROWS["library"])
        lib["media_state"].update(media)
        return lib

    def sounds(self, **of_mix):
        """The library's sound cards, the master's changed."""
        cards = copy.deepcopy(ROWS["library"]["media_state"]["audio"])
        cards[0].update(of_mix)
        return cards

    def run_row(self, chain, lib=None, **kw):
        lib = lib or ROWS["library"]
        media = FakeMedia(24.0, sound=self.clip_sound)
        real = AL._load

        def load(path, st=None):
            self.opened.append(path)
            return real(path, st)

        def audio(path):
            # The sample's own second is in its value, so a window can be read back.
            name = os.path.basename(path)
            t = torch.arange(48000 * 30, dtype=torch.float64) / 48000
            return (torch.stack([t, t]) / 100 + self.LEVELS[name]).float(), 48000

        with patch.object(AL, "probe_media", media.probe), patch.object(AL, "decode_clip", media.decode), \
                patch.object(AL, "clip_soundtrack", lambda *a: self.clip_sound), \
                patch.object(MIO, "_decode_audio", audio), patch.object(AL, "_load", load):
            state = lib["media_state"]
            result = Loader().load(lib["image_paths"], lib["image_count"], lib.get("asset_state", ""),
                                   state if isinstance(state, str) else json.dumps(state), chain=chain, **kw)["result"]
        self.decoded = media.decodes
        FakeMedia.assert_declared(result)
        return dict(zip(Loader.RETURN_NAMES, result))

    def pic(self, t):
        """The library ID of a picture tensor, by its pixels."""
        if t is None:
            return None
        i = int(t.shape[2]) - 64
        want = torch.tensor([10 * i, 255 - 10 * i, 128], dtype=torch.float32) / 255
        self.assertTrue(torch.allclose(t[0, 0, 0], want, atol=1e-6), i)
        return self.paths[i][7:-4]

    def window(self, audio):
        """(file level, start second, seconds) read back from the samples."""
        w = audio["waveform"][0, 0].double()
        level = min(self.LEVELS.values(), key=lambda v: abs(float(w[0]) - v - 0.15))
        return level, round((float(w[0]) - level) * 100, 3), round(w.shape[0] / 48000, 4)

    def stops(self, chain, *words, lib=None, **kw):
        with self.assertRaises(RuntimeError) as e:
            self.run_row(chain, lib, **kw)
        for word in words:
            self.assertIn(word, str(e.exception))
        str(e.exception).encode("ascii")
        return str(e.exception)


class SceneRowTests(SceneCase):
    def out(self, o, **sw):
        return RefsOut().unpack(o["refs"], **sw)

    def check_expected(self, key, o):
        want = ROWS["expected"][key]
        out, naming = self.out(o), o["refs"]["naming"]
        got = {f"ref_image_{i}": self.pic(out[i]) for i in range(9) if out[i] is not None}
        self.assertEqual(got, {k: v for k, v in want["sockets"].items() if k.startswith("ref_image")})
        for k, slot in (("ref_video_0", 9), ("ref_video_audio_0", 12), ("ref_audio_0", 15)):
            self.assertEqual(out[slot] is not None, k in want["sockets"], k)
        self.assertEqual({n: LN.resolve(n, naming)[0] for n in naming["map"]}, want["names"])
        self.assertEqual(self.pic(o["start_picture"]), want["start_picture"])
        self.assertEqual(self.pic(o["end_picture"]), want["end_picture"])
        self.assertEqual([{"asset_id": i["asset_id"], "at": i["at"]} for i in o["timeline"]["items"]], want["timeline"])
        self.assertEqual([None if o[k] is None else self.window(o[k])[1] for k in ("audio", "vocals")], want["from_second"])

    def test_a_b_and_c_give_what_the_fixture_says(self):
        for key in "ABC":
            with self.subTest(key):
                self.check_expected(key, self.run_row(row(key)))

    def test_only_the_scenes_own_pictures_are_opened(self):
        self.run_row(row("B"))
        self.assertEqual(sorted(self.opened), ["lib_02_station.png", "lib_03_key.png", "lib_12_doorway.png"])

    def test_b_timeline_is_in_visible_frames(self):
        t = self.run_row(row("B"))["timeline"]
        self.assertEqual((t["version"], t["space"], t["visible_start"], t["visible_end"], t["frames"]), (3, "visible", 39, 175, 175))
        item, = t["items"]
        self.assertEqual((item["kind"], item["alias"], item["at"], self.pic(item["image"])), ("picture", "@image3", 48, "key"))

    def test_the_master_is_the_rows_own_window_and_no_timeline_item(self):
        o = self.run_row(row("C"))
        self.assertEqual(self.window(o["audio"]), (0.25, 10.833, 5.875))
        self.assertEqual((o["timeline"]["items"], o["frames"], o["overlap"]), ([], 141, 0))
        b = self.run_row(row("B"))
        self.assertEqual((self.window(b["audio"]), self.window(b["vocals"])), ((0.25, 3.542, 7.2917), (-0.5, 3.542, 7.2917)))
        self.assertEqual((b["frames"], b["overlap"], b["refs"]["song_source"]["asset_id"]), (175, 39, "mix"))

    def test_no_second_count_and_no_second_shift(self):
        by_shot = self.library(audio=self.sounds(position="shot", song_start=9.0, shot=4), settings={"overlap": 90})
        o = self.run_row(row("C"), by_shot, shot=3)
        self.assertEqual((self.window(o["audio"])[1], o["overlap"]), (10.833, 0))
        self.assertIn("By shot number", o["asset_brief"])
        self.stops(row("C"), "Scene input is 7", "scene 3", lib=by_shot, shot=7)

    def test_empty_row(self):
        o = self.run_row(row("empty"))
        self.assertEqual(self.opened, [])
        for k in ("images", "audio", "vocals", "video", "start_picture", "end_picture", "image_1"):
            self.assertIsNone(o[k], k)
        self.assertEqual((o["frames"], o["timeline"]["items"], o["refs"]["naming"]["map"]), (124, [], {}))
        out = self.out(o, vocals=True)
        self.assertTrue(all(x is None for x in out[:18]) and out[AUDIO] is None and out[SONG_LOCK] is None)
        self.assertNotIn("<Picture", out[BRIEF])

    def test_image_sockets_are_the_references_in_order(self):
        o = self.run_row(row("C"))
        self.assertEqual([self.pic(o[f"image_{i}"]) for i in (1, 2, 3)], ["courier", "doorway", None])

    def test_the_rows_order_counts_not_the_cards(self):
        o = self.run_row(row("C", assets=[ref("doorway"), ref("courier")]))
        self.assertEqual([self.pic(x) for x in o["refs"]["images"]], ["doorway", "courier"])
        self.assertEqual(LN.replace("@image12 @image1", o["refs"]["naming"])[0], "<Picture 1> <Picture 2>")

    def test_instrument_function_uses_scene_picture_number_and_library_holder(self):
        lib = self.library()
        pictures = {p["id"]: p for p in lib["media_state"]["pictures"]}
        pictures["courier"]["image_function"] = "performer"
        pictures["doorway"].update(image_function="instrument", holder_id="courier")
        out = self.run_row(row("C", assets=[ref("doorway")]), lib)
        self.assertIn("instrument, prop, used by courier (@image1)", out["asset_brief"])
        self.assertEqual(LN.replace("@image12", out["refs"]["naming"])[0], "<Picture 1>")

    def test_one_picture_opens_and_is_a_reference(self):
        b = row("B")
        b["assets"].append(ref("doorway"))
        o = self.run_row(b)
        self.assertEqual(self.pic(o["start_picture"]), "doorway")
        self.assertEqual([self.pic(x) for x in o["refs"]["images"]], ["station", "doorway"])
        self.assertEqual(LN.resolve("@image12", o["refs"]["naming"])[0], "<Picture 2>")

    def test_resize_rule_follows_the_card(self):
        lib = self.library()
        lib["asset_state"] = json.dumps({"items": [{}] * 11 + [{"mode": "longest_side", "longest_side": 32}]})
        self.assertEqual(max(self.run_row(row("B"), lib)["start_picture"].shape[1:3]), 32)
        self.assertEqual(max(self.run_row(row("C"), lib)["refs"]["images"][1].shape[1:3]), 32)

    def test_every_switch_set_on_b_and_c(self):
        import itertools
        for key in "BC":
            o = self.run_row(row(key))
            before = copy.copy(o["refs"]["items"]), list(o["refs"]["images"])
            for flags in itertools.product((True, False), repeat=6):
                sw = dict(zip(("pictures", "clips", "clip_sound", "sounds", "song", "vocals"), flags))
                out = self.out(o, **sw)
                r = out[REFS]
                self.assertEqual(LN.inventory(r["items"], r["naming"]), out[BRIEF], sw)
                self.assertEqual(r["brief"], out[BRIEF])
                n = (sum(x is not None for x in out[0:9]), sum(x is not None for x in out[9:12]),
                     sum(x is not None for x in out[12:18]))
                tags = [LN.tag("minimax", *v) for v in r["naming"]["map"].values() if v]
                for word, count in zip(("Picture", "Video", "Audio"), n):
                    named = {f"<{word} {i}>" for i in range(1, count + 1)}
                    self.assertTrue({t for t in tags if t.startswith(f"<{word}")} <= named, sw)
                    self.assertEqual(set(re.findall(rf"<{word} \d+>(?= =)", out[BRIEF])), named, sw)
                self.assertEqual((out[AUDIO] is not None, out[SONG_LOCK] is not None), (sw["song"], sw["song"]), sw)
            self.assertEqual((o["refs"]["items"], list(o["refs"]["images"])), before)

    def test_song_lock(self):
        o = self.run_row(row("B"))
        off = self.out(o)
        self.assertIs(off[SONG_LOCK], o["audio"])
        self.assertIn("The song lock is the full mix.", off[BRIEF])
        self.assertNotIn("lip sync", off[BRIEF])            # the switch decides, so no line of the loader says it
        self.assertNotIn("lip-sync", off[BRIEF])
        on = self.out(o, vocals=True)
        self.assertIs(on[SONG_LOCK], o["vocals"])
        self.assertIs(on[AUDIO], o["audio"])
        self.assertIn("The song lock is the vocal stem", on[BRIEF])

    def test_the_stem_on_the_masters_own_card(self):
        o = self.run_row(row("C"), self.library(audio=self.sounds(vocals="lib_master_vocals.wav")))
        self.assertEqual(self.window(o["vocals"]), (-0.5, 10.833, 5.875))
        self.assertEqual(o["refs"]["song_source"]["vocals"], "lib_master_vocals.wav")

    def test_a_stem_alone_is_the_lock_when_vocals_is_on(self):
        o = self.run_row(row("C", assets=[ref("courier"), ref("stem", "vocals")]))
        self.assertIsNone(o["audio"])
        self.assertEqual(self.window(o["vocals"]), (-0.5, 10.833, 5.875))
        self.assertIs(self.out(o, vocals=True)[SONG_LOCK], o["vocals"])
        self.assertIsNone(self.out(o)[SONG_LOCK])
        self.assertIn("song_lock is empty", self.out(o)[BRIEF])

    def test_an_external_row_with_nothing_to_lock_says_so(self):
        o = self.run_row(row("C", assets=[ref("courier")]))
        self.assertIn('WARNING: Scene 3 "C" has external sound', o["asset_brief"])
        self.assertNotIn("WARNING", self.run_row(row("C", assets=[ref("courier")], sound="native"))["asset_brief"])

    def test_native_and_silent_rows_lock_nothing(self):
        # A master there is the delivery mix only: not H3's, so not the writer's.
        for sound in ("native", "silent"):
            o = self.run_row(row("B", sound=sound))
            out = self.out(o, vocals=True)
            self.assertEqual(self.window(o["audio"])[1], 3.542)
            self.assertIs(out[AUDIO], o["audio"])
            self.assertEqual((out[SONG_LOCK], o["vocals"], out[REFS]["song"], out[REFS]["vocals"]), (None, None, None, None))
            self.assertNotIn("Song:", out[BRIEF])
            self.assertIn("only for the finished film", out[BRIEF])
            self.assertIsNotNone(out[15])                       # the bell is its own job
            self.assertIsNone(self.out(o, song=False)[AUDIO])

    def test_proposed_vocals_on_without_a_stem(self):
        # Not decided by the user (STATUS Next 2): the full mix and a warning that names the scene and the song.
        o = self.run_row(row("C"))
        out = self.out(o, vocals=True)
        self.assertIs(out[SONG_LOCK], o["audio"])
        warning = out[BRIEF].split("WARNING")[-1]
        self.assertIn('Scene 3 "C"', warning)
        self.assertIn("mix", warning)

    def test_endpoints_and_purpose_in_the_brief(self):
        b = row("B")
        b["assets"].append(ref("hat", "ending", purpose="the last thing seen"))
        brief = self.run_row(b)["asset_brief"]
        self.assertIn("Opening picture of this scene: doorway (@image12)", brief)
        self.assertIn("Ending picture of this scene: hat [the last thing seen] (@image20)", brief)
        self.assertIn("<Picture 1> = station [location]", brief)
        self.assertIn("frame 48: key (@image3)", brief)
        self.assertNotIn("<Picture 2>", brief)

    def test_aspect_warning_is_about_the_two_endpoints(self):
        self.assertNotIn("aspect", self.run_row(row("B"))["asset_brief"])
        b = row("B")
        b["assets"].append(ref("hat", "ending"))
        self.assertIn("aspect", self.run_row(b)["asset_brief"])             # 75x48 and 83x48
        self.assertNotIn("aspect", self.run_row(row("C"))["asset_brief"])    # two references: each keeps its own

    def test_clip_and_sound_guides(self):
        b = row("B", assets=[ref("motion", "guide", visible_frame=20), ref("bell", "guide", visible_frame=5)])
        o = self.run_row(b)
        self.assertEqual([(i["kind"], i["asset_id"], i["alias"], i["role"], i["at"]) for i in o["timeline"]["items"]],
                         [("audio", "bell", "@audio2", "guide", 5), ("video", "motion", "@video1", "guide", 20)])
        self.assertEqual((o["refs"]["videos"], o["refs"]["audios"], o["refs"]["song_source"]), ([], [], None))
        b["assets"][0]["visible_frame"] = 136 - 39 + 1     # a clip must end in the visible part
        self.stops(b, 'Scene 2 "B"', "motion")

    def test_any_sound_card_can_be_the_master(self):
        o = self.run_row(row("B"), self.library(audio=self.sounds()[::-1]))
        self.assertEqual((self.window(o["audio"])[0], self.window(o["vocals"])[0]), (0.25, -0.5))
        self.assertEqual(o["refs"]["song_source"]["asset_id"], "mix")

    def test_a_silent_clip_is_counted_as_silent(self):
        self.clip_sound = None
        o = self.run_row(row("B"))
        self.assertIsNone(self.out(o)[12])
        self.assertEqual(LN.resolve("@audio2", o["refs"]["naming"])[0], "<Audio 1>")


class SceneFaultTests(SceneCase):
    def test_missing_asset(self):
        self.stops(row("missing"), 'Scene 5 "E"', "umbrella")
        self.assertEqual(self.opened, [])

    def test_over_the_limit(self):
        self.stops(row("over_limit"), 'Scene 6 "F"', "10 reference pictures")
        self.assertEqual(self.opened, [])

    def test_a_selected_file_that_is_gone(self):
        lib = self.library()
        lib["image_paths"] = lib["image_paths"].replace("lib_12_doorway.png", "gone.png")
        lib["media_state"]["pictures"][11]["file"] = "gone.png"
        self.stops(row("C"), 'Scene 3 "C"', "doorway", "gone.png", lib=lib)
        self.assertEqual(self.opened, [])
        self.run_row(row("A"), lib)          # not selected there

    def test_a_missing_stem_file_is_said(self):
        lost = self.library(audio=self.sounds(vocals="no_stem.wav"))
        self.stops(row("C"), 'Scene 3 "C"', "no_stem.wav", lib=lost)
        self.run_row(row("B"), lost)                        # its own `vocals` asset goes before it
        self.run_row(row("C", sound="native"), lost)        # nothing is locked

    def test_a_file_that_cannot_be_read_names_scene_and_asset(self):
        with open(os.path.join(self.dir.name, "bad.png"), "wb") as f:
            f.write(b"no picture")
        lib = self.library()
        lib["image_paths"] = lib["image_paths"].replace("lib_02_station.png", "bad.png")
        self.stops(row("B"), 'Scene 2 "B"', "@image2", "bad.png", lib=lib)
        cards = self.sounds()
        cards[1]["start"] = 40.0
        self.stops(row("B"), 'Scene 2 "B"', "@audio2", lib=self.library(audio=cards))

    def test_wires_that_disagree_with_the_row(self):
        self.stops(row("C"), 'Scene 3 "C"', "141", "175", seconds=175 / 24)
        self.stops(row("C"), 'Scene 3 "C"', song_start=3.0)
        self.run_row(row("C"), seconds=141 / 24, song_start=260 / 24)
        self.run_row(row("empty"), song_start=3.0)           # no master: nothing to disagree about

    def test_the_masters_start(self):
        self.stops(row("C", master_start_frame=-12), 'Scene 3 "C"', "-0.500")      # never moved to 0 without a word
        self.stops(row("C", master_start_frame=24 * 31), 'Scene 3 "C"', "mix", "0:30.00")

    def test_guides(self):
        b = row("B")
        b["assets"][2]["visible_frame"] = 135      # the last of 136 visible frames
        self.run_row(b)
        b["assets"][2]["visible_frame"] = 136
        self.stops(b, 'Scene 2 "B"', "key", "136")
        del b["assets"][2]["visible_frame"]
        self.stops(b, 'Scene 2 "B"', "visible_frame")

    def test_one_opening_and_known_roles(self):
        b = row("B")
        b["assets"].append(ref("hat", "opening"))
        self.stops(b, 'Scene 2 "B"', "opening")
        self.stops(row("A", assets=[ref("hat", "master")]), 'Scene 1 "A"', "hat", "reference, opening, ending, guide")
        self.stops(row("A", assets=[ref("mix", "opening")]), 'Scene 1 "A"', "mix")

    def test_a_row_that_is_not_whole(self):
        self.stops(row("A", assets=None), 'Scene 1 "A"', "assets is not a list")
        self.stops(row("A", frames="124"), 'Scene 1 "A"', "frames")
        self.stops(row("B", visible_end=900), 'Scene 2 "B"', "visible")
        self.stops(row("A", sound="loud"), 'Scene 1 "A"', "external, native, silent")
        self.stops(row("A", schema="luna.scene-row/v2"), "luna.scene-row/v2", "luna.scene-row/v1")
        self.stops(row("A"), 'Scene 1 "A"', "Target", lib=self.library(settings={"target": "ltx"}))

    def test_too_many_cards_without_a_scene(self):
        for chain in (None, {"clip": 0, "clips": 1, "frames": 124, "fresh": True}):
            self.stops(chain, "20", "Luna-H3-ShotList")
        self.assertIs(Loader.VALIDATE_INPUTS(ROWS["library"]["image_paths"], 9), True)

    def test_an_older_chain_keeps_the_old_way(self):
        lib = {"image_paths": "\n".join(self.paths[:3]), "image_count": 3,
               "media_state": {"audio": [{"file": "lib_master.wav", "start": 2.0, "vocals": "lib_master_vocals.wav"}], "pictures": [{}, {"role": "key", "at": 7}]}}
        chain = {"clip": 1, "clips": 3, "fresh": False, "joins": 1, "picture": 2, "song_locked": True, "scene": 2}
        o = self.run_row(chain, lib)
        self.assertEqual([self.pic(x) for x in o["refs"]["images"]], ["courier", "key"])
        self.assertEqual(self.pic(o["start_picture"]), "station")
        self.assertIsNone(o["end_picture"])
        self.assertEqual(o["timeline"]["version"], 2)
        self.assertEqual(self.window(o["audio"])[1], round(2.0 + 124 / 24 - 22 / 24, 3))


class OwnNamesTests(SceneCase):
    """Without a scene a card's own @ number (given while Luna-H3-ShotList was wired) is its name too, as the card shows."""

    LIB = {"image_paths": "lib_12_doorway.png\nlib_01_courier.png", "image_count": 2, "media_state": {
        "pictures": [{"id": "d", "file": "lib_12_doorway.png", "alias": "@image12"}, {"id": "c", "file": "lib_01_courier.png"}],
        "audio": [{"file": "lib_master.wav", "role": "ref"}, {"file": "lib_bell.wav", "alias": "@audio7"}]}}

    def test_the_names_on_the_cards(self):
        o = self.run_row(None, self.LIB)
        n = o["refs"]["naming"]
        self.assertEqual(LN.replace("@image12 @image2 @audio1 @audio7", n)[0], "<Picture 1> <Picture 2> <Audio 1> <Audio 2>")
        out = RefsOut().unpack(o["refs"], pictures=False)
        self.assertEqual(LN.replace("@image12 @audio7", out[REFS]["naming"])[0], "the picture <Audio 2>")
        self.assertEqual(LN.inventory(out[REFS]["items"], out[REFS]["naming"]), out[BRIEF])

    def test_a_picture_keeps_its_role_when_a_line_is_put_before_it(self):
        lib = {"image_paths": "lib_03_key.png\nlib_02_station.png\nlib_01_courier.png", "image_count": 3,
               "media_state": {"pictures": [{"id": "s", "file": "lib_02_station.png", "role": "key", "at": 9}, {"id": "c", "file": "lib_01_courier.png"}]}}
        o = self.run_row(None, lib)
        self.assertEqual([self.pic(i["image"]) for i in o["timeline"]["items"]], ["station"])
        self.assertEqual([self.pic(x) for x in o["refs"]["images"]], ["key", "courier"])


class LibraryTests(unittest.TestCase):
    """asset_library: IDs and @ names that stay, whatever the cards do."""

    paths, media = ROWS["library"]["image_paths"].split("\n"), ROWS["library"]["media_state"]

    def test_a_catalog_opens_no_file(self):
        c = LIB.catalog(ROWS["library"]["image_paths"], json.dumps(self.media))
        self.assertEqual(len(c), 24)
        self.assertEqual(c[11], {"asset_id": "doorway", "kind": "image", "name": "doorway", "alias": "@image12",
                                 "file": "lib_12_doorway.png", "role": "reference", "card": 12})
        self.assertEqual([e["role"] for e in c[20:]], ["reference", "master", "reference", "reference"])

    def test_cards_from_before_ids(self):
        c = LIB.entries(["sub/a.b.png", "b.png"], {"audio": [{"file": "s.wav"}, {"file": "t.wav", "role": "lock"}], "video": [{"file": "v.mp4"}]})
        self.assertEqual([(e["id"], e["alias"], e["name"]) for e in c],
                         [("image-1", "@image1", "a.b"), ("image-2", "@image2", "b"), ("video-1", "@video1", "v"),
                          ("audio-1", "@audio1", "s"), ("audio-2", "@audio2", "t")])
        self.assertEqual(c[-1]["role"], "guide")

    def test_moving_adding_and_typing_keep_ids_and_names(self):
        was = {e["file"]: (e["id"], e["alias"]) for e in LIB.entries(self.paths, self.media)}
        for order in (list(reversed(range(20))), [5, *range(5), *range(6, 20)]):
            media = dict(self.media, pictures=[self.media["pictures"][i] for i in order])
            now = LIB.entries([self.paths[i] for i in order], media)
            self.assertEqual({e["file"]: (e["id"], e["alias"]) for e in now}, was)
        typed = ["new.png"] + self.paths[:4] + self.paths[5:]      # a line typed in, a line taken out, by hand
        now = {e["file"]: (e["id"], e["alias"]) for e in LIB.entries(typed, self.media) if e["kind"] == "image"}
        self.assertEqual({f: v for f, v in now.items() if f != "new.png"},
                         {f: v for f, v in was.items() if f in typed})
        self.assertEqual(len({v[0] for v in now.values()}), len(now))
        self.assertEqual(len({v[1] for v in now.values()}), len(now))

    def test_another_file_on_a_cards_own_line_is_the_same_card(self):
        c = LIB.entries(["new.png", "b.png"], {"pictures": [{"id": "x", "file": "a.png", "alias": "@image9", "role": "key"}, {"file": "b.png"}]})
        self.assertEqual((c[0]["id"], c[0]["alias"], c[0]["role"], c[0]["file"]), ("x", "@image9", "guide", "new.png"))

    def test_twins_get_their_own_id(self):
        c = LIB.entries(["a.png", "a.png"], {"pictures": [{"id": "x", "alias": "@image7"}, {"id": "x", "alias": "@image7"}]})
        self.assertEqual(len({e["id"] for e in c}), 2)
        self.assertEqual(len({e["alias"] for e in c}), 2)

    def test_no_marker_is_an_older_workflow(self):
        for chain in (None, {}, {"scene": 3, "assets": []}, {"schema": "something else"}, {"schema": 5}, {"clip": 0}):
            self.assertIsNone(LIB.scene_of(chain))
        self.assertEqual(LIB.resolve(row("empty"), []), [])


class SchemaTests(unittest.TestCase):
    """Saved workflows keep working: every old slot where it was, new ones last."""

    def test_loader_outputs_and_inputs(self):
        # SPEC § 2: 10 fixed, then image_1..image_9 always, then fps and vocals; no saved slot moves.
        self.assertEqual(Loader.RETURN_NAMES, ("images", "width", "height", "asset_brief", "audio", "refs", "timeline",
                                               "video", "frames", "overlap") + IMAGE_NAMES + ("fps", "vocals", "start_picture", "end_picture"))
        self.assertEqual(Loader.RETURN_TYPES, ("IMAGE", "INT", "INT", "STRING", "AUDIO", "LUNA_H3_REFS",
                                               "LUNA_TIMELINE", "IMAGE", "INT", "INT") + ("IMAGE",) * 9
                         + ("FLOAT", "AUDIO", "IMAGE", "IMAGE"))
        self.assertEqual(len(Loader.OUTPUT_TOOLTIPS), 23)
        t = Loader.INPUT_TYPES()
        self.assertEqual(list(t["required"]), ["image_paths", "image_count"])
        self.assertEqual(list(t["optional"]), ["asset_state", "media_state", "seconds", "shot", "width", "height",
                                               "song_start", "chain"])
        tips = dict(zip(Loader.RETURN_NAMES, Loader.OUTPUT_TOOLTIPS))
        self.assertIn("Luna-SaveVideo's frame_rate", tips["fps"])
        self.assertIn("Luna-LLMPrompt's fps", tips["fps"])
        self.assertIn("lip-sync lock", tips["vocals"])

    def test_refs_out_outputs(self):
        self.assertEqual(RefsOut.RETURN_NAMES[:BRIEF], tuple(f"ref_image_{i}" for i in range(9))
                         + tuple(f"ref_video_{i}" for i in range(3)) + tuple(f"ref_video_audio_{i}" for i in range(3))
                         + tuple(f"ref_audio_{i}" for i in range(3)))
        self.assertEqual((RefsOut.RETURN_NAMES[REFS], RefsOut.RETURN_NAMES[-1]), ("refs", "song_lock"))
        self.assertIn("Luna-LLMPrompt", RefsOut.OUTPUT_TOOLTIPS[REFS])

    def test_tooltips_name_the_rule(self):
        tips = dict(zip(Loader.RETURN_NAMES, Loader.OUTPUT_TOOLTIPS))
        self.assertIn("UP", tips["frames"])
        self.assertIn("362", tips["frames"])
        self.assertIn("MiniMaxH3ReferenceToVideo", tips["frames"])
        self.assertIn("Overlap row", tips["overlap"])
        self.assertIn("keyframes", tips["refs"])
        self.assertIn("362", Loader.INPUT_TYPES()["optional"]["seconds"][1]["tooltip"])

    def test_messages_are_ascii(self):
        out = FakeMedia(30.0).run({**clip(fps="source"), "audio": [{"file": "s.wav", "vocals": "s_vocals.wav"}],
                                   "settings": {"overlap": 50}}, "a.png", seconds=16)
        out["asset_brief"].encode("ascii")


if __name__ == "__main__":
    unittest.main()
