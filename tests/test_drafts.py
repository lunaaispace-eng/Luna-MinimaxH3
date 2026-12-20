"""Drafts on disk (luna_drafts.py): what goes in comes back bit for bit, twenty are kept, nothing leaves the folder."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, os.environ.get("COMFYUI_ROOT", "E:/ComfyUI-Easy-Install/ComfyUI"))

import torch  # noqa: E402

import comfy.nested_tensor  # noqa: E402
import luna_drafts  # noqa: E402

INFO = {"frames": 243, "width": 1344, "height": 768, "final_width": 1920, "final_height": 1088, "seed": 12345,
        "prompt_text": "She waits."}
GONE = "is no longer on disk (the newest 20 are kept). Pick another, or press Draft."


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if getattr(a, "is_nested", False):
        return getattr(b, "is_nested", False) and same(list(a.unbind()), list(b.unbind()))
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


class DraftTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=os.environ.get("LUNA_TEST_TEMP"))
        self.addCleanup(self.temp.cleanup)
        for name, value in (("_output_dir", lambda: self.temp.name), ("_made_here", set()), ("_failed", 0)):
            patcher = patch.object(luna_drafts, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.folder = Path(self.temp.name) / luna_drafts.FOLDER

    def save(self, tree=None, at=None, **info):
        packed = luna_drafts.pack(tree if tree is not None else {"x": torch.ones(2)})
        with patch.object(luna_drafts, "_now", lambda: at if at is not None else 1_766_200_000.0):
            return luna_drafts.save_draft(packed, {**INFO, **info})

    def test_a_draft_keeps_the_scene_it_was_made_for(self):
        made_for = {"film_id": "f", "scene_id": "a", "row": {"prompt": "é", "frames": 124}}
        of_a_film = luna_drafts.save_draft(luna_drafts.pack({"x": torch.ones(2)}), INFO, made_for)
        alone = luna_drafts.save_draft(luna_drafts.pack({"x": torch.ones(2)}), INFO)
        self.assertEqual(luna_drafts.draft_scene(of_a_film), made_for)
        self.assertIsNone(luna_drafts.draft_scene(alone))
        self.assertEqual([(item.get("film_id"), item.get("scene_id")) for item in luna_drafts.list_drafts()],
                         [(None, None), ("f", "a")])

    def test_a_conditioning_comes_back_bit_for_bit(self):
        cond = [[torch.randn(1, 7, 8), {
            "pooled_output": None, "strength": 0.5, "n": 3, "on": True, "size": (4, 5), "name": "é <Picture 1>",
            "minimax_refs": [{"kind": "image", "latent_h": 2, "latent": torch.randn(1, 24, 1, 2, 2)}],
            "minimax_keyframes": [{"resolved_frame_index": 0, "image": torch.randn(1, 4, 4, 3).half()}]}]]
        tree, info = luna_drafts.load_draft(self.save({"positive": cond}))
        self.assertTrue(same(tree, {"positive": cond}))
        self.assertEqual(info["prompt_text"], "She waits.")
        self.assertEqual(info["seed"], 12345)

    def test_nested_latent_and_mask_come_back_bit_for_bit(self):
        nested = comfy.nested_tensor.NestedTensor
        latent = {"samples": nested((torch.zeros(1, 24, 2, 4, 4), torch.randn(1, 32, 2, 8))),
                  "noise_mask": nested((torch.ones(1, 1, 2, 4, 4), torch.zeros(1, 1, 2, 8)))}
        self.assertTrue(same(luna_drafts.load_draft(self.save(latent))[0], latent))

    def test_an_empty_latent_takes_no_room(self):
        uid = self.save({"samples": torch.zeros(1, 24, 20, 68, 120)})
        self.assertLess((self.folder / f"{uid}.safetensors").stat().st_size, 10_000)

    def test_two_names_for_one_tensor_and_a_view_are_saved(self):
        base = torch.randn(4, 4)
        tree = {"a": base, "b": base, "c": base.t(), "d": base[1:]}
        self.assertTrue(same(luna_drafts.load_draft(self.save(tree))[0], tree))

    def test_something_a_draft_cannot_hold_is_named(self):
        with self.assertRaisesRegex(ValueError, r"Luna-H3-Render: a draft cannot hold .*object.*hooks"):
            luna_drafts.pack({"positive": [[torch.ones(1), {"hooks": object()}]]})

    def test_the_name_has_the_day_the_time_and_the_seed(self):
        self.assertRegex(self.save(), r"^\d{8}-\d{6}-s12345$")

    def test_two_in_one_second_are_two_drafts(self):
        first, second = self.save(), self.save()
        self.assertNotEqual(first, second)
        self.assertEqual([d["id"] for d in luna_drafts.list_drafts()], [second, first])

    def test_newest_first_and_only_twenty_kept(self):
        self.folder.mkdir(parents=True)
        mine = self.folder / "my notes.safetensors"
        mine.write_text("not a draft")
        ids = [self.save(at=1_766_200_000.0 + i, seed=1000 - i) for i in range(22)]
        self.assertEqual([d["id"] for d in luna_drafts.list_drafts()], ids[:1:-1])
        self.assertEqual(len(ids[:1:-1]), luna_drafts.KEEP)
        self.assertTrue(mine.exists())
        self.assertFalse((self.folder / f"{ids[0]}.safetensors").exists())

    def test_the_newest_draft_is_the_last_one_saved_even_when_the_clock_went_back(self):
        for i in range(luna_drafts.KEEP):
            self.save(at=1_766_200_000.0 + i)
        late = self.save(at=1_766_200_000.0 - 7200, seed=5)
        self.assertEqual(luna_drafts.resolve("newest"), late)
        self.assertEqual(len(luna_drafts.list_drafts()), luna_drafts.KEEP)

    def test_lost_counts_failed_saves_and_drafts_of_this_session_that_are_gone(self):
        start = luna_drafts.lost()
        uid = self.save()
        self.assertEqual(luna_drafts.lost(), start)
        (self.folder / f"{uid}.safetensors").unlink()
        self.assertEqual(luna_drafts.lost(), start + 1)
        with patch("safetensors.torch.save_file", side_effect=OSError("no space left")), self.assertRaises(OSError):
            self.save()
        self.assertEqual(luna_drafts.lost(), start + 2)

    def test_the_list_says_what_each_draft_is(self):
        uid = self.save()
        item = luna_drafts.list_drafts()[0]
        self.assertEqual(item, {**INFO, "id": uid, "made": 1_766_200_000})

    def test_a_broken_file_is_left_out_of_the_list(self):
        good = self.save()
        (self.folder / "20991231-235959-s1.safetensors").write_bytes(b"half a file")
        self.assertEqual([d["id"] for d in luna_drafts.list_drafts()], [good])
        self.assertEqual(luna_drafts.resolve("newest"), good)

    def test_no_draft_and_a_missing_draft_say_so(self):
        with self.assertRaises(ValueError) as none:
            luna_drafts.resolve("newest")
        self.assertEqual(str(none.exception), "Luna-H3-Render: there is no draft yet. Press Draft first.")
        self.save()
        with self.assertRaises(ValueError) as gone:
            luna_drafts.resolve("20200101-000000-s1")
        self.assertEqual(str(gone.exception), f"Luna-H3-Render: the draft 20200101-000000-s1 {GONE}")

    def test_a_draft_name_cannot_leave_the_folder(self):
        self.save()
        outside = Path(self.temp.name) / "20200101-000000-s1.safetensors"
        outside.write_bytes(b"x")
        for name in ("../20200101-000000-s1", "..\\20200101-000000-s1", "C:/x", "", "my notes", str(outside)):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "no longer on disk"):
                luna_drafts.resolve(name)

    def test_a_failed_save_leaves_nothing_behind(self):
        with patch("safetensors.torch.save_file", side_effect=OSError("no space left")), self.assertRaises(OSError):
            self.save()
        self.assertEqual(list(self.folder.glob("*")), [])


if __name__ == "__main__":
    unittest.main()
