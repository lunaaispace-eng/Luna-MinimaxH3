"""Unit tests for the chain nodes (h3_chain.py), on CPU tensors.

Stubs `comfy.nested_tensor` and `comfy.utils` when ComfyUI is not on the path, like test_h3_latent.py.
The output folder is a temporary directory; the batch manager is a small fake, and the last class runs the chain on
the real Luna-MetaBatch from Luna-Media-Tools (skipped when that pack is not beside this one).
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch


class _StubNestedTensor:
    def __init__(self, tensors):
        self.tensors = list(tensors)
        self.is_nested = True

    def unbind(self):
        return self.tensors


def _stub_reshape_mask(mask, output_shape):
    import torch
    if tuple(mask.shape[2:]) == tuple(output_shape[2:]):
        return mask
    return torch.ones(output_shape, dtype=mask.dtype, device=mask.device)


def _install_comfy_stubs():
    try:
        import comfy.nested_tensor  # noqa: F401
        import comfy.utils  # noqa: F401
        return
    except ImportError:
        pass
    comfy = ModuleType("comfy")
    nested = ModuleType("comfy.nested_tensor")
    utils = ModuleType("comfy.utils")
    nested.NestedTensor = _StubNestedTensor
    utils.reshape_mask = _stub_reshape_mask
    comfy.nested_tensor = nested
    comfy.utils = utils
    sys.modules.update({"comfy": comfy, "comfy.nested_tensor": nested, "comfy.utils": utils})


_install_comfy_stubs()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import h3_chain  # noqa: E402

NODES = (h3_chain.LunaH3Chain, h3_chain.LunaH3ChainContinue, h3_chain.LunaH3ChainRemember, h3_chain.LunaH3ChainJoin)
FRAMES = 141            # 17 * 8 + 5
TOKENS = 42             # 2 + 5 * 8
AUDIO = 235             # 141 / 24 * 40
LOW = (6, 8)            # low grid
FULL = (12, 16)


class FakeManager:
    def __init__(self, frames=FRAMES):
        self.frames_per_batch = frames
        self.inputs = {}
        self.unique_id = "5"   # as left by step 0 of the same run
        self.total_frames = 0
        self.has_closed_inputs = False

    def reset(self):
        self.unique_id = None


def prompt_for(step):
    return {"10": {"inputs": {"meta_batch": ["5", 0]}}, "5": {"inputs": {"requeue": step}}}


def av(fill, hw=FULL, audio_fill=None):
    video = torch.full((1, 24, TOKENS, *hw), float(fill))
    audio = torch.full((1, 32, 2, AUDIO), float(fill if audio_fill is None else audio_fill))
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def locked_song(latent):
    video, audio = latent["samples"].unbind()
    out = dict(latent)
    out["noise_mask"] = comfy.nested_tensor.NestedTensor(
        (torch.ones((1, 1, *video.shape[2:])), torch.zeros((1, 1, *audio.shape[2:]))))
    return out


def cont(chain, *args, **kwargs):
    return h3_chain.LunaH3ChainContinue().continue_clip(chain, *args, overlap=chain["_test_overlap"], **kwargs)


def rem(chain, *args, **kwargs):
    return h3_chain.LunaH3ChainRemember().remember(chain, *args, overlap=chain["_test_overlap"], **kwargs)


def join(chain, *args, **kwargs):
    return h3_chain.LunaH3ChainJoin().join(chain, *args, overlap=chain["_test_overlap"], **kwargs)


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old = h3_chain._output_dir
        h3_chain._output_dir = lambda: self.tmp.name

    def tearDown(self):
        h3_chain._output_dir = self._old
        self.tmp.cleanup()

    def chain(self, step, clips=3, overlap="22", locked=True, manager=None):
        manager = manager or FakeManager()
        out = h3_chain.LunaH3Chain().run(manager, clips, 100, locked, prompt=prompt_for(step),
                                         unique_id="10", first_prompt="a", later_prompt="b")
        out[0]["_test_overlap"] = int(overlap)   # what Luna-H3-AssetLoader's overlap output would give
        return out, manager

    # ------------------------------------------------------------------ Luna-H3-Chain
    def test_steps(self):
        (out, manager) = self.chain(2)
        chain, seed, clip, frames, seconds, prompt, first, context, last_frame, fresh, scene = out
        self.assertEqual((chain["clip"], seed, clip, frames), (2, 102, 3, FRAMES))
        self.assertNotIn("overlap", chain, "the overlap comes from the Asset Loader, not the chain")
        self.assertAlmostEqual(seconds, FRAMES / 24)
        self.assertEqual((prompt, first), ("b", False))
        self.assertTrue(manager.has_closed_inputs)

    def test_22_needs_the_song_locked(self):
        (c, _) = self.chain(0, locked=False)
        with self.assertRaisesRegex(ValueError, "36.67"):
            h3_chain._overlap(c[0], 22, "test")
        self.assertEqual(h3_chain._overlap(c[0], 39, "test"), 39)

    def test_frames_off_grid_or_overlap_too_long(self):
        with self.assertRaisesRegex(ValueError, "17k\\+5"):
            self.chain(0, manager=FakeManager(140))
        (c, _) = self.chain(0, manager=FakeManager(141))
        with self.assertRaisesRegex(ValueError, "shorter"):
            h3_chain._overlap(c[0], 141, "test")

    def test_overlap_missing_or_not_set_on_the_loader(self):
        (c0, _) = self.chain(0)
        with self.assertRaisesRegex(ValueError, "connect Luna-H3-AssetLoader overlap"):
            h3_chain.LunaH3ChainContinue().continue_clip(c0[0], locked_song(av(0.0)), "t", False)
        with self.assertRaisesRegex(ValueError, "overlap row"):
            h3_chain.LunaH3ChainContinue().continue_clip(c0[0], locked_song(av(0.0)), "t", False, overlap=0)

    def test_lost_batch_state(self):
        manager = FakeManager()
        manager.unique_id = "other"
        with self.assertRaisesRegex(ValueError, "lost"):
            self.chain(1, manager=manager)

    def test_past_the_clip_count(self):
        with self.assertRaisesRegex(ValueError, "past 3 clips"):
            self.chain(3)

    # ------------------------------------------------------------------ Remember / Continue
    def remember(self, chain, fill, low=True):
        low_latent = av(fill + 0.5, hw=LOW) if low else None
        return rem(chain, av(fill, audio_fill=fill + 0.25), "t", low_latent)[0]

    def test_head_copied_locked_and_song_mask_kept(self):
        (c0, _), (c1, _) = self.chain(0), self.chain(1)
        self.remember(c0[0], 7.0)
        latent, low_head, _ = cont(c1[0], locked_song(av(0.0)), "t", False)[:3]
        video, audio = latent["samples"].unbind()
        vmask, amask = latent["noise_mask"].unbind()
        v_n = h3_chain.video_steps(22)
        self.assertEqual(v_n, 7)
        self.assertTrue(torch.all(video[:, :, :v_n] == 7.0))
        self.assertTrue(torch.all(video[:, :, v_n:] == 0.0))
        self.assertTrue(torch.all(vmask[:, :, :v_n] == 0) and torch.all(vmask[:, :, v_n:] == 1))
        self.assertTrue(torch.all(audio == 0.0), "song locked: the clip before's sound is not copied")
        self.assertTrue(torch.all(amask == 0), "the song stays locked over the whole clip")
        self.assertEqual(tuple(low_head["samples"].shape), (1, 24, v_n, *LOW))
        self.assertTrue(torch.all(low_head["samples"] == 7.5))

    def test_sound_copied_when_not_locked(self):
        (c0, _), (c1, _) = self.chain(0, overlap="39", locked=False), self.chain(1, overlap="39", locked=False)
        self.remember(c0[0], 3.0)
        latent, _, _ = cont(c1[0], av(0.0), "t", False)[:3]
        audio = latent["samples"].unbind()[1]
        amask = latent["noise_mask"].unbind()[1]
        a_n = h3_chain.audio_steps(39)
        self.assertEqual(a_n, 65)
        self.assertTrue(torch.all(audio[..., :a_n] == 3.25) and torch.all(audio[..., a_n:] == 0))
        # Locked past the cut (frame 22 = step 36.7), then let go over the last 20 steps of the lock, then free.
        self.assertTrue(torch.all(amask[..., :45] == 0) and torch.all(amask[..., a_n:] == 1))
        ramp = amask[0, 0, 0, 45:a_n]
        self.assertTrue(torch.allclose(ramp, torch.arange(1, 21) / 21.0))
        self.assertGreater(45, 22 / 24 * 40, "the sound at the cut is the clip before's, bit for bit")

    def test_clip_one_unchanged_and_no_low_head(self):
        (c0, _) = self.chain(0)
        latent = locked_song(av(1.0))
        out, low_head, _ = cont(c0[0], latent, "t", True)[:3]
        self.assertIs(out, latent)
        self.assertIsNone(low_head)

    def test_keep_look_puts_clip_one_into_slot_zero(self):
        (c0, _), (c1, _), (c2, _) = self.chain(0), self.chain(1), self.chain(2)
        self.remember(c0[0], 1.0)
        self.remember(c1[0], 2.0)
        latent, low_head, _ = cont(c2[0], locked_song(av(0.0)), "t", True)[:3]
        video = latent["samples"].unbind()[0]
        self.assertTrue(torch.all(video[:, :, :1] == 1.0) and torch.all(video[:, :, 1:7] == 2.0))
        self.assertTrue(torch.all(low_head["samples"][:, :, :1] == 1.5) and torch.all(low_head["samples"][:, :, 1:] == 2.5))

    def test_keep_look_leaves_a_pass_1_tail_of_another_size_alone(self):
        # A chain begun before keep_shape, continued after it with low_res_head not wired: two pass 1 sizes on disk.
        import safetensors.torch

        (c0, _), (c1, _), (c2, _) = self.chain(0), self.chain(1), self.chain(2)
        self.remember(c0[0], 1.0)
        self.remember(c1[0], 2.0)
        first = h3_chain.ending_path("t", 0)
        data = {k: v.clone() for k, v in safetensors.torch.load_file(first).items()}
        data["low_video"] = data["low_video"][..., :-2].contiguous()
        safetensors.torch.save_file(data, first)
        latent, low_head, _ = cont(c2[0], locked_song(av(0.0)), "t", True)[:3]
        self.assertTrue(torch.all(latent["samples"].unbind()[0][:, :, :1] == 1.0))
        self.assertTrue(torch.all(low_head["samples"] == 2.5))

    def test_missing_ending_and_size_change(self):
        (c1, _) = self.chain(1)
        with self.assertRaisesRegex(ValueError, "no saved ending"):
            cont(c1[0], locked_song(av(0.0)), "t", False)
        (c0, _) = self.chain(0)
        self.remember(c0[0], 1.0)
        with self.assertRaisesRegex(ValueError, "differ in size"):
            cont(c1[0], locked_song(av(0.0, hw=LOW)), "t", False)

    def test_clip_one_clears_old_endings(self):
        (c0, _), (c1, _) = self.chain(0), self.chain(1)
        self.remember(c0[0], 1.0)
        path = self.remember(c1[0], 2.0)[0]
        self.assertTrue(os.path.isfile(path))
        self.remember(c0[0], 1.0)
        self.assertFalse(os.path.isfile(path))
        # Kept one generation back, not deleted.
        self.assertTrue(os.path.isfile(os.path.join(self.tmp.name, "luna_h3_chain", "t.previous", "clip_0001.latent")))

    def test_song_locked_but_latent_not_locked(self):
        (c0, _) = self.chain(0)
        with self.assertRaisesRegex(ValueError, "not"):
            cont(c0[0], av(0.0), "t", False)

    def test_join_refuses_another_frame_count(self):
        (c0, _) = self.chain(0)
        saved = self.remember(c0[0], 0.0)
        for count in (FRAMES - 1, FRAMES + 3, FRAMES * 2 - 2):
            with self.assertRaisesRegex(ValueError, "Interpolation"):
                join(c0[0], torch.zeros((count, 4, 4, 3)),
                     {"waveform": torch.zeros(1, 1, 100), "sample_rate": 48000}, saved)

    def test_join_fills_a_short_sound_without_silence(self):
        (c0, _) = self.chain(0, clips=1, overlap="39", locked=False)
        saved = self.remember(c0[0], 0.0)
        sr = 32000
        wave = torch.ones(1, 2, round(FRAMES / 24 * sr) - 267)
        _, audio, _ = join(c0[0], torch.zeros((FRAMES, 4, 4, 3)),
                                                   {"waveform": wave, "sample_rate": sr}, saved)
        self.assertEqual(audio["waveform"].shape[-1], round(FRAMES / 24 * sr))
        self.assertTrue(torch.all(audio["waveform"] == 1.0))

    def test_whole_clip_saved_only_when_asked(self):
        (c0, _), (c1, _) = self.chain(0), self.chain(1)
        rem_node = h3_chain.LunaH3ChainRemember()
        path = rem_node.remember(c0[0], av(3.0, audio_fill=3.25), "t", av(3.5, hw=LOW), save_whole_clip=True, overlap=22)[0][0]
        folder = os.path.dirname(path)
        rem_node.remember(c1[0], av(4.0, audio_fill=4.25), "t", av(4.5, hw=LOW), overlap=22)
        import safetensors.torch
        whole = safetensors.torch.load_file(os.path.join(folder, "whole_0000.latent"))
        video, audio = h3_chain._streams(av(3.0, audio_fill=3.25), "test")
        self.assertEqual(tuple(whole["video"].shape), tuple(video.shape))
        self.assertEqual(tuple(whole["audio"].shape), tuple(audio.shape))
        self.assertTrue(torch.all(whole["low_video"] == 3.5))
        self.assertFalse(os.path.exists(os.path.join(folder, "whole_0001.latent")))

    def test_bad_name(self):
        with self.assertRaisesRegex(ValueError, "letters"):
            h3_chain.ending_path("../x", 0)

    # ------------------------------------------------------------------ Join
    def test_join_cuts_head_and_gathers_sound(self):
        sr = 48000
        pieces = []
        for step in range(3):
            (c, _) = self.chain(step)
            saved = self.remember(c[0], float(step))
            images = torch.full((FRAMES, 4, 4, 3), float(step))
            wave = torch.arange(round(FRAMES / 24 * sr), dtype=torch.float32).reshape(1, 1, -1) + step * 1e6
            out_images, out_audio, clip_audio = join(
                c[0], images, {"waveform": wave, "sample_rate": sr}, saved)
            first, last = (0 if step == 0 else 5), (0 if step == 2 else 17)
            self.assertEqual(out_images.shape[0], FRAMES - first - last)
            # clip_audio is this clip's own window on every clip, the last one included.
            self.assertEqual(clip_audio["waveform"].shape[-1], round(out_images.shape[0] / 24 * sr))
            self.assertEqual(float(clip_audio["waveform"][0, 0, 0]), step * 1e6 + round(first / 24 * sr))
            pieces.append(out_images.shape[0])
        self.assertEqual(sum(pieces), FRAMES + 2 * (FRAMES - 22))
        self.assertEqual(out_audio["waveform"].shape[-1], round(sum(pieces) / 24 * sr))
        first_of_clip_2 = out_audio["waveform"][0, 0, round((FRAMES - 17) / 24 * sr)]
        self.assertEqual(float(first_of_clip_2), 1e6 + round(5 / 24 * sr))


class SharedOverlapTests(unittest.TestCase):
    """Build 2: an overlap off the shared list snaps to the nearest with a warning; one that snaps to 0 raises
    (SPEC 2 overlap line; SPEC 5: 22 only with the song locked)."""

    setUp = ChainTests.setUp
    tearDown = ChainTests.tearDown
    chain = ChainTests.chain
    remember = ChainTests.remember

    def _overlap(self, value, locked=True, frames=FRAMES):
        import contextlib
        import io as _io
        (c, _) = self.chain(0, locked=locked, manager=FakeManager(frames))
        out = _io.StringIO()
        with contextlib.redirect_stdout(out):
            n = h3_chain._overlap(c[0], value, "test")
        return n, out.getvalue()

    def test_50_with_the_song_locked_snaps_to_39_and_warns(self):
        n, printed = self._overlap(50, locked=True)
        self.assertEqual(n, 39)
        self.assertIn("WARNING", printed)
        self.assertIn("39 is used", printed)
        printed.encode("ascii")

    def test_on_the_list_is_silent(self):
        for value in (22, 39, 90):
            self.assertEqual(self._overlap(value, locked=True), (value, ""))

    def test_5_snaps_to_0_and_raises(self):
        for value in (5, 1, 0):
            with self.assertRaisesRegex(ValueError, "needs an overlap"):
                self._overlap(value)

    def test_22_without_the_song_lock_raises(self):
        with self.assertRaisesRegex(ValueError, "36.67"):
            self._overlap(22, locked=False)
        with self.assertRaisesRegex(ValueError, "36.67"):
            self._overlap(25, locked=False)            # snaps to 22, still refused unlocked

    def test_192_on_124_frame_clips_raises(self):
        with self.assertRaisesRegex(ValueError, "shorter"):
            self._overlap(192, frames=124)

    def test_a_run_goes_on_with_a_snapped_overlap(self):
        # Overlap 50 on the whole chain: Remember, Continue and Join all use 39.
        (c0, _), (c1, _) = self.chain(0, overlap="50"), self.chain(1, overlap="50")
        self.remember(c0[0], 1.0)
        latent, _, _ = cont(c1[0], locked_song(av(0.0)), "t", False)[:3]
        video = latent["samples"].unbind()[0]
        v_n = h3_chain.video_steps(39)
        self.assertTrue(torch.all(video[:, :, :v_n] == 1.0))
        self.assertTrue(torch.all(video[:, :, v_n:] == 0.0))

    def test_schema_order_is_pinned(self):
        t = h3_chain.LunaH3Chain.INPUT_TYPES()
        self.assertEqual((list(t["required"]), list(t["optional"]), list(t["hidden"])),
                         (["meta_batch", "clips", "seed", "song_locked"],
                          ["first_prompt", "later_prompt", "clips_already_made", "prompts", "name", "carry_on"],
                          ["prompt", "unique_id"]))
        self.assertEqual(h3_chain.LunaH3Chain.RETURN_NAMES,
                         ("chain", "seed", "clip", "frames", "seconds", "prompt", "is_first_clip", "context", "last_frame",
                          "fresh", "scene"))
        t = h3_chain.LunaH3ChainContinue.INPUT_TYPES()
        self.assertEqual((list(t["required"]), list(t["optional"])),
                         (["chain", "overlap", "latent", "name", "keep_look_of_clip_1"],
                          ["first_image", "vae", "positive", "positive_low", "picture_after"]))
        self.assertEqual(h3_chain.LunaH3ChainContinue.RETURN_NAMES,
                         ("latent", "low_res_head", "start_image", "positive", "positive_low"))
        t = h3_chain.LunaH3ChainRemember.INPUT_TYPES()
        self.assertEqual((list(t["required"]), list(t["optional"])),
                         (["chain", "overlap", "latent", "name"], ["low_res_latent", "save_whole_clip"]))
        self.assertEqual(h3_chain.LunaH3ChainRemember.RETURN_NAMES, ("saved", "latent"))
        self.assertTrue(t["required"]["latent"][1]["lazy"] and t["optional"]["low_res_latent"][1]["lazy"])
        t = h3_chain.LunaH3ChainJoin.INPUT_TYPES()
        self.assertEqual((list(t["required"]), list(t.get("optional", {}))),
                         (["chain", "overlap", "images", "audio", "saved"], []))
        for node in NODES:
            self.assertEqual(len(node.RETURN_TYPES), len(node.RETURN_NAMES))
            self.assertEqual(len(node.RETURN_TYPES), len(node.OUTPUT_TOOLTIPS))
        self.assertEqual(h3_chain.LunaH3ChainJoin.RETURN_NAMES, ("images", "audio", "clip_audio"))
        for node in (h3_chain.LunaH3ChainContinue, h3_chain.LunaH3ChainRemember, h3_chain.LunaH3ChainJoin):
            self.assertIn("22, 39, 90, 141, 192", node.INPUT_TYPES()["required"]["overlap"][1]["tooltip"])



class ChainCase(unittest.TestCase):
    """The set-up of ChainTests, with the node fields of 2026-11-30."""

    setUp = ChainTests.setUp
    tearDown = ChainTests.tearDown

    def chain(self, step, clips=3, overlap=39, locked=True, manager=None, frames=FRAMES, **kw):
        manager = manager or FakeManager(frames)
        out = h3_chain.LunaH3Chain().run(manager, clips, 100, locked, prompt=prompt_for(step), unique_id="10", **kw)
        out[0]["_test_overlap"] = overlap
        return out

    def whole(self, out, fill, **kw):
        return rem(out[0], av(fill, audio_fill=fill + 0.25), "t", av(fill + 0.5, hw=LOW), save_whole_clip=True, **kw)


class PromptTests(ChainCase):
    def test_one_block_per_clip(self):
        self.assertEqual(h3_chain.parse_prompts("a one\nline two\n---\n\n b \r\n-----\r\nc - d -- e"),
                         ["a one\nline two", "b", "c - d -- e"])
        self.assertEqual(h3_chain.parse_prompts(" \n---\n"), [])
        self.assertEqual(h3_chain.parse_prompts(None), [])

    def test_the_line_of_dashes_says_how_the_next_clip_starts(self):
        got = h3_chain.parse_script("--- picture 1\none\n---\ntwo\n--- fresh\nthree\n--- Picture 2\nfour\n---- fresh, picture 3\r\nfive")
        self.assertEqual([(b["text"], b["fresh"], b["picture"]) for b in got],
                         [("one", False, 1), ("two", False, 0), ("three", True, 0), ("four", False, 2), ("five", True, 3)])
        got = h3_chain.parse_script("a\n--- fresh\n\n--- picture 2\nb\n---\n \n---\nc")
        self.assertEqual([(b["text"], b["fresh"], b["picture"]) for b in got], [("a", False, 0), ("b", True, 2), ("c", False, 0)],
                         "two lines of dashes with nothing between them speak of the same clip")
        for wrong in ("one\n--- frsh\ntwo", "one\n--- picture\ntwo", "one\n--- fresh cut\ntwo"):
            with self.assertRaisesRegex(ValueError, "is not understood"):
                h3_chain.parse_script(wrong)

    def test_the_plan_of_a_chain(self):
        text = "a\n---\nb\n--- fresh, picture 2\nc\n--- picture 3\nd"
        chains, fresh, scenes = [], [], []
        for k in range(5):
            out = self.chain(k, clips=5, prompts=text)
            chains.append(out[0])
            fresh.append(out[9])
            scenes.append(out[10])
        self.assertEqual(fresh, [True, False, True, False, False])
        self.assertEqual(scenes, [1, 1, 2, 2, 2])
        self.assertEqual([x["picture"] for x in chains], [0, 0, 2, 3, 0], "a prompt used again brings no picture again")
        self.assertEqual([x["joins"] for x in chains], [0, 1, 1, 2, 3])
        self.assertEqual({x["joins_total"] for x in chains}, {3})
        self.assertEqual([x["next_carries"] for x in chains], [True, False, True, True, False])

    def graph(self, step, media, loader="Luna-H3-AssetLoader"):
        graph = prompt_for(step)
        graph["11"] = {"class_type": loader, "inputs": {"chain": ["10", 0], "media_state": media}}
        return graph

    def test_times_are_counted_from_what_is_seen(self):
        text = ("[Shot 1] She, calm, sings in sync with <Audio 1> from 1.20 s to 3.40 s: <d>[English] from 1.20 s to 3.40 s"
                "</d>.\n[Shot 2] At 00:03.000, the camera cuts to the door. It closes at the 5.00-second mark.")
        moved = h3_chain.shift_times(text, 22 / 24)
        self.assertIn("from 2.117 s to 4.317 s: <d>[English] from 1.20 s to 3.40 s</d>", moved)
        self.assertIn("[Shot 2] At 00:03.917, the camera", moved)
        self.assertIn("5.00-second mark", moved)
        self.assertEqual(h3_chain.shift_times("[Shot 2] At 00:59.500, x", 1.0), "[Shot 2] At 01:00.500, x")
        self.assertIs(h3_chain.shift_times(text, 0), text)
        self.assertEqual(h3_chain.shift_times("in sync with <Audio 1> from 1 s to 3.5 s. [Shot 2] At 00:03, x", 0.5),
                         "in sync with <Audio 1> from 1.500 s to 4.000 s. [Shot 2] At 00:03.500, x")
        manager = FakeManager()
        run = h3_chain.LunaH3Chain().run
        for step, media, want in ((0, '{"settings": {"overlap": 39}}', "00:03.000"), (1, '{"settings": {"overlap": 39}}', "00:03.917"),
                                  (1, '{"audio": [{"file": "s", "overlap": 90}]}', "00:06.042"), (1, "{}", "00:03.208"),
                                  (1, "broken", "00:03.000")):
            out = run(manager, 3, 1, True, prompt=self.graph(step, media), unique_id="10", prompts=text)
            self.assertIn(want, out[5], (step, media))
        out = run(manager, 3, 1, True, prompt=self.graph(1, '{"settings": {"overlap": 39}}'), unique_id="10",
                  prompts="a\n--- fresh\n" + text)
        self.assertIn("00:03.000", out[5], "a fresh clip has no hidden start")
        out = run(manager, 3, 1, True, prompt=self.graph(1, '{"settings": {"overlap": 39}}', "Other"), unique_id="10", prompts=text)
        self.assertIn("00:03.000", out[5])

    def test_the_writer_is_told_what_is_already_filmed(self):
        media = '{"settings": {"overlap": 39}}'
        manager, run = FakeManager(), h3_chain.LunaH3Chain().run
        text = "a\n--- picture 2\nb\n--- fresh, picture 3\nc\n---\nd"
        said = [run(manager, 4, 1, False, prompt=self.graph(k, media), unique_id="10", prompts=text)[7] for k in range(4)]
        self.assertIn("seen from 0.92 s", said[1])
        self.assertIn("come after 1.62 s", said[1])
        self.assertIn("goes to its own start picture", said[1])
        self.assertIn("The next clip is a new scene.", said[1])
        self.assertIn("starts a new scene with a cut", said[2])
        self.assertIn("opens, at 0.00 s, exactly on its own start picture", said[2])
        self.assertIn("End every spoken word before 5.17 s", said[2])
        self.assertNotIn("already filmed", said[2])
        self.assertNotIn("start picture", said[3])
        self.assertNotIn("spoken word", run(manager, 4, 1, True, prompt=self.graph(2, media), unique_id="10", prompts=text)[7])

    def test_prompts_win_and_the_last_one_repeats(self):
        got = [self.chain(k, clips=4, prompts="one\n---\ntwo", first_prompt="a", later_prompt="b")[5] for k in range(4)]
        self.assertEqual(got, ["one", "two", "two", "two"])

    def test_without_prompts_first_and_later_as_before(self):
        got = [self.chain(k, first_prompt="a", later_prompt="b")[5] for k in range(3)]
        self.assertEqual(got, ["a", "b", "b"])
        blocked = self.chain(0)[5]
        self.assertIsInstance(blocked, h3_chain.ExecutionBlocker)
        self.assertIn("no prompt for clip 1", blocked.message, "it says so instead of doing nothing")

    def test_a_count_that_does_not_fit_is_said_once(self):
        import contextlib
        import io as _io
        for text, word in (("one\n---\ntwo", "clips 2 to 3"), ("1\n---\n2\n---\n3\n---\n4", "prompts 4 to 4")):
            out = _io.StringIO()
            with contextlib.redirect_stdout(out):
                for step in range(3):
                    self.chain(step, prompts=text)
            self.assertEqual(out.getvalue().count(word), 1, out.getvalue())

    def test_context_names_the_place_and_the_clip_before(self):
        first, second, third = (self.chain(k, prompts="she walks\n---\nshe turns\n---\nshe stops")[7] for k in range(3))
        self.assertIn("clip 1 of 3", first)
        self.assertNotIn("The clips before", first)
        self.assertTrue(second.endswith("The clips before:\nClip 1: she walks"))
        self.assertIn("no fade out", second)
        self.assertIn("one single shot", first)
        self.assertTrue(third.endswith("The clips before:\nClip 1: she walks\nClip 2: she turns"), "clip 1 says who she is")
        self.assertNotIn("first picture", third, "no picture goes with it here")
        self.assertNotIn("no fade out", third)
        self.assertEqual(self.chain(0, clips=1, prompts="alone")[7], "")


    def test_a_long_story_keeps_the_first_clip_and_the_last(self):
        texts = [f"{k}" + "x" * 900 for k in range(9)]
        out = h3_chain.clip_context(9, 10, 8.0, texts, False)
        self.assertIn("Clip 1: 0x", out)
        self.assertIn("Clip 9: 8x", out)
        self.assertNotIn("Clip 2: 1x", out)
        self.assertLess(len(out), 4500)

    def test_the_last_frame_of_the_clip_before_goes_to_the_writer(self):
        manager = FakeManager()
        for k in range(3):
            out = self.chain(k, name="film", prompts="a", manager=manager)
            if k:
                self.assertEqual(tuple(out[8].shape), (1, 4, 4, 3))
                self.assertAlmostEqual(float(out[8].mean()), 0.2, places=2)
                self.assertIn("last frame of the clip before", out[7])
            else:
                self.assertIsNone(out[8])
            saved = self.whole(out, float(k))[0]
            images = torch.full((FRAMES, 4, 4, 3), 0.9)
            images[-1] = 0.2
            join(out[0], images, {"waveform": torch.zeros(1, 1, 282000), "sample_rate": 48000}, saved)
        self.assertIsNone(self.chain(1, prompts="a")[8], "without a name there is no folder to read")
        self.assertIsNone(self.chain(1, name="film", prompts="a\n--- fresh\nb", manager=manager)[8])


class CarryOnTests(ChainCase):
    def test_the_name_on_the_chain_is_the_one_used(self):
        out = self.chain(0, name="my film")
        path = self.whole(out, 1.0)[0][0]
        self.assertEqual(os.path.basename(os.path.dirname(path)), "my film")
        latent = cont(self.chain(1, name="my film")[0], locked_song(av(0.0)), "other", False)[0]
        self.assertTrue(torch.all(latent["samples"].unbind()[0][:, :, :12] == 1.0))
        with self.assertRaisesRegex(ValueError, "letters"):
            self.chain(0, name="../x")

    def make(self, count, clips=4):
        for k in range(count):
            self.whole(self.chain(k, clips=clips, name="film"), float(k + 1))

    def test_a_stopped_run_goes_on_from_the_disk(self):
        self.make(2)
        manager, seen = FakeManager(), []
        for step in range(4):
            out = self.chain(step, clips=4, name="film", carry_on=True, prompts="1\n---\n2\n---\n3\n---\n4",
                             manager=manager)
            chain = out[0]
            seen.append(chain["reuse"])
            if chain["reuse"]:
                self.assertIsInstance(out[5], h3_chain.ExecutionBlocker, "no prompt is written for a clip from disk")
                self.assertEqual(h3_chain.LunaH3ChainRemember().check_lazy_status(
                    chain, overlap=39, latent=None, low_res_latent=None, name="t"), [], "the sampler is not asked")
                saved, latent = rem(chain, None, "t")
                video, audio = latent["samples"].unbind()
                self.assertTrue(torch.all(video == step + 1.0) and torch.all(audio == step + 1.25))
            else:
                self.assertEqual(out[5], str(step + 1))
                self.assertEqual(h3_chain.LunaH3ChainRemember().check_lazy_status(
                    chain, overlap=39, latent=None, low_res_latent=None), ["latent", "low_res_latent"])
                head = cont(chain, locked_song(av(0.0)), "t", False)[0]["samples"].unbind()[0][:, :, :12]
                self.assertTrue(torch.all(head == float(step)), "the new clip starts with the saved end before it")
                self.whole(out, float(step + 1))   # its own clip lands on the disk and must not count as made
        self.assertEqual(seen, [True, True, False, False])
        self.assertFalse(os.path.isdir(os.path.join(self.tmp.name, "luna_h3_chain", "film.previous")))

    def test_a_new_video_stopped_in_its_first_clip_does_not_bring_the_old_one_back(self):
        self.make(3, clips=3)
        self.chain(0, clips=3, name="film")                       # a new video, stopped before anything was kept
        self.assertEqual(h3_chain.made_clips("film"), 0)
        self.assertFalse(self.chain(0, clips=3, name="film", carry_on=True)[0]["reuse"])
        kept = os.path.join(self.tmp.name, "luna_h3_chain", "film.previous", "whole_0002.latent")
        self.assertTrue(os.path.isfile(kept))
        self.chain(0, clips=3, name="film")                       # once more: the old clips are still there
        self.assertTrue(os.path.isfile(kept))

    def test_all_made_only_joins_again(self):
        self.make(3, clips=3)
        manager = FakeManager()
        self.assertEqual([self.chain(k, name="film", carry_on=True, manager=manager)[0]["reuse"] for k in range(3)],
                         [True] * 3)
        self.assertTrue(manager.has_closed_inputs)

    def test_clips_already_made_keeps_fewer(self):
        self.make(3)
        manager = FakeManager()
        got = [self.chain(k, clips=4, name="film", carry_on=True, clips_already_made=1, manager=manager)[0]["reuse"]
               for k in range(4)]
        self.assertEqual(got, [True, False, False, False])
        with self.assertRaisesRegex(ValueError, "only 3 whole clip"):
            self.chain(0, clips=6, name="film", carry_on=True, clips_already_made=5)
        # More clips kept than the video has is not an error: the video is the first `clips`.
        self.assertTrue(self.chain(0, clips=2, name="film", carry_on=True, clips_already_made=3)[0]["reuse"])

    def test_a_clip_made_again_takes_the_later_ones_out(self):
        # Clips 1-4 made; clip 3 made again and the run stopped there. The old clip 4 carried on from the old clip 3.
        self.make(4)
        manager = FakeManager()
        for k in range(3):
            out = self.chain(k, clips=4, name="film", carry_on=True, clips_already_made=2, manager=manager)
            rem(out[0], None, "t") if out[0]["reuse"] else self.whole(out, 30.0)
        self.assertEqual(h3_chain.made_clips("film"), 3)
        folder = os.path.dirname(h3_chain.ending_path("film", 0))
        self.assertEqual(sorted(os.listdir(os.path.join(folder, "replaced"))),
                         ["clip_0002.latent", "clip_0003.latent", "whole_0002.latent", "whole_0003.latent"])

    def test_nothing_on_disk_is_a_new_video_and_a_half_clip_does_not_count(self):
        self.assertFalse(self.chain(0, name="film", carry_on=True)[0]["reuse"])
        self.make(2)
        os.remove(h3_chain.whole_path("film", 1))
        self.assertEqual(h3_chain.made_clips("film"), 1)
        with self.assertRaisesRegex(ValueError, "needs name"):
            self.chain(0, carry_on=True)

    def test_the_ending_is_written_again_for_another_overlap(self):
        self.make(1)
        manager = FakeManager()
        rem(self.chain(0, name="film", carry_on=True, overlap=90, manager=manager)[0], None, "t")
        latent = cont(self.chain(1, name="film", carry_on=True, overlap=90, manager=manager)[0],
                      locked_song(av(0.0)), "t", False)[0]
        self.assertTrue(torch.all(latent["samples"].unbind()[0][:, :, :h3_chain.video_steps(90)] == 1.0))

    def test_a_decode_from_the_sampler_is_said_and_not_blocked_in_silence(self):
        self.make(1)
        graph = prompt_for(0)
        graph["20"] = {"class_type": "Luna-H3-ChainRemember", "inputs": {"chain": ["10", 0], "latent": ["30", 0]}}
        graph["21"] = {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0]}}

        def queue():
            return h3_chain.LunaH3Chain().run(FakeManager(), 2, 1, True, prompt=graph, unique_id="10", prompts="a", name="film",
                                              carry_on=True)
        with self.assertRaisesRegex(ValueError, "wire it to the decode"):
            queue()
        graph["21"]["inputs"]["samples"] = ["20", 1]
        self.assertTrue(queue()[0]["reuse"])

    def test_a_clip_on_disk_must_start_as_its_prompt_says(self):
        for made, now, said in (("a\n---\nb", "a\n--- fresh\nb", "carries on, its prompt now says --- fresh"),
                                ("a\n--- fresh\nb", "a\n---\nb", "starts fresh, its prompt now says it carries on")):
            for k in range(2):
                self.whole(self.chain(k, name="film", prompts=made), float(k))
            manager = FakeManager()
            outs = [self.chain(k, name="film", prompts=now, carry_on=True, manager=manager) for k in range(2)]
            rem(outs[0][0], None, "t")
            with self.assertRaisesRegex(ValueError, said):
                rem(outs[1][0], None, "t")

    def test_a_clip_made_for_the_old_join_is_refused(self):
        import safetensors.torch

        self.make(2)
        path = h3_chain.whole_path("film", 1)
        data = {k: v.clone() for k, v in safetensors.torch.load_file(path).items()}
        safetensors.torch.save_file(data, path, metadata={"frames": "141", "overlap": "39"})
        manager = FakeManager()
        outs = [self.chain(k, clips=3, name="film", carry_on=True, manager=manager) for k in range(2)]
        rem(outs[0][0], None, "t")
        with self.assertRaisesRegex(ValueError, "another kind of join"):
            rem(outs[1][0], None, "t")

    def test_adding_clips_the_old_way_is_unchanged(self):
        self.make(2, clips=2)
        out = self.chain(0, clips=2, name="film", clips_already_made=2)
        self.assertEqual((out[0]["clip"], out[0]["first_clip"], out[0]["reuse"], out[2]), (2, 2, False, 3))


class FakeVAE:
    def encode(self, pixels):
        n, h, w, _ = pixels.shape
        return torch.full((1, 24, 1, h // 16, w // 16), float(pixels.mean()))


class ContinueTests(ChainCase):
    """The Builder's way: the lock runs to the end of the clip before, and the start picture stands after it."""

    COND = [[torch.zeros(1, 2, 3), {"minimax_refs": ["sheet"], "minimax_keyframes": ["mine"]}]]

    def setUp(self):
        super().setUp()
        self._upscale = getattr(comfy.utils, "common_upscale", None)
        comfy.utils.common_upscale = lambda x, w, h, how, crop: torch.nn.functional.interpolate(x, (h, w))

    def tearDown(self):
        if self._upscale is None:
            del comfy.utils.common_upscale
        else:
            comfy.utils.common_upscale = self._upscale
        super().tearDown()

    def first_clip(self, overlap=39, locked=True, **kw):
        rng = torch.Generator().manual_seed(1)
        video = torch.rand((1, 24, TOKENS, *FULL), generator=rng)
        low = torch.rand((1, 24, TOKENS, *LOW), generator=rng)
        audio = torch.rand((1, 32, 2, AUDIO), generator=rng)
        both = comfy.nested_tensor.NestedTensor
        rem(self.chain(0, overlap=overlap, locked=locked, **kw)[0], {"samples": both((video, audio))}, "t",
            {"samples": both((low, audio))})
        return video, low, audio

    def test_join_courier_rows_and_single_scene(self):
        from shot_plan import plan_scenes
        script = (Path(__file__).parent / "fixtures" / "shotlist_courier.json").read_text()
        rows = [s["chain"] for s in plan_scenes(script)["scenes"]]
        joiner = h3_chain.LunaH3ChainJoin()
        pictures = []
        master = torch.arange(401 * 4, dtype=torch.float32).reshape(1, 1, -1)
        for i, row in enumerate(rows):
            frames, origin = row["frames"], row["master_start_frame"]
            decoded = torch.arange(origin, origin + frames)
            audio = {"sample_rate": 96, "waveform": master[..., origin * 4:(origin + frames) * 4]}
            path = str(Path(self.tmp.name) / f"clip_{i:04d}.latent")
            h3_chain._save({"sample": torch.zeros(1)}, path, scene_id=row["scene_id"], frames=frames,
                           render_end=origin + frames)
            args = (decoded, audio, [path], row["overlap"])
            single, sound, _ = joiner.join(row, *args)
            length = row["visible_end"] - row["visible_start"]
            start = row["film_start"]
            self.assertTrue(torch.equal(sound["waveform"], master[..., start * 4:(start + length) * 4]))
            self.assertEqual(len(single), length)
            images, track, _ = joiner.join(dict(row, film_run="first"), *args)
            pictures.append(images)
        self.assertTrue(torch.equal(torch.cat(pictures), torch.arange(401)))
        self.assertTrue(torch.equal(track["waveform"], master))
        with self.assertRaisesRegex(ValueError, "missing sound"):
            joiner.join(dict(rows[-1], film_run="later"), *args)

    def test_mixed_film_joins_external_native_and_missing_silent_audio(self):
        from shot_plan import plan_scenes
        script = (Path(__file__).parent / "fixtures" / "shotlist_courier.json").read_text()
        rows = [s["chain"] for s in plan_scenes(script)["scenes"]]
        joiner = h3_chain.LunaH3ChainJoin()
        for index, (mode, rate, channels) in enumerate([("external", 44100, 2), ("native", 32000, 1),
                                                        ("silent", 0, 0)]):
            row = dict(rows[index], sound=mode, mixed_audio=True, film_run="mixed")
            count, origin = row["frames"], row["master_start_frame"]
            path = str(Path(self.tmp.name) / f"clip_{index}.latent")
            h3_chain._save({"sample": torch.zeros(1)}, path, scene_id=row["scene_id"], frames=count,
                           render_end=origin + count)
            audio = None if mode == "silent" else {
                "sample_rate": rate, "waveform": torch.full((1, channels, round(count * rate / 24)), .25)}
            self.assertEqual(joiner.check_lazy_status(row), [] if mode == "silent" else ["audio"])
            _, track, clip = joiner.join(row, torch.arange(count), audio, [path], row["overlap"])
            self.assertEqual(clip["sample_rate"], 48000)
            self.assertEqual(clip["waveform"].shape, (1, 2, (row["visible_end"] - row["visible_start"]) * 2000))
            if mode != "silent":
                self.assertAlmostEqual(float(clip["waveform"][..., 200:-200].mean()), .25, places=3)
        self.assertEqual(track["waveform"].shape, (1, 2, 401 * 2000))
        self.assertEqual(track["waveform"][..., 260 * 2000:].count_nonzero().item(), 0)

    def test_shotlist_courier_uses_its_own_predecessor_and_keeps_external_song(self):
        from shot_plan import plan_scenes
        film = (Path(__file__).parent / "fixtures" / "shotlist_courier.json").read_text(encoding="utf-8")
        a, b, c = [s["chain"] for s in plan_scenes(film)["scenes"]]
        def av_for(row):
            steps = h3_chain.video_steps(row["frames"])
            video = torch.arange(steps).float().reshape(1, 1, steps, 1, 1)
            audio = torch.rand(1, 32, 2, h3_chain.audio_steps(row["frames"]))
            return locked_song({"samples": comfy.nested_tensor.NestedTensor((video, audio))})
        remember = h3_chain.LunaH3ChainRemember().remember
        start = h3_chain.LunaH3ChainContinue().continue_clip
        before, current = av_for(a), av_for(b)
        self.assertIs(start(a, before, "film", False, overlap=0)[0], before)
        with self.assertRaisesRegex(ValueError, "saved ending of A"):
            start(b, current, "film", False, overlap=39)
        remember(a, before, "film", overlap=0)
        out = start(b, current, "film", False, overlap=39)[0]
        v, sound = out["samples"].unbind()
        n = h3_chain.video_steps(39)
        self.assertTrue(torch.equal(v[:, :, :n], before["samples"].unbind()[0][:, :, -n:]))
        self.assertTrue(torch.equal(v[:, :, n:], current["samples"].unbind()[0][:, :, n:]))
        self.assertTrue(torch.all(out["noise_mask"].unbind()[0][:, :, :n] == 0))
        self.assertTrue(torch.equal(sound, current["samples"].unbind()[1]))
        # A carried native scene keeps A's picture but cannot inherit its external music.
        native = {"samples": current["samples"]}
        transitioned = start(dict(b, sound="native"), native, "film", False, overlap=39)[0]
        self.assertTrue(torch.equal(transitioned["samples"].unbind()[1], native["samples"].unbind()[1]))
        self.assertTrue(torch.all(transitioned["noise_mask"].unbind()[1] == 1))
        self.assertTrue(torch.equal(transitioned["samples"].unbind()[0][:, :, :n], v[:, :, :n]))
        # Endings saved before sound mode was recorded use the predecessor in the current script.
        ending = h3_chain._scene_path("film", 0)
        metadata = h3_chain._metadata(ending)
        metadata.pop("sound")
        h3_chain._save(h3_chain._load(ending), ending, **metadata)
        compatible = start(dict(b, sound="native", predecessor_sound="external"), native, "film",
                           False, overlap=39)[0]
        self.assertTrue(torch.equal(compatible["samples"].unbind()[1], native["samples"].unbind()[1]))


        with self.assertRaisesRegex(ValueError, "specifies 39"):
            start(b, current, "film", False, overlap=22)
        for bad in (dict(b, predecessor_id="another"), dict(b, master_start_frame=0)):
            with self.assertRaisesRegex(ValueError, "does not match predecessor"):
                start(bad, current, "film", False, overlap=39)
        fresh = av_for(c)
        self.assertIs(start(c, fresh, "film", False, overlap=0)[0], fresh)

    def clip_2(self, overlap=39, locked=True, **kw):
        made = self.first_clip(overlap, locked)
        latent = locked_song(av(0.0)) if locked else av(0.0)
        return *made, cont(self.chain(1, overlap=overlap, locked=locked)[0], latent, "t", False, **kw)

    def test_the_lock_is_the_whole_end_of_the_clip_before_in_both_passes(self):
        for overlap in (22, 39, 90):
            video, low, _, (latent, low_head, start, positive, positive_low) = self.clip_2(overlap, positive=self.COND)
            got, mask = latent["samples"].unbind()[0], latent["noise_mask"].unbind()[0]
            v_n = h3_chain.video_steps(overlap)
            self.assertTrue(torch.equal(got[:, :, :v_n], video[:, :, -v_n:]))
            self.assertTrue(torch.all(got[:, :, v_n:] == 0))
            self.assertTrue(torch.all(mask[:, :, :v_n] == 0) and torch.all(mask[:, :, v_n:] == 1))
            self.assertTrue(torch.equal(low_head["samples"], low[:, :, -v_n:]))
            self.assertIs(positive, self.COND, "nothing goes into the conditioning")
            self.assertIsNone(positive_low)
            self.assertIsNone(start, "its first frames are locked")

    def test_a_fresh_clip_is_locked_nowhere(self):
        self.first_clip()
        latent = locked_song(av(5.0))
        out = cont(self.chain(1, prompts="a\n--- fresh\nb")[0], latent, "t", True, positive=self.COND)
        self.assertIs(out[0], latent)
        self.assertIsNone(out[1])
        self.assertIs(out[3], self.COND)

    def test_the_sound_is_let_go_only_after_the_cut(self):
        for overlap, steps in ((39, 65), (90, 150), (141, 235)):
            if overlap == 141:
                continue                                         # as long as these clips
            _, _, audio, (latent, *_) = self.clip_2(overlap, locked=False)
            got, mask = latent["samples"].unbind()[1], latent["noise_mask"].unbind()[1]
            self.assertTrue(torch.equal(got[..., :steps], audio[..., -steps:]))
            held = int((mask[0, 0, 0] == 0).sum())
            self.assertEqual(held, steps - 20)
            self.assertGreater(held / 40, (overlap - 17) / 24)
            self.assertTrue(torch.all(mask[..., steps:] == 1) and float(mask[..., steps - 1].max()) < 1)
        # A run that adds clips in a file of its own cuts at the end of the lock: nothing is let go before it.
        self.first_clip(locked=False, name="film")
        out = cont(self.chain(0, clips=1, locked=False, name="film", clips_already_made=1)[0], av(0.0), "t", False)
        mask = out[0]["noise_mask"].unbind()[1]
        self.assertTrue(torch.all(mask[..., :65] == 0) and torch.all(mask[..., 65:] == 1))

    def test_a_locked_song_is_never_copied_over(self):
        # song_locked off on the node, but the latent's sound is locked: the latent wins (the fault of 2026-11-30).
        rem(self.chain(0, locked=False)[0], av(3.0), "t")
        latent = cont(self.chain(1, locked=False)[0], locked_song(av(0.0, audio_fill=8.0)), "t", False)[0]
        audio, mask = latent["samples"].unbind()[1], latent["noise_mask"].unbind()[1]
        self.assertTrue(torch.all(audio == 8.0) and torch.all(mask == 0))

    def pictured(self, text, step=1, **kw):
        self.first_clip()
        image = torch.full((1, 30, 40, 3), 0.5)
        out = cont(self.chain(step, prompts=text)[0], locked_song(av(0.0)), "t", False, first_image=image, vae=FakeVAE(),
                   positive=self.COND, **kw)
        return image, out

    def test_the_start_picture_stands_after_the_lock(self):
        for after, frame in ((0, 39), (24, 63)):
            _, out = self.pictured("a\n--- picture 2\nb", picture_after=after, positive_low=self.COND)
            for cond in (out[3], out[4]):
                mine, kf = cond[0][1]["minimax_keyframes"]
                self.assertEqual((mine, kf["resolved_frame_index"]), ("mine", frame))
                self.assertEqual(tuple(kf["latent"].shape), (1, 24, 1, *FULL))
                self.assertEqual(cond[0][1]["minimax_refs"], ["sheet"], "the references stay")
            self.assertIsNone(out[2])
        self.assertEqual(self.COND[0][1]["minimax_keyframes"], ["mine"], "the wired conditioning is not changed")
        with self.assertRaisesRegex(ValueError, "past the end of the clip"):
            self.pictured("a\n--- picture 2\nb", picture_after=102)

    def test_a_fresh_clip_opens_on_its_picture(self):
        for text, step in (("a\n--- fresh, picture 2\nb", 1), ("--- picture 1\na", 0), ("a", 0)):
            image, out = self.pictured(text, step)
            self.assertEqual(out[3][0][1]["minimax_keyframes"][1]["resolved_frame_index"], 0)
            self.assertIs(out[2], image)
            self.assertTrue(torch.all(out[0]["noise_mask"].unbind()[0] == 1))

    def test_a_picture_wired_for_good_is_clip_1s(self):
        _, out = self.pictured("a\n---\nb")
        self.assertIs(out[3], self.COND)
        _, out = self.pictured("a\n--- fresh\nb")
        self.assertIs(out[3], self.COND)

    def test_a_first_frame_of_image_to_video_moves_out_of_the_lock(self):
        own = [[torch.zeros(1, 2, 3), {"minimax_keyframes": [
            {"resolved_frame_index": 0, "latent": torch.ones(1)}, {"resolved_frame_index": 140, "latent": torch.ones(1)},
            {"resolved_frame_index": 3, "audio_latent": torch.ones(1)}]}]]
        self.first_clip()
        out = cont(self.chain(1)[0], locked_song(av(0.0)), "t", False, positive=own, positive_low=own)
        for cond in (out[3], out[4]):
            self.assertEqual([k["resolved_frame_index"] for k in cond[0][1]["minimax_keyframes"]], [39, 140, 3])
        self.assertEqual(own[0][1]["minimax_keyframes"][0]["resolved_frame_index"], 0)
        # The picture came in through Image to Video already: it is not put there twice.
        image = torch.full((1, 30, 40, 3), 0.5)
        for text, frame in (("a\n--- picture 2\nb", 39), ("a\n--- fresh, picture 2\nb", 0)):
            out = cont(self.chain(1, prompts=text)[0], locked_song(av(0.0)), "t", False, positive=own, first_image=image,
                       vae=FakeVAE())
            self.assertEqual([k["resolved_frame_index"] for k in out[3][0][1]["minimax_keyframes"]], [140, 3, frame])
        # Guides set anywhere else are the user's and stay; the named picture comes to them.
        guides = [[torch.zeros(1, 2, 3), {"minimax_keyframes": [
            {"resolved_frame_index": 12, "latent": torch.ones(1, 24, 1, 2, 2)},
            {"resolved_frame_index": 0, "latent": torch.ones(1, 24, 12, 2, 2)},
            {"resolved_frame_index": 60, "latent": torch.ones(1, 24, 1, 2, 2)}]}]]
        for text, frame in (("a\n--- picture 2\nb", 63), ("a\n--- fresh, picture 2\nb", 0)):
            out = cont(self.chain(1, prompts=text)[0], locked_song(av(0.0)), "t", False, positive=guides, first_image=image,
                       vae=FakeVAE(), picture_after=24)
            self.assertEqual([k["resolved_frame_index"] for k in out[3][0][1]["minimax_keyframes"]], [12, 0, 60, frame])
        self.assertIs(cont(self.chain(1)[0], locked_song(av(0.0)), "t", False, positive=guides)[3], guides)

    def test_a_picture_that_cannot_be_used_says_so(self):
        import contextlib
        import io as _io
        self.first_clip()
        chain, image = self.chain(1, prompts="a\n--- picture 2\nb")[0], torch.full((1, 30, 40, 3), 0.5)
        for kw, word in ((dict(positive=self.COND), "wire Luna-H3-AssetLoader start_picture"),
                         (dict(first_image=image), "must go through this node")):
            out = _io.StringIO()
            with contextlib.redirect_stdout(out):
                cont(chain, locked_song(av(0.0)), "t", False, **kw)
            self.assertIn(word, out.getvalue())
        with self.assertRaisesRegex(ValueError, "connect the video VAE"):
            cont(chain, locked_song(av(0.0)), "t", False, first_image=image, positive=self.COND)

    def test_clip_1_hands_everything_on(self):
        latent = locked_song(av(1.0))
        out = cont(self.chain(0)[0], latent, "t", True, positive=self.COND)
        self.assertIs(out[0], latent)
        self.assertIs(out[3], self.COND)
        self.assertIsNone(out[4], "the Sampler takes positive")


class VersionedTakeTests(ChainCase):
    def setUp(self):
        super().setUp()
        from shot_plan import plan_scenes

        script = (Path(__file__).parent / "fixtures" / "shotlist_courier.json").read_text()
        self.rows = [scene["chain"] for scene in plan_scenes(script)["scenes"]]
        self.root = Path(self.tmp.name)
        store = Mock()
        store.folder.side_effect = lambda film, take: self.root / film / take
        store.publish.side_effect = lambda take, row: (store.folder(take["film_id"], take["id"]) / "take.json").write_text("{}")
        self.enterContext(patch.object(h3_chain, "_take_store", return_value=store))
        paths = ModuleType("folder_paths")
        paths.get_temp_directory = lambda: str(self.root / "temp")
        self.enterContext(patch.dict(sys.modules, {"folder_paths": paths}))
        self.preview = self.enterContext(patch.object(h3_chain, "_preview_take"))
        self.preview.side_effect = lambda folder, *args: (folder / "preview.mp4").write_bytes(b"preview")
        self.remember = h3_chain.LunaH3ChainRemember()
        self.joiner = h3_chain.LunaH3ChainJoin()

    def candidate(self, index, uid, value, predecessor=None, first_id=None):
        take = {"id": uid, "film_id": "test", "mode": "render", "predecessor": predecessor, "first_id": first_id}
        row = dict(self.rows[index], take=take)
        frames = row["frames"]
        video = torch.full((1, 2, h3_chain.video_steps(frames), 2, 2), float(value))
        audio = torch.full((1, 2, 1, h3_chain.audio_steps(frames)), float(value))
        latent = {"samples": comfy.nested_tensor.NestedTensor((video, audio))}
        low = {"samples": video[:, :, :, :1, :1].clone()}
        saved, _ = self.remember.remember(row, latent, low_res_latent=low, overlap=row["overlap"])
        clip = {"waveform": torch.full((1, 1, frames * 4), float(value)), "sample_rate": 96}
        images = torch.full((frames, 8, 8, 3), float(value))
        self.joiner.join(row, images, clip, saved, row["overlap"])
        return row, saved, images, latent

    def test_selected_parent_and_saved_reuse_are_read_only(self):
        self.candidate(0, "A1", 1)
        row, saved, images, latent = self.candidate(0, "A2", 2)
        b, _, _, current = self.candidate(1, "B", 3, predecessor="A1", first_id="A1")
        out, low, *_ = h3_chain.LunaH3ChainContinue().continue_clip(
            b, locked_song(current), "unused", True, overlap=b["overlap"])
        head = h3_chain.video_steps(b["overlap"])
        self.assertTrue(torch.all(out["samples"].unbind()[0][:, :, :head] == 1))
        self.assertTrue(torch.all(low["samples"] == 1))
        replay = dict(row, take=dict(row["take"], mode="reuse"))
        self.assertEqual(self.remember.check_lazy_status(replay, latent=None, low_res_latent=None), [])
        self.assertEqual(self.joiner.check_lazy_status(replay, audio=None), [])
        folder = Path(saved[0]).parent
        original = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.iterdir()}
        restored, av = self.remember.remember(replay, overlap=row["overlap"])
        self.assertEqual(restored, saved)
        self.assertTrue(torch.equal(av["samples"].unbind()[0], latent["samples"].unbind()[0]))
        self.assertIn("low_video", h3_chain._load(str(folder / "whole.latent")))
        _, track, clip = self.joiner.join(replay, images, None, saved, row["overlap"])
        self.assertTrue(torch.all(track["waveform"] == 2))
        self.assertTrue(torch.equal(clip["waveform"], track["waveform"]))
        self.assertEqual(original, {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.iterdir()})
        with self.assertRaisesRegex(ValueError, "already published"):
            self.remember.remember(row, latent, overlap=row["overlap"])

    def test_failed_preview_never_publishes_or_overwrites_a_ready_take(self):
        self.candidate(0, "ready", 1)
        self.preview.side_effect = RuntimeError("preview failed")
        with self.assertRaisesRegex(RuntimeError, "preview failed"):
            self.candidate(0, "sibling", 2)
        self.assertFalse((self.root / "test" / "sibling" / "take.json").exists())
        self.assertTrue((self.root / "test" / "ready" / "preview.mp4").is_file())
        self.assertTrue((self.root / "test" / "ready" / "take.json").is_file())

    def test_final_fade_can_cross_rows_and_preserves_preview_for_single_scene(self):
        a = dict(scene=1, scenes=2, fps=24, film_run="first")
        b = dict(a, scene=2, audio_fade_frames=3)
        one = {"sample_rate": 48, "waveform": torch.ones(1, 2, 4)}
        two = {"sample_rate": 48, "waveform": torch.full((1, 2, 4), 2.)}
        h3_chain._film_audio(a, one, self.root)
        h3_chain._film_audio(dict(a, film_run="second"), two, self.root)
        track = h3_chain._film_audio(b, one, self.root)["waveform"]
        self.assertTrue(torch.allclose(track[0, 0], torch.tensor([1, 1, 1, .8, .6, .4, .2, 0])))
        self.assertEqual(h3_chain._film_audio(dict(b, film_run="second"), one, self.root)["waveform"][0,0,0], 2)
        solo = h3_chain._film_audio(dict(a, scenes=1, audio_fade_frames=1), one, self.root)
        self.assertEqual(solo["waveform"][0, 0].tolist(), [1., 1., 1., 0.])
        self.assertEqual(one["waveform"][0, 0].tolist(), [1., 1., 1., 1.])


class JoinedVideoTests(ChainCase):
    SR = 48000

    def run_chain(self, clips=3, overlap=39, times=1, picture=None, wave=None, locked=True, frames=FRAMES, prompts="a"):
        """The whole chain through ChainJoin -> (frames as one tensor, sound, sound of the clips one by one)."""
        manager, pictures, sounds = FakeManager(frames), [], []
        for k in range(clips):
            out = self.chain(k, clips=clips, overlap=overlap, locked=locked, manager=manager, prompts=prompts)
            saved = rem(out[0], av(float(k)), "t")[0]
            count = (frames - 1) * times + 1
            begin = k * frames - out[0]["joins"] * overlap                            # where Luna-H3-AssetLoader puts it
            t = begin + torch.arange(count, dtype=torch.float32) / times             # H3 frame numbers of the video
            images = picture(k, t) if picture else (t / 1000).reshape(-1, 1, 1, 1).expand(-1, 4, 4, 3).clone()
            n = round(frames / 24 * self.SR)
            at = round(begin / 24 * self.SR) + torch.arange(n, dtype=torch.float32)
            sound = wave(k, at) if wave else (at / 1e6).reshape(1, 1, -1)
            got, whole, clip = join(out[0], images, {"waveform": sound, "sample_rate": self.SR}, saved)
            pictures.append(got.clone())
            sounds.append(clip["waveform"])
            self.assertAlmostEqual(clip["waveform"].shape[-1], got.shape[0] / 24 / times * self.SR, delta=1)
        return torch.cat(pictures), whole["waveform"], sounds

    def test_no_frame_is_lost_or_doubled(self):
        for times in (1, 2, 3):
            for overlap in (39, 90):
                with self.subTest(times=times, overlap=overlap):
                    video, sound, sounds = self.run_chain(overlap=overlap, times=times)
                    total = FRAMES + 2 * (FRAMES - overlap)
                    self.assertEqual(video.shape[0], (total - 1) * times + 1)
                    want = torch.arange(video.shape[0], dtype=torch.float32) / times / 1000
                    self.assertTrue(torch.allclose(video[:, 0, 0, 0], want, atol=1e-3))
                    # The sound: one sample per sample of the song, and as long as the picture.
                    self.assertAlmostEqual(sound.shape[-1], video.shape[0] / 24 / times * self.SR, delta=3)
                    self.assertTrue(torch.allclose(sound[0, 0], torch.arange(sound.shape[-1]) / 1e6, atol=2e-6))
                    self.assertEqual(sum(x.shape[-1] for x in sounds), sound.shape[-1])

    def test_the_cut_lies_17_frames_inside_the_lock(self):
        # Which clip every frame of the video comes from: clip k's frames are k + (its own frame number) / 1000.
        def picture(k, t):
            own = torch.arange(t.shape[0], dtype=torch.float32)
            return (k + own / 1000).reshape(-1, 1, 1, 1).expand(-1, 4, 4, 3).clone()

        for overlap in (22, 39, 90):
            video, _, _ = self.run_chain(clips=2, overlap=overlap, picture=picture)
            line = video[:, 0, 0, 0]
            before, after = line[line < 1], line[line >= 1]
            self.assertAlmostEqual(float(before[-1]), (FRAMES - 18) / 1000, places=4)
            self.assertAlmostEqual(float(after[0]), 1 + (overlap - 17) / 1000, places=4)
            self.assertAlmostEqual(float(after[-1]), 1 + (FRAMES - 1) / 1000, places=4)

    def test_a_fresh_clip_is_cut_to_and_the_song_runs_on(self):
        for times in (1, 2):
            video, sound, _ = self.run_chain(clips=4, times=times, prompts="a\n---\nb\n--- fresh\nc\n---\nd")
            # 141 + 102 + 141 + 102 frames; interpolated, the clip before the cut holds its last frame, so the song fits.
            total = 2 * FRAMES + 2 * (FRAMES - 39)
            self.assertEqual(video.shape[0], (total - 1) * times + 1)
            self.assertTrue(torch.allclose(sound[0, 0], torch.arange(sound.shape[-1]) / 1e6, atol=2e-6), times)
            if times == 1:
                self.assertTrue(torch.allclose(video[:, 0, 0, 0], torch.arange(total) / 1000, atol=1e-3))
                self.assertTrue(torch.allclose(sound[0, 0], torch.arange(sound.shape[-1]) / 1e6, atol=2e-6))

    def test_clips_added_to_a_stopped_video_lose_no_frame(self):
        # 5 clips asked for, stopped after clip 2: clip 2 was shown short, so the added file takes its last 17 frames too.
        def run(clips, stop, **kw):
            manager, counts = FakeManager(), []
            for k in range(clips if stop is None else stop):
                out = self.chain(k, clips=clips, name="film", manager=manager, **kw)
                saved = self.whole(out, float(k))[0]
                got, _, _ = join(out[0], torch.zeros((FRAMES, 4, 4, 3)),
                                 {"waveform": torch.zeros(1, 1, 282000), "sample_rate": self.SR}, saved)
                counts.append(got.shape[0])
            return sum(counts)
        self.assertEqual(run(5, 2) + run(1, None, clips_already_made=2), 3 * FRAMES - 2 * 39)
        self.assertEqual(run(2, None) + run(1, None, clips_already_made=2), 3 * FRAMES - 2 * 39, "and after a finished one")

    def test_clips_are_added_only_where_the_song_goes_on(self):
        for k in range(3):
            self.whole(self.chain(k, clips=3, name="film", prompts="a\n---\nb\n--- fresh\nc"), float(k))
        add = dict(clips=1, name="film", clips_already_made=3)
        good = self.chain(0, prompts="a\n---\nb\n--- fresh\nc\n---\nd", **add)[0]
        cont(good, locked_song(av(0.0)), "t", False)
        with self.assertRaisesRegex(ValueError, "clip 3 on disk starts fresh"):
            cont(self.chain(0, prompts="d", **add)[0], locked_song(av(0.0)), "t", False)
        with self.assertRaisesRegex(ValueError, "clip 2 on disk carries on with an overlap of 39 frames, now it is 22"):
            cont(self.chain(0, prompts="a\n---\nb\n--- fresh\nc\n---\nd", overlap=22, **add)[0], locked_song(av(0.0)), "t", False)

    def test_two_fresh_sounds_meet_without_a_click(self):
        def wave(k, at):
            return (torch.ones_like(at) * (0.4 if k % 2 == 0 else -0.4)).reshape(1, 1, -1)
        _, sound, _ = self.run_chain(clips=2, wave=wave, locked=False, prompts="a\n--- fresh\nb")
        self.assertLess(float((sound[..., 1:] - sound[..., :-1]).abs().max()), 0.005)
        self.assertEqual(sound.shape[-1], round(2 * FRAMES / 24 * self.SR))

    def test_the_decoded_frames_are_not_written_to(self):
        seen = []

        def picture(k, t):
            seen.append(torch.full((t.shape[0], 4, 4, 3), 0.4 + 0.02 * k))
            return seen[-1]
        self.run_chain(picture=picture)
        for k, images in enumerate(seen):
            self.assertTrue(torch.all(images == images[0, 0, 0, 0]), k)

    def test_h3_sound_keeps_its_level_over_the_joins(self):
        # Core's audio decode divides each clip by its own level; the join puts it back.
        def wave(k, at):
            return (torch.sin(at * 2 * 3.14159265 * 440 / self.SR) * 0.4 * (0.6 ** k)).reshape(1, 1, -1)
        _, sound, _ = self.run_chain(wave=wave, locked=False)
        third = sound.shape[-1] // 3
        levels = [h3_chain._rms(sound[..., k * third:(k + 1) * third]) for k in range(3)]
        self.assertAlmostEqual(levels[0], levels[2], delta=0.01)
        _, song, _ = self.run_chain(wave=wave, locked=True)
        self.assertGreater(h3_chain._rms(song[..., :third]), 1.5 * h3_chain._rms(song[..., 2 * third:]),
                           "a song is never touched")

    def test_matched_levels_never_clip(self):
        # Clip 2 came out of the decode at half its level: put back, its loud end is past full scale.
        def wave(k, at):
            x = torch.sin(at * 2 * 3.14159265 * 440 / self.SR) * 0.5 * (0.5 ** k)
            x[-self.SR:] *= 1.0 + 1.5 * k
            return x.reshape(1, 1, -1)
        _, sound, _ = self.run_chain(clips=2, wave=wave, locked=False)
        self.assertAlmostEqual(float(sound.abs().max()), 1.0, places=3)

    def test_the_sound_does_not_click_at_a_join(self):
        def wave(k, at):
            return (torch.ones_like(at) * (0.1 if k % 2 == 0 else -0.1)).reshape(1, 1, -1)
        _, sound, _ = self.run_chain(wave=wave, locked=True)
        self.assertLess(float((sound[..., 1:] - sound[..., :-1]).abs().max()), 0.001)

    def test_clips_of_different_lengths(self):
        # Luna-H3-ShotList can give every clip its own length: the length is read from the clip itself.
        manager = FakeManager(FRAMES)
        out = self.chain(0, clips=2, manager=manager)
        short = {"samples": comfy.nested_tensor.NestedTensor(
            (torch.zeros((1, 24, h3_chain.video_steps(124), *FULL)), torch.zeros((1, 32, 2, h3_chain.audio_steps(124)))))}
        saved = rem(out[0], short, "t")[0]
        images, _, _ = join(out[0], torch.zeros((124, 4, 4, 3)),
                            {"waveform": torch.zeros(1, 1, 248000), "sample_rate": self.SR}, saved)
        self.assertEqual(images.shape[0], 124 - 17)

    def test_a_tail_of_an_earlier_run_is_not_kept(self):
        self.run_chain(clips=3)
        self.run_chain(clips=2, prompts="a\n--- fresh\nb")
        names = [x for x in os.listdir(os.path.join(self.tmp.name, "luna_h3_chain", "t")) if x.startswith("tail_")]
        self.assertEqual(names, [])

    def test_clips_from_disk_are_cut_by_the_overlap_they_were_made_with(self):
        for k in range(2):
            self.whole(self.chain(k, name="film", locked=False, overlap=39), float(k))
        manager, counts = FakeManager(), []
        for k in range(3):                                         # carried on with 90: clips 1 and 2 keep 39
            out = self.chain(k, name="film", locked=False, overlap=90, carry_on=True, manager=manager)
            saved = (rem(out[0], None, "t") if out[0]["reuse"] else self.whole(out, 2.0))[0]
            got, _, _ = join(out[0], torch.zeros((FRAMES, 4, 4, 3)),
                             {"waveform": torch.zeros(1, 1, 282000), "sample_rate": self.SR}, saved)
            counts.append(got.shape[0])
        self.assertEqual(counts, [FRAMES - 17, FRAMES - 39, FRAMES - 90 + 17])

    def test_another_overlap_is_refused_under_a_song(self):
        for k in range(2):
            self.whole(self.chain(k, name="film", overlap=39), float(k))
        manager = FakeManager()
        rem(self.chain(0, name="film", overlap=90, carry_on=True, manager=manager)[0], None, "t")   # clip 1 shares nothing
        with self.assertRaisesRegex(ValueError, "back to 39"):
            rem(self.chain(1, name="film", overlap=90, carry_on=True, manager=manager)[0], None, "t")

    def test_a_length_that_moves_h3_sound_is_said_once(self):
        import contextlib
        import io as _io
        for frames, locked, said in ((124, False, 1), (192, False, 0), (124, True, 0), (141, False, 0)):
            out, manager = _io.StringIO(), FakeManager(frames)
            with contextlib.redirect_stdout(out):
                for k in range(2):
                    self.chain(k, clips=2, manager=manager, locked=locked, prompts="a")
            self.assertEqual(out.getvalue().count("8 ms"), said, (frames, locked))

    def test_a_clip_from_disk_of_another_length_is_not_put_under_the_song(self):
        for k in range(2):
            self.whole(self.chain(k, name="film"), float(k))
        out = self.chain(0, name="film", carry_on=True, frames=124)
        saved = rem(out[0], None, "t")[0]
        with self.assertRaisesRegex(ValueError, "another clip length"):
            join(out[0], torch.zeros((FRAMES, 4, 4, 3)),
                 {"waveform": torch.zeros(1, 1, 248000), "sample_rate": self.SR}, saved)

    def test_only_one_tail_stays_on_disk(self):
        self.run_chain(clips=5)
        names = [x for x in os.listdir(os.path.join(self.tmp.name, "luna_h3_chain", "t")) if x.startswith("tail_")]
        self.assertEqual(names, ["tail_0003.safetensors"])


# Beside this pack; from a worktree of it, beside the checkout the worktree belongs to.
_META_BATCH = next((p / "Luna-Media-Tools" / "meta_batch.py" for p in Path(__file__).resolve().parents[2:]
                    if (p / "Luna-Media-Tools" / "meta_batch.py").is_file()),
                   Path(__file__).resolve().parents[2] / "Luna-Media-Tools" / "meta_batch.py")


@unittest.skipUnless(_META_BATCH.is_file(), "Luna-Media-Tools is not beside this pack")
class RealLunaMetaBatchTests(unittest.TestCase):
    """The chain on the real Luna-MetaBatch: same socket type, same requeue count, so the chain needs no VHS."""

    @classmethod
    def setUpClass(cls):
        import importlib.util

        spec = importlib.util.spec_from_file_location("luna_meta_batch_under_test", _META_BATCH)
        cls.meta = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.meta)

    def prompt(self, step):
        return {"10": {"class_type": "Luna-H3-Chain", "inputs": {"meta_batch": ["5", 0]}},
                "5": {"class_type": "Luna-MetaBatch", "inputs": {"frames_per_batch": FRAMES, "requeue": step}}}

    def test_three_clips_on_luna_metabatch(self):
        manager = self.meta.LunaMetaBatch()
        for step in range(3):
            prompt = self.prompt(step)
            (handed,) = manager.update_batch(FRAMES, prompt=prompt, unique_id="5")
            out = h3_chain.LunaH3Chain().run(handed, 3, 100, True, prompt=prompt, unique_id="10",
                                             first_prompt="a", later_prompt="b")
            self.assertEqual(out[0]["clip"], step)
            self.assertEqual(out[2], step + 1)
            self.assertEqual(manager.has_closed_inputs, step == 2)
            self.assertEqual(manager.total_frames, 3 * FRAMES)

    def test_fresh_queue_closes_a_file_left_open_by_a_stopped_chain(self):
        manager = self.meta.LunaMetaBatch()
        manager.update_batch(FRAMES, prompt=self.prompt(0), unique_id="5")
        closed = []

        def left_open():
            yield
            closed.append(True)

        handle = left_open()
        next(handle)
        manager.outputs["20"] = ({}, handle)
        manager.update_batch(FRAMES, prompt=self.prompt(0), unique_id="5")
        self.assertEqual(closed, [True])
        self.assertEqual(manager.outputs, {})


if __name__ == "__main__":
    unittest.main()
