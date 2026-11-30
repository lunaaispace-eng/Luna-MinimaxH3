"""Luna-H3-ImageConditioning: Text only and the Edit switch against ComfyUI's own node, the T2I black rows and their
range, the lazy wires, and the lcm default of Luna-H3-ImageSampler that goes with it. CPU only.

Runs with the harness group (it needs ComfyUI in CPU mode, see AGENTS.md › Commands).
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import empty_cond, image_latent, sampler, tiny_h3_image_model  # noqa: E402

import torch  # noqa: E402

from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning  # noqa: E402

import h3_image_conditioning as hic  # noqa: E402
from h3_image_conditioning import EDIT, MODES, T2I, TEXT, LunaH3ImageConditioning, range_text, steps_in  # noqa: E402
from h3_image_sampler import CORE, LunaH3ImageSampler, lcm_sampler  # noqa: E402

WIDTH = 8


class FakeClip:
    """Counts rows the way the H3 encoder does: one per word, and 4 + image rows per picture (label, start, 4, end)."""

    def __init__(self):
        self.calls = []

    def tokenize(self, text, images=(), picture_label="<Picture %d>: ", **kwargs):
        self.calls.append((text, [tuple(i.shape) for i in images], picture_label))
        return text, list(images)

    def encode_from_tokens_scheduled(self, tokens):
        text, images = tokens
        tags, rows = [], []
        for i, image in enumerate(images):
            tags += [1] + [0] * 6
            rows += [[100.0 + i] * WIDTH] * 7
            assert float(image.abs().sum()) == 0.0 or image.mean() != 0
        for j, word in enumerate(text.split()):
            tags.append(1)
            rows.append([float(len(word)) + j] * WIDTH)
        return [[torch.tensor(rows, dtype=torch.float32)[None], {"minimax_token_tags": torch.tensor(tags), "pooled_output": None}]]


class FakeVAE:
    def encode(self, image):
        return torch.full((1, 24, 1, image.shape[1] // 16, image.shape[2] // 16), float(image.mean()))


def run(clip=None, mode=T2I, prompt="a young woman", width=3360, height=5024, start=0.0, end=0.25, **kw):
    out = LunaH3ImageConditioning.execute(clip or FakeClip(), mode, prompt, width, height, start, end, **kw)
    return out.result


class RangeTests(unittest.TestCase):
    def test_the_range_in_steps(self):
        self.assertEqual(steps_in(0.0, 0.1), [1])
        self.assertEqual(steps_in(0.0, 0.25), [1, 2])
        self.assertEqual(steps_in(0.0, 1.0), [1, 2, 3, 4, 5, 6])
        self.assertEqual(steps_in(0.1, 1.0), [2, 3, 4, 5, 6])
        self.assertEqual(steps_in(0.25, 1.0), [3, 4, 5, 6])

    def test_the_readout(self):
        self.assertEqual(range_text(0.0, 0.1), "black picture on step 1 of 6")
        self.assertEqual(range_text(0.0, 0.25), "black picture on steps 1 to 2 of 6")
        self.assertEqual(range_text(0.25, 1.0), "black picture on steps 3 to 6 of 6")
        self.assertEqual(range_text(0.0, 0.0), "no black picture, plain prompt on all 6 steps")

    def test_the_steps_agree_with_comfyuis_own_sampling(self):
        ms = tiny_h3_image_model().get_model_object("model_sampling")
        grid = [float(s) for s in tiny_h3_image_model().get_model_object("diffusion_model").pdd_sigmas]
        for start, end in ((0.0, 0.1), (0.0, 0.25), (0.25, 1.0), (0.1, 1.0), (0.2, 0.6)):
            hi, lo = ms.percent_to_sigma(start), ms.percent_to_sigma(end)
            by_comfy = [i + 1 for i, s in enumerate(grid[:6]) if lo <= s <= hi]
            self.assertEqual(steps_in(start, end), by_comfy, (start, end))


class T2ITests(unittest.TestCase):
    def test_rows_in_front_on_the_range_and_the_plain_prompt_after(self):
        cond, latent, info = run()
        self.assertEqual(len(cond), 2)
        (both, a), (plain, b) = cond
        self.assertEqual(both.shape[1], 7 + 3)
        self.assertEqual(plain.shape[1], 3)
        self.assertTrue(torch.equal(both[:, 7:], plain))                      # the words are untouched
        self.assertEqual(a["minimax_token_tags"].tolist(), [1] + [0] * 6 + [1, 1, 1])
        self.assertEqual(b["minimax_token_tags"].tolist(), [1, 1, 1])
        self.assertEqual((a["start_percent"], a["end_percent"]), (0.0, 0.25))
        self.assertEqual((b["start_percent"], b["end_percent"]), (0.25, 1.0))
        self.assertEqual(tuple(latent["samples"].shape), (1, 24, 1, 314, 210))
        self.assertEqual(info, "T2I, black picture on steps 1 to 2 of 6")

    def test_the_default_range_is_the_plain_prompt_first(self):
        cond, _, info = run(start=hic.DEFAULT_START, end=hic.DEFAULT_END)
        self.assertEqual([(d["start_percent"], d["end_percent"], c.shape[1]) for c, d in cond],
                         [(0.25, 1.0, 7 + 3), (0.0, 0.25, 3)])
        self.assertEqual(info, "T2I, black picture on steps 3 to 6 of 6")

    def test_a_range_in_the_middle_has_the_plain_prompt_on_both_sides(self):
        cond, _, _ = run(start=0.2, end=0.6)
        self.assertEqual([(d["start_percent"], d["end_percent"]) for _, d in cond], [(0.2, 0.6), (0.0, 0.2), (0.6, 1.0)])

    def test_all_steps_is_one_conditioning(self):
        cond, _, _ = run(end=1.0)
        self.assertEqual(len(cond), 1)

    def test_no_range_is_comfyuis_own_prompt(self):
        clip = FakeClip()
        cond, latent, info = run(clip, end=0.0)
        stock, stock_latent = MiniMaxH3ImageConditioning.execute(FakeClip(), "a young woman", 3360, 5024).result
        self.assertEqual(len(clip.calls), 1)                                   # no black picture was encoded
        self.assertTrue(torch.equal(cond[0][0], stock[0][0]))
        self.assertTrue(torch.equal(latent["samples"], stock_latent["samples"]))
        self.assertNotIn("start_percent", cond[0][1])
        self.assertIn("plain prompt", info)

    def test_the_black_picture_is_512_and_alone(self):
        clip = FakeClip()
        run(clip)
        self.assertEqual(clip.calls[1], ("", [(1, 512, 512, 3)], "Picture %d: "))

    def test_wired_pictures_and_vae_are_ignored(self):
        clip = FakeClip()
        cond, _, _ = run(clip, vae=FakeVAE(), images={"image_0": torch.ones(1, 1024, 1024, 3)})
        self.assertNotIn("minimax_refs", cond[0][1])
        self.assertEqual([c[1] for c in clip.calls], [[], [(1, 512, 512, 3)]])

    def test_zero_size_is_4096(self):
        _, latent, _ = run(width=0, height=0)
        self.assertEqual(tuple(latent["samples"].shape), (1, 24, 1, 256, 256))


class TextOnlyTests(unittest.TestCase):
    """MiniMax's own text to image: ComfyUI's own node with no picture, whatever else is wired or set."""

    def test_it_is_comfyuis_own_node_with_no_picture(self):
        clip = FakeClip()
        cond, latent, info = run(clip, mode=TEXT)
        stock, stock_latent = MiniMaxH3ImageConditioning.execute(FakeClip(), "a young woman", 3360, 5024).result
        self.assertEqual([c[1] for c in clip.calls], [[]])                     # one encode, no black picture
        self.assertEqual(len(cond), 1)                                         # every step, no range
        self.assertTrue(torch.equal(cond[0][0], stock[0][0]))
        self.assertEqual(cond[0][1]["minimax_token_tags"].tolist(), stock[0][1]["minimax_token_tags"].tolist())
        self.assertNotIn("start_percent", cond[0][1])
        self.assertTrue(torch.equal(latent["samples"], stock_latent["samples"]))
        self.assertEqual(info, "Text only, the plain prompt on all 6 steps")

    def test_the_hidden_range_changes_nothing(self):
        for start, end in ((0.0, 0.25), (0.0, 1.0), (0.2, 0.6)):
            clip = FakeClip()
            cond, _, _ = run(clip, mode=TEXT, start=start, end=end)
            self.assertEqual((len(cond), len(clip.calls)), (1, 1))

    def test_wired_pictures_and_vae_are_ignored(self):
        clip = FakeClip()
        cond, _, _ = run(clip, mode=TEXT, vae=FakeVAE(), images={"image_0": torch.ones(1, 1024, 1024, 3)})
        self.assertNotIn("minimax_refs", cond[0][1])
        self.assertEqual([c[1] for c in clip.calls], [[]])

    def test_zero_size_is_4096(self):
        _, latent, _ = run(mode=TEXT, width=0, height=0)
        self.assertEqual(tuple(latent["samples"].shape), (1, 24, 1, 256, 256))

    def test_the_names_saved_graphs_hold(self):
        self.assertEqual(MODES, ["Text only", "T2I", "Edit"])


class EditTests(unittest.TestCase):
    def setUp(self):
        self.picture = torch.rand(1, 1024, 1536, 3)

    def test_edit_is_comfyuis_own_node(self):
        prompt = "Keep the woman in <Picture 1>"
        cond, latent, info = run(mode=EDIT, prompt=prompt, vae=FakeVAE(), images={"image_0": self.picture})
        stock, stock_latent = MiniMaxH3ImageConditioning.execute(FakeClip(), prompt, 3360, 5024, vae=FakeVAE(),
                                                                 images={"image_0": self.picture}).result
        self.assertEqual(len(cond), 1)                                         # every step, no range
        self.assertTrue(torch.equal(cond[0][0], stock[0][0]))
        self.assertEqual(cond[0][1]["minimax_token_tags"].tolist(), stock[0][1]["minimax_token_tags"].tolist())
        self.assertTrue(torch.equal(cond[0][1]["minimax_refs"][0]["latent"], stock[0][1]["minimax_refs"][0]["latent"]))
        self.assertTrue(torch.equal(latent["samples"], stock_latent["samples"]))
        self.assertEqual(info, "Edit, 1 picture")

    def test_the_range_changes_nothing(self):
        a = run(mode=EDIT, prompt="<Picture 1>", end=0.25, vae=FakeVAE(), images={"image_0": self.picture})[0]
        b = run(mode=EDIT, prompt="<Picture 1>", end=1.0, vae=FakeVAE(), images={"image_0": self.picture})[0]
        self.assertTrue(torch.equal(a[0][0], b[0][0]))
        self.assertNotIn("start_percent", a[0][1])

    def test_an_empty_loader_counts_as_no_picture(self):
        for images in (None, {}, {"image_0": None}):
            with self.assertRaisesRegex(ValueError, "no picture arrives"):
                run(mode=EDIT, vae=FakeVAE(), images=images)

    def test_no_vae_stops(self):
        with self.assertRaisesRegex(ValueError, "needs the VAE"):
            run(mode=EDIT, images={"image_0": self.picture})

    def test_words_that_name_no_picture_are_reported_and_run(self):
        info = run(mode=EDIT, prompt="make it red", vae=FakeVAE(), images={"image_0": self.picture})[2]
        self.assertIn("names no <Picture 1>", info)

    def test_two_pictures(self):
        info = run(mode=EDIT, prompt="<Picture 1>", vae=FakeVAE(), images={"image_0": self.picture, "image_1": self.picture})[2]
        self.assertEqual(info, "Edit, 2 pictures")


class LazyTests(unittest.TestCase):
    """The wires stay plugged in: Text only and T2I must not load what they carry, Edit must load all of it."""

    def lazy(self, mode, **kw):
        return LunaH3ImageConditioning.check_lazy_status(None, mode, "", 0, 0, 0.0, 0.25, **kw)

    def test_text_only_and_t2i_ask_for_nothing(self):
        for mode in (TEXT, T2I):
            self.assertEqual(self.lazy(mode, vae=None, images={"image_0": (None, "images.image_0")}), [], mode)

    def test_edit_asks_for_every_wire_that_has_not_run(self):
        self.assertEqual(self.lazy(EDIT, vae=None, images={"image_0": (None, "images.image_0"), "image_1": (1, "images.image_1")}),
                         ["vae", "images.image_0"])

    def test_edit_with_nothing_wired_asks_for_nothing(self):
        self.assertEqual(self.lazy(EDIT, images=({}, "images")), [])
        self.assertEqual(self.lazy(EDIT), [])

    def test_the_schema_marks_them_lazy_and_optional(self):
        schema = LunaH3ImageConditioning.GET_SCHEMA()
        by_id = {i.id: i for i in schema.inputs}
        self.assertTrue(by_id["vae"].lazy and by_id["vae"].optional)
        self.assertTrue(by_id["images"].optional and by_id["images"].template.input.lazy)
        self.assertEqual((by_id["start"].default, by_id["end"].default, by_id["mode"].default), (0.25, 1.0, T2I))


class LcmDefaultTests(unittest.TestCase):
    """Luna-H3-ImageSampler with an empty sampler socket is KSampler's lcm; the dial scales the noise lcm puts back."""

    def setUp(self):
        self.model = tiny_h3_image_model()

    def node(self, sampler_obj=None, **kw):
        out = LunaH3ImageSampler.execute(self.model, empty_cond(), image_latent(), sampler_obj, "simple", 6, 7, CORE, **kw)
        return out.args[0]["samples"]

    def test_an_empty_socket_is_lcm(self):
        self.assertTrue(torch.equal(self.node(), self.node(sampler("lcm"))))
        self.assertFalse(torch.equal(self.node(), self.node(sampler("euler"))))

    def test_the_dial_changes_lcm_and_only_lcm(self):
        self.assertFalse(torch.equal(self.node(lcm_noise=0.95), self.node(lcm_noise=1.0)))
        self.assertTrue(torch.equal(self.node(sampler("euler"), lcm_noise=0.5), self.node(sampler("euler"), lcm_noise=1.0)))

    def test_the_dial_is_comfyuis_samplerlcm(self):
        from comfy_extras.nodes_advanced_samplers import SamplerLCM
        stock = SamplerLCM.execute(0.95, 0.95, 0.0).args[0]
        self.assertTrue(torch.equal(self.node(lcm_noise=0.95), self.node(stock)))
        self.assertTrue(torch.equal(self.node(lcm_sampler(1.0)), self.node(sampler("lcm"))))

    def test_the_node_opens_on_the_kept_settings(self):
        by_id = {i.id: i for i in LunaH3ImageSampler.GET_SCHEMA().inputs}
        self.assertEqual((by_id["scheduler"].default, by_id["steps"].default, by_id["lcm_noise"].default), ("h3 grid", 6, 1.0))
        self.assertTrue(by_id["sampler"].optional)
        self.assertIn("lcm_noise", by_id)                                  # the id older graphs and scripts use


if __name__ == "__main__":
    unittest.main()
