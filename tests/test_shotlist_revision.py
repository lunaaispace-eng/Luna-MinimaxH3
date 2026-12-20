"""An approved take covers the picture actually fed into ChainJoin."""
import copy
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shotlist_revision import _card_times, _render_inputs, render_choice, take_rows


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


class ReviewPictureTests(unittest.TestCase):
    def setUp(self):
        self.graph = {
            "1": node("Luna-H3-ShotList"),
            "2": node("VAELoader", vae_name="video.vae"),
            "3": node("MiniMaxH3ReferenceToVideo", vae=["2", 0]),
            "4": node("Luna-H3-ChainRemember", chain=["1", 8], latent=["3", 1]),
            "5": node("LTXVSeparateAVLatent", av_latent=["4", 1]),
            "6": node("VAEDecode", samples=["5", 0], vae=["2", 0]),
            "7": node("Luna-H3-ChainJoin", chain=["1", 8], images=["6", 0])
        }

    def revision(self, graph):
        row = {"sound": "external", "assets": [], "overlap": 0}
        return take_rows({"scenes": [{"chain": row}]}, graph, "1")[0]["render_revision"]

    def test_default_pass_two_audio_preserves_existing_take_revision(self):
        old = _render_inputs("Luna-H3-Sampler", {})
        self.assertEqual(old, _render_inputs("Luna-H3-Sampler", {"audio_from_pass_1": False}))
        self.assertNotEqual(old, _render_inputs("Luna-H3-Sampler", {"audio_from_pass_1": True}))

    def test_browser_and_python_card_seconds_have_the_same_revision_inputs(self):
        card = {"start": 0.0, "duration": 12.5, "id": "mix"}
        browser = _card_times(card, browser=True)
        self.assertIs(type(browser["start"]), int)
        self.assertEqual(repr(_card_times(card)), repr(_card_times(browser)))
        self.assertNotEqual(_card_times(card), _card_times(dict(card, start=0.25)))

    def test_historical_graph_encodings_preserve_only_neutral_inputs(self):
        plan = {"scenes": [{"chain": {"sound": "external", "assets": [], "overlap": 0}}]}
        self.graph["8"] = node("Luna-H3-ChainContinue", latent=["3", 1])
        self.graph["9"] = node("Luna-H3-Sampler", latent_image=["8", 0], audio_from_pass_1=False)
        self.graph["4"]["inputs"]["latent"] = ["9", 0]
        with patch("shotlist_revision._NEUTRAL_INPUTS", {}):
            historical = self.revision(self.graph)
        self.graph["8"]["inputs"]["picture_after"] = 0

        def revisions():
            row = take_rows(plan, self.graph, "1")[0]
            return {row["render_revision"], *row.get("compatible_render_revisions", [])}

        self.assertIn(historical, revisions())
        self.graph["8"]["inputs"]["picture_after"] = 1
        self.assertNotIn(historical, revisions())
        self.graph["8"]["inputs"]["picture_after"] = 0
        self.graph["9"]["inputs"]["audio_from_pass_1"] = True
        self.assertNotIn(historical, revisions())

    def test_browser_numbers_match_validated_graph_without_rounding_seeds(self):
        class Sampler:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"shift": ("FLOAT", {}), "seed": ("INT", {})}}

        registry = SimpleNamespace(NODE_CLASS_MAPPINGS={"Sampler": Sampler})
        with patch.dict(sys.modules, nodes=registry):
            values = _render_inputs("Sampler", {"shift": 12, "seed": (1 << 64) - 1})
        self.assertIs(type(values["shift"]), float)
        self.assertEqual(values["seed"], (1 << 64) - 1)
        self.assertIs(type(values["seed"]), int)

    def test_editing_picture_processing_expires_approval(self):
        original = self.revision(self.graph)
        self.graph["8"] = node("ImageInvert", image=["6", 0])
        self.graph["7"]["inputs"]["images"] = ["8", 0]
        self.assertNotEqual(original, self.revision(self.graph))

    def test_explicit_scene_wire_from_the_row_owner_preserves_approval(self):
        self.graph["8"] = node("Luna-H3-AssetLoader", chain=["1", 8])
        self.graph["3"]["inputs"]["ref_image_0"] = ["8", 10]
        original = self.revision(self.graph)
        self.graph["8"]["inputs"]["shot"] = ["1", 0]
        self.assertEqual(original, self.revision(self.graph))
        self.graph["8"]["inputs"]["shot"] = ["1", 1]
        self.assertNotEqual(original, self.revision(self.graph))

    def test_changing_only_decode_vae_expires_approval(self):
        original = self.revision(self.graph)
        self.graph["8"] = node("VAELoader", vae_name="other.vae")
        self.graph["6"]["inputs"]["vae"] = ["8", 0]
        self.assertNotEqual(original, self.revision(self.graph))

    def test_manual_master_window_does_not_change_driven_row_revision(self):
        self.graph["8"] = node("Luna-H3-AssetLoader", chain=["1", 8])
        self.graph["7"]["inputs"]["audio"] = ["8", 4]
        card = {"id": "mix", "file": "song.wav", "fill": "silence", "start": 0.0, "duration": 0.0}
        row = {"sound": "external", "assets": [{"asset_id": "mix", "role": "master"}], "overlap": 0}
        def revision():
            self.graph["8"]["inputs"]["media_state"] = json.dumps({"audio": [card]})
            with patch("shotlist_revision._media_file", side_effect=lambda path: path):
                return take_rows({"scenes": [{"chain": row}]}, self.graph, "1")[0]["render_revision"]
        approved = revision()
        card.update(shot=3, position="shot", start=23.9, duration=15, song_start=8, at=0, role="lock")
        self.assertEqual(approved, revision())
        card["fill"] = "loop"
        self.assertNotEqual(approved, revision())

    def test_image_function_only_expires_a_take_when_a_render_reads_the_brief(self):
        self.graph["8"] = node("Luna-H3-AssetLoader", chain=["1", 8], image_paths="guitar.png")
        self.graph["3"]["inputs"]["ref_image_0"] = ["8", 10]
        card = {"id": "guitar", "file": "guitar.png"}
        row = {"sound": "silent", "overlap": 0, "assets": [{"asset_id": "guitar", "role": "reference"}]}
        def revision():
            self.graph["8"]["inputs"]["media_state"] = json.dumps({"pictures": [card]})
            with patch("shotlist_revision._media_file", side_effect=lambda path: path):
                return take_rows({"scenes": [{"chain": row}]}, self.graph, "1")[0]["render_revision"]
        approved = revision()
        card["image_function"] = "instrument"
        self.assertEqual(approved, revision())
        self.graph["3"]["inputs"]["prompt"] = ["8", 3]
        reading = revision()
        card["image_function"] = "prop"
        self.assertNotEqual(reading, revision())

    def test_identical_decode_on_a_different_node_number(self):
        original = self.revision(self.graph)
        self.graph["8"] = copy.deepcopy(self.graph["6"])
        self.graph["7"]["inputs"]["images"] = ["8", 0]
        self.assertEqual(original, self.revision(self.graph))


def film_graph():
    """The render route of the film workflow: the canvas, the conditioner, Continue, the sampler, Remember, Join."""
    return {
        "s": node("Luna-H3-ShotListV2"),
        "w": node("Luna-H3-Canvas", width=1920, height=1088),
        "v": node("VAELoader", vae_name="video.vae"),
        "h": node("MiniMaxH3ReferenceToVideo", vae=["v", 0], width=["w", 0], height=["w", 1]),
        "c": node("Luna-H3-ChainContinue", chain=["s", 1], latent=["h", 1], positive=["h", 0]),
        "k": node("Luna-H3-Sampler", positive=["c", 3], latent_image=["c", 0], low_res_head=["c", 1],
                  noise_seed=["s", 6], lora_low="8step.safetensors", lora_high="4step.safetensors", total_steps=12, transition=8),
        "r": node("Luna-H3-ChainRemember", chain=["s", 1], latent=["k", 0], low_res_latent=["k", 1]),
        "j": node("Luna-H3-ChainJoin", chain=["s", 1], saved=["r", 0]),
    }


def rendering(graph, mode, draft="newest", strength=0.3, head=False):
    """The same graph with Luna-H3-Render on the sampler, its head wire off as Draft and Finalize need it."""
    graph = copy.deepcopy(graph)
    if not head:
        graph["k"]["inputs"].pop("low_res_head", None)
    graph["k"]["inputs"]["render"] = ["x", 0]
    graph["x"] = node("Luna-H3-Render", mode=mode, draft=draft, finalize_strength=strength)
    return graph


class RenderChoiceTests(unittest.TestCase):
    """Luna-H3-Render says how a take is made, not which scene it is."""
    PLAN = {"scenes": [{"chain": {"sound": "native", "assets": [], "overlap": n}} for n in (0, 39, 0)]}

    def rows(self, graph):
        return take_rows(self.PLAN, graph, "s")

    def revisions(self, graph):
        return [row["render_revision"] for row in self.rows(graph)]

    def accepted(self, graph, index):
        row = self.rows(graph)[index]
        return {row["render_revision"], *row.get("compatible_render_revisions", [])}

    def test_full_draft_and_finalize_graphs_have_one_revision_per_row(self):
        full = film_graph()
        ordinary = self.revisions(full)
        for other in (rendering(full, "full", head=True), rendering(full, "draft"),
                      rendering(full, "finalize", "20261220-111111-s12", 0.30),
                      rendering(full, "finalize", "20261220-121212-s12", 0.30),
                      rendering(full, "finalize", "20261220-111111-s12", 0.35)):
            self.assertEqual(self.revisions(other), ordinary, other["x"])

    def test_a_fresh_row_does_not_depend_on_the_head_wire(self):
        full = film_graph()
        bare = rendering(full, "full")
        for index in (0, 2):
            self.assertIn(self.revisions(bare)[index], self.accepted(full, index))
            self.assertIn(self.revisions(full)[index], self.accepted(bare, index))

    def test_a_continued_row_still_depends_on_the_head_wire(self):
        full = film_graph()
        bare = rendering(full, "full")
        self.assertNotIn(self.revisions(bare)[1], self.accepted(full, 1))
        self.assertNotIn(self.revisions(full)[1], self.accepted(bare, 1))

    def test_a_head_from_elsewhere_still_counts(self):
        full = film_graph()
        full["k"]["inputs"]["low_res_head"] = ["h", 1]
        self.assertNotIn(self.revisions(film_graph())[0], self.accepted(full, 0))

    def test_a_changed_setting_still_expires_a_final(self):
        final = rendering(film_graph(), "finalize", "20261220-111111-s12")
        made = self.revisions(final)
        for key, field, value in (("k", "lora_high", "other.safetensors"), ("k", "total_steps", 14),
                                  ("k", "lora_low", "other.safetensors"), ("w", "width", 1280)):
            changed = film_graph()
            changed[key]["inputs"][field] = value
            for index in range(3):
                self.assertNotIn(made[index], self.accepted(changed, index), field)

    def test_the_choice_is_read_from_the_node(self):
        full = film_graph()
        self.assertIsNone(render_choice(full, "s"))
        self.assertIsNone(render_choice(rendering(full, "full"), "s"))
        self.assertEqual(render_choice(rendering(full, "draft"), "s"),
                         {"mode": "draft", "draft": "newest", "strength": 0.3, "sampler": "k"})
        self.assertEqual(render_choice(rendering(full, "finalize", "20261220-111111-s12", 0.35), "s"),
                         {"mode": "finalize", "draft": "20261220-111111-s12", "strength": 0.35, "sampler": "k"})

    def test_a_sampler_outside_the_film_has_no_say(self):
        full = film_graph()
        full["k2"] = node("Luna-H3-Sampler", render=["x2", 0])
        full["x2"] = node("Luna-H3-Render", mode="draft", draft="newest", finalize_strength=0.3)
        self.assertIsNone(render_choice(full, "s"))

    def test_render_from_another_node_is_refused(self):
        direct = "Connect Luna-H3-Render directly to Luna-H3-Sampler.render"
        switched = rendering(film_graph(), "finalize", "20261220-111111-s12")
        switched["y"] = node("ComfySwitchNode", on_true=["x", 0])
        switched["k"]["inputs"]["render"] = ["y", 0]
        wired = rendering(film_graph(), "finalize", "20261220-111111-s12")
        wired["x"]["inputs"]["mode"] = ["y", 0]
        for graph in (switched, wired):
            with self.assertRaisesRegex(ValueError, direct):
                render_choice(graph, "s")
            with self.assertRaisesRegex(ValueError, direct):
                self.rows(graph)
