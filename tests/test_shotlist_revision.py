"""An approved take covers the picture actually fed into ChainJoin."""
import copy
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shotlist_revision import _render_inputs, take_rows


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

    def test_changing_only_decode_vae_expires_approval(self):
        original = self.revision(self.graph)
        self.graph["8"] = node("VAELoader", vae_name="other.vae")
        self.graph["6"]["inputs"]["vae"] = ["8", 0]
        self.assertNotEqual(original, self.revision(self.graph))

    def test_identical_decode_on_a_different_node_number(self):
        original = self.revision(self.graph)
        self.graph["8"] = copy.deepcopy(self.graph["6"])
        self.graph["7"]["inputs"]["images"] = ["8", 0]
        self.assertEqual(original, self.revision(self.graph))

