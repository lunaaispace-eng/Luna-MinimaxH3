"""The example workflows' pictures: in the repo, and placed into ComfyUI's input folder without touching what is there."""

import json
import os
import sys
import tempfile
import unittest

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PACK)

from example_assets import ASSETS, place_assets  # noqa: E402

WORKFLOWS = os.path.join(PACK, "example_workflows")


class ExampleAssetsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.input = os.path.join(self.folder.name, "input")

    def test_missing_pictures_are_copied_once(self):
        self.assertEqual(place_assets(self.input), sorted(os.listdir(ASSETS)))
        self.assertEqual(sorted(os.listdir(self.input)), sorted(os.listdir(ASSETS)))
        self.assertEqual(place_assets(self.input), [])

    def test_a_file_already_there_is_left_as_it_is(self):
        os.makedirs(self.input)
        name = sorted(os.listdir(ASSETS))[0]
        path = os.path.join(self.input, name)
        with open(path, "wb") as f:
            f.write(b"the user's own")
        self.assertNotIn(name, place_assets(self.input))
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"the user's own")

    def test_a_missing_folder_stops_nothing(self):
        self.assertEqual(place_assets(self.input, os.path.join(self.folder.name, "nowhere")), [])

    def test_every_picture_an_example_loads_is_in_the_repo(self):
        for name in os.listdir(WORKFLOWS):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(WORKFLOWS, name), encoding="utf-8") as f:
                graph = json.load(f)
            for node in graph["nodes"]:
                if node["type"] in ("LoadImage", "Luna-ImageLoader") and node["widgets_values"][0] not in ("example.png", ""):    # ComfyUI ships example.png
                    self.assertIn(node["widgets_values"][0], os.listdir(ASSETS), name)


if __name__ == "__main__":
    unittest.main()
