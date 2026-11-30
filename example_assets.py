"""The pictures of the example workflows, put where Load Image can find them.

ComfyUI's Load Image reads the `input` folder only. The pictures live in this pack, `example_workflows/assets`; at start
each one that is not in `input` yet is copied there, so an example opens with its picture. A file already there is left
as it is. Nothing here may stop the pack from loading.
"""

from __future__ import annotations

import logging
import os
import shutil

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_workflows", "assets")


def place_assets(input_dir: str, assets_dir: str = ASSETS) -> list[str]:
    """Copy the missing pictures into `input_dir`; returns the names copied."""
    copied = []
    try:
        for name in sorted(os.listdir(assets_dir)):
            source, target = os.path.join(assets_dir, name), os.path.join(input_dir, name)
            if os.path.isfile(source) and not os.path.exists(target):
                os.makedirs(input_dir, exist_ok=True)
                shutil.copyfile(source, target)
                copied.append(name)
    except OSError as error:
        logging.warning("[Luna-MinimaxH3] example pictures not copied to the input folder: %s", error)
    return copied
