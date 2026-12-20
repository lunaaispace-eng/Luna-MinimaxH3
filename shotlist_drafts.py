"""What a ShotList film knows of its drafts (luna_drafts.py): the scene each was made for.

A draft is not a take: it is never in the film's take store, and the newest twenty of all of them stay on disk.
"""
from __future__ import annotations

from importlib import import_module
from uuid import uuid4

if __package__:
    from . import shotlist_takes as takes
else:
    import shotlist_takes as takes


def _files():
    # Keep ShotList planning importable without loading ComfyUI's model code.
    return import_module(".luna_drafts", __package__) if __package__ else import_module("luna_drafts")


def _of_scene(film_id, scene_id):
    return [item for item in _files().list_drafts() if item.get("film_id") == film_id and item.get("scene_id") == scene_id]


def continues(number):
    return f"Scene {number} continues the scene before it. Continue needs Full render."


def begin(film_id, rows, index):
    """What a Draft run carries in place of a take. `rows` are shotlist_revision.draft_rows."""
    row = rows[index]
    scene = row["scene_id"]
    used = {item["seed"] for item in _of_scene(film_id, scene)}
    return {"mode": "draft", "film_id": film_id, "scene_id": scene,
            "render_seed": takes.draft_seed(film_id, rows, index, used),
            "made_for": {"film_id": film_id, "scene_id": scene, "row": takes.content(row)}}
