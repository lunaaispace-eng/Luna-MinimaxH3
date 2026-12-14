"""Registry flag arbitrary-file-read: a path typed into a node opens only the media that node handles.
Absolute paths keep working, but only for a file of the node's media type (ComfyUI's own content-type list).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("comfy_api.latest")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import test_registration  # noqa: E402

import h3_loop  # noqa: E402
import h3_loop_guide as hg  # noqa: E402
import h3_loop_scene as hs  # noqa: E402
import media_paths  # noqa: E402


def _pack(name):
    key = f"Luna_MinimaxH3_under_test.{name}"
    if key not in sys.modules:
        test_registration.load_pack()
    return sys.modules[key]


def _older_comfy(monkeypatch):
    """ComfyUI before its own traversal check: an absolute name resolves to itself, anywhere on disk."""
    import folder_paths

    def resolve(name, default_dir=None):
        name, base = folder_paths.annotated_filepath(name)
        return os.path.abspath(os.path.join(base or default_dir or folder_paths.get_input_directory(), name))

    monkeypatch.setattr(folder_paths, "get_annotated_filepath", resolve)
    monkeypatch.setattr(folder_paths, "exists_annotated_filepath", lambda name: os.path.exists(resolve(name)))


@pytest.fixture
def old_comfy(monkeypatch):
    _older_comfy(monkeypatch)


@pytest.fixture
def files(tmp_path):
    out = {}
    out["png"] = tmp_path / "pic.png"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(out["png"])
    out["txt"] = tmp_path / "secret.txt"
    out["txt"].write_text("private", encoding="utf-8")
    out["noext"] = tmp_path / "hosts"
    out["noext"].write_text("private", encoding="utf-8")
    out["wav"] = tmp_path / "s.wav"
    out["wav"].write_bytes(b"RIFF")
    out["mp4"] = tmp_path / "c.mp4"
    out["mp4"].write_bytes(b"x")
    return out


# ---- the helper

def test_helper_accepts_the_right_kind(files):
    media_paths.require_media(str(files["png"]), ("image",), "Picture", "[T]")
    media_paths.require_media(str(files["wav"]), ("audio",), "Sound", "[T]")
    media_paths.require_media(str(files["mp4"]), ("video", "audio"), "Clip", "[T]")


@pytest.mark.parametrize("key,kinds", [("txt", ("image",)), ("noext", ("image",)), ("png", ("audio",)),
                                       ("wav", ("image", "video"))])
def test_helper_refuses_the_wrong_kind_and_names_the_path(files, key, kinds):
    with pytest.raises(RuntimeError) as err:
        media_paths.require_media(str(files[key]), kinds, "Picture", "[T]")
    assert str(files[key]) in str(err.value)


# ---- Asset Loader pictures

def test_asset_loader_refuses_a_text_file_as_picture(files, old_comfy):
    AL = _pack("asset_loader")
    with pytest.raises(RuntimeError) as err:
        AL._load(str(files["txt"]))
    assert str(files["txt"]) in str(err.value)


def test_asset_loader_still_loads_an_absolute_picture(files, old_comfy):
    AL = _pack("asset_loader")
    tensor, size, _ = AL._load(str(files["png"]))
    assert size == (8, 8)


def test_asset_loader_picture_exists_false_for_a_text_file(files, old_comfy):
    AL = _pack("asset_loader")
    assert AL._picture_exists(str(files["png"]))
    assert not AL._picture_exists(str(files["txt"]))


def test_asset_loader_is_changed_does_not_read_a_text_file(files, old_comfy):
    AL = _pack("asset_loader")
    before = AL.LunaAssetLoader.IS_CHANGED(str(files["txt"]), 1)
    files["txt"].write_text("changed", encoding="utf-8")
    assert AL.LunaAssetLoader.IS_CHANGED(str(files["txt"]), 1) == before


# ---- Reference Loader

def test_reference_loader_validate_refuses_other_media_types(files, old_comfy):
    RL = _pack("h3_reference_loader")
    for key in ("image_1", "video_1", "audio_1"):
        assert isinstance(RL.LunaH3ReferenceLoader.VALIDATE_INPUTS(**{key: str(files["txt"])}), str), key
    assert RL.LunaH3ReferenceLoader.VALIDATE_INPUTS(image_1=str(files["png"])) is True
    assert isinstance(RL.LunaH3ReferenceLoader.VALIDATE_INPUTS(image_1=str(files["wav"])), str)


def test_reference_loader_load_refuses_a_text_file_as_clip_and_sound(files, old_comfy):
    RL = _pack("h3_reference_loader")
    node = RL.LunaH3ReferenceLoader()
    for key in ("video_1", "audio_1"):
        with pytest.raises(RuntimeError) as err:
            node.load(**{key: str(files["txt"])})
        assert str(files["txt"]) in str(err.value)


def test_reference_loader_is_changed_does_not_read_a_text_file(files, old_comfy):
    RL = _pack("h3_reference_loader")
    before = RL.LunaH3ReferenceLoader.IS_CHANGED(image_1=str(files["txt"]))
    files["txt"].write_text("changed", encoding="utf-8")
    assert RL.LunaH3ReferenceLoader.IS_CHANGED(image_1=str(files["txt"])) == before


# ---- the loop family

def test_loop_stage_reference_refuses_a_text_file(files, tmp_path, monkeypatch):
    (tmp_path / "input").mkdir()
    monkeypatch.setattr(h3_loop, "_input_root", lambda: tmp_path / "input")
    with pytest.raises(RuntimeError) as err:
        h3_loop.stage_reference(files["txt"], tmp_path / "run")
    assert str(files["txt"]) in str(err.value)


def test_loop_audio_file_refuses_a_text_file(files):
    with pytest.raises(RuntimeError) as err:
        hs.load_audio_file(files["txt"])
    assert str(files["txt"]) in str(err.value)


def test_loop_guide_readers_refuse_a_text_file(files):
    with pytest.raises(RuntimeError):
        hg.read_image(str(files["txt"]))
    with pytest.raises(RuntimeError):
        hg.read_clip(str(files["txt"]), 5)


def test_loop_check_guides_refuses_a_text_file_before_any_render(files):
    defaults = {"guide_mode": "add_guide", "guide_source": "clip", "guide_length": 5, "guide_frame_idx": 0,
                "guide_audio": False}
    with pytest.raises(RuntimeError):
        hg.check_guides([{"guide_clip": str(files["txt"])}], defaults, "generated")
    defaults["guide_source"] = "images"
    with pytest.raises(RuntimeError):
        hg.check_guides([{"guide_images": [{"path": str(files["txt"]), "frame": 0}]}], defaults, "generated")


# ---- the ComfyUI of today refuses an outside name itself; the nodes must say so clearly, not raise its ValueError

def test_asset_loader_names_the_path_when_comfyui_refuses_it(files):
    AL = _pack("asset_loader")
    with pytest.raises(RuntimeError) as err:
        AL._load(str(files["txt"]))
    assert str(files["txt"]) in str(err.value)
    assert not AL._picture_exists(str(files["txt"]))
    AL.LunaAssetLoader.IS_CHANGED(str(files["txt"]), 1)


def test_reference_loader_names_the_path_when_comfyui_refuses_it(files):
    RL = _pack("h3_reference_loader")
    node = RL.LunaH3ReferenceLoader()
    for key in ("video_1", "audio_1"):
        with pytest.raises(RuntimeError) as err:
            node.load(**{key: str(files["txt"])})
        assert str(files["txt"]) in str(err.value)
    RL.LunaH3ReferenceLoader.IS_CHANGED(image_1=str(files["txt"]))


# ---- audio slots take the video files their own dropdown lists

def test_audio_slots_take_video_files_and_still_refuse_text(files, tmp_path, old_comfy):
    RL = _pack("h3_reference_loader")
    cls = RL.LunaH3ReferenceLoader
    clip = tmp_path / "song_clip.mp4"
    clip.write_bytes(b"x")
    voice = tmp_path / "voice.webm"
    voice.write_bytes(b"x")
    for f in (clip, voice):
        assert cls.VALIDATE_INPUTS(audio_1=str(f)) is True, f
        before = cls.IS_CHANGED(audio_1=str(f))
        f.write_bytes(b"yy")
        assert cls.IS_CHANGED(audio_1=str(f)) != before, f      # tracked: size changed
    assert isinstance(cls.VALIDATE_INPUTS(audio_1=str(files["txt"])), str)
    # the video slot still takes video only, the image slot images only
    assert isinstance(cls.VALIDATE_INPUTS(video_1=str(files["wav"])), str)
    assert isinstance(cls.VALIDATE_INPUTS(image_1=str(clip)), str)


def test_audio_slot_load_gets_past_the_type_check_for_a_video_file(tmp_path, old_comfy, monkeypatch):
    RL = _pack("h3_reference_loader")
    clip = tmp_path / "song_clip.mp4"
    clip.write_bytes(b"x")
    seen = []

    def fake_audio(path, start, seconds):
        seen.append(path)
        return {"waveform": torch.zeros(1, 1, 10), "sample_rate": 48000}, {"seconds": 0.0}

    monkeypatch.setattr(RL, "load_audio", fake_audio)
    try:
        RL.LunaH3ReferenceLoader().load(audio_1=str(clip))
    except RuntimeError as exc:
        assert "refused" not in str(exc), exc
    assert seen == [str(clip)]


# ---- UNC paths are refused before anything touches the disk

UNC = [r"\\server\share\pic.png", "//server/share/pic.png", r"\\?\UNC\server\share\pic.png", r"\\.\pipe\x.png"]


@pytest.mark.parametrize("path", UNC)
def test_unc_paths_are_refused_with_the_path_named(path, monkeypatch):
    import folder_paths

    def boom(*a, **k):
        raise AssertionError("touched the disk")

    monkeypatch.setattr(folder_paths, "get_annotated_filepath", boom)
    monkeypatch.setattr(folder_paths, "exists_annotated_filepath", boom)
    with pytest.raises(RuntimeError) as err:
        media_paths.require_media(path, ("image",), "Picture", "[T]")
    assert path in str(err.value)
    AL = _pack("asset_loader")
    with pytest.raises(RuntimeError) as err:
        AL._load(path)
    assert path in str(err.value)
    assert not AL._picture_exists(path)
    AL.LunaAssetLoader.IS_CHANGED(path, 1)
    RL = _pack("h3_reference_loader")
    for key in ("image_1", "video_1", "audio_1"):
        assert isinstance(RL.LunaH3ReferenceLoader.VALIDATE_INPUTS(**{key: path}), str)
        RL.LunaH3ReferenceLoader.IS_CHANGED(**{key: path})
    for key in ("video_1", "audio_1"):
        with pytest.raises(RuntimeError) as err:
            RL.LunaH3ReferenceLoader().load(**{key: path})
        assert path in str(err.value)
    with pytest.raises(RuntimeError):
        hs.load_audio_file(Path(path))
    with pytest.raises(RuntimeError):
        hg.read_image(path)
    with pytest.raises(RuntimeError):
        hg.read_clip(path, 5)
