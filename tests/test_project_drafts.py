"""Per-film draft isolation with a stand-in tensor store."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


@pytest.fixture
def drafts(tmp_path, monkeypatch):
    torch = types.ModuleType('torch')
    comfy = types.ModuleType('comfy')
    nested = types.ModuleType('comfy.nested_tensor')
    comfy.nested_tensor = nested
    safetensors = types.ModuleType('safetensors')
    tensor_io = types.ModuleType('safetensors.torch')

    def save_file(tensors, path, metadata):
        with Path(path).open('w', encoding='utf-8') as stream:
            json.dump(metadata, stream)

    class Open:
        def __init__(self, path, **kwargs):
            self.path = Path(path)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def metadata(self):
            return json.loads(self.path.read_text(encoding='utf-8'))

    tensor_io.save_file = save_file
    tensor_io.load_file = lambda path: {}
    safetensors.torch = tensor_io
    safetensors.safe_open = Open
    folders = {}
    media = types.ModuleType('project_media')
    media.film_directory = lambda identifier: folders.get(identifier)
    for name, module in {'torch': torch, 'comfy': comfy, 'comfy.nested_tensor': nested,
                         'safetensors': safetensors, 'safetensors.torch': tensor_io,
                         'project_media': media}.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location('isolated_luna_drafts', Path(__file__).resolve().parents[1] / ('luna_drafts.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / 'output'
    output.mkdir()
    monkeypatch.setattr(module, '_output_dir', lambda: str(output))
    monkeypatch.setattr(module, '_now', lambda: 1700000000)
    return module, folders, output


def scene(film):
    return {'film_id': film, 'scene_id': 'scene-1', 'row': {}}


def save(module, film=None, seed=7):
    return module.save_draft((None, {}), {'seed': seed}, scene(film) if film else None)


def test_standalone_unchanged_and_project_list_isolated(drafts, tmp_path):
    module, folders, output = drafts
    film = 'a' * 32
    folders[film] = tmp_path / 'film'
    folders[film].mkdir()
    standalone = save(module)
    project = save(module, film)
    assert module._NAME.fullmatch(standalone)
    assert project.startswith(film + '--')
    assert (output / module.FOLDER / (standalone + '.safetensors')).is_file()
    assert (folders[film] / 'Drafts' / (project + '.safetensors')).is_file()
    assert [item['id'] for item in module.list_drafts()] == [standalone]
    assert [item['id'] for item in module.list_drafts(film)] == [project]
    assert module.resolve(module.NEWEST) == standalone
    assert module.resolve(project) == project
    assert module.load_draft(project)[1]['film_id'] == film
    assert module.draft_scene(project)['film_id'] == film
    assert module.lost() == 0


def test_retention_and_legacy(drafts, tmp_path, monkeypatch):
    module, folders, output = drafts
    monkeypatch.setattr(module, 'KEEP', 2)
    for film in ('a' * 32, 'b' * 32):
        folders[film] = tmp_path / film
        folders[film].mkdir()
        for seed in range(3):
            save(module, film, seed)
        assert len(module.list_drafts(film)) == 2
    for seed in range(3):
        save(module, seed=seed)
    assert len(module.list_drafts()) == 2
    assert module.lost() == 3
    legacy = save(module, 'c' * 32)
    assert not legacy.startswith('c' * 32)
    assert legacy in [item['id'] for item in module.list_drafts('c' * 32)]


def test_traversal_and_cross_film_headers_rejected(drafts, tmp_path):
    module, folders, output = drafts
    first, second = 'a' * 32, 'b' * 32
    for film in (first, second):
        folders[film] = tmp_path / film
        folders[film].mkdir()
    draft = save(module, first)
    for name in ('../escape', '/absolute', first + '--../escape', 'C:\\escape'):
        with pytest.raises(ValueError):
            module.resolve(name)
    source = Path(module._path(draft))
    renamed = draft.replace(first, second, 1)
    (folders[second] / 'Drafts').mkdir()
    (folders[second] / 'Drafts' / (renamed + '.safetensors')).write_bytes(source.read_bytes())
    with pytest.raises(ValueError):
        module.draft_info(renamed)
    with pytest.raises(ValueError):
        module.load_draft(renamed)
    assert module.list_drafts(second) == []
    with pytest.raises(ValueError):
        module.resolve(('c' * 32) + '--' + draft.split('--')[1])


def test_missing_binding_after_submission_cannot_create_global_draft(drafts):
    module, _, output = drafts
    bound = dict(scene("a"*32),project_id="b"*32)
    with pytest.raises(ValueError):
        module.save_draft((None, {}), {"seed":7}, bound)
    assert not (output / module.FOLDER).exists()


def test_offline_project_never_falls_back(drafts, tmp_path):
    module, folders, output = drafts
    film = 'a' * 32
    folders[film] = tmp_path / 'offline'
    with pytest.raises(FileNotFoundError):
        save(module, film)
    assert not (output / module.FOLDER).exists()


def test_reparse_directory_rejected_on_reopen_and_lost(drafts, tmp_path, monkeypatch):
    module, folders, output = drafts
    film = 'a' * 32
    folders[film] = tmp_path / 'film'
    folders[film].mkdir()
    draft = save(module, film)
    directory = folders[film] / 'Drafts'
    original = Path.lstat

    def replaced(path, *args, **kwargs):
        info = original(path, *args, **kwargs)
        if path == directory:
            return types.SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
        return info

    monkeypatch.setattr(Path, 'lstat', replaced)
    for action in (lambda: module.resolve(draft), lambda: module.list_drafts(film), lambda: save(module, film)):
        with pytest.raises(ValueError):
            action()
    # One failed save and one now inaccessible draft.
    assert module.lost() == 2
    assert not (output / module.FOLDER).exists()


def test_scene_lookup_passes_scope_only_for_project(drafts, tmp_path, monkeypatch):
    _, folders, _ = drafts
    monkeypatch.setitem(sys.modules, 'shotlist_takes', types.ModuleType('shotlist_takes'))
    spec = importlib.util.spec_from_file_location('isolated_shotlist_drafts', Path(__file__).resolve().parents[1] / ('shotlist_drafts.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    film = 'a' * 32
    item = {'film_id': film, 'scene_id': 'scene-1'}

    def listing(**kwargs):
        calls.append(kwargs)
        return [item]

    monkeypatch.setattr(module, '_files', lambda: types.SimpleNamespace(list_drafts=listing))
    assert module._of_scene(film, 'scene-1') == [item]
    assert calls[-1] == {}
    folders[film] = tmp_path / 'film'
    assert module._of_scene(film, 'scene-1') == [item]
    assert calls[-1] == {'film_id': film}
