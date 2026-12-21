"""Resolve Director films by ID only, under a library chosen on this machine."""
import json
from pathlib import Path
import re
import stat

_ID = re.compile(r"[0-9a-f]{32}")


def _settings():
    import folder_paths
    return Path(folder_paths.get_user_directory()) / "luna_director_projects.json"


def _direct(path):
    if path.resolve() != path or path.is_symlink() or (
            path.exists() and getattr(path.stat(follow_symlinks=False), "st_file_attributes", 0) & 0x400):
        raise ValueError("Unexpected link in project storage.")
    return path


def film_directory(film_id):
    """No client path is ever accepted. Legacy films retain their original location."""
    if not isinstance(film_id, str) or not _ID.fullmatch(film_id):
        return None
    settings = _direct(_settings())
    if not settings.is_file():
        return None
    root = Path(json.loads(settings.read_bytes())["root"])
    if not root.is_absolute():
        raise ValueError("Configure an absolute Projects folder.")
    found = None
    for project in _direct(root).iterdir():
        pid = project.name[-32:]
        if not _ID.fullmatch(pid) or not project.name.endswith("--" + pid):
            continue
        films = _direct(_direct(project) / "Films")
        if not films.is_dir():
            continue
        for directory in films.glob("*--" + film_id):
            file = _direct(_direct(directory) / "film.json")
            if not file.is_file():
                continue
            doc = json.loads(file.read_bytes())
            manifest = json.loads(_direct(project / "project.json").read_bytes())
            if (found or doc.get("film_id") != film_id or doc.get("project_id") != pid
                    or manifest.get("id") != pid):
                raise ValueError("Ambiguous or mismatched project film identity.")
            found = directory
    return found


def require_binding(film_id, project_id):
    folder = film_directory(film_id)
    if not folder or not folder.parents[1].name.endswith("--" + str(project_id)):
        raise ValueError("This film is unavailable in the configured H3 Projects folder.")
    return folder


def asset_path(name):
    """Only content-addressed media in a configured film's own project."""
    match = re.fullmatch(r"luna-project/([a-f0-9]{32})/([a-f0-9]{64})\.([a-z0-9]+)", name)
    if not match:
        raise ValueError("Invalid project asset name.")
    fid, digest, suffix = match.groups()
    if suffix == "png":
        kind = "References"
    elif suffix in {"wav", "mp3", "aac", "flac", "m4a", "ogg", "opus", "aif", "aiff"}:
        kind = "Audio"
    elif suffix in {"mp4", "mov", "mkv", "webm", "avi"}:
        kind = "Video"
    else:
        raise ValueError("Unsupported project media type.")
    directory = film_directory(fid)
    if not directory:
        raise ValueError("The original project is unavailable.")
    assets = _direct(directory.parents[1] / "Assets")
    path = _direct(_direct(assets / kind) / (digest + "." + suffix))
    if not path.is_file():
        raise ValueError("Reassign the missing project asset.")
    return path


def join_folder(film_id, project_id):
    directory = require_binding(film_id, project_id)
    return _direct(_direct(directory / "Jobs") / "Join")
