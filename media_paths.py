"""A path typed into a node opens only the media that node handles (Registry flag arbitrary-file-read).

Absolute paths still work, because the user loads pictures from other drives, but the file must be an image,
a clip or a sound as ComfyUI itself counts them (folder_paths.filter_files_content_types, i.e. the file's
MIME type). Nothing here reads a file; it only looks at the name.
"""

from __future__ import annotations

import mimetypes
import os


def is_unc(path) -> bool:
    """A network path: \\\\host\\share, //host/share, \\\\?\\UNC\\..., \\\\.\\device. Windows would connect to the
    host over SMB just to look at it, so such a name is refused before anything touches the disk."""
    return isinstance(path, str) and path.strip().replace("\\", "/").startswith("//")


def has_media_type(path, kinds) -> bool:
    """Does the file name of `path` belong to one of `kinds` ("image", "video", "audio")?"""
    if not isinstance(path, str) or not path or "\x00" in path or is_unc(path):
        return False
    name = os.path.basename(path.replace("\\", "/"))
    try:
        import folder_paths
        return bool(folder_paths.filter_files_content_types([name], list(kinds)))
    except ImportError:   # outside ComfyUI
        mime, _ = mimetypes.guess_type(name, strict=False)
        return bool(mime) and mime.split("/")[0] in kinds


def require_media(path, kinds, what, who, shown=None):
    """`path` unchanged when it is a file of `kinds`; otherwise a RuntimeError that names the path typed."""
    if is_unc(path):
        raise RuntimeError(f"{who} {what} refused: {shown or path} is a network (UNC) path. Copy the file to a "
                           f"local drive or into ComfyUI's input folder.")
    if not has_media_type(path, kinds):
        wanted = " or ".join(kinds)
        raise RuntimeError(f"{who} {what} refused: {shown or path} is not a {wanted} file. A path typed into this "
                           f"node opens only {wanted} files.")
    return path


def annotated(name):
    """folder_paths.get_annotated_filepath(name), or None where ComfyUI itself refuses the name (outside its folders)."""
    if isinstance(name, str) and name.startswith("luna-project/"):
        from importlib import import_module
        media = import_module(".project_media", __package__) if __package__ else import_module("project_media")
        return str(media.asset_path(name))
    if is_unc(name):
        return None
    import folder_paths
    try:
        return folder_paths.get_annotated_filepath(name)
    except (ValueError, OSError):
        return None


def resolve(name, kinds):
    """The resolved path of an existing file of `kinds`, else None. Never raises."""
    try:
        resolved = annotated(name)
    except (ValueError, OSError):
        return None
    if resolved and has_media_type(resolved, kinds) and os.path.isfile(resolved):
        return resolved
    return None
