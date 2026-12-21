"""Versioned ShotList takes. The index publishes a complete candidate and its selection atomically."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re
import sqlite3
import time
from uuid import UUID, uuid4


FILES = ("ending.latent", "whole.latent", "audio.safetensors", "preview.mp4")
# Renderer inputs and their revisions are retained. Run bookkeeping and final-only edits
# do not invalidate an otherwise identical take.
_RUNTIME = {"director_loras", "take", "film_run", "film_id", "scene", "scenes", "story", "video_type",
            "predecessor_sound", "audio_fade_frames", "compatible_render_revisions"}


class _StaleTake(ValueError):
    """Media is intact, but the currently planned scene requires a different render."""


def _helpers():
    # Keep ShotList planning importable without loading the Loop's ComfyUI nodes.
    return import_module(".h3_loop", __package__) if __package__ else import_module("h3_loop")


def _uuid(value):
    try:
        uid = UUID(value)
        if value in (uid.hex, str(uid)):
            return uid.hex
    except (ValueError, AttributeError, TypeError):
        pass
    raise ValueError(f"Invalid ShotList UUID: {value!r}")


def _child(parent, name):
    path = parent / name
    # In particular, never follow a replaced take file into a different project.
    if path.resolve() != path:
        raise ValueError(f"Unexpected link in the take store: {name}")
    return path


def _root():
    import folder_paths
    output = Path(folder_paths.get_output_directory()).resolve()
    return _child(output, "h3_takes")


def _project(film_id):
    if not film_id:
        return None
    media = import_module(".project_media", __package__) if __package__ else import_module("project_media")
    return media.film_directory(_uuid(film_id))


def _film(film_id):
    project = _project(film_id)
    return _child(project, "Takes") if project else _child(_root(), _uuid(film_id))


def _clock_path(film_id=None):
    project = _project(film_id)
    root = _child(project, "Takes") if project else _root()
    root.mkdir(exist_ok=True, parents=True)
    path = _child(root, "selection_clock.sqlite")
    db = sqlite3.connect(path, timeout=60, isolation_level=None)
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS selection_clock
                      (singleton INTEGER PRIMARY KEY, ns INTEGER NOT NULL)""")
    finally:
        db.close()
    return path


def _tick(db, schema):
    # A clock transaction totally orders queue submissions and selection commits across processes.
    # A backwards wall clock or simultaneous events still give distinct, ordered tokens.
    table = f"{schema}.selection_clock"
    return db.execute(f"""INSERT INTO {table} VALUES (1, ?) ON CONFLICT(singleton)
                         DO UPDATE SET ns=max(ns+1, excluded.ns) RETURNING ns""", (time.time_ns(),)).fetchone()[0]


def selection_cutoff(film_id=None):
    """Reserve a submission token before a dynamically linked film or its rows are known."""
    db = sqlite3.connect(_clock_path(film_id), timeout=60, isolation_level=None)
    try:
        db.execute("BEGIN IMMEDIATE")
        token = _tick(db, "main")
        db.commit()
        return token
    finally:
        db.close()


def folder(film_id, take_id):
    return _child(_film(film_id), _uuid(take_id))


@contextmanager
def _index(film_id, *, write=False):
    root = _film(film_id)
    root.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(_child(root, "takes.sqlite"), timeout=60, isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS takes (
            id TEXT PRIMARY KEY, scene TEXT NOT NULL, created TEXT NOT NULL,
            request TEXT NOT NULL, manifest_sha TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS selected (
            scene TEXT PRIMARY KEY, id TEXT NOT NULL, source TEXT NOT NULL, generation INTEGER NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS selection_history (
            scene TEXT NOT NULL, ns INTEGER NOT NULL, id TEXT NOT NULL, PRIMARY KEY(scene, ns))""")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db
        db.commit()
    finally:
        # Closing also rolls back any interrupted operation.
        db.close()


def content(row):
    return {key: value for key, value in row.items() if key not in _RUNTIME}


def _revision(row):
    payload = json.dumps(content(row), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _matches_revision(take, row, index):
    # An equivalent graph encoding can replace only the graph digest in the complete
    # fingerprint. The aliases are computed by the planner; they never enter a manifest.
    saved_graph = take["row"].get("render_revision")
    aliases = row.get("compatible_render_revisions")
    if (isinstance(aliases, list) and isinstance(saved_graph, str)
            and re.fullmatch(r"[a-f0-9]{64}", saved_graph) and saved_graph in aliases):
        row = {**row, "render_revision": saved_graph}
    if take["revision"] == _revision(row):
        return True
    # The first store version fingerprinted an implicit default as an explicit seed.
    return ("render_seed" not in take and "seed" not in row
            and take["revision"] == _revision({**row, "seed": 12345 + index}))


def _render_seed(db, scene, row, index, uid, drafted=()):
    if "seed" in row:
        return row["seed"]
    default = 12345 + index
    used = {json.loads(rec["request"])["take"].get("render_seed", default)
            for rec in db.execute("SELECT request FROM takes WHERE scene=?", (scene,))} if db else set()
    used.update(drafted)
    seed = int(uid[-8:], 16) if used else default
    while seed in used:
        seed = (seed + 1) % (1 << 32)
    return seed


def draft_seed(film_id, rows, index, drafted):
    """The seed of a draft: the scene's own, or with Auto one that no take of the scene and none of `drafted` has."""
    _check_index(rows, index)
    asked = (rows[index]["scene_id"], rows[index], index, uuid4().hex, drafted)
    if not (_film(film_id) / "takes.sqlite").exists():
        return _render_seed(None, *asked)
    with _index(film_id) as db:
        return _render_seed(db, *asked)


def _saved_seed(take, row, index):
    return take.get("render_seed", row.get("seed", 12345 + index))


def _selected(db):
    return {entry["scene"]: entry for entry in db.execute("SELECT * FROM selected")}


def _ids(rows, selected):
    return [selected[r["scene_id"]]["id"] if r["scene_id"] in selected else None for r in rows]


def _pick(db, scene, take_id, source, film_id=None):
    # Attach only after checking all media. The per-film selection, its history entry and
    # the shared clock then commit together in SQLite's multi-database rollback journal.
    db.execute("ATTACH DATABASE ? AS clock_db", (str(_clock_path(film_id)),))
    ns = _tick(db, "clock_db")
    # Preserve the last selection from a pre-history database before changing it for the first time.
    db.execute("""INSERT INTO selection_history SELECT scene, 0, id FROM selected WHERE scene=?
                  AND NOT EXISTS (SELECT 1 FROM selection_history WHERE scene=?)""", (scene, scene))
    db.execute("INSERT INTO selection_history VALUES (?, ?, ?)", (scene, ns, take_id))
    db.execute("""INSERT INTO selected VALUES (?, ?, ?, 1)
                  ON CONFLICT(scene) DO UPDATE SET id=excluded.id, source=excluded.source,
                  generation=selected.generation+1""", (scene, take_id, source))


def _required(take_id, path):
    f = _child(path.parent, path.name)
    if not f.is_file() or f.stat().st_size == 0:
        raise ValueError(f"Take {take_id}: missing or empty {f.name}")
    return f


def _verified(db, film_id, take_id, full=True):
    """The index's digest authenticates the exact manifest that was published."""
    take_id = _uuid(take_id)
    rec = db.execute("SELECT manifest_sha FROM takes WHERE id=?", (take_id,)).fetchone()
    if not rec or not rec["manifest_sha"]:
        raise ValueError(f"Take {take_id}: missing or incomplete record")
    path = folder(film_id, take_id)
    manifest = _required(take_id, path / "take.json")
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != rec["manifest_sha"]:
        raise ValueError(f"Take {take_id}: changed take.json")
    m = json.loads(data)
    if m.get("version") != 1 or m.get("id") != take_id or m.get("film_id") != _uuid(film_id):
        raise ValueError(f"Take {take_id}: incompatible take.json")
    entries = m.get("files", {})
    if set(entries) != set(FILES):
        raise ValueError(f"Take {take_id}: incomplete file manifest")
    for name in FILES:
        f = _required(take_id, path / name)
        e = entries[name]
        stat = f.stat()
        rehash = full or stat.st_mtime_ns != e.get("mtime_ns")
        if stat.st_size != e["bytes"] or (rehash and _helpers().sha256_file(f) != e["sha256"]):
            raise ValueError(f"Take {take_id}: changed {name}")
    return m


def _parents(rows, index):
    row = rows[index]
    if not row.get("predecessor_id"):
        return []
    if not index or rows[index - 1]["scene_id"] != row["predecessor_id"]:
        raise ValueError(f"Scene {row['scene_id']}: invalid carried predecessor")
    parents = [index - 1]
    if index > 1 and row.get("keep_look_of_clip_1"):
        parents.append(0)
    return parents


def _validate(db, film_id, rows, index, ids, checked, *, full=True):
    """Walk only actual dependencies. A fresh cut ends the chain."""
    pending = [index]
    validated = {}
    while pending:
        i = pending.pop()
        row = rows[i]
        take_id = ids[i]
        if not take_id:
            raise ValueError(f"Scene {row['scene_id']}: select a complete take")
        key = (i, take_id)
        if key in checked or key in validated:
            continue
        take = _verified(db, film_id, take_id, full)
        if take["scene_id"] != row["scene_id"]:
            raise ValueError(f"Take {take_id} belongs to {take['scene_id']}, expected {row['scene_id']}")
        if not _matches_revision(take, row, i):
            raise _StaleTake(f"Take {take_id}: inputs changed for scene {row['scene_id']}")
        parents = _parents(rows, i)
        for parent in parents:
            stored = take["predecessor"] if parent == i-1 else take["first_id"]
            if not stored or stored != ids[parent]:
                raise _StaleTake(f"Take {take_id}: selection changed for {rows[parent]['scene_id']}")
            pending.append(parent)
        validated[key] = take
    checked.update(validated)
    return checked[(index, ids[index])]


def _check_index(rows, index):
    if type(index) is not int or not 0 <= index < len(rows):
        raise ValueError(f"Invalid ShotList row index {index!r}")


def begin_render(film_id, rows, index, automatic=False, expected_prefix=None, final=None):
    """Open a take of this row. `final`: made by Finalize from a draft (shotlist_drafts.final), with that draft's seed."""
    film_id = _uuid(film_id)
    _check_index(rows, index)
    row = rows[index]
    scene = row["scene_id"]
    if expected_prefix is not None and (not isinstance(expected_prefix, (list, tuple))
                                        or len(expected_prefix) != index):
        raise ValueError(f"Scene {scene}: expected one take ID for every preceding row in this film")
    with _index(film_id, write=True) as db:
        selected = _selected(db)
        ids = _ids(rows, selected)
        checked = {}
        for parent in _parents(rows, index):
            _validate(db, film_id, rows, parent, ids, checked)
        # The picture and sound of these ancestors have already entered the managed saver.
        # If someone accepted a sibling, the in-flight film must not mix two different takes.
        for i, used in checked:
            if expected_prefix is not None and expected_prefix[i] != used:
                raise ValueError(f"Scene {scene}: emitted take {expected_prefix[i]} of "
                                 f"{rows[i]['scene_id']} differs from selected take {used}")
        take_id = uuid4().hex
        request = dict(id=take_id, film_id=film_id, scene_id=scene, mode="render",
                       automatic=bool(automatic), revision=_revision(row),
                       render_seed=_render_seed(db, scene, row, index, take_id),
                       first_id=ids[0], predecessor=ids[index-1] if row.get("predecessor_id") else None)
        # Informational only. The render graph and effective prompt already determine compatibility.
        if row.get("director_loras"):
            request["additional_loras"] = row["director_loras"]
        if final:
            request.update(render_seed=final["seed"], final={key: value for key, value in final.items() if key != "seed"})
        dependencies = {rows[i]["scene_id"]: uid for i, uid in checked}
        details = dict(take=request, dependencies=dependencies,
                       generation=selected[scene]["generation"] if scene in selected else 0)
        folder(film_id, take_id).mkdir()
        db.execute("INSERT INTO takes VALUES (?, ?, ?, ?, NULL)",
                   (take_id, scene, datetime.now(timezone.utc).isoformat(), json.dumps(details)))
        return request


def publish(take, row):
    """Register completed files. Failed or concurrent renders cannot remove a selected sibling."""
    uid, film_id = _uuid(take["id"]), _uuid(take["film_id"])
    path = folder(film_id, uid)
    conflict = False
    with _index(film_id, write=True) as db:
        rec = db.execute("SELECT * FROM takes WHERE id=?", (uid,)).fetchone()
        if rec is None:
            raise ValueError(f"Take {uid}: unknown render")
        info = json.loads(rec["request"])
        request = info["take"]
        if _revision(row) != request["revision"] or row["scene_id"] != rec["scene"]:
            raise ValueError(f"Take {uid}: row changed before publication")
        if rec["manifest_sha"]:
            _verified(db, film_id, uid)
            if info.get("selection_conflict"):
                raise ValueError(f"Take {uid}: selection changed while rendering")
            return
        files = {}
        for name in FILES:
            f = _required(uid, path / name)
            files[name] = dict(_helpers()._file_entry(path, f), mtime_ns=f.stat().st_mtime_ns)
        manifest = _child(path, "take.json")
        _child(path, "take.json.part")
        _helpers()._write_json(manifest, {**request, "version": 1, "row": content(row), "files": files})
        db.execute("UPDATE takes SET manifest_sha=? WHERE id=?", (_helpers().sha256_file(manifest), uid))
        if request["automatic"]:
            selected = _selected(db)
            scene = rec["scene"]
            generation = selected[scene]["generation"] if scene in selected else 0
            conflict = generation != info["generation"] or any(
                dep not in selected or selected[dep]["id"] != expected for dep, expected in info["dependencies"].items())
            if conflict:
                info["selection_conflict"] = True
                db.execute("UPDATE takes SET request=? WHERE id=?", (json.dumps(info), uid))
            else:
                _pick(db, scene, uid, "automatic", film_id)
    if conflict:
        raise ValueError(f"Take {uid}: saved as a candidate because the selection changed while rendering")


def review(film_id, rows, index):
    _check_index(rows, index)
    if not (_film(film_id) / "takes.sqlite").exists():
        return {"takes": [], "selected": None}
    scene = rows[index]["scene_id"]
    with _index(film_id) as db:
        selected = _selected(db)
        ids = _ids(rows, selected)
        current = ids[index]
        checked = {}
        takes = []
        # Browsing checks dependencies and hashes files whose stat changed. Selection and
        # join always verify full media, including same-size, timestamp-preserving edits.
        for rec in db.execute("SELECT * FROM takes WHERE scene=? AND manifest_sha IS NOT NULL ORDER BY rowid DESC", (scene,)):
            uid = ids[index] = rec["id"]
            issue = ""
            try:
                _validate(db, film_id, rows, index, ids, checked, full=False)
            except (ValueError, OSError) as exc:
                issue = str(exc)
            request = json.loads(rec["request"])["take"]
            render_seed = _saved_seed(request, rows[index], index)
            if "render_seed" not in request:
                # The review row may have been edited since the legacy take was rendered.
                try:
                    old = _verified(db, film_id, uid, full=False)
                    render_seed = _saved_seed(old, old["row"], index)
                except (ValueError, OSError):
                    render_seed = None
            takes.append(dict(id=uid, selected=uid == current, stale=bool(issue), reason=issue,
                              created_at=rec["created"], automatic=request["automatic"],
                              render_seed=str(render_seed) if render_seed is not None else None,
                              final=request.get("final"),
                              additional_loras=request.get("additional_loras", []),
                              selected_by=selected[scene]["source"] if uid == current else None))
        return {"takes": takes, "selected": current}


def select(film_id, rows, index, take_id):
    _check_index(rows, index)
    take_id = _uuid(take_id)
    with _index(film_id, write=True) as db:
        ids = _ids(rows, _selected(db))
        ids[index] = take_id
        _validate(db, film_id, rows, index, ids, {})
        _pick(db, rows[index]["scene_id"], take_id, "user", film_id)
    return review(film_id, rows, index)


def pin(film_id, rows, *, at_ns=None):
    """Read current selections or the last committed choices at selection_cutoff()."""
    if isinstance(at_ns, str) and at_ns.isascii() and at_ns.isdecimal():
        at_ns = int(at_ns)
    if at_ns is not None and (type(at_ns) is not int or not 0 <= at_ns < 1 << 63):
        raise ValueError("Invalid ShotList selection cutoff")
    if not (_film(film_id) / "takes.sqlite").exists():
        return [None] * len(rows)
    with _index(film_id) as db:
        if at_ns is None:
            return _ids(rows, _selected(db))
        # A selected scene without events predates history. Its baseline is materialized
        # by _pick only when its selection changes, so simply opening a film needs no backfill.
        history = db.execute("""SELECT scene, id FROM selection_history h WHERE ns=(
            SELECT max(ns) FROM selection_history WHERE scene=h.scene AND ns<=?)
            UNION ALL SELECT scene,id FROM selected s WHERE NOT EXISTS(
            SELECT 1 FROM selection_history WHERE scene=s.scene)""", (at_ns,))
        return _ids(rows, {entry["scene"]: entry for entry in history})


def first_incomplete(film_id, rows, ids):
    """Number of consecutive complete, current selections in a pinned run prefix."""
    if not isinstance(ids, (list, tuple)) or len(ids) != len(rows):
        raise ValueError("The frozen selection must contain one entry per scene")
    with _index(film_id) as db:
        checked = {}
        for i, uid in enumerate(ids):
            if uid is None:
                return i
            try:
                _validate(db, film_id, rows, i, ids, checked)
            except _StaleTake:
                return i
        return len(rows)


def snapshot(film_id, rows, *, count=None, ids=None):
    if count is None:
        count = len(rows)
    if type(count) is not int or not 0 <= count <= len(rows):
        raise ValueError("Invalid selected prefix length")
    if ids is not None and (not isinstance(ids, (list, tuple)) or not count <= len(ids) <= len(rows)):
        raise ValueError("The frozen selection does not cover the requested prefix")
    with _index(film_id) as db:
        ids = list((ids if ids is not None else _ids(rows, _selected(db)))[:count])
        checked = {}
        for i in range(count):
            _validate(db, film_id, rows, i, ids, checked)
        return ids


def reuse(film_id, rows, index, ids):
    _check_index(rows, index)
    if not isinstance(ids, (tuple, list)) or not index < len(ids) <= len(rows):
        raise ValueError("The frozen selection is missing this row")
    with _index(film_id) as db:
        manifest = _validate(db, film_id, rows, index, ids, {})
    return {**{k: manifest[k] for k in ("id", "film_id", "scene_id", "automatic", "revision", "predecessor", "first_id")},
            "mode": "reuse", "render_seed": _saved_seed(manifest, manifest["row"], index)}

