"""ShotList candidate publication, dependency checks and recovery across store reopen."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys
from threading import Barrier
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import shotlist_takes as store


@pytest.fixture
def film(tmp_path, monkeypatch):
    import folder_paths
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    return uuid4().hex


def scene(scene_id, start=0, previous=None):
    return {"scene_id": scene_id, "predecessor_id": previous, "master_start_frame": start,
            "visible_start": 0, "visible_end": 124, "frames": 124, "fps": 24, "assets": [],
            "mode": "reference", "seed": 12, "prompt": f"Prompt for {scene_id}", "sound": "external"}


def candidate(film, rows, i, automatic=False):
    take = store.begin_render(film, rows, i, automatic)
    path = store.folder(film, take["id"])
    for filename in store.FILES:
        (path / filename).write_bytes((filename + take["id"]).encode())
    store.publish(take, rows[i])
    return take


def test_resume_and_join_reuse_mixed_modes_and_validate_the_carried_parent(film, monkeypatch):
    import nodes
    from types import SimpleNamespace
    from shotlist_conditioning import route_batch
    from shotlist_revision import take_rows
    from shot_plan import plan_scenes

    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    film_doc = {"schema": "luna.shotlist/v1", "film_id": film, "scenes": [
        {"scene_id": "a", "mode": "image", "sound": "native", "frames": 124,
         "assets": [{"asset_id": "actor", "role": "opening"}]},
        {"scene_id": "b", "mode": "text", "sound": "native", "frames": 124, "overlap": 39, "assets": []}]}
    script = json.dumps(film_doc)
    graph = {"s": node("Luna-H3-ShotListV2", script=script, make="Resume"),
             "a": node("Luna-H3-AssetLoaderV2", chain=["s", 1], image_paths="actor.png",
                       media_state=json.dumps({"pictures": [{"id": "actor", "file": "actor.png"}]})),
             "g": node("Luna-H3-GuideClip", clip=["c", 0]), "c": node("CLIPLoader"),
             "h": node("MiniMaxH3ReferenceToVideo", clip=["g", 0], vae=["v", 0],
                       prompt=["s", 3], width=512, height=512, length=["s", 2]),
             "v": node("VAELoader"), "k": node("Luna-H3-ChainContinue", positive=["h", 0], first_image=["a", 2]),
             "r": node("Luna-H3-ChainRemember", chain=["s", 1], latent=["k", 0]),
             "j": node("Luna-H3-ChainJoin", chain=["s", 1], images=["h", 0]),
             "save": node("Luna-SaveVideo", meta_batch=["s", 0], frame_rate=["s", 7])}
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "Luna-H3-AssetLoaderV2",
                        SimpleNamespace(RETURN_NAMES=("refs", "timeline", "start_picture", "end_picture")))
    plan = plan_scenes(script)
    first = route_batch(graph, "s")
    second_input = deepcopy(first)
    second_input["s"]["inputs"]["requeue"] = 1
    second = route_batch(second_input, "s")
    assert first["h"]["inputs"]["first_frame"] == ["a", 2]
    assert "first_frame" not in second["h"]["inputs"]
    assert graph["h"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    # Publish small fixture files using the exact graph each row runs on.
    actual = [take_rows(plan, g, "s", as_wired=True)[i] for i, g in enumerate((first, second))]
    selected = [candidate(film, actual, i, True)["id"] for i in range(2)]
    for submitted in (graph, first, second):
        rows = take_rows(plan, submitted, "s")
        assert rows == actual
        assert store.first_incomplete(film, rows, selected) == 2
        assert store.snapshot(film, rows) == selected
    # Exercise the actual ShotList entry point with already complete takes.
    # One call per requeue, without submitting anything to a Comfy server.
    from unittest.mock import patch
    with patch.dict(sys.modules, {"server": None}):
        from shot_list import LunaFilmShotList
    for mode in ("Resume", "Join only"):
        shotlist = LunaFilmShotList()
        shotlist._film_manager = SimpleNamespace(inputs={}, reset=lambda: None, frames_per_batch=1)
        for i, g in enumerate((first, second)):
            active = deepcopy(g)
            active["s"]["inputs"]["make"] = mode
            result = shotlist.pick(script, make=mode, workflow_prompt=active, unique_id="s")
            record = result["result"][shotlist.RETURN_NAMES.index("chain")]
            assert record["take"]["mode"] == "reuse"
            assert record["take"]["id"] == selected[i]
    stale = take_rows(plan, first, "s", as_wired=True)
    assert store.first_incomplete(film, stale, selected) == 1
    with pytest.raises(ValueError, match="inputs changed"):
        store.snapshot(film, stale)
    alternate = candidate(film, actual, 0)
    store.select(film, actual, 0, alternate["id"])
    assert store.first_incomplete(film, actual, store.pin(film, actual)) == 1
    with pytest.raises(ValueError, match="selection changed"):
        store.snapshot(film, actual)


def test_siblings_selected_after_restart_and_failed_render(film):
    rows = [scene("A"), scene("B", 85, "A")]
    a = candidate(film, rows, 0, True)
    b1 = candidate(film, rows, 1, True)
    b2 = candidate(film, rows, 1)
    assert b2["predecessor"] == b2["first_id"] == a["id"]
    assert store.select(film, rows, 1, b2["id"])["selected"] == b2["id"]
    b3 = store.begin_render(film, rows, 1, True)
    for name in store.FILES[:-1]:
        (store.folder(film, b3["id"]) / name).write_bytes(b"partial")
    with pytest.raises(ValueError, match=b3["id"]+".*preview.mp4"):
        store.publish(b3, rows[1])
    importlib.reload(store)
    history = store.review(film, rows, 1)
    assert [(t["id"], t["selected_by"]) for t in history["takes"]] == [(b2["id"], "user"), (b1["id"], None)]
    assert history["selected"] == b2["id"]
    assert store.snapshot(film, rows) == [a["id"], b2["id"]]
    assert store.review(film, rows, 0)["takes"][0]["selected_by"] == "automatic"


def test_replacement_checks_entire_carried_chain_and_keeps_fresh_scene(film):
    rows = [scene("A"), scene("B", 85, "A"), scene("C", 170, "B"), scene("D", 300)]
    first = [candidate(film, rows, i, True)["id"] for i in range(len(rows))]
    frozen = store.snapshot(film, rows)
    b_alt = candidate(film, rows, 1)
    store.select(film, rows, 1, b_alt["id"])
    c_review = store.review(film, rows, 2)["takes"][0]
    assert c_review["stale"] and first[2] in c_review["reason"]
    assert not store.review(film, rows, 3)["takes"][0]["stale"]
    assert store.snapshot(film, rows, count=2) == [first[0], b_alt["id"]]
    with pytest.raises(ValueError, match=first[2]):
        store.snapshot(film, rows)
    assert store.reuse(film, rows, 2, frozen)["id"] == first[2]
    # Changing A invalidates both B alternatives, including their C descendants.
    a_alt = candidate(film, rows, 0)
    store.select(film, rows, 0, a_alt["id"])
    assert all(t["stale"] for t in store.review(film, rows, 1)["takes"])
    with pytest.raises(ValueError):
        store.begin_render(film, rows, 2)
    assert store.reuse(film, rows, 3, frozen)["id"] == first[3]


@pytest.mark.parametrize("filename", store.FILES)
def test_join_checks_file_digest_despite_equal_size_and_timestamp(film, filename):
    rows = [scene("A")]
    take = candidate(film, rows, 0, True)
    f = store.folder(film, take["id"]) / filename
    st = f.stat()
    original = f.read_bytes()
    f.write_bytes(b"!"*len(original))
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    for verify in (lambda: store.snapshot(film, rows),
                   lambda: store.select(film, rows, 0, take["id"]),
                   lambda: store.reuse(film, rows, 0, [take["id"]])):
        with pytest.raises(ValueError, match=take["id"]+".*"+filename):
            verify()
    f.write_bytes(original)
    assert store.snapshot(film, rows) == [take["id"]]


def test_changed_input_and_partial_legacy_manifest_refuse_reuse(film):
    rows = [scene("A")]
    t = candidate(film, rows, 0, True)
    for field in ("prompt", "render_revision", "seed", "master_start_frame", "mixed_audio"):
        changed = deepcopy(rows)
        changed[0][field] = "different"
        assert store.review(film, changed, 0)["takes"][0]["stale"]
    rows[0].update(audio_fade_frames=60, film_run="another-run", take=t)
    assert store.snapshot(film, rows) == [t["id"]]
    (store.folder(film,t["id"]) / "take.json").write_text(json.dumps({"version": 0}))
    with pytest.raises(ValueError, match=t["id"]+".*take.json"):
        store.snapshot(film, rows)
    assert store.review(film, rows, 0)["takes"][0]["stale"]


def test_in_flight_selections_never_overwrite_later_approval(film):
    rows = [scene("A")]
    candidate(film, rows, 0, True)
    manual = candidate(film, rows, 0)
    late = store.begin_render(film, rows, 0, True)
    for f in store.FILES:
        (store.folder(film,late["id"]) / f).write_bytes(b"done")
    store.select(film, rows, 0, manual["id"])
    for _ in range(2):
        with pytest.raises(ValueError, match="selection changed"):
            store.publish(late, rows[0])
    assert store.snapshot(film, rows) == [manual["id"]]
    assert late["id"] in [v["id"] for v in store.review(film, rows, 0)["takes"]]


def test_concurrent_siblings_survive_without_lost_updates(film):
    rows = [scene("A")]
    with ThreadPoolExecutor(max_workers=3) as pool:
        takes = list(pool.map(lambda _:candidate(film, rows, 0), range(6)))
    ids = {t["id"] for t in takes}
    assert ids == {t["id"] for t in store.review(film, rows, 0)["takes"]}
    assert store.review(film, rows, 0)["selected"] is None


def test_keep_first_look_is_dependency_across_fresh_cut(film):
    rows = [scene("A"), scene("B",124), dict(scene("C",209,"B"),keep_look_of_clip_1=True)]
    original = [candidate(film, rows, i, True)["id"] for i in range(3)]
    newer = candidate(film, rows, 0)
    store.select(film, rows, 0, newer["id"])
    assert not store.review(film, rows, 1)["takes"][0]["stale"]
    with pytest.raises(ValueError, match=original[2]):
        store.snapshot(film, rows)
    assert store.reuse(film, rows, 2, original)["first_id"] == original[0]


def test_paths_only_from_uuid_and_same_film(film):
    rows = [scene("A")]
    t = candidate(film, rows, 0, True)
    for value in ("../escape", str(Path.cwd()), None, "A"*32):
        with pytest.raises(ValueError, match="UUID"):
            store.folder(film,value)
    with pytest.raises(ValueError, match="missing or incomplete"):
        store.select(uuid4().hex, rows, 0, t["id"])
    with pytest.raises(ValueError, match="row index"):
        store.review(film, rows, -1)



def test_pin_freezes_selected_ids_and_resume_checks_current_rows(film):
    rows = [scene("A"), scene("B", 85, "A"), scene("C", 250)]
    assert store.pin(film, rows) == [None] * len(rows)
    assert store.first_incomplete(film, rows, store.pin(film, rows)) == 0
    a = candidate(film, rows, 0, True)
    b = candidate(film, rows, 1, True)
    before = store.pin(film, rows)
    assert before == [a["id"], b["id"], None]
    assert store.first_incomplete(film, rows, before) == 2
    assert store.snapshot(film, rows, count=2, ids=before) == before[:2]
    c = candidate(film, rows, 2, True)
    finished = store.pin(film, rows)
    assert store.first_incomplete(film, rows, finished) == 3
    a2 = candidate(film, rows, 0)
    store.select(film, rows, 0, a2["id"])
    assert store.first_incomplete(film, rows, store.pin(film, rows)) == 1
    assert store.snapshot(film, rows, ids=finished) == [a["id"], b["id"], c["id"]]
    altered = deepcopy(rows)
    altered[0]["render_revision"] = "new-source-or-sampler"
    assert store.first_incomplete(film, altered, finished) == 0
    (store.folder(film, b["id"]) / "preview.mp4").write_bytes(b"bad")
    with pytest.raises(ValueError, match=b["id"]+".*preview.mp4"):
        store.first_incomplete(film, rows, finished)



def test_from_here_cannot_carry_a_different_take_from_the_emitted_prefix(film):
    rows = [scene("A"), scene("B", 124), dict(scene("C", 209, "B"), keep_look_of_clip_1=True)]
    original = [candidate(film, rows, i, True)["id"] for i in range(2)]
    new_a = candidate(film, rows, 0)
    store.select(film, rows, 0, new_a["id"])
    with pytest.raises(ValueError, match=original[0]+".*differs from selected take"):
        store.begin_render(film, rows, 2, automatic=True, expected_prefix=original)
    # A fresh shot carries no dependency on A, so a frozen prefix remains usable.
    store.begin_render(film, rows, 1, automatic=True, expected_prefix=original[:1])
    store.select(film, rows, 0, original[0])
    new_b = candidate(film, rows, 1)
    store.select(film, rows, 1, new_b["id"])
    with pytest.raises(ValueError, match=original[1]+".*differs from selected take"):
        store.begin_render(film, rows, 2, automatic=True, expected_prefix=original)
    current = [original[0], new_b["id"]]
    result = store.begin_render(film, rows, 2, automatic=True, expected_prefix=current)
    assert result["predecessor"] == new_b["id"]


@pytest.mark.parametrize("authored", [None, 0, (1 << 64) - 1])
def test_sibling_seed_is_preserved_in_review_select_and_reuse(film, authored):
    rows = [scene("A"), scene("B")]
    if authored is None:
        del rows[1]["seed"]
    else:
        rows[1]["seed"] = authored
    a = candidate(film, rows, 0, True)
    one = candidate(film, rows, 1, True)
    two = candidate(film, rows, 1)
    if authored is None:
        assert one["render_seed"] == 12346
        assert 0 <= two["render_seed"] < 2**32
        assert two["render_seed"] != one["render_seed"]
    else:
        assert one["render_seed"] == two["render_seed"] == authored
    for take in [one, two]:
        saved = json.loads((store.folder(film, take["id"]) / "take.json").read_bytes())
        assert saved["render_seed"] == take["render_seed"]
        picked = store.select(film, rows, 1, take["id"])
        entry = next(r for r in picked["takes"] if r["selected"])
        assert entry["render_seed"] == str(take["render_seed"])
        reused = store.reuse(film, rows, 1, [a["id"], take["id"]])
        assert reused["render_seed"] == take["render_seed"]


def test_legacy_default_seed_is_read_from_original_take(film):
    rows = [scene("A")]
    rows[0]["seed"] = 12345
    rows[0]["render_revision"] = "a" * 64
    take = candidate(film, rows, 0, True)
    uid = take["id"]
    path = store.folder(film, uid) / "take.json"
    original = json.loads(path.read_bytes())
    del original["render_seed"]
    path.write_text(json.dumps(original), encoding="utf-8")
    with store._index(film, write=True) as db:
        rec = db.execute("SELECT request FROM takes WHERE id=?", (uid,)).fetchone()
        details = json.loads(rec["request"])
        del details["take"]["render_seed"]
        db.execute("UPDATE takes SET manifest_sha=?,request=? WHERE id=?",
                   (sha256(path.read_bytes()).hexdigest(), json.dumps(details), uid))
    del rows[0]["seed"]
    rows[0].update(render_revision="b" * 64, compatible_render_revisions=["a" * 64])
    assert store.snapshot(film, rows) == [uid]
    assert store.reuse(film, rows, 0, [uid])["render_seed"] == 12345
    rows[0]["seed"] = 8080
    entry = store.review(film, rows, 0)["takes"][0]
    assert entry["stale"] and entry["render_seed"] == "12345"


def test_equivalent_render_revision_reuses_only_an_otherwise_identical_take(film):
    a = scene("A")
    old_graph = sha256(b"old encoding").hexdigest()
    b = dict(scene("B", 85, "A"), render_revision=old_graph)
    original_rows = [a, b]
    original_ids = [candidate(film, original_rows, i, automatic=True)["id"] for i in range(2)]
    saved = store.folder(film, original_ids[1]) / "take.json"
    original_manifest = saved.read_bytes()
    migrated = {**b, "render_revision": sha256(b"current encoding").hexdigest(),
                "compatible_render_revisions": [old_graph]}
    rows = [a, migrated]
    assert store.snapshot(film, rows) == original_ids
    assert saved.read_bytes() == original_manifest
    for edit in ({"prompt": "new shot"}, {"predecessor_id": None}, {"compatible_render_revisions": []}):
        with pytest.raises(ValueError, match="inputs changed"):
            store.snapshot(film, [a, {**migrated, **edit}])
    replacement = candidate(film, rows, 0)
    store.select(film, rows, 0, replacement["id"])
    with pytest.raises(ValueError, match="selection changed"):
        store.snapshot(film, rows)
    current = candidate(film, rows, 1, automatic=True)
    current_manifest = json.loads((store.folder(film, current["id"]) / "take.json").read_bytes())
    assert "compatible_render_revisions" not in current_manifest["row"]
    assert store.snapshot(film, [a, {**migrated, "compatible_render_revisions": []}])[1] == current["id"]


def test_user_script_cannot_supply_compatible_graph_hashes():
    from shot_plan import plan_scenes

    script = json.loads((Path(__file__).parent / "fixtures" / "shotlist_courier.json").read_bytes())
    script["scenes"][0]["compatible_render_revisions"] = ["0" * 64]
    planned = plan_scenes(json.dumps(script))
    assert "compatible_render_revisions" not in planned["scenes"][0]["chain"]


def test_dynamic_film_pins_selections_at_submission_after_reopen(film, monkeypatch):
    rows = [scene("A"), scene("B")]
    monkeypatch.setattr(store.time, "time_ns", lambda: 10)
    before_first = store.selection_cutoff()
    a = candidate(film, rows, 0, True)
    queued = store.selection_cutoff()
    b = candidate(film, rows, 1, True)
    alt = candidate(film, rows, 0)
    store.select(film, rows, 0, alt["id"])
    after_edit = store.selection_cutoff()
    importlib.reload(store)
    assert before_first < queued < after_edit
    assert store.pin(film, rows, at_ns=before_first) == [None, None]
    assert store.pin(film, rows, at_ns=str(queued)) == [a["id"], None]
    assert store.pin(film, rows, at_ns=after_edit) == [alt["id"], b["id"]]
    assert store.pin(film, rows) == [alt["id"], b["id"]]


def test_migration_retains_preexisting_selection_before_accept(film):
    rows = [scene("A")]
    old = candidate(film, rows, 0, True)
    with store._index(film, write=True) as db:
        db.execute("DROP TABLE selection_history")
    queued = store.selection_cutoff()
    assert store.pin(film, rows, at_ns=queued) == [old["id"]]
    new = candidate(film, rows, 0)
    store.select(film, rows, 0, new["id"])
    assert store.pin(film, rows, at_ns=queued) == [old["id"]]
    assert store.pin(film, rows, at_ns=store.selection_cutoff()) == [new["id"]]


def test_failed_choice_rolls_back_history_with_selection(film):
    rows = [scene("A")]
    a = candidate(film, rows, 0, True)
    sibling = candidate(film, rows, 0)
    before = store.selection_cutoff()
    with pytest.raises(RuntimeError, match="interrupted"):
        with store._index(film, write=True) as db:
            store._pick(db, "A", sibling["id"], "user")
            raise RuntimeError("interrupted before commit")
    assert store.pin(film, rows, at_ns=before) == store.pin(film, rows) == [a["id"]]
    assert store.pin(film, rows, at_ns=store.selection_cutoff()) == [a["id"]]


def test_global_cutoffs_order_concurrent_selections_in_different_films(film, monkeypatch):
    films = [film, uuid4().hex, uuid4().hex, uuid4().hex]
    rows = [scene("A")]
    writers = Barrier(len(films), timeout=10)
    tick = store._tick

    def simultaneous_picks(db, schema):
        if schema == "clock_db":
            writers.wait()
        return tick(db, schema)

    monkeypatch.setattr(store, "_tick", simultaneous_picks)

    def run(film_id):
        before = store.selection_cutoff()
        take = candidate(film_id, rows, 0, True)
        after = store.selection_cutoff()
        return before, take["id"], after

    with ThreadPoolExecutor(max_workers=len(films)) as pool:
        results = list(pool.map(run, films))
    for fid, (before, uid, after) in zip(films, results):
        assert store.pin(fid, rows, at_ns=before) == [None]
        assert store.pin(fid, rows, at_ns=after) == [uid]


def test_finalized_fresh_take_survives_normal_review(film):
    from shotlist_revision import take_rows

    def node(kind, **inputs):
        return dict(class_type=kind, inputs=inputs)

    plan = {"scenes": [{"chain": dict(scene("a"), overlap=0)},
                       {"chain": dict(scene("b", previous="a"), overlap=39)}]}
    full = {
        "s": node("Luna-H3-ShotListV2"),
        "c": node("Luna-H3-ChainContinue", chain=["s", 1]),
        "k": node("Luna-H3-Sampler", latent_image=["c", 0], low_res_head=["c", 1]),
        "r": node("Luna-H3-ChainRemember", chain=["s", 1],
                  latent=["k", 0], low_res_latent=["k", 1]),
        "j": node("Luna-H3-ChainJoin", chain=["s", 1], saved=["r", 0]),
    }
    final = deepcopy(full)
    final["k"]["inputs"].pop("low_res_head")
    final["k"]["inputs"]["render"] = ["x", 0]
    final["x"] = node("Luna-H3-Render", mode="finalize",
                      draft="20261220-111111-s12", finalize_strength=0.30)
    ordinary = take_rows(plan, full, "s")
    finishing = take_rows(plan, final, "s")
    sibling = candidate(film, ordinary, 0)["id"]
    store.select(film, ordinary, 0, sibling)
    uid = candidate(film, finishing, 0)["id"]
    store.select(film, finishing, 0, uid)
    status = {t["id"]: t["stale"] for t in store.review(film, ordinary, 0)["takes"]}
    assert status == {sibling: False, uid: False}
    store.select(film, ordinary, 0, uid)
    child = candidate(film, ordinary, 1)
    assert child["predecessor"] == uid
    store.select(film, ordinary, 1, child["id"])
    assert store.first_incomplete(film, ordinary, store.pin(film, ordinary)) == 2

def test_project_selection_isolation_and_reopen(tmp_path, film, monkeypatch):
    import project_media
    other = uuid4().hex
    root = tmp_path / "Projects"
    monkeypatch.setattr(project_media, "_settings", lambda: tmp_path / "prefs.json")
    with (tmp_path / "prefs.json").open("w") as stream:
        json.dump({"root": str(root)}, stream)
    paths = []
    for fid in (film, other):
        pid = uuid4().hex
        project = root / ("First--" + pid)
        folder = project / "Films" / ("Same--" + fid)
        folder.mkdir(parents=True)
        for file, value in [(project / "project.json", {"id":pid}),
                            (folder / "film.json", {"film_id":fid, "project_id":pid})]:
            with file.open("w") as stream:
                json.dump(value, stream)
        paths.append(folder)
    rows = [scene("one")]
    first = candidate(film, rows, 0, automatic=True)
    before = store.selection_cutoff(film)
    second = candidate(film, rows, 0)
    store.select(film, rows, 0, second["id"])
    assert store.pin(film, rows, at_ns=before) == [first["id"]]
    assert store.pin(film, rows) == [second["id"]]
    assert store.pin(other, rows) == [None]
    pid = paths[0].parents[1].name[-32:]
    assert project_media.join_folder(film, pid) == paths[0] / "Jobs" / "Join"
    assert store.folder(film, first["id"]).parent == paths[0] / "Takes"
    assert (paths[0] / "Takes/selection_clock.sqlite").is_file()
    assert not (tmp_path / "h3_takes").exists()
    with pytest.raises(ValueError):
        project_media.require_binding(film, uuid4().hex)
    paths[0].rename(paths[0].with_name("removed"))
    with pytest.raises(ValueError):
        project_media.require_binding(film, paths[0].parents[1].name[-32:])

def test_project_take_keeps_lora_receipt_without_affecting_selection(film):
    rows = [scene("one")]
    rows[0]["director_loras"] = [{"path":"test.safetensors","strength":0.65,"pass":"1","words":"Example"}]
    candidate(film,rows,0)
    take=store.review(film,[scene("one")],0)["takes"][0]
    assert take["additional_loras"] == rows[0]["director_loras"]
    assert not take["stale"]


def test_director_assets_are_scoped_and_hashed(tmp_path, film, monkeypatch):
    import project_media
    import media_paths
    import shotlist_revision
    pid = uuid4().hex
    root = tmp_path / "Projects"
    project = root / ("P--"+pid)
    directory = project / "Films" / ("F--"+film)
    directory.mkdir(parents=True)
    prefs = tmp_path / "prefs.json"
    monkeypatch.setattr(project_media, "_settings", lambda: prefs)
    for path, obj in ((prefs, {"root":str(root)}), (project/"project.json", {"id":pid}),
                      (directory/"film.json", {"project_id":pid,"film_id":film})):
        with path.open("w") as stream:
            json.dump(obj, stream)
    for kind,ext in [("References","png"),("Audio","wav"),("Video","mp4")]:
        filename = sha256(kind.encode()).hexdigest()+"."+ext
        path = project / "Assets" / kind / filename
        path.parent.mkdir(parents=True)
        path.write_bytes(kind.encode())
        name = f"luna-project/{film}/{filename}"
        assert media_paths.annotated(name) == str(path)
        assert shotlist_revision._media_file(name) == (name, filename.split(".")[0])
        with pytest.raises(ValueError):
            project_media.asset_path(name.replace(film,uuid4().hex))
        with pytest.raises(ValueError):
            project_media.asset_path(name.replace(filename,"../film.json"))
