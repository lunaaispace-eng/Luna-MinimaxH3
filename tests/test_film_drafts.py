"""Draft and Finalize in a ShotList film, the whole way: ShotList, ChainContinue, the sampler on ComfyUI's real H3 code (a
tiny model on the CPU), ChainRemember, ChainJoin and the take store. Plan `plans/2026-12-20-film-finals-plan.md`.

Imports the harness first: it puts ComfyUI in CPU mode, so this file runs with the other harness files.
"""
import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h3_harness import FakeVAE, av_latent, empty_cond, sampler, tiny_h3_model  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

import folder_paths  # noqa: E402
import h3_chain  # noqa: E402
import luna_drafts  # noqa: E402
import server  # noqa: E402
import shotlist_takes as store  # noqa: E402
from aiohttp import web  # noqa: E402
from luna_render import LunaH3Render  # noqa: E402
from luna_sampler import LunaH3Sampler  # noqa: E402
from shot_plan import plan_scenes  # noqa: E402
from shotlist_revision import NOT_IN_A_DRAFT, draft_rows, take_rows  # noqa: E402

if not hasattr(server.PromptServer, "instance"):     # no running ComfyUI in a test
    server.PromptServer.instance = SimpleNamespace(routes=web.RouteTableDef(), send_sync=lambda *a, **k: None)
sys.modules.pop("shot_list", None)
import shot_list  # noqa: E402

FRAMES, KEPT = 56, 50       # 56 rendered, 50 of them seen; a scene that goes on needs its whole end
OUT = shot_list.LunaFilmShotList.RETURN_NAMES
CONTINUE = "continues the scene before it. Continue needs Full render."
ONE_SCENE = "Draft and Finalize make one scene. Set make to This scene, or press Full render."


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def scene(name, **fields):
    return {"scene_id": name, "mode": "reference", "sound": "native", "frames": FRAMES, "prompt": f"Prompt of {name}.",
            "assets": [{"asset_id": "actor", "role": "reference"}], **fields}


class Film:
    """A film on disk and its workflow. `run` does what ComfyUI does with one queued scene."""

    def __init__(self, folder):
        self.folder, self.id = folder, uuid4().hex
        self.scenes = [scene("a", keep_frames=KEPT), scene("b", keep_frames=KEPT)]
        self.sampler = dict(lora_low="none", strength_low=0.8, shift_low=12.0, audio_shift_low=3.0, cfg_low=1.0,
                            scheduler_low="simple", lora_high="none", strength_high=0.8, shift_high=12.0,
                            audio_shift_high=3.0, cfg_high=1.0, scheduler_high="simple", total_steps=4, transition=2,
                            highres_denoise=1.0, lowres_scale=0.5, upscaler_model="none", rho=0.0, w_min=0.5, w_max=1.0)
        self.size = (64, 64)
        self.both_outputs = True        # the sampler's low_res_latent on ChainRemember too, as in the film workflow

    @property
    def script(self):
        return json.dumps({"schema": "luna.shotlist/v1", "scenes": self.scenes, **({"film_id": self.id} if self.id else {})})

    def graph(self, mode=None, number=1, draft="newest", strength=0.3, make="This scene"):
        media = {"pictures": [{"id": "actor", "file": "actor.png"}]}
        graph = {
            "s": node("Luna-H3-ShotListV2", script=self.script, scene=number, make=make),
            "a": node("Luna-H3-AssetLoaderV2", chain=["s", 1], image_paths="actor.png", media_state=json.dumps(media)),
            "w": node("Luna-H3-Canvas", width=self.size[0], height=self.size[1]),
            "v": node("VAELoader", vae_name="video.vae"),
            "h": node("MiniMaxH3ReferenceToVideo", vae=["v", 0], prompt=["s", 3], width=["w", 0], height=["w", 1],
                      length=["s", 2], **{"ref_images.ref_image_0": ["a", 4]}),
            "c": node("Luna-H3-ChainContinue", chain=["s", 1], latent=["h", 1], positive=["h", 0]),
            "low": node("KSamplerSelect", sampler_name="euler"), "high": node("KSamplerSelect", sampler_name="lcm"),
            "k": node("Luna-H3-Sampler", positive=["c", 3], latent_image=["c", 0], low_res_head=["c", 1], vae=["v", 0],
                      noise_seed=["s", 5], sampler_low=["low", 0], sampler_high=["high", 0], **self.sampler),
            "r": node("Luna-H3-ChainRemember", chain=["s", 1], latent=["k", 0], low_res_latent=["k", 1]),
            "j": node("Luna-H3-ChainJoin", chain=["s", 1], saved=["r", 0]),
            "save": node("Luna-SaveVideo", images=["j", 0], meta_batch=["s", 0], frame_rate=["s", 7]),
        }
        if mode is not None:
            graph["x"] = node("Luna-H3-Render", mode=mode, draft=draft, finalize_strength=strength, prompt_text=["s", 3])
            graph["k"]["inputs"]["render"] = ["x", 0]
            if mode != "full":
                del graph["k"]["inputs"]["low_res_head"]
        return graph

    def rows(self, **asked):
        return take_rows(plan_scenes(self.script), self.graph(**asked), "s")

    def pick(self, graph):
        inputs = graph["s"]["inputs"]
        if not inputs.get("requeue"):       # one node object serves a whole-film run, as ComfyUI keeps it
            self.shotlist = shot_list.LunaFilmShotList()
            self.shotlist._film_manager = SimpleNamespace(inputs={}, reset=lambda: None, frames_per_batch=1)
        result = self.shotlist.pick(inputs["script"], scene=inputs["scene"], make=inputs["make"], workflow_prompt=graph, unique_id="s")
        return dict(zip(OUT, result["result"]))

    def run(self, mode=None, number=1, draft="newest", strength=0.3, make="This scene", requeue=0):
        graph = self.graph(mode, number, draft, strength, make)
        if requeue:
            graph["s"]["inputs"]["requeue"] = requeue
        out = self.pick(graph)
        chain, overlap = out["chain"], out["overlap"]
        remember, join = h3_chain.LunaH3ChainRemember(), h3_chain.LunaH3ChainJoin()
        latent = low = text = None
        if remember.check_lazy_status(chain, latent=None):      # a take used again is not sampled
            wired = dict(positive=None, negative=None, latent_image=None)
            if "render" in graph["k"]["inputs"]:
                wired["render"] = LunaH3Render.execute(mode=mode, draft=draft, finalize_strength=strength, prompt_text=out["prompt"])[0]
            if "low_res_head" in graph["k"]["inputs"]:
                wired["low_res_head"] = None
            if LunaH3Sampler.check_lazy_status(**wired):
                height, width = self.size[1] // 16, self.size[0] // 16
                empty = av_latent(t=h3_chain.video_steps(out["frames"]), h=height, w=width, audio_t=h3_chain.audio_steps(out["frames"]))
                av, head, _, positive, _ = h3_chain.LunaH3ChainContinue().continue_clip(
                    chain, empty, "film", False, positive=empty_cond(), overlap=overlap)
                wired.update(positive=positive, negative=empty_cond(), latent_image=av)
                if "low_res_head" in wired:
                    wired["low_res_head"] = head
            arms = dict(self.sampler, sampler_low=sampler("euler"), sampler_high=sampler("lcm"))
            done = LunaH3Sampler.execute(model=tiny_h3_model(), vae=FakeVAE(), noise_seed=out["seed"], **arms, **wired)
            latent, low, text = done[0], done[1], done.ui.as_dict()["text"][0]
        saved, latent = remember.remember(chain, latent, low_res_latent=low if self.both_outputs else None, overlap=overlap)
        images = FakeVAE().decode(latent["samples"].unbind()[0])[0]
        sound = {"waveform": torch.full((1, 2, out["frames"] * 2000), 0.25), "sample_rate": 48000}
        seen, _track, clip = join.join(chain, images, sound, saved, overlap=overlap)
        return SimpleNamespace(take=(chain.get("take") or {}).get("id"), chain=chain, images=seen, sound=clip, latent=latent,
                               text=text, out=out, sampled=text is not None)

    def review(self, number=1, **asked):
        return store.review(self.id, self.rows(**asked), number - 1)

    def files(self):
        """Every file of the take store but the databases, with its bytes; the databases' rows are read by review and pin."""
        root = self.folder / "output" / "h3_takes"
        return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file() and p.suffix != ".sqlite"}

    def ask(self, action, number=1, graph=None, **asked):
        """What the Director and the review window send to /lunasave/shot-list/takes."""
        body = {"script": self.script, "workflow_prompt": graph or self.graph(), "unique_id": "s", "scene": number, "action": action, **asked}

        async def read():
            return body
        answer = asyncio.run(shot_list._review_takes(SimpleNamespace(json=read)))
        return answer.status, json.loads(answer.text)

    def stale(self, number=1, **asked):
        return {take["id"]: take["stale"] for take in self.review(number, **asked)["takes"]}

    def draft(self, number=1):
        self.run("draft", number)
        return luna_drafts.list_drafts()[0]["id"]

    def folders(self):
        root = self.folder / "output" / "h3_takes" / self.id
        return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


@pytest.fixture
def film(tmp_path, monkeypatch):
    for kind in ("input", "output", "temp"):
        (tmp_path / kind).mkdir()
        monkeypatch.setattr(folder_paths, f"get_{kind}_directory", lambda kind=kind: str(tmp_path / kind))
    (tmp_path / "input" / "actor.png").write_bytes(b"her face")
    monkeypatch.setattr(h3_chain, "_preview_take", lambda folder, *_: (folder / "preview.mp4").write_bytes(b"mp4"))
    monkeypatch.setattr(luna_drafts, "_made_here", set())
    return Film(tmp_path)


# --- A draft knows its scene and makes no take -----------------------------------------------------------------------

def test_a_draft_run_leaves_the_film_as_it_was(film):
    film.scenes[1] = scene("b", overlap=39)
    film.scenes[0] = scene("a")
    kept = film.run().take
    store.select(film.id, film.rows(), 0, kept)
    before = film.review(), film.review(2), store.pin(film.id, film.rows()), film.files(), film.folders()
    made = film.run("draft")
    assert "DRAFT " in made.text and " saved" in made.text
    assert (film.review(), film.review(2), store.pin(film.id, film.rows()), film.files(), film.folders()) == before
    assert len(luna_drafts.list_drafts()) == 1


def test_a_draft_makes_no_take_either_way_the_sampler_is_wired(film):
    film.both_outputs = False
    film.run("draft")
    assert film.review()["takes"] == [] and film.folders() == []


def test_a_draft_carries_its_film_scene_and_row(film):
    film.run("draft", number=2)
    info = luna_drafts.list_drafts()[0]
    assert (info["film_id"], info["scene_id"]) == (film.id, "b")
    made_for = luna_drafts.draft_scene(info["id"])
    assert (made_for["film_id"], made_for["scene_id"], made_for["row"]["prompt"]) == (film.id, "b", "Prompt of b.")
    tree, _ = luna_drafts.load_draft(info["id"])
    assert "luna_scene" not in tree["latent_image"] and "luna_scene" not in tree["draft"]


def test_a_draft_hands_on_a_cut_preview_with_sound(film):
    made = film.run("draft")
    assert made.images.shape == (KEPT, 32, 32, 3)
    assert made.sound["waveform"].shape[-1] == KEPT * 2000
    assert made.out["preview_fps"] == 24.0
    assert film.run().out["preview_fps"] != 24.0        # a take saves its own preview, as before


def test_auto_gives_every_draft_its_own_seed(film):
    film.run()
    seeds = [film.run("draft").out["seed"] for _ in range(3)]
    assert len({12345, *seeds}) == 4
    assert sorted(seeds) == sorted(item["seed"] for item in luna_drafts.list_drafts())
    film.scenes[0]["seed"] = 777
    assert [film.run("draft").out["seed"] for _ in range(2)] == [777, 777]


def test_the_first_draft_of_a_scene_has_the_seed_of_its_first_take(film):
    assert film.run("draft", number=2).out["seed"] == 12346


def test_continue_and_whole_film_runs_are_refused(film):
    film.scenes = [scene("a"), scene("b", overlap=39)]
    for mode in ("draft", "finalize"):
        with pytest.raises(ValueError, match=f"Scene 2 {CONTINUE}"):
            film.run(mode, number=2, draft="20261220-111111-s12")
        for make in ("Whole script", "From this scene on", "Resume", "Join only"):
            with pytest.raises(ValueError, match=ONE_SCENE):
                film.run(mode, make=make, draft="20261220-111111-s12")
    assert film.folders() == [] and film.review()["takes"] == [] and film.review(2)["takes"] == []


def test_without_a_film_a_draft_is_as_before(film):
    film.id, film.both_outputs = None, False
    made = film.run("draft")
    info = luna_drafts.list_drafts()[0]
    assert "film_id" not in info and luna_drafts.draft_scene(info["id"]) is None
    assert made.chain.get("take") is None


def test_only_what_pass_1_reads_counts_for_a_draft(film):
    """Every sampler field stands on one side. A new field lands here, so someone decides."""
    fields = {item.id for item in LunaH3Sampler.define_schema().inputs}
    assert fields - NOT_IN_A_DRAFT == {
        "model", "positive", "negative", "latent_image", "lora_low", "strength_low", "shift_low", "audio_shift_low", "sampler_low",
        "cfg_low", "scheduler_low", "transition", "noise_seed", "lowres_scale", "positive_low", "negative_low", "keep_shape", "render"}
    assert NOT_IN_A_DRAFT <= fields

    def seen():
        row = draft_rows(plan_scenes(film.script), film.graph(), "s")[0]
        return row["render_revision"], row["media_revision"]
    before = seen()
    film.sampler.update(lora_high="other.safetensors", total_steps=6, rho=0.5)
    assert seen() == before
    film.sampler["lora_low"] = "other.safetensors"
    assert seen()[0] != before[0] and seen()[1] == before[1]
    changed = seen()
    (film.folder / "input" / "actor.png").write_bytes(b"another face")
    assert seen()[0] == changed[0] and seen()[1] != changed[1]


# --- A checked draft becomes a take ------------------------------------------------------------------------------------

def test_draft_then_finalize_is_a_selectable_take(film):
    film.run()                                              # 12345 is taken, so the draft has a seed of its own
    draft = film.draft()
    made = film.run("finalize", draft=draft)
    assert f"FINAL of draft {draft}" in made.text
    sibling = film.run().take
    finishing = dict(mode="finalize", draft=draft)
    assert len(film.stale()) == 3 and not any(film.stale().values())
    assert film.stale(**finishing) == film.stale()
    assert film.review()["selected"] is None                # a candidate, as any single scene
    for rows in (film.rows(), film.rows(**finishing)):
        for uid in (made.take, sibling):
            assert store.select(film.id, rows, 0, uid)["selected"] == uid
    seed = luna_drafts.draft_info(draft)["seed"]
    take = next(t for t in film.review()["takes"] if t["id"] == made.take)
    assert seed != 12345 and take["render_seed"] == str(seed) and made.out["seed"] == seed


def test_the_final_says_how_it_was_made(film):
    draft = film.draft()
    made = film.run("finalize", draft=draft, strength=0.35)
    full = film.run().take
    final = {"draft": draft, "strength": 0.35,
             "pass_1": {"lora": "none", "strength": 0.8, "shift": 12.0, "audio_shift": 3.0, "sampler": "euler", "cfg": 1.0,
                        "scheduler": "simple", "steps": 2, "lowres_scale": 0.5},
             "pass_2": {"lora": "none", "strength": 0.8, "shift": 12.0, "audio_shift": 3.0, "sampler": "lcm", "cfg": 1.0,
                        "scheduler": "simple", "steps": 2, "upscaler": "none"}}
    assert {t["id"]: t["final"] for t in film.review()["takes"]} == {made.take: final, full: None}
    for uid, expected in ((made.take, final), (full, None)):
        manifest = json.loads((store.folder(film.id, uid) / "take.json").read_text(encoding="utf8"))
        assert manifest.get("final") == expected


def test_a_final_leads_into_continue(film):
    film.scenes = [scene("a"), scene("b", overlap=39)]
    made = film.run("finalize", draft=film.draft())
    ending = h3_chain._load(str(store.folder(film.id, made.take) / "ending.latent"))
    assert ending["video"].shape[-2:] == (4, 4) and ending["low_video"].shape[-2:] == (2, 2)
    store.select(film.id, film.rows(), 0, made.take)
    child = film.run(number=2)
    shared = h3_chain.video_steps(39)
    assert torch.equal(child.latent["samples"].unbind()[0][:, :, :shared], ending["video"][:, :, -shared:].to(torch.float32))
    assert film.stale(2) == {child.take: False}


def test_a_mixed_film_resumes_and_joins(film):
    film.scenes = [scene("a"), scene("b", overlap=39), scene("c")]
    for number, mode in ((1, None), (2, None), (3, "finalize")):
        made = film.run(mode, number, draft=film.draft(number) if mode else "newest")
        store.select(film.id, film.rows(), number - 1, made.take)
    kept = store.pin(film.id, film.rows())
    assert store.first_incomplete(film.id, film.rows(), kept) == 3
    assert film.ask("check", make="Resume")[1] == {"ready": True, "first_render_scene": None, "selected": kept}
    assert film.ask("check", make="Join only")[1]["ready"] is True
    runs = [film.run(number=1, make="Join only", requeue=step) for step in range(3)]
    assert [run.take for run in runs] == kept and not any(run.sampled for run in runs)
    assert sum(run.images.shape[0] for run in runs) == plan_scenes(film.script)["film_frames"]


def test_two_drafts_of_one_seed_and_another_strength_are_all_current(film):
    film.scenes[0]["seed"] = 12
    one, two = film.draft(), film.draft()
    finals = [film.run("finalize", draft=draft, strength=strength).take for draft, strength in ((one, 0.3), (two, 0.3), (one, 0.35))]
    assert len(set(finals)) == 3
    assert film.stale() == dict.fromkeys(finals, False) == film.stale(mode="finalize", draft=two, strength=0.5)


def test_the_draft_may_go_after_the_take_is_made(film):
    draft = film.draft()
    made = film.run("finalize", draft=draft)
    before = film.review()
    os.remove(luna_drafts._path(draft))
    assert film.review() == before and film.stale(mode="finalize", draft=draft) == {made.take: False}
    store.select(film.id, film.rows(), 0, made.take)
    assert store.snapshot(film.id, film.rows(), count=1) == [made.take]


def refused(film, draft, number=1):
    """What a Finalize of it says; the film's store has nothing of it."""
    before = film.folders(), film.review(number)
    with pytest.raises(ValueError) as error:
        film.run("finalize", number, draft=draft)
    assert (film.folders(), film.review(number)) == before
    return str(error.value)


def test_a_draft_gone_before_the_run_is_refused(film):
    draft = film.draft()
    film.draft()
    os.remove(luna_drafts._path(draft))
    assert f"the draft {draft} is no longer on disk" in refused(film, draft)


def test_an_unrelated_draft_is_refused(film):
    not_mine = "was not made for this scene of this film. Press Draft on this scene."
    other_scene = film.draft(2)
    assert refused(film, other_scene) == f"Draft {other_scene} {not_mine}"
    own, film.id = film.id, uuid4().hex
    other_film = film.draft()
    film.id, film.both_outputs = None, False
    no_film = film.draft()
    film.id, film.both_outputs = own, True
    assert refused(film, other_film) == f"Draft {other_film} {not_mine}"
    assert refused(film, no_film) == f"Draft {no_film} {not_mine}"
    film.draft()
    assert refused(film, "newest") == "Name the draft to finalize. In a film the newest one is not taken by itself."
    assert film.folders() == []


def test_a_changed_scene_refuses_its_draft(film):
    draft = film.draft(2)
    says = f"Draft {draft} no longer fits this scene: its {{}} changed since. Restore that, or press Draft."

    def change(**fields):
        film.scenes[1].update(fields)
    for names, do, undo in (
            ("prompt", lambda: change(prompt="She leaves."), lambda: change(prompt="Prompt of b.")),
            ("direction", lambda: change(direction="slower"), lambda: change(direction="")),
            ("sound", lambda: change(sound="silent"), lambda: change(sound="native")),
            ("media", lambda: change(assets=[{"asset_id": "actor", "role": "reference", "purpose": "her hands"}]),
             lambda: change(assets=film.scenes[0]["assets"])),
            ("media", lambda: (film.folder / "input" / "actor.png").write_bytes(b"another face"),
             lambda: (film.folder / "input" / "actor.png").write_bytes(b"her face")),
            ("timing", lambda: film.scenes[0].update(keep_frames=40), lambda: film.scenes[0].update(keep_frames=KEPT)),
            ("size or pass 1 settings", lambda: setattr(film, "size", (96, 64)), lambda: setattr(film, "size", (64, 64))),
            ("size or pass 1 settings", lambda: film.sampler.update(shift_low=9.0), lambda: film.sampler.update(shift_low=12.0)),
            ("prompt and sound", lambda: change(prompt="She leaves.", sound="silent"),
             lambda: change(prompt="Prompt of b.", sound="native"))):
        do()
        assert refused(film, draft, 2) == says.format(names)
        undo()
    assert film.run("finalize", 2, draft=draft).take


def test_finishing_settings_and_the_cut_do_not_refuse_it(film):
    film.scenes[0] = scene("a")
    draft = film.draft()
    film.sampler.update(total_steps=5, shift_high=5.0, rho=0.25)
    film.scenes[1] = scene("b", overlap=39)
    made = film.run("finalize", draft=draft, strength=0.5)
    assert made.images.shape[0] == FRAMES - 17              # the cut the film has now
    assert film.stale() == {made.take: False}


def test_a_fixed_seed_has_to_be_the_drafts(film):
    film.scenes[0]["seed"] = 12
    draft = film.draft()
    film.scenes[0]["seed"] = 34
    assert refused(film, draft) == f"Draft {draft} has seed 12, the scene is set to 34. Set the scene's seed to 12 or to Auto."
    del film.scenes[0]["seed"]
    auto = film.run("finalize", draft=draft)
    assert auto.out["seed"] == 12 and film.stale() == {auto.take: False}
    film.scenes[0]["seed"] = 12
    fixed = film.run("finalize", draft=draft)
    assert film.stale()[fixed.take] is False


def test_a_final_expires_as_any_take(film):
    film.scenes = [scene("a"), scene("b", overlap=39)]
    draft = film.draft()
    first = film.run("finalize", draft=draft).take
    second = film.run("finalize", draft=draft).take
    store.select(film.id, film.rows(), 0, first)
    child = film.run(number=2).take
    store.select(film.id, film.rows(), 1, child)
    store.select(film.id, film.rows(), 0, second)
    assert film.stale(2) == {child: True}                   # its parent was replaced
    for change, undo in ((dict(shift_high=5.0), dict(shift_high=12.0)), (dict(total_steps=6), dict(total_steps=4))):
        film.sampler.update(change)
        assert film.stale() == {first: True, second: True}
        film.sampler.update(undo)
    film.scenes[0]["prompt"] = "She leaves."
    assert film.stale() == {first: True, second: True}


def test_the_route_lists_this_scenes_drafts(film):
    first, _other, second = film.draft(), film.draft(2), film.draft()
    for graph in (film.graph(), film.graph("finalize", draft=first)):
        status, answer = film.ask("drafts", graph=graph)
        assert status == 200
        assert [(d["id"], d["usable"], d["reason"]) for d in answer["drafts"]] == [(second, True, ""), (first, True, "")]
    assert {"made", "seed", "width", "final_width", "frames", "pass_1", "sampler", "lora"} <= set(answer["drafts"][0])
    film.scenes[0]["prompt"] = "She leaves."
    drafts = film.ask("drafts")[1]["drafts"]
    assert [d["usable"] for d in drafts] == [False, False] and "its prompt changed since" in drafts[0]["reason"]
    film.scenes = [scene("a"), scene("b", overlap=39)]
    assert film.ask("drafts", 2)[1]["drafts"][0]["reason"] == f"Scene 2 {CONTINUE}"
    assert film.ask("drafts", 3)[0] == 400
    assert film.folders() == []
