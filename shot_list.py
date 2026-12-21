"""Luna-H3-ShotList — scenes of different lengths over one song, from a script.

This scene renders the selected row. Whole script uses Luna-MetaBatch to advance
from the first row to the last after one queue submission. The script is plain text (or JSON) so a song
analysis can write it and a person can fix it in the table on the node; the rules
live in shot_plan.py.

Wiring: `seconds` -> Luna-H3-AssetLoader `seconds` (or Luna-H3-Canvas
`duration_seconds`), `song_start` -> Luna-H3-AssetLoader `song_start`, `frames` ->
the H3 node's `length`, `prompt` -> the prompt writer.
"""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

from comfy_execution.graph_utils import ExecutionBlocker

try:
    from . import project_media
    from . import shotlist_drafts as drafts
    from . import shotlist_takes as takes
    from .shotlist_revision import draft_rows, final_settings, render_choice, take_rows
    from .shotlist_conditioning import bind_scene, route_batch, TEMPLATE
    from .shot_plan import clock, plan_scenes
except ImportError:  # imported flat by the unit tests
    import project_media
    import shotlist_drafts as drafts
    import shotlist_takes as takes
    from shotlist_revision import draft_rows, final_settings, render_choice, take_rows
    from shotlist_conditioning import bind_scene, route_batch, TEMPLATE
    from shot_plan import clock, plan_scenes

NODE = "Luna-H3-ShotList"
if __package__:
    from .film_ports import LIST, ORDER
else:
    from film_ports import LIST, ORDER
THIS_SCENE = "This scene"
FULL_SCRIPT = "Whole script"
FROM_SCENE = "From this scene on"
RESUME = "Resume"
JOIN = "Join only"
MODES = [THIS_SCENE, FULL_SCRIPT, FROM_SCENE, RESUME, JOIN]


def selected_prefix(make, film_id, rows, pinned, scene=1):
    if make == JOIN:
        count = len(rows)
    elif make == RESUME:
        count = takes.first_incomplete(film_id, rows, pinned)
    elif make == FROM_SCENE:
        count = scene - 1
    else:
        raise ValueError(f"No selected prefix for {make!r}")
    return takes.snapshot(film_id, rows, count=count, ids=pinned)


GRIDS = {"H3 (24 fps, 17k+5)": "h3", "LTX (25 fps, 8k+1)": "ltx", "free (24 fps)": "free"}
EXAMPLE = """# One scene per line:  start | length | prompt
# start: m:ss.xx or seconds; empty = right after the previous scene (sharing the overlap)
# length: seconds (5.17) or frames (124f)
0:00.00 | 5.17 | first scene
        | 124f | second scene
"""


class LunaShotList:
    prepare_film_requeue = staticmethod(route_batch)
    DEPRECATED = True
    DESCRIPTION = (
        "Select one scene for this run. Use New / import film for the standalone scene editor. "
        "Set the story, scene direction, multiline prompts and ordered asset roles there. "
        "Connect chain to the scene-aware Luna-H3-AssetLoader.\n\n"
        "Write one scene per line: `start | length | prompt`. Start is the song time "
        "(m:ss.xx or seconds); leave it empty and the scene follows the previous one, "
        "sharing `overlap` frames with it. Length is seconds (5.17) or frames (124f): seconds "
        "become whole frames (half up), then the count rounds up onto the grid, as on "
        "Luna-H3-Canvas; past 362 frames on H3 `info` warns, nothing is cut. Overlap is one "
        "of 0, 22, 39, 90, 141, 192 frames; any other value snaps to the nearest, with a "
        "warning in `info`. A written start inside the scene before snaps its overlap the "
        "same way and moves to match. A JSON list of scenes works too. The table "
        "under the script shows every scene's song window and lets you edit, add and "
        "remove rows; click a row to make it the scene this run makes.\n\n"
        "This scene runs the selected row once. Whole script starts at the first row and "
        "runs all rows with one press of Queue. Connect the same Luna-MetaBatch directly "
        "to ShotList and the film's Luna-SaveVideo. Wire film_fps to that saver's frame_rate, "
        "and preview_fps to the separate, unmanaged scene saver on a simple queue canvas. "
        "The review canvas saves playable candidates internally. Resume continues from the first "
        "missing or stale scene. Join only finishes the selected takes without sampling.\n\n"
        "Wire seconds -> Luna-H3-AssetLoader seconds, song_start -> its song_start, frames "
        "-> the H3 node's length, prompt -> the prompt writer."
    )
    CATEGORY = "Luna-MinimaxH3"
    FUNCTION = "pick"

    RETURN_TYPES = ("INT", "INT", "INT", "FLOAT", "FLOAT", "STRING", "INT", "STRING", "LUNA_H3_CHAIN",
                    "INT", "INT", "FLOAT", "FLOAT", "BOOLEAN", "INT")
    RETURN_NAMES = ("scene", "scenes", "frames", "seconds", "song_start", "prompt", "overlap", "info", "chain",
                    "visible_start", "visible_frames", "preview_fps", "film_fps", "external_sound", "seed")
    OUTPUT_TOOLTIPS = (
        "The scene this run makes, counting from 1.",
        "How many scenes the script has.",
        "This scene's frame count, rounded up onto the grid (past 362 on H3: a warning in info, "
        "not a cut). Wire it to the H3 node's length.",
        "This scene's length in seconds, frames / fps. Wire it to Luna-H3-AssetLoader's seconds "
        "(or Luna-H3-Canvas's duration_seconds).",
        "Where in the song this scene starts, in seconds. Wire it to Luna-H3-AssetLoader's song_start.",
        "This scene's prompt text from the script (may be empty).",
        "How many frames this scene shares with the one before it, one of 22, 39, 90, 141, 192 "
        "(0 for scene 1 and for a scene with its own start that leaves a gap).",
        "One line about this scene, for a note or a log, with any warning: an overlap snapped "
        "onto the list, a moved start, a count past 362 frames.",
        "Current standalone scene for Luna-H3-AssetLoader.chain: ordered asset IDs, roles, visible "
        "frames and absolute audio timing. Legacy scripts leave this output unassigned.",
        "First visible frame inside this render (zero-based). Feeds ImageFromBatch.batch_index for a simple slice.",
        "Number of visible frames from this scene. Feeds ImageFromBatch.length; trim a take only once.",
        "Wire to the unmanaged scene saver's frame_rate on a simple queue canvas. Reviewed films save their own previews, "
        "so there it is on only for a Draft of Luna-H3-Render.",
        "Wire to the managed film saver's frame_rate for Whole script, From this scene on, Resume and Join only.",
        "True when this scene locks external sound. Wire to the latent and delivery audio switches.",
        "Connect to Luna-H3-Sampler.noise_seed. A saved scene seed is fixed. With a blank seed a rerender gets a new take seed.",

    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "script": ("STRING", {
                "multiline": True, "default": EXAMPLE,
                "tooltip": "The scenes, one per line: start | length | prompt. Lines starting "
                           "with # are notes. 'overlap: 22' or 'start: 0:12' on a line of its own "
                           "set those for the whole script. A JSON list of scenes is read too. "
                           "Wire a STRING here to drive it from another node."}),
            "scene": ("INT", {
                "default": 1, "min": 1, "max": 9999, "step": 1, "control_after_generate": True,
                "tooltip": "Row to queue in This scene mode, counting from 1. Keep the control on fixed "
                           "to repeat a scene. Whole script always starts at row 1."}),
            "grid": (list(GRIDS), {
                "default": "H3 (24 fps, 17k+5)",
                "tooltip": "Frame counts the model accepts, and its frame rate. Every length "
                           "rounds up onto the next count (H3: 17k+5 at 24 fps)."}),
            "overlap": ("INT", {
                "default": 22, "min": 0, "max": 361, "step": 1,
                "tooltip": "Frames a scene without its own start shares with the one before: "
                           "one of 0, 22, 39, 90, 141, 192 (the shared list); any other value "
                           "snaps to the nearest, with a warning in info. The song steps back "
                           "this much at each cut, so a continuation lines up. 0 = back to "
                           "back. An 'overlap:' line in the script wins. Goes out on overlap."}),
        }, "optional": {
            "make": (MODES, {"default": THIS_SCENE,
                "tooltip": "This scene saves one candidate. Whole script selects each rendered take. From this scene on reuses the selected prefix. Resume reuses completed selections. Join only writes the selected takes without sampling."}),
            "meta_batch": ("VHS_BatchManager", {"tooltip": "For Whole script, wire the same Luna-MetaBatch "
                "directly to this input and the final Luna-SaveVideo. Scene lengths come from the script."}),
        }, "hidden": {"workflow_prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # A repeat of the same selection is a new queue; the batch index lives in the manager.
        return float("nan")

    def pick(self, script, scene=1, grid="H3 (24 fps, 17k+5)", overlap=22, make=THIS_SCENE,
             meta_batch=None, workflow_prompt=None, unique_id=None, take_selection=None):
        try:
            plan = plan_scenes(script, GRIDS.get(grid, "h3"), overlap)
        except ValueError as e:
            raise RuntimeError(f"[{NODE}] The script: {e}.") from None
        scenes = plan["scenes"]
        if make not in MODES:
            raise ValueError(f"[{NODE}] Unknown queue mode {make!r}")
        film_id = plan.get("film_id")
        if plan.get("project_id"):
            project_media.require_binding(film_id, plan["project_id"])
        if make in (FROM_SCENE, RESUME, JOIN) and not film_id:
            raise ValueError(f"[{NODE}] Save the film in the ShotList editor before using {make}.")
        if not 1 <= int(scene) <= len(scenes):
            raise RuntimeError(f"[{NODE}] Scene {scene} asked, but the script has {len(scenes)} scene(s).")
        whole = make != THIS_SCENE
        # What Luna-H3-Render asks for, None when both passes run. Outside a film the sampler alone looks after it.
        choice = render_choice(workflow_prompt, unique_id) if film_id else None
        if choice and whole:
            raise ValueError("Draft and Finalize make one scene. Set make to This scene, or press Full render.")
        if choice and scenes[int(scene) - 1]["overlap"]:
            raise ValueError(drafts.continues(int(scene)))
        drafting = bool(choice) and choice["mode"] == "draft"
        if meta_batch is not None:
            self._check_saver_wiring(workflow_prompt, unique_id, whole)
        if whole:
            if meta_batch is None:
                raise ValueError(f"[{NODE}] Whole script needs Luna-MetaBatch connected to meta_batch.")
            if __package__:
                from .h3_chain import _advance
            else:
                from h3_chain import _advance
            film_frames = plan.get("film_frames")
            if film_frames is None:
                # Check every legacy row before opening a partly writable film.
                film_frames = 0
                for index, row in enumerate(scenes, 1):
                    visible = row["frames"] - row["overlap"]
                    if visible <= 0:
                        raise ValueError(f"[{NODE}] Scene {index} has no visible frames after its overlap.")
                    film_frames += visible
            n = 1 + _advance(meta_batch, len(scenes), workflow_prompt, unique_id)
            meta_batch.total_frames = film_frames
            if n == 1:
                meta_batch.shotlist_atomic_final = bool(film_id)
                meta_batch.shotlist_run = uuid4().hex
                meta_batch.shotlist_rows = None
                meta_batch.shotlist_prefix = []
                meta_batch.shotlist_emitted = []
        else:
            n = int(scene)
        if not 1 <= n <= len(scenes):
            raise RuntimeError(f"[{NODE}] Scene {n} asked, but the script has {len(scenes)} "
                               f"scene(s). Set scene to 1-{len(scenes)}.")
        s = scenes[n - 1]
        info = (f"Scene {n} of {len(scenes)}: {clock(s['start'])}-{clock(s['start'] + s['seconds'])}, "
                f"{s['frames']} frames ({s['seconds']:.2f} s at {plan['fps']} fps)")
        if s["overlap"]:
            info += f", sharing {s['overlap']} frames with scene {n - 1}"
        if s["frames"] != s["asked"]:
            info += f"; asked {s['asked']} frames, the grid gives {s['frames']}"
        for warning in plan.get("warnings", []) + s.get("warnings", []):
            info += f"; WARNING: {warning}"
        print(f"[{NODE}] {info}")
        record = s.get("chain")
        if film_id:
            if plan.get("scene_routing"):
                uid = str(unique_id)
                if TEMPLATE not in workflow_prompt[uid].get("_meta", {}):
                    raise ValueError("Mixed-mode film routing needs a saved ShotList script at queue submission.")
                expected = bind_scene(workflow_prompt, uid, record)
                if expected != workflow_prompt:
                    raise ValueError(f"Scene {n}: the queued H3 conditioner differs from the saved scene setup.")
            # One immutable selection and one render revision per row for this managed run.
            if not whole or n == 1:
                rows = take_rows(plan, workflow_prompt, unique_id)
                if whole:
                    meta_batch.shotlist_rows = rows
                    if make in (FROM_SCENE, RESUME, JOIN):
                        inputs = workflow_prompt[str(unique_id)]["inputs"]
                        frozen = inputs.get("take_selection")
                        pinned = (json.loads(frozen) if frozen else
                                  takes.pin(film_id, rows, at_ns=inputs.get("take_selection_clock")))
                        meta_batch.shotlist_prefix = selected_prefix(make, film_id, rows, pinned, int(scene))
            else:
                rows = meta_batch.shotlist_rows
            record = dict(rows[n - 1])
            prefix = meta_batch.shotlist_prefix if whole else []
            final = None
            if choice:
                drawn = draft_rows(plan, workflow_prompt, unique_id)
                if not drafting:
                    final = drafts.final(choice, film_id, drawn[n - 1], final_settings(workflow_prompt, choice["sampler"]))
            if drafting:
                record["take"] = drafts.begin(film_id, drawn, n - 1)
            elif n <= len(prefix):
                record["take"] = takes.reuse(film_id, rows, n - 1, prefix)
            else:
                record["take"] = takes.begin_render(film_id, rows, n - 1, automatic=whole,
                                                    expected_prefix=meta_batch.shotlist_emitted if whole else None,
                                                    final=final)
            if plan.get("project_id"):
                record["take"]["project_id"] = plan["project_id"]
                if drafting:
                    record["take"]["made_for"]["project_id"] = plan["project_id"]
            if whole:
                meta_batch.shotlist_emitted.append(record["take"]["id"])
        elif record and record["sound"] == "native" and record["overlap"]:
            record = dict(record, predecessor_sound=scenes[n - 2]["chain"]["sound"])
        if whole and record:
            record = dict(record, film_run=meta_batch.shotlist_run)
            if len({item["chain"]["sound"] for item in scenes}) > 1:
                record["mixed_audio"] = True
            if n == len(scenes) and plan.get("audio_fade_frames"):
                record["audio_fade_frames"] = plan["audio_fade_frames"]
        start = record["visible_start"] if record else s["overlap"]
        end = record["visible_end"] if record else s["frames"]
        fps = float(plan["fps"])
        inactive = ExecutionBlocker(None)
        seed = (record or {}).get("seed", 12345 + n - 1)
        if record and record.get("take"):
            seed = record["take"].get("render_seed", seed)
        progress = {"scene": n, "total": len(scenes), "whole": whole, "film_id": film_id,
                    "reuse": (record or {}).get("take", {}).get("mode") == "reuse"}
        return {"ui": {"luna_shot": [n], "luna_scene_progress": [progress]},
                "result": (n, len(scenes), s["frames"], float(s["seconds"]), float(s["start"]),
                           s["prompt"], s["overlap"], info, record, start, end - start,
                           inactive if whole or film_id and not drafting else fps, fps if whole else inactive,
                           bool(record and record["sound"] == "external"), seed)}

    @classmethod
    def _check_saver_wiring(cls, prompt, unique_id, whole):
        uid = str(unique_id)
        link = prompt[uid]["inputs"].get("meta_batch")
        if link is None and prompt[uid]["class_type"] == LIST:
            link = [uid, cls.RETURN_NAMES.index("film_batch")]
        elif link is None or prompt[str(link[0])]["class_type"] != "Luna-MetaBatch":
            raise ValueError(f"[{NODE}] Connect Luna-MetaBatch directly to meta_batch.")
        film_rate = [uid, cls.RETURN_NAMES.index("film_fps")]
        links = [link]
        if prompt[uid]["class_type"] == LIST:
            links.append([uid, cls.RETURN_NAMES.index("film_batch")])
        savers = [node["inputs"] for node in prompt.values() if node["class_type"] == "Luna-SaveVideo"
                  and node["inputs"].get("meta_batch") in links]
        if whole and not savers:
            if prompt[uid]["class_type"] == LIST:
                raise ValueError(f"[{NODE}] Connect film batch to the final Luna-SaveVideo.meta_batch.")
            raise ValueError(f"[{NODE}] Connect the same Luna-MetaBatch to the film's Luna-SaveVideo.")
        if any(saver.get("frame_rate") != film_rate for saver in savers):
            raise ValueError(f"[{NODE}] Connect film_fps to the managed Luna-SaveVideo.frame_rate "
                             "so This scene cannot start a film requeue.")


try:
    from aiohttp import web
    from server import PromptServer
except ImportError:   # imported outside ComfyUI (tests): no routes
    PromptServer = None

if PromptServer is not None:
    def _pin_on_submit(payload):
        graph = payload.get("prompt", {})
        token = None
        project_tokens = {}
        for uid in list(graph):
            node = graph[uid]
            if node.get("class_type") not in (NODE, LIST):
                continue
            graph = route_batch(graph, uid)
            payload["prompt"] = graph
            node = graph[uid]
            inputs = node.get("inputs", {})
            mode = inputs.get("make")
            if not isinstance(mode, list) and mode not in (JOIN, RESUME, FROM_SCENE):
                continue
            script = inputs.get("script")
            if isinstance(script, str) and not script.lstrip().startswith("{"):
                continue
            # The film and its scene IDs may be supplied by a writer during execution.
            # A single clock transaction also pins all literal scenes at the same instant.
            inputs.pop("take_selection", None)
            inputs["take_selection_clock"] = "unavailable"
            if isinstance(script, str):
                try:
                    film = json.loads(script)
                except ValueError:
                    film = {}
                if isinstance(film, dict) and film.get("project_id"):
                    fid = film.get("film_id")
                    project_media.require_binding(fid, film["project_id"])
                    if fid not in project_tokens:
                        project_tokens[fid] = str(takes.selection_cutoff(fid))
                    inputs["take_selection_clock"] = project_tokens[fid]
                    continue
            if token is None:
                token = str(takes.selection_cutoff())
            inputs["take_selection_clock"] = token
        return payload

    if hasattr(PromptServer.instance, "add_on_prompt_handler"):
        PromptServer.instance.add_on_prompt_handler(_pin_on_submit)

    @PromptServer.instance.routes.get("/lunasave/shot-list/project/{project_id}/{film_id}")
    async def _project_storage(request):
        try:
            await asyncio.to_thread(project_media.require_binding, request.match_info["film_id"],
                                    request.match_info["project_id"])
            return web.json_response({"project_storage": 1})
        except (ValueError, KeyError, OSError):
            return web.json_response({"error": "Connect the Director Projects folder first."}, status=400)

    @PromptServer.instance.routes.post("/lunasave/shot-list/takes")
    async def _review_takes(request):
        try:
            body = await request.json()
            script, graph = body["script"], body["workflow_prompt"]
            if not isinstance(script, str) or len(script) > 1_000_000 or not isinstance(graph, dict):
                raise ValueError("Invalid film or workflow")
            plan = plan_scenes(script, "h3", 0)
            film = plan.get("film_id")
            if not film:
                raise ValueError("Save the film in the ShotList editor to enable takes")
            if plan.get("project_id"):
                await asyncio.to_thread(project_media.require_binding, film, plan["project_id"])
            if body.get("action") == "drafts":
                rows = await asyncio.to_thread(draft_rows, plan, graph, body["unique_id"])
                index = int(body["scene"]) - 1
                if not 0 <= index < len(rows):
                    raise ValueError("The film has no such scene.")
                return web.json_response({"drafts": await asyncio.to_thread(drafts.for_scene, film, rows, index)})
            # Only a read-only historical comparison can use the literal old wiring.
            rows = await asyncio.to_thread(take_rows, plan, graph, body["unique_id"],
                                           as_wired=body.get("as_wired") is True and body.get("action") == "list")
            if body.get("action") == "check":
                mode = body.get("make")
                if mode not in (RESUME, JOIN):
                    raise ValueError("Check supports Resume or Join only.")
                pinned = await asyncio.to_thread(takes.pin, film, rows)
                try:
                    prefix = await asyncio.to_thread(selected_prefix, mode, film, rows, pinned)
                except ValueError as exc:
                    return web.json_response({"ready": False, "reason": str(exc), "selected": pinned})
                first = len(prefix) + 1 if len(prefix) < len(rows) else None
                return web.json_response({"ready": True, "first_render_scene": first, "selected": pinned})
            idx = int(body["scene"]) - 1
            if body.get("action") == "select":
                result = await asyncio.to_thread(takes.select, film, rows, idx, body["take_id"])
            elif body.get("action") == "list":
                result = await asyncio.to_thread(takes.review, film, rows, idx)
            else:
                raise ValueError("Unknown take review action")
            return web.json_response(result)
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/lunasave/shot-list/take-preview/{film_id}/{take_id}")
    async def _preview_take(request):
        try:
            path = takes.folder(request.match_info["film_id"], request.match_info["take_id"])
            movie = path / "preview.mp4"
            if not (path / "take.json").is_file() or movie.is_symlink() or not movie.is_file():
                raise ValueError("Preview unavailable")
            return web.FileResponse(movie, headers={"Content-Type": "video/mp4"})
        except (ValueError, OSError):
            raise web.HTTPNotFound()

    @PromptServer.instance.routes.post("/lunasave/shot-list")
    async def _luna_shot_list(request):
        """The script as the table shows it — the same plan the run uses."""
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "bad request"}, status=400)
        script = body.get("script", "")
        if not isinstance(script, str) or len(script) > 1_000_000:
            return web.json_response({"error": "the script is not text"}, status=400)
        try:
            overlap = float(body.get("overlap", 22))      # plan_scenes snaps it onto the shared list
            plan = plan_scenes(script, GRIDS.get(body.get("grid"), "h3"), overlap)
        except (ValueError, TypeError) as e:
            return web.json_response({"error": str(e)})
        return web.json_response(plan)


class LunaFilmShotList(LunaShotList):
    DEPRECATED = False

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["optional"]["meta_batch"] = ("VHS_BatchManager", {"tooltip":
            "Optional external queue manager. Leave disconnected for ShotList to advance the film itself."})
        return inputs

    RETURN_NAMES = tuple((LunaShotList.RETURN_NAMES + ("film_batch",))[i] for i in ORDER[LIST])
    RETURN_TYPES = tuple((LunaShotList.RETURN_TYPES + ("VHS_BatchManager",))[i] for i in ORDER[LIST])
    OUTPUT_TOOLTIPS = tuple((LunaShotList.OUTPUT_TOOLTIPS + ("Connect to the final Luna-SaveVideo meta_batch. ShotList advances one scene per execution.",))[i] for i in ORDER[LIST])
    DESCRIPTION = "Direct the film scene by scene. Connect scene data to AssetLoader and the chain nodes. Connect film batch and film fps to the final SaveVideo."

    def pick(self, script, scene=1, grid="H3 (24 fps, 17k+5)", overlap=22, make=THIS_SCENE,
             meta_batch=None, workflow_prompt=None, unique_id=None, take_selection=None):
        manager = meta_batch
        if manager is None and make != THIS_SCENE:
            if not hasattr(self, "_film_manager"):
                from nodes import NODE_CLASS_MAPPINGS as registry
                manager_class = registry.get("Luna-MetaBatch")
                if manager_class is None:
                    raise ValueError("Install Luna-Media-Tools to queue and save a whole film.")
                self._film_manager = manager_class()
            manager = self._film_manager
        result = super().pick(script, scene, grid, overlap, make, manager, workflow_prompt, unique_id, take_selection)
        values = (*result["result"], manager)
        result["result"] = tuple(values[i] for i in ORDER[LIST])
        return result


NODE_CLASS_MAPPINGS = {NODE: LunaShotList, LIST: LunaFilmShotList}
NODE_DISPLAY_NAME_MAPPINGS = {NODE: "Luna-H3-ShotList (legacy sockets)", LIST: NODE}
