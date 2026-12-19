"""Luna-MinimaxH3 — the nodes MiniMax H3 needs and does not ship. Twenty-one nodes, category "Luna-MinimaxH3".

Node id = display name:
  Luna-H3-Canvas, Luna-H3-ConcatAVLatent, Luna-H3-ReferenceLoader, Luna-H3-AssetLoader,
  Luna-H3-RefsOut, Luna-H3-ShotList, Luna-H3-LoopStart, Luna-H3-LoopScene, Luna-H3-LoopProfile,
  Luna-H3-GuideApply, Luna-H3-GuideClip, Luna-H3-LoopEnd, Luna-H3-Sampler,
  Luna-H3-Chain, Luna-H3-ChainContinue, Luna-H3-ChainRemember, Luna-H3-ChainJoin, Luna-H3-ImageSampler,
  Luna-H3-ImageConditioning, Luna-H3-ImageStudy, Luna-H3-Render.

Thirteen of them (Canvas, ConcatAVLatent, the Loop and Guide nodes, Sampler, Render, ImageSampler, ImageConditioning,
ImageStudy) are V3 `io.ComfyNode` classes;
the other eight (ReferenceLoader, AssetLoader, RefsOut, ShotList, the four Chain nodes) are V1 classes.
ComfyUI's loader takes `NODE_CLASS_MAPPINGS` first and only falls through to `comfy_entrypoint` when it
is absent (`nodes.py`, "V1 node definition" / "V3 Extension Definition"), so a pack is one or the other.
This pack uses the V1 mapping for all twenty-one and puts each V3 class in it under its schema's node id, the
way Luna-Media-Tools registers its V3 Luna-Ideogram. The frontend lives in one folder, web/.

Luna-H3-Sampler came from the separate Luna-H3-Sampler pack (2026-10-29). Its recipes route
(GET /luna_sampler/recipes) and the list of drafts (GET /luna_h3/drafts) are registered here at import, because the V1 path
has no `on_load`.
"""

import folder_paths

from .example_assets import place_assets as _place_example_assets
from .h3_canvas import LunaMiniMaxH3Canvas
from .h3_latent import LunaH3ConcatAVLatent
from .h3_loop import LunaH3LoopEnd, LunaH3LoopStart
from .h3_loop_guide import LunaH3GuideApply, LunaH3GuideClip
from .h3_loop_scene import LunaH3LoopProfile, LunaH3LoopScene
from .luna_drafts import register_routes as _register_draft_routes
from .luna_recipes import register_routes as _register_sampler_routes
from .luna_render import LunaH3Render
from .luna_sampler import LunaH3Sampler
from .h3_image_conditioning import LunaH3ImageConditioning
from .h3_image_sampler import LunaH3ImageSampler
from .h3_image_study import LunaH3ImageStudy
from .asset_loader import (
    NODE_CLASS_MAPPINGS as _LOADER_C,
    NODE_DISPLAY_NAME_MAPPINGS as _LOADER_D,
)
from .h3_reference_loader import (
    NODE_CLASS_MAPPINGS as _REFS_C,
    NODE_DISPLAY_NAME_MAPPINGS as _REFS_D,
)
from .h3_refs_out import (
    NODE_CLASS_MAPPINGS as _OUT_C,
    NODE_DISPLAY_NAME_MAPPINGS as _OUT_D,
)
from .shot_list import (
    NODE_CLASS_MAPPINGS as _SHOT_C,
    NODE_DISPLAY_NAME_MAPPINGS as _SHOT_D,
)
from .h3_chain import (
    NODE_CLASS_MAPPINGS as _CHAIN_C,
    NODE_DISPLAY_NAME_MAPPINGS as _CHAIN_D,
)

_V3_NODES = (LunaMiniMaxH3Canvas, LunaH3ConcatAVLatent, LunaH3LoopStart, LunaH3LoopEnd,
             LunaH3LoopScene, LunaH3LoopProfile, LunaH3GuideApply, LunaH3GuideClip, LunaH3Sampler,
             LunaH3Render, LunaH3ImageSampler, LunaH3ImageConditioning, LunaH3ImageStudy)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for _cls in _V3_NODES:
    _schema = _cls.GET_SCHEMA()
    NODE_CLASS_MAPPINGS[_schema.node_id] = _cls
    NODE_DISPLAY_NAME_MAPPINGS[_schema.node_id] = _schema.display_name

for _c, _d in ((_LOADER_C, _LOADER_D), (_REFS_C, _REFS_D), (_OUT_C, _OUT_D), (_SHOT_C, _SHOT_D), (_CHAIN_C, _CHAIN_D)):
    NODE_CLASS_MAPPINGS.update(_c)
    NODE_DISPLAY_NAME_MAPPINGS.update(_d)

_register_sampler_routes()
_register_draft_routes()
_place_example_assets(folder_paths.get_input_directory())    # the example workflows' pictures

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
