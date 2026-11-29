"""Read-only measurements of the student's current Blender scene."""
import json
from functools import partial
from pathlib import Path

from tools.base import ToolResult, ToolSpec


def names(limit=12):
    return {"type": "array", "items": {"type": "string", "minLength": 1},
            "minItems": 1, "maxItems": limit, "uniqueItems": True}


def coordinates(dim, limit, unit=False):
    component = {"type": "number"}
    if unit:
        component.update(minimum=0, maximum=1)
    return {"type": "array", "minItems": 1, "maxItems": limit, "items": {
        "type": "array", "minItems": dim, "maxItems": dim, "items": component}}


CAMERA = {
    "type": "object", "additionalProperties": False, "required": ["mode"],
    "properties": {
        "mode": {"enum": ["project", "pick_pixels"]},
        "view": {"enum": ["last_render", "active_camera"],
                 "description": "Defaults to the last successful render_scene_view. active_camera uses current scene render settings."},
        "camera": {"type": "string", "minLength": 1, "description": "Use this named camera and the current scene render aspect instead of view."},
        "object_names": names(), "world_points": coordinates(3, 16),
        "pixels": coordinates(2, 16, unit=True),
        "max_hits": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
    }, "allOf": [
        {"not": {"required": ["camera", "view"]}},
        {"if": {"properties": {"mode": {"const": "project"}}},
         "then": {"anyOf": [{"required": ["object_names"]}, {"required": ["world_points"]}],
                  "not": {"anyOf": [{"required": ["pixels"]}, {"required": ["max_hits"]}]}},
         "else": {"required": ["pixels"],
                  "not": {"anyOf": [{"required": ["object_names"]}, {"required": ["world_points"]}]}}},
    ],
}
SPATIAL = {"type": "object", "additionalProperties": False, "properties": {
    "object_names": names(), "ground_z": {"type": "number", "default": 0},
}}
MATERIAL = {"type": "object", "additionalProperties": False, "properties": {
    "object_names": names(6), "material_names": names(6),
}, "oneOf": [{"required": ["object_names"]}, {"required": ["material_names"]}]}

TOOLS = {
    "scene.camera_probe": (CAMERA, "Project world_points or named object bounds, or pick pixels on the current "
        "Blender scene. UV is normalized from the TOP LEFT. Defaults to the last successful render_scene_view "
        "framing, including temporary auto views. Specify camera for a named camera at the scene's render aspect. "
        "Pick reports the first geometric hit and its face material, optionally up to four distinct objects. "
        "Alpha, shaders and final pixel color may differ. Never use a reference photo as a calibrated render."),
    "scene.spatial_check": (SPATIAL, "Inspect evaluated world bounds, bottom relative to ground_z (default 0), "
        "mesh face count and negative scale. Pair results are AABB gaps or overlap candidates, not mesh intersections. "
        "Select up to 12 geometry object names; omitted names use the first 12 alphabetically."),
    "scene.inspect_material": (MATERIAL, "Read material slots of named objects OR inspect named materials in the current "
        "scene. Returns bounded Principled inputs, node links and image availability. Values marked linked are driven "
        "by a node. This does not sample final rendered colors."),
}


def run_query(scene_provider, operation, arguments):
    # Backend and client can have different Python paths. Run the bundled source in Blender.
    source = Path(__file__).with_name("perception_queries.py").read_text(encoding="utf-8")
    code = source + f"\nprint(json.dumps(query({operation!r}, {arguments!r}), allow_nan=False))"
    result = ToolResult.from_legacy(scene_provider.mcp.call_tool_rich("execute_blender_code", {"code": code}))
    if result.status != "succeeded":
        return ToolResult(result.text[:1200], status="failed", error_type="scene_query")
    try:
        payload = json.loads(result.text.removeprefix("Code executed successfully:").strip())
    except ValueError:
        return ToolResult("ERROR: invalid response from Blender scene query", status="failed", error_type="scene_query")
    return ToolResult(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def register_perception(registry, scene_provider):
    for name, (schema, description) in TOOLS.items():
        if registry.allowed_tools is not None and name in registry.allowed_tools:
            registry.register(ToolSpec(name, description, schema, "perception", "active_3d_v1"),
                              partial(run_query, scene_provider, name))
