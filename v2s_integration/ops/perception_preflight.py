"""Exercise the registered tools on a disposable, already-reset ReconstructionEnv."""
import json

from v2s_integration.runtime.session import execute_validated


SETUP = '''import bpy
from mathutils import Vector
scene = bpy.context.scene
for name in ("ProbeFront", "ProbeBack", "ProbeCam"):
    assert scene.objects.get(name) is None, "preflight needs a fresh episode"
for name in ("ProbeWrongSlot", "ProbeFaceMat"):
    assert bpy.data.materials.get(name) is None
wrong = bpy.data.materials.new("ProbeWrongSlot")
right = bpy.data.materials.new("ProbeFaceMat")
right.use_nodes = True
right.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.25
for name, z in (("ProbeFront", 6), ("ProbeBack", 2)):
    bpy.ops.mesh.primitive_cube_add(size=2, location=(113, 144, z))
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(wrong)
    obj.data.materials.append(right)
    for polygon in obj.data.polygons:
        polygon.material_index = 1
bpy.ops.object.camera_add(location=(113,144,12), rotation=(0,0,0))
cam = bpy.context.object
cam.name = "ProbeCam"
cam.data.type = "PERSP"
cam.data.lens = 35
scene.render.resolution_x = 640
scene.render.resolution_y = 480
scene.render.resolution_percentage = 100
bpy.context.view_layer.update()
'''


def check(env):
    """Adds two test cubes and a camera. Run only in a separate preflight episode."""
    def call(name, **arguments):
        result, log = execute_validated(env.session, name, arguments)
        if result.status != "succeeded":
            raise RuntimeError(f"{name} failed ({log.get('error_type')}): {result.text[:320]}")
        return result

    def query(name, **args):
        if name in {"scene.project_camera", "scene.pick_pixels"} and not env.session.registry.permitted(name):
            mode = "project" if name == "scene.project_camera" else "pick_pixels"
            return json.loads(call("scene.camera_probe", mode=mode, **args).text)
        return json.loads(call(name, **args).text)

    call("execute_blender_code", code=SETUP)
    projected = query("scene.project_camera", camera="ProbeCam", object_names=["ProbeFront"],
                      world_points=[[113,144,7], [113,144.75,7], [113,144,13]])
    center, above, behind = projected["points"]
    assert center["in_frame"] and all(abs(v - .5) < 1e-5 for v in center["uv"])
    assert above["uv"][1] < .5 and behind["uv"] is None and behind["depth"] < 0
    assert projected["objects"][0]["outside_frame"] is False
    picked = query("scene.pick_pixels", camera="ProbeCam",
                   pixels=[[.5,.5], above["uv"]], max_hits=2)
    front, back = picked["pixels"][0]["hits"]
    assert (front["object"], back["object"]) == ("ProbeFront", "ProbeBack")
    assert front["material"] == "ProbeFaceMat" and front["material_slot"] == 1
    assert abs(front["world"][2] - 7) < 1e-4 and abs(front["depth"] - 5) < 1e-4
    assert front["normal_world"][2] > .999
    off_center = picked["pixels"][1]["hits"][0]
    assert off_center["object"] == "ProbeFront" and abs(off_center["world"][1] - 144.75) < 2e-4, off_center
    spatial = query("scene.spatial_check", object_names=["ProbeFront","ProbeBack"])
    assert spatial["objects"][0]["bottom_minus_ground"] == 5 and spatial["objects"][0]["faces"] == 6
    assert abs(spatial["pairs"][0]["aabb_gap"] - 2) < 1e-5
    mats = query("scene.inspect_material", object_names=["ProbeFront"])
    mat = next(m for m in mats["materials"] if m["name"] == "ProbeFaceMat")
    assert abs(mat["principled"][0]["inputs"]["Roughness"] - .25) < 1e-5
    assert mat["links_total"] and mats["objects"][0]["slots"] == ["ProbeWrongSlot","ProbeFaceMat"]

    rendered = call("render_scene_view", view="auto", max_size=96, object_names=["ProbeFront"], lighting="studio")
    assert rendered.images, "auto render did not return an image"
    auto = query("scene.project_camera", world_points=[[113,144,6]])
    assert auto["view"] == "last_render" and auto["resolution"] == [96,96]
    assert auto["camera"].startswith("MCP_InspectionCamera") and auto["points"][0]["in_frame"]
    assert all(abs(v - .5) < 2e-4 for v in auto["points"][0]["uv"])
    picked_auto = query("scene.pick_pixels", pixels=[auto["points"][0]["uv"]])
    assert picked_auto["pixels"][0]["hits"][0]["object"] == "ProbeFront"
    # The page boundary is exercised by a real scene large enough to cross it.
    call("execute_blender_code", code="""import bpy
source = bpy.data.objects["ProbeFront"]
for i in range(13):
    copy = source.copy()
    copy.name = f"PageFixture{i:02d}"
    bpy.context.scene.collection.objects.link(copy)""")
    first_page = query("scene.spatial_check")
    second_page = query("scene.spatial_check", offset=first_page["next_offset"])
    first_names = [obj["name"] for obj in first_page["objects"]]
    second_names = [obj["name"] for obj in second_page["objects"]]
    assert first_page["truncated"] and first_page["next_offset"] == len(first_names) == 12
    assert second_names and first_names[-1] < second_names[0]
    assert first_page["total"] == second_page["total"] >= 15
    return {"spatial_page_total": first_page["total"], "spatial_second_offset": second_page["offset"],
            "named_camera_depth": front["depth"], "named_camera_hit": front["object"],
            "off_center_world_y": off_center["world"][1],
            "hit_face_material": front["material"], "second_hit": back["object"],
            "negative_depth": behind["depth"], "aabb_gap": spatial["pairs"][0]["aabb_gap"],
            "material_roughness": mat["principled"][0]["inputs"]["Roughness"],
            "auto_camera_hit": picked_auto["pixels"][0]["hits"][0]["object"],
            "auto_render_size": auto["resolution"], "auto_center_uv": auto["points"][0]["uv"]}
