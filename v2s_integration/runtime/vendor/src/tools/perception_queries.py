"""Executed inside Blender via the existing MCP execute_code bridge."""
import itertools
import json
import math
import os

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


GEOMETRY = {"MESH", "CURVE", "FONT", "SURFACE", "META", "POINTCLOUD", "VOLUME"}


def nums(values):
    return [round(float(v), 6) for v in values]


def corners(obj):
    if obj.type not in GEOMETRY or (obj.type == "MESH" and not obj.data.vertices):
        return []
    return [obj.matrix_world @ Vector(local) for local in obj.bound_box]


def bounds(points):
    return ([min(p[i] for p in points) for i in range(3)],
            [max(p[i] for p in points) for i in range(3)])


def get_view(scene, graph, args):
    if args.get("view", "last_render") == "last_render" and "camera" not in args:
        frame = bpy.app.driver_namespace.get("ROLL3D_LAST_INSPECTION_VIEW")
        if frame is None:
            raise ValueError("Call render_scene_view first, or provide camera or view=active_camera.")
    else:
        cam = scene.objects.get(args["camera"]) if "camera" in args else scene.camera
        if cam is None or cam.type != "CAMERA":
            raise ValueError("Requested camera is missing from the current scene.")
        cam = cam.evaluated_get(graph)
        render = scene.render
        if render.use_border and render.use_crop_to_border:
            raise ValueError("Cropped render border is unsupported; use last_render.")
        projection = cam.calc_matrix_camera(graph, x=render.resolution_x, y=render.resolution_y,
                                            scale_x=render.pixel_aspect_x, scale_y=render.pixel_aspect_y)
        frame = {"name": cam.name, "source": "scene_camera", "type": cam.data.type,
                 "resolution": [max(1, v * render.resolution_percentage // 100)
                                for v in (render.resolution_x, render.resolution_y)],
                 "view_matrix": cam.matrix_world.normalized().inverted(), "projection_matrix": projection,
                 "clip": [cam.data.clip_start, cam.data.clip_end]}
    if frame["type"] not in {"ORTHO", "PERSP"}:
        raise ValueError("Only perspective and orthographic cameras support this projection.")
    return frame


def project_point(point, view, projection, clip):
    eye = view @ point
    depth = -eye.z
    result = {"uv": None, "depth": round(depth, 6), "in_frame": False}
    if depth <= 0:
        return result
    projected = projection @ eye.to_4d()
    u = (1 + projected.x / projected.w) / 2
    v = (1 - projected.y / projected.w) / 2
    result.update(uv=nums((u, v)), in_frame=bool(clip[0] <= depth <= clip[1] and 0 <= u <= 1 and 0 <= v <= 1))
    return result


def project_bounds(obj, view, projection, clip):
    points = corners(obj)
    if not points:
        return {"name": obj.name, "bbox_uv": None, "status": "no_geometry_bounds"}
    depths = [-(view @ p).z for p in points]
    clipped = [p for p, z in zip(points, depths) if clip[0] <= z <= clip[1]]
    # Clip the twelve box edges in depth before dividing by w. Blender bound_box
    # corners 0..3 and 4..7 are opposing winding loops.
    edges = [(i + offset, (i + 1) % 4 + offset) for offset in (0, 4) for i in range(4)]
    for i, j in edges + [(i, i + 4) for i in range(4)]:
        for plane in clip:
            if min(depths[i], depths[j]) < plane < max(depths[i], depths[j]):
                clipped.append(points[i].lerp(points[j], (plane - depths[i]) / (depths[j] - depths[i])))
    row = {"name": obj.name, "depth_range": nums([min(depths), max(depths)]), "bbox_uv": None,
           "outside_frame": True}
    if clipped:
        uv = [project_point(p, view, projection, clip)["uv"] for p in clipped]
        uv = [p for p in uv if p is not None]
        if uv:
            u, v = zip(*uv)
            row.update(bbox_uv=[min(u), min(v), max(u), max(v)],
                       outside_frame=max(u) < 0 or min(u) > 1 or max(v) < 0 or min(v) > 1)
    return row


def hit_material(obj, location, instance_matrix, face, graph, mesh_trees):
    obj_eval = obj.evaluated_get(graph)
    # With modifiers, scene.ray_cast can return an original polygon index (or -1).
    # Resolve the evaluated surface at the actual hit; indices below always refer
    # to the list used to build this tree and thus to its evaluated material slots.
    if obj.type != "MESH" or obj.modifiers or not 0 <= face < len(obj_eval.data.polygons):
        key = obj_eval.as_pointer()
        if key not in mesh_trees:
            mesh = obj_eval.to_mesh()
            try:
                polygons = list(mesh.polygons) if mesh else []
                mesh_trees[key] = (BVHTree.FromPolygons([v.co for v in mesh.vertices],
                                                        [p.vertices[:] for p in polygons]),
                                   [p.material_index for p in polygons]) if polygons else (None, [])
            finally:
                obj_eval.to_mesh_clear()
        tree, indices = mesh_trees[key]
        face = tree.find_nearest(instance_matrix.inverted_safe() @ location)[2] if tree else None
        slot = indices[face] if face is not None else None
    else:
        slot = obj_eval.data.polygons[face].material_index
    material = obj_eval.material_slots[slot].material if slot is not None and slot < len(obj_eval.material_slots) else None
    return {"face": face, "material_slot": slot if material else None,
            "material": material.name if material else None}


def pick(scene, graph, pixel, max_hits, view, camera_world, inverse_projection, clip, mesh_trees):
    x, y = 2 * pixel[0] - 1, 1 - 2 * pixel[1]
    def unproject(z):
        p = inverse_projection @ Vector((x, y, z, 1))
        return p.xyz / p.w
    # Subtract points in camera coordinates; subtracting near-plane world points
    # far from the world origin loses precision even at ordinary room scales.
    eye_near = unproject(-1)
    start = camera_world @ eye_near
    direction = (camera_world.to_3x3() @ (unproject(0) - eye_near)).normalized()
    axial_rate = -(view.to_3x3() @ direction).z
    if axial_rate <= 0:
        raise ValueError("Degenerate camera ray.")
    distance = (clip[1] + (view @ start).z) / axial_rate
    offset, hits, seen = 0.0, [], set()
    exhausted = False
    for _ in range(128):
        if offset >= distance:
            break
        hit, loc, normal, face, obj, matrix = scene.ray_cast(
            graph, start + direction * offset, direction, distance=distance - offset)
        if not hit:
            break
        depth = -(view @ loc).z
        ident = (obj.name, tuple(value for row in matrix for value in row))
        if ident not in seen and not obj.hide_render and obj.visible_get():
            seen.add(ident)
            hits.append({"object": obj.name, "world": nums(loc), "normal_world": nums(normal),
                         "depth": round(depth, 6), **hit_material(obj, loc, matrix, face, graph, mesh_trees)})
            if len(hits) >= max_hits:
                break
        travelled = (loc - start).dot(direction)
        # Advance past this surface at Blender's single-precision world scale.
        epsilon = max(1e-6, 2e-7 * max(1.0, loc.length, abs(travelled)))
        offset = max(offset, travelled) + epsilon
    else:
        exhausted = True
    return {"uv": nums(pixel), "hits": hits, "traversal_cap_reached": exhausted}


def camera_probe(scene, graph, args):
    frame = get_view(scene, graph, args)
    view = Matrix(frame["view_matrix"])
    projection = Matrix(frame["projection_matrix"])
    clip = frame["clip"]
    response = {"camera": frame["name"], "view": frame["source"], "resolution": frame["resolution"],
                "uv_origin": "top_left", "depth_axis": "camera_forward"}
    if args["mode"] == "project":
        response["points"] = [project_point(Vector(point), view, projection, clip) for point in args.get("world_points", [])]
        response["objects"] = []
        for name in args.get("object_names", []):
            obj = scene.objects.get(name)
            response["objects"].append(project_bounds(obj.evaluated_get(graph), view, projection, clip)
                                       if obj else {"name": name, "status": "unknown_object"})
    else:
        camera_world, inverse_projection = view.inverted(), projection.inverted()
        mesh_trees = {}
        response["pixels"] = [pick(scene, graph, pixel, args.get("max_hits", 1), view, camera_world,
                                   inverse_projection, clip, mesh_trees)
                              for pixel in args["pixels"]]
    return response


def spatial_check(scene, graph, args):
    available = sorted(o.name for o in scene.objects if o.type in GEOMETRY)
    explicit = "object_names" in args
    offset = args.get("offset", 0)
    names = args["object_names"] if explicit else available[offset:offset + 12]
    ground = args.get("ground_z", 0)
    objects, boxes = [], {}
    for name in names:
        obj = scene.objects.get(name)
        if obj is None:
            objects.append({"name": name, "status": "unknown_object"})
            continue
        obj = obj.evaluated_get(graph)
        points = corners(obj)
        row = {"name": name, "type": obj.type, "bounds": None, "faces": None, "hide_render": obj.hide_render,
               "negative_local_scale_axes": [axis for axis, v in zip("xyz", obj.scale) if v < 0],
               "world_mirrored": obj.matrix_world.to_3x3().determinant() < 0}
        if obj.type == "MESH":
            row["faces"] = len(obj.data.polygons)
        if points:
            lo, hi = boxes[name] = bounds(points)
            row.update(bounds=[nums(lo), nums(hi)], bottom_minus_ground=round(lo[2] - ground, 6))
        objects.append(row)
    pairs = []
    for a, b in itertools.combinations(boxes, 2):
        alo, ahi = boxes[a]
        blo, bhi = boxes[b]
        overlap = [min(ahi[i], bhi[i]) - max(alo[i], blo[i]) for i in range(3)]
        gap = math.sqrt(sum(min(value, 0) ** 2 for value in overlap))
        pairs.append({"objects": [a, b], "aabb_gap": round(gap, 6), "overlap_xyz": nums(max(x, 0) for x in overlap)})
    next_offset = offset + len(names) if not explicit and offset + len(names) < len(available) else None
    return {"truncated": next_offset is not None, "next_offset": next_offset,
            "offset": None if explicit else offset, "total": len(names) if explicit else len(available),
            "scene_geometry_count": len(available), "ground_z": ground, "objects": objects, "pairs": pairs,
            "omitted_default_objects": len(available) - len(names) if not explicit else 0}


def summarize_material(mat):
    tree = mat.node_tree if mat.use_nodes else None
    row = {"name": mat.name, "diffuse_rgba": nums(mat.diffuse_color), "nodes_enabled": bool(tree)}
    if not tree:
        return row
    nodes, links = list(tree.nodes), list(tree.links)
    shaders, images = [], []
    for node in nodes:
        if node.type == "BSDF_PRINCIPLED" and len(shaders) < 3:
            values = {}
            for name in ("Base Color", "Roughness", "Metallic", "Alpha", "Transmission Weight",
                         "Coat Weight", "Emission Color", "Emission Strength"):
                socket = node.inputs.get(name)
                if socket:
                    value = socket.default_value
                    values[name] = "linked" if socket.is_linked else (
                        round(float(value), 6) if isinstance(value, (float, int)) else nums(value))
            shaders.append({"node": node.name, "inputs": values})
        if node.type == "TEX_IMAGE" and len(images) < 8:
            image = node.image
            status = "unassigned"
            if image:
                status = "available_or_managed"
                if image.source == "FILE" and not image.packed_files:
                    path = bpy.path.abspath(image.filepath, library=image.library)
                    status = "file_present" if os.path.isfile(path) else "file_missing"
            images.append({"node": node.name, "image": image.name if image else None, "status": status,
                           "color_output_linked": node.outputs[0].is_linked})
    row.update(principled=shaders, images=images, nodes_total=len(nodes), links_total=len(links),
               links=[[l.from_node.name, l.from_socket.name, l.to_node.name, l.to_socket.name] for l in links[:16]],
               nodes=[[n.name, n.type] for n in nodes[:16]])
    return row


def inspect_material(scene, graph, args):
    objects, materials, missing = [], {}, []
    if "object_names" in args:
        for name in args["object_names"]:
            obj = scene.objects.get(name)
            if obj is None:
                objects.append({"name": name, "status": "unknown_object"})
                continue
            slots = obj.evaluated_get(graph).material_slots
            objects.append({"name": name, "slot_count": len(slots),
                            "slots": [s.material.name if s.material else None for s in list(slots)[:12]]})
            for s in list(slots)[:12]:
                if s.material:
                    materials[s.material.name] = s.material
    else:
        wanted = set(args["material_names"])
        for obj in scene.objects:
            for s in obj.evaluated_get(graph).material_slots:
                if s.material and s.material.name in wanted:
                    materials[s.material.name] = s.material
        missing = sorted(wanted - materials.keys())
    return {"objects": objects, "materials": [summarize_material(m) for m in list(materials.values())[:6]],
            "omitted_materials": max(0, len(materials) - 6), "missing_materials": missing}


def query(operation, args):
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    if operation in ("scene.project_camera", "scene.pick_pixels"):
        mode = "project" if operation == "scene.project_camera" else "pick_pixels"
        return camera_probe(bpy.context.scene, graph, dict(args, mode=mode))
    fn = {"scene.camera_probe": camera_probe, "scene.spatial_check": spatial_check,
          "scene.inspect_material": inspect_material}[operation]
    return fn(bpy.context.scene, graph, args)
