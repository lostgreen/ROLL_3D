"""Blender CPU worker: attribute-safe local face cleanup and indoor views."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_a_hssd_geometry import EPS, compare_face_multiset, foreground_metrics, inside_polygon, match_face_attributes, material_property_provenance, reverse_groups

AUDIT_VERSION='plan_a_hssd_v2_tolerant_attributes_full_frame'


def dump(path, value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def gltf_materials(path):
    with path.open('rb') as f:
        assert f.read(4)==b'glTF';f.read(8);length,kind=struct.unpack('<II',f.read(8));assert kind==0x4E4F534A
        doc=json.loads(f.read(length).rstrip(b'\0 '))
    materials=[dict(index=i,name=m.get('name'),doubleSided=m.get('doubleSided',False),
                    alphaMode=m.get('alphaMode','OPAQUE')) for i,m in enumerate(doc.get('materials',[]))]
    return dict(materials=materials,contract='Original GLB JSON, not Blender defaults',
                duplicate_material_names=[name for name,n in Counter(m['name'] for m in materials).items() if n>1])


def world_bbox(obj):
    points=[obj.matrix_world@v.co for v in obj.data.vertices]
    return [[min(p[i] for p in points) for i in range(3)], [max(p[i] for p in points) for i in range(3)]]


def records(obj,triangles_only=True):
    mesh=obj.data;world=[obj.matrix_world@v.co for v in mesh.vertices];result=[]
    for polygon in mesh.polygons:
        if triangles_only and len(polygon.vertices)!=3:
            continue
        indices=list(polygon.vertices);positions=[world[i] for i in indices]
        normal=(positions[1]-positions[0]).cross(positions[2]-positions[0])
        if normal.length<1e-12:
            if triangles_only:
                continue
            normal=Vector()
        else:
            normal.normalize()
        slot=obj.material_slots[polygon.material_index] if polygon.material_index<len(obj.material_slots) else None
        material=(polygon.material_index,slot.material.name if slot and slot.material else None)
        uv=[[list(layer.data[li].uv) for li in polygon.loop_indices] for layer in mesh.uv_layers]
        colors=[]
        for layer in mesh.color_attributes:
            if layer.domain not in ['CORNER','POINT']:
                continue
            colors.append([list(layer.data[li if layer.domain=='CORNER' else vi].color)
                           for li,vi in zip(polygon.loop_indices,polygon.vertices)])
        result.append(dict(index=polygon.index,positions=[list(p) for p in positions],normal=list(normal),
                           material=material,smooth=polygon.use_smooth,uv=uv,colors=colors))
    return result


def tree(obj):
    mesh=obj.data;mesh.calc_loop_triangles()
    return BVHTree.FromPolygons([obj.matrix_world@v.co for v in mesh.vertices],
        [tuple(t.vertices) for t in mesh.loop_triangles],all_triangles=True)


def cleanup(obj,material_lookup):
    original=obj.data;rr=records(obj);pairs,conflicts=reverse_groups(rr)
    if not pairs and not conflicts:
        return None
    row=dict(object=obj.name,source_mesh=original.name,eligible_reverse_pairs=len(pairs),attribute_conflicts=conflicts,
             world_determinant=obj.matrix_world.determinant(),custom_normals_before=bool(original.has_custom_normals),
             vertices_before=len(original.vertices),faces_before=len(original.polygons),bbox_before=world_bbox(obj),
             uv_layer_names_before=[l.name for l in original.uv_layers],material_slots_before=[s.material.name if s.material else None for s in obj.material_slots],
             applied=False,attribute_gate_pass=False,bbox_gate_pass=False,two_sided_geometry_gate_pass=False)
    row['original_doubleSided']=[dict(blender_material=s.material.name if s.material else None,
        source_matches=material_lookup.get(s.material.name,[]) if s.material else [],
        blender_use_backface_culling=bool(s.material.use_backface_culling) if s.material else None) for s in obj.material_slots]
    for slot in row['original_doubleSided']:
        slot['source_property_resolution']=material_property_provenance(slot['source_matches'])
    row['double_sided_provenance_gate']=bool(row['original_doubleSided']) and all(slot['source_property_resolution']['properties_consistent'] for slot in row['original_doubleSided'])
    row['source_material_index_mapping_exact']=bool(row['original_doubleSided']) and all(slot['source_property_resolution']['source_index_unique'] for slot in row['original_doubleSided'])
    row['double_sided_provenance_note']='Properties may be known when same-name source indices all agree on doubleSided/alphaMode; exact source-index uniqueness is reported separately. No-name or conflicting-property matches remain unknown.'
    if conflicts:
        # Shared corner vertices can connect safe and conflicting duplicates.
        # Hold this mesh as a unit rather than drop a distinct reverse appearance.
        row['reason']='opposite_side_attributes_conflict_or_ambiguous_group; mesh_untouched'
        return row
    if not pairs:
        return row
    before_records=records(obj,triangles_only=False)
    targeted_face_indices={index for pair in pairs for index in pair['faces']}
    targeted_vertices={v for i in targeted_face_indices for v in original.polygons[i].vertices}
    world=obj.matrix_world.copy();inverse=world.inverted()
    obj.data=original.copy();bm=bmesh.new();bm.from_mesh(obj.data);bm.verts.ensure_lookup_table()
    bm.transform(world)
    bmesh.ops.remove_doubles(bm,verts=[bm.verts[i] for i in sorted(targeted_vertices)],dist=EPS)
    faces_after_weld=len(bm.faces)
    bm.transform(inverse);bm.to_mesh(obj.data);bm.free();obj.data.update()
    after_records=records(obj,triangles_only=False);bbox_after=world_bbox(obj)
    attribute_comparison=compare_face_multiset(before_records,after_records,pairs)
    bbox_delta=max(abs(a-b) for aa,bb in zip(row['bbox_before'],bbox_after) for a,b in zip(aa,bb))
    row.update(vertices_after=len(obj.data.vertices),faces_after=len(obj.data.polygons),
        implicit_faces_removed_by_weld=row['faces_before']-faces_after_weld,
        targeted_face_indices=sorted(targeted_face_indices),targeted_vertex_count=len(targeted_vertices),
        bbox_after=bbox_after,bbox_max_delta_m=bbox_delta,uv_layer_names_after=[l.name for l in obj.data.uv_layers],
        custom_normals_after=bool(obj.data.has_custom_normals),
        material_slots_after=[s.material.name if s.material else None for s in obj.material_slots])
    row['retained_face_attribute_comparison']=attribute_comparison
    row['attribute_gate_pass']=attribute_comparison['pass_gate'] and row['uv_layer_names_before']==row['uv_layer_names_after'] and row['material_slots_before']==row['material_slots_after']
    row['bbox_gate_pass']=bbox_delta<=EPS
    # All expected duplicate pairs must disappear without losing other faces.
    remaining,remaining_conflicts=reverse_groups(records(obj))
    row['remaining_reverse_pairs']=len(remaining);row['remaining_attribute_conflicts']=len(remaining_conflicts)
    # Tiny bevel triangles can move within the permitted weld tolerance and
    # make an old center ray miss both sides. Choose a sizeable, verified
    # retained triangle from a planned duplicate pair instead.
    def area(record):
        a,b,c=(Vector(p) for p in record['positions'])
        return (b-a).cross(c-a).length/2
    approved=[r for r in rr if r['index'] in targeted_face_indices]
    first=max(approved,key=area)
    compatible=[r for r in after_records if len(r['positions'])==3 and match_face_attributes(first,r) is not None]
    if compatible:
        first=max(compatible,key=area)
    row['two_sided_probe_selection']='largest approved reverse-pair triangle, matched to retained corner attributes when possible'
    center=sum((Vector(p) for p in first['positions']),Vector())/3;normal=Vector(first['normal'])
    bvh=tree(obj);side=[]
    for sign in [-1,1]:
        start=center+normal*(.01*sign);hit=bvh.ray_cast(start,normal*(-sign),.02)
        side.append(dict(side=sign,hit=hit[0] is not None,distance_m=hit[3] if hit[0] is not None else None))
    row['two_sided_geometric_rays']=side
    row['ray_scope']='Triangle geometry only; BVH rays do not enforce material backface culling. Representative two-sided renders supplement these checks.'
    row['two_sided_geometry_gate_pass']=all(s['hit'] for s in side)
    row['applied']=row['attribute_gate_pass'] and row['bbox_gate_pass'] and row['two_sided_geometry_gate_pass'] and not remaining and not remaining_conflicts
    if row['applied']:
        row['reason']='local_targeted_vertices_welded; protected face/UV/material multiset preserved'
        row['patch_center']=list(center);row['patch_normal']=list(normal)
    else:
        row['reason']='post_weld_gate_failed; mesh_restored'
        obj.data=original
    return row


def pose(camera,origin,target):
    camera.location=origin;camera.rotation_euler=(Vector(target)-Vector(origin)).to_track_quat('-Z','Y').to_euler()
    bpy.context.view_layer.update()


def render(scene,path):
    scene.render.filepath=str(path);bpy.ops.render.render(write_still=True)
    import numpy as np
    image=bpy.data.images.load(str(path),check_existing=False)
    pixels=np.asarray(image.pixels[:],dtype=float).reshape(-1,4)
    alpha=pixels[:,3]>.1;rgb=pixels[alpha,:3] if alpha.any() else pixels[:,:3]
    finite=bool(np.isfinite(pixels).all());mean=float(rgb.mean());std=float(rgb.std(axis=0).mean())
    result=dict(path=str(path),finite=finite,foreground_occupancy=float(alpha.mean()),rgb_mean=mean,rgb_std=std,
                numeric_preview_pass=finite and mean>.015 and mean<.995 and std>.005)
    bpy.data.images.remove(image)
    return result


def camera_candidates(scene,camera,case):
    region=case['semantic_region'];polygon=[(p[0],-p[2]) for p in region['poly_loop']]
    floor=region.get('floor_height',0);center=Vector((sum(p[0] for p in polygon)/len(polygon),sum(p[1] for p in polygon)/len(polygon),floor+1.15))
    minx,maxx=min(p[0] for p in polygon),max(p[0] for p in polygon);miny,maxy=min(p[1] for p in polygon),max(p[1] for p in polygon)
    if not inside_polygon((center.x,center.y),polygon):
        interior=[Vector((minx+(maxx-minx)*i/10,miny+(maxy-miny)*j/10,center.z)) for i in range(1,10) for j in range(1,10)
                  if inside_polygon((minx+(maxx-minx)*i/10,miny+(maxy-miny)*j/10),polygon)]
        if interior:
            center=min(interior,key=lambda p:(p-center).length)
    deps=bpy.context.evaluated_depsgraph_get();candidates=[]
    bounds={obj.name:([min((obj.matrix_world@Vector(p))[i] for p in obj.bound_box) for i in range(3)],
                     [max((obj.matrix_world@Vector(p))[i] for p in obj.bound_box) for i in range(3)])
            for obj in scene.objects if obj.type=='MESH'}
    room_height=region.get('extrusion_height',3)
    def boundary_surface(hit):
        if not hit[0] or hit[4].name not in bounds:
            return False
        lo,hi=bounds[hit[4].name];dims=[b-a for a,b in zip(lo,hi)];point,normal=hit[1],hit[2]
        # These are geometric boundary proxies, not semantic object labels.
        # Mattress/tabletops away from floor/ceiling remain foreground.
        floor_or_ceiling=abs(point.z-floor)<.15 or abs(point.z-floor-room_height)<.25
        if floor_or_ceiling and abs(normal.z)>.85 and dims[2]<.2 and dims[0]*dims[1]>.35*(maxx-minx)*(maxy-miny):
            return True
        vertical=abs(normal.z)<.2 and dims[2]>max(1.6,.6*room_height)
        if vertical and (dims[0]<.2 and dims[1]>.5*(maxy-miny) and min(abs(point.x-minx),abs(point.x-maxx))<.15
                         or dims[1]<.2 and dims[0]>.5*(maxx-minx) and min(abs(point.y-miny),abs(point.y-maxy))<.15):
            return True
        return False
    camera.data.type='PERSP';camera.data.clip_start=.02
    for inset in [.25,.35,.45]:
        origins=[]
        for corner,(x,y) in enumerate([(minx+inset,miny+inset),(maxx-inset,miny+inset),(maxx-inset,maxy-inset),(minx+inset,maxy-inset)]):
            sx=1 if corner in [0,3] else -1;sy=1 if corner in [0,1] else -1
            origins.extend([(corner,x,y,'corner'),(corner,x+sx*.4,y,'along_wall_x_0.4m'),(corner,x,y+sy*.4,'along_wall_y_0.4m')])
        for corner,x,y,shift in origins:
            if not inside_polygon((x,y),polygon):
                continue
            origin=Vector((x,y,floor+1.5));clearance=[]
            for j in range(12):
                ray=Vector((math.cos(j*math.pi/6),math.sin(j*math.pi/6),0))
                hit=scene.ray_cast(deps,origin,ray,distance=.2)
                clearance.append(not hit[0])
            if not all(clearance):
                continue
            for lens in [24.,20.,18.,16.]:
                camera.data.lens=lens;pose(camera,origin,center);frame=camera.data.view_frame(scene=scene)
                def sample(count,low,high):
                    result=[]
                    for yi in range(count):
                        for xi in range(count):
                            xnorm=low+(high-low)*xi/(count-1);ynorm=low+(high-low)*yi/(count-1)
                            local=frame[3]*(1-xnorm)*(1-ynorm)+frame[0]*xnorm*(1-ynorm)+frame[2]*(1-xnorm)*ynorm+frame[1]*xnorm*ynorm
                            ray=(camera.matrix_world.to_3x3()@local).normalized();hit=scene.ray_cast(deps,origin,ray,distance=30)
                            result.append(dict(distance=(hit[1]-origin).length if hit[0] else None,object=hit[4].name if hit[0] else None,
                                               architectural_boundary=boundary_surface(hit),edge=xnorm<.2 or xnorm>.8 or ynorm<.2 or ynorm>.8))
                    return result
                hits=sample(7,.2,.8);full=sample(13,.04,.96);metrics=foreground_metrics(hits,full)
                near=metrics['center_near_foreground_fraction_0_5m'];very_near=metrics['center_very_near_fraction_0_25m']
                unique=len({h['object'] for h in hits if h['object']})
                gate=near<=.2 and metrics['full_near_foreground_fraction_0_5m']<=.3 and metrics['max_single_object_foreground_fraction_1m']<=.28
                score=near*20+very_near*40+metrics['full_near_foreground_fraction_0_5m']*20+metrics['full_near_foreground_fraction_1m']*8
                score+=metrics['max_single_object_foreground_fraction_1m']*20+metrics['edge_near_foreground_fraction_1m']*5
                # Boundary planes are composition, not foreground occlusion.
                # Still discourage one wall taking most of the image.
                score+=max(0,metrics['max_single_room_boundary_surface_fraction']-.3)*4-min(unique,12)*.025+(24-lens)*.01
                row=dict(origin=list(origin),target=list(center),lens_mm=lens,corner=corner,inset_m=inset,along_wall_shift=shift,
                         center_grid_rays=len(hits),full_grid_rays=len(full),near_foreground_fraction_0_5m=near,very_near_fraction_0_25m=very_near,
                         unique_center_hit_objects=unique,point_clearance_0_2m=True,near_occlusion_gate=gate,
                         score=score,**metrics)
                candidates.append(row)
    selected=[]
    for row in sorted(candidates,key=lambda r:r['score']):
        if any((Vector(row['origin'])-Vector(v['origin'])).length<.3 for v in selected):
            continue
        selected.append(row)
        if len(selected)==8:
            break
    return candidates,selected


def main(case_path,out):
    started=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    case=json.loads(case_path.read_text());asset=next(a for a in case['local_assets'] if a['path'].endswith('.glb'))
    source=Path(asset['local_path']);source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    if asset.get('sha256') and source_hash!=asset['sha256']:
        raise ValueError('source_asset_hash_mismatch')
    source_materials=gltf_materials(source);lookup=defaultdict(list)
    for material in source_materials['materials']:
        lookup[material['name']].append(material)
    bpy.ops.wm.read_factory_settings(use_empty=True);bpy.context.preferences.filepaths.use_scripts_auto_execute=False
    bpy.ops.import_scene.gltf(filepath=str(source))
    scene=bpy.context.scene;meshes=[o for o in scene.objects if o.type=='MESH' and len(o.data.polygons)]
    if not meshes:
        raise ValueError('no_nonempty_meshes')
    untouched={o.name:(o.data.as_pointer(),len(o.data.vertices),len(o.data.polygons)) for o in meshes}
    repairs=[]
    for obj in meshes:
        row=cleanup(obj,lookup)
        if row:
            repairs.append(row)
    applied={r['object'] for r in repairs if r['applied']}
    untouched_gate=all((o.data.as_pointer(),len(o.data.vertices),len(o.data.polygons))==untouched[o.name] for o in meshes if o.name not in applied)
    # Original image payload presence; decoding/hash validation was already
    # performed by the pilot. Here ensure cleanup has not lost bindings.
    texture_presence=[dict(name=i.name,packed=bool(i.packed_file) or bool(getattr(i,'packed_files',[])),
        external_exists=bool(i.filepath and Path(bpy.path.abspath(i.filepath)).is_file())) for i in bpy.data.images if i.type=='IMAGE']
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=12
    scene.render.resolution_x=512;scene.render.resolution_y=512;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.film_transparent=True
    scene.world=bpy.data.worlds.new('PlanAHSSDWorld');scene.world.use_nodes=True
    scene.world.node_tree.nodes['Background'].inputs['Color'].default_value=(.65,.65,.65,1)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value=.5
    camera=bpy.data.objects.new('PlanAHSSDCamera',bpy.data.cameras.new('PlanAHSSDCamera'));scene.collection.objects.link(camera);scene.camera=camera
    camera.data.clip_end=1000
    candidates,selected=camera_candidates(scene,camera,case)
    # One camera-mounted fill for each view avoids adding candidate-dependent
    # extra lights into the .blend. It changes location with the camera.
    light_data=bpy.data.lights.new('PlanAHSSDFill','AREA');light_data.energy=180;light_data.shape='DISK';light_data.size=1.5
    light=bpy.data.objects.new('PlanAHSSDFill',light_data);scene.collection.objects.link(light)
    previews=[]
    for i,row in enumerate(selected):
        camera.data.type='PERSP';camera.data.lens=row['lens_mm'];pose(camera,row['origin'],row['target'])
        pose(light,Vector(row['origin'])+Vector((0,0,.3)),row['target'])
        image=render(scene,out/f'indoor_candidate_{i}.png');previews.append(dict(**row,**image,primary_candidate=i<2))
    patch=[]
    if applied:
        representative=next(r for r in repairs if r['applied']);obj=bpy.data.objects[representative['object']]
        center=Vector(representative['patch_center']);normal=Vector(representative['patch_normal'])
        old_hidden={o.name:o.hide_render for o in meshes}
        for other in meshes:
            other.hide_render=other!=obj
        camera.data.type='ORTHO';camera.data.ortho_scale=.08;camera.data.clip_start=.001
        for sign in [-1,1]:
            pose(camera,center+normal*(.05*sign),center);pose(light,center+normal*(.08*sign),center)
            image=render(scene,out/f'representative_reverse_side_{sign:+d}.png')
            patch.append(dict(object=obj.name,side=sign,scope='isolated representative patch; other repaired meshes have geometric ray checks',**image))
        for other in meshes:
            other.hide_render=old_hidden[other.name]
    if previews:
        row=previews[0];camera.data.type='PERSP';camera.data.lens=row['lens_mm'];camera.data.clip_start=.02
        pose(camera,row['origin'],row['target']);pose(light,Vector(row['origin'])+Vector((0,0,.3)),row['target'])
    blend=out/'cleaned.blend';bpy.ops.wm.save_as_mainfile(filepath=str(blend),check_existing=False)
    unresolved=[r for r in repairs if not r['applied']]
    double_sided_gate=all(r['double_sided_provenance_gate'] for r in repairs if r['applied'])
    geometry_gate=untouched_gate and not unresolved and double_sided_gate
    camera_gate=len(previews)>=2 and all(p['near_occlusion_gate'] and p['numeric_preview_pass'] for p in previews[:2])
    patch_gate=not applied or len(patch)==2 and all(p['foreground_occupancy']>.1 and p['finite'] for p in patch)
    texture_gate=all(i['packed'] or i['external_exists'] for i in texture_presence)
    result=dict(candidate_id=case['candidate_id'],house_id=case.get('house_id'),source_asset=str(source),source_sha256=source_hash,
        audit_version=AUDIT_VERSION,structural_gate_scope='whole_house; selected semantic room is used for camera selection only',
        source_files_modified=False,source_scripts_executed=False,blender_version=bpy.app.version_string,cpu_only=True,
        blend_path=str(blend),mesh_objects=len(meshes),source_doubleSided=source_materials,repairs=repairs,
        detected_reverse_meshes=len(repairs),cleaned_meshes=len(applied),unresolved_meshes=len(unresolved),untouched_mesh_gate=untouched_gate,
        texture_presence=texture_presence,texture_presence_gate=texture_gate,geometric_cleanup_gate=geometry_gate,
        double_sided_provenance_gate=double_sided_gate,
        camera_search_candidates=len(candidates),candidate_camera_scores=candidates,previews=previews,
        eye_level_m=1.5,near_occlusion_gate_definition='center7x7 <=20pct closer0.5m; full13x13 <=30pct closer0.5m; single foreground mesh <=28pct closer1m; geometric floor/ceiling/room-boundary proxies excluded from foreground',
        camera_gate=camera_gate,representative_side_previews=patch,two_sided_patch_gate=patch_gate,
        structural_gate_pass=geometry_gate and camera_gate and patch_gate and texture_gate,
        visual_review_pending=True,visual_gate_pass=None,release_remaining_hssd=False,
        duration_s=round(time.monotonic()-started,2),cleaning_scope='only vertices belonging to attribute-compatible reverse duplicate face groups; no global welding')
    dump(out/'audit.json',result)
    print(json.dumps({k:result[k] for k in ['candidate_id','cleaned_meshes','unresolved_meshes','camera_gate','structural_gate_pass','visual_review_pending','duration_s']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--case',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    try:
        main(args.case,args.out)
    except Exception as error:
        args.out.mkdir(parents=True,exist_ok=True)
        dump(args.out/'failure.json',dict(error_type=type(error).__name__,fingerprint=str(error)[:300],structural_gate_pass=False,visual_review_pending=True))
        raise
