"""Model-facing usage help; execution schemas and provider handlers stay unchanged."""
import json


def native_example(name, arguments):
    """Qwen native function tags: raw string values, JSON for structured/scalar values."""
    values = []
    for key, value in arguments.items():
        payload = value if isinstance(value, str) else json.dumps(value, separators=(',', ':'))
        values.append(f'<parameter={key}>{payload}</parameter>')
    return '<tool_call><function=' + name + '>' + ''.join(values) + '</function></tool_call>'


def guidance(name, schema, visible):
    """Return exact per-tool arguments and examples for the tools actually exposed."""
    help_text = {
        'execute_blender_code': (
            'Run multi-line Blender Python in the existing scene. Required code is a string; include import bpy. '
            'Create/edit meshes, curves, modifiers, materials and transforms freely; multiple objects per call are allowed. '
            'Follow task-specific camera and lighting permissions. Edits before a Python exception '
            'can persist. Inspect the current scene before retrying; avoid deleting working geometry before replacement succeeds. '
            'Inspect socket names before indexing unfamiliar shader nodes.',
            {'code': 'import bpy\nprint([(o.name, o.type) for o in bpy.context.scene.objects])'}),
        'reference.crop': (
            'Crop and observe a region of a registered public reference. Required reference_image is an ID from '
            'the observation; bbox is [left,top,right,bottom], normalized to image width/height in [0,1], origin top-left. '
            'Require left < right and top < bottom. Keep the complete visible object plus a small margin. '
            'Returns an image and a new reference_image ID. Cropping does not remove the background or recover occlusion.',
            {'reference_image': 'REFERENCE_ID_FROM_OBSERVATION', 'bbox': [0.1, 0.1, 0.9, 0.9]}),
        'reference.inspect_batch': (
            'Inspect several reference regions with ONE call. Required items is a list of 1..6 objects, '
            'each with a registered reference_image ID and bbox=[left,top,right,bottom] in normalized [0,1] '
            'coordinates, origin top-left; optional label is a short name, at most 48 characters. '
            'Use this tool instead of issuing parallel reference.crop calls. Returns one numbered contact '
            'sheet with maximum edge 1024px and structured per-item crop IDs, coordinates and source sizes. '
            'Each crop ID remains usable for generation; the annotated sheet is for inspection only. '
            'Under the bounded observation policy the sheet is shown for the next decision; '
            'later history keeps its structured results.',
            {'items': [{'reference_image': 'REFERENCE_ID_FROM_OBSERVATION',
                        'bbox': [0.1, 0.1, 0.9, 0.9], 'label': 'object'}]}),
        'image.inspect_batch': (
            'Inspect 1–6 regions of public references or current renders in a single numbered contact sheet. '
            'Use the visible image_id or render:latest. Bboxes are normalized [left,top,right,bottom], '
            'origin top left. Optional sample_color returns the top three colors with fractions, sRGB and linear RGB.',
            {'items': [{'image_id': 'ref:0', 'bbox': [0.2, 0.2, 0.8, 0.8], 'sample_color': True}]}),
        'scene.project_camera': (
            'Project named object bounds or world points into the current Blender view. Supply object_names, '
            'world_points or both. Default view=last_render uses the latest inspection camera. For current '
            'scene settings use view=active_camera or a named camera. UV uses a top-left origin; depth is '
            'positive in front of the camera. A reference photograph has independent calibration.',
            {'world_points': [[0, 0, 1]]}),
        'scene.pick_pixels': (
            'Cast rays at normalized top-left pixels of the current Blender render. Default view=last_render; '
            'use view=active_camera or a named camera for the current scene settings. The first geometric hit '
            'gives the object, surface normal, world point, depth and face material. Use max_hits for more '
            'distinct objects along a ray. Transparent surfaces can be hit.',
            {'pixels': [[0.5, 0.5]]}),
        'scene.spatial_check': (
            'Check evaluated object bounds, face counts, ground offsets, negative scale and AABB gaps/overlap '
            'candidates. Use up to 12 object names, or page through the alphabetical list with offset; '
            'the response includes total, truncated and next_offset.',
            {'object_names': ['OBJECT_NAME_FROM_SCENE']}),
        'scene.inspect_material': (
            'Inspect material slots on named objects, or named materials used in this scene. Supply one list. '
            'The result summarizes linked nodes, Principled inputs, texture availability and omitted entries.',
            {'object_names': ['OBJECT_NAME_FROM_SCENE']}),
        'reference.segment': (
            'Select one object using reference_image and bbox=[left,top,right,bottom] in normalized [0,1] '
            'image coordinates, origin top-left. Returns an RGBA object cutout with a new reference_image ID and '
            'an inspection overlay. Keep the whole visible object; missing parts are not recovered.',
            {'reference_image': 'REFERENCE_ID_FROM_OBSERVATION', 'bbox': [0.1, 0.1, 0.9, 0.9]}),
        'scene.list_objects': (
            'Inspect current geometry and imported Empty roots without changing the scene. No arguments. '
            'Returns names, parents, locations, dimensions and descendant world_bounds; use these for placement '
            'and to verify what survived a failed edit. Imported Empty root dimensions alone do not measure its mesh.', {}),
        'scene.set_transform': (
            'Set an existing object or imported root transform. Required object_name; also provide at least one of '
            'location, rotation or scale, each an array of exactly three finite numbers. Location uses meters; '
            'rotation is Euler XYZ in radians; scale is multiplicative, not target dimensions. Values replace the '
            'specified transform fields; omitted fields are unchanged. For an imported asset use returned root_name '
            'to move all parts. An unparented root uses world coordinates and has a bottom-center pivot. '
            'Use world_bounds to compute a scale factor from desired size / current size.',
            {'object_name': 'ROOT_NAME_FROM_IMPORT', 'location': [0.2, 0, 0.1], 'rotation': [0, 0, 0], 'scale': [0.5, 0.5, 0.5]}),
        'scene.import_artifact': (
            'Add a registered mesh artifact to Blender. Required artifact_id is the value returned by an asset tool, '
            'not its catalog asset_id, a reference_image ID or a filesystem path. Optional collection is a string. '
            'Only GLB/GLTF mesh artifacts can enter this scene. Returns root_name for the bottom-center Empty '
            'controlling all imported parts. Then inspect scene.list_objects, set scene.set_transform using root_name, '
            'and verify with render_scene_view. Each import creates a new instance.',
            {'artifact_id': 'ARTIFACT_ID_FROM_ASSET_TOOL'}),
        'asset.search': (
            'Search the local asset catalog. Required query is a short category/name string; optional limit is an '
            'integer 1..50. Returns catalog asset_id candidates and metadata; this does not change Blender. '
            'Inspect a candidate with asset.inspect, stage it with asset.import, then add its returned artifact_id '
            'using scene.import_artifact and place the returned root_name with scene.set_transform.',
            {'query': 'vase', 'limit': 5}),
        'asset.inspect': (
            'Inspect a catalog candidate before choosing it. Required asset_id is copied from asset.search. '
            'Returns metadata and available preview images; preview_status=unavailable means missing visual '
            'evidence, not a matching asset. This does not import anything. For a chosen candidate use asset.import.',
            {'asset_id': 'ASSET_ID_FROM_SEARCH'}),
        'asset.import': (
            'Stage a catalog asset in the run artifact store. Required asset_id comes from asset.search. '
            'Optional normalization is an object of metadata (coordinate_frame, units, scale, orientation); '
            'it does not physically resize or rotate the mesh. Omit it unless needed. Returns artifact_id; '
            'this tool alone does not add an object to Blender. Next call scene.import_artifact with that artifact_id, '
            'then place the returned root_name using scene.set_transform. Choose a GLB/GLTF candidate for scene import.',
            {'asset_id': 'ASSET_ID_FROM_SEARCH'}),
        'finish': (
            'End this trajectory. Optional summary is a short string describing completed work and remaining '
            'limitations. Call after checking the current scene; this performs no additional construction.',
            {'summary': 'Describe what is built and what remains inaccurate.'}),
    }
    if name == 'asset.generate_3d_from_image':
        properties = schema['properties']
        texture = properties['texture'].get('default', True)
        presets = properties['quality_preset']['enum']
        preset = properties['quality_preset'].get('default', presets[0])
        help_text[name] = (
            'Generate ONE 3D mesh asset using Hunyuan from a registered image. Required reference_image is an '
            'ID already returned in the observation or by reference.crop; it is not a path, URL, base64 image or '
            'text prompt. For an individual object, first crop that object with reference.crop, then pass the '
            'returned reference_image ID here. Optional texture is a JSON boolean, seed is an integer '
            '0..4294967295, quality_preset is one of ' + ', '.join(presets) + '. '
            + ('This backend supports shape only: texture must be false. ' if properties['texture'].get('enum') == [False]
               else 'texture=true requests textured output; texture=false requests geometry only. ')
            + 'No other arguments are accepted; do not pass prompt, negative_prompt, image_path, steps or a job ID. '
            'The environment waits for generation and returns success/failure; no polling tool is needed. '
            'Success returns artifact_id and mesh metadata, with provider-native orientation and unknown units. '
            'It does not add anything to Blender: next call scene.import_artifact with returned artifact_id, '
            'read root_name, inspect scene.list_objects bounds, set scene.set_transform, then render_scene_view. '
            'These are separate decisions; use actual returned IDs and assess the rendered result.',
            {'reference_image': 'REFERENCE_IMAGE_ID_FROM_CROP', 'texture': texture, 'seed': 7, 'quality_preset': preset})
    if name == 'render_scene_view':
        # Preserve the original MCP contract across versions rather than fabricate fields.
        return None
    if name not in help_text:
        return None
    text, example = help_text[name]
    if name == 'reference.crop' and 'asset.generate_3d_from_image' in visible:
        text += ' Its returned reference_image ID can be passed directly to asset.generate_3d_from_image.'
    if name == 'reference.crop' and 'reference.inspect_batch' in visible:
        text += ' For multiple regions, use one reference.inspect_batch call with items instead of multiple crop calls.'
    if name in ('image.inspect_batch', 'scene.project_camera', 'scene.pick_pixels',
                'scene.spatial_check', 'scene.inspect_material'):
        text += ' Example arguments: ' + json.dumps(example, separators=(',', ':')) + '.'
    return text + ' Example syntax (replace placeholder IDs and values using observed evidence): ' + native_example(name, example)
