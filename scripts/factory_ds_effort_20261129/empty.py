"""Blender background entry point for public, geometry-free Factory S0."""
import sys
import bpy
from mathutils import Vector

target, width, height = sys.argv[sys.argv.index('--') + 1:]
scene = bpy.context.scene
for ob in list(scene.objects):
    if ob.type not in {'CAMERA', 'LIGHT'}:
        bpy.data.objects.remove(ob, do_unlink=True)
cam = scene.camera
cam.location = (6,-8,5)
cam.rotation_euler = (Vector((0,0,1))-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.lens = 48
scene.render.resolution_x, scene.render.resolution_y = int(width), int(height)
scene.render.resolution_percentage = 100
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 12
scene.cycles.use_denoising = True
scene.render.threads_mode = 'FIXED'
scene.render.threads = 4
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=target)
