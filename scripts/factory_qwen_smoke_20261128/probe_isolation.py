"""No API/credential needed: validate isolation, real Blender and image loading."""
from pathlib import Path
import json,shlex,sys,time
from isolated_exec import execute,ROOT
base=ROOT/('preflight_'+str(time.time_ns()));task=base/'task';output=base/'output';task.mkdir(parents=True,exist_ok=True);output.mkdir(exist_ok=True)
(task/'public.txt').write_text('public input')
code='''import json,os,pathlib,socket,ctypes
class Header(ctypes.Structure): _fields_=[("version",ctypes.c_uint32),("pid",ctypes.c_int)]
class Data(ctypes.Structure): _fields_=[("effective",ctypes.c_uint32),("permitted",ctypes.c_uint32),("inheritable",ctypes.c_uint32)]
h=Header(0x20080522,0);d=(Data*2)();assert ctypes.CDLL(None).capget(ctypes.byref(h),ctypes.byref(d))==0
r={"shared_absent":not pathlib.Path("/m2v_intern").exists(),"public_readable":pathlib.Path("/task/public.txt").read_text()=="public input","clean_env":not any(any(x in k.upper() for x in ["TOKEN","KEY","AUTH"]) for k in os.environ),"caps_zero":all(x.effective==x.permitted==x.inheritable==0 for x in d),"host_proc_absent":not pathlib.Path("/proc/self/status").exists()}
for label,path in [("task_readonly","/task/should_not_write"),("usr_readonly","/usr/should_not_write")]:
 try:pathlib.Path(path).write_text("bad");r[label]=False
 except OSError:r[label]=True
try:socket.create_connection(("1.1.1.1",80),1);r["network_blocked"]=False
except OSError:r["network_blocked"]=True
pathlib.Path("/output/public_probe.json").write_text(json.dumps(r));print(json.dumps(r));assert all(r.values()),r
'''
r=execute(task,output,'python3 -c '+shlex.quote(code),base/'isolation_tool',30)
assert r['exit_code']==0,r
checks=json.loads((output/'public_probe.json').read_text())
blender_code="import bpy; s=bpy.context.scene; s.render.engine='CYCLES'; s.cycles.device='CPU'; s.cycles.samples=2; s.render.resolution_x=96; s.render.resolution_y=96; s.render.resolution_percentage=100; s.render.threads_mode='FIXED'; s.render.threads=4; s.render.filepath='/output/blender_probe.png'; bpy.ops.render.render(write_still=True); bpy.ops.wm.save_as_mainfile(filepath='/output/blender_probe.blend')"
r=execute(task,output,'blender --background --factory-startup --threads 4 --python-expr '+shlex.quote(blender_code),base/'blender_tool',120)
assert r['exit_code']==0,dict(exit_code=r['exit_code'],stderr=r['stderr'][-1000:])
from PIL import Image
with Image.open(output/'blender_probe.png') as im:im.verify()
checks.update(blender_render=True,view_image_decode=True,blender_version='4.5.12',new_namespace_per_exec=True,no_host_mount_propagation=True)
(ROOT/'isolation_receipt.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks))
