"""User/mount/PID/network namespace + capless chroot; no host task/code/key mount."""
from pathlib import Path
import argparse,ctypes,json,os,resource,signal,subprocess,sys,time
ROOT=Path('/data/zgw/factory_qwen_smoke_20261128')
BLENDER=Path('/m2v_intern/xuboshen/zgw/astra_scene_lab/tools/blender-4.5.12')
def run_checked(argv):
    r=subprocess.run(argv,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,close_fds=True)
    if r.returncode:raise RuntimeError(f'{argv[:3]}: rc={r.returncode} {r.stderr.decode(errors="replace")[:700]}')
def bind(source,target,readonly=True):
    if source.is_dir():target.mkdir(parents=True,exist_ok=True)
    else:target.parent.mkdir(parents=True,exist_ok=True);target.touch(exist_ok=True)
    run_checked(['mount','--rbind' if source.is_dir() else '--bind',str(source),str(target)])
    if readonly:
        # Inherited locked submounts require recursive bind; mark every copied mount RO.
        mounts=[line.split()[4].replace('\\040',' ') for line in Path('/proc/self/mountinfo').read_text().splitlines()]
        for name in sorted({x for x in mounts if x==str(target) or x.startswith(str(target)+'/')},key=len,reverse=True):
            run_checked(['mount','-o','remount,bind,ro',name])
def inside(root,task,output,command):
    run_checked(['mount','--make-rprivate','/'])
    for name in ['usr','bin','sbin','lib','lib64']:
        source=Path('/')/name;target=root/name
        if source.is_symlink():
            if not target.exists() and not target.is_symlink():target.symlink_to(os.readlink(source))
        elif source.exists():bind(source,target)
    for name in ['tmp','dev','proc','etc','root','workspace','runtime','task','output']:(root/name).mkdir(parents=True,exist_ok=True)
    for name in ['tmp','dev']:
        run_checked(['mount','-t','tmpfs','-o','size=512m,mode=1777','tmpfs',str(root/name)])
    for name in ['null','zero','random','urandom']:bind(Path('/dev')/name,root/'dev'/name,False)
    (root/'dev/shm').mkdir(exist_ok=True)
    # No proc mount: the container masks proc subtrees, so unprivileged fresh proc is denied.
    # An empty /proc also avoids exposing host processes; Blender is validated without it.
    bind(BLENDER,root/'runtime/blender')
    bind(task,root/'task');bind(output,root/'output',False)
    for name,target in [('task','/task'),('output','/output')]:
        p=root/'workspace'/name
        if not p.is_symlink():p.symlink_to(target)
    for filename,text in [('passwd','root:x:0:0:root:/output:/bin/sh\n'),('group','root:x:0:\n'),('nsswitch.conf','passwd: files\ngroup: files\nhosts: files\n')]:
        (root/'etc'/filename).write_text(text)
    source=Path('/etc/ld.so.cache')
    if source.exists():bind(source,root/'etc/ld.so.cache')
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_NOFILE,(256,256));resource.setrlimit(resource.RLIMIT_FSIZE,(512*1024**2,512*1024**2))
    clean=dict(HOME='/output',TMPDIR='/tmp',PATH='/runtime/blender:/usr/bin:/bin',LD_LIBRARY_PATH='/runtime/blender:/runtime/blender/lib',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',LANG='C.UTF-8',LC_ALL='C.UTF-8',PYTHONDONTWRITEBYTECODE='1')
    os.chroot(root);os.chdir('/output')
    # Direct cap/prctl calls avoid setpriv's dependency on a mounted /proc.
    libc=ctypes.CDLL(None,use_errno=True)
    for cap in range(64):
        if libc.prctl(24,cap,0,0,0)!=0 and ctypes.get_errno()!=22:raise OSError(ctypes.get_errno(),'drop bounding capability')
    assert libc.prctl(47,4,0,0,0)==0
    class Header(ctypes.Structure):_fields_=[('version',ctypes.c_uint32),('pid',ctypes.c_int)]
    class Data(ctypes.Structure):_fields_=[('effective',ctypes.c_uint32),('permitted',ctypes.c_uint32),('inheritable',ctypes.c_uint32)]
    header=Header(0x20080522,0);data=(Data*2)()
    assert libc.capset(ctypes.byref(header),ctypes.byref(data))==0
    assert libc.prctl(38,1,0,0,0)==0
    os.execve('/bin/sh',['sh','-lc',command],clean)
def execute(task,output,command,folder,timeout=300):
    task=Path(task).resolve();output=Path(output).resolve();folder=Path(folder).resolve()
    assert task.is_relative_to(ROOT) and output.is_relative_to(ROOT) and folder.is_relative_to(ROOT)
    root=output.parent/'namespace_root';root.mkdir(exist_ok=True);folder.mkdir(parents=True,exist_ok=False)
    argv=['/usr/bin/unshare','--user','--map-root-user','--mount','--pid','--net','--fork','/usr/bin/python3',str(Path(__file__).resolve()),'--inside',str(root),str(task),str(output),command]
    started=time.monotonic();timed_out=False
    with (folder/'stdout.log').open('wb') as stdout,(folder/'stderr.log').open('wb') as stderr:
        p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,preexec_fn=lambda: os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4])),close_fds=True,pass_fds=(),start_new_session=True,env={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8','HOME':'/tmp'})
        try:p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out=True;os.killpg(p.pid,signal.SIGKILL);p.wait()
    def head(path):
        with path.open('rb') as f:return f.read(40000).decode(errors='replace')
    result=dict(exit_code=p.returncode,timed_out=timed_out,seconds=round(time.monotonic()-started,3),stdout=head(folder/'stdout.log'),stderr=head(folder/'stderr.log'),output_truncated=any((folder/name).stat().st_size>40000 for name in ['stdout.log','stderr.log']),full_output_artifacts=[str(folder/'stdout.log'),str(folder/'stderr.log')])
    (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');return result
if __name__=='__main__':
    if sys.argv[1]=='--inside':inside(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]),sys.argv[5])
