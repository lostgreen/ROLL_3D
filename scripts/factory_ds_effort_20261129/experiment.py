"""Five paired Factory tasks, native ROLL-3D decisions with fixed paid request ceilings."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
import shutil
import sys
import time

from PIL import Image
from setup_trial import ARMS, PREVIOUS, ROOT, TOOLS, digest, save

sys.path[:0] = [str(ROOT / 'source'), str(PREVIOUS / 'code')]
from original_nonstream_transport import invoke
from v2s_integration.agent.api_context import APIContext, api_payload, check_budget
from v2s_integration.envs.reconstruction import ReconstructionEnv
from v2s_integration.rollout.api import tools_for_api, decode_action
from tools.base import ToolResult

RUNS = ROOT / "runs_v2"
GATE = ROOT / "preflight_v2.json"


SYSTEM = """Build the requested 3D scene in the persistent Blender environment using the supplied task and reference. The initial working scene contains a neutral world, an editable Camera and a light. You may create or move cameras and lights, frame the subject and set the scene's active camera. The reference photograph has no supplied calibration. Projection and pixel picking describe your current Blender scene. A preview of the active camera follows code edits. Use render_scene_view for extra inspection views. Work in the current scene with Blender Python and the available tools, using exactly one native tool call per decision. Ordinary Python variables do not persist between calls. Failed code can leave partial changes. You have at most 25 decisions, including finish. The harness saves the scene and the active-camera render. Relative output files belong in your current scene directory. Use only the supplied task evidence and your own generated scene. Finish when the reconstruction is ready."""


class FactoryEnv(ReconstructionEnv):
    def _start(self):
        super()._start()
        work = self.episode / 'work'
        work.mkdir()
        self._code("import os,bpy\nos.chdir(" + repr(str(work)) + ")\n"
                   "bpy.context.preferences.filepaths.save_version=0\n"
                   "bpy.ops.wm.save_as_mainfile(filepath=" + repr(str(work/'working.blend')) + ")")

    def _render(self):
        path = self.episode / f'active_{self.step_count:03d}.png'
        width, height = self.task['render_dimensions']
        code = f"""
import bpy
s = bpy.context.scene
if s.camera is None:
    s.camera = next((ob for ob in s.objects if ob.type == 'CAMERA'), None)
if s.camera is None:
    raise RuntimeError('No working camera for the current scene')
s.render.engine='CYCLES'
s.cycles.device='CPU'
s.cycles.samples=12
s.cycles.seed=20261120
s.cycles.use_denoising=True
s.render.resolution_x={width}
s.render.resolution_y={height}
s.render.resolution_percentage=100
s.render.threads_mode='FIXED'
s.render.threads=4
s.render.use_border=False
s.render.image_settings.file_format='PNG'
s.render.image_settings.color_mode='RGB'
s.render.filepath={str(path)!r}
bpy.ops.render.render(write_still=True)
graph=bpy.context.evaluated_depsgraph_get()
cam=s.camera.evaluated_get(graph)
if cam.type=='CAMERA' and cam.data.type in ('PERSP','ORTHO'):
    p=cam.calc_matrix_camera(graph,x={width},y={height},scale_x=s.render.pixel_aspect_x,scale_y=s.render.pixel_aspect_y)
    bpy.app.driver_namespace['ROLL3D_LAST_INSPECTION_VIEW']=dict(
        name=cam.name,type=cam.data.type,source='last_render',resolution=[{width},{height}],
        view_matrix=[list(r) for r in cam.matrix_world.normalized().inverted_safe()],
        projection_matrix=[list(r) for r in p],clip=[cam.data.clip_start,cam.data.clip_end])
else:
    bpy.app.driver_namespace.pop('ROLL3D_LAST_INSPECTION_VIEW',None)
"""
        try:
            self._code(code)
        except RuntimeError as exc:
            if 'No working camera for the current scene' not in str(exc):
                raise
            snapshot = ToolResult.from_legacy(self.mcp.call_tool_rich('render_scene_view',
                {'view':'auto','lighting':'studio','max_size':max(width,height)}))
            if snapshot.status in {'ok','success','succeeded'} and snapshot.images:
                return [self._save_image({**snapshot.images[0], 'label':'Temporary inspection view; scene has no camera'}, 'Temporary inspection view')]
            if 'no finite visible geometry bounds' in snapshot.text.lower():
                Image.new('RGB',(width,height),(64,64,64)).save(path)
                return [self._save_image({'data':base64.b64encode(path.read_bytes()).decode()},
                                         'Scene has no camera or renderable geometry')]
            raise RuntimeError('Camera-free inspection failed: '+snapshot.text[:200])
        with Image.open(path) as img:
            assert img.size == (width, height)
        return [self._save_image({'data':base64.b64encode(path.read_bytes()).decode()},
                                 'Current working scene active camera')]

    def finish_episode(self, reason):
        target = self.episode / 'scene.blend'
        self._code('import bpy\nbpy.context.preferences.filepaths.save_version=0\n'
                   'bpy.ops.wm.save_as_mainfile(filepath=' + repr(str(target)) + ',copy=True)')
        self.recorder.event('episode.end', reason=reason, steps=self.step_count)
        return reason


def get_env(case, folder):
    env = FactoryEnv(ROOT / 'public' / case / 'task.json', folder/'environment', max_steps=25,
                     max_output_tokens=32768)
    env.allow_camera_light_edits = True
    try:
        env.reset(seed=20261120)
        env.task_prompt = env.task['instruction'] + '\nThe supplied image is ref:0.'
        for tool in env.model_tools:
            func = tool['function']
            func['description'] = func['description'].replace('Preserve the environment cameras and lights.',
                                                               'Camera and light edits are allowed.')
        schemas, aliases = tools_for_api(env.model_tools)
        if set(aliases.values()) != set(TOOLS):
            raise ValueError('Unexpected native tool contract')
        return env, APIContext(env, system_prompt=SYSTEM), schemas, aliases
    except BaseException:
        env.close()
        raise


def payload_for(ctx, env, schemas, case, effort, config):
    params = dict(config['parameters'], reasoning_effort=effort)
    msg = api_payload(ctx.request_messages(env), schemas, model=config['model'], protocol='chat',
                      max_output_tokens=32768, cache_key='factory5-' + case, parameters=params)
    # Encode both arms with the same native teacher transport and visual precision.
    for message in msg['messages']:
        for part in message['content'] if isinstance(message.get('content'), list) else []:
            if part.get('type') != 'image_url':
                continue
            image_url = part['image_url']['url']
            if image_url.startswith('data:image/png;'):
                with Image.open(io.BytesIO(base64.b64decode(image_url.split(',',1)[1]))) as image:
                    buf = io.BytesIO()
                    image.convert('RGB').save(buf, 'JPEG', quality=90, optimize=True)
                part['image_url']['url'] = 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
    check_budget(msg, max_text_bytes=1_500_000, max_wire_bytes=48_000_000, max_images=5)
    return msg


def verify_runtime():
    protocol = json.loads((ROOT/'protocol.json').read_text())
    for path, expected in protocol['source_sha256'].items():
        if digest(ROOT/'source'/path) != expected:
            raise ValueError('Frozen runtime changed: ' + path)
    for task in protocol['tasks']:
        case = task['id']
        spec = json.loads((ROOT/'public'/case/'task.json').read_text())
        assert digest(Path(spec['initial_blend'])) == task['s0_sha256']
        assert digest(Path(spec['references'][0]['image'])) == task['reference_sha256']
        assert digest(ROOT/'inputs'/case/'brief.txt') == task['brief_sha256']
    return protocol


def preflight():
    protocol = verify_runtime()
    cfg = json.loads((PREVIOUS/'config.json').read_text())
    case = protocol['tasks'][0]['id']
    path = ROOT/'preflight'/str(time.time_ns())
    env, ctx, schemas, _ = get_env(case, path)
    try:
        lo = payload_for(ctx, env, schemas, case, 'low', cfg)
        hi = payload_for(ctx, env, schemas, case, 'high', cfg)
        assert lo.pop('reasoning_effort') == 'low' and hi.pop('reasoning_effort') == 'high'
        assert lo == hi
        from v2s_integration.runtime.session import execute_validated
        value, _ = execute_validated(env.session, 'image.inspect_batch', {'items':[
            {'image_id':'ref:0','bbox':[0,0,1,1], 'sample_color':True},
            {'image_id':'render:latest','bbox':[0,0,1,1]}]})
        assert value.status in {'succeeded','success','ok'} and len(value.images)==1, value.text[:200]
        from v2s_integration.ops.perception_preflight import check
        evidence = check(env)
        env._code("import bpy\nfor ob in list(bpy.context.scene.objects):\n if ob.type=='CAMERA': bpy.data.objects.remove(ob,do_unlink=True)")
        recovered = env._render()
        assert len(recovered)==1 and 'Temporary inspection' in recovered[0]['label']
        save(GATE,dict(passed=True, missing_camera_preview=True, runner_sha256=digest(Path(__file__)), protocol_sha256=digest(ROOT/'protocol.json'),
            pair_payload_identical_except_effort=True,ref_and_render_one_contact_sheet=True,blender=evidence))
        print('PASS four native observation tools and paired payload', flush=True)
    finally:
        env.close()


def restore_prefix(env, ctx, case, effort, status):
    """Resume with archived responses, observed tool results and a saved Blender scene."""
    prior=ROOT/'runs'/case/effort
    file=prior/'status.json'
    if not file.exists():
        return 0
    old=json.loads(file.read_text())
    if old.get('phase')!='terminal':
        raise RuntimeError('Paid prefix is still active')
    records=old['records']
    if not records:
        return 0
    if old['termination'] not in {'environment_error','stop'}:
        raise RuntimeError('Already terminal prefix: '+old['termination'])
    directory=next((prior/'environment').glob('blender_*'))
    error=old['termination']=='environment_error'
    if error:
        detail=json.loads((directory/f'step_{len(records):03d}'/'environment_error.json').read_text())
        if 'No working camera' not in detail['message']:
            raise RuntimeError('Unknown original infrastructure error')
    env._code('import bpy,os\nbpy.ops.wm.open_mainfile(filepath='+repr(str(directory/'scene.blend'))+
              ',use_scripts=False)\nos.chdir('+repr(str(directory/'work'))+')')
    env.public_state=env._scene()
    for r in records:
        n=r['step']
        turn=json.loads((directory/f'step_{n:03d}'/'event.json').read_text())
        msg=json.loads((prior/f'decision_{n:03d}'/'assistant.json').read_text())
        env.step_count=n
        if n==len(records):
            if env.public_state!=turn['scene_state']:
                raise RuntimeError('Saved Blender state differs from observed prefix')
            if error:
                turn['scene_images']=env._render()
                turn['terminal_reason']=None
        env.turns.append(turn)
        ctx.append(msg,turn)
        env.current_images=turn['scene_images']
    status.update(records=records, resumed_paid_decisions=len(records),
                  prefix_runtime_seconds=old['ended_at']-old['started_at'])
    return len(records)


def episode(pair):
    case, effort = pair
    root = RUNS/case/effort
    root.mkdir(parents=True, exist_ok=False)
    status = dict(case=case,effort=effort,status='running',records=[],started_at=time.time())
    save(root/'status.json', status)
    env = None
    try:
        cfg = json.loads((PREVIOUS/'config.json').read_text())
        env, ctx, schemas, aliases = get_env(case, root)
        cfg_key = Path(cfg['key_file']).read_text().strip()
        assert cfg_key
        prefix = restore_prefix(env,ctx,case,effort,status)
        for number in range(prefix+1,26):
            elapsed = time.time()-status['started_at'] + status.get('prefix_runtime_seconds',0)
            if elapsed >= 10800 or (ROOT/'STOP_v2').exists():
                status['termination'] = 'time_limit' if elapsed >= 10800 else 'stop'
                break
            payload = payload_for(ctx, env, schemas, case, effort, cfg)
            decision = root/f'decision_{number:03d}'
            status.update(current_step=number,phase='api')
            save(root/'status.json',status)
            message, rec = invoke(cfg['base_url'],cfg_key,payload,decision,
                                  timeout=min(cfg['request_timeout'], max(1, int(10800-elapsed))))
            record = {k:rec.get(k) for k in ('response_model','input_tokens','cached_tokens','reasoning_tokens',
                                             'output_tokens','finish_reason','seconds','request_sha256')}
            record.update(step=number)
            status['records'].append(record)
            save(root/'status.json',status)
            if record['finish_reason']=='length':
                status['termination']='truncated_reply_not_executed'
                break
            try:
                action=decode_action(message, aliases)
            except (KeyError, ValueError, TypeError) as err:
                action='Invalid native API action: ' + str(err)
            status['phase']='tool'
            save(root/'status.json',status)
            _, _, done, trunc, info=env.step(action)
            turn=env.turns[-1]
            ctx.append(message, turn)
            record.update(tool=turn['feedback']['tool_name'], tool_status=turn['feedback']['status'],
                          error=turn['feedback']['error_type'], objects=len(env.public_state.get('objects',[])))
            save(root/'status.json',status)
            if done or trunc:
                status['termination']=info['termination_reason']
                break
        status['status']='complete'
    except Exception as exc:
        status.update(status='failed',error_type=type(exc).__name__,error=str(exc)[:220],
                      termination='infrastructure_error')
    finally:
        if env is not None:
            try:
                blend=env.episode/'scene.blend'
                if not blend.exists():
                    env.finish_episode(status.get('termination','runner_end'))
                if env.current_images:
                    status['final_image_label']=env.current_images[-1].get('label')
                    shutil.copyfile(env.current_images[-1]['path'],root/'final.png')
                    status['final_image_step']=max((t['step'] for t in env.turns if t.get('call') and
                        t['call']['name']=='execute_blender_code' and t['scene_images']==env.current_images),default=0)
                status['blend']=str(blend)
            except Exception as err:
                status['final_artifact_error']=str(err)[:180]
            finally:
                env.close()
        status.update(phase='terminal',ended_at=time.time())
        save(root/'status.json',status)
    return case,effort,status['termination']


def run():
    protocol=verify_runtime()
    gate=json.loads(GATE.read_text())
    assert gate['runner_sha256']==digest(Path(__file__))
    assert gate['passed'] and gate['protocol_sha256']==digest(ROOT/'protocol.json')
    cases = [t['id'] for t in protocol['tasks']]
    pairs=[(case, arm) for index,case in enumerate(cases) for arm in (ARMS if index%2==0 else ARMS[::-1])]
    with ProcessPoolExecutor(2) as pool:
        pending = [pool.submit(episode,p) for p in pairs[:2]]
        for f in pending:
            print(*f.result(), flush=True)
        first = [json.loads((RUNS/c/a/'status.json').read_text()) for c,a in pairs[:2]]
        if any(not s['records'] for s in first):
            raise RuntimeError('First pair lacks verified provider usage; inspect transport before scaling')
        models = {r['response_model'] for s in first for r in s['records']}
        if len(models)!=1 or None in models:
            raise RuntimeError('Provider response deployment differs between arms')
        for result in pool.map(episode, pairs[2:]):
            print(*result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command', choices=['preflight','run'])
    if parser.parse_args().command=='preflight':
        preflight()
    else:
        run()
