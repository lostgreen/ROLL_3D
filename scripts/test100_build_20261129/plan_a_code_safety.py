#!/usr/bin/env python3
"""Conservative source screening and a Python audit guard for CodeData scripts.

This is a workload guard, not an OS sandbox. The source may build Blender
geometry, use read-only standard libraries and save inside its work directory.
Network, child processes and writes outside that directory remain forbidden.
"""
import ast
import hashlib
import os
from pathlib import Path
import sys


ALLOWED_IMPORTS = {
    'bpy', 'bmesh', 'math', 'mathutils', 'random', 'numpy', 'collections',
    'itertools', 'functools', 'typing', 'colorsys', 'statistics', 'copy',
    'enum', 'dataclasses', 'numbers', 'operator', 're', 'string', 'json',
    'bisect', 'array', 'heapq', 'contextlib', 'decimal', 'fractions', 'time',
    'os', 'sys', 'hashlib', 'types', 'io', 'warnings', 'scipy', 'matplotlib', 'PIL',
}
RESTRICTED_MODULE_PREFIXES = {
    'scipy': {'scipy', 'scipy.interpolate', 'scipy.spatial', 'scipy.special'},
    'matplotlib': {'matplotlib', 'matplotlib.colors', 'matplotlib.cm', 'matplotlib.path'},
    'PIL': {'PIL', 'PIL.Image', 'PIL.ImageDraw', 'PIL.ImageColor', 'PIL.ImageFilter', 'PIL.ImageOps'},
}
BANNED_CALLS = {
    'eval', 'exec', 'compile', '__import__', 'input', 'breakpoint',
    'globals', 'locals', 'vars',
}
BANNED_ATTRIBUTES = {
    '__dict__', '__builtins__', '__subclasses__', '__globals__', '__code__',
    '__getattribute__', '__import__', 'ctypes', 'ctypeslib',
}
WRITE_METHODS = {'write_text', 'write_bytes', 'write', 'writelines', 'save',
                 'save_render', 'save_as', 'save_as_mainfile', 'save_mainfile',
                 'save_previews', 'pack', 'unpack', 'save_all_modified'}


def scan_source(path):
    path = Path(path)
    data = path.read_bytes()
    result = dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(),
                  passed=False, imports=[], violations=[], approved_source_outputs=[], policy='plan_a_code_static_v2')
    try:
        text = data.decode('utf-8-sig')
        tree = ast.parse(text, filename=str(path))
    except (UnicodeError, SyntaxError) as error:
        result['violations'] = [dict(line=getattr(error, 'lineno', None),
                                     rule='syntax', detail=str(error)[:200])]
        return result
    aliases = {}
    assignments = {}

    def full(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return full(node.value) + '.' + node.attr
        return ''

    def violation(node, rule, detail):
        item = dict(line=getattr(node, 'lineno', None), rule=rule, detail=detail[:220])
        if item not in result['violations']:
            result['violations'].append(item)

    def module_allowed(module):
        top = module.split('.')[0]
        if top not in ALLOWED_IMPORTS:
            return False
        prefixes = RESTRICTED_MODULE_PREFIXES.get(top)
        return prefixes is None or any(module == prefix or module.startswith(prefix + '.')
                                       for prefix in prefixes if prefix != top) or module == top

    # Resolve imported names and straightforward function aliases. Screening
    # all AST branches is intentionally stricter than executing reachable code.
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in BANNED_ATTRIBUTES:
            violation(node, 'introspection_or_native_escape', node.id)
        if isinstance(node, ast.Import):
            for item in node.names:
                top = item.name.split('.')[0]
                result['imports'].append(item.name)
                aliases[item.asname or top] = item.name if item.asname else top
                if not module_allowed(item.name):
                    violation(node, 'import_not_allowed', item.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ''
            result['imports'].append(module)
            if node.level or not module_allowed(module):
                violation(node, 'import_not_allowed', module)
            for item in node.names:
                if item.name == '*':
                    violation(node, 'star_import_not_allowed', module)
                aliases[item.asname or item.name] = module + '.' + item.name
                if module in RESTRICTED_MODULE_PREFIXES and item.name != '*':
                    combined = module + '.' + item.name
                    if not module_allowed(combined):
                        violation(node, 'import_not_allowed', combined)
    for _ in range(2):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Name, ast.Attribute)):
                value = full(node.value)
                if value:
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id not in aliases:
                            aliases[target.id] = value

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name) and node.value is not None:
                    assignments.setdefault(target.id, []).append(node.value)

    def work_path(node, seen=None):
        """Prove a path stays under the worker's initial cwd/source directory.

        bpy.data.filepath is empty at factory startup and can only be changed by
        a source save with an independently proven in-work path. __file__ points
        to the unchanged source copy in the per-case temporary directory.
        """
        seen = set() if seen is None else set(seen)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            return not (Path(value).is_absolute() or '..' in Path(value).parts or
                        '://' in value or value.startswith('~'))
        if isinstance(node, ast.Name):
            if node.id == '__file__':
                return True
            if node.id in seen:
                return False
            return bool(assignments.get(node.id)) and all(
                work_path(value, seen | {node.id}) for value in assignments[node.id])
        if isinstance(node, ast.Attribute) and full(node) == 'bpy.data.filepath':
            return True
        if isinstance(node, ast.BoolOp):
            return all(work_path(value, seen) for value in node.values)
        if isinstance(node, ast.IfExp):
            return work_path(node.body, seen) and work_path(node.orelse, seen)
        if isinstance(node, ast.Call):
            name = full(node.func)
            if name == 'os.getcwd' and not node.args:
                return True
            if name in {'os.path.abspath', 'os.path.realpath', 'os.path.normpath',
                        'os.path.dirname', 'str', 'os.fspath'} and len(node.args) == 1:
                return work_path(node.args[0], seen)
            if name == 'os.path.join' and node.args:
                return all(work_path(value, seen) for value in node.args)
        return False

    def output_path(node, names=('filepath', 'filename', 'file', 'fp')):
        return next((kw.value for kw in node.keywords if kw.arg in names),
                    node.args[0] if node.args else None)

    def check_output(node, name, path):
        if path is not None and work_path(path):
            result['approved_source_outputs'].append(dict(line=node.lineno, call=name,
                path_expression=ast.unparse(path)[:220], proof='per-case work/source-dir anchor'))
            return True
        violation(node, 'source_output_path_not_proven_in_work', name + ': ' +
                  (ast.unparse(path) if path is not None else 'missing filepath'))
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRIBUTES:
            violation(node, 'introspection_or_native_escape', node.attr)
        if isinstance(node, ast.Call):
            name = full(node.func)
            tail = name.rsplit('.', 1)[-1]
            if name in BANNED_CALLS:
                violation(node, 'dynamic_execution', name)
            if name.startswith(('os.exec', 'os.spawn', 'os.posix_spawn')) or name in {
                'os.system', 'os.popen', 'os.fork', 'os.forkpty', 'os.startfile',
                'os.kill', 'os.killpg', 'os.abort', 'os._exit', 'types.FunctionType',
                'types.CodeType', 'sys.settrace', 'sys.setprofile', 'sys.addaudithook',
                'sys.setdlopenflags', 'sys._getframe',
            }:
                violation(node, 'external_process_or_runtime_escape', name)
            if name.startswith(('sys.path.', 'sys.meta_path.', 'sys.path_hooks.')):
                violation(node, 'import_system_mutation', name)
            if name in {'os.chdir', 'os.mkdir', 'os.makedirs', 'os.remove', 'os.unlink',
                        'os.rmdir', 'os.removedirs', 'os.chmod', 'os.truncate', 'os.utime'}:
                check_output(node, name, output_path(node, ('path', 'name')))
            if name in ['open', 'builtins.open']:
                mode = node.args[1] if len(node.args) > 1 else next(
                    (k.value for k in node.keywords if k.arg == 'mode'), ast.Constant('r'))
                if not isinstance(mode, ast.Constant) or not isinstance(mode.value, str):
                    violation(node, 'unknown_open_mode', name)
                elif any(x in mode.value for x in 'wax+'):
                    check_output(node, name, output_path(node))
            if tail in WRITE_METHODS or name.startswith(('numpy.save', 'numpy.memmap')):
                if tail in {'save', 'save_render', 'save_as', 'save_as_mainfile', 'save_mainfile'} or name.startswith(('numpy.save', 'numpy.memmap')):
                    check_output(node, name, output_path(node))
                elif tail != 'pack':
                    violation(node, 'source_file_output_not_allowed', name)
            if name.startswith(('bpy.ops.export_', 'bpy.ops.import_', 'bpy.ops.render.',
                                'bpy.ops.script.', 'bpy.ops.preferences.', 'bpy.data.libraries.',
                                'bpy.app.handlers.', 'bpy.app.timers.')):
                violation(node, 'blender_external_io_not_allowed', name)
            if name.startswith('bpy.utils.register_'):
                violation(node, 'source_callback_registration_not_allowed', name)
            if name.startswith('bpy.ops.wm.') and tail not in {'read_factory_settings', 'save_as_mainfile', 'save_mainfile'}:
                violation(node, 'blender_wm_io_not_allowed', name)
            if tail in {'system', 'popen', 'spawn', 'fork', 'load_library', 'CDLL', 'PyDLL'}:
                violation(node, 'external_process_or_native_load', name)
            if tail in {'getattr', 'setattr', 'delattr'}:
                for arg in node.args[1:2]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith('__'):
                        violation(node, 'dunder_attribute_access', arg.value)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            for target in targets:
                if isinstance(target, ast.Attribute) and target.attr in {'filepath', 'filepath_raw', 'directory'}:
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        p = Path(value.value)
                        if p.is_absolute() or '..' in p.parts or '://' in value.value:
                            violation(node, 'external_output_path_assignment', value.value)
                if full(target).endswith('use_scripts_auto_execute'):
                    violation(node, 'autoexec_preference_change', full(target))
                if full(target).startswith(('sys.path', 'sys.meta_path', 'sys.modules', 'sys.path_hooks')):
                    violation(node, 'import_system_mutation', full(target))
        if isinstance(node, ast.Attribute) and full(node).startswith(
                ('sys.modules', 'sys.meta_path', 'sys.path_hooks', 'sys.path_importer_cache')):
            violation(node, 'dangerous_sys_namespace', full(node))
    result['imports'] = sorted(set(result['imports']))
    result['violations'].sort(key=lambda x: (x['line'] or 0, x['rule']))
    result['passed'] = not result['violations']
    result['source_lines'] = len(text.splitlines())
    return result


def install_audit_guard(workdir):
    """Guard Python writes, networking and child processes while source runs.

    Blender C-level IO is not covered by Python audit events. The static policy
    only permits proven in-work source saves; this is not an OS security boundary.
    """
    root = Path(workdir).resolve()
    control = dict(active=True, blocked=[])
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def allowed(path):
        if isinstance(path, int):
            return False
        try:
            candidate = Path(os.fsdecode(path)).resolve()
            candidate.relative_to(root)
            return True
        except (ValueError, TypeError, OSError):
            return False

    def reject(event):
        control['blocked'].append(event)
        raise PermissionError('plan_a_source_audit_blocked:' + event)

    def audit(event, args):
        if not control['active']:
            return
        if event.startswith(('socket.', 'subprocess.', 'ctypes.')) or event in {
            'os.system', 'os.fork', 'os.forkpty', 'os.posix_spawn', 'os.posix_spawnp',
            'os.exec', 'os.spawn', 'pty.spawn', 'webbrowser.open',
        }:
            reject(event)
        if event == 'os.chdir' and (not args or not allowed(args[0])):
            reject(event)
        if event == 'open':
            path, mode, flags = args
            writes = bool(flags & write_flags) if isinstance(flags, int) else False
            writes = writes or bool(isinstance(mode, str) and any(k in mode for k in 'wax+'))
            if writes and not allowed(path):
                reject(event)
        elif event in {'os.remove', 'os.rmdir', 'os.mkdir', 'os.chmod', 'os.truncate',
                       'os.utime', 'os.listdir'}:
            # listdir is read-only and therefore deliberately not blocked.
            if event != 'os.listdir' and args and not allowed(args[0]):
                reject(event)
        elif event in {'os.rename', 'os.link', 'os.symlink'}:
            if len(args) < 2 or not all(allowed(p) for p in args[:2]):
                reject(event)
    sys.dont_write_bytecode = True
    sys.addaudithook(audit)
    return control
