"""Static, lower-bound indicators for self-authored 3DCodeFactory diagnostics.

A tag describes submitted code. Its success, execution, and reuse require separate
call/result and file provenance. No recorded code is executed by this module.
"""

import ast
import posixpath
import re


HEREDOC = re.compile(r"^(?P<head>[^\n]*?<<(?P<strip>-?)[ \t]*['\"]?(?P<mark>[\w]+)['\"]?[^\n]*)\n(?P<body>.*?)^(?:\t*)(?P=mark)[ \t]*(?=\n|$)", re.M | re.S)
PATH = r"""(?:'[^'\n]+'|"[^"\n]+"|[A-Za-z0-9_./+@=-]+)"""
CD = re.compile(r"(?:^|&&|;|\n)\s*cd\s+(" + PATH + r")(?=\s*(?:&&|;|\n))")
FILE_TARGET = re.compile(r"(?<!>)>(?!>)[ \t]*(" + PATH + r")")
PYTHON = r"(?:[\w./-]+/)?python(?:[23](?:\.\d+)*)?"
PYTHON_RUN = re.compile(r"(?:^|[;&|\n])\s*(?:(?:env|[\w_]+=\S+)\s+)*" + PYTHON + r"\s+(?:-[BEOsu]\s+)*(" + PATH + r")")
BLENDER_RUN = re.compile(r"(?:^|\s)(?:--python|-P)\s+(" + PATH + r")")
REF = re.compile(r"(?:^|[/_.-])(?:reference|ref)[-_]?\d*(?:[/_.-]|$)", re.I)
PREVIEW = re.compile(r"render|preview|/test[_-]?\d+|screenshot|viewport", re.I)
BUILDER = re.compile(r"(?:^|_)(?:build|generate|construct|model|create)(?:_|\.|$)", re.I)
MUTATION = re.compile(r"bpy\.ops\.(?:mesh\.primitive_|object\.(?:add|delete)|export_scene\.)|bpy\.data\.(?:objects|materials|meshes)\.new\(")
DIAG_NAME = re.compile(r"check|probe|proj|bbox|bounds|ray|diagn|inspect|debug|measur|overlap|visib|audit|find", re.I)
IMAGE = re.compile(r"\.(?:png|jpe?g|webp|bmp|tiff?)$", re.I)


def _path(raw, cwd=""):
    name = raw.strip().strip("'\x22")
    if not name or any(c in name for c in "$`{}*"):
        return ""
    return posixpath.normpath(posixpath.join(cwd, name))


def _cwd(shell, position):
    cwd = ""
    for item in CD.finditer(shell, 0, position):
        cwd = _path(item[1], cwd)
    return cwd


def _file_path(args):
    return args.get("file_path", "") or args.get("path", "")


def _shell_parts(command):
    chunks = []
    parts = []
    last = 0
    for hit in HEREDOC.finditer(command):
        parts.append(command[last:hit.start()])
        head = hit["head"]
        parts.append(head)
        parts.append("\n")
        prefix = "".join(parts)
        cwd = _cwd(prefix, len(prefix))
        # Remove the heredoc operator first so the closing quote cannot be a path.
        command_head = re.sub(r"<<-?[ \t]*['\"]?\w+['\"]?", "", head)
        filename = ""
        if re.search(r"(?:^|[;&|])\s*cat\b", command_head):
            match = FILE_TARGET.search(command_head)
            if match:
                filename = _path(match[1], cwd)
        elif re.search(r"(?:^|[;&|])\s*" + PYTHON + r"(?:\s|$)", command_head):
            filename = "<inline.py>"
        if filename.endswith(".py") or filename == "<inline.py>":
            chunks.append((filename, hit["body"], cwd))
        last = hit.end()
    parts.append(command[last:])
    return chunks, "".join(parts)


def extract_scripts(name, args):
    """Return complete Python Write/closed shell heredoc bodies; exclude Edit fragments."""
    if name == "Write":
        path = _file_path(args)
        if path.endswith(".py") and isinstance(args.get("content"), str):
            return [(path, args["content"])]
    if name == "Bash":
        chunks, _ = _shell_parts(args.get("command", ""))
        return [(p, body) for p, body, _ in chunks]
    return []


def _literal(node, known):
    if isinstance(node, ast.Name):
        return known.get(node.id)
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_literal(x, known) for x in node.elts)
    if isinstance(node, ast.Dict):
        return {_literal(k, known): _literal(v, known) for k, v in zip(node.keys, node.values)
                if isinstance(_literal(k, known), (str, int))}
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        num = _literal(node.operand, known)
        if isinstance(num, (int, float)):
            return -num
    return None


def _box(v):
    return isinstance(v, tuple) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v)


def _bind(target, value, env):
    if isinstance(target, ast.Name):
        env[target.id] = value
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, tuple) and len(target.elts) == len(value):
        for t, x in zip(target.elts, value):
            _bind(t, x, env)


def _iter_values(node, known):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        d = _literal(node.func.value, known)
        if isinstance(d, dict):
            if node.func.attr == "items":
                return list(d.items())
            if node.func.attr == "values":
                return list(d.values())
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "enumerate" and node.args:
        return list(enumerate(_iter_values(node.args[0], known)))
    v = _literal(node, known)
    return v if isinstance(v, (tuple, list)) else []


def _sources(node, images):
    if node is None:
        return set()
    sources = set()
    for x in ast.walk(node):
        if isinstance(x, ast.Name):
            sources.update(images.get(x.id, ()))
        elif isinstance(x, ast.Constant) and isinstance(x.value, str) and IMAGE.search(x.value):
            if REF.search(x.value):
                sources.add("reference")
            elif PREVIEW.search(x.value):
                sources.add("render")
    return sources


class _Images(ast.NodeVisitor):
    def __init__(self):
        self.tags = set()
        self.outputs = set()
        self.known = {}
        self.images = {}
        self.boxes = set()
        self.ref_boxes = set()

    def visit_Assign(self, node):
        self.visit(node.value)
        for t in node.targets:
            if isinstance(t, ast.Name):
                self.images[t.id] = _sources(node.value, self.images)
            _bind(t, _literal(node.value, self.known), self.known)

    def visit_For(self, node):
        # Unroll literal lists only when a crop uses the actual loop rectangle.
        for c in ast.walk(node):
            if not isinstance(c, ast.Call) or not isinstance(c.func, ast.Attribute) or c.func.attr != "crop" or not c.args:
                continue
            uses_target = {x.id for x in ast.walk(node.target) if isinstance(x, ast.Name)} & {
                x.id for x in ast.walk(c.args[0]) if isinstance(x, ast.Name)}
            if not uses_target:
                continue
            for val in _iter_values(node.iter, self.known)[:128]:
                env = self.known.copy()
                _bind(node.target, val, env)
                self.crop_box(c, env)
        self.generic_visit(node)

    def crop_box(self, call, env):
        val = _literal(call.args[0], env) if call.args else None
        if _box(val):
            self.boxes.add(val)
            if "reference" in _sources(call.func.value, self.images):
                self.ref_boxes.add(val)

    def visit_Call(self, node):
        self.generic_visit(node)
        if not isinstance(node.func, ast.Attribute):
            return
        op = node.func.attr
        parent = node.func.value
        if op == "crop":
            self.tags.add("crop")
            if "reference" in _sources(parent, self.images):
                self.tags.add("ref_crop")
            self.crop_box(node, self.known)
        elif op in {"getpixel", "getcolors", "quantize", "Stat"}:
            if "reference" in _sources(node, self.images):
                self.tags.add("ref_color")
        elif op in {"blend", "difference", "absdiff", "addWeighted"}:
            semantics = ast.unparse(parent)
            if semantics not in {"Image", "ImageChops", "cv2", "PIL.Image", "PIL.ImageChops"}:
                return
            blend = op in {"blend", "addWeighted"}
            self.tags.add("image_blend" if blend else "image_diff")
            args = node.args
            pair = args[:2] if op != "addWeighted" else args[::2][:2]
            if len(pair) == 2:
                a, b = (_sources(x, self.images) for x in pair)
                if (a, b) in [({"reference"}, {"render"}), ({"render"}, {"reference"})]:
                    self.tags.add("ref_overlay" if blend else "ref_diff")
        elif op == "save" and node.args:
            val = _literal(node.args[0], self.known)
            if isinstance(val, str) and IMAGE.search(val):
                self.outputs.add(val)


def _implementation(filename, source):
    tags = set()
    outputs = set()
    is_build = BUILDER.search(posixpath.basename(filename)) or MUTATION.search(source)
    reports = re.search(r"\bprint\s*\(|json\.dump\s*\(|\.savetxt\(", source)
    diagnostic = not is_build and (reports or DIAG_NAME.search(posixpath.basename(filename)))
    if diagnostic:
        if re.search(r"\bworld_to_camera_view\s*\(", source) or (
            re.search(r"\.calc_matrix_camera\s*\(", source) and "@" in source):
            tags.add("project")
        if re.search(r"\.ray_cast\s*\(", source) and re.search(r"camera|cam\.", source, re.I) and re.search(r"\.view_frame\s*\(|\bpixel\w*\b|screen.to.world|\bunproject\w*\b", source, re.I):
            tags.add("raycast")
        material = re.search(r"\.(?:materials|material_slots|active_material)\b", source)
        if material and ".node_tree" in source and re.search(r"\.(?:links|inputs|nodes)\b", source) and reports:
            if not re.search(r"\.(?:nodes|links)\.(?:new|remove|clear)\(", source):
                tags.add("material_inspect")
        if re.search(r"\.bound_box\b|\.is_manifold\b|\.calc_volume\(|BVHTree\.From", source) and reports:
            tags.add("spatial_check")
    if is_build or not re.search(r"(?:from|import)\s+(?:PIL|cv2)\b", source):
        return tags, outputs
    # Most submitted image scripts are small. Skip costly assets and invalid code.
    if len(source) > 120_000:
        return tags, outputs
    try:
        syntax = ast.parse(source)
        inspector = _Images()
        inspector.visit(syntax)
    except (SyntaxError, ValueError, RecursionError):
        return tags, outputs
    tags.update(inspector.tags)
    if len(inspector.boxes) >= 2:
        tags.add("batch_crop")
    if len(inspector.ref_boxes) >= 2:
        tags.add("ref_batch_crop")
    if "reference" in set().union(*inspector.images.values()) and re.search(
        r"(?:bg|back(?:ground)?)\w*\s*=\s*(?:np\.array\()?\s*[(\[]\s*(\d{1,3})\s*,\s*\1\s*,\s*\1\b", source, re.I
    ) and re.search(r"(?:mask\s*=|np\.where\()", source):
        tags.add("gray_mask")
    return tags, inspector.outputs


def classify(name, args):
    """Detect authored diagnostics and return paths for later within-trajectory linkage."""
    tags, writes, runs, outputs = set(), set(), set(), set()
    if isinstance(args, dict):
        chunks = []
        if name == "Bash" and isinstance(args.get("command"), str):
            chunks, shell = _shell_parts(args["command"])
            for pattern in (BLENDER_RUN, PYTHON_RUN):
                for m in pattern.finditer(shell):
                    path = _path(m[1], _cwd(shell, m.start(1)))
                    if path.endswith(".py"):
                        runs.add(path)
        elif name in {"Write", "Edit"}:
            path = _file_path(args)
            if path.endswith(".py"):
                writes.add(path)
                if name == "Write" and isinstance(args.get("content"), str):
                    chunks = [(path, args["content"], "")]
        for path, body, cwd in chunks:
            if path != "<inline.py>":
                writes.add(path)
            detected, image_files = _implementation(path, body)
            tags.update(detected)
            # Relative outputs in a standalone script depend on runtime cwd.
            outputs.update(_path(x, cwd if path == "<inline.py>" else "") for x in image_files)
    return {"tags": sorted(tags), "written_paths": sorted(writes), "ran_paths": sorted(runs),
            "image_outputs": sorted(outputs - {""})}
