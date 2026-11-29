"""Round-trip the pinned BlenderWorld stdio bridge without a model or a task input."""
import asyncio
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image


ROOT = Path("/data/zgw/claude_code_teacher_pilot_20261128")
RUNTIME = ROOT / "runtime"
VENV = RUNTIME / "factory_mcp"
BLENDER = RUNTIME / "factory_blender"
DISPLAY = BLENDER / "display/usr"
SOFTWARE_GL = BLENDER / "blender-4.2.10/lib/mesa"
GRAPHICS_LIBS = f"{SOFTWARE_GL}:{DISPLAY}/lib/x86_64-linux-gnu"
PROBE = ROOT / "mcp_roundtrip_fixture"
RECEIPT = ROOT / "official_mcp_roundtrip_receipt.json"

def stage_keyboard_for_private_probe():
    # Xvfb calls /usr/bin/xkbcomp by absolute path. These mounts exist only
    # in this disposable mount namespace, including its private /usr/bin.
    system_bin = PROBE / "system_usr_bin"
    system_bin.mkdir(exist_ok=True)
    subprocess.run(["mount", "--rbind", "/usr/bin", str(system_bin)], check=True)
    subprocess.run(["mount", "-t", "tmpfs", "-o", "size=32m", "tmpfs", "/usr/bin"], check=True)
    for path in system_bin.iterdir():
        target = Path("/usr/bin") / path.name
        target.symlink_to(path)
    keyboard = Path("/usr/bin/xkbcomp")
    if not keyboard.is_symlink():
        keyboard.symlink_to(DISPLAY / "bin/xkbcomp")
    public_xkb = Path("/usr/share/X11/xkb")
    if public_xkb.is_dir() and (DISPLAY / "share/X11/xkb").is_dir():
        subprocess.run(["mount", "--bind", str(DISPLAY / "share/X11/xkb"), str(public_xkb)],
                       check=True)


async def probe(record):
    env = {
        "PATH": f"{DISPLAY}/bin:{VENV}/bin:/usr/bin:/bin",
        "HOME": str(PROBE),
        "TMPDIR": str(PROBE),
        "LD_LIBRARY_PATH": GRAPHICS_LIBS,
        "XLIB_SKIP_ARGB_VISUALS": "1",
        "XKB_CONFIG_ROOT": "/usr/share/X11/xkb",
        "BLENDER_BIN": str(BLENDER / "blender-4.2.10/blender"),
        "BLENDER_MCP_ADDON_PATH": str(VENV / "addon.py"),
        "BW_MCP_COMMAND": str(VENV / "bin/mcp-for-blender"),
        "BW_BLENDER_LOG": str(PROBE / "blender.log"),
        "BW_MCP_STARTUP_TIMEOUT": "120",
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
        "LP_NUM_THREADS": "4",
        "PYTHONUNBUFFERED": "1",
        "LANG": "C.UTF-8",
    }
    server = StdioServerParameters(command=sys.executable,
                                  args=[str(RUNTIME / "blenderworld_public/mcp_bridge.py")],
                                  env=env)
    with (PROBE / "mcp.stderr").open("a") as errors:
        async with stdio_client(server, errlog=errors) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = {tool.name: tool for tool in (await session.list_tools()).tools}
                record["tools"] = sorted(tools)
                s0 = str(ROOT / "factory_runs/scene_001/task/initial.blend")
                code = (
                    "import bpy,json\n"
                    f"bpy.ops.wm.open_mainfile(filepath={s0!r})\n"
                    "print('Cameras='+','.join(sorted(o.name for o in bpy.context.scene.objects "
                    "if o.type=='CAMERA'))+' MeshCount='+str(sum(o.type=='MESH' for o in bpy.context.scene.objects)))"
                )
                execute = next(name for name in ("execute_blender_code", "execute_code") if name in tools)
                actual_s0 = await session.call_tool(execute, {"code": code})
                s0_text = " ".join(getattr(item, "text", "") for item in actual_s0.content)
                record["s0_opened"] = not actual_s0.isError and all(
                    key in s0_text for key in ("PublicCamera0", "PublicCamera1", "MeshCount=0"))
                if not record["s0_opened"]:
                    raise RuntimeError("native Blender could not verify both public S0 cameras and empty mesh set")
                info = await session.call_tool("get_scene_info", {"user_prompt": "Inspect the initial scene."})
                summary = " ".join(getattr(item, "text", "") for item in info.content)
                record["scene_info_ok"] = not info.isError and all(
                    cam in summary for cam in ("PublicCamera0", "PublicCamera1"))
                shot = await session.call_tool("get_viewport_screenshot", {})
                for item in shot.content:
                    if item.type == "image" and not shot.isError:
                        raw = base64.b64decode(item.data, validate=True)
                        with Image.open(BytesIO(raw)) as frame:
                            frame.load()
                            record["viewport"] = {"size": list(frame.size), "format": frame.format,
                                                  "sha256": hashlib.sha256(raw).hexdigest()}
                        (PROBE / ("viewport." + record["viewport"]["format"].lower())).write_bytes(raw)
                if not record["scene_info_ok"] or "viewport" not in record:
                    raise RuntimeError("missing public cameras in scene summary or decodable MCP viewport")


if __name__ == "__main__":
    PROBE.mkdir(mode=0o700, exist_ok=True)
    if sys.argv[1:] == ["--display-test"]:
        stage_keyboard_for_private_probe()
        env = os.environ.copy()
        env.update(PATH=f"{DISPLAY}/bin:/usr/bin:/bin", LD_LIBRARY_PATH=GRAPHICS_LIBS, XLIB_SKIP_ARGB_VISUALS="1",
                   XKB_CONFIG_ROOT="/usr/share/X11/xkb", HOME=str(PROBE), TMPDIR=str(PROBE),
                   LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="4", OMP_NUM_THREADS="4")
        subprocess.run(["xvfb-run", "-a", sys.executable, __file__, "--display-child"], env=env, check=True)
        raise SystemExit
    if sys.argv[1:] == ["--display-child"]:
        extra = BLENDER / "display_diag/usr/bin"
        gl = subprocess.run([str(extra / "glxinfo"), "-B"], capture_output=True, text=True)
        print([s.strip() for s in (gl.stdout + gl.stderr).splitlines()
               if any(k in s.lower() for k in ("version string", "renderer string", "error", "failed"))][:12], flush=True)
        with (PROBE / "blender_diagnostic.log").open("w") as stream:
            b = subprocess.Popen([str(BLENDER / "blender-4.2.10/blender"), "--debug", "--debug-gpu",
                                  "--factory-startup", "--python-expr", "print('UI_PYTHON_READY',flush=True)"],
                                 stdout=stream, stderr=subprocess.STDOUT)
            try:
                time.sleep(10)
                windows = subprocess.run([str(extra / "xwininfo"), "-root", "-tree"], capture_output=True, text=True)
                print([s.strip()[:150] for s in windows.stdout.splitlines() if '"' in s][:10], flush=True)
            finally:
                if b.poll() is None:
                    b.terminate()
                b.wait(timeout=10)
        raise SystemExit
    if sys.argv[1:] == ["--private-xkb"]:
        stage_keyboard_for_private_probe()
    record = {"scope": "public bridge, actual scene_001 initial.blend, no model",
              "paid_requests": 0, "state": "running"}
    RECEIPT.write_text(json.dumps(record))
    try:
        asyncio.run(asyncio.wait_for(probe(record), timeout=180))
        record["state"] = "passed"
    except Exception as exc:
        record.update(state="failed", error=type(exc).__name__)
        raise
    finally:
        RECEIPT.write_text(json.dumps(record, indent=2) + "\n")
