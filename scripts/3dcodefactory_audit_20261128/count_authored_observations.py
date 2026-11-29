"""Count explicit implementation fragments in the corrected public-case timelines."""

import json
import re
from collections import defaultdict
from pathlib import Path


CASES = (Path(__file__).resolve().parents[2] / "artifacts"
         / "3dcodefactory_audit_20261128" / "results" / "cases")
REFERENCE = re.compile(r"reference[-_]\d+\.(?:png|jpe?g)", re.I)
HEREDOC = re.compile(r"\bpython[\d.]*\s+-?\s*<<|\bcat\s*[^\n]*<<")
FILE = re.compile(r"\bcat\s*>\s*['\"]?([^\s'\"<>]+\.py)\b")
IMAGE = re.compile(r"\bfrom PIL import\b|\bimport PIL\b")
COLOR = re.compile(r"\.getpixel\(|\.getcolors\(|\.quantize\(|\bImageStat\.Stat\(")


def signals(call):
    kind = call["name"]
    # Edit can quote old code that was removed. Count only inline code or a file write.
    if kind not in {"Bash", "Write"}:
        return set()
    excerpt = call["arguments_excerpt"]
    # Some arguments are cut off mid-string. Search the visible code only.
    code = excerpt.split('", "description":', 1)[0].replace("\\n", "\n")
    if kind == "Bash" and not HEREDOC.search(code):
        return set()
    tags = set()
    if IMAGE.search(code) and ".crop(" in code:
        tags.add("pil_crop")
        if REFERENCE.search(code):
            tags.add("reference_crop")
    if IMAGE.search(code) and REFERENCE.search(code) and COLOR.search(code):
        tags.add("reference_color")
    if IMAGE.search(code) and ("Image.blend(" in code or "ImageChops.difference(" in code):
        tags.add("blend_or_difference")
        if REFERENCE.search(code):
            tags.add("blend_or_difference_with_reference")
    target = FILE.search(code)
    if kind == "Write":
        target = re.search(r'"file_path":\s*"([^"]+\.py)"', code)
    if target and "world_to_camera_view" in code and re.search(
        r"proj|probe|ray|inspect|check|debug|measur", Path(target.group(1)).stem, re.I
    ):
        tags.add("camera_diagnostic_file")
    return tags


def main():
    coverage = defaultdict(lambda: defaultdict(set))
    observed = set()
    for timeline in sorted(CASES.glob("*_timeline.json")):
        case = timeline.name.split("_")[0]
        meta = json.loads((CASES / f"{case}.json").read_text())
        observed.add((case, meta["backend"]))
        for msg in json.loads(timeline.read_text()):
            for call in msg["tool_calls"]:
                for tag in signals(call):
                    coverage[tag][meta["backend"]].add(case)
    print("Cases:", len(observed))
    for tag, by_backend in sorted(coverage.items()):
        total = sum(map(len, by_backend.values()))
        print(tag, total, {k: len(v) for k, v in sorted(by_backend.items())})


if __name__ == "__main__":
    main()
