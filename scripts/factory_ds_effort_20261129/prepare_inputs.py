"""Extract five self-contained Factory tasks from already-downloaded SFT shards."""
import argparse
import base64
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import re

from PIL import Image
import zstandard


REVISION = "3e626fae85b9faece48b4e47e7a62d3c688d7244"
AUDIT = Path("/data/zgw/3dcodefactory_domain_tools_20261128")
SHARDS = [
    AUDIT / "shards",
    Path("/data/zgw/3dcodefactory_audit_20261128/shards"),
    Path("/data/zgw/3dcodefactory_full_20261129/data/qwen-sft-6414"),
]
# Set before opening any outputs. The second indoor task is a fallback only
# if the boxing gym relies on an unavailable initial input.
SELECTION = [
    ("indoor", [
        ("boxing_gym", "cc-ddb2m_569072a82cece48a24c6"),
        ("clinical_lab", "cc-ddb2m_5627b69316fa5904222e"),
    ]),
    ("outdoor_arch", [("warehouse", "cc-supp710_ddb2m_596faec573e8f9ba31de_blender")]),
    ("product_mech", [("skateboard", "cc-supp710_ddb2m_5c2d6fe7056ab5c78c8a_blender")]),
    ("nature_bio", [("ammonite", "cc-supp710_ddb2m_5c1461896225532972bd_blender")]),
    ("other", [("hedgehog_wizard", "cc-supp710_ddb2m_5a995cc90f32afc39e1b_blender")]),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_arguments(call):
    arguments = call["function"]["arguments"]
    return json.loads(arguments) if isinstance(arguments, str) else arguments


def extract_input(record, provenance):
    messages = record["messages"]
    user_index, user = next((i, m["content"]) for i, m in enumerate(messages) if m["role"] == "user")
    if not isinstance(user, str):
        raise ValueError("Unrecognized original request encoding")
    files = set(re.findall(r"/workspace/task/[\w./-]+", user))
    source = provenance["source"]
    if files != {source} or not re.fullmatch(r"/workspace/task/reference[-_]0\.(?:png|jpg|jpeg|webp)", source, re.I):
        raise ValueError(f"Incomplete original input set: {sorted(files)}")
    if "scene_spec.md" in user:
        raise ValueError("Separate scene specification required")
    parts = re.split(r"(?:任务需求\s*[：:]|USER REQUEST\s*:|TASK REQUEST\s*:)", user, maxsplit=1, flags=re.I)
    brief = parts[-1].strip()
    if not brief:
        raise ValueError("Missing task brief")
    reads = {}
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            for call in m.get("tool_calls") or []:
                if call["function"]["name"] == "Read" and read_arguments(call).get("file_path") == source:
                    reads[call["id"]] = i
        elif m["role"] == "tool" and m.get("tool_call_id") in reads:
            urls = [b["image_url"] for b in m["content"] if isinstance(b, dict) and b.get("type") == "image_url"]
            if len(urls) != 1:
                raise ValueError(f"Expected one original image, found {len(urls)}")
            url = urls[0] if isinstance(urls[0], str) else urls[0]["url"]
            header, payload = url.split(";base64,", 1)
            raw = base64.b64decode(payload, validate=True)
            assert sha(raw) == provenance["input_sha256"], "Original reference bytes differ from frozen audit"
            with Image.open(io.BytesIO(raw)) as im:
                extension = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[im.format]
                rgb = im.convert("RGB")
            ref = {
                "file": f"reference_0.{extension}", "source_file_path": source,
                "source_read_message_index": reads[m["tool_call_id"]], "source_tool_message_index": i,
                "mime": header.removeprefix("data:"), "width": rgb.width, "height": rgb.height,
                "sha256": sha(raw), "rgb_sha256": sha(rgb.tobytes()), "bytes": len(raw),
            }
            return user, user_index, brief, ref, raw
    raise ValueError("Missing exact Read result for the original reference")


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result_dir = AUDIT / "results"
    manifest = {r["family"]: r for r in json.loads((result_dir / "manifest.json").read_text())}
    provenance = json.loads((result_dir / "initial_reference/provenance.json").read_text())
    grouped = defaultdict(dict)
    for domain, choices in SELECTION:
        for case, family in choices:
            rid, _, shard = manifest[family]["segments"][0]
            assert provenance[family]["record"] == rid
            grouped[shard][rid] = (domain, case, family)
    matched = {}
    rejections = {}
    for shard, required in grouped.items():
        path = next(root / f"{shard}.jsonl.zst" for root in SHARDS if (root / f"{shard}.jsonl.zst").is_file())
        targets = {rid.encode(): rid for rid in required}
        with path.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as raw, io.BufferedReader(raw) as records:
            for row, line in enumerate(records):
                # Match the actual record id, not embedded mentions elsewhere.
                if not any(key in line for key in targets):
                    continue
                record = json.loads(line)
                rid = record["id"]
                if rid not in required:
                    continue
                domain, case, family = required[rid]
                source = {"case_id": case, "domain": domain, "family": family, "group": manifest[family]["group"],
                          "record": rid, "shard": path.name, "row_zero_based": row, "dataset_revision": REVISION}
                try:
                    found = extract_input(record, provenance[family])
                    matched[case] = (source, found)
                except ValueError as error:
                    rejections[case] = str(error)
                del targets[rid.encode()]
                if not targets:
                    break
    rows = []
    for domain, choices in SELECTION:
        case = next((case for case, _ in choices if case in matched), None)
        if not case:
            raise RuntimeError(f"Missing eligible {domain} task: {rejections}")
        source, (user, user_index, brief, ref, image) = matched[case]
        folder = args.output / case
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ref["file"]).write_bytes(image)
        (folder / "original_user_message.txt").write_text(user)
        (folder / "brief.txt").write_text(brief)
        meta = {**source, "source_user_message_index": user_index,
                "original_user_message": "original_user_message.txt", "source_user_sha256": sha(user.encode()),
                "brief_file": "brief.txt", "brief_sha256": sha(brief.encode()), "reference_images": [ref]}
        dump(folder / "task.json", meta)
        rows.append(meta)
        print("READY", domain, case, ref["width"], ref["height"], ref["bytes"], flush=True)
    dump(args.output / "manifest.json", {
        "dataset_revision": REVISION,
        "selection": "One source-brief-selected self-contained static reconstruction per audit domain. Domain-balanced purposive sample; no teacher outputs used for selection.",
        "original_image_scope": "Exact published input-image bytes from the first Read of the original task reference. Pre-Read asset bytes are not distributed separately.",
        "original_request": "original_user_message.txt includes the original runtime instructions and all deliverables. brief.txt contains the complete user task after the standard request delimiter.",
        "tasks": rows, "ineligible_inputs": rejections,
    })
    print("DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
