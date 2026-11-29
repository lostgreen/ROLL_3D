"""Extend the locked, seeded public shard sample and retain action records without images."""
import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import time

import requests
import zstandard

BASE = Path("/data/zgw/3dcodefactory_audit_20261128")
DEST = Path("/data/zgw/3dcodefactory_domain_tools_20261128")
REV = "3e626fae85b9faece48b4e47e7a62d3c688d7244"


def plaintext(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(plaintext(v) for v in value)
    if isinstance(value, dict) and value.get("type") == "text":
        return value.get("text", "")
    return ""


def family_id(group):
    if group.startswith("cc-ddb2m_"):
        m = re.match(r"(cc-ddb2m_[a-f0-9]{20})", group)
        if m:
            return m[1]
    return re.split(r"-main(?:-|$)|-extra_text(?:-|$)", group)[0]


def identity(rid):
    match = re.fullmatch(r"(.+)-compact_(before|recovery|task)-(\d+)", rid)
    if match:
        return match[1], match[2], int(match[3])
    return rid, "whole", 0


def initial_brief(messages):
    initial = next((plaintext(m.get("content")) for m in messages if m.get("role") == "user"), "")
    parts = re.split(r"任务需求[：:]|USER REQUEST\s*:|TASK REQUEST\s*:", initial, flags=re.I)
    return parts[-1].strip()[:2400], initial


def get_shard(item):
    name = Path(item["rfilename"]).name
    existing = BASE / "shards" / name
    target = existing if existing.exists() else DEST / "shards" / name
    expected = item["lfs"]["sha256"]
    for attempt in range(5):
        try:
            if not target.exists():
                url = f"https://huggingface.co/datasets/3DCodeFactory/3DCodeFactory/resolve/{REV}/" + item["rfilename"]
                part = target.with_suffix(".partial")
                offset = part.stat().st_size if part.exists() else 0
                with requests.get(url, headers={"Range": f"bytes={offset}-"} if offset else {}, stream=True,
                                  proxies={"https": "http://oversea-squid1.jp.txyun:11080"}, timeout=(40, 90)) as response:
                    response.raise_for_status()
                    with part.open("ab" if offset and response.status_code == 206 else "wb") as dest:
                        for block in response.iter_content(4 << 20):
                            dest.write(block)
                if part.stat().st_size != item["size"]:
                    raise ValueError("partial shard size")
                if checksum(part) != expected:
                    part.unlink()
                    raise ValueError("partial shard hash")
                part.replace(target)
                return target
            if target.stat().st_size != item["size"] or checksum(target) != expected:
                raise ValueError("existing shard integrity")
            return target
        except (requests.RequestException, OSError, ValueError) as error:
            print("RETRY", name, type(error).__name__, flush=True)
            if attempt == 4:
                raise
            time.sleep(min(20, 2**attempt))


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def extract(item):
    name = Path(item["rfilename"]).name
    inventory = DEST / "index" / (name + ".json")
    if inventory.exists():
        return name
    path = get_shard(item)
    rows = []
    with path.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as raw, io.TextIOWrapper(raw) as lines:
        for row, line in enumerate(lines):
            record = json.loads(line)
            rid = record["id"]
            group, kind, index = identity(rid)
            family = family_id(group)
            info = dict(id=rid, group=group, family=family, kind=kind, index=index, row=row)
            rows.append(info)
            if kind == "task" or re.search(r"subagent|agent-[a-f0-9]{6,}", group, re.I):
                continue
            ms = record["messages"]
            brief, initial = initial_brief(ms)
            # Identify the required deliverable from the task and corroborate with actual operations.
            code = "\n".join(str(c.get("function", {}).get("arguments", ""))[:700]
                              for m in ms for c in (m.get("tool_calls") or []))
            b = len(re.findall(r"\bbpy\b|/opt/blender/blender|\.blend\b", code, re.I))
            t = len(re.findall(r"\bTHREE\.|three\.module|\bplaywright\b|index\.html", code, re.I))
            info.update(brief=brief if kind in ("whole", "before") else "", blender=b, three=t,
                        terminal=bool(ms and ms[-1].get("role")=="assistant" and not ms[-1].get("tool_calls") and plaintext(ms[-1].get("content")).strip()))
            target = DEST / "records" / (rid + ".json.gz")
            if target.exists():
                continue
            # Exclude tool schemas/images; preserve full executed arguments, assistant text, linked feedback.
            clean = []
            for m in ms:
                if m["role"] not in {"assistant", "tool"}:
                    continue
                v = {k:m[k] for k in ("role","tool_call_id","tool_calls","reasoning_content","loss_mask") if k in m}
                v["content"] = plaintext(m.get("content"))
                clean.append(v)
            temp = target.with_suffix(".tmp." + str(os.getpid()) + "." + name)
            with gzip.open(temp, "wt", compresslevel=2) as out:
                json.dump(clean, out, ensure_ascii=False)
            temp.replace(target)
    tmp = inventory.with_suffix(".partial")
    tmp.write_text(json.dumps(rows, ensure_ascii=False))
    tmp.replace(inventory)
    print("SHARD_DONE", name, len(rows), flush=True)
    return name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    for d in ("records","index","shards","results"):
        (DEST/d).mkdir(parents=True, exist_ok=True)
    meta = json.loads((BASE/"metadata/hf_meta.json").read_text())
    assert meta["sha"] == REV
    items = [i for i in meta["siblings"] if i["rfilename"].endswith(".jsonl.zst")]
    order = random.Random(20261128).sample(range(len(items)), len(items))
    selected = [items[i] for i in order[:args.count]]
    (DEST/"shard_plan.json").write_text(json.dumps(selected))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(extract, selected))
    print("DONE", len(selected), flush=True)
