#!/usr/bin/env python3
"""Verify the completed metadata snapshot and build a small shard catalog."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def dump(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def validate(root):
    state = json.loads((root / 'status.json').read_text())
    receipts = json.loads((root / 'download_receipts.json').read_text())
    assert state.get('complete'), 'preparation still running'
    bad = []
    verified, checksummed = 0, 0
    for relative, row in receipts.items():
        p = root / relative
        data = p.read_bytes()
        if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
            bad.append(relative)
        checksummed += 1
        verified += bool(row.get('source_hash_verified'))
    assert not bad, f'{len(bad)} receipt mismatches'
    forbidden = {'.glb','.gltf','.blend','.obj','.usd','.usdz','.zip','.tar','.gz','.zst','.png','.jpg','.webp'}
    assets = [str(p.relative_to(root)) for p in (root / 'metadata').rglob('*') if p.is_file() and p.suffix.lower() in forbidden]
    assert not assets, 'asset files found'
    eval_payload = [p for p in (root / 'metadata/YipengGao__3DCodeBench').glob('3DCodeBench*')]
    assert not eval_payload, 'benchmark payload found'
    assert sum(x['bytes'] for x in receipts.values()) <= state['byte_cap']
    split = json.loads((root / 'indexes/existing_split_audit.json').read_text())
    assert split['counts'] == {'train':4134, 'dev':502, 'test':537}, split['counts']
    assert all(v == 0 for pairs in split['overlaps'].values() for v in pairs.values())
    assert split['split_sha256'] == 'ed01d8ca91a52761a1e906a773a50135ff20df5cdbc88720ff3052fd9a8a7706'
    catalog = []
    for p in sorted((root / 'indexes').glob('*.jsonl')):
        rows, sources, units = 0, Counter(), Counter()
        sha = hashlib.sha256()
        with p.open('rb') as f:
            for line in f:
                sha.update(line)
                r = json.loads(line)
                rows += 1
                sources[r.get('source','unspecified')] += 1
                units[r.get('unit','unspecified')] += 1
        catalog.append(dict(path=str(p), rows=rows, bytes=p.stat().st_size,
            sha256=sha.hexdigest(), source_counts=dict(sources), unit_counts=dict(units)))
    write = dict(version=1, root=str(root), shards=catalog,
        combined_small_index='indexes/unified_candidates.jsonl',
        independent_large_shards=['indexes/objaverse_candidates.jsonl', 'indexes/internscenes_public_gen_names.jsonl'],
        reserved_eval='indexes/reserved_3dfront_dev_test.jsonl',
        note='Catalog counts overlap between derived indexes. Do not sum them as unique training samples.')
    dump(root / 'index_catalog.json', write)
    result = dict(passed=True, receipt_files=checksummed, independently_source_hashed_files=verified,
        recorded_pinned_sha256_only_files=checksummed-verified, downloaded_bytes=sum(x['bytes'] for x in receipts.values()),
        asset_files=0, benchmark_payload_files=0, split_counts=split['counts'],
        split_sha256=split['split_sha256'], split_overlaps=split['overlaps'],
        source_states={k:v['status'] for k,v in state['sources'].items()},
        shard_rows={Path(x['path']).name:x['rows'] for x in catalog},
        output_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
        no_model_api_or_gpu_work=True)
    dump(root / 'validation_receipt.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    validate(parser.parse_args().root)
