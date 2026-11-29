# Domain expansion source indexes

Run on A800 with its existing native Python environment:

```bash
/m2v_intern/xuboshen/zgw/venvs/roll3d_native_20261113/bin/python \
  /m2v_intern/xuboshen/datasets/domain_expansion_index_20261128/prepare_indexes.py \
  --root /m2v_intern/xuboshen/datasets/domain_expansion_index_20261128 \
  --max-download-mib 512
```

The root must already contain `seed/split_manifest.csv` and
`seed/factory_candidates.jsonl`, copied from the frozen local evidence bundle.
The script is resumable: existing downloaded files are checked against their
saved SHA256 before reuse. Remote content is pinned; HF file-tree hash checks
are performed when an expected Git/LFS hash is available. Inferred 3DCodeData
code paths have pinned URLs and recorded SHA256, but no separately retrieved
expected hash; the receipt distinguishes these cases.

Only metadata/text and two explicitly selected Objaverse Parquet annotation
files are fetched. No generated scripts are executed. Asset/archive extensions
and official benchmark payload directories are blocked. HF tokens are neither
read nor sent to the public mirror. Requests use the user's existing domestic
and overseas proxy addresses, without changing the global environment.

The payload cap and the API metadata transfer cap are separate (512MiB and
64MiB). Derived candidate indexes and the bootstrap bundle use additional disk
space. This is not a 512MiB cap on the entire output directory.

Inspect `status.json`, not raw logs. `complete` means the preparation attempt
finished; `all_sources_ready` is false if a source is gated, partial or failed.
`download_receipts.json` has per-file bytes, hashes and pinned URLs.

Prepared indexes:

| Index | Meaning |
| --- | --- |
| `hssd_scenes.jsonl` | Whole-house IDs, instance/region counts, deferred GLB sizes |
| `hssd_regions.jsonl` | Room labels, polygon concavity, approximate object-origin counts |
| `3dcodedata_instances.jsonl` | Numeric-seed directories, inferred code URLs, family overlap flags |
| `3dcodedata_representative_code_metrics.jsonl` | One seed's full/geometry script metrics per family |
| `objaverse_candidates.jsonl` | GLB/BLEND records from the two selected annotation sources |
| `objaverse_available_metadata.json` | Sizes of all four providers' available metadata, including deferred files |
| `infinigen_configs.jsonl` | Indoor generation configuration references; no generated scenes |
| `existing_3dfront_train.jsonl` | Frozen training-source rooms |
| `reserved_3dfront_dev_test.jsonl` | Frozen dev/test exclusion keys |
| `factory_audit_candidates.jsonl` | Compact existing 100-task audit; includes backend flags |
| `unified_candidates.jsonl` | HSSD regions, CodeData instances, existing train rooms and Blender audit tasks |

Objaverse candidates remain in their separate large shard. A candidate is not a
training approval: the eligibility field retains pending split, license,
category and contamination checks. Do not feed the candidate index wholesale
into training. In particular, CodeData shares generator families with official
3DCodeBench, InternScenes can have upstream-source overlap, and Factory audit
samples are not representative estimates of domain frequencies.

Difficulty columns are **proxies**. A representative script's LoC does not
measure every seed; object origins do not establish mesh containment; no
opening count, support hierarchy, visual quality or unknown asset size is
fabricated. Keep the raw frozen split IDs unchanged when constructing later
Mini-Dev or scaling pools.
