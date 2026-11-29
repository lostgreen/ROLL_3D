# Complexity statistics and provisional Test100 selection

**Latest instruction: apply v2 and run a small download/audit pilot.**
The statistics-only stop below is historical. Current execution and evidence:
`docs/debug_logs/test100_v2_pilot_20261129.md`. Full-pool asset download and final
freezing are still deferred; the explicit 10-case pilot has finished.

Current A800 root:
`/m2v_intern/xuboshen/datasets/multidomain_test100_v1/stage1_20261129/`.

- `complexity_statistics.py`: CPU aggregation of existing source indices and
  floor meshes already stored in 3D-FRONT layout NPZ files. Reads no new assets.
- `build_statistics_report.py`: converts aggregate JSON into Markdown and an
  offline HTML threshold explorer. Requires only Python standard libraries.
- `select_candidates.py`: completed provisional Stage 1, using the unchanged
  user policy. Its 116 records are diagnostics, not verified tasks. House
  deduplication and exact official CodeBench seed checks passed. Its greedy
  reserve allocation is not a solver for optimal quota feasibility.
- `validate_stage1.py`: independent hard-filter and budget consistency check.
- `selection_policy.json`: exact original requested policy, not a new plan.

Outputs are mirrored locally under `artifacts/test100_build_20261129/`.
Open `complexity_statistics/index.html` or the Markdown report under
`weekly_report/1202/doc/multidomain_complexity_statistics_20261129.md`.

Interpretation:

- Object counts, floor topology and editing complexity are distinct axes.
- FRONT topology uses triangle-area versus convex-hull-area deficit. A small
  recess can trigger the rule; changing the deficit threshold is shown in HTML.
- HSSD object origins in region polygons are proxies. All semantic region
  types are included in the descriptive statistics, including outdoor regions.
- CodeData LoC is measured on one representative seed per generator only.
- Objaverse has no measured geometry difficulty here. LVIS categories and
  queried candidate byte sizes are metadata, not geometry/render acceptance.
- Exact generator/seed overlap with official CodeBench is zero for the
  candidates; the generators themselves still overlap with the benchmark.

No Stage 2/3 worker exists; no new GLB, BLEND or image assets were downloaded.
Original training sources and frozen dev/test splits remain unchanged.

## V2 pilot

`selection_policy_v2.json` separates FRONT count bands (3–5 / 6–10 / 11–18)
from the 10% topology proxy. `select_candidates_v2.py` uses a joint binary
assignment for exact band quotas, disjoint house/layout IDs and room-type caps.
HSSD is restricted to explicit indoor labels, 5–60 origin counts, 350MB per
house and an 8.5GB bucket budget. It produced 26 houses; object candidates stay
at 21 CodeData generators and 40 Objaverse UIDs. Local-edit recipes stay deferred.

The authorized `pilot_manifest.json` has only 10 cases (~243MB), bounded by
1.5GB. `pilot_download.py` verifies every pinned file's independent Git/LFS
digest and supports resumable chunks. `run_pilot_audits.py` imports GLBs into
CPU Blender, one subprocess at a time, without executing downloaded scripts.
It records mesh/material/camera/render diagnostics and builds a contact sheet.
`build_pilot_report.py` formats the receipts; full-pool download and final
test freezing are not automatic follow-on actions.

The completed pilot has 30 verified files / 243,478,995 bytes and 12 imported
GLB variants. Corrected automatic previews pass 11/12, which does not approve
tasks. Packed textures are verified from referenced GLB image payloads;
`has_data=false` alone is not missing data. Object cameras fit projected
bounding boxes; a thin silhouette can still trigger an occupancy warning.
`finalize_pilot_evidence.py` adds a neutral-material HSSD diagnostic, an official
reference/GLB Rug comparison and a small evidence zip excluding source GLBs.
Current manual findings live in `pilot/manual_review.json`: HSSD surface
triangles persist with neutral materials, and Rug full/geo sources select
different shapes. These require review before task construction.
