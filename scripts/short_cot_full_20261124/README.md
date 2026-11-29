# Full annotation, 2026-11-24

3277 frozen source decisions, 199 rooms. Exclude 2 reviewed source-geometry defects
and 5 confirmed invalid Python actions before generation; generate 3270 candidates.
All historical messages remain the original context v2 student messages.

Use A800 100004879 native Python; no GPU, occupancy script, API semantic checker,
semantic repair, Raw-CoT fallback or training launch. Qwen3.8-Max ordinary API,
thinking_budget=2048; at most two content and two network retries. Only narrow
claim-level null cleanup is allowed, never rewriting short_cot locally.

API presentation is independently versioned: common tools/camera policy, original
messages with images adjacent to their original positions, then decision metadata,
Raw-CoT/action/catalog. Every packet must round-trip exactly to its canonical
JSON excluding local image paths. Original image bytes and order are verified.
No previous rewritten label or future execution result is supplied.

Global fair request cap starts at 8, increases to 10 then 12 after 24 error-free
successful requests per stage with P95 <=180s and >=30s of observation. Retries
share this cap. 429 pauses new calls for 30s and reduces the cap by 2 to >=8.
Each room has at most one request in flight, and decisions proceed in step order.

Commands (on A800, redirect verbose output to local disk):

    PY=/m2v_intern/xuboshen/zgw/venvs/roll3d_native_20261113/bin/python
    $PY prepare.py
    $PY run.py

Outputs: /data/zgw/roll3d_short_cot_full_20261124. Shared source disk reports
zero free space, so generated requests/artifacts are stored on A800 local disk.
Copy durable results off the machine before deleting/recreating the development
machine. The local project retains source code, config and handoff/progress notes.

progress.json is a compact status/usage artifact; do not read full request logs.
Contracts enforce schema, budgets, sidecar binding, private identifiers, control
characters, and English prose with exact quoted source CJK identifiers permitted.
Legal model material-defect flags are excluded without API semantic repair.
Source/prefix/packing errors stop the pipeline, rather than hiding engineering bugs
by dropping records. Resume reuses complete responses and selections.

After annotation, export.py re-packs every retained candidate through the original
processor and checks prefix, images, action/body, parser and loss masks. It emits
candidate_eligible_index.jsonl, exclusions, and 55 seeded route-stratified +5 separate
risk cases with HTML. These are pending Agent review, training_release=false.
The reviewer should drop explicit facts/source defects, accept mild noise, assess
the scope of repeated error patterns, and update actual retained counts. No strict
same-set comparison with the previous Raw-CoT baseline is claimed.
