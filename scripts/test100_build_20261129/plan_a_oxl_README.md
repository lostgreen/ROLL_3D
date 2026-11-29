# Plan A Objaverse audit

Local implementation only. The parent agent owns asset downloads, remote
execution, visual review and final task selection. These scripts do no network
work and never execute downloaded Python.

Entry:

```text
python plan_a_oxl_queue.py --root PLANROOT --blender BLENDER
```

Optional `--helper-dir DIR` points to the existing trusted
`blender_pilot_audit.py` and `run_pilot_audits.py`; it defaults to the scripts'
directory. Deploy the worker adjacent to the queue. The queue imports only
`texture_payloads`; the Blender worker imports only helpers such as
`component_counts`, `pose` and `light`, not their `main` functions.

Input `PLANROOT/ready/oxl_inputs.json` is a list of candidate dictionaries:
`candidate_id`, unique `objaverse_uid` (or `source_id`), category metadata and
`local_assets`, containing exactly one GLB with `local_path` and verified
`sha256`. The queue rechecks SHA256 before and after the audit. Forty entries
are expected, but a smaller smoke batch can run; the summary records the count
mismatch and quota shortfalls explicitly.

Each worker uses CPU Cycles, four threads, eight samples, 384px RGBA and three
orthographic azimuths. Original imported lights/cameras are removed in memory
to apply a common render protocol; geometry/materials/source files are not
modified. Cameras fit the projected world bbox, but acceptance uses actual
saved PNG alpha: area >=10% **or** measured foreground bbox long edge >=55%,
on every view. Empty, nonfinite, black or spatially uniform previews fail.
There is no unrequested upper area cap. Unsupported/unknown texture payload
codecs remain explicit unknowns and do not silently pass the texture gate.

Default per-asset Blender timeout is 600 seconds, with process-group TERM/KILL
cleanup. Verbose output goes to each case's `blender.log`; receipts retain
only compact failure fingerprints. Valid same-version SHA-matching receipts
and previews can resume without rerendering.

Outputs:

- `oxl_status.json`: atomic progress/completion with counts, never full logs.
- `oxl/<candidate_id>/`: input, audit, texture receipt, result, three PNGs, log.
- `oxl/results.json`, `summary.json`, `distributions.json`.
- `oxl/difficulty_table.json` / `.csv`, `difficulty_policy.json`.
- Three contact pages (`contact_sheet.jpg`, `contact_sheet_view_1.jpg`,
  `contact_sheet_view_2.jpg`), with one card per rendered case on each page.

Provisional complexity score is `ln(1+faces) + 0.2*ln(1+welded components)`;
materials form a separately reported axis. Raw components do not affect rank;
neither raw nor position-welded components is a semantic part count. Ties use
stable UID. Forty rankable passing cases produce13/19/8 L1/L2/L3 candidates.
With fewer valid/rankable cases, provisional proportional bands are reported
alongside the deficits against13/19/8. Missing component measurement stays
unranked. No final15 selection or final test freeze occurs. Face/component/
material distributions report p0/p25/p50/p75/p95/max for all-audited and
gate-passing populations separately. Main-agent visual review remains pending.

Local narrow checks passed: AST parsing; actual-alpha tall thin mask passes
with2.34% area and75% long edge; small/empty masks fail; area-only mask passes;
40 tied-score examples yield13/19/8 in UID order regardless of material count;
35 valid examples report5 total missing candidates; percentile median check.
No Blender or remote job was run by this implementation agent.
