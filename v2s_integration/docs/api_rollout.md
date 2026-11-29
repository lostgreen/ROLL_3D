# Native API reconstruction

The API collector is separate from ROLL's local vLLM sampling and training packing.
Run `python -m v2s_integration.rollout.api --help` for configuration. Required inputs
are a task manifest, output directory, model, protocol (`responses` or `chat`),
base URL, and external key file. `--effort` is passed through unchanged. Provider
extras such as `{"thinking":{"type":"disabled"}}` go in `--parameters`.

Use an isolated source snapshot for experiments. Existing opera experiment
entrypoints import their own frozen source; editing this workspace does not change
those runs. Keep previous snapshots and results as baselines.

## Context contract

`agent/api_context.py` records an initial scene snapshot and immutable messages.
Each completed decision appends the actual native assistant reply, matching tool
results, and a JSON Patch scene observation. Images are encoded once when entering
history and deduplicated by content hash. Read-only decisions leave the scene
version unchanged. Failed tools can partially edit state; diffs use the actual
post-execution state, not a tool-name or success heuristic.

Responses reasoning items and call IDs are replayed exactly. Chat providers retain
native reasoning fields. Rejected multi-call replies receive one result per call;
no unexecuted action is reported as successful. Full tool/state artifacts remain in
the environment's episode directory.

Stable `prompt_cache_key`, model, instructions, tools, effort, and append-only
inputs make server reuse possible; server routing, retention, and provider behavior
still determine actual cached tokens. This client does not control physical KV.

## Bounds and checkpoints

Budget checks happen after native item and image conversion. Defaults bound final
text to 100,000 UTF-8 bytes, wire payload to 4,000,000 bytes, and images to 12.
These are explicit byte/image safety limits, **not exact model token counts**.
Server usage is the source for token metrics. Configure smaller budgets for routes
with smaller context windows; do not infer provider capacity from these defaults.

When a complete exchange would exceed a bound, the collector starts an explicit
checkpoint: current scene and images, original task/reference, and the last 32
brief action/status records. This intentionally loses old detailed reasoning and
observations; it is recorded as `checkpointed` in request metadata. If even that
snapshot exceeds the budget, the run stops before sending. There is no “keep one
turn and send anyway” exception. Long tasks may need richer checkpoint summaries.

## Transport and artifacts

`agent/api_transport.py` saves compressed requests, native SSE, complete responses,
and usage metrics. No automatic retry is performed, because an interrupted request
may already have incurred cost. Incomplete outputs are archived and never executed
as partial tool calls. Credentials are kept out of recorded requests and errors.

`first_event_seconds` measures the first SSE event. `first_content_delta_seconds`
measures the first visible reasoning/text/tool-argument delta, not necessarily the
first hidden reasoning token. Report input, cached and uncached tokens, output
length, and total time together; a higher cache ratio alone is not a speedup claim.

Offline checks:

```bash
python -m unittest v2s_integration.tests.test_api_context \
  v2s_integration.tests.test_api_transport v2s_integration.tests.test_api_collector -q
```

The simple-scene comparison and source hashes are under
`artifacts/api_cache_fix_20261016`. It runs genuine Blender tool decisions with a
controlled construction/inspection schedule, rather than a reconstruction-quality
benchmark. Existing ROLL training prompts and tensor packing are unchanged.
