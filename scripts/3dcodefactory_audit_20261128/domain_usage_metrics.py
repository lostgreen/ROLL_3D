"""Decision-level measurement of scripted diagnostics in public Factory action records.

Input is in execution order, already stripped of compact_task and copied history.
Each call's result is the response to that call ID (None = no response matched).
Only tagged implementations introduce diagnostic scripts and images. An untagged
execution of a previously authored script, an Edit to it, or a subsequent Read
of an earlier diagnostic image can then be attributed by exact task-local path.
Relative names remain relative. No basename matching or shell execution.

A pure decision has one or more calls and every call is attributed. A mixed
decision has both attributed and unattributed calls. Bash internals are never
split into decisions. Error counts concern visible tool errors, not incorrect
geometry. Reuse/overwrite after compaction measures path continuity only; a
rerun is useful when the current scene has changed and says nothing about memory.
"""

import json
import posixpath
import re
from collections import Counter, defaultdict


SCRIPT = re.compile(r"\.(?:py|js|mjs|cjs|sh)$", re.I)
IMAGE = re.compile(r"\.(?:png|jpe?g|webp|bmp|tiff?)$", re.I)
RECOVERY = re.compile(r"(?:^|[-_])recovery(?:$|[-_])")
NONZERO = re.compile(r"^\s*(?:Exit code\s*:?\s*|Process exited with code\s+)[1-9]\d*\b", re.M | re.I)
TOOL_ERROR = re.compile(r"^\s*(?:<tool_use_error>|InputValidationError:|File does not exist\b"
                        r"|Tool execution timed out\b|Error: (?:File not found|ENOENT|Permission denied))", re.I)
TRACEBACK = re.compile(r"^Traceback \(most recent call last\):\s*$", re.M)


def normalized(paths, suffix):
    """Only use literal filenames. Keep absolute and relative paths distinct."""
    return {posixpath.normpath(p) for p in paths if isinstance(p, str) and suffix.search(p)
            and not re.search(r"[$*?{}]", p)}


def error_kind(name, result):
    if not isinstance(result, str) or not result:
        return None
    if TOOL_ERROR.search(result):
        return "tool_error"
    if name == "Bash":
        if NONZERO.search(result):
            return "nonzero_exit"
        if TRACEBACK.search(result):
            return "traceback_in_command_output"
    return None


def count_target_tokens(decision, calls, num_tokens):
    """Additive text-field tokens; excludes images, results, wrappers and special tokens."""
    fields = Counter()
    if "reasoning" in decision or "body" in decision:
        fields["reasoning"] = num_tokens(decision.get("reasoning") or "")
        fields["body"] = num_tokens(decision.get("body") or "")
    else:
        fields["assistant_text_unsplit"] = num_tokens(decision.get("text") or "")
    for call in calls:
        raw = call.get("raw_arguments")
        if raw is None:
            raw = call.get("args", {})
        if not isinstance(raw, str):
            raw = json.dumps(raw, ensure_ascii=False, separators=(",", ":"))
        fields["arguments"] += num_tokens(raw) if raw else 0
    fields["total"] = sum(fields.values())
    return fields


def summarize(decisions, num_tokens=None):
    """Summarize a task. Optional num_tokens(str)->int must use the same tokenizer throughout.

    Supply raw_arguments to count the original argument serialization. Optional
    reasoning and body give disjoint token totals instead of a joined text field.
    Alternatively, pass target_token_fields per decision, a dict of already
    measured (unwrapped) fields reasoning/body/arguments or assistant_text_unsplit/
    arguments. tokenized_decisions records coverage if a subset is supplied.
    """
    metrics = Counter(dict.fromkeys((
        "decisions", "calls", "direct_diagnostic_calls", "reused_script_calls",
        "edits_to_diagnostic_files", "matched_image_reads", "diagnostic_calls",
        "pure_diagnostic_decisions", "mixed_diagnostic_decisions", "diagnostic_decisions",
        "diagnostic_result_calls", "diagnostic_error_calls", "result_calls", "error_calls",
        "error_calls_with_named_script", "failed_calls_later_revisited_same_path",
        "failed_calls_followed_by_write_same_path", "cross_segment_runs",
        "failed_calls_first_revisit_included_write",
        "cross_segment_writes", "cross_segment_first_runs_of_prior_files",
        "precompression_diagnostic_paths", "precompression_executed_diagnostic_paths",
        "unique_cross_segment_run_paths", "unique_cross_segment_write_paths",
        "recovery_segments", "tokenized_decisions",
    ), 0))
    script_paths = set()
    diagnostic_images = set()
    exposed_paths, exposed_executed = set(), set()
    cross_runs, cross_writes = set(), set()
    last_write, last_run = {}, {}
    error_kinds = Counter()
    tokens = {part: Counter() for part in ("all", "pure", "mixed")}
    previous_failures = defaultdict(set)
    revisited, rewritten = set(), set()
    first_revisit_writes = set()
    previous_segment = None
    for decision in decisions:
        segment = decision["segment"]
        recovery = bool(RECOVERY.search(segment))
        if segment != previous_segment and recovery:
            exposed_paths.update(script_paths)
            exposed_executed.update(last_run)
            metrics["recovery_segments"] += 1
        previous_segment = segment
        calls = decision.get("calls", [])
        metrics["decisions"] += 1
        n_diag = 0
        # Calls issued together cannot be causally downstream of each other's results.
        new_images, invalid_images = set(), set()
        new_writes, invalid_scripts, new_runs = set(), set(), set()
        new_failures = []
        turn_revisited, turn_rewritten = set(), set()
        for call in calls:
            name, args = call["name"], call.get("args") or {}
            is_direct = bool(call.get("tags"))
            write_paths = normalized(call.get("written_paths", []), SCRIPT)
            run_paths = normalized(call.get("ran_paths", []), SCRIPT)
            # A multi-file writer may also write the actual deliverable. Associate
            # it with a diagnostic script only if the classifier identifies that
            # file explicitly, or a single script is written by the tagged call.
            direct_files = set()
            if is_direct:
                if "diagnostic_written_paths" in call:
                    direct_files = normalized(call["diagnostic_written_paths"], SCRIPT)
                elif len(write_paths) == 1:
                    direct_files = write_paths
            edits = write_paths & script_paths if name == "Edit" else set()
            known_runs = run_paths & script_paths
            reads = normalized([args.get("file_path")], IMAGE) if name == "Read" else set()
            image_read = bool(reads & diagnostic_images)
            is_diag = is_direct or bool(known_runs or edits) or image_read
            metrics["calls"] += 1
            metrics["direct_diagnostic_calls"] += is_direct
            metrics["reused_script_calls"] += bool(known_runs)
            metrics["edits_to_diagnostic_files"] += bool(edits)
            metrics["matched_image_reads"] += image_read
            metrics["diagnostic_calls"] += is_diag
            n_diag += is_diag
            result = call.get("result")
            error = error_kind(name, result)
            metrics["result_calls"] += result is not None
            metrics["error_calls"] += bool(error)
            if is_diag:
                metrics["diagnostic_result_calls"] += result is not None
                metrics["diagnostic_error_calls"] += bool(error)
                if error:
                    error_kinds[error] += 1
            attributed_paths = direct_files | known_runs | edits
            for p in attributed_paths:
                turn_revisited.update(previous_failures[p])
                if p in write_paths:
                    turn_rewritten.update(previous_failures[p])
            if error and attributed_paths:
                metrics["error_calls_with_named_script"] += 1
                new_failures.append((attributed_paths, metrics["calls"]))
            # Only matched, non-error results establish new file provenance.
            if result is None or error:
                continue
            im_outputs = normalized(call.get("image_outputs", []), IMAGE)
            invalid_images.update(im_outputs)
            if is_direct or known_runs:
                new_images.update(im_outputs)
            invalid_scripts.update(write_paths - direct_files - edits)
            new_writes.update(direct_files | edits)
            new_runs.update(known_runs | (run_paths & direct_files))
        for paths, failed_id in new_failures:
            for p in paths:
                previous_failures[p].add(failed_id)
        first_revisit_writes.update(turn_rewritten - revisited)
        revisited.update(turn_revisited)
        rewritten.update(turn_rewritten)
        # Compare new runs before replacing the writer's segment. A prior file
        # may be edited and then run for the first time in a single Bash call.
        for p in new_runs:
            if recovery and p in last_run and last_run[p] != segment:
                cross_runs.add(p)
                metrics["cross_segment_runs"] += 1
            elif recovery and p not in last_run and p in script_paths and last_write.get(p) != segment:
                metrics["cross_segment_first_runs_of_prior_files"] += 1
            last_run[p] = segment
        for p in new_writes:
            if recovery and p in last_write and last_write[p] != segment:
                cross_writes.add(p)
                metrics["cross_segment_writes"] += 1
            last_write[p] = segment
        # Ambiguous overwrites by another call in the same batch invalidate provenance.
        script_paths.update(new_writes)
        script_paths.difference_update(invalid_scripts)
        for p in invalid_scripts:
            last_write.pop(p, None)
            last_run.pop(p, None)
            previous_failures.pop(p, None)
        diagnostic_images.difference_update(invalid_images)
        diagnostic_images.update(new_images)
        part = "pure" if n_diag and n_diag == len(calls) else "mixed" if n_diag else None
        if part:
            metrics["diagnostic_decisions"] += 1
            metrics[f"{part}_diagnostic_decisions"] += 1
        fields = decision.get("target_token_fields")
        if fields is not None:
            fields = Counter({k: fields[k] for k in (
                "reasoning", "body", "assistant_text_unsplit", "arguments") if k in fields})
            fields["total"] = sum(fields.values())
        elif num_tokens is not None:
            fields = count_target_tokens(decision, calls, num_tokens)
        if fields is not None:
            metrics["tokenized_decisions"] += 1
            tokens["all"].update(fields)
            if part:
                tokens[part].update(fields)
    metrics.update({
        "precompression_diagnostic_paths": len(exposed_paths),
        "precompression_executed_diagnostic_paths": len(exposed_executed),
        "unique_cross_segment_run_paths": len(cross_runs),
        "unique_cross_segment_write_paths": len(cross_writes),
        "failed_calls_later_revisited_same_path": len(revisited),
        "failed_calls_followed_by_write_same_path": len(rewritten),
        "failed_calls_first_revisit_included_write": len(first_revisit_writes),
    })
    return {**metrics, "diagnostic_error_kinds": dict(error_kinds),
            "token_counts": {k: dict(v) for k, v in tokens.items()}}
