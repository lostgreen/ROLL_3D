#!/bin/bash
# Compact status snapshot for the 9B ROLL campaign on KML dev machine.
# Prints one line of summary per poll; writes nothing to the remote host.
set -u

EXP=/m2v_intern/xuboshen/zgw/astra_scene_lab/experiments/scene_teacher_to_9b_20261102
HELPER=/Users/lostgreen/.codex/skills/kwai-kml/scripts/kml_direct_log.sh

CMD="cd $EXP/base_r2 && date -u +%H:%M:%S && python3 -c \"
import json
d=json.load(open('status.json'))
print('phase',d.get('phase'),'case',d.get('current_case'),'step',d.get('current_step'),'completed',d.get('completed'))
for r in d.get('results',[]):
    print(' rv',r['id'],r['status'],r['steps'],r.get('termination_reason'),round(r.get('elapsed_seconds',0)))
\" && ls -tr rollouts/*/checkpoints 2>/dev/null | tail -1"

exec "$HELPER" run "$CMD" --timeout 20
