#!/usr/bin/env bash
# What does the installed build actually accept?
#
# Never guess a newton keyword. call_flexible DROPS one a build does not
# accept, so a wrong name produces a working call that silently ignores the
# setting - which is how every prop used newton's default density for a
# whole release.
set -euo pipefail

echo "== can this CLI reach the engine? =="
newton-cli --json info check | python -c "
import json,sys
d = json.load(sys.stdin)
print(' ok:', d['ok'])
for k, v in d['settings'].items():
    print(f'  {k}: {v}')
for p in d['problems']:
    print('  PROBLEM', p['setting'], '-', p['problem'].splitlines()[0])
"
echo

echo "== what is installed =="
newton-cli --json info versions | python -c "
import json,sys
v = json.load(sys.stdin)['versions']
print(f\"  newton {v['newton']} (bundled: {v['is_bundled']}) from {v['newton_path']}\")
print(f\"  warp {v['warp']}  mujoco {v['mujoco']}  mujoco_warp {v['mujoco_warp']}\")
"
echo

echo "== which solvers construct =="
newton-cli --json info solvers | python -c "
import json,sys
for s in json.load(sys.stdin)['solvers']:
    mark = 'ok  ' if s['constructs'] else 'FAIL'
    print(f\"  {mark} {s['name']:<22} (model: {s['model']}) {s['error'] or ''}\")
"
echo

echo "== where the shape material settings live =="
for target in ModelBuilder.add_shape_box ModelBuilder.ShapeConfig; do
  newton-cli --json signature "$target" --accepts density,mu,restitution \
    | python -c "
import json,sys
r = json.load(sys.stdin)['results'][0]
print(f\"  {r['target']}\")
print(f\"    would be dropped: {r['would_be_dropped'] or 'nothing'}\")
"
done
echo

echo "== does SolverMuJoCo take the buffer keywords on this build? =="
newton-cli --json signature solvers.SolverMuJoCo --accepts njmax,nconmax \
  | python -c "
import json,sys
r = json.load(sys.stdin)['results'][0]
print(f\"  accepts: {r['accepts']}\")
print(f\"  {r['parameter_count']} parameters, required: {r['required']}\")
"
