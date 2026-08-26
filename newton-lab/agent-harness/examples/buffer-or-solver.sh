#!/usr/bin/env bash
# "The solver went non-finite." Did it? Or did a buffer overflow?
#
# An overflowed MuJoCo constraint buffer does not raise. mujoco_warp prints
# "nefc overflow - please increase njmax to N" from inside a warp kernel and
# carries on with constraints dropped, which reads as a solver that cannot
# hold the scene. The two are indistinguishable from one run.
#
# So run the same scene twice at different buffer sizes and compare.
set -euo pipefail

BODIES=${BODIES:-48}
FRAMES=${FRAMES:-24}

echo "== default buffers: sim.py sizes them from contact_capacity =="
newton-cli --json scene --bodies "$BODIES" --layout column --floor ground \
    --frames "$FRAMES" \
  | python -c "
import json,sys
d = json.load(sys.stdin)
b = d['buffers']
print(f\"  retention {d['result']['retention']}  nonfinite {d['result']['nonfinite_frame']}\")
print(f\"  rigid_contact_max {b['rigid_contact_max']}  njmax {b['mujoco'].get('njmax')}  naconmax {b['mujoco'].get('naconmax')}\")
print(f\"  overflow {b['mujoco_overflow']['kinds']}\")
"
echo

echo "== starved buffers: the same scene, njmax and nconmax at 64 =="
newton-cli --json scene --bodies "$BODIES" --layout column --floor ground \
    --frames "$FRAMES" --njmax 64 --nconmax 64 \
  | python -c "
import json,sys
d = json.load(sys.stdin)
b = d['buffers']
print(f\"  retention {d['result']['retention']}  nonfinite {d['result']['nonfinite_frame']}\")
print(f\"  njmax {b['mujoco'].get('njmax')}  naconmax {b['mujoco'].get('naconmax')}\")
print(f\"  overflow {b['mujoco_overflow']['kinds']}\")
for n in (d.get('engine_notes') or [])[:6]:
    print('  engine:', n if isinstance(n, str) else f\"{n['line']} (x{n['count']})\")
"
echo
echo "If the two differ, it was a buffer. If they agree, it was the scene:"
echo "bodies far lighter than what strikes them, or a stack assembled with"
echo "gaps so everything collides in the same few frames."
