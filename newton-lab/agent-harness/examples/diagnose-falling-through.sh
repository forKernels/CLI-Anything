#!/usr/bin/env bash
# "My props fall through the floor."
#
# The most common complaint on this engine, and it has four distinct causes
# that look identical on screen. Guessing between them has wasted more time on
# this project than any other class of mistake.
#
# Each cause is ruled out by a DIFFERENT parameter, so the method is three
# sweeps, in this order. Do not skip to the third: knowing that the ground
# plane works is not the same as knowing why the mesh floor does not.
set -euo pipefail

BODIES=${BODIES:-12}
SIZE=${SIZE:-0.016}
FRAMES=${FRAMES:-36}

echo "== 1. Is it tunnelling? =="
echo "   Tunnelling is travelling further in one substep than the contact"
echo "   radius. Substeps cure it and cure nothing else, so if 8 / 16 / 32"
echo "   are identical the answer is no."
newton-cli scene --bodies "$BODIES" --size "$SIZE" --floor mesh \
    --frames "$FRAMES" --sweep substeps --values 8,16,32
echo

echo "== 2. Is it the contact size floor? =="
echo "   Below a threshold a prop passes a mesh collider at any speed and any"
echo "   substep count. Nothing helps but scale. Look for the step change."
newton-cli scene --bodies "$BODIES" --floor mesh --frames "$FRAMES" \
    --sweep size --values 0.010,0.016,0.018,0.026
echo

echo "== 3. Is it the collider itself? =="
echo "   The same bodies on four floors. A mesh collider is a SURFACE and a"
echo "   flat one forces the whole scene onto newton's contact pipeline; the"
echo "   analytic ground is a half-space and a box is a genuine solid."
newton-cli scene --bodies "$BODIES" --size "$SIZE" --frames "$FRAMES" \
    --sweep floor --values mesh,box,plane,ground
echo

echo "== 4. What did the engine say about it? =="
newton-cli --json scene --bodies "$BODIES" --size "$SIZE" --floor mesh \
    --frames "$FRAMES" \
  | python -c "import json,sys; d=json.load(sys.stdin); print(json.dumps(d['run']['contacts'], indent=2))"
