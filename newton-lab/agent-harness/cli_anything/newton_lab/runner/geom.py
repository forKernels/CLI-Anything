"""Plain-array geometry for the parameterised test scenes.

Everything here returns (verts, tris) as numpy arrays and knows nothing about
newton. Winding matters and is not cosmetic: a mesh collider is a SURFACE, not
a solid, so a floor wound the wrong way swallows everything silently.
"""

import numpy as np


def grid(n, z, size=2.0, up=True):
    """An n x n triangulated square at height z, `size` metres across.

    The face normal points +Z when up is True. n=2 is exactly a Blender Plane,
    which is the floor most people build and the one VBD ignores entirely -
    sim.add_collider subdivides the collision copy for that reason, so a
    coarse grid handed to it does not stay coarse.
    """
    half = size * 0.5
    verts = np.array(
        [
            ((i / (n - 1) * 2 - 1) * half, (j / (n - 1) * 2 - 1) * half, z)
            for i in range(n)
            for j in range(n)
        ],
        dtype=np.float32,
    )
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j
            tris += [[a, c, b], [a, d, c]] if up else [[a, b, c], [a, c, d]]
    return verts, np.array(tris, dtype=np.int32)


def box(size):
    """A box of full extents `size` (a 3-tuple or a scalar), centred on its
    origin, outward-wound. Volume is exactly sx*sy*sz so density reads
    straight off body_mass."""
    if np.isscalar(size):
        sx = sy = sz = float(size)
    else:
        sx, sy, sz = (float(s) for s in size)
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = np.array(
        [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
         (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)],
        dtype=np.float32,
    )
    tris = np.array(
        [[0, 2, 1], [0, 3, 2],   # -Z
         [4, 5, 6], [4, 6, 7],   # +Z
         [0, 1, 5], [0, 5, 4],   # -Y
         [3, 7, 6], [3, 6, 2],   # +Y
         [0, 4, 7], [0, 7, 3],   # -X
         [1, 2, 6], [1, 6, 5]],  # +X
        dtype=np.int32,
    )
    return verts, tris


def cloth_grid(n, z, size=2.0):
    """A cloth sheet: same topology as grid(), returned separately because a
    sheet is simulated, not collided, and the winding argument does not apply
    to it the way it does to a floor."""
    return grid(n, z, size=size, up=True)


def layout(count, kind, spacing, size, base_z):
    """Where to put `count` bodies. Returns a list of (x, y, z).

    The three arrangements measure different things and are not
    interchangeable:

    * grid   - one sparse layer, every body hitting the floor independently.
               This is what the mesh-contact size floor was measured on.
    * column - bodies stacked directly above one another, arriving together.
               Settling all at once is one of the two things that reliably
               drives a scene non-finite.
    * spread - a wider scatter at one height, for contact-count pressure
               without stacking.
    """
    if kind == "column":
        step = max(spacing, size * 1.001)
        return [(0.0, 0.0, base_z + i * step) for i in range(count)]

    step = spacing if spacing else size * 2.0
    side = int(np.ceil(np.sqrt(count)))
    if kind == "spread":
        step = step * 3.0
        side = int(np.ceil(np.sqrt(count)))
    offset = (side - 1) * step * 0.5
    out = []
    for i in range(count):
        row, col = divmod(i, side)
        out.append((col * step - offset, row * step - offset, base_z))
    return out
