"""The scene specification: defaults, validation, and the sweep expander.

Pure Python. No newton, no warp, no Blender - which is what makes it unit
testable in an ordinary interpreter, the same split sim.py itself follows.
"""

import copy

FLOORS = ("ground", "plane", "mesh", "box", "none")
SHAPES = ("BOX", "SPHERE", "CAPSULE", "CYLINDER", "MESH", "HULL", "ELLIPSOID")
LAYOUTS = ("grid", "column", "spread")
CONTACTS = ("auto", "mujoco", "newton")
SOLVERS = ("AUTO", "VBD", "MUJOCO", "XPBD", "STYLE3D")

DEFAULTS = {
    "bodies": 1,
    "shape": "BOX",
    "size": 0.1,
    "layout": "grid",
    "spacing": 0.0,          # 0 means "twice the body size"
    "drop": 0.25,
    "density": 1000.0,
    "friction": 0.5,
    "restitution": 0.0,
    "gravity": -9.81,
    "floor": "ground",
    "floor_size": 20.0,
    "floor_segments": 8,
    # Metres of thickness given to a `mesh` floor. 0 is a flat grid, which is
    # what a Blender Plane is and what this harness built exclusively until
    # now - and it is the WRONG default for measuring small props, because a
    # flat mesh collider is refused by MuJoCo's contact generator and drops the
    # whole scene onto newton's pipeline, which has a size floor. Above zero
    # the floor becomes a closed box mesh, which is the configuration Newton
    # Lab 0.31.0's fix is about and the one it tells buyers to build.
    #
    # Kept at 0 anyway: the flat floor is the shape people actually model, so
    # it stays the default and the thickness is the thing swept.
    "floor_thickness": 0.0,
    "solver": "MUJOCO",
    "contacts": "auto",
    "frames": 48,
    "fps": 24.0,
    "substeps": 8,
    "iterations": 0,
    "njmax": None,
    "nconmax": None,
    "per_frame": False,
    "continue_after_nonfinite": False,
}


class SpecError(ValueError):
    """A scene that cannot be built, named plainly enough to fix."""


def build(**overrides):
    """A validated scene spec. Unknown keys raise rather than being ignored.

    Ignoring an unknown key is the same failure mode as a dropped newton
    keyword: the command succeeds, the setting never arrives, and the number
    that comes back looks like an answer.
    """
    spec = dict(DEFAULTS)
    unknown = sorted(set(overrides) - set(DEFAULTS))
    if unknown:
        raise SpecError(
            f"unknown scene setting(s): {', '.join(unknown)}. "
            f"Known: {', '.join(sorted(DEFAULTS))}"
        )
    spec.update({k: v for k, v in overrides.items() if v is not None})
    return validate(spec)


def validate(spec):
    spec = dict(spec)
    spec["shape"] = str(spec["shape"]).upper()
    spec["solver"] = str(spec["solver"]).upper()
    spec["floor"] = str(spec["floor"]).lower()
    spec["layout"] = str(spec["layout"]).lower()
    spec["contacts"] = str(spec["contacts"]).lower()

    for field, allowed in (("floor", FLOORS), ("shape", SHAPES),
                           ("layout", LAYOUTS), ("solver", SOLVERS),
                           ("contacts", CONTACTS)):
        if spec[field] not in allowed:
            raise SpecError(
                f"{field}={spec[field]!r} is not one of {', '.join(allowed)}")

    if int(spec["bodies"]) < 1:
        raise SpecError("bodies must be at least 1")
    if float(spec["size"]) <= 0:
        raise SpecError("size must be positive")
    if int(spec["frames"]) < 1:
        raise SpecError("frames must be at least 1")
    if int(spec["substeps"]) < 1:
        raise SpecError("substeps must be at least 1")
    if float(spec["fps"]) <= 0:
        raise SpecError("fps must be positive")
    if not 0.0 <= float(spec["restitution"]) <= 1.0:
        raise SpecError("restitution must be between 0 and 1")
    if float(spec["floor_thickness"]) < 0:
        raise SpecError("floor_thickness cannot be negative")
    if float(spec["floor_thickness"]) > 0 and spec["floor"] != "mesh":
        # Refused rather than ignored. `box` is already a solid and `ground`
        # and `plane` are analytic half-spaces with no thickness to give, so a
        # thickness on any of them is a request the run cannot honour - and a
        # silently ignored floor setting is exactly the class of failure this
        # harness exists to catch in newton.
        raise SpecError(
            f"floor_thickness applies to floor=mesh; floor={spec['floor']!r} "
            f"is analytic and has no thickness. Use floor=box for a solid "
            f"primitive, or floor=mesh with a thickness for a solid MESH."
        )

    # VBD is the only solver that sees cloth, and this harness builds no
    # cloth, so a VBD scene here is rigid-only on purpose - it is how the
    # measured VBD size floor (40 mm, against MuJoCo's 18) gets re-measured.
    return spec


def sweep(spec, field, values):
    """The same spec repeated with one field varied. Returns a list of specs.

    A single run answers almost nothing on this engine. "Bodies fell through
    the floor" has four distinct causes that look identical on screen -
    tunnelling, a spatial gap, marginal contact, and the mesh-contact size
    floor - and they are told apart by which parameter changes the outcome.
    Varying substeps rules out the first; varying size rules out the fourth.
    """
    if field not in DEFAULTS:
        raise SpecError(f"cannot sweep unknown field {field!r}")
    out = []
    for value in values:
        variant = copy.deepcopy(spec)
        variant[field] = value
        out.append(validate(variant))
    return out


def summarise(result):
    """One line per scene result, for the human-readable path."""
    r = result["result"]
    run = result["run"]
    floor = result["scene"]["floor"]["kind"]
    lowest = r["lowest_z_final"]
    verdict = (
        f"nonfinite@{r['nonfinite_frame']}" if r["nonfinite_frame"] is not None
        else f"{r['retained']}/{r['retained'] + r['lost']} held"
    )
    return (
        f"{run['solver']:<16} floor={floor:<7} substeps={run['substeps']:<3} "
        f"{verdict:<20} lowest_z="
        f"{'n/a' if lowest is None else format(lowest, '+.4f')} "
        f"({result['timing']['step_seconds']:.2f}s)"
    )
