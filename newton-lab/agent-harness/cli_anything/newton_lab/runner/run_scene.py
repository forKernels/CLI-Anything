"""Build a parameterised rigid-body scene, step it, and report what happened.

The scene is deliberately the shape of the failures this engine actually
produces: N bodies of a chosen size dropped onto a floor of a chosen KIND.
Floor kind is the parameter that matters most and the one nobody varies by
hand, because the difference does not look like a floor difference on screen -
bodies simply sink or vanish.

Measured previously on this build: 200 bricks at 45 mm on a mesh floor lost
23 of 200 at 16 substeps and went non-finite at 8, while the analytic ground
plane held 200/200 in the same scene at the same substeps. A harness that
only offers one floor cannot see that.
"""

import math
import sys
import time

import numpy as np

from geom import box, grid, layout

# A body this far below the floor has not "sunk", it has left. Half a metre is
# clear of any resting penetration seen on this engine (worst measured: 1.3 mm
# on a tagged plane, 100 mm under marginal contact) and well above the noise.
LOST_BELOW = -0.5

ROUND_SHAPES = ("CAPSULE", "CYLINDER")
MESH_SHAPES = ("MESH", "HULL")


def _add_floor(sim, wp, newton, builder, spec):
    """Whichever kind of floor was asked for. Returns a dict describing it.

    The five kinds are not five spellings of the same thing:

    * ground - newton's analytic half-space. Exact, infinite, and the only
               one measured to hold a pile without loss.
    * plane  - a FINITE analytic plane. Same analytic contact, but placeable,
               so a scene can have one per storey.
    * mesh   - an exact triangle surface. The default a Blender COLLIDER gets,
               the only one that can carry an arbitrary shape, and the one
               that loses bodies under load and below the size floor. Flat by
               default; --floor-thickness makes it a closed box mesh, which is
               a different collider in the one way that decides the outcome -
               MuJoCo refuses to generate contacts for a PLANAR mesh and a
               solid one it accepts.
    * box    - a genuine solid slab, top face at z=0. Included because "a mesh
               is a surface, a primitive is a solid" is the obvious
               explanation for the mesh floor's failure and it is WRONG: a
               solid box diverges much like the mesh does. The distinguishing
               factor is plane-vs-box, not primitive-vs-mesh.
    * none   - nothing. For measuring free fall, and for confirming that a
               retention number is really about the floor.
    """
    kind = spec["floor"]
    size = float(spec["floor_size"])
    friction = float(spec["friction"])

    if kind == "none":
        return {"kind": "none"}

    if kind == "ground":
        sim.add_ground(builder, wp, newton, vbd=False, friction=friction)
        return {"kind": "ground", "call": "sim.add_ground(vbd=False)",
                "analytic": True, "finite": False}

    if kind == "plane":
        sim.add_plane_collider(
            builder, wp, newton,
            position=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0),
            width=size, length=size, friction=friction,
        )
        return {"kind": "plane", "call": "sim.add_plane_collider",
                "analytic": True, "finite": True, "size": size}

    if kind == "box":
        # Top face at z=0 so every floor kind presents its surface at the same
        # height and the resting numbers are comparable.
        thickness = max(size * 0.05, 0.05)
        sim.add_box_collider(
            builder, wp, newton,
            position=(0.0, 0.0, -thickness * 0.5),
            rotation=(0.0, 0.0, 0.0, 1.0),
            half_extents=(size * 0.5, size * 0.5, thickness * 0.5),
            friction=friction,
        )
        return {"kind": "box", "call": "sim.add_box_collider",
                "analytic": True, "finite": True, "size": size,
                "thickness": thickness}

    # A mesh floor, flat or solid. THICKNESS is the whole difference between
    # the configuration that loses 16 mm props and the one that holds them,
    # and until this option existed the harness could build only the first -
    # while its own warning told the user to build the second. `box` is not
    # that configuration: it is an analytic primitive through
    # sim.add_box_collider, so it answers "is a solid better" and not "is a
    # solid MESH better", which is the question a Solidify modifier asks.
    thickness = float(spec["floor_thickness"])
    if thickness > 0.0:
        # Top face at z=0, matching every other floor kind, so resting heights
        # stay comparable across a sweep. geom.box is outward-wound already; a
        # floor wound the wrong way swallows everything silently.
        verts, tris = box((size, size, thickness))
        verts = verts.copy()
        verts[:, 2] -= thickness * 0.5
    else:
        verts, tris = grid(int(spec["floor_segments"]), 0.0, size=size, up=True)
    sim.add_collider(builder, wp, newton, verts, tris, friction=friction)

    # Whether MuJoCo would call this mesh planar decides which contact
    # generator the WHOLE scene uses, and with it the mesh-contact size floor.
    # tags.mesh_is_planar is newton's own test mirrored, so asking it here is
    # the same question a bake asks - not a guess about a flat floor. A closed
    # box is not planar, which is exactly why thickness changes the answer.
    tags = sys.modules.get("nl.tags")
    planar = bool(tags.mesh_is_planar(verts)) if tags else True

    return {"kind": "mesh", "call": "sim.add_collider", "analytic": False,
            "finite": True, "size": size,
            "thickness": thickness,
            "solid": thickness > 0.0,
            "triangles_before_subdivision": int(len(tris)),
            "planar": planar,
            "note": "sim.add_collider subdivides the collision copy; VBD "
                    "ignores a floor of very few very large triangles"}


def _add_bodies(sim, wp, newton, builder, spec):
    """The dynamic props. Returns (body ids, their placements)."""
    shape = spec["shape"].upper()
    size = float(spec["size"])
    drop = float(spec["drop"])

    # Every body is dropped from `drop` above its own resting height, so the
    # impact speed is the same whatever shape was chosen and a size sweep is
    # not secretly also a drop-height sweep.
    rest = size * 0.5
    positions = layout(int(spec["bodies"]), spec["layout"],
                       float(spec["spacing"]), size, rest + drop)

    verts = tris = None
    if shape in MESH_SHAPES:
        verts, tris = box(size)

    mesh_cache = {} if shape in MESH_SHAPES else None
    bodies = []
    for x, y, z in positions:
        bodies.append(sim.add_prop(
            builder, wp, newton,
            xform=wp.transform((float(x), float(y), float(z)),
                               wp.quat_identity()),
            shape=shape, dims=(size, size, size), verts=verts, tris=tris,
            density=float(spec["density"]), friction=float(spec["friction"]),
            restitution=float(spec["restitution"]),
            mesh_cache=mesh_cache,
        ))
    return bodies, positions


def _mujoco_extras(sim, model, njmax, nconmax):
    """The keywords sim.select_solver builds for MuJoCo, with the two buffer
    sizes overridden.

    This duplicates select_solver rather than calling it because the two
    values are computed INSIDE it from contact_capacity and there is no hook.
    The duplication is deliberate and narrow: everything except njmax and
    nconmax is taken from sim's own constants, and the result is reported
    verbatim in the JSON so nothing here is taken on trust.

    Why it is worth having at all: mujoco_warp reports an undersized
    constraint buffer at RUNTIME, from a warp kernel printf - "nefc overflow -
    please increase njmax to N" - and then produces a non-finite state. That
    reads as a solver failure and is a buffer. The only way to tell them apart
    is to run the same scene at two buffer sizes.
    """
    capacity = sim.contact_capacity(model)
    extra = dict(sim.MUJOCO_STACKING)
    extra["use_mujoco_contacts"] = False
    extra["solver"] = "newton"
    extra["ls_iterations"] = 50
    extra["nconmax"] = int(nconmax) if nconmax is not None else capacity
    extra["njmax"] = int(njmax) if njmax is not None else capacity * 2
    return extra, capacity


# mujoco_warp's Data carries the constraint and contact allocations under
# these names. nconmax is NOT one of them: the per-world request is turned
# into naconmax, an all-worlds total, so asking the live object for "nconmax"
# gets nothing and reads as if the setting never arrived.
BUFFER_FIELDS = ("njmax", "njmax_pad", "njmax_nnz", "naconmax", "naccdmax",
                 "nvmax", "nworld")


def _effective_buffers(solver):
    """The constraint and contact allocations as MuJoCo actually made them.

    The requested number and the live number are different facts and only the
    live one explains a run. Newton raises a too-small value to the initial
    nefc/ncon and warns; mujoco_warp then sizes again in put_data, rounding to
    its own valid sizes. Neither step is visible from the call site.
    """
    data = getattr(solver, "mjw_data", None)
    if data is None:
        return {"available": False,
                "reason": "solver has no mjw_data (not a MuJoCo solver, or "
                          "construction did not reach put_data)"}
    out = {"available": True}
    for name in BUFFER_FIELDS:
        value = getattr(data, name, None)
        if value is None:
            continue
        try:
            out[name] = int(value)
        except (TypeError, ValueError):
            out[name] = str(value)
    return out


def _overflow(solver):
    """Which MuJoCo buffers overflowed during the run, decoded from the flags.

    This is the machine-readable half of "nefc overflow - please increase
    njmax to N". That message is a warp device printf: it comes out of a
    kernel onto the process's real stdout, cannot be caught by any redirect
    inside Python, and is easy to lose. mujoco_warp also records the same
    event as a bitmask per world, which survives.

    It matters because an overflowed buffer does not raise. The run continues
    with constraints or contacts silently dropped, and the result looks like a
    solver that cannot hold a stack.
    """
    data = getattr(solver, "mjw_data", None)
    flags = getattr(data, "overflow", None) if data is not None else None
    if flags is None:
        return {"available": False}

    try:
        values = [int(v) for v in flags.numpy().ravel()]
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        from mujoco_warp._src.types import OverflowType
        names = [(bit.name, int(bit.value)) for bit in OverflowType]
    except Exception:
        names = []

    combined = 0
    for value in values:
        combined |= value
    return {
        "available": True,
        "any": bool(combined),
        "raw": combined,
        "per_world": values[:8],
        "kinds": [name for name, value in names if combined & value],
    }


def _planar_colliders(spec, floor):
    """The collider names sim.make_stepper must be told are flat.

    This one list decides which contact generator the whole scene uses, and
    with it the mesh-contact size floor: MuJoCo's own generator handles small
    props far better than newton's pipeline, but it compiles mesh geoms
    through a convex-hull path that REFUSES a planar vertex cloud and raises
    rather than degrading. So one flat collider anywhere forces the whole
    scene onto newton's contacts.

    `auto` asks the geometry, which is what a bake does. The two forced modes
    exist because this is the live question and a forced A/B is the only way
    to answer it: `mujoco` claims nothing is flat, `newton` claims something
    is, and neither touches the geometry.
    """
    mode = spec.get("contacts", "auto")
    if mode == "mujoco":
        return ()
    if mode == "newton":
        return ("forced-by-cli",)
    return ("floor",) if floor.get("planar") else ()


def _contact_mode(sim, planar):
    """Which contact generator this scene gets, and what sim.py says about it.

    Asked of sim.mujoco_contact_mode directly rather than read off the
    stepper's warnings, because make_stepper does not always hand that warning
    back: on the single-solver path - every rigid-only and every cloth-only
    scene - it builds the note into a local list and then returns only the
    warnings select_solver produced, so the note is discarded. Measured
    2026-08-26 against sim.py at 11:50: a 12-body MUJOCO scene on a flat mesh
    floor reported no warnings while losing every body.

    Calling the function itself is read-only and cannot disagree with what the
    solver was configured with, since the same value is what was passed in.
    """
    mode = getattr(sim, "mujoco_contact_mode", None)
    if mode is None:
        return {"available": False,
                "reason": "this sim.py has no mujoco_contact_mode; the "
                          "contact generator is not selectable in it"}
    use_mujoco, note = mode(planar)
    return {
        "available": True,
        "use_mujoco_contacts": bool(use_mujoco),
        "generator": "mujoco" if use_mujoco else "newton",
        "planar_colliders": list(planar),
        "note": note,
    }


def _build_solver(sim, newton, model, spec, bodies, floor):
    """Whatever advances this scene. Returns (stepper, name, warnings, info).

    Two paths, and which one ran is stated in the result. Without an override
    the scene goes through sim.make_stepper exactly as a bake does, which is
    the only way a measurement here means anything about a bake. With one, the
    MuJoCo solver is constructed here so the buffer sizes can be varied.
    """
    choice = spec["solver"].upper()
    njmax, nconmax = spec.get("njmax"), spec.get("nconmax")
    override = njmax is not None or nconmax is not None
    planar = _planar_colliders(spec, floor)

    resolved = "MUJOCO" if choice == "AUTO" else choice
    if override and resolved != "MUJOCO":
        return (*_via_make_stepper(sim, newton, model, spec, bodies, planar),
                {"path": "sim.make_stepper",
                 "planar_colliders": list(planar),
                 "override_ignored": True,
                 "override_ignored_reason":
                     f"--njmax/--nconmax apply to SolverMuJoCo; this scene "
                     f"resolved to {resolved}"})

    if not override:
        stepper, name, warns = _via_make_stepper(
            sim, newton, model, spec, bodies, planar)
        return stepper, name, warns, {"path": "sim.make_stepper",
                                      "planar_colliders": list(planar),
                                      "override_ignored": False}

    extra, capacity = _mujoco_extras(sim, model, njmax, nconmax)
    extra["use_mujoco_contacts"] = not planar
    cls = getattr(newton.solvers, "SolverMuJoCo", None)
    if cls is None:
        raise RuntimeError("SolverMuJoCo is not in this newton build")
    solver = sim.call_flexible(cls, model, **extra)
    # Same dt as the make_stepper path, and for the same reason - see
    # _substep_dt. This path exists only to vary the buffer sizes, so it must
    # not also vary the contact stability underneath them.
    note = sim.call_flexible(
        sim.apply_mujoco_restitution, solver, model,
        dt=_substep_dt(sim, spec),
    )
    stepper = sim.Stepper(model, rigid=solver, name="SolverMuJoCo")
    return (
        stepper, "SolverMuJoCo", [note] if note else [],
        {"path": "cli-override",
         "override_ignored": False,
         "planar_colliders": list(planar),
         "kwargs": {k: _plain(v) for k, v in extra.items()},
         "sim_contact_capacity": int(capacity)},
    )


def _substep_dt(sim, spec):
    """Seconds in one solver substep, as sim.py computes it.

    NOT optional, and omitting it is not a smaller version of passing it.
    `apply_mujoco_restitution` writes the contact dampratio unconditionally but
    scales the solref TIMECONST only when it is given a dt - and the timeconst
    is the half that keeps the contact from gaining energy. Omit it and bounce
    is switched on with its stability term left at MuJoCo's default, which is a
    configuration no bake ever runs.

    Measured, sphere r=0.2 at restitution 0.7, elastic ideal 0.392 m of rebound:

        substeps        dt passed        dt omitted
               2            0.324           185.311
               4            0.371             0.000
               8            0.383            23.527
              16            0.374             0.262
              32            0.379             0.352

    The right-hand column is this harness reporting a 20x-ideal rebound as the
    add-on's behaviour, on a build whose own gate sweeps 2..32 and passes.
    """
    fps, substeps = float(spec["fps"]), int(spec["substeps"])
    # sim.substep_dt is the add-on's single authority for this number, so ask
    # it rather than restate it. The fallback is the same arithmetic, for a
    # sim.py old enough not to have named it yet - which is a build that also
    # has no dt keyword to receive it, so nothing is lost by not saying so.
    fn = getattr(sim, "substep_dt", None)
    if fn is None:
        return 1.0 / (max(fps, 1.0) * max(substeps, 1))
    return fn(fps, substeps)


def _via_make_stepper(sim, newton, model, spec, bodies, planar):
    # Through call_flexible so an older sim.py without planar_colliders drops
    # the keyword and SAYS SO in dropped_keywords, rather than raising a
    # TypeError that names nothing useful. The keyword arrived in sim.py on
    # 2026-08-26; a result carrying that drop was measured against a build
    # that could not make this decision at all.
    #
    # dt rides the same route for the same reason: a sim.py without it predates
    # the stable-bounce fix, and a dropped dt in the result is exactly the
    # signal that the numbers below it are the unstable kind.
    return sim.call_flexible(
        sim.make_stepper,
        newton, spec["solver"].upper(), model,
        has_cloth=False, has_rigid=bool(bodies),
        iterations=int(spec["iterations"]),
        rigid_bodies=tuple(bodies),
        planar_colliders=tuple(planar),
        dt=_substep_dt(sim, spec),
    )


def _plain(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return repr(value)


def _solver_object(stepper):
    """The single solver inside a Stepper, when there is one."""
    return stepper.rigid if stepper.rigid is not None else stepper.cloth


def run(sim, wp, newton, request):
    spec = request["scene"]
    started = time.perf_counter()

    builder = sim.new_builder(newton, wp, gravity=float(spec["gravity"]))
    bodies, positions = _add_bodies(sim, wp, newton, builder, spec)
    floor = _add_floor(sim, wp, newton, builder, spec)

    vbd = spec["solver"].upper() == "VBD"
    model = sim.finalize(builder, has_cloth=False, vbd=vbd)
    build_seconds = time.perf_counter() - started

    stepper, solver_name, warnings, solver_info = _build_solver(
        sim, newton, model, spec, bodies, floor)
    contact_mode = _contact_mode(sim, _planar_colliders(spec, floor))

    # Always through make_pipeline. CollisionPipeline declares NO constant
    # default for rigid_contact_max - it is None, and newton estimates one per
    # model, which for a single box on a ground plane comes out at 1000. The
    # add-on sizes it to max(16384, bodies * 512) instead. An overflowed
    # buffer does not raise; it warns and drops contacts, so a pipeline built
    # any other way measures a different engine than a bake does.
    pipeline = sim.make_pipeline(newton, model)
    contacts = pipeline.contacts()

    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    frames = int(spec["frames"])
    dt = 1.0 / float(spec["fps"])
    substeps = int(spec["substeps"])

    lowest_ever = math.inf
    nonfinite_frame = None
    peak_contacts = 0
    per_frame = []

    stepping_started = time.perf_counter()
    for frame in range(frames):
        state_0, state_1 = stepper.step(
            pipeline, contacts, state_0, state_1, control,
            dt=dt, substeps=substeps,
        )

        q = state_0.body_q.numpy()
        finite = bool(np.isfinite(q).all())
        if not finite and nonfinite_frame is None:
            nonfinite_frame = frame
        if finite and len(q):
            z = q[:, 2]
            lowest_ever = min(lowest_ever, float(z.min()))
            if spec["per_frame"]:
                per_frame.append({
                    "frame": frame,
                    "min_z": float(z.min()),
                    "mean_z": float(z.mean()),
                    "max_z": float(z.max()),
                })

        count = _contact_count(contacts)
        if count is not None:
            peak_contacts = max(peak_contacts, count)

        if nonfinite_frame is not None and not spec["continue_after_nonfinite"]:
            break

    step_seconds = time.perf_counter() - stepping_started

    q = state_0.body_q.numpy()
    finite_mask = np.isfinite(q).all(axis=1) if len(q) else np.zeros(0, bool)
    final_z = q[:, 2] if len(q) else np.zeros(0)

    retained = [
        i for i in range(len(bodies))
        if finite_mask[i] and final_z[i] > LOST_BELOW
    ]
    lost = [i for i in range(len(bodies)) if i not in set(retained)]

    result = {
        "scene": {
            "bodies": len(bodies),
            "shape": spec["shape"].upper(),
            "size": float(spec["size"]),
            "layout": spec["layout"],
            "drop": float(spec["drop"]),
            "density": float(spec["density"]),
            "friction": float(spec["friction"]),
            "restitution": float(spec["restitution"]),
            "gravity": float(spec["gravity"]),
            "floor": floor,
            "contacts_mode": spec.get("contacts", "auto"),
            "start_z": [round(float(p[2]), 6) for p in positions[:8]],
        },
        "run": {
            "solver": solver_name,
            "solver_build": solver_info,
            "frames_requested": frames,
            "frames_stepped": frame + 1 if frames else 0,
            "fps": float(spec["fps"]),
            "substeps": substeps,
            "iterations": int(spec["iterations"]),
            "device": str(wp.get_preferred_device()),
            "contacts": contact_mode,
        },
        "buffers": {
            "rigid_contact_max": int(sim.contact_capacity(model)),
            "peak_contacts": peak_contacts if peak_contacts else None,
            "mujoco": _effective_buffers(_solver_object(stepper)),
            # Read AFTER stepping: the flags are set by the kernels, so at
            # construction they are always clean and always uninformative.
            "mujoco_overflow": _overflow(_solver_object(stepper)),
        },
        "result": {
            "retained": len(retained),
            "lost": len(lost),
            "retention": (len(retained) / len(bodies)) if bodies else None,
            "lost_bodies": lost[:32],
            "lowest_z_final": float(final_z.min()) if len(final_z) and
            finite_mask.any() else None,
            "highest_z_final": float(final_z.max()) if len(final_z) and
            finite_mask.any() else None,
            "mean_z_final": float(final_z[finite_mask].mean())
            if finite_mask.any() else None,
            "lowest_z_ever": None if lowest_ever is math.inf else lowest_ever,
            "nonfinite_frame": nonfinite_frame,
            "finite": nonfinite_frame is None,
        },
        "timing": {
            "build_seconds": round(build_seconds, 4),
            "step_seconds": round(step_seconds, 4),
            "seconds_per_frame": round(step_seconds / max(frame + 1, 1), 5),
        },
        "warnings": [w for w in warnings if w],
    }
    if spec["per_frame"]:
        result["per_frame"] = per_frame
    return result


def _contact_count(contacts):
    """How many rigid contacts were generated, when the build exposes it.

    Reported because a retention number and a contact count answer different
    questions: bodies passing through a floor with the buffer nowhere near
    full is a contact that was never GENERATED, which is a different bug from
    a contact that was generated and dropped.
    """
    for name in ("rigid_contact_count", "contact_count"):
        value = getattr(contacts, name, None)
        if value is None:
            continue
        try:
            return int(value.numpy()[0])
        except Exception:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
    return None
