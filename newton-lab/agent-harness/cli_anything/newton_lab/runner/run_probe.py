"""One-shot physical questions with a single number for an answer.

A probe is a scene run with a specific reading taken from it. They exist
separately from `scene` because the reading is the point: "where did it come
to rest" and "how high did it bounce" are questions a retention count cannot
answer, and both have an ideal value to compare against.
"""

import numpy as np

import run_scene


def _trace(sim, wp, newton, spec):
    """Run a one-body scene and return the body's z per frame.

    Everything comes through run_scene's own builders and sim.make_pipeline,
    so a probe and a scene measure the same engine configured the same way.
    """
    builder = sim.new_builder(newton, wp, gravity=float(spec["gravity"]))
    bodies, positions = run_scene._add_bodies(sim, wp, newton, builder, spec)
    floor = run_scene._add_floor(sim, wp, newton, builder, spec)

    vbd = spec["solver"].upper() == "VBD"
    model = sim.finalize(builder, has_cloth=False, vbd=vbd)
    stepper, solver_name, warnings, solver_info = run_scene._build_solver(
        sim, newton, model, spec, bodies, floor)

    pipeline = sim.make_pipeline(newton, model)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    dt = 1.0 / float(spec["fps"])
    zs, nonfinite_frame = [], None
    for frame in range(int(spec["frames"])):
        state_0, state_1 = stepper.step(
            pipeline, contacts, state_0, state_1, control,
            dt=dt, substeps=int(spec["substeps"]),
        )
        q = state_0.body_q.numpy()
        if not np.isfinite(q).all():
            nonfinite_frame = frame
            break
        zs.append(float(q[0, 2]))

    return {
        "z": zs,
        "start_z": float(positions[0][2]),
        "floor": floor,
        "solver": solver_name,
        "solver_build": solver_info,
        "nonfinite_frame": nonfinite_frame,
        "warnings": [w for w in warnings if w],
        "dt": dt,
    }


def _rest(sim, wp, newton, spec):
    """Where a dropped body settles, against where it should.

    The ideal is half the body's own size: a box or sphere of side/diameter s
    rests with its centre s/2 above the surface. The error is signed, so a
    body that SANK reads negative and one held above the floor reads positive.
    """
    trace = _trace(sim, wp, newton, spec)
    zs = trace["z"]
    size = float(spec["size"])
    ideal = size * 0.5

    if not zs:
        return {"probe": "rest", "settled": False,
                "reason": "no finite frames", **_common(trace, spec)}

    # The last tenth of the run, so a body still visibly moving is not read as
    # settled just because the run ended.
    tail = zs[max(len(zs) - max(len(zs) // 10, 3), 0):]
    final = zs[-1]
    drift = max(tail) - min(tail)

    return {
        "probe": "rest",
        "settled": drift < max(size * 0.02, 1e-4) and final > run_scene.LOST_BELOW,
        "resting_z": final,
        "ideal_z": ideal,
        "error": final - ideal,
        "error_ratio": (final - ideal) / ideal if ideal else None,
        "tail_drift": drift,
        "lowest_z": min(zs),
        "passed_through": final <= run_scene.LOST_BELOW,
        **_common(trace, spec),
    }


def _bounce(sim, wp, newton, spec):
    """How high a body came back up, against how high it should have.

    An elastic collision returns restitution^2 of the drop height, so that is
    the ideal. The control reaching the model and the solver READING it are
    different facts, and this probe is what tells them apart.

    Two routes reach a solver, and reporting only the first was wrong for a
    release. XPBD, SemiImplicit and Kamino read `shape_material_restitution`
    directly - that is sim.RESTITUTION_SOLVERS. MuJoCo references restitution
    nowhere in its whole package and bounces anyway, because the add-on
    converts the value into a contact solref dampratio after construction. A
    result that said `solver_reads_restitution: false` beside a real rebound
    was answering a narrower question than the one it looked like it answered,
    so `restitution_route` says which mechanism was used.
    """
    trace = _trace(sim, wp, newton, spec)
    zs = trace["z"]
    if not zs:
        return {"probe": "bounce", "reason": "no finite frames",
                **_common(trace, spec)}

    rest = float(spec["size"]) * 0.5
    lowest_index = int(np.argmin(zs))
    after = zs[lowest_index:]
    peak = max(after) if after else zs[-1]

    drop_height = trace["start_z"] - rest
    restitution = float(spec["restitution"])
    ideal_rebound = drop_height * restitution * restitution

    return {
        "probe": "bounce",
        "restitution_requested": restitution,
        "drop_height": drop_height,
        "lowest_z": min(zs),
        "lowest_frame": lowest_index,
        "peak_after_contact": peak,
        "rebound": max(peak - rest, 0.0),
        "ideal_rebound": ideal_rebound,
        "rebound_ratio": (
            (peak - rest) / ideal_rebound if ideal_rebound > 1e-9 else None
        ),
        "solver_reads_restitution": trace["solver"] in _RESTITUTION_SOLVERS(sim),
        "restitution_route": _restitution_route(sim, trace["solver"]),
        **_common(trace, spec),
    }


def _RESTITUTION_SOLVERS(sim):
    """Which solvers in this build were counted as reading restitution at all.

    sim.RESTITUTION_SOLVERS is the add-on's own list, derived by counting
    references in newton's solver packages. Read from there rather than
    restated, so a probe and a bake agree about what bounce means.
    """
    try:
        return set(sim.RESTITUTION_SOLVERS)
    except AttributeError:
        return set()


def _restitution_route(sim, solver):
    """How restitution reaches this solver: "field", "mujoco_solref", or None.

    Derived from the add-on rather than restated here, so the two cannot drift:
    the field route is sim.RESTITUTION_SOLVERS, and the solref route exists for
    SolverMuJoCo exactly when sim.apply_mujoco_restitution does. A sim.py
    without that function predates the conversion and MuJoCo really does ignore
    the value on it.
    """
    if solver in _RESTITUTION_SOLVERS(sim):
        return "field"
    if solver == "SolverMuJoCo" and hasattr(sim, "apply_mujoco_restitution"):
        return "mujoco_solref"
    return None


def _common(trace, spec):
    return {
        "solver": trace["solver"],
        "solver_build": trace["solver_build"],
        "floor": trace["floor"],
        "start_z": trace["start_z"],
        "frames": len(trace["z"]),
        "nonfinite_frame": trace["nonfinite_frame"],
        "substeps": int(spec["substeps"]),
        "fps": float(spec["fps"]),
        "shape": spec["shape"].upper(),
        "size": float(spec["size"]),
        "warnings": trace["warnings"],
        "z_trace": trace["z"] if spec.get("per_frame") else None,
    }


PROBES = {"rest": _rest, "bounce": _bounce}


def run(sim, wp, newton, request):
    name = request["probe"]
    if name not in PROBES:
        raise RuntimeError(
            f"unknown probe {name!r}; have {', '.join(sorted(PROBES))}")
    spec = dict(request["scene"])
    spec["bodies"] = 1
    return PROBES[name](sim, wp, newton, spec)
