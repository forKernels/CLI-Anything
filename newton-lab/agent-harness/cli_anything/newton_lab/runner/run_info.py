"""What the installed engine is and what it can do.

Every answer here is read off the running build, never off a table kept in
this file. The whole reason this harness exists is that newton's surface
shifts between versions and a written-down answer goes stale silently.
"""

import os


def _solver_names(newton):
    return sorted(n for n in dir(newton.solvers) if n.startswith("Solver"))

def _rigid_model(sim, wp, newton, *, vbd=False):
    """One box body on a ground plane - the smallest model most solvers accept.

    Deliberately rigid-only and particle-free: Kamino validates the MODEL and
    refuses particles, springs and tet elements outright, so a model with
    cloth in it is no use for asking which solvers construct.

    vbd=True colours the builder. SolverVBD raises on any model containing
    rigid bodies that was not coloured before finalize, which is a fact about
    the MODEL rather than about the build - reporting it as "does not
    construct" would name the wrong culprit.
    """
    builder = sim.new_builder(newton, wp, gravity=-9.81)
    sim.add_prop(
        builder, wp, newton,
        xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()),
        shape="BOX", dims=(0.2, 0.2, 0.2), verts=None, tris=None,
        density=500.0, friction=0.5, restitution=0.0,
    )
    sim.add_ground(builder, wp, newton, vbd=False)
    return sim.finalize(builder, has_cloth=False, vbd=vbd)

def _cloth_model(sim, wp, newton, style3d):
    """A small sheet, with Style3D's custom attributes registered first.

    Registration has to happen on the BUILDER before any particle exists -
    the attributes attach to particles as they are created - so a model built
    without it cannot be fixed afterwards and Style3D refuses it.
    """
    builder = sim.new_builder(newton, wp, gravity=-9.81)
    if style3d:
        sim.register_style3d(newton, builder)
    verts, tris = _sheet()
    if style3d:
        sim.add_style3d_cloth(builder, wp, newton, verts, tris, density=0.1)
    else:
        sim.add_cloth(builder, wp, verts, tris, density=0.1, tri_ke=1.0e3,
                      tri_ka=1.0e3, tri_kd=1.0e1, edge_ke=1.0e1)
    return sim.finalize(builder, has_cloth=True)

def _sheet(n=6, z=1.0, size=1.0):
    import numpy as np

    half = size * 0.5
    verts = np.array(
        [((i / (n - 1) * 2 - 1) * half, (j / (n - 1) * 2 - 1) * half, z)
         for i in range(n) for j in range(n)], dtype=np.float32)
    tris = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b = i * n + j, i * n + j + 1
            c, d = (i + 1) * n + j + 1, (i + 1) * n + j
            tris += [[a, c, b], [a, d, c]]
    return verts, np.array(tris, dtype=np.int32)

def _fluid_model(sim, wp, newton):
    """A small MPM emission. Its solver takes a Config, not bare keywords.

    SolverImplicitMPM.register_custom_attributes must run before ANY particle
    is added - cloth included, since they share the particle arrays.
    """
    builder = sim.new_builder(newton, wp, gravity=-9.81)
    cls = getattr(newton.solvers, "SolverImplicitMPM", None)
    if cls is not None and hasattr(cls, "register_custom_attributes"):
        cls.register_custom_attributes(builder)
    sim.add_fluid(builder, wp, newton, lo=(-0.1, -0.1, 0.5),
                  hi=(0.1, 0.1, 0.7), voxel=0.05, density=1000.0)
    sim.add_ground(builder, wp, newton, vbd=False)
    return sim.finalize(builder, has_cloth=False)

# How each solver has to be built, because "call the class with the model" is
# only true for some of them. Anything not listed takes the plain rigid model.
#
# This exists so that "constructs: false" means the BUILD cannot do it, rather
# than that the throwaway model was not prepared the way the solver requires.
# Three of them refused a bare rigid model on the first run of this command,
# and all three refusals were about model preparation, not about the engine.
def _construct(sim, wp, newton, name, models):
    cls = getattr(newton.solvers, name, None)
    if cls is None:
        return {"name": name, "present": False, "constructs": False,
                "model": None, "error": "not in this build"}

    if name == "SolverVBD":
        model, kind = models["rigid_coloured"], "rigid, coloured"
        build = lambda: cls(model)                              # noqa: E731
    elif name == "SolverStyle3D":
        model, kind = models["cloth_style3d"], "cloth, attributes registered"
        build = lambda: sim.style3d_solver(newton, model)       # noqa: E731
    elif name == "SolverImplicitMPM":
        model, kind = models["fluid"], "MPM particles"
        build = lambda: sim.mpm_solver(newton, model, voxel=0.05)  # noqa: E731
    else:
        model, kind = models["rigid"], "rigid"
        build = lambda: cls(model)                              # noqa: E731

    if model is None:
        return {"name": name, "present": True, "constructs": False,
                "model": kind,
                "error": f"could not build a {kind} model to test against"}
    try:
        build()
    except Exception as exc:
        return {"name": name, "present": True, "constructs": False,
                "model": kind, "error": f"{type(exc).__name__}: {exc}"}
    return {"name": name, "present": True, "constructs": True,
            "model": kind, "error": None}

def _mujoco_geoms(newton):
    """Which newton GeoTypes SolverMuJoCo can map onto a MuJoCo geom.

    Read out of solver_mujoco.py's own geom_type_mapping literal rather than
    imported: the mapping is built inside a method body, so there is nothing
    importable to inspect. Parsed by name, so a GeoType added to the table
    shows up here without this file being edited.
    """
    try:
        from newton._src.solvers.mujoco import solver_mujoco
    except Exception as exc:
        return {"available": False,
                "error": f"{type(exc).__name__}: {exc}", "supported": []}

    path = getattr(solver_mujoco, "__file__", None)
    if not path or not os.path.exists(path):
        return {"available": False, "error": "solver_mujoco source not found",
                "supported": []}

    supported, inside = [], False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped.startswith("geom_type_mapping = {"):
                inside = True
                continue
            if inside:
                if stripped.startswith("}"):
                    break
                if stripped.startswith("GeoType."):
                    newton_type = stripped.split(":")[0].strip()
                    mj = stripped.split(":", 1)[1].strip().rstrip(",")
                    supported.append({
                        "geotype": newton_type.split(".", 1)[1],
                        "mujoco": mj.rsplit(".", 1)[-1],
                    })
    return {"available": True, "error": None, "supported": supported,
            "source": path}

def run(sim, wp, newton, request):
    topic = request.get("topic", "all")
    out = {"topic": topic}

    if topic in ("all", "versions", "provenance"):
        prov = sim.newton_provenance(newton)
        out["versions"] = {
            "newton": getattr(newton, "__version__", "?"),
            "warp": getattr(wp.config, "version", "?"),
            "newton_path": prov["path"],
            "bundled_newton": sim.BUNDLED_NEWTON,
            "is_bundled": prov["bundled"],
        }
        try:
            import mujoco
            out["versions"]["mujoco"] = getattr(mujoco, "__version__", "?")
        except Exception as exc:
            out["versions"]["mujoco"] = None
            out["versions"]["mujoco_error"] = f"{type(exc).__name__}: {exc}"
        try:
            import mujoco_warp
            out["versions"]["mujoco_warp"] = getattr(
                mujoco_warp, "__version__", "present")
        except Exception as exc:
            out["versions"]["mujoco_warp"] = None
            out["versions"]["mujoco_warp_error"] = f"{type(exc).__name__}: {exc}"

    if topic in ("all", "devices"):
        out["devices"] = {
            "all": sim.device_names(wp),
            "default": str(wp.get_preferred_device()),
        }

    if topic in ("all", "capabilities"):
        out["capabilities"] = sim.capabilities(newton)

    if topic in ("all", "geotypes"):
        out["geotypes"] = [
            {"name": m.name, "value": int(m.value)} for m in newton.GeoType
        ]

    if topic in ("all", "jointtypes"):
        out["jointtypes"] = [
            {"name": m.name, "value": int(m.value)} for m in newton.JointType
        ]

    if topic in ("all", "mujoco-geoms"):
        out["mujoco_geoms"] = _mujoco_geoms(newton)

    if topic in ("all", "solvers"):
        models, model_errors = {}, {}
        for key, make in (
            ("rigid", lambda: _rigid_model(sim, wp, newton)),
            ("rigid_coloured", lambda: _rigid_model(sim, wp, newton, vbd=True)),
            ("cloth_style3d", lambda: _cloth_model(sim, wp, newton, True)),
            ("fluid", lambda: _fluid_model(sim, wp, newton)),
        ):
            try:
                models[key] = make()
            except Exception as exc:
                models[key] = None
                model_errors[key] = f"{type(exc).__name__}: {exc}"

        out["solvers"] = [
            _construct(sim, wp, newton, name, models)
            for name in _solver_names(newton)
        ]
        if model_errors:
            out["solver_model_errors"] = model_errors
        # The names the add-on will actually route to, which is a smaller set
        # than what the build contains.
        out["solver_choices"] = dict(sim.SOLVER_CLASSES)

    if topic in ("all", "deps"):
        deps = request.get("deps") or ""
        try:
            inventory = sim.deps_inventory(deps) if deps else []
        except Exception as exc:
            out["deps"] = {"path": deps,
                           "error": f"{type(exc).__name__}: {exc}"}
        else:
            # Unpacked by POSITION rather than by width: sim.deps_inventory
            # has already grown a fourth element (the real top-level paths)
            # since this harness was written, and a fixed-width unpack turns
            # that into "too many values to unpack" instead of a listing.
            out["deps"] = {
                "path": deps,
                "packages": [
                    {"name": row[0], "version": row[1], "bytes": int(row[2])}
                    for row in inventory
                ],
            }

    if topic in ("all", "constants"):
        # The sizing constants a scene result has to be read against. A
        # retention number means nothing without knowing the buffer it ran in.
        out["constants"] = {
            "CONTACT_MAX": sim.CONTACT_MAX,
            "VBD_BODY_CONTACTS_MIN": sim.VBD_BODY_CONTACTS_MIN,
            "VBD_PARTICLE_CONTACTS_MIN": sim.VBD_PARTICLE_CONTACTS_MIN,
            "VBD_PARTICLE_CONTACTS_MAX": sim.VBD_PARTICLE_CONTACTS_MAX,
            "MUJOCO_STACKING": dict(sim.MUJOCO_STACKING),
            "MESH_CONTACT_MIN_SIZE": {
                k: v for k, v in sim.MESH_CONTACT_MIN_SIZE.items()},
            "MESH_CONTACT_MIN_DEFAULT": sim.MESH_CONTACT_MIN_DEFAULT,
            "MPM_PARTICLE_LIMIT": sim.MPM_PARTICLE_LIMIT,
            "SOFT_CONTACT_KE": sim.SOFT_CONTACT_KE,
            # newton declares no constant default here - rigid_contact_max
            # is None and newton ESTIMATES it per model. So the number that
            # matters is what a scene would get without make_pipeline, which
            # means asking newton's own estimator about a real model.
            "newton_rigid_contact_max": _newton_estimate(
                newton, _rigid_model(sim, wp, newton)),
        }

    return out

def _newton_estimate(newton, model):
    """What newton would size the rigid contact buffer to on its own.

    Reported beside sim.CONTACT_MAX so the gap between them is visible. That
    gap is why make_pipeline exists: a pipeline built directly gets newton's
    estimate for the model, and an overflowed buffer does not raise - it warns
    and DROPS contacts, so the symptom is a body passing through something.
    """
    try:
        from newton._src.sim.collide import _estimate_rigid_contact_max
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        estimate = int(_estimate_rigid_contact_max(model))
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "available": True,
        "estimate_for_one_box_on_a_ground_plane": estimate,
        "declared_default": None,
        "note": "newton sizes this per model; sim.make_pipeline overrides it "
                "with max(CONTACT_MAX, bodies * 512)",
    }
