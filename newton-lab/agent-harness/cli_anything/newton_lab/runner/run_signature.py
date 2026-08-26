"""The accepted keyword names of any newton API, read off the real build.

This is the command the rest of the harness exists to make cheap. Newton's
builder keyword lists shift across minor versions, and sim.call_flexible
survives that by DROPPING what a build does not accept - which means a
misspelled or moved keyword produces a working call that silently ignores the
setting. `density=` moved onto ShapeConfig and was dropped from every shape
for a whole release exactly this way.

So: never guess a keyword. Ask.
"""

import inspect

# Targets worth naming, so an agent does not have to know newton's module
# layout to ask a question. Anything else can still be reached by its dotted
# path - these are shortcuts, not a whitelist.
WELL_KNOWN = [
    "ModelBuilder.add_body",
    "ModelBuilder.add_link",
    "ModelBuilder.add_shape_box",
    "ModelBuilder.add_shape_sphere",
    "ModelBuilder.add_shape_capsule",
    "ModelBuilder.add_shape_cylinder",
    "ModelBuilder.add_shape_ellipsoid",
    "ModelBuilder.add_shape_plane",
    "ModelBuilder.add_shape_mesh",
    "ModelBuilder.add_shape_convex_hull",
    "ModelBuilder.add_shape_heightfield",
    "ModelBuilder.add_ground_plane",
    "ModelBuilder.add_cloth_mesh",
    "ModelBuilder.add_soft_mesh",
    "ModelBuilder.add_joint",
    "ModelBuilder.add_articulation",
    "ModelBuilder.ShapeConfig",
    "ModelBuilder",
    "Mesh",
    "Mesh.build_sdf",
    "Heightfield",
    "CollisionPipeline",
    "solvers.SolverVBD",
    "solvers.SolverMuJoCo",
    "solvers.SolverXPBD",
    "solvers.SolverStyle3D",
    "solvers.SolverKamino",
    "solvers.SolverSemiImplicit",
    "solvers.SolverFeatherstone",
    "solvers.SolverImplicitMPM",
]


def resolve(newton, path):
    """Walk a dotted path from the newton module. Raises with what it found."""
    obj = newton
    walked = "newton"
    for part in path.split("."):
        nxt = getattr(obj, part, None)
        if nxt is None:
            available = sorted(
                n for n in dir(obj)
                if not n.startswith("_") and n.lower().startswith(part[:3].lower())
            )
            hint = f" Nearest names under {walked}: {', '.join(available[:12])}" \
                if available else ""
            raise AttributeError(f"{walked} has no attribute {part!r}.{hint}")
        obj = nxt
        walked = f"{walked}.{part}"
    return obj, walked


def describe(obj, path):
    """One callable's parameters, as data.

    A class is described by its __init__ - which is what a caller of
    `SolverVBD(model, ...)` actually needs - and that is stated in the result
    rather than left to be inferred.
    """
    target, kind = obj, "callable"
    if inspect.isclass(obj):
        target, kind = obj.__init__, "class (__init__)"

    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError) as exc:
        return {
            "target": path, "kind": kind, "introspectable": False,
            "error": f"{type(exc).__name__}: {exc}",
            "parameters": [], "keywords": [], "required": [],
            "accepts_var_keyword": False,
        }

    parameters, keywords, required = [], [], []
    var_keyword = False
    for name, param in signature.parameters.items():
        if name == "self":
            continue
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            var_keyword = True
            continue
        has_default = param.default is not inspect.Parameter.empty
        entry = {
            "name": name,
            "kind": param.kind.name,
            "has_default": has_default,
            "default": _safe(param.default) if has_default else None,
            "annotation": (
                None if param.annotation is inspect.Parameter.empty
                else str(param.annotation)
            ),
        }
        parameters.append(entry)
        if param.kind is not inspect.Parameter.VAR_POSITIONAL:
            keywords.append(name)
        if not has_default and param.kind is not inspect.Parameter.VAR_POSITIONAL:
            required.append(name)

    return {
        "target": path,
        "kind": kind,
        "introspectable": True,
        "error": None,
        "parameter_count": len(parameters),
        "parameters": parameters,
        "keywords": keywords,
        "required": required,
        # call_flexible passes everything straight through when a callable
        # takes **kwargs, so nothing is ever dropped and nothing is ever
        # validated either. Worth knowing before trusting a silent success.
        "accepts_var_keyword": var_keyword,
        "doc": (inspect.getdoc(obj) or "").split("\n\n")[0][:400] or None,
    }


def _safe(value):
    """A default rendered for JSON without pretending an object is data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    return repr(value)


def run(sim, wp, newton, request):
    if request.get("list"):
        return {"well_known": WELL_KNOWN,
                "note": "any dotted path under the newton module also works"}

    targets = request.get("targets") or []
    probe = [k.strip() for k in (request.get("accepts") or []) if k.strip()]

    results = []
    for path in targets:
        try:
            obj, walked = resolve(newton, path)
        except AttributeError as exc:
            results.append({"target": path, "resolved": False,
                            "error": str(exc)})
            continue
        entry = describe(obj, walked)
        entry["resolved"] = True
        if probe:
            # The question that actually matters at a call site: would this
            # keyword reach the engine, or would call_flexible drop it?
            accepted = set(entry["keywords"])
            entry["accepts"] = {
                name: (name in accepted or entry["accepts_var_keyword"])
                for name in probe
            }
            entry["would_be_dropped"] = [
                name for name in probe
                if name not in accepted and not entry["accepts_var_keyword"]
            ]
        results.append(entry)

    return {"results": results}
