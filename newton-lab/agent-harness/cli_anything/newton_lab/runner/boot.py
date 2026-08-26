"""Bring newton, warp and Newton Lab's sim.py up inside Blender's Python.

This module never runs under the CLI's own interpreter. It is imported by
runner/main.py, which Blender's python.exe executes as a script, so it may
only use the standard library plus whatever the deps directory provides.

Newton Lab's sim.py is loaded, not reimplemented. Its module-level functions
are the proven way to drive this engine - in particular make_pipeline, which
sizes the rigid contact buffer to max(16384, bodies * 512) where newton
declares no constant default at all and estimates one per model. An overflowed
contact buffer does not raise; it prints a warning and DROPS contacts, so a
harness that builds its own pipeline measures a different engine than a bake
does.
"""

import importlib.util
import io
import logging
import os
import sys
import types

# tags first: sim imports it. The rest is the dependency order sim.py declares
# at the top of its own file.
SIM_MODULES = ("tags", "fabric", "soft", "spring", "wind", "joints",
               "decompose", "sim")


class DroppedKeywords(logging.Handler):
    """Collect what sim.call_flexible dropped, and everything else it logged.

    A dropped keyword is how a Newton API change announces itself: the call
    still succeeds, so nothing fails, and the setting simply never reaches the
    engine. `density=` was dropped from every shape for a whole release this
    way. sim.call_flexible logs it at WARNING with the function name and the
    dropped names as the record's own args, so they are read off the record
    rather than parsed back out of the formatted string.
    """

    MESSAGE = "%s does not accept %s in this Newton build - dropped"

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.dropped = []
        self.records = []

    def emit(self, record):
        try:
            text = record.getMessage()
        except Exception:
            text = str(record.msg)
        self.records.append({"level": record.levelname, "message": text})
        if record.msg == self.MESSAGE and len(record.args or ()) == 2:
            call, names = record.args
            self.dropped.append({
                "call": str(call),
                "keywords": [n.strip() for n in str(names).split(",")],
            })


def load_sim(newton_lab_root):
    """Load newton_lab.sim without Blender. Returns the sim module.

    bpy and bmesh are stubbed exactly as tests/verify_sim.py stubs them:
    sim.py only touches bpy lazily inside bpy_path(), and tags.py only needs
    bmesh for convex_hull. Everything else exercised here is the real module.

    Loaded under the package name `nl` so `from . import tags` resolves
    without putting the add-on's own name on sys.modules, where it could
    collide with an installed copy of the add-on.
    """
    src = os.path.join(newton_lab_root, "src", "newton_lab")
    if not os.path.isdir(src):
        raise RuntimeError(
            f"Newton Lab source not found at {src}. Pass --newton-lab <dir> "
            f"pointing at the repository root (the directory holding "
            f"src/newton_lab/sim.py)."
        )

    bpy = types.ModuleType("bpy")
    bpy.path = types.SimpleNamespace(abspath=lambda p: p)
    sys.modules.setdefault("bpy", bpy)
    sys.modules.setdefault("bmesh", types.ModuleType("bmesh"))

    pkg = types.ModuleType("nl")
    pkg.__path__ = [src]
    sys.modules["nl"] = pkg

    for name in SIM_MODULES:
        path = os.path.join(src, f"{name}.py")
        spec = importlib.util.spec_from_file_location(f"nl.{name}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"nl.{name}"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["nl.sim"]


def engine(sim, deps, device=None):
    """Import warp and newton through sim.ensure. Returns (wp, newton, log).

    log is the DroppedKeywords handler, attached to the `newton_lab` logger
    for the life of the process. Attaching it here rather than around each
    call means a keyword dropped during bootstrap is reported too.

    Bootstrap chatter - warp's own deprecation notices, newton's import-time
    warnings - is captured and returned rather than left on stdout, because
    stdout is where warp's device printf lands and the caller reads that
    channel for contact-buffer overflows.
    """
    handler = DroppedKeywords()
    logging.getLogger("newton_lab").addHandler(handler)
    logging.getLogger("newton_lab").setLevel(logging.INFO)

    noise = io.StringIO()
    stream_handler = logging.StreamHandler(noise)
    logging.getLogger("warp").addHandler(stream_handler)

    try:
        wp, newton = sim.ensure(deps)
    finally:
        logging.getLogger("warp").removeHandler(stream_handler)

    if device:
        # Fail loudly rather than silently running the measurement somewhere
        # else: a number measured on cpu is not a number measured on cuda:0,
        # and sim.resolve_device would quietly substitute one for the other.
        available = sim.device_names(wp)
        if device not in available:
            raise RuntimeError(
                f"device {device!r} is not available; warp sees "
                f"{', '.join(available) or 'nothing'}"
            )

    handler.records.extend(
        {"level": "BOOTSTRAP", "message": line}
        for line in noise.getvalue().splitlines() if line.strip()
    )
    return wp, newton, handler
