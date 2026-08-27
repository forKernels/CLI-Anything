"""Invoke the real engine. Blender's Python is a hard dependency.

Newton and Warp are not installed in an ordinary Python on this kind of
machine and are not meant to be: the build that matters is the one a Blender
add-on loads, in the interpreter that loads it, out of the deps directory it
was installed into. Anything else measures a different engine.

So this module does what every cli-anything backend does - find the real
software, run it, parse what comes back - where "the real software" is
Blender's python.exe running the runner package against a deps directory.

There is no fallback and no degradation. If the interpreter or the deps
directory is wrong, the error says which and what to set.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

CONFIG_DIR = os.path.join(os.path.expanduser("~"), ".cli-anything-newton-lab")
CONFIG_FILE = os.path.join(CONFIG_DIR, "config.json")

ENV_PYTHON = "NEWTON_CLI_PYTHON"
ENV_DEPS = "NEWTON_CLI_DEPS"
ENV_LAB = "NEWTON_CLI_NEWTON_LAB"

# Where a Blender install keeps its Python, newest first. Only ever a starting
# point: the interpreter is configurable and the config file wins.
BLENDER_GLOB = [
    r"C:\Program Files\Blender Foundation\Blender *\*\python\bin\python.exe",
    "/Applications/Blender.app/Contents/Resources/*/python/bin/python3*",
    "/usr/share/blender/*/python/bin/python3*",
    os.path.join(os.path.expanduser("~"), "blender*", "*", "python", "bin",
                 "python3*"),
]

RUNNER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "runner", "main.py",
)

# Lines from the engine that change how a result should be read. Warp writes
# some of these from inside a kernel, so they only ever appear on the
# subprocess's stdout and never in the JSON.
NOTABLE = (
    "overflow",
    "exceed",          # "Number of Newton contacts (376) exceeded MJWarp limit"
    "nefc",
    "njmax",
    "nconmax",
    "buffer",
    "nan",
    "not finite",
    "warning",
    "deprecat",
)


def load_config():
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_config(config):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)


def find_python(explicit=None):
    """The interpreter that has newton and warp. Raises with what to set.

    Order: the flag, the environment, the saved config, then a search of the
    usual Blender install locations. The search is last because a machine can
    have several Blenders and only one of them has had Install Dependencies
    run against it.
    """
    import glob

    for candidate in (explicit, os.environ.get(ENV_PYTHON),
                      load_config().get("python")):
        if candidate:
            if os.path.exists(candidate):
                return candidate
            raise RuntimeError(
                f"Configured Python does not exist: {candidate}\n"
                f"Set a real one with: newton-lab-cli config set python <path>"
            )

    found = []
    for pattern in BLENDER_GLOB:
        found.extend(glob.glob(pattern))
    if found:
        return sorted(found)[-1]

    raise RuntimeError(
        "Blender's Python was not found, and it is a hard dependency: newton "
        "and warp live in the interpreter Blender uses, not in this one.\n"
        "Set it with:\n"
        "  newton-lab-cli config set python "
        r'"C:\Program Files\Blender Foundation\Blender 5.2\5.2\python\bin\python.exe"'
        f"\nor export {ENV_PYTHON}."
    )


def find_deps(explicit=None):
    """The directory holding newton, warp and mujoco. May be empty.

    Empty is legitimate - an interpreter with newton already importable needs
    no deps path at all - so this does not raise. A missing engine is reported
    by the runner, which can say which import failed.
    """
    for candidate in (explicit, os.environ.get(ENV_DEPS),
                      load_config().get("deps")):
        if candidate:
            return candidate
    return ""


def find_newton_lab(explicit=None):
    """The Newton Lab repository root, whose src/newton_lab/sim.py is the
    engine-facing layer this harness drives newton through.

    sim.py is not vendored here and must not be: it is the layer a bake
    actually uses, and a copy would drift from it silently. This CLI is a
    command-line interface TO that code, not a reimplementation of it.
    """
    for candidate in (explicit, os.environ.get(ENV_LAB),
                      load_config().get("newton_lab")):
        if candidate:
            if os.path.isfile(os.path.join(candidate, "src", "newton_lab",
                                           "sim.py")):
                return candidate
            raise RuntimeError(
                f"No src/newton_lab/sim.py under {candidate}\n"
                f"Point --newton-lab at the repository root."
            )

    for guess in (r"C:\_git\NewtonLab",
                  os.path.join(os.path.expanduser("~"), "NewtonLab")):
        if os.path.isfile(os.path.join(guess, "src", "newton_lab", "sim.py")):
            return guess

    raise RuntimeError(
        "Newton Lab's sim.py was not found. It is how this harness drives "
        "newton - in particular sim.make_pipeline, which sizes the rigid "
        "contact buffer that newton's own default undersizes.\n"
        "Set it with: newton-lab-cli config set newton_lab <repo root>\n"
        f"or export {ENV_LAB}."
    )


def engine_version(python=None):
    """The interpreter's own version string. A cheap liveness check."""
    exe = find_python(python)
    proc = subprocess.run([exe, "--version"], capture_output=True, text=True,
                          timeout=60)
    return {"python": exe, "version": (proc.stdout or proc.stderr).strip()}


def invoke(command, payload, *, python=None, deps=None, newton_lab=None,
           device=None, timeout=900):
    """Run one command in the engine. Returns the parsed result dict.

    The result carries an `engine_log` the runner could not have produced:
    warp reports an undersized contact buffer with a device printf from inside
    a kernel, which lands on the process's real stdout and is invisible to any
    redirect inside Python. Capturing the subprocess's pipes is the only place
    it can be caught, so it is caught here and reported rather than lost.
    """
    exe = find_python(python)
    if not os.path.exists(RUNNER):
        raise RuntimeError(f"runner not found at {RUNNER}")

    request = dict(payload)
    request["command"] = command
    request["deps"] = find_deps(deps)
    request["newton_lab"] = find_newton_lab(newton_lab)
    if device:
        request["device"] = device

    tmp = tempfile.mkdtemp(prefix="newton-lab-cli-")
    request_path = os.path.join(tmp, "request.json")
    result_path = os.path.join(tmp, "result.json")
    try:
        with open(request_path, "w", encoding="utf-8") as fh:
            json.dump(request, fh, indent=2)

        proc = subprocess.run(
            [exe, RUNNER, "--request", request_path, "--out", result_path],
            capture_output=True, text=True, timeout=timeout,
        )

        log = _log_lines(proc.stdout, proc.stderr)
        try:
            with open(result_path, "r", encoding="utf-8") as fh:
                result = json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"The engine produced no result ({type(exc).__name__}).\n"
                f"  interpreter: {exe}\n"
                f"  exit code:   {proc.returncode}\n"
                f"  stderr:      {(proc.stderr or '').strip()[-1500:]}\n"
                f"  stdout:      {(proc.stdout or '').strip()[-800:]}"
            ) from exc

        result["engine"] = {
            "python": exe,
            "deps": request["deps"],
            "newton_lab": request["newton_lab"],
            "returncode": proc.returncode,
        }
        result["engine_log"] = log
        result["engine_notes"] = _notes(log)

        if not result.get("ok"):
            error = result.get("error", {})
            raise EngineError(
                f"{error.get('type', 'Error')}: {error.get('message', 'failed')}",
                result,
            )
        return result
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class EngineError(RuntimeError):
    """A failure inside the engine, carrying the whole result for reporting."""

    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


def _notes(log):
    """The lines that change how a result should be read, de-duplicated.

    Collapsing repeats is not tidying. A contact-buffer overflow prints once
    per substep, so a short run emits hundreds of identical lines and the ONE
    line that differs - the nefc figure, which names the njmax that would
    actually work - is buried in them. The count is kept because "every
    substep" and "once at the start" are different problems.
    """
    counts, order = {}, []
    for line in log:
        if not any(token in line.lower() for token in NOTABLE):
            continue
        if line not in counts:
            order.append(line)
        counts[line] = counts.get(line, 0) + 1
    return [
        {"line": line, "count": counts[line]} if counts[line] > 1 else line
        for line in order
    ]


def _log_lines(stdout, stderr):
    lines = []
    for stream, tag in ((stdout, "out"), (stderr, "err")):
        for line in (stream or "").splitlines():
            if line.strip():
                lines.append(f"[{tag}] {line.rstrip()}")
    return lines


def check(python=None, deps=None, newton_lab=None):
    """Everything the CLI needs, and whether it is there. Never raises.

    An agent's first call: it says which of the three settings is wrong
    without running a simulation to find out.
    """
    report = {"ok": True, "settings": {}, "problems": []}

    for name, finder in (("python", find_python),
                         ("deps", find_deps),
                         ("newton_lab", find_newton_lab)):
        try:
            value = finder({"python": python, "deps": deps,
                            "newton_lab": newton_lab}[name])
        except RuntimeError as exc:
            report["ok"] = False
            report["settings"][name] = None
            report["problems"].append({"setting": name, "problem": str(exc)})
        else:
            report["settings"][name] = value

    report["runner"] = RUNNER
    report["runner_present"] = os.path.exists(RUNNER)
    report["config_file"] = CONFIG_FILE
    report["cli_python"] = sys.executable
    if not report["runner_present"]:
        report["ok"] = False
        report["problems"].append(
            {"setting": "runner", "problem": f"missing: {RUNNER}"})
    return report
