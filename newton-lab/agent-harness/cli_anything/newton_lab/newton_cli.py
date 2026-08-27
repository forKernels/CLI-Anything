#!/usr/bin/env python3
"""newton-lab-cli - interrogate and exercise an installed NVIDIA Newton build.

Newton's API surface moves between versions and its failures are quiet: a
keyword a build does not accept is dropped rather than refused, an overflowed
contact buffer warns and drops contacts rather than raising, and a body that
falls through a floor has four different causes that look identical. Answering
any of that by hand means writing a throwaway script, which is how it has
mostly been done, badly.

    newton-lab-cli info all --json
    newton-lab-cli signature solvers.SolverMuJoCo --accepts njmax,nconmax --json
    newton-lab-cli scene --bodies 48 --floor mesh --njmax 65536 --json
    newton-lab-cli probe rest --shape SPHERE --floor ground --json

Runs under an ordinary Python. The engine runs in Blender's Python, which is
where newton and warp actually live; see utils/newton_backend.py.
"""

import json
import os
import shlex
import subprocess
import sys
from typing import Optional

import click

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cli_anything.newton_lab.core import scene as scene_mod
from cli_anything.newton_lab.core.session import Session
from cli_anything.newton_lab.utils import newton_backend as backend

_session: Optional[Session] = None
_json_output = False
_repl_mode = False
_python = None
_deps = None
_newton_lab = None
_device = None
_show_log = False

VERSION = "1.0.0"


def get_session() -> Session:
    global _session
    if _session is None:
        _session = Session()
    return _session


def output(data, message: str = ""):
    if _json_output:
        click.echo(json.dumps(data, indent=2, default=str))
        return
    if message:
        click.echo(message)
    if isinstance(data, dict):
        _print_dict(data)
    elif isinstance(data, list):
        _print_list(data)
    else:
        click.echo(str(data))


def _print_dict(d: dict, indent: int = 0):
    prefix = "  " * indent
    for k, v in d.items():
        if isinstance(v, dict):
            click.echo(f"{prefix}{k}:")
            _print_dict(v, indent + 1)
        elif isinstance(v, list):
            click.echo(f"{prefix}{k}:")
            _print_list(v, indent + 1)
        else:
            click.echo(f"{prefix}{k}: {v}")


def _print_list(items: list, indent: int = 0):
    prefix = "  " * indent
    for i, item in enumerate(items):
        if isinstance(item, dict):
            click.echo(f"{prefix}[{i}]")
            _print_dict(item, indent + 1)
        else:
            click.echo(f"{prefix}- {item}")


def call(command, payload, timeout=900):
    """Run one engine command and unwrap it for display.

    Dropped keywords and engine notes are pulled up to the top of every
    result rather than buried, because both are things that change what a
    number MEANS and both are otherwise silent.
    """
    result = backend.invoke(
        command, payload, python=_python, deps=_deps,
        newton_lab=_newton_lab, device=_device, timeout=timeout,
    )
    data = result["data"]
    if isinstance(data, dict):
        if result.get("dropped_keywords"):
            data["dropped_keywords"] = result["dropped_keywords"]
        if result.get("engine_notes"):
            data["engine_notes"] = result["engine_notes"]
        if _show_log:
            data["engine_log"] = result.get("engine_log", [])
    return data


def _error_payload(exc):
    """One engine failure, as a dict. Shared so a swept refusal and a fatal
    one carry identical fields - an agent should not have to tell them apart
    by shape, only by where the dict appears."""
    error = exc.result.get("error", {})
    return {
        "error": error.get("message"),
        "type": error.get("type"),
        "engine_notes": exc.result.get("engine_notes", []),
        "traceback": error.get("traceback"),
    }


def handle_error(func):
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except backend.EngineError as exc:
            payload = _error_payload(exc)
            if _json_output:
                click.echo(json.dumps(payload, indent=2, default=str))
            else:
                click.echo(f"Engine error: {payload['type']}: "
                           f"{payload['error']}", err=True)
                for note in payload["engine_notes"]:
                    click.echo(f"  engine: {note}", err=True)
                if _show_log:
                    click.echo(payload.get("traceback") or "", err=True)
            if not _repl_mode:
                sys.exit(1)
        except (FileNotFoundError, ValueError, RuntimeError,
                subprocess.TimeoutExpired) as exc:
            if _json_output:
                click.echo(json.dumps(
                    {"error": str(exc), "type": type(exc).__name__}, indent=2))
            else:
                click.echo(f"Error: {exc}", err=True)
            if not _repl_mode:
                sys.exit(1)
    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


# ---------------------------------------------------------------------------
# Main group
# ---------------------------------------------------------------------------

@click.group(invoke_without_command=True)
@click.option("--json", "use_json", is_flag=True,
              help="Machine-readable output. Agents should always pass this.")
@click.option("--python", "python_path", default=None,
              help="Blender's python.exe - the interpreter that has newton.")
@click.option("--deps", default=None,
              help="Directory holding newton, warp and mujoco.")
@click.option("--newton-lab", "newton_lab", default=None,
              help="Newton Lab repo root; its sim.py drives the engine.")
@click.option("--device", default=None,
              help="Warp device to require (cpu, cuda:0). Fails if absent.")
@click.option("--log", "show_log", is_flag=True,
              help="Include the engine's full stdout/stderr in the result.")
@click.pass_context
def cli(ctx, use_json, python_path, deps, newton_lab, device, show_log):
    """Interrogate and exercise an installed NVIDIA Newton build."""
    global _json_output, _python, _deps, _newton_lab, _device, _show_log
    _json_output = use_json
    _python = python_path
    _deps = deps
    _newton_lab = newton_lab
    _device = device
    _show_log = show_log
    ctx.ensure_object(dict)

    if ctx.invoked_subcommand is None:
        ctx.invoke(repl)


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------

@cli.group(invoke_without_command=True)
@click.pass_context
def info(ctx):
    """What is installed and what it can do."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(info_all)


@info.command("all")
@handle_error
def info_all():
    """Everything below, in one engine round trip."""
    data = call("info", {"topic": "all"}, timeout=600)
    get_session().record("info all", {}, {"newton": data.get("versions", {})
                                          .get("newton")})
    output(data)


@info.command("versions")
@handle_error
def info_versions():
    """newton, warp, mujoco, and whether the loaded newton is the bundled one."""
    output(call("info", {"topic": "versions"}))


@info.command("devices")
@handle_error
def info_devices():
    """Every device warp can use. Warp's GPU path is CUDA-only."""
    output(call("info", {"topic": "devices"}))


@info.command("solvers")
@handle_error
def info_solvers():
    """Which solvers CONSTRUCT, not just which classes exist.

    SolverMuJoCo imports fine without its backend and raises only when built,
    so the class being present proves nothing.
    """
    output(call("info", {"topic": "solvers"}, timeout=900))


@info.command("capabilities")
@handle_error
def info_capabilities():
    """Whether this build has cloth CCD, triangle-triangle contact, MuJoCo."""
    output(call("info", {"topic": "capabilities"}))


@info.command("geotypes")
@handle_error
def info_geotypes():
    """newton's GeoType enum, with values."""
    output(call("info", {"topic": "geotypes"}))


@info.command("jointtypes")
@handle_error
def info_jointtypes():
    """newton's JointType enum, with values."""
    output(call("info", {"topic": "jointtypes"}))


@info.command("mujoco-geoms")
@handle_error
def info_mujoco_geoms():
    """Which GeoTypes SolverMuJoCo can map onto a MuJoCo geom."""
    output(call("info", {"topic": "mujoco-geoms"}))


@info.command("deps")
@handle_error
def info_deps():
    """What pip put in the deps directory, with sizes."""
    output(call("info", {"topic": "deps"}))


@info.command("constants")
@handle_error
def info_constants():
    """The buffer and threshold constants a result has to be read against."""
    output(call("info", {"topic": "constants"}))


@info.command("check")
def info_check():
    """Whether the CLI can reach the engine at all. Runs nothing."""
    report = backend.check(_python, _deps, _newton_lab)
    if report["ok"]:
        try:
            report["interpreter"] = backend.engine_version(_python)
        except Exception as exc:
            report["ok"] = False
            report["problems"].append(
                {"setting": "python", "problem": str(exc)})
    output(report, "OK" if report["ok"] else "NOT READY")
    if not report["ok"] and not _repl_mode:
        sys.exit(1)


# ---------------------------------------------------------------------------
# signature
# ---------------------------------------------------------------------------

@cli.command("signature")
@click.argument("targets", nargs=-1)
@click.option("--accepts", default=None,
              help="Comma-separated keywords to test. Reports which would be "
                   "DROPPED by sim.call_flexible rather than refused.")
@click.option("--list", "list_known", is_flag=True,
              help="List the well-known targets and exit.")
@handle_error
def signature(targets, accepts, list_known):
    """Dump the accepted keywords of any newton API.

    TARGETS are dotted paths under the newton module, e.g.
    ModelBuilder.add_shape_box, solvers.SolverVBD, Mesh.build_sdf.

    This is the command the rest of the harness exists to make cheap. A
    keyword a build does not accept is not an error - sim.call_flexible drops
    it and the call succeeds - so a moved keyword produces a working call that
    silently ignores the setting. Never guess one; ask.
    """
    if list_known or not targets:
        output(call("signature", {"list": True}))
        return
    payload = {"targets": list(targets)}
    if accepts:
        payload["accepts"] = [k.strip() for k in accepts.split(",")]
    data = call("signature", payload)
    get_session().record("signature", {"targets": list(targets)},
                         {"count": len(data.get("results", []))})
    output(data)


# ---------------------------------------------------------------------------
# scene
# ---------------------------------------------------------------------------

def scene_options(fn):
    """The flags that define a test scene. Shared by `scene` and `probe`."""
    options = [
        click.option("--bodies", type=int, default=None,
                     help="How many dynamic props [1]."),
        click.option("--shape", default=None,
                     type=click.Choice(scene_mod.SHAPES, case_sensitive=False),
                     help="Prop collision shape [BOX]."),
        click.option("--size", type=float, default=None,
                     help="Prop size in metres [0.1]. The mesh-contact size "
                          "floor is ~18 mm under MuJoCo, ~40 mm under VBD."),
        click.option("--layout", default=None,
                     type=click.Choice(scene_mod.LAYOUTS, case_sensitive=False),
                     help="grid (one sparse layer), column (stacked), spread."),
        click.option("--spacing", type=float, default=None,
                     help="Metres between props [twice the body size]."),
        click.option("--drop", type=float, default=None,
                     help="Metres above resting height to drop from [0.25]."),
        click.option("--density", type=float, default=None,
                     help="kg/m3 [1000]. Mass comes from density, never "
                          "explicitly - add_body(mass=) ADDS to it."),
        click.option("--friction", type=float, default=None,
                     help="Coulomb mu, props and floor [0.5]."),
        click.option("--restitution", type=float, default=None,
                     help="0-1 [0]. VBD ignores it; MuJoCo reads no "
                          "restitution field and gets bounce from a contact "
                          "solref instead. `probe bounce` reports which route "
                          "ran, as `restitution_route`."),
        click.option("--gravity", type=float, default=None,
                     help="m/s2 along Z [-9.81]."),
        click.option("--floor", default=None,
                     type=click.Choice(scene_mod.FLOORS, case_sensitive=False),
                     help="ground (analytic half-space), plane (finite "
                          "analytic), mesh (triangle surface), box (solid "
                          "slab), none [ground]."),
        click.option("--floor-size", type=float, default=None,
                     help="Floor extent in metres [20]."),
        click.option("--floor-segments", type=int, default=None,
                     help="Mesh floor grid resolution [8]."),
        click.option("--floor-thickness", type=float, default=None,
                     help="Metres of thickness for a `mesh` floor [0, flat]. "
                          "Above zero it becomes a closed box mesh, which "
                          "MuJoCo's contact generator accepts where it "
                          "REFUSES a flat one - the difference between losing "
                          "16 mm props and holding them. Sweep it."),
        click.option("--solver", default=None,
                     type=click.Choice(scene_mod.SOLVERS, case_sensitive=False),
                     help="AUTO, VBD, MUJOCO, XPBD, STYLE3D [MUJOCO]."),
        click.option("--contacts", default=None,
                     type=click.Choice(scene_mod.CONTACTS, case_sensitive=False),
                     help="Which contact generator MuJoCo uses. auto asks the "
                          "floor geometry, as a bake does; mujoco and newton "
                          "force it. This decides the mesh-contact size floor "
                          "and MuJoCo REFUSES a planar mesh collider [auto]."),
        click.option("--frames", type=int, default=None, help="Frames [48]."),
        click.option("--fps", type=float, default=None, help="Frames/sec [24]."),
        click.option("--substeps", type=int, default=None,
                     help="Substeps per frame [8]. If doubling this twice "
                          "does not help, the scene is the cause."),
        click.option("--iterations", type=int, default=None,
                     help="Solver iterations; 0 leaves the default."),
        click.option("--njmax", type=int, default=None,
                     help="MuJoCo constraint buffer. Unset, sim.py sizes it "
                          "to contact_capacity*2. Overriding builds the "
                          "solver here instead of via sim.make_stepper."),
        click.option("--nconmax", type=int, default=None,
                     help="MuJoCo contact buffer. Unset, contact_capacity."),
        click.option("--per-frame", is_flag=True, default=None,
                     help="Include the per-frame z trace."),
        click.option("--continue-after-nonfinite", is_flag=True, default=None,
                     help="Keep stepping past the first non-finite frame."),
    ]
    for option in reversed(options):
        fn = option(fn)
    return fn


def _spec_from(kwargs):
    return scene_mod.build(**{k: v for k, v in kwargs.items()
                              if k in scene_mod.DEFAULTS})


@cli.command("scene")
@scene_options
@click.option("--sweep", "sweep_field", default=None,
              help="Field to vary, e.g. substeps, size, floor, solver.")
@click.option("--values", default=None,
              help="Comma-separated values for --sweep.")
@click.option("--timeout", type=int, default=1800,
              help="Seconds per engine run [1800].")
@handle_error
def scene(sweep_field, values, timeout, **kwargs):
    """Build a scene, step it, and report retention and stability.

    Reports: how many bodies were retained, the lowest z reached, the frame a
    run went non-finite, the contact buffers as the engine actually allocated
    them, and wall time.

    A single run answers almost nothing here. Four different bugs produce
    "it fell through the floor" and they are told apart by which parameter
    changes the outcome, so --sweep runs the same scene with one field varied:

        newton-lab-cli scene --bodies 24 --floor mesh --sweep substeps --values 8,16,32
        newton-lab-cli scene --size 0.016 --floor mesh --sweep floor --values mesh,ground
    """
    spec = _spec_from(kwargs)

    if sweep_field and not values:
        raise click.UsageError("--sweep needs --values")
    if values and not sweep_field:
        raise click.UsageError("--values needs --sweep")

    if not sweep_field:
        data = call("scene", {"scene": spec}, timeout=timeout)
        get_session().record("scene", spec, data["result"])
        if _json_output:
            output(data)
        else:
            # One line, not the whole dict. The full result is what --json is
            # for; a hundred lines of nesting hides the number that was asked
            # for, and the warnings underneath it are the part that changes
            # what the number means.
            click.echo(scene_mod.summarise(data))
            _echo_notes(data)
        return

    specs = scene_mod.sweep(spec, sweep_field, _parse_values(values))
    runs = []
    for variant in specs:
        value = variant[sweep_field]
        # A value the ENGINE refuses is a row, not the end of the run. The
        # whole point of a sweep is the comparison, and one raising value used
        # to abort it and return a single error - so
        # `--sweep contacts --values auto,mujoco,newton` on a flat mesh floor
        # threw away the `auto` result it had already paid minutes for, to
        # report MuJoCo's refusal of a planar mesh collider. That refusal is
        # itself a finding, and it is worth nothing without the rows either
        # side of it.
        #
        # SPEC errors are deliberately still fatal, and raised by
        # scene_mod.sweep before any value runs: a typo or an impossible
        # combination costs nothing to catch and the user wants it now, not
        # after four runs.
        try:
            data = call("scene", {"scene": variant}, timeout=timeout)
        except backend.EngineError as exc:
            runs.append({"value": value, "error": _error_payload(exc)})
            if not _json_output:
                err = runs[-1]["error"]
                click.echo(f"{sweep_field}={value}: REFUSED "
                           f"{err['type']}: {err['error']}")
        else:
            runs.append({"value": value, "result": data})
            if not _json_output:
                click.echo(f"{sweep_field}={value}: {scene_mod.summarise(data)}")
                _echo_notes(data, indent="    ")

    ran = [r for r in runs if "result" in r]
    payload = {
        "sweep": sweep_field,
        "runs": runs,
        "ran": len(ran),
        "refused": len(runs) - len(ran),
    }
    get_session().record(f"scene --sweep {sweep_field}", spec,
                         {"values": [r["value"] for r in runs],
                          "refused": payload["refused"]})
    if _json_output:
        output(payload)
    elif payload["refused"]:
        click.echo(f"\n{payload['ran']} ran, {payload['refused']} refused by "
                   f"the engine.")

    # Non-zero only when NOTHING ran. A sweep that deliberately includes a
    # configuration the engine rejects has still answered its question.
    if not ran and not _repl_mode:
        sys.exit(1)


def _echo_notes(data, indent="  "):
    """Warnings, dropped keywords and engine notes, under a human result.

    Never folded into the summary line. Each of the three answers a different
    question - what the add-on wanted to say, what silently did not reach the
    engine, and what the engine said from inside a kernel - and a result is
    misread without them.
    """
    warnings = data.get("warnings") or []
    contacts = (data.get("run") or {}).get("contacts") or {}
    note = contacts.get("note")
    # Printed only when sim.make_stepper did NOT hand the same text back. It
    # used to discard this note on the single-solver path, so the CLI asks
    # sim.mujoco_contact_mode itself; once make_stepper returns it too,
    # printing both is just the same paragraph twice.
    if note and note not in warnings:
        click.echo(f"{indent}contacts ({contacts.get('generator')}): {note}")
    for warning in warnings:
        click.echo(f"{indent}warning: {warning}")
    for drop in data.get("dropped_keywords") or []:
        click.echo(f"{indent}DROPPED by {drop['call']}: "
                   f"{', '.join(drop['keywords'])}")
    for note in data.get("engine_notes") or []:
        if isinstance(note, dict):
            click.echo(f"{indent}engine: {note['line']} (x{note['count']})")
        else:
            click.echo(f"{indent}engine: {note}")


def _parse_values(text):
    """Sweep values, typed by what they look like.

    A sweep over `floor` takes names and a sweep over `substeps` takes
    integers, and the field name is not enough to tell which - `size` takes
    floats, `solver` takes names. Parsing per value rather than per field
    keeps that from needing a table.
    """
    out = []
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        try:
            out.append(int(item))
            continue
        except ValueError:
            pass
        try:
            out.append(float(item))
            continue
        except ValueError:
            pass
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------

@cli.group()
def probe():
    """One-shot physical questions with a single number for an answer."""


@probe.command("rest")
@scene_options
@click.option("--timeout", type=int, default=900)
@handle_error
def probe_rest(timeout, **kwargs):
    """Drop one body and report where it came to rest, against where it should.

    The ideal is half the body's size. A negative error means it SANK; a body
    below -0.5 m passed clean through and is reported as such.
    """
    spec = _spec_from(kwargs)
    data = call("probe", {"probe": "rest", "scene": spec}, timeout=timeout)
    get_session().record("probe rest", spec,
                         {"resting_z": data.get("resting_z")})
    output(data, "" if _json_output else _probe_line(data))


@probe.command("bounce")
@scene_options
@click.option("--timeout", type=int, default=900)
@handle_error
def probe_bounce(timeout, **kwargs):
    """Drop one body and measure the rebound against an elastic ideal.

    The ideal is restitution^2 of the drop height, and how close a build gets
    depends on which route the value took. `restitution_route` says: "field"
    for the solvers that read shape_material_restitution, "mujoco_solref" for
    MuJoCo, which references restitution nowhere and instead gets a contact
    dampratio written after construction, and null for a solver that ignores
    it - VBD, which is reported rather than left looking like a dead setting.

    MuJoCo lands near the ideal; XPBD responds weakly, a few percent of the
    fall. Both are correct answers about different mechanisms, not a ranking.
    """
    # 0.8 only when --restitution was not given at all. An explicit 0 is a
    # legitimate measurement - it is the no-bounce baseline every other value
    # is read against - so it must not be quietly replaced.
    if kwargs.get("restitution") is None:
        kwargs["restitution"] = 0.8
    spec = _spec_from(kwargs)
    data = call("probe", {"probe": "bounce", "scene": spec}, timeout=timeout)
    get_session().record("probe bounce", spec,
                         {"rebound": data.get("rebound")})
    output(data, "" if _json_output else _probe_line(data))


def _probe_line(data):
    if data.get("probe") == "rest":
        return (f"rest z={data.get('resting_z')} "
                f"ideal={data.get('ideal_z')} "
                f"error={data.get('error')} "
                f"settled={data.get('settled')}")
    return (f"rebound={data.get('rebound')} "
            f"ideal={data.get('ideal_rebound')} "
            f"ratio={data.get('rebound_ratio')}")


# ---------------------------------------------------------------------------
# config and session
# ---------------------------------------------------------------------------

@cli.group()
def config():
    """Where the interpreter, the deps directory and sim.py are."""


@config.command("set")
@click.argument("key", type=click.Choice(["python", "deps", "newton_lab"]))
@click.argument("value")
def config_set(key, value):
    """Save a setting so it need not be passed every time."""
    cfg = backend.load_config()
    cfg[key] = value
    backend.save_config(cfg)
    output({"key": key, "value": value}, f"Set {key} = {value}")


@config.command("get")
@click.argument("key", required=False)
def config_get(key):
    """Show one setting, or all of them."""
    cfg = backend.load_config()
    if key:
        output({"key": key, "value": cfg.get(key)})
    else:
        output(cfg or {}, "" if cfg else "No configuration set")


@config.command("path")
def config_path():
    """Where the config file lives."""
    output({"path": backend.CONFIG_FILE})


@cli.group()
def session():
    """The measurement history."""


@session.command("status")
def session_status():
    """How many measurements are recorded, and the last one."""
    output(get_session().status())


@session.command("history")
@click.option("--limit", "-n", type=int, default=20)
def session_history(limit):
    """Recent measurements, newest last."""
    entries = get_session().history(limit=limit)
    output(entries, "" if entries else "No history.")


@session.command("clear")
def session_clear():
    """Forget the measurement history."""
    get_session().clear()
    output({"cleared": True}, "History cleared.")


# ---------------------------------------------------------------------------
# REPL
# ---------------------------------------------------------------------------

@cli.command("repl", hidden=True)
def repl():
    """Interactive mode."""
    global _repl_mode
    _repl_mode = True

    from cli_anything.newton_lab.utils.repl_skin import ReplSkin

    skin = ReplSkin("newton", version=VERSION)
    skin.print_banner()

    # prompt_toolkit needs a real terminal and raises when stdin is a pipe.
    # Falling back to plain input() rather than dying: a scripted REPL session
    # is how this gets exercised in a test, and losing history and completion
    # is a fair price for the CLI working when something pipes into it.
    try:
        pt_session = skin.create_prompt_session()
    except Exception as exc:
        pt_session = None
        skin.info(f"line editing unavailable ({type(exc).__name__}); "
                  f"reading plain input")

    commands = {
        "info check": "Can the CLI reach the engine at all",
        "info all": "Versions, devices, solvers, capabilities, geotypes",
        "info solvers": "Which solvers actually construct",
        "signature <path>": "Accepted keywords of any newton API",
        "signature <path> --accepts a,b": "Would these keywords be dropped",
        "scene [flags]": "Build, step, and report retention and stability",
        "scene --sweep f --values a,b": "The same scene with one field varied",
        "probe rest [flags]": "Where a dropped body comes to rest",
        "probe bounce [flags]": "Rebound against an elastic ideal",
        "config set <k> <v>": "python / deps / newton_lab",
        "session history": "Recent measurements",
        "help": "Show this help",
        "quit / exit": "Leave",
    }

    while True:
        try:
            line = (skin.get_input(pt_session, context="newton")
                    if pt_session is not None
                    else input("newton> ").strip())
        except (EOFError, KeyboardInterrupt):
            skin.print_goodbye()
            break

        if not line:
            continue
        if line in ("quit", "exit", "q"):
            skin.print_goodbye()
            break
        if line == "help":
            skin.help(commands)
            continue

        try:
            cli.main(shlex.split(line), standalone_mode=False)
        except SystemExit:
            pass
        except click.exceptions.UsageError as exc:
            skin.error(str(exc))
        except Exception as exc:
            skin.error(f"{type(exc).__name__}: {exc}")


def main():
    # Windows hands a redirected stdout cp1252, which cannot encode the box
    # drawing in the REPL banner - so piping the CLI anywhere died on the
    # banner before running a command. Reconfiguring here rather than editing
    # repl_skin.py: that file is a verbatim copy of the plugin's canonical
    # one, shared by every harness, and must stay byte-identical to it.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    cli()


if __name__ == "__main__":
    main()
