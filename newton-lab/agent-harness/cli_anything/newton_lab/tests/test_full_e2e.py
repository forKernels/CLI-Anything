"""End-to-end tests against the REAL newton, through the installed CLI.

The engine is a hard dependency. Nothing here skips, mocks or degrades when
Blender's Python, the deps directory or the Newton Lab checkout is missing -
a suite that passes without the engine is measuring nothing, and this harness
exists precisely because reasoning about newton without running it has been
wrong every time.

Run:
    python -m pytest cli_anything/newton_lab/tests/test_full_e2e.py -v -s

The physics assertions below are deliberately loose where the engine is known
to be loose and tight where it is known to be exact. Where a number is tight it
is because it was measured, and the measurement is named in the test.
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from cli_anything.newton_lab.utils import newton_backend as backend


def _resolve_cli(name):
    """Resolve the installed CLI command; fall back to python -m for dev.

    Set CLI_ANYTHING_FORCE_INSTALLED=1 to require the installed command.
    """
    force = os.environ.get("CLI_ANYTHING_FORCE_INSTALLED", "").strip() == "1"
    path = shutil.which(name)
    if path:
        print(f"[_resolve_cli] Using installed command: {path}")
        return [path]
    if force:
        raise RuntimeError(f"{name} not found in PATH. Install with: pip install -e .")
    print(f"[_resolve_cli] Falling back to: {sys.executable} -m cli_anything.newton_lab")
    return [sys.executable, "-m", "cli_anything.newton_lab"]


CLI = _resolve_cli("newton-lab-cli")


def run_cli(args, check=True, timeout=1800):
    proc = subprocess.run(CLI + args, capture_output=True, text=True,
                          timeout=timeout)
    if check and proc.returncode != 0:
        raise AssertionError(
            f"{' '.join(args)} exited {proc.returncode}\n"
            f"stdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}"
        )
    return proc


def run_json(args, **kwargs):
    proc = run_cli(["--json"] + args, **kwargs)
    return json.loads(proc.stdout)


@pytest.fixture(scope="session", autouse=True)
def engine_is_present():
    """Fail the whole session, loudly, if the engine cannot be reached.

    Not a skip. The CLI is useless without the real newton, and a green run
    that never touched it would be a lie about coverage.
    """
    report = backend.check(None, None, None)
    if not report["ok"]:
        raise RuntimeError(
            "The engine is not reachable, and it is a hard dependency:\n"
            + json.dumps(report["problems"], indent=2)
        )
    print(f"\n[engine] python:     {report['settings']['python']}")
    print(f"[engine] deps:       {report['settings']['deps']}")
    print(f"[engine] newton_lab: {report['settings']['newton_lab']}")
    return report


class TestEngineReachable:
    def test_info_check_is_ok(self):
        data = run_json(["info", "check"])
        assert data["ok"] is True
        assert data["runner_present"] is True
        assert "Python 3" in data["interpreter"]["version"]

    def test_versions(self):
        data = run_json(["info", "versions"])["versions"]
        assert data["newton"], "no newton version reported"
        assert data["warp"], "no warp version reported"
        # mujoco and mujoco_warp are separate packages from newton, and
        # SolverMuJoCo imports fine without them - so their absence would be
        # silent everywhere except here.
        assert data["mujoco"], f"mujoco missing: {data.get('mujoco_error')}"
        assert data["mujoco_warp"], data.get("mujoco_warp_error")
        print(f"\n  newton {data['newton']} / warp {data['warp']} / "
              f"mujoco {data['mujoco']}")

    def test_newton_loaded_from_the_configured_deps(self):
        data = run_json(["info", "versions"])["versions"]
        deps = backend.find_deps(None)
        if deps:
            assert os.path.normcase(os.path.abspath(deps)) in os.path.normcase(
                os.path.abspath(data["newton_path"]))

    def test_capabilities_are_booleans(self):
        caps = run_json(["info", "capabilities"])["capabilities"]
        for key in ("ccd", "tri_tri", "mujoco"):
            assert isinstance(caps[key], bool)
        print(f"\n  capabilities: {caps}")


class TestIntrospection:
    def test_every_solver_constructs(self):
        solvers = run_json(["info", "solvers"])["solvers"]
        assert solvers, "no solvers reported"
        broken = [s for s in solvers if not s["constructs"]]
        for s in solvers:
            print(f"\n  {s['name']:<22} {s['constructs']} "
                  f"(model: {s['model']}) {s['error'] or ''}")
        assert not broken, f"solvers that will not construct: {broken}"

    def test_geotypes_include_the_ones_the_addon_uses(self):
        names = {g["name"] for g in run_json(["info", "geotypes"])["geotypes"]}
        assert {"PLANE", "SPHERE", "BOX", "MESH", "CONVEX_MESH"} <= names

    def test_mujoco_geom_mapping(self):
        data = run_json(["info", "mujoco-geoms"])["mujoco_geoms"]
        assert data["available"], data.get("error")
        mapped = {g["geotype"] for g in data["supported"]}
        assert {"PLANE", "BOX", "SPHERE", "MESH"} <= mapped
        # CONE is deliberately absent from newton's table; a prop tagged as
        # one has to be converted rather than passed through.
        assert "CONE" not in mapped

    def test_mujoco_accepts_the_buffer_keywords(self):
        result = run_json(["signature", "solvers.SolverMuJoCo",
                           "--accepts", "njmax,nconmax"])["results"][0]
        assert result["resolved"] is True
        assert result["accepts"] == {"njmax": True, "nconmax": True}
        assert result["would_be_dropped"] == []

    def test_shape_material_keywords_would_be_dropped(self):
        # The defect this whole command exists for: newton moved density,
        # friction and restitution off the add_shape_* keyword lists onto
        # ShapeConfig. Passed as keywords they are not refused - they are
        # dropped, and every prop silently used newton's default density.
        result = run_json(["signature", "ModelBuilder.add_shape_box",
                           "--accepts", "density,mu,restitution"])["results"][0]
        assert set(result["would_be_dropped"]) == {"density", "mu", "restitution"}

    def test_shape_config_is_where_they_live(self):
        result = run_json(["signature", "ModelBuilder.ShapeConfig",
                           "--accepts", "density,mu,restitution,mu_rolling"
                           ])["results"][0]
        assert result["would_be_dropped"] == []

    def test_unresolvable_target_names_the_failure(self):
        result = run_json(["signature", "ModelBuilder.add_shape_bogus"
                           ])["results"][0]
        assert result["resolved"] is False
        assert "add_shape_bogus" in result["error"]

    def test_list_of_well_known_targets(self):
        data = run_json(["signature", "--list"])
        assert "ModelBuilder.add_shape_box" in data["well_known"]
        assert "solvers.SolverVBD" in data["well_known"]


class TestPhysics:
    def test_a_sphere_rests_at_its_radius(self):
        data = run_json(["probe", "rest", "--shape", "SPHERE", "--size", "0.4",
                         "--floor", "ground", "--frames", "48"])
        print(f"\n  resting_z={data['resting_z']:.5f} "
              f"ideal={data['ideal_z']} error={data['error']:+.5f}")
        assert data["settled"] is True
        assert data["passed_through"] is False
        # The analytic ground plane is exact under MuJoCo; 1% is generous.
        assert abs(data["error_ratio"]) < 0.01

    def test_bodies_are_retained_on_the_ground_plane(self):
        data = run_json(["scene", "--bodies", "12", "--size", "0.1",
                         "--floor", "ground", "--frames", "36"])
        assert data["result"]["retention"] == 1.0
        assert data["result"]["finite"] is True

    def test_the_mesh_contact_size_floor(self):
        """16 mm falls through a flat mesh floor; 18 mm holds.

        Measured on this project before the CLI existed and reproduced here.
        The threshold is a property of newton's own contact pipeline, which a
        flat mesh collider forces the whole scene onto.
        """
        small = run_json(["scene", "--bodies", "12", "--size", "0.016",
                          "--floor", "mesh", "--frames", "36"])
        large = run_json(["scene", "--bodies", "12", "--size", "0.018",
                          "--floor", "mesh", "--frames", "36"])
        print(f"\n  16 mm: {small['result']['retention']}  "
              f"18 mm: {large['result']['retention']}")
        assert small["result"]["retention"] == 0.0
        assert large["result"]["retention"] == 1.0

    def test_substeps_do_not_rescue_the_size_floor(self):
        """Which is what rules out tunnelling as the cause.

        Tunnelling is cured by substeps and this is not, so a scene that does
        not improve from 8 to 32 is not tunnelling however much it looks like
        it on screen.
        """
        results = []
        for substeps in ("8", "32"):
            data = run_json(["scene", "--bodies", "12", "--size", "0.016",
                             "--floor", "mesh", "--frames", "36",
                             "--substeps", substeps])
            results.append(data["result"]["retention"])
        print(f"\n  substeps 8: {results[0]}  substeps 32: {results[1]}")
        assert results[0] == results[1] == 0.0

    def test_a_solid_floor_holds_what_a_flat_mesh_loses(self):
        mesh = run_json(["scene", "--bodies", "12", "--size", "0.016",
                         "--floor", "mesh", "--frames", "36"])
        box = run_json(["scene", "--bodies", "12", "--size", "0.016",
                        "--floor", "box", "--frames", "36"])
        assert mesh["result"]["retention"] == 0.0
        assert box["result"]["retention"] == 1.0
        # And the CLI says why, from sim.mujoco_contact_mode rather than from
        # a rule written down here.
        assert mesh["run"]["contacts"]["generator"] == "newton"
        assert box["run"]["contacts"]["generator"] == "mujoco"

    def test_free_fall_with_no_floor(self):
        data = run_json(["scene", "--bodies", "2", "--floor", "none",
                         "--frames", "24"])
        assert data["result"]["retention"] == 0.0
        assert data["result"]["finite"] is True


class TestBuffers:
    def test_default_buffers_come_from_sim_contact_capacity(self):
        data = run_json(["scene", "--bodies", "48", "--size", "0.1",
                         "--layout", "column", "--floor", "ground",
                         "--frames", "24"])
        buffers = data["buffers"]
        assert buffers["mujoco"]["available"] is True
        # sim.select_solver sets njmax = contact_capacity * 2.
        assert buffers["mujoco"]["njmax"] == buffers["rigid_contact_max"] * 2
        assert buffers["mujoco_overflow"]["any"] is False
        print(f"\n  njmax={buffers['mujoco']['njmax']} "
              f"rigid_contact_max={buffers['rigid_contact_max']} "
              f"peak_contacts={buffers['peak_contacts']}")

    def test_a_starved_buffer_loses_everything_and_says_so(self):
        """An overflowed buffer does not raise. It warns and drops contacts.

        Which is why the same scene at two buffer sizes is the only way to
        tell a buffer problem from a solver problem - they look identical.
        """
        data = run_json(["scene", "--bodies", "48", "--size", "0.1",
                         "--layout", "column", "--floor", "ground",
                         "--frames", "12", "--njmax", "64", "--nconmax", "64"])
        assert data["run"]["solver_build"]["path"] == "cli-override"
        assert data["result"]["retention"] == 0.0
        assert data["buffers"]["mujoco_overflow"]["any"] is True
        assert "NEFC" in data["buffers"]["mujoco_overflow"]["kinds"]
        print(f"\n  overflow kinds: {data['buffers']['mujoco_overflow']['kinds']}")

    def test_the_kernel_printf_reaches_the_result(self):
        """warp writes it from inside a kernel, onto the process's real stdout.

        No redirect inside Python can catch it, so capturing the subprocess's
        pipes is the only place it exists. It carries the njmax that would
        actually have worked, which nothing else reports.
        """
        data = run_json(["scene", "--bodies", "48", "--size", "0.1",
                         "--layout", "column", "--floor", "ground",
                         "--frames", "12", "--njmax", "64", "--nconmax", "64"])
        notes = data.get("engine_notes") or []
        text = " ".join(n["line"] if isinstance(n, dict) else n for n in notes)
        assert "nefc overflow" in text
        assert "increase njmax" in text

        # Every entry is either a bare line or a {line, count} pair. NOT
        # "some entry has count > 1": the nefc figure differs between prints,
        # so whether any line repeats is a property of the run rather than of
        # the folding, and asserting it made this test flaky. The folding
        # itself is covered deterministically in test_core.py.
        for note in notes:
            if isinstance(note, dict):
                assert set(note) == {"line", "count"} and note["count"] > 1
            else:
                assert isinstance(note, str)

    def test_override_on_a_non_mujoco_scene_is_reported_not_silent(self):
        data = run_json(["scene", "--bodies", "4", "--solver", "XPBD",
                         "--floor", "ground", "--frames", "12",
                         "--njmax", "64"])
        build = data["run"]["solver_build"]
        assert build["override_ignored"] is True
        assert "SolverMuJoCo" in build["override_ignored_reason"]


class TestCLISubprocess:
    def test_help(self):
        assert run_cli(["--help"]).returncode == 0

    def test_scene_help_lists_the_buffer_flags(self):
        out = run_cli(["scene", "--help"]).stdout
        assert "--njmax" in out and "--nconmax" in out and "--contacts" in out

    def test_json_is_parseable_on_every_group(self):
        for args in (["info", "versions"], ["info", "capabilities"],
                     ["signature", "--list"]):
            json.loads(run_cli(["--json"] + args).stdout)

    def test_scene_json_has_the_documented_shape(self):
        data = run_json(["scene", "--bodies", "2", "--frames", "12"])
        assert set(data) >= {"scene", "run", "buffers", "result", "timing",
                             "warnings"}
        assert set(data["result"]) >= {"retained", "lost", "retention",
                                       "lowest_z_final", "nonfinite_frame",
                                       "finite"}

    def test_a_bad_enum_exits_non_zero_naming_the_choices(self):
        proc = run_cli(["scene", "--floor", "carpet"], check=False)
        assert proc.returncode != 0
        assert "carpet" in (proc.stderr + proc.stdout)

    def test_sweep_runs_once_per_value(self):
        data = run_json(["scene", "--bodies", "2", "--frames", "12",
                         "--sweep", "substeps", "--values", "4,8"])
        assert data["sweep"] == "substeps"
        assert [r["value"] for r in data["runs"]] == [4, 8]

    def test_sweep_without_values_is_a_usage_error(self):
        proc = run_cli(["scene", "--sweep", "substeps"], check=False)
        assert proc.returncode != 0
