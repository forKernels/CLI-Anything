"""Unit tests for the parts of newton-lab-cli that do not touch the engine.

These run in any Python with click and pytest. Nothing here imports newton,
warp or bpy - the same split sim.py itself follows, and what makes the scene
specification testable in seconds rather than in a Blender subprocess.
"""

import json
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from cli_anything.newton_lab.core import scene as scene_mod
from cli_anything.newton_lab.core.session import Session
from cli_anything.newton_lab.utils import newton_backend as backend


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


class TestSceneSpec:
    def test_build_fills_every_default(self):
        spec = scene_mod.build()
        assert set(spec) == set(scene_mod.DEFAULTS)
        assert spec["bodies"] == 1
        assert spec["floor"] == "ground"
        assert spec["solver"] == "MUJOCO"

    def test_overrides_apply(self):
        spec = scene_mod.build(bodies=12, floor="mesh", size=0.016)
        assert (spec["bodies"], spec["floor"], spec["size"]) == (12, "mesh", 0.016)

    def test_none_means_not_given(self):
        # click hands every unset option through as None; None must fall back
        # to the default rather than becoming the value.
        spec = scene_mod.build(bodies=None, floor=None)
        assert spec["bodies"] == scene_mod.DEFAULTS["bodies"]
        assert spec["floor"] == scene_mod.DEFAULTS["floor"]

    def test_unknown_setting_raises(self):
        # Ignoring it is the same failure mode as a dropped newton keyword:
        # the command succeeds and the setting never arrives.
        with pytest.raises(scene_mod.SpecError) as exc:
            scene_mod.build(subteps=16)
        assert "subteps" in str(exc.value)

    def test_case_folding(self):
        spec = scene_mod.build(shape="sphere", floor="MESH", solver="mujoco",
                               layout="COLUMN", contacts="Newton")
        assert spec["shape"] == "SPHERE"
        assert spec["floor"] == "mesh"
        assert spec["solver"] == "MUJOCO"
        assert spec["layout"] == "column"
        assert spec["contacts"] == "newton"

    @pytest.mark.parametrize("field,value", [
        ("floor", "carpet"), ("shape", "TORUS"),
        ("layout", "pile"), ("solver", "KAMINO"), ("contacts", "both"),
    ])
    def test_bad_enum_raises_naming_the_set(self, field, value):
        with pytest.raises(scene_mod.SpecError) as exc:
            scene_mod.build(**{field: value})
        assert field in str(exc.value)

    @pytest.mark.parametrize("kwargs", [
        {"bodies": 0}, {"size": 0.0}, {"size": -1.0}, {"frames": 0},
        {"substeps": 0}, {"fps": 0.0}, {"restitution": 1.5},
        {"restitution": -0.1},
    ])
    def test_numeric_guards(self, kwargs):
        with pytest.raises(scene_mod.SpecError):
            scene_mod.build(**kwargs)

    def test_restitution_bounds_are_inclusive(self):
        assert scene_mod.build(restitution=0.0)["restitution"] == 0.0
        assert scene_mod.build(restitution=1.0)["restitution"] == 1.0

    def test_sweep_produces_one_spec_per_value(self):
        base = scene_mod.build(bodies=4)
        specs = scene_mod.sweep(base, "substeps", [8, 16, 32])
        assert [s["substeps"] for s in specs] == [8, 16, 32]
        assert all(s["bodies"] == 4 for s in specs)

    def test_sweep_does_not_mutate_the_base(self):
        base = scene_mod.build(substeps=8)
        scene_mod.sweep(base, "substeps", [64])
        assert base["substeps"] == 8

    def test_sweep_validates_each_value(self):
        base = scene_mod.build()
        with pytest.raises(scene_mod.SpecError):
            scene_mod.sweep(base, "floor", ["mesh", "carpet"])

    def test_sweep_unknown_field_raises(self):
        with pytest.raises(scene_mod.SpecError):
            scene_mod.sweep(scene_mod.build(), "gravitas", [1])


class TestSummarise:
    def _result(self, **result):
        base = {
            "retained": 12, "lost": 0, "nonfinite_frame": None,
            "lowest_z_final": 0.05,
        }
        base.update(result)
        return {
            "result": base,
            "run": {"solver": "SolverMuJoCo", "substeps": 8},
            "scene": {"floor": {"kind": "mesh"}},
            "timing": {"step_seconds": 1.5},
        }

    def test_held(self):
        line = scene_mod.summarise(self._result())
        assert "12/12 held" in line
        assert "floor=mesh" in line
        assert "+0.0500" in line

    def test_nonfinite(self):
        line = scene_mod.summarise(
            self._result(nonfinite_frame=19, lowest_z_final=None))
        assert "nonfinite@19" in line
        assert "n/a" in line

    def test_partial_loss(self):
        line = scene_mod.summarise(self._result(retained=5, lost=7))
        assert "5/12 held" in line


class TestSession:
    def test_record_and_persist(self, tmp_dir):
        path = os.path.join(tmp_dir, "session.json")
        Session(path).record("scene", {"bodies": 4}, {"retained": 4})
        assert Session(path).status()["entries"] == 1

    def test_status_names_the_last_command(self, tmp_dir):
        path = os.path.join(tmp_dir, "session.json")
        s = Session(path)
        s.record("info all", {}, {})
        s.record("probe rest", {}, {})
        assert s.status()["last"] == "probe rest"

    def test_history_limit_returns_newest(self, tmp_dir):
        path = os.path.join(tmp_dir, "session.json")
        s = Session(path)
        for i in range(10):
            s.record(f"scene {i}", {}, {})
        history = s.history(limit=3)
        assert [e["command"] for e in history] == ["scene 7", "scene 8", "scene 9"]

    def test_entries_are_capped(self, tmp_dir):
        from cli_anything.newton_lab.core.session import MAX_ENTRIES

        path = os.path.join(tmp_dir, "session.json")
        s = Session(path)
        for i in range(MAX_ENTRIES + 20):
            s.record(f"scene {i}", {}, {})
        assert len(s.entries) == MAX_ENTRIES
        assert s.entries[-1].command == f"scene {MAX_ENTRIES + 19}"

    def test_corrupt_file_loads_empty(self, tmp_dir):
        path = os.path.join(tmp_dir, "session.json")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        assert Session(path).status()["entries"] == 0

    def test_save_leaves_no_staging_file(self, tmp_dir):
        path = os.path.join(tmp_dir, "session.json")
        Session(path).record("scene", {}, {})
        assert not os.path.exists(path + ".writing")
        with open(path, encoding="utf-8") as fh:
            json.load(fh)          # readable, so the rename committed

    def test_clear(self, tmp_dir):
        path = os.path.join(tmp_dir, "session.json")
        s = Session(path)
        s.record("scene", {}, {})
        s.clear()
        assert Session(path).status()["entries"] == 0


class TestBackendDiscovery:
    def test_explicit_python_wins(self, tmp_dir):
        exe = os.path.join(tmp_dir, "python.exe")
        open(exe, "w").close()
        assert backend.find_python(exe) == exe

    def test_missing_explicit_python_raises_with_a_fix(self, tmp_dir):
        with pytest.raises(RuntimeError) as exc:
            backend.find_python(os.path.join(tmp_dir, "nope.exe"))
        assert "config set python" in str(exc.value)

    def test_newton_lab_needs_sim_py(self, tmp_dir):
        with pytest.raises(RuntimeError) as exc:
            backend.find_newton_lab(tmp_dir)
        assert "src/newton_lab/sim.py" in str(exc.value)

    def test_newton_lab_accepts_a_real_tree(self, tmp_dir):
        src = os.path.join(tmp_dir, "src", "newton_lab")
        os.makedirs(src)
        open(os.path.join(src, "sim.py"), "w").close()
        assert backend.find_newton_lab(tmp_dir) == tmp_dir

    def test_deps_may_be_empty(self, monkeypatch):
        # An interpreter that already has newton importable needs no deps
        # path, so this must not raise the way the other two do.
        monkeypatch.delenv(backend.ENV_DEPS, raising=False)
        monkeypatch.setattr(backend, "load_config", lambda: {})
        assert backend.find_deps(None) == ""

    def test_deps_explicit_wins(self):
        assert backend.find_deps("/somewhere") == "/somewhere"

    def test_check_never_raises(self, tmp_dir):
        report = backend.check(os.path.join(tmp_dir, "nope.exe"), None, tmp_dir)
        assert report["ok"] is False
        assert {p["setting"] for p in report["problems"]} >= {"python",
                                                              "newton_lab"}

    def test_check_reports_the_runner(self):
        report = backend.check(None, None, None)
        assert report["runner"].endswith(os.path.join("runner", "main.py"))
        assert report["runner_present"] is True


class TestEngineLogFolding:
    def test_only_notable_lines_survive(self):
        notes = backend._notes([
            "[out] Module newton.solvers load on device 'cuda:0' took 3.29 ms",
            "[out] nefc overflow - please increase njmax to 1164",
        ])
        assert notes == ["[out] nefc overflow - please increase njmax to 1164"]

    def test_repeats_collapse_with_a_count(self):
        # Verbatim from a real run: this is what an undersized contact buffer
        # prints, once per substep.
        line = ("[out] Number of Newton contacts (376) exceeded MJWarp limit "
                "(372). Increase nconmax.")
        notes = backend._notes([line] * 15)
        assert notes == [{"line": line, "count": 15}]

    def test_a_single_occurrence_stays_a_string(self):
        line = "[out] nefc overflow - please increase njmax to 66"
        assert backend._notes([line]) == [line]

    def test_order_is_preserved(self):
        first = "[out] warning one"
        second = "[out] nefc overflow"
        assert backend._notes([first, second, first]) == [
            {"line": first, "count": 2}, second,
        ]

    def test_log_lines_tag_each_stream(self):
        lines = backend._log_lines("out line\n", "err line\n")
        assert lines == ["[out] out line", "[err] err line"]

    def test_blank_lines_are_dropped(self):
        assert backend._log_lines("\n  \n", "") == []


class TestValueParsing:
    def _parse(self, text):
        from cli_anything.newton_lab.newton_cli import _parse_values
        return _parse_values(text)

    def test_integers(self):
        assert self._parse("8,16,32") == [8, 16, 32]

    def test_floats(self):
        assert self._parse("0.016,0.018") == [0.016, 0.018]

    def test_names(self):
        assert self._parse("mesh,ground,plane") == ["mesh", "ground", "plane"]

    def test_mixed_and_whitespace(self):
        # The field name does not decide the type - `size` takes floats and
        # `floor` takes names - so each value is typed on its own.
        assert self._parse(" 8 , 0.5 , mesh ,") == [8, 0.5, "mesh"]
