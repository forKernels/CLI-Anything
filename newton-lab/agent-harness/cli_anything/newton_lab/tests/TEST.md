# newton-lab-cli Harness - Test Plan and Results

## Test Inventory Plan

| File | Test Classes | Planned | Focus |
|------|--------------|---------|-------|
| `test_core.py` | 5 | 34 | Scene spec, sweeps, session, backend discovery, note folding. No engine. |
| `test_full_e2e.py` | 5 | 20 | The real newton 1.6.0.dev0 under Blender's Python, plus CLI subprocess runs. |
| **Total** | **10** | **54** | |

`test_core.py` runs in any Python with click installed. `test_full_e2e.py`
requires Blender's Python, the deps directory and the Newton Lab checkout, and
**does not skip when they are missing** - the engine is a hard dependency and a
test suite that passes without it is worse than none.

## Unit Test Plan (`test_core.py`)

### `core/scene.py` - the scene specification

- `build()` fills every default
- `build()` overrides only what is passed, ignoring `None` (click's "not given")
- `build()` RAISES on an unknown setting rather than ignoring it - the same
  failure mode as a dropped newton keyword, and the reason unknown keys are not
  silently accepted
- case folding: `--shape sphere`, `--floor MESH`, `--solver mujoco`
- every invalid enum value raises `SpecError` naming the allowed set
- numeric guards: bodies < 1, size <= 0, frames < 1, substeps < 1, fps <= 0,
  restitution outside 0-1
- `sweep()` produces one validated spec per value and leaves the original alone
- `sweep()` on an unknown field raises
- `summarise()` renders both the held case and the non-finite case

### `core/session.py` - the measurement history

- `record()` appends and persists
- history is capped at `MAX_ENTRIES`
- `history(limit=)` returns the newest entries
- `status()` reports count and last command
- a corrupt session file loads as empty rather than raising
- `save()` stages and renames, so a partial write cannot be read back

### `utils/newton_backend.py` - finding the engine

- `find_python` prefers the explicit argument over the environment and config
- `find_python` raises with an install instruction when nothing is found
- `find_newton_lab` rejects a directory with no `src/newton_lab/sim.py`
- `find_deps` returns "" rather than raising - an interpreter that already has
  newton needs no deps path
- `check()` never raises and names every missing setting
- `_notes()` keeps only the notable lines
- `_notes()` collapses repeats WITH a count - a contact overflow prints once
  per substep and buries the one line that differs
- `_log_lines()` tags stdout and stderr separately

### CLI wiring

- `--json` is accepted on the group, not on each command
- `scene` rejects `--sweep` without `--values` and vice versa
- `_parse_values` types each value independently (`8,16` -> ints,
  `mesh,ground` -> strings, `0.5` -> float)

## E2E Test Plan (`test_full_e2e.py`)

Every one of these invokes the real engine.

### `TestEngineReachable`
- `info check` reports ok and names the interpreter
- `info versions` returns newton, warp, mujoco and mujoco_warp versions
- the newton that loads is the one at the configured deps path

### `TestIntrospection`
- `info solvers` constructs every solver in the build, each against a model it
  will accept
- `info geotypes` returns newton's own enum with values
- `info mujoco-geoms` lists the GeoTypes SolverMuJoCo maps
- `signature solvers.SolverMuJoCo --accepts njmax,nconmax` reports both accepted
- `signature ModelBuilder.add_shape_box --accepts density,mu,restitution`
  reports all three as WOULD BE DROPPED - they live on ShapeConfig
- an unresolvable target reports which name failed and suggests near ones

### `TestPhysics` - real simulation, real numbers
- a sphere dropped on the analytic ground rests within 1% of its radius
- 12 bodies at 100 mm on the ground plane: 12/12 retained, finite
- the mesh-contact size floor reproduces: 16 mm loses everything on a flat mesh
  floor, 18 mm holds
- substeps 8 and 32 give the same outcome at 16 mm, which is what rules out
  tunnelling as the cause
- a solid box floor holds 16 mm bodies that a flat mesh floor loses

### `TestBuffers` - the contact and constraint buffers
- a default run reports `njmax` = `contact_capacity * 2` as MuJoCo allocated it
- `--njmax 64 --nconmax 64` drives a scene that otherwise holds to 0 retention
- that run reports `mujoco_overflow.kinds == ["NEFC"]`
- the warp kernel printf reaches `engine_notes`, de-duplicated with counts
- `--njmax` on a non-MuJoCo scene is reported as ignored, not silently dropped

### `TestCLISubprocess`
- `--help` exits 0
- `--json info versions` is parseable JSON
- `--json scene ...` is parseable JSON with the documented top-level keys
- a bad `--floor` value exits non-zero with a message naming the allowed set
- `--sweep` runs once per value and reports each

## Realistic Workflow Scenarios

### Scenario 1: "my props fall through the floor"
- **Simulates**: the single most common support question on this engine, which
  has four distinct causes that look identical.
- **Operations**: `scene --sweep substeps` (rules out tunnelling) ->
  `scene --sweep size` (finds the size floor) ->
  `scene --sweep floor` (identifies the collider as the cause).
- **Verified**: substeps change nothing, 18 mm holds where 16 mm does not, and
  ground/plane/box hold where a flat mesh does not.

### Scenario 2: "the solver went non-finite on a 48-body scene"
- **Simulates**: an nefc overflow being mistaken for a solver failure.
- **Operations**: `scene --bodies 48` at default buffers, then the same scene
  at a deliberately small `--njmax`, comparing `mujoco_overflow`.
- **Verified**: the default holds 48/48 with no overflow flag; the small buffer
  loses 48/48 with `NEFC` set and the printf naming the njmax that would work.

### Scenario 3: "does this keyword still exist"
- **Simulates**: writing a call against a newton whose API has moved.
- **Operations**: `signature <target> --accepts <keywords>`.
- **Verified**: `would_be_dropped` names exactly the keywords `call_flexible`
  would discard, so a caller learns it before the setting silently vanishes.

### Scenario 4: "is bounce real on this build"
- **Simulates**: a user setting restitution and seeing nothing, or too much.
- **Operations**: `probe bounce` swept across restitution under MuJoCo and XPBD.
- **Verified**: the rebound is measured against the elastic ideal and the ratio
  reported, so "the control does nothing" and "the control does far too much"
  are distinguishable.

---

## Test Results

Run 2026-08-26 against **newton 1.6.0.dev0 / warp 1.16.0 / mujoco 3.11.0**,
device `cuda:0`, on Newton Lab's `sim.py` as of 12:11 that day.

```
$ python -m pytest cli_anything/newton_lab/tests/test_core.py -v --tb=no
TestSceneSpec::test_build_fills_every_default PASSED
TestSceneSpec::test_overrides_apply PASSED
TestSceneSpec::test_none_means_not_given PASSED
TestSceneSpec::test_unknown_setting_raises PASSED
TestSceneSpec::test_case_folding PASSED
TestSceneSpec::test_bad_enum_raises_naming_the_set[floor-carpet] PASSED
TestSceneSpec::test_bad_enum_raises_naming_the_set[shape-TORUS] PASSED
TestSceneSpec::test_bad_enum_raises_naming_the_set[layout-pile] PASSED
TestSceneSpec::test_bad_enum_raises_naming_the_set[solver-KAMINO] PASSED
TestSceneSpec::test_bad_enum_raises_naming_the_set[contacts-both] PASSED
TestSceneSpec::test_numeric_guards[kwargs0] PASSED
TestSceneSpec::test_numeric_guards[kwargs1] PASSED
TestSceneSpec::test_numeric_guards[kwargs2] PASSED
TestSceneSpec::test_numeric_guards[kwargs3] PASSED
TestSceneSpec::test_numeric_guards[kwargs4] PASSED
TestSceneSpec::test_numeric_guards[kwargs5] PASSED
TestSceneSpec::test_numeric_guards[kwargs6] PASSED
TestSceneSpec::test_numeric_guards[kwargs7] PASSED
TestSceneSpec::test_restitution_bounds_are_inclusive PASSED
TestSceneSpec::test_sweep_produces_one_spec_per_value PASSED
TestSceneSpec::test_sweep_does_not_mutate_the_base PASSED
TestSceneSpec::test_sweep_validates_each_value PASSED
TestSceneSpec::test_sweep_unknown_field_raises PASSED
TestSummarise::test_held PASSED
TestSummarise::test_nonfinite PASSED
TestSummarise::test_partial_loss PASSED
TestSession::test_record_and_persist PASSED
TestSession::test_status_names_the_last_command PASSED
TestSession::test_history_limit_returns_newest PASSED
TestSession::test_entries_are_capped PASSED
TestSession::test_corrupt_file_loads_empty PASSED
TestSession::test_save_leaves_no_staging_file PASSED
TestSession::test_clear PASSED
TestBackendDiscovery::test_explicit_python_wins PASSED
TestBackendDiscovery::test_missing_explicit_python_raises_with_a_fix PASSED
TestBackendDiscovery::test_newton_lab_needs_sim_py PASSED
TestBackendDiscovery::test_newton_lab_accepts_a_real_tree PASSED
TestBackendDiscovery::test_deps_may_be_empty PASSED
TestBackendDiscovery::test_deps_explicit_wins PASSED
TestBackendDiscovery::test_check_never_raises PASSED
TestBackendDiscovery::test_check_reports_the_runner PASSED
TestEngineLogFolding::test_only_notable_lines_survive PASSED
TestEngineLogFolding::test_repeats_collapse_with_a_count PASSED
TestEngineLogFolding::test_a_single_occurrence_stays_a_string PASSED
TestEngineLogFolding::test_order_is_preserved PASSED
TestEngineLogFolding::test_log_lines_tag_each_stream PASSED
TestEngineLogFolding::test_blank_lines_are_dropped PASSED
TestValueParsing::test_integers PASSED
TestValueParsing::test_floats PASSED
TestValueParsing::test_names PASSED
TestValueParsing::test_mixed_and_whitespace PASSED

51 passed in 0.89s
```

```
$ CLI_ANYTHING_FORCE_INSTALLED=1 python -m pytest \
      cli_anything/newton_lab/tests/test_full_e2e.py -v -s
[_resolve_cli] Using installed command:
    C:\Users\DiscoKid\AppData\Local\Programs\Python\Python312\Scripts\newton-lab-cli.EXE
[engine] python:     C:\Program Files\Blender Foundation\Blender 5.2\5.2\python\bin\python.exe
[engine] deps:       C:/_git/blender_deps
[engine] newton_lab: C:\_git\NewtonLab

TestEngineReachable::test_info_check_is_ok PASSED
TestEngineReachable::test_versions PASSED
TestEngineReachable::test_newton_loaded_from_the_configured_deps PASSED
TestEngineReachable::test_capabilities_are_booleans PASSED
TestIntrospection::test_every_solver_constructs PASSED
TestIntrospection::test_geotypes_include_the_ones_the_addon_uses PASSED
TestIntrospection::test_mujoco_geom_mapping PASSED
TestIntrospection::test_mujoco_accepts_the_buffer_keywords PASSED
TestIntrospection::test_shape_material_keywords_would_be_dropped PASSED
TestIntrospection::test_shape_config_is_where_they_live PASSED
TestIntrospection::test_unresolvable_target_names_the_failure PASSED
TestIntrospection::test_list_of_well_known_targets PASSED
TestPhysics::test_a_sphere_rests_at_its_radius PASSED
TestPhysics::test_bodies_are_retained_on_the_ground_plane PASSED
TestPhysics::test_the_mesh_contact_size_floor PASSED
TestPhysics::test_substeps_do_not_rescue_the_size_floor PASSED
TestPhysics::test_a_solid_floor_holds_what_a_flat_mesh_loses PASSED
TestPhysics::test_free_fall_with_no_floor PASSED
TestBuffers::test_default_buffers_come_from_sim_contact_capacity PASSED
TestBuffers::test_a_starved_buffer_loses_everything_and_says_so PASSED
TestBuffers::test_the_kernel_printf_reaches_the_result PASSED
TestBuffers::test_override_on_a_non_mujoco_scene_is_reported_not_silent PASSED
TestCLISubprocess::test_help PASSED
TestCLISubprocess::test_scene_help_lists_the_buffer_flags PASSED
TestCLISubprocess::test_json_is_parseable_on_every_group PASSED
TestCLISubprocess::test_scene_json_has_the_documented_shape PASSED
TestCLISubprocess::test_a_bad_enum_exits_non_zero_naming_the_choices PASSED
TestCLISubprocess::test_sweep_runs_once_per_value PASSED
TestCLISubprocess::test_sweep_without_values_is_a_usage_error PASSED

29 passed in 256.29s (0:04:16)
```

### Summary Statistics

| Suite | Tests | Passed | Time | Engine |
|---|---|---|---|---|
| `test_core.py` | 51 | 51 | 0.89 s | none |
| `test_full_e2e.py` | 29 | 29 | 4 min 16 s | real newton 1.6.0.dev0 |
| **Total** | **80** | **80** | | |

Planned 54, wrote 80. The extra 26 are mostly parametrised guards on the scene
spec and on the engine-log folding, both of which turned out to have more edge
cases than the plan allowed for.

### Numbers the E2E suite printed

These are measurements, not just assertions, and they are the evidence behind
the claims in `README.md` and `NEWTON.md`:

```
capabilities                  ccd True, tri_tri True, mujoco True
sphere on analytic ground     resting_z 0.19963  ideal 0.2  error -0.00037
12 boxes at 100 mm on ground  12/12 retained, finite
mesh-contact size floor       16 mm -> 0/12 held     18 mm -> 12/12 held
substeps at 16 mm             8 -> 0/12   32 -> 0/12   (so NOT tunnelling)
48 bodies, default buffers    njmax 49152, rigid_contact_max 24576,
                              peak_contacts 592, no overflow
48 bodies, njmax/nconmax 64   0/48 retained, overflow kinds ['NEFC'],
                              engine says "increase njmax to 66 / 72 / 96..."
all nine solvers              construct, each against a model it accepts
```

### Coverage notes and gaps

Honest about what is NOT covered:

- **Cloth, soft bodies and fluid are not simulated by `scene`.** The scene
  builder is rigid-only. `info solvers` builds a cloth model and an MPM model
  to check those solvers construct, but nothing steps them. A cloth scene means
  stiffnesses, fabrics, pinning and a PC2 round trip - a much larger surface
  that belongs behind its own command group.
- **Joints, articulations and kinematic colliders are not exercised.**
  `sim.add_joint`, `sim.author_joint_coordinates` and `sim.refit_mesh` are all
  reachable from the runner but no command drives them.
- **`probe bounce` under MuJoCo is measured but not asserted.** The rebound
  ratio is far outside any sane band on this build, and writing an assertion
  would mean choosing a threshold for behaviour nobody has decided is correct
  yet. It is reported, not gated.
- **No multi-run determinism check.** Kamino is documented as not run-to-run
  deterministic, and MPM as behaving differently on a second bake in the same
  process. Nothing here measures that, so a differing number between two
  `scene` runs is not yet distinguishable from noise by the harness itself.
- **The REPL is smoke-tested, not asserted.** It is exercised by piping
  `help`, `info check`, `quit` into it; there is no automated REPL test.
- **Only one platform.** Windows 11, Blender 5.2's Python 3.13.13, CUDA. The
  macOS and Linux entries in `BLENDER_GLOB` are unverified guesses at where a
  Blender Python lives.
