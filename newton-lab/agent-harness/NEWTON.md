# Newton: Project-Specific Analysis & SOP

## Architecture Summary

Newton is NVIDIA's GPU physics engine, built on Warp. It has no GUI and no CLI
of its own - it is a Python library whose "interface" is a `ModelBuilder`, a
`Model`, a solver, and a stepping loop written by hand each time.

That is why this harness looks different from the others in this repo. There is
no project file to manipulate and no headless renderer to invoke. The GUI being
replaced is **the throwaway script**: the twenty lines someone writes to answer
one question, gets subtly wrong, and then reasons from.

```
newton-lab-cli  (ordinary Python 3.10+, click, prompt_toolkit)
     |
     |  one JSON request in, one JSON result out, per command
     v
runner/main.py  (Blender's python.exe - the ONLY interpreter with newton)
     |
     |  loads Newton Lab's sim.py by path, with bpy and bmesh stubbed
     v
newton_lab.sim  ->  newton 1.6.0.dev0  ->  warp 1.16.0  ->  CUDA / CPU
```

### Why Blender's Python

warp and mujoco are pinned to platform and Python ABI. On this kind of machine
newton lives in a deps directory that a Blender add-on's Install Dependencies
wrote, and it is loaded by the interpreter Blender ships. A newton installed
anywhere else is a *different engine*, and a measurement taken against it says
nothing about a bake.

So Blender's Python is the "real software" this harness invokes, in exactly the
sense the SOP means. It is a hard dependency. There is no fallback.

### Why it drives Newton Lab's `sim.py` rather than newton directly

`sim.py` is 4000 lines of measured knowledge about how this engine actually
behaves, and its module-level functions are already bpy-free and already proven
by `tests/verify_sim.py`. Reimplementing any of it here would produce a harness
that measures something a bake never does.

Two pieces in particular are load-bearing:

- **`sim.make_pipeline(newton, model)`.** newton declares no constant default
  for `rigid_contact_max` - it estimates one per model, and for a single box on
  a ground plane the estimate is **1000**. The add-on sizes it to
  `max(16384, bodies * 512)`. An overflowed contact buffer does not raise: it
  prints a warning and DROPS contacts, so the symptom is a body passing through
  something it should have hit. A harness that built its own pipeline would
  produce confident findings about a buffer nobody uses.
- **`sim.call_flexible`.** It drops keywords a build does not accept, and logs
  each drop at WARNING on the `newton_lab` logger. The runner attaches a
  handler to that logger for the whole process and every result carries
  `dropped_keywords`.

### The JSON channel is a file, not stdout

warp reports an undersized MuJoCo buffer with a `wp.printf` **from inside a
kernel**:

```
nefc overflow - please increase njmax to 1164
```

That is written at the C level onto the process's real stdout. No
`contextlib.redirect_stdout` inside Python can see it. So:

- the runner writes its result to a file named by `--out`;
- stdout and stderr stay free for the engine, and the front end captures both
  pipes as `engine_log`;
- notable lines are lifted into `engine_notes`, de-duplicated with counts -
  the overflow prints once per substep, and the one line that differs is the
  one carrying the `njmax` that would have worked.

This is the single most important structural decision in the harness. Without
it the most actionable diagnostic the engine produces is invisible.

## Command Groups

| Group | Answers |
|---|---|
| `info` | what is installed, which solvers construct, what GeoTypes and JointTypes exist, what MuJoCo can map, what the sizing constants are |
| `signature` | what keywords any newton API accepts, and which of yours would be silently dropped |
| `scene` | build N bodies over a floor of a chosen kind, step it, report retention / lowest z / non-finite frame / buffers / time |
| `probe` | one physical question with an ideal to compare against: resting height, rebound |
| `config`, `session` | where the three settings are; the measurement history |

### The scene model

`--floor` is the parameter that matters most, because the five kinds are not
five spellings of the same thing and the difference does not look like a floor
difference on screen:

| kind | what it is | what it is for |
|---|---|---|
| `ground` | newton's analytic half-space | the reference. Holds a pile; holds small props |
| `plane` | a finite analytic plane | same contact, placeable - one per storey |
| `mesh` | an exact triangle surface | what a Blender COLLIDER gets by default, and the one that loses bodies |
| `box` | a genuine solid slab, top face at z=0 | separates "surface vs solid" from "plane vs box" |
| `none` | nothing | free fall, to confirm a retention number is about the floor |

`--layout` decides how the bodies arrive: `grid` is one sparse layer where each
body hits independently, `column` stacks them so they settle all at once (one of
the two things that reliably drives a scene non-finite), `spread` is a wide
scatter for contact pressure without stacking.

### The contact generator, and the size floor

This is the live question the harness was built around, and `sim.py` changed
underneath it during development (see "sim.py moved" below).

MuJoCo's own contact generation handles small props far better than newton's
pipeline does. But MuJoCo compiles mesh geoms through a convex-hull path that
**refuses a planar vertex cloud and raises**. A Blender Plane tagged COLLIDER is
exactly planar. And the mode is per SOLVER, not per shape - so one flat collider
anywhere forces the whole scene onto newton's contacts, and with it newton's
size floor.

`--contacts auto` asks the floor geometry through `tags.mesh_is_planar`, which
is newton's own test mirrored, so it makes the same decision a bake makes.
`--contacts mujoco` and `--contacts newton` force it, because a forced A/B is
the only way to attribute a result to the generator rather than to the collider.

## Rendering Gap: none, and a different gap instead

There is no render step here, so the classic gap does not apply. The gap that
does is **the reporting gap**: an engine that fails silently produces results
that look like answers. Everything in this harness that looks like extra
plumbing exists to close it -

- `dropped_keywords` on every result, not just the ones that build something
- `engine_notes` off the real subprocess pipes, with counts
- `buffers.mujoco` read off `mjw_data` AFTER construction, because newton
  raises a too-small value and mujoco_warp rounds it again
- `buffers.mujoco_overflow` decoded from mujoco_warp's `OverflowType` bitmask,
  which survives where the printf can be lost
- `run.contacts`, asked of `sim.mujoco_contact_mode` directly
- `solver_build.path`, saying whether the solver came through `sim.make_stepper`
  or was built here for a buffer override, with the exact kwargs

## Verification approach

Three layers, matching what Newton Lab itself does:

1. **`test_core.py`** - the scene spec, sweeps, session, backend discovery and
   log folding, in an ordinary Python. 51 tests, under a second.
2. **`test_full_e2e.py`** - the real engine through the installed `newton-lab-cli`.
   29 tests, ~4 minutes. **Does not skip when the engine is missing.**
3. **By hand** - the REPL, and anything where the number matters more than the
   assertion.

The E2E physics assertions are deliberately tight where the engine is exact (a
sphere rests within 1% of its radius on the analytic ground) and are otherwise
comparisons between two runs, never a single absolute.

## What the harness found on its first day

Recorded here because they are measurements against a specific build, and the
first thing anyone will want to know is whether they still hold. All were taken
2026-08-26 on newton 1.6.0.dev0 / warp 1.16.0 / mujoco 3.11.0, `cuda:0`.

A sibling harness - `newton_claims`, which re-measures CLAUDE.md's own
assertions - was working the same ground the same day and got three
corrections committed as `ab8fa05`. Where these overlap, that is noted. Numbers
2 and 3 below were taken **after** that commit and disagree with part of it;
that is a reconciliation to do, not a verdict.

### 1. `make_stepper` built a warning and threw it away

The `planar_colliders` change added at 11:50 appended its note to a local
`warnings` list, then returned only the warnings `select_solver` produced. On
the single-solver path - every rigid-only and every cloth-only scene - the note
was discarded. Measured: a 12-body MuJoCo scene on a flat mesh floor reported
`warnings: []` while losing 12 of 12 bodies.

**Fixed in `sim.py` at 12:11 the same day** (`warnings += warns`, and both
returns now carry `warnings`), and committed with the change it belonged to.
`run.contacts` in this harness asks `sim.mujoco_contact_mode` directly, so it
reports the decision whether or not `make_stepper` hands the note back.

### 2. Bounce under MuJoCo injects energy, and `sim.py`'s calibration no longer holds

`sim.py` maps restitution onto a MuJoCo contact `dampratio` with
`d = exp(-3e)`, floored at 0.10 because "0.05 diverged" - measured against
newton 1.5.0. On 1.6.0.dev0 the divergence has moved up into the usable range.

A 0.2 m radius sphere dropped 1 m onto the analytic ground, `probe bounce`:

```
restitution   dampratio   rebound      elastic ideal   ratio
0.0           1.000        +0.000       0.000           -
0.3           0.407        +0.161       0.090           1.79
0.5           0.223        +0.374       0.250           1.50
0.6           0.165        +2.333       0.360           6.48
0.7           0.122       +10.134       0.490          20.68
0.8           0.100       +24.909       0.640          38.92
```

Below 0.5 it is over-bouncy but bounded. From 0.6 up it is energy injection:
the ball ends metres above where it was dropped from. `MUJOCO_DAMPRATIO_FLOOR`
of 0.10 was chosen as the last stable value on 1.5.0 and is no longer stable in
that sense on this build - it does not go non-finite, it gains energy, so
nothing reports it.

At restitution 0.8 `sim.py` emits *"Bounce was capped. MuJoCo goes non-finite
below a contact dampratio of 0.10, so the bounciest value that is stable is
about 0.77"*. The cap is applied and the run is finite; the capped value is what
produced the 24.9 m rebound. So the warning is about the wrong failure.

**SolverXPBD, which `sim.restitution_warning` names as the bounce solver,
delivers none.** Same sphere, same drop, `enable_restitution=True`:

```
restitution   rebound    elastic ideal   ratio
0.0           +0.000     0.000            -
0.4           +0.000     0.160           0.00
0.8           +0.008     0.640           0.01
```

It settles flat at exactly its 0.200 radius and stays there. Held across six
scene variations - radius 0.1 and 0.2, drop 0.5 and 1.0, floors ground / plane
/ box, 8 and 32 substeps - with rebound between 0.000 and 0.008 m every time.
`enable_restitution` is accepted by this build (not dropped) and
`select_solver` sets it, so the flag reaches the solver; it is applied and
ineffective for rebound HEIGHT, not absent.

Both re-measured against `sim.py` as committed at `ab8fa05`, which is after
`f780494` "Bounce works now, under both MuJoCo and XPBD". A 0.008 m rebound is
a small nonzero exit velocity, so a measurement asking only "does it bounce at
all" would reproduce that commit's claim and these numbers at once. The
disagreement is about magnitude: 1% of the elastic ideal for XPBD, 3900% for
MuJoCo at the same restitution.

### 3. The VBD mesh-contact size floor is ~2.5x lower than recorded

`sim.MESH_CONTACT_MIN_SIZE` records `SolverVBD: 0.040`. Measured here, 12 boxes
in one sparse layer dropped 0.25 m onto a flat mesh floor at 8 substeps:

```
SolverVBD     8 mm -> 0/12    10 mm -> 0/12    12 mm -> 0/12
             16 mm -> 12/12   26 mm -> 12/12   40 mm -> 12/12
SolverMuJoCo 16 mm -> 0/12    18 mm -> 12/12   (matches the recorded 0.017)
```

So on 1.6.0.dev0 the VBD threshold sits between 12 and 16 mm, not 40. The
MuJoCo figure is unchanged, and both numbers are for a **planar** mesh floor -
the only case where the floor exists at all.

`small_prop_warning` gained a `planar_colliders` escape hatch in commit
`ab8fa05`, so a scene whose mesh colliders are all solid now gets no warning
regardless of the constant. Where the warning does still fire, it is
conservative by more than double for VBD - it names props that hold. That is
the safe direction to be wrong in, and the constant is still stale.

### 4. `njmax` and `nconmax` are accepted, and reach the engine

`signature solvers.SolverMuJoCo --accepts njmax,nconmax` reports both accepted
on this build, and a 48-body scene shows `njmax` = 49152 =
`contact_capacity * 2`, exactly what `sim.select_solver` asks for. So an nefc
overflow on this engine is **not** a dropped keyword.

`nconmax` does not survive as itself: mujoco_warp turns the per-world request
into `naconmax`, an all-worlds total, and rounds it to its own valid sizes.
Requesting 64 produced 372. Asking the live `mjw_data` for "nconmax" gets
nothing, which reads as if the setting never arrived.

## sim.py moved during development

`C:\_git\NewtonLab\src\newton_lab\sim.py` was edited at **11:50 on 2026-08-26**,
mid-session, adding `mujoco_contact_mode()` and a `planar_colliders=` keyword to
`make_stepper`. Measurements taken before that time ran against a `sim.py` that
could not choose a contact generator at all.

The runner therefore calls `make_stepper` **through `sim.call_flexible`**, so an
older `sim.py` drops `planar_colliders` and says so in `dropped_keywords`
instead of raising a `TypeError` that names nothing useful. Any result carrying
that drop was measured against a build that could not make the decision.

## Package name collision

An unrelated harness at `C:\_git\newton_zhao\agent-harness` also declares the
distribution `cli-anything-newton-lab`, the console script `cli-anything-newton-lab`,
and the Python package `cli_anything.newton_lab`. The two cannot coexist in one
interpreter - the namespace package path collides regardless of distribution
name - and installing this one displaced it.

To go back: `pip install -e C:/_git/newton_zhao/agent-harness`.

The two target the same engine through entirely different architectures: that
one expects newton installed into the CLI's own interpreter; this one drives
Blender's, through Newton Lab's `sim.py`. Which should own the name is not a
decision this harness can make for you.

## Directory layout

```
newton-lab/agent-harness/
├── NEWTON.md                      this file
├── setup.py                       cli-anything-newton-lab, entry points
│                                    cli-anything-newton-lab and newton-lab-cli
├── examples/                      shell workflows, runnable as written
└── cli_anything/                  namespace package - NO __init__.py
    └── newton/
        ├── newton_cli.py          click groups + REPL
        ├── README.md              how to run it
        ├── core/                  pure Python, no engine
        │   ├── scene.py             the scene spec, validation, sweeps
        │   └── session.py           the measurement history
        ├── utils/
        │   ├── newton_backend.py    finds Blender's Python, runs the runner
        │   └── repl_skin.py         verbatim from cli-anything-plugin
        ├── runner/                NOT a package: executed by absolute path
        │   ├── main.py              request in, result out
        │   ├── boot.py              loads sim.py with bpy stubbed
        │   ├── geom.py              plain-array test geometry
        │   ├── run_info.py
        │   ├── run_signature.py
        │   ├── run_scene.py
        │   └── run_probe.py
        ├── skills/SKILL.md
        └── tests/
            ├── TEST.md
            ├── test_core.py
            └── test_full_e2e.py
```

`runner/` has **no `__init__.py` and is never imported as
`cli_anything.newton_lab.runner`**. Doing so would put a directory named `newton` on
the import path under Blender's Python and shadow the real engine module. It is
executed by absolute path and puts its own directory on `sys.path`, so
`import boot` resolves and `import newton` still finds the engine.
