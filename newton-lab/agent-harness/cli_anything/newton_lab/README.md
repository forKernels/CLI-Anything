# newton-lab-cli

A command-line interface to an installed **NVIDIA Newton** physics build, for
agents and for people who are tired of writing a throwaway script to answer one
question.

Newton's API moves between versions and its failures are quiet:

- a keyword a build does not accept is **dropped**, not refused, so the call
  succeeds and the setting never arrives;
- an overflowed contact buffer **warns and drops contacts** rather than raising,
  so the symptom is a body passing through something it should have hit;
- "it fell through the floor" has at least four distinct causes that look
  identical on screen and are cured by different things.

None of that is visible without running the engine and comparing two runs. This
CLI makes both cheap.

## What it needs

Three things, and it will tell you which one is missing:

| Setting | What it is | Default |
|---|---|---|
| `python` | Blender's `python.exe` - the interpreter that has newton and warp | searched for under the usual Blender install paths |
| `deps` | the directory Install Dependencies wrote newton, warp and mujoco into | none (fine if newton is already importable) |
| `newton_lab` | the Newton Lab repository root, whose `src/newton_lab/sim.py` drives the engine | `C:\_git\NewtonLab`, then `~/NewtonLab` |

Newton is **not** installed into the interpreter running this CLI, and must not
be. The build that matters is the one a Blender add-on loads, in the
interpreter that loads it. `newton-lab-cli` runs an ordinary Python for the command
line and drives Blender's Python as a subprocess for the physics.

```bash
pip install -e .

newton-lab-cli config set python "C:\Program Files\Blender Foundation\Blender 5.2\5.2\python\bin\python.exe"
newton-lab-cli config set deps "C:\_git\blender_deps"
newton-lab-cli config set newton_lab "C:\_git\NewtonLab"

newton-lab-cli info check          # is any of that wrong? runs no simulation
```

Each is also `--python` / `--deps` / `--newton-lab`, or `NEWTON_CLI_PYTHON`,
`NEWTON_CLI_DEPS`, `NEWTON_CLI_NEWTON_LAB`.

## Why it drives Newton Lab's `sim.py`

Because that is the layer a bake actually uses, and a copy of it would drift.
Two things in particular are not optional:

- **`sim.make_pipeline(newton, model)`, never `newton.CollisionPipeline(model)`.**
  The add-on sizes the rigid contact buffer to `max(16384, bodies * 512)`.
  newton declares no constant default - it estimates one per model, and for a
  single box on a ground plane the estimate is 1000. An overflowed buffer
  silently drops contacts, so a harness that builds its own pipeline measures a
  *different* engine than a bake does and produces findings about nothing real.
  `newton-lab-cli info constants` reports both numbers side by side.
- **`sim.call_flexible`** reports what a build would not accept. Those reports
  ride out in every result under `dropped_keywords`.

## Command groups

### `info` - what is installed

```bash
newton-lab-cli info check          # can the CLI reach the engine at all
newton-lab-cli info all --json     # everything below in one round trip
newton-lab-cli info versions       # newton, warp, mujoco, mujoco_warp, and whether
                               #   the loaded newton is the bundled one
newton-lab-cli info devices        # every device warp can use
newton-lab-cli info solvers        # which solvers CONSTRUCT, each against a model
                               #   it will accept
newton-lab-cli info capabilities   # cloth CCD, triangle-triangle contact, MuJoCo
newton-lab-cli info geotypes       # newton's GeoType enum, with values
newton-lab-cli info mujoco-geoms   # which GeoTypes SolverMuJoCo can map
newton-lab-cli info constants      # the buffer and threshold constants a result
                               #   has to be read against
newton-lab-cli info deps           # what pip put in the deps directory, with sizes
```

`info solvers` builds each solver against a model it will accept - coloured for
VBD, attribute-registered for Style3D, particle-bearing for MPM - so
`constructs: false` means the *build* cannot do it, not that the throwaway model
was unprepared.

### `signature` - what keywords exist

```bash
newton-lab-cli signature solvers.SolverMuJoCo --accepts njmax,nconmax
newton-lab-cli signature ModelBuilder.add_shape_box --accepts density,mu,restitution
newton-lab-cli signature Mesh.build_sdf
newton-lab-cli signature --list
```

`--accepts` answers the question that matters at a call site: *would this
keyword reach the engine, or would `call_flexible` drop it?* The second example
reports all three as `would_be_dropped` - they live on `ShapeConfig`, and
passing them to `add_shape_box` is exactly the defect that left every prop using
newton's default density for a whole release.

### `scene` - build it, step it, measure it

```bash
newton-lab-cli scene --bodies 48 --size 0.1 --layout column --floor ground
newton-lab-cli scene --bodies 12 --size 0.016 --floor mesh --sweep floor \
                 --values mesh,ground,plane,box
newton-lab-cli scene --bodies 48 --njmax 65536 --nconmax 32768
```

Reports retention, the lowest z reached, the frame a run went non-finite, the
contact and constraint buffers **as MuJoCo actually allocated them**, which
buffers overflowed, and wall time.

Floor kind is the parameter that matters most and the one nobody varies by hand:

| `--floor` | What it is |
|---|---|
| `ground` | newton's analytic half-space. Infinite, exact, holds a pile |
| `plane` | a finite analytic plane - placeable, so one per storey |
| `mesh` | an exact triangle surface. The default a Blender COLLIDER gets, and the one that loses bodies. Flat unless given `--floor-thickness` |
| `box` | a genuine solid slab, top face at z=0 |
| `none` | nothing - free fall, for confirming a retention number is about the floor |

**`--floor-thickness` is the one to try first**, and it is a property of the
mesh floor rather than a separate kind. A FLAT mesh collider is refused by
MuJoCo's contact generator, which drops the whole scene onto newton's pipeline
and its size floor; a solid one is accepted. Measured, 32 boxes at 16 mm, only
the thickness varying:

```
 thickness  planar  generator   retained     mean z
         0    True     newton      0/32     -15.9721
      0.05   False     mujoco     32/32      +0.0031
       0.2   False     mujoco     32/32      +0.0029
```

`--floor box` does not answer this: it is an analytic primitive through
`sim.add_box_collider`, so it tests whether a SOLID helps, not whether a solid
MESH does - which is the question a Solidify modifier asks.

**Use `--sweep`.** A single run answers almost nothing here:

```bash
# is it flat?            thickness, and nothing else, decides the generator
newton-lab-cli scene --floor mesh --size 0.016 --bodies 32 \
    --sweep floor_thickness --values 0,0.05,0.2
# is it tunnelling?      substeps cure tunnelling and nothing else
newton-lab-cli scene --floor mesh --size 0.016 --sweep substeps --values 8,16,32
# is it the size floor?  below a threshold, nothing helps but scale
newton-lab-cli scene --floor mesh --sweep size --values 0.016,0.018,0.026
# is it the collider?    the same bodies on four different floors
newton-lab-cli scene --size 0.016 --sweep floor --values mesh,ground,plane,box
```

A value the ENGINE refuses becomes a row carrying its error rather than ending
the run - forcing `--contacts mujoco` onto a flat mesh floor is correctly
refused, and that refusal is worth nothing without the rows either side of it.
The result carries `ran` and `refused`; the exit code is non-zero only when
nothing ran at all. A value that fails VALIDATION is still fatal, and is caught
before any run starts.

### `probe` - one question, one number

```bash
newton-lab-cli probe rest   --shape SPHERE --size 0.4 --floor ground
newton-lab-cli probe bounce --shape SPHERE --size 0.4 --restitution 0.8 --drop 1.0
```

`rest` reports the settled height against the ideal (half the body's size), with
a signed error, so sinking and floating are distinguishable. `bounce` reports
the rebound against the elastic ideal (`restitution^2` of the drop height) and
the ratio between them, so "the control does nothing" and "the control does far
too much" are also distinguishable - both happen on this engine.

### `config` and `session`

```bash
newton-lab-cli config set python <path>     # python | deps | newton_lab
newton-lab-cli config get
newton-lab-cli session history -n 10        # the measurement history
```

## For agents

1. **Always pass `--json`.** The human path prints one summary line; the JSON is
   the whole result.
2. **Read `dropped_keywords` on every result.** A dropped keyword is how a
   Newton API change announces itself, and it is silent everywhere else.
3. **Read `engine_notes`.** Warp reports an undersized buffer with a `printf`
   from inside a kernel. It lands on the subprocess's real stdout, no redirect
   inside Python can catch it, and it carries the `njmax` that would have
   worked. Repeats are collapsed with a count.
4. **Read `run.contacts`.** It says which contact generator the scene got and
   why, which decides the mesh-contact size floor.
5. **Never report a single run as a finding.** Sweep the parameter that would
   distinguish the causes, and compare.
6. Exit code is 0 for success, non-zero otherwise; errors are JSON on stdout
   under `--json` and plain text on stderr otherwise.

## Running the tests

```bash
python -m pytest cli_anything/newton_lab/tests/test_core.py -q        # no engine
python -m pytest cli_anything/newton_lab/tests/test_full_e2e.py -v -s # real engine
```

The E2E suite **does not skip** when the engine is missing. See `tests/TEST.md`.

## REPL

`newton-lab-cli` with no subcommand enters an interactive session with history and
completion. `help` lists the commands.
