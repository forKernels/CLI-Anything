---
name: "cli-anything-newton-lab"
description: >-
  Interrogate and exercise an installed NVIDIA Newton physics build - dump any
  API's accepted keywords, list what constructs, and run parameterised drop
  scenes that report retention, stability and the contact buffers the engine
  actually allocated.
---

# cli-anything-newton-lab

`newton-lab-cli` drives a real NVIDIA Newton build so an agent never has to write a
throwaway simulation script to answer one question.

It exists because Newton fails **quietly**:

- a keyword a build does not accept is **dropped**, not refused - the call
  succeeds and the setting never arrives;
- an overflowed contact buffer **warns and drops contacts** rather than raising;
- "it fell through the floor" has four distinct causes that look identical and
  are cured by different things.

None of that is visible from a single run.

## Installation

```bash
pip install cli-anything-newton-lab
```

**Prerequisites - all three are hard:**

| Setting | What | How to set |
|---|---|---|
| `python` | Blender's `python.exe`, the interpreter that has newton and warp | `newton-lab-cli config set python <path>` |
| `deps` | the directory holding newton, warp, mujoco | `newton-lab-cli config set deps <path>` |
| `newton_lab` | the Newton Lab repo root, whose `src/newton_lab/sim.py` drives the engine | `newton-lab-cli config set newton_lab <path>` |

Also `--python` / `--deps` / `--newton-lab`, or `NEWTON_CLI_PYTHON`,
`NEWTON_CLI_DEPS`, `NEWTON_CLI_NEWTON_LAB`.

Newton is **not** installed into the interpreter running the CLI, and must not
be. The build that matters is the one Blender loads.

**First call, always:**

```bash
newton-lab-cli --json info check     # runs no simulation; names any wrong setting
```

## Command Groups

### info - what is installed

| Command | Description |
|---|---|
| `info check` | Can the CLI reach the engine at all |
| `info all` | Everything below in one round trip |
| `info versions` | newton, warp, mujoco, mujoco_warp; whether the loaded newton is the bundled one |
| `info devices` | Every device warp can use |
| `info solvers` | Which solvers CONSTRUCT, each against a model it will accept |
| `info capabilities` | Cloth CCD, triangle-triangle contact, MuJoCo |
| `info geotypes` | newton's GeoType enum, with values |
| `info jointtypes` | newton's JointType enum, with values |
| `info mujoco-geoms` | Which GeoTypes SolverMuJoCo maps onto a MuJoCo geom |
| `info constants` | Buffer and threshold constants a result must be read against |
| `info deps` | What pip put in the deps directory, with sizes |

### signature - what keywords exist

| Command | Description |
|---|---|
| `signature <dotted.path>...` | Accepted keywords, defaults, required args |
| `signature <path> --accepts a,b` | Would these keywords reach the engine, or be DROPPED |
| `signature --list` | Well-known targets |

### scene - build it, step it, measure it

| Flag | Description |
|---|---|
| `--bodies N` | How many props [1] |
| `--shape` | BOX, SPHERE, CAPSULE, CYLINDER, ELLIPSOID, MESH, HULL [BOX] |
| `--size M` | Prop size in metres [0.1] |
| `--layout` | grid (sparse layer), column (stacked), spread [grid] |
| `--floor` | ground, plane, mesh, box, none [ground] |
| `--floor-thickness M` | thickness for a `mesh` floor [0, flat]. Above zero it is a solid box mesh, which MuJoCo's contact generator accepts where it REFUSES a flat one |
| `--solver` | AUTO, VBD, MUJOCO, XPBD, STYLE3D [MUJOCO] |
| `--contacts` | auto, mujoco, newton - which contact generator [auto] |
| `--substeps N` | Substeps per frame [8] |
| `--frames N` | Frames [48] |
| `--njmax`, `--nconmax` | MuJoCo buffer sizes; unset, sim.py sizes them |
| `--sweep F --values a,b,c` | The same scene with one field varied. A value the engine REFUSES becomes a row carrying its error, not the end of the run |
| `--per-frame` | Include the per-frame z trace |

### probe - one question, one number

| Command | Description |
|---|---|
| `probe rest` | Settled height vs the ideal (half the body's size), signed error |
| `probe bounce` | Rebound vs the elastic ideal (restitution^2 x drop), and the ratio |

Both take every `scene` flag.

## Examples

### Is this keyword still real?

```bash
newton-lab-cli --json signature ModelBuilder.add_shape_box \
    --accepts density,mu,restitution
```

Reports all three under `would_be_dropped` - they live on `ShapeConfig`, and
passing them to `add_shape_box` is exactly how every prop silently used newton's
default density for a whole release.

### My props fall through the floor

Four sweeps. **Start with the first** - it is the commonest cause and the only
one with a one-word cure.

```bash
# is the floor FLAT? a planar mesh collider is refused by MuJoCo's contact
# generator, so the whole scene falls back to newton's, which has a size floor
newton-lab-cli scene --bodies 32 --size 0.016 --floor mesh \
    --sweep floor_thickness --values 0,0.05,0.2

# tunnelling? substeps cure tunnelling and nothing else
newton-lab-cli scene --bodies 12 --size 0.016 --floor mesh \
    --sweep substeps --values 8,16,32

# a size floor? below a threshold nothing helps but scale
newton-lab-cli scene --bodies 12 --floor mesh \
    --sweep size --values 0.016,0.018,0.026

# the collider itself? the same bodies on four different floors
newton-lab-cli scene --bodies 12 --size 0.016 \
    --sweep floor --values mesh,ground,plane,box
```

The first sweep reads:

```
 thickness  planar  generator   retained     mean z
         0    True     newton      0/32     -15.9721
      0.05   False     mujoco     32/32      +0.0031
       0.2   False     mujoco     32/32      +0.0029
```

Same props, same substeps, same solver. **Thickness is the whole difference**,
and in Blender it is a Solidify modifier. Note that `--floor box` does NOT
answer this question: it is an analytic primitive, so it tests whether a SOLID
helps and not whether a solid MESH does.

### The solver went non-finite - is it really the solver?

```bash
newton-lab-cli --json scene --bodies 48 --layout column --floor ground --frames 48
newton-lab-cli --json scene --bodies 48 --layout column --floor ground --frames 48 \
    --njmax 64 --nconmax 64
```

Compare `buffers.mujoco_overflow.kinds`. `NEFC` means the constraint buffer
overflowed - the run is a buffer problem wearing a solver problem's clothes.

### Does bounce work on this build?

```bash
newton-lab-cli --json probe bounce --shape SPHERE --size 0.4 --drop 1.0 \
    --restitution 0.8
```

`rebound_ratio` against 1.0 tells you whether the control does nothing, roughly
the right thing, or far too much. All three happen on this engine depending on
the solver and the value.

## Output Formats

- **Human** (default): one summary line per run, with warnings, dropped
  keywords and engine notes beneath it.
- **Machine** (`--json`): the complete result.

## For AI Agents

1. **Always pass `--json`.** The human path is a summary; the JSON is the result.
2. **Start with `info check`.** It runs no simulation and names any wrong setting.
3. **Read `dropped_keywords` on every result.** A dropped keyword is how a
   Newton API change announces itself, and it is silent everywhere else.
4. **Read `engine_notes`.** Warp prints an undersized buffer from inside a
   kernel; that line reaches you nowhere else and it carries the `njmax` that
   would have worked. Repeats are collapsed with a count.
5. **Read `run.contacts`.** It says which contact generator the scene got and
   why, which decides the mesh-contact size floor.
6. **Check `buffers.mujoco` against what you asked for.** newton raises a
   too-small value and mujoco_warp rounds it again, so requested and effective
   are different facts. `nconmax` appears as `naconmax` on the live object.
7. **Never report a single run as a finding.** Use `--sweep` on the parameter
   that would distinguish the causes, and compare. Read `ran` and `refused`:
   a refused value is a row with an `error` instead of a `result`, and the
   refusal is often the finding. Exit is non-zero only if NOTHING ran.
8. `scene` and `probe` take minutes, not seconds - the engine compiles Warp
   kernels on first use. Raise `--timeout` for large sweeps.
9. Exit code 0 on success. Errors are JSON on stdout under `--json`, plain text
   on stderr otherwise.

## More Information

- Full documentation: `README.md` in the package
- Architecture and the reasoning behind it: `NEWTON.md`
- Test coverage and results: `tests/TEST.md`
- Methodology: `HARNESS.md` in cli-anything-plugin

## Version

1.0.0
