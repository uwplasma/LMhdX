# Python API

`enable_x64` explicitly enables JAX float64 arrays process-wide. Call it before
constructing meshes or tracing functions; importing HARTMAX does not change precision.
`enable_x64`, `ChannelProblem` and `Q2DProblem` also set JAX's
`jax_default_matmul_precision` to `'highest'` when it is unset. Float32 matrix
products on Ampere GPUs then run in float32 rather than TensorFloat-32, which
was 3e-4 from float64 on an RTX A4000. A value you set yourself, in
`jax.config` or through `JAX_DEFAULT_MATMUL_PRECISION`, is kept.
`Solver(dtype="float32")` or `"float64"` (default) selects the precision of a solve and calls
`hartmax.configure`; float32 is qualified only for the tested low-Hartmann cases, not high-Hartmann validation.
See JAX's [dtype and x64 contract](https://docs.jax.dev/en/latest/101/default_dtypes.html).

```python
import hartmax

result = hartmax.solve(hartmax.duct(2, 32), hartmax.Solver(dtype="float32"))
```

The package root is the small, stable convenience surface. Advanced workflows
live in the module that owns their concepts.

## Root API

| Area | Names |
|---|---|
| Problems | `Problem`, `Solver`, `Output`, `solve`, `ensemble` ([in parallel](../how_to/parallel.md)) |
| Presets | `duct`, `channel`, `fringe_duct` (`pipe` and `q2d` are in `hartmax.problem`) |
| Runtime | `configure`, `enable_x64`, `enable_compilation_cache`, `__version__` |

Everything else is imported from its module: `Wall`, `Sides`, `Open`, `Thermal` from `hartmax.problem`; `Uniform` from
`hartmax.fields`; `ChannelProblem`, `duct_problem`, `advance` from `hartmax.core3d`; `solve_steady_state` from
`hartmax.steady`; `make_q2d_case`, `evolve_q2d`, `Q2DProblem` from `hartmax.q2d`; `WallLayer`, the ratios and the units
from `hartmax.units`. The energy budget is in `hartmax.core3d` and the analytical profiles in `validation/`.

`solve(problem)` accepts a `Problem`, a `Q2D`, a `ThermalProblem`, a `ChannelProblem` or a `Q2DProblem`. A duct with
an inlet and an outlet is solved by `hartmax.axial.solve_open_duct`. A pipe with an inlet and an outlet on the polar grid
(`fringe_pipe` of `validation/open_pipe.py`) is solved in the Stokes limit by `solve_open_pipe` there.

`duct_problem(hartmann=..., cells=..., wall_conductance=...)` is the `ChannelProblem` of the
preset `duct`: a square insulating or Hunt duct with meshes that resolve the layers that exist --
`a/Ha` against the walls normal to the field, `a/sqrt(Ha)` against the others -- and
`solve_steady_state` finds its steady state as a differentiable root. `advance`
runs the same physics as one compiled trajectory when the transient is what is
wanted. The kernel result types expose `converged`, `status`, `steps`,
`residual`, `fields`, and `diagnostics`; specialized solve functions provide
restart, progress, logging, and timing hooks in their owning modules.

## Problems, fields and the one verb

`hartmax.solve(problem, solver=None, output=None, start=None)` runs a `Problem` or a `Q2D`;
the guide is [Problems, solvers and one verb](../getting_started/problem.md).
`hartmax.configure` sets the runtime choices that importing the package leaves alone.

```{eval-rst}
.. automodule:: hartmax.problem
   :members:
.. automodule:: hartmax.fields
   :members: Uniform, Fringe, Table, Func
.. automodule:: hartmax.solver
   :members:
.. automodule:: hartmax.output
   :members: Output, Start, read_record, write_record, write_vtk, write_pvd
.. automodule:: hartmax.config
   :members: load, dumps, run, upgrade
.. autofunction:: hartmax.configure
.. autofunction:: hartmax.grid.axis
```

## Units and wall models

```{eval-rst}
.. automodule:: hartmax.units
   :members:
   :show-inheritance:
```

## Ducts with an inlet and an outlet

```{eval-rst}
.. automodule:: hartmax.axial
   :members:
```

## Heat transport

```{eval-rst}
.. automodule:: hartmax.thermal
   :members:
```

## Fast-diagonal Poisson and Helmholtz solvers

```{eval-rst}
.. automodule:: hartmax.poisson
   :members:
   :exclude-members: PipeProblem, pipe_grid, pipe_problem, solve_pipe
```

## Fully developed pipe flow

The pipe names remain importable from `hartmax.poisson`, where they lived in 1.9.

```{eval-rst}
.. automodule:: hartmax.pipe
   :members:
```

## Quasi-two-dimensional flow

```{eval-rst}
.. automodule:: hartmax.q2d
   :members:
```

## The command line

```{eval-rst}
.. automodule:: hartmax.cli
   :members:
```
