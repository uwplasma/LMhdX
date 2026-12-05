"""One verb, ``solve(problem, solver=None, start=None, output=None)``, over the kernels that exist.

:func:`solve` reads a :class:`hartmax.problem.Problem` (or :class:`~hartmax.problem.Q2D`) and calls
the kernel it describes, so a concrete problem gives that kernel's result bit for bit.
``method`` maps to the kernels as follows: ``stokes`` is :func:`hartmax.steady.solve_compiled`
(:func:`hartmax.axial.solve_open_duct` on an :class:`~hartmax.problem.Open` axis,
:func:`hartmax.pipe.solve_pipe` on a polar grid), ``newton`` the same with advection on, ``march`` the
open duct with advection on solved by the RK3 march instead of Newton (:func:`hartmax.axial.solve_open_duct`), ``euler`` the
projection step (:func:`hartmax.core3d.advance`, or :func:`hartmax.thermal.advance_thermal` with
``Problem.thermal``), ``rk3`` the same step with the three-stage IMEX scheme (:data:`hartmax.core3d.RK3`, a
mechanical run) and ``ifrk4`` :func:`hartmax.q2d.solve_q2d`. ``auto`` takes ``euler`` if ``steps``
is given, else ``stokes`` or ``newton``, which on an open duct is ``march`` where :func:`hartmax.axial.method_for`
says it is faster; ``implicit`` is reserved and raises.

An unsteady run is a loop of compiled chunks (``Output.every`` steps each; one chunk without an
:class:`~hartmax.output.Output`), so a run in chunks, or restarted from a record, is the run in one, bit for bit.

:func:`jax.grad` through the leaves of a problem runs the implicit derivative of the steady solve.
The factorizations are built on the host from the primal values, so :func:`jax.jit` is for the
objective with the problem closed over; the exception is a conducting wall's numbers, which the Stokes solve
of a periodic duct takes as arguments (their potential factorization is built in the trace).
"""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import solvax

from . import _pin_matmul_precision, configure
from .axial import _lift, method_for, solve_open_duct
from .axial import pressure_drop as _pressure_drop
from .core3d import EULER, RK3, ChannelProblem, advance, plane_averages, turbulence_statistics, zero_velocity
from .fields import Uniform, abstract, host, is_traced, primal
from .grid import CENTER, Field
from .ops import cell_average
from .output import Output, Session, Start, digest, read_record, rejection
from .pipe import PipeProblem, solve_pipe
from .pipe import flow_rate as _pipe_flow_rate
from .problem import Q2D, Open, Problem, channel_kernel, hold_walls, thermal_kernel
from .q2d import Q2DProblem, _setup, evolve_q2d, solve_q2d
from .steady import _MAX_STEPS, solve_compiled, solve_steady_state, with_inflow
from .thermal import ThermalProblem

__all__ = ["Case", "NumericalFailure", "Solution", "Solver", "ensemble", "solve"]


class NumericalFailure(RuntimeError):
    """Raised when a solver produces nonfinite numerical state or a run is rejected.

    A rejected run that wrote files carries its ``summary``.
    """

    summary = None


_RESERVED = {"implicit"}
_METHODS = ("auto", "stokes", "newton", "march", "euler", "rk3", "ifrk4")


@dataclass(frozen=True)
class Solver:
    """How a problem is solved.

    ``dt`` and ``steps`` are the time step and count of an unsteady run (a steady solve takes ``dt``
    only as the pseudo-step of its preconditioner). ``tol`` is the relative residual of the steady
    solve (default 1e-9 in float64 and 1e-5 in float32; the pipe's 1e-11); ``Solution.residual`` is the absolute
    norm, so it is compared with ``tol`` times the drive, not with ``tol``. A solve that misses ``tol`` raises. ``history`` is the stride of the thermal
    diagnostics returned (default every step; every step is checked against the limits) or of the Q2D frames (default none). ``precision`` is
    ``"state"`` or ``"mixed"``, ``dtype`` ``"float64"`` or ``"float32"``; :func:`solve` applies it, so a float32 run
    needs ``Solver(dtype="float32")`` and ``hartmax.configure(dtype="float32")`` alone does not give one. A heated run is rejected, at its
    start or at the first step past them, when its advective Courant number exceeds ``advective_cfl_limit``
    (default the transport scheme's own) or its buoyancy Courant number ``buoyancy_courant_limit`` (default
    none), or when the start's divergence exceeds ``divergence_tolerance``. ``cfl`` makes ``dt`` the largest
    step of a mechanical run and holds each step at that fraction of the scheme's central-transport limit
    (:func:`hartmax.core3d.advance`); its ``dt`` is an argument of the compiled run, so a new one does not compile.
    ``statistics`` integrates the plane averages of a mechanical run inside its scan, through every chunk; the
    solution's ``statistics`` are then their means and covariances (:func:`hartmax.core3d.turbulence_statistics`).
    The sums start at the run's first step and are plain sums in the state's dtype: use float64 for variances far
    below their mean squared, and note a record written without them cannot be resumed with them. A heated run with
    solid walls refuses them.
    Only an unsteady projection run takes ``cfl``, a heated one under ``rk3`` (its Euler step refuses it), and it is
    held at the smaller of ``cfl`` times the RK3 limit and the heat transport's ``advective_cfl_limit``. Under ``cfl`` the
    log's ``end`` is the latest the run can reach, ``start + steps * dt``. ``magnetic_damping`` is an ``euler`` or
    ``rk3`` run's Lorentz force (:class:`hartmax.core3d.ChannelProblem`): ``"implicit"`` slows a balanced transient
    by ``1 + dt sigma B^2/rho``; ``"explicit"`` is time-accurate, that product under 2 at ``dt``, so a mechanical
    run under ``cfl`` compiles again for a new ``dt``. Viscosity is implicit in either case.
    """

    method: str = "auto"
    dt: float | None = None
    steps: int | None = None
    tol: float | None = None
    precision: str = "state"
    dtype: str = "float64"
    checkpoint: bool = True
    history: int | None = None
    advective_cfl_limit: float | None = None
    buoyancy_courant_limit: float | None = None
    divergence_tolerance: float = 1.0e-10
    magnetic_damping: str = "implicit"
    cfl: float | None = None
    statistics: bool = False

    def resolve(self, problem) -> str:
        """Return the concrete method for ``problem``, refusing what the kernels cannot do."""
        if self.method in _RESERVED:
            raise NotImplementedError(f"method {self.method!r} is not implemented")
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {list(_METHODS)}, got {self.method!r}")
        q2d, method = isinstance(problem, Q2D), self.method
        steady = None if q2d else "stokes" if problem.advection == "off" else "newton"
        opened = steady == "newton" and hasattr(problem, "ends") and isinstance(problem.ends(0), Open)
        if method == "auto":
            method = "ifrk4" if q2d else "euler" if self.steps is not None else steady
            if method == "newton" and opened:
                method = method_for(channel_kernel(problem, self.dt or 1.0, self.precision)[0])
        allowed = ("ifrk4",) if q2d else ("euler", "rk3", steady, *(("march",) if opened else ()))
        if method not in allowed:
            raise ValueError(f"method {method!r} does not fit this problem; use one of {allowed}")
        if method in ("euler", "rk3", "ifrk4") and (self.dt is None or self.steps is None):
            raise ValueError(f"method {method!r} needs dt and steps")
        return method


class Case(NamedTuple):
    """A problem with its solver, start and output, as :func:`hartmax.config.load` reads them from a TOML file."""

    problem: object
    solver: Solver | None = None
    start: object = None
    name: str = ""
    output: Output | None = None


class Solution(NamedTuple):
    """The result of :func:`solve`; ``fields`` holds the named arrays and each is also an attribute.

    ``velocity`` is the staggered components; ``pressure``, ``potential``, ``currents``,
    ``temperature`` and ``vorticity`` appear where the run has them. ``pressure_gradient`` is the
    drive of a periodic duct (the body force, or the one that meets ``flow_rate``), ``flow_rate``
    the flux through the first x face, ``residual`` the kernel's residual norm, ``status`` how a marched
    open duct ended (:data:`hartmax.axial.CONVERGED`, ``STAGNATED`` or ``UNSTEADY``) and ``summary`` what an
    :class:`~hartmax.output.Output` wrote to ``summary.json`` (None without one).
    """

    fields: dict
    pressure_gradient: object = None
    flow_rate: object = None
    residual: object = None
    iterations: object = None
    history: object = None
    summary: object = None
    status: object = None

    def __getattr__(self, name):
        try:
            return self.fields[name]
        except KeyError:
            raise AttributeError(name) from None

    def pressure_drop(self, start: float, end: float):
        """The pressure drop between two stations of an open duct."""
        return _pressure_drop(self.pressure, start, end)


def _flux(axial: Field):
    """The volumetric flux through the first x face of an axial velocity."""
    return jnp.sum(axial.data[0] * jnp.asarray(axial.grid.face_areas(0)[0], axial.data.dtype))


@functools.lru_cache(maxsize=16)
def _program(kernel, tolerance: float):
    """One compiled steady solve whose forcing, field scale and wall numbers are arguments, so each can be differentiated.

    The kernel holds the wall pattern only, so a new conductance or thickness reuses the program.
    """

    def run(forcing, scale, walls):
        found = solve_steady_state(
            kernel, forcing=forcing, field_scale=scale, walls=walls, tolerance=tolerance, max_steps=_MAX_STEPS
        )
        return found.velocity, found.pressure, found.potential, found.residual_norm

    return jax.jit(run)


def _tolerance(solver: Solver) -> float:
    """``Solver.tol``, or the residual the working precision can reach."""
    return (
        solver.tol if solver.tol is not None else 1.0e-9 if jnp.result_type(float) == jnp.float64 else 1.0e-5
    )


def _steady(problem: Problem, solver: Solver, method: str) -> Solution:
    # Only the Stokes solve of a periodic duct differentiates wall numbers: they ride as arguments.
    carried = problem.advection == "off" and not any(isinstance(entry, Open) for entry in problem.bc)
    kernel, forcing, scale, factor, walls = channel_kernel(
        problem, 1.0 if solver.dt is None else solver.dt, solver.precision, carried=carried
    )
    held, walls = (None, walls) if carried else (walls, None)
    rate = problem.flow_rate
    if kernel.open_axis is not None:
        if any(primal(f, "the forcing") for f in problem.forcing):
            raise ValueError("an open duct is driven by its flow_rate, not a forcing")
        found = solve_open_duct(kernel, field_scale=scale, tolerance=_tolerance(solver), method=method)
        fields = {"velocity": found.velocity, "pressure": found.pressure, "potential": found.potential}
        fields["currents"], residual = found.currents, found.residual_norm
        if is_traced(factor):
            fields, residual = jax.tree.map(lambda f: f * factor, fields), abs(factor) * residual
        found = Solution(
            fields, None, _flux(fields["velocity"][0]), residual, found.iterations, status=found.status
        )
        return hold_walls(found, held)
    unit = rate is not None
    if unit and problem.advection != "off":
        raise NotImplementedError(
            "a flow rate sets the drive of a Stokes duct; constant-flux control is not implemented"
        )
    if forcing is not None or is_traced(scale) or solver.tol is not None or walls is not None:
        tolerance = _tolerance(solver)
        velocity, pressure, potential, residual = _program(kernel, tolerance)(
            kernel.forcing if forcing is None else tuple(forcing), scale, walls
        )
    else:
        found = solve_compiled(kernel)
        velocity, pressure, potential, residual = (
            found.velocity,
            found.pressure,
            found.potential,
            found.residual_norm,
        )
    # The compiled solve marks a miss with NaN, the only signal a trace can carry; outside a trace it is an error.
    if not is_traced(velocity, residual) and not bool(jnp.isfinite(velocity[0].data).all()):
        raise RuntimeError(f"the steady solve did not converge (residual {float(residual):.1e})")
    drive = kernel.forcing[0] if forcing is None else forcing[0]
    if unit:
        drive = rate / _flux(velocity[0])
        velocity, pressure, potential = (
            jax.tree.map(lambda f: f * drive, part) for part in (velocity, pressure, potential)
        )
        residual = abs(drive) * residual
    fields = {"velocity": velocity, "pressure": pressure, "potential": potential}
    return hold_walls(Solution(fields, drive, _flux(velocity[0]), residual), held)


def _pipe(problem: Problem, solver: Solver) -> Solution:
    if (problem.density, problem.viscosity, problem.conductivity) != (1.0, 1.0, 1.0) or problem.thermal:
        raise NotImplementedError("a pipe is solved in unit properties, without heat")
    if problem.flow_rate is not None or not isinstance(problem.B, Uniform) or problem.advection != "off":
        raise NotImplementedError("a pipe takes a forcing, a Uniform field and the Stokes limit")
    if abstract(problem.B.strength):
        raise NotImplementedError(
            "a pipe's field strength is set up on the host: close over it under vmap or jit"
        )
    ends = problem.ends(0)
    pipe = PipeProblem(
        problem.grid,
        float(host(problem.B.strength, "the field strength")),
        float(host(ends[0].conductance, "a wall conductance")),
        float(host(problem.forcing[2], "the forcing")),
    )
    velocity, potential = solve_pipe(pipe, **({} if solver.tol is None else {"tolerance": solver.tol}))
    return Solution(
        {"velocity": (velocity,), "potential": potential}, pipe.forcing, _pipe_flow_rate(velocity)
    )


class _Run(NamedTuple):
    """An unsteady run in chunks: ``advance(state, n)`` takes ``n`` steps and ``fields(state)`` names what to write."""

    state: object
    advance: Callable
    fields: Callable
    grid: object
    header: dict
    limits: dict | None = None
    check: Callable | None = None
    first: int = 0
    stride: int = 1  # of the history returned; every step of a chunk is checked


def _header(problem, method: str) -> dict:  # noqa: C901
    """The log's description of a run, as :meth:`hartmax.output.StreamingSolverLogger.emit_header` takes it."""
    mode = "steady" if method in ("stokes", "newton", "march") else "transient"
    if isinstance(problem, Q2D):
        shape = (*problem.initial_vorticity.shape, 1)
        return dict(mode=mode, solver=method, geometry="periodic plane", cells=shape, domain=(*problem.length, 0.0),
                    potential="spectral", field=("none", None), forcing=0.0)  # fmt: skip
    if isinstance(problem, ThermalProblem):
        flow = problem.flow
        grid = flow.grid
        uniform = isinstance(flow.magnetic_field, tuple)
        return dict(
            mode=mode, solver=method, geometry="polar" if grid.is_polar else "cartesian", cells=grid.shape,
            domain=tuple(float(f[-1] - f[0]) for f in grid.faces),
            potential="staggered core / PCG through the walls" if problem.has_walls else "staggered core",
            field=("uniform", tuple(float(c) for c in flow.magnetic_field)) if uniform else ("imposed", None),
            forcing=float(flow.forcing[0]),
        )  # fmt: skip
    grid, b = problem.grid, problem.B
    field = (
        ("uniform", tuple(float(b.strength) * d for d in b.direction))
        if isinstance(b, Uniform) and not is_traced(b.strength)
        else (type(b).__name__.lower(), None)
    )
    return dict(
        mode=mode,
        solver=method,
        geometry="polar" if grid.is_polar else "cartesian",
        cells=grid.shape,
        domain=tuple(float(f[-1] - f[0]) for f in grid.faces),
        potential="polar / GMRES" if grid.is_polar else "staggered core / fast diagonalization",
        field=field,
        forcing=float(problem.forcing[0]),
    )


def _series(history) -> dict:
    """The per-step scalars of a chunk's history: its one-dimensional arrays."""
    items = history._asdict() if hasattr(history, "_asdict") else history
    return {name: np.asarray(v) for name, v in items.items() if np.ndim(v) == 1}


def _drive(run: _Run, problem, solver: Solver, output: Output | None, record: Start | None):
    """Take ``solver.steps`` steps in chunks of ``output.every`` (one chunk without an output).

    Each chunk is checked against the run's limits before it is written; the first one past them stops the run,
    which raises :class:`~hartmax.solver.NumericalFailure` once the rejected state and the summary are written.
    Returns the end state, the history and the summary (None without an output). The history is that of every chunk
    without an output; with one it is the last chunk's, so that the run's memory does not grow with its length (the
    summary and ``{name}.jsonl`` hold the rest).
    """
    resume = record is not None and record.mode == "resume"
    identity = _identity(problem, solver) if output or resume else None
    state, first = run.state, run.first
    if record is not None:
        state, first = read_record(record.path, state, identity if resume else None)
    if run.check is not None:
        run.check(state)
    steps, session = solver.steps, None
    every = (output.every if output else 0) or steps
    if output is not None and (steps % every or (solver.history and every % solver.history)):
        raise ValueError(
            f"steps ({steps}) and the history stride must be multiples of output.every ({every})"
        )
    if output is not None:
        info = None if record is None else {"path": record.path, "mode": record.mode, "step": first}
        start = None if solver.cfl is None else float(state.time)
        session = Session(
            output, identity, run.grid, solver.dt, first, steps, run.header, run.limits, info, start
        )
    histories, rejected = [], None
    try:
        for done in range(first, first + steps, every):
            new, history = run.advance(state, every)
            concrete = not is_traced(new)
            series = _series(history) if concrete else {}
            if run.limits and (rejected := rejection(series, run.limits, done)):
                break
            state, done = new, done + every
            history = jax.tree.map(lambda a: a[run.stride - 1 :: run.stride], history)
            histories[:] = [history] if output is not None else [*histories, history]
            if session:
                session.accept(state, run.fields(state), series, done)
    except NumericalFailure as error:  # a chunk the kernel itself refused (Q2D's gates)
        rejected, new, series = {"step": done + every, "reasons": [str(error)]}, None, {}
    except BaseException:
        if session:
            session.abort()
        raise
    summary = None
    if session:
        if rejected:
            session.reject(new, series, rejected, done + every)
        summary = session.close(method=run.header["solver"])
    if rejected:
        failure = NumericalFailure(f"the run was rejected at step {rejected['step']}: {rejected['reasons']}")
        failure.summary = summary
        raise failure
    history = histories[0] if len(histories) == 1 else jax.tree.map(lambda *p: jnp.concatenate(p), *histories)
    return state, history, summary


def _identity(problem, solver: Solver) -> str:
    """What a record must match to resume: the problem without its initial state, and the solver without its length."""
    if isinstance(problem, Q2D):
        problem = dataclasses.replace(problem, initial_vorticity=None)
    elif isinstance(problem, Problem) and problem.thermal is not None:
        problem = problem.replace(thermal=dataclasses.replace(problem.thermal, initial_temperature=0.0))
    return digest(problem, dataclasses.replace(solver, steps=None, history=None))


class _Flow(NamedTuple):
    """What a projection step advances: the staggered velocity, the last pressure that starts its solve, the time."""

    velocity: tuple
    pressure: Field
    potential: Field
    time: jnp.ndarray
    statistics: dict | None = None


class _Plane(NamedTuple):
    """What a Q2D chunk advances: the dealiased spectrum (the whole state), and the fields it gives."""

    spectrum: object
    vorticity: object
    velocity_x: object
    velocity_y: object


def _q2d(problem: Q2D, solver: Solver, output, record) -> Solution:
    coefficients = dict(viscosity=problem.viscosity, hartmann_friction=problem.hartmann_friction)
    if is_traced(problem):
        omega, ux, uy = evolve_q2d(
            problem.initial_vorticity,
            forcing=problem.forcing,
            length=problem.length,
            dt=solver.dt,
            steps=solver.steps,
            **coefficients,
        )
        return Solution({"vorticity": omega, "velocity": (ux, uy)})
    plane = Q2DProblem(
        problem.initial_vorticity,
        problem.forcing,
        problem.length,
        dt=solver.dt,
        steps=solver.steps,
        history_stride=solver.history or 0,
        **coefficients,
    )
    omega, last = plane.initial_vorticity, []
    spectrum = _setup(omega, plane.forcing, plane.length, plane.viscosity, plane.hartmann_friction, plane.dt)[
        0
    ]

    def advance_q2d(state, steps):
        result = solve_q2d(dataclasses.replace(plane, steps=steps, spectrum=state.spectrum))
        if not result.converged:
            raise NumericalFailure(f"the Q2D run ended {result.status}")
        last.append(result)  # a later chunk's first frame is where the one before ended
        history = {
            "frames": result.vorticity_history[len(last) > 1 :],
            "residual": jnp.asarray([result.residual]),
        }
        return _Plane(result.spectrum, result.vorticity, result.velocity_x, result.velocity_y), history

    fields = lambda s: {"vorticity": s.vorticity, "velocity": (s.velocity_x, s.velocity_y)}  # noqa: E731
    axes = [np.linspace(0.0, length, n + 1) for n, length in zip(omega.shape, problem.length)]
    zero = jnp.zeros_like(omega)
    run = _Run(
        _Plane(spectrum, omega, zero, zero),
        advance_q2d,
        fields,
        (*axes, np.array([0.0, 1.0])),
        _header(problem, "ifrk4"),
    )
    state, history, summary = _drive(run, problem, solver, output, record)
    return Solution(
        fields(state), residual=max(r.residual for r in last), history=history["frames"], summary=summary
    )


def _transient(problem: Problem, solver: Solver, start, output, record, scheme=EULER) -> Solution:
    # The kernel is built at solver.dt; only a run held by ``cfl`` takes its step as an argument of one program.
    # An explicit Lorentz force keeps the kernel at solver.dt, the largest step, so its bound covers every step.
    controlled = solver.cfl is not None
    argument = controlled and solver.magnetic_damping == "implicit"
    kernel, forcing, scale, _, walls = _timed_kernel(problem, solver, 1.0 if argument else solver.dt)
    if forcing is not None or kernel.open_axis is not None:
        raise NotImplementedError("an unsteady run takes a concrete drive, and no open axis")
    controlled = controlled or is_traced(scale) or float(scale) != 1.0  # the field's scale rides as dt does
    viscous = _viscous(kernel, scheme)
    velocity = zero_velocity(kernel) if start in (None, "rest") else start
    cell = Field(jnp.zeros(kernel.grid.shape, velocity[0].dtype), (CENTER,) * 3, kernel.grid)

    def step(state, steps):
        run = advance(
            kernel,
            steps,
            state.velocity,
            viscous=viscous,
            scheme=scheme,
            checkpoint=solver.checkpoint,
            pressure=state.pressure,
            time=state.time,
            dt=solver.dt if controlled else None,
            cfl=solver.cfl,
            statistics=state.statistics or False,
            field_scale=scale,
        )
        history = {
            "divergence": run.divergence_residual,
            "kinetic_energy": run.kinetic_energy,
            "dt": run.dt,
            "finite": run.finite,
        }
        return _Flow(run.velocity, run.pressure, run.potential, run.time, run.statistics), history

    zero = jnp.zeros((), velocity[0].dtype)
    sums = jax.tree.map(jnp.zeros_like, plane_averages(velocity, kernel)) | {"time": zero}
    sums = sums if solver.statistics else None
    run = _Run(
        _Flow(velocity, cell, cell, zero, sums),
        step,
        lambda s: s._replace(
            time=None, statistics=s.statistics and turbulence_statistics(s.statistics)
        )._asdict(),
        kernel.grid,
        _header(problem, "euler" if scheme is EULER else "rk3"),
        {"cfl": solver.cfl},
    )
    state, history, summary = _drive(run, problem, solver, output, record)
    fields = {name: value for name, value in run.fields(state).items() if value is not None}
    return hold_walls(Solution(fields, history=history, summary=summary), walls)


_viscous = functools.lru_cache(maxsize=8)(lambda kernel, scheme: kernel.viscous_factorizations(scheme))


def _timed_kernel(problem: Problem, solver: Solver, dt: float | None = None):
    """:func:`channel_kernel` at ``dt`` (default ``solver.dt``) for a run in time, with the solver's ``magnetic_damping``."""
    kernel, *rest = channel_kernel(problem, solver.dt if dt is None else dt, solver.precision)
    if solver.magnetic_damping != kernel.magnetic_damping:
        # A scaled field is checked at its scale by the run (``advance``), not at the kernel's reference here.
        scaled = is_traced(rest[1]) or float(rest[1]) != 1.0
        kernel = dataclasses.replace(
            kernel,
            magnetic_damping=solver.magnetic_damping,
            **({"dt": np.finfo(float).tiny} if scaled else {}),
        )
    return (kernel, *rest)


@functools.lru_cache(maxsize=8)
def _thermal_program(heat_problem, dtype, hold_flow, scheme, cfl, checkpoint):
    """One compiled chunk per problem and options, so a run in chunks compiles once; the heat is an argument.

    The last eight problems stay alive with their factorizations: a sweep over more builds again.
    """
    from .thermal import advance_thermal, build_thermal_step

    step = build_thermal_step(heat_problem, dtype=dtype, hold_flow=hold_flow, scheme=scheme, cfl=cfl)
    run = lambda s, heat, steps: advance_thermal(step, s, heat, steps, checkpoint=checkpoint)  # noqa: E731
    return jax.jit(run, static_argnums=2)  # every step's diagnostics, so that each is checked


def _thermal(problem: Problem, solver: Solver, start, output, record, scheme=EULER) -> Solution:
    kernel, forcing, scale, _, walls = _timed_kernel(problem, solver)
    if forcing is not None or is_traced(scale) or float(scale) != 1.0:
        raise NotImplementedError("an unsteady run takes a concrete drive and field")
    thermal = problem.thermal
    found = _heated(
        thermal_kernel(problem, kernel), problem, solver, start, thermal.initial_temperature,
        thermal.heat_source, output, record, hold_flow=thermal.hold_flow, scheme=scheme,
    )  # fmt: skip
    return hold_walls(found, walls)


def _heated(
    heat_problem,
    subject,
    solver: Solver,
    start,
    temperature,
    source,
    output,
    record,
    hold_flow=False,
    scheme=EULER,
) -> Solution:
    """Run a :class:`~hartmax.thermal.ThermalProblem`, with solid walls or without, in chunks.

    ``subject`` is what a record is the record of (the :class:`Problem`, or the ``ThermalProblem`` itself), and the
    temperature lives on the problem's ``thermal_grid``, the walls' cells included.
    """
    from .thermal import (
        _CELL,
        _SCHEMES,
        ThermalState,
        _with_pressure,
        initial_thermal_state,
        validate_thermal_inputs,
    )

    flow, grid = heat_problem.flow, heat_problem.thermal_grid
    if isinstance(start, ThermalState):
        state = _with_pressure(start)
    else:
        if flow.open_axis is None:
            velocity = solve_steady_state(flow).velocity if start == "steady" else None
        else:  # an open duct's flow evolves from its steady state, or from the inlet profile carried along it
            velocity = solve_open_duct(flow).velocity if start == "steady" else with_inflow(_lift(flow), flow)
        state = initial_thermal_state(heat_problem, temperature, velocity)
    heat = Field(jnp.full(grid.shape, source, dtype=jnp.result_type(float)), _CELL, grid)
    if solver.statistics and state.statistics is None:
        if heat_problem.has_walls:
            raise NotImplementedError("statistics are of the fluid: a run with solid walls takes none")
        zero = jax.tree.map(jnp.zeros_like, plane_averages(state.velocity, flow, state.temperature))
        state = state._replace(statistics=zero | {"time": jnp.zeros_like(state.time)})
    elif not solver.statistics:  # sums carried in by the start are dropped, not continued
        state = state._replace(statistics=None)
    envelope = _SCHEMES[heat_problem.advection]
    courant = solver.advective_cfl_limit if heat_problem.advection != "off" else None
    limits = {
        "advective_cfl": envelope if courant is None else courant,
        "advective_cfl_override": courant is not None and courant != envelope,
        "buoyancy_courant": solver.buoyancy_courant_limit,
    }
    bounds = {"buoyancy_courant_limit": limits["buoyancy_courant"]}
    bounds |= {} if limits["advective_cfl"] is None else {"advective_cfl_limit": limits["advective_cfl"]}
    cfl = solver.cfl
    if cfl is not None and limits["advective_cfl"] is not None:  # the start's step is the controller's
        bounds["advective_cfl_limit"] = float(np.finfo(float).max)
        cfl = min(
            cfl, (1 - 1e-6) * limits["advective_cfl"] / scheme.limit
        )  # and stays inside the transport's own limit

    def check(state):
        if not is_traced(state, heat):
            validate_thermal_inputs(
                heat_problem, state, heat, divergence_tolerance=solver.divergence_tolerance, **bounds
            )

    options = (heat_problem, jnp.result_type(float), hold_flow, scheme, cfl, solver.checkpoint)
    try:
        hash(options)
        program = _thermal_program
    except TypeError:  # a traced property is not a key: the program is built in this trace
        program = _thermal_program.__wrapped__
    program = program(*options)
    chunk = lambda s, steps: program(s, heat, steps)  # noqa: E731

    def fields(s):
        velocity, pressure = s.velocity, s.pressure
        # ParaView draws cells: the velocity and the pressure, zero in any wall, padded onto the grid.
        if heat_problem.has_walls:
            velocity = tuple(
                Field(heat_problem.on_thermal_grid(cell_average(v, a).data), _CELL, grid)
                for a, v in enumerate(velocity)
            )
            pressure = Field(heat_problem.on_thermal_grid(pressure.data), _CELL, grid)
        found = {"velocity": velocity, "temperature": s.temperature}
        if not hold_flow:
            found["pressure"] = pressure
        if s.statistics is not None:
            found["statistics"] = turbulence_statistics(s.statistics)
        return found

    first = round(float(state.time) / flow.dt) if not is_traced(state) else 0
    run = _Run(
        state,
        chunk,
        fields,
        grid,
        _header(subject, "euler" if scheme is EULER else "rk3"),
        limits,
        check,
        first,
        solver.history or 1,
    )
    state, history, summary = _drive(run, subject, solver, output, record)
    found = {"velocity": state.velocity, "temperature": state.temperature, "state": state}
    if not hold_flow:
        found["pressure"] = state.pressure
    if state.statistics is not None:
        found["statistics"] = turbulence_statistics(state.statistics)
    return Solution(found, history=history, summary=summary)


def _written(solution: Solution, problem, solver: Solver, method: str, output: Output) -> Solution:
    """Write a steady solution: its fields as the one record, the file, the summary and the log."""
    session = Session(output, _identity(problem, solver), problem.grid, 1.0, 0, 0, _header(problem, method))
    try:
        session.accept(solution.fields, solution.fields, {}, 0)
        scalars = {
            n: float(getattr(solution, n))
            for n in ("pressure_gradient", "flow_rate", "residual")
            if getattr(solution, n) is not None
        }
        return solution._replace(summary=session.close(method=method, **scalars))
    except BaseException:
        session.abort()
        raise


def solve(
    problem: object, solver: Solver | None = None, output: Output | None = None, start: object = None
) -> object:
    """Solve ``problem`` with ``solver``; a :class:`hartmax.core3d.ChannelProblem` or a :class:`hartmax.q2d.Q2DProblem` goes to its kernel.

    A :class:`hartmax.thermal.ThermalProblem`, which may have solid walls the :class:`Problem` has not, is an
    unsteady run at its flow's ``dt`` with Joule heating alone, from rest at zero temperature, the ``"steady"``
    flow or a given :class:`~hartmax.thermal.ThermalState`; its temperature is on ``thermal_grid`` and so are the
    ParaView cells, the velocity zero in a wall. An open duct's flow evolves with it, its rest being the inlet
    profile carried along the duct and its steady flow :func:`hartmax.axial.solve_open_duct`'s. A flow that evolves
    gives its pressure, as a mechanical run does; a held flow does not.

    ``start`` is the initial state of an unsteady run: for a thermal run ``None`` (rest, at the
    problem's initial temperature), ``"steady"`` (the steady flow, temperature at rest) or a
    :class:`hartmax.thermal.ThermalState`; for a mechanical run a velocity or ``None``; for either
    the path of a record, or a :class:`~hartmax.output.Start`, which resumes the run that wrote it (bit for bit)
    or imports its state. A steady solve takes none. A :class:`Case` brings its own solver, start and output
    unless they are given.

    With an :class:`~hartmax.output.Output` the run writes its files (``Solution.summary`` is the summary); a
    steady solve writes its fields once. Without one it does no I/O and ``jax.jit``, ``grad`` and ``vmap``
    apply as before.
    """
    if isinstance(problem, Case):
        case = problem
        problem, solver, output = case.problem, solver or case.solver, output or case.output
        start = case.start if start is None else start
        if output is not None and not output.name:
            output = dataclasses.replace(output, name=case.name)
    if not isinstance(problem, (Problem, Q2D, ThermalProblem)):
        if solver is not None or start is not None or output is not None:
            raise TypeError(f"{type(problem).__name__} takes no solver, output or start")
        if isinstance(problem, ChannelProblem):
            return solve_open_duct(problem) if problem.open_axis is not None else solve_compiled(problem)
        if isinstance(problem, Q2DProblem):
            return solve_q2d(problem)
        raise TypeError(
            f"solve expects a Problem, ChannelProblem or Q2DProblem, got {type(problem).__name__}"
        )
    if isinstance(start, (str, os.PathLike)) and start not in ("rest", "steady"):
        start = Start(path=os.fspath(start))
    if isinstance(start, Start) and not start.path:
        start = start.state
    record, start = (start, None) if isinstance(start, Start) else (None, start)
    if (output is not None or record is not None) and is_traced(problem):
        raise ValueError(
            "an Output and a Start record write and read concrete arrays: solve outside jit and grad"
        )
    solver = Solver() if solver is None else solver
    method = solver.resolve(problem)
    if solver.cfl is not None and (
        isinstance(problem, (Q2D, ThermalProblem))
        or method not in ("euler", "rk3")
        or (problem.thermal is not None and method != "rk3")
    ):
        raise ValueError(
            "Solver.cfl holds the step of an unsteady projection run only, a heated one under rk3"
        )
    if solver.statistics and (isinstance(problem, Q2D) or method not in ("euler", "rk3")):
        raise ValueError("Solver.statistics integrates an unsteady projection run only")
    configure(dtype=solver.dtype)
    if isinstance(problem, ThermalProblem):
        if method != "euler" or solver.dt not in (None, problem.flow.dt):
            raise ValueError("a ThermalProblem is an unsteady run at its flow's dt: give Solver(dt=, steps=)")
        return _heated(problem, problem, solver, start, 0.0, 0.0, output, record)
    if isinstance(problem, Q2D):
        return _q2d(problem, solver, output, record)
    if problem.grid.is_polar:
        if method != "stokes":
            raise NotImplementedError("a pipe is solved in the Stokes limit")
        found = _pipe(problem, solver)
    elif method in ("euler", "rk3"):
        if problem.thermal is not None:
            return _thermal(problem, solver, start, output, record, RK3 if method == "rk3" else EULER)
        return _transient(problem, solver, start, output, record, RK3 if method == "rk3" else EULER)
    else:
        if record is not None or start is not None or problem.thermal is not None:
            raise ValueError("a steady solve takes no start and no heat transport (give Solver(dt=, steps=))")
        found = _steady(problem, solver, method)
    return found if output is None else _written(found, problem, solver, method, output)


def ensemble(
    run: Callable, members: object, devices: int | list | None = None, chunk: int | None = None
) -> object:
    """``run`` of every member, the members split over ``devices`` and mapped on each: one compiled program.

    ``members`` is a pytree whose leaves hold the members along axis 0, compiled once per ``run`` (the last 16
    functions and their programs are kept), or a list of inputs of one structure (problems, start velocities), traced
    and compiled on every call, of which only the leaves that differ are mapped. Build them in the solver's dtype. The
    result holds ``run``'s outputs along axis 0, in the members' order. ``devices`` is every local device (``None``),
    the first ``n`` of them or a list; a member count that does not divide them is padded with copies of the last
    member, evaluated and dropped, and one device is a plain :func:`jax.vmap`. ``chunk`` bounds the members mapped
    at once on a device, as :func:`solvax.chunk_map`. Members are independent: one that ends non-finite is that
    member's result alone. They may differ in a start, a heat source or initial temperature, a Q2D state or
    coefficient, the strength of a :class:`~hartmax.fields.Uniform` field in a run in time or a steady duct, and a
    steady periodic duct's ``Wall(c, conducting=True)``; what the kernels build on the host is refused. A mapped
    strength is not checked against an explicit Lorentz force's bound: a member past it ends non-finite. ``jax.grad``
    passes through.
    """
    _pin_matmul_precision()  # before the trace: a pin inside it would retrace the second call
    pool = jax.local_devices()
    if isinstance(devices, int) and not 0 < devices <= len(pool):
        raise ValueError(f"devices={devices}, but this process has {len(pool)}")
    pool = pool[:devices] if isinstance(devices, int) else pool if devices is None else list(devices)
    leaves = jax.tree.leaves(members)
    count = (
        len(members)
        if isinstance(members, list)
        else min((np.shape(a)[:1] or (0,))[0] for a in leaves or [0])
    )
    if not count:
        raise ValueError(
            "an ensemble needs members: a non-empty list, or leaves with the members along axis 0"
        )
    if not isinstance(members, list):
        return _mapped(run, chunk, tuple(pool[:count]))(members)
    flat = [jax.tree.flatten(member) for member in members]
    if any(tree != flat[0][1] for _, tree in flat):
        raise ValueError("the members differ in structure (grid, boundaries, material or options)")
    columns = list(zip(*(leaves for leaves, _ in flat)))
    same = lambda a, b: a is b or not is_traced(a, b) and np.shape(a) == np.shape(b) and np.array_equal(a, b)  # noqa: E731
    varying = [k for k, column in enumerate(columns) if not all(same(column[0], c) for c in column[1:])]
    mixed = [sorted({str(jnp.result_type(c)) for c in columns[k]}) for k in varying]
    if any(len(kinds) > 1 for kinds in mixed):
        raise ValueError(
            f"the members mix dtypes {[kinds for kinds in mixed if len(kinds) > 1]}: give them one"
        )

    def member(values):
        leaves = [column[0] for column in columns]
        for k, value in zip(varying, values[1:], strict=True):
            leaves[k] = value
        return run(jax.tree.unflatten(flat[0][1], leaves))

    stacked = [jnp.arange(len(members)), *(jnp.stack(columns[k]) for k in varying)]
    return _mapped.__wrapped__(member, chunk, tuple(pool[:count]))(stacked)


@functools.lru_cache(maxsize=16)
def _mapped(run: Callable, chunk: int | None, devices: tuple):
    """``run`` mapped over axis 0 on ``devices`` and compiled: kept per function, chunk and devices."""
    mesh = jax.sharding.Mesh(np.asarray(devices), ("members",)) if len(devices) > 1 else None
    mapped = jax.jit(functools.partial(solvax.chunk_map, run, chunk_size=chunk, mesh=mesh))
    if mesh is None and devices[0] != jax.local_devices()[0]:
        return lambda members: mapped(jax.device_put(members, devices[0]))
    return mapped
