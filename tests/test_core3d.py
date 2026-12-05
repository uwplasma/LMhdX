"""The projection step: incompressibility, the damping treatment, and duct flow.

The strongest check here is the last one. A periodic duct driven by a constant
body force reaches the fully developed state, which
:func:`hartmax.solve` solves in one CG solve; the time loop
reaching it by projection steps checks the step against the steady solve, and
`validation.shercliff` checks both against code that shares none of them.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hartmax
from hartmax.core3d import (
    EULER,
    RK3,
    ChannelProblem,
    advance,
    duct_problem,
    enforce_face_constraints,
    project,
    step,
    velocity_condition,
    velocity_offset,
    zero_velocity,
)
from hartmax.grid import (
    CENTER,
    NEUMANN,
    PERIODIC,
    BoundaryCondition,
    Field,
    Grid,
    tanh_faces,
    uniform_faces,
    wall_resolving_faces,
)
from hartmax.ops import divergence, face_gradient
from validation.shercliff import flow_rate

# Physics validation rather than unit checks: the channel cases integrate to a
# steady state, which the tier system runs in the regression lane.
pytestmark = pytest.mark.numerical

PERIODIC_X = BoundaryCondition(PERIODIC)
WALL = BoundaryCondition(NEUMANN)


def _duct(ny: int = 12, nz: int = 12, nx: int = 4) -> Grid:
    return Grid(uniform_faces(nx, 0.0, 1.0), uniform_faces(ny, -1.0, 1.0), uniform_faces(nz, -1.0, 1.0))


def _problem(grid: Grid, **overrides) -> ChannelProblem:
    settings = dict(
        grid=grid,
        conditions=(PERIODIC_X, WALL, WALL),
        density=1.0,
        viscosity=1.0,
        conductivity=1.0,
        magnetic_field=(0.0, 0.0, 0.0),
        forcing=(1.0, 0.0, 0.0),
        dt=2.0e-3,
    )
    settings.update(overrides)
    return ChannelProblem(**settings)


def _advance(problem: ChannelProblem, steps: int) -> tuple[Field, Field, Field]:
    return advance(problem, steps, checkpoint=False).velocity


def test_velocity_positions_and_conditions_follow_the_layout():
    assert velocity_offset(0) == (0.0, CENTER, CENTER)
    assert velocity_offset(2) == (CENTER, CENTER, 0.0)
    conditions = (PERIODIC_X, WALL, WALL)
    assert velocity_condition(conditions, 0).is_periodic
    assert velocity_condition(conditions, 1).kind == "dirichlet"


def test_face_constraints_close_the_boundary_flux():
    grid = _duct(ny=6, nz=6)
    problem = _problem(grid)
    key = jax.random.PRNGKey(0)
    velocity = tuple(
        Field(
            jax.random.normal(fold, grid.offset_shape(velocity_offset(component)), dtype=jnp.float64),
            velocity_offset(component),
            grid,
        )
        for component, fold in enumerate(jax.random.split(key, 3))
    )
    constrained = enforce_face_constraints(velocity, problem)
    # The periodic axis must agree across its duplicated face, and the walls
    # must be impermeable; together these make the net boundary flux vanish.
    assert np.allclose(np.asarray(constrained[0].data)[0], np.asarray(constrained[0].data)[-1], atol=0.0)
    assert np.all(np.asarray(constrained[1].data)[:, 0, :] == 0.0)
    assert np.all(np.asarray(constrained[2].data)[:, :, -1] == 0.0)
    volumes = grid.cell_volumes()
    net = float(np.sum(volumes * np.asarray(divergence(constrained).data)))
    assert abs(net) < 1e-12


def test_projection_removes_the_divergence_and_is_idempotent():
    grid = _duct(ny=8, nz=8)
    problem = _problem(grid)
    key = jax.random.PRNGKey(1)
    velocity = tuple(
        Field(
            jax.random.normal(fold, grid.offset_shape(velocity_offset(component)), dtype=jnp.float64),
            velocity_offset(component),
            grid,
        )
        for component, fold in enumerate(jax.random.split(key, 3))
    )
    projected, _ = project(velocity, problem)
    scale = float(np.max(np.abs(np.asarray(divergence(enforce_face_constraints(velocity, problem)).data))))
    assert np.max(np.abs(np.asarray(divergence(projected).data))) < 1e-11 * scale

    twice, _ = project(projected, problem)
    for first, second in zip(projected, twice, strict=True):
        assert np.max(np.abs(np.asarray(first.data) - np.asarray(second.data))) < 1e-11


def test_the_step_keeps_the_velocity_divergence_free():
    problem = _problem(_duct(ny=8, nz=8))
    residual = np.asarray(divergence(_advance(problem, 20)).data)
    assert np.max(np.abs(residual)) < 1e-11


def test_a_driven_duct_develops_a_symmetric_forward_profile():
    problem = _problem(_duct(ny=10, nz=10))
    axial = np.asarray(_advance(problem, 40)[0].data)
    assert np.all(axial >= -1e-12)
    assert np.max(np.abs(axial[:, ::-1, :] - axial)) < 1e-11
    assert np.max(np.abs(axial[:, :, ::-1] - axial)) < 1e-11
    # The profile peaks in the middle and vanishes towards the walls.
    middle = axial[0, axial.shape[1] // 2, axial.shape[2] // 2]
    assert middle > axial[0, 0, axial.shape[2] // 2]


def test_damping_rates_follow_the_field_direction():
    problem = _problem(_duct(ny=4, nz=4), magnetic_field=(0.0, 3.0, 0.0), conductivity=2.0, density=4.0)
    rates = problem.damping_rates
    # A field along y damps the two transverse components and leaves its own free.
    assert rates[1] == pytest.approx(0.0)
    assert rates[0] == pytest.approx(2.0 * 9.0 / 4.0)
    assert rates[2] == pytest.approx(2.0 * 9.0 / 4.0)


def test_implicit_damping_stays_stable_past_the_explicit_limit():
    """The damping rate here is far beyond what an explicit step could carry."""
    problem = _problem(_duct(ny=8, nz=8), magnetic_field=(0.0, 30.0, 0.0), dt=2.0e-3)
    assert problem.dt * problem.damping_rates[0] > 1.0, "the test needs a step past the explicit limit"
    axial = np.asarray(_advance(problem, 40)[0].data)
    assert np.all(np.isfinite(axial))
    assert np.max(np.abs(axial)) < 10.0


def test_a_transverse_field_slows_the_flow_it_is_driven_through():
    """Magnetic drag: the same drive reaches a smaller throughput at higher Ha."""
    grid = _duct(ny=10, nz=10)
    throughputs = []
    for strength in (0.0, 3.0, 10.0):
        problem = _problem(grid, magnetic_field=(0.0, strength, 0.0), dt=2.0e-3)
        throughputs.append(float(np.mean(np.asarray(_advance(problem, 60)[0].data))))
    assert throughputs[0] > throughputs[1] > throughputs[2] > 0.0


def test_the_diffusive_step_limit_is_reported_and_binding():
    """Diffusion is explicit, so the limit is real; the field imposes none."""
    problem = _problem(_duct(ny=12, nz=12, nx=3), viscosity=1.0)
    limit = problem.diffusive_step_limit
    assert limit == pytest.approx(1.0 / (2.0 * (9.0 + 36.0 + 36.0)), rel=1e-12)
    # Halving the viscosity doubles the allowed step; the magnetic field, being
    # treated implicitly, does not enter at all.
    assert _problem(_duct(ny=12, nz=12, nx=3), viscosity=0.5).diffusive_step_limit == pytest.approx(
        2.0 * limit, rel=1e-12
    )
    strong = _problem(_duct(ny=12, nz=12, nx=3), magnetic_field=(0.0, 50.0, 0.0))
    assert strong.diffusive_step_limit == pytest.approx(limit, rel=1e-12)


def _channel(cells: int) -> Grid:
    """A plane channel: periodic along x and z, walls at y = +/- 1."""
    return Grid(uniform_faces(2, 0.0, 1.0), uniform_faces(cells, -1.0, 1.0), uniform_faces(2, 0.0, 1.0))


def _poiseuille_error(cells: int, *, drive: float = 1.0, viscosity: float = 1.0) -> float:
    """Return the relative L2 error against the analytic plane-channel profile."""
    grid = _channel(cells)
    base = ChannelProblem(
        grid=grid,
        conditions=(PERIODIC_X, WALL, PERIODIC_X),
        viscosity=viscosity,
        forcing=(drive, 0.0, 0.0),
    )
    problem = ChannelProblem(
        grid=grid,
        conditions=(PERIODIC_X, WALL, PERIODIC_X),
        viscosity=viscosity,
        forcing=(drive, 0.0, 0.0),
        dt=0.4 * base.diffusive_step_limit,
    )
    steps = int(round(4.0 / problem.dt))
    computed = np.asarray(_advance(problem, steps)[0].data)[0, :, 0]
    y = np.asarray(grid.centers[1])
    exact = drive / (2.0 * viscosity) * (1.0 - y**2)
    return float(np.linalg.norm(computed - exact) / np.linalg.norm(exact))


def test_plane_channel_matches_the_analytic_parabola():
    """Steady Stokes flow between plates has the exact profile f(1-y^2)/(2 nu).

    Sixteen cells across the channel give a relative L2 error near 5e-3, which
    is what a second-order scheme gives on a mesh this coarse; the rate itself
    is checked by the refinement test below.
    """
    assert _poiseuille_error(16) < 8.0e-3


def test_the_plane_channel_converges_at_second_order():
    """Refinement must remove the error at the rate the discretization claims."""
    coarse, fine = _poiseuille_error(8), _poiseuille_error(16)
    assert fine < coarse
    order = np.log2(coarse / fine)
    assert 1.7 < order < 2.3, (coarse, fine, order)


def test_a_transverse_field_reduces_the_channel_throughput():
    """The same drive moves less fluid once the field is switched on."""
    grid = _channel(12)
    throughputs = []
    for strength in (0.0, 4.0):
        base = ChannelProblem(
            grid=grid,
            conditions=(PERIODIC_X, WALL, PERIODIC_X),
            magnetic_field=(0.0, strength, 0.0),
            forcing=(1.0, 0.0, 0.0),
        )
        problem = ChannelProblem(
            grid=grid,
            conditions=(PERIODIC_X, WALL, PERIODIC_X),
            magnetic_field=(0.0, strength, 0.0),
            forcing=(1.0, 0.0, 0.0),
            dt=0.4 * base.diffusive_step_limit,
        )
        steps = int(round(2.0 / problem.dt))
        throughputs.append(float(np.mean(np.asarray(_advance(problem, steps)[0].data))))
    assert throughputs[0] > throughputs[1] > 0.0


def test_channel_problem_validates_its_inputs():
    grid = _duct(ny=4, nz=4)
    with pytest.raises(ValueError, match="one boundary condition per axis"):
        ChannelProblem(grid=grid, conditions=(WALL, WALL))
    with pytest.raises(ValueError, match="viscosity must be positive"):
        ChannelProblem(grid=grid, conditions=(WALL,) * 3, viscosity=0.0)
    with pytest.raises(ValueError, match="conductivity must not be negative"):
        ChannelProblem(grid=grid, conditions=(WALL,) * 3, conductivity=-1.0)


def test_a_constant_field_given_as_arrays_is_the_uniform_field_bit_for_bit():
    """Plan step 1.9a: arrays take the same arithmetic as three numbers, down to the implicit shifts."""
    grid = Grid(uniform_faces(3, 0.0, 1.0), tanh_faces(10, -1.0, 1.0, 1.5), tanh_faces(8, -1.0, 1.0, 1.3))
    values = (0.3, 20.0, -1.7)
    uniform = _problem(grid, magnetic_field=values, forcing=(1.0, 0.2, 0.0), dt=1.0e-2)
    arrays = dataclasses.replace(
        uniform, magnetic_field=tuple(np.full(grid.shape, value) for value in values)
    )
    assert arrays.damping_rates == uniform.damping_rates
    assert arrays.peak_field_squared == uniform.peak_field_squared
    keys = jax.random.split(jax.random.PRNGKey(3), 3)
    velocity = tuple(
        Field(
            jax.random.normal(keys[axis], grid.offset_shape(velocity_offset(axis))),
            velocity_offset(axis),
            grid,
        )
        for axis in range(3)
    )
    runs = [
        step(velocity, problem, problem.factorization(), problem.viscous_factorizations())
        for problem in (uniform, arrays)
    ]
    for first, second in zip(*(jax.tree.leaves(run) for run in runs), strict=True):
        assert np.array_equal(np.asarray(first), np.asarray(second))


def test_a_uniform_field_and_conductivity_are_broadcast_not_captured():
    """Under tracing both are broadcast scalars: captured, they were six cell-sized constants per step."""
    from hartmax.core3d import _attribute_value, _constant, _imposed_field
    from hartmax.ops import face_conductivity, face_electromotive_force

    problem = _problem(_duct(), magnetic_field=(0.0, 20.0, 0.0))
    scalar = problem.scalar_conditions

    def electric(velocity):
        conductivity = _constant(problem, _attribute_value, "conductivity")
        return [
            (face_electromotive_force(velocity, _imposed_field(problem), axis, scalar).data, conductivity)
            for axis in range(3)
        ] + [face_conductivity(conductivity, axis, scalar[axis]).data for axis in range(3)]

    captured = jax.make_jaxpr(electric)(zero_velocity(problem)).consts
    assert all(np.size(value) < np.prod(problem.grid.shape) for value in captured)


def test_a_varying_field_is_validated_and_keeps_the_problem_static():
    from hartmax.core3d import ImposedField

    grid = _duct(ny=4, nz=4)
    along = np.linspace(1.0, 2.0, grid.shape[0])[:, None, None] * np.ones(grid.shape)
    problem = _problem(grid, magnetic_field=(0.5, along, 0.0), conductivity=2.0, density=4.0)
    assert isinstance(problem.magnetic_field, ImposedField)
    twin = _problem(grid, magnetic_field=(0.5, along.copy(), 0.0), conductivity=2.0, density=4.0)
    assert problem == twin and hash(problem) == hash(twin)
    assert problem != dataclasses.replace(twin, magnetic_field=(0.5, 2.0 * along, 0.0))
    with pytest.raises(ValueError, match="read-only"):
        problem.magnetic_field.components[1][0, 0, 0] = 0.0
    # One shift per component: the largest rate over the cells, sigma (|B|^2 - B_c^2) / rho.
    assert problem.damping_rates == pytest.approx((2.0 * 4.0 / 4.0, 2.0 * 0.25 / 4.0, 2.0 * 4.25 / 4.0))
    assert problem.peak_field_squared == pytest.approx(4.25)
    for field, message in (
        ((0.0, along[:, :2], 0.0), "do not match"),
        ((0.0, np.where(along > 1.5, np.nan, along), 0.0), "must be finite"),
        ((0.0, np.inf, 0.0), "must be finite"),
        ((1.0, 2.0), "three magnetic field components"),
    ):
        with pytest.raises(ValueError, match=message):
            _problem(grid, magnetic_field=field)
    with pytest.raises(ValueError, match="different grid"):
        _problem(_duct(ny=6, nz=6), magnetic_field=problem.magnetic_field)


def test_the_step_differentiates_and_jits():
    grid = _duct(ny=6, nz=6, nx=2)
    base = _problem(grid, dt=5.0e-3)
    factorization = base.factorization()

    def kinetic(drive):
        problem = _problem(grid, forcing=(drive, 0.0, 0.0), dt=5.0e-3)
        velocity = zero_velocity(problem)
        for _ in range(3):
            velocity, _, _ = step(velocity, problem, factorization)
        return jnp.sum(velocity[0].data ** 2)

    gradient = float(jax.jit(jax.grad(kinetic))(1.0))
    size = 1.0e-5
    difference = (kinetic(1.0 + size) - kinetic(1.0 - size)) / (2.0 * size)
    assert gradient == pytest.approx(float(difference), rel=1e-6)


# The step's stages (plan step 5.1a): a caller that composes them, as the thermal step does, advances
# the same flow. Insulating with transport, thin walls on a stretched one-cell periodic duct, resolved layers.


def _stage_cases() -> tuple[tuple[ChannelProblem, bool], ...]:
    stretched = Grid(uniform_faces(1, 0.0, 1.0), tanh_faces(8, -1.0, 1.0, 1.3), tanh_faces(8, -1.0, 1.0, 1.3))
    thin = dict(magnetic_field=(0.0, 0.5, 4.0), wall_conductance=(0.0, 0.05, 0.08), density=1.3)
    layers = (((2.0, 2.0), (0.1, 0.1)),) * 2
    return (
        (_problem(_duct(6, 6, 2), magnetic_field=(0.0, 0.0, 4.0), advection="limited", density=1.3), False),
        (_problem(stretched, **thin), True),
        (_problem(_duct(6, 6, 1), magnetic_field=(0.0, 0.0, 3.0), wall_layers=(None, layers, layers)), True),
    )


def _random_velocity(problem: ChannelProblem) -> tuple[Field, Field, Field]:
    rng = np.random.default_rng(7)
    noise = (f.replace_data(jnp.asarray(rng.standard_normal(f.data.shape))) for f in zero_velocity(problem))
    return enforce_face_constraints(tuple(noise), problem)


def _identical(first, second) -> bool:
    return all(np.array_equal(a.data, b.data) for a, b in zip(first, second, strict=True))


def test_the_step_is_the_force_and_momentum_stages_it_is_built_from():
    from hartmax.core3d import (
        _advance_momentum,
        _lorentz_from_currents,
        electric_state,
        face_currents,
        face_lorentz_force,
    )

    for problem, implicit in _stage_cases():
        velocity, factorization = _random_velocity(problem), problem.factorization()
        viscous = problem.viscous_factorizations() if implicit else None
        potential, currents, field = face_currents(velocity, problem, factorization)
        force = _lorentz_from_currents(currents, field, problem)
        body = face_lorentz_force(force, problem)
        moved, pressure, *_ = _advance_momentum(velocity, body, problem, viscous)
        stepped, stepped_pressure, stepped_potential = step(velocity, problem, factorization, viscous)
        assert _identical(force, electric_state(velocity, problem, factorization)[1])
        assert _identical((*moved, pressure, potential), (*stepped, stepped_pressure, stepped_potential))


def test_an_extra_force_density_enters_beside_the_forcing():
    """Zero is the step bit for bit; a uniform one is more forcing, divided by the same density."""
    from hartmax.core3d import _advance_momentum, electric_state, face_lorentz_force

    problem = _stage_cases()[1][0]
    velocity, factorization = _random_velocity(problem), problem.factorization()
    viscous = problem.viscous_factorizations()
    body = face_lorentz_force(electric_state(velocity, problem, factorization)[1], problem)
    extra = (0.4, -0.3, 0.2)

    def advance(case, force=None):
        moved, pressure, *_ = _advance_momentum(velocity, body, case, viscous, extra_force=force)
        return (*moved, pressure)

    zero = tuple(f.replace_data(jnp.zeros_like(f.data)) for f in velocity)
    uniform = tuple(f.replace_data(jnp.full_like(f.data, value)) for f, value in zip(velocity, extra))
    more = dataclasses.replace(problem, forcing=tuple(a + b for a, b in zip(problem.forcing, extra)))
    assert _identical(advance(problem, zero), advance(problem))
    # Only the order of one addition differs, so each array agrees to its own rounding.
    for pushed, forced in zip(advance(problem, uniform), advance(more)):
        error, scale = (float(jnp.max(jnp.abs(data))) for data in (pushed.data - forced.data, forced.data))
        assert error <= 1e-13 * scale


def _periodic_box(cells: int = 16) -> Grid:
    faces = uniform_faces(cells, 0.0, 2.0 * np.pi)
    return Grid(faces, faces, uniform_faces(1, 0.0, 1.0))


def _box_problem(field: float, dt: float, **overrides) -> ChannelProblem:
    return ChannelProblem(
        grid=_periodic_box(),
        conditions=(PERIODIC_X,) * 3,
        magnetic_field=(0.0, field, 0.0),
        dt=dt,
        **overrides,
    )


@pytest.mark.parametrize("mode", ["explicit", "implicit"])
@pytest.mark.parametrize(
    ("scheme", "field", "dt"),
    [(EULER, field, dt) for field in (0.0, 10.0) for dt in (0.1, 0.01, 0.001)]
    + [(RK3, 0.0, 0.1), (RK3, 10.0, 0.1), (RK3, 10.0, 0.01)],
    ids=lambda value: (
        getattr(value, "limit", None) is not None and ("rk3" if value.limit else "euler") or str(value)
    ),
)
def test_a_pressure_gradient_force_leaves_the_fluid_at_rest(scheme, field, dt, mode):
    """``p = sin x sin y`` and a force equal to its discrete gradient, across a field along ``y``: no motion.

    The damping rescales ``x`` and ``z`` and not ``y``, so a predictor that scaled only the force left a
    solenoidal remainder the projection could not remove: peak speed 4.4e-2 at B = 10 and dt = 0.1, 2.4e-3 at
    dt = 0.01 (3.6e-2 and 2.4e-3 with implicit viscosity). The stage solves ``H u + (dt/rho) G p = b``,
    ``D u = 0`` exactly, explicit or implicit viscosity, one stage of Euler or three of RK3, and returns the pressure that
    balances the force.
    """
    from hartmax.core3d import _step

    problem = _box_problem(field, dt)
    grid = problem.grid
    x, y = (np.asarray(centres) for centres in grid.centers[:2])
    pressure = Field(
        jnp.asarray(np.sin(x)[:, None, None] * np.sin(y)[None, :, None] * np.ones((1, 1, 1))),
        (CENTER,) * 3,
        grid,
    )
    force = enforce_face_constraints(
        tuple(face_gradient(pressure, axis, PERIODIC_X) for axis in range(3)), problem
    )
    viscous = None if mode == "explicit" else problem.viscous_factorizations(scheme)
    velocity, found, _, (iterations, residual) = _step(
        zero_velocity(problem), problem, problem.factorization(), viscous, scheme, lambda t: force, 0.0
    )
    assert max(float(jnp.max(jnp.abs(component.data))) for component in velocity) < 1e-13
    assert float(jnp.max(jnp.abs(found.data - pressure.data))) < 1e-12
    # One iteration in all: a later RK3 stage starts from the pressure of the one before, which is already exact.
    assert int(iterations) == 1 and float(residual) < 1e-12


@pytest.mark.parametrize("implicit", [False, True])
def test_the_stage_solves_its_saddle_system_next_to_walls(implicit):
    """``H u + (dt/rho) G p = b`` and ``D u = 0`` hold to round-off where ``H`` and ``G`` do not commute.

    Random old velocity and force, walls across ``y`` and ``z``, an oblique field and stretched cells.
    The spectral multiplier is exact for the periodic ``x`` axis only, so the implicit stage iterates.
    """
    from hartmax.core3d import _advance_momentum
    from hartmax.ops import staggered_laplacian

    grid = Grid(uniform_faces(4, 0.0, 1.0), tanh_faces(6, -1.0, 1.0, 1.3), uniform_faces(5, -1.0, 1.0))
    problem = ChannelProblem(
        grid, (PERIODIC_X, WALL, WALL), density=2.0, viscosity=0.3, magnetic_field=(0.2, 1.5, 0.7),
        forcing=(0.1, -0.2, 0.3), dt=0.05,
    )  # fmt: skip
    rng = np.random.default_rng(3)

    def random_fields():
        return tuple(
            Field(
                jnp.asarray(rng.normal(size=grid.offset_shape(velocity_offset(c)))), velocity_offset(c), grid
            )
            for c in range(3)
        )

    velocity, extra = enforce_face_constraints(random_fields(), problem), random_fields()
    viscous = problem.viscous_factorizations() if implicit else None
    new, pressure, info, _ = _advance_momentum(
        velocity, zero_velocity(problem), problem, viscous, extra_force=extra
    )
    conditions = tuple(velocity_condition(problem.conditions, axis) for axis in range(3))
    dt, nu, rho = problem.dt, problem.viscosity, problem.density
    residual = []
    for c, rate in enumerate(problem.damping_rates):
        shift = 1.0 + dt * rate
        b = shift * velocity[c].data + dt * (problem.forcing[c] + extra[c].data) / rho
        lap_new = nu * dt * staggered_laplacian(new[c], conditions).data
        if implicit:
            applied = shift * new[c].data - lap_new
        else:
            b = b + nu * dt * staggered_laplacian(velocity[c], conditions).data
            applied = shift * new[c].data
        gradient = face_gradient(pressure, c, problem.pressure_conditions[c]).data
        residual.append(velocity[c].replace_data(applied + dt / rho * gradient - b))
    scale = max(float(jnp.max(jnp.abs(f.data))) for f in new)
    for field in enforce_face_constraints(tuple(residual), problem):
        assert float(jnp.max(jnp.abs(field.data))) < 1e-10 * scale
    assert float(jnp.max(jnp.abs(divergence(new).data))) < 1e-10 * scale
    assert bool(info.converged) and (int(info.iterations) > 1) == implicit


def test_a_flow_that_is_solenoidal_to_round_off_takes_no_pressure_iteration():
    """A duct driven along ``x`` has divergence at round-off (1e-19): taken as a right-hand side it is noise.

    Conjugate gradients started on it broke down on JAX 0.6.2 (``rho = r . M^-1 r`` negative, NaN after the
    first step), so a divergence under the field's round-off is zero and the stage does not iterate.
    """
    grid = Grid(uniform_faces(4, 0.0, 1.0), tanh_faces(12, -1.0, 1.0, 1.5), tanh_faces(12, -1.0, 1.0, 1.5))
    problem = ChannelProblem(grid, (PERIODIC_X, WALL, WALL), magnetic_field=(0.0, 20.0, 0.0), dt=1e-2)
    run = advance(problem, 5, viscous=problem.viscous_factorizations())
    assert int(jnp.max(run.stage_iterations)) == 0 and float(jnp.max(run.stage_residual)) == 0.0
    assert all(bool(jnp.all(jnp.isfinite(field.data))) for field in run.velocity)


def test_the_last_pressure_starts_the_stage_and_a_zero_right_hand_side_drops_it():
    """Next to walls the stage iterates from zero and stops at once from its own pressure, same answer.

    An exactly zero right-hand side has the tolerance ``rtol |rhs| = 0`` in SOLVAX, which a round-off guess never
    meets: the solve returned NaN, so the guess is dropped there and the stage returns rest.
    """
    from hartmax.core3d import _advance_momentum

    grid = Grid(uniform_faces(4, 0.0, 1.0), tanh_faces(6, -1.0, 1.0, 1.3), uniform_faces(5, -1.0, 1.0))
    problem = ChannelProblem(
        grid, (PERIODIC_X, WALL, WALL), density=2.0, magnetic_field=(0.2, 1.5, 0.7), dt=0.05
    )
    pressure = Field(jnp.asarray(np.random.default_rng(3).normal(size=grid.shape)), (CENTER,) * 3, grid)
    force = enforce_face_constraints(
        tuple(face_gradient(pressure, axis, problem.pressure_conditions[axis]) for axis in range(3)), problem
    )
    viscous, rest = problem.viscous_factorizations(), zero_velocity(problem)
    cold = _advance_momentum(rest, rest, problem, viscous, extra_force=force)
    warm = _advance_momentum(rest, rest, problem, viscous, extra_force=force, pressure=cold[1])
    assert int(cold[2].iterations) > 1 and int(warm[2].iterations) <= 1
    assert float(jnp.max(jnp.abs(warm[1].data - cold[1].data))) < 1e-10 * float(
        jnp.max(jnp.abs(cold[1].data))
    )
    quiet = _advance_momentum(rest, rest, problem, viscous, pressure=pressure)
    assert bool(quiet[2].converged) and int(quiet[2].iterations) == 0
    assert all(float(jnp.max(jnp.abs(field.data))) == 0.0 for field in (*quiet[0], quiet[1]))


def _vortex(problem: ChannelProblem) -> tuple[Field, Field, Field]:
    """The divergence-free vortex ``psi = sin x sin 2y``, exact on the staggered grid through its corner values."""
    xf, yf = (np.asarray(faces) for faces in problem.grid.faces[:2])
    corner = np.sin(xf)[:, None] * np.sin(2.0 * yf)[None, :]
    u = np.diff(corner, axis=1) / np.diff(yf)[None, :]
    v = -np.diff(corner, axis=0) / np.diff(xf)[:, None]
    data = (u[:, :, None], v[:, :, None], np.zeros(problem.grid.shape[:2] + (2,)))
    return tuple(Field(jnp.asarray(d), velocity_offset(axis), problem.grid) for axis, d in enumerate(data))


@pytest.mark.parametrize("implicit", [False, True])
@pytest.mark.parametrize("field", [0.0, 3.0, 30.0])
def test_the_step_is_first_order_in_time_across_magnetic_stiffness(field, implicit):
    """A decaying vortex across a field along ``y``, against the same scheme at a sixteenth of the coarsest step.

    ``dt lambda`` reaches 90 over the coarse steps; the error must still fall at least first order
    on every refinement.
    """
    horizon = 0.4

    def final(steps: int):
        problem = _box_problem(field, horizon / steps, viscosity=0.05)
        viscous = problem.viscous_factorizations() if implicit else None
        trajectory = advance(
            problem, steps, _vortex(problem), factorization=problem.factorization(), viscous=viscous
        )
        return trajectory.velocity

    reference = final(64)
    errors = [
        max(float(jnp.max(jnp.abs(a.data - b.data))) for a, b in zip(final(steps), reference))
        for steps in (4, 8, 16)
    ]
    assert errors[1] < 0.55 * errors[0] and errors[2] < 0.55 * errors[1], errors


def _implicit_channel_error(cells: int, *, step_multiple: float) -> tuple[float, float]:
    """Integrate the plane channel with implicit viscosity at a chosen step size.

    ``step_multiple`` is the step as a multiple of the explicit stability limit,
    so a value above one is a step no explicit scheme could take.
    """
    grid = _channel(cells)
    conditions = (PERIODIC_X, WALL, PERIODIC_X)
    base = ChannelProblem(grid=grid, conditions=conditions, forcing=(1.0, 0.0, 0.0))
    problem = ChannelProblem(
        grid=grid,
        conditions=conditions,
        forcing=(1.0, 0.0, 0.0),
        dt=step_multiple * base.diffusive_step_limit,
    )
    velocity = advance(
        problem, int(round(4.0 / problem.dt)), viscous=problem.viscous_factorizations(), checkpoint=False
    ).velocity
    computed = np.asarray(velocity[0].data)[0, :, 0]
    y = np.asarray(grid.centers[1])
    exact = 0.5 * (1.0 - y**2)
    return float(np.linalg.norm(computed - exact) / np.linalg.norm(exact)), problem.dt


def test_implicit_viscosity_is_stable_far_past_the_explicit_limit():
    """Twenty times the explicit limit: an explicit step would diverge here."""
    error, used = _implicit_channel_error(16, step_multiple=20.0)
    reference = ChannelProblem(
        grid=_channel(16), conditions=(PERIODIC_X, WALL, PERIODIC_X), forcing=(1.0, 0.0, 0.0)
    )
    assert used > 10.0 * reference.diffusive_step_limit
    assert np.isfinite(error) and error < 1.0e-2


def test_implicit_and_explicit_viscosity_reach_the_same_steady_state():
    """The treatment changes the path, not the state the path ends at."""
    explicit = _poiseuille_error(16)
    implicit, _ = _implicit_channel_error(16, step_multiple=0.4)
    assert implicit == pytest.approx(explicit, rel=2.0e-2)


def test_implicit_viscosity_keeps_second_order_convergence():
    coarse, _ = _implicit_channel_error(8, step_multiple=5.0)
    fine, _ = _implicit_channel_error(16, step_multiple=5.0)
    order = np.log2(coarse / fine)
    assert 1.7 < order < 2.3, (coarse, fine, order)


def _manufactured_velocity(point):
    """A divergence-free, no-slip 3-D field: the curl of ``(chi, 0, psi)`` plus an axial flow.

    ``g = (1 - s^2)^2`` and its derivative vanish on the walls ``y, z = +-1``, so every
    component does; ``x`` is periodic. Written once, pointwise, and differentiated by JAX,
    so the source shares nothing with the discrete operators.
    """
    x, y, z = point
    wave = 2.0 * jnp.pi

    def g(s):
        return (1.0 - s**2) ** 2

    psi = jax.grad(lambda *p: g(p[1]) * g(p[2]) * jnp.sin(wave * p[0]), argnums=(0, 1, 2))(x, y, z)
    chi = jax.grad(lambda *p: 0.5 * g(p[1]) * g(p[2]) * jnp.cos(wave * p[0]), argnums=(0, 1, 2))(x, y, z)
    return jnp.stack([psi[1] + g(y) * g(z), chi[2] - psi[0], -chi[1]])


def _manufactured_error(cells: int, advection: str, viscosity: float = 0.2) -> float:
    """March the full step to its steady state under the manufactured source; return the max error."""

    def source(point):
        # Steady momentum with zero pressure: (u . grad) u - nu lap u.
        velocity = _manufactured_velocity(point)
        gradient = jax.jacfwd(_manufactured_velocity)(point)
        laplacian = jnp.trace(jax.hessian(_manufactured_velocity)(point), axis1=1, axis2=2)
        return gradient @ velocity - viscosity * laplacian

    grid = Grid(
        uniform_faces(cells, 0.0, 1.0), tanh_faces(cells, -1.0, 1.0, 1.5), tanh_faces(cells, -1.0, 1.0, 1.2)
    )

    def sample(function, component):
        axes = [grid.faces[a] if a == component else grid.centers[a] for a in range(3)]
        mesh = np.meshgrid(*axes, indexing="ij")
        points = jnp.stack([jnp.asarray(c.ravel()) for c in mesh], axis=1)
        return jax.vmap(function)(points)[:, component].reshape(mesh[0].shape)

    # `step` adds the forcing pointwise, so a face array per component is a body force.
    problem = _problem(
        grid,
        viscosity=viscosity,
        conductivity=0.0,
        forcing=tuple(sample(source, component) for component in range(3)),
        dt=0.05,
        advection=advection,
    )
    factorization, viscous = problem.factorization(), problem.viscous_factorizations()

    @jax.jit
    def march(velocity):
        return jax.lax.fori_loop(0, 1500, lambda _, v: step(v, problem, factorization, viscous)[0], velocity)

    velocity = march(zero_velocity(problem))
    again = step(velocity, problem, factorization, viscous)[0]
    assert max(float(jnp.max(jnp.abs(a.data - b.data))) for a, b in zip(again, velocity, strict=True)) < 1e-12
    return max(
        float(jnp.max(jnp.abs(field.data - sample(_manufactured_velocity, component))))
        for component, field in enumerate(velocity)
    )


@pytest.mark.parametrize("advection", ["central", "limited"])
def test_a_manufactured_flow_converges_at_second_order_with_convection_on(advection):
    """Plan step 1.5b, validation row 8: the full step, convection on, a stretched 3-D mesh.

    Both wall-normal axes are tanh-stretched and every velocity component varies in all
    three directions; the Reynolds number is about 5, so convection is not a perturbation
    (switched off, the error is 4.3 and does not fall). Measured: central 0.246 -> 0.0625
    (order 1.98), limited 0.183 -> 0.0444 (order 2.04) from 12^3 to 24^3.
    """
    coarse, fine = _manufactured_error(12, advection), _manufactured_error(24, advection)
    order = np.log2(coarse / fine)
    assert 1.8 < order < 2.3, (coarse, fine, order)


# --- Reconciliation with the production solver and an independent reference ---
#
# `hartmax.solve(hartmax.duct(...))` solves the same duct as one steady CG solve: the half-width
# is one, the pressure gradient `-dp/dx` enters the momentum equation divided by the density, exactly as
# `ChannelProblem.forcing` does, and `viscosity` is the kinematic one.
#
# `validation.shercliff` closes the loop from outside the package: a Chebyshev
# collocation solve of the governing system, converged to eight digits, sharing
# no operator with either route.


def _duct_mean_velocity(cells: int, hartmann: float, *, resolve_layers: bool = False) -> float:
    """Return the volume-averaged axial velocity of a steady insulating duct."""
    if resolve_layers:
        transverse = wall_resolving_faces(
            cells, -1.0, 1.0, layer_thickness=1.0 / hartmann, cells_in_layer=6, max_ratio=1.35
        )
        spanwise = wall_resolving_faces(
            cells, -1.0, 1.0, layer_thickness=1.0 / np.sqrt(hartmann), cells_in_layer=6, max_ratio=1.35
        )
    else:
        transverse = spanwise = uniform_faces(cells, -1.0, 1.0)
    grid = Grid(uniform_faces(1, 0.0, 1.0), transverse, spanwise)
    problem = ChannelProblem(
        grid=grid,
        conditions=(PERIODIC_X, WALL, WALL),
        conductivity=1.0 if hartmann else 0.0,
        magnetic_field=(0.0, hartmann, 0.0),
        forcing=(1.0, 0.0, 0.0),
        dt=0.02,
    )
    velocity = advance(
        problem,
        400,
        factorization=problem.factorization(),
        viscous=problem.viscous_factorizations(),
    ).velocity
    volumes = np.asarray(grid.cell_volumes())[0]
    return float((np.asarray(velocity[0].data)[0] * volumes).sum() / volumes.sum())


def _production_duct(cells: int, hartmann: float) -> np.ndarray:
    """Solve the same duct through the production fully developed route."""
    return np.asarray(hartmax.solve(hartmax.duct(hartmann, cells)).velocity[0].data[0])


def test_the_hydrodynamic_duct_reconciles_with_the_production_solver():
    """Without a field the two routes agree to well inside their shared truncation error."""
    cells = 32
    production = _production_duct(cells, 0.0)
    grid = Grid(uniform_faces(1, 0.0, 1.0), uniform_faces(cells, -1.0, 1.0), uniform_faces(cells, -1.0, 1.0))
    problem = ChannelProblem(
        grid=grid, conditions=(PERIODIC_X, WALL, WALL), conductivity=0.0, forcing=(1.0, 0.0, 0.0), dt=0.02
    )
    velocity = advance(
        problem, 400, factorization=problem.factorization(), viscous=problem.viscous_factorizations()
    ).velocity
    new = np.asarray(velocity[0].data)[0]
    assert np.linalg.norm(new - production) / np.linalg.norm(production) < 5e-3
    # Both sit within their own discretisation error of the independent reference.
    exact = flow_rate(0.0, 40)
    for mean in (float(new.mean()), float(production.mean())):
        assert abs(mean - exact) / exact < 5e-3


def test_the_duct_converges_to_the_spectral_reference_with_a_field():
    """Second order in the mean velocity, against a reference that shares no code."""
    exact = flow_rate(5.0, 40)
    coarse = abs(_duct_mean_velocity(16, 5.0) - exact) / exact
    fine = abs(_duct_mean_velocity(32, 5.0) - exact) / exact
    assert fine < 0.02
    assert np.log2(coarse / fine) > 1.8


def test_a_wall_resolving_mesh_reaches_the_reference_flow_rate_at_hartmann_20():
    """The layers carry the physics, so the mesh has to resolve them rather than be fine."""
    exact = flow_rate(20.0, 40)
    resolved = _duct_mean_velocity(32, 20.0, resolve_layers=True)
    assert abs(resolved - exact) / exact < 0.02
    # The same cell count spread uniformly cannot resolve the a/Ha layer.
    assert abs(_duct_mean_velocity(32, 20.0) - exact) / exact > 0.1


def test_the_duct_helper_resolves_the_layers_it_names():
    """The mesh follows the physics: a/Ha against the field, a/sqrt(Ha) across it."""
    problem = duct_problem(hartmann=100.0, cells=40)
    transverse, spanwise = (np.diff(problem.grid.faces[axis]) for axis in (1, 2))
    assert transverse.min() < 1.0 / 100.0
    assert spanwise.min() < 1.0 / np.sqrt(100.0)
    # The gentlest stretching that spans the duct, not the finest one available.
    assert transverse.max() / transverse.min() < spanwise.max() / spanwise.min() * 1.0e3
    assert problem.wall_conductance == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="hartmann must not be negative"):
        duct_problem(hartmann=-1.0)


def test_the_public_solve_reaches_the_new_core():
    """`hartmax.solve` dispatches a ChannelProblem to the certified steady solve of :mod:`hartmax.steady`.

    The certificate is relative: the final residual is within ten times the
    tolerance of the residual at rest. An insulating Stokes duct is one CG solve,
    which stops at the tolerance rather than overshooting it as Newton does, so
    an absolute bound would test the route instead of the contract.
    """
    from hartmax.core3d import zero_velocity
    from hartmax.steady import steady_residual

    problem = hartmax.core3d.duct_problem(hartmann=5.0, cells=16)
    solution = hartmax.solve(problem)
    at_rest = steady_residual(zero_velocity(problem), problem)
    scale = max(float(np.sqrt(sum(np.sum(np.asarray(field.data) ** 2) for field in at_rest))), 1.0)
    assert float(np.mean(np.asarray(solution.velocity[0].data))) > 0.0
    assert float(solution.residual_norm) <= 10.0 * 1.0e-9 * scale


# Thin conducting walls (plan step 1.3b): each wall is a sheet with its own potential, reached across
# the half cell and conducting along itself (Walker's condition), solved directly as separable nodes.


def _mean_free(problem: ChannelProblem, seed: int) -> Field:
    volumes = jnp.asarray(problem.grid.cell_volumes())
    data = jax.random.normal(jax.random.PRNGKey(seed), problem.grid.shape, dtype=jnp.float64)
    return Field(data - jnp.sum(volumes * data) / jnp.sum(volumes), (CENTER,) * 3, problem.grid)


def _charge(problem: ChannelProblem, potential: Field, walls):
    """Charge balance at rest and sheet residuals; ``walls=None`` is the replaced first-order closure."""
    from test_em import thin_wall_flux

    from hartmax.ops import face_conductivity, face_current, thin_wall_current, wall_insulated

    scalar = problem.scalar_conditions
    sigma = Field(jnp.full(problem.grid.shape, float(problem.conductivity)), (CENTER,) * 3, problem.grid)
    currents, sheets = [], []
    for axis in range(3):
        conductivity = face_conductivity(sigma, axis, scalar[axis])
        rest = conductivity.replace_data(jnp.zeros_like(conductivity.data))
        current = wall_insulated(
            face_current(potential, conductivity, rest, axis, scalar[axis]), axis, scalar[axis]
        )
        conduction = float(problem.wall_conductance[axis] * problem.conductivity)
        if conduction and walls is None:
            layer = rest.replace_data(rest.data.at[:, [0, -1]].set(potential.data[:, [0, -1]]))
            current = current.replace_data(
                current.data + thin_wall_flux(layer, axis, scalar[axis], conduction, scalar).data
            )
        elif conduction:
            inflow = thin_wall_current(potential, walls[axis], conductivity, axis)
            carried = thin_wall_flux(walls[axis], axis, scalar[axis], conduction, scalar)
            sheets.append(float(jnp.max(jnp.abs(inflow.data - carried.data))))
            current = current.replace_data(current.data + inflow.data)
        currents.append(current)
    return divergence(tuple(currents)), sheets


@pytest.mark.parametrize("stretch", [None, 1.6])
def test_the_wall_potential_converges_at_second_order(stretch):
    """``phi = (y^2 + a) cos(pi z)``, ``a = -1 - 2/(c pi^2)``, meets Walker's ``d_n phi = c d_tt phi`` exactly.

    The adjacent cell value as the wall potential was first order; the sheet unknown is second order.
    """
    shift = -1.0 - 2.0 / (0.1 * np.pi**2)
    errors = []
    for cells in (8, 16, 32):
        faces = uniform_faces(cells, -1.0, 1.0) if stretch is None else tanh_faces(cells, -1.0, 1.0, stretch)
        problem = _problem(Grid(uniform_faces(1, 0.0, 1.0), faces, faces), wall_conductance=(0.0, 0.1, 0.0))
        y, z = problem.grid.centers[1][None, :, None], np.cos(np.pi * problem.grid.centers[2][None, None, :])
        source = Field(jnp.asarray((2.0 - np.pi**2 * (y**2 + shift)) * z), (CENTER,) * 3, problem.grid)
        potential, walls = problem.potential_factorization().solve_with_walls(source)
        exact, volumes = (y**2 + shift) * z, problem.grid.cell_volumes()
        gauge = np.sum(volumes * exact) / np.sum(volumes)
        sheet = np.asarray(walls[1].data)[:, [0, -1]] - ((1.0 + shift) * z - gauge)
        errors.append([np.max(np.abs(sheet)), np.max(np.abs(np.asarray(potential.data) - exact + gauge))])
    # The bound of the other order gates, over the last two levels (tanh wall potential: 1.49, then 1.90).
    assert np.all(np.log2(np.divide(errors[1], errors[2])) > 1.8), errors


def test_a_thin_wall_conserves_charge_and_keeps_the_solve_symmetric():
    """Per cell and per sheet element, with a solve map self-adjoint in the cell volumes."""
    from hartmax.core3d import _solve_potential
    from hartmax.ops import cell_inner_product

    problem = duct_problem(hartmann=20.0, cells=24, wall_conductance=0.05)
    factorization = problem.factorization()
    source, first, second = (_mean_free(problem, seed) for seed in (1, 2, 3))

    def solve(rhs, case=problem):
        return _solve_potential(rhs, case, factorization)

    potential, walls = solve(source)
    balance, sheets = _charge(problem, potential, walls)
    scale = float(jnp.max(jnp.abs(source.data)))
    assert max(float(jnp.max(jnp.abs(balance.data + source.data))), *sheets) < 1e-10 * scale
    forward, backward = (
        float(cell_inner_product(a, solve(b)[0])) for a, b in ((first, second), (second, first))
    )
    assert abs(forward - backward) <= 1e-12 * abs(forward)
    # Mixed precision solves the same sheets, and a vanishing conductance approaches the insulating wall.
    mixed = solve(source, dataclasses.replace(problem, precision="mixed"))[0].data
    assert float(jnp.max(jnp.abs(mixed - potential.data))) < 1e-10 * float(jnp.max(jnp.abs(potential.data)))
    insulating = duct_problem(hartmann=20.0, cells=24).factorization().solve(source).data
    faint = solve(source, dataclasses.replace(problem, wall_conductance=(0.0, 1.0e-8, 0.0)))[0].data
    assert float(jnp.max(jnp.abs(faint - insulating))) < 1e-6 * float(jnp.max(jnp.abs(insulating)))


def test_two_conducting_walls_meet_in_a_charge_conserving_corner():
    """What one sheet delivers to the corner the other receives, and the corner edge conducts nothing."""
    from hartmax.core3d import _solve_potential

    faces = (uniform_faces(5, 0.0, 1.0), tanh_faces(12, -1.0, 1.0, 1.3), tanh_faces(10, -1.0, 1.0, 1.3))
    problem = _problem(Grid(*faces), wall_conductance=(0.0, 0.05, 0.08), conductivity=2.0)
    source = _mean_free(problem, 4)
    potential, walls = _solve_potential(source, problem, problem.factorization())
    balance, _ = _charge(problem, potential, walls)
    assert float(jnp.max(jnp.abs(balance.data + source.data))) < 1e-10 * float(jnp.max(jnp.abs(source.data)))
    factorization = problem.potential_factorization()
    augmented = factorization._corrected(jnp.pad(source.data / 2.0, ((0, 0), (1, 1), (1, 1))))
    inner = augmented[:, 1:-1, 1:-1]
    np.testing.assert_allclose(inner - inner.mean(), potential.data - potential.data.mean(), atol=1e-12)
    assert float(jnp.max(jnp.abs(factorization._apply(augmented)[:, 1:-1, 1:-1] - source.data / 2.0))) < 1e-10
    heights, widths = problem.grid.widths[1:]
    potential = float(jnp.max(jnp.abs(augmented)))
    for row, column in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        corner = augmented[:, row, column]
        along_y = 0.05 * (augmented[:, row, 1 if column == 0 else -2] - corner) / (0.5 * widths[column])
        along_z = 0.08 * (augmented[:, 1 if row == 0 else -2, column] - corner) / (0.5 * heights[row])
        # Each flux is a difference of sheet potentials about 2,000 times larger than it, so
        # round-off scales with the potential over the half widths, not with the flux: measured
        # 1e-16 to 6e-16 of that scale (and 3e-14 to 1.2e-12 of the flux, varying with the platform).
        scale = potential * (0.05 / (0.5 * widths[column]) + 0.08 / (0.5 * heights[row]))
        assert float(jnp.max(jnp.abs(along_y + along_z))) < 1e-14 * scale


# Thin walls on all six faces of a box: the twelve edges join two sheets each, in series, and conduct nothing along.


def _box(c, cells=(4, 5, 6), **overrides) -> ChannelProblem:
    faces = [tanh_faces(n, -0.5, 0.5, 1.5) for n in cells]
    walls = (c,) * 3 if np.ndim(c) == 0 else tuple(c)
    settings = dict(conditions=(WALL,) * 3, wall_conductance=walls, conductivity=1.3, forcing=(0.0,) * 3)
    return _problem(Grid(*faces), **(settings | dict(magnetic_field=(3.0, 1.0, -2.0)) | overrides))


def _wall_network(grid: Grid, c: tuple) -> tuple[np.ndarray, dict]:
    """The charge network link by link: cells, a node per sheet element, one per edge element where two sheets meet."""
    h, centres = grid.widths, grid.centers
    pairs = []
    for axis in range(3):
        b, d = (other for other in range(3) if other != axis)
        for p in np.ndindex(*grid.shape):
            area, q = h[b][p[b]] * h[d][p[d]], p[:axis] + (p[axis] + 1,) + p[axis + 1 :]
            if q[axis] < grid.shape[axis]:
                pairs.append((p, q, area / (centres[axis][q[axis]] - centres[axis][p[axis]])))
            for end in {0, grid.shape[axis] - 1} & {p[axis]}:
                pairs.append((p, (axis, int(end > 0), p[b], p[d]), area / (0.5 * h[axis][end])))
        for side, along in np.ndindex(
            2, 2
        ):  # the sheet conducts along one tangential axis, over the other's width
            t, o = (b, d) if along == 0 else (d, b)
            for i, k in np.ndindex(grid.shape[t], grid.shape[o]):
                node = {t: i, o: k}
                here = (axis, side, node[b], node[d])
                if i + 1 < grid.shape[t]:
                    node[t] = i + 1
                    pairs.append(
                        (
                            here,
                            (axis, side, node[b], node[d]),
                            c[axis] * h[o][k] / (centres[t][i + 1] - centres[t][i]),
                        )
                    )
                for end in {0, grid.shape[t] - 1} & {i}:
                    edge = ("edge", o, k, *sorted(((axis, side), (t, int(end > 0)))))
                    pairs.append((here, edge, c[axis] * h[o][k] / (0.5 * h[t][end])))
    index = {node: n for n, node in enumerate(sorted({x for p in pairs for x in p[:2]}, key=str))}
    stiffness = np.zeros((len(index),) * 2)
    for first, second, g in pairs:
        i, j = index[first], index[second]
        stiffness[[i, j], [j, i]] += g
        stiffness[[i, j], [i, j]] -= g
    return stiffness, index


@pytest.mark.parametrize(
    ("c", "tolerance"), [((0.01,) * 3, 1e-12), ((50.0,) * 3, 1e-12), ((50.0, 1e-3, 1.0), 5e-9)]
)
def test_thin_walls_on_all_six_faces_solve_the_wall_network_exactly(c, tolerance):
    """The fast solve against the network assembled link by link and solved densely, cells and sheets alike.

    Equal ratios agree to round-off (measured 3e-14 and 2e-13); unequal ones lose digits with their contrast,
    2.4e-9 at 5e4, which one float64 defect correction removes."""
    problem = _box(c)
    grid, volumes = problem.grid, problem.grid.cell_volumes()
    source = _mean_free(problem, 5)
    potential, walls = problem.potential_factorization().solve_with_walls(source)
    stiffness, index = _wall_network(grid, c)
    charge = np.zeros(len(index))
    for p in np.ndindex(*grid.shape):
        charge[index[p]] = float(source.data[p]) * volumes[p]
    found = np.linalg.lstsq(stiffness, charge, rcond=None)[0]
    cells = np.array([found[index[p]] for p in np.ndindex(*grid.shape)]).reshape(grid.shape)
    gauge = np.sum(volumes * cells) / np.sum(volumes)
    scale = np.max(np.abs(cells - gauge))
    np.testing.assert_allclose(potential.data, cells - gauge, atol=tolerance * scale)
    for axis, side in np.ndindex(3, 2):
        b, d = (other for other in range(3) if other != axis)
        sheet = np.asarray(walls[axis].data).take(-side, axis=axis)
        exact = [
            [found[index[(axis, side, i, k)]] for k in range(grid.shape[d])] for i in range(grid.shape[b])
        ]
        np.testing.assert_allclose(sheet, np.asarray(exact) - gauge, atol=tolerance * scale)


@pytest.mark.parametrize("walls", [(False, True, True), (True, True, True)])
def test_thin_wall_second_derivatives_agree_in_every_mode_with_differences_of_the_gradient(walls):
    """The implicit solve differentiates at every order: ``d x = A^-1 (d b - dA x)`` again on its own tangent."""
    from hartmax.poisson import fast_diagonal_thin_wall_poisson

    grid = Grid(*[tanh_faces(n, -0.5, 0.5, 1.5) for n in (6, 7, 8)])
    volumes, generator = grid.cell_volumes(), np.random.default_rng(0)
    source = generator.normal(size=grid.shape)
    source = Field(jnp.asarray(source - np.sum(volumes * source) / np.sum(volumes)), (CENTER,) * 3, grid)
    weight = jnp.asarray(generator.normal(size=grid.shape))

    def objective(c):
        conductance = tuple(c if walled else 0.0 for walled in walls)
        potential = fast_diagonal_thin_wall_poisson(grid, (WALL,) * 3, conductance).solve(source).data
        return jnp.sum(weight * potential) + 0.3 * jnp.sum(potential**2)

    # Compiled, as a run differentiates: eagerly, each differentiated primitive is a jitted function of its own.
    gradient = jax.jit(jax.grad(objective))
    hessians = [jax.jit(jax.grad(jax.grad(objective))), jax.jit(jax.jacfwd(jax.jacfwd(objective)))]
    hessians.append(jax.jit(jax.jacfwd(jax.grad(objective))))
    for c in (0.01, 50.0):
        modes = [hessian(c) for hessian in hessians]
        difference = (gradient(1.001 * c) - gradient(0.999 * c)) / (0.002 * c)
        # Measured: modes within 7e-12 of each other, the differences within 2e-6 (their own truncation).
        np.testing.assert_allclose(modes[1:], modes[0], rtol=1e-10)
        assert float(modes[0]) == pytest.approx(float(difference), rel=1e-5)


def test_a_closed_box_keeps_its_charge_operator_symmetric_and_solves_in_float64_only():
    """``W A`` symmetric for the measure of the unknowns; float32 and mixed precision refused (conditioning ~ c/h)."""
    from hartmax.poisson import fast_diagonal_thin_wall_poisson

    grid = Grid(*[tanh_faces(n, -0.5, 0.5, 1.5) for n in (3, 4, 5)])
    factorization = fast_diagonal_thin_wall_poisson(grid, (WALL,) * 3, (50.0, 1e-3, 1.0))
    shape = tuple(len(weight) for weight in factorization.weights)
    size = int(np.prod(shape))
    columns = np.asarray(jax.vmap(factorization._apply)(jnp.eye(size).reshape(size, *shape))).reshape(
        size, size
    )
    stiffness = factorization._measure().reshape(-1)[:, None] * columns.T
    # Measured 1.2e-16; with the corner's link one way only it was 100 % of the entry, and mixed precision diverged.
    assert np.max(np.abs(stiffness - stiffness.T)) < 1e-13 * np.max(np.abs(stiffness))
    data = jnp.zeros(shape)
    with pytest.raises(ValueError, match="float64"):
        factorization._solve_data(data.astype(jnp.float32))
    with pytest.raises(ValueError, match="float64"):
        dataclasses.replace(factorization, precision="mixed")._solve_data(data)


def test_thin_walls_on_all_six_faces_converge_at_second_order_on_cells_sheets_and_edges():
    """``phi`` a product of cosines, with the sources its sheets and edges need: ``lap_t phi - d_n phi / c`` on a
    sheet, ``-(d_n1 phi + d_n2 phi) / c`` on an edge (Kirchhoff with no conduction along it)."""
    wave, phase, c = np.array([2.1, 1.7, 2.6]), np.array([0.3, -0.4, 0.2]), 0.1
    errors = []
    for n in (6, 12, 24):
        problem = _box(c, (n, n, n))
        nodes = [np.concatenate([f[:1], 0.5 * (f[1:] + f[:-1]), f[-1:]]) for f in problem.grid.faces]
        mesh = np.meshgrid(*nodes, indexing="ij")
        exact = np.prod([np.cos(k * x + s) for k, x, s in zip(wave, mesh, phase, strict=True)], axis=0)
        outward = [np.select([x == x.min(), x == x.max()], [-1.0, 1.0], 0.0) for x in mesh]
        normal = [
            o * exact * -k * np.tan(k * x + s) for o, k, x, s in zip(outward, wave, mesh, phase, strict=True)
        ]
        walls = sum(o != 0.0 for o in outward)
        sheet = sum(
            (o != 0.0) * (-(np.sum(wave**2) - k**2) * exact - g / c) for o, k, g in zip(outward, wave, normal)
        )
        data = np.select(
            [walls == 0, walls == 1, walls == 2], [-np.sum(wave**2) * exact, sheet, -sum(normal) / c]
        )
        found = np.asarray(problem.potential_factorization()._solve_data(jnp.asarray(data)))
        volumes, inner = problem.grid.cell_volumes(), (slice(1, -1),) * 3
        error = np.abs(found - exact - np.sum(volumes * (found - exact)[inner]) / np.sum(volumes))
        errors.append([error[inner].max(), error[walls == 1].max(), error[walls == 2].max()])
    # Measured 1.96, 1.98 and 1.99 over the last two levels (cells, sheets, edges); 2.00 on uniform cells.
    assert np.all(np.log2(np.divide(errors[1], errors[2])) > 1.9), errors


def test_thin_walls_on_all_six_faces_conserve_charge_and_power_and_meet_their_limits():
    """Charge per cell and into the walls, the ohmic identity with the wall power, both limits, and the derivative."""
    from hartmax.core3d import _motional, energy_budget, face_currents
    from hartmax.poisson import fast_diagonal_poisson

    def velocity(problem):  # random, with no flow through the walls
        keys = jax.random.split(jax.random.PRNGKey(2), 3)
        faces = [face_gradient(_mean_free(problem, 0), axis, WALL) for axis in range(3)]
        return tuple(
            f.replace_data(jax.random.normal(key, f.shape).at[(slice(None),) * a + ([0, -1],)].set(0.0))
            for a, (key, f) in enumerate(zip(keys, faces))
        )

    insulating = _box(0.0)
    u = velocity(insulating)
    for c in (0.01, 50.0):
        problem = _box(c)
        _, currents, _ = face_currents(u, problem)
        scale = max(float(jnp.max(jnp.abs(j.data))) for j in currents)
        into = sum(
            float(
                jnp.sum(
                    sign
                    * j.data.take(end, axis=a)
                    * jnp.asarray(problem.grid.face_areas(a)).take(end, axis=a)
                )
            )
            for a, j in enumerate(currents)
            for end, sign in ((0, -1.0), (-1, 1.0))
        )
        assert (
            float(jnp.max(jnp.abs(divergence(currents).data))) < 1e-12 * scale and abs(into) < 1e-14 * scale
        )
        budget = energy_budget(u, problem)
        assert abs(float(budget.ohmic_defect)) < 1e-14 * float(budget.scale) and float(budget.wall) > 0.0
    # A vanishing ratio is the insulating box, linearly; a large one the box of equipotential walls, as 1/c.
    potential = face_currents(u, insulating)[0].data
    faint = [face_currents(u, _box(c))[0].data - potential for c in (1e-4, 1e-5)]
    # Measured 1.5e-3: the second-order term at c = 1e-4.
    assert float(jnp.max(jnp.abs(faint[0] - 10.0 * faint[1]))) < 3e-3 * float(jnp.max(jnp.abs(faint[0])))
    source = divergence(_motional(u, insulating)[3])
    grounded = (
        fast_diagonal_poisson(insulating.grid, (BoundaryCondition("dirichlet"),) * 3).solve(source).data / 1.3
    )
    grounded = grounded - jnp.sum(jnp.asarray(insulating.grid.cell_volumes()) * grounded) / np.sum(
        insulating.grid.cell_volumes()
    )
    gaps = [float(jnp.max(jnp.abs(face_currents(u, _box(c))[0].data - grounded))) for c in (1e4, 1e5)]
    assert 9.9 < gaps[0] / gaps[1] < 10.1 and gaps[1] < 1e-5 * float(jnp.max(jnp.abs(grounded)))

    # Reverse mode in the ratio and the field's strength, against central differences.
    problem = _box(0.2)

    def joule(c, strength):
        phi, currents, _ = face_currents(u, problem.with_walls((c, c, c)), field_scale=strength)
        return sum(jnp.sum(j.data**2) for j in currents) + jnp.sum(phi.data * phi.data[::-1])

    slopes, compiled = jax.jit(jax.grad(joule, argnums=(0, 1)))(0.2, 1.0), jax.jit(joule)
    for slope, shifted in zip(slopes, (lambda e: compiled(0.2 + e, 1.0), lambda e: compiled(0.2, 1.0 + e))):
        assert float(slope) == pytest.approx(float(shifted(1e-4) - shifted(-1e-4)) / 2e-4, rel=1e-6)


def test_the_thin_wall_solve_is_not_slower_than_the_krylov_route():
    """Warm and compiled at Ha 100 on 48^2, against GMRES on the first-order closure it replaced.

    A wall-clock ratio is no gate on a shared runner (3.3 there, 10 or more on a quiet machine), so this holds
    that the solve is not slower; the ratio belongs to controlled performance runs."""
    import time

    import solvax

    from hartmax.core3d import _solve_potential

    problem = duct_problem(hartmann=100.0, cells=48, wall_conductance=0.05)
    factorization, source = problem.factorization(), _mean_free(problem, 0)
    problem.potential_factorization()

    def first_order(potential):
        balance = _charge(problem, potential, None)[0]
        return balance.replace_data(-balance.data)

    def krylov(data, inverse=factorization.solve):
        rhs = source.replace_data(data)
        return solvax.gmres(first_order, rhs, precond=inverse, rtol=1e-12, max_restarts=20).x.data

    routes = (
        jax.jit(krylov),
        jax.jit(lambda data: _solve_potential(source.replace_data(data), problem, factorization)[0].data),
    )
    times = ([], [])
    for _ in range(10):
        for route, samples in zip(routes, times, strict=True):
            start = time.perf_counter()
            np.asarray(route(source.data))
            samples.append(time.perf_counter() - start)
    # The first call of each route compiles it.
    ratio = np.median(times[0][1:]) / np.median(times[1][1:])
    assert ratio > 0.9, ratio


def test_resolved_wall_layers_are_frozen_and_checked():
    grid = Grid(uniform_faces(1, 0.0, 1.0), uniform_faces(4, -1.0, 1.0), uniform_faces(4, -1.0, 1.0))
    conditions = (PERIODIC_X, WALL, WALL)
    problem = ChannelProblem(grid, conditions, wall_layers=(None, ([2, [0.1, 0.1]], None), None))
    assert problem.wall_layers == (None, (((2.0, 2.0), (0.1, 0.1)), None), None) and problem.conducting_walls
    assert hash(problem) == hash(ChannelProblem(grid, conditions, wall_layers=problem.wall_layers))
    assert ChannelProblem(
        grid, conditions, wall_layers=(None, *problem.wall_layers[1:2] * 2)
    ).conducting_walls
    deep = Grid(uniform_faces(2, 0.0, 1.0), grid.faces[1], grid.faces[2])
    with pytest.raises(ValueError, match="one cell along the third"):
        ChannelProblem(deep, conditions, wall_layers=(None, *problem.wall_layers[1:2] * 2))
    for layers in ((((1.0, (0.1,)), None), None, None), (None, ((0.0, (0.1,)), None), None)):
        with pytest.raises(ValueError):
            ChannelProblem(grid, conditions, wall_layers=layers)
    with pytest.raises(ValueError):
        ChannelProblem(grid, conditions, wall_conductance=(0.0, 0.1, 0.0), wall_layers=problem.wall_layers)


# Solid walls in the charge balance (plan step 5.4b, ADR 0009 D36): the potential on the extended grid.


_SYMMETRIC = (((4.0, 4, 0.1), (4.0, 4, 0.1)), ((0.5, 4, 0.1), (0.5, 4, 0.1)))
# Unequal cells and thicknesses per wall, and one end insulated, so no corner depth ties.
_UNEQUAL = (((4.0, 4, 0.1), (4.0, 3, 0.06)), ((0.5, 2, 0.08), None))


def _sections(ends=_SYMMETRIC, cells: int = 12, conductivity: float = 3.0):
    """One periodic cell of a square duct, its walls resolved on both axes as ``wall_layers`` and as the same
    cells of ``solid_walls``: each end ``(ratio, cells, thickness)`` or ``None``, the ratio over the fluid's
    ``conductivity``, which the solid walls take as an absolute value."""
    from hartmax.core3d import SolidWall

    base = dataclasses.replace(
        duct_problem(hartmann=20.0, cells=cells, cells_in_layer=3), conductivity=conductivity
    )

    def layer(end):
        return None if end is None else ((end[0],) * end[1], (end[2] / end[1],) * end[1])

    def solid(end):
        return None if end is None else SolidWall(end[2], end[1], 1.0, 1.0, end[0] * conductivity)

    layered = dataclasses.replace(base, wall_layers=(None, *(tuple(map(layer, pair)) for pair in ends)))
    return layered, dataclasses.replace(
        base, solid_walls=((None, None), *(tuple(map(solid, pair)) for pair in ends))
    )


def _noise(problem: ChannelProblem, seed: int = 54):
    keys = jax.random.split(jax.random.PRNGKey(seed), 3)
    shapes = [problem.grid.offset_shape(velocity_offset(axis)) for axis in range(3)]
    noise = tuple(
        Field(jax.random.normal(keys[axis], shapes[axis]), velocity_offset(axis), problem.grid)
        for axis in range(3)
    )
    return project(noise, problem)[0]


@pytest.mark.parametrize("ends", [_SYMMETRIC, _UNEQUAL], ids=["symmetric", "unequal"])
def test_solid_walls_carry_the_currents_of_the_same_walls_resolved_in_cells(ends):
    """A 2-D section with Hartmann walls 4x and side walls 0.5x the fluid's conductivity of 3, equal on every end
    or of unequal cells with one end insulated: PCG on the extended grid gives the resolved path's potential,
    currents and powers, corners included (both take the nearer wall's material), and the Lorentz work is minus
    the dissipation in fluid and walls."""
    from hartmax.core3d import energy_budget, face_currents

    problems = _sections(ends)
    velocity = _noise(problems[0])
    (phi, expected, _), (psi, currents, _) = (face_currents(velocity, problem) for problem in problems)
    volumes = problems[0].grid.cell_volumes()
    centred = [
        np.asarray(p.data) - np.sum(volumes * np.asarray(p.data)) / np.sum(volumes) for p in (phi, psi)
    ]
    assert centred[1] == pytest.approx(centred[0], abs=1e-9 * np.max(np.abs(centred[0])))
    scale = max(float(jnp.max(jnp.abs(current.data))) for current in expected)
    for want, got in zip(expected, currents):
        assert np.asarray(got.data) == pytest.approx(np.asarray(want.data), abs=1e-9 * scale)
    budgets = [energy_budget(velocity, problem) for problem in problems]
    for name in ("lorentz", "joule", "wall"):
        assert float(getattr(budgets[1], name)) == pytest.approx(float(getattr(budgets[0], name)), rel=1e-9)
    work = float(budgets[1].lorentz + budgets[1].joule + budgets[1].wall)
    assert abs(work) <= 1e-9 * float(budgets[1].joule) and float(budgets[1].wall) > 0.0


def test_a_section_in_solid_walls_develops_the_flow_of_its_resolved_walls():
    from hartmax.steady import channel_flow_rate, solve_steady_state

    rates = [
        float(channel_flow_rate(problem, solve_steady_state(problem).velocity[0].data[0]))
        for problem in _sections()
    ]
    assert rates[1] == pytest.approx(rates[0], rel=1e-8)


def test_thinner_solid_walls_tend_to_the_thin_wall_model_at_their_conductance():
    """Hunt's duct at Ha 20: Hartmann walls alone, so no corners, of conductance ratio ``c = sigma_w t / (sigma a)
    = 0.05``, thinned from a/10 to a/40 at that ``c``, approach the thin-wall model's flow rate at second order in
    ``t``: 4.3e-3, 1.1e-3 and 2.8e-4."""
    from hartmax.core3d import SolidWall
    from hartmax.steady import channel_flow_rate, solve_steady_state

    def rate(problem):
        return float(channel_flow_rate(problem, solve_steady_state(problem).velocity[0].data[0]))

    thin = duct_problem(hartmann=20.0, cells=24, wall_conductance=0.05)
    reference, errors = rate(thin), []
    for thickness in (0.1, 0.05, 0.025):
        wall = SolidWall(thickness, 2, 1.0, 1.0, 0.05 / thickness)
        walls = ((None, None), (wall, wall), (None, None))
        errors.append(
            abs(
                rate(dataclasses.replace(thin, wall_conductance=(0.0,) * 3, solid_walls=walls)) / reference
                - 1
            )
        )
    assert errors == pytest.approx([4.3e-3, 1.1e-3, 2.8e-4], rel=0.05)


def test_the_charge_balance_closes_in_the_walls_and_none_leaves_them():
    """The currents through the fluid and its solid walls, on the extended grid. The charge right-hand side's volume
    mean, which the gauge would remove, is rounding: no real source is absorbed. The divergence vanishes in every
    cell, fluid and wall, to the solve's 1e-13; the walls carry current; and the insulated outer faces carry none."""
    from hartmax.core3d import SolidWall, _motional, _solid_wall_solve

    wall = SolidWall(0.1, 2, 1.0, 1.0, 2.0)
    problem = ChannelProblem(
        _duct(10, 10, 4),
        (PERIODIC_X, WALL, WALL),
        magnetic_field=(0.0, 10.0, 0.0),
        forcing=(1.0, 0.0, 0.0),
        dt=0.01,
        solid_walls=((None, None), (wall, wall), (wall, wall)),
    )
    *_, motional = _motional(_noise(problem), problem)
    conjugate, charge = _solid_wall_solve(
        problem.grid, problem.scalar_conditions, problem.solid_walls, 1.0, problem.precision
    )
    padded = tuple(Field(conjugate.padded(flux.data), flux.offset, conjugate.grid) for flux in motional)
    rhs = -divergence(padded).data
    assert abs(float(charge.defect(rhs))) <= 1e-15 * float(jnp.max(jnp.abs(rhs)))
    potential, _ = charge.solve(rhs)
    currents = tuple(
        flux.replace_data(flux.data - inward.data)
        for flux, inward in zip(padded, charge.face_fluxes(potential))
    )
    scale = max(float(jnp.max(jnp.abs(current.data))) for current in currents)
    assert float(jnp.max(jnp.abs(divergence(currents).data))) <= 1e-10 * scale
    solid = np.ones(conjugate.grid.shape, dtype=bool)
    solid[conjugate.fluid] = False
    axial = np.asarray(currents[0].data)[:-1]  # the periodic axis repeats its first face
    assert float(np.max(np.abs(axial[solid]))) > 1e-2 * scale, "the walls carry no current"
    for axis in (1, 2):
        ends = np.moveaxis(np.asarray(currents[axis].data), axis, 0)[[0, -1]]
        assert float(np.max(np.abs(ends))) <= 1e-12 * scale


def test_a_solid_wall_s_electrical_conductivity_is_a_leaf_of_the_charge_solve():
    """Two solid walls' electrical conductivities, put into the cells in the trace, are leaves of the charge solve:
    the derivative of a weighted sum of the fluid's face currents meets a central-difference sweep, its
    Taylor remainder falls at second order, it satisfies the JVP/VJP identity, it meets its own central difference
    on a finer mesh, and a new value does not recompile. The steady solve builds its walls as constants: a gradient
    of its pressure drop in them is planned with the wall-conductance work, and a traced conductivity is refused."""
    from hartmax.core3d import SolidWall, _motional, _solid_wall_currents

    traces = []

    def objective_on(cells):
        wall = SolidWall(0.1, 2, 1.0, 1.0, 2.0)
        problem = ChannelProblem(
            _duct(cells, cells, 1),
            (PERIODIC_X, WALL, WALL),
            magnetic_field=(0.0, 10.0, 0.0),
            forcing=(1.0, 0.0, 0.0),
            dt=0.01,
            solid_walls=((None, None), (wall, wall), (wall, wall)),
        )
        *_, motional = _motional(_noise(problem), problem)
        rng = np.random.default_rng(cells)
        weights = [jnp.asarray(rng.standard_normal(flux.data.shape)) for flux in motional]

        def objective(values):
            traces.append(None)
            _, currents = _solid_wall_currents(motional, problem, {(1, 0): values[0], (2, 1): values[1]})
            return sum(jnp.vdot(weight, current.data) for weight, current in zip(weights, currents))

        return objective

    objective, sigma, direction = objective_on(8), jnp.asarray([2.0, 2.0]), jnp.asarray([1.0, -0.5])
    slope = float(jax.grad(objective)(sigma) @ direction)
    errors = [
        abs(
            float(objective(sigma + h * direction) - objective(sigma - h * direction)) / (2.0 * h) / slope
            - 1.0
        )
        for h in (1e-2, 1e-3)
    ]
    assert errors[1] < 1e-7 and errors[1] < errors[0] / 50.0, errors  # the central difference's own h^2
    base = objective(sigma)
    remainders = [abs(float(objective(sigma + h * direction) - base) - h * slope) for h in (0.1, 0.05, 0.025)]
    assert all(3.5 < coarse / fine < 4.5 for coarse, fine in zip(remainders, remainders[1:])), remainders
    tangent = float(jax.jvp(objective, (sigma,), (direction,))[1])
    assert float(jax.vjp(objective, sigma)[1](1.0)[0] @ direction) == pytest.approx(tangent, rel=1e-10)
    traces.clear()
    jitted = jax.jit(objective)
    jitted(sigma), jitted(1.2 * sigma)
    assert len(traces) == 1, "a new wall conductivity recompiled"
    finer = objective_on(12)
    central = (finer(sigma + 1e-3 * direction) - finer(sigma - 1e-3 * direction)) / 2e-3
    assert float(jax.grad(finer)(sigma) @ direction) == pytest.approx(float(central), rel=1e-6)
    with pytest.raises(jax.errors.ConcretizationTypeError):
        jax.grad(lambda s: SolidWall(0.1, 2, 1.0, 1.0, s).electrical_conductivity)(2.0)


@pytest.mark.slow
def test_solid_walls_meet_ni_2007_table_3_hunts_duct_at_ha_300():
    """A published number for the solid wall. Hunt's duct at Ha 300 has conducting Hartmann walls of
    c = sigma_w t / (sigma a) = 0.1 and insulating side walls: Ni et al. (2007) Table 3 gives its analytic
    Re dp/dx at a flow rate of 4 as 5854.302 (``tests/test_table_i.py``, which checks it against the spectral
    solve). On 48 cells the thin-wall model is 0.66 % below it, converging from 1.6 % on 32. Solid walls of that
    c, a/10, a/20 and a/40 thick, sit 2.3 %, 0.64 % and 0.16 % below the thin-wall model, approaching it at second
    order in the thickness."""
    from hartmax.core3d import SolidWall
    from hartmax.steady import channel_flow_rate, solve_steady_state

    table = 5854.302

    def scaled_gradient(problem):  # Re dp/dx at unit mean velocity, the forcing being one
        return 4.0 / float(channel_flow_rate(problem, solve_steady_state(problem).velocity[0].data[0]))

    thin = duct_problem(hartmann=300.0, cells=48, wall_conductance=0.1)
    reference = scaled_gradient(thin)
    assert reference / table - 1.0 == pytest.approx(-6.55e-3, abs=1e-3)
    below = []
    for thickness in (0.1, 0.05, 0.025):
        wall = SolidWall(thickness, 3, 1.0, 1.0, 0.1 / thickness)
        solid = dataclasses.replace(
            thin, wall_conductance=(0.0,) * 3, solid_walls=((None, None), (wall, wall), (None, None))
        )
        below.append(1.0 - scaled_gradient(solid) / reference)
    assert below == pytest.approx([0.0232, 0.00635, 0.00164], rel=0.05)
    assert all(3.3 < coarse / fine < 4.3 for coarse, fine in zip(below, below[1:]))


def test_solid_walls_lift_the_one_axial_cell_limit_and_conserve_charge_in_3d():
    """Walls resolved in cells on two axes need one axial cell; solid walls take any. In a 3-D duct with a field
    varying along it, the fluid's charge balance closes near the direct solves' rounding, the walls dissipate what
    the Lorentz work does not leave in the fluid, the Lorentz force differentiates in the field's scale both
    ways, and steps run."""
    from hartmax.core3d import SolidWall, electric_state, energy_budget, face_currents

    grid = _duct(10, 10, 4)
    x = np.asarray(grid.centers[0])[:, None, None] * np.ones(grid.shape)
    field = (0.0, 10.0 * (1.0 + 0.5 * np.cos(2.0 * np.pi * x)), 0.0)
    layer = ((2.0, 2.0), (0.05, 0.05))
    with pytest.raises(ValueError, match="one cell along the third"):
        ChannelProblem(grid, (PERIODIC_X, WALL, WALL), wall_layers=(None, (layer, layer), (layer, layer)))
    wall = SolidWall(0.1, 2, 1.0, 1.0, 2.0)
    problem = ChannelProblem(
        grid,
        (PERIODIC_X, WALL, WALL),
        magnetic_field=field,
        forcing=(1.0, 0.0, 0.0),
        dt=0.01,
        solid_walls=((None, None), (wall, wall), (wall, wall)),
    )
    velocity = _noise(problem)
    _, currents, _ = face_currents(velocity, problem)
    scale = max(float(jnp.max(jnp.abs(current.data))) for current in currents)
    assert float(jnp.max(jnp.abs(divergence(currents).data))) <= 1e-10 * scale
    budget = energy_budget(velocity, problem)
    assert float(budget.wall) > 0.0
    assert abs(float(budget.lorentz + budget.joule + budget.wall)) <= 1e-9 * float(budget.joule)

    def force(scale):
        return electric_state(velocity, problem, field_scale=scale)[1][0].data

    # Quadratic in the scale, so the central difference is exact; the gradient runs the adjoint solve.
    tangent, difference = jax.jvp(force, (1.0,), (1.0,))[1], force(1.5) - force(0.5)
    assert np.asarray(tangent) == pytest.approx(
        np.asarray(difference), abs=1e-8 * float(jnp.max(jnp.abs(difference)))
    )
    weights = jnp.asarray(np.random.default_rng(8).standard_normal(difference.shape))
    gradient = float(jax.grad(lambda scale: jnp.vdot(weights, force(scale)))(1.0))
    assert gradient == pytest.approx(float(jnp.vdot(weights, difference)), rel=1e-8)
    moved = velocity
    for _ in range(3):
        moved = step(moved, problem, problem.factorization(), problem.viscous_factorizations())[0]
    assert all(bool(jnp.all(jnp.isfinite(component.data))) for component in moved)


def test_solid_walls_are_checked_and_the_benchmark_s_charge_takes_few_iterations():
    """What a flow's solid walls refuse, how a thermal problem takes them, and the benchmark's charge: steel at
    the pinned 1.2457 times the PbLi's conductivity, 2/23 of the half-width thick on four sides, converges to
    1e-13 in 10 PCG iterations on a random compatible right-hand side, its solution of zero mean."""
    from hartmax.core3d import SolidWall, _solid_wall_solve
    from hartmax.thermal import ThermalProblem, thermal_boundary

    base = duct_problem(hartmann=20.0, cells=12, cells_in_layer=3)
    bare, wall = SolidWall(0.1, 2, 1.0, 1.0), SolidWall(0.1, 2, 1.0, 1.0, 2.0)
    pair = ((None, None), (wall, wall), (None, None))
    layer = ((2.0, 2.0), (0.05, 0.05))
    across = ChannelProblem(base.grid, (PERIODIC_X, BoundaryCondition(PERIODIC), WALL))
    for problem, overrides, message in (
        (base, {"solid_walls": ((None, None), (bare, bare), (None, None))}, "electrical_conductivity"),
        (base, {"solid_walls": ((bare, None), (None, None), (None, None))}, "transverse"),
        (base, {"wall_conductance": (0.0, 0.05, 0.0), "solid_walls": pair}, "beside them"),
        (base, {"wall_layers": (None, None, (layer, layer)), "solid_walls": pair}, "beside them"),
        (
            base,
            {"conductivity": 0.0, "magnetic_field": (0.0, 0.0, 0.0), "solid_walls": pair},
            "conducting fluid",
        ),
        (across, {"conductivity": 1.0, "solid_walls": pair}, "periodic"),
    ):
        with pytest.raises(ValueError, match=message):
            dataclasses.replace(problem, **overrides)
    assert dataclasses.replace(base, solid_walls=None).solid_walls == ((None, None),) * 3
    steel = SolidWall(2.0 / 23.0, 4, 18.3, 4.27, 1.2457)
    walls = ((None, None), (steel, steel), (steel, steel))
    walled = dataclasses.replace(base, solid_walls=walls)
    insulated = thermal_boundary("heat_flux", conductivity=18.3)
    thermal = ThermalProblem(walled, (PERIODIC_X, insulated, insulated), 1.0, 1.0, 0.0)  # the flow's walls
    assert thermal.walls == walls and thermal.thermal_grid.shape == (1, 20, 20)
    with pytest.raises(ValueError, match="only among the flow's solid_walls"):
        ThermalProblem(base, (PERIODIC_X, insulated, insulated), 1.0, 1.0, 0.0, walls=walls)
    with pytest.raises(ValueError, match="give the same, or none"):
        ThermalProblem(
            walled,
            (PERIODIC_X, insulated, insulated),
            1.0,
            1.0,
            0.0,
            walls=((None, None), (bare, bare), (None, None)),
        )
    conjugate, charge = _solid_wall_solve(walled.grid, walled.scalar_conditions, walls, 1.0, "state")
    rhs = jnp.asarray(np.random.default_rng(5).standard_normal(conjugate.grid.shape))
    potential, iterations = charge.solve(rhs - charge.defect(rhs))  # compatible: a net source is refused
    assert int(iterations) <= 12
    assert abs(float(jnp.sum(jnp.asarray(conjugate.grid.cell_volumes()) * potential))) < 1e-10


# Buoyancy in the momentum stages (plan step 5.1e, ADR 0008 D32).


def _buoyant(grid: Grid, flow_conditions, *, density: float = 1.0, field=(0.0, 0.0, 0.0)):
    from hartmax.thermal import ThermalProblem, thermal_boundary

    flow = ChannelProblem(
        grid, flow_conditions, density=density, forcing=(0.0, 0.0, 0.0), dt=1.0e-2, magnetic_field=field
    )
    insulated = thermal_boundary("heat_flux", conductivity=1.0)
    conditions = tuple(c if c.is_periodic else insulated for c in flow_conditions)
    return ThermalProblem(
        flow, conditions, 1.0, 1.0, 300.0, expansion_coefficient=2.0e-3, gravity=(0.0, 0.0, -9.8)
    )


def _buoyant_step(thermal, temperature):
    from hartmax.core3d import _advance_momentum
    from hartmax.thermal import _buoyancy

    flow = thermal.flow
    rest = zero_velocity(flow)
    body = tuple(field.replace_data(jnp.zeros_like(field.data)) for field in rest)
    extra = _buoyancy(Field(jnp.asarray(temperature), (CENTER,) * 3, flow.grid), thermal)
    return _advance_momentum(rest, body, flow, flow.viscous_factorizations(), extra_force=extra)[:2]


def test_a_temperature_stratified_along_gravity_stays_at_rest():
    """The buoyancy of ``T(z)`` is a pure gradient, so the projection takes all of it into the pressure."""
    grid = Grid(uniform_faces(2, 0.0, 1.0), uniform_faces(2, 0.0, 1.0), tanh_faces(8, -1.0, 1.0, 1.3))
    thermal = _buoyant(grid, (PERIODIC_X, PERIODIC_X, WALL))
    z = np.asarray(grid.centers[2])[None, None, :]
    velocity, pressure = _buoyant_step(thermal, np.broadcast_to(300.0 + 3.0 * z**2, grid.shape))
    scale = thermal.flow.dt * 2.0e-3 * 9.8 * 3.0
    assert max(float(jnp.max(jnp.abs(component.data))) for component in velocity) <= 1e-12 * scale
    assert float(jnp.max(jnp.abs(pressure.data))) > 0.0


def test_a_horizontal_temperature_difference_drives_a_circulation():
    """``T(x)`` under vertical gravity is not a gradient: the projection keeps a circulation of its size."""
    grid = Grid(uniform_faces(8, 0.0, 2.0), uniform_faces(1, 0.0, 1.0), uniform_faces(8, -1.0, 1.0))
    thermal = _buoyant(grid, (PERIODIC_X, PERIODIC_X, WALL))
    x = np.asarray(grid.centers[0])[:, None, None]
    velocity, _ = _buoyant_step(thermal, np.broadcast_to(300.0 + np.cos(np.pi * x), grid.shape))
    scale = thermal.flow.dt * 2.0e-3 * 9.8
    assert float(jnp.max(jnp.abs(velocity[2].data))) >= 0.1 * scale
    assert float(jnp.max(jnp.abs(velocity[0].data))) >= 0.1 * scale
    assert float(jnp.max(jnp.abs(divergence(velocity).data))) <= 1e-10 * scale


def test_buoyancy_accelerates_the_flow_independently_of_its_density():
    """The force density scales with ``rho_0`` and is divided by it; the pressure keeps the factor."""
    grid = Grid(uniform_faces(8, 0.0, 2.0), uniform_faces(1, 0.0, 1.0), tanh_faces(8, -1.0, 1.0, 1.3))
    x = np.asarray(grid.centers[0])[:, None, None]
    temperature = np.broadcast_to(300.0 + np.cos(np.pi * x), grid.shape)
    light = _buoyant_step(_buoyant(grid, (PERIODIC_X, PERIODIC_X, WALL)), temperature)
    heavy = _buoyant_step(_buoyant(grid, (PERIODIC_X, PERIODIC_X, WALL), density=2.5), temperature)
    for first, second in zip(light[0], heavy[0]):
        assert float(jnp.max(jnp.abs(first.data - second.data))) <= 1e-13 * float(
            jnp.max(jnp.abs(first.data))
        )
    assert np.allclose(np.asarray(heavy[1].data), 2.5 * np.asarray(light[1].data), rtol=1e-12, atol=1e-12)


def _benard_growth(rayleigh: float, dt: float, chandrasekhar: float = 0.0, window: int = 2) -> float:
    """Growth rate of the critical roll between rigid isothermal plates, heated below, in units of ``alpha/d^2``.

    ``d = nu = alpha = 1``, so ``g beta Delta T = Ra``; a vertical field of ``sigma B^2 = Q``. The rate is
    taken between ``t = window - 1`` and ``window``, after the faster modes have decayed and long before
    saturation.
    """
    from hartmax.thermal import (
        ThermalProblem,
        advance_thermal,
        build_thermal_step,
        initial_thermal_state,
        thermal_boundary,
    )

    wavenumber = 3.117
    grid = Grid(
        uniform_faces(16, 0.0, 2.0 * np.pi / wavenumber),
        uniform_faces(1, 0.0, 1.0),
        uniform_faces(16, 0.0, 1.0),
    )
    field = (0.0, 0.0, float(np.sqrt(chandrasekhar)))
    flow = ChannelProblem(grid, (PERIODIC_X, PERIODIC_X, WALL), magnetic_field=field, dt=dt)
    plates = thermal_boundary("temperature", 1.0, 0.0)
    thermal = ThermalProblem(
        flow,
        (PERIODIC_X, PERIODIC_X, plates),
        1.0,
        1.0,
        0.0,
        expansion_coefficient=1.0,
        gravity=(0.0, 0.0, -rayleigh),
    )
    x, z = np.asarray(grid.centers[0])[:, None, None], np.asarray(grid.centers[2])[None, None, :]
    state = initial_thermal_state(
        thermal, np.broadcast_to(1.0 - z + 1e-8 * np.cos(wavenumber * x) * np.sin(np.pi * z), grid.shape)
    )
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64)
    heat = state.temperature.replace_data(jnp.zeros(grid.shape))
    run = jax.jit(
        lambda start: advance_thermal(thermal_step, start, heat, round(1.0 / dt), checkpoint=False)[0]
    )
    amplitudes = []
    for _ in range(3):
        state = run(state)
        amplitudes.append(float(jnp.max(jnp.abs(state.velocity[2].data))))
    return float(np.log(amplitudes[window] / amplitudes[window - 1]))


def test_benard_convection_sets_in_at_the_critical_rayleigh_number():
    """Rigid plates: onset at ``Ra_c = 1707.76``, ``k_c = 3.117`` (Reid & Harris 1958; Chandrasekhar 1961, Ch. II).

    The constrained momentum stage (``H u + G p = b``, solved exactly) puts the onset at 1675.6 and
    1675.6 for ``dt`` = 2.5e-3 and 1.25e-3: independent of ``dt`` to 0.05, and 1.9 % below ``Ra_c``, which is
    the 16 x 16 mesh. The split stage before it gave 1540.3 and 1602.7, first order in ``dt`` (Richardson
    1665.2, 2.5 % low). A vertical field of ``Q = Ha^2 = 100`` lifts onset to ``Ra_c = 3757``
    (Chandrasekhar 1961, Ch. IV), so ``Ra = 2500`` grows without it and decays with it. The decay is read
    between ``t = 1`` and ``2`` (-6.3): the damped roll is at 5e-13 by ``t = 2``, and later windows read the
    1e-12 floor the discrete hydrostatic imbalance leaves, which is the same before this change and moves
    the sign with ``dt``.
    """
    onsets = []
    for dt in (2.5e-3, 1.25e-3):
        below, above = (_benard_growth(rayleigh, dt) for rayleigh in (1600.0, 1800.0))
        onsets.append(1600.0 - below * 200.0 / (above - below))
    assert abs(onsets[0] - onsets[1]) < 0.1, onsets
    assert 0.98 < onsets[1] / 1707.76 < 1.0, onsets
    assert abs((2.0 * onsets[1] - onsets[0]) / 1707.76 - 1.0) < 0.04, onsets
    assert (
        _benard_growth(2500.0, 1.25e-3) > 0.0 > _benard_growth(2500.0, 1.25e-3, chandrasekhar=100.0, window=1)
    )


def _roll_growth(field: str | None, chandrasekhar: float, damping: str, dt: float = 5e-3) -> float:
    """Growth rate of the critical roll, Pr 0.02 and Ra 2e4 (``kappa = h = 1``, ``Delta T = 1``), by power iteration.

    One wavelength along ``x`` (16 cells), two cells along ``y``, 16 across ``-1 <= z <= 1``; the disturbance is
    the run's departure from the conduction state at rest, rescaled to 1e-7 every interval, and its rate the
    velocity's over the last of 24 intervals of 0.13 (still converging by under 1e-4).
    """
    from hartmax.thermal import (
        ThermalProblem,
        advance_thermal,
        build_thermal_step,
        initial_thermal_state,
        thermal_boundary,
    )

    nu, k, s = 0.02, 3.117 / 2.0, chandrasekhar * 0.02 / 4.0
    grid = Grid(
        uniform_faces(16, 0.0, 2.0 * np.pi / k), uniform_faces(2, 0.0, 1.0), uniform_faces(16, -1.0, 1.0)
    )
    axis = {None: 0, "x": 0, "y": 1, "z": 2}[field]
    magnetic = tuple(float(np.sqrt(s)) if field and index == axis else 0.0 for index in range(3))
    flow = ChannelProblem(
        grid, (PERIODIC_X, PERIODIC_X, WALL), viscosity=nu, magnetic_field=magnetic, dt=dt, advection="limited",
        magnetic_damping=damping,
    )  # fmt: skip
    thermal = ThermalProblem(
        flow, (PERIODIC_X, PERIODIC_X, thermal_boundary("temperature", 1.0, 0.0)), 1.0, 1.0, 0.5,
        joule_heating=False, expansion_coefficient=2e4 * nu / 8.0, gravity=(0.0, 0.0, -1.0), advection="van_leer",
    )  # fmt: skip
    x, z = np.asarray(grid.centers[0])[:, None, None], np.asarray(grid.centers[2])[None, None, :]
    conduction = np.broadcast_to(0.5 - 0.5 * z, grid.shape)
    base = initial_thermal_state(thermal, conduction, zero_velocity(flow))
    state = initial_thermal_state(thermal, conduction + 1e-7 * np.cos(k * x) * np.cos(np.pi * z / 2))
    step, heat = (
        build_thermal_step(thermal, dtype=jnp.float64),
        Field(jnp.zeros(grid.shape), (CENTER,) * 3, grid),
    )
    run = jax.jit(lambda start: advance_thermal(step, start, heat, 26, checkpoint=False)[0])
    rescale = jax.jit(lambda a, b, f: jax.tree_util.tree_map(lambda u, v: u + (v - u) * f, a, b))
    rate, reference = 0.0, 1e-14
    for interval in range(25):
        base, state = run(base), run(state)
        energy = float(sum(jnp.sum((v.data - u.data) ** 2) for u, v in zip(base.velocity, state.velocity)))
        if interval:
            rate = 0.5 * np.log(energy / reference) / (26 * dt)
        state, reference = rescale(base, state, 1e-7 / np.sqrt(energy)), 1e-14
    return rate


def test_a_roll_along_the_field_grows_as_without_it_when_the_lorentz_force_is_explicit():
    """A roll invariant along the field drives no current: its growth is the field-free rate.

    The Chebyshev reference (:func:`validation.thermal.convection_growth_rate`) gives 1.58004 at ``Pr`` 0.02, ``Ra``
    2e4, ``k d`` 3.117, with or without a field along the roll's axis; HARTMAX's 16 x 16 layer gives 1.58247 (+0.15 %).
    At ``Q`` 1e4, ``dt sigma B^2/rho`` 0.25, ``magnetic_damping="explicit"`` gives the field-free rate to 1e-6, and
    the default implicit shift, whose balancing potential force lags a step, 1.32855: 16 % slower. Mistrangelo et
    al.'s Case 2 ran (step 5.4f) at 0.27 and 0.34.
    """
    from validation.thermal import convection_growth_rate

    reference = convection_growth_rate(3.117 / 2.0, 2e4, 0.02).real
    free = _roll_growth(None, 0.0, "implicit")
    explicit = _roll_growth("y", 1e4, "explicit")
    implicit = _roll_growth("y", 1e4, "implicit")
    assert reference == pytest.approx(
        convection_growth_rate(3.117 / 2.0, 2e4, 0.02, chandrasekhar=1e4, field="y").real
    )
    assert free == pytest.approx(reference, rel=2e-3)
    assert explicit == pytest.approx(free, rel=1e-5)  # round-off: the power iteration starts at 1e-7
    assert 0.80 < implicit / free < 0.90
    grid = Grid(uniform_faces(4, 0.0, 1.0), uniform_faces(2, 0.0, 1.0), uniform_faces(4, -1.0, 1.0))
    layer = (PERIODIC_X, PERIODIC_X, WALL)
    with pytest.raises(ValueError, match="under 2"):
        ChannelProblem(grid, layer, magnetic_field=(0.0, 2.0, 0.0), dt=0.5, magnetic_damping="explicit")
    small = ChannelProblem(grid, layer, magnetic_field=(0.0, 2.0, 0.0), dt=0.1, magnetic_damping="explicit")
    with pytest.raises(ValueError, match="under 2"):  # a step passed to the run is held to the same bound
        advance(small, 1, dt=0.6)


# The coupled thermal step's accuracy (plan step 5.1f).


def _thermal_run(thermal, temperature, velocity, source: float, steps: int):
    from hartmax.thermal import build_thermal_step, initial_thermal_state

    thermal_step = jax.jit(build_thermal_step(thermal, dtype=jnp.float64))
    state = initial_thermal_state(thermal, temperature, velocity)
    heat = state.temperature.replace_data(jnp.full(thermal.flow.grid.shape, source))
    for _ in range(steps):
        state, record = thermal_step(state, heat)
    assert bool(record.finite)
    return state


def test_a_carried_and_diffused_wave_converges_at_first_order():
    """At uniform speed ``U`` in a periodic box ``exp(-alpha k^2 t) cos k(x - Ut) + q t / C`` is exact.

    Upwinding at Courant 0.5 and backward Euler both err by O(h) at a fixed Courant number.
    """
    from hartmax.thermal import ThermalProblem

    errors = []
    for cells in (32, 64, 128):
        grid = Grid(uniform_faces(cells, 0.0, 1.0), uniform_faces(1, 0.0, 1.0), uniform_faces(1, 0.0, 1.0))
        flow = ChannelProblem(grid, (PERIODIC_X,) * 3, forcing=(0.0, 0.0, 0.0), dt=0.5 / cells)
        thermal = ThermalProblem(flow, (PERIODIC_X,) * 3, 1.0, 0.05, 0.0)
        rest = zero_velocity(flow)
        carrier = (rest[0].replace_data(jnp.ones_like(rest[0].data)), *rest[1:])
        x = np.asarray(grid.centers[0])[:, None, None]
        state = _thermal_run(thermal, np.cos(2.0 * np.pi * x), carrier, 2.0, cells // 2)
        exact = np.exp(-0.05 * (2.0 * np.pi) ** 2 * 0.25) * np.cos(2.0 * np.pi * (x - 0.25)) + 2.0 * 0.25
        errors.append(float(np.max(np.abs(np.asarray(state.temperature.data) - exact))))
    orders = np.log2(np.divide(errors[:-1], errors[1:]))
    assert np.all((orders > 0.8) & (orders < 1.2)), (errors, orders)


def test_the_coupled_step_converges_at_first_order_in_time():
    """Buoyancy, Joule heat, a drive and heated walls together: temperature and velocity err by O(dt).

    Against a run at dt/32 on the same mesh, to t = 0.2 (ADR 0008, V16).
    """
    from hartmax.thermal import ThermalProblem, thermal_boundary

    grid = Grid(uniform_faces(1, 0.0, 1.0), uniform_faces(8, -1.0, 1.0), uniform_faces(8, -1.0, 1.0))
    y = np.asarray(grid.centers[1])[None, :, None]
    start = np.broadcast_to(300.0 + 0.5 * np.sin(np.pi * y), grid.shape)
    walls = (
        PERIODIC_X,
        thermal_boundary("heat_flux", conductivity=0.2),
        thermal_boundary("temperature", 301.0, 299.0),
    )
    results = {}
    for dt in (0.02, 0.01, 0.005, 0.000625):
        flow = ChannelProblem(
            grid, (PERIODIC_X, WALL, WALL), magnetic_field=(0.0, 5.0, 0.0), forcing=(1.0, 0.0, 0.0), dt=dt
        )
        thermal = ThermalProblem(
            flow, walls, 1.0, 0.2, 300.0, expansion_coefficient=0.05, gravity=(0.0, 0.0, -1.0)
        )
        results[dt] = _thermal_run(thermal, start, None, 0.0, round(0.2 / dt))
    reference = results.pop(0.000625)
    errors = [
        [
            float(jnp.max(jnp.abs(state.temperature.data - reference.temperature.data))),
            max(float(jnp.max(jnp.abs(a.data - b.data))) for a, b in zip(state.velocity, reference.velocity)),
        ]
        for state in results.values()
    ]
    orders = np.log2(np.divide(errors[:-1], errors[1:]))
    assert np.all((orders > 0.8) & (orders < 1.5)), (errors, orders)


@pytest.mark.parametrize("periodic", [True, False])
def test_the_summed_lorentz_force_is_the_boundary_term_and_the_current_is_divergence_free(periodic):
    """T6 (Ni et al. 2012, part III): sum of F dV = (sum over end faces of J_out A r) x B, constant B.

    The face form's half-cell arm turns the sum over cells into end-face terms once div J = 0, on a stretched
    mesh, for a random velocity and a skew field. A walled axis has no end-face current, so its force sums to
    zero; a periodic axis carries the net current times its length.
    """
    from hartmax.core3d import _lorentz_from_currents, face_currents

    x = BoundaryCondition(PERIODIC) if periodic else WALL
    grid = Grid(
        uniform_faces(5, 0.0, 1.5) if periodic else tanh_faces(5, 0.0, 1.5, 1.2),
        tanh_faces(7, -1.0, 1.0, 1.4),
        tanh_faces(6, -1.0, 1.0, 1.3),
    )
    field = np.array([0.3, 1.0, -0.7])
    problem = ChannelProblem(
        grid=grid, conditions=(x, WALL, WALL), conductivity=1.3, magnetic_field=tuple(field)
    )
    _, currents, imposed = face_currents(_random_velocity(problem), problem, problem.factorization())
    force = _lorentz_from_currents(currents, imposed, problem)
    summed = np.array([np.sum(np.asarray(f.data) * grid.cell_volumes()) for f in force])
    scale = sum(np.sum(np.abs(np.asarray(f.data)) * grid.cell_volumes()) for f in force)
    boundary = np.zeros(3)
    for axis, current in enumerate(currents):
        area = np.asarray(grid.face_areas(axis))
        for end, outward in ((0, -1.0), (-1, 1.0)):
            flux = outward * np.take(np.asarray(current.data) * area, [end], axis)
            for component in range(3):
                position = grid.faces[axis][[end]] if component == axis else grid.centers[component]
                other = tuple(index for index in range(3) if index != component)
                boundary[component] += np.sum(flux * np.expand_dims(position, other))
    assert np.max(np.abs(summed - np.cross(boundary, field))) <= 1e-12 * scale
    assert (np.max(np.abs(summed)) > 1e-3 * scale) == periodic
    charge = float(jnp.max(jnp.abs(divergence(currents).data)))
    assert charge <= 1e-12 * max(float(jnp.max(jnp.abs(c.data))) for c in currents)
