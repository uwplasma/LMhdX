"""The 2.0 interface (plan H4.1): Problem, the presets and solve agree with the kernels they wrap.

The kernel constructors ``duct_problem`` and ``axial.fringe_duct`` are the presets through ``channel_kernel``, so
one cheap check pins that each pair builds the same object. The run tests compare ``solve`` on a ``Problem`` with the
kernel run it dispatches to, bit for bit. The derivative tests differentiate the leaves of a ``Problem`` with Taylor
remainders, central differences and the JVP/VJP pairing.
"""

import dataclasses
import inspect
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hartmax
from hartmax import Problem, Solver, duct
from hartmax.axial import fringe_duct as kernel_fringe_duct
from hartmax.core3d import ChannelProblem, advance, duct_problem
from hartmax.fields import Fringe, Func, Table, Uniform
from hartmax.grid import CENTER, NEUMANN, PERIODIC, BoundaryCondition, Field, Grid, axis, uniform_faces
from hartmax.pipe import pipe_problem
from hartmax.problem import (
    _BKZ_DOMAINS,
    Open,
    Sides,
    Thermal,
    Wall,
    bulk_ratio,
    channel,
    channel_kernel,
    fringe_duct,
    pipe,
    q2d,
)
from hartmax.q2d import evolve_q2d, make_q2d_case, solve_q2d
from hartmax.steady import solve_compiled
from hartmax.thermal import (
    ThermalProblem,
    advance_thermal,
    build_thermal_step,
    initial_thermal_state,
    thermal_boundary,
)
from hartmax.units import WallLayer

pytestmark = pytest.mark.numerical


def _same(first, second) -> bool:
    return all(
        np.array_equal(a, b) for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True)
    )


def test_importing_the_facade_changes_no_jax_configuration():
    """The new modules flip no x64, pin no precision and open no cache; ``configure`` does it, explicitly."""
    code = """
import jax
import hartmax, hartmax.fields, hartmax.problem, hartmax.solver
assert not jax.config.jax_enable_x64
assert jax.config.jax_default_matmul_precision is None
assert jax.config.jax_compilation_cache_dir is None
hartmax.configure(dtype="float64")
assert jax.config.jax_enable_x64 and jax.config.jax_default_matmul_precision == "highest"
try:
    hartmax.configure(dtype="float16")
except ValueError:
    pass
else:
    raise AssertionError
"""
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in ("JAX_ENABLE_X64", "JAX_DEFAULT_MATMUL_PRECISION")
        and not key.startswith(("JAX_COMPILATION_CACHE", "JAX_PERSISTENT_CACHE"))
    }
    environment["HARTMAX_COMPILATION_CACHE"] = "0"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120, env=environment)


def test_axis_is_one_dispatcher_over_the_face_constructors():
    from hartmax.grid import geometric_faces, tanh_faces, wall_resolving_faces

    assert np.array_equal(axis(8, -1, 1), uniform_faces(8, -1, 1))
    assert np.array_equal(axis(8, -1, 1, beta=2.0), tanh_faces(8, -1, 1, 2.0))
    assert np.array_equal(axis(8, 0, 1, ratio=1.2), geometric_faces(8, 0, 1, 1.2))
    assert np.array_equal(
        axis(24, -1, 1, layer_thickness=0.1, cells_in_layer=4, max_ratio=None),
        wall_resolving_faces(24, -1, 1, layer_thickness=0.1, cells_in_layer=4, max_ratio=None),
    )
    with pytest.raises(ValueError, match="one of"):
        axis(8, -1, 1, beta=2.0, ratio=1.2)
    with pytest.raises(ValueError, match="blend"):
        axis(8, -1, 1, blend=1.5)


def test_the_kzb_blend_reproduces_the_published_wall_cells():
    """Krasnov, Zikanov and Boeck 2012: z = 0.96 sin(pi xi / 2) + 0.04 xi on 768 cells (plan T7)."""
    widths = np.diff(axis(768, -1.0, 1.0, blend=0.96))
    assert widths.min() == pytest.approx(1.12e-4, rel=1e-2)
    assert widths.max() == pytest.approx(4.03e-3, rel=1e-2)
    faces = axis(768, -1.0, 1.0, blend=0.96)
    assert faces[0] == -1.0 and faces[-1] == 1.0 and np.allclose(faces, -faces[::-1], atol=1e-15)
    assert np.allclose(axis(8, 0.0, 2.0, blend=1e-12), uniform_faces(8, 0.0, 2.0), atol=1e-9)


_SMALL_FRINGE = dict(
    wall_conductance=0.02,
    half_length=1.0,
    upstream=2.0,
    downstream=2.0,
    spacing=1.0,
    cells=8,
    cells_in_layer=2,
)


def test_the_kernel_constructors_build_the_objects_of_the_presets():
    """``duct_problem`` and ``axial.fringe_duct`` are the presets through ``channel_kernel``; ``pipe_problem``
    shares ``pipe_grid``. A layer as thick as the half-width (Ha <= 1) is no layer: that axis is uniform."""
    fields = dataclasses.astuple
    for ha, conductance in ((20.0, 0.05), (0.5, 0.0), (1.0, 0.0)):
        kernel = duct_problem(hartmann=ha, cells=12, cells_in_layer=2, wall_conductance=conductance)
        preset = channel_kernel(duct(ha, 12, cells_in_layer=2, wall_conductance=conductance))[0]
        assert _same(fields(kernel), fields(preset))
        if ha <= 1.0:
            for faces in kernel.grid.faces[1:]:
                np.testing.assert_allclose(faces, uniform_faces(12, -1.0, 1.0), rtol=0, atol=1e-15)
    kernel = kernel_fringe_duct(hartmann=10.0, **_SMALL_FRINGE)
    assert _same(fields(kernel), fields(channel_kernel(fringe_duct(10.0, **_SMALL_FRINGE))[0]))
    preset, kernel = (
        pipe(10, 16, 24, wall_conductance=0.02),
        pipe_problem(hartmann=10, radial=16, azimuthal=24, wall_conductance=0.02),
    )
    assert _same(preset.grid.faces, kernel.grid.faces) and preset.grid.geometry == kernel.grid.geometry
    assert (preset.B.strength, preset.bc[0].conductance, preset.forcing[2]) == (
        kernel.hartmann,
        kernel.wall_conductance,
        kernel.forcing,
    )
    with pytest.raises(NotImplementedError, match="Stokes"):
        hartmax.solve(preset.replace(advection="central"), Solver(method="newton"))


def test_resolved_walls_are_the_kernel_wall_layers():
    new = duct(
        10,
        32,
        walls=dict(
            y=Wall(layers=(WallLayer("lithium", 0.5, 0.1, 4),)),
            z=Wall(layers=(WallLayer("steel", 1e-12, 0.1, 4),)),
        ),
    )
    base = duct_problem(hartmann=10.0, cells=32)
    conducting, insulating = ((0.5,) * 4, (0.025,) * 4), ((1e-12,) * 4, (0.025,) * 4)
    old = ChannelProblem(
        base.grid,
        base.conditions,
        magnetic_field=base.magnetic_field,
        forcing=(1.0, 0.0, 0.0),
        dt=1.0,
        wall_layers=(None, (conducting, conducting), (insulating, insulating)),
    )
    found, expected = hartmax.solve(new), hartmax.solve(old)
    assert _same(found.velocity, expected.velocity) and _same(found.potential, expected.potential)


def test_a_flow_rate_sets_the_drive_of_the_stokes_duct_exactly():
    unit, driven = hartmax.solve(duct(20, 32)), hartmax.solve(duct(20, 32, flow_rate=4.0))
    assert float(driven.flow_rate) == pytest.approx(4.0, rel=1e-13)
    assert float(driven.pressure_gradient) == pytest.approx(4.0 / float(unit.flow_rate), rel=1e-13)
    scaled = jax.tree.map(lambda a: a * driven.pressure_gradient, unit.velocity)
    assert _same(scaled, driven.velocity)
    with pytest.raises(ValueError, match="not both"):
        hartmax.solve(duct(20, 32).replace(flow_rate=4.0))
    with pytest.raises(NotImplementedError, match="constant-flux"):
        hartmax.solve(duct(20, 32, flow_rate=4.0, advection="central"))


def test_the_open_axis_takes_an_inlet_profile_and_a_thermal_wall_its_temperature():
    from hartmax.problem import channel_kernel, thermal_kernel

    problem = fringe_duct(10.0, upstream=2.0, downstream=2.0, spacing=1.0, cells=8, cells_in_layer=2)
    profile = np.linspace(0.0, 1.0, 64).reshape(8, 8)
    kernel, forcing, scale, rate, _ = channel_kernel(
        problem.replace(bc=(Open(profile), Wall(0.02), Wall(0.02)))
    )
    assert (
        kernel.open_axis == 0
        and kernel.conditions[0].is_mixed
        and np.array_equal(kernel.conditions[0].lower, profile)
    )
    assert forcing is None and scale == 1.0 and rate == 1.0
    closed = duct(10, 24).replace(
        bc=("periodic", Sides(Wall(temperature=1.0), Wall(heat_flux=2.0)), Wall(heat_flux=0.0)),
        thermal=Thermal(1.0, 0.5, 0.0),
    )
    heated = thermal_kernel(closed, channel_kernel(closed)[0])
    assert heated.thermal_conditions[1].kinds == ("dirichlet", "neumann")
    assert heated.thermal_conditions[1].lower == 1.0 and heated.thermal_conditions[1].upper == -2.0 / 0.5
    with pytest.raises(NotImplementedError, match="heat transport in an open duct is not implemented"):
        thermal_kernel(problem.replace(thermal=Thermal(1.0, 0.5, 0.0)), kernel)


def test_the_q2d_preset_is_the_kernel_q2d_bit_for_bit_and_differentiates_in_its_coefficients():
    problem = q2d(shape=(16, 16))
    found = hartmax.solve(problem, Solver(dt=0.01, steps=20))
    expected = solve_q2d(make_q2d_case(shape=(16, 16), dt=0.01, steps=20))
    assert np.array_equal(found.fields["vorticity"], expected.vorticity)
    assert np.array_equal(found.fields["velocity"][0], expected.velocity_x)

    def energy(p):
        return jnp.sum(hartmax.solve(p, Solver(dt=0.01, steps=20)).fields["vorticity"] ** 2)

    gradient = jax.grad(energy)(problem)
    old = jax.grad(
        lambda nu, friction: jnp.sum(
            evolve_q2d(
                problem.initial_vorticity,
                viscosity=nu,
                hartmann_friction=friction,
                dt=0.01,
                steps=20,
            )[0]
            ** 2
        ),
        argnums=(0, 1),
    )(problem.viscosity, problem.hartmann_friction)
    assert float(gradient.viscosity) == pytest.approx(float(old[0]), rel=1e-12)
    assert float(gradient.hartmann_friction) == pytest.approx(float(old[1]), rel=1e-12)
    with pytest.raises(ValueError, match="dt and steps"):
        hartmax.solve(problem)


def _heated_duct():
    grid = Grid(uniform_faces(1, 0.0, 1.0), uniform_faces(8, -1.0, 1.0), uniform_faces(8, -1.0, 1.0))
    new = Problem(
        grid,
        bc=("periodic", Wall(heat_flux=0.0), Sides(Wall(heat_flux=0.0), Wall(heat_flux=1.0))),
        B=Uniform(0.0, 10.0, 0.0),
        forcing=(1.0, 0.0, 0.0),
        thermal=Thermal(
            1.0, 0.05, 0.0, expansion_coefficient=0.02, gravity=(0.0, 0.0, -1.0), heat_source=0.5
        ),
    )
    wall = BoundaryCondition(NEUMANN)
    flow = ChannelProblem(
        grid,
        (BoundaryCondition(PERIODIC), wall, wall),
        magnetic_field=(0.0, 10.0, 0.0),
        forcing=(1.0, 0.0, 0.0),
        dt=2.0e-3,
    )
    conditions = (
        BoundaryCondition(PERIODIC),
        thermal_boundary("heat_flux", conductivity=0.05),
        thermal_boundary("heat_flux", 0.0, 1.0, conductivity=0.05),
    )
    heated = ThermalProblem(
        flow,
        conditions,
        specific_heat=1.0,
        thermal_conductivity=0.05,
        reference_temperature=0.0,
        expansion_coefficient=0.02,
        gravity=(0.0, 0.0, -1.0),
    )
    return new, flow, heated


def test_the_heated_duct_run_is_the_kernel_thermal_run_bit_for_bit():
    new, flow, heated = _heated_duct()
    found = hartmax.solve(new, Solver(dt=2.0e-3, steps=40))
    state = initial_thermal_state(heated, 0.0)
    source = Field(jnp.full(flow.grid.shape, 0.5), (CENTER,) * 3, flow.grid)
    step = build_thermal_step(heated, dtype=jnp.result_type(float))
    final, history = jax.jit(lambda s: advance_thermal(step, s, source, 40))(state)
    assert _same((found.temperature, found.velocity), (final.temperature, final.velocity))
    assert _same(found.history, history)
    assert bool(jnp.all(found.history.finite)) and found.history.heat_balance_residual.shape == (40,)
    # Restarting from the end state is the same as going on: 20 + 20 steps equal 40 steps.
    half = hartmax.solve(new, Solver(dt=2.0e-3, steps=20), start=None)
    from hartmax.thermal import ThermalState

    compiled = hartmax.solver._thermal_program.cache_info()
    resumed = hartmax.solve(
        new,
        Solver(dt=2.0e-3, steps=20),
        start=ThermalState(half.velocity, half.temperature, jnp.asarray(20 * 2.0e-3)),
    )
    assert np.max(np.abs(np.asarray(resumed.temperature.data) - np.asarray(final.temperature.data))) < 1e-12
    # The second chunk runs the first one's program: one compile for a run in chunks.
    now = hartmax.solver._thermal_program.cache_info()
    assert now.hits == compiled.hits + 1 and now.currsize == compiled.currsize
    with pytest.raises(ValueError, match="no start and no heat"):
        hartmax.solve(new)
    # A heat source and an initial temperature are leaves, differentiated through the scan.
    solver = Solver(dt=2.0e-3, steps=5)

    def heat(source, start):
        thermal = dataclasses.replace(new.thermal, heat_source=source, initial_temperature=start)
        return jnp.sum(hartmax.solve(new.replace(thermal=thermal), solver).temperature.data)

    slope = jax.grad(heat, argnums=(0, 1))(0.5, 0.0)
    step = 1.0e-4
    central = [
        (heat(0.5 + step, 0.0) - heat(0.5 - step, 0.0)) / (2 * step),
        (heat(0.5, step) - heat(0.5, -step)) / (2 * step),
    ]
    assert [float(g) for g in slope] == pytest.approx([float(c) for c in central], rel=1e-6)
    with pytest.raises(NotImplementedError, match="concrete drive"):
        jax.grad(lambda q: jnp.sum(hartmax.solve(q, solver).temperature.data))(new)


def test_the_unsteady_duct_is_the_kernel_projection_run_bit_for_bit(tmp_path):
    problem = duct(5, 12, cells_in_layer=3)
    run = hartmax.solve(problem, Solver(dt=0.01, steps=8))
    kernel = ChannelProblem(
        problem.grid,
        duct_problem(hartmann=5.0, cells=12, cells_in_layer=3).conditions,
        magnetic_field=(0.0, 5.0, 0.0),
        forcing=(1.0, 0.0, 0.0),
        dt=0.01,
    )
    expected = advance(kernel, 8, viscous=kernel.viscous_factorizations())
    assert _same(run.velocity, expected.velocity) and _same(run.pressure, expected.pressure)
    assert np.array_equal(run.history["kinetic_energy"], expected.kinetic_energy)
    scheme = hartmax.core3d.RK3  # the same step under the three-stage scheme, which is rk3
    stages = advance(kernel, 8, viscous=kernel.viscous_factorizations(scheme), scheme=scheme)
    three = hartmax.solve(problem, Solver(method="rk3", dt=0.01, steps=8))
    assert _same(three.velocity, stages.velocity) and not _same(three.velocity, run.velocity)
    # The explicit Lorentz force reaches the kernel, and survives the TOML round trip.
    explicit = dataclasses.replace(kernel, magnetic_damping="explicit")
    from hartmax.config import dumps, load

    path = tmp_path / "explicit.toml"
    path.write_text(dumps(problem, Solver(dt=0.01, steps=8, magnetic_damping="explicit")))
    found = hartmax.solve(problem, load(path).solver)
    expected = advance(explicit, 8, viscous=explicit.viscous_factorizations())
    assert _same(found.velocity, expected.velocity) and not _same(found.velocity, run.velocity)
    # Under cfl the bound is checked at dt, the largest step, not at the kernel's placeholder step of 1.
    held = hartmax.solve(problem, Solver(dt=0.01, steps=2, cfl=0.5, magnetic_damping="explicit"))
    assert bool(np.all(held.history["finite"]))
    with pytest.raises(ValueError, match="under 2"):
        hartmax.solve(problem, Solver(dt=0.1, steps=2, cfl=0.5, magnetic_damping="explicit"))


def test_the_four_fields_are_pytrees_and_agree_on_a_uniform_field(tmp_path):
    base = duct(20, 32)
    reference = hartmax.solve(base).velocity[0].data
    path = tmp_path / "table.npz"
    axes = np.linspace(-1.0, 1.0, 5)
    zeros = np.zeros((5, 5))
    np.savez(path, y=axes, z=axes, bx=zeros, by=20.0 * np.ones((5, 5)), bz=zeros)
    uniform = lambda x, y, z, a: (0 * x, a[0] + 0 * y, 0 * z)  # noqa: E731
    for field in (Func(uniform, jnp.array([20.0])), Table(str(path))):
        found = hartmax.solve(base.replace(B=field)).velocity[0].data
        assert float(jnp.max(jnp.abs(found - reference))) < 1e-10 * float(jnp.max(jnp.abs(reference)))
    for field in (Uniform(0.0, 3.0, 4.0), Fringe(2.0, 3.0), Table("t.npz", 2.0), Func(uniform, (1.0, 2.0))):
        leaves, tree = jax.tree.flatten(field)
        assert jax.tree.unflatten(tree, leaves).__class__ is field.__class__
    assert jax.tree.leaves(Uniform(0.0, 3.0, 4.0)) == [5.0]
    assert Uniform(0.0, 3.0, 4.0).direction == (0.0, 0.6, 0.8)
    assert len(jax.tree.leaves(base)) == 4  # forcing (3) and the field strength; no unsupported leaf
    with pytest.raises(NotImplementedError, match="Func parameter"):
        jax.grad(lambda a: hartmax.solve(base.replace(B=Func(uniform, a))).flow_rate)(jnp.array([20.0]))


def test_ha_derivative_has_a_second_order_taylor_remainder_and_matches_central_differences():
    """dp/dHa of a flow-rate-driven Stokes duct, the grid frozen at Ha 20 (plan 5.5)."""
    base = duct(20, 32, flow_rate=4.0)

    def pressure_gradient(ha):
        return hartmax.solve(base.replace(B=Uniform(0.0, ha, 0.0))).pressure_gradient

    value, slope = jax.value_and_grad(pressure_gradient)(20.0)
    assert float(value) == pytest.approx(25.865404698155118, rel=1e-8)
    step = 1.0e-3
    central = (pressure_gradient(20.0 + step) - pressure_gradient(20.0 - step)) / (2 * step)
    assert float(slope) == pytest.approx(float(central), rel=1e-7)
    remainders = [
        abs(float(pressure_gradient(20.0 + eps)) - float(value) - eps * float(slope))
        for eps in (0.8, 0.4, 0.2)
    ]
    assert 3.6 < remainders[0] / remainders[1] < 4.4 and 3.6 < remainders[1] / remainders[2] < 4.4
    assert remainders[2] > 1e-6  # well above the solver's noise: the ratio is the curvature, not round-off


def test_the_problem_gradient_pairs_forward_and_reverse_mode():
    base = duct(20, 32)

    def response(problem):
        found = hartmax.solve(problem)
        return jnp.concatenate([found.velocity[0].data[0, ::5, ::5].ravel(), found.flow_rate[None]])

    leaves, tree = jax.tree.flatten(base)
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    tangent = jax.tree.unflatten(tree, [jax.random.normal(keys[0], jnp.shape(leaf)) for leaf in leaves])
    primal, forward = jax.jvp(response, (base,), (tangent,))
    _, pullback = jax.vjp(response, base)
    weight = jax.random.normal(keys[1], primal.shape)
    reverse = pullback(weight)[0]
    left = float(jnp.vdot(forward, weight))
    right = sum(
        float(jnp.vdot(a, b)) for a, b in zip(jax.tree.leaves(tangent), jax.tree.leaves(reverse), strict=True)
    )
    assert left == pytest.approx(right, rel=1e-9)


def test_the_problem_gradient_follows_the_physics():
    base = duct(20, 32)
    # The flux is linear in the drive and falls with the field: both leaves of the gradient follow.
    gradient = jax.grad(lambda p: hartmax.solve(p).flow_rate)(base)
    flux = float(hartmax.solve(base).flow_rate)
    assert float(gradient.forcing[0]) == pytest.approx(flux, rel=1e-8)
    assert (
        float(gradient.forcing[1]) == pytest.approx(0.0, abs=1e-9 * flux) and float(gradient.B.strength) < 0.0
    )
    step = 1.0e-3 * 20.0
    central = (
        hartmax.solve(base.replace(B=Uniform(0.0, 20.0 + step, 0.0))).flow_rate
        - hartmax.solve(base.replace(B=Uniform(0.0, 20.0 - step, 0.0))).flow_rate
    ) / (2 * step)
    assert float(gradient.B.strength) == pytest.approx(float(central), rel=1e-6)


def test_what_cannot_be_differentiated_yet_is_refused_not_silently_zero():
    base = duct(20, 32)
    with pytest.raises(NotImplementedError, match="viscosity"):
        jax.grad(lambda nu: hartmax.solve(base.replace(viscosity=nu)).flow_rate)(1.0)
    with pytest.raises(NotImplementedError, match="wall conductance"):
        jax.grad(
            lambda c: hartmax.solve(pipe(20, 16, 16).replace(bc=(Wall(c), "periodic", "periodic"))).flow_rate
        )(0.05)
    with pytest.raises(TypeError, match="abstract"):
        jax.jit(lambda ha: hartmax.solve(base.replace(B=Uniform(0.0, ha, 0.0))).flow_rate)(20.0)
    with pytest.raises(ValueError, match="nonzero primal"):
        jax.grad(lambda b: hartmax.solve(base.replace(B=Uniform(b, 0.0 * b, 0.0))).flow_rate)(0.0)
    # The closed-over problem jits, compiling the objective once.
    objective = jax.jit(jax.grad(lambda f: hartmax.solve(base.replace(forcing=(f, 0.0, 0.0))).flow_rate))
    assert float(objective(1.0)) == pytest.approx(float(hartmax.solve(base).flow_rate), rel=1e-8)


@pytest.mark.parametrize(
    ("hartmann", "reynolds", "cells", "method"),
    [(20, 40, 12, "march"), (20, 20, 12, "march"), (20, 10, 12, "newton"), (100, 20, 16, "newton")],
)
def test_auto_marches_an_open_duct_while_the_courant_step_is_within_four_damping_steps(
    hartmann, reynolds, cells, method
):
    """The measured regimes of plan H.10.9 (62 axial cells, warm seconds Newton / march: 15.9 / 5.35, 5.2 / 3.4, 1.7 / 3.9, 33.8 / 41.6)."""
    duct_ = fringe_duct(
        hartmann,
        wall_conductance=0.02,
        spacing=0.5,
        cells=cells,
        cells_in_layer=3 if cells == 12 else 4,
        flow_rate=4.0 * reynolds,
        advection="central",
        growth=1.0,
    )
    assert Solver().resolve(duct_) == method == Solver(method=method).resolve(duct_)


def test_the_solver_resolves_its_method_and_refuses_what_the_kernels_cannot_do():
    stokes, inertial = duct(20, 32), duct(20, 32, advection="central")
    assert Solver().resolve(stokes) == "stokes" and Solver().resolve(inertial) == "newton"
    assert Solver(steps=3, dt=0.1).resolve(stokes) == "euler"
    assert Solver(dt=0.01, steps=2).resolve(q2d(shape=(8, 8))) == "ifrk4"
    with pytest.raises(ValueError, match="dt and steps"):
        Solver().resolve(q2d(shape=(8, 8)))
    with pytest.raises(NotImplementedError, match="'implicit' is not implemented"):
        Solver(method="implicit").resolve(stokes)
    inflow = fringe_duct(10.0, advection="central", **_SMALL_FRINGE)
    assert {Solver(method=m).resolve(inflow) for m in ("newton", "march")} == {"newton", "march"}
    for method, problem in (("march", inertial), ("march", stokes)):
        with pytest.raises(ValueError, match="does not fit"):
            Solver(method=method).resolve(problem)
    with pytest.raises(ValueError, match="one of"):
        Solver(method="rk4").resolve(stokes)
    with pytest.raises(ValueError, match="does not fit"):
        Solver(method="newton").resolve(stokes)
    with pytest.raises(ValueError, match="does not fit"):
        Solver(method="stokes").resolve(inertial)
    with pytest.raises(ValueError, match="dt and steps"):
        Solver(method="euler").resolve(stokes)
    with pytest.raises(ValueError, match="no start"):
        hartmax.solve(stokes, start="rest")
    with pytest.raises(ValueError, match="bc"):
        Problem(stokes.grid, bc=("periodic", "slip", "wall")).ends(1)
    with pytest.raises(NotImplementedError, match="Open axis is x"):
        hartmax.solve(Problem(stokes.grid, bc=("periodic", Open(), "wall"), flow_rate=1.0))
    with pytest.raises(NotImplementedError, match="one conductance"):
        hartmax.solve(stokes.replace(bc=("periodic", Sides(Wall(0.1), Wall(0.2)), "wall")))
    with pytest.raises(ValueError, match="not both"):
        Wall(temperature=1.0, heat_flux=1.0)


def test_the_root_solve_takes_the_kernel_problems():
    legacy = duct_problem(hartmann=10.0, cells=16)
    assert np.array_equal(hartmax.solve(legacy).velocity[0].data, solve_compiled(legacy).velocity[0].data)
    with pytest.raises(TypeError, match="no solver"):
        hartmax.solve(legacy, Solver())


def test_the_channel_preset_follows_the_boeck_krasnov_zienicke_conventions():
    ratio = bulk_ratio(20.0)
    assert (bulk_ratio(10.0), ratio) == (pytest.approx(0.90008, abs=1e-5), pytest.approx(0.95000, abs=1e-5))
    problem = channel(R=700, ha=20.0, cells=(4, 4, 32))
    reynolds = 700 * 20.0 * ratio
    assert reynolds == pytest.approx(13300.0, rel=1e-5) and problem.viscosity == pytest.approx(1.0 / reynolds)
    assert problem.B.strength == pytest.approx(20.0 * np.sqrt(problem.viscosity)) and problem.B.direction == (
        0.0,
        0.0,
        1.0,
    )
    assert problem.grid.extent[:2] == pytest.approx(
        (2 * np.pi, 0.8 * np.pi)
    ) and problem.flow_rate == pytest.approx(1.6 * np.pi)
    assert np.array_equal(problem.grid.z_faces, axis(32, -1.0, 1.0, blend=0.96))
    assert np.array_equal(
        channel(re=reynolds, ha=20.0, cells=(4, 4, 32)).grid.y_faces, problem.grid.y_faces
    )  # the same row, by Re
    spanwise = channel(re=6667, ha=30.0, field="spanwise", cells=(4, 4, 16), stretch=dict(beta=2.0))
    assert spanwise.grid.extent[:2] == pytest.approx((2 * np.pi, np.pi)) and spanwise.B.direction == (
        0.0,
        1.0,
        0.0,
    )
    assert np.array_equal(spanwise.grid.z_faces, axis(16, -1.0, 1.0, beta=2.0))
    for bad in (
        dict(re=1000.0, ha=20.0),
        dict(R=700.0, ha=21.0),
        dict(R=700.0, re=1.0, ha=20.0),
        dict(R=700.0),
    ):
        with pytest.raises(ValueError):
            channel(**bad)
    with pytest.raises(ValueError, match="wall_normal"):
        channel(re=1.0, field="up")


# Boeck, Krasnov and Zienicke 2007, Table 1: (R, Ha) -> R_av = Uav delta / nu, Re_tau, c_f.
_BKZ_ROWS = {
    (450, 10): (405.0, 240.7, 7.06e-3),
    (450, 15): (420.0, 359.2, 6.50e-3),
    (450, 20): (427.0, 475.8, 6.21e-3),
    (450, 30): (435.0, 710.8, 5.93e-3),
    (500, 10): (450.0, 268.2, 7.11e-3),
    (500, 15): (466.7, 398.8, 6.49e-3),
    (500, 20): (475.0, 528.4, 6.18e-3),
    (500, 30): (483.3, 785.9, 5.87e-3),
    (700, 10): (630.055, 365.0, 6.72e-3),
    (700, 15): (653.33, 538.0, 6.02e-3),
    (700, 20): (665.0, 708.6, 5.67e-3),
    (700, 30): (676.0, 1047.3, 5.33e-3),
    (900, 10): (810.1, 456.0, 6.34e-3),
    (900, 15): (840.0, 681.3, 5.84e-3),
    (900, 20): (855.0, 891.9, 5.44e-3),
    (900, 25): (864.0, 1101.0, 5.20e-3),
}


def test_the_boeck_krasnov_zienicke_table_is_self_consistent():
    """Re_tau = Re_av sqrt(c_f / 2) holds to 6.4e-4 on all 16 rows (plan T27); the laminar floors follow."""
    assert set(_BKZ_ROWS) == set(_BKZ_DOMAINS)
    for (R, ha), (r_av, re_tau, cf) in _BKZ_ROWS.items():
        assert re_tau == pytest.approx(ha * r_av * np.sqrt(cf / 2.0), rel=6.4e-4)
        assert r_av == pytest.approx(
            R * bulk_ratio(float(ha)), rel=1.2e-3
        )  # row (450, 20) prints 427 for 427.5
    for (R, ha), floor in (
        ((450, 10), 5.486e-3),
        ((450, 30), 4.756e-3),
        ((500, 30), 4.281e-3),
        ((700, 20), 3.166e-3),
        ((900, 25), 2.411e-3),
    ):
        ratio, reynolds = bulk_ratio(float(ha)), R * ha * bulk_ratio(float(ha))
        wall_shear = ha * np.sinh(ha) / (np.cosh(ha) - 1.0) / ratio  # in U0 / d, U0 = Uav / ratio
        assert 2.0 * wall_shear / reynolds == pytest.approx(floor, rel=1e-3)


def test_a_spanwise_field_leaves_the_laminar_channel_a_parabola_and_a_wall_normal_one_is_refused():
    """A field parallel to the walls drives no current in laminar flow: Poiseuille, G Re_av = 3 (c_f = 6 / Re_av)."""
    from validation.gci import grid_convergence

    def drive(cells):
        problem = channel(re=6667, ha=30.0, field="spanwise", cells=(1, 1, cells), stretch=dict(ratio=1.0))
        found = hartmax.solve(problem)
        assert float(found.flow_rate) == pytest.approx(problem.flow_rate, rel=1e-12)
        return float(found.pressure_gradient) * 6667

    result = grid_convergence(drive(16), drive(32), drive(64), 2.0)
    assert 1.95 < result.order < 2.05 and result.extrapolated == pytest.approx(3.0, rel=1e-5)


def test_the_hartmann_channel_carries_no_net_current_and_meets_the_exact_profile():
    """H2.3: no net spanwise current; the drive meets ``G = B^2 Uav t / (1 - t)``, ``t = tanh Ha / Ha``, at second order.

    Without the condition the mean flow would be damped too, and the drive would be ``B^2 Uav / (1 - t)``, ten times higher.
    """
    from hartmax.core3d import face_currents
    from hartmax.ops import face_inner_product
    from validation.gci import grid_convergence

    ha, re = 10.0, 1000.0
    t = np.tanh(ha) / ha
    exact = ha**2 / re * t / (1.0 - t)

    def drive(cells):
        problem = channel(re=re, ha=ha, cells=(1, 1, cells), lengths=(1.0, 1.0), stretch=dict(ratio=1.0))
        found = hartmax.solve(problem)
        z = problem.grid.centers[2]
        profile = (np.cosh(ha) - np.cosh(ha * z)) / (np.cosh(ha) - np.sinh(ha) / ha)
        error = np.max(np.abs(np.asarray(found.velocity[0].data)[0, 0] - profile))
        kernel = channel_kernel(problem)[0]
        currents = face_currents(found.velocity, kernel)[1]
        ones = currents[1].replace_data(jnp.ones_like(currents[1].data))
        net = face_inner_product(currents[1], ones, 1, kernel.scalar_conditions[1])
        assert kernel.open_circuit_axes == (1,) and abs(float(net)) < 1e-12
        return float(found.pressure_gradient), error

    (g1, e1), (g2, e2), (g3, e3) = (drive(cells) for cells in (64, 128, 256))
    result = grid_convergence(g1, g2, g3, 2.0)
    assert 1.9 < result.order < 2.1 and result.extrapolated == pytest.approx(exact, rel=1e-4)
    assert e3 < 1e-3 and 3.5 < e2 / e3 < 4.5 and e1 > e2
    # The undamped mean is implicit too: RK3 at dt sigma B^2 = 40, where it grew as 1e8 before, settles on the same
    # flow; at 1000 Crank-Nicolson barely damps the layers, so atol=1 only checks that the run stays bounded.
    problem = channel(re=re, ha=ha, cells=(1, 1, 64), lengths=(1.0, 1.0), stretch=dict(ratio=1.0))
    steady = hartmax.solve(problem)
    driven = problem.replace(flow_rate=None, forcing=(float(steady.pressure_gradient), 0.0, 0.0))
    for product, steps, tolerance in ((40.0, 200, 1e-5), (1000.0, 60, 1.0)):
        run = hartmax.solve(driven, Solver(method="rk3", dt=product * re / ha**2, steps=steps))
        assert np.allclose(run.velocity[0].data, steady.velocity[0].data, rtol=0, atol=tolerance)


def test_a_field_across_a_periodic_axis_of_an_open_duct_is_refused():
    problem = fringe_duct(10.0, upstream=2.0, downstream=2.0, spacing=1.0, cells=8, cells_in_layer=2)
    with pytest.raises(NotImplementedError, match="inflow-outflow duct"):
        channel_kernel(
            problem.replace(bc=(Open(np.ones((8, 8))), "periodic", Wall(0.0)), B=Uniform(0.0, 0.0, 10.0))
        )


def test_the_beginner_example_solves_and_differentiates_the_duct(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples/problem_example.py"
    done = subprocess.run(
        [sys.executable, script], cwd=tmp_path, timeout=250, check=True, capture_output=True, text=True
    )
    values = {
        line.split("=")[0].strip(): float(line.split("=")[1])
        for line in done.stdout.splitlines()
        if "=" in line and "Solving" not in line
    }
    assert values["flow rate"] == pytest.approx(4.0, rel=1e-12)
    assert values["pressure gradient"] == pytest.approx(25.9527, rel=1e-5)
    # The flux is fixed, so the field raises the drive, and the drive is linear in the flux.
    assert 1.0 < values["d(pressure gradient)/d(field strength)"] < 1.2
    drive = values["d(pressure gradient)/d(flow rate)"]
    assert drive == pytest.approx(values["pressure gradient"] / 4.0, rel=1e-6)


# Differentiable walls (plan H4.2, T35). The drive of a flow-rate duct is the response: G(c) = dp/dx.


def _drive(problem):
    return hartmax.solve(problem).pressure_gradient


def _hunt(wall, cells=24, ha=20.0):
    return duct(ha, cells, flow_rate=4.0, walls=dict(y=wall))


def _central(function, x, step):
    return (function(x * (1 + step)) - function(x * (1 - step))) / (2 * x * step)


def test_a_walls_numbers_are_leaves_and_the_insulating_wall_is_structure():
    assert jax.tree.leaves(Wall()) == [] and jax.tree.leaves(Wall(0.0)) == []
    assert jax.tree.leaves(Wall(0.05)) == [0.05]
    assert jax.tree.leaves(Wall(conductivity=2.0, thickness=0.025)) == [2.0, 0.025]
    layered = Wall(layers=(WallLayer("a", 2.0, 0.1, 3), WallLayer("b", 0.5, 0.2, 2)), temperature=1.0)
    leaves, tree = jax.tree.flatten(layered)
    assert leaves == [2.0, 0.1, 0.5, 0.2]
    assert (
        jax.tree.unflatten(tree, leaves) == layered
    )  # the cell counts and the thermal condition are structure
    problem = duct(20, 24, walls=dict(y=Wall(0.05), z=Sides(Wall(), Wall(conductivity=3.0, thickness=0.1))))
    flat, tree = jax.tree.flatten(problem)
    assert flat[-3:] == [0.05, 3.0, 0.1] and len(flat) == 7
    assert jax.tree.unflatten(tree, flat).bc == problem.bc
    with pytest.raises(ValueError, match="not both"):
        hartmax.solve(_hunt(Wall(0.05, conductivity=1.0, thickness=0.05)))
    with pytest.raises(ValueError, match="together"):
        hartmax.solve(_hunt(Wall(conductivity=1.0)))
    with pytest.raises(ValueError, match="conducting fluid"):
        hartmax.solve(duct(0, 24, flow_rate=4.0, walls=dict(y=Wall(conductivity=1.0, thickness=0.05))))


def test_the_thin_wall_forms_its_conductance_from_conductivity_and_thickness():
    by_conductance = hartmax.solve(_hunt(Wall(0.05)))
    by_material = hartmax.solve(_hunt(Wall(conductivity=2.0, thickness=0.025)))
    assert _same(
        (by_material.velocity, by_material.potential), (by_conductance.velocity, by_conductance.potential)
    )
    # c = sigma_w t_w / sigma: a wall as conducting as a fluid of twice the conductivity is half as conducting.
    heavy = _hunt(Wall(conductivity=2.0, thickness=0.05)).replace(conductivity=2.0)
    assert _same(
        hartmax.solve(heavy).velocity,
        hartmax.solve(heavy.replace(bc=("periodic", Wall(0.05), "wall"))).velocity,
    )


def test_the_wall_conductance_derivative_meets_the_derivative_standard():
    """T35: central differences with the plateau, Taylor order 2, JVP against VJP, and one program for every value."""
    hartmax.enable_x64()

    def drive(c):
        return _drive(_hunt(Wall(c, conducting=True)))

    value, slope = jax.jit(jax.value_and_grad(drive))(0.05)
    compiled = jax.jit(drive)  # the differences and remainders trace once, not per call
    assert float(value) == pytest.approx(float(_drive(_hunt(Wall(0.05)))), rel=1e-9)
    for step in (1e-3, 1e-4):
        assert float(slope) == pytest.approx(float(_central(compiled, 0.05, step)), rel=1e-6)
    assert float(jax.jvp(drive, (0.05,), (1.0,))[1]) == pytest.approx(float(slope), rel=1e-9)
    remainders = [
        abs(float(compiled(0.05 + eps)) - float(value) - eps * float(slope)) for eps in (0.016, 0.008, 0.004)
    ]
    assert 3.6 < remainders[0] / remainders[1] < 4.4 and 3.6 < remainders[1] / remainders[2] < 4.4
    # A new conductance is a new argument of the same compiled program: no retrace, no recompile.
    from hartmax.solver import _program

    objective, before = jax.jit(jax.grad(drive)), _program.cache_info()
    values = [float(objective(c)) for c in (0.03, 0.05, 0.07)]
    assert objective._cache_size() == 1 and _program.cache_info().misses <= before.misses + 1
    assert values[1] == pytest.approx(float(slope), rel=1e-9) and values[0] > values[1] > values[2] > 0.0
    sweep = jax.vmap(jax.grad(drive))(jnp.array([0.03, 0.05, 0.07]))
    np.testing.assert_allclose(sweep, values, rtol=1e-9)


def test_conductivity_and_thickness_are_distinct_directions_of_the_conductance():
    sigma, thickness = 2.0, 0.025

    def drive(k, t):
        return _drive(_hunt(Wall(conductivity=k, thickness=t)))

    c_slope = jax.grad(lambda c: _drive(_hunt(Wall(c))))(sigma * thickness)
    d_k, d_t = jax.grad(drive, argnums=(0, 1))(sigma, thickness)
    assert float(d_k) == pytest.approx(
        thickness * float(c_slope), rel=1e-9
    )  # the chain rule, each through its own leaf
    assert float(d_t) == pytest.approx(sigma * float(c_slope), rel=1e-9)
    assert float(d_k) == pytest.approx(float(_central(lambda k: drive(k, thickness), sigma, 1e-3)), rel=1e-6)
    assert float(d_t) == pytest.approx(float(_central(lambda t: drive(sigma, t), thickness, 1e-3)), rel=1e-6)
    mixed = jax.jvp(drive, (sigma, thickness), (0.3, -0.7))[1]
    assert float(mixed) == pytest.approx(0.3 * float(d_k) - 0.7 * float(d_t), rel=1e-9)
    assert abs(float(d_k) / float(d_t) - thickness / sigma) < 1e-9 and float(d_t) > 0.0


def test_the_wall_leaves_of_a_problem_pair_forward_and_reverse_mode():
    base = _hunt(Wall(0.05)).replace(bc=("periodic", Wall(0.05), Wall(conductivity=1.5, thickness=0.04)))

    def response(problem):
        found = hartmax.solve(problem)
        return jnp.concatenate([found.velocity[0].data[0, ::5, ::5].ravel(), found.pressure_gradient[None]])

    leaves, tree = jax.tree.flatten(base)
    assert len(leaves) == 8
    keys = jax.random.split(jax.random.PRNGKey(3), 2)
    tangent = jax.tree.unflatten(tree, [jax.random.normal(keys[0], jnp.shape(leaf)) for leaf in leaves])
    primal, forward = jax.jvp(response, (base,), (tangent,))
    reverse = jax.vjp(response, base)[1](weight := jax.random.normal(keys[1], primal.shape))[0]
    right = sum(
        float(jnp.vdot(a, b)) for a, b in zip(jax.tree.leaves(tangent), jax.tree.leaves(reverse), strict=True)
    )
    assert float(jnp.vdot(forward, weight)) == pytest.approx(right, rel=1e-8)
    assert all(np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(reverse))


def test_resolved_layers_differentiate_in_conductivity_and_thickness_as_the_thin_wall_does_to_a_percent():
    def drive(k, t):
        return _drive(_hunt(Wall(layers=(WallLayer("steel", k, t, 6),)), cells=32))

    k, t, compiled = 1.0, 0.05, jax.jit(drive)  # the differences trace once, not per call
    d_k, d_t = jax.jit(jax.grad(drive, argnums=(0, 1)))(k, t)
    assert float(d_k) == pytest.approx(float(_central(lambda x: compiled(x, t), k, 1e-3)), rel=1e-6)
    assert float(d_t) == pytest.approx(float(_central(lambda x: compiled(k, x), t, 1e-3)), rel=1e-6)
    thin = jax.grad(lambda x: _drive(_hunt(Wall(conductivity=k, thickness=x), cells=32)))(t)
    assert float(d_t) == pytest.approx(float(thin), rel=1e-2) and float(d_t) != float(thin)
    # Measured 0.76 % and 0.55 %: Hunt's wall depends on the product, to the percent by which a resolved wall differs from a thin one.
    assert float(d_k * k / (d_t * t)) == pytest.approx(1.0, rel=1e-2)


def test_two_conducting_axes_differentiate_through_the_corner_correction():
    both = duct(20, 24, flow_rate=4.0, walls=dict(y=Wall(0.05), z=Wall(0.1)))
    for index, c in ((1, 0.05), (2, 0.1)):

        def drive(x, index=index):
            walls = [Wall(0.05), Wall(0.1)]
            walls[index - 1] = Wall(x)
            return _drive(both.replace(bc=("periodic", *walls)))

        assert float(jax.grad(drive)(c)) == pytest.approx(float(_central(drive, c, 1e-3)), rel=1e-6)


def test_the_wall_derivative_is_refused_where_it_is_not_defined_or_not_yet_available():
    hartmax.enable_x64()
    with pytest.raises(ValueError, match="insulating"):
        jax.grad(lambda c: _drive(_hunt(Wall(c))))(0.0)
    with pytest.raises(TypeError, match="conducting=True"):
        jax.jit(lambda c: _drive(_hunt(Wall(c))))(0.05)
    with pytest.raises(NotImplementedError, match="one conductance"):
        jax.grad(
            lambda c: _drive(_hunt(Wall(c)).replace(bc=("periodic", Sides(Wall(c), Wall(2.0 * c)), "wall")))
        )(0.05)
    # An open duct and an unsteady run take the primal; their derivative in a wall number is NaN, not a silent zero.
    fringe = fringe_duct(10.0, **_SMALL_FRINGE)
    gradient = jax.grad(lambda q: hartmax.solve(q).pressure_drop(-1.0, 1.0))(fringe)
    solved = hartmax.solve(fringe)
    drop = float(solved.pressure_drop(-1.0, 1.0))
    assert np.isnan(float(gradient.bc[1].conductance)) and float(solved.flow_rate) == pytest.approx(
        4.0, rel=1e-8
    )
    exact = hartmax.solve(fringe.replace(bc=(Open(), Wall(jnp.asarray(0.02)), Wall(0.02))))
    assert float(exact.pressure_drop(-1.0, 1.0)) == drop
    # The Stokes solution is linear in the flow rate, so its derivative is the drop over the rate.
    assert float(gradient.flow_rate) == pytest.approx(drop / 4.0, rel=1e-8)
    # The inlet profile is solved at the primal field and held, so d drop / d strength is the held-inlet duct's.
    held = fringe.replace(
        bc=(Open(np.asarray(channel_kernel(fringe)[0].conditions[0].lower)), *fringe.bc[1:])
    )
    drops = [
        hartmax.solve(held.replace(B=Fringe(10.0 + h, 1.0))).pressure_drop(-1.0, 1.0) for h in (1e-3, -1e-3)
    ]
    assert float(gradient.B.strength) == pytest.approx(float(drops[0] - drops[1]) / 2e-3, rel=1e-8)
    with pytest.raises(NotImplementedError, match="flow rate"):
        jax.grad(lambda q: hartmax.solve(q).pressure_drop(-1.0, 1.0))(fringe.replace(advection="central"))


def test_a_heated_rk3_run_holds_the_smaller_of_the_two_courant_limits_and_euler_refuses_cfl():
    new = _heated_duct()[0]
    plain = hartmax.solve(new, Solver(method="rk3", dt=2.0e-3, steps=5))
    assert bool(jnp.all(plain.history.finite)) and not _same(
        plain.temperature, hartmax.solve(new, Solver(dt=2.0e-3, steps=5)).temperature
    )
    low = hartmax.solve(new, Solver(method="rk3", dt=1.0, steps=40, cfl=0.2))
    capped = hartmax.solve(
        new, Solver(method="rk3", dt=1.0, steps=40, cfl=1.5)
    )  # 1.5 * sqrt(3) > upwind's 0.8
    assert float(jnp.max(low.history.advective_cfl)) < 0.2 * 1.7321
    assert 0.79 < float(jnp.max(capped.history.advective_cfl)) <= 0.8
    with pytest.raises(ValueError, match="a heated one under rk3"):
        hartmax.solve(new, Solver(dt=2.0e-3, steps=2, cfl=0.5))
    # statistics through solve: a run in two parts is the run in one, and statistics=False drops carried sums
    counted = Solver(method="rk3", dt=2.0e-3, steps=2, statistics=True)
    whole = hartmax.solve(new, dataclasses.replace(counted, steps=4)).statistics
    half = hartmax.solve(new, counted)
    parts = hartmax.solve(new, counted, start=half.state).statistics
    assert all(np.allclose(whole[k], parts[k], rtol=1e-12, atol=1e-14) for k in whole)
    dropped = hartmax.solve(new, dataclasses.replace(counted, statistics=False), start=half.state)
    assert "statistics" not in dropped.fields


# hartmax.ensemble: members over devices. In process there is one CPU device, a plain vmap; four are forced in a child.
_BOX = Grid(axis(8, 0.0, 2.0), axis(8, 0.0, 2.0), axis(8, -1.0, 1.0))
_RUN = Solver(method="euler", dt=0.01, steps=4)


def _channel(strength):
    field = Uniform(strength=strength, direction=(0.0, 0.0, 1.0))
    return Problem(
        _BOX, bc=("periodic", "periodic", "wall"), B=field, forcing=(1.0, 0.0, 0.0), advection="limited"
    )


def _worst(found, serial) -> float:
    pairs = zip(jax.tree.leaves(found), jax.tree.leaves(serial), strict=True)
    return max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in pairs)


def _velocity(problem):
    return hartmax.solve(problem, _RUN).velocity


def test_an_ensemble_of_field_strengths_is_the_serial_loop_with_its_gradient():
    """The strength is an argument of the run in time, so a Hartmann sweep is one program; its members match the
    loop, which builds each member's factorization at its own field, to 3e-16, and so does the gradient."""
    strengths = [1.0, 3.5]
    serial = [_velocity(_channel(b)) for b in strengths]
    found = hartmax.ensemble(_velocity, [_channel(jnp.asarray(b)) for b in strengths])
    assert found[0].data.shape == (2, *serial[0][0].data.shape)
    assert _worst(found, jax.tree.map(lambda *m: jnp.stack(m), *serial)) < 1e-14
    one = hartmax.ensemble(_velocity, [_channel(jnp.asarray(3.5))])  # one member
    assert _worst(one, jax.tree.map(lambda u: u[None], serial[1])) < 1e-14

    def energy(scale, members):
        return sum(jnp.sum(u.data**2) for u in members(scale))

    batched = jax.grad(energy)(
        1.0, lambda s: hartmax.ensemble(_velocity, [_channel(s * b) for b in strengths])
    )
    looped = jax.grad(energy)(1.0, lambda s: [u for b in strengths for u in _velocity(_channel(s * b))])
    assert float(batched) == pytest.approx(float(looped), rel=1e-12)
    loop = lambda s: float(energy(s, lambda t: [u for b in strengths for u in _velocity(_channel(t * b))]))  # noqa: E731
    assert float(batched) == pytest.approx((loop(1.0 + 1e-5) - loop(1.0 - 1e-5)) / 2e-5, rel=1e-7)


def test_ensembles_of_a_duct_a_heated_box_and_q2d_meet_their_serial_runs():
    """One family each: a closed duct's steady Stokes flow over field strengths and Hartmann-wall conductances, a box
    walled on every axis heated at different rates, and Q2D at different Hartmann frictions."""
    steady = duct(20.0, 32)
    strengths = [10.0, 20.0, 40.0]
    member = lambda b: steady.replace(B=Uniform(strength=b, direction=(0.0, 1.0, 0.0)))  # noqa: E731
    rate = lambda p: hartmax.solve(p).flow_rate  # noqa: E731
    flows = hartmax.ensemble(rate, [member(jnp.asarray(b)) for b in strengths])
    assert np.allclose(flows, [rate(member(b)) for b in strengths], rtol=1e-11, atol=0)
    hunt = lambda c: steady.replace(bc=("periodic", Wall(c, conducting=True), "wall"))  # noqa: E731
    flows = hartmax.ensemble(rate, [hunt(jnp.asarray(c)) for c in (0.01, 0.1)])
    assert np.allclose(flows, [rate(hunt(c)) for c in (0.01, 0.1)], rtol=1e-11, atol=0)
    flux = Wall(heat_flux=0.0)
    box = Problem(_BOX, bc=(flux, flux, Sides(Wall(temperature=0.0), flux)), B=Uniform(0.0, 0.0, 2.0))
    heated = lambda q: box.replace(thermal=Thermal(1.0, 0.1, 0.0, 0.5, (0.0, 0.0, -1.0), heat_source=q))  # noqa: E731
    warm = lambda p: hartmax.solve(p, _RUN).temperature.data  # noqa: E731
    sources = [0.5, 1.0, 2.0]
    found = hartmax.ensemble(warm, [heated(jnp.asarray(q)) for q in sources])
    assert _worst(found, jnp.stack([warm(heated(q)) for q in sources])) < 1e-14
    plane = q2d(shape=(16, 16))
    swirl = lambda p: hartmax.solve(p, Solver(dt=0.01, steps=10)).vorticity  # noqa: E731
    frictions = [0.05, 0.1, 0.2]
    found = hartmax.ensemble(
        swirl, [dataclasses.replace(plane, hartmann_friction=jnp.asarray(f)) for f in frictions]
    )
    assert (
        _worst(found, jnp.stack([swirl(dataclasses.replace(plane, hartmann_friction=f)) for f in frictions]))
        < 1e-14
    )


def test_a_member_that_ends_non_finite_is_its_own_result():
    base = _channel(2.0)
    starts = [hartmax.core3d.zero_velocity(channel_kernel(base)[0]) for _ in range(3)]
    starts[1] = (starts[1][0].replace_data(starts[1][0].data.at[2, 2, 2].set(jnp.nan)), *starts[1][1:])
    run = lambda start: hartmax.solve(base, _RUN, start=start)  # noqa: E731
    found = hartmax.ensemble(lambda s: (run(s).velocity, run(s).history["finite"]), starts)
    assert np.asarray(found[1][:, -1]).tolist() == [True, False, True]
    assert _worst([u.data[0] for u in found[0]], run(starts[0]).velocity) < 1e-30


def test_what_an_ensemble_cannot_take_is_refused():
    with pytest.raises(ValueError, match="mix dtypes"):
        hartmax.ensemble(_velocity, [_channel(jnp.asarray(1.0)), _channel(jnp.asarray(2.0, jnp.float32))])
    with pytest.raises(ValueError, match="differ in structure"):
        hartmax.ensemble(_velocity, [_channel(1.0), _channel(1.0).replace(viscosity=2.0)])
    with pytest.raises(NotImplementedError, match="concrete drive"):
        hartmax.ensemble(_velocity, [_channel(1.0).replace(forcing=(f, 0.0, 0.0)) for f in (1.0, 2.0)])
    with pytest.raises(NotImplementedError, match="pipe's field strength"):
        members = [pipe(10.0, 8, 8).replace(B=Uniform(strength=jnp.asarray(b))) for b in (10.0, 20.0)]
        hartmax.ensemble(lambda p: hartmax.solve(p).flow_rate, members)
    with pytest.raises(NotImplementedError, match="open duct's field strength"):
        duct_ = fringe_duct(5.0, spacing=1.0, upstream=2.0, downstream=2.0, cells=8, cells_in_layer=2)
        members = [duct_.replace(B=Fringe(jnp.asarray(b), 3.0)) for b in (5.0, 6.0)]
        hartmax.ensemble(lambda p: hartmax.solve(p).flow_rate, members)
    for empty in ([], jnp.zeros(0), 3.0):
        with pytest.raises(ValueError, match="needs members"):
            hartmax.ensemble(_velocity, empty)
    with pytest.raises(ValueError, match="devices=2, but this process has 1"):
        hartmax.ensemble(lambda x: x, jnp.ones(2), devices=2)


def test_an_explicit_lorentz_force_is_checked_at_each_member_s_field():
    """The bound ``dt sigma B^2 / rho < 2`` is the member's: a concrete scale is checked at its value, and a mapped
    strength cannot raise, so a member past it comes back non-finite while one inside it runs."""
    explicit = dataclasses.replace(_RUN, magnetic_damping="explicit", steps=40)
    run = lambda p: hartmax.solve(p, explicit).history["finite"][-1]  # noqa: E731
    with pytest.raises(ValueError, match="explicit Lorentz force"):
        run(_channel(20.0))  # 0.01 * 20^2 = 4
    assert np.asarray(hartmax.ensemble(run, [_channel(jnp.asarray(b)) for b in (10.0, 20.0)])).tolist() == [
        True,
        False,
    ]
    slow = dataclasses.replace(
        explicit, dt=3.0, steps=4
    )  # 3 * 0.2^2 = 0.12: within the bound, though 3 * 1^2 is not
    found = hartmax.ensemble(
        lambda p: hartmax.solve(p, slow).velocity[0].data, [_channel(jnp.asarray(b)) for b in (0.1, 0.2)]
    )
    assert _worst(found[0], hartmax.solve(_channel(0.1), slow).velocity[0].data) < 1e-14


def test_an_ensemble_over_four_devices_is_the_one_device_ensemble():
    """Four CPU devices, forced in a child process before JAX starts: five members (padded to eight), two devices,
    chunks of one, and the gradient through the sharded map all give the one-device answer to round-off."""
    code = """
import json, jax, jax.numpy as jnp, numpy as np, hartmax
from hartmax import Problem, Solver
from hartmax.fields import Uniform
from hartmax.grid import Grid, axis
hartmax.enable_x64()
grid = Grid(axis(8, 0.0, 2.0), axis(8, 0.0, 2.0), axis(8, -1.0, 1.0))
def run(b):
    p = Problem(grid, bc=("periodic", "periodic", "wall"), B=Uniform(strength=b, direction=(0.0, 0.0, 1.0)),
                forcing=(1.0, 0.0, 0.0), advection="limited")
    return hartmax.solve(p, Solver(method="euler", dt=0.01, steps=8)).velocity[0].data
b = jnp.linspace(1.0, 3.0, 5)
one = np.asarray(hartmax.ensemble(run, b, devices=1))
found = {k: hartmax.ensemble(run, b, devices=d, chunk=c) for k, d, c in (("four", None, None), ("two", 2, None), ("chunk", 4, 1))}
grad = [jax.grad(lambda s: jnp.sum(hartmax.ensemble(run, s * b, devices=d) ** 2))(1.0) for d in (1, None)]
print(json.dumps({"devices": jax.device_count(), "grad": [float(g) for g in grad],
    **{k: float(np.max(np.abs(np.asarray(v) - one))) for k, v in found.items()},
    "spread": len(found["four"].sharding.device_set)}))
"""
    env = {**os.environ, "HARTMAX_COMPILATION_CACHE": "0"}
    # First: XLA stops reading flags at the bare token CI's XLA_FLAGS carries.
    env["XLA_FLAGS"] = ("--xla_force_host_platform_device_count=4 " + env.get("XLA_FLAGS", "")).strip()
    child = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert child.returncode == 0, child.stderr[-4000:]
    found = __import__("json").loads(child.stdout.splitlines()[-1])
    assert found["devices"] == 4 and found["spread"] == 4
    assert max(found[k] for k in ("four", "two", "chunk")) < 1e-14
    assert found["grad"][1] == pytest.approx(found["grad"][0], rel=1e-12)


def test_a_held_flow_rate_under_a_field_scale_is_the_run_at_that_field():
    """``advance(field_scale=s)`` is the run whose field is s times the problem's, a held ``flow_rate`` included: the
    unit response that holds the flux must be taken at the scaled field. Active once ``advance`` takes ``flow_rate``."""
    if "flow_rate" not in inspect.signature(advance).parameters:
        pytest.skip("advance holds no flow rate on this branch")
    conditions = (
        BoundaryCondition(PERIODIC),
        BoundaryCondition(NEUMANN),
        BoundaryCondition(NEUMANN),
    )  # a duct
    kernel = lambda b: ChannelProblem(_BOX, conditions, magnetic_field=(0.0, b, 0.0), viscosity=0.1, dt=0.01)  # noqa: E731
    held = dict(dt=0.01, flow_rate=2.0)
    for scale in (3.0, jnp.asarray(3.0)):
        found = jax.jit(lambda s: advance(kernel(1.0), 6, field_scale=s, **held).velocity)(scale)
        assert _worst(found, advance(kernel(3.0), 6, **held).velocity) < 1e-12
