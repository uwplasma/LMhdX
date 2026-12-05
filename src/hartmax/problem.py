"""What is solved: :class:`Problem`, its boundaries, and the presets that fill one.

A :class:`Problem` is a frozen dataclass and a registered pytree. Its leaves are the inputs the
kernels differentiate: the ``forcing``, the ``flow_rate``, the field amplitude (:mod:`hartmax.fields`),
the Q2D state and coefficients, a heat source and the initial temperature, and the numbers of a
conducting :class:`Wall` (its conductance, or conductivity and thickness, and those of its layers). The
grid, boundary kinds, which walls conduct, cell counts, material properties and scheme names are static,
so ``jax.grad`` never returns a silent zero for one; properties become leaves when the kernels take them
traced.

:func:`hartmax.solve` translates a problem to :class:`~hartmax.core3d.ChannelProblem`,
:class:`~hartmax.thermal.ThermalProblem`, :class:`~hartmax.pipe.PipeProblem` or
:class:`~hartmax.q2d.Q2DProblem`. The kernel constructors :func:`hartmax.core3d.duct_problem` and
:func:`hartmax.axial.fringe_duct` are the presets :func:`duct` and :func:`fringe_duct` passed through :func:`channel_kernel`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from math import cosh, pi, sinh, sqrt

import jax
import jax.numpy as jnp
import numpy as np

from .axial import axial_faces, open_duct
from .core3d import ChannelProblem
from .fields import Fringe, Func, Table, Uniform, abstract, host, is_traced, primal, pytree
from .grid import DIRICHLET, NEUMANN, PERIODIC, BoundaryCondition, Grid, axis
from .pipe import pipe_grid
from .q2d import make_q2d_case
from .thermal import ThermalProblem, thermal_boundary
from .units import WallLayer

__all__ = [
    "Open",
    "Problem",
    "Q2D",
    "Sides",
    "Thermal",
    "Wall",
    "channel",
    "duct",
    "fringe_duct",
    "pipe",
    "q2d",
]


def _frozen(value):
    """Return an array-like as nested tuples, so a boundary stays hashable."""
    return value if value is None or not np.ndim(value) else tuple(map(_frozen, value))


def _zero(value) -> bool:
    return isinstance(value, (int, float)) and value == 0


@dataclass(frozen=True)
class Wall:
    """A no-slip wall at one end of an axis, or at both.

    ``conductance`` is the thin-wall ``c = sigma_w t_w / (sigma L)``; or give ``conductivity`` and
    ``thickness`` (``L`` the grid's unit), and ``c`` is formed from them. ``layers``
    resolve the wall in cells instead, a tuple of :class:`hartmax.units.WallLayer`
    from the fluid outward (absolute conductivity, divided by the fluid's here).
    ``temperature`` or ``heat_flux`` (outward conductive flux, positive cools; a
    number or an array over the two other axes) set the thermal condition; neither
    is adiabatic. Both are static until the thermal kernels take traced data.

    The numbers of a conducting wall are leaves of the :class:`Problem`: ``conductance``, ``conductivity``
    and ``thickness``, and each layer's conductivity and thickness (the cells are static), so ``jax.grad``,
    ``jax.jvp`` and ``jax.vmap`` pass through them. A conductance that is the literal ``0.0`` is the
    insulating wall: it is structure, not a leaf, and a traced one that is zero has no derivative
    (``ValueError``; use a small positive value). Under ``jax.jit`` the primal is unknown, so declare a
    traced conducting wall with ``conducting=True``.
    """

    conductance: float = 0.0
    layers: tuple[WallLayer, ...] = ()
    temperature: float | tuple | None = None
    heat_flux: float | tuple | None = None
    conductivity: float | None = None
    thickness: float | None = None
    conducting: bool = False

    def __post_init__(self) -> None:
        for name in ("temperature", "heat_flux"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        if self.temperature is not None and self.heat_flux is not None:
            raise ValueError("a wall takes a temperature or a heat flux, not both")


# A wall's numbers are children; everything else, and whether the conductance is one, is structure.
jax.tree_util.register_pytree_node(
    Wall,
    lambda w: (
        (
            None if _zero(w.conductance) else w.conductance,
            w.conductivity,
            w.thickness,
            tuple((layer.conductivity, layer.thickness) for layer in w.layers),
        ),
        (w.temperature, w.heat_flux, w.conducting, tuple((layer.name, layer.cells) for layer in w.layers)),
    ),
    lambda aux, children: Wall(
        0.0 if children[0] is None else children[0],
        tuple(WallLayer(name, *pair, cells) for (name, cells), pair in zip(aux[3], children[3], strict=True)),
        *aux[:2],
        *children[1:3],
        aux[2],
    ),
)


@dataclass(frozen=True)
class Sides:
    """Different walls at the two ends of an axis."""

    lower: Wall | str = "wall"
    upper: Wall | str = "wall"


@dataclass(frozen=True)
class Open:
    """The inflow-outflow axis (x): inflow at the lower end, free outflow at the upper.

    ``profile=None`` takes the fully developed profile at ``Problem.flow_rate``; an
    array over the cross-section is an inlet of its own.
    """

    profile: tuple | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "profile", _frozen(self.profile))


Bc = Wall | Sides | Open | str  # one entry of ``Problem.bc``: what each axis is


@pytree(
    ("heat_source", "initial_temperature"),
    (
        "specific_heat",
        "thermal_conductivity",
        "reference_temperature",
        "expansion_coefficient",
        "gravity",
        "joule_heating",
        "advection",
        "outlet_backflow",
        "hold_flow",
    ),
)
@dataclass(frozen=True, eq=False)
class Thermal:
    """Heat capacity, conductivity, Boussinesq buoyancy and heating, as :class:`hartmax.thermal.ThermalProblem`;
    ``hold_flow`` carries the heat by the start's velocity, held (see :func:`hartmax.thermal.build_thermal_step`)."""

    specific_heat: float
    thermal_conductivity: float
    reference_temperature: float
    expansion_coefficient: float = 0.0
    gravity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joule_heating: bool = True
    advection: str = "upwind"
    outlet_backflow: str = "error"
    heat_source: float = 0.0
    initial_temperature: float = 0.0
    hold_flow: bool = False


@dataclass(frozen=True, eq=False)
class Problem:
    """A duct, channel or pipe: grid, boundaries, material, field and drive.

    ``bc`` has one entry per axis, a 3-tuple or ``dict(x=, y=, z=)``, each
    ``"periodic"``, ``"wall"``, a :class:`Wall`, :class:`Sides` or :class:`Open`.
    ``forcing`` is the body force (a pressure gradient, positive drives the flow)
    and ``flow_rate`` the volumetric flux that sets the drive instead (a periodic
    Stokes duct) or the inlet (an :class:`Open` axis); one of them. A polar grid is a pipe: axes
    ``(r, theta, z)``, ``"wall"`` at ``r``, unit material, the field's strength the
    transverse one. ``thermal`` adds heat transport.
    """

    grid: Grid
    bc: dict[str, Bc] | tuple[Bc, Bc, Bc] = ("periodic", "wall", "wall")
    density: float = 1.0
    viscosity: float = 1.0
    conductivity: float = 1.0
    B: Uniform | Fringe | Table | Func = Uniform(0.0, 0.0, 0.0)
    forcing: tuple[float, float, float] = (0.0, 0.0, 0.0)
    flow_rate: float | None = None
    advection: str = "off"
    thermal: Thermal | None = None

    def __post_init__(self) -> None:
        if isinstance(self.bc, dict):
            if missing := sorted(set("xyz") - set(self.bc)):
                raise ValueError(f"bc needs an entry for each axis, missing {missing}")
            object.__setattr__(self, "bc", tuple(self.bc[name] for name in "xyz"))

    def replace(self, **changes) -> Problem:
        return dataclasses.replace(self, **changes)

    def ends(self, index: int):
        """Return axis ``index`` as ``None`` (periodic), an :class:`Open`, or its two :class:`Wall` ends."""
        entry = self.bc[index]
        if entry == "periodic":
            return None
        if isinstance(entry, Open):
            return entry
        if isinstance(entry, Sides):
            return tuple(Wall() if end == "wall" else end for end in (entry.lower, entry.upper))
        if entry == "wall" or isinstance(entry, Wall):
            return (Wall() if entry == "wall" else entry,) * 2
        raise ValueError(f"bc[{index}] must be 'periodic', 'wall', a Wall, Sides or Open, got {entry!r}")


@pytree(("initial_vorticity", "forcing", "viscosity", "hartmann_friction"), ("length",))
@dataclass(frozen=True, eq=False)
class Q2D:
    """The periodic Sommeria-Moreau vorticity problem: state, source, viscosity and Hartmann friction.

    All four are leaves, differentiable through :func:`hartmax.q2d.evolve_q2d`. ``dt`` and
    ``steps`` belong to the :class:`hartmax.solver.Solver`.
    """

    initial_vorticity: np.ndarray
    forcing: np.ndarray | None = None
    viscosity: float = 1.0e-2
    hartmann_friction: float = 0.1
    length: tuple[float, float] = (2.0 * pi, 2.0 * pi)


_SLOT = object()


def _flatten_problem(problem: Problem):
    """The leaves are the field values and every wall; ``bc`` keeps its shape with the walls taken out."""
    walls = []

    def strip(entry):
        if isinstance(entry, Wall):
            walls.append(entry)
            return _SLOT
        return Sides(strip(entry.lower), strip(entry.upper)) if isinstance(entry, Sides) else entry

    skeleton = tuple(strip(entry) for entry in problem.bc)
    aux = (
        problem.grid,
        skeleton,
        problem.density,
        problem.viscosity,
        problem.conductivity,
        problem.advection,
    )
    return (problem.forcing, problem.flow_rate, problem.B, problem.thermal, tuple(walls)), aux


def _unflatten_problem(aux, children) -> Problem:
    grid, skeleton, density, viscosity, conductivity, advection = aux
    forcing, flow_rate, B, thermal, walls = children
    walls = iter(walls)

    def fill(entry):
        if entry is _SLOT:
            return next(walls)
        return Sides(fill(entry.lower), fill(entry.upper)) if isinstance(entry, Sides) else entry

    bc = tuple(fill(entry) for entry in skeleton)
    return Problem(grid, bc, density, viscosity, conductivity, B, forcing, flow_rate, advection, thermal)


jax.tree_util.register_pytree_node(Problem, _flatten_problem, _unflatten_problem)


def _layers(wall: Wall, fluid: float):
    """Return a resolved wall as per-cell ``(ratios, widths)`` from the fluid outward, or ``None``."""
    if not wall.layers:
        return None
    ratios = tuple(layer.conductivity / fluid for layer in wall.layers for _ in range(layer.cells))
    widths = tuple(layer.thickness / layer.cells for layer in wall.layers for _ in range(layer.cells))
    return ratios, widths


def _thin(wall: Wall, fluid: float):
    """The thin-wall ratio of ``wall``: its ``conductance``, or ``c = sigma_w t_w / sigma`` from conductivity and thickness."""
    if wall.conductivity is None and wall.thickness is None:
        return wall.conductance
    if None in (wall.conductivity, wall.thickness) or not _zero(wall.conductance):
        raise ValueError("a wall takes a conductance, or a conductivity and a thickness together, not both")
    if not fluid:
        raise ValueError("c = sigma_w t_w / sigma needs a conducting fluid; give the conductance")
    return wall.conductivity * wall.thickness / fluid


def _static(value, wall: Wall | None, carried: bool) -> float:
    """What the kernel holds for a wall number: its value, or 1.0 when it is traced and rides as an argument.

    A traced conductance must conduct: its primal is positive, or ``Wall.conducting`` says so where the
    primal is unknown (under jit); the derivative at zero is undefined. A kernel that cannot carry the
    number takes its primal.
    """
    if not is_traced(value):
        return float(value)
    what = (
        "a wall number (declare a conductance with Wall(..., conducting=True) to differentiate it under jit)"
        if carried
        else "a wall number, which this solve takes at its value (only a periodic Stokes duct maps one)"
    )
    if wall is not None and not wall.conducting and not primal(value, what) > 0.0:
        raise ValueError(
            "the wall conductance is zero, an insulating wall, whose derivative is undefined: use a small positive value"
        )
    return 1.0 if carried else primal(value, what)


@jax.custom_jvp
def _undefined(value):
    return jnp.zeros(())


@_undefined.defjvp
def _undefined_jvp(primals, tangents):
    return jnp.zeros(()), jnp.nan * sum(jnp.sum(t) for t in tangents)


def hold_walls(solution, walls):
    """Return ``solution``, with a NaN derivative in a wall number the run took at its primal (not a silent zero)."""
    if walls is None:
        return solution
    zero = sum(_undefined(leaf) for leaf in jax.tree.leaves(walls))
    return jax.tree.map(
        lambda x: x + zero.astype(x.dtype) if jnp.issubdtype(jnp.result_type(x), jnp.inexact) else x, solution
    )


def channel_kernel(problem: Problem, dt: float = 1.0, precision: str = "state", carried: bool = False):
    """Return ``(kernel, forcing, scale, rate, walls)``: the :class:`ChannelProblem` and what rides beside it.

    ``forcing`` is ``None`` when the body force is a number, which the kernel then carries; a traced one
    is an argument. ``scale`` multiplies the imposed field. A periodic duct driven by ``flow_rate`` is the
    unit-drive kernel, which :func:`hartmax.solver.solve` rescales; an open duct whose Stokes solution is linear in a
    traced ``flow_rate`` is built at its primal, and ``rate`` is the factor that restores the derivative.
    ``walls`` is ``None`` unless a wall number is traced; then it is the ``(conductance, layers)`` of
    :meth:`~hartmax.core3d.ChannelProblem.with_walls`. A kernel whose solve ``carried`` them as arguments
    (the periodic Stokes duct) holds only the pattern, 1.0 for each traced number, so one program serves every
    value; any other takes the primals, and the caller returns the derivative through :func:`hold_walls`.
    """
    if problem.grid.is_polar:
        raise ValueError("a polar grid is a pipe, which has no ChannelProblem")
    conditions, conductance, layers, opened = [], [], [], None
    dynamic, fluid = ([0.0] * 3, [None] * 3), float(host(problem.conductivity, "the conductivity"))
    for index in range(3):
        ends = problem.ends(index)
        wall = ends is not None and not isinstance(ends, Open)
        if isinstance(ends, Open):
            if index:
                raise NotImplementedError("the Open axis is x")
            opened = ends
        conditions.append(BoundaryCondition(NEUMANN if wall else PERIODIC))
        conductance.append(0.0)
        layers.append(None)
        if wall:
            thin = [_thin(ends[0], fluid)]
            thin.append(thin[0] if ends[1] is ends[0] else _thin(ends[1], fluid))
            first, second = (_static(c, w, carried) for c, w in zip(thin, ends, strict=True))
            if first != second or (thin[0] is not thin[1] and is_traced(thin)):
                raise NotImplementedError("a thin wall takes one conductance on both ends of an axis")
            conductance[-1], dynamic[0][index] = first, thin[0]
            if any(w.layers for w in ends):
                pairs = tuple(_layers(w, fluid) for w in ends)
                layers[-1] = tuple(
                    pair and tuple(tuple(_static(v, None, carried) for v in part) for part in pair)
                    for pair in pairs
                )
                dynamic[1][index] = tuple(
                    pair and tuple((jnp if is_traced(pair) else np).asarray(part, float) for part in pair)
                    for pair in pairs
                )
    field, scale = problem.B.sample(problem.grid)
    if any(isinstance(entry, Open) for entry in problem.bc) and abstract(scale):
        raise NotImplementedError(
            "an open duct's field strength is set up on the host: close over it under vmap or jit"
        )
    peak = np.max(np.abs(field.components), axis=(1, 2, 3)) if hasattr(field, "components") else np.abs(field)
    # An inflow-outflow duct has no mean current to remove, and u_x B_across would drive one along a periodic axis.
    if isinstance(problem.bc[0], Open) and any(
        conditions[axis].is_periodic and peak[1 + (axis == 1)] for axis in (1, 2)
    ):
        raise NotImplementedError(
            "a field across a periodic axis of an inflow-outflow duct drives a net current"
        )
    drive, traced = tuple(problem.forcing), is_traced(problem.forcing)
    if problem.flow_rate is not None and not traced and any(drive):
        raise ValueError("give forcing or flow_rate, not both")
    unit = problem.flow_rate is not None and opened is None
    kernel = ChannelProblem(
        problem.grid,
        tuple(conditions),
        density=float(host(problem.density, "the density")),
        viscosity=float(host(problem.viscosity, "the viscosity")),
        conductivity=float(host(problem.conductivity, "the conductivity")),
        magnetic_field=field,
        forcing=(1.0, 0.0, 0.0) if unit else (0.0, 0.0, 0.0) if traced else tuple(float(f) for f in drive),
        dt=dt,
        advection=problem.advection,
        wall_conductance=tuple(conductance),
        precision=precision,
        wall_layers=tuple(layers),
    )
    rate = 1.0
    if opened is not None and opened.profile is None:
        reference = primal(problem.flow_rate, "the flow rate")
        if problem.advection != "off":
            host(problem.flow_rate, "the flow rate")
        kernel = open_duct(kernel, reference)
        rate = problem.flow_rate / reference if is_traced(problem.flow_rate) else 1.0
    elif opened is not None:
        inlet = BoundaryCondition(DIRICHLET, lower=np.asarray(opened.profile), upper_kind=NEUMANN)
        kernel = dataclasses.replace(kernel, conditions=(inlet, *kernel.conditions[1:]))
    walls = (tuple(dynamic[0]), tuple(dynamic[1])) if is_traced(dynamic) else None
    return kernel, (drive if traced and not unit else None), scale, rate, walls


def thermal_kernel(problem: Problem, flow: ChannelProblem) -> ThermalProblem:
    """Return the :class:`ThermalProblem` of ``problem.thermal`` on ``flow``."""
    thermal = problem.thermal
    conductivity = float(host(thermal.thermal_conductivity, "thermal_conductivity"))
    conditions = []
    for index in range(3):
        ends = problem.ends(index)
        if isinstance(ends, Open):
            raise NotImplementedError("heat transport in an open duct is not implemented")
        if ends is None:
            conditions.append(BoundaryCondition(PERIODIC))
            continue
        (kind, lower), (upper_kind, upper) = (
            ("temperature", w.temperature) if w.temperature is not None else ("heat_flux", w.heat_flux or 0.0)
            for w in ends
        )
        conditions.append(
            thermal_boundary(
                kind,
                lower,
                upper,
                upper_kind=upper_kind if upper_kind != kind else None,
                conductivity=conductivity,
            )
        )
    numbers = {
        n: float(host(getattr(thermal, n), n))
        for n in ("specific_heat", "reference_temperature", "expansion_coefficient")
    }
    return ThermalProblem(
        flow,
        tuple(conditions),
        thermal_conductivity=conductivity,
        joule_heating=thermal.joule_heating,
        gravity=tuple(float(g) for g in thermal.gravity),
        advection=thermal.advection,
        outlet_backflow=thermal.outlet_backflow,
        **numbers,
    )


def _cross_section(ha: float, cells: int, cells_in_layer: int):
    """The y and z faces of the unit-half-width section, resolving the Hartmann (``1/Ha``) and side (``1/sqrt(Ha)``) layers.

    A layer as thick as the half-width (``Ha <= 1``) is no layer, and its axis is uniform; a layer is spanned with
    the gentlest stretching that reaches it (``max_ratio=None``), not the finest available.
    """
    if ha < 0.0:
        raise ValueError("ha must not be negative")
    layers = (1.0 / ha, 1.0 / sqrt(ha)) if ha else (np.inf, np.inf)
    wall = dict(cells_in_layer=cells_in_layer, max_ratio=None)
    return [axis(cells, -1.0, 1.0, **(wall | {"layer_thickness": t} if t < 1.0 else {})) for t in layers]


def duct(
    ha: float,
    cells: int = 48,
    *,
    wall_conductance: float = 0.0,
    cells_in_layer: int = 6,
    walls: dict[str, Bc] | None = None,
    flow_rate: float | None = None,
    **fields: object,
) -> Problem:
    """A square duct of unit half-width at Hartmann number ``ha``, field along y, periodic in x, as :func:`duct_problem`.

    The section resolves the layers that exist, ``1/Ha`` at the Hartmann walls (y) and ``1/sqrt(Ha)``
    at the others, in ``cells_in_layer`` cells each. ``wall_conductance`` is the thin conductance of the
    Hartmann walls; ``walls=dict(y=Wall(...), z=...)`` replaces ``bc`` entries (resolved Hunt walls). The
    drive is a unit pressure gradient unless ``flow_rate`` (the volumetric flux) is given. Any other
    :class:`Problem` field is a keyword.
    """
    ha = float(ha)
    y, z = _cross_section(ha, cells, cells_in_layer)
    nu = fields.get("density", 1.0) * fields.get("viscosity", 1.0) / fields.get("conductivity", 1.0)
    bc = {"y": Wall(wall_conductance), "z": "wall"} | (walls or {})
    return Problem(
        Grid(axis(1, 0.0, 1.0), y, z),
        bc=("periodic", bc["y"], bc["z"]),
        B=Uniform(0.0, ha * sqrt(nu), 0.0),
        flow_rate=flow_rate,
        **{
            "conductivity": 1.0 if ha else 0.0,
            "forcing": (0.0 if flow_rate is not None else 1.0, 0.0, 0.0),
            **fields,
        },
    )


# Domains (Lx, Ly) / pi in half-widths: Boeck, Krasnov and Zienicke 2007 (JFM 572, 179), Table 1, keyed
# by (R, Ha), and Krasnov, Zikanov and Boeck 2011, Table 1, spanwise field, keyed by (Re_av, Ha).
_BKZ_DOMAINS = {
    (450, 10): (5, 2),
    (450, 15): (10 / 3, 4 / 3),
    (450, 20): (3, 6 / 5),
    (450, 30): (10 / 3, 16 / 15),
    (500, 10): (4, 2),
    (500, 15): (10 / 3, 4 / 3),
    (500, 20): (8 / 3, 16 / 15),
    (500, 30): (2, 4 / 5),
    (700, 10): (10 / 3, 4 / 3),
    (700, 15): (8 / 3, 16 / 15),
    (700, 20): (2, 4 / 5),
    (700, 30): (2, 4 / 5),
    (900, 10): (3, 6 / 5),
    (900, 15): (12 / 5, 1),
    (900, 20): (2, 4 / 5),
    (900, 25): (2, 4 / 5),
}
_KZB_DOMAINS = {(6667, 30): (2, 1)}


def bulk_ratio(ha: float) -> float:
    """The exact laminar Hartmann ratio of the bulk to the centreline velocity, ``(cosh Ha - sinh Ha / Ha) / (cosh Ha - 1)``."""
    return (cosh(ha) - sinh(ha) / ha) / (cosh(ha) - 1.0)


def channel(
    re: float | None = None,
    ha: float = 0.0,
    *,
    R: float | None = None,
    field: str = "wall_normal",
    cells: tuple[int, int, int] = (64, 64, 64),
    lengths: tuple[float, float] | None = None,
    stretch: dict | None = None,
    **fields: object,
) -> Problem:
    """A plane channel at constant bulk velocity, periodic in x and y, walls normal to z, half-width one.

    The unit system has density, conductivity and bulk velocity one, so ``viscosity =
    1 / Re_av`` and the field is ``Ha sqrt(viscosity)``. Give the bulk Reynolds number
    ``re = Re_av`` or, for a Hartmann channel, Boeck, Krasnov and Zienicke's ``R = U0 delta / nu``
    (``U0`` the laminar centreline velocity, ``delta = 1/Ha``), which gives ``Re_av = R Ha Uav/U0`` with
    :func:`bulk_ratio`. ``field`` is ``"wall_normal"`` (a Hartmann channel, B along z) or
    ``"spanwise"`` (B along y). ``lengths = (Lx, Ly)`` default to the row of the BKZ 2007 Table 1 or
    of Krasnov, Zikanov and Boeck 2011 (spanwise, Re 6667, Ha 30); other cases give them. The wall
    axis uses ``stretch`` (default the KZB blend ``dict(blend=0.96)``; ``dict(beta=2.0)`` is their
    tanh grid). ``flow_rate`` is the bulk velocity times the section, ``2 Ly``.
    """
    if field not in ("wall_normal", "spanwise"):
        raise ValueError("field is 'wall_normal' or 'spanwise'")
    if (re is None) == (R is None):
        raise ValueError("give re or R, not both")
    if R is not None:
        if not ha > 0.0:
            raise ValueError("R needs ha > 0")
        re = R * ha * bulk_ratio(ha)
    elif ha > 0.0 and field == "wall_normal":
        R = re / (ha * bulk_ratio(ha))
    if lengths is None:
        table, target = (_BKZ_DOMAINS, R) if field == "wall_normal" else (_KZB_DOMAINS, re)
        row = (
            table.get((round(target), ha)) if target and abs(target - round(target)) < 1e-3 * target else None
        )
        if row is None:
            raise ValueError(
                f"no tabulated domain for re={re}, ha={ha}, field={field!r}: give lengths=(Lx, Ly)"
            )
        lengths = tuple(pi * length for length in row)
    viscosity = 1.0 / re
    strength = ha * sqrt(viscosity)
    direction = (0.0, 0.0, 1.0) if field == "wall_normal" else (0.0, 1.0, 0.0)
    nx, ny, nz = cells
    grid = Grid(
        axis(nx, 0.0, lengths[0]),
        axis(ny, 0.0, lengths[1]),
        axis(nz, -1.0, 1.0, **(stretch or dict(blend=0.96))),
    )
    fields = {
        "B": Uniform(strength=strength, direction=direction),
        "flow_rate": 2.0 * lengths[1],
        "viscosity": viscosity,
        **fields,
    }
    return Problem(grid, bc=("periodic", "periodic", "wall"), **fields)


def fringe_duct(
    ha: float,
    wall_conductance: float = 0.0,
    half_length: float = 3.0,
    upstream: float = 15.0,
    downstream: float = 10.0,
    spacing: float = 0.25,
    cells: int = 24,
    cells_in_layer: int = 6,
    flow_rate: float = 4.0,
    solenoidal: bool = False,
    advection: str = "off",
    growth: float = 1.1,
    **fields: object,
) -> Problem:
    """The ANL fringe (TM-228) in a square duct with an inlet and an outlet, as :func:`hartmax.axial.fringe_duct`.

    The field falls as ``B_y = Ha (1 - sin(pi x / 2 x0)) / 2`` over ``|x| <= half_length``
    and is uniform outside, with ``upstream`` and ``downstream`` half-widths of buffer; the
    conductance is on all four walls; ``flow_rate`` 4 is a unit mean velocity.
    """
    y, z = _cross_section(float(ha), cells, cells_in_layer)
    # Uniform from 2 x0 upstream of the centre, which holds TM-228's window [-6, 2], through the ramp.
    window = (-half_length - min(half_length, upstream), half_length)
    x = axial_faces(-half_length - upstream, half_length + downstream, window, spacing, growth)
    return Problem(
        Grid(x, y, z),
        bc=(Open(), Wall(wall_conductance), Wall(wall_conductance)),
        conductivity=1.0 if ha else 0.0,
        B=Fringe(float(ha), half_length, 0.0, solenoidal),
        flow_rate=flow_rate,
        advection=advection,
        **fields,
    )


def pipe(
    ha: float,
    radial: int = 48,
    azimuthal: int = 64,
    *,
    wall_conductance: float = 0.0,
    cells_in_layer: int = 6,
    forcing: float = 1.0,
) -> Problem:
    """A circular pipe of unit radius in a transverse field of strength ``ha``, as :func:`hartmax.pipe.pipe_problem`."""
    return Problem(
        pipe_grid(radial, azimuthal, float(ha), cells_in_layer=cells_in_layer),
        bc=(Wall(wall_conductance), "periodic", "periodic"),
        B=Uniform(strength=float(ha)),
        forcing=(0.0, 0.0, forcing),
    )


def q2d(
    shape: tuple[int, int] = (64, 64),
    length: tuple[float, float] = (2.0 * pi, 2.0 * pi),
    mode: tuple[int, int] = (1, 1),
    amplitude: float = 1.0,
    viscosity: float = 1.0e-2,
    hartmann_friction: float = 0.1,
) -> Q2D:
    """A Taylor-Green decay case with an exponential rate, the state of :func:`hartmax.q2d.make_q2d_case`."""
    case = make_q2d_case(
        shape=shape,
        length=length,
        mode=mode,
        amplitude=amplitude,
        viscosity=viscosity,
        hartmann_friction=hartmann_friction,
    )
    return Q2D(case.initial_vorticity, None, viscosity, hartmann_friction, length)
