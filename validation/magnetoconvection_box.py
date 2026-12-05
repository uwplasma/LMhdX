"""The differentially heated cube in a horizontal field (plan step H5.5): the Nusselt number against two codes.

The cube is ``[-1/2, 1/2]^3``, every wall no-slip. The wall ``z = -1/2`` is held at ``T = 1/2`` and ``z = 1/2`` at
``-1/2``; the other four are adiabatic. Gravity is ``-y`` and the field ``x``, so the field, gravity and the
temperature gradient are mutually orthogonal. Lengths are in the side ``L``, velocity in the free-fall speed
``sqrt(g beta dT L)``, so ``nu = Gr^-1/2``, ``alpha = (Gr^1/2 Pr)^-1`` and ``Ha = B L (sigma / rho nu)^1/2``, with
``Gr = 3.115e6`` and ``Pr = 0.0321`` (``Ra = 1.0e5``) and no Joule heat.

The references are the two columns of Becktepe et al. (arXiv:2611.18008, Appendix B.1.5, Table 8): the phi-PICT
result and the value it quotes from Krasnov, Akhtari, Zikanov & Schumacher (J. Comput. Phys. 474:111784, 2023)
for a uniform wall conductance ratio on all six walls, thin walls on all three axes
(:func:`hartmax.poisson.fast_diagonal_thin_wall_poisson`); :data:`REFERENCES` keeps all six rows.

Each run starts at rest from the conduction profile and advances under RK3 with central transport of momentum and
heat. It stops when the hot-wall Nusselt number has moved by under ``1e-5`` relative over ten time units, else at
``t = 400``. The wall values are one-sided second-order gradients integrated over the wall; the volume value is
``1 + Gr^1/2 Pr <w T>``, phi-PICT's definition. The flow is symmetric under ``T -> -T`` with a half turn about
``x``, so a steady run's two walls agree to round-off; a time-dependent run's agree only on average, and
:func:`observed` takes its mean from ``t = 50`` on.

``python -m validation.magnetoconvection_box CELLS HA OUT [CFL [SECONDS [C_W]]]`` runs one case and writes
``OUT/box_<HA>_<CELLS>_cfl<CFL>.json`` (``box_<HA>_cw<C_W>_...`` with conducting walls) with its history;
``python -m validation.magnetoconvection_box table RECORD...`` prints the comparison and the three-mesh
extrapolation (:func:`validation.gci.grid_convergence`). On one A100 the 96-cell runs take 1.8 minutes at Ha 100
(steady by ``t = 40``) and 30 minutes without a field (to ``t = 400``).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hartmax import enable_x64
from hartmax.core3d import RK3, ChannelProblem
from hartmax.grid import CENTER, NEUMANN, BoundaryCondition, Field, Grid
from hartmax.thermal import (
    ThermalProblem,
    advance_thermal,
    build_thermal_step,
    initial_thermal_state,
    thermal_boundary,
)
from validation.gci import grid_convergence

__all__ = ["GRASHOF", "PRANDTL", "REFERENCES", "box_problem", "nusselt", "observed", "run", "table"]

GRASHOF, PRANDTL, STRETCH = 3.115e6, 0.0321, 2.5
# Table 8 of arXiv:2611.18008: wall conductance ratio -> (phi-PICT, the value quoted from Krasnov et al. 2023).
REFERENCES = {
    "no field": (3.359, 3.331),
    0.0: (3.241, 3.245),
    0.01: (3.040, 3.046),
    0.1: (2.276, 2.277),
    1.0: (1.537, 1.527),
    50.0: (1.387, 1.390),
}


def box_faces(cells: int, stretch: float = STRETCH) -> np.ndarray:
    """Faces on ``[-1/2, 1/2]`` clustered at both walls, ``x = tanh(A xi) / (2 tanh A)``."""
    return 0.5 * np.tanh(stretch * np.linspace(-1.0, 1.0, cells + 1)) / np.tanh(stretch)


def box_problem(
    cells: int, hartmann: float, *, dt: float = 5.0e-2, conductance: float = 0.0
) -> ThermalProblem:
    """The cube on ``cells^3`` cells, every wall of ratio ``conductance``; ``dt`` is the largest step, ``cfl`` holds
    the rest."""
    faces = box_faces(cells)
    nu = GRASHOF**-0.5
    wall = BoundaryCondition(NEUMANN)
    flow = ChannelProblem(
        Grid(faces, faces, faces), (wall, wall, wall), viscosity=nu, dt=dt, advection="central",
        magnetic_field=(hartmann * nu**0.5, 0.0, 0.0), wall_conductance=(conductance,) * 3,
    )  # fmt: skip
    alpha = nu / PRANDTL
    adiabatic = thermal_boundary("heat_flux", conductivity=alpha)
    sides = (adiabatic, adiabatic, thermal_boundary("temperature", 0.5, -0.5))
    return ThermalProblem(
        flow, sides, 1.0, alpha, 0.0, joule_heating=False, expansion_coefficient=1.0, gravity=(0.0, -1.0, 0.0),
        advection="central",
    )  # fmt: skip


def nusselt(state, problem: ThermalProblem) -> dict[str, float]:
    """Hot-wall, cold-wall and volume Nusselt numbers, and the largest speed, of one state."""
    grid = problem.flow.grid
    faces = [np.asarray(f) for f in grid.faces]
    widths = [np.diff(f) for f in faces]
    area = widths[0][:, None] * widths[1][None, :]
    t = np.asarray(state.temperature.data)
    centres = 0.5 * (faces[2][1:] + faces[2][:-1])

    def wall_flux(t0, t1, wall_value, h0, h1):
        """d T / d n into the fluid, second order on the wall and the two first cells."""
        return ((t0 - wall_value) * h1**2 - (t1 - wall_value) * h0**2) / (h0 * h1 * (h1 - h0))

    hot = -wall_flux(t[:, :, 0], t[:, :, 1], 0.5, centres[0] - faces[2][0], centres[1] - faces[2][0])
    cold = wall_flux(t[:, :, -1], t[:, :, -2], -0.5, faces[2][-1] - centres[-1], faces[2][-1] - centres[-2])
    w = np.asarray(state.velocity[2].data)
    w = 0.5 * (w[:, :, 1:] + w[:, :, :-1]) if w.shape[2] == t.shape[2] + 1 else w
    volume = area[:, :, None] * widths[2][None, None, :]
    speed = max(float(np.max(np.abs(np.asarray(v.data)))) for v in state.velocity)
    return {
        "hot": float(np.sum(hot * area)),
        "cold": float(np.sum(cold * area)),
        "volume": 1.0 + GRASHOF**0.5 * PRANDTL * float(np.sum(w * t * volume)),
        "speed": speed,
    }


def run(cells: int, hartmann: float, out: Path, *, cfl: float = 0.4, t_min: float = 40.0, t_max: float = 400.0,
        window: float = 10.0, chunk_time: float = 0.5, wall_limit: float = 3.0e4,
        conductance: float = 0.0) -> Path:  # fmt: skip
    """Advance one case to a steady state and write its record and history; returns the record's path.

    Steady means, over the last ``window`` time units, a hot-wall Nusselt number that moved by under ``1e-5``
    relative and a hot-cold mismatch under ``1e-4``; the run stops there (after ``t_min``) or at ``t_max`` or
    ``wall_limit`` seconds. Every step's ``finite`` flag is counted: a non-finite step is not taken by the solver.
    """
    enable_x64()
    problem = box_problem(cells, hartmann, conductance=conductance)
    z = np.asarray(problem.flow.grid.centers[2])
    state = initial_thermal_state(problem, np.broadcast_to(-z, problem.flow.grid.shape))
    step = build_thermal_step(problem, dtype=jnp.float64, scheme=RK3, cfl=cfl)
    heat = Field(jnp.zeros(problem.flow.grid.shape), (CENTER,) * 3, problem.flow.grid)
    block = 50
    advance = jax.jit(lambda s: advance_thermal(step, s, heat, block, checkpoint=False))
    started = time.perf_counter()
    state, diag = advance(state)  # compiles
    bad, stepped = int(np.sum(~np.asarray(diag.finite))), block
    compile_s = time.perf_counter() - started
    history = []
    while True:
        target, cfls, masses = float(state.time) + chunk_time, [], []
        while float(state.time) < target:
            state, diag = advance(state)
            stepped += block
            bad += int(np.sum(~np.asarray(diag.finite)))
            cfls.append(float(jnp.max(diag.advective_cfl)))
            masses.append(float(jnp.max(diag.mass_residual)))
        now = float(state.time)
        record = {"t": now, **nusselt(state, problem), "steps": stepped, "nonfinite_steps": bad,
                  "cfl": max(cfls), "mass": max(masses), "seconds": time.perf_counter() - started}  # fmt: skip
        history.append(record)
        recent = [h for h in history if h["t"] >= now - window]
        hot = np.array([h["hot"] for h in recent])
        steady = (
            now >= t_min
            and history[0]["t"] <= now - window
            and np.ptp(hot) < 1e-5 * abs(hot[-1])
            and abs(record["hot"] - record["cold"]) < 1e-4 * abs(record["hot"])
        )
        done = steady or now >= t_max or record["seconds"] > wall_limit or not np.isfinite(record["hot"])
        if done or len(history) % 20 == 0:  # the record so far, in case the job is stopped
            total = record["seconds"]
            result = {
                "cells": cells,
                "hartmann": hartmann,
                "conductance": conductance,
                "grashof": GRASHOF,
                "prandtl": PRANDTL,
                "stretch": STRETCH,
                "first_cell": float(np.diff(box_faces(cells))[0]),
                "cfl": cfl,
                "steady": bool(steady),
                "time": now,
                "steps": stepped,
                "nonfinite_steps": bad,
                "nusselt": {key: record[key] for key in ("hot", "cold", "volume")},
                "wall_seconds": total,
                "compile_seconds": compile_s,
                "ms_per_step": 1e3 * (total - compile_s) / max(stepped - block, 1),
                "backend": jax.default_backend(),
                "device": str(jax.devices()[0]),
                "history": history,
            }
            out.mkdir(parents=True, exist_ok=True)
            walls = f"_cw{conductance:g}" if conductance else ""
            path = out / f"box_{hartmann:g}{walls}_{cells}_cfl{cfl:g}.json"
            path.write_text(json.dumps(result, indent=1) + "\n")
        if done:
            break
    return path


def observed(record: dict, start: float = 50.0) -> tuple[float, float]:
    """The hot-wall Nusselt number of a record and its spread: the last value of a steady run, else the mean and
    standard deviation of the history from ``start`` on."""
    if record["steady"]:
        return record["nusselt"]["hot"], 0.0
    values = [h["hot"] for h in record["history"] if h["t"] >= start]
    return float(np.mean(values)), float(np.std(values))


def table(paths: list[str]) -> None:
    """Print Nu per mesh, the three-mesh extrapolation and the deviation from both reference columns."""
    records = [json.loads(Path(p).read_text()) for p in paths]
    for case in sorted({(r["hartmann"], r.get("conductance", 0.0)) for r in records}):
        rows = sorted(
            (r for r in records if (r["hartmann"], r.get("conductance", 0.0)) == case),
            key=lambda r: (r["cells"], -r["cfl"]),
        )
        phi, ref = REFERENCES["no field" if case[0] == 0 else case[1]]
        print(f"Ha {case[0]:g}, c_w {case[1]:g}: phi-PICT {phi}, reference {ref}")
        for r in rows:
            nu, spread = observed(r)
            print(f"  {r['cells']:4d}^3 cfl {r['cfl']:g}  Nu {nu:.4f} +- {spread:.4f} (volume {r['nusselt']['volume']:.4f})  "
                  f"t {r['time']:.0f} steady {r['steady']} non-finite {r['nonfinite_steps']}  "
                  f"{r['ms_per_step']:.2f} ms/step, {r['wall_seconds'] / 60:.1f} min  "
                  f"vs phi-PICT {100 * (nu / phi - 1):+.2f} %, reference {100 * (nu / ref - 1):+.2f} %")  # fmt: skip
        finest = {r["cells"]: r for r in rows if r["cfl"] == 0.4}
        meshes = sorted(finest)
        if len(meshes) >= 3:
            coarse, medium, fine = (observed(finest[n])[0] for n in meshes[-3:])
            gc = grid_convergence(coarse, medium, fine, meshes[-1] / meshes[-2], meshes[-2] / meshes[-3])
            print(f"  {meshes[-3:]}: extrapolated {gc.extrapolated:.4f} (order {gc.order:.2f}, GCI {100 * gc.gci_fine:.2f} %, "
                  f"monotone {gc.monotone}): vs phi-PICT {100 * (gc.extrapolated / phi - 1):+.2f} %, "
                  f"reference {100 * (gc.extrapolated / ref - 1):+.2f} %")  # fmt: skip


def main() -> None:
    if sys.argv[1] == "table":
        table(sys.argv[2:])
        return
    cells, hartmann, out, *rest = sys.argv[1:]  # CELLS HA OUT [CFL [WALL_SECONDS [C_W]]]
    options = dict(zip(("cfl", "wall_limit", "conductance"), map(float, rest)))
    print(run(int(cells), float(hartmann), Path(out), **options))


if __name__ == "__main__":
    main()
