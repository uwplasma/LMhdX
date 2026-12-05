# Validation

This page lists what HARTMAX has been checked against and how well it agrees.
Each model has a claim, the evidence behind it, and the test that gates it.
Verification checks that HARTMAX solves its equations correctly, validation
compares with physics, and a third set of checks compares with other codes. A
passing test supports only its stated claim, and finite output alone is never
a validation result.

```{image} ../_static/validation_ladder.webp
:alt: Hartmann-layer collapse, flow-rate error against a spectral reference, and mesh convergence
:align: center
```

The quickest check solves a Hartmann duct and compares it with the exact
profile:

```console
python examples/hartmann_example.py
```

```text
Solving the Hartmann duct at Ha = 20 on 24 x 24 cells...
  residual 1.24e-08, flow rate 0.156144
Analytical profile error (velocity / scale): L2 6.441e-03, Linf 9.796e-03
Wrote artifacts/examples/hartmann/hartmann_summary.json
```

## Results at a glance

- **Ducts.** Hartmann profiles at Ha 20, 100 and 300 collapse onto $1 - e^{-\xi}$. The flow rate is within
  0.4–2.3 % of `validation/shercliff.py` on a 48² mesh, converging at second order. That reference is a Chebyshev
  solve that shares no operator, mesh or solver with the package.
- **Pipes.** $Q/A = 1/8$ at zero field (Hagen–Poiseuille), and within 0.04–0.43 % of `validation/pipe.py` over
  Ha 0 to 100.
- **Blanket scale.** The Ha 1000 insulating duct is 0.5 % from the reference. All eight rows of Smolentsev et al.
  (2015) Table I (Ha 500 to 15,000) converge at second order, with the analytic value inside the GCI band.
- **Gradients.** Implicit adjoints agree with central differences to 7e-12 in the drive and 1.2e-10 in the field.
- **Heat transfer.** Nusselt numbers of rectangular ducts and Hartmann plates are within 0.35 %, and
  Chandrasekhar's critical Rayleigh number within 0.8 %. In Mistrangelo et al.'s six-code benchmark of a heated duct
  with conducting steel walls, Case 1 (buoyant, steady) is gated on two meshes and two outlet lengths and holds on
  6 of 11 figures. Case 2 (convection rolls) is reported. It is consistent with the codes under a disturbance we
  chose, and not validated ([benchmark record](mistrangelo.md)).

Still at the research stage, and not validated against a reference flow: time-dependent buoyant convection
(Mistrangelo's Case 2 is reported, not gated, and its rolls' onset depends on the disturbances present), the ALEX
B1/B2 benchmarks, and multi-device execution.

## What is claimed

The {ref}`full validation matrix <validation-matrix>`, under Reference
results, states each model's required evidence, claim and gate.

| Model | Status | Where |
|---|---|---|
| Hartmann duct | validated within documented gates | {ref}`Quantitative evidence <quantitative-evidence>` |
| Shercliff and Hunt ducts | validated within documented gates | {ref}`Table I <smolentsev-table-i>` |
| High-$Ha$ fully developed flow | bounded accepted campaign cases | {ref}`Table I <smolentsev-table-i>`, {ref}`GCI <gci-section>` |
| Duct through a fringe, inlet and outlet | inertialess only; met at c 0.1 against HARTMAX's own core-flow model (internal consistency); TM-228 at c 0.02 not reachable; ALEX B1 not met station by station | [fringing duct](../tutorials/fringing.md) |
| Station sum in a varying field | within 1 % (square duct) and 0.35 % (design-law duct) in the stated ranges | [duct design law](../studies/duct_design_law.md) |
| Pipe through a fringe, inlet and outlet | Stokes limit; ALEX B1 gradient and excess met; station-wise met at the side walls only | {ref}`the ALEX pipe <validation-open-ducts-pipe>` |
| Inertialess core-flow model | within 0.19 % of TM-228; ALEX B2 open | {ref}`GCI <gci-section>` |
| Heated duct in a fringe (Mistrangelo et al. 2025) | Case 1 holds on 6 of 11 figures; Case 2 reported | [Mistrangelo benchmark](mistrangelo.md) |
| Turbulent spanwise-field channel | Ucl within 1 %; Re_tau 8.7 % high at 64³, 1.7 % high at 160³; scheduled tier only | [turbulent channel](channel_turbulence.md) |
| Heated cube in a horizontal field, Ha 100 (plan H5.5) | insulating walls within 0.03 % of phi-PICT and 0.10 % of Krasnov et al. after extrapolation; field-free run time-dependent, reported; $c_w$ 0.01 to 50 on all six walls within 0.17 % of phi-PICT, within 0.16 % of Krasnov et al. except 0.83 % at $c_w=1$ | {ref}`heated cube <magnetoconvection-box>` |
| Thermal step | verified: second order in space (RMS), first order in time | [code verification](verification.md) |
| Periodic Q2D | verified; Tithof Re_c met; Sommeria C met only for Re_α ≥ 28 | [Q2D anchors](q2d.md) |

A run's summary (`Output`) reports the residual, divergence, charge defect, power and heat ledger,
iterations and an accepted flag, and the analytical profiles are in `validation/`. For a duct with an inlet and
an outlet, `hartmax.axial` reports the flow rate through every station, the mass
and charge balance of every cell, and the certified residual. Mesh and buffer
independence remain separate required checks.

The benchmark specifications and reference arrays under
`src/hartmax/data/benchmarks` are versioned package data.
`benchmarks/provenance.json` records their sources and the tests and workflows
that run them.

(quantitative-evidence)=
## Quantitative evidence

**Hartmann duct.** CI runs the example above. Its analytical errors are
0.0064 in $L_2$ and 0.0098 in $L_\infty$, against limits of 0.05 and 0.10, with
steady residual and maximum current divergence below $10^{-9}$. The iterative
residuals vary with platform.

**FreeMHD.** The weekly FreeMHD workflow runs the frozen B2 inputs in the
pinned FreeMHD image and HARTMAX's inertialess core-flow model on the same
measured field, and gates each code's own execution. Their transverse pressure
difference is reported, not gated, because FreeMHD runs a two-update transient
smoke from a uniform plug and the core-flow model is the steady inertialess
limit. See the [FreeMHD guide](freemhd.md).

**Q2D.** The Q2D Taylor--Green case matches its exact viscous and Hartmann
decay, and a nonlinear three-grid test compares $12^2$ and $24^2$ solutions with
a $48^2$ reference. On a $256^2$, 80-step float32 workload run with JAX 0.6.2,
the final CPU and RTX A4000 fields agree to relative $L_2=2.38\times10^{-6}$.
This is backend parity, not physics validation.

**Throughput.** G4 is stated as absolute throughput (ADR 0006, D23). On one idle RTX A4000 (JAX 0.10.2,
matmul precision `highest`, median of 12 runs), the 3-D core takes, in ms per step:

| 3-D core | 64³ | 128³ | 192³ | 256³ |
|---|---|---|---|---|
| float64-accurate (mixed) | 2.14 | 17.5 | 69.7 | 166 |
| true float32 | 0.515 | 4.84 | 19.3 | 48.0 |

At $128^3$ the float64-accurate step is 8.4 ns per cell, and $256^3$ fits on one 16 GB card. The same JAX code on
the host's 36 CPU cores in float64 takes 138 ms at $128^3$ in the controlled 2026-09-14 rows, a ratio of 7.85x, so
the project has withdrawn the 10x float64 target on an A4000. Two GPUs give the same answer bit for bit on the Q2D
solve, with no speed-up yet. `python scripts/run_benchmarks.py` reproduces the table, and the results are in
`benchmarks/results`.

The table above is one Euler step of a duct started from rest. On an Apple M3 Max (14 cores, float64,
`precision="state"`, JAX 0.12.1, 2026-12-01, host load 6–19 from other jobs, so upper bounds) the same benchmark
takes 121 ms per step at 64³ and 1.54 s at 128³ (0.46 and 0.73 µs per cell).

**The RK3 channel step** costs far more than that benchmark. Each of its three stages solves the exact Schur system
$-DH^{-1}G$ by conjugate gradients to $10^{-13}$, and every iteration applies the three viscous Helmholtz inverses.
Measured on 2026-12-01 in float64, median of five warm runs after the compile, ms per step (µs per cell):

| RK3 channel step | 32³ | 64³ | 96³ | 128³ |
|---|---|---|---|---|
| Hartmann channel (R 500, Ha 20), M3 Max, `state` | 32 (0.98) | 196–247 (0.75–0.94) | 720–766 (0.81–0.87) | – |
| Spanwise-field channel (Re 6667, Ha 30), M3 Max, `state` | 38–89 (1.1–2.7) | 183–288 (0.70–1.10) | 739–858 (0.84–0.97) | – |
| Hartmann channel, one RTX A4000, `state` | – | 68.7 (0.26) | – | 1132 (0.54) |
| Hartmann channel, one RTX A4000, `mixed` | – | 35.4 (0.14) | – | 416 (0.20) |

The host load was 5–25 during the CPU rows; the A4000 had no other job on it. The spanwise channel on the A4000
matches the Hartmann rows (70.9 and 1136 ms with `state`). A step takes 13–17 Schur iterations over its three stages
(4–6 per stage), so about 60 Helmholtz solves at 64³, each three dense eigenbasis contractions there and back. At 64³
on the CPU, one Helmholtz solve takes 1.9–2.7 ms, one Poisson solve 2.2–2.4 ms, a projection 3.0–4.1 ms, the
potential with its Lorentz force 7.6 ms and the transport 1.9–2.7 ms. The Helmholtz solves take about 60 % of the step
(two thirds of them inside the Schur iterations), the Schur preconditioner and the potential about 25 %, and the
transport and the field algebra the rest. The dense contractions cost $O(n^4)$ on $n^3$ cells, so the cost per cell
grows with the cells per side. The pressure projection is not the cost.

For comparison, published double-precision RK3 codes for channel flow, on CPUs and with explicit diffusion, take
1.3–2.4 µs of core time per cell per step: CaNS at 6.8×10⁸ cells on 2048 cores (Costa et al. 2021,
[doi:10.1016/j.camwa.2020.01.002](https://doi.org/10.1016/j.camwa.2020.01.002), Table 1; the code is Costa 2018,
[doi:10.1016/j.camwa.2018.07.034](https://doi.org/10.1016/j.camwa.2018.07.034)), and AFiD at 2048³ on 768–1024
cores (Zhu et al. 2018, [doi:10.1016/j.cpc.2018.03.026](https://doi.org/10.1016/j.cpc.2018.03.026), Table 1). Implicit
diffusion makes the CaNS step 2.8 times slower on GPUs, which puts an implicit FFT step near 4–7 µs of core time. The
M3 Max step at 0.7–0.95 µs per cell, spread over 10 performance cores, is 7–10 µs of core time, also with an
electric-potential solve in every stage: within a factor of two of the implicit estimate, on a loaded host.

(smolentsev-table-i)=
## Smolentsev et al. 2015 Table I on the staggered core (plan step 1.13)

Each run computes the flow rate
$\tilde Q=\int_{-1}^{1}\int_{-1}^{1}\tilde U\,dy\,dz$ for unit $-dP/dx$ in the
normalisation of `hartmax.core3d.duct_problem`.
- A1 is Shercliff's insulating duct; A2 is Hunt's duct with Hartmann walls of
  conductance ratio $c=0.01$ and insulating side walls.
- The reference is Table I's analytic column, shipped as
  `hartmax/data/benchmarks/references/samper-table-i.toml`. Its four digits round
  at $6.5\times10^{-5}$ to $3.6\times10^{-4}$ relative.
- All runs are float64 at the default tolerance $10^{-9}$ on the floor stack
  (Python 3.10, JAX 0.6.2, SOLVAX 0.19.0).
- Meshes are `Ny:layer_y:Nz:layer_z`, built with `wall_resolving_faces`, which
  puts `layer` cells inside $1/Ha$ along the field direction $y$ and inside
  $1/\sqrt{Ha}$ across it. Each series scales all four numbers by 1.5.

Every row shows an observed order between 1.96 and 2.02 (see the
{ref}`table <table-i-relative-errors>` under Reference results, where
"Richardson" is the extrapolated flow rate relative to the analytic one).

**Gated, every row.** `tests/test_table_i.py` solves each row on its three
meshes and requires a monotone error, an observed order between 1.8 and 2.2, and
a Richardson value within validation row 27's tolerance of the analytic column,
which is $10^{-3}$ up to Ha 5,000 and $5\times10^{-3}$ above. Every row meets
$10^{-3}$, and five of the eight Richardson values lie inside the table's own
rounding. A solve takes 7–10 s warm on a CPU. The Ha 500 rows run on pull
requests. The higher rows take 15–35 s each from a cold cache, so they are
marked `slow` and run on every push to `main`.

The error is in the Hartmann layer. For A1 at Ha 500, refining only the field
direction (96:12:48:6) gives +0.27 %, and only the side direction (48:6:96:12)
+0.95 %, so the higher rows give the field direction twice the cells.

**A1 at Ha 15,000 needs the singular mode held at zero.** The potential's
fast-diagonal solve is singular along each Neumann axis. Computed by `eigh`,
the constant mode's eigenvalue carries the round-off of the largest one. On
144:18 at Ha 15,000 the largest is $7.3\times10^{12}$ and the null one comes
out $7.7\times10^{-5}$. The core current is a $1/Ha$ cancellation between
$u\times B$ and $\nabla\phi$, which amplifies the potential error into the flow
rate, so `hartmax.poisson` (#183) sets that eigenvalue to exactly zero. With the computed one, A1
at Ha 15,000 reads −0.65 % on 144:18:72:9 (against +0.22 %) and +3.16 % on
128:16:64:8 (against +0.27 %). A2 at Ha 15,000 moves only from +0.247 % to
+0.242 % without the fix. Its conducting walls take the thin-wall
factorization, and why that route is insensitive has not been established.

(gci-section)=
## Observed order and grid-convergence index (plan R2)

`validation/gci.py` computes the observed order, the Richardson value and the
fine-mesh grid-convergence index of Celik et al. 2008 (J. Fluids Eng. 130,
078001; the ASME V&V 20 procedure, safety factor 1.25) from three solutions.
`tests/test_table_i.py` checks it against Celik's own worked example (Table 1,
with p 1.53, extrapolated 6.1685, GCI 2.2 %) and gates every Table I row with
it. `python -m validation.gci` reruns the campaign on the three-mesh sequences
of the package's tests (floor stack, 2026-10-15). The
{ref}`table <grid-convergence-index-by-row>` is under Reference results.

The refinement ratio is 1.5 in both cross-section directions for Table I. It is
2 for the pipe, whose radial, azimuthal and layer cells double together, and 2
for the core-flow model, with cross-sections 10², 20², 40² and axial spacing
0.2, 0.1, 0.05 on x ∈ [−10, 6]. In every row the analytic or published value
lies inside the fine mesh's GCI band, and the convergence is monotone. Table I
and the pipe show the formal second order.

The core-flow excess shows an order of 1.63, below its trapezoidal second
order:
- The cause is not the 1/B floor (`tests/test_coreflow.py`). Raising the cap
  on 1/B from 10³ to 10⁶ moves the excess by 1.3×10⁻⁵ (relative) on the coarse
  mesh and 8×10⁻⁶ on the fine one, and the floor starts at x = 2.9, outside the
  window [−6, 2].
- The joint sequence refines two directions with errors of opposite sign.
  The cross-section alone (10², 20², 40² at 161 stations) gives order 2.05 from
  above, and the axis alone (81, 161, 321 stations at 20²) 1.97 from below.
  They partly cancel, so three joint meshes fit a spurious 1.63.
- The separable Richardson value, V(20², 161) corrected in each direction, is
  0.017805, against 0.017798 from the joint sequence, inside the joint GCI of
  8.3×10⁻⁴.

Use the separable pair, not the joint order, to judge this row's asymptotic
range. The study's GCI bands and its distances to TM-228 are in the
[2026-11-18 version of this page](https://github.com/uwplasma/HARTMAX/blob/b97ad3a8525a20502279961d5b4201d158d971e9/docs/validation/index.md#observed-order-and-grid-convergence-index-plan-r2).

Three meshes fit the order exactly, so they alone cannot show that a sequence
is in the asymptotic range. The evidence here is that the observed order lies
at the scheme's formal order. The table leaves out:

- row 6 (the ALEX B1 open pipe), whose solve, `validation/open_pipe.py`, runs
  in its own lane and takes hours;
- the 3-D fringe of rows 7 and 24, which has two meshes per Hartmann number
  (128² and 192², or 192² and 256²) and so has no observed order;
- row 8's manufactured solution on stretched meshes.

## Ni et al. 2007, Part I: the published tables

Ni, Munipalli, Huang, Morley and Abdou (J. Comput. Phys. 227, 174, 2007), whose
conservative current scheme FreeMHD adopts, validate it on fully developed
ducts. `tests/test_table_i.py` runs the cases HARTMAX can reproduce. Their meshes
are collocated and their stretching is not published, so the comparison is a
band, not an exact target.

**Table 2, Shercliff's duct.** The duct has insulating walls, a pressure
gradient chosen so the exact mass flow rate is 4, and meshes of 38², 46² and
62² cells, with 4, 8 and 16 cells across 2/Ha and 2/√Ha and 30 in the core.
HARTMAX uses `wall_resolving_faces` with the same counts, against the spectral
solve of `validation.shercliff`. The errors are in the
{ref}`table <ni-table-2-flow-rate-errors>` under Reference results.
- HARTMAX is below Ni's error on the coarsest mesh, within 1.4× on the middle one
  and within 2.9× on the finest, so it does not match Ni's scheme on the finest
  mesh at Ha 500 and 1000. The test gates the monotone decrease and those bands.
- The errors do not fall at the formal rate here because the core keeps 30
  cells while the layers refine, as Ni's core does ("the grid number in the
  core flow does not increase with Hartmann number").
- HARTMAX does not reproduce Ni's Table 1, the L1 and L2 orders of the velocity
  field (L1 1.87, 1.83, 1.82 and L2 1.86, 1.83, 1.81 at Ha 50, 500, 1000),
  since it needs the exact profile on Ni's mesh.

**Tables 3 and 4, Hunt's duct.** The duct has conducting Hartmann walls and
insulating sides, at Ha 300 with c 0.1 and Ha 500 with c 0.05 and flow rate 4.
Ni quotes the analytic pressure gradient times Re as 5854.302 and 9531.4475. The
spectral solve gives 5857.20 and 9535.10 (converged to 10⁻⁵ at 80 points),
+4.9×10⁻⁴ and +4.2×10⁻⁴ from Ni's values, the size of the 3-D errors Ni reports
(0.016–0.075 %). So part of Ni's "error" is the reference. The test gates the agreement at 4.5×10⁻⁴ ± 2×10⁻⁴.

**Not reproduced.** HARTMAX does not reproduce Ni's 3-D pressure gradient errors
of 0.06 % on a 31×47×47-node mesh. At 46² cells, Ha 300, c 0.1, HARTMAX's fully
developed pressure gradient is 0.7–0.9 % low. It converges at second order, with 1.55 %, 0.70 % and 0.32 % on 32², 48²
and 72², and would reach 0.06 % near 170² cells. Ni does not specify the mesh,
so whether it clusters differently or benefits from cancellation is unknown.

(magnetoconvection-box)=
## The heated cube in a horizontal field (plan H5.5)

A cube with no-slip walls is held at $T=\pm1/2$ on the two walls normal to $z$ and is adiabatic on the other
four; gravity is along $-y$ and the field along $x$. $Gr=3.115\times10^6$ and $Pr=0.0321$ ($Ra=10^5$), $Ha=100$
on the side, no Joule heat. The comparison is Table 8 of Becktepe et al. (arXiv:2611.18008, Appendix B.1.5),
which gives phi-PICT's Nusselt number and the value it quotes from Krasnov et al. (2023) for a wall conductance
ratio $c_w$ shared by all six walls. `validation/magnetoconvection_box.py` runs the case on tanh meshes
($A=2.5$, the 64-cell mesh has 5 cells inside $1/Ha$ and 18 inside $Ha^{-1/2}$) under RK3 with central transport,
in float64 on one A100 per run.

| Case | 32³ | 48³ | 64³ | 96³ | Extrapolated | phi-PICT | Krasnov et al. |
|---|---|---|---|---|---|---|---|
| $Ha=100$, $c_w=0$, steady | 3.2230 | 3.2352 | 3.2386 | 3.2407 | 3.2419 (order 2.44, GCI 0.05 %) | 3.241 (+0.03 %) | 3.245 (−0.10 %) |
| $Ha=100$, $c_w=0.01$, steady | 3.0308 | 3.0375 | 3.0394 | 3.0405 | 3.0412 (order 2.48, GCI 0.03 %) | 3.040 (+0.04 %) | 3.046 (−0.16 %) |
| $Ha=100$, $c_w=0.1$, steady | 2.2830 | 2.2810 | 2.2801 | 2.2794 | 2.2788 (order 1.78, GCI 0.04 %) | 2.276 (+0.12 %) | 2.277 (+0.08 %) |
| $Ha=100$, $c_w=1$, steady | 1.5452 | 1.5421 | 1.5411 | 1.5403 | 1.5397 (order 1.99, GCI 0.05 %) | 1.537 (+0.17 %) | 1.527 (+0.83 %) |
| $Ha=100$, $c_w=50$, steady | 1.3937 | 1.3912 | 1.3903 | 1.3897 | 1.3892 (order 2.01, GCI 0.04 %) | 1.387 (+0.16 %) | 1.390 (−0.06 %) |
| No field, time mean over $50\le t\le400$ | 3.296 ± 0.047 | 3.314 ± 0.032 | 3.333 ± 0.016 | 3.328 ± 0.024 | – | 3.359 (−0.9 %) | 3.331 (−0.1 %) |

- **Insulating walls.** The run is steady by $t=40$, its hot- and cold-wall values agree to round-off and halving
  the time step changes Nu by $3\times10^{-8}$ on 32³. The extrapolated value is within the GCI of phi-PICT's and
  0.10 % below Krasnov et al.'s; the two references differ from each other by 0.12 %.
- **No field.** The flow does not settle on any mesh. From $t=50$ to 400 Nu spans 3–6 % of its mean (± is one
  standard deviation), and the two walls agree only on average, to $3\times10^{-4}$. The row is reported, not
  gated: the 64³ and 96³ means are within 0.1 % of Krasnov et al.'s value, inside their sampling spread. phi-PICT
  averages $30\le t\le40$, and that window gives 3.346 on both 64³ and 96³.
- **Conducting walls.** All six walls are thin walls of the same $c_w$
  ([thin and resolved conducting walls](../physics/numerics/grid.md)). Every run is steady by $t=42$ with the two
  walls equal to round-off, and no step is non-finite; halving the step changes Nu by $5\times10^{-10}$ and
  $1.1\times10^{-9}$ on 48³ at $c_w$ 1 and 50. The extrapolated values and GCIs are computed from the unrounded
  records; the observed orders are poorly determined (rounding the inputs to four digits moves them anywhere in
  1.0–3.1), so the GCI is a guide, not a bound. The hot-wall and volume Nusselt numbers extrapolate to within
  $2\times10^{-5}$ of each other on every row. Within 0.16 % of Krasnov et al.'s values except at $c_w=1$, 0.83 %
  above, where the two references themselves differ by 0.65 %.
- **An unexplained systematic difference from phi-PICT.** On its own 64³ mesh phi-PICT is 0.07 % above HARTMAX with
  insulating walls (and 0.02 % at $c_w=0.01$), but 0.18, 0.26 and 0.24 % below it at $c_w$ = 0.1, 1 and 50;
  extrapolated, HARTMAX is above phi-PICT by 0.12–0.17 % on those rows. The sign changes once the walls carry
  current, which mesh spread does not explain. The two codes treat the wall differently where two walls meet
  (here a thin sheet whose edges join two sheets in series and conduct nothing along themselves); that is a
  candidate, not a finding.
- **Cost.** The step costs the same as with insulating walls (30.2, 29.3, 32.1 and 33.3 ms on 96³ against 30.1).
  Building the factorization adds the setup measured in
  [thin and resolved conducting walls](../physics/numerics/grid.md).

## Test gates

The portable suite has analytical, manufactured, regression, physics and
validation markers. Combined line and branch coverage must exceed 95%.
Structural 3-D changes also run the reduced pinned FreeMHD Docker case before
acceptance.

## Reference results

(validation-matrix)=
### The full validation matrix

| Model | Required evidence | Current claim |
|---|---|---|
| Hartmann duct | analytical profile, charge closure, power balance, refinement | validated within documented mesh/tolerance gates |
| Shercliff and Hunt ducts | packaged benchmark values, symmetry, wall/interface current, mesh trends | validated within documented mesh/tolerance gates |
| High-$Ha$ fully developed flow | layer resolution, Richardson trend, integral balances | bounded accepted campaign cases |
| Duct through a fringe, inlet and outlet (`hartmax.axial`) | flow rate, mass and charge to round-off, upstream fully developed gradient, buffer doubling, adjoint against central differences, ANL fringe on three meshes | inertialess limit only; ANL excess within 1 % of the layer-corrected core-flow model at c 0.1, Ha 2×10⁴ and 4–5 % at c 0.02 (row 24, met at c 0.1; both models are HARTMAX's, so internal consistency, not validation); 1 % of TM-228's uncorrected 0.0178 at c 0.02 is not reachable on the 3-D core, a physical model difference (row 7, closed). TM-228's value is an inertialess thin-layer asymptote for Ha tending to infinity, and HARTMAX's fits for Ha tending to infinity give 0.0183–0.0211 (3–18 % above it), a fit band, not a 1 % check; the ALEX B1 pipe (row 6) is not met station by station (weighted RMS 2.4, L∞ 5.1 against 1 and 2), and the inertia hypothesis for the downstream gap is untested |
| Locally fully developed station sum in a varying field (`validation.open_axis`) | 3-D open duct in a monotone 20 % ramp against the fully developed gradient integrated at the local field, at Ha 50 and 200, refined across and along the duct | square duct within 1 % up to γ√Ha ≈ 0.2, the design-law duct within 0.35 % up to 2; no collapse on γ√Ha across Ha ([duct design law](../studies/duct_design_law.md)) |
| Pipe through a fringe, inlet and outlet (`validation/open_pipe.py`) | operator symmetry, energy identity, mass and charge to round-off, adjoint, ALEX B1 on refined meshes | Stokes limit; ALEX B1 upstream gradient and integrated excess (−3.3 %) met; station-wise tolerance met (RMS 0.86, L∞ 1.39) at the walls parallel to the field and not for the section mean (2.4 / 5.1). ALEX's axial taps are on the side wall, so row 6 is met ({ref}`the ALEX pipe <validation-open-ducts-pipe>`) |
| Inertialess core-flow model (`validation.coreflow`) | Walker's thin-wall limits at second order, symmetry, adjoint, ANL excess against TM-228 | ANL excess within 0.19 % of TM-228; ALEX B2 against experiment open (plan 4.3) |
| Heated conducting duct in a fringe, Mistrangelo et al. 2025 ([page](mistrangelo.md), plan 5.4, ADR 0009) | frozen specification with printed, inferred and pinned values; Case 1's developed section with the steel resolved on both axes | specification frozen; the section meets the printed gradient by construction (the wall's ratio is fitted to it), and its core meets Figure 13's analytical markers within the digitizing uncertainty, 0.6 % low on average (the jets' flanks are reported, not gated); Case 1's conjugate, buoyant, open-duct gate (5.4e) holds on 6 of its 11 figures; the misses are numerical at the heater's leading edge and in the jets, under 1 % at one jet's peak, from the inputs, and the inlet upstream, with points too uncertain to gate; Case 2 (5.4f) is reported. With a disturbance of 1e-4 u₀ before the heater its rolls start where the codes' do and Nu, the axis temperature and the wall temperature lie in the codes' band; unseeded, the rolls start later |
| Turbulent spanwise-field channel, Krasnov, Zikanov and Boeck 2011 Table 1 ([page](channel_turbulence.md), plan H5.1) | Re 6667, Ha 30, 64³, burn-in 200 and a window of 200, wall shear against mean drive, time step halved | Ucl within 1 % of the spectral value; Re_tau 8.7 % high at 64³ (333.4 against 306.69), not within the 2 % gate, not the time step, and falling with resolution on a GPU: +9.0, +6.3 and +3.2 % at 64³, 96³ and 128³, and +1.7 % at 160³ at half the step; scheduled tier only |
| Heated cube in a horizontal field, Becktepe et al. 2026 Table 8 ({ref}`section <magnetoconvection-box>`, plan H5.5) | Ra 1e5, Pr 0.0321, Ha 100, 32³ to 96³ tanh meshes, run to steady or to t = 400, both walls' Nu | c_w 0: 3.2419 extrapolated (GCI 0.05 %), +0.03 % from phi-PICT and −0.10 % from Krasnov et al.; no field: time-dependent, mean 3.328 ± 0.024 on 96³, not gated; c_w 0.01 / 0.1 / 1 / 50 on all six walls: 3.0412 / 2.2788 / 1.5397 / 1.3892 extrapolated, +0.04 to +0.17 % from phi-PICT, −0.16 / +0.08 / +0.83 / −0.06 % from Krasnov et al.; GPU run, not in CI |
| Thermal step, term by term and in time ([code verification](verification.md), `validation/verification.py`) | a manufactured solution for each term and for all at once, conducting walls included | every term second order in RMS on meshes to 64 or 128 cells; first order in time, the explicit force's error not growing with the field |
| Periodic Q2D | analytical decay, energy identity, spectral incompressibility, spatial refinement, CPU/GPU parity | verified for the documented SM82 model and numerical gates; Tithof et al. 2017 critical Re within 1.2 % (row 15), vortex-lattice C in 3–7 only for Re_α ≥ 28 (row 13), see [Q2D anchors](q2d.md) |

(table-i-relative-errors)=
### Table I relative errors

This is Smolentsev et al. 2015 Table I on the staggered core, the flow rate's
relative error against the analytic column on three meshes.

| Row | Ha | Meshes | Relative error, coarse / medium / fine | Order | Richardson |
|---|---|---|---|---|---|
| A1 | 500 | 32:4:32:4 / 48:6:48:6 / 72:9:72:9 | +2.20 % / +0.98 % / +0.43 % | 2.00 | $-1.5\times10^{-5}$ |
| A2 | 500 | 32:4:32:4 / 48:6:48:6 / 72:9:72:9 | +0.77 % / +0.36 % / +0.18 % | 1.96 | $+2.2\times10^{-4}$ |
| A1 | 5,000 | 64:8:32:4 / 96:12:48:6 / 144:18:72:9 | +0.91 % / +0.41 % / +0.18 % | 2.00 | $+1.4\times10^{-5}$ |
| A2 | 5,000 | 64:8:32:4 / 96:12:48:6 / 144:18:72:9 | +0.74 % / +0.34 % / +0.16 % | 2.01 | $+2.0\times10^{-4}$ |
| A1 | 10,000 | 64:8:32:4 / 96:12:48:6 / 144:18:72:9 | +1.04 % / +0.47 % / +0.22 % | 2.00 | $+1.4\times10^{-4}$ |
| A2 | 10,000 | 64:8:32:4 / 96:12:48:6 / 144:18:72:9 | +1.03 % / +0.46 % / +0.21 % | 2.02 | $+8.7\times10^{-5}$ |
| A1 | 15,000 | 64:8:32:4 / 96:12:48:6 / 144:18:72:9 | +1.10 % / +0.49 % / +0.22 % | 2.00 | $-1.5\times10^{-5}$ |
| A2 | 15,000 | 64:8:32:4 / 96:12:48:6 / 144:18:72:9 | +1.25 % / +0.55 % / +0.25 % | 2.02 | $+4.8\times10^{-5}$ |

(grid-convergence-index-by-row)=
### Grid-convergence index by row

Rows 3, 4 and 27 are the Table I rows above, row 5 is the conducting pipe and
row 7 the ANL fringe excess of the core-flow model.

| Row | Case | Fine value | Reference | Fine error | Order | Richardson error | GCI fine |
|---|---|---|---|---|---|---|---|
| 3/4/27 | A1 Shercliff, Ha 500 | 0.0077133549 | 0.00768 | +4.34e-03 | 2.00 | -1.5e-05 | 5.4e-03 |
| 3/4/27 | A2 Hunt c 0.01, Ha 500 | 0.0014074591 | 0.001405 | +1.75e-03 | 1.96 | +2.2e-04 | 1.9e-03 |
| 3/4/27 | A1 Shercliff, Ha 5,000 | 0.00079163316 | 0.0007902 | +1.81e-03 | 2.00 | +1.4e-05 | 2.2e-03 |
| 3/4/27 | A2 Hunt c 0.01, Ha 5,000 | 1.9100796e-05 | 1.907e-05 | +1.61e-03 | 2.01 | +2.0e-04 | 1.8e-03 |
| 3/4/27 | A1 Shercliff, Ha 10,000 | 0.00039736142 | 0.0003965 | +2.17e-03 | 2.00 | +1.4e-04 | 2.5e-03 |
| 3/4/27 | A2 Hunt c 0.01, Ha 10,000 | 5.1796936e-06 | 5.169e-06 | +2.07e-03 | 2.02 | +8.6e-05 | 2.5e-03 |
| 3/4/27 | A1 Shercliff, Ha 15,000 | 0.00026537214 | 0.0002648 | +2.16e-03 | 2.00 | -1.5e-05 | 2.7e-03 |
| 3/4/27 | A2 Hunt c 0.01, Ha 15,000 | 2.4309909e-06 | 2.425e-06 | +2.47e-03 | 2.02 | +4.8e-05 | 3.0e-03 |
| 5 | Conducting pipe, Ha 20, c 0.1 | 0.015296353 | 0.0152869 (spectral) | +6.18e-04 | 2.00 | -9.0e-07 | 7.7e-04 |
| 7 | ANL fringe excess, core-flow model | 0.017809871 | 0.0178 (TM-228) | +5.55e-04 | 1.63 | -1.1e-04 | 8.3e-04 |

(ni-table-2-flow-rate-errors)=
### Ni Table 2 flow-rate errors

Errors of the flow rate in Shercliff's duct, HARTMAX against Ni et al. 2007.

| Ha | 38² HARTMAX / Ni | 46² HARTMAX / Ni | 62² HARTMAX / Ni |
|---|---|---|---|
| 50 | 2.63 % / 3.38 % | 0.77 % / 0.89 % | 0.35 % / 0.27 % |
| 500 | 2.58 % / 3.56 % | 1.07 % / 1.10 % | 0.86 % / 0.47 % |
| 1000 | 2.63 % / 3.38 % | 1.25 % / 0.98 % | 1.08 % / 0.37 % |
