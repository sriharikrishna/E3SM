(omega-user-ad)=

## Algorithmic Differentiation

### Overview

Omega can be built with [CoDiPack](https://github.com/SciCompKL/CoDiPack)
operator-overloading algorithmic differentiation (AD), with
[MeDiPack](https://github.com/SciCompKL/MeDiPack) differentiating the MPI
communication. In such a build `Real` is a CoDiPack active type, so every
floating-point operation of the model also computes derivatives. The default
build is unchanged: without CoDiPack, `Real` is a plain floating-point type and
none of the code below is compiled.

### Building

Give `CoDiPack_DIR` and `MeDiPack_DIR` to CMake (this sets
`OMEGA_ENABLE_CODIPACK=ON`) and choose the mode:

| CMake variable | Options |
| -------------- | ------- |
| OMEGA_CODIPACK_MODE | Forward (default): tangent type, one directional derivative per run / Reverse: tape, gradients by the adjoint |
| OMEGA_CODIPACK_FORWARD_TYPE | Auto (default): Stateless when `OMEGA_ARCH` is CUDA, else Static / Static: `codi::RealForwardGen` / Stateless: `codi::RealForwardCUDAGen`, usable in device kernels (defines `OMEGA_AD_FORWARD_STATELESS`). Reverse mode is not available on CUDA |

The AD builds define `USE_CODIPACK`, and `OMEGA_AD_FORWARD` or
`OMEGA_AD_REVERSE`. Reverse mode uses CoDiPack's Jacobian tape with linear index
management, so active values stay valid when they are copied bytewise (halo
buffers, Kokkos deep copies).

### Derivative driver

AD builds also build `omegaAD.exe` (source `src/drivers/ad/OceanADDriver.cpp`).
It reads `omega.yml` like `omega.exe`, runs a number of time steps and
differentiates a scalar loss J of the final state with respect to a control
along a fixed pseudo-random direction d. The forward build reports dJ/dd from
one tangent run. The reverse build reports the gradient through
store-every-step checkpointing: it records one step at a time from the stored
state, evaluates the tape and resets it. It checks that every re-recorded step
reproduces the stored next state bitwise, and it logs the tape size and cost.
Both builds also compute finite differences of J along d, and run a Taylor
test with a switch log. For each step size e the driver reports:
- the remainder |J(x0 + e d) - J0 - e g|, where g is the AD derivative;
- its observed order, which is 2 where J is smooth;
- how many discrete switches flipped relative to the base run.

The switches are the convective trigger (N^2 below `TriggerBVF`, counted only
when vertical mixing is on and, with KPP, only below the boundary layer, where
convective mixing acts), the KPP boundary-layer index used by each step
(including the first, computed from the initial state), and the sign of the
normal velocity, which sets the upwind direction. The driver repeats the base
run and checks that its J and switches are identical. It also reports how many
N^2 values sit exactly at the convective trigger: idealized cases with uniform
layers have many, and any perturbation flips about half of them. Options go in
an optional `AD` group:

```yaml
AD:
  NSteps: 3                  # time steps
  Loss: SshSquared           # SshSquared | TracerContent | WeightedSum
  LossTracer: 0              # tracer index for TracerContent
  Control: InitialState      # InitialState (h, u, tracers) | BottomDragCoeff |
                             # ViscDel2 | ViscDel4 | BackgroundViscosity |
                             # BackgroundDiffusivity | WindStress |
                             # SensibleHeatFlux | ShortWaveHeatFlux |
                             # EvaporationFlux | ViscDel2Field | ViscDel4Field
  FDEpsilons: [1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8]
  Check: Single              # Single | Suite
  Family: ThreeD             # Suite mode: SW | Tracer | ThreeD
  YInvariant: false          # Suite mode, Tracer family (merry_go_round)
  Taylor: true               # Suite mode: Taylor tests (default: reverse only)
  MaxTracers: 1000           # Suite mode: tracers used as controls
  DirPerLoss: false          # Suite mode, ThreeD: a new direction per loss
  TaylorTable: false         # Suite mode: log every Taylor step
```

With `Check: Suite` the driver runs a suite of per-control gradient checks.
It runs several controls one at a time and several losses at once: one
reverse sweep gives the gradient of every loss, and one tangent run per
control gives every loss's directional derivative. Each (loss, control) pair
gets a Taylor remainder test, |J(e) - J0 - e g.d|, judged against a noise
estimate from very small steps, with these verdicts:
- `slope`: the remainder falls like e^2 over three consecutive steps, and e g.d
  exceeds the remainder at some step;
- `fd`: the finite difference agrees to 1e-6;
- `noise`: every remainder is at the round-off of J;
- `central`: central differences agree (fallback);
- `fail`;
- `insensitive`, `switched` or `unresolved`: not testable. `switched` means
  fewer than three steps leave the logged switches unchanged. `unresolved`
  means the remainder falls like e^2 but is larger than e g.d at every step
  (and central differences, where used, do not agree): J is dominated by its
  quadratic term, for example SshSquared when ssh is at round-off, and the
  test cannot tell g.d from 0.

The task family selects the losses, controls and directions:

| Family | Tasks | Losses | Controls (directions) | Switch log |
|---|---|---|---|---|
| SW | manufactured solution, geostrophic, gyre | SshSquared, WeightedSum(u), Misfit(ssh), RegionIntegral(ssh) | h, u (Gaussian, scaled), parameters, wind stress | none |
| Tracer | merry-go-round, cosine bell, sphere transport | per tracer: Region, Misfit; CorrMix for correlated tracers | tracer, u (random and limiter-preserving); tied tracers | horizontal FCT branches of the tracer (and its partner); steps to 1e-9 |
| ThreeD | all others | SshSquared, WeightedSum(T), Misfit(u), RegionTracerContent(T), TimeIntegrated(WeightedSum(ssh)) | all tracers, u (randn times \|x\|), parameters, field controls | convective trigger, KPP index, shear-mixing regime |

Parameter controls are the scalar groups BottomDragCoeff (explicit and
implicit drag together), ViscDel2, ViscDel4, BackgroundViscosity and
BackgroundDiffusivity, each scaled by 1 + e; a group is used when its term is
enabled and its coefficient is nonzero. The SW family uses them too.

Field controls are fields that are fixed after initialization and enter
every step:

| Control | Field | Used when |
| ------- | ----- | --------- |
| WindStress | surface stress on cells, both components; the edge-normal stress and the KPP friction velocity follow from it | stress forcing term enabled |
| SensibleHeatFlux | sensible heat flux on cells | surface tracer forcing enabled |
| ShortWaveHeatFlux | shortwave heat flux on cells (penetrating) | surface tracer forcing enabled |
| EvaporationFlux | evaporation flux on cells (thickness and salinity) | surface thickness or tracer forcing enabled |
| ViscDel2Field | `MeshScalingDel2` on edges: a spatially varying Laplacian viscosity ViscDel2 * field | Laplacian viscosity enabled |
| ViscDel4Field | `MeshScalingDel4` on edges: a spatially varying biharmonic viscosity | biharmonic viscosity enabled |

The SW and ThreeD families use each one whose field is nonzero, along a
Gaussian direction scaled by the field's largest value. A heat flux enters
the net surface heat flux additively, so SensibleHeatFlux is also the
derivative with respect to any non-solar heat flux.

Correlated tracers: when a tracer b is related to tracer a in the initial
state by b = A a^2 + B (least-squares fit, largest residual below 1e-12, |A| >
1e-3; temperature and salinity are not candidates), the Tracer family adds
for tracer a
- the loss CorrMix, the area-weighted sum of (b - (A a^2 + B))^2 on the final
  state, a measure of the numerical mixing;
- the tied control, tracer a along its limiter-preserving direction d and b
  along the tangent of the relation, 2 A a d.

Each test is also judged with the switch log ignored (`status_nolog`). The
horizontal FCT branches are logged through
`TracerHorzAdvOnCell::SwitchLogHook`. The hook exists only in AD builds and is
unset in `omega.exe`.

Limitations:
- one direction per control, shared by all losses, unless `DirPerLoss`;
- forcing controls are the fields above, constant in time (Omega reads the
  forcing once, at initialization);
- no FCT switch log in the ThreeD family: over all tracers of a 3-D domain
  the horizontal-FCT log changes at every step size, down to 1e-9, so every
  test would be `switched`. With FCT on, the initial-state derivatives of a
  ThreeD task can therefore depend on round-off in the base state (for
  example, differ between CPU and GPU) without being flagged;
- no vertical-FCT switch log;
- frazil: formation is differentiated (the polynomial GSW routines are
  templates) in double precision; in single precision its GSW calls stay in
  plain double and its derivative is cut. The melt equilibrium uses the exact
  GSW routines in plain double (the ice Gibbs function is complex valued), and
  the derivative of its ice fraction is attached by central differences of
  that computation, so it carries a central-difference error (in a
  single-column melt test every initial-temperature Taylor test passed with
  a second-order remainder);
- `NSteps` is the same for every task.

The AD builds trap floating-point exceptions (divide by zero, invalid,
overflow) in both drivers. Set the environment variable `OMEGA_NO_FPE_TRAP` to
turn the trap off. In single precision, cells whose tracers hold the netCDF
fill value (for example the barotropic gyre, whose initial-state stream does
not read the tracers) overflow in the tracer update, so such configurations
need the trap off.

### Derivative options

Some parts of the model are not smooth, or are smooth only on a scale far below
any useful perturbation. There, AD returns the exact derivative of the code as
written, but that derivative may not describe how the model responds to a
finite change, and where round-off decides a branch it may differ between
builds. The options below change only the derivative an AD build takes; model
values are bitwise unchanged. Stock (the default) is the derivative of the code
as written. They are read only in AD builds; other builds ignore them.

| Group | Configuration name | Values |
| ----- | ------------------ | ------ |
| Advection | FCTDerivative | Stock, Band or Frozen: derivative rule of the horizontal and vertical flux limiters (FCT) |
| Advection | FCTDerivativeTol | tolerance of Band and Frozen, relative to the tracer size (default 1e-9) |
| VertMix: KPP | OSBLDepthDerivative | Stock or Frozen: Frozen treats the KPP boundary-layer depth as a constant |

FCT limiter: the scale factors are
`(TracerMax - TracerUpwindNew) / (TracerMaxNew - TracerUpwindNew + Eps)`,
clamped to [0, 1], with `Eps = 1e-10`. In a region of uniform tracer both
numerator and denominator vanish, so a factor is 0/(0 + Eps) at the base state,
and which side of a kink (0 or 1, a tied minimum or maximum, the sign of an
antidiffusive flux) a factor is on is decided by round-off. A perturbation much
larger than Eps makes the factor O(1), so the model responds to finite
perturbations differently from its derivative at the base state.

- Band applies a fixed rule within `Tau = FCTDerivativeTol * max(|TracerMax|,
  |TracerMin|)` of a kink: a factor within Tau of 0 or 1 is held constant, the
  exact derivative is kept beyond 2 Tau, and the weight is continuous in
  between; bounds tied within Tau take the mean derivative of the tied
  candidates; an antidiffusive flux smaller than `FCTDerivativeTol` times the
  upwind flux has its derivative split half in, half out, and its rescaling
  uses the smaller of the two candidate factors. Band makes gradients
  independent of how round-off falls at these ties (across back ends, compilers
  and code versions).
- Frozen holds every limiter factor constant, with the same tie and sign rules.

Neither rule makes the derivative predict finite perturbations across a real
limiter kink; Taylor tests along generic directions through uniform-tracer
regions remain first order.

KPP boundary-layer depth: the bulk Richardson number is
`DeltaB * z / (DeltaV^2 + Vt^2)`, and `Vt^2` has a floor of `1e-10`. In a
convectively mixed layer, DeltaB, DeltaV and the unresolved shear all vanish,
so Ri = 0 while its derivative is of order z dDeltaB / 1e-10. The depth search
inherits this, and its derivative can dominate the gradient by orders of
magnitude. Frozen removes it.

The KPP turbulent velocity scales take cube roots of quantities that can be
exactly 0 (`Math::powSafeAtZero`). In AD builds the derivative there is taken
as 0, and the infinite derivative is never evaluated, so it does not trap.

### KPP round-off options

Two optional KPP settings remove decisions that round-off makes in the
boundary-layer depth search. They change model values, so they are off by
default, and they apply to every build, not only AD builds.

| Group | Configuration name | Values |
| ----- | ------------------ | ------ |
| VertMix: KPP | OSBLIndexTieTolerance | tie tolerance in m (default 0, the exact test) |
| VertMix: KPP | TopBuoyancyJumpFix | 0 (default), 1 or 2 |

OSBLIndexTieTolerance: the boundary-layer depth is clamped to at least the top
layer thickness and then smoothed horizontally, so many cells end within a few
ulp of the first interface. Whether such a depth is in layer 0 or layer 1 is
then decided by round-off, and the layer index decides where convective mixing
may act. With a tolerance `Tol > 0`, a depth within Tol of an interface is
assigned to the layer above it. 1e-10 m or 1e-9 m are suitable.

TopBuoyancyJumpFix: at the top trial level the surface layer is the top layer
itself, so the buoyancy jump is 0, but `RhoK - (RhoK h) / h` is +-1 ulp. Divided
by the 1e-10 velocity-scale floor this gives a bulk Richardson number up to
1e-4 of random sign, which enters the depth interpolation. 1 sets the jump to 0
at the top level; 2 accumulates the surface-layer density as an anomaly from
the top-level density, which is exactly 0 at the top level and also less
sensitive to round-off below.

### Recommended settings

The defaults give the derivative of the code as written. For gradients that
should not depend on round-off, use:

| Setting | Where | Why |
| ------- | ----- | --- |
| `Advection: FCTDerivative: Band` | configurations whose tracers start uniform or nearly so (overflow, seamount, single-column Ekman, baroclinic channel) | in quiet cells the limiter factors sit at their kinks, and round-off picks the side; Band gives the same gradient on every back end and code version |
| `Advection: FCTDerivative: Stock` | everywhere else | without quiet cells Band and Stock coincide |
| `VertMix: KPP: OSBLDepthDerivative: Frozen` | KPP configurations | the depth derivative is dominated by the `0/(floor)` bulk Richardson number term in mixed layers |
| `VertMix: Convective: TriggerBVF: -1.0e-12` | configurations with uniform columns (overflow) | the trigger `N^2 < TriggerBVF` is a step in the diffusivity and has no derivative; with the stock value 0, round-off `N^2` in uniform columns switches convection on and off |
| `VertMix: KPP: OSBLIndexTieTolerance: 1.0e-10`, `TopBuoyancyJumpFix: 2` | KPP configurations where reproducibility matters (realistic global) | see KPP round-off options |

The convective trigger has no derivative option: its derivative is zero on
either side of the step, so the only remedy is to keep round-off from
crossing it. The last two rows change model values (by round-off-sized
amounts in quiet regions); the others change only derivatives.

Frozen also drops the real response of the boundary-layer depth to its
inputs, for example to the wind stress through the friction velocity. In the
single-column kpp_combined case, Taylor tests of the wind stress pass with
Stock and fail with Frozen. Use Stock when that response matters.

A CPU and a GPU build differ in round-off (fused multiply-adds, reduction
order), and that is enough to move the Stock limiter factors to the other
side of a kink. In forward mode on 4 tasks, tracer-control gradients of the
baroclinic channel and of an icosahedral correlated-tracers case differed
between CPU and GPU by up to 8% with Stock and agreed to 5e-8 with Band.
Over 29 three-dimensional tasks with FCT, 94 of 337 Taylor-tested gradients
differed between CPU and GPU by more than 1e-6 with Stock and 40 with Band,
while the Taylor tests passed as often (296 with Band, 293 with Stock). Most
of the remaining differences are in the RK4 baroclinic channel, whose initial
velocity is zero; they do not depend on the FCT rule. Use Band when gradients
are compared across back ends.
