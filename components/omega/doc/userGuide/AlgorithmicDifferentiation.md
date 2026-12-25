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
when vertical mixing is on), the KPP boundary-layer index, and the sign of the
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
  Control: InitialState      # InitialState (h, u, tracers) | BottomDragCoeff
  FDEpsilons: [1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8]
```

The AD builds trap floating-point exceptions (divide by zero, invalid,
overflow) in both drivers. Set the environment variable `OMEGA_NO_FPE_TRAP` to
turn the trap off.

### Derivative options

Some parts of the model are not smooth, or are smooth only on a scale far below
any useful perturbation. There, AD returns the exact derivative of the code as
written, but that derivative may not describe how the model responds to a
finite change. The options below change only the derivative an AD build takes;
model values are bitwise unchanged. Each takes Stock (default, the derivative of
the code as written) or Frozen (the quantity is treated as a constant). They
are read only in AD builds; other builds ignore them.

| Group | Configuration name | Frozen treats as constant |
| ----- | ------------------ | ------------------------- |
| Advection | FCTDerivative | the horizontal and vertical flux-limiter (FCT) scale factors |
| VertMix: KPP | OSBLDepthDerivative | the KPP boundary-layer depth |

FCT limiter: the scale factors are
`(TracerMax - TracerUpwindNew) / (TracerMaxNew - TracerUpwindNew + Eps)`,
clamped to [0, 1], with `Eps = 1e-10`. In a region of uniform tracer both
numerator and denominator vanish, so a factor is 0/(0 + Eps) at the base state.
A perturbation much larger than Eps makes it O(1). The model therefore responds
to finite perturbations differently from its derivative at the base state. With
Frozen, gradients no longer depend on derivatives of the limiter's min/max
choices. Frozen does not remove the base-state factor values themselves, so
for transport of tracers with a uniform background the finite-difference
response can still differ from the derivative by about 1%.

KPP boundary-layer depth: the bulk Richardson number is
`DeltaB * z / (DeltaV^2 + Vt^2)`, and `Vt^2` has a floor of `1e-10`. In a
convectively mixed layer, DeltaB, DeltaV and the unresolved shear all vanish,
so Ri = 0 while its derivative is of order z dDeltaB / 1e-10. The depth search
inherits this, and its derivative can dominate the gradient by orders of
magnitude. Frozen removes it.

The KPP turbulent velocity scales take cube roots of quantities that can be
exactly 0 (`Math::powSafeAtZero`). In AD builds the derivative there is taken
as 0, and the infinite derivative is never evaluated, so it does not trap.
