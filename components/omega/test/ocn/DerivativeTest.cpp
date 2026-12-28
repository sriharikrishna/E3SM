//===-- Test driver for CoDiPack derivatives -------------------*- C++ -*-===//
//
// Checks that derivatives computed by the CoDiPack build of Omega are
// correct. Built only when CoDiPack is found (USE_CODIPACK), in either mode:
//  - Forward (OMEGA_AD_FORWARD): Real = codi::RealForwardGen; tangents are
//    seeded and read directly.
//  - Reverse (OMEGA_AD_REVERSE): Real = codi::RealReverseGen; each check
//    records a tape, replays it forward (evaluateForward) to get the same
//    tangents, and runs it backward with random output weights w; the
//    adjoint must satisfy <J d, w> = <d, J^T w> (dot test), summed over all
//    MPI tasks, so the reverse halo exchange and reductions are checked too.
//
//  1. Scalar math: tangents of the Kokkos/CoDiPack math overloads inside a
//     Kokkos kernel against analytic derivatives; passive() drops the
//     tangent, castTo<Real> keeps it.
//  2. Halo exchange: tangents of a Real array are exchanged with the values.
//  3. globalSum: array and scalar Real sums carry tangents exactly.
//     Broadcast: scalar and vector Real broadcasts carry tangents exactly.
//  4. Bottom drag: the tendency is linear in the drag coefficient, so the
//     tangent w.r.t. the coefficient must equal (T(c) - T(0)) / c.
//  5. computeAllTendencies: directional derivative w.r.t. (pseudo-thickness,
//     normal velocity, tracers) against central finite differences.
//  6. One RK4 time step (doStep): the same directional derivative of the new
//     state, (a) without and (b) with the implicit vertical-mixing solve
//     (background coefficients only).
//
// Not covered by test 5 (excluded on purpose):
//  - Frazil: derivatives are cut (GSW takes plain double, AD-PASSIVE).
//  - FCT flux limiters: only piecewise smooth, so AD and FD differ where a
//    limiter switches; the unlimited high-order schemes are tested.
//  - KPP non-local tracer flux and vertical mixing: not computed by
//    computeAllTendencies (they need VertMix outputs / the implicit solve);
//    test 6b covers the implicit solve with background coefficients.
//  - Convective, shear and KPP mixing coefficients: threshold switches
//    (piecewise smooth), disabled in test 6b.
//
// Note: in forward mode Tendencies::readConfig seeds BottomDragCoeff with
// gradient 1 (the collaborator's hard-wired derivative seed); tests that seed
// the state remove that seed first (clearSeed).
//
//===-----------------------------------------------------------------------===//

#include "AuxiliaryState.h"
#include "Broadcast.h"
#include "Config.h"
#include "DataTypes.h"
#include "Decomp.h"
#include "Dimension.h"
#include "Eos.h"
#include "Error.h"
#include "Field.h"
#include "Forcing.h"
#include "GlobalConstants.h"
#include "Halo.h"
#include "HorzMesh.h"
#include "IO.h"
#include "IOStream.h"
#include "KPPMix.h"
#include "Logging.h"
#include "MachEnv.h"
#include "OceanTestCommon.h"
#include "OmegaKokkos.h"
#include "PGrad.h"
#include "Pacer.h"
#include "Reductions.h"
#include "Tendencies.h"
#include "TimeStepper.h"
#include "VertCoord.h"
#include "VertMix.h"
#include "mpi.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

using namespace OMEGA;

#ifndef USE_CODIPACK
#error "DerivativeTest requires a CoDiPack build (USE_CODIPACK)"
#endif

namespace {

using HostVec = std::vector<PassiveReal>;

constexpr Geometry Geom = Geometry::Spherical;

// Initial state: smooth functions of (lon, lat), O(1) velocities.
struct TestSetup {
   KOKKOS_FUNCTION Real pseudoThickness(Real Lon, Real Lat) const {
      return (2 + Kokkos::cos(Lon) * Kokkos::pow(Kokkos::cos(Lat), 4));
   }
   KOKKOS_FUNCTION Real velocityX(Real Lon, Real Lat) const {
      return -Kokkos::pow(Kokkos::sin(Lon), 2) *
             Kokkos::pow(Kokkos::cos(Lat), 3);
   }
   KOKKOS_FUNCTION Real velocityY(Real Lon, Real Lat) const {
      return -4 * Kokkos::sin(Lon) * Kokkos::cos(Lon) *
             Kokkos::pow(Kokkos::cos(Lat), 3) * Kokkos::sin(Lat);
   }
   KOKKOS_FUNCTION Real tracer(Real Lon, Real Lat) const {
      return (2 - Kokkos::cos(Lon) * Kokkos::pow(Kokkos::cos(Lat), 4));
   }
};

// Deterministic weight in [0.5, 1.5) from a global index, layer and variable,
// so the perturbation direction does not depend on the decomposition.
PassiveReal weight(I8 GlobalID, I8 K, I8 Var) {
   const PassiveReal S =
       std::sin(GlobalID * 12.9898 + K * 78.233 + Var * 37.719) * 43758.5453;
   return 0.5 + (S - std::floor(S));
}

/// MPI datatype of PassiveReal (float in single precision)
const MPI_Datatype MPI_PASSIVE =
    std::is_same_v<PassiveReal, float> ? MPI_FLOAT : MPI_DOUBLE;

PassiveReal globalMax(PassiveReal X) {
   PassiveReal G = 0;
   MPI_Allreduce(&X, &G, 1, MPI_PASSIVE, MPI_MAX, MPI_COMM_WORLD);
   return G;
}

// Flattened host copy of the values of a Real view
template <class V> HostVec getFlat(const V &A) {
   auto H = createHostMirrorCopy(A);
   HostVec Out(H.span());
   for (size_t I = 0; I < H.span(); ++I)
      Out[I] = H.data()[I].getValue();
   return Out;
}

// Set the values of a Real view, without derivative (zero tangent in forward
// mode; passive, i.e. not on the tape, in reverse mode)
template <class V> void setFlat(const V &A, const HostVec &Val) {
   auto H = createHostMirrorCopy(A);
   for (size_t I = 0; I < H.span(); ++I)
      H.data()[I] = Val[I];
   deepCopy(A, H);
}

// Remove a derivative seed from a persistent Real (forward mode only; in
// reverse mode a value is active only while a tape records)
// The tolerances are for double precision. In a single-precision build they
// are scaled by the ratio of the machine epsilons (1 in double precision),
// and the finite-difference checks are skipped: a float cannot resolve their
// perturbations.
const PassiveReal TolScale     = std::numeric_limits<PassiveReal>::epsilon() /
                                 std::numeric_limits<double>::epsilon();
constexpr bool SinglePrecision = std::is_same_v<PassiveReal, float>;

void clearSeed(Real &X) {
#ifdef OMEGA_AD_FORWARD
   X.setGradient(0.0);
#else
   X = X.getValue();
#endif
}

// Horizontal index and layer of flat entry I of a rank-2 (NHoriz, NVert) or
// rank-3 (N, NHoriz, NVert) LayoutRight view; Var is the leading index.
template <class V>
void splitIndex(const V &A, size_t I, I4 &IHoriz, I4 &K, I4 &Var) {
   if constexpr (V::rank == 2) {
      IHoriz = I / A.extent(1);
      K      = I % A.extent(1);
      Var    = 0;
   } else {
      IHoriz = (I / A.extent(2)) % A.extent(1);
      K      = I % A.extent(2);
      Var    = I / (A.extent(1) * A.extent(2));
   }
}

// Owned entries in active layers [MinLayer, MaxLayer] of the horizontal index
struct ActiveRange {
   I4 NOwned;
   HostArray1DI4 MinLayer, MaxLayer;
   bool contains(I4 IHoriz, I4 K) const {
      return IHoriz < NOwned && K >= MinLayer(IHoriz) && K <= MaxLayer(IHoriz);
   }
};

ActiveRange cellRange() {
   auto *VCoord = VertCoord::getDefault();
   return {HorzMesh::getDefault()->NCellsOwned,
           createHostMirrorCopy(VCoord->MinLayerCell),
           createHostMirrorCopy(VCoord->MaxLayerCell)};
}

ActiveRange edgeRange() {
   auto *VCoord = VertCoord::getDefault();
   return {HorzMesh::getDefault()->NEdgesOwned,
           createHostMirrorCopy(VCoord->MinLayerEdgeBot),
           createHostMirrorCopy(VCoord->MaxLayerEdgeTop)};
}

// Tangent checks are asserted in forward mode. In reverse mode tangent(I)
// comes from replaying the tape forward (evaluateForward), which is wrong
// across MeDiPack communication (halo exchange, Allreduce) with this
// CoDiPack/MeDiPack version, while the reverse sweep is right; reverse mode
// asserts the adjoint checks (checkAdjoint) instead.
#ifdef OMEGA_AD_FORWARD
constexpr bool CheckTangents = true;
#else
constexpr bool CheckTangents = false;
#endif

// One directional derivative of a computation, in either AD mode.
// Usage: create, call input() for every seeded value, run the computation,
// call output() for every result, then finish(); then compare tangent(I)
// (= J d for output I) or call checkAdjoint() with reference tangents.
// Forward mode: input() seeds tangents, output() reads them, finish() logs
// <J d, w> for weights w on the outputs, so the reverse build can be checked
// against it (same d, w and decomposition).
// Reverse mode: the constructor starts recording, input() registers tape
// inputs, output() records the output identifiers. finish() stops
// recording and runs the tape backward with the weights w on the outputs:
// x_bar = J^T w, logged as <d, J^T w>. It then replays the tape forward with
// the seeds (evaluateForward) to fill tangent(I) and reports the dot test
// <J d, w> = <d, J^T w>. checkAdjoint(Ref) checks <d, J^T w> = <Ref, w>.
// Weights are nonzero only where the output's ActiveRange (if any) contains
// the entry, so fill values in inactive layers do not enter.
// finish() and checkAdjoint() are collective (MPI).
class Directional {
 public:
   Directional() {
#ifdef OMEGA_AD_REVERSE
      auto &Tape = Real::getTape();
      Tape.reset();
      Tape.setActive();
#endif
   }

#ifdef OMEGA_AD_REVERSE
   ~Directional() { Real::getTape().setPassive(); }
#endif

   // Set view A to values Val with seed direction D on every entry
   template <class V>
   void input(const V &A, const HostVec &Val, const HostVec &D) {
      auto H = createHostMirrorCopy(A);
      for (size_t I = 0; I < H.span(); ++I) {
         H.data()[I] = Val[I];
         input(H.data()[I], D[I]);
      }
      deepCopy(A, H);
   }

   // Seed scalar X (keeps its value) with direction D
   void input(Real &X, PassiveReal D) {
#ifdef OMEGA_AD_FORWARD
      X.setGradient(D);
#else
      Real::getTape().registerInput(X);
      InIds.push_back(X.getIdentifier());
      InDir.push_back(D);
#endif
   }

   // Every entry of view A is an output (weighted where R contains it, or
   // everywhere without R); returns the output number
   template <class V>
   size_t output(const V &A, const ActiveRange *R = nullptr) {
      auto H         = createHostMirrorCopy(A);
      const size_t J = newOutput(H.span());
      for (size_t I = 0; I < H.span(); ++I) {
         bool Used = true;
         if (R) {
            I4 IHoriz, K, Var;
            splitIndex(A, I, IHoriz, K, Var);
            Used = R->contains(IHoriz, K);
         }
         record(H.data()[I], J, I, Used);
      }
      return J;
   }

   // Scalar output
   size_t output(Real &X) {
      const size_t J = newOutput(1);
      record(X, J, 0, true);
      return J;
   }

   int finish(const std::string &Label) {
      int Err     = 0;
      this->Label = Label;
#ifdef OMEGA_AD_FORWARD
      const PassiveReal Dot = weightedSum(Outs);
      LOG_INFO("DerivativeTest: {}: <J d, w> = {:.16e}", Label, Dot);
#else
      auto &Tape = Real::getTape();
      Tape.setPassive();

      // Reverse sweep: x_bar = J^T w
      Tape.clearAdjoints();
      for (size_t J = 0; J < Outs.size(); ++J)
         for (size_t I = 0; I < Outs[J].size(); ++I)
            if (OutIds[J][I] != 0 && Wts[J][I] != 0)
               Tape.gradient(OutIds[J][I]) += Wts[J][I];
      Tape.evaluate();
      PassiveReal Loc[2] = {0, 0};
      for (size_t I = 0; I < InIds.size(); ++I) {
         Loc[0] += InDir[I] * Tape.gradient(InIds[I]);
         Loc[1] += std::abs(InDir[I] * Tape.gradient(InIds[I]));
      }
      PassiveReal Glob[2];
      MPI_Allreduce(Loc, Glob, 2, MPI_PASSIVE, MPI_SUM, MPI_COMM_WORLD);
      AdjDot  = Glob[0];
      AdjNorm = Glob[1];
      LOG_INFO("DerivativeTest: {}: <d, J^T w> = {:.16e}", Label, AdjDot);

      // Forward replay: tangents J d
      Tape.clearAdjoints();
      for (size_t I = 0; I < InIds.size(); ++I)
         Tape.gradient(InIds[I]) = InDir[I];
      Tape.evaluateForward();
      for (size_t J = 0; J < Outs.size(); ++J)
         for (size_t I = 0; I < Outs[J].size(); ++I)
            Outs[J][I] = OutIds[J][I] != 0 ? Tape.gradient(OutIds[J][I]) : 0.0;
      Tape.reset();

      const PassiveReal Replay = weightedSum(Outs);
      const PassiveReal Rel    = relErr(Replay, Norm, AdjDot, AdjNorm);
      LOG_INFO("DerivativeTest: {}: replay dot test <J d, w> = {:.16e}, "
               "rel diff {:.1e}",
               Label, Replay, Rel);
#endif
      return Err;
   }

   // Reverse mode: the adjoint must reproduce <Ref, w> for reference
   // tangents Ref (one per output, same order), to relative tolerance Tol
   // (relative to sum |Ref w|). With Base, only the part of the map beyond
   // Base is checked: <d, J^T w> - <Base, w> against <Ref - Base, w> (for a
   // time step whose identity part would hide errors). No-op in forward mode.
   int checkAdjoint(const std::vector<HostVec> &Ref, PassiveReal Tol,
                    const std::vector<HostVec> *Base = nullptr) {
      int Err = 0;
#ifdef OMEGA_AD_REVERSE
      PassiveReal Adj           = AdjDot;
      std::vector<HostVec> Diff = Ref;
      if (Base) {
         Adj -= weightedSum(*Base);
         for (size_t J = 0; J < Diff.size(); ++J)
            for (size_t I = 0; I < Diff[J].size(); ++I)
               Diff[J][I] -= (*Base)[J][I];
      }
      const PassiveReal RefDot = weightedSum(Diff);
      const PassiveReal Rel    = relErr(RefDot, Norm, Adj, 0.0);
      if (!(Rel <= Tol)) {
         Err++;
         LOG_ERROR("DerivativeTest: {}: adjoint <d, J^T w> {} vs reference "
                   "<Ref, w> {}: rel diff {} FAIL",
                   Label, Adj, RefDot, Rel);
      } else {
         LOG_INFO("DerivativeTest: {}: adjoint vs reference: rel diff "
                  "{:.3e} PASS",
                  Label, Rel);
      }
#endif
      return Err;
   }

   const HostVec &tangent(size_t I) const { return Outs[I]; }

   // Reverse mode: <d, J^T w> after finish()
   PassiveReal adjointDot() const { return AdjDot; }

   // Weight of entry I of output J (zero if not Used); the same weights in
   // both modes and in hand-written reverse sweeps
   static PassiveReal outputWeight(size_t I, size_t J, bool Used) {
      int Rank = 0;
      MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
      return Used ? weight(I, J, Rank) - 1.0 : 0.0;
   }

 private:
   size_t newOutput(size_t N) {
      Outs.emplace_back(N, 0.0);
      Wts.emplace_back(N, 0.0);
#ifdef OMEGA_AD_REVERSE
      OutIds.emplace_back(N, 0);
#endif
      return Outs.size() - 1;
   }

   void record(Real &X, size_t J, size_t I, bool Used) {
      Wts[J][I] = outputWeight(I, J, Used);
#ifdef OMEGA_AD_FORWARD
      Outs[J][I] = X.getGradient();
#else
      OutIds[J][I] = X.getIdentifier();
#endif
   }

   // Global sum of w * T over all outputs; also sets Norm = sum |w * T|
   PassiveReal weightedSum(const std::vector<HostVec> &T) {
      PassiveReal Loc[2] = {0, 0};
      for (size_t J = 0; J < T.size(); ++J) {
         for (size_t I = 0; I < T[J].size(); ++I) {
            if (Wts[J][I] == 0)
               continue;
            Loc[0] += Wts[J][I] * T[J][I];
            Loc[1] += std::abs(Wts[J][I] * T[J][I]);
         }
      }
      PassiveReal Glob[2];
      MPI_Allreduce(Loc, Glob, 2, MPI_PASSIVE, MPI_SUM, MPI_COMM_WORLD);
      Norm = Glob[1];
      return Glob[0];
   }

   // |X - Y| relative to the larger of the two sums of |terms| (the dot
   // products themselves may cancel)
   static PassiveReal relErr(PassiveReal X, PassiveReal XNorm, PassiveReal Y,
                             PassiveReal YNorm) {
      const PassiveReal Scale = std::max(XNorm, YNorm);
      return Scale > 0 ? std::abs(X - Y) / Scale : std::abs(X - Y);
   }

   std::string Label;
   std::vector<HostVec> Outs, Wts;
   PassiveReal AdjDot = 0, AdjNorm = 0, Norm = 0;
#ifdef OMEGA_AD_REVERSE
   std::vector<Real::Identifier> InIds;
   HostVec InDir;
   std::vector<std::vector<Real::Identifier>> OutIds;
#endif
};

// Relative max-norm difference of AD and reference tangents over owned
// entries in active layers: max|AD - Ref| / max|AD|, reduced over all tasks.
template <class V>
PassiveReal relDiff(const V &A, const HostVec &AD, const HostVec &Ref,
                    const ActiveRange &R, PassiveReal &MaxAD) {
   PassiveReal LocMaxAD = 0, LocMaxErr = 0;
   for (size_t I = 0; I < AD.size(); ++I) {
      I4 IHoriz, K, Var;
      splitIndex(A, I, IHoriz, K, Var);
      if (!R.contains(IHoriz, K))
         continue;
      if (!std::isfinite(AD[I]) || !std::isfinite(Ref[I])) {
         if (std::isfinite(LocMaxErr)) {
            int Rank = 0;
            MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
            printf("DerivativeTest: rank %d non-finite at (%d, k=%d, var %d) "
                   "layers [%d, %d]: AD %g Ref %g\n",
                   Rank, IHoriz, K, Var, R.MinLayer(IHoriz), R.MaxLayer(IHoriz),
                   AD[I], Ref[I]);
         }
         LocMaxErr = INFINITY;
         continue;
      }
      LocMaxAD  = std::max(LocMaxAD, std::abs(AD[I]));
      LocMaxErr = std::max(LocMaxErr, std::abs(AD[I] - Ref[I]));
   }
   MaxAD                 = globalMax(LocMaxAD);
   const PassiveReal Err = globalMax(LocMaxErr);
   return MaxAD > 0 ? Err / MaxAD : Err;
}

//------------------------------------------------------------------------------
// Model setup (as in TendenciesTest)

int initState() {
   int Err = 0;

   TestSetup Setup;
   auto *Mesh   = HorzMesh::getDefault();
   auto *VCoord = VertCoord::getDefault();
   auto *State  = OceanState::getDefault();

   Array2DReal PseudoThickCell = State->getPseudoThickness(0);
   Array2DReal NormalVelEdge   = State->getNormalVelocity(0);
   Array3DReal TracersCell     = Tracers::getAll(0);

   // Inactive entries are zero, not NaN: the high-order advection stencil
   // reads inactive cells and multiplies them by a zero mask (NaN * 0 = NaN).
   deepCopy(PseudoThickCell, 0.0_Real);
   deepCopy(NormalVelEdge, 0.0_Real);
   deepCopy(TracersCell, 0.0_Real);

   Err += setScalar(
       KOKKOS_LAMBDA(Real X, Real Y) { return Setup.pseudoThickness(X, Y); },
       PseudoThickCell, Geom, Mesh, OnCell, VCoord->MinLayerCell,
       VCoord->MaxLayerCell, ExchangeHalos::Yes, SetBoundary::Yes);

   deepCopy(VCoord->SurfacePressure, 0.0_Real);
   VCoord->computePressure(PseudoThickCell, VCoord->SurfacePressure);

   Err += setScalar(
       KOKKOS_LAMBDA(Real X, Real Y) { return Setup.tracer(X, Y); },
       TracersCell, Geom, Mesh, OnCell, VCoord->MinLayerCell,
       VCoord->MaxLayerCell, ExchangeHalos::Yes, SetBoundary::Yes);

   // Ocean-like temperature and salinity for the TEOS-10 equation of state,
   // with vertical structure so that vertical advection is exercised (a
   // vertically uniform tracer has zero vertical flux divergence)
   I4 TempIdx = -1, SaltIdx = -1;
   Tracers::getIndex(TempIdx, "Temperature");
   Tracers::getIndex(SaltIdx, "Salinity");
   auto TracersH = createHostMirrorCopy(TracersCell);
   for (I4 ICell = 0; ICell < Mesh->NCellsAll; ++ICell) {
      for (I4 K = 0; K < static_cast<I4>(TracersH.extent(2)); ++K) {
         if (TempIdx >= 0)
            TracersH(TempIdx, ICell, K) += 8.0 + 4.0 * std::exp(-K / 15.0);
         if (SaltIdx >= 0)
            TracersH(SaltIdx, ICell, K) += 33.0 + 0.02 * K;
      }
   }
   deepCopy(TracersCell, TracersH);

   Err += setVectorEdge(
       KOKKOS_LAMBDA(Real(&VecField)[2], Real Lon, Real Lat) {
          VecField[0] = Setup.velocityX(Lon, Lat);
          VecField[1] = Setup.velocityY(Lon, Lat);
       },
       NormalVelEdge, EdgeComponent::Normal, Geom, Mesh,
       VCoord->MinLayerEdgeTop, VCoord->MaxLayerEdgeBot, ExchangeHalos::Yes,
       CartProjection::No, SetBoundary::Yes);

   // No flow through bathymetry steps: zero the velocity on edge layers where
   // only one of the two cells is active, as the model does. Otherwise terms
   // that read neighbouring edges at those layers (e.g. PV advection) multiply
   // a nonzero velocity by unset (fill-valued) auxiliary variables.
   OMEGA_SCOPE(MinLayerEdgeTop, VCoord->MinLayerEdgeTop);
   OMEGA_SCOPE(MaxLayerEdgeBot, VCoord->MaxLayerEdgeBot);
   OMEGA_SCOPE(MinLayerEdgeBot, VCoord->MinLayerEdgeBot);
   OMEGA_SCOPE(MaxLayerEdgeTop, VCoord->MaxLayerEdgeTop);
   parallelFor(
       {Mesh->NEdgesAll}, KOKKOS_LAMBDA(int IEdge) {
          for (int K = MinLayerEdgeTop(IEdge); K <= MaxLayerEdgeBot(IEdge);
               ++K) {
             if (K < MinLayerEdgeBot(IEdge) || K > MaxLayerEdgeTop(IEdge))
                NormalVelEdge(IEdge, K) = 0.0_Real;
          }
       });

   return Err;
}

int initDerivativeTest(const std::string &MeshFile) {
   int Err = 0;

   MachEnv::init(MPI_COMM_WORLD);
   MachEnv *DefEnv  = MachEnv::getDefault();
   MPI_Comm DefComm = DefEnv->getComm();

   initLogging(DefEnv);

   Config("Omega");
   Config::readAll("omega.yml");

   Config *OmegaConfig = Config::getOmegaConfig();
   Config TendConfig("Tendencies");
   OmegaConfig->get(TendConfig);
   // Frazil derivatives are cut (GSW takes plain double, AD-PASSIVE)
   TendConfig.set("FrazilTendencyEnable", false);

   // FCT flux limiters (min/max, clamps) are only piecewise smooth, so FD and
   // AD legitimately differ where a limiter switches; test the unlimited
   // high-order advection schemes.
   Config AdvectConfig("Advection");
   OmegaConfig->get(AdvectConfig);
   AdvectConfig.set("VerticalTracerFluxLimiterEnable", false);
   AdvectConfig.set("HorzTracerFluxLimiterEnable", false);

   // The FiniteVolume pressure gradient is not differentiable in the state:
   // its piecewise-linear T/S reconstruction jumps at layer interfaces and
   // the quadrature points are assigned to layers by pressure, so a point
   // that crosses an interface makes the result jump (and where two columns'
   // floor pressures coincide the floor anchor has a kink). Central
   // differences are then not a valid reference; test the Centered scheme.
   Config PGradConfig("PressureGrad");
   OmegaConfig->get(PGradConfig);
   PGradConfig.set("PressureGradType", std::string("Centered"));

   // The test state is not a physical ocean; report rather than abort on
   // NaN/out-of-range values after a step (the AD/FD comparison checks them)
   Config StateConfig("State");
   OmegaConfig->get(StateConfig);
   Config ValidationConfig("Validation");
   StateConfig.get(ValidationConfig);
   ValidationConfig.set("AbortOnNan", false);
   ValidationConfig.set("AbortOnOOB", false);

   Config TimeIntConfig("TimeIntegration");
   OmegaConfig->get(TimeIntConfig);
   TimeIntConfig.set("TimeStepper", std::string("RungeKutta4"));

   TimeStepper::init1();
   Clock *ModelClock = TimeStepper::getDefault()->getClock();

   IO::init(DefComm);
   Decomp::init(MeshFile);

   Field::init(ModelClock);
   IOStream::init(ModelClock);

   Halo::init();

   HorzMesh::init(ModelClock);
   VertCoord::init();
   VertCoord::getDefault()->initSurfacePressure(Halo::getDefault());

   Tracers::init();
   Frazil::init();
   VertAdv::init();
   PressureGrad::init();
   Eos::init();
   Forcing::init();
   VertMix::init();

   if (OceanState::init() != 0) {
      Err++;
      LOG_ERROR("DerivativeTest: error initializing default state");
   }

   AuxiliaryState::init();
   Tendencies::init();
   TimeStepper::init2();

   return Err;
}

void finalizeDerivativeTest() {
   Tendencies::clear();
   Forcing::clear();
   Tracers::clear();
   Frazil::clear();
   PressureGrad::clear();
   KPPMix::destroyInstance();
   VertMix::destroyInstance();
   Eos::destroyInstance();
   AuxiliaryState::clear();
   OceanState::clear();
   VertAdv::clear();
   VertCoord::clear();
   HorzMesh::clear();
   Field::clear();
   Dimension::clear();
   TimeStepper::clear();
   Halo::clear();
   Decomp::clear();
   MachEnv::removeAll();
}

//------------------------------------------------------------------------------
// 1. Scalar math overloads

int testScalarMath() {
   int Err = 0;

   constexpr int NF     = 23;
   const PassiveReal X0 = 0.7;
   Array1DReal XV("ScalarMathX", 1);
   Array1DReal Y("ScalarMathY", NF);

   Directional D;
   D.input(XV, HostVec{X0}, HostVec{1.0});
   parallelFor(
       {1}, KOKKOS_LAMBDA(int) {
          Real X = XV(0);
          Y(0)   = Kokkos::sqrt(X);
          Y(1)   = Kokkos::exp(X);
          Y(2)   = Kokkos::log(X);
          Y(3)   = Kokkos::log10(X);
          Y(4)   = Kokkos::sin(X);
          Y(5)   = Kokkos::cos(X);
          Y(6)   = Kokkos::tanh(X);
          Y(7)   = Kokkos::erf(X);
          Y(8)   = Kokkos::pow(X, Real(2.5));
          Y(9)   = Kokkos::pow(Real(2.5), X);
          Y(10)  = Kokkos::max(X, Real(0.5_Real));
          Y(11)  = Kokkos::max(X, Real(0.9_Real));
          Y(12)  = Kokkos::min(X, Real(0.9_Real));
          Y(13)  = Kokkos::abs(-X);
          Y(14)  = Kokkos::atan(X);
          Y(15)  = Kokkos::asin(X);
          Y(16)  = Kokkos::acos(X);
          Y(17)  = Kokkos::fmax(X, Real(0.5_Real));
          Y(18)  = Real(passive(X));
          Y(19)  = castTo<Real>(X * 2);
          Y(20)  = Real(castTo<R8>(X));
          Y(21)  = Kokkos::erfc(X);
          Y(22)  = X * X / (1 + X);
       });

   const PassiveReal X            = X0;
   const PassiveReal Pi           = 4.0 * std::atan(1.0);
   const PassiveReal Expected[NF] = {0.5 / std::sqrt(X),
                                     std::exp(X),
                                     1.0 / X,
                                     1.0 / (X * std::log(10.0)),
                                     std::cos(X),
                                     -std::sin(X),
                                     1.0 - std::tanh(X) * std::tanh(X),
                                     2.0 / std::sqrt(Pi) * std::exp(-X * X),
                                     2.5 * std::pow(X, 1.5),
                                     std::pow(2.5, X) * std::log(2.5),
                                     1.0,
                                     0.0,
                                     1.0,
                                     1.0,
                                     1.0 / (1.0 + X * X),
                                     1.0 / std::sqrt(1.0 - X * X),
                                     -1.0 / std::sqrt(1.0 - X * X),
                                     1.0,
                                     0.0,
                                     2.0,
                                     0.0,
                                     -2.0 / std::sqrt(Pi) * std::exp(-X * X),
                                     (2.0 * X * (1.0 + X) - X * X) /
                                         ((1.0 + X) * (1.0 + X))};
   const char *Names[NF]          = {
       "sqrt",       "exp",       "log",       "log10",    "sin",
       "cos",        "tanh",      "erf",       "pow(x,c)", "pow(c,x)",
       "max(x,lo)",  "max(x,hi)", "min(x,hi)", "abs(-x)",  "atan",
       "asin",       "acos",      "fmax",      "passive",  "castTo<Real>",
       "castTo<R8>", "erfc",      "x*x/(1+x)"};

   const size_t IY = D.output(Y);
   Err += D.finish("scalar math");
   Err += D.checkAdjoint({HostVec(Expected, Expected + NF)}, 1e-13 * TolScale);
   const HostVec &Grad = D.tangent(IY);
   for (int I = 0; I < NF; ++I) {
      const PassiveReal Tol =
          1e-14 * TolScale * std::max<PassiveReal>(1, std::abs(Expected[I]));
      if (CheckTangents && std::abs(Grad[I] - Expected[I]) > Tol) {
         Err++;
         LOG_ERROR("DerivativeTest: scalar {} tangent {} expected {} FAIL",
                   Names[I], Grad[I], Expected[I]);
      }
   }
   if (Err == 0 && CheckTangents)
      LOG_INFO("DerivativeTest: scalar math tangents ({} functions) PASS", NF);
   return Err;
}

//------------------------------------------------------------------------------
// 2. Halo exchange carries tangents

int testHaloTangents() {
   int Err = 0;

   auto *Mesh       = HorzMesh::getDefault();
   auto *DefDecomp  = Decomp::getDefault();
   auto *DefHalo    = Halo::getDefault();
   constexpr I4 NK  = 4;
   const I4 NOwned  = Mesh->NCellsOwned;
   const I4 NAll    = Mesh->NCellsAll;
   const auto CellH = DefDecomp->CellIDH;

   Array2DReal A("HaloTangentTest", Mesh->NCellsSize, NK);
   HostVec Val(A.span()), Dir(A.span());
   for (I4 ICell = 0; ICell < Mesh->NCellsSize; ++ICell) {
      for (I4 K = 0; K < NK; ++K) {
         const bool Owned    = ICell < NOwned;
         Val[ICell * NK + K] = Owned ? CellH(ICell) : -1.0;
         Dir[ICell * NK + K] = Owned ? 0.5 * CellH(ICell) + K : -1.0;
      }
   }
   Directional D;
   D.input(A, Val, Dir);

   DefHalo->exchangeFullArrayHalo(A, OnCell);

   const size_t IA = D.output(A);
   Err += D.finish("halo exchange");
   HostVec Ref = Dir;
   for (I4 ICell = NOwned; ICell < NAll; ++ICell)
      for (I4 K = 0; K < NK; ++K)
         Ref[ICell * NK + K] = 0.5 * CellH(ICell) + K;
   Err += D.checkAdjoint({Ref}, 1e-14 * TolScale);
   const HostVec AVal   = getFlat(A);
   const HostVec &AGrad = D.tangent(IA);
   I4 LocNBad           = 0;
   I4 LocNHalo          = 0;
   for (I4 ICell = NOwned; ICell < NAll; ++ICell) {
      for (I4 K = 0; K < NK; ++K) {
         ++LocNHalo;
         if (AVal[ICell * NK + K] != CellH(ICell) ||
             (CheckTangents && AGrad[ICell * NK + K] != 0.5 * CellH(ICell) + K))
            ++LocNBad;
      }
   }
   I4 NBad = 0, NHalo = 0;
   MPI_Allreduce(&LocNBad, &NBad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
   MPI_Allreduce(&LocNHalo, &NHalo, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

   if (NBad > 0 || NHalo == 0 || Err > 0) {
      Err++;
      LOG_ERROR("DerivativeTest: halo values/derivatives wrong in {} of {} "
                "entries FAIL",
                NBad, NHalo);
   } else {
      LOG_INFO("DerivativeTest: halo exchange derivatives ({} halo entries) "
               "PASS",
               NHalo);
   }
   return Err;
}

//------------------------------------------------------------------------------
// 3. globalSum carries tangents

int testGlobalSumTangents() {
   int Err = 0;

   auto *Mesh       = HorzMesh::getDefault();
   const auto CellH = Decomp::getDefault()->CellIDH;
   const I4 NOwned  = Mesh->NCellsOwned;
   MPI_Comm Comm    = MachEnv::getDefault()->getComm();

   // Array sum: value 1 and tangent = global cell ID on every owned cell
   Array1DReal B("GlobalSumTangentTest", NOwned);
   HostVec Ones(NOwned, 1.0), IDs(NOwned);
   I8 LocIDSum = 0;
   for (I4 ICell = 0; ICell < NOwned; ++ICell) {
      IDs[ICell] = CellH(ICell);
      LocIDSum += CellH(ICell);
   }
   Directional D;
   D.input(B, Ones, IDs);

   I8 IDSum = 0, NCells = 0, LocNCells = NOwned;
   MPI_Allreduce(&LocIDSum, &IDSum, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
   MPI_Allreduce(&LocNCells, &NCells, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

   Real Sum = globalSum(B, Comm);

   // Scalar sum: tangent = rank + 1
   int Rank = 0, NRanks = 1;
   MPI_Comm_rank(Comm, &Rank);
   MPI_Comm_size(Comm, &NRanks);
   Real S = 2.0;
   D.input(S, Rank + 1);
   Real SSum = globalSum(S, Comm);

   const size_t ISum = D.output(Sum), ISSum = D.output(SSum);
   Err += D.finish("globalSum");
   Err += D.checkAdjoint({HostVec{static_cast<PassiveReal>(IDSum)},
                          HostVec{PassiveReal(0.5 * NRanks * (NRanks + 1))}},
                         1e-14 * TolScale);
   const PassiveReal SumGrad  = D.tangent(ISum)[0];
   const PassiveReal SSumGrad = D.tangent(ISSum)[0];
   if (Sum.getValue() != static_cast<PassiveReal>(NCells) ||
       (CheckTangents && SumGrad != static_cast<PassiveReal>(IDSum))) {
      Err++;
      LOG_ERROR("DerivativeTest: globalSum array value {} tangent {}, "
                "expected {} {} FAIL",
                Sum.getValue(), SumGrad, NCells, IDSum);
   }
   if (SSum.getValue() != 2.0 * NRanks ||
       (CheckTangents && SSumGrad != 0.5 * NRanks * (NRanks + 1))) {
      Err++;
      LOG_ERROR("DerivativeTest: globalSum scalar value {} tangent {} FAIL",
                SSum.getValue(), SSumGrad);
   }

   if (Err == 0)
      LOG_INFO("DerivativeTest: globalSum derivatives (array, scalar) PASS");
   return Err;
}

//------------------------------------------------------------------------------
// 3b. Broadcast carries tangents (scalar and vector)

int testBroadcastTangents() {
   int Err = 0;

   MPI_Comm Comm = MachEnv::getDefault()->getComm();
   int Rank = 0, NRanks = 1;
   MPI_Comm_rank(Comm, &Rank);
   MPI_Comm_size(Comm, &NRanks);
   const int Root = NRanks - 1; // not the master task, to test RankBcast

   // Root holds (value 3, tangent 7); the others hold (-1, -1)
   Directional D;
   Real S = (Rank == Root) ? 3.0 : -1.0;
   D.input(S, (Rank == Root) ? 7.0 : -1.0);
   Broadcast(S, Root);

   // Vector: root holds value I, tangent 10 + I
   const int N = 5;
   std::vector<Real> V(N);
   for (int I = 0; I < N; ++I) {
      V[I] = (Rank == Root) ? Real(I) : Real(-1.0);
      D.input(V[I], (Rank == Root) ? 10.0 + I : -1.0);
   }
   Broadcast(V, Root);

   const size_t IS = D.output(S);
   std::vector<size_t> IV(N);
   for (int I = 0; I < N; ++I)
      IV[I] = D.output(V[I]);
   int DotErr = D.finish("Broadcast");
   std::vector<HostVec> Ref{HostVec{7.0}};
   for (int I = 0; I < N; ++I)
      Ref.push_back(HostVec{PassiveReal(10.0 + I)});
   DotErr += D.checkAdjoint(Ref, 1e-14 * TolScale);

   if (S.getValue() != 3.0 || (CheckTangents && D.tangent(IS)[0] != 7.0)) {
      Err++;
      printf("%d: DerivativeTest: Broadcast scalar got value %g tangent %g, "
             "expected 3 7 FAIL\n",
             Rank, (double)S.getValue(), (double)D.tangent(IS)[0]);
   }
   for (int I = 0; I < N; ++I) {
      if (V[I].getValue() != I ||
          (CheckTangents && D.tangent(IV[I])[0] != 10.0 + I)) {
         Err++;
         printf("%d: DerivativeTest: Broadcast vector [%d] got value %g "
                "tangent %g FAIL\n",
                Rank, I, (double)V[I].getValue(), (double)D.tangent(IV[I])[0]);
         break;
      }
   }

   int ErrAll = 0;
   MPI_Allreduce(&Err, &ErrAll, 1, MPI_INT, MPI_SUM, Comm);
   ErrAll += DotErr;
   if (ErrAll == 0) {
      LOG_INFO("DerivativeTest: Broadcast derivatives (scalar, vector) PASS");
   } else {
      LOG_ERROR("DerivativeTest: Broadcast tangents FAIL on {} checks", ErrAll);
   }
   return ErrAll;
}

//------------------------------------------------------------------------------
// Helpers for the tendency tests

struct StateArrays {
   Array2DReal H, U;
   Array3DReal Tr;
};

StateArrays getState() {
   const auto *State = OceanState::getDefault();
   return {State->getPseudoThickness(0), State->getNormalVelocity(0),
           Tracers::getAll(0)};
}

// Compute all tendencies; return their values
void computeTendencies(HostVec &HTend, HostVec &UTend, HostVec &TrTend) {
   auto *Tend           = Tendencies::getDefault();
   const auto *State    = OceanState::getDefault();
   const auto *AuxState = AuxiliaryState::getDefault();
   Array3DReal TrArray  = Tracers::getAll(0);
   TimeInstant Time;
   TimeInterval Interval(1., TimeUnits::Seconds);

   deepCopy(Tend->PseudoThicknessTend, 0.0_Real);
   deepCopy(Tend->NormalVelocityTend, 0.0_Real);
   deepCopy(Tend->TracerTend, 0.0_Real);

   Tend->computeAllTendencies(State, AuxState, TrArray, 0, 0, 0, Time,
                              Interval);

   HTend  = getFlat(Tend->PseudoThicknessTend);
   UTend  = getFlat(Tend->NormalVelocityTend);
   TrTend = getFlat(Tend->TracerTend);
}

// Direction d = x * w(global index, layer, variable); zero where x is not
// finite (inactive layers). Multiplicative, so no state value changes sign.
template <class V>
HostVec makeDirection(const V &A, const HostVec &X, const HostArray1DI4 &IDs,
                      I4 VarOffset) {
   HostVec D(X.size(), 0.0);
   for (size_t I = 0; I < X.size(); ++I) {
      I4 IHoriz, K, Var;
      splitIndex(A, I, IHoriz, K, Var);
      if (std::isfinite(X[I]) && IHoriz < static_cast<I4>(IDs.extent(0)))
         D[I] = X[I] * weight(IDs(IHoriz), K, Var + VarOffset);
   }
   return D;
}

HostVec axpy(const HostVec &X, PassiveReal A, const HostVec &D) {
   HostVec Y(X.size());
   for (size_t I = 0; I < X.size(); ++I)
      Y[I] = X[I] + A * D[I];
   return Y;
}

//------------------------------------------------------------------------------
// 4. Drag coefficient: tendency is linear in Coeff

int testBottomDragCoeff() {
   int Err = 0;

   auto *Tend           = Tendencies::getDefault();
   auto *Mesh           = HorzMesh::getDefault();
   const bool OrigDrag  = Tend->ExplicitBottomDrag.Enabled;
   const Real OrigCoeff = Tend->ExplicitBottomDrag.Coeff;
   const PassiveReal C  = 1.0e-3;

   Tend->ExplicitBottomDrag.Enabled = true;
   HostVec H0, U0, T0, HC, UC, TC;

   // T(0)
   Tend->ExplicitBottomDrag.Coeff = Real(0.0);
   computeTendencies(H0, U0, T0);

   // T(C) and dT/dC by AD
   Directional D;
   Real Coeff = C;
   D.input(Coeff, 1.0);
   Tend->ExplicitBottomDrag.Coeff = Coeff;
   computeTendencies(HC, UC, TC);
   const ActiveRange ER = edgeRange();
   const size_t IU      = D.output(Tend->NormalVelocityTend, &ER);
   Err += D.finish("drag coefficient");
   const HostVec &UG = D.tangent(IU);

   HostVec Ref(UC.size());
   for (size_t I = 0; I < UC.size(); ++I)
      Ref[I] = (UC[I] - U0[I]) / C;
   Err += D.checkAdjoint({Ref}, 1e-9 * TolScale);

   PassiveReal MaxAD = 0;
   const PassiveReal Rel =
       relDiff(Tend->NormalVelocityTend, UG, Ref, edgeRange(), MaxAD);
   const PassiveReal Tol = 1e-8 * TolScale;
   if (CheckTangents && (!(Rel <= Tol) || MaxAD == 0)) {
      Err++;
      LOG_ERROR("DerivativeTest: d(NormalVelTend)/dCoeff rel diff {} "
                "(max tangent {}) FAIL",
                Rel, MaxAD);
   } else if (CheckTangents) {
      LOG_INFO("DerivativeTest: d(NormalVelTend)/dCoeff vs linearity: rel "
               "diff {:.3e}, max tangent {:.3e} PASS",
               Rel, MaxAD);
   }

   Tend->ExplicitBottomDrag.Enabled = OrigDrag;
   Tend->ExplicitBottomDrag.Coeff   = OrigCoeff;
   clearSeed(Tend->ExplicitBottomDrag.Coeff);
   return Err;
}

//------------------------------------------------------------------------------
// 5. Directional derivative of all tendencies vs central finite differences

int testTendencyDirectionalDerivative() {
   int Err = 0;
   if (SinglePrecision) {
      LOG_INFO("DerivativeTest: tendency directional derivative skipped in "
               "single precision (finite differences)");
      return 0;
   }

   auto *Tend       = Tendencies::getDefault();
   auto *Mesh       = HorzMesh::getDefault();
   auto *DefDecomp  = Decomp::getDefault();
   StateArrays S    = getState();
   const auto CellH = DefDecomp->CellIDH;
   const auto EdgeH = DefDecomp->EdgeIDH;

   // KPP non-local flux reads vertical-mixing outputs not computed here
   const bool OrigKPPNonLocal          = Tend->KPPNonLocalTracerFlux.Enabled;
   Tend->KPPNonLocalTracerFlux.Enabled = false;

   // Remove the hard-wired drag-coefficient seed
   const Real OrigCoeff = Tend->ExplicitBottomDrag.Coeff;
   clearSeed(Tend->ExplicitBottomDrag.Coeff);

   const HostVec H0  = getFlat(S.H);
   const HostVec U0  = getFlat(S.U);
   const HostVec Tr0 = getFlat(S.Tr);
   const HostVec DH  = makeDirection(S.H, H0, CellH, 0);
   const HostVec DU  = makeDirection(S.U, U0, EdgeH, 1);
   const HostVec DTr = makeDirection(S.Tr, Tr0, CellH, 2);

   // AD: seed the direction
   Directional D;
   D.input(S.H, H0, DH);
   D.input(S.U, U0, DU);
   D.input(S.Tr, Tr0, DTr);
   HostVec HV, UV, TrV;
   computeTendencies(HV, UV, TrV);
   const ActiveRange CR = cellRange(), ER = edgeRange();
   const size_t IH  = D.output(Tend->PseudoThicknessTend, &CR);
   const size_t IU  = D.output(Tend->NormalVelocityTend, &ER);
   const size_t ITr = D.output(Tend->TracerTend, &CR);
   Err += D.finish("computeAllTendencies");
   const HostVec HAD = D.tangent(IH), UAD = D.tangent(IU),
                 TrAD = D.tangent(ITr);

   // Central FD for two step sizes
   const PassiveReal Tol    = 1e-6;
   const PassiveReal Eps[2] = {1e-6, 1e-5};
   PassiveReal BestRel[3]   = {INFINITY, INFINITY, INFINITY};
   PassiveReal MaxAD[3]     = {0, 0, 0};
   const char *Names[3]     = {"PseudoThicknessTend", "NormalVelocityTend",
                               "TracerTend"};
   for (PassiveReal E : Eps) {
      HostVec HP, UP, TrP, HM, UM, TrM;
      setFlat(S.H, axpy(H0, E, DH));
      setFlat(S.U, axpy(U0, E, DU));
      setFlat(S.Tr, axpy(Tr0, E, DTr));
      computeTendencies(HP, UP, TrP);
      setFlat(S.H, axpy(H0, -E, DH));
      setFlat(S.U, axpy(U0, -E, DU));
      setFlat(S.Tr, axpy(Tr0, -E, DTr));
      computeTendencies(HM, UM, TrM);

      HostVec HFD = axpy(HP, -1.0, HM), UFD = axpy(UP, -1.0, UM),
              TrFD = axpy(TrP, -1.0, TrM);
      for (auto *V : {&HFD, &UFD, &TrFD})
         for (auto &X : *V)
            X /= 2 * E;
      // Reverse mode: adjoint against the FD tangents (larger step)
      if (E == Eps[1])
         Err += D.checkAdjoint({HFD, UFD, TrFD}, 1e-6);

      const PassiveReal Rel[3] = {
          relDiff(Tend->PseudoThicknessTend, HAD, HFD, cellRange(), MaxAD[0]),
          relDiff(Tend->NormalVelocityTend, UAD, UFD, edgeRange(), MaxAD[1]),
          relDiff(Tend->TracerTend, TrAD, TrFD, cellRange(), MaxAD[2])};
      for (int I = 0; I < 3 && CheckTangents; ++I) {
         LOG_INFO("DerivativeTest: {} eps {:.0e}: max|AD-FD|/max|AD| = "
                  "{:.3e} (max|AD| {:.3e})",
                  Names[I], E, Rel[I], MaxAD[I]);
         BestRel[I] = std::min(BestRel[I], Rel[I]);
      }
   }

   for (int I = 0; I < 3 && CheckTangents; ++I) {
      if (!(BestRel[I] <= Tol) || MaxAD[I] == 0) {
         Err++;
         LOG_ERROR("DerivativeTest: {} directional derivative rel diff {} "
                   "FAIL",
                   Names[I], BestRel[I]);
      } else {
         LOG_INFO("DerivativeTest: {} directional derivative rel diff "
                  "{:.3e} PASS",
                  Names[I], BestRel[I]);
      }
   }

   // Restore the unperturbed state (no tangents) and settings
   setFlat(S.H, H0);
   setFlat(S.U, U0);
   setFlat(S.Tr, Tr0);
   Tend->KPPNonLocalTracerFlux.Enabled = OrigKPPNonLocal;
   Tend->ExplicitBottomDrag.Coeff      = OrigCoeff;
   return Err;
}

//------------------------------------------------------------------------------
// 6. Directional derivative of one RK4 time step vs central finite
//    differences, without (6a) and with (6b) the implicit vertical-mixing
//    solve. 6b uses only the background (constant) mixing coefficients: the
//    convective, shear and KPP coefficients switch on thresholds (only
//    piecewise smooth), so they are disabled.

// Set both time levels of the state to the given values so no stale entries
// (e.g. fill values in inactive layers) enter the step; with D, both levels
// are seeded with the directions DH, DU, DTr
void setStepState(const HostVec &H, const HostVec &U, const HostVec &Tr,
                  Directional *D = nullptr, const HostVec *DH = nullptr,
                  const HostVec *DU = nullptr, const HostVec *DTr = nullptr) {
   auto *State = OceanState::getDefault();
   for (int Level : {0, 1}) {
      if (D) {
         D->input(State->getPseudoThickness(Level), H, *DH);
         D->input(State->getNormalVelocity(Level), U, *DU);
         D->input(Tracers::getAll(Level), Tr, *DTr);
      } else {
         setFlat(State->getPseudoThickness(Level), H);
         setFlat(State->getNormalVelocity(Level), U);
         setFlat(Tracers::getAll(Level), Tr);
      }
   }
}

// Take one time step; return the new state's values. The step always starts
// from the same simulation time.
void stepOnce(HostVec &H, HostVec &U, HostVec &Tr) {
   auto *Stepper    = TimeStepper::getDefault();
   auto *State      = OceanState::getDefault();
   TimeInstant Time = Stepper->getClock()->getCurrentTime();
   // The state was just reset: recompute the auxiliary state (and its
   // tangents) that doStep expects from the end of the previous step
   Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
   Stepper->doStep(State, Time);
   H  = getFlat(State->getPseudoThickness(0));
   U  = getFlat(State->getNormalVelocity(0));
   Tr = getFlat(Tracers::getAll(0));
}

int testTimeStepDirectionalDerivative(bool ImplicitVertMix) {
   int Err = 0;
   if (SinglePrecision) {
      LOG_INFO("DerivativeTest: time-step directional derivative skipped in "
               "single precision (finite differences)");
      return 0;
   }

   auto *Tend       = Tendencies::getDefault();
   auto *VMix       = VertMix::getInstance();
   auto *KPP        = KPPMix::getInstance();
   auto *DefDecomp  = Decomp::getDefault();
   const auto CellH = DefDecomp->CellIDH;
   const auto EdgeH = DefDecomp->EdgeIDH;
   const std::string Label =
       ImplicitVertMix ? "RK4 step + implicit VertMix" : "RK4 step";

   // Save the settings changed here
   const bool OrigKPPNonLocal = Tend->KPPNonLocalTracerFlux.Enabled;
   const bool OrigVelVM       = Tend->VelVertMixTendencyEnable;
   const bool OrigTrVM        = Tend->TracerVertMixTendencyEnable;
   const bool OrigVelVMSetup  = VMix->VelVertMixSetup.Enabled;
   const bool OrigTrVMSetup   = VMix->TracerVertMixSetup.Enabled;
   const bool OrigConv        = VMix->ComputeVertMixConv.Enabled;
   const bool OrigShear       = VMix->ComputeVertMixShear.Enabled;
   const bool OrigKPP         = KPP ? KPP->Enabled : false;
   const Real OrigCoeff       = Tend->ExplicitBottomDrag.Coeff;
   const Real OrigVMCoeff     = VMix->VelVertMixSetup.BottomDragCoeff;

   Tend->KPPNonLocalTracerFlux.Enabled = false;
   Tend->VelVertMixTendencyEnable      = ImplicitVertMix;
   Tend->TracerVertMixTendencyEnable   = ImplicitVertMix;
   VMix->VelVertMixSetup.Enabled       = ImplicitVertMix;
   VMix->TracerVertMixSetup.Enabled    = ImplicitVertMix;
   VMix->ComputeVertMixConv.Enabled    = false;
   VMix->ComputeVertMixShear.Enabled   = false;
   if (KPP)
      KPP->Enabled = false;
   // Remove the hard-wired drag-coefficient seed (explicit and implicit drag)
   clearSeed(Tend->ExplicitBottomDrag.Coeff);
   clearSeed(VMix->VelVertMixSetup.BottomDragCoeff);

   StateArrays S     = getState();
   const HostVec H0  = getFlat(S.H);
   const HostVec U0  = getFlat(S.U);
   const HostVec Tr0 = getFlat(S.Tr);
   const HostVec DH  = makeDirection(S.H, H0, CellH, 0);
   const HostVec DU  = makeDirection(S.U, U0, EdgeH, 1);
   const HostVec DTr = makeDirection(S.Tr, Tr0, CellH, 2);

   // 60 s step: the configured 10 min is unstable for this artificial state
   // (O(1) m/s velocities in 1-3 m layers)
   auto *Stepper               = TimeStepper::getDefault();
   const TimeInterval OrigStep = Stepper->getTimeStep();
   Stepper->changeTimeStep(TimeInterval(60.0, TimeUnits::Seconds));

   // AD: seed the direction
   auto *State = OceanState::getDefault();
   Directional D;
   setStepState(H0, U0, Tr0, &D, &DH, &DU, &DTr);
   HostVec HV, UV, TrV;
   stepOnce(HV, UV, TrV);
   const ActiveRange CR = cellRange(), ER = edgeRange();
   const size_t IH  = D.output(State->getPseudoThickness(0), &CR);
   const size_t IU  = D.output(State->getNormalVelocity(0), &ER);
   const size_t ITr = D.output(Tracers::getAll(0), &CR);
   Err += D.finish(Label);
   HostVec HAD = D.tangent(IH), UAD = D.tangent(IU), TrAD = D.tangent(ITr);
   // Compare the change made by the step, d(x_new - x_old), which is not
   // dominated by the identity part of the step
   HAD  = axpy(HAD, -1.0, DH);
   UAD  = axpy(UAD, -1.0, DU);
   TrAD = axpy(TrAD, -1.0, DTr);

   // Central FD for two step sizes
   const PassiveReal Tol    = 1e-6;
   const PassiveReal Eps[2] = {1e-6, 1e-5};
   PassiveReal BestRel[3]   = {INFINITY, INFINITY, INFINITY};
   PassiveReal MaxAD[3]     = {0, 0, 0};
   const char *Names[3]     = {"PseudoThickness", "NormalVelocity", "Tracers"};
   for (PassiveReal E : Eps) {
      HostVec HP, UP, TrP, HM, UM, TrM;
      setStepState(axpy(H0, E, DH), axpy(U0, E, DU), axpy(Tr0, E, DTr));
      stepOnce(HP, UP, TrP);
      setStepState(axpy(H0, -E, DH), axpy(U0, -E, DU), axpy(Tr0, -E, DTr));
      stepOnce(HM, UM, TrM);

      HostVec HFD = axpy(HP, -1.0, HM), UFD = axpy(UP, -1.0, UM),
              TrFD = axpy(TrP, -1.0, TrM);
      for (auto *V : {&HFD, &UFD, &TrFD})
         for (auto &X : *V)
            X /= 2 * E;
      // Reverse mode: adjoint against the FD tangents (larger step); only
      // the change made by the step is compared (Base = identity part)
      if (E == Eps[1]) {
         const std::vector<HostVec> Base{DH, DU, DTr};
         Err += D.checkAdjoint({HFD, UFD, TrFD}, 1e-6, &Base);
      }
      HFD  = axpy(HFD, -1.0, DH);
      UFD  = axpy(UFD, -1.0, DU);
      TrFD = axpy(TrFD, -1.0, DTr);

      const PassiveReal Rel[3] = {
          relDiff(S.H, HAD, HFD, cellRange(), MaxAD[0]),
          relDiff(S.U, UAD, UFD, edgeRange(), MaxAD[1]),
          relDiff(S.Tr, TrAD, TrFD, cellRange(), MaxAD[2])};
      for (int I = 0; I < 3 && CheckTangents; ++I) {
         LOG_INFO("DerivativeTest: {}: {} eps {:.0e}: max|AD-FD|/max|AD| = "
                  "{:.3e} (max|AD| {:.3e})",
                  Label, Names[I], E, Rel[I], MaxAD[I]);
         BestRel[I] = std::min(BestRel[I], Rel[I]);
      }
   }

   for (int I = 0; I < 3 && CheckTangents; ++I) {
      if (!(BestRel[I] <= Tol) || MaxAD[I] == 0) {
         Err++;
         LOG_ERROR("DerivativeTest: {}: {} directional derivative rel diff {} "
                   "FAIL",
                   Label, Names[I], BestRel[I]);
      } else {
         LOG_INFO("DerivativeTest: {}: {} directional derivative rel diff "
                  "{:.3e} PASS",
                  Label, Names[I], BestRel[I]);
      }
   }

   // Restore the unperturbed state (no tangents) and settings
   setStepState(H0, U0, Tr0);
   Stepper->changeTimeStep(OrigStep);
   Tend->KPPNonLocalTracerFlux.Enabled = OrigKPPNonLocal;
   Tend->VelVertMixTendencyEnable      = OrigVelVM;
   Tend->TracerVertMixTendencyEnable   = OrigTrVM;
   VMix->VelVertMixSetup.Enabled       = OrigVelVMSetup;
   VMix->TracerVertMixSetup.Enabled    = OrigTrVMSetup;
   VMix->ComputeVertMixConv.Enabled    = OrigConv;
   VMix->ComputeVertMixShear.Enabled   = OrigShear;
   if (KPP)
      KPP->Enabled = OrigKPP;
   Tend->ExplicitBottomDrag.Coeff        = OrigCoeff;
   VMix->VelVertMixSetup.BottomDragCoeff = OrigVMCoeff;
   return Err;
}

//------------------------------------------------------------------------------
// 7. Adjoint of NSteps RK4 steps (with the implicit vertical-mixing solve,
//    background coefficients) from the same seeds and weights as above.
//    Forward mode logs <J d, w> for the cross-build dot test. Reverse mode
//    computes <d, J^T w> twice: (a) one tape over all steps, (b) step by step
//    from stored states (record one step, evaluate, reset: the checkpointing
//    scheme for whole runs). (a) and (b) must agree; this also checks that
//    nothing but the state at level 0 and the clock carries from one step to
//    the next.

int testMultiStepAdjoint(int NSteps) {
   int Err = 0;

   auto *Tend              = Tendencies::getDefault();
   auto *VMix              = VertMix::getInstance();
   auto *KPP               = KPPMix::getInstance();
   auto *State             = OceanState::getDefault();
   auto *Stepper           = TimeStepper::getDefault();
   Clock *StepClock        = Stepper->getClock();
   auto *DefDecomp         = Decomp::getDefault();
   const std::string Label = std::to_string(NSteps) + " RK4 steps";

   // Same smooth configuration as test 6b
   const bool OrigKPPNonLocal          = Tend->KPPNonLocalTracerFlux.Enabled;
   const bool OrigVelVM                = Tend->VelVertMixTendencyEnable;
   const bool OrigTrVM                 = Tend->TracerVertMixTendencyEnable;
   const bool OrigVelVMSetup           = VMix->VelVertMixSetup.Enabled;
   const bool OrigTrVMSetup            = VMix->TracerVertMixSetup.Enabled;
   const bool OrigConv                 = VMix->ComputeVertMixConv.Enabled;
   const bool OrigShear                = VMix->ComputeVertMixShear.Enabled;
   const bool OrigKPP                  = KPP ? KPP->Enabled : false;
   const Real OrigCoeff                = Tend->ExplicitBottomDrag.Coeff;
   const Real OrigVMCoeff              = VMix->VelVertMixSetup.BottomDragCoeff;
   Tend->KPPNonLocalTracerFlux.Enabled = false;
   Tend->VelVertMixTendencyEnable      = true;
   Tend->TracerVertMixTendencyEnable   = true;
   VMix->VelVertMixSetup.Enabled       = true;
   VMix->TracerVertMixSetup.Enabled    = true;
   VMix->ComputeVertMixConv.Enabled    = false;
   VMix->ComputeVertMixShear.Enabled   = false;
   if (KPP)
      KPP->Enabled = false;
   clearSeed(Tend->ExplicitBottomDrag.Coeff);
   clearSeed(VMix->VelVertMixSetup.BottomDragCoeff);
   const TimeInterval OrigStep = Stepper->getTimeStep();
   Stepper->changeTimeStep(TimeInterval(60.0, TimeUnits::Seconds));

   StateArrays S        = getState();
   const HostVec H0     = getFlat(S.H);
   const HostVec U0     = getFlat(S.U);
   const HostVec Tr0    = getFlat(S.Tr);
   const HostVec DH     = makeDirection(S.H, H0, DefDecomp->CellIDH, 0);
   const HostVec DU     = makeDirection(S.U, U0, DefDecomp->EdgeIDH, 1);
   const HostVec DTr    = makeDirection(S.Tr, Tr0, DefDecomp->CellIDH, 2);
   const ActiveRange CR = cellRange(), ER = edgeRange();
   const TimeInstant T0 = StepClock->getCurrentTime();

   auto levelArrays = [&](int Level) {
      return StateArrays{State->getPseudoThickness(Level),
                         State->getNormalVelocity(Level),
                         Tracers::getAll(Level)};
   };

   // (a) one tape (forward mode: one tangent run) over all steps
   StepClock->setCurrentTime(T0);
   Directional D;
   setStepState(H0, U0, Tr0, &D, &DH, &DU, &DTr);
   Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
   for (int N = 0; N < NSteps; ++N) {
      TimeInstant Time = StepClock->getCurrentTime();
      Stepper->doStep(State, Time);
   }
   {
      StateArrays L = levelArrays(0);
      D.output(L.H, &CR);
      D.output(L.U, &ER);
      D.output(L.Tr, &CR);
   }
   Err += D.finish(Label + " (one tape)");

#ifdef OMEGA_AD_REVERSE
   // (b) step by step from stored states. Forward sweep (passive): store
   // the state and time at the start of each step
   std::vector<std::array<HostVec, 3>> Saved(NSteps);
   std::vector<TimeInstant> Times(NSteps);
   StepClock->setCurrentTime(T0);
   setStepState(H0, U0, Tr0);
   Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
   for (int N = 0; N < NSteps; ++N) {
      StateArrays L    = levelArrays(0);
      Saved[N]         = {getFlat(L.H), getFlat(L.U), getFlat(L.Tr)};
      Times[N]         = StepClock->getCurrentTime();
      TimeInstant Time = Times[N];
      Stepper->doStep(State, Time);
   }

   // Reverse sweep. Lambda = adjoint of the state at level 0, starting from
   // the output weights of (a)
   auto &Tape = Real::getTape();
   std::array<HostVec, 3> Lambda;
   const ActiveRange *Ranges[3] = {&CR, &ER, &CR};
   {
      StateArrays L         = levelArrays(0);
      const size_t Sizes[3] = {L.H.span(), L.U.span(), L.Tr.span()};
      const int Ranks[3]    = {2, 2, 3};
      for (int K = 0; K < 3; ++K) {
         Lambda[K].assign(Sizes[K], 0.0);
         for (size_t I = 0; I < Sizes[K]; ++I) {
            I4 IHoriz, Lev, Var;
            if (Ranks[K] == 2)
               splitIndex(K == 0 ? L.H : L.U, I, IHoriz, Lev, Var);
            else
               splitIndex(L.Tr, I, IHoriz, Lev, Var);
            Lambda[K][I] = Directional::outputWeight(
                I, K, Ranges[K]->contains(IHoriz, Lev));
         }
      }
   }

   PassiveReal MaxLevel1Adj = 0;
   for (int N = NSteps - 1; N >= 0; --N) {
      StepClock->setCurrentTime(Times[N]);
      Tape.reset();
      Tape.setActive();
      // Register the stored state at both time levels as inputs
      std::array<std::array<std::vector<Real::Identifier>, 3>, 2> InIds;
      for (int Level : {0, 1}) {
         StateArrays L = levelArrays(Level);
         auto reg      = [&](const auto &A, int K) {
            auto Hm = createHostMirrorCopy(A);
            InIds[Level][K].resize(Hm.span());
            for (size_t I = 0; I < Hm.span(); ++I) {
               Hm.data()[I] = Saved[N][K][I];
               Tape.registerInput(Hm.data()[I]);
               InIds[Level][K][I] = Hm.data()[I].getIdentifier();
            }
            deepCopy(A, Hm);
         };
         reg(L.H, 0);
         reg(L.U, 1);
         reg(L.Tr, 2);
      }
      Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
      TimeInstant Time = Times[N];
      Stepper->doStep(State, Time);
      Tape.setPassive();

      // Seed the adjoint of the new state and evaluate
      Tape.clearAdjoints();
      {
         StateArrays L = levelArrays(0);
         auto seed     = [&](const auto &A, int K) {
            auto Hm = createHostMirrorCopy(A);
            for (size_t I = 0; I < Hm.span(); ++I) {
               const auto Id = Hm.data()[I].getIdentifier();
               if (Id != 0 && Lambda[K][I] != 0)
                  Tape.gradient(Id) += Lambda[K][I];
            }
         };
         seed(L.H, 0);
         seed(L.U, 1);
         seed(L.Tr, 2);
      }
      Tape.evaluate();
      for (int K = 0; K < 3; ++K) {
         for (size_t I = 0; I < Lambda[K].size(); ++I) {
            const PassiveReal A1 = Tape.gradient(InIds[1][K][I]);
            MaxLevel1Adj         = std::max(MaxLevel1Adj, std::abs(A1));
            Lambda[K][I]         = Tape.gradient(InIds[0][K][I]) + A1;
         }
      }
   }
   Tape.reset();

   PassiveReal Loc        = 0;
   const HostVec *Dirs[3] = {&DH, &DU, &DTr};
   for (int K = 0; K < 3; ++K)
      for (size_t I = 0; I < Lambda[K].size(); ++I)
         Loc += (*Dirs[K])[I] * Lambda[K][I];
   PassiveReal Ckpt = 0;
   MPI_Allreduce(&Loc, &Ckpt, 1, MPI_PASSIVE, MPI_SUM, MPI_COMM_WORLD);
   const PassiveReal MaxL1   = globalMax(MaxLevel1Adj);
   const PassiveReal OneTape = D.adjointDot();
   const PassiveReal Rel =
       std::abs(Ckpt - OneTape) /
       std::max(std::abs(OneTape), std::numeric_limits<PassiveReal>::min());
   LOG_INFO("DerivativeTest: {} (step by step): <d, J^T w> = {:.16e}; "
            "max |adjoint of level-1 inputs| {:.1e}",
            Label, Ckpt, MaxL1);
   if (!(Rel <= 1e-12 * TolScale)) {
      Err++;
      LOG_ERROR("DerivativeTest: {}: step-by-step adjoint {} vs one tape {}: "
                "rel diff {} FAIL",
                Label, Ckpt, OneTape, Rel);
   } else {
      LOG_INFO("DerivativeTest: {}: step-by-step vs one tape: rel diff "
               "{:.1e} PASS",
               Label, Rel);
   }
#endif

   // Restore the unperturbed state, clock and settings
   StepClock->setCurrentTime(T0);
   setStepState(H0, U0, Tr0);
   Stepper->changeTimeStep(OrigStep);
   Tend->KPPNonLocalTracerFlux.Enabled = OrigKPPNonLocal;
   Tend->VelVertMixTendencyEnable      = OrigVelVM;
   Tend->TracerVertMixTendencyEnable   = OrigTrVM;
   VMix->VelVertMixSetup.Enabled       = OrigVelVMSetup;
   VMix->TracerVertMixSetup.Enabled    = OrigTrVMSetup;
   VMix->ComputeVertMixConv.Enabled    = OrigConv;
   VMix->ComputeVertMixShear.Enabled   = OrigShear;
   if (KPP)
      KPP->Enabled = OrigKPP;
   Tend->ExplicitBottomDrag.Coeff        = OrigCoeff;
   VMix->VelVertMixSetup.BottomDragCoeff = OrigVMCoeff;
   return Err;
}

} // namespace

int main(int argc, char *argv[]) {
   int RetVal = 0;

   AMPI_Init(&argc, &argv);
   mpiTypes = new MpiTypes();
   Kokkos::initialize(argc, argv);
   Pacer::initialize(MPI_COMM_WORLD);
   Pacer::setPrefix("Omega:");
   {
      int Err = initDerivativeTest("OmegaMesh.nc");
      if (Err != 0)
         LOG_CRITICAL("DerivativeTest: Error initializing");
      Err += initState();

      Err += testScalarMath();
      Err += testHaloTangents();
      Err += testGlobalSumTangents();
      Err += testBroadcastTangents();
      Err += testBottomDragCoeff();
      Err += testTendencyDirectionalDerivative();
      Err += testTimeStepDirectionalDerivative(false);
      Err += testTimeStepDirectionalDerivative(true);
      Err += testMultiStepAdjoint(3);

      if (Err == 0)
         LOG_INFO("DerivativeTest: Successful completion");
      finalizeDerivativeTest();
      RetVal = Err;
   }
   Pacer::finalize();
   Kokkos::finalize();
   delete mpiTypes;
   AMPI_Finalize();

   if (RetVal >= 256)
      RetVal = 255;
   return RetVal;
}
