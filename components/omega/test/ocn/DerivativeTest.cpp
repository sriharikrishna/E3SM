//===-- Test driver for CoDiPack forward-mode derivatives --------*- C++ -*-===//
//
// Checks that derivatives (tangents) computed by the CoDiPack build of Omega
// are correct. Built only when CoDiPack is found (USE_CODIPACK), where
// Real = codi::RealForwardGen<PassiveReal, PassiveReal>.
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
// Note: Tendencies::readConfig seeds BottomDragCoeff with gradient 1 (the
// collaborator's hard-wired derivative seed); tests that seed the state set
// that gradient to 0 first.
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

#include <cmath>
#include <cstdlib>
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
      return -Kokkos::pow(Kokkos::sin(Lon), 2) * Kokkos::pow(Kokkos::cos(Lat), 3);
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

PassiveReal globalMax(PassiveReal X) {
   PassiveReal G = 0;
   MPI_Allreduce(&X, &G, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
   return G;
}

// Flattened host copy of the values (Grad = false) or tangents of a Real view
template <class V> HostVec getFlat(const V &A, bool Grad) {
   auto H = createHostMirrorCopy(A);
   HostVec Out(H.span());
   for (size_t I = 0; I < H.span(); ++I)
      Out[I] = Grad ? H.data()[I].getGradient() : H.data()[I].getValue();
   return Out;
}

// Set values and tangents (zero if Grad is null) of a Real view
template <class V>
void setFlat(const V &A, const HostVec &Val, const HostVec *Grad) {
   auto H = createHostMirrorCopy(A);
   for (size_t I = 0; I < H.span(); ++I) {
      H.data()[I].setValue(Val[I]);
      H.data()[I].setGradient(Grad ? (*Grad)[I] : 0.0);
   }
   deepCopy(A, H);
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
   Array1DReal Y("ScalarMathY", NF);

   parallelFor(
       {1}, KOKKOS_LAMBDA(int) {
          Real X = X0;
          X.setGradient(1.0);
          Y(0)  = Kokkos::sqrt(X);
          Y(1)  = Kokkos::exp(X);
          Y(2)  = Kokkos::log(X);
          Y(3)  = Kokkos::log10(X);
          Y(4)  = Kokkos::sin(X);
          Y(5)  = Kokkos::cos(X);
          Y(6)  = Kokkos::tanh(X);
          Y(7)  = Kokkos::erf(X);
          Y(8)  = Kokkos::pow(X, Real(2.5));
          Y(9)  = Kokkos::pow(Real(2.5), X);
          Y(10) = Kokkos::max(X, Real(0.5_Real));
          Y(11) = Kokkos::max(X, Real(0.9_Real));
          Y(12) = Kokkos::min(X, Real(0.9_Real));
          Y(13) = Kokkos::abs(-X);
          Y(14) = Kokkos::atan(X);
          Y(15) = Kokkos::asin(X);
          Y(16) = Kokkos::acos(X);
          Y(17) = Kokkos::fmax(X, Real(0.5_Real));
          Y(18) = Real(passive(X));
          Y(19) = castTo<Real>(X * 2);
          Y(20) = Real(castTo<R8>(X));
          Y(21) = Kokkos::erfc(X);
          Y(22) = X * X / (1 + X);
       });

   const PassiveReal X  = X0;
   const PassiveReal Pi = 4.0 * std::atan(1.0);
   const PassiveReal Expected[NF] = {
       0.5 / std::sqrt(X),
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
       (2.0 * X * (1.0 + X) - X * X) / ((1.0 + X) * (1.0 + X))};
   const char *Names[NF] = {"sqrt",     "exp",      "log",      "log10",
                            "sin",      "cos",      "tanh",     "erf",
                            "pow(x,c)", "pow(c,x)", "max(x,lo)", "max(x,hi)",
                            "min(x,hi)", "abs(-x)", "atan",     "asin",
                            "acos",     "fmax",     "passive",  "castTo<Real>",
                            "castTo<R8>", "erfc",   "x*x/(1+x)"};

   HostVec Grad = getFlat(Y, true);
   for (int I = 0; I < NF; ++I) {
      const PassiveReal Tol = 1e-14 * std::max(1.0, std::abs(Expected[I]));
      if (std::abs(Grad[I] - Expected[I]) > Tol) {
         Err++;
         LOG_ERROR("DerivativeTest: scalar {} tangent {} expected {} FAIL",
                   Names[I], Grad[I], Expected[I]);
      }
   }
   if (Err == 0)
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
   auto AH = createHostMirrorCopy(A);
   for (I4 ICell = 0; ICell < Mesh->NCellsSize; ++ICell) {
      for (I4 K = 0; K < NK; ++K) {
         const bool Owned = ICell < NOwned;
         AH(ICell, K).setValue(Owned ? CellH(ICell) : -1.0);
         AH(ICell, K).setGradient(Owned ? 0.5 * CellH(ICell) + K : -1.0);
      }
   }
   deepCopy(A, AH);

   DefHalo->exchangeFullArrayHalo(A, OnCell);

   AH          = createHostMirrorCopy(A);
   I4 LocNBad  = 0;
   I4 LocNHalo = 0;
   for (I4 ICell = NOwned; ICell < NAll; ++ICell) {
      for (I4 K = 0; K < NK; ++K) {
         ++LocNHalo;
         if (AH(ICell, K).getValue() != CellH(ICell) ||
             AH(ICell, K).getGradient() != 0.5 * CellH(ICell) + K)
            ++LocNBad;
      }
   }
   I4 NBad = 0, NHalo = 0;
   MPI_Allreduce(&LocNBad, &NBad, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
   MPI_Allreduce(&LocNHalo, &NHalo, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

   if (NBad > 0 || NHalo == 0) {
      Err++;
      LOG_ERROR("DerivativeTest: halo tangents wrong in {} of {} entries FAIL",
                NBad, NHalo);
   } else {
      LOG_INFO("DerivativeTest: halo exchange tangents ({} halo entries) PASS",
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
   auto BH = createHostMirrorCopy(B);
   I8 LocIDSum = 0;
   for (I4 ICell = 0; ICell < NOwned; ++ICell) {
      BH(ICell).setValue(1.0);
      BH(ICell).setGradient(CellH(ICell));
      LocIDSum += CellH(ICell);
   }
   deepCopy(B, BH);

   I8 IDSum = 0, NCells = 0, LocNCells = NOwned;
   MPI_Allreduce(&LocIDSum, &IDSum, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
   MPI_Allreduce(&LocNCells, &NCells, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);

   const Real Sum = globalSum(B, Comm);
   if (Sum.getValue() != static_cast<PassiveReal>(NCells) ||
       Sum.getGradient() != static_cast<PassiveReal>(IDSum)) {
      Err++;
      LOG_ERROR("DerivativeTest: globalSum array value {} tangent {}, "
                "expected {} {} FAIL",
                Sum.getValue(), Sum.getGradient(), NCells, IDSum);
   }

   // Scalar sum: tangent = rank + 1
   int Rank = 0, NRanks = 1;
   MPI_Comm_rank(Comm, &Rank);
   MPI_Comm_size(Comm, &NRanks);
   Real S = 2.0;
   S.setGradient(Rank + 1);
   const Real SSum = globalSum(S, Comm);
   if (SSum.getValue() != 2.0 * NRanks ||
       SSum.getGradient() != 0.5 * NRanks * (NRanks + 1)) {
      Err++;
      LOG_ERROR("DerivativeTest: globalSum scalar value {} tangent {} FAIL",
                SSum.getValue(), SSum.getGradient());
   }

   if (Err == 0)
      LOG_INFO("DerivativeTest: globalSum tangents (array, scalar) PASS");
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
   Real S = (Rank == Root) ? 3.0 : -1.0;
   S.setGradient((Rank == Root) ? 7.0 : -1.0);
   Broadcast(S, Root);
   if (S.getValue() != 3.0 || S.getGradient() != 7.0) {
      Err++;
      printf("%d: DerivativeTest: Broadcast scalar got value %g tangent %g, "
             "expected 3 7 FAIL\n",
             Rank, (double)S.getValue(), (double)S.getGradient());
   }

   // Vector: root holds value I, tangent 10 + I
   const int N = 5;
   std::vector<Real> V(N);
   for (int I = 0; I < N; ++I) {
      V[I] = (Rank == Root) ? Real(I) : Real(-1.0);
      V[I].setGradient((Rank == Root) ? 10.0 + I : -1.0);
   }
   Broadcast(V, Root);
   for (int I = 0; I < N; ++I) {
      if (V[I].getValue() != I || V[I].getGradient() != 10.0 + I) {
         Err++;
         printf("%d: DerivativeTest: Broadcast vector [%d] got value %g "
                "tangent %g FAIL\n",
                Rank, I, (double)V[I].getValue(), (double)V[I].getGradient());
         break;
      }
   }

   int ErrAll = 0;
   MPI_Allreduce(&Err, &ErrAll, 1, MPI_INT, MPI_SUM, Comm);
   if (ErrAll == 0) {
      LOG_INFO("DerivativeTest: Broadcast tangents (scalar, vector) PASS");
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

// Compute all tendencies; return values (Grad = false) or tangents
void computeTendencies(bool Grad, HostVec &HTend, HostVec &UTend,
                       HostVec &TrTend) {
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

   HTend  = getFlat(Tend->PseudoThicknessTend, Grad);
   UTend  = getFlat(Tend->NormalVelocityTend, Grad);
   TrTend = getFlat(Tend->TracerTend, Grad);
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
   HostVec H0, U0, T0, HC, UC, TC, HG, UG, TG;

   // T(0)
   Tend->ExplicitBottomDrag.Coeff = Real(0.0);
   computeTendencies(false, H0, U0, T0);

   // T(C) and dT/dC by AD
   Real Coeff = C;
   Coeff.setGradient(1.0);
   Tend->ExplicitBottomDrag.Coeff = Coeff;
   computeTendencies(false, HC, UC, TC);
   computeTendencies(true, HG, UG, TG);

   HostVec Ref(UC.size());
   for (size_t I = 0; I < UC.size(); ++I)
      Ref[I] = (UC[I] - U0[I]) / C;

   PassiveReal MaxAD = 0;
   const PassiveReal Rel =
       relDiff(Tend->NormalVelocityTend, UG, Ref, edgeRange(), MaxAD);
   const PassiveReal Tol = 1e-8;
   if (!(Rel <= Tol) || MaxAD == 0) {
      Err++;
      LOG_ERROR("DerivativeTest: d(NormalVelTend)/dCoeff rel diff {} "
                "(max tangent {}) FAIL",
                Rel, MaxAD);
   } else {
      LOG_INFO("DerivativeTest: d(NormalVelTend)/dCoeff vs linearity: rel "
               "diff {:.3e}, max tangent {:.3e} PASS",
               Rel, MaxAD);
   }

   Tend->ExplicitBottomDrag.Enabled = OrigDrag;
   Tend->ExplicitBottomDrag.Coeff   = OrigCoeff;
   return Err;
}

//------------------------------------------------------------------------------
// 5. Directional derivative of all tendencies vs central finite differences

int testTendencyDirectionalDerivative() {
   int Err = 0;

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
   Tend->ExplicitBottomDrag.Coeff.setGradient(0.0);

   const HostVec H0  = getFlat(S.H, false);
   const HostVec U0  = getFlat(S.U, false);
   const HostVec Tr0 = getFlat(S.Tr, false);
   const HostVec DH  = makeDirection(S.H, H0, CellH, 0);
   const HostVec DU  = makeDirection(S.U, U0, EdgeH, 1);
   const HostVec DTr = makeDirection(S.Tr, Tr0, CellH, 2);

   // AD: seed the direction as tangents
   setFlat(S.H, H0, &DH);
   setFlat(S.U, U0, &DU);
   setFlat(S.Tr, Tr0, &DTr);
   HostVec HAD, UAD, TrAD;
   computeTendencies(true, HAD, UAD, TrAD);

   // Central FD for two step sizes
   const PassiveReal Tol    = 1e-6;
   const PassiveReal Eps[2] = {1e-6, 1e-5};
   PassiveReal BestRel[3]   = {INFINITY, INFINITY, INFINITY};
   PassiveReal MaxAD[3]     = {0, 0, 0};
   const char *Names[3]     = {"PseudoThicknessTend", "NormalVelocityTend",
                               "TracerTend"};
   for (PassiveReal E : Eps) {
      HostVec HP, UP, TrP, HM, UM, TrM;
      setFlat(S.H, axpy(H0, E, DH), nullptr);
      setFlat(S.U, axpy(U0, E, DU), nullptr);
      setFlat(S.Tr, axpy(Tr0, E, DTr), nullptr);
      computeTendencies(false, HP, UP, TrP);
      setFlat(S.H, axpy(H0, -E, DH), nullptr);
      setFlat(S.U, axpy(U0, -E, DU), nullptr);
      setFlat(S.Tr, axpy(Tr0, -E, DTr), nullptr);
      computeTendencies(false, HM, UM, TrM);

      HostVec HFD = axpy(HP, -1.0, HM), UFD = axpy(UP, -1.0, UM),
              TrFD = axpy(TrP, -1.0, TrM);
      for (auto *V : {&HFD, &UFD, &TrFD})
         for (auto &X : *V)
            X /= 2 * E;

      const PassiveReal Rel[3] = {
          relDiff(Tend->PseudoThicknessTend, HAD, HFD, cellRange(), MaxAD[0]),
          relDiff(Tend->NormalVelocityTend, UAD, UFD, edgeRange(), MaxAD[1]),
          relDiff(Tend->TracerTend, TrAD, TrFD, cellRange(), MaxAD[2])};
      for (int I = 0; I < 3; ++I) {
         LOG_INFO("DerivativeTest: {} eps {:.0e}: max|AD-FD|/max|AD| = "
                  "{:.3e} (max|AD| {:.3e})",
                  Names[I], E, Rel[I], MaxAD[I]);
         BestRel[I] = std::min(BestRel[I], Rel[I]);
      }
   }

   for (int I = 0; I < 3; ++I) {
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
   setFlat(S.H, H0, nullptr);
   setFlat(S.U, U0, nullptr);
   setFlat(S.Tr, Tr0, nullptr);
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

// Set both time levels of the state to the given values (and tangents) so
// no stale entries (e.g. fill values in inactive layers) enter the step
void setStepState(const HostVec &H, const HostVec &U, const HostVec &Tr,
                  const HostVec *DH, const HostVec *DU, const HostVec *DTr) {
   auto *State = OceanState::getDefault();
   for (int Level : {0, 1}) {
      setFlat(State->getPseudoThickness(Level), H, DH);
      setFlat(State->getNormalVelocity(Level), U, DU);
      setFlat(Tracers::getAll(Level), Tr, DTr);
   }
}

// Take one time step; return the new state's values (Grad = false) or
// tangents. The step always starts from the same simulation time.
void stepOnce(bool Grad, HostVec &H, HostVec &U, HostVec &Tr) {
   auto *Stepper    = TimeStepper::getDefault();
   auto *State      = OceanState::getDefault();
   TimeInstant Time = Stepper->getClock()->getCurrentTime();
   // The state was just reset: recompute the auxiliary state (and its
   // tangents) that doStep expects from the end of the previous step
   Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
   Stepper->doStep(State, Time);
   H  = getFlat(State->getPseudoThickness(0), Grad);
   U  = getFlat(State->getNormalVelocity(0), Grad);
   Tr = getFlat(Tracers::getAll(0), Grad);
}

int testTimeStepDirectionalDerivative(bool ImplicitVertMix) {
   int Err = 0;

   auto *Tend      = Tendencies::getDefault();
   auto *VMix      = VertMix::getInstance();
   auto *KPP       = KPPMix::getInstance();
   auto *DefDecomp = Decomp::getDefault();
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
   Tend->ExplicitBottomDrag.Coeff.setGradient(0.0);
   VMix->VelVertMixSetup.BottomDragCoeff.setGradient(0.0);

   StateArrays S     = getState();
   const HostVec H0  = getFlat(S.H, false);
   const HostVec U0  = getFlat(S.U, false);
   const HostVec Tr0 = getFlat(S.Tr, false);
   const HostVec DH  = makeDirection(S.H, H0, CellH, 0);
   const HostVec DU  = makeDirection(S.U, U0, EdgeH, 1);
   const HostVec DTr = makeDirection(S.Tr, Tr0, CellH, 2);

   // 60 s step: the configured 10 min is unstable for this artificial state
   // (O(1) m/s velocities in 1-3 m layers)
   auto *Stepper                = TimeStepper::getDefault();
   const TimeInterval OrigStep  = Stepper->getTimeStep();
   Stepper->changeTimeStep(TimeInterval(60.0, TimeUnits::Seconds));

   // AD: seed the direction as tangents
   HostVec HAD, UAD, TrAD;
   setStepState(H0, U0, Tr0, &DH, &DU, &DTr);
   stepOnce(true, HAD, UAD, TrAD);
   // Compare the change made by the step, d(x_new - x_old), which is not
   // dominated by the identity part of the step
   HAD = axpy(HAD, -1.0, DH);
   UAD = axpy(UAD, -1.0, DU);
   TrAD = axpy(TrAD, -1.0, DTr);

   // Central FD for two step sizes
   const PassiveReal Tol    = 1e-6;
   const PassiveReal Eps[2] = {1e-6, 1e-5};
   PassiveReal BestRel[3]   = {INFINITY, INFINITY, INFINITY};
   PassiveReal MaxAD[3]     = {0, 0, 0};
   const char *Names[3]     = {"PseudoThickness", "NormalVelocity", "Tracers"};
   for (PassiveReal E : Eps) {
      HostVec HP, UP, TrP, HM, UM, TrM;
      setStepState(axpy(H0, E, DH), axpy(U0, E, DU), axpy(Tr0, E, DTr),
                   nullptr, nullptr, nullptr);
      stepOnce(false, HP, UP, TrP);
      setStepState(axpy(H0, -E, DH), axpy(U0, -E, DU), axpy(Tr0, -E, DTr),
                   nullptr, nullptr, nullptr);
      stepOnce(false, HM, UM, TrM);

      HostVec HFD = axpy(HP, -1.0, HM), UFD = axpy(UP, -1.0, UM),
              TrFD = axpy(TrP, -1.0, TrM);
      for (auto *V : {&HFD, &UFD, &TrFD})
         for (auto &X : *V)
            X /= 2 * E;
      HFD  = axpy(HFD, -1.0, DH);
      UFD  = axpy(UFD, -1.0, DU);
      TrFD = axpy(TrFD, -1.0, DTr);

      const PassiveReal Rel[3] = {
          relDiff(S.H, HAD, HFD, cellRange(), MaxAD[0]),
          relDiff(S.U, UAD, UFD, edgeRange(), MaxAD[1]),
          relDiff(S.Tr, TrAD, TrFD, cellRange(), MaxAD[2])};
      for (int I = 0; I < 3; ++I) {
         LOG_INFO("DerivativeTest: {}: {} eps {:.0e}: max|AD-FD|/max|AD| = "
                  "{:.3e} (max|AD| {:.3e})",
                  Label, Names[I], E, Rel[I], MaxAD[I]);
         BestRel[I] = std::min(BestRel[I], Rel[I]);
      }
   }

   for (int I = 0; I < 3; ++I) {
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
   setStepState(H0, U0, Tr0, nullptr, nullptr, nullptr);
   Stepper->changeTimeStep(OrigStep);
   Tend->KPPNonLocalTracerFlux.Enabled   = OrigKPPNonLocal;
   Tend->VelVertMixTendencyEnable        = OrigVelVM;
   Tend->TracerVertMixTendencyEnable     = OrigTrVM;
   VMix->VelVertMixSetup.Enabled         = OrigVelVMSetup;
   VMix->TracerVertMixSetup.Enabled      = OrigTrVMSetup;
   VMix->ComputeVertMixConv.Enabled      = OrigConv;
   VMix->ComputeVertMixShear.Enabled     = OrigShear;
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
