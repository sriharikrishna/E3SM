//===-- drivers/ad/OceanADDriver.cpp - AD driver ----------------*- C++ -*-===//
//
// Derivative driver for the CoDiPack builds of Omega (built only when
// CoDiPack is enabled; the production driver is unchanged).
//
// Initializes Omega from omega.yml exactly like the standalone driver, then
// runs NSteps time steps and differentiates a scalar loss J of the final
// state with respect to a control, along a fixed direction d:
//  - Forward build (OMEGA_AD_FORWARD): one tangent run gives dJ/dd.
//  - Reverse build (OMEGA_AD_REVERSE): the gradient by checkpointing: a
//    passive forward sweep stores the prognostic state at the start of every
//    step; the reverse sweep re-records one step at a time from the stored
//    state, evaluates the tape and resets it. Each re-recorded step is
//    checked to reproduce the stored next state bitwise (anything else
//    would mean state carried between steps that is not checkpointed).
//    Reports <grad J, d> and tape statistics.
//  - Both: central finite differences of J along d for several step sizes,
//    and a Taylor test (remainder |J(x0 + e d) - J0 - e g| and its observed
//    order) with a switch log: how many discrete switches (convective
//    trigger, KPP boundary-layer index, upwind direction) each perturbed run
//    flipped relative to the base run.
// The directional derivatives of the two builds can be compared directly
// (same d, same decomposition).
//
// Options, all optional, in an "AD" group of the Omega config:
//   NSteps:     number of time steps (default 3)
//   Loss:       SshSquared (area mean of SSH^2, default) | TracerContent
//               (sum of area * pseudo-thickness * tracer) | WeightedSum
//               (fixed pseudo-random weights on h, u, tracers)
//   LossTracer: tracer index for TracerContent (default 0)
//   Control:    InitialState (h, u, tracers at the start, default) |
//               BottomDragCoeff (explicit and implicit drag coefficients,
//               scaled together) | ViscDel2 | ViscDel4 |
//               BackgroundViscosity | BackgroundDiffusivity (scalar
//               parameters, scaled)
//   FDEpsilons: step sizes for the central differences
//               (default [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8])
//   Check:      Single (default: the loss, control and direction above) |
//               Suite (a suite of per-control checks): controls initial
//               h, initial u, each
//               initial tracer and the drag coefficient, one at a time, along
//               Gaussian directions scaled per control; losses SshSquared,
//               WeightedSum(u), WeightedSum(T), Misfit(u), Misfit(ssh),
//               RegionTracerContent(T), TimeIntegrated(WeightedSum(ssh)); one
//               gradient per loss (reverse) or per control (forward); Taylor
//               test of every (loss, control) with a verdict (slope,
//               fd, noise, central, fail, insensitive, switched)
//   Taylor:     run the Taylor tests in Suite mode (default: reverse build
//               only; the forward build reports the directional derivatives)
//   MaxTracers: initial tracers used as controls in Suite mode (default all)
//   Family:     Suite mode task family SW | Tracer | ThreeD (default
//               Auto = ThreeD); see checkSuite
//   DirPerLoss: ThreeD family: a new direction of every control for each
//               loss (default false: one direction per control)
//   YInvariant: Tracer family on a planar mesh whose tracers do not vary in
//               y (merry_go_round): shape directions keep the mirror ties
//   TaylorTable: Suite mode: also log every Taylor step (J(e) - J0, the
//               remainder, the central difference) (default false)
//
//===----------------------------------------------------------------------===//

#include "Config.h"
#include "DataTypes.h"
#include "Decomp.h"
#include "Eos.h"
#include "Forcing.h"
#include "HorzMesh.h"
#include "KPPMix.h"
#include "Logging.h"
#include "OceanDriver.h"
#include "OceanState.h"
#include "OmegaKokkos.h"
#include "Pacer.h"
#include "Tendencies.h"
#include "TimeMgr.h"
#include "TimeStepper.h"
#include "Tracers.h"
#include "VertCoord.h"
#include "VertMix.h"
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef USE_CODIPACK
#error "The AD driver requires a CoDiPack build (USE_CODIPACK)"
#endif

using namespace OMEGA;

namespace {

using HostVec = std::vector<PassiveReal>;
// MPI types and the smallest normal number of PassiveReal (float in a
// single-precision build)
const MPI_Datatype MPI_PASSIVE =
    std::is_same_v<PassiveReal, float> ? MPI_FLOAT : MPI_DOUBLE;
constexpr PassiveReal TinyReal = std::numeric_limits<PassiveReal>::min();
#ifdef OMEGA_AD_REVERSE
using IdVec = std::vector<Real::Identifier>;
#endif

PassiveReal globalSum(PassiveReal X) {
   PassiveReal Y = 0;
   MPI_Allreduce(&X, &Y, 1, MPI_PASSIVE, MPI_SUM, MPI_COMM_WORLD);
   return Y;
}

PassiveReal globalMax(PassiveReal X) {
   PassiveReal Y = 0;
   MPI_Allreduce(&X, &Y, 1, MPI_PASSIVE, MPI_MAX, MPI_COMM_WORLD);
   return Y;
}

// Deterministic number in [0.5, 1.5) from a global index, layer and variable,
// so directions and weights do not depend on the decomposition. An integer
// hash (splitmix64 finalizer), so it is also the same on every platform: a
// floating-point hash such as frac(sin(x) * c) changes with FMA contraction
PassiveReal weight(I8 GlobalID, I8 K, I8 Var) {
   using U64 = std::uint64_t;
   U64 Z     = static_cast<U64>(GlobalID) * 0x9E3779B97F4A7C15ULL;
   Z ^= static_cast<U64>(K) * 0xC2B2AE3D27D4EB4FULL;
   Z ^= static_cast<U64>(Var) * 0x165667B19E3779F9ULL;
   Z = (Z ^ (Z >> 30)) * 0xBF58476D1CE4E5B9ULL;
   Z = (Z ^ (Z >> 27)) * 0x94D049BB133111EBULL;
   Z ^= Z >> 31;
   return 0.5 + static_cast<PassiveReal>(Z >> 11) * 0x1.0p-53;
}

// Standard normal number from a global index, layer, variable and seed (Box-
// Muller on two hashed uniforms): decomposition independent
PassiveReal gauss(I8 GlobalID, I8 K, I8 Var, I8 Seed) {
   const PassiveReal U1 = std::max<PassiveReal>(
       weight(GlobalID, K, 7 * Var + 1000 * Seed + 1) - 0.5, TinyReal);
   const PassiveReal U2 = weight(GlobalID, K, 7 * Var + 1000 * Seed + 2) - 0.5;
   return std::sqrt(-2.0 * std::log(U1)) * std::cos(2.0 * M_PI * U2);
}

// Fill values (e.g. a tracer that a task does not initialize) and NaNs are
// left out of the loss and of the direction
bool isData(PassiveReal X) { return std::isfinite(X) && std::abs(X) < 1e30; }

// Horizontal index and layer of flat entry I of a LayoutRight view of rank
// 1 (NHoriz), 2 (NHoriz, NVert) or 3 (NVar, NHoriz, NVert)
template <class V>
void splitIndex(const V &A, size_t I, I4 &IHoriz, I4 &K, I4 &Var) {
   if constexpr (V::rank == 1) {
      IHoriz = I;
      K      = 0;
      Var    = 0;
   } else if constexpr (V::rank == 2) {
      IHoriz = I / A.extent(1);
      K      = I % A.extent(1);
      Var    = 0;
   } else {
      IHoriz = (I / A.extent(2)) % A.extent(1);
      K      = I % A.extent(2);
      Var    = I / (A.extent(1) * A.extent(2));
   }
}

// Active layers [MinLayer, MaxLayer] of each horizontal index (all local
// indices, owned and halo)
struct LayerRange {
   I4 NOwned;
   HostArray1DI4 MinLayer, MaxLayer;
   bool active(I4 IHoriz, I4 K) const {
      return IHoriz < static_cast<I4>(MinLayer.extent(0)) &&
             K >= MinLayer(IHoriz) && K <= MaxLayer(IHoriz);
   }
   bool owned(I4 IHoriz, I4 K) const {
      return IHoriz < NOwned && active(IHoriz, K);
   }
};

LayerRange cellLayers() {
   auto *VC = VertCoord::getDefault();
   return {HorzMesh::getDefault()->NCellsOwned,
           createHostMirrorCopy(VC->MinLayerCell),
           createHostMirrorCopy(VC->MaxLayerCell)};
}

LayerRange edgeLayers() {
   auto *VC = VertCoord::getDefault();
   return {HorzMesh::getDefault()->NEdgesOwned,
           createHostMirrorCopy(VC->MinLayerEdgeBot),
           createHostMirrorCopy(VC->MaxLayerEdgeTop)};
}

//------------------------------------------------------------------------------
// A prognostic array at one time level. The view is fetched anew on every
// access because the time-level index of the state changes every step.
struct ArrayRef {
   std::string Name;
   bool OnEdge = false; // horizontal index is an edge (else a cell)
   I4 VarID    = 0;     // distinguishes the variables in directions/weights

   std::function<size_t()> size;
   std::function<HostVec()> get;             // values
   std::function<void(const HostVec &)> set; // passive values
#ifdef OMEGA_AD_FORWARD
   std::function<void(const HostVec &, const HostVec &)> setSeeded;
#else
   std::function<void(const HostVec &, IdVec &)> setRegistered;
   std::function<IdVec()> ids;
#endif
   // Horizontal index and layer of flat entry I
   std::function<void(size_t, I4 &, I4 &, I4 &)> split;
};

template <class Getter>
ArrayRef makeRef(const std::string &Name, bool OnEdge, I4 VarID, Getter G) {
   ArrayRef R;
   R.Name   = Name;
   R.OnEdge = OnEdge;
   R.VarID  = VarID;
   R.size   = [G]() { return G().span(); };
   R.get    = [G]() {
      auto H = createHostMirrorCopy(G());
      HostVec Out(H.span());
      for (size_t I = 0; I < H.span(); ++I)
         Out[I] = H.data()[I].getValue();
      return Out;
   };
   R.set = [G](const HostVec &Val) {
      auto A = G();
      auto H = createHostMirrorCopy(A);
      for (size_t I = 0; I < H.span(); ++I)
         H.data()[I] = Val[I];
      deepCopy(A, H);
   };
#ifdef OMEGA_AD_FORWARD
   R.setSeeded = [G](const HostVec &Val, const HostVec &Dir) {
      auto A = G();
      auto H = createHostMirrorCopy(A);
      for (size_t I = 0; I < H.span(); ++I) {
         H.data()[I] = Val[I];
         H.data()[I].setGradient(Dir[I]);
      }
      deepCopy(A, H);
   };
#else
   R.setRegistered = [G](const HostVec &Val, IdVec &Ids) {
      auto &Tape = Real::getTape();
      auto A     = G();
      auto H     = createHostMirrorCopy(A);
      Ids.resize(H.span());
      for (size_t I = 0; I < H.span(); ++I) {
         H.data()[I] = Val[I];
         Tape.registerInput(H.data()[I]);
         Ids[I] = H.data()[I].getIdentifier();
      }
      deepCopy(A, H);
   };
   R.ids = [G]() {
      auto H = createHostMirrorCopy(G());
      IdVec Out(H.span());
      for (size_t I = 0; I < H.span(); ++I)
         Out[I] = H.data()[I].getIdentifier();
      return Out;
   };
#endif
   R.split = [G](size_t I, I4 &IHoriz, I4 &K, I4 &Var) {
      splitIndex(G(), I, IHoriz, K, Var);
   };
   return R;
}

// All prognostic arrays at both time levels (the checkpoint), and the
// subset that is the initial-state control (h, u, tracers)
struct StateRefs {
   std::vector<ArrayRef> All;
   std::vector<size_t> Control; // indices into All
};

StateRefs stateRefs() {
   StateRefs S;
   OceanState *State = OceanState::getDefault();
   for (I4 L : {0, 1}) {
      const std::string Lv = "(" + std::to_string(L) + ")";
      S.Control.push_back(S.All.size());
      S.All.push_back(makeRef("PseudoThickness" + Lv, false, 0, [State, L]() {
         return State->getPseudoThickness(L);
      }));
      S.Control.push_back(S.All.size());
      S.All.push_back(makeRef("NormalVelocity" + Lv, true, 1, [State, L]() {
         return State->getNormalVelocity(L);
      }));
      S.Control.push_back(S.All.size());
      S.All.push_back(makeRef("Tracers" + Lv, false, 2,
                              [L]() { return Tracers::getAll(L); }));
      if (State->isModeSplit()) {
         S.All.push_back(
             makeRef("NormalBaroclinicVelocity" + Lv, true, 3, [State, L]() {
                return State->getNormalBaroclinicVelocity(L);
             }));
         S.All.push_back(
             makeRef("NormalBarotropicVelocity" + Lv, true, 4, [State, L]() {
                return State->getNormalBarotropicVelocity(L);
             }));
         S.All.push_back(
             makeRef("BarotropicPressureAnomaly" + Lv, false, 5, [State, L]() {
                return State->getBarotropicPressureAnomaly(L);
             }));
      }
   }
   // KPP MatchBoth joins its profile to the interior mixing of the previous
   // step (VertMix snapshot): state carried from step to step, so part of
   // the checkpoint and of the adjoint
   auto *KPP = KPPMix::getInstance();
   auto *VM  = VertMix::getInstance();
   if (KPP && KPP->Enabled && KPP->MatchTechnique == KPPMatchType::MatchBoth &&
       VM && VM->InteriorVertDiff.size() > 0) {
      S.All.push_back(makeRef("InteriorVertDiff", false, 6,
                              [VM]() { return VM->InteriorVertDiff; }));
      S.All.push_back(makeRef("InteriorVertVisc", false, 7,
                              [VM]() { return VM->InteriorVertVisc; }));
   }
   return S;
}

// The field controls: fields that are fixed after initialization and enter
// every step. Forcing on cells: WindStress (both surface stress components;
// the edge-normal stress is derived from them), SensibleHeatFlux and
// ShortWaveHeatFlux (with surface tracer forcing), EvaporationFlux (with
// surface thickness or tracer forcing). Spatially varying viscosity on
// edges: ViscDel2Field and ViscDel4Field, the mesh scaling that multiplies
// ViscDel2 and ViscDel4 (with the term enabled). setControl sets every local
// entry (halo copies get their owner's value).
const std::vector<std::string> ForcingGroup{
    "WindStress",      "SensibleHeatFlux", "ShortWaveHeatFlux",
    "EvaporationFlux", "ViscDel2Field",    "ViscDel4Field"};

bool isForcingGroup(const std::string &Name) {
   return std::find(ForcingGroup.begin(), ForcingGroup.end(), Name) !=
          ForcingGroup.end();
}

// The arrays of the active field controls and the group of each
std::vector<ArrayRef> forcingRefs(std::vector<std::string> &Groups) {
   std::vector<ArrayRef> F;
   Groups.clear();
   auto *Frc  = Forcing::getDefault();
   auto *Tend = Tendencies::getDefault();
   if (!Frc || !Tend)
      return F;
   auto add = [&](const std::string &Group, const std::string &Name, I4 VarID,
                  auto Get, bool OnEdge = false) {
      if (Get().size() == 0)
         return;
      F.push_back(makeRef(Name, OnEdge, VarID, Get));
      Groups.push_back(Group);
   };
   if (Tend->SfcStressForcing.Enabled) {
      add("WindStress", "ZonalStressCell", 8,
          [Frc]() { return Frc->SfcStressForcing.ZonalStressCell; });
      add("WindStress", "MeridStressCell", 9,
          [Frc]() { return Frc->SfcStressForcing.MeridStressCell; });
   }
   if (Tend->SfcTracerForcing.Enabled) {
      add("SensibleHeatFlux", "SensibleHeatFluxCell", 10,
          [Frc]() { return Frc->TracerForcing.SensibleHeatFluxCell; });
      add("ShortWaveHeatFlux", "ShortWaveHeatFluxCell", 11,
          [Frc]() { return Frc->TracerForcing.ShortWaveHeatFluxCell; });
   }
   if (Tend->SfcTracerForcing.Enabled || Tend->SfcThicknessForcing.Enabled)
      add("EvaporationFlux", "EvaporationFluxCell", 12,
          [Frc]() { return Frc->TracerForcing.EvaporationFluxCell; });
   auto *Mesh = HorzMesh::getDefault();
   if (Tend->VelocityDiffusion.Enabled)
      add(
          "ViscDel2Field", "MeshScalingDel2", 13,
          [Mesh]() { return Mesh->MeshScalingDel2; }, true);
   if (Tend->VelocityHyperDiff.Enabled)
      add(
          "ViscDel4Field", "MeshScalingDel4", 14,
          [Mesh]() { return Mesh->MeshScalingDel4; }, true);
   return F;
}

using Checkpoint = std::vector<HostVec>;

Checkpoint saveState(const StateRefs &S) {
   Checkpoint C;
   for (const auto &R : S.All)
      C.push_back(R.get());
   return C;
}

void restoreState(const StateRefs &S, const Checkpoint &C) {
   for (size_t A = 0; A < S.All.size(); ++A)
      S.All[A].set(C[A]);
}

// Number of entries of A and B whose bits differ (both NaN counts as equal;
// used by the reverse mode only)
[[maybe_unused]] size_t countDiffs(const HostVec &A, const HostVec &B,
                                   PassiveReal &MaxAbs) {
   size_t N = 0;
   for (size_t I = 0; I < A.size(); ++I) {
      if (std::memcmp(&A[I], &B[I], sizeof(PassiveReal)) != 0 &&
          !(std::isnan(A[I]) && std::isnan(B[I]))) {
         ++N;
         MaxAbs = std::max(MaxAbs, std::abs(A[I] - B[I]));
      }
   }
   return N;
}

//------------------------------------------------------------------------------
// Switch log: the discrete states that make J non-smooth, captured after
// every step of a primal run (owned cells/edges, active layers). Comparing a
// perturbed run with the base run counts the switches the perturbation
// flipped; a Taylor test is meaningful only where none flipped.
//   Conv:   N^2 < convective TriggerBVF, per cell and layer (only when
//           vertical mixing is applied, and with KPP only below the
//           boundary layer, where convective mixing acts)
//   OSBL:   KPP boundary-layer index used by the step, per cell
// (The FCT limiter factors are not logged: they are internal to the
// advection term.)
//   Upwind: sign of the normal velocity, per edge and layer (a kink of the
//           upwind/third-order fluxes; its effect is small where |u| ~ 0)
//   FCT:    (Suite mode) the branches of the horizontal FCT limiter: per
//           edge with a
//           significant antidiffusive flux its sign, which of the two
//           factors the rescaling takes, their clamp regime and the sign of
//           the thickness flux; per cell the neighbour that gives the local
//           max/min where it matters, or a tie. The vertical limiter is not
//           logged (its factors live in team scratch).
struct Switches {
   std::vector<int> Conv, OSBL, Shear, Upwind, FCT;
   PassiveReal ConvTies = 0; // entries with N^2 exactly at the trigger
   void clear() {
      Conv.clear();
      ConvTies = 0;
      OSBL.clear();
      Shear.clear();
      Upwind.clear();
      FCT.clear();
   }
};

// The log the FCT hook appends to (null: not logging)
Switches *ActiveLog = nullptr;
bool FCTLogOn       = false;
I4 FCTLogTracer     = -1; // only this tracer (-1: all)
I4 FCTLogTracer2    = -1; // and this one (correlated partner; -1: none)

// Round-off guards of the FCT switch log
constexpr PassiveReal SwTieRel = 1e-12, SwFluxRel = 1e-8, SwFactorTol = 1e-6;
int swReg(PassiveReal V) {
   return V <= SwFactorTol ? 0 : (V >= 1.0 - SwFactorTol ? 2 : 1);
}
int swSgn(PassiveReal V) { return V > 0 ? 2 : (V < 0 ? 0 : 1); }
int swSel(PassiveReal A, PassiveReal B) {
   return A < B - SwFactorTol ? 1 : (A > B + SwFactorTol ? 2 : 0);
}

void fctSwitchHook(I4 L, const TracerHorzAdvOnCell &Adv,
                   const Array2DReal &ThickFlux) {
   if (!ActiveLog ||
       (FCTLogTracer >= 0 && L != FCTLogTracer && L != FCTLogTracer2))
      return;
   auto *Mesh          = HorzMesh::getDefault();
   auto Tr             = createHostMirrorCopy(Adv.fctTracerCur());
   auto Hi             = createHostMirrorCopy(Adv.fctHighOrderFlx());
   auto Fin            = createHostMirrorCopy(Adv.fctFlxIn());
   auto Fout           = createHostMirrorCopy(Adv.fctFlxOut());
   auto F              = createHostMirrorCopy(ThickFlux);
   const LayerRange CL = cellLayers(), EL = edgeLayers();
   const I4 NCAll = Mesh->NCellsAll, NCOwn = Mesh->NCellsOwned;
   const I4 NEAll = Mesh->NEdgesAll, NEOwn = Mesh->NEdgesOwned;
   const auto &COE   = Mesh->CellsOnEdgeH;
   const auto &COC   = Mesh->CellsOnCellH;
   const auto &NEC   = Mesh->NEdgesOnCellH;
   auto valid        = [NCAll](I4 C) { return C >= 0 && C < NCAll; };
   PassiveReal TrMax = 0, HiMax = 0;
   for (I4 C = 0; C < NCOwn; ++C)
      for (I4 K = CL.MinLayer(C); K <= CL.MaxLayer(C); ++K)
         TrMax = std::max(TrMax, std::abs(Tr(C, K).getValue()));
   for (I4 E = 0; E < NEOwn; ++E)
      for (I4 K = EL.MinLayer(E); K <= EL.MaxLayer(E); ++K)
         HiMax = std::max(HiMax, std::abs(Hi(E, K).getValue()));
   const PassiveReal TieTau  = SwTieRel * globalMax(TrMax);
   const PassiveReal FluxTau = SwFluxRel * globalMax(HiMax);
   const I4 NV               = Tr.extent(1);
   std::vector<char> RMax(static_cast<size_t>(NCAll) * NV, 0),
       RMin(static_cast<size_t>(NCAll) * NV, 0);
   auto mark = [&](std::vector<char> &R, I4 C, I4 K) {
      if (C < NCOwn)
         R[static_cast<size_t>(C) * NV + K] = 1;
   };
   // Edges (all edges touching an owned cell mark; owned edges are logged)
   for (I4 E = 0; E < NEAll; ++E) {
      const I4 C1 = COE(E, 0), C2 = COE(E, 1);
      const bool Bnd = !valid(C1) || !valid(C2);
      if (E >= NEOwn && (Bnd || (C1 >= NCOwn && C2 >= NCOwn)))
         continue;
      for (I4 K = EL.MinLayer(E); K <= EL.MaxLayer(E); ++K) {
         const PassiveReal Fl = Hi(E, K).getValue();
         int Code             = 0;
         if (!Bnd && std::abs(Fl) > FluxTau) {
            // Fl > 0: min(FlxOut(C1), FlxIn(C2)); Fl < 0: min(FlxIn(C1),
            // FlxOut(C2)) (FCTRescaleHighOrderFlux)
            const PassiveReal A =
                Fl > 0 ? Fout(C1, K).getValue() : Fin(C1, K).getValue();
            const PassiveReal B =
                Fl > 0 ? Fin(C2, K).getValue() : Fout(C2, K).getValue();
            const int Sl = swSel(A, B);
            if (Sl != 2 && swReg(A) == 1)
               mark(Fl < 0 ? RMax : RMin, C1, K);
            if (Sl != 1 && swReg(B) == 1)
               mark(Fl > 0 ? RMax : RMin, C2, K);
            Code = 1 + swSgn(Fl) + 3 * Sl + 9 * swSgn(F(E, K).getValue()) +
                   27 * swReg(Sl == 2 ? B : A);
         }
         if (E < NEOwn)
            ActiveLog->FCT.push_back(Code);
      }
   }
   // Owned cells: the neighbour giving the local max/min (FCTTracerMinMax),
   // recorded only where that max/min enters J
   for (I4 C = 0; C < NCOwn; ++C) {
      for (I4 K = CL.MinLayer(C); K <= CL.MaxLayer(C); ++K) {
         const PassiveReal T0 = Tr(C, K).getValue();
         PassiveReal VMax = T0, VMin = T0;
         int IMax = 0, IMin = 0;
         bool TMax = false, TMin = false;
         for (I4 I = 0; I < NEC(C); ++I) {
            const I4 CC = COC(C, I);
            if (!valid(CC) || K < CL.MinLayer(CC) || K > CL.MaxLayer(CC))
               continue;
            const PassiveReal V = Tr(CC, K).getValue();
            if (V > VMax + TieTau) {
               VMax = V;
               IMax = I + 1;
               TMax = false;
            } else if (V >= VMax - TieTau) {
               TMax = true;
               VMax = std::max(V, VMax);
            }
            if (V < VMin - TieTau) {
               VMin = V;
               IMin = I + 1;
               TMin = false;
            } else if (V <= VMin + TieTau) {
               TMin = true;
               VMin = std::min(V, VMin);
            }
         }
         const size_t J = static_cast<size_t>(C) * NV + K;
         const int CMax = RMax[J] ? (TMax ? 15 : IMax) : 14;
         const int CMin = RMin[J] ? (TMin ? 15 : IMin) : 14;
         ActiveLog->FCT.push_back(1 + CMax + 16 * CMin);
      }
   }
}

// KPP boundary-layer index of the owned cells (empty without KPP). It is
// computed at the end of a step (prepareNextStep) for the next one.
std::vector<int> osblIndex() {
   std::vector<int> V;
   auto *KPP = KPPMix::getInstance();
   if (KPP && KPP->Enabled && KPP->OSBLDepthIndex.size() > 0) {
      auto Idx = createHostMirrorCopy(KPP->OSBLDepthIndex);
      for (I4 I = 0; I < cellLayers().NOwned; ++I)
         V.push_back(Idx(I));
   }
   return V;
}

// Switches of the step just taken; Osbl is the KPP index that step used
// (osblIndex before the step). Convective mixing is computed at the end of
// the step and acts only below the KPP boundary layer (K > Osbl + 1).
void captureSwitches(Switches &Sw, const std::vector<int> &Osbl) {
   const LayerRange CL = cellLayers(), EL = edgeLayers();
   auto *VM         = VertMix::getInstance();
   const auto &Conv = VM->ComputeVertMixConv;
   auto *Tend       = Tendencies::getDefault();
   // Convective mixing acts only if vertical mixing is applied
   if (Conv.Enabled &&
       (Tend->VelVertMixTendencyEnable || Tend->TracerVertMixTendencyEnable)) {
      auto N2 = createHostMirrorCopy(Eos::getInstance()->BruntVaisalaFreqSq);
      const PassiveReal Trig = passive(Conv.ConvTriggerBVF);
      for (I4 I = 0; I < CL.NOwned; ++I)
         for (I4 K = CL.MinLayer(I); K <= CL.MaxLayer(I); ++K) {
            const bool Gate = Osbl.empty() || K > Osbl[I] + 1;
            Sw.Conv.push_back(Gate && N2(I, K).getValue() < Trig);
            Sw.ConvTies += Gate && N2(I, K).getValue() == Trig;
         }
   }
   // Shear-mixing regime of the smoothed Richardson number on the active
   // interfaces: Ri <= 0, 0 < Ri < RiCrit, Ri >= RiCrit
   const auto &Shear = VM->ComputeVertMixShear;
   if (Shear.Enabled &&
       (Tend->VelVertMixTendencyEnable || Tend->TracerVertMixTendencyEnable)) {
      auto Ri                  = createHostMirrorCopy(VM->GradRichNumSmoothed);
      const PassiveReal RiCrit = passive(Shear.ShearRiCrit);
      for (I4 I = 0; I < CL.NOwned; ++I)
         for (I4 K = CL.MinLayer(I) + 1; K <= CL.MaxLayer(I); ++K) {
            const PassiveReal V = passive(Ri(I, K));
            Sw.Shear.push_back(V <= 0 ? 0 : (V < RiCrit ? 1 : 2));
         }
   }
   Sw.OSBL.insert(Sw.OSBL.end(), Osbl.begin(), Osbl.end());
   auto U =
       createHostMirrorCopy(OceanState::getDefault()->getNormalVelocity(0));
   for (I4 I = 0; I < EL.NOwned; ++I)
      for (I4 K = EL.MinLayer(I); K <= EL.MaxLayer(I); ++K) {
         const PassiveReal V = U(I, K).getValue();
         Sw.Upwind.push_back(V > 0 ? 1 : (V < 0 ? -1 : 0));
      }
}

// Global number of entries that differ between two switch logs, per kind
struct SwitchFlips {
   PassiveReal Conv = 0, OSBL = 0, Shear = 0, Upwind = 0, FCT = 0;
};

SwitchFlips countFlips(const Switches &A, const Switches &B) {
   auto Diff = [](const std::vector<int> &X, const std::vector<int> &Y) {
      PassiveReal N = 0;
      for (size_t I = 0; I < std::min(X.size(), Y.size()); ++I)
         N += (X[I] != Y[I]);
      N += std::max(X.size(), Y.size()) - std::min(X.size(), Y.size());
      return globalSum(N);
   };
   return {Diff(A.Conv, B.Conv), Diff(A.OSBL, B.OSBL), Diff(A.Shear, B.Shear),
           Diff(A.Upwind, B.Upwind), Diff(A.FCT, B.FCT)};
}

std::string flipString(const SwitchFlips &F) {
   if (FCTLogOn)
      return fmt::format("conv {} osbl {} shear {} upwind {} fct {}", F.Conv,
                         F.OSBL, F.Shear, F.Upwind, F.FCT);
   return fmt::format("conv {} osbl {} shear {} upwind {}", F.Conv, F.OSBL,
                      F.Shear, F.Upwind);
}

//------------------------------------------------------------------------------
// Configuration

bool isParamGroup(const std::string &G) {
   return G == "BottomDragCoeff" || G == "ViscDel2" || G == "ViscDel4" ||
          G == "BackgroundViscosity" || G == "BackgroundDiffusivity";
}

struct ADConfig {
   I4 NSteps           = 3;
   std::string Loss    = "SshSquared";
   I4 LossTracer       = 0;
   std::string Control = "InitialState";
   std::vector<R8> FDEpsilons{1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8};
   std::string Check = "Single";
#ifdef OMEGA_AD_REVERSE
   bool Taylor = true;
#else
   bool Taylor = false;
#endif
   I4 MaxTracers      = 1000;
   std::string Family = "Auto"; // Suite mode: SW | Tracer | ThreeD
   bool YInvariant    = false;  // Tracer family: tracers constant in y
   bool DirPerLoss    = false;  // ThreeD family: a direction per loss
   bool TaylorTable   = false;  // Suite mode: log every Taylor step
};

ADConfig readADConfig() {
   ADConfig C;
   Config *OmegaConfig = Config::getOmegaConfig();
   if (!OmegaConfig->existsGroup("AD"))
      return C;
   Config ADC("AD");
   OmegaConfig->get(ADC);
   if (ADC.existsVar("NSteps"))
      ADC.get("NSteps", C.NSteps);
   if (ADC.existsVar("Loss"))
      ADC.get("Loss", C.Loss);
   if (ADC.existsVar("LossTracer"))
      ADC.get("LossTracer", C.LossTracer);
   if (ADC.existsVar("Control"))
      ADC.get("Control", C.Control);
   if (ADC.existsVar("FDEpsilons"))
      ADC.get("FDEpsilons", C.FDEpsilons);
   if (ADC.existsVar("Check"))
      ADC.get("Check", C.Check);
   if (ADC.existsVar("Taylor"))
      ADC.get("Taylor", C.Taylor);
   if (ADC.existsVar("MaxTracers"))
      ADC.get("MaxTracers", C.MaxTracers);
   if (ADC.existsVar("Family"))
      ADC.get("Family", C.Family);
   if (ADC.existsVar("YInvariant"))
      ADC.get("YInvariant", C.YInvariant);
   if (ADC.existsVar("DirPerLoss"))
      ADC.get("DirPerLoss", C.DirPerLoss);
   if (ADC.existsVar("TaylorTable"))
      ADC.get("TaylorTable", C.TaylorTable);
   if (C.Check != "Single" && C.Check != "Suite")
      ABORT_ERROR("ADDriver: unknown Check {}", C.Check);
   if (C.Loss != "SshSquared" && C.Loss != "TracerContent" &&
       C.Loss != "WeightedSum")
      ABORT_ERROR("ADDriver: unknown Loss {}", C.Loss);
   if (C.Control != "InitialState" && !isForcingGroup(C.Control) &&
       !isParamGroup(C.Control))
      ABORT_ERROR("ADDriver: unknown Control {}", C.Control);
   return C;
}

//------------------------------------------------------------------------------
// Loss: this task's part of J (owned cells/edges only), as an active Real so
// that it carries the tangent (forward) or is on the tape (reverse). J is the
// sum over tasks.

Real localLoss(const ADConfig &C, PassiveReal GlobalArea) {
   auto *Mesh          = HorzMesh::getDefault();
   OceanState *State   = OceanState::getDefault();
   const auto Area     = Mesh->AreaCellH;
   const LayerRange CL = cellLayers();
   Real L              = 0.0;

   if (C.Loss == "SshSquared") {
      auto Ssh = createHostMirrorCopy(VertCoord::getDefault()->SshCell);
      for (I4 I = 0; I < Mesh->NCellsOwned; ++I)
         L += Area(I).getValue() * Ssh(I) * Ssh(I);
      L = L / GlobalArea;
   } else if (C.Loss == "TracerContent") {
      auto H  = createHostMirrorCopy(State->getPseudoThickness(0));
      auto Tr = createHostMirrorCopy(Tracers::getAll(0));
      for (I4 I = 0; I < Mesh->NCellsOwned; ++I)
         for (I4 K = CL.MinLayer(I); K <= CL.MaxLayer(I); ++K)
            if (isData(Tr(C.LossTracer, I, K).getValue()))
               L += Area(I).getValue() * H(I, K) * Tr(C.LossTracer, I, K);
   } else { // WeightedSum over h, u, tracers (level 0)
      const LayerRange EL = edgeLayers();
      auto *Dcmp          = Decomp::getDefault();
      StateRefs S         = stateRefs();
      for (size_t A : S.Control) {
         const ArrayRef &R = S.All[A];
         if (R.Name.find("(0)") == std::string::npos)
            continue;
         const LayerRange &Rng = R.OnEdge ? EL : CL;
         const auto &IDs       = R.OnEdge ? Dcmp->EdgeIDH : Dcmp->CellIDH;
         auto accumulate       = [&](auto View) {
            auto H = createHostMirrorCopy(View);
            for (size_t I = 0; I < H.span(); ++I) {
               I4 IHoriz, K, Var;
               splitIndex(View, I, IHoriz, K, Var);
               if (Rng.owned(IHoriz, K) && isData(H.data()[I].getValue()))
                  L += (weight(IDs(IHoriz), K, Var + 10 * R.VarID) - 1.0) *
                       H.data()[I];
            }
         };
         if (R.VarID == 0)
            accumulate(State->getPseudoThickness(0));
         else if (R.VarID == 1)
            accumulate(State->getNormalVelocity(0));
         else
            accumulate(Tracers::getAll(0));
      }
   }
   return L;
}

//------------------------------------------------------------------------------
// Control

// The scalar parameters that can be controls, and the group (control name)
// of each; a group is scaled together
std::vector<Real *> paramCoeffs() {
   auto *Tend = Tendencies::getDefault();
   auto *VM   = VertMix::getInstance();
   return {&Tend->ExplicitBottomDrag.Coeff,
           &VM->VelVertMixSetup.BottomDragCoeff,
           &Tend->VelocityDiffusion.ViscDel2,
           &Tend->VelocityHyperDiff.ViscDel4,
           &VM->BackVisc,
           &VM->BackDiff};
}
const std::vector<std::string> ParamGroup{
    "BottomDragCoeff", "BottomDragCoeff",     "ViscDel2",
    "ViscDel4",        "BackgroundViscosity", "BackgroundDiffusivity"};

// Whether a parameter group acts in this configuration
bool paramActive(const std::string &G) {
   auto *Tend = Tendencies::getDefault();
   if (G == "ViscDel2")
      return Tend->VelocityDiffusion.Enabled;
   if (G == "ViscDel4")
      return Tend->VelocityHyperDiff.Enabled;
   if (G == "BackgroundViscosity")
      return Tend->VelVertMixTendencyEnable;
   if (G == "BackgroundDiffusivity")
      return Tend->TracerVertMixTendencyEnable;
   return true;
}

// Direction for the initial-state control: d = x * w(global index, layer,
// variable) in active layers, zero elsewhere (multiplicative, so no value
// changes sign); halo copies get the same direction as their owner
HostVec initialDirection(const ArrayRef &R, const HostVec &X) {
   const LayerRange Rng = R.OnEdge ? edgeLayers() : cellLayers();
   auto *Dcmp           = Decomp::getDefault();
   const auto &IDs      = R.OnEdge ? Dcmp->EdgeIDH : Dcmp->CellIDH;
   HostVec D(X.size(), 0.0);
   for (size_t I = 0; I < X.size(); ++I) {
      I4 IHoriz, K, Var;
      R.split(I, IHoriz, K, Var);
      if (isData(X[I]) && Rng.active(IHoriz, K))
         D[I] = X[I] * weight(IDs(IHoriz), K, Var + 10 * R.VarID);
   }
   return D;
}

// Losses of Suite mode
enum class LossKind {
   Single,     // the Loss option (Single mode)
   SshSquared, // area mean of ssh^2
   WSu,        // sum W u (final normal velocity)
   WST,        // sum W tracers (final, all tracers)
   MisfitU,    // sum W (u - Ref)^2
   MisfitSsh,  // sum_c W_c (ssh - Ref_c)^2
   RegionT,    // sum_c W_c sum_k h T_l (thickness-weighted content)
   MisfitTr,   // sum_c W_c sum_k (T_l - Ref_l)^2
   TIWSssh,    // sum over steps of sum_c W_c ssh (time integrated)
   CorrMix     // sum_c W_c sum_k (T_l2 - (A T_l^2 + B))^2 (tracer relation)
};

struct LossSpec {
   std::string Name;
   LossKind Kind;
   I4 Tracer = 0;
   HostVec W, Ref;           // flat level-0 shapes, or per owned cell
   I4 Tracer2    = 0;        // CorrMix: the partner tracer
   PassiveReal A = 0, B = 0; // CorrMix: T_l2 = A T_l^2 + B
   bool TimeIntegrated() const { return Kind == LossKind::TIWSssh; }
};

// The control of one Suite-mode check
struct ControlSpec {
   std::string Name, DirName;
   bool Drag = false;         // a parameter group (Name), else initial state
   std::vector<HostVec> Dir;  // h, u, tracers (level 0 shapes)
   bool Forcing = false;      // a forcing group (Name, FDir), else as above
   std::vector<HostVec> FDir; // per forcingRefs array (zero off the group)
};

struct Problem {
   ADConfig Cfg;
   StateRefs S;
   Checkpoint C0;                   // state after initialization
   std::vector<HostVec> Dir;        // initial-state direction, per S.Control
   std::vector<PassiveReal> Coeff0; // parameters (paramCoeffs) at the start
   TimeInstant T0;
   PassiveReal GlobalArea = 0;
   std::vector<LossSpec> Losses{{"Single", LossKind::Single}};
   bool AllControls = false;  // reverse: register state and drag together
   std::vector<ArrayRef> Frc; // forcing control arrays (forcingRefs)
   std::vector<std::string> FrcGroup; // the forcing group of each
   Checkpoint Frc0;                   // their values after initialization
   std::vector<HostVec> FrcDir; // forcing-control direction, per Frc array
};

// Fields derived from the forcing controls: the edge-normal surface stress
void deriveForcing(const Problem &P) {
   if (std::find(P.FrcGroup.begin(), P.FrcGroup.end(), "WindStress") !=
       P.FrcGroup.end())
      Forcing::getDefault()->computeSfcStressForcingOnEdge();
}

// Losses at the end of a step: the final losses if Final, the per-step part
// of the time-integrated ones if Step (others 0)
std::vector<Real> lossVector(const Problem &P, bool Final, bool Step) {
   std::vector<Real> Out(P.Losses.size(), Real(0.0));
   auto *Mesh        = HorzMesh::getDefault();
   OceanState *State = OceanState::getDefault();
   const auto Area   = Mesh->AreaCellH;
   const I4 NOwn     = Mesh->NCellsOwned;
   bool NeedSsh = false, NeedU = false, NeedT = false, Any = false;
   for (const auto &L : P.Losses) {
      if (L.TimeIntegrated() ? !Step : !Final)
         continue;
      Any = true;
      NeedSsh |= L.Kind == LossKind::SshSquared ||
                 L.Kind == LossKind::MisfitSsh || L.Kind == LossKind::TIWSssh;
      NeedU |= L.Kind == LossKind::WSu || L.Kind == LossKind::MisfitU;
      NeedT |= L.Kind == LossKind::WST || L.Kind == LossKind::RegionT ||
               L.Kind == LossKind::MisfitTr || L.Kind == LossKind::CorrMix;
   }
   if (!Any)
      return Out;
   HostArray1DReal Ssh;
   if (NeedSsh)
      Ssh = createHostMirrorCopy(VertCoord::getDefault()->SshCell);
   HostArray2DReal U, H;
   HostArray3DReal Tr;
   if (NeedU)
      U = createHostMirrorCopy(State->getNormalVelocity(0));
   if (NeedT) {
      Tr = createHostMirrorCopy(Tracers::getAll(0));
      H  = createHostMirrorCopy(State->getPseudoThickness(0));
   }
   const LayerRange CL = cellLayers();
   for (size_t I = 0; I < P.Losses.size(); ++I) {
      const LossSpec &Ls = P.Losses[I];
      if (Ls.TimeIntegrated() ? !Step : !Final)
         continue;
      const I4 Lt = Ls.Tracer;
      Real L      = 0.0;
      switch (Ls.Kind) {
      case LossKind::Single:
         L = localLoss(P.Cfg, P.GlobalArea);
         break;
      case LossKind::SshSquared:
         for (I4 C = 0; C < NOwn; ++C)
            L += Area(C).getValue() * Ssh(C) * Ssh(C);
         L = L / P.GlobalArea;
         break;
      case LossKind::MisfitSsh:
         for (I4 C = 0; C < NOwn; ++C)
            L += Ls.W[C] * (Ssh(C) - Ls.Ref[C]) * (Ssh(C) - Ls.Ref[C]);
         break;
      case LossKind::TIWSssh:
         for (I4 C = 0; C < NOwn; ++C)
            if (Ls.W[C] != 0)
               L += Ls.W[C] * Ssh(C);
         break;
      case LossKind::WSu:
         for (size_t J = 0; J < U.span(); ++J)
            if (Ls.W[J] != 0)
               L += Ls.W[J] * U.data()[J];
         break;
      case LossKind::MisfitU:
         for (size_t J = 0; J < U.span(); ++J)
            if (Ls.W[J] != 0)
               L += Ls.W[J] * (U.data()[J] - Ls.Ref[J]) *
                    (U.data()[J] - Ls.Ref[J]);
         break;
      case LossKind::WST:
         for (size_t J = 0; J < Tr.span(); ++J)
            if (Ls.W[J] != 0)
               L += Ls.W[J] * Tr.data()[J];
         break;
      case LossKind::RegionT:
         for (I4 C = 0; C < NOwn; ++C) {
            if (Ls.W[C] == 0)
               continue;
            for (I4 K = CL.MinLayer(C); K <= CL.MaxLayer(C); ++K)
               if (isData(Tr(Lt, C, K).getValue()))
                  L += Ls.W[C] * H(C, K) * Tr(Lt, C, K);
         }
         break;
      case LossKind::MisfitTr: {
         const size_t NC = Tr.extent(1), NV = Tr.extent(2);
         for (I4 C = 0; C < NOwn; ++C)
            for (I4 K = CL.MinLayer(C); K <= CL.MaxLayer(C); ++K) {
               const PassiveReal R = Ls.Ref[(Lt * NC + C) * NV + K];
               if (isData(Tr(Lt, C, K).getValue()) && isData(R))
                  L += Ls.W[C] * (Tr(Lt, C, K) - R) * (Tr(Lt, C, K) - R);
            }
         break;
      }
      case LossKind::CorrMix: {
         const I4 Lb = Ls.Tracer2;
         for (I4 C = 0; C < NOwn; ++C)
            for (I4 K = CL.MinLayer(C); K <= CL.MaxLayer(C); ++K) {
               if (!isData(Tr(Lt, C, K).getValue()) ||
                   !isData(Tr(Lb, C, K).getValue()))
                  continue;
               const Real D =
                   Tr(Lb, C, K) - (Ls.A * Tr(Lt, C, K) * Tr(Lt, C, K) + Ls.B);
               L += Ls.W[C] * D * D;
            }
         break;
      }
      }
      Out[I] = L;
   }
   return Out;
}

// Set the control x0 + Eps * d (passive). Initial state: both time levels of
// h, u, tracers get the level-0 values (as a fresh start); other prognostic
// arrays are restored from the initialization and rederived by
// prepareFirstStep.
void setControl(const Problem &P, PassiveReal Eps) {
   restoreState(P.S, P.C0);
   auto Coeffs = paramCoeffs();
   for (size_t J = 0; J < Coeffs.size(); ++J)
      *Coeffs[J] = P.Coeff0[J];
   if (!P.Frc.empty()) {
      const bool Pert = isForcingGroup(P.Cfg.Control);
      for (size_t J = 0; J < P.Frc.size(); ++J) {
         HostVec X = P.Frc0[J];
         if (Pert)
            for (size_t I = 0; I < X.size(); ++I)
               X[I] += Eps * P.FrcDir[J][I];
         P.Frc[J].set(X);
      }
      deriveForcing(P);
   }
   if (P.Cfg.Control == "InitialState") {
      for (size_t J = 0; J < P.S.Control.size(); ++J) {
         const size_t A    = P.S.Control[J];
         const size_t A0   = P.S.Control[J % 3]; // level-0 counterpart
         const HostVec &X0 = P.C0[A0];
         const HostVec &D  = P.Dir[J % 3];
         HostVec X(X0.size());
         for (size_t I = 0; I < X.size(); ++I)
            X[I] = X0[I] + Eps * D[I];
         P.S.All[A].set(X);
      }
   } else {
      for (size_t J = 0; J < Coeffs.size(); ++J)
         if (ParamGroup[J] == P.Cfg.Control)
            *Coeffs[J] = P.Coeff0[J] * (1.0 + Eps);
   }
}

// Passive run of NSteps from the control x0 + Eps d; returns J. Optionally
// stores the state at the start of every step and the times, and the mean
// time per step.
std::vector<PassiveReal> primalRunV(const Problem &P, PassiveReal Eps,
                                    std::vector<Checkpoint> *Saved  = nullptr,
                                    std::vector<TimeInstant> *Times = nullptr,
                                    PassiveReal *StepSeconds        = nullptr,
                                    Switches *Sw                    = nullptr) {
   auto *Stepper = TimeStepper::getDefault();
   auto *State   = OceanState::getDefault();
   Clock *Clk    = Stepper->getClock();
   Clk->setCurrentTime(P.T0);
   setControl(P, Eps);
   Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
   if (Saved) {
      Saved->clear();
      Times->clear();
   }
   if (Sw)
      Sw->clear();
   ActiveLog = (Sw && FCTLogOn) ? Sw : nullptr;
   std::vector<int> Osbl; // KPP index used by the next step
   if (Sw)
      Osbl = osblIndex();
   bool AnyTI = false;
   for (const auto &L : P.Losses)
      AnyTI |= L.TimeIntegrated();
   std::vector<PassiveReal> Acc(P.Losses.size(), 0.0);
   const double Start = MPI_Wtime();
   for (I4 N = 0; N < P.Cfg.NSteps; ++N) {
      if (Saved) {
         Saved->push_back(saveState(P.S));
         Times->push_back(Clk->getCurrentTime());
      }
      TimeInstant Time = Clk->getCurrentTime();
      Stepper->doStep(State, Time);
      if (Sw) {
         captureSwitches(*Sw, Osbl);
         Osbl = osblIndex();
      }
      if (AnyTI) {
         const auto L = lossVector(P, false, true);
         for (size_t I = 0; I < L.size(); ++I)
            Acc[I] += L[I].getValue();
      }
   }
   ActiveLog = nullptr;
   if (StepSeconds)
      *StepSeconds = globalMax((MPI_Wtime() - Start) / P.Cfg.NSteps);
   if (Saved) {
      Saved->push_back(saveState(P.S));
      Times->push_back(Clk->getCurrentTime());
   }
   const auto L = lossVector(P, true, false);
   std::vector<PassiveReal> J(L.size());
   for (size_t I = 0; I < L.size(); ++I)
      J[I] = globalSum(Acc[I] + L[I].getValue());
   return J;
}

PassiveReal primalRun(const Problem &P, PassiveReal Eps,
                      std::vector<Checkpoint> *Saved  = nullptr,
                      std::vector<TimeInstant> *Times = nullptr,
                      PassiveReal *StepSeconds        = nullptr,
                      Switches *Sw                    = nullptr) {
   return primalRunV(P, Eps, Saved, Times, StepSeconds, Sw)[0];
}

//------------------------------------------------------------------------------
// Directional derivative by AD

#ifdef OMEGA_AD_FORWARD
// One tangent run with the seed d; the directional derivative of every loss
std::vector<PassiveReal> tangentRunV(const Problem &P) {
   auto *Stepper = TimeStepper::getDefault();
   auto *State   = OceanState::getDefault();
   Clock *Clk    = Stepper->getClock();
   Clk->setCurrentTime(P.T0);
   setControl(P, 0.0);
   if (P.Cfg.Control == "InitialState") {
      for (size_t J = 0; J < P.S.Control.size(); ++J)
         P.S.All[P.S.Control[J]].setSeeded(P.C0[P.S.Control[J % 3]],
                                           P.Dir[J % 3]);
   } else if (isForcingGroup(P.Cfg.Control)) {
      for (size_t J = 0; J < P.Frc.size(); ++J)
         P.Frc[J].setSeeded(P.Frc0[J], P.FrcDir[J]);
      deriveForcing(P);
   } else {
      auto Coeffs = paramCoeffs();
      for (size_t J = 0; J < Coeffs.size(); ++J)
         if (ParamGroup[J] == P.Cfg.Control)
            Coeffs[J]->setGradient(P.Coeff0[J]);
   }
   Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
   std::vector<PassiveReal> Acc(P.Losses.size(), 0.0);
   const double Start = MPI_Wtime();
   for (I4 N = 0; N < P.Cfg.NSteps; ++N) {
      TimeInstant Time = Clk->getCurrentTime();
      Stepper->doStep(State, Time);
      const auto L = lossVector(P, false, true);
      for (size_t I = 0; I < L.size(); ++I)
         Acc[I] += L[I].getGradient();
   }
   const PassiveReal Sec = globalMax((MPI_Wtime() - Start) / P.Cfg.NSteps);
   const auto L          = lossVector(P, true, false);
   LOG_INFO("ADDriver: tangent run: {:.3e} s per step", Sec);
   std::vector<PassiveReal> Dot(L.size());
   for (size_t I = 0; I < L.size(); ++I)
      Dot[I] = globalSum(Acc[I] + L[I].getGradient());
   // remove the seeds
   setControl(P, 0.0);
   return Dot;
}

PassiveReal tangentRun(const Problem &P) { return tangentRunV(P)[0]; }
#endif

#ifdef OMEGA_AD_REVERSE
// Gradient of every loss by checkpointing: the adjoint of the step-0 state
// arrays and of the drag coefficients, per loss
struct AdjResult {
   std::vector<std::vector<HostVec>> Lambda;    // [loss][array of S.All]
   std::vector<std::vector<PassiveReal>> Coeff; // [loss][paramCoeffs]
   std::vector<std::vector<HostVec>> Frc;       // [loss][forcingRefs array]
};

AdjResult adjointRunAll(const Problem &P, PassiveReal PrimalSec) {
   auto *Stepper      = TimeStepper::getDefault();
   auto *State        = OceanState::getDefault();
   Clock *Clk         = Stepper->getClock();
   auto &Tape         = Real::getTape();
   const I4 NSteps    = P.Cfg.NSteps;
   const StateRefs &S = P.S;
   const size_t NArr  = S.All.size();

   // Forward sweep (passive): states at the start of every step
   std::vector<Checkpoint> Saved;
   std::vector<TimeInstant> Times;
   const PassiveReal J = primalRun(P, 0.0, &Saved, &Times);
   LOG_INFO("ADDriver: checkpoints: {} states of {} arrays", Saved.size(),
            NArr);

   // Lambda: adjoint of the state at the start of step N+1, per loss and
   // array
   const size_t NL = P.Losses.size();
   std::vector<std::vector<HostVec>> Lambda(NL, std::vector<HostVec>(NArr));
   const size_t NK = P.Coeff0.size();
   std::vector<std::vector<PassiveReal>> CoeffAdj(
       NL, std::vector<PassiveReal>(NK, 0.0));
   const bool RegDrag  = P.AllControls || isParamGroup(P.Cfg.Control);
   const bool RegState = P.AllControls || P.Cfg.Control == "InitialState";
   // The forcing is an input of every step: registered on each step's tape,
   // its adjoint summed over steps
   const bool RegFrc =
       !P.Frc.empty() && (P.AllControls || isForcingGroup(P.Cfg.Control));
   std::vector<std::vector<HostVec>> FrcAdj(NL);
   for (auto &V : FrcAdj)
      for (const auto &X : P.Frc0)
         V.emplace_back(X.size(), 0.0);
   auto registerForcing = [&](std::vector<IdVec> &Ids) {
      Ids.assign(P.Frc.size(), IdVec());
      if (!RegFrc)
         return;
      for (size_t J = 0; J < P.Frc.size(); ++J)
         P.Frc[J].setRegistered(P.Frc0[J], Ids[J]);
      deriveForcing(P);
   };
   double RecSec = 0, EvalSec = 0;
   size_t MaxIds = 0, MismatchTotal = 0;
   PassiveReal MismatchMax = 0;

   for (I4 N = NSteps - 1; N >= 0; --N) {
      Clk->setCurrentTime(Times[N]);
      double T = MPI_Wtime();
      Tape.reset();
      Tape.setActive();

      // Inputs
      std::vector<IdVec> InIds(NArr), FrcIds;
      std::vector<Real::Identifier> CoeffIds;
      auto Coeffs = paramCoeffs();
      for (size_t K = 0; K < Coeffs.size(); ++K)
         *Coeffs[K] = P.Coeff0[K];
      if (RegDrag) {
         for (Real *X : Coeffs) {
            Tape.registerInput(*X);
            CoeffIds.push_back(X->getIdentifier());
         }
      }
      if (N == 0) {
         // From the control: as in primalRun, then prepareFirstStep
         setControl(P, 0.0);
         if (RegDrag) {
            // setControl reset the coefficients: register them again
            CoeffIds.clear();
            for (Real *X : Coeffs) {
               Tape.registerInput(*X);
               CoeffIds.push_back(X->getIdentifier());
            }
         }
         if (RegState) {
            for (size_t Jc = 0; Jc < S.Control.size(); ++Jc) {
               const size_t A = S.Control[Jc];
               S.All[A].setRegistered(P.C0[S.Control[Jc % 3]], InIds[A]);
            }
         }
         registerForcing(FrcIds);
         Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
      } else {
         // From the stored state: the auxiliary state is recomputed as at the
         // end of the previous step (prepareNextStep, inside doStep)
         for (size_t A = 0; A < NArr; ++A)
            S.All[A].setRegistered(Saved[N][A], InIds[A]);
         registerForcing(FrcIds);
         Stepper->prepareNextStep(State, Tracers::getAll(0));
      }
      TimeInstant Time = Times[N];
      Stepper->doStep(State, Time);
      const std::vector<Real> LStep = lossVector(P, false, true);
      const std::vector<Real> LFin  = N == NSteps - 1
                                          ? lossVector(P, true, false)
                                          : std::vector<Real>(NL, Real(0.0));
      Tape.setPassive();
      {
         // Number of identifiers used by this step's tape
         Real Probe = 0.0;
         Tape.setActive();
         Tape.registerInput(Probe);
         Tape.setPassive();
         MaxIds = std::max(MaxIds, static_cast<size_t>(Probe.getIdentifier()));
      }
      if (N == 0) {
         std::ostringstream Stats;
         Tape.printStatistics(Stats);
         int Rank = 0;
         MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
         if (Rank == 0) // stdout of task 0 goes to the log file
            std::cout << "ADDriver: tape statistics of step 0 on rank 0:\n"
                      << Stats.str() << std::flush;
      }
      RecSec += MPI_Wtime() - T;

      // The re-recorded step must reproduce the stored next state
      for (size_t A = 0; A < NArr; ++A) {
         const HostVec V = S.All[A].get();
         PassiveReal M   = 0;
         const size_t Nd = countDiffs(V, Saved[N + 1][A], M);
         MismatchTotal += Nd;
         MismatchMax = std::max(MismatchMax, M);
      }

      // Seed and evaluate, once per loss on the same tape
      T = MPI_Wtime();
      std::vector<IdVec> OutIds(NArr);
      if (N < NSteps - 1)
         for (size_t A = 0; A < NArr; ++A)
            OutIds[A] = S.All[A].ids();
      for (size_t Lk = 0; Lk < NL; ++Lk) {
         Tape.clearAdjoints();
         auto seed = [&Tape](const Real &X) {
            if (X.getIdentifier() != 0)
               Tape.gradient(X.getIdentifier()) += 1.0;
         };
         if (P.Losses[Lk].TimeIntegrated())
            seed(LStep[Lk]);
         else if (N == NSteps - 1)
            seed(LFin[Lk]);
         if (N < NSteps - 1) {
            for (size_t A = 0; A < NArr; ++A) {
               const HostVec &Lm = Lambda[Lk][A];
               for (size_t I = 0; I < OutIds[A].size() && I < Lm.size(); ++I)
                  if (OutIds[A][I] != 0 && Lm[I] != 0)
                     Tape.gradient(OutIds[A][I]) += Lm[I];
            }
         }
         Tape.evaluate();
         for (size_t K = 0; K < CoeffIds.size(); ++K)
            CoeffAdj[Lk][K] += Tape.gradient(CoeffIds[K]);
         for (size_t J = 0; J < FrcIds.size(); ++J)
            for (size_t I = 0; I < FrcIds[J].size(); ++I)
               if (FrcIds[J][I] != 0)
                  FrcAdj[Lk][J][I] += Tape.gradient(FrcIds[J][I]);
         for (size_t A = 0; A < NArr; ++A) {
            Lambda[Lk][A].assign(InIds[A].size(), 0.0);
            for (size_t I = 0; I < InIds[A].size(); ++I)
               if (InIds[A][I] != 0)
                  Lambda[Lk][A][I] = Tape.gradient(InIds[A][I]);
         }
      }
      EvalSec += MPI_Wtime() - T;
   }
   Tape.reset();
   if (RegFrc) {
      // remove the stale identifiers from the forcing arrays
      for (size_t J = 0; J < P.Frc.size(); ++J)
         P.Frc[J].set(P.Frc0[J]);
      deriveForcing(P);
   }

   const size_t GMismatch =
       static_cast<size_t>(globalSum(static_cast<PassiveReal>(MismatchTotal)));
   const PassiveReal GMismatchMax = globalMax(MismatchMax);
   if (GMismatch == 0) {
      LOG_INFO("ADDriver: every re-recorded step reproduces the stored next "
               "state bitwise");
   } else {
      LOG_WARN("ADDriver: re-recorded steps differ from the stored states in "
               "{} entries (max abs diff {:.3e}): state carried between steps "
               "is not fully checkpointed; the gradient may be wrong",
               GMismatch, GMismatchMax);
   }

   const PassiveReal Rec  = globalMax(RecSec / NSteps);
   const PassiveReal Eval = globalMax(EvalSec / NSteps);
   const PassiveReal Ids  = globalMax(static_cast<PassiveReal>(MaxIds));
   LOG_INFO("ADDriver: per step: primal {:.3e} s, record {:.3e} s ({:.1f}x), "
            "evaluate {:.3e} s ({:.1f}x); max tape identifiers per step {:.0f} "
            "({:.2e} of the 2^31 limit)",
            PrimalSec, Rec, Rec / PrimalSec, Eval, Eval / PrimalSec, Ids,
            Ids / 2147483648.0);
   (void)J;
   return {Lambda, CoeffAdj, FrcAdj};
}

// <grad J_Lk, d> for the control of P (P.Cfg.Control, P.Dir)
PassiveReal adjointDot(const Problem &P, const AdjResult &R, size_t Lk) {
   PassiveReal Loc = 0;
   if (P.Cfg.Control == "InitialState") {
      for (size_t Jc = 0; Jc < P.S.Control.size(); ++Jc) {
         const size_t A    = P.S.Control[Jc];
         const HostVec &D  = P.Dir[Jc % 3];
         const HostVec &Lm = R.Lambda[Lk][A];
         for (size_t I = 0; I < D.size() && I < Lm.size(); ++I)
            Loc += D[I] * Lm[I];
      }
      return globalSum(Loc);
   }
   if (isForcingGroup(P.Cfg.Control)) {
      // every local entry (halo copies included) is an input
      for (size_t J = 0; J < P.FrcDir.size(); ++J)
         for (size_t I = 0; I < P.FrcDir[J].size(); ++I)
            Loc += P.FrcDir[J][I] * R.Frc[Lk][J][I];
      return globalSum(Loc);
   }
   // Coefficients: every task holds the same scalar parameters, whose
   // adjoint contributions are summed over tasks
   for (size_t K = 0; K < P.Coeff0.size(); ++K)
      if (ParamGroup[K] == P.Cfg.Control)
         Loc += P.Coeff0[K] * R.Coeff[Lk][K];
   return globalSum(Loc);
}

// Gradient by checkpointing; returns <grad J, d>
PassiveReal adjointRun(const Problem &P, PassiveReal PrimalSec) {
   return adjointDot(P, adjointRunAll(P, PrimalSec), 0);
}
#endif

//------------------------------------------------------------------------------
// Suite mode: per-control gradient checks, by task family:
//  SW     losses SshSquared,
//         WeightedSum(u), Misfit(ssh), TimeIntegrated region ssh; controls
//         initial h, initial u; Gaussian directions scaled per control;
//         no switch log; central-difference fallback.
//  Tracer per non-constant
//         tracer l: losses Region (content of l near its final maximum
//         anomaly) and Misfit (to a run with a 5% larger initial anomaly);
//         controls initial l and initial u, each along a random and a
//         limiter-preserving ("shape") direction; with FCT the switch log of
//         the horizontal limiter on tracer l and steps down to 1e-9;
//         central-difference fallback.
//  ThreeD losses SshSquared,
//         WeightedSum(T), Misfit(u), RegionTracerContent(T),
//         TimeIntegrated(WeightedSum(ssh)); controls initial T (all
//         tracers), initial u; direction randn * |x|; switch log of
//         the convective trigger, the KPP boundary-layer index and the
//         shear-mixing regime.
//  Every family also has the parameter-group controls whose term is active
//  and the field controls whose field is nonzero (WindStress: both stress
//  components on cells, the edge stress derived from them;
//  SensibleHeatFlux, ShortWaveHeatFlux, EvaporationFlux; ViscDel2Field,
//  ViscDel4Field). Tracer: a
//  tracer related to a partner by T_b = A T^2 + B (correlated tracers) adds
//  the loss CorrMix (departure from the relation) and the tied control
//  (both tracers along the relation).
// Limitations: one direction per control (shared by all losses unless
// DirPerLoss), no vertical-FCT switch log, switches of the explicit
// tendencies (upwind direction, FCT) sampled once per step, NSteps from the
// AD group for every task.

enum class LogMode { None, FCT, Vert };

// Min, max, max |x|, sum and count of the owned active data entries of a
// control array (only variable OnlyVar if >= 0)
struct Stats {
   PassiveReal Min = INFINITY, Max = -INFINITY, AbsMax = 0, Sum = 0, N = 0;
};

Stats arrayStats(const ArrayRef &R, const HostVec &X, I4 OnlyVar) {
   const LayerRange Rng = R.OnEdge ? edgeLayers() : cellLayers();
   Stats St;
   for (size_t I = 0; I < X.size(); ++I) {
      I4 IHoriz, K, Var;
      R.split(I, IHoriz, K, Var);
      if ((OnlyVar >= 0 && Var != OnlyVar) || !Rng.owned(IHoriz, K) ||
          !isData(X[I]))
         continue;
      St.Min    = std::min(St.Min, X[I]);
      St.Max    = std::max(St.Max, X[I]);
      St.AbsMax = std::max(St.AbsMax, std::abs(X[I]));
      St.Sum += X[I];
      St.N += 1;
   }
   St.Min    = -globalMax(-St.Min);
   St.Max    = globalMax(St.Max);
   St.AbsMax = globalMax(St.AbsMax);
   St.Sum    = globalSum(St.Sum);
   St.N      = globalSum(St.N);
   return St;
}

// F(X, ID, K, Var) on the active data entries (of variable OnlyVar if >= 0;
// owned only if OwnedOnly), 0 elsewhere. Halo copies get their owner's value
// as long as F depends only on the global ID, layer, variable and value.
template <class Fn>
HostVec fieldOf(const ArrayRef &R, const HostVec &X, I4 OnlyVar, bool OwnedOnly,
                Fn F) {
   const LayerRange Rng = R.OnEdge ? edgeLayers() : cellLayers();
   auto *Dcmp           = Decomp::getDefault();
   const auto &IDs      = R.OnEdge ? Dcmp->EdgeIDH : Dcmp->CellIDH;
   HostVec D(X.size(), 0.0);
   for (size_t I = 0; I < X.size(); ++I) {
      I4 IHoriz, K, Var;
      R.split(I, IHoriz, K, Var);
      if ((OnlyVar >= 0 && Var != OnlyVar) || !isData(X[I]) ||
          !(OwnedOnly ? Rng.owned(IHoriz, K) : Rng.active(IHoriz, K)))
         continue;
      D[I] = F(X[I], IHoriz, IDs(IHoriz), K, Var);
   }
   return D;
}

// Scale * N(0, 1)
HostVec gaussField(const ArrayRef &R, const HostVec &X, PassiveReal Scale,
                   I4 OnlyVar, I8 Seed, bool OwnedOnly = false) {
   const I4 V = R.VarID;
   return fieldOf(R, X, OnlyVar, OwnedOnly,
                  [&](PassiveReal, I4, I8 G, I4 K, I4 Var) {
                     return Scale * gauss(G, K, Var + 10 * V, Seed);
                  });
}

// Direction N(0, 1) * |x| (N(0, 1) if x = 0)
HostVec kField(const ArrayRef &R, const HostVec &X, I4 OnlyVar, I8 Seed) {
   const bool Zero = arrayStats(R, X, OnlyVar).AbsMax == 0;
   const I4 V      = R.VarID;
   return fieldOf(R, X, OnlyVar, false,
                  [&](PassiveReal Xv, I4, I8 G, I4 K, I4 Var) {
                     const PassiveReal N = gauss(G, K, Var + 10 * V, Seed);
                     return Zero ? N : N * std::abs(Xv);
                  });
}

// The most frequent value of the owned active data entries of tracer L
// (the background value; 0 if no value repeats)
PassiveReal backgroundValue(const ArrayRef &R, const HostVec &X, I4 L) {
   const LayerRange Rng = cellLayers();
   std::vector<PassiveReal> V;
   for (size_t I = 0; I < X.size(); ++I) {
      I4 IHoriz, K, Var;
      R.split(I, IHoriz, K, Var);
      if (Var == L && Rng.owned(IHoriz, K) && isData(X[I]))
         V.push_back(X[I]);
   }
   std::sort(V.begin(), V.end());
   PassiveReal Best = 0;
   size_t BestN     = 0;
   for (size_t I = 0; I < V.size();) {
      size_t J = I;
      while (J < V.size() && V[J] == V[I])
         ++J;
      if (J - I > BestN) {
         BestN = J - I;
         Best  = V[I];
      }
      I = J;
   }
   // candidates: every task's local mode; counted over all tasks
   int NTasks = 1;
   MPI_Comm_size(MPI_COMM_WORLD, &NTasks);
   std::vector<PassiveReal> Cand(NTasks);
   MPI_Allgather(&Best, 1, MPI_PASSIVE, Cand.data(), 1, MPI_PASSIVE,
                 MPI_COMM_WORLD);
   PassiveReal Mode = 0, ModeN = 1;
   for (PassiveReal C : Cand) {
      const PassiveReal N = globalSum(
          static_cast<PassiveReal>(std::upper_bound(V.begin(), V.end(), C) -
                                   std::lower_bound(V.begin(), V.end(), C)));
      if (N > ModeN) {
         ModeN = N;
         Mode  = C;
      }
   }
   return Mode;
}

// A smooth field: the sum of 4 cosines with random wave vectors
// of length <= 2 pi / L and random phases (same draws on every task)
struct SmoothField {
   PassiveReal KV[4][3], Th[4], Amp[4];
   SmoothField(PassiveReal L, unsigned Seed) {
      std::mt19937_64 Gen(Seed);
      std::normal_distribution<PassiveReal> N(0.0, 1.0);
      std::uniform_real_distribution<PassiveReal> U(0.0, 1.0);
      for (int M = 0; M < 4; ++M) {
         PassiveReal Nrm = 0;
         for (int D = 0; D < 3; ++D) {
            KV[M][D] = N(Gen);
            Nrm += KV[M][D] * KV[M][D];
         }
         const PassiveReal Len = (2 * M_PI / L) * U(Gen) / std::sqrt(Nrm);
         for (int D = 0; D < 3; ++D)
            KV[M][D] *= Len;
         Th[M]  = 2 * M_PI * U(Gen);
         Amp[M] = N(Gen);
      }
   }
   PassiveReal operator()(PassiveReal X, PassiveReal Y, PassiveReal Z) const {
      PassiveReal F = 0;
      for (int M = 0; M < 4; ++M)
         F += Amp[M] *
              std::cos(KV[M][0] * X + KV[M][1] * Y + KV[M][2] * Z + Th[M]);
      return F;
   }
};

// Mesh geometry used by the region losses and smooth directions
struct Geometry {
   bool Sphere        = false;
   PassiveReal Radius = 0, XMin = 0, XMax = 0, YMin = 0, YMax = 0;
};

Geometry geometry() {
   auto *Mesh = HorzMesh::getDefault();
   Geometry G;
   G.Sphere         = Mesh->OnSphere;
   G.Radius         = Mesh->SphereRadius.getValue();
   PassiveReal XMin = INFINITY, XMax = -INFINITY, YMin = INFINITY,
               YMax = -INFINITY;
   for (I4 C = 0; C < Mesh->NCellsOwned; ++C) {
      XMin = std::min(XMin, Mesh->XCellH(C).getValue());
      XMax = std::max(XMax, Mesh->XCellH(C).getValue());
      YMin = std::min(YMin, Mesh->YCellH(C).getValue());
      YMax = std::max(YMax, Mesh->YCellH(C).getValue());
   }
   G.XMin = -globalMax(-XMin);
   G.XMax = globalMax(XMax);
   G.YMin = -globalMax(-YMin);
   G.YMax = globalMax(YMax);
   return G;
}

// Taylor remainder test |J(eps) - J0 - eps Gd| against a noise estimate,
// and with UseCentral a central-difference fallback
struct TaylorVerdict {
   std::string Status; // slope fd noise central fail insensitive switched
   PassiveReal Slope = NAN, FdRel = INFINITY, Sigma = 0, Central = INFINITY;
};

TaylorVerdict
taylorCheck(PassiveReal J0, PassiveReal Gd, const std::vector<PassiveReal> &Eps,
            const std::vector<PassiveReal> &Jv, const std::vector<bool> &Sw,
            const std::vector<PassiveReal> &NEps,
            const std::vector<PassiveReal> &NJ, const std::vector<bool> &NSw,
            bool UseCentral, const std::vector<PassiveReal> &CEps,
            const std::vector<PassiveReal> &CJp,
            const std::vector<PassiveReal> &CJm) {
   const int Window        = 3;
   const PassiveReal Slope = 2.0, Tol = 0.2, Resolve = 10.0, FdRtol = 1e-6;
   TaylorVerdict V;
   const size_t NE = Eps.size();
   std::vector<PassiveReal> Rem(NE);
   for (size_t I = 0; I < NE; ++I)
      Rem[I] = std::abs(Jv[I] - J0 - Eps[I] * Gd);
   PassiveReal Sig = 0;
   for (size_t I = 0; I < NEps.size(); ++I) {
      const PassiveReal R = std::abs(NJ[I] - J0 - NEps[I] * Gd);
      if (!NSw[I] && std::isfinite(R))
         Sig = std::max(Sig, R);
   }
   const PassiveReal AJ = std::abs(J0);
   Sig = std::max(Sig, 4 * (std::nextafter(AJ, INFINITY) - AJ));
   std::vector<PassiveReal> Tail;
   for (size_t I = 0; I < NE; ++I)
      if (!Sw[I] && std::isfinite(Rem[I]))
         Tail.push_back(Rem[I]);
   if (Tail.size() >= static_cast<size_t>(Window)) {
      std::vector<PassiveReal> T(Tail.end() - Window, Tail.end());
      std::sort(T.begin(), T.end());
      if (T[0] > 0 && T[Window - 1] / T[0] < 5)
         Sig = std::max(Sig, T[(Window + 1) / 2 - 1]);
   }
   V.Sigma = Sig;
   std::vector<bool> Res(NE);
   for (size_t I = 0; I < NE; ++I)
      Res[I] = !Sw[I] && std::isfinite(Rem[I]) && Rem[I] > Resolve * Sig;
   PassiveReal MaxEG = 0;
   for (size_t I = 0; I < NE; ++I)
      MaxEG = std::max(MaxEG, std::abs(Eps[I] * Gd));
   if (!(MaxEG >= 1e3 * Sig)) {
      V.Status = "insensitive";
      return V;
   }
   int NoSw = 0;
   for (size_t I = 0; I < NE; ++I)
      NoSw += !Sw[I];
   if (NoSw < Window) {
      V.Status = "switched";
      return V;
   }
   for (size_t J = 0; J + Window <= NE; ++J) {
      bool All = true;
      for (int I = 0; I < Window; ++I)
         All = All && Res[J + I];
      if (!All)
         continue;
      PassiveReal MX = 0, MY = 0;
      for (int I = 0; I < Window; ++I) {
         MX += std::log(Eps[J + I]) / Window;
         MY += std::log(Rem[J + I]) / Window;
      }
      PassiveReal Num = 0, Den = 0;
      for (int I = 0; I < Window; ++I) {
         const PassiveReal DX = std::log(Eps[J + I]) - MX;
         Num += DX * (std::log(Rem[J + I]) - MY);
         Den += DX * DX;
      }
      const PassiveReal Sl = Num / Den;
      if (std::isnan(V.Slope) ||
          std::abs(Sl - Slope) < std::abs(V.Slope - Slope))
         V.Slope = Sl;
   }
   for (size_t I = 0; I < NE; ++I)
      if (!Sw[I])
         V.FdRel = std::min(V.FdRel, Rem[I] / std::abs(Eps[I] * Gd));
   // A remainder quadratic in e has slope 2 whatever g is: the slope tests g
   // only if e g exceeds the remainder at some step (FdRel < 1)
   const bool Quadratic =
       !std::isnan(V.Slope) && std::abs(V.Slope - Slope) <= Tol;
   if (Quadratic && V.FdRel < 1) {
      V.Status = "slope";
      return V;
   }
   if (V.FdRel <= FdRtol) {
      V.Status = "fd";
      return V;
   }
   bool AnyRes = false;
   for (bool B : Res)
      AnyRes = AnyRes || B;
   if (!AnyRes) {
      V.Status = "noise";
      return V;
   }
   const char *NotOk = Quadratic ? "unresolved" : "fail";
   V.Status          = NotOk;
   if (!UseCentral)
      return V;
   // Central differences (fallback)
   const size_t NC = CEps.size();
   std::vector<PassiveReal> Rel(NC), Bound(NC);
   PassiveReal SigJ = 0;
   for (size_t I = (NE > 4 ? NE - 4 : 0); I < NE; ++I)
      SigJ = std::max(SigJ, Rem[I]);
   for (size_t I = 0; I < NC; ++I) {
      Rel[I] = std::abs((CJp[I] - CJm[I]) / (2 * CEps[I]) - Gd) / std::abs(Gd);
      Bound[I]  = SigJ / (CEps[I] * std::abs(Gd));
      V.Central = std::min(V.Central, Rel[I]);
   }
   bool SlopeOk = false, AtNoise = false;
   for (size_t I = 0; I + 1 < NC; ++I) {
      const PassiveReal Sl =
          std::log(Rel[I] / Rel[I + 1]) / std::log(CEps[I] / CEps[I + 1]);
      SlopeOk = SlopeOk || std::abs(Sl - 2) <= 0.3;
   }
   for (size_t I = 0; I < NC; ++I)
      AtNoise =
          AtNoise || (Rel[I] <= std::max<PassiveReal>(2 * Bound[I], 1e-6) &&
                      Rel[I] <= 1e-3);
   const bool Ok =
       V.Central <= 1e-6 || (SlopeOk && V.Central <= 1e-4) || AtNoise;
   V.Status = Ok ? "central" : NotOk;
   return V;
}

// Point P at control Ct (direction and kind)
void useControl(Problem &P, const ControlSpec &Ct) {
   if (Ct.Forcing) {
      P.Cfg.Control = Ct.Name;
      P.FrcDir      = Ct.FDir;
      return;
   }
   P.Cfg.Control = Ct.Drag ? Ct.Name : "InitialState";
   if (!Ct.Drag)
      P.Dir = Ct.Dir;
}

// The forcing-field controls: per group, Gaussian on its arrays scaled by
// the group's largest value (no control if the field is zero)
void addForcingControls(const Problem &P, std::vector<ControlSpec> &Ctls,
                        I8 Seed) {
   for (const std::string &G : ForcingGroup) {
      PassiveReal Mx = 0;
      for (size_t J = 0; J < P.Frc.size(); ++J)
         if (P.FrcGroup[J] == G)
            Mx = std::max(Mx, arrayStats(P.Frc[J], P.Frc0[J], -1).AbsMax);
      if (Mx == 0)
         continue;
      ControlSpec C{G, "random", false, {}, true, {}};
      for (size_t J = 0; J < P.Frc.size(); ++J)
         C.FDir.push_back(P.FrcGroup[J] == G ? gaussField(P.Frc[J], P.Frc0[J],
                                                          Mx, -1, Seed + J)
                                             : HostVec(P.Frc0[J].size(), 0.0));
      Ctls.push_back(C);
   }
}

// The parameter-group controls active in this configuration (a group with a
// nonzero coefficient whose term is enabled)
void addParamControls(const Problem &P, std::vector<ControlSpec> &Ctls) {
   for (size_t K = 0; K < P.Coeff0.size(); ++K) {
      const std::string &G = ParamGroup[K];
      if (K > 0 && ParamGroup[K - 1] == G)
         continue; // first member of its group decides
      bool NonZero = false;
      for (size_t J = K; J < P.Coeff0.size() && ParamGroup[J] == G; ++J)
         NonZero = NonZero || P.Coeff0[J] != 0;
      if (NonZero && paramActive(G))
         Ctls.push_back({G, "scale", true, {}});
   }
}

std::vector<HostVec> zeroDirs(const Problem &P) {
   std::vector<HostVec> D;
   for (size_t J = 0; J < 3; ++J)
      D.emplace_back(P.C0[P.S.Control[J]].size(), 0.0);
   return D;
}

// Final state of a run from the initial state + Dir (h, u, tracers)
void runFrom(Problem &P, const std::vector<HostVec> &Dir) {
   ControlSpec C{"reference", "", false, Dir};
   useControl(P, C);
   primalRunV(P, 1.0);
}

// One family case: base run, gradients of every loss along every control,
// Taylor tests
void runCase(Problem &P, const std::string &Family, const std::string &Case,
             std::vector<LossSpec> Losses, std::vector<ControlSpec> Ctls,
             LogMode Log, const std::vector<PassiveReal> &EpsState,
             const std::vector<PassiveReal> &EpsParam, bool UseCentral,
             PassiveReal PrimalSec) {
   P.Losses              = std::move(Losses);
   const size_t NL       = P.Losses.size();
   const std::string Tag = fmt::format("family={} case={}", Family, Case);
   Switches Sw0;
   useControl(P, Ctls[0]);
   const std::vector<PassiveReal> J0 =
       primalRunV(P, 0.0, nullptr, nullptr, nullptr, &Sw0);
   {
      // The switch log of a repeated base run must match (determinism)
      Switches SwR;
      const auto JR = primalRunV(P, 0.0, nullptr, nullptr, nullptr, &SwR);
      PassiveReal D = 0;
      for (size_t Lk = 0; Lk < NL; ++Lk)
         D = std::max(D, std::abs(JR[Lk] - J0[Lk]));
      LOG_INFO("ADDriver: ADCHECK REPEAT {} J diff {:.3e} flips [{}]", Tag, D,
               flipString(countFlips(Sw0, SwR)));
   }
   for (size_t Lk = 0; Lk < NL; ++Lk)
      LOG_INFO("ADDriver: ADCHECK J {} loss={} J={:.16e}", Tag,
               P.Losses[Lk].Name, J0[Lk]);

   std::vector<std::vector<PassiveReal>> G(Ctls.size());
#ifdef OMEGA_AD_REVERSE
   P.AllControls     = true;
   const AdjResult R = adjointRunAll(P, PrimalSec);
   for (size_t Ic = 0; Ic < Ctls.size(); ++Ic) {
      useControl(P, Ctls[Ic]);
      for (size_t Lk = 0; Lk < NL; ++Lk)
         G[Ic].push_back(adjointDot(P, R, Lk));
   }
#else
   (void)PrimalSec;
   for (size_t Ic = 0; Ic < Ctls.size(); ++Ic) {
      useControl(P, Ctls[Ic]);
      G[Ic] = tangentRunV(P);
   }
#endif
   for (size_t Ic = 0; Ic < Ctls.size(); ++Ic)
      for (size_t Lk = 0; Lk < NL; ++Lk)
         LOG_INFO("ADDriver: ADCHECK GRAD {} control={} dir={} loss={} "
                  "g={:.16e}",
                  Tag, Ctls[Ic].Name, Ctls[Ic].DirName, P.Losses[Lk].Name,
                  G[Ic][Lk]);
   if (!P.Cfg.Taylor)
      return;

   const std::vector<PassiveReal> NEps{1e-10, 7e-11, 5e-11,
                                       3e-11, 2e-11, 1e-11};
   for (size_t Ic = 0; Ic < Ctls.size(); ++Ic) {
      bool AnyG = false;
      for (PassiveReal X : G[Ic])
         AnyG = AnyG || X != 0;
      if (!AnyG) {
         // e.g. the initial velocity of an analytic prescribed flow
         LOG_INFO("ADDriver: ADCHECK SKIP {} control={} dir={}: no effect on "
                  "any loss",
                  Tag, Ctls[Ic].Name, Ctls[Ic].DirName);
         continue;
      }
      useControl(P, Ctls[Ic]);
      const auto &Eps = Ctls[Ic].Drag ? EpsParam : EpsState;
      const std::vector<PassiveReal> CEps =
          Ctls[Ic].Drag
              ? std::vector<PassiveReal>{0.3, 0.1, 0.03, 0.01, 0.003}
              : std::vector<PassiveReal>(Eps.begin(), Eps.begin() + 5);
      auto runs = [&](const std::vector<PassiveReal> &E, PassiveReal Sign,
                      std::vector<std::vector<PassiveReal>> &Jr,
                      std::vector<bool> &SwR, std::vector<std::string> &Fl) {
         for (PassiveReal X : E) {
            Switches SwP;
            Jr.push_back(
                primalRunV(P, Sign * X, nullptr, nullptr, nullptr, &SwP));
            const SwitchFlips F = countFlips(Sw0, SwP);
            SwR.push_back(Log == LogMode::FCT    ? F.FCT > 0
                          : Log == LogMode::Vert ? F.Conv + F.OSBL + F.Shear > 0
                                                 : false);
            Fl.push_back(flipString(F));
         }
      };
      std::vector<std::vector<PassiveReal>> JE, JN, JM;
      std::vector<bool> SE, SN, SM;
      std::vector<std::string> FE, FN, FM;
      runs(Eps, 1.0, JE, SE, FE);
      runs(NEps, 1.0, JN, SN, FN);
      if (UseCentral)
         runs(CEps, -1.0, JM, SM, FM);
      for (size_t I = 0; I < Eps.size(); ++I)
         LOG_INFO("ADDriver: ADCHECK FLIPS {} control={} dir={} eps={:.1e} "
                  "[{}]",
                  Tag, Ctls[Ic].Name, Ctls[Ic].DirName, Eps[I], FE[I]);
      for (size_t Lk = 0; Lk < NL; ++Lk) {
         auto col = [Lk](const std::vector<std::vector<PassiveReal>> &M) {
            std::vector<PassiveReal> V;
            for (const auto &Row : M)
               V.push_back(Row[Lk]);
            return V;
         };
         const auto Jv = col(JE), Jn = col(JN), Jm = col(JM);
         std::vector<PassiveReal> Jp;
         for (PassiveReal X : CEps)
            for (size_t I = 0; I < Eps.size(); ++I)
               if (Eps[I] == X)
                  Jp.push_back(Jv[I]);
         const std::vector<bool> NoSwE(Eps.size(), false),
             NoSwN(NEps.size(), false);
         const TaylorVerdict V =
             taylorCheck(J0[Lk], G[Ic][Lk], Eps, Jv, SE, NEps, Jn, SN,
                         UseCentral, CEps, Jp, Jm);
         const TaylorVerdict V0 =
             taylorCheck(J0[Lk], G[Ic][Lk], Eps, Jv, NoSwE, NEps, Jn, NoSwN,
                         UseCentral, CEps, Jp, Jm);
         int NSwE = 0;
         for (bool B : SE)
            NSwE += B;
         LOG_INFO("ADDriver: ADCHECK CHECK {} control={} dir={} loss={} "
                  "status={} status_nolog={} slope={:.3f} fdrel={:.3e} "
                  "central={:.3e} sigma={:.2e} switched_eps={}/{} g={:.16e}",
                  Tag, Ctls[Ic].Name, Ctls[Ic].DirName, P.Losses[Lk].Name,
                  V.Status, V0.Status, V.Slope, V.FdRel, V.Central, V.Sigma,
                  NSwE, Eps.size(), G[Ic][Lk]);
         if (P.Cfg.TaylorTable) {
            const PassiveReal Gd = G[Ic][Lk];
            for (size_t I = 0; I < Eps.size(); ++I) {
               std::string Cd = "-";
               for (size_t K = 0; K < Jm.size(); ++K)
                  if (CEps[K] == Eps[I])
                     Cd = fmt::format(
                         "{:.3e}",
                         std::abs((Jv[I] - Jm[K]) / (2 * Eps[I]) - Gd) /
                             std::abs(Gd));
               LOG_INFO("ADDriver: ADCHECK TAYLOR {} control={} dir={} "
                        "loss={} eps={:.1e} dJ={:.6e} rem={:.3e} "
                        "rem/(e g)={:.3e} central={} switched={}",
                        Tag, Ctls[Ic].Name, Ctls[Ic].DirName, P.Losses[Lk].Name,
                        Eps[I], Jv[I] - J0[Lk],
                        std::abs(Jv[I] - J0[Lk] - Eps[I] * Gd),
                        std::abs(Jv[I] - J0[Lk] - Eps[I] * Gd) /
                            std::abs(Eps[I] * Gd),
                        Cd, SE[I] ? 1 : 0);
            }
         }
      }
   }
}

const std::vector<PassiveReal> EpsDefault{1e-3, 3e-4, 1e-4, 3e-5, 1e-5,
                                          3e-6, 1e-6, 3e-7, 1e-7};
const std::vector<PassiveReal> EpsFCT{1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6,
                                      3e-7, 1e-7, 3e-8, 1e-8, 3e-9, 1e-9};
const std::vector<PassiveReal> EpsParamSW{1.0,  3e-1, 1e-1, 3e-2, 1e-2,
                                          3e-3, 1e-3, 3e-4, 1e-4, 3e-5,
                                          1e-5, 3e-6, 1e-6};

// ssh range of the owned cells (current state)
PassiveReal sshRange() {
   auto *Mesh     = HorzMesh::getDefault();
   auto Ssh       = createHostMirrorCopy(VertCoord::getDefault()->SshCell);
   PassiveReal Mn = INFINITY, Mx = -INFINITY;
   for (I4 C = 0; C < Mesh->NCellsOwned; ++C) {
      Mn = std::min(Mn, Ssh(C).getValue());
      Mx = std::max(Mx, Ssh(C).getValue());
   }
   return globalMax(Mx) + globalMax(-Mn);
}

void familySW(Problem &P, PassiveReal Sec) {
   auto *Mesh         = HorzMesh::getDefault();
   auto *Dcmp         = Decomp::getDefault();
   StateRefs &S       = P.S;
   const ArrayRef &RH = S.All[S.Control[0]], &RU = S.All[S.Control[1]];
   const HostVec &H0 = P.C0[S.Control[0]], &U0 = P.C0[S.Control[1]];
   const I4 NOwn           = Mesh->NCellsOwned;
   const Geometry Geo      = geometry();
   const PassiveReal Range = sshRange();
   std::vector<LossSpec> L;
   L.push_back({"SshSquared", LossKind::SshSquared});
   L.push_back({"WeightedSum(u)",
                LossKind::WSu,
                0,
                gaussField(RU, U0, 1.0, -1, 31, true),
                {}});
   {
      // Misfit(ssh): reference from h perturbed by 1% of the ssh range
      std::vector<HostVec> D = zeroDirs(P);
      const LayerRange CL    = cellLayers();
      const PassiveReal Amp  = 0.01 * std::max<PassiveReal>(Range, 1e-3);
      for (size_t I = 0; I < H0.size(); ++I) {
         I4 IH, K, Var;
         RH.split(I, IH, K, Var);
         if (CL.active(IH, K) && K == CL.MinLayer(IH))
            D[0][I] = Amp * gauss(Dcmp->CellIDH(IH), 0, 500, 32);
      }
      runFrom(P, D);
      auto Ssh = createHostMirrorCopy(VertCoord::getDefault()->SshCell);
      LossSpec M{"Misfit(ssh)", LossKind::MisfitSsh};
      for (I4 C = 0; C < NOwn; ++C) {
         M.W.push_back(Mesh->AreaCellH(C).getValue() / P.GlobalArea);
         M.Ref.push_back(Ssh(C).getValue());
      }
      L.push_back(M);
   }
   {
      // RegionIntegral(ssh): time-integrated area-weighted ssh in a box
      LossSpec M{"RegionIntegral(ssh)", LossKind::TIWSssh};
      for (I4 C = 0; C < NOwn; ++C) {
         bool In;
         if (Geo.Sphere) {
            const PassiveReal Lat = Mesh->LatCellH(C).getValue() * 180 / M_PI;
            PassiveReal Lon =
                std::fmod(Mesh->LonCellH(C).getValue() * 180 / M_PI, 360.0);
            if (Lon < 0)
               Lon += 360;
            In = Lat >= 20 && Lat <= 50 && Lon >= 0 && Lon <= 60;
         } else {
            In = Mesh->XCellH(C).getValue() <=
                     Geo.XMin + 0.25 * (Geo.XMax - Geo.XMin) &&
                 Mesh->YCellH(C).getValue() <=
                     Geo.YMin + 0.25 * (Geo.YMax - Geo.YMin);
         }
         M.W.push_back(In ? Mesh->AreaCellH(C).getValue() / P.GlobalArea : 0.0);
      }
      L.push_back(M);
   }
   std::vector<ControlSpec> Ctls;
   {
      const Stats St = arrayStats(RH, H0, -1);
      ControlSpec C{"initial h", "random", false, zeroDirs(P)};
      C.Dir[0] = gaussField(
          RH, H0,
          std::max<PassiveReal>(Range, 1e-4 * (St.N > 0 ? St.Sum / St.N : 0)),
          -1, 33);
      Ctls.push_back(C);
   }
   {
      ControlSpec C{"initial u", "random", false, zeroDirs(P)};
      C.Dir[1] = gaussField(
          RU, U0, std::max<PassiveReal>(arrayStats(RU, U0, -1).AbsMax, 0.01),
          -1, 34);
      Ctls.push_back(C);
   }
   addParamControls(P, Ctls);
   addForcingControls(P, Ctls, 35);
   runCase(P, "SW", "-", L, Ctls, LogMode::None, EpsDefault, EpsParamSW, true,
           Sec);
}

void familyThreeD(Problem &P, PassiveReal Sec) {
   auto *Mesh         = HorzMesh::getDefault();
   auto *Dcmp         = Decomp::getDefault();
   StateRefs &S       = P.S;
   const ArrayRef &RU = S.All[S.Control[1]], &RT = S.All[S.Control[2]];
   const HostVec &U0 = P.C0[S.Control[1]], &T0 = P.C0[S.Control[2]];
   const I4 NOwn = Mesh->NCellsOwned;
   std::vector<LossSpec> L;
   L.push_back({"SshSquared", LossKind::SshSquared});
   L.push_back({"WeightedSum(T)",
                LossKind::WST,
                0,
                gaussField(RT, T0, 1.0, -1, 41, true),
                {}});
   {
      LossSpec M{"Misfit(u)", LossKind::MisfitU, 0,
                 gaussField(RU, U0, 1.0, -1, 42, true),
                 gaussField(RU, U0, 0.01, -1, 43)};
      for (size_t I = 0; I < U0.size(); ++I) {
         M.W[I] = std::abs(M.W[I]);
         M.Ref[I] += U0[I];
      }
      L.push_back(M);
   }
   {
      LossSpec M{"RegionTracerContent(T)", LossKind::RegionT, 0};
      for (I4 C = 0; C < NOwn; ++C)
         M.W.push_back(weight(Dcmp->CellIDH(C), 0, 400) < 1.0 ? 1.0 : 0.0);
      L.push_back(M);
   }
   {
      LossSpec M{"TimeIntegrated(WeightedSum(ssh))", LossKind::TIWSssh};
      for (I4 C = 0; C < NOwn; ++C)
         M.W.push_back(gauss(Dcmp->CellIDH(C), 0, 300, 44));
      L.push_back(M);
   }
   // the controls, with directions drawn from seeds offset by Off
   auto controls = [&](I8 Off) {
      std::vector<ControlSpec> Ctls;
      {
         ControlSpec C{"initial T", "scaled", false, zeroDirs(P)};
         C.Dir[2] = kField(RT, T0, -1, 45 + Off);
         Ctls.push_back(C);
      }
      {
         ControlSpec C{"initial u", "scaled", false, zeroDirs(P)};
         C.Dir[1] = kField(RU, U0, -1, 46 + Off);
         Ctls.push_back(C);
      }
      addParamControls(P, Ctls);
      addForcingControls(P, Ctls, 47 + Off);
      return Ctls;
   };
   if (!P.Cfg.DirPerLoss) {
      runCase(P, "ThreeD", "-", L, controls(0), LogMode::Vert, EpsDefault,
              EpsDefault, false, Sec);
      return;
   }
   // a new direction per loss: one case per loss
   for (size_t Lk = 0; Lk < L.size(); ++Lk)
      runCase(P, "ThreeD", "-", {L[Lk]}, controls(100 * (Lk + 1)),
              LogMode::Vert, EpsDefault, EpsDefault, false, Sec);
}

// Partner of tracer La related to it by T_Lb = A T_La^2 + B in the state X
// (least squares over the owned active entries; a partner if the largest
// residual is below 1e-12 and |A| > 1e-3; Temperature and Salinity are not
// partners). Returns Lb or -1.
I4 corrPartner(const ArrayRef &RT, const HostVec &X, I4 La, I4 NTr,
               PassiveReal &A, PassiveReal &B) {
   const LayerRange Rng = cellLayers();
   auto entry        = [&](I4 L, size_t I) { return I + L * (X.size() / NTr); };
   const size_t NPer = X.size() / NTr;
   for (I4 Lb = 0; Lb < NTr; ++Lb) {
      std::string Name;
      Tracers::getName(Name, Lb);
      if (Lb == La || Name.rfind("Temperature", 0) == 0 ||
          Name.rfind("Salinity", 0) == 0)
         continue;
      // normal equations of min sum (q - a p^2 - b)^2
      PassiveReal S[5] = {0, 0, 0, 0, 0}; // p^4, p^2, n, p^2 q, q
      for (size_t I = 0; I < NPer; ++I) {
         I4 IH, K, V;
         RT.split(entry(La, I), IH, K, V);
         const PassiveReal Pv = X[entry(La, I)], Qv = X[entry(Lb, I)];
         if (!Rng.owned(IH, K) || !isData(Pv) || !isData(Qv))
            continue;
         S[0] += Pv * Pv * Pv * Pv;
         S[1] += Pv * Pv;
         S[2] += 1;
         S[3] += Pv * Pv * Qv;
         S[4] += Qv;
      }
      for (auto &V : S)
         V = globalSum(V);
      const PassiveReal Det = S[0] * S[2] - S[1] * S[1];
      if (S[2] == 0 ||
          Det <= TinyReal * std::max<PassiveReal>(1.0, S[0] * S[2]))
         continue;
      const PassiveReal Av = (S[3] * S[2] - S[1] * S[4]) / Det;
      const PassiveReal Bv = (S[0] * S[4] - S[1] * S[3]) / Det;
      PassiveReal Res      = 0;
      for (size_t I = 0; I < NPer; ++I) {
         I4 IH, K, V;
         RT.split(entry(La, I), IH, K, V);
         const PassiveReal Pv = X[entry(La, I)], Qv = X[entry(Lb, I)];
         if (!Rng.owned(IH, K) || !isData(Pv) || !isData(Qv))
            continue;
         Res = std::max(Res, std::abs(Qv - (Av * Pv * Pv + Bv)));
      }
      Res = globalMax(Res);
      if (Res < 1e-12 && std::abs(Av) > 1e-3) {
         A = Av;
         B = Bv;
         LOG_INFO("ADDriver: ADCHECK correlated: {} = {:.6f} T_{}^2 + {:.6f} "
                  "(residual {:.1e})",
                  Name, Av, La, Bv, Res);
         return Lb;
      }
   }
   return -1;
}

void familyTracer(Problem &P, PassiveReal Sec) {
   auto *Mesh         = HorzMesh::getDefault();
   auto *Dcmp         = Decomp::getDefault();
   StateRefs &S       = P.S;
   const ArrayRef &RU = S.All[S.Control[1]], &RT = S.All[S.Control[2]];
   const HostVec &U0 = P.C0[S.Control[1]], &T0 = P.C0[S.Control[2]];
   const I4 NOwn      = Mesh->NCellsOwned;
   const I4 NTr       = Tracers::getNumTracers();
   const Geometry Geo = geometry();
   const bool HasFCT  = Tendencies::getDefault()->TracerHorzAdv.FCT;
   const PassiveReal LScale =
       Geo.Sphere ? 2 * Geo.Radius
                  : (Geo.XMax - Geo.XMin) + (Geo.YMax - Geo.YMin);
   const PassiveReal Rad =
       Geo.Sphere ? 0.35 * Geo.Radius : 0.125 * (Geo.XMax - Geo.XMin);
   const auto &XC = Mesh->XCellH, &YC = Mesh->YCellH, &ZC = Mesh->ZCellH;
   const auto &XE = Mesh->XEdgeH, &YE = Mesh->YEdgeH, &ZE = Mesh->ZEdgeH;
   const bool YInv  = P.Cfg.YInvariant;
   const I4 NTrUsed = std::min(NTr, P.Cfg.MaxTracers);
   for (I4 Lt = 0; Lt < NTrUsed; ++Lt) {
      const Stats St = arrayStats(RT, T0, Lt);
      if (St.N == 0 || St.Max == St.Min)
         continue; // constant tracer: nothing is transported
      std::string Name;
      Tracers::getName(Name, Lt);
      const PassiveReal Bg = backgroundValue(RT, T0, Lt);
      // Region: cells within Rad of the column of the largest final anomaly
      P.Losses = {{"Single", LossKind::Single}};
      runFrom(P, zeroDirs(P));
      PassiveReal Center[3] = {0, 0, 0};
      {
         auto Tr             = createHostMirrorCopy(Tracers::getAll(0));
         const LayerRange CL = cellLayers();
         struct {
            double V;
            int R;
         } Loc{-1.0, 0}, Glob;
         MPI_Comm_rank(MPI_COMM_WORLD, &Loc.R);
         I4 IBest = -1;
         for (I4 C = 0; C < NOwn; ++C)
            for (I4 K = CL.MinLayer(C); K <= CL.MaxLayer(C); ++K) {
               const PassiveReal V = Tr(Lt, C, K).getValue();
               if (isData(V) && std::abs(V - Bg) > Loc.V) {
                  Loc.V = std::abs(V - Bg);
                  IBest = C;
               }
            }
         MPI_Allreduce(&Loc, &Glob, 1, MPI_DOUBLE_INT, MPI_MAXLOC,
                       MPI_COMM_WORLD);
         PassiveReal Mine[3] = {0, 0, 0};
         if (Glob.R == Loc.R && IBest >= 0) {
            Mine[0] = XC(IBest).getValue();
            Mine[1] = YC(IBest).getValue();
            Mine[2] = ZC(IBest).getValue();
         }
         MPI_Allreduce(Mine, Center, 3, MPI_PASSIVE, MPI_SUM, MPI_COMM_WORLD);
      }
      LossSpec Region{"Region", LossKind::RegionT, Lt};
      {
         PassiveReal Sum = 0;
         const PassiveReal CN =
             std::sqrt(Center[0] * Center[0] + Center[1] * Center[1] +
                       Center[2] * Center[2]);
         for (I4 C = 0; C < NOwn; ++C) {
            PassiveReal Dist;
            if (Geo.Sphere) {
               const PassiveReal Dot = (XC(C).getValue() * Center[0] +
                                        YC(C).getValue() * Center[1] +
                                        ZC(C).getValue() * Center[2]) /
                                       (CN * Geo.Radius);
               Dist = Geo.Radius * std::acos(std::max<PassiveReal>(
                                       -1.0, std::min<PassiveReal>(1.0, Dot)));
            } else {
               Dist = std::abs(XC(C).getValue() - Center[0]);
            }
            const PassiveReal W =
                Dist <= Rad ? Mesh->AreaCellH(C).getValue() : 0.0;
            Region.W.push_back(W);
            Sum += W;
         }
         Sum = globalSum(Sum);
         for (auto &W : Region.W)
            W /= Sum;
      }
      // Misfit: reference run whose initial anomaly is 5% larger
      LossSpec Misfit{"Misfit", LossKind::MisfitTr, Lt};
      {
         std::vector<HostVec> D = zeroDirs(P);
         D[2] = fieldOf(RT, T0, Lt, false, [&](PassiveReal X, I4, I8, I4, I4) {
            return 0.05 * (X - Bg);
         });
         runFrom(P, D);
         Misfit.Ref = RT.get();
         for (I4 C = 0; C < NOwn; ++C)
            Misfit.W.push_back(Mesh->AreaCellH(C).getValue() / P.GlobalArea);
      }
      // Correlated tracers: the departure of the partner from the initial
      // relation, area-weighted (CorrMix)
      PassiveReal CA = 0, CB = 0;
      const I4 Lb = corrPartner(RT, T0, Lt, NTr, CA, CB);
      std::vector<LossSpec> Losses{Region, Misfit};
      if (Lb >= 0) {
         LossSpec M{"CorrMix", LossKind::CorrMix, Lt};
         M.Tracer2 = Lb;
         M.A       = CA;
         M.B       = CB;
         for (I4 C = 0; C < NOwn; ++C)
            M.W.push_back(Mesh->AreaCellH(C).getValue() / P.GlobalArea);
         Losses.push_back(M);
      }
      // Controls: initial tracer and initial velocity, random and shape
      std::vector<ControlSpec> Ctls;
      {
         ControlSpec C{"initial " + Name, "random", false, zeroDirs(P)};
         C.Dir[2] =
             gaussField(RT, T0,
                        std::max<PassiveReal>({St.Max - St.Min,
                                               PassiveReal(1e-3) * St.AbsMax,
                                               PassiveReal(1e-12)}),
                        Lt, 51 + Lt);
         Ctls.push_back(C);
      }
      {
         ControlSpec C{"initial " + Name, "shape", false, zeroDirs(P)};
         if (YInv) {
            // r a smooth random function of the initial value itself
            std::mt19937_64 Gen(61 + Lt);
            std::uniform_real_distribution<PassiveReal> U(0.0, 1.0);
            PassiveReal A[3], Ph[3];
            for (int I = 0; I < 3; ++I)
               A[I] = 2 * M_PI * (1 + 2 * U(Gen));
            for (int I = 0; I < 3; ++I)
               Ph[I] = 2 * M_PI * U(Gen);
            const PassiveReal Lo = St.Min, Sc = std::max<PassiveReal>(
                                               St.Max - St.Min, TinyReal);
            C.Dir[2] =
                fieldOf(RT, T0, Lt, false, [&](PassiveReal X, I4, I8, I4, I4) {
                   PassiveReal R = 0;
                   for (int I = 0; I < 3; ++I)
                      R += std::sin(A[I] * (X - Lo) / Sc + Ph[I]) / 3;
                   return (X - Bg) * (1 + 0.5 * R);
                });
         } else {
            const SmoothField F(LScale, 71 + Lt);
            PassiveReal FMax = 0;
            for (I4 Cc = 0; Cc < NOwn; ++Cc)
               FMax = std::max(FMax,
                               std::abs(F(XC(Cc).getValue(), YC(Cc).getValue(),
                                          ZC(Cc).getValue())));
            FMax     = std::max<PassiveReal>(globalMax(FMax), TinyReal);
            C.Dir[2] = fieldOf(
                RT, T0, Lt, false, [&](PassiveReal X, I4 IH, I8, I4, I4) {
                   const PassiveReal R = F(XC(IH).getValue(), YC(IH).getValue(),
                                           ZC(IH).getValue()) /
                                         FMax;
                   return (X - Bg) * (1 + 0.5 * R);
                });
         }
         Ctls.push_back(C);
      }
      {
         ControlSpec C{"initial u", "random", false, zeroDirs(P)};
         C.Dir[1] = gaussField(
             RU, U0, std::max<PassiveReal>(arrayStats(RU, U0, -1).AbsMax, 0.01),
             -1, 52);
         Ctls.push_back(C);
      }
      {
         ControlSpec C{"initial u", "shape", false, zeroDirs(P)};
         const SmoothField F(LScale, 81);
         PassiveReal FMax = 0;
         for (I4 E = 0; E < Mesh->NEdgesOwned; ++E)
            FMax = std::max(FMax, std::abs(F(XE(E).getValue(),
                                             YInv ? 0.0 : YE(E).getValue(),
                                             ZE(E).getValue())));
         FMax = std::max<PassiveReal>(globalMax(FMax), TinyReal);
         C.Dir[1] =
             fieldOf(RU, U0, -1, false, [&](PassiveReal X, I4 IH, I8, I4, I4) {
                const PassiveReal R =
                    F(XE(IH).getValue(), YInv ? 0.0 : YE(IH).getValue(),
                      ZE(IH).getValue()) /
                    FMax;
                return X * (1 + 0.5 * R);
             });
         Ctls.push_back(C);
      }
      if (Lb >= 0) {
         // Tied: tracer Lt along its shape direction d, the partner along
         // the tangent of the relation, 2 A T_Lt d (the gradient is then
         // g_Lt + 2 A T_Lt g_Lb, by the chain rule)
         std::string NameB;
         Tracers::getName(NameB, Lb);
         ControlSpec C{"tied " + Name + "+" + NameB, "shape", false,
                       Ctls[1].Dir};
         const size_t NPer = T0.size() / NTr;
         for (size_t I = 0; I < NPer; ++I) {
            const size_t Ia = I + Lt * NPer, Ib = I + Lb * NPer;
            C.Dir[2][Ib] = 2 * CA * T0[Ia] * C.Dir[2][Ia];
         }
         Ctls.push_back(C);
      }
      FCTLogTracer  = Lt;
      FCTLogTracer2 = Lb;
      FCTLogOn      = HasFCT;
      runCase(P, "Tracer", Name, Losses, Ctls,
              HasFCT ? LogMode::FCT : LogMode::None,
              HasFCT ? EpsFCT : EpsDefault, EpsDefault, true, Sec);
      FCTLogOn      = false;
      FCTLogTracer2 = -1;
   }
}

void checkSuite(Problem &P, PassiveReal Sec) {
   std::string F = P.Cfg.Family;
   if (F == "Auto")
      F = "ThreeD";
   LOG_INFO("ADDriver: ADCHECK family {} ({} steps)", F, P.Cfg.NSteps);
   if (F == "SW")
      familySW(P, Sec);
   else if (F == "Tracer")
      familyTracer(P, Sec);
   else
      familyThreeD(P, Sec);
   P.Losses = {{"Single", LossKind::Single}};
   setControl(P, 0.0);
}

} // namespace

//------------------------------------------------------------------------------
int main(int argc, char **argv) {

#if defined(_GNU_SOURCE) && !defined(__APPLE__)
   // As in the standalone driver's CoDiPack build
   if (std::getenv("OMEGA_NO_FPE_TRAP") == nullptr &&
       -1 == feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW))
      std::cerr << "error when trying to trap floating-point exceptions"
                << std::endl;
#endif

   AMPI_Init(&argc, &argv);
   mpiTypes = new MpiTypes;
   Kokkos::initialize();
   Pacer::initialize(MPI_COMM_WORLD);
   Pacer::setPrefix("Omega:");
   int Err = 0;
   {
      Err = OMEGA::ocnInit(MPI_COMM_WORLD);
      if (Err != 0)
         ABORT_ERROR("ADDriver: error initializing Omega");

      Problem P;
      P.Cfg = readADConfig();
      P.S   = stateRefs();
      P.C0  = saveState(P.S);
      P.T0  = TimeStepper::getDefault()->getClock()->getCurrentTime();
      for (Real *X : paramCoeffs()) {
#ifdef OMEGA_AD_FORWARD
         // remove the hard-wired seed set in Tendencies::readConfig
         X->setGradient(0.0);
#endif
         P.Coeff0.push_back(X->getValue());
      }
      for (size_t J = 0; J < 3; ++J)
         P.Dir.push_back(
             initialDirection(P.S.All[P.S.Control[J]], P.C0[P.S.Control[J]]));
      P.Frc  = forcingRefs(P.FrcGroup);
      P.Frc0 = saveState(StateRefs{P.Frc, {}});
      if (isForcingGroup(P.Cfg.Control)) {
         std::vector<ControlSpec> Fc;
         addForcingControls(P, Fc, 35);
         auto It = std::find_if(Fc.begin(), Fc.end(), [&](const auto &C) {
            return C.Name == P.Cfg.Control;
         });
         if (It == Fc.end())
            ABORT_ERROR("ADDriver: Control {} needs its forcing term enabled "
                        "and a nonzero field",
                        P.Cfg.Control);
         P.FrcDir = It->FDir;
      }
      {
         auto *Mesh    = HorzMesh::getDefault();
         PassiveReal A = 0;
         for (I4 I = 0; I < Mesh->NCellsOwned; ++I)
            A += Mesh->AreaCellH(I).getValue();
         P.GlobalArea = globalSum(A);
      }
      LOG_INFO("ADDriver: {} steps, loss {}, control {}{}", P.Cfg.NSteps,
               P.Cfg.Loss, P.Cfg.Control,
               P.Cfg.Control == "BottomDragCoeff"
                   ? fmt::format(" (explicit {}, implicit {})", P.Coeff0[0],
                                 P.Coeff0[1])
               : isParamGroup(P.Cfg.Control)
                   ? fmt::format(" ({})",
                                 [&] {
                                    std::string V;
                                    for (size_t K = 0; K < P.Coeff0.size(); ++K)
                                       if (ParamGroup[K] == P.Cfg.Control)
                                          V += fmt::format("{} ", P.Coeff0[K]);
                                    return V;
                                 }())
                   : std::string(""));

      if (P.Cfg.Check == "Suite") {
         FCTLogOn                           = false;
         TracerHorzAdvOnCell::SwitchLogHook = fctSwitchHook;
         PassiveReal Sec                    = 0;
         primalRun(P, 0.0, nullptr, nullptr, &Sec);
         checkSuite(P, Sec);
         TracerHorzAdvOnCell::SwitchLogHook = nullptr;
         setControl(P, 0.0);
         TimeStepper::getDefault()->getClock()->setCurrentTime(P.T0);
         LOG_INFO("ADDriver: done");
         Err = OMEGA::ocnFinalize(P.T0);
      } else {
         PassiveReal PrimalSec = 0;
         Switches Sw0, SwP, SwM;
         const PassiveReal J0 =
             primalRun(P, 0.0, nullptr, nullptr, &PrimalSec, &Sw0);
         LOG_INFO("ADDriver: J = {:.16e} (primal {:.3e} s per step)", J0,
                  PrimalSec);
         {
            // The switch log of a repeated base run must match (determinism)
            Switches SwR;
            const PassiveReal JR =
                primalRun(P, 0.0, nullptr, nullptr, nullptr, &SwR);
            LOG_INFO("ADDriver: repeated base run: J diff {:.3e}, flips [{}]; "
                     "N^2 exactly at the convective trigger: {} (all steps)",
                     JR - J0, flipString(countFlips(Sw0, SwR)),
                     globalSum(Sw0.ConvTies));
         }

#ifdef OMEGA_AD_FORWARD
         const PassiveReal Dot = tangentRun(P);
         LOG_INFO("ADDriver: forward: dJ/dd = {:.16e}", Dot);
#else
         const PassiveReal Dot = adjointRun(P, PrimalSec);
         LOG_INFO("ADDriver: reverse: <grad J, d> = {:.16e}", Dot);
#endif

         // Central finite differences. The one-sided differences are reported
         // too: where the loss has a kink at x0 (e.g. a limiter tie), the
         // central difference converges to the mean of the two one-sided
         // derivatives, AD to one of them (or to neither, at a tie)
         PassiveReal Best = INFINITY, BestFwd = INFINITY, BestBwd = INFINITY;
         auto rel = [Dot](PassiveReal X) {
            return std::abs(X - Dot) /
                   std::max<PassiveReal>(std::abs(Dot), TinyReal);
         };
         // Taylor test along d: the remainder |J(x0 + e d) - J0 - e g| (g the
         // AD directional derivative) is O(e^2) where J is smooth and no switch
         // flips; the observed order is from consecutive step sizes
         PassiveReal PrevE = 0, PrevRP = 0, PrevRM = 0;
         for (R8 E : P.Cfg.FDEpsilons) {
            const PassiveReal JP =
                primalRun(P, E, nullptr, nullptr, nullptr, &SwP);
            const PassiveReal JM =
                primalRun(P, -E, nullptr, nullptr, nullptr, &SwM);
            const PassiveReal RP = std::abs(JP - J0 - E * Dot);
            const PassiveReal RM = std::abs(JM - J0 + E * Dot);
            const SwitchFlips FP = countFlips(Sw0, SwP),
                              FM = countFlips(Sw0, SwM);
            std::string Order    = "";
            if (PrevE > 0 && RP > 0 && RM > 0 && PrevRP > 0 && PrevRM > 0)
               Order = fmt::format(", order +{:.2f} -{:.2f}",
                                   std::log(PrevRP / RP) / std::log(PrevE / E),
                                   std::log(PrevRM / RM) / std::log(PrevE / E));
            LOG_INFO(
                "ADDriver: Taylor eps {:.0e}: remainder +{:.3e} -{:.3e}{}; "
                "flips + [{}] - [{}]",
                E, RP, RM, Order, flipString(FP), flipString(FM));
            PrevE                = E;
            PrevRP               = RP;
            PrevRM               = RM;
            const PassiveReal FD = (JP - JM) / (2 * E);
            const PassiveReal Fw = (JP - J0) / E, Bw = (J0 - JM) / E;
            Best    = std::min(Best, rel(FD));
            BestFwd = std::min(BestFwd, rel(Fw));
            BestBwd = std::min(BestBwd, rel(Bw));
            LOG_INFO("ADDriver: FD eps {:.0e}: dJ/dd = {:.16e}, rel diff to AD "
                     "{:.3e} (one-sided: forward {:.3e}, backward {:.3e})",
                     E, FD, rel(FD), rel(Fw), rel(Bw));
         }
         LOG_INFO("ADDriver: best FD agreement {:.3e} (one-sided: forward "
                  "{:.3e}, backward {:.3e})",
                  Best, BestFwd, BestBwd);

         // Leave the model in its initialized state
         setControl(P, 0.0);
         TimeStepper::getDefault()->getClock()->setCurrentTime(P.T0);
         LOG_INFO("ADDriver: done");
         Err = OMEGA::ocnFinalize(P.T0);
      } // Single
   }
   Pacer::finalize();
   Kokkos::finalize();
   AMPI_Barrier(MPI_COMM_WORLD);
   delete mpiTypes;
   AMPI_Finalize();
   return Err;
}

//===----------------------------------------------------------------------===//
