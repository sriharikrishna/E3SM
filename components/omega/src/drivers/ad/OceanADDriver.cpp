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
//    trigger, KPP boundary-layer index, upwind direction) each perturbed run flipped relative to the base run.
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
//               scaled together)
//   FDEpsilons: step sizes for the central differences
//               (default [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8])
//
//===----------------------------------------------------------------------===//

#include "Config.h"
#include "Eos.h"
#include "KPPMix.h"
#include "DataTypes.h"
#include "Decomp.h"
#include "HorzMesh.h"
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
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifndef USE_CODIPACK
#error "The AD driver requires a CoDiPack build (USE_CODIPACK)"
#endif

using namespace OMEGA;

namespace {

using HostVec = std::vector<PassiveReal>;
#ifdef OMEGA_AD_REVERSE
using IdVec = std::vector<Real::Identifier>;
#endif

PassiveReal globalSum(PassiveReal X) {
   PassiveReal Y = 0;
   MPI_Allreduce(&X, &Y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
   return Y;
}

PassiveReal globalMax(PassiveReal X) {
   PassiveReal Y = 0;
   MPI_Allreduce(&X, &Y, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
   return Y;
}

// Deterministic number in [0.5, 1.5) from a global index, layer and variable,
// so directions and weights do not depend on the decomposition
PassiveReal weight(I8 GlobalID, I8 K, I8 Var) {
   const PassiveReal S =
       std::sin(GlobalID * 12.9898 + K * 78.233 + Var * 37.719) * 43758.5453;
   return 0.5 + (S - std::floor(S));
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
   bool owned(I4 IHoriz, I4 K) const { return IHoriz < NOwned && active(IHoriz, K); }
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
   std::function<HostVec()> get;               // values
   std::function<void(const HostVec &)> set;   // passive values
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
         S.All.push_back(makeRef("NormalBaroclinicVelocity" + Lv, true, 3,
                                 [State, L]() {
                                    return State->getNormalBaroclinicVelocity(L);
                                 }));
         S.All.push_back(makeRef("NormalBarotropicVelocity" + Lv, true, 4,
                                 [State, L]() {
                                    return State->getNormalBarotropicVelocity(L);
                                 }));
         S.All.push_back(makeRef("BarotropicPressureAnomaly" + Lv, false, 5,
                                 [State, L]() {
                                    return State->getBarotropicPressureAnomaly(L);
                                 }));
      }
   }
   return S;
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

// Number of entries of A and B whose bits differ (both NaN counts as equal)
size_t countDiffs(const HostVec &A, const HostVec &B, PassiveReal &MaxAbs) {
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
//           vertical mixing is applied)
//   OSBL:   KPP boundary-layer index, per cell
// (The FCT limiter factors are not logged: they are internal to the
// advection term.)
//   Upwind: sign of the normal velocity, per edge and layer (a kink of the
//           upwind/third-order fluxes; its effect is small where |u| ~ 0)
struct Switches {
   std::vector<int> Conv, OSBL, Upwind;
   PassiveReal ConvTies = 0; // entries with N^2 exactly at the trigger
   void clear() {
      Conv.clear();
      ConvTies = 0;
      OSBL.clear();
      Upwind.clear();
   }
};

void captureSwitches(Switches &Sw) {
   const LayerRange CL = cellLayers(), EL = edgeLayers();
   auto *VM            = VertMix::getInstance();
   const auto &Conv    = VM->ComputeVertMixConv;
   auto *Tend = Tendencies::getDefault();
   // Convective mixing acts only if vertical mixing is applied
   if (Conv.Enabled &&
       (Tend->VelVertMixTendencyEnable || Tend->TracerVertMixTendencyEnable)) {
      auto N2 = createHostMirrorCopy(Eos::getInstance()->BruntVaisalaFreqSq);
      const PassiveReal Trig = passive(Conv.ConvTriggerBVF);
      for (I4 I = 0; I < CL.NOwned; ++I)
         for (I4 K = CL.MinLayer(I); K <= CL.MaxLayer(I); ++K)
         {
            Sw.Conv.push_back(N2(I, K).getValue() < Trig);
            Sw.ConvTies += (N2(I, K).getValue() == Trig);
         }
   }
   auto *KPP = KPPMix::getInstance();
   if (KPP && KPP->Enabled && KPP->OSBLDepthIndex.size() > 0) {
      auto Idx = createHostMirrorCopy(KPP->OSBLDepthIndex);
      for (I4 I = 0; I < CL.NOwned; ++I)
         Sw.OSBL.push_back(Idx(I));
   }
   auto U = createHostMirrorCopy(OceanState::getDefault()->getNormalVelocity(0));
   for (I4 I = 0; I < EL.NOwned; ++I)
      for (I4 K = EL.MinLayer(I); K <= EL.MaxLayer(I); ++K) {
         const PassiveReal V = U(I, K).getValue();
         Sw.Upwind.push_back(V > 0 ? 1 : (V < 0 ? -1 : 0));
      }
}

// Global number of entries that differ between two switch logs, per kind
struct SwitchFlips {
   PassiveReal Conv = 0, OSBL = 0, Upwind = 0;
};

SwitchFlips countFlips(const Switches &A, const Switches &B) {
   auto Diff = [](const std::vector<int> &X, const std::vector<int> &Y) {
      PassiveReal N = 0;
      for (size_t I = 0; I < std::min(X.size(), Y.size()); ++I)
         N += (X[I] != Y[I]);
      N += std::max(X.size(), Y.size()) - std::min(X.size(), Y.size());
      return globalSum(N);
   };
   return {Diff(A.Conv, B.Conv), Diff(A.OSBL, B.OSBL),
           Diff(A.Upwind, B.Upwind)};
}

std::string flipString(const SwitchFlips &F) {
   return fmt::format("conv {} osbl {} upwind {}", F.Conv, F.OSBL, F.Upwind);
}

//------------------------------------------------------------------------------
// Configuration

struct ADConfig {
   I4 NSteps           = 3;
   std::string Loss    = "SshSquared";
   I4 LossTracer       = 0;
   std::string Control = "InitialState";
   std::vector<R8> FDEpsilons{1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8};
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
   if (C.Loss != "SshSquared" && C.Loss != "TracerContent" &&
       C.Loss != "WeightedSum")
      ABORT_ERROR("ADDriver: unknown Loss {}", C.Loss);
   if (C.Control != "InitialState" && C.Control != "BottomDragCoeff")
      ABORT_ERROR("ADDriver: unknown Control {}", C.Control);
   return C;
}

//------------------------------------------------------------------------------
// Loss: this task's part of J (owned cells/edges only), as an active Real so
// that it carries the tangent (forward) or is on the tape (reverse). J is the
// sum over tasks.

Real localLoss(const ADConfig &C, PassiveReal GlobalArea) {
   auto *Mesh        = HorzMesh::getDefault();
   OceanState *State = OceanState::getDefault();
   const auto Area   = Mesh->AreaCellH;
   const LayerRange CL = cellLayers();
   Real L = 0.0;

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

// The drag coefficients controlled together by Control: BottomDragCoeff
std::vector<Real *> dragCoeffs() {
   return {&Tendencies::getDefault()->ExplicitBottomDrag.Coeff,
           &VertMix::getInstance()->VelVertMixSetup.BottomDragCoeff};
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

struct Problem {
   ADConfig Cfg;
   StateRefs S;
   Checkpoint C0;              // state after initialization
   std::vector<HostVec> Dir;   // initial-state direction, per S.Control
   std::vector<PassiveReal> Coeff0; // drag coefficients at the start
   TimeInstant T0;
   PassiveReal GlobalArea = 0;
};

// Set the control x0 + Eps * d (passive). Initial state: both time levels of
// h, u, tracers get the level-0 values (as a fresh start); other prognostic
// arrays are restored from the initialization and rederived by
// prepareFirstStep.
void setControl(const Problem &P, PassiveReal Eps) {
   restoreState(P.S, P.C0);
   auto Coeffs = dragCoeffs();
   for (size_t J = 0; J < Coeffs.size(); ++J)
      *Coeffs[J] = P.Coeff0[J];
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
         *Coeffs[J] = P.Coeff0[J] * (1.0 + Eps);
   }
}

// Passive run of NSteps from the control x0 + Eps d; returns J. Optionally
// stores the state at the start of every step and the times, and the mean
// time per step.
PassiveReal primalRun(const Problem &P, PassiveReal Eps,
                      std::vector<Checkpoint> *Saved   = nullptr,
                      std::vector<TimeInstant> *Times  = nullptr,
                      PassiveReal *StepSeconds         = nullptr,
                      Switches *Sw                     = nullptr) {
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
   const double Start = MPI_Wtime();
   for (I4 N = 0; N < P.Cfg.NSteps; ++N) {
      if (Saved) {
         Saved->push_back(saveState(P.S));
         Times->push_back(Clk->getCurrentTime());
      }
      TimeInstant Time = Clk->getCurrentTime();
      Stepper->doStep(State, Time);
      if (Sw)
         captureSwitches(*Sw);
   }
   if (StepSeconds)
      *StepSeconds = globalMax((MPI_Wtime() - Start) / P.Cfg.NSteps);
   if (Saved) {
      Saved->push_back(saveState(P.S));
      Times->push_back(Clk->getCurrentTime());
   }
   return globalSum(localLoss(P.Cfg, P.GlobalArea).getValue());
}

//------------------------------------------------------------------------------
// Directional derivative by AD

#ifdef OMEGA_AD_FORWARD
// One tangent run with the seed d
PassiveReal tangentRun(const Problem &P) {
   auto *Stepper = TimeStepper::getDefault();
   auto *State   = OceanState::getDefault();
   Clock *Clk    = Stepper->getClock();
   Clk->setCurrentTime(P.T0);
   setControl(P, 0.0);
   if (P.Cfg.Control == "InitialState") {
      for (size_t J = 0; J < P.S.Control.size(); ++J)
         P.S.All[P.S.Control[J]].setSeeded(P.C0[P.S.Control[J % 3]],
                                           P.Dir[J % 3]);
   } else {
      auto Coeffs = dragCoeffs();
      for (size_t J = 0; J < Coeffs.size(); ++J)
         Coeffs[J]->setGradient(P.Coeff0[J]);
   }
   Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
   const double Start = MPI_Wtime();
   for (I4 N = 0; N < P.Cfg.NSteps; ++N) {
      TimeInstant Time = Clk->getCurrentTime();
      Stepper->doStep(State, Time);
   }
   const PassiveReal Sec = globalMax((MPI_Wtime() - Start) / P.Cfg.NSteps);
   const Real L          = localLoss(P.Cfg, P.GlobalArea);
   LOG_INFO("ADDriver: tangent run: {:.3e} s per step", Sec);
   const PassiveReal Dot = globalSum(L.getGradient());
   // remove the seeds
   setControl(P, 0.0);
   return Dot;
}
#endif

#ifdef OMEGA_AD_REVERSE
// Gradient by checkpointing; returns <grad J, d>
PassiveReal adjointRun(const Problem &P, PassiveReal PrimalSec) {
   auto *Stepper = TimeStepper::getDefault();
   auto *State   = OceanState::getDefault();
   Clock *Clk    = Stepper->getClock();
   auto &Tape    = Real::getTape();
   const I4 NSteps = P.Cfg.NSteps;
   const StateRefs &S = P.S;
   const size_t NArr  = S.All.size();

   // Forward sweep (passive): states at the start of every step
   std::vector<Checkpoint> Saved;
   std::vector<TimeInstant> Times;
   const PassiveReal J = primalRun(P, 0.0, &Saved, &Times);
   LOG_INFO("ADDriver: checkpoints: {} states of {} arrays", Saved.size(),
            NArr);

   // Lambda: adjoint of the state at the start of step N+1, per array
   std::vector<HostVec> Lambda(NArr);
   PassiveReal CoeffAdj[2] = {0, 0}; // d J / d coefficient
   std::vector<HostVec> ControlAdj;  // d J / d (control arrays), step 0
   double RecSec = 0, EvalSec = 0;
   size_t MaxIds = 0, MismatchTotal = 0;
   PassiveReal MismatchMax = 0;

   for (I4 N = NSteps - 1; N >= 0; --N) {
      Clk->setCurrentTime(Times[N]);
      double T = MPI_Wtime();
      Tape.reset();
      Tape.setActive();

      // Inputs
      std::vector<IdVec> InIds(NArr);
      std::vector<Real::Identifier> CoeffIds;
      auto Coeffs = dragCoeffs();
      for (size_t K = 0; K < Coeffs.size(); ++K)
         *Coeffs[K] = P.Coeff0[K];
      if (P.Cfg.Control == "BottomDragCoeff") {
         for (Real *X : Coeffs) {
            Tape.registerInput(*X);
            CoeffIds.push_back(X->getIdentifier());
         }
      }
      if (N == 0) {
         // From the control: as in primalRun, then prepareFirstStep
         setControl(P, 0.0);
         if (P.Cfg.Control == "BottomDragCoeff") {
            // setControl reset the coefficients: register them again
            CoeffIds.clear();
            for (Real *X : Coeffs) {
               Tape.registerInput(*X);
               CoeffIds.push_back(X->getIdentifier());
            }
         } else {
            for (size_t Jc = 0; Jc < S.Control.size(); ++Jc) {
               const size_t A = S.Control[Jc];
               S.All[A].setRegistered(P.C0[S.Control[Jc % 3]], InIds[A]);
            }
         }
         Stepper->prepareFirstStep(State, Tracers::getAll(0), false);
      } else {
         // From the stored state: the auxiliary state is recomputed as at the
         // end of the previous step (prepareNextStep, inside doStep)
         for (size_t A = 0; A < NArr; ++A)
            S.All[A].setRegistered(Saved[N][A], InIds[A]);
         Stepper->prepareNextStep(State, Tracers::getAll(0));
      }
      TimeInstant Time = Times[N];
      Stepper->doStep(State, Time);
      Real L = 0.0;
      if (N == NSteps - 1)
         L = localLoss(P.Cfg, P.GlobalArea);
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

      // Seed and evaluate
      T = MPI_Wtime();
      Tape.clearAdjoints();
      if (N == NSteps - 1) {
         Tape.gradient(L.getIdentifier()) = 1.0;
      } else {
         for (size_t A = 0; A < NArr; ++A) {
            const IdVec Ids = S.All[A].ids();
            for (size_t I = 0; I < Ids.size(); ++I)
               if (Ids[I] != 0 && Lambda[A][I] != 0)
                  Tape.gradient(Ids[I]) += Lambda[A][I];
         }
      }
      Tape.evaluate();
      for (size_t K = 0; K < CoeffIds.size(); ++K)
         CoeffAdj[K] += Tape.gradient(CoeffIds[K]);
      for (size_t A = 0; A < NArr; ++A) {
         Lambda[A].assign(InIds[A].size(), 0.0);
         for (size_t I = 0; I < InIds[A].size(); ++I)
            Lambda[A][I] = Tape.gradient(InIds[A][I]);
      }
      EvalSec += MPI_Wtime() - T;
   }
   Tape.reset();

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

   // <grad J, d>
   PassiveReal Loc = 0;
   if (P.Cfg.Control == "InitialState") {
      for (size_t Jc = 0; Jc < S.Control.size(); ++Jc) {
         const size_t A  = S.Control[Jc];
         const HostVec &D = P.Dir[Jc % 3];
         for (size_t I = 0; I < D.size(); ++I)
            Loc += D[I] * Lambda[A][I];
      }
      return globalSum(Loc);
   }
   // Coefficients: every task holds the same scalar parameters, whose
   // adjoint contributions are summed over tasks
   for (size_t K = 0; K < 2; ++K)
      Loc += P.Coeff0[K] * CoeffAdj[K];
   return globalSum(Loc);
}
#endif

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
      for (Real *X : dragCoeffs()) {
#ifdef OMEGA_AD_FORWARD
         // remove the hard-wired seed set in Tendencies::readConfig
         X->setGradient(0.0);
#endif
         P.Coeff0.push_back(X->getValue());
      }
      for (size_t J = 0; J < 3; ++J)
         P.Dir.push_back(initialDirection(P.S.All[P.S.Control[J]],
                                          P.C0[P.S.Control[J]]));
      {
         auto *Mesh = HorzMesh::getDefault();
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
                   : std::string(""));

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
         return std::abs(X - Dot) / std::max(std::abs(Dot), 1e-300);
      };
      // Taylor test along d: the remainder |J(x0 + e d) - J0 - e g| (g the AD
      // directional derivative) is O(e^2) where J is smooth and no switch
      // flips; the observed order is from consecutive step sizes
      PassiveReal PrevE = 0, PrevRP = 0, PrevRM = 0;
      for (R8 E : P.Cfg.FDEpsilons) {
         const PassiveReal JP = primalRun(P, E, nullptr, nullptr, nullptr, &SwP);
         const PassiveReal JM = primalRun(P, -E, nullptr, nullptr, nullptr, &SwM);
         const PassiveReal RP = std::abs(JP - J0 - E * Dot);
         const PassiveReal RM = std::abs(JM - J0 + E * Dot);
         const SwitchFlips FP = countFlips(Sw0, SwP), FM = countFlips(Sw0, SwM);
         std::string Order = "";
         if (PrevE > 0 && RP > 0 && RM > 0 && PrevRP > 0 && PrevRM > 0)
            Order = fmt::format(", order +{:.2f} -{:.2f}",
                                std::log(PrevRP / RP) / std::log(PrevE / E),
                                std::log(PrevRM / RM) / std::log(PrevE / E));
         LOG_INFO("ADDriver: Taylor eps {:.0e}: remainder +{:.3e} -{:.3e}{}; "
                  "flips + [{}] - [{}]",
                  E, RP, RM, Order, flipString(FP), flipString(FM));
         PrevE  = E;
         PrevRP = RP;
         PrevRM = RM;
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
   }
   Pacer::finalize();
   Kokkos::finalize();
   AMPI_Barrier(MPI_COMM_WORLD);
   delete mpiTypes;
   AMPI_Finalize();
   return Err;
}

//===----------------------------------------------------------------------===//
