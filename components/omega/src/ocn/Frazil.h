#ifndef OMEGA_FRAZIL_H
#define OMEGA_FRAZIL_H
//===-- ocn/Frazil.h - Frazil Ice Formation -------------------*- C++ -*-===//
//
// The Frazil class manages frazil tendencies and accumulators.
// This initial implementation only has a teos-10 configuration.
// but carries scaffolding for other implementations.
//
//===----------------------------------------------------------------------===//

#include "Config.h"
// #include "DataTypes.h"
#include "Eos.h"
#include "GlobalConstants.h"
#include "HorzMesh.h"
#include "OmegaKokkos.h"
#include "VertCoord.h"

#include <map>
#include <memory>
#include <string>

namespace OMEGA {

/// Scalar type of the frazil formation GSW calls (polynomial, templated): Real
/// in a double-precision CoDiPack build, so frazil formation is
/// differentiated, plain double otherwise (the GSW port is double precision)
#if defined(USE_CODIPACK) && !defined(OMEGA_SINGLE_PRECISION)
using FrazilGswReal = Real;
#else
using FrazilGswReal = double;
#endif

/// Converts a Real to FrazilGswReal (keeps the derivative when they agree)
KOKKOS_INLINE_FUNCTION FrazilGswReal toFrazilGsw(const Real &X) {
#if defined(USE_CODIPACK) && !defined(OMEGA_SINGLE_PRECISION)
   return X;
#else
   return static_cast<double>(passive(X));
#endif
}

enum class FrazilType {
   FixedPropertyFrazil, ///< fixed-property frazil option
   TeosFrazil           ///< TEOS frazil option
};

class FixedPropertyFrazilFormation {
 public:
   FixedPropertyFrazilFormation();

   Real LayerMassFracMax; ///< layer mass fraction limit (set in config)
   Real FrazilIceSalinity = IceRefSal; // Global constant
   Real LatFrazil         = LatIce;    // Global constant

   Real FrazilPorosity =
       1.0_Real; // Internal for now; can move to config later.

   KOKKOS_FUNCTION void operator()(const Real AbsSalinity,
                                   const Real ConservTemp, const Real Pressure,
                                   const Real PseudoThickness,
                                   Real &SumIceThickness, Real &SumSalt,
                                   Real &SumEnergy, Real &HTend, Real &TTend,
                                   Real &STend, const Real CtFreezing) const {

      const Real Potential =
          PseudoThickness * Cp0Sw * RhoSw * (ConservTemp - CtFreezing);
      const Real FreezingEnergy = Math::max(0.0_Real, -Potential);

      HTend = 0.0_Real;
      TTend = 0.0_Real;
      STend = 0.0_Real;

      Real NewFrzThickness =
          FreezingEnergy /
          (LatFrazil * RhoSw); // frazil (ice) mass in pseudo-thickness terms

      NewFrzThickness =
          Math::min(NewFrzThickness, PseudoThickness * LayerMassFracMax);
      Real NewFrzEnergy =
          NewFrzThickness *
          (-LatFrazil +
           Cp0Sw * CtFreezing); // (<0; enthalpy of frazil, i.e. phase
                                // change and enthalpy of melted equ)

      // MANUAL TOGGLE: uncomment line below to use porosity
      // const Real FrazilIceSalinity = FrazilPorosity * AbsSalinity;

      const Real FrazilSalinity = Math::min(FrazilIceSalinity, AbsSalinity);
      const Real NewSaltContent =
          NewFrzThickness * FrazilSalinity; // in m.(g/kg)

      // HTend does not include the salt mass contribution to align with mpas-o.
      HTend = -NewFrzThickness;
      // TTend includes the enthalpy associated with the mass flux to be
      // conservative with the melt impl. (this differs from old mpas-o)
      TTend =
          -(NewFrzEnergy) / (Cp0Sw); // (E< 0 so TTend>0) // scaled to h.CT tend
      STend = -NewSaltContent;

      SumIceThickness += NewFrzThickness;
      SumSalt += NewSaltContent;
      SumEnergy += NewFrzEnergy;
   }
};

class FixedPropertyFrazilMelt {
 public:
   FixedPropertyFrazilMelt();

   Real LayerMassFracMax;   ///< layer mass fraction limit (set in config)
   Real LatFrazil = LatIce; // Global constant

   KOKKOS_FUNCTION void operator()(const Real AbsSalinity,
                                   const Real ConservTemp, const Real Pressure,
                                   const Real PseudoThickness,
                                   Real &SumIceThickness, Real &SumSalt,
                                   Real &SumEnergy, Real &HTend, Real &TTend,
                                   Real &STend, const Real CtFreezing) const {
      constexpr ConstReal Eps = 1.0e-12_Real;

      if (SumIceThickness <=
          Eps) { // skipping melt if noise-level Ice is present
         HTend = 0.0_Real;
         TTend = 0.0_Real;
         STend = 0.0_Real;
         return;
      }
      const Real Potential =
          PseudoThickness * Cp0Sw * RhoSw * (ConservTemp - CtFreezing);
      const Real AvailableEnergy = Math::max(0.0_Real, Potential);

      HTend = 0.0_Real;
      TTend = 0.0_Real;
      STend = 0.0_Real;

      Real MeltThickness =
          AvailableEnergy /
          (LatFrazil * RhoSw); // mass in pseudo-thickness units
      MeltThickness = Math::min(MeltThickness, SumIceThickness);
      MeltThickness = Math::min(
          MeltThickness,
          PseudoThickness * LayerMassFracMax); // also 0.1h lim on added mass
      const Real FrazilFractionMelted =
          MeltThickness / SumIceThickness; // mass fraction melted

      HTend = FrazilFractionMelted * (SumIceThickness); // (>0 so HTend>0)
      TTend = FrazilFractionMelted * SumEnergy /
              Cp0Sw; // (SumE <0 thus TTend < 0 when melting for phase change)
      STend = +FrazilFractionMelted * SumSalt; // (STend > 0 when melting)

      const Real FrazilFractionLeft = 1.0_Real - FrazilFractionMelted;
      SumIceThickness               = FrazilFractionLeft * SumIceThickness;
      SumSalt                       = FrazilFractionLeft * SumSalt;
      SumEnergy =
          FrazilFractionLeft * SumEnergy; // conservative by construction
   }
};

class FrazilMelt {
 public:
   /// constructor declaration
   FrazilMelt();

   // layer mass fraction limit parameter (set in config)
   Real LayerMassFracMax;

   /// Ice mass fraction left by the exact GSW melt equilibrium, from absolute
   /// salinity, conservative temperature, pressure [Pa], ice mass fraction and
   /// ice potential enthalpy (GSW's failure sentinel if it fails)
   static KOKKOS_FUNCTION double meltIceFraction(double Sa, double Ct,
                                                 double PPa, double WIhIn,
                                                 double PotEnthalpyIce) {
      const double Pt0Ice =
          Teos10Eos::calcPtFromPotEnthalpyIcePoly(PotEnthalpyIce);
      const double TIce = Teos10Eos::calcTFromPt0Ice(Pt0Ice, PPa);
      double SANew      = Sa;
      double CTNew      = Ct;
      double WIhOut     = WIhIn;
      Teos10Eos::calcMeltingIceIntoSeawater(Sa, Ct, PPa, WIhIn, TIce, SANew,
                                            CTNew, WIhOut);
      return WIhOut;
   }

#ifdef USE_CODIPACK
   /// AD: zero-valued linear term carrying the derivative of meltIceFraction
   /// at X0 (the values of X), by central differences of the double
   /// computation (one-sided where a perturbed call fails)
   static KOKKOS_FUNCTION Real meltIceFractionLinear(const Real (&X)[5],
                                                     const double (&X0)[5],
                                                     double F0) {
      // step scales: g/kg, degC, Pa, ice mass fraction, J/kg
      constexpr double Scale[5] = {1.0, 1.0, 1.0e4, 1.0e-3, 1.0e5};
      Real Lin                  = 0.0_Real;
      for (int I = 0; I < 5; ++I) {
         const double H = 1.0e-6 * Kokkos::fmax(Kokkos::fabs(X0[I]), Scale[I]);
         double Xp[5], Xm[5];
         for (int J = 0; J < 5; ++J)
            Xp[J] = Xm[J] = X0[J];
         Xp[I] += H;
         Xm[I] -= H;
         const double Fp = meltIceFraction(Xp[0], Xp[1], Xp[2], Xp[3], Xp[4]);
         const double Fm = meltIceFraction(Xm[0], Xm[1], Xm[2], Xm[3], Xm[4]);
         const bool OkP  = Fp <= Teos10Eos::GswErrorLimit;
         const bool OkM  = Fm <= Teos10Eos::GswErrorLimit;
         const double D  = OkP && OkM ? (Fp - Fm) / (2.0 * H)
                           : OkP      ? (Fp - F0) / H
                           : OkM      ? (F0 - Fm) / H
                                      : 0.0;
         if (Kokkos::isfinite(D))
            Lin += static_cast<PassiveReal>(D) * (X[I] - passive(X[I]));
      }
      return Lin;
   }
#endif

   //   The functor for FrazilMelt takes as inputs:
   //   the local ocean layer state (AbsSalinity, ConservTemp, Pressure in Pa,
   //   PseudoThickness),
   //   the accumulated frazil solid and liquid mass, energy, and salt
   //   and outputs the frazil tendencies (HTend, TTend, STend) and updated
   //   accumulators.
   KOKKOS_FUNCTION void operator()(const Real AbsSalinity,
                                   const Real ConservTemp, const Real Pressure,
                                   const Real PseudoThickness, Real &AccMIce,
                                   Real &AccMLiq, Real &AccMSalt, Real &AccELiq,
                                   Real &AccEIce, Real &HTend, Real &TTend,
                                   Real &STend, const Real CtFreezing) const {

      constexpr ConstReal Eps = 1.0e-12_Real;

      // this check on AccMIce and E should be done in the calling function, but
      // is here for safety we can do a better implementation of the checks

      if (AccMIce <= 0.0_Real || AccMLiq <= 0.0_Real ||
          AccEIce >= 0.0_Real) { // below calculations assume sign
         Kokkos::printf("FrazilMelt: Invalid accumulator signs: AccMIce=%g, "
                        "AccMLiq=%g, AccELiq=%g, AccEIce=%g\n",
                        passive(AccMIce), passive(AccMLiq), passive(AccELiq),
                        passive(AccEIce));
         Kokkos::abort("FrazilMelt: Invalid accumulator signs");
      }

      if (AccMIce <= Eps ||
          AccMLiq <= Eps) { // skipping melt calculation for noise-level AccMIce
         HTend = 0.0_Real;
         TTend = 0.0_Real;
         STend = 0.0_Real;
         return;
      }
      // 1. we start by adding the solid ice to the ocean layer (no brine yet)
      const Real PotEnthalpyIce = AccEIce / AccMIce;
      const Real NewLayerMass =
          PseudoThickness +
          AccMIce; // AccMIce > Eps and PseudoThickness passed ocean_validate()
      const Real NewLayerIceFraction = AccMIce / NewLayerMass;

      // 2. we calculate the (mass- and energy-conserving) ocean layer evolution
      // ... how much (pure) ice does this layer melt?

      // The exact GSW (Teos10Eos) calls take plain double (the ice Gibbs
      // function is complex valued); under CoDiPack the derivative of the
      // result is attached below (meltIceFractionLinear).
      const double SA_d = static_cast<double>(passive(AbsSalinity));
      const double CT_d = static_cast<double>(passive(ConservTemp));
      // Preserve the original Real-precision conversion to GSW's dbar input.
      const double PPa_d =
          static_cast<double>(passive(Pressure * Pa2Db)) * 1.0e4;
      const double WIhIn_d = static_cast<double>(passive(NewLayerIceFraction));
      const double PotEnthalpyIce_d =
          static_cast<double>(passive(PotEnthalpyIce));
      const double WIhOut_d =
          meltIceFraction(SA_d, CT_d, PPa_d, WIhIn_d, PotEnthalpyIce_d);

      // GSW marks all three of its failure exits with the same sentinel. The
      // ct < ctf exit is reachable in normal operation because the caller
      // gates melt on the polynomial freezing point while GSW uses the exact
      // one; at that point there is no melt energy available anyway.
      if (WIhOut_d > Teos10Eos::GswErrorLimit) {
         constexpr ConstReal FreezingTol = 1.0e-3_Real;
         if (ConservTemp - CtFreezing < FreezingTol) {
            HTend = 0.0_Real;
            TTend = 0.0_Real;
            STend = 0.0_Real;
            return;
         }
         Kokkos::printf("FrazilMelt: invalid equilibrium for AbsSalinity=%g, "
                        "ConservTemp=%g, Pressure=%g, PseudoThickness=%g, "
                        "CtFreezing=%g\n",
                        passive(AbsSalinity), passive(ConservTemp),
                        passive(Pressure), passive(PseudoThickness),
                        passive(CtFreezing));
         Kokkos::abort("FrazilMelt: invalid equilibrium");
      }

      Real WIhOut = static_cast<Real>(
          WIhOut_d); // by def 0<= WIhOut <= 1 ; above checksfor invalid values
#ifdef USE_CODIPACK
      {
         const Real X[5] = {AbsSalinity, ConservTemp, Pressure * Pa2Db * 1.0e4,
                            NewLayerIceFraction, PotEnthalpyIce};
         const double X0[5] = {SA_d, CT_d, PPa_d, WIhIn_d, PotEnthalpyIce_d};
         WIhOut += meltIceFractionLinear(X, X0, WIhOut_d);
      }
#endif

      // 3. we calculate the mass fraction of the frazil (pure) ice that was
      // melted - limited by a total mass limit of 0.1h
      const Real SolidMassMelted = Math::max(
          0.0_Real,
          AccMIce - WIhOut * NewLayerMass); // original - left-over solid ice,
      const Real FrazilFractionMelted =
          Math::min(SolidMassMelted / AccMIce,
                    PseudoThickness * LayerMassFracMax /
                        (AccMIce + AccMLiq)); // added mass < 0.1h

      // the frazil fraction based on the solid ice also sets the (proportional)
      // contributions from the frazil brine
      HTend = +(FrazilFractionMelted * (AccMLiq + AccMIce));
      TTend = +(FrazilFractionMelted * (AccELiq + AccEIce)) / Cp0Sw;
      STend = +(FrazilFractionMelted * AccMSalt);

      const Real FrazilFractionLeft = 1.0_Real - FrazilFractionMelted;

      AccMIce  = FrazilFractionLeft * AccMIce;
      AccMLiq  = FrazilFractionLeft * AccMLiq;
      AccMSalt = FrazilFractionLeft * AccMSalt;
      AccELiq  = FrazilFractionLeft * AccELiq;
      AccEIce  = FrazilFractionLeft * AccEIce;
   }
};

class FrazilFormation {
 public:
   /// constructor declaration
   FrazilFormation();

   /// Parameters for FrazilFormation (set by yaml file)
   Real Phi;              ///< liquid mass fraction of new frazil (0 < Phi < 1)
   Real LayerMassFracMax; ///< layer mass fraction limit for thickness tendency

   //   The functor for FrazilFormation takes as inputs:
   //   the local ocean layer state (AbsSalinity, ConservTemp, Pressure in Pa,
   //   PseudoThickness),
   //   the accumulated frazil solid and liquid mass, energy, and salt
   //   and outputs the frazil tendencies (HTend, TTend, STend) and updated
   //   accumulators.
   KOKKOS_FUNCTION void operator()(const Real AbsSalinity,
                                   const Real ConservTemp, const Real Pressure,
                                   const Real PseudoThickness, Real &AccMIce,
                                   Real &AccMLiq, Real &AccMSalt, Real &AccELiq,
                                   Real &AccEIce, Real &HTend, Real &TTend,
                                   Real &STend) const {

      Real ConservTempNew;
      Real AbsSalinityNew;
      Real WIh            = 0.0_Real;
      Real SolidMass      = 0.0_Real;
      Real LiquidMass     = 0.0_Real;
      Real SolidEnthalpy  = 0.0_Real;
      Real LiquidEnthalpy = 0.0_Real;

      FrazilGswReal SANew_d = 0.0;
      FrazilGswReal CTNew_d = 0.0;
      FrazilGswReal WIh_d   = 0.0;

      Teos10Eos::calcFrazilPropertiesPotentialPoly(
          toFrazilGsw(AbsSalinity), toFrazilGsw(Cp0Sw * ConservTemp),
          FrazilGswReal(toFrazilGsw(Pressure * Pa2Db) * 1.0e4), SANew_d,
          CTNew_d, WIh_d);

      // GSW flags out-of-domain input (w_Ih > 0.9) by setting all three outputs
      // to GSW_INVALID_VALUE; the LayerMassFracMax clamp below would otherwise
      // hide it.
      if (!Math::isfinite(SANew_d) || !Math::isfinite(CTNew_d) ||
          !Math::isfinite(WIh_d) ||
          WIh_d > FrazilGswReal(Teos10Eos::GswErrorLimit)) {
         Kokkos::printf("FrazilFormation: invalid equilibrium for "
                        "AbsSalinity=%g, ConservTemp=%g, Pressure=%g, "
                        "PseudoThickness=%g\n",
                        passive(AbsSalinity), passive(ConservTemp),
                        passive(Pressure), passive(PseudoThickness));
         Kokkos::abort("FrazilFormation: invalid equilibrium");
      }

      const FrazilGswReal PTNew_d = Teos10Eos::calcPtFromCt(SANew_d, CTNew_d);

      AbsSalinityNew = static_cast<Real>(SANew_d);
      ConservTempNew = static_cast<Real>(CTNew_d);
      WIh            = static_cast<Real>(WIh_d);

      const Real OneMinusPhi = Math::max(1.0e-12_Real, 1.0_Real - Phi);
      // anything called mass below is in pseudo-thickness units (m) and needs
      // to be scaled by RhoSw for coupling
      SolidMass =
          PseudoThickness * Math::min(WIh, OneMinusPhi * LayerMassFracMax);
      LiquidMass = (Phi / OneMinusPhi) * SolidMass;
      SolidEnthalpy =
          SolidMass * Teos10Eos::calcPotEnthalpyFromPtIcePoly(PTNew_d);
      LiquidEnthalpy = LiquidMass * Cp0Sw * ConservTempNew;
      // per timestep (not scaled by dt here)
      HTend = -(SolidMass +
                LiquidMass); // because Phi is a *mass* fraction, LiquidMass
                             // includes the salt contribution to mass.
      TTend = -(LiquidEnthalpy + SolidEnthalpy) / Cp0Sw;
      STend = -(LiquidMass * AbsSalinityNew);

      // Local unit of mass is pseudo thickness (m)
      // these all need a RhoSw factor before coupling
      AccMIce += SolidMass;                    // m
      AccMLiq += LiquidMass;                   // m
      AccMSalt += LiquidMass * AbsSalinityNew; // (m)(g/kg)
      AccELiq += LiquidEnthalpy;               // (m)(J/kg)
      AccEIce += SolidEnthalpy;                // (m)(J/kg)
   }
};

class Frazil {
 public:
   static void init();
   /// Creates a new frazil object and stores it in the AllFrazil map.
   static Frazil *create(const std::string &Name);

   /// Retrieve frazil object by name.
   static Frazil *get(const std::string &Name);

   /// Retrieve default frazil object.
   static Frazil *getDefault();

   /// Destructor
   ~Frazil();

   /// Deallocates arrays
   static void clear();

   /// Remove frazil object by name.
   static void erase(std::string InName); ///< [in] name to remove

   Array2DReal FrazilTTend;
   Array2DReal FrazilSTend;
   Array2DReal FrazilHTend;
   Array1DReal AccMIce;
   Array1DReal AccEIce;
   Array1DReal AccMLiq;
   Array1DReal AccELiq;
   Array1DReal AccMSalt;
   Array1DReal FrazilMassFlux;
   Array1DReal FrazilSaltFlux;
   Array1DReal FrazilEnergyFlux;

   void computeFrazil(const Array2DReal &ConservTemp,
                      const Array2DReal &AbsSalinity,
                      const Array2DReal &Pressure,
                      const Array2DReal &PseudoThickness);
   void resetOcnStepFluxes();
   void accumulateOcnStepFluxes(Real FinalUpdateWeight, R8 TimeStepSeconds);
   void registerFields();
   void unregisterFields();
   void computeFrazilFixedPropertyImpl(const Array2DReal &ConservTemp,
                                       const Array2DReal &AbsSalinity,
                                       const Array2DReal &Pressure,
                                       const Array2DReal &PseudoThickness);
   void computeFrazilTeosImpl(const Array2DReal &ConservTemp,
                              const Array2DReal &AbsSalinity,
                              const Array2DReal &Pressure,
                              const Array2DReal &PseudoThickness);
   bool ConservationCheck = false;
   Real DepthLimit        = -1.0_Real;

 private:
   static Frazil *DefaultFrazil;
   static std::map<std::string, std::unique_ptr<Frazil>> AllFrazil;

   Frazil(const HorzMesh *Mesh, const VertCoord *VCoord);

   // Forbid copy and move construction/assignment.
   Frazil(const Frazil &)            = delete;
   Frazil &operator=(const Frazil &) = delete;
   Frazil(Frazil &&)                 = delete;
   Frazil &operator=(Frazil &&)      = delete;

   FrazilType FrazilChoice;
   FixedPropertyFrazilFormation ComputeFixedPropertyFrazilFormation;
   FixedPropertyFrazilMelt ComputeFixedPropertyFrazilMelt;
   FrazilFormation ComputeFrazilFormation;
   FrazilMelt ComputeFrazilMelt;
   I4 NCellsAll;
   I4 NChunks;

   const HorzMesh *MeshPtr;
   const VertCoord *VCoordPtr;
   bool FieldsRegistered       = false;
   bool WarnedNegativeSalinity = false;

   void warnNegativeSalinity(I4 NClamped);

   void checkColumnConservation() const;
};

} // namespace OMEGA

#endif
