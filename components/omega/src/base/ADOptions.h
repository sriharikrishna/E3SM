#ifndef OMEGA_ADOPTIONS_H
#define OMEGA_ADOPTIONS_H
//===-- base/ADOptions.h - derivative options for AD builds ----*- C++ -*-===//
//
/// \file
/// \brief Reads the optional derivative options of the CoDiPack builds
///
/// These options change only the derivative an AD build takes through a
/// non-smooth or nearly singular part of the model; model values are never
/// changed. Used only when USE_CODIPACK is defined:
///   Advection: FCTDerivative = Stock | Band | Frozen, and FCTDerivativeTol
///       horizontal and vertical FCT limiters (rules in ocn/FCTDerivative.h)
///   VertMix: KPP: OSBLDepthDerivative = Stock | Frozen
///       KPP boundary-layer depth; Frozen treats it as a constant
/// Stock (the default) is the derivative of the code as written.
//
//===----------------------------------------------------------------------===//

#include "Config.h"
#include "Error.h"
#include "FCTDerivative.h"

#include <string>

namespace OMEGA {

/// Returns true if the optional string option Key in Group is Frozen, false
/// if it is absent or Stock; aborts on any other value.
inline bool readFrozenDerivativeOption(Config &Group, const std::string &Key) {
   if (!Group.existsVar(Key))
      return false;
   std::string Value;
   Error Err = Group.get(Key, Value);
   CHECK_ERROR_ABORT(Err, "readFrozenDerivativeOption: cannot read {}", Key);
   OMEGA_REQUIRE(Value == "Stock" || Value == "Frozen",
                 "{} must be Stock or Frozen, found {}", Key, Value);
   return Value == "Frozen";
}

/// Advection: FCTDerivative (Stock | Band | Frozen, default Stock) and
/// FCTDerivativeTol (> 0, default 1e-9)
inline FCTDeriv::Option readFCTDerivative(Config &AdvectConfig) {
   FCTDeriv::Option Opt;
   if (AdvectConfig.existsVar("FCTDerivative")) {
      std::string Value;
      Error Err = AdvectConfig.get("FCTDerivative", Value);
      CHECK_ERROR_ABORT(Err, "readFCTDerivative: cannot read FCTDerivative");
      OMEGA_REQUIRE(Value == "Stock" || Value == "Band" || Value == "Frozen",
                    "FCTDerivative must be Stock, Band or Frozen, found {}",
                    Value);
      Opt.Mode = Value == "Band"     ? FCTDeriv::Band
                 : Value == "Frozen" ? FCTDeriv::Frozen
                                     : FCTDeriv::Stock;
   }
   if (AdvectConfig.existsVar("FCTDerivativeTol")) {
      R8 Tol;
      Error Err = AdvectConfig.get("FCTDerivativeTol", Tol);
      CHECK_ERROR_ABORT(Err, "readFCTDerivative: cannot read FCTDerivativeTol");
      OMEGA_REQUIRE(Tol > 0, "FCTDerivativeTol must be > 0, found {}", Tol);
      Opt.Tol = Tol;
   }
   return Opt;
}

} // namespace OMEGA

#endif
