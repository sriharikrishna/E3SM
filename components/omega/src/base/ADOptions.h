#ifndef OMEGA_ADOPTIONS_H
#define OMEGA_ADOPTIONS_H
//===-- base/ADOptions.h - derivative options for AD builds ----*- C++ -*-===//
//
/// \file
/// \brief Reads the optional derivative options of the CoDiPack builds
///
/// These options change only the derivative an AD build takes through a
/// non-smooth or nearly singular part of the model; model values are never
/// changed. Each is an optional string Stock | Frozen (default Stock, the
/// derivative of the code as written). Frozen treats the chosen quantity as a
/// constant. Used only when USE_CODIPACK is defined:
///   Advection: FCTDerivative       - horizontal and vertical FCT limiter
///                                    factors
///   VertMix: KPP: OSBLDepthDerivative - KPP boundary-layer depth
//
//===----------------------------------------------------------------------===//

#include "Config.h"
#include "Error.h"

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

/// Advection: FCTDerivative
inline bool readFCTDerivative(Config &AdvectConfig) {
   return readFrozenDerivativeOption(AdvectConfig, "FCTDerivative");
}

} // namespace OMEGA

#endif
