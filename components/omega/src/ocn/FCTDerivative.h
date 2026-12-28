#ifndef OMEGA_FCTDERIVATIVE_H
#define OMEGA_FCTDERIVATIVE_H
//===-- ocn/FCTDerivative.h - derivative rules of the FCT limiters -*- C++
//-*-===//
//
/// \file
/// \brief Optional derivative rules of the FCT limiters (AD builds only)
///
/// Option Advection: FCTDerivative = Stock | Band | Frozen, with
/// Advection: FCTDerivativeTol (default 1e-9). Only derivatives change: every
/// value is computed by the stock expression. Used only with USE_CODIPACK.
///
///   Stock   the derivative of the code as written.
///   Band    a limiter factor s = Num/Den, clamped to [0,1], carries its
///           derivative with weight W = clamp((D - Tau)/Tau, 0, 1), where D =
///           min(Num, Den - Num) is the distance (tracer units) to the nearer
///           kink (s = 0 or s = 1) and Tau = Tol * max(|TracerMax|,
///           |TracerMin|). So the factor is a constant within Tau of a kink,
///           where round-off decides the branch (in quiescent water Den is
///           about Eps and the whole range [0,1] is within Tau), the exact
///           derivative is kept beyond 2 Tau, and W is continuous in between.
///           Ties of the local bounds within Tau take the mean of the tied
///           candidates' derivatives.
///   Frozen  no limiter factor carries a derivative; bound ties as in Band.
///
/// Band and Frozen also treat the sign of an antidiffusive flux A that is
/// round-off (|A| <= Tol |upwind flux of the same edge or interface|): in the
/// in/out sums max(0,A) and min(0,A) its derivative is split half and half,
/// and in the rescaled flux A * (factor chosen by the sign of A) the
/// derivative uses the smaller of the two candidate factors. Both blend
/// continuously back to the exact rule by 2 Tol |upwind flux|.
//
//===----------------------------------------------------------------------===//

#include "DataTypes.h"
#include "MathUtils.h"
#include <limits>

namespace OMEGA {
namespace FCTDeriv {

enum Mode : int { Stock = 0, Band = 1, Frozen = 2 };

/// The option: mode and tolerance
struct Option {
   int Mode        = Stock;
   PassiveReal Tol = 1.e-9;
};

#ifdef USE_CODIPACK

/// smallest positive normal number, keeps Tau > 0
constexpr PassiveReal TinyTau = std::numeric_limits<PassiveReal>::min();

/// The value X with the derivative of A (A = X up to the tie tolerance). A
/// zero X is returned as is (X + 0 would turn -0 into +0). The value is X
/// bitwise: A - A = +0 for a finite A.
KOKKOS_INLINE_FUNCTION Real redirect(const Real &X, const Real &A) {
   if (X == 0)
      return X;
   return Math::constant(X) + (A - Math::constant(A));
}

/// The value X with the derivative of A, also for a zero X (X - (+0) is X)
KOKKOS_INLINE_FUNCTION Real redirect0(const Real &X, const Real &A) {
   return Math::constant(X) - (Math::constant(A) - A);
}

/// Limiter factor min(1, max(0, S)), S = Num / Den, with derivative rule M.
/// Scale = max(|TracerMax|, |TracerMin|) (see scale()).
KOKKOS_INLINE_FUNCTION Real limit(const Real &S, const Real &Num,
                                  const Real &Den, PassiveReal Scale, int M,
                                  PassiveReal Tol) {
   const Real V = Math::min(1.0_Real, Math::max(0.0_Real, S));
   if (M == Stock)
      return V;
   if (M == Frozen)
      return Math::constant(V);
   const PassiveReal Tau  = Tol * Scale + TinyTau;
   const PassiveReal NumP = passive(Num);
   const PassiveReal D    = Kokkos::min(NumP, passive(Den) - NumP);
   const PassiveReal W    = Kokkos::min(
       PassiveReal(1), Kokkos::max(PassiveReal(0), (D - Tau) / Tau));
   if (W >= 1)
      return V;
   // value: V + W * 0 = V (V >= 0); derivative: W dV
   return Math::constant(V) + W * (V - Math::constant(V));
}

/// Weight of the exact sign rule for an antidiffusive flux A whose upwind
/// flux is Lo: 0 when |A| <= Tol |Lo|, 1 beyond 2 Tol |Lo|
KOKKOS_INLINE_FUNCTION PassiveReal signWeight(const Real &A, const Real &Lo,
                                              PassiveReal Tol) {
   const PassiveReal Tau = Tol * Kokkos::abs(passive(Lo)) + TinyTau;
   return Kokkos::min(
       PassiveReal(1),
       Kokkos::max(PassiveReal(0), (Kokkos::abs(passive(A)) - Tau) / Tau));
}

/// max(0, A) in the in/out sums of the limiter. Band/Frozen: a round-off A
/// carries half its derivative.
KOKKOS_INLINE_FUNCTION Real pos(const Real &A, const Real &Lo, int M,
                                PassiveReal Tol) {
   const Real V = Math::max(0.0_Real, A);
   if (M == Stock)
      return V;
   const PassiveReal U = signWeight(A, Lo, Tol);
   if (U >= 1)
      return V;
   return redirect0(V, U * V + (1 - U) * 0.5_Real * A);
}

/// min(0, A) in the in/out sums of the limiter, as pos
KOKKOS_INLINE_FUNCTION Real neg(const Real &A, const Real &Lo, int M,
                                PassiveReal Tol) {
   const Real V = Math::min(0.0_Real, A);
   if (M == Stock)
      return V;
   const PassiveReal U = signWeight(A, Lo, Tol);
   if (U >= 1)
      return V;
   return redirect0(V, U * V + (1 - U) * 0.5_Real * A);
}

/// Rescaled antidiffusive flux: F >= 0: F * min(Op, Ip), F < 0:
/// F * min(Im, Om) (the stock expression). Band/Frozen: for a round-off F
/// (|F| <= Tol |Lo|) the derivative blends towards the smaller of the two
/// factors.
KOKKOS_INLINE_FUNCTION Real rescaled(const Real &F, const Real &Op,
                                     const Real &Ip, const Real &Im,
                                     const Real &Om, const Real &Lo, int M,
                                     PassiveReal Tol) {
   const Real Rp = Math::min(Op, Ip);
   const Real Rm = Math::min(Im, Om);
   const Real V  = Math::max(0.0_Real, F) * Rp + Math::min(0.0_Real, F) * Rm;
   if (M == Stock)
      return V;
   const PassiveReal U = signWeight(F, Lo, Tol);
   if (U >= 1)
      return V;
   const Real Chosen = (F >= 0) ? Rp : Rm;
   const Real Alt    = F * (U * Chosen + (1 - U) * Math::min(Rp, Rm));
   return redirect0(V, Alt);
}

/// max(|Max|, |Min|), the tracer scale of the tolerances
KOKKOS_INLINE_FUNCTION PassiveReal scale(const Real &Max, const Real &Min) {
   return Kokkos::max(Kokkos::abs(passive(Max)), Kokkos::abs(passive(Min)));
}

/// Tie test of a bound candidate: |C - X| <= Tau
KOKKOS_INLINE_FUNCTION bool tied(const Real &C, const Real &X,
                                 PassiveReal Tau) {
   return Kokkos::abs(passive(C) - passive(X)) <= Tau;
}

/// Bound X (the max or min of the candidates C0, C1 and, if Has2, C2) with
/// the derivative of the mean of the candidates within Tol |X| of it
KOKKOS_INLINE_FUNCTION Real bound(const Real &X, const Real &C0, const Real &C1,
                                  const Real &C2, bool Has2, PassiveReal Tol) {
   const PassiveReal Tau = Tol * Kokkos::abs(passive(X));
   Real Sum              = 0;
   I4 Num                = 0;
   if (tied(C0, X, Tau)) {
      Sum += C0;
      ++Num;
   }
   if (tied(C1, X, Tau)) {
      Sum += C1;
      ++Num;
   }
   if (Has2 && tied(C2, X, Tau)) {
      Sum += C2;
      ++Num;
   }
   return redirect(X, Sum / Num);
}

#endif // USE_CODIPACK

} // namespace FCTDeriv
} // namespace OMEGA

#endif // OMEGA_FCTDERIVATIVE_H
