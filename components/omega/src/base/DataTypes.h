#ifndef OMEGA_DATA_TYPES_H
#define OMEGA_DATA_TYPES_H
//===-- base/DataTypes.h - data type and array definitions ------*- C++ -*-===//
//
/// \file
/// \brief Defines standard data types and Kokkos array aliases
///
/// This header defines fixed-length data types to enforce levels of precision
/// where needed. In addition, it supplies a generic real type that is double
/// precision by default but can be switched throughout using a preprocessor
/// definition SINGLE_PRECISION. Finally, all arrays in OMEGA are defined
/// as Kokkos arrays to enable allocation and kernel launching on accelerator
/// devices. Because the Kokkos definitions can be lengthy, this header defines
/// useful aliases for up to 5D arrays in all supported types on either the
/// host or device.
//
//===----------------------------------------------------------------------===//

#include "Kokkos_Core.hpp"

#ifdef USE_CODIPACK
#include <codi.hpp>
#endif

#ifdef USE_MEDIPACK
#include <codi.hpp>
#include <codi/tools/mpi/codiMpiTypes.hpp>
#include <medi/medi.hpp>

using namespace medi;

#endif

#if defined(USE_CODIPACK) && defined(OMEGA_SINGLE_PRECISION)
namespace codi {
/// Single precision: CoDiPack compares an active value with its passive type
/// (float) and with integers, so a comparison with a double, such as a
/// double literal, is ambiguous. Compare as plain single precision does: the
/// float value promoted to double.
#define OMEGA_SP_DOUBLE_COMPARE(OP)                                           \
   template <typename R, typename A>                                          \
   CODI_INLINE bool operator OP(ExpressionInterface<R, A> const &X,           \
                                double Y) {                                   \
      return static_cast<double>(RealTraits::getPassiveValue(X.cast())) OP Y; \
   }                                                                          \
   template <typename R, typename A>                                          \
   CODI_INLINE bool operator OP(double X,                                     \
                                ExpressionInterface<R, A> const &Y) {         \
      return X OP static_cast<double>(RealTraits::getPassiveValue(Y.cast())); \
   }
OMEGA_SP_DOUBLE_COMPARE(==)
OMEGA_SP_DOUBLE_COMPARE(!=)
OMEGA_SP_DOUBLE_COMPARE(<)
OMEGA_SP_DOUBLE_COMPARE(<=)
OMEGA_SP_DOUBLE_COMPARE(>)
OMEGA_SP_DOUBLE_COMPARE(>=)
#undef OMEGA_SP_DOUBLE_COMPARE
} // namespace codi
#endif

namespace OMEGA {

// Standard integer and floating point types
using I4 = std::int32_t; ///< alias for 32-bit integer
using I8 = std::int64_t; ///< alias for 64-bit integer
using R4 = float;        ///< alias for 32-bit (single prec) real
using R8 = double;       ///< alias for 64-bit (double prec) real

/// generic real 64-bit (default) or 32-bit (if -DSINGLE_PRECISION used)
#ifdef USE_CODIPACK
#ifdef OMEGA_SINGLE_PRECISION
using PassiveReal = float;
#else
using PassiveReal = double;
#endif
#ifdef OMEGA_AD_REVERSE
/// Reverse mode: Jacobian tape with linear index management. Linear
/// indices stay valid when active values are copied bytewise (halo
/// buffers, Kokkos deep copies); index-reuse tapes would not.
using Real = codi::RealReverseGen<PassiveReal>;
#else
#define OMEGA_AD_FORWARD 1
#ifdef OMEGA_AD_FORWARD_STATELESS
/// Forward mode, device-capable type (no static tape; required in CUDA
/// kernels). A default-constructed value is uninitialized, as a double.
using Real = codi::RealForwardCUDAGen<PassiveReal, PassiveReal>;
#else
using Real = codi::RealForwardGen<PassiveReal, PassiveReal>;
#endif
#endif
#else
#ifdef OMEGA_SINGLE_PRECISION
using Real = float;
#else
using Real = double;
#endif
/// Without CoDiPack the passive type is Real itself.
using PassiveReal = Real;
#endif

#ifdef USE_CODIPACK
/// Type for compile-time constants. CoDiPack active types are not literal
/// types and cannot be constexpr; constants carry no derivative anyway.
using ConstReal = PassiveReal;
#else
using ConstReal = Real;
#endif

/// Declares a namespace-scope ConstReal constant. CoDiPack's operators take a
/// passive operand by reference, so device code that combines a constant
/// with an active value needs a device copy of the constant: in the
/// stateless-forward CUDA build the constants are also __device__ (a
/// constexpr __device__ variable stays usable on the host).
#if defined(OMEGA_AD_FORWARD_STATELESS) && defined(__CUDACC__)
#define OMEGA_CONSTANT __device__ constexpr
#else
#define OMEGA_CONSTANT constexpr
#endif

/// Maps a scalar type to its passive (non-AD) counterpart: Real -> PassiveReal
/// under CoDiPack, identity otherwise. Used where a type-generic code path
/// needs a literal type (constexpr fill values, metadata).
template <typename T> struct PassiveType {
   using type = T;
};
#ifdef USE_CODIPACK
template <> struct PassiveType<Real> {
   using type = PassiveReal;
};
#endif
template <typename T> using PassiveType_t = typename PassiveType<T>::type;

#ifdef USE_CODIPACK
// user-defined literal for generic reals. Returns the passive type so it
// stays constexpr and compares/mixes unambiguously with active Reals.
KOKKOS_INLINE_FUNCTION constexpr PassiveReal operator""_Real(long double x) {
   return static_cast<PassiveReal>(x);
}
#else
// user-defined literal for generic reals
KOKKOS_INLINE_FUNCTION constexpr Real operator""_Real(long double x) {
   return x;
}
#endif

// Aliases for Kokkos memory spaces
#ifdef OMEGA_ENABLE_CUDA
using MemSpace = Kokkos::CudaSpace;
#elif OMEGA_ENABLE_HIP
using MemSpace = Kokkos::Experimental::HIPSpace;
#elif OMEGA_ENABLE_SYCL
using MemSpace = Kokkos::Experimental::SYCLDeviceUSMSpace;
#elif OMEGA_ENABLE_OPENMP
using MemSpace = Kokkos::HostSpace;
#elif OMEGA_ENABLE_SERIAL
using MemSpace = Kokkos::HostSpace;
#else
#error "None of OMEGA_ENABLE_CUDA, OMEGA_ENABLE_HIP, OMEGA_ENABLE_OPENMP, \
OMEGA_ENABLE_SERIAL is defined."
#endif

// Aliases for Kokkos memory layouts
#ifdef OMEGA_LAYOUT_RIGHT

using MemLayout    = Kokkos::LayoutRight;
using MemInvLayout = Kokkos::LayoutLeft;

#elif OMEGA_LAYOUT_LEFT

using MemLayout    = Kokkos::LayoutLeft;
using MemInvLayout = Kokkos::LayoutRight;

#else
#error "OMEGA Memory Layout is not defined."
#endif

using HostMemSpace     = Kokkos::HostSpace;
using HostMemLayout    = MemLayout;
using HostMemInvLayout = MemInvLayout;

#define MAKE_OMEGA_VIEW_DIMS(N, V, T, ML, MS)  \
   using N##1D##T = Kokkos::V<T *, ML, MS>;    \
   using N##2D##T = Kokkos::V<T **, ML, MS>;   \
   using N##3D##T = Kokkos::V<T ***, ML, MS>;  \
   using N##4D##T = Kokkos::V<T ****, ML, MS>; \
   using N##5D##T = Kokkos::V<T *****, ML, MS>;

#define MAKE_OMEGA_VIEW_TYPES(N, V, ML, MS)        \
   MAKE_OMEGA_VIEW_DIMS(N, V, I4, ML, MS)          \
   MAKE_OMEGA_VIEW_DIMS(N, V, I8, ML, MS)          \
   MAKE_OMEGA_VIEW_DIMS(N, V, R4, ML, MS)          \
   MAKE_OMEGA_VIEW_DIMS(N, V, R8, ML, MS)          \
   MAKE_OMEGA_VIEW_DIMS(N, V, PassiveReal, ML, MS) \
   MAKE_OMEGA_VIEW_DIMS(N, V, Real, ML, MS)

// Aliases for Kokkos device arrays of various dimensions and types
MAKE_OMEGA_VIEW_TYPES(Array, View, MemLayout, MemSpace)

// Aliases for Kokkos host arrays of various dimensions and types
MAKE_OMEGA_VIEW_TYPES(HostArray, View, HostMemLayout, HostMemSpace)

#undef MAKE_OMEGA_VIEW_TYPES
#undef MAKE_OMEGA_VIEW_DIMS

template <class T>
inline constexpr bool isKokkosArray = Kokkos::is_view<T>::value;

} // end namespace OMEGA

#ifdef USE_CODIPACK
// This specialization is needed to support Kokkos reductions on CoDiPACK types.
template <> struct Kokkos::reduction_identity<decltype(OMEGA::Real(1))> {
   static KOKKOS_INLINE_FUNCTION auto max() {
      return Kokkos::reduction_identity<OMEGA::PassiveReal>::max();
   }
   static KOKKOS_INLINE_FUNCTION auto min() {
      return Kokkos::reduction_identity<OMEGA::PassiveReal>::min();
   }
   static KOKKOS_INLINE_FUNCTION auto sum() {
      return Kokkos::reduction_identity<OMEGA::PassiveReal>::sum();
   }
};

namespace Kokkos {
KOKKOS_INLINE_FUNCTION bool isfinite(const OMEGA::Real &x) {
   return codi::isfinite(x);
}
#define KOKKOS_CODI_MATH(fun)                                     \
   KOKKOS_INLINE_FUNCTION OMEGA::Real fun(const OMEGA::Real &x) { \
      return codi::fun(x);                                        \
   }
KOKKOS_CODI_MATH(sqrt);
KOKKOS_CODI_MATH(abs);
KOKKOS_CODI_MATH(fabs);
KOKKOS_CODI_MATH(sin);
KOKKOS_CODI_MATH(cos);
KOKKOS_CODI_MATH(tan);
KOKKOS_CODI_MATH(tanh);
KOKKOS_CODI_MATH(exp);
KOKKOS_CODI_MATH(acos);
KOKKOS_CODI_MATH(asin);
KOKKOS_CODI_MATH(atan);
KOKKOS_CODI_MATH(log);
KOKKOS_CODI_MATH(log10);
KOKKOS_CODI_MATH(log2);
KOKKOS_CODI_MATH(erf);
KOKKOS_CODI_MATH(erfc);
#undef KOKKOS_CODI_MATH

KOKKOS_INLINE_FUNCTION bool isnan(const OMEGA::Real &x) {
   return codi::isnan(x);
}
KOKKOS_INLINE_FUNCTION bool isinf(const OMEGA::Real &x) {
   return codi::isinf(x);
}

// Binary functions; mixed arguments convert to Real.
#define KOKKOS_CODI_MATH2(fun, codifun)                           \
   KOKKOS_INLINE_FUNCTION OMEGA::Real fun(const OMEGA::Real &a,   \
                                          const OMEGA::Real &b) { \
      return codi::codifun(a, b);                                 \
   }
KOKKOS_CODI_MATH2(fmax, fmax);
KOKKOS_CODI_MATH2(fmin, fmin);
KOKKOS_CODI_MATH2(pow, pow);
KOKKOS_CODI_MATH2(atan2, atan2);
KOKKOS_CODI_MATH2(copysign, copysign);
#undef KOKKOS_CODI_MATH2

// max/min with mixed arguments (passive literal, active Real, CoDiPack
// expression). Kokkos' own max/min are templates on a single type T and
// cannot deduce T from mixed arguments. A non-template overload is
// preferred over the template when both match exactly.
#define KOKKOS_CODI_MINMAX(fun)                                   \
   KOKKOS_INLINE_FUNCTION OMEGA::Real fun(const OMEGA::Real &a,   \
                                          const OMEGA::Real &b) { \
      return codi::fun(a, b);                                     \
   }
KOKKOS_CODI_MINMAX(max);
KOKKOS_CODI_MINMAX(min);
#undef KOKKOS_CODI_MINMAX
} // namespace Kokkos
#endif

namespace OMEGA {
/// Value of a Real with its derivative dropped. Use only where the code
/// must call something that takes plain floating point (e.g. a double-only
/// library routine). WARNING: derivatives do not flow through the result,
/// so every use is a possible source of inaccurate derivatives; mark each
/// call site with "AD-PASSIVE" so they can be found.
#ifdef USE_CODIPACK
KOKKOS_INLINE_FUNCTION PassiveReal passive(const Real &x) {
   return codi::RealTraits::getPassiveValue(x);
}
/// Plain arithmetic values pass through unchanged, so generic code (e.g.
/// tests reading mixed I4/Real arrays) can call passive() on anything.
template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
KOKKOS_INLINE_FUNCTION T passive(T x) {
   return x;
}
#else
template <typename T> KOKKOS_INLINE_FUNCTION T passive(T x) { return x; }
#endif

/// static_cast replacement for type-generic code (e.g. analysis operators
/// templated on the scalar type). Converting to Real keeps the derivative;
/// converting an active value to any other type goes through passive() and
/// drops it (AD-PASSIVE). Without CoDiPack this is exactly static_cast.
template <typename T, typename S> KOKKOS_INLINE_FUNCTION T castTo(const S &x) {
#ifdef USE_CODIPACK
   if constexpr (std::is_same_v<T, Real>) {
      return Real(x);
   } else if constexpr (std::is_arithmetic_v<S>) {
      return static_cast<T>(x);
   } else {
      return static_cast<T>(passive(Real(x)));
   }
#else
   return static_cast<T>(x);
#endif
}
} // namespace OMEGA

#ifdef USE_MEDIPACK
using MpiTypes = codi::CoDiMpiTypes<OMEGA::Real>;

inline MpiTypes *mpiTypes;
#else
// Without MeDiPack the AMPI_* names used by the AD-capable code map directly
// onto plain MPI, so the plain build calls exactly the same MPI routines.
#include <mpi.h>
#include <utility>

using AMPI_Comm    = MPI_Comm;
using AMPI_Request = MPI_Request;
#define AMPI_SUM MPI_SUM

#define OMEGA_AMPI_FORWARD(name)                                        \
   template <typename... Args> inline int AMPI_##name(Args &&...args) { \
      return MPI_##name(std::forward<Args>(args)...);                   \
   }
OMEGA_AMPI_FORWARD(Init)
OMEGA_AMPI_FORWARD(Finalize)
OMEGA_AMPI_FORWARD(Barrier)
OMEGA_AMPI_FORWARD(Allreduce)
OMEGA_AMPI_FORWARD(Bcast)
OMEGA_AMPI_FORWARD(Irecv)
OMEGA_AMPI_FORWARD(Isend)
OMEGA_AMPI_FORWARD(Test)
OMEGA_AMPI_FORWARD(Waitall)
#undef OMEGA_AMPI_FORWARD

/// MPI datatype of Real (MeDiPack supplies this for the active type).
struct MpiTypes {
   MPI_Datatype MPI_TYPE =
       std::is_same_v<OMEGA::Real, float> ? MPI_FLOAT : MPI_DOUBLE;
};
inline MpiTypes *mpiTypes;
#endif

#if defined(KOKKOS_COMPILER_NVCC) || defined(KOKKOS_COMPILER_NVHPC)
// nvc++/cudafe++ fail to resolve OMEGA::operator""_Real inside some extended
// device lambdas, so we bring it into the global namespace for now.
using OMEGA::operator""_Real;
#endif

//===----------------------------------------------------------------------===//
#endif
