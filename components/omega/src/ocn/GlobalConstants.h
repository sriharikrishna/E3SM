#ifndef OMEGA_GLOBALCONSTANTS_H
#define OMEGA_GLOBALCONSTANTS_H
//===-- ocn/GlobalConstants.h - Global Constants --------------------*- C++
//-*-===//
//
/// \file
/// \brief Contains global constants for use across Omega
///
/// This header defines constants to be used across Omega (to be replaced by a
/// shared E3SM constants file when that becomes available)
//
//===----------------------------------------------------------------------===//

#include "DataTypes.h"
#include "pcd_const.h"
#include <cmath>

namespace OMEGA {

// Mathematical constants
constexpr ConstReal Pi = pcd::pi; // Pi (from Physical Constants Dictionary)
constexpr ConstReal TwoPi =
    2.0 * pcd::pi; // 2*Pi (from Physical Constants Dictionary)
constexpr ConstReal Radian =
    pcd::radian; // Radians in one degree (from Physical Constants Dictionary)
constexpr ConstReal Degree =
    pcd::degree; // Degrees in one radian (from Physical Constants Dictionary)
constexpr ConstReal SqrtTwo =
    pcd::square_root_of_2; // Square root of 2 (from Physical Constants
                           // Dictionary)
constexpr ConstReal SqrtThree =
    pcd::square_root_of_3; // Square root of 3 (from Physical Constants
                           // Dictionary)

// Earth constants
constexpr ConstReal Gravity =
    pcd::standard_acceleration_of_gravity; // Acceleration due to gravity ~
                                           // m/s^2 (from Physical Constants
                                           // Dictionary)
constexpr ConstReal CDay = 86400.0;             // Seconds in a calendar day ~ sec
constexpr ConstReal Omega =
    pcd::angular_velocity; // Angular velocity of the Earth ~ rad/sec (from
                           // Physical Constants Dictionary)
constexpr ConstReal SDay   = TwoPi / Omega;    // Seconds in a sidereal day ~ sec
constexpr ConstReal REarth = pcd::mean_radius; // Mean radius of the Earth ~ m (from
                                          // Physical Constants Dictionary)

/// Physical constants
constexpr ConstReal TkTrip =
    pcd::water_triple_point_temperature; // Triple point of fresh water ~ K
                                         // (from Physical Constants Dictionary)
constexpr ConstReal TkFrz = pcd::pure_water_freezing_temperature_reference;
// Freezing point of fresh water ~ K (from Physical Constants Dictionary)
constexpr ConstReal TkFrzSw = TkFrz - 1.8; // Freezing point of seawater ~ K
constexpr ConstReal Ct0Fw   = 0.0153;
// Conservative Temperature of freshwater at 0 C (ref pressure) ~ C
constexpr ConstReal RhoAir =
    pcd::dry_air_density_at_standard_temperature_and_pressure;
// Density of air ~ kg/m^3 (from Physical Constants Dictionary)
constexpr ConstReal RhoFw = pcd::pure_water_density_reference;
// Density of fresh water ~ kg/m^3 (from Physical Constants Dictionary)
constexpr ConstReal RhoSw = pcd::seawater_density_reference;
// Density of seawater ~ kg/m^3 (from Physical Constants Dictionary)
constexpr ConstReal RhoIce = pcd::sea_ice_density_reference;
// Density of ice ~ kg/m^3 (from Physical Constants Dictionary)
constexpr ConstReal CpAir = pcd::dry_air_specific_heat_capacity_reference;
// Specific heat capacity of air ~ J/(kg*K) (from Physical Constants Dictionary)
constexpr ConstReal CpFw = pcd::pure_water_specific_heat_capacity_reference;
// Specific heat capacity of fresh water ~ J/(kg*K) (from Physical Constants
// Dictionary)
constexpr ConstReal CpSw = pcd::seawater_specific_heat_capacity_reference;
// Specific heat capacity of seawater ~ J/(kg*K) (from Physical Constants
// Dictionary)
constexpr ConstReal Cp0Sw = pcd::seawater_specific_heat_capacity_teos10;
// Specific heat capacity of seawater for TEOS-10 ~ J/(kg*K) (from Physical
// Constants Dictionary)
constexpr ConstReal CpIce = pcd::sea_ice_specific_heat_capacity_reference;
// Specific heat capacity of ice ~ J/(kg*K) (from Physical Constants Dictionary)
constexpr ConstReal LatIce = pcd::latent_heat_of_fusion_reference;
// Latent heat of fusion ~ J/kg (from Physical Constants Dictionary)
constexpr ConstReal LatVap = pcd::latent_heat_of_vaporization_reference;
// Latent heat of vaporization ~ J/kg (from Physical Constants Dictionary)
constexpr ConstReal LatSub = pcd::latent_heat_of_sublimation_reference;
// Latent heat of sublimation ~ J/kg (from Physical Constants Dictionary)
constexpr ConstReal CondIce = pcd::sea_ice_thermal_conductivity_reference;
// Thermal conductivity of ice ~ W/(m*K) (from Physical Constants Dictionary)
constexpr ConstReal OcnRefSal = pcd::ocean_reference_salinity;
// Reference ocean salinity ~ g/kg (from Physical Constants Dictionary)
constexpr ConstReal IceRefSal = pcd::sea_ice_reference_salinity;
// Reference ice salinity ~ g/kg (from Physical Constants Dictionary)
constexpr ConstReal Sound = pcd::speed_of_sound_in_seawater_reference;
// Speed of sound in seawater ~ m/s (from Physical Constants Dictionary)
constexpr ConstReal VonKar = 0.4; // Von Karman constant ~ dimensionless
constexpr ConstReal Emiss  = 1.0; // Emissivity ~ dimensionless
constexpr ConstReal AtmRefP =
    pcd::standard_atmosphere; // Reference atmospheric pressure ~ Pa (from
                              // Physical Constants Dictionary)

// Conversion factors
constexpr ConstReal Sec2Day = 1.0 / 86400.0; // Seconds to days
constexpr ConstReal Day2Sec = 86400.0;       // Days to seconds
constexpr ConstReal Rad2Deg =
    pcd::radian; // Radians to degrees (from Physical Constants Dictionary)
constexpr ConstReal Deg2Rad =
    pcd::degree; // Degrees to radians (from Physical Constants Dictionary)
constexpr ConstReal Salt2PPt = 1000.0; // Salinity (kg/kg) to parts per thousand
constexpr ConstReal SS0      = pcd::ocean_reference_salinity_teos10;
// Standard ocean reference salinity ~ g/kg (from Physical Constants Dictionary)
constexpr ConstReal Psu2Gpkg = pcd::reference_salinity_per_practical_salinity_teos10;
// Unit conversion factor for salinities (psu -> g/kg) (from Physical Constants
// Dictionary)
constexpr ConstReal Sfac       = 0.0248826675584615; // 1 / (40 * Psu2Gpkg)
constexpr ConstReal PPt2Salt   = 1.0e-3;    // Parts per thousand to salinity (kg/kg)
constexpr ConstReal Mass2Sv    = 1.0e-12;   // Mass flux (kg/s) to Sverdrup
constexpr ConstReal Heat2Pw    = 4.186e-15; // Heat flux (W) to Petawatt
constexpr ConstReal Salt2SvPpt = 1.0e-9;    // Salt flux (kg/s) to Sv*ppt
constexpr ConstReal Salt2MmDay = 3.1536e+5; // Salt flux to water flux (mm/day)
constexpr ConstReal Db2Pa      = 1.0e4;     // Decibar to Pascal
constexpr ConstReal Pa2Db      = 1.0e-4;    // Pascal to Decibar
constexpr ConstReal Cm2M       = 1.0e-2;    // Centimeters to meters
constexpr ConstReal M2Cm       = 1.0e2;     // Meters to centimeters
constexpr ConstReal HFluxFac =
    1.0 / (RhoSw * Cp0Sw); // Heat flux (W/m^2) to Conserv Temp flux (C*m/s)
constexpr ConstReal FwFluxFac = 1.e-6; // Fw flux (kg/m^2/s) to salt((msu/psu)*m/s)
constexpr ConstReal SaltFac =
    -OcnRefSal * FwFluxFac; // Fw flux (kg/m^2/s) to salt flux (msu*m/s)
constexpr ConstReal SFluxFac =
    1.e3 / RhoSw; // Salt flux (kg/m^2/s) to salinity flux (m*(g/kg)/s)

} // namespace OMEGA
#endif
