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
OMEGA_CONSTANT ConstReal Pi =
    pcd::pi; // Pi (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal TwoPi =
    2.0 * pcd::pi; // 2*Pi (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal Radian =
    pcd::radian; // Radians in one degree (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal Degree =
    pcd::degree; // Degrees in one radian (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal SqrtTwo =
    pcd::square_root_of_2; // Square root of 2 (from Physical Constants
                           // Dictionary)
OMEGA_CONSTANT ConstReal SqrtThree =
    pcd::square_root_of_3; // Square root of 3 (from Physical Constants
                           // Dictionary)

// Earth constants
OMEGA_CONSTANT ConstReal Gravity =
    pcd::standard_acceleration_of_gravity; // Acceleration due to gravity ~
                                           // m/s^2 (from Physical Constants
                                           // Dictionary)
OMEGA_CONSTANT ConstReal CDay = 86400.0;   // Seconds in a calendar day ~ sec
OMEGA_CONSTANT ConstReal Omega =
    pcd::angular_velocity; // Angular velocity of the Earth ~ rad/sec (from
                           // Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal SDay =
    TwoPi / Omega; // Seconds in a sidereal day ~ sec
OMEGA_CONSTANT ConstReal REarth =
    pcd::mean_radius; // Mean radius of the Earth ~ m (from
                      // Physical Constants Dictionary)

/// Physical constants
OMEGA_CONSTANT ConstReal TkTrip =
    pcd::water_triple_point_temperature; // Triple point of fresh water ~ K
                                         // (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal TkFrz = pcd::pure_water_freezing_temperature_reference;
// Freezing point of fresh water ~ K (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal TkFrzSw =
    TkFrz - 1.8; // Freezing point of seawater ~ K
OMEGA_CONSTANT ConstReal Ct0Fw = 0.0153;
// Conservative Temperature of freshwater at 0 C (ref pressure) ~ C
OMEGA_CONSTANT ConstReal RhoAir =
    pcd::dry_air_density_at_standard_temperature_and_pressure;
// Density of air ~ kg/m^3 (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal RhoFw = pcd::pure_water_density_reference;
// Density of fresh water ~ kg/m^3 (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal RhoSw = pcd::seawater_density_reference;
// Density of seawater ~ kg/m^3 (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal RhoIce = pcd::sea_ice_density_reference;
// Density of ice ~ kg/m^3 (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal CpAir = pcd::dry_air_specific_heat_capacity_reference;
// Specific heat capacity of air ~ J/(kg*K) (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal CpFw =
    pcd::pure_water_specific_heat_capacity_reference;
// Specific heat capacity of fresh water ~ J/(kg*K) (from Physical Constants
// Dictionary)
OMEGA_CONSTANT ConstReal CpSw = pcd::seawater_specific_heat_capacity_reference;
// Specific heat capacity of seawater ~ J/(kg*K) (from Physical Constants
// Dictionary)
OMEGA_CONSTANT ConstReal Cp0Sw = pcd::seawater_specific_heat_capacity_teos10;
// Specific heat capacity of seawater for TEOS-10 ~ J/(kg*K) (from Physical
// Constants Dictionary)
OMEGA_CONSTANT ConstReal CpIce = pcd::sea_ice_specific_heat_capacity_reference;
// Specific heat capacity of ice ~ J/(kg*K) (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal LatIce = pcd::latent_heat_of_fusion_reference;
// Latent heat of fusion ~ J/kg (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal LatVap = pcd::latent_heat_of_vaporization_reference;
// Latent heat of vaporization ~ J/kg (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal LatSub = pcd::latent_heat_of_sublimation_reference;
// Latent heat of sublimation ~ J/kg (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal CondIce = pcd::sea_ice_thermal_conductivity_reference;
// Thermal conductivity of ice ~ W/(m*K) (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal OcnRefSal = pcd::ocean_reference_salinity;
// Reference ocean salinity ~ g/kg (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal IceRefSal = pcd::sea_ice_reference_salinity;
// Reference ice salinity ~ g/kg (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal Sound = pcd::speed_of_sound_in_seawater_reference;
// Speed of sound in seawater ~ m/s (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal VonKar = 0.4; // Von Karman constant ~ dimensionless
OMEGA_CONSTANT ConstReal Emiss  = 1.0; // Emissivity ~ dimensionless
OMEGA_CONSTANT ConstReal AtmRefP =
    pcd::standard_atmosphere; // Reference atmospheric pressure ~ Pa (from
                              // Physical Constants Dictionary)

// Conversion factors
OMEGA_CONSTANT ConstReal Sec2Day = 1.0 / 86400.0; // Seconds to days
OMEGA_CONSTANT ConstReal Day2Sec = 86400.0;       // Days to seconds
OMEGA_CONSTANT ConstReal Rad2Deg =
    pcd::radian; // Radians to degrees (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal Deg2Rad =
    pcd::degree; // Degrees to radians (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal Salt2PPt =
    1000.0; // Salinity (kg/kg) to parts per thousand
OMEGA_CONSTANT ConstReal SS0 = pcd::ocean_reference_salinity_teos10;
// Standard ocean reference salinity ~ g/kg (from Physical Constants Dictionary)
OMEGA_CONSTANT ConstReal Psu2Gpkg =
    pcd::reference_salinity_per_practical_salinity_teos10;
// Unit conversion factor for salinities (psu -> g/kg) (from Physical Constants
// Dictionary)
OMEGA_CONSTANT ConstReal Sfac = 0.0248826675584615; // 1 / (40 * Psu2Gpkg)
OMEGA_CONSTANT ConstReal PPt2Salt =
    1.0e-3; // Parts per thousand to salinity (kg/kg)
OMEGA_CONSTANT ConstReal Mass2Sv    = 1.0e-12;   // Mass flux (kg/s) to Sverdrup
OMEGA_CONSTANT ConstReal Heat2Pw    = 4.186e-15; // Heat flux (W) to Petawatt
OMEGA_CONSTANT ConstReal Salt2SvPpt = 1.0e-9;    // Salt flux (kg/s) to Sv*ppt
OMEGA_CONSTANT ConstReal Salt2MmDay =
    3.1536e+5;                           // Salt flux to water flux (mm/day)
OMEGA_CONSTANT ConstReal Db2Pa = 1.0e4;  // Decibar to Pascal
OMEGA_CONSTANT ConstReal Pa2Db = 1.0e-4; // Pascal to Decibar
OMEGA_CONSTANT ConstReal Cm2M  = 1.0e-2; // Centimeters to meters
OMEGA_CONSTANT ConstReal M2Cm  = 1.0e2;  // Meters to centimeters
OMEGA_CONSTANT ConstReal HFluxFac =
    1.0 / (RhoSw * Cp0Sw); // Heat flux (W/m^2) to Conserv Temp flux (C*m/s)
OMEGA_CONSTANT ConstReal FwFluxFac =
    1.e-6; // Fw flux (kg/m^2/s) to salt((msu/psu)*m/s)
OMEGA_CONSTANT ConstReal SaltFac =
    -OcnRefSal * FwFluxFac; // Fw flux (kg/m^2/s) to salt flux (msu*m/s)
OMEGA_CONSTANT ConstReal SFluxFac =
    1.e3 / RhoSw; // Salt flux (kg/m^2/s) to salinity flux (m*(g/kg)/s)

} // namespace OMEGA
#endif
