//===-- drivers/standalone/OceanDriver.cpp - Standalone driver --*- C++ -*-===//
//
//
//===----------------------------------------------------------------------===//

#include "OceanDriver.h"
#include "DataTypes.h"
#include "MathUtils.h"
#include "OceanState.h"
#include "OmegaKokkos.h"
#include "Pacer.h"
#include "TimeMgr.h"
#include "TimeStepper.h"
#include <mpi.h>

#include <cfenv>
#include <cstdlib>
#include <iostream>

int main(int argc, char **argv) {

   int ErrAll;
   int ErrCurr;
   int ErrFinalize;

#ifdef USE_CODIPACK
#if defined(_GNU_SOURCE) && !defined(__APPLE__)
   // Set OMEGA_NO_FPE_TRAP to run without trapping (e.g. to compare the
   // primal against a non-AD build that has no trap).
   if (std::getenv("OMEGA_NO_FPE_TRAP") == nullptr &&
       -1 == feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW)) {
      std::cerr << "error when trying to trap floating-point exceptions"
                << std::endl;
   }
#else
   std::cerr << "no support for trapping floating-point exceptions"
             << std::endl;
#endif
#endif // USE_CODIPACK

   AMPI_Init(&argc, &argv); // initialize MPI
   mpiTypes = new MpiTypes;
   Kokkos::initialize(); // initialize Kokkos
   Pacer::initialize(MPI_COMM_WORLD);
   Pacer::setPrefix("Omega:");

   Pacer::start("Init", 0);
   ErrCurr = OMEGA::ocnInit(MPI_COMM_WORLD);
   if (ErrCurr != 0)
      LOG_ERROR("Error initializing OMEGA");
   Pacer::stop("Init", 0);

   // Get time information
   OMEGA::TimeStepper *DefStepper = OMEGA::TimeStepper::getDefault();
   OMEGA::Alarm *EndAlarm         = DefStepper->getEndAlarm();
   OMEGA::Clock *ModelClock       = DefStepper->getClock();
   OMEGA::TimeInstant CurrTime    = ModelClock->getCurrentTime();

   Pacer::start("RunLoop", 0);
   while (ErrCurr == 0 && !(EndAlarm->isRinging())) {

      ErrCurr = OMEGA::ocnRun(CurrTime);

      if (ErrCurr != 0)
         LOG_ERROR("Error advancing Omega run interval");
   }
   Pacer::stop("RunLoop", 0);

   Pacer::start("Finalize", 0);
   ErrFinalize = OMEGA::ocnFinalize(CurrTime);
   if (ErrFinalize != 0)
      LOG_ERROR("Error finalizing OMEGA");
   Pacer::stop("Finalize", 0);

   ErrAll = OMEGA::Math::abs(ErrCurr) + OMEGA::Math::abs(ErrFinalize);
   if (ErrAll == 0) {
      LOG_INFO("OMEGA successfully completed");
   } else {
      LOG_ERROR("OMEGA terminating due to error");
   }

   Pacer::print("omega", OMEGA::printTimingAllRanks());
   Pacer::finalize();

   Kokkos::finalize();
   AMPI_Barrier(MPI_COMM_WORLD);
   delete mpiTypes;
   AMPI_Finalize();

   if (ErrAll >= 256)
      ErrAll = 255;
   return ErrAll;
}

//===----------------------------------------------------------------------===//
