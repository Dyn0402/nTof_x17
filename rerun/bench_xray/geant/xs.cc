// xs.cc -- Livermore K-shell ionisation cross sections [barn] used by XrayScorer.hh, against electron kinetic energy
#include "G4LivermoreIonisationCrossSection.hh"
#include "G4AtomicTransitionManager.hh"
#include "G4NistManager.hh"
#include "G4ProductionCutsTable.hh"
#include "G4MaterialCutsCouple.hh"
#include "G4SystemOfUnits.hh"
#include <cstdio>
int main() { G4AtomicTransitionManager::Instance()->Initialise(); for (const char* m : {"G4_Ar", "G4_Cr", "G4_Fe", "G4_Ni", "G4_Cu"}) G4NistManager::Instance()->FindOrBuildMaterial(m); G4LivermoreIonisationCrossSection c; for (double T : {0.05, 1., 10., 20., 100., 1000.}) { std::printf("T %8.2f MeV", T); for (int Z : {18, 24, 26, 28, 29}) std::printf("  Z%d %7.1f", Z, c.CrossSection(Z, G4AtomicShellEnumerator(0), T * MeV) / barn); std::printf("\n"); } }
