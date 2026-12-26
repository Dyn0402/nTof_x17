// xs.cc -- K-shell ionisation cross sections by electrons in Geant4's PIXE models [barn].
#include "G4LivermoreIonisationCrossSection.hh"
#include "G4PenelopeIonisationCrossSection.hh"
#include "G4AtomicTransitionManager.hh"
#include "G4Electron.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4SystemOfUnits.hh"
#include <cstdio>
int main(){
  G4Electron::Electron(); auto* nist=G4NistManager::Instance();
  G4LivermoreIonisationCrossSection L; L.Initialise(); G4PenelopeIonisationCrossSection P;
  auto* tm=G4AtomicTransitionManager::Instance(); tm->Initialise();
  const char* N[]={"Al","Ar","Cr","Fe","Ni","Cu"}; const int Zs[]={13,18,24,26,28,29};
  printf("Z,E_MeV,livermore_b,penelope_b\n");
  for(int k=0;k<6;++k){ const int Z=Zs[k]; auto* m=nist->FindOrBuildMaterial(std::string("G4_")+N[k]);
    fprintf(stderr,"Z %d B %.3f keV omegaK %.4f\n",Z,tm->Shell(Z,0)->BindingEnergy()/keV,tm->TotalRadiativeTransitionProbability(Z,0));
    for(double e:{0.005,0.01,0.02,0.03,0.05,0.1,0.2,0.5,1.,2.,4.,6.,8.,10.,13.})
      printf("%d,%g,%.2f,%.2f\n",Z,e,L.CrossSection(Z,fKShell,e*MeV,0,m)/barn,P.CrossSection(Z,fKShell,e*MeV,0,m)/barn); }
}
