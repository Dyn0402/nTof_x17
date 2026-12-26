// pixe_slab.cc -- K X-rays made by a primary electron in one slab, per electron, with the physics list of MX17_Full_Geant, against n sigma_K omega_K L (sigma_K: Bote et al. 2009).
//   pixe_slab <off|k|full> <NIST material|ArIso> <thickness mm> <E MeV> <n>
// Prints: material,thickness,E,mode,n,K photons made by the primary, expected (path length of the primary x sigma), CPU s, photons leaving the slab.
#include "G4RunManager.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4ParticleGun.hh"
#include "G4Electron.hh"
#include "G4Gamma.hh"
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "G4NistManager.hh"
#include "G4Region.hh"
#include "G4UserLimits.hh"
#include "G4Track.hh"
#include "G4Step.hh"
#include "G4AtomicTransitionManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4Timer.hh"
#include "PhysicsList.hh"
#include "KXrayProcess.hh"
#include "DetectorConstruction.hh"
#include <cstdio>
#include <cmath>
static double gT; static std::string gM; static double exp_=0; static long nk=0, nd=0, nout=0; static double gE;
struct Det: G4VUserDetectorConstruction { G4VPhysicalVolume* Construct() override {
  auto* n=G4NistManager::Instance(); auto* vac=n->FindOrBuildMaterial("G4_Galactic"); G4Material* m;
  if(gM=="ArIso"){ m=new G4Material("ArIso9010",1.63*mg/cm3,3,kStateGas,293.15*kelvin,0.949*atmosphere); m->AddElement(n->FindOrBuildElement("Ar"),0.861); m->AddElement(n->FindOrBuildElement("C"),0.115); m->AddElement(n->FindOrBuildElement("H"),0.024);} else m=n->FindOrBuildMaterial(gM);
  auto* w=new G4LogicalVolume(new G4Box("W",1*m_,1*m_,1*m_),vac,"W"); auto* s=new G4LogicalVolume(new G4Box("S",.5*m_,.5*m_,gT/2),m,"S"); new G4PVPlacement(nullptr,G4ThreeVector(),s,"S",w,false,0);
  if(gM=="ArIso"){ auto* r=new G4Region(kGasRegionName); r->AddRootLogicalVolume(s); s->SetUserLimits(new G4UserLimits(0.1*mm)); }
  return new G4PVPlacement(nullptr,G4ThreeVector(),w,"W",nullptr,false,0);} static constexpr double m_=1000.; };
struct Gun: G4VUserPrimaryGeneratorAction { G4ParticleGun g{1}; void GeneratePrimaries(G4Event* e) override { g.SetParticleDefinition(G4Electron::Electron()); g.SetParticleEnergy(gE); g.SetParticlePosition({0,0,-gT/2-1}); g.SetParticleMomentumDirection({0,0,1}); g.GeneratePrimaryVertex(e);} };
struct St: G4UserSteppingAction { void UserSteppingAction(const G4Step* s) override {
  auto* t=s->GetTrack(); auto* v=s->GetPreStepPoint()->GetPhysicalVolume(); if(v->GetName()!="S") return; auto* m=s->GetPreStepPoint()->GetMaterial(); auto* tm=G4AtomicTransitionManager::Instance();
  if(t->GetDefinition()==G4Electron::Electron()) for(auto* q:*s->GetSecondaryInCurrentStep()) if(q->GetDefinition()==G4Gamma::Gamma()){
     const auto p=q->GetCreatorProcess()?q->GetCreatorProcess()->GetProcessName():""; if(p=="eBrem"||p=="annihil") continue; const double e=q->GetKineticEnergy(); 
     for(size_t i=0;i<m->GetNumberOfElements();++i){ int Z=m->GetElement(i)->GetZasInt(); if(Z<13) continue; auto* sh=tm->ReachableShell(Z,0); for(size_t k=0;k<sh->TransitionEnergies().size();++k) if(std::abs(sh->TransitionEnergy(k)-e)<0.1*eV){ if(t->GetTrackID()==1) ++nk; else ++nd; k=999; i=999; break; } } }
  if(t->GetTrackID()==1) for(size_t i=0;i<m->GetNumberOfElements();++i){ int Z=m->GetElement(i)->GetZasInt(); if(Z>=13) exp_+=m->GetVecNbOfAtomsPerVolume()[i]*tm->TotalRadiativeTransitionProbability(Z,0)*KXrayProcess::SigmaK(Z,s->GetPreStepPoint()->GetKineticEnergy())*s->GetStepLength(); }
  if(t->GetDefinition()==G4Gamma::Gamma()&&t->GetKineticEnergy()<12*keV&&s->GetPostStepPoint()->GetPhysicalVolume()&&s->GetPostStepPoint()->GetPhysicalVolume()->GetName()=="W") ++nout; } };
int main(int c,char** a){ std::string mode=a[1]; gM=a[2]; gT=std::stod(a[3]); gE=std::stod(a[4]); long n=std::stol(a[5]); auto* r=new G4RunManager; r->SetUserInitialization(new Det); r->SetUserInitialization(new PhysicsList(1.,100.,false,false,mode)); r->SetUserAction(new Gun); r->SetUserAction(new St); r->Initialize(); r->BeamOn(1); exp_=0; nk=nd=nout=0;
  G4Timer T; T.Start(); r->BeamOn(n); T.Stop(); printf("RESULT %s,%g,%g,%s,%ld,%ld,%.2f,%.3f,%.3f,%ld,%ld,%.2f\n",gM.c_str(),gT,gE,mode.c_str(),n,nk,exp_,nk/exp_,std::sqrt((double)nk)/exp_,nd,nout,T.GetUserElapsed()); }
