// nscat.cc -- neutron scattering out of thin targets with the physics list of MX17_Full_Geant: cross section [mb] for a neutron above 13.6 MeV to leave at 45-135 deg (towards the arms), below and above the 20 MeV limit of the HP data.
//   nscat <He3|C|Al|H> <E MeV> <n>
#include "G4RunManager.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4ParticleGun.hh"
#include "G4Neutron.hh"
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "G4NistManager.hh"
#include "G4Isotope.hh"
#include "G4Element.hh"
#include "G4Track.hh"
#include "G4Step.hh"
#include "G4VProcess.hh"
#include "G4SystemOfUnits.hh"
#include "PhysicsList.hh"
#include <cstdio>
static std::string gM; static double gE; static long nEl=0,nIn=0,nSide=0,nSideAll=0,nBack=0; static double gNT;
struct Det: G4VUserDetectorConstruction { G4VPhysicalVolume* Construct() override { auto* n=G4NistManager::Instance(); G4Material* m;
  if(gM=="He3"){ auto* i=new G4Isotope("He3",2,3,3.016*CLHEP::g/mole); auto* e=new G4Element("He3e","He3",1); e->AddIsotope(i,1.); m=new G4Material("He3m",1.*CLHEP::g/cm3,1); m->AddElement(e,1); } else { m=new G4Material("T",1.*CLHEP::g/cm3,1); m->AddElement(n->FindOrBuildElement(gM),1); }
  double A=m->GetTotNbOfAtomsPerVolume(); double T=0.02/(A*barn); gNT=A*T;     // 2 % interaction for 1 b
  auto* w=new G4LogicalVolume(new G4Box("W",10*CLHEP::m,10*CLHEP::m,10*CLHEP::m),n->FindOrBuildMaterial("G4_Galactic"),"W"); auto* s=new G4LogicalVolume(new G4Box("S",T/2,T/2,T/2),m,"S"); new G4PVPlacement(nullptr,G4ThreeVector(),s,"S",w,false,0); return new G4PVPlacement(nullptr,G4ThreeVector(),w,"W",nullptr,false,0);} };
struct Gun: G4VUserPrimaryGeneratorAction { G4ParticleGun g{1}; void GeneratePrimaries(G4Event* e) override { g.SetParticleDefinition(G4Neutron::Neutron()); g.SetParticleEnergy(gE); g.SetParticlePosition({0,0,-1*CLHEP::m}); g.SetParticleMomentumDirection({0,0,1}); g.GeneratePrimaryVertex(e);} };
struct St: G4UserSteppingAction { void UserSteppingAction(const G4Step* s) override { auto* t=s->GetTrack(); if(t->GetDefinition()!=G4Neutron::Neutron()){ t->SetTrackStatus(fStopAndKill); return; }
  if(t->GetTrackID()==1&&s->GetPreStepPoint()->GetPhysicalVolume()->GetName()=="S"){ auto* p=s->GetPostStepPoint()->GetProcessDefinedStep(); if(p){ if(p->GetProcessName()=="hadElastic") ++nEl; if(p->GetProcessName()=="neutronInelastic") ++nIn; } }
  if(s->GetPreStepPoint()->GetPhysicalVolume()->GetName()=="W"&&(t->GetTrackID()!=1||t->GetPosition().z()>0||t->GetMomentumDirection().z()<0.9999)){ double c=t->GetMomentumDirection().z(); double e=t->GetKineticEnergy(); if(c>0.99999999&&t->GetTrackID()==1){ t->SetTrackStatus(fStopAndKill); return; } if(std::abs(c)<0.7071){ if(e>13.6*MeV) ++nSide; ++nSideAll; } t->SetTrackStatus(fStopAndKill);} } };
int main(int,char** a){ gM=a[1]; gE=std::stod(a[2]); long n=std::stol(a[3]); auto* r=new G4RunManager; r->SetUserInitialization(new Det); r->SetUserInitialization(new PhysicsList()); r->SetUserAction(new Gun); r->SetUserAction(new St); r->Initialize(); r->BeamOn(n); double k=1./(gNT*n)/millibarn;
  printf("RESULT %s,%g,%.0f,%.0f,%.1f,%.1f,%.1f\n",gM.c_str(),gE,nEl*k,nIn*k,nSide*k,std::sqrt((double)nSide)*k,nSideAll*k); }
