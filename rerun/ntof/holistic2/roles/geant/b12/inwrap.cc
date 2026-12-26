// inwrap.cc -- locate EVERY point of a vertex library in the simulated geometry (navigator, overlap-free lookup) and count the volumes.  inwrap <lib.csv> <x> <y> <z> <dx/dy> <dz/dy>
#include "DetectorConstruction.hh"
#include "G4RunManager.hh"
#include "G4Navigator.hh"
#include "G4TransportationManager.hh"
#include "G4VPhysicalVolume.hh"
#include "G4LogicalVolume.hh"
#include "G4SystemOfUnits.hh"
#include "PhysicsList.hh"
#include <fstream>
#include <sstream>
#include <map>
#include <cstdio>
int main(int c,char** a){ SimConfig cfg; cfg.gas="ArIso9010"; for(int i=0;i<5;++i) cfg.capsulePose[i]=std::stod(a[2+i]); auto* r=new G4RunManager; r->SetUserInitialization(new DetectorConstruction(cfg)); r->SetUserInitialization(new PhysicsList()); r->InitializeGeometry();
 auto* n=new G4Navigator; n->SetWorldVolume(G4TransportationManager::GetTransportationManager()->GetNavigatorForTracking()->GetWorldVolume()); std::ifstream f(a[1]); std::string l; std::getline(f,l); std::map<std::string,long> m; long N=0;
 while(std::getline(f,l)){ std::stringstream s(l); std::string v,x,y,z; std::getline(s,v,','); std::getline(s,x,','); std::getline(s,y,','); std::getline(s,z,','); auto* p=n->LocateGlobalPointAndSetup(G4ThreeVector(std::stod(x),std::stod(y),std::stod(z))*mm,nullptr,false); ++m[p?p->GetLogicalVolume()->GetName():"outside"]; ++N; }
 for(auto& k:m) printf("RESULT %s pose %s,%s,%s,%s,%s : %s %ld of %ld = %.4f %%\n",a[1],a[2],a[3],a[4],a[5],a[6],k.first.c_str(),k.second,N,100.*k.second/N); }
