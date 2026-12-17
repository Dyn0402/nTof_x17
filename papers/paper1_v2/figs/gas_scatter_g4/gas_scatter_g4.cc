// gas_scatter_g4.cc -- Paper I: multiple scattering of the primary in a slab of the bench drift gas (Geant4).
//
//   gas_scatter_g4 <particle> <T_MeV> <n_events> <out.bin> [seed=1] [gap_mm=30] [max_step_mm=0.1]
//
// Geometry: a vacuum world and one slab of Ar/iC4H10 95/5 by volume at 1 atm, 20 C (density and mass fractions as in
// papers/paper1_v2/figs/mcs_common.py: Ar 1.662 mg/cm3, isobutane 2.489 mg/cm3), gap_mm thick along z, 1 m x 1 m
// transverse. The primary starts 1 um in front of the slab, at normal incidence (+z).
// Physics: G4EmStandardPhysics_option4 (Goudsmit-Saunderson MSC with Mott correction for e+-, the most accurate
// low-energy option) + G4StepLimiterPhysics, with G4UserLimits max step = max_step_mm in the gas. Secondaries are
// killed at birth (they do not change the primary; only the primary is recorded).
//
// Output (binary, little-endian), one record per event:
//   int32 npts, int32 status (0 stopped in gas, 1 left through the downstream face, 2 backscattered out of the
//   upstream face, 3 left through a side), float32 T_entry, T_exit [MeV], max_defl [rad] (largest change of direction
//   in one step), exit direction (ux, uy, uz), then npts x (x, y, z) float32 [mm]: the entry point and the post-step
//   point of every step of the primary in the gas (z measured from the entry face).
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4ClassificationOfNewTrack.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PVPlacement.hh"
#include "G4RunManagerFactory.hh"
#include "G4StepLimiterPhysics.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserEventAction.hh"
#include "G4UserLimits.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"

namespace {
double gGap = 30.0 * mm;
double gMaxStep = 0.1 * mm;
G4VPhysicalVolume* gGasPV = nullptr;
}  // namespace

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto nist = G4NistManager::Instance();
    const double T = 293.15 * kelvin, P = 1 * atmosphere;
    auto ar = nist->FindOrBuildMaterial("G4_Ar");
    auto iso = new G4Material("isobutane", 2.489 * mg / cm3, 2, kStateGas, T, P);
    iso->AddElement(nist->FindOrBuildElement("C"), 4);
    iso->AddElement(nist->FindOrBuildElement("H"), 10);
    iso->GetIonisation()->SetMeanExcitationEnergy(48.3 * eV);  // NIST value for butane
    const double rAr = 1.662, rIso = 2.489;                    // mg/cm3 (PDG, 20 C, 1 atm)
    const double rho = 0.95 * rAr + 0.05 * rIso;
    const double wAr = 0.95 * rAr / rho;
    auto gas = new G4Material("ArIso95_5", rho * mg / cm3, 2, kStateGas, T, P);
    gas->AddMaterial(ar, wAr);
    gas->AddMaterial(iso, 1 - wAr);
    G4cout << "GASINFO rho_mg_cm3 " << gas->GetDensity() / (mg / cm3) << " w_Ar " << wAr << " X0_m "
           << gas->GetRadlen() / m << " G4_Ar_rho_mg_cm3 " << ar->GetDensity() / (mg / cm3) << G4endl;

    auto vac = nist->FindOrBuildMaterial("G4_Galactic");
    auto worldS = new G4Box("World", 0.6 * m, 0.6 * m, 0.6 * m);
    auto worldL = new G4LogicalVolume(worldS, vac, "World");
    auto worldP = new G4PVPlacement(nullptr, {}, worldL, "World", nullptr, false, 0);
    auto gasS = new G4Box("Gas", 0.5 * m, 0.5 * m, 0.5 * gGap);
    auto gasL = new G4LogicalVolume(gasS, gas, "Gas");
    gasL->SetUserLimits(new G4UserLimits(gMaxStep));
    gGasPV = new G4PVPlacement(nullptr, {}, gasL, "Gas", worldL, false, 0);
    return worldP;
  }
};

class Physics : public G4VModularPhysicsList {
 public:
  Physics() {
    SetVerboseLevel(0);
    RegisterPhysics(new G4EmStandardPhysics_option4());
    RegisterPhysics(new G4StepLimiterPhysics());
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun(const std::string& particle, double T) {
    gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(particle));
    gun_.SetParticleEnergy(T);
    gun_.SetParticleMomentumDirection({0, 0, 1});
    gun_.SetParticlePosition({0, 0, -0.5 * gGap - 1 * um});
  }
  void GeneratePrimaries(G4Event* ev) override { gun_.GeneratePrimaryVertex(ev); }

 private:
  G4ParticleGun gun_{1};
};

struct Record {
  std::vector<float> pts;
  int32_t status = 0;
  float tIn = 0, tOut = 0, maxDefl = 0, ux = 0, uy = 0, uz = 0;
  bool done = false;
};

class Stepping : public G4UserSteppingAction {
 public:
  explicit Stepping(Record& r) : r_(r) {}
  void UserSteppingAction(const G4Step* s) override {
    auto tr = s->GetTrack();
    if (tr->GetTrackID() != 1 || r_.done) return;
    auto pre = s->GetPreStepPoint();
    auto post = s->GetPostStepPoint();
    if (pre->GetPhysicalVolume() != gGasPV) return;
    const double z0 = -0.5 * gGap;
    if (r_.pts.empty()) {
      auto p = pre->GetPosition();
      r_.pts.insert(r_.pts.end(), {float(p.x() / mm), float(p.y() / mm), float((p.z() - z0) / mm)});
      r_.tIn = pre->GetKineticEnergy() / MeV;
    }
    auto q = post->GetPosition();
    r_.pts.insert(r_.pts.end(), {float(q.x() / mm), float(q.y() / mm), float((q.z() - z0) / mm)});
    double defl = pre->GetMomentumDirection().angle(post->GetMomentumDirection());
    if (defl > r_.maxDefl) r_.maxDefl = float(defl);
    if (post->GetStepStatus() == fGeomBoundary) {
      auto u = post->GetMomentumDirection();
      r_.ux = u.x(); r_.uy = u.y(); r_.uz = u.z();
      r_.tOut = post->GetKineticEnergy() / MeV;
      if (std::abs(q.z() - 0.5 * gGap) < 1e-6 * mm) r_.status = 1;
      else if (std::abs(q.z() + 0.5 * gGap) < 1e-6 * mm) r_.status = 2;
      else r_.status = 3;
      r_.done = true;
    }
  }

 private:
  Record& r_;
};

class Stacking : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    return t->GetParentID() == 0 ? fUrgent : fKill;
  }
};

class EventAct : public G4UserEventAction {
 public:
  EventAct(Record& r, std::ofstream& out) : r_(r), out_(out) {}
  void BeginOfEventAction(const G4Event*) override { r_ = Record(); }
  void EndOfEventAction(const G4Event*) override {
    int32_t n = int32_t(r_.pts.size() / 3);
    out_.write(reinterpret_cast<const char*>(&n), 4);
    out_.write(reinterpret_cast<const char*>(&r_.status), 4);
    float h[6] = {r_.tIn, r_.tOut, r_.maxDefl, r_.ux, r_.uy, r_.uz};
    out_.write(reinterpret_cast<const char*>(h), sizeof h);
    out_.write(reinterpret_cast<const char*>(r_.pts.data()), r_.pts.size() * sizeof(float));
  }

 private:
  Record& r_;
  std::ofstream& out_;
};

class Actions : public G4VUserActionInitialization {
 public:
  Actions(std::string p, double T, std::ofstream& out) : p_(std::move(p)), T_(T), out_(out) {}
  void Build() const override {
    SetUserAction(new Gun(p_, T_));
    SetUserAction(new Stepping(rec_));
    SetUserAction(new Stacking);
    SetUserAction(new EventAct(rec_, out_));
  }

 private:
  std::string p_;
  double T_;
  std::ofstream& out_;
  mutable Record rec_;
};

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0] << " <particle> <T_MeV> <n_events> <out.bin> [seed] [gap_mm] [max_step_mm]\n";
    return 2;
  }
  const std::string particle = argv[1];
  const double T = std::atof(argv[2]) * MeV;
  const int n = std::atoi(argv[3]);
  const long seed = argc > 5 ? std::atol(argv[5]) : 1;
  if (argc > 6) gGap = std::atof(argv[6]) * mm;
  if (argc > 7) gMaxStep = std::atof(argv[7]) * mm;
  G4Random::setTheSeed(seed);

  std::ofstream out(argv[4], std::ios::binary);
  auto rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
  rm->SetUserInitialization(new Detector);
  rm->SetUserInitialization(new Physics);
  rm->SetUserInitialization(new Actions(particle, T, out));
  rm->Initialize();
  rm->BeamOn(n);
  delete rm;
  out.close();
  std::cout << "DONE " << particle << " " << T / MeV << " MeV, " << n << " events -> " << argv[4] << "\n";
  return 0;
}
