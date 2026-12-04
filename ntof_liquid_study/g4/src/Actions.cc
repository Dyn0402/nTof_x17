// Actions.cc -- see Actions.hh.
#include "Actions.hh"

#include <cmath>

#include "Config.hh"
#include "Detector.hh"
#include "G4AnalysisManager.hh"
#include "G4Event.hh"
#include "G4MuonMinus.hh"
#include "G4OpBoundaryProcess.hh"
#include "G4OpticalPhoton.hh"
#include "G4Electron.hh"
#include "G4Gamma.hh"
#include "G4ParticleGun.hh"
#include "G4PhysicalConstants.hh"
#include "G4PrimaryParticle.hh"
#include "G4PrimaryVertex.hh"
#include "G4ProcessManager.hh"
#include "G4Run.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4VProcess.hh"
#include "G4VSolid.hh"
#include "G4Material.hh"
#include "G4MaterialPropertiesTable.hh"
#include "Optics.hh"
#include "Randomize.hh"

namespace {
EventRecord gMasterDummy;  // the master books the same ntuple columns for merging
}

void EventRecord::Reset() {
  edep = trackLen = 0;
  nScint = nCer = nWls = 0;
  npe = 0;
  for (int& n : npePmt) n = 0;
  t.clear();
  pmt.clear();
}

// ---------------------------------------------------------------- generator
Generator::Generator(EventRecord* rec) : fRec(rec), fGun(new G4ParticleGun(1)) {
  // emission spectrum for the photon source, from the liquid's own table
  auto* mpt = Optics::Liquid()->GetMaterialPropertiesTable();
  auto* v = mpt->GetProperty("SCINTILLATIONCOMPONENT1");
  double acc = 0;
  for (size_t i = 0; i < v->GetVectorLength(); ++i) {
    if (i > 0) acc += 0.5 * ((*v)[i] + (*v)[i - 1]) * (v->Energy(i) - v->Energy(i - 1));
    fEmE.push_back(v->Energy(i));
    fEmCdf.push_back(acc);
  }
  for (double& c : fEmCdf) c /= acc;
}
Generator::~Generator() { delete fGun; }

double Generator::SampleWavelengthEnergy() {
  double u = G4UniformRand();
  for (size_t i = 1; i < fEmCdf.size(); ++i)
    if (u <= fEmCdf[i]) {
      double f = (u - fEmCdf[i - 1]) / std::max(fEmCdf[i] - fEmCdf[i - 1], 1e-12);
      return fEmE[i - 1] + f * (fEmE[i] - fEmE[i - 1]);
    }
  return fEmE.back();
}

bool Generator::InLiquid(const G4ThreeVector& p) const {
  return Detector::LiquidSolid()->Inside(p) == kInside;
}

void Generator::GeneratePrimaries(G4Event* ev) {
  auto& c = Config::I();
  const auto src = c.S("src");
  G4ThreeVector pos(c.D("src_x") * cm, c.D("src_y") * cm, c.D("src_z") * cm);
  G4ThreeVector dir(0, 0, 1);

  if (src == "muon") {
    if (c.B("src_random_face")) {
      pos.setX((c.D("src_xmin") + (c.D("src_xmax") - c.D("src_xmin")) * G4UniformRand()) * cm);
      pos.setY((c.D("src_ymin") + (c.D("src_ymax") - c.D("src_ymin")) * G4UniformRand()) * cm);
    }
    pos.setZ(0);
    double cmin = c.D("src_cosmin");
    double ct = cmin + (1 - cmin) * G4UniformRand(), st = std::sqrt(1 - ct * ct), ph = twopi * G4UniformRand();
    dir = {st * std::cos(ph), st * std::sin(ph), ct};
    fRec->x0 = pos.x() / cm;
    fRec->y0 = pos.y() / cm;
    fRec->z0 = 0;
    G4ThreeVector start = pos - (15 * cm / ct) * dir;  // crosses z = 0 at (x0, y0)
    fGun->SetParticleDefinition(G4MuonMinus::Definition());
    fGun->SetParticleEnergy(c.D("src_E_MeV") * MeV);
    fGun->SetParticlePosition(start);
    fGun->SetParticleMomentumDirection(dir);
    fGun->GeneratePrimaryVertex(ev);
  } else if (src == "gamma" || src == "electron") {
    if (c.B("src_random_face")) {
      // a beam over the face: (x, y) uniform, starting at z = src_z, cos(theta) to +z in [cosmin, 1]
      pos.setX((c.D("src_xmin") + (c.D("src_xmax") - c.D("src_xmin")) * G4UniformRand()) * cm);
      pos.setY((c.D("src_ymin") + (c.D("src_ymax") - c.D("src_ymin")) * G4UniformRand()) * cm);
      double cmin = c.D("src_cosmin");
      double ct = cmin + (1 - cmin) * G4UniformRand(), st = std::sqrt(1 - ct * ct), ph = twopi * G4UniformRand();
      dir = {st * std::cos(ph), st * std::sin(ph), ct};
    } else if (c.B("src_iso")) {
      double ct = 2 * G4UniformRand() - 1, st = std::sqrt(1 - ct * ct), ph = twopi * G4UniformRand();
      dir = {st * std::cos(ph), st * std::sin(ph), ct};
    }
    fRec->x0 = pos.x() / cm;
    fRec->y0 = pos.y() / cm;
    fRec->z0 = pos.z() / cm;
    fGun->SetParticleDefinition(src == "gamma" ? (G4ParticleDefinition*)G4Gamma::Definition()
                                               : (G4ParticleDefinition*)G4Electron::Definition());
    fGun->SetParticleEnergy(c.D("src_E_MeV") * MeV);
    fGun->SetParticlePosition(pos);
    fGun->SetParticleMomentumDirection(dir);
    fGun->GeneratePrimaryVertex(ev);
  } else if (src == "photon") {
    if (c.B("src_uniform")) {
      double lo[3], hi[3];
      Detector::Extent(lo, hi);
      for (int tries = 0; tries < 100000; ++tries) {
        G4ThreeVector p(lo[0] + (hi[0] - lo[0]) * G4UniformRand(), lo[1] + (hi[1] - lo[1]) * G4UniformRand(),
                        lo[2] + (hi[2] - lo[2]) * G4UniformRand());
        if (InLiquid(p)) {
          pos = p;
          break;
        }
      }
    }
    fRec->x0 = pos.x() / cm;
    fRec->y0 = pos.y() / cm;
    fRec->z0 = pos.z() / cm;
    auto* vtx = new G4PrimaryVertex(pos, 0.0);
    int n = c.Int("src_nph");
    for (int i = 0; i < n; ++i) {
      double ct = 2 * G4UniformRand() - 1, st = std::sqrt(1 - ct * ct), ph = twopi * G4UniformRand();
      G4ThreeVector d(st * std::cos(ph), st * std::sin(ph), ct);
      G4ThreeVector pol = d.orthogonal().unit().rotate(twopi * G4UniformRand(), d);
      double e = SampleWavelengthEnergy();
      auto* p = new G4PrimaryParticle(G4OpticalPhoton::Definition(), e * d.x(), e * d.y(), e * d.z());
      p->SetPolarization(pol.x(), pol.y(), pol.z());
      vtx->SetPrimary(p);
    }
    ev->AddPrimaryVertex(vtx);
  } else {
    G4Exception("Generator", "src", FatalException, ("unknown src " + src).c_str());
  }
  fRec->dx = dir.x();
  fRec->dy = dir.y();
  fRec->dz = dir.z();
  fRec->E0 = src == "photon" ? 0.0 : c.D("src_E_MeV");
}

// ---------------------------------------------------------------- event
void EventAction::BeginOfEventAction(const G4Event*) { fRec->Reset(); }

void EventAction::EndOfEventAction(const G4Event*) {
  auto* a = G4AnalysisManager::Instance();
  int col = 0;
  for (double v : {fRec->x0, fRec->y0, fRec->z0, fRec->dx, fRec->dy, fRec->dz, fRec->E0, fRec->edep, fRec->trackLen})
    a->FillNtupleDColumn(col++, v);
  for (int v : {fRec->nScint, fRec->nCer, fRec->nWls, fRec->npe}) a->FillNtupleIColumn(col++, v);
  for (int i = 0; i < 8; ++i) a->FillNtupleIColumn(col++, fRec->npePmt[i]);
  a->AddNtupleRow();
}

// ---------------------------------------------------------------- stepping
void SteppingAction::UserSteppingAction(const G4Step* step) {
  auto* track = step->GetTrack();
  if (track->GetDefinition() == G4OpticalPhoton::Definition()) {
    if (!fBoundary) {
      auto* pm = G4OpticalPhoton::Definition()->GetProcessManager();
      auto* pv = pm->GetProcessList();
      for (size_t i = 0; i < pv->size(); ++i)
        if ((*pv)[i]->GetProcessName() == "OpBoundary") fBoundary = (G4OpBoundaryProcess*)(*pv)[i];
      fMaxT = Config::I().Int("max_times");
    }
    auto* post = step->GetPostStepPoint();
    if (post->GetStepStatus() == fGeomBoundary && fBoundary && fBoundary->GetStatus() == Detection) {
      int id = post->GetPhysicalVolume() ? post->GetPhysicalVolume()->GetCopyNo() : 0;
      fRec->npe++;
      if (id >= 0 && id < 8) fRec->npePmt[id]++;
      if (fRec->t.size() < fMaxT) {
        fRec->t.push_back(post->GetGlobalTime() / ns);
        fRec->pmt.push_back(id);
      }
    }
    return;
  }
  auto* pre = step->GetPreStepPoint();
  auto* vol = pre->GetPhysicalVolume();
  if (vol && vol->GetName() == "Liquid") {
    fRec->edep += step->GetTotalEnergyDeposit() / MeV;
    if (track->GetParentID() == 0) fRec->trackLen += step->GetStepLength() / mm;
  }
}

// ---------------------------------------------------------------- stacking
G4ClassificationOfNewTrack StackingAction::ClassifyNewTrack(const G4Track* t) {
  if (t->GetDefinition() == G4OpticalPhoton::Definition() && t->GetCreatorProcess()) {
    const auto& n = t->GetCreatorProcess()->GetProcessName();
    if (n == "Scintillation") fRec->nScint++;
    else if (n == "Cerenkov") fRec->nCer++;
    else if (n == "OpWLS") fRec->nWls++;
  }
  return fUrgent;
}

// ---------------------------------------------------------------- run / output
RunAction::RunAction(EventRecord* rec) : fRec(rec ? rec : &gMasterDummy) {
  auto* a = G4AnalysisManager::Instance();
  a->SetDefaultFileType("root");
  a->SetNtupleMerging(true);
  a->SetVerboseLevel(0);
  a->CreateNtuple("ev", "liquid cell events");
  for (const char* n : {"x0", "y0", "z0", "dx", "dy", "dz", "E0", "edep", "trackLen"}) a->CreateNtupleDColumn(n);
  for (const char* n : {"nScint", "nCer", "nWls", "npe"}) a->CreateNtupleIColumn(n);
  for (int i = 0; i < 8; ++i) a->CreateNtupleIColumn("npe" + std::to_string(i));
  a->CreateNtupleDColumn("t", fRec->t);
  a->CreateNtupleIColumn("pmt", fRec->pmt);
  a->FinishNtuple();
}

void RunAction::BeginOfRunAction(const G4Run*) {
  auto* a = G4AnalysisManager::Instance();
  a->OpenFile(Config::I().S("out_file"));
}

void RunAction::EndOfRunAction(const G4Run* run) {
  auto* a = G4AnalysisManager::Instance();
  a->Write();
  a->CloseFile();
  if (IsMaster())
    G4cout << "run done: " << run->GetNumberOfEvent() << " events" << G4endl;
}

void ActionInit::BuildForMaster() const { SetUserAction(new RunAction(nullptr)); }

void ActionInit::Build() const {
  auto* rec = new EventRecord();
  SetUserAction(new Generator(rec));
  SetUserAction(new RunAction(rec));
  SetUserAction(new EventAction(rec));
  SetUserAction(new SteppingAction(rec));
  SetUserAction(new StackingAction(rec));
}
