// Actions.hh -- source, per-event record and output.
#pragma once

#include <vector>

#include "G4ThreeVector.hh"

#include "G4UserEventAction.hh"
#include "G4UserRunAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserPrimaryGeneratorAction.hh"

class G4ParticleGun;
class G4OpBoundaryProcess;
class G4Navigator;

struct EventRecord {
  double x0 = 0, y0 = 0, z0 = 0, dx = 0, dy = 0, dz = 0, E0 = 0;
  double edep = 0;           // MeV in the liquid
  double trackLen = 0;       // mm, primary track length in the liquid
  int nScint = 0, nCer = 0, nWls = 0;
  int npe = 0;
  int npePmt[8] = {0};
  std::vector<double> t;     // pe times, ns
  std::vector<int> pmt;      // pe PMT copy number
  void Reset();
};

class Generator : public G4VUserPrimaryGeneratorAction {
 public:
  explicit Generator(EventRecord* rec);
  ~Generator() override;
  void GeneratePrimaries(G4Event*) override;

 private:
  double SampleWavelengthEnergy();
  bool InLiquid(const G4ThreeVector& p) const;
  EventRecord* fRec;
  G4ParticleGun* fGun;
  std::vector<double> fEmE, fEmCdf;
};

class EventAction : public G4UserEventAction {
 public:
  explicit EventAction(EventRecord* rec) : fRec(rec) {}
  void BeginOfEventAction(const G4Event*) override;
  void EndOfEventAction(const G4Event*) override;

 private:
  EventRecord* fRec;
};

class SteppingAction : public G4UserSteppingAction {
 public:
  explicit SteppingAction(EventRecord* rec) : fRec(rec) {}
  void UserSteppingAction(const G4Step*) override;

 private:
  EventRecord* fRec;
  G4OpBoundaryProcess* fBoundary = nullptr;
  size_t fMaxT = 0;
};

class StackingAction : public G4UserStackingAction {
 public:
  explicit StackingAction(EventRecord* rec) : fRec(rec) {}
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track*) override;

 private:
  EventRecord* fRec;
};

class RunAction : public G4UserRunAction {
 public:
  explicit RunAction(EventRecord* rec);
  void BeginOfRunAction(const G4Run*) override;
  void EndOfRunAction(const G4Run*) override;

 private:
  EventRecord* fRec;
};

class ActionInit : public G4VUserActionInitialization {
 public:
  void Build() const override;
  void BuildForMaster() const override;
};
