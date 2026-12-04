// lsopt -- Geant4 optical simulation of a liquid-scintillator cell.
//
//   lsopt --out run.root --n 1000 [--threads 8] [--seed 1] [--set key=value ...]
//
// Every parameter is a Config key (include/Config.hh); the full configuration is written
// next to the output as <out>.cfg.  Output: ROOT ntuple "ev", one row per event.
#include <fstream>
#include <iostream>
#include <string>

#include "Actions.hh"
#include "Config.hh"
#include "Detector.hh"
#include "G4DecayPhysics.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4OpticalParameters.hh"
#include "G4OpticalPhysics.hh"
#include "G4RunManagerFactory.hh"
#include "G4SystemOfUnits.hh"
#include "G4VModularPhysicsList.hh"
#include "Randomize.hh"

int main(int argc, char** argv) {
  std::string out = "lsopt.root";
  long n = 100;
  int threads = 1;
  long seed = 1;
  auto& cfg = Config::I();
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value after " + a);
      return argv[++i];
    };
    if (a == "--out") out = next();
    else if (a == "--n") n = std::stol(next());
    else if (a == "--threads") threads = std::stoi(next());
    else if (a == "--seed") seed = std::stol(next());
    else if (a == "--set") {
      auto kv = next();
      auto p = kv.find('=');
      if (p == std::string::npos) throw std::runtime_error("--set expects key=value: " + kv);
      cfg.Set(kv.substr(0, p), kv.substr(p + 1));
    } else {
      std::cerr << "unknown argument " << a << "\n";
      return 1;
    }
  }
  cfg.Set("out_file", out);
  std::ofstream(out + ".cfg") << cfg.Dump() << "n=" << n << "\nseed=" << seed << "\n";
  G4Random::setTheSeed(seed);

  auto* rm = G4RunManagerFactory::CreateRunManager(threads > 1 ? G4RunManagerType::MT : G4RunManagerType::Serial);
  if (threads > 1) rm->SetNumberOfThreads(threads);
  rm->SetUserInitialization(new Detector());

  auto* phys = new G4VModularPhysicsList();
  phys->SetDefaultCutValue(0.1 * mm);
  phys->RegisterPhysics(new G4EmStandardPhysics_option4());
  phys->RegisterPhysics(new G4DecayPhysics());
  phys->RegisterPhysics(new G4OpticalPhysics());
  auto* op = G4OpticalParameters::Instance();
  op->SetProcessActivation("Cerenkov", cfg.B("cerenkov"));
  op->SetProcessActivation("OpWLS", cfg.B("wls"));
  op->SetProcessActivation("OpMieHG", false);
  op->SetScintTrackSecondariesFirst(true);
  op->SetCerenkovTrackSecondariesFirst(true);
  op->SetCerenkovMaxPhotonsPerStep(100);
  op->SetScintFiniteRiseTime(true);
  op->SetScintByParticleType(false);
  op->SetWLSTimeProfile("exponential");
  op->SetVerboseLevel(0);
  rm->SetUserInitialization(phys);
  rm->SetUserInitialization(new ActionInit());

  rm->Initialize();
  rm->BeamOn(n);
  delete rm;
  return 0;
}
