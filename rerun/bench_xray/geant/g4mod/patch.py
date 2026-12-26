"""patch.py <src> -- the edits of the private copy: the readout board in the vacuum (single-module) mode, drift gap from XR_GAP, PIXE/PAI switches, the scorer hooks"""
import sys, re
S = sys.argv[1] + '/'
def ed(f, *p):
    s = open(S + f).read()
    for a, b in p:
        if b in s: continue
        assert s.count(a) == 1, (f, a, s.count(a)); s = s.replace(a, b)
    open(S + f, 'w').write(s)
ed('src/DetectorConstruction.cc', ('if (fConfig.mode == SimMode::kVacuum) mmSpec.includeReadout = false;', 'if (std::getenv("XR_GAP")) { const double k = std::atof(std::getenv("XR_GAP")) / mmSpec.drift_mm; mmSpec.drift_mm *= k; mmSpec.cageRingW_mm *= k; mmSpec.cageRingPitch_mm *= k; mmSpec.cageRing1_mm *= k; }'),
   ('G4double worldZ = mmTotalZ + upstreamMargin + 2.5*cm;', 'G4double worldZ = 24*cm; (void)upstreamMargin;'), ('#include "G4Region.hh"\n', '#include "G4Region.hh"\n#include <cstdlib>\n'))
ed('src/PhysicsList.cc', ('    emp->SetFluo(true);\n', '    emp->SetFluo(true);\n    if (std::getenv("XR_G4PIXE")) emp->SetPixe(true);\n'), ('    auto* conf = G4Loss', '    if (std::getenv("XR_NOPAI")) return;\n    auto* conf = G4Loss'), ('#include "PhysicsList.hh"\n', '#include "PhysicsList.hh"\n#include <cstdlib>\n'))
ed('src/SteppingAction.cc', ('#include "EventData.hh"\n', '#include "EventData.hh"\n#include "XrayScorer.hh"\n'), ('void SteppingAction::UserSteppingAction(const G4Step* step) {\n', 'void SteppingAction::UserSteppingAction(const G4Step* step) {\n    if (std::getenv("XR_OUT")) { xr::Scorer::I().step(step, fpSteppingManager); return; }\n'))
ed('src/EventAction.cc', ('#include "RunAction.hh"\n', '#include "RunAction.hh"\n#include "XrayScorer.hh"\n#include "G4Threading.hh"\n'),
   ('    fData.Reset();\n', '    fData.Reset();\n    if (const char* o = std::getenv("XR_OUT")) { auto& s = xr::Scorer::I(); if (!s.f) s.open(o, G4Threading::G4GetThreadId()); s.ev = event->GetEventID(); }\n'),
   ('void EventAction::EndOfEventAction(const G4Event* event) {\n', 'void EventAction::EndOfEventAction(const G4Event* event) {\n    if (std::getenv("XR_OUT")) { xr::Scorer::I().flush(); return; }\n'))
ed('src/PrimaryGeneratorAction.cc', ('        const G4ThreeVector base = fGun->GetParticlePosition();\n', '        static const double fl = std::getenv("XR_FLIP") ? -1. : 1.;    // muon enters through the board instead of the window\n        const G4ThreeVector base(fGun->GetParticlePosition().x(), fGun->GetParticlePosition().y(), fl * -100. * mm);\n'), ('G4ThreeVector(p.ux, p.uy, p.uz).unit()', 'G4ThreeVector(p.ux, p.uy, fl * p.uz).unit()'), ('#include <algorithm>\n', '#include <algorithm>\n#include <cstdlib>\n'))
