// XrayScorer.hh -- bench X-ray study (2026-12-26). Header-only add-on to a private copy of MX17_Geant mm_sim.
// 1. Biased PIXE: Geant4 11.3 gives GeV muons no K-shell cross section (its proton models end near 100 MeV) and asks that the continuous loss of
//    the step exceeds the binding energy, which fails in 9 um foils. So for every charged step (mu, e+-) in every material the K vacancies are
//    sampled here from the Livermore electron cross section at equal velocity, times B; the fluorescence photon gets weight 1/B.
// 2. One record per track that deposits in the drift gas, plus every photon that converts there (origin volume, energy, creator, weight).
#pragma once
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4VProcess.hh"
#include "G4Electron.hh"
#include "G4Gamma.hh"
#include "G4LossTableManager.hh"
#include "G4VAtomDeexcitation.hh"
#include "G4EmParameters.hh"
#include "G4AtomicShell.hh"
#include "G4LivermoreIonisationCrossSection.hh"
#include "G4SteppingManager.hh"
#include "G4Poisson.hh"
#include "G4SystemOfUnits.hh"
#include "G4PhysicalConstants.hh"
#include <unordered_map>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <string>
namespace xr {
struct Rec { int ev, trk, par, pdg; char vol[20], proc[16]; float w, ke, ox, oy, oz, e, x, y, z, sxx, syy, szz, x0, x1, y0, y1, z0, z1, px, py, pz, pmag; };
static_assert(sizeof(Rec) == 16 + 36 + 88 + 0, "packing");
struct Scorer {
    FILE* f = nullptr; double B = std::getenv("XR_BIAS") ? std::atof(std::getenv("XR_BIAS")) : 0.; std::unordered_map<int, Rec> t; int ev = -1; double nmu = 0;
    static Scorer& I() { static thread_local Scorer s; return s; }
    void open(const std::string& base, int id) { f = std::fopen((base + "_t" + std::to_string(id) + ".bin").c_str(), "wb"); }
    void flush() { for (auto& kv : t) { Rec& r = kv.second; if (r.e > 0 || r.pdg == 22) { if (r.e > 0) { r.x /= r.e; r.y /= r.e; r.z /= r.e; r.sxx = r.sxx / r.e - r.x * r.x; r.syy = r.syy / r.e - r.y * r.y; r.szz = r.szz / r.e - r.z * r.z; } std::fwrite(&r, sizeof(Rec), 1, f); } } t.clear(); }
    ~Scorer() { if (f) std::fclose(f); }
    Rec& get(const G4Track* k) {
        auto it = t.find(k->GetTrackID()); if (it != t.end()) return it->second;
        Rec r{}; r.ev = ev; r.trk = k->GetTrackID(); r.par = k->GetParentID(); r.pdg = k->GetDefinition()->GetPDGEncoding(); auto* lv = k->GetLogicalVolumeAtVertex();
        std::snprintf(r.vol, 20, "%s", lv ? lv->GetName().c_str() : "?"); const auto* p = k->GetCreatorProcess(); std::snprintf(r.proc, 16, "%s", k->GetWeight() < 0.999 && r.pdg == 22 ? "PIXE" : p ? p->GetProcessName().c_str() : "primary");
        r.w = k->GetWeight(); r.ke = k->GetVertexKineticEnergy() / keV; auto o = k->GetVertexPosition(); r.ox = o.x(); r.oy = o.y(); r.oz = o.z(); r.x0 = r.y0 = r.z0 = 1e9; r.x1 = r.y1 = r.z1 = -1e9; return t.emplace(r.trk, r).first->second;
    }
    void step(const G4Step* s, G4SteppingManager* sm) {
        const G4Track* k = s->GetTrack(); const auto* pre = s->GetPreStepPoint(); const auto* pv = pre->GetPhysicalVolume(); if (!pv) return; const auto* d = k->GetDefinition(); int pdg = std::abs(d->GetPDGEncoding());
        const bool gas = pv->GetName() == "DriftGas"; const double e = s->GetTotalEnergyDeposit() / keV;
        if (gas && (e > 0 || k->GetTrackID() == 1)) { Rec& r = get(k); auto a = pre->GetPosition(), b = s->GetPostStepPoint()->GetPosition(), m = 0.5 * (a + b); if (pdg == 22) { a = b; m = b; } /* a photon deposits at the end of its step */ r.e += e; r.x += e * m.x(); r.y += e * m.y(); r.z += e * m.z(); r.sxx += e * m.x() * m.x(); r.syy += e * m.y() * m.y(); r.szz += e * m.z() * m.z();
            for (auto& q : {a, b}) { r.x0 = std::min<float>(r.x0, q.x()); r.x1 = std::max<float>(r.x1, q.x()); r.y0 = std::min<float>(r.y0, q.y()); r.y1 = std::max<float>(r.y1, q.y()); r.z0 = std::min<float>(r.z0, q.z()); r.z1 = std::max<float>(r.z1, q.z()); } auto p = pre->GetMomentum(); r.px = p.x() / MeV; r.py = p.y() / MeV; r.pz = p.z() / MeV; r.pmag = p.mag() / MeV; }
        if (gas && pdg == 22) { const auto* pr = s->GetPostStepPoint()->GetProcessDefinedStep(); if (pr && pr->GetProcessName() != "Transportation" && pr->GetProcessName() != "StepLimiter") get(k); }
        if (B <= 0 || (pdg != 13 && pdg != 11) || k->GetWeight() < 0.999) return;
        const double L = s->GetStepLength(); if (L <= 0) return; double T = pre->GetKineticEnergy(); if (pdg == 13) T *= electron_mass_c2 / d->GetPDGMass(); if (T < 1.5 * keV) return;
        static thread_local auto* cs = new G4LivermoreIonisationCrossSection(); // created only by Geant4 PIXE, which stays off here
        auto* dx = G4LossTableManager::Instance()->AtomDeexcitation(); const auto* mat = pre->GetMaterial(); const auto* el = mat->GetElementVector(); const double* n = mat->GetVecNbOfAtomsPerVolume();
        for (size_t i = 0; i < mat->GetNumberOfElements(); ++i) { int Z = (*el)[i]->GetZasInt(); if (Z < 13) continue; const auto* sh = dx->GetAtomicShell(Z, G4AtomicShellEnumerator(0)); if (T < sh->BindingEnergy()) continue;
            const double mu = B * L * n[i] * cs->CrossSection(Z, G4AtomicShellEnumerator(0), T, 0., mat); int N = G4int(G4Poisson(mu));
            for (int j = 0; j < N; ++j) { std::vector<G4DynamicParticle*> v; dx->GenerateParticles(&v, sh, Z, 1.4 * keV, 1 * GeV); double u = G4UniformRand(); auto pos = pre->GetPosition() + u * (s->GetPostStepPoint()->GetPosition() - pre->GetPosition());
                for (auto* dp : v) { if (dp->GetDefinition() != G4Gamma::Definition() || dp->GetKineticEnergy() < 1.4 * keV) { delete dp; continue; }
                    auto* g = new G4Track(dp, pre->GetGlobalTime(), pos); g->SetParentID(k->GetTrackID()); g->SetWeight(1. / B); g->SetTouchableHandle(k->GetTouchableHandle()); g->SetLogicalVolumeAtVertex(pv->GetLogicalVolume()); g->SetCreatorProcess(pre->GetProcessDefinedStep()); sm->GetfSecondary()->push_back(g); } } }
    }
};
}
