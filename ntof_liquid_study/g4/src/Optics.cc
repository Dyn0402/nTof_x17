// Optics.cc -- see Optics.hh.
//
// Tables are given on a wavelength grid in nm and converted to photon energy (Geant4
// wants increasing energy).  Where a value is a literature number it is marked; where it
// is a free parameter of the study it is read from Config.  The shapes are approximate
// (digitised by eye from the cited curves); the study's conclusions rest on the
// parameters that the data constrain, not on these shapes.
#include "Optics.hh"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "Config.hh"
#include "G4Element.hh"
#include "G4MaterialPropertiesTable.hh"
#include "G4NistManager.hh"
#include "G4OpticalSurface.hh"
#include "G4SystemOfUnits.hh"

namespace {

const double HC = 1239.84193;  // eV nm
inline double m_unit() { return CLHEP::m; }

struct Table {
  std::vector<double> E, v;
};

// (nm, value) pairs -> increasing-energy table
Table T(std::vector<std::pair<double, double>> nm_v, double scale = 1.0) {
  std::sort(nm_v.begin(), nm_v.end(), [](auto& a, auto& b) { return a.first > b.first; });
  Table t;
  for (auto& [nm, v] : nm_v) {
    t.E.push_back(HC / nm * eV);
    t.v.push_back(v * scale);
  }
  return t;
}

void Add(G4MaterialPropertiesTable* m, const char* key, const Table& t) {
  m->AddProperty(key, t.E, t.v);
}

// --- liquid: emission of LAB + PPO + bis-MSB (peak ~430 nm; JUNO LS, arXiv:2007.00314 Fig. 2,
//     by eye).  The same spectrum is used for all three time components and for re-emission.
const std::vector<std::pair<double, double>> kEmission = {
    {370, 0.0}, {385, 0.02}, {395, 0.10}, {400, 0.25}, {405, 0.45}, {410, 0.68}, {415, 0.85},
    {420, 0.96}, {425, 1.00}, {430, 0.98}, {440, 0.86}, {450, 0.68}, {460, 0.50}, {470, 0.35},
    {480, 0.24}, {490, 0.16}, {500, 0.10}, {520, 0.045}, {550, 0.015}, {600, 0.002}, {650, 0.0}};

// typical bialkali QE (Hamamatsu R580 / R6231 class data sheets, by eye)
const std::vector<std::pair<double, double>> kQE = {
    {280, 0.05}, {300, 0.17}, {320, 0.22}, {340, 0.25}, {360, 0.27}, {380, 0.28}, {400, 0.28},
    {420, 0.265}, {440, 0.245}, {460, 0.215}, {480, 0.185}, {500, 0.155}, {520, 0.12},
    {540, 0.09}, {560, 0.065}, {580, 0.045}, {600, 0.03}, {650, 0.008}};

// Al optical constants (Rakic 1995, Appl. Opt. 34, 4755; rounded)
const std::vector<double> kAlNm = {280, 300, 350, 400, 430, 450, 500, 550, 600, 650};
const std::vector<double> kAlN = {0.24, 0.28, 0.38, 0.49, 0.57, 0.62, 0.77, 0.96, 1.20, 1.47};
const std::vector<double> kAlK = {3.37, 3.64, 4.25, 4.86, 5.22, 5.47, 6.08, 6.69, 7.26, 7.79};

const std::vector<double> kGrid = {280, 300, 320, 340, 350, 360, 370, 380, 385, 390, 395, 400,
                                   405, 410, 415, 420, 425, 430, 440, 450, 460, 470, 480, 490,
                                   500, 520, 550, 600, 650};

double Interp(const std::vector<std::pair<double, double>>& t, double nm) {
  // t sorted by nm ascending
  if (nm <= t.front().first) return t.front().second;
  if (nm >= t.back().first) return t.back().second;
  for (size_t i = 1; i < t.size(); ++i)
    if (nm < t[i].first) {
      double f = (nm - t[i - 1].first) / (t[i].first - t[i - 1].first);
      return t[i - 1].second + f * (t[i].second - t[i - 1].second);
    }
  return t.back().second;
}

Table OnGrid(const std::vector<std::pair<double, double>>& shape, double scale) {
  std::vector<std::pair<double, double>> v;
  for (double nm : kGrid) v.push_back({nm, Interp(shape, nm)});
  return T(v, scale);
}

double R0(double n1, double n, double k) {
  return ((n - n1) * (n - n1) + k * k) / ((n + n1) * (n + n1) + k * k);
}

G4Material* gLiq = nullptr;
G4Material* gAir = nullptr;
G4Material* gGlass = nullptr;
G4Material* gAcr = nullptr;
G4Material* gOpq = nullptr;
G4Material* gCat = nullptr;

}  // namespace

namespace Optics {

double MetalR0At430() {
  auto& c = Config::I();
  double r = c.D("metal_R0");
  return r > 0 ? r : R0(c.D("liq_n"), 0.57, 5.22);
}

G4Material* Liquid() {
  if (gLiq) return gLiq;
  auto& c = Config::I();
  auto* nist = G4NistManager::Instance();
  // LAB, C18H30 on average (C6H5-C12H25)
  gLiq = new G4Material("LAB_LS", 0.86 * g / cm3, 2);
  gLiq->AddElement(nist->FindOrBuildElement("C"), 18);
  gLiq->AddElement(nist->FindOrBuildElement("H"), 30);
  gLiq->GetIonisation()->SetBirksConstant(c.D("birks_mm_per_mev") * mm / MeV);

  auto* m = new G4MaterialPropertiesTable();
  // refractive index: n(430) from Config, Cauchy-like dispersion (LAB: 1.50 at 380, 1.48 at 600)
  double n430 = c.D("liq_n");
  std::vector<std::pair<double, double>> rin;
  for (double nm : kGrid) rin.push_back({nm, n430 + 4100.0 * (1.0 / (nm * nm) - 1.0 / (430.0 * 430.0))});
  Add(m, "RINDEX", T(rin));
  // absorption (non-WLS): shape relative to 430 nm, scaled to liq_att_m
  const std::vector<std::pair<double, double>> absShape = {
      {280, 1e-5}, {340, 1e-4}, {360, 0.005}, {370, 0.02}, {380, 0.06}, {390, 0.15}, {400, 0.35},
      {410, 0.6}, {420, 0.85}, {430, 1.0}, {450, 1.2}, {500, 1.5}, {650, 1.5}};
  Add(m, "ABSLENGTH", OnGrid(absShape, c.D("liq_att_m") * m_unit()));
  // Rayleigh ~ lambda^4
  std::vector<std::pair<double, double>> ray;
  for (double nm : kGrid) ray.push_back({nm, std::pow(nm / 430.0, 4)});
  Add(m, "RAYLEIGH", T(ray, c.D("liq_rayleigh_m") * m_unit()));
  if (c.B("wls")) {
    // bis-MSB absorption edge (3 mg/L): photons below ~405 nm are absorbed within cm and
    // re-emitted with ~0.9 quantum yield (JUNO LS optical model, by eye)
    const std::vector<std::pair<double, double>> wlsAbs = {
        {280, 0.3}, {340, 0.3}, {370, 0.5}, {380, 1.0}, {390, 3.0}, {395, 8.0}, {400, 20.0},
        {405, 60.0}, {410, 200.0}, {420, 2000.0}, {430, 1e5}, {650, 1e5}};
    Add(m, "WLSABSLENGTH", OnGrid(wlsAbs, mm));
    Add(m, "WLSCOMPONENT", OnGrid(kEmission, 1.0));
    m->AddConstProperty("WLSTIMECONSTANT", 1.5 * ns);
    m->AddConstProperty("WLSMEANNUMBERPHOTONS", 0.9);
  }
  // scintillation
  Table em = OnGrid(kEmission, 1.0);
  Add(m, "SCINTILLATIONCOMPONENT1", em);
  Add(m, "SCINTILLATIONCOMPONENT2", em);
  Add(m, "SCINTILLATIONCOMPONENT3", em);
  m->AddConstProperty("SCINTILLATIONYIELD", c.D("ly") / MeV);
  m->AddConstProperty("RESOLUTIONSCALE", 1.0);
  m->AddConstProperty("SCINTILLATIONTIMECONSTANT1", c.D("tau1") * ns);
  m->AddConstProperty("SCINTILLATIONTIMECONSTANT2", c.D("tau2") * ns);
  m->AddConstProperty("SCINTILLATIONTIMECONSTANT3", c.D("tau3") * ns);
  m->AddConstProperty("SCINTILLATIONRISETIME1", c.D("rise") * ns);
  m->AddConstProperty("SCINTILLATIONRISETIME2", c.D("rise") * ns);
  m->AddConstProperty("SCINTILLATIONRISETIME3", c.D("rise") * ns);
  m->AddConstProperty("SCINTILLATIONYIELD1", c.D("f1"));
  m->AddConstProperty("SCINTILLATIONYIELD2", c.D("f2"));
  m->AddConstProperty("SCINTILLATIONYIELD3", c.D("f3"));
  gLiq->SetMaterialPropertiesTable(m);
  return gLiq;
}

G4Material* Air() {
  if (gAir) return gAir;
  gAir = G4NistManager::Instance()->BuildMaterialWithNewDensity("LS_Air", "G4_AIR", 1.205 * mg / cm3);
  auto* m = new G4MaterialPropertiesTable();
  std::vector<std::pair<double, double>> r;
  for (double nm : kGrid) r.push_back({nm, 1.0003});
  Add(m, "RINDEX", T(r));
  gAir->SetMaterialPropertiesTable(m);
  return gAir;
}

G4Material* Glass() {
  if (gGlass) return gGlass;
  gGlass = G4NistManager::Instance()->BuildMaterialWithNewDensity("LS_Boro", "G4_Pyrex_Glass", 2.23 * g / cm3);
  auto* m = new G4MaterialPropertiesTable();
  std::vector<std::pair<double, double>> r;
  for (double nm : kGrid) r.push_back({nm, 1.50 + 3000.0 * (1.0 / (nm * nm) - 1.0 / (430.0 * 430.0))});
  Add(m, "RINDEX", T(r));
  const std::vector<std::pair<double, double>> abs = {{280, 0.5}, {300, 2.0}, {320, 20.0}, {340, 200.0}, {360, 1000.0}, {650, 1000.0}};
  Add(m, "ABSLENGTH", OnGrid(abs, mm));
  gGlass->SetMaterialPropertiesTable(m);
  return gGlass;
}

G4Material* Acrylic() {
  if (gAcr) return gAcr;
  auto& c = Config::I();
  gAcr = G4NistManager::Instance()->FindOrBuildMaterial("G4_PLEXIGLASS");
  auto* m = new G4MaterialPropertiesTable();
  std::vector<std::pair<double, double>> r;
  for (double nm : kGrid) r.push_back({nm, 1.492 + 3500.0 * (1.0 / (nm * nm) - 1.0 / (430.0 * 430.0))});
  Add(m, "RINDEX", T(r));
  // cast PMMA (non-UVT): cut-off below ~380 nm
  const std::vector<std::pair<double, double>> absShape = {
      {280, 1e-4}, {360, 0.003}, {370, 0.03}, {380, 0.15}, {390, 0.35}, {400, 0.6}, {415, 0.85},
      {430, 1.0}, {500, 1.3}, {650, 1.3}};
  Add(m, "ABSLENGTH", OnGrid(absShape, c.D("acr_att_m") * m_unit()));
  gAcr->SetMaterialPropertiesTable(m);
  return gAcr;
}

G4Material* Opaque() {
  if (gOpq) return gOpq;
  gOpq = G4NistManager::Instance()->BuildMaterialWithNewDensity("LS_Opaque", "G4_Galactic", 1e-25 * g / cm3);
  return gOpq;
}

G4Material* Cathode() {
  if (gCat) return gCat;
  gCat = G4NistManager::Instance()->BuildMaterialWithNewDensity("LS_Cathode", "G4_Galactic", 1e-25 * g / cm3);
  return gCat;
}

G4OpticalSurface* MetalLiner() {
  auto& c = Config::I();
  auto* s = new G4OpticalSurface("MetalLiner");
  s->SetType(dielectric_metal);
  s->SetModel(unified);
  bool isGround = c.S("metal_finish") == "ground";
  s->SetFinish(isGround ? ground : polished);
  if (isGround) s->SetSigmaAlpha(c.D("metal_sigma_alpha"));
  // scale the extinction coefficient so that R(normal, LAB, 430 nm) = metal_R0
  double n1 = c.D("liq_n"), f = 1.0;
  double tgt = c.D("metal_R0");
  if (tgt > 0) {
    double n = 0.57;
    double k2 = (tgt * (n + n1) * (n + n1) - (n - n1) * (n - n1)) / (1.0 - tgt);
    f = std::sqrt(std::max(k2, 0.0)) / 5.22;
  }
  std::vector<std::pair<double, double>> nn, kk;
  for (size_t i = 0; i < kAlNm.size(); ++i) {
    nn.push_back({kAlNm[i], kAlN[i]});
    kk.push_back({kAlNm[i], kAlK[i] * f});
  }
  auto* m = new G4MaterialPropertiesTable();
  Add(m, "REALRINDEX", OnGrid(nn, 1.0));
  Add(m, "IMAGINARYRINDEX", OnGrid(kk, 1.0));
  if (isGround) {
    std::vector<std::pair<double, double>> one = {{280, 1.0}, {650, 1.0}}, zero = {{280, 0.0}, {650, 0.0}};
    Add(m, "SPECULARLOBECONSTANT", OnGrid(one, 1.0));
    Add(m, "SPECULARSPIKECONSTANT", OnGrid(zero, 1.0));
    Add(m, "BACKSCATTERCONSTANT", OnGrid(zero, 1.0));
  }
  s->SetMaterialPropertiesTable(m);
  return s;
}

namespace {
G4OpticalSurface* Lambertian(const char* name, double R) {
  auto* s = new G4OpticalSurface(name);
  s->SetType(dielectric_metal);
  s->SetModel(unified);
  s->SetFinish(ground);
  s->SetSigmaAlpha(0.0);
  auto* m = new G4MaterialPropertiesTable();
  std::vector<std::pair<double, double>> r = {{280, R}, {650, R}}, zero = {{280, 0.0}, {650, 0.0}};
  Add(m, "REFLECTIVITY", OnGrid(r, 1.0));
  Add(m, "SPECULARLOBECONSTANT", OnGrid(zero, 1.0));
  Add(m, "SPECULARSPIKECONSTANT", OnGrid(zero, 1.0));
  Add(m, "BACKSCATTERCONSTANT", OnGrid(zero, 1.0));
  s->SetMaterialPropertiesTable(m);
  return s;
}
G4OpticalSurface* Specular(const char* name, double R) {
  auto* s = new G4OpticalSurface(name);
  s->SetType(dielectric_metal);
  s->SetModel(unified);
  s->SetFinish(polished);
  auto* m = new G4MaterialPropertiesTable();
  std::vector<std::pair<double, double>> r = {{280, R}, {650, R}};
  Add(m, "REFLECTIVITY", OnGrid(r, 1.0));
  s->SetMaterialPropertiesTable(m);
  return s;
}
}  // namespace

G4OpticalSurface* GenericLiner(const char* type, double R) {
  return std::string(type) == "lambert" ? Lambertian("LinerLambert", R) : Specular("LinerSpecular", R);
}

G4OpticalSurface* WhiteLiner() { return Lambertian("WhiteLiner", Config::I().D("white_R")); }

G4OpticalSurface* Wrap() {
  auto& c = Config::I();
  auto w = c.S("wrap");
  if (w == "specular") return Specular("WrapSpecular", c.D("wrap_R"));
  if (w == "black") return Specular("WrapBlack", 0.02);
  return Lambertian("WrapDiffuse", c.D("wrap_R"));
}

G4OpticalSurface* AcrylicAir() {
  auto& c = Config::I();
  auto* s = new G4OpticalSurface("AcrylicAir");
  s->SetType(dielectric_dielectric);
  s->SetModel(unified);
  bool isGround = c.S("acr_finish") == "ground";
  s->SetFinish(isGround ? ground : polished);
  if (isGround) {
    s->SetSigmaAlpha(c.D("acr_sigma_alpha"));
    auto* m = new G4MaterialPropertiesTable();
    std::vector<std::pair<double, double>> one = {{280, 1.0}, {650, 1.0}}, zero = {{280, 0.0}, {650, 0.0}};
    Add(m, "SPECULARLOBECONSTANT", OnGrid(one, 1.0));
    Add(m, "SPECULARSPIKECONSTANT", OnGrid(zero, 1.0));
    Add(m, "BACKSCATTERCONSTANT", OnGrid(zero, 1.0));
    s->SetMaterialPropertiesTable(m);
  }
  return s;
}

G4OpticalSurface* Photocathode() {
  auto& c = Config::I();
  auto* s = new G4OpticalSurface("Photocathode");
  s->SetType(dielectric_metal);
  s->SetModel(unified);
  s->SetFinish(polished);
  auto* m = new G4MaterialPropertiesTable();
  std::vector<std::pair<double, double>> zero = {{280, 0.0}, {650, 0.0}};
  Add(m, "REFLECTIVITY", OnGrid(zero, 1.0));
  Add(m, "EFFICIENCY", OnGrid(kQE, c.D("qe_scale") * c.D("pmt_ce")));
  s->SetMaterialPropertiesTable(m);
  return s;
}

G4OpticalSurface* Absorber() { return Specular("Absorber", 0.0); }

}  // namespace Optics
