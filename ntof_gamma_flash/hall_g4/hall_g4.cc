// hall_g4 -- Geant4 model of the end of the n_TOF EAR2 beam line (second collimator,
// bunker floor, experimental hall, in-hall beam pipe, roof and beam dump), driven by
// n_TOF's phase-4 FLUKA dump (EAR2.bin) prepared by make_source.py. Scores the prompt
// radiation field around the beam at the X17 station (19.5 m).
//
// Frame (G4 global): X = FLUKA x + 10.8, Y = FLUKA z - 9.86 (horizontal, beam axis at
// X = Y = 0), Z = FLUKA y = height above the spallation-target centre. All lengths cm.
// Geometry is read off n_TOF's FLUKA input (bkg_EAR2/ntof.inp, preprocessed with
// fluka_pp.py); see FINDINGS.md for every simplification.
//
// Usage:
//   hall_g4 --source SRC.bin --first I0 --n N --out PREFIX [--config ours|nopipe|ntof]
//           [--physics Shielding] [--seed S] [--ekill-n MeV] [--tkill ns]
//           [--win-mat G4_Al] [--win-um 100] [--low-end cm] [--up-start cm] [--no-insert]
//   hall_g4 --xs OUT.txt     (writes Pb photon/neutron attenuation tables and exits)
#include "G4RunManagerFactory.hh"
#include "G4PhysListFactory.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserEventAction.hh"
#include "G4UserRunAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4NistManager.hh"
#include "G4Material.hh"
#include "G4Element.hh"
#include "G4Isotope.hh"
#include "G4Box.hh"
#include "G4Tubs.hh"
#include "G4Polycone.hh"
#include "G4SubtractionSolid.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "G4PrimaryVertex.hh"
#include "G4PrimaryParticle.hh"
#include "G4Event.hh"
#include "G4Run.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4VProcess.hh"
#include "G4SystemOfUnits.hh"
#include "G4PhysicalConstants.hh"
#include "G4Neutron.hh"
#include "G4Gamma.hh"
#include "G4ProductionCuts.hh"
#include "G4Region.hh"
#include "G4EmCalculator.hh"
#include "G4HadronicProcessStore.hh"
#include "G4ParticleTable.hh"
#include "Randomize.hh"
#include "G4Transform3D.hh"
#include "G4GeometryManager.hh"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <fstream>
#include <ctime>
#include <algorithm>
#include <functional>

// ------------------------------------------------------------------ configuration
struct Config {
  std::string config = "ours";
  std::string physics = "Shielding";
  std::string source, out = "hall_out", xs;
  long first = 0, n = 1000;
  long seed = 12345;
  double ekillN = 1e-3;     // MeV: neutrons below are killed (prompt production)
  double tkill = 101000.;   // ns global time
  double zkill = 1e9;       // cm: kill tracks above this height (speed-up runs; the dump's share is measured without it)
  std::string winMat = "G4_Al";
  double winUm = 100.;      // window thickness, micron
  double lowEnd = -1, upStart = -1;  // cm; <0 = config default
  bool insert = true;
  double bunkerAngle = 141.84; // deg, ROT-DEFI BunkOr (sign not verified; results are azimuthal averages)
};
static Config C;

// ------------------------------------------------------------------ registries
static std::map<const G4LogicalVolume*, int> gVolId;
static std::vector<std::string> gVolName;
static std::map<std::string, int> gProcId;
static std::vector<std::string> gProcName;
static std::set<const G4LogicalVolume*> gStation;     // volumes inside the station region
static std::map<const G4LogicalVolume*, int> gCell;   // ring cells -> cell id

static int volId(const G4LogicalVolume* lv) {
  if (!lv) return -1;
  auto it = gVolId.find(lv);
  if (it != gVolId.end()) return it->second;
  int id = (int)gVolName.size();
  gVolName.push_back(lv->GetName());
  gVolId[lv] = id;
  return id;
}
static int procId(const G4VProcess* p) {
  std::string n = p ? p->GetProcessName() : "primary";
  auto it = gProcId.find(n);
  if (it != gProcId.end()) return it->second;
  int id = (int)gProcName.size();
  gProcName.push_back(n);
  gProcId[n] = id;
  return id;
}

// ------------------------------------------------------------------ output record
#pragma pack(push, 1)
struct Rec {
  int32_t evt;        // source-list index of the primary
  int16_t kind;       // 0 station entry, 1 plane crossing, 2 cell step
  int16_t id;         // plane: 0/1/2 = 19.0/19.5/20.0 m; cell id; entry: 0
  int32_t pdg;
  float E;            // kinetic energy MeV (pre-step for cell steps)
  float x, y, z;      // cm, z = height
  float ux, uy, uz;
  float t;            // ns global (since the proton hit)
  float w;            // weight per pulse of 8.5e12 protons
  float L;            // step length in cell (cm); for kind 1: 1/|cos| capped at 100
  int16_t cvol, cproc, fvol, src;   // creator volume, creator process, primary's 1st interaction volume, source type
  float srcE, rdisk;  // source particle energy MeV, impact radius at collimator entrance cm
  float vx, vy, vz;   // creation vertex of the scored track
  float fx, fy, fz;   // primary's first interaction point (0 if none)
  int16_t gen;        // 0 = the primary itself, 1 = secondary
  int16_t trk;        // track id (clipped)
};
#pragma pack(pop)

struct SrcRec { float x, y, z, ux, uy, uz, E, t, w, rdisk; int32_t type, idx; };

static FILE* gOut = nullptr;
static long gNrec = 0;

// per-event state (sequential run manager)
static struct { int srcType; double srcE, rdisk; long evt; int fvol; G4ThreeVector fpos; double w; } gEv;

// ------------------------------------------------------------------ materials
static G4Material* M(const std::string& n) {
  static std::map<std::string, G4Material*> mats;
  if (mats.count(n)) return mats[n];
  auto* nist = G4NistManager::Instance();
  G4Material* m = nullptr;
  auto el = [&](const char* s) { return nist->FindOrBuildElement(s); };
  auto mix = [&](const char* name, double rho, std::vector<std::pair<G4Element*, double>> f) {
    double s = 0; for (auto& p : f) s += p.second;
    auto* mm = new G4Material(name, rho * g / cm3, (int)f.size());
    for (auto& p : f) mm->AddElement(p.first, p.second / s);
    return mm;
  };
  if (n == "S235JR")   // FLUKA S235JR (MAGNESIU entry read as Mn)
    m = mix("S235JR", 8.0, {{el("C"), .0011}, {el("Mn"), .0086}, {el("Si"), .0022}, {el("Cr"), .0012}, {el("Ni"), .0014},
                            {el("Mo"), .0004}, {el("Cu"), .00399}, {el("P"), .00036}, {el("S"), .00035}, {el("Fe"), .9804}});
  else if (n == "STBALL")
    m = mix("STBALL", 8.03, {{el("Fe"), .67045}, {el("Cr"), .19}, {el("Ni"), .11}, {el("Mn"), .02}, {el("Si"), .0075},
                             {el("P"), 4.5e-4}, {el("C"), 3e-4}, {el("S"), 3e-4}, {el("N"), .001}});
  else if (n == "POLYBOR") {
    auto* b10 = new G4Element("B10el", "B10", 1); b10->AddIsotope(new G4Isotope("B10i", 5, 10, 10.0129 * g / mole), 1.);
    auto* b11 = new G4Element("B11el", "B11", 1); b11->AddIsotope(new G4Isotope("B11i", 5, 11, 11.0093 * g / mole), 1.);
    m = mix("POLYBOR", 1.0, {{el("H"), .1351}, {el("C"), .8049}, {b10, .01128}, {b11, .04872}});
  } else if (n == "LIPOLY")
    m = mix("LIPOLY", 1.06, {{el("H"), .132142}, {el("Li"), .075}, {el("C"), .792857}});
  else if (n == "MORANE")
    m = mix("MORANE", 2.0, {{el("Si"), .294}, {el("O"), .5396}, {el("Ca"), .1224}, {el("H"), .0073}, {el("C"), .0367}});
  else if (n == "CONCRETE")
    m = mix("CONCRETE", 2.35, {{el("O"), .529}, {el("Si"), .337}, {el("H"), .01}, {el("Na"), .016}, {el("Mg"), .002},
                               {el("Al"), .034}, {el("C"), .001}, {el("K"), .013}, {el("Ca"), .044}, {el("Fe"), .014}});
  else if (n == "ArIso95") {   // Ar/iC4H10 95/5 by volume, 1 atm, 20 C
    m = new G4Material("ArIso95", 1.703e-3 * g / cm3, 3, kStateGas, 293.15 * kelvin, 1 * atmosphere);
    m->AddElement(el("Ar"), 0.9270); m->AddElement(el("C"), 0.0604); m->AddElement(el("H"), 0.0126);
  } else if (n == "STAINLES")
    m = mix("STAINLES", 8.03, {{el("Fe"), .64295}, {el("Cr"), .20}, {el("Ni"), .125}, {el("C"), .0003}, {el("Mn"), .02},
                               {el("Si"), .01}, {el("P"), .00045}, {el("S"), .0003}, {el("Co"), .001}});
  else
    m = nist->FindOrBuildMaterial(n);
  if (!m) G4Exception("M", "mat", FatalException, ("unknown material " + n).c_str());
  mats[n] = m;
  return m;
}

// ------------------------------------------------------------------ coaxial pieces
// inner-radius profile: 0 const, 1 collimator aperture, 2 expansion cone (body20)
static const std::vector<std::pair<double, double>> APERTURE = {
    // n_TOF transport code, ear2_july2021.inp: (height cm, radius cm); entrance at the FLUKA collimator face
    {1518.27, 3.5}, {1703., 1.84}, {1763., 1.34}, {1783., 1.26}, {1793., 1.17}, {1803., 1.09}, {1818.27, 1.09}};
static const double CONE_Z0 = 1818.27, CONE_R0 = 1.09, CONE_SLOPE = 1.5 / 145.;   // FLUKA body20, shifted to the 1.09 cm exit

struct Piece { std::string name, mat; double z0, z1, rin, rout; int prof; };

static double rinAt(const Piece& p, double z) {
  if (p.prof == 1) {
    for (size_t i = 0; i + 1 < APERTURE.size(); ++i)
      if (z <= APERTURE[i + 1].first) {
        double f = (z - APERTURE[i].first) / (APERTURE[i + 1].first - APERTURE[i].first);
        return APERTURE[i].second + f * (APERTURE[i + 1].second - APERTURE[i].second);
      }
    return APERTURE.back().second;
  }
  if (p.prof == 2) return CONE_R0 + CONE_SLOPE * (z - CONE_Z0);
  return p.rin;
}

struct Container { G4LogicalVolume* lv; G4Transform3D toGlobal; double z0, z1; bool station; };

static void placeIn(const Container& c, G4LogicalVolume* lv, const G4ThreeVector& gpos) {
  G4Transform3D inv = c.toGlobal.inverse();
  G4Transform3D loc = inv * G4Transform3D(G4RotationMatrix(), gpos);
  new G4PVPlacement(loc, lv, lv->GetName(), c.lv, false, 0, getenv("HALL_CHECK") != nullptr);
}

// place the part of piece p that lies inside container c (clipped in z)
static void placePiece(const Container& c, const Piece& p) {
  double z0 = std::max(p.z0, c.z0), z1 = std::min(p.z1, c.z1);
  if (z1 - z0 < 1e-6) return;
  std::vector<double> zs = {z0};
  if (p.prof == 1)
    for (auto& k : APERTURE) if (k.first > z0 + 1e-9 && k.first < z1 - 1e-9) zs.push_back(k.first);
  zs.push_back(z1);
  std::vector<double> zp, ri, ro;
  for (double z : zs) {
    zp.push_back((z - z0) * cm);
    double r = p.prof ? std::max(0.0, rinAt(p, z)) : p.rin;
    ri.push_back(r * cm);
    ro.push_back(p.rout * cm);
  }
  // a "vacuum core" piece uses rout < 0 to mean "r < profile" (inner part of a profiled boundary)
  if (p.rout < 0) { for (size_t i = 0; i < ro.size(); ++i) { ro[i] = ri[i]; ri[i] = 0; } }
  char nm[128];
  snprintf(nm, sizeof nm, "%s@%.0f", p.name.c_str(), z0);
  auto* s = new G4Polycone(nm, 0, 360 * deg, (int)zp.size(), zp.data(), ri.data(), ro.data());
  auto* lv = new G4LogicalVolume(s, M(p.mat), nm);
  placeIn(c, lv, G4ThreeVector(0, 0, z0 * cm));
  if (c.station) gStation.insert(lv);
}

// ------------------------------------------------------------------ geometry
class Geometry : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    // config defaults
    double lowEnd = C.lowEnd, upStart = C.upStart;
    if (C.config == "ours") { if (lowEnd < 0) lowEnd = 1900.; if (upStart < 0) upStart = 2000.; }
    else if (C.config == "ntof") { if (lowEnd < 0) lowEnd = 1923.28; if (upStart < 0) upStart = 2075.99; }
    else if (C.config == "nopipe") { lowEnd = 1848.77; upStart = 2390.; C.insert = false; }
    else G4Exception("Geometry", "cfg", FatalException, "unknown --config");
    const double tw = C.winUm * 1e-4;   // cm
    const double insTop = std::min(1919.87, lowEnd - 5.0);
    G4cout << "config " << C.config << " lower window at " << lowEnd << " cm, upper window at " << upStart
           << " cm, window " << C.winUm << " um " << C.winMat << ", lead insert " << (C.insert && insTop > 1849.87) << G4endl;

    // world: air, X,Y +-1300, Z -3000..3000 (everything below Z = 1500 is killed in the stepping action)
    const double WH = 1300;
    auto* wS = new G4Box("World", WH * cm, WH * cm, 3000 * cm);
    auto* wL = new G4LogicalVolume(wS, M("G4_AIR"), "World");
    auto* wP = new G4PVPlacement(nullptr, G4ThreeVector(), wL, "World", nullptr, false, 0);
    Container world{wL, G4Transform3D(), 1500, 3000, false};

    // bunker frame: rotation about the beam axis
    G4RotationMatrix Rb; Rb.rotateZ(C.bunkerAngle * deg);
    // bunker outer box (FLUKA 'box', local rel. to axis: x -302..478, y -269.4..620.6, cut at the door plane 500.6)
    const double bx0 = -302.0, bx1 = 478.0, by0 = -269.4, by1 = 500.6, bz0 = 1800., bz1 = 2468.;
    auto* bunkS = new G4Box("Bunker", 0.5 * (bx1 - bx0) * cm, 0.5 * (by1 - by0) * cm, 0.5 * (bz1 - bz0) * cm);
    G4ThreeVector bc = Rb * G4ThreeVector(0.5 * (bx0 + bx1) * cm, 0.5 * (by0 + by1) * cm, 0) + G4ThreeVector(0, 0, 0.5 * (bz0 + bz1) * cm);
    G4Transform3D bunkT(Rb, bc);

    // soil: Z 1500-1820, minus the bunker footprint above 1800
    auto* soilBox = new G4Box("SoilBox", WH * cm, WH * cm, 160 * cm);
    auto* foot = new G4Box("Foot", 0.5 * (bx1 - bx0) * cm, 0.5 * (by1 - by0) * cm, 15.0 * cm);
    G4ThreeVector fc = Rb * G4ThreeVector(0.5 * (bx0 + bx1) * cm, 0.5 * (by0 + by1) * cm, 0) + G4ThreeVector(0, 0, (1815 - 1660) * cm);
    auto* soilS = new G4SubtractionSolid("Soil", soilBox, foot, G4Transform3D(Rb, fc));
    auto* soilL = new G4LogicalVolume(soilS, M("MORANE"), "Soil");
    G4Transform3D soilT(G4RotationMatrix(), G4ThreeVector(0, 0, 1660 * cm));
    placeIn(world, soilL, G4ThreeVector(0, 0, 1660 * cm));
    Container soil{soilL, soilT, 1500, 1800, false};

    auto* bunkL = new G4LogicalVolume(bunkS, M("CONCRETE"), "Bunker");
    new G4PVPlacement(bunkT, bunkL, "Bunker", wL, false, 0);

    // hall air (FLUKA box2: x -252..428, y -219.4..364.7, Z 1840-2390)
    const double hx0 = -252.0, hx1 = 428.0, hy0 = -219.4, hy1 = 364.7, hz0 = 1840., hz1 = 2390.;
    auto* hallS = new G4Box("Hall", 0.5 * (hx1 - hx0) * cm, 0.5 * (hy1 - hy0) * cm, 0.5 * (hz1 - hz0) * cm);
    auto* hallL = new G4LogicalVolume(hallS, M("G4_AIR"), "HallAir");
    G4ThreeVector hc = Rb * G4ThreeVector(0.5 * (hx0 + hx1) * cm, 0.5 * (hy0 + hy1) * cm, 0) + G4ThreeVector(0, 0, 0.5 * (hz0 + hz1) * cm);
    G4Transform3D hallT(Rb, hc);
    {
      G4Transform3D loc = bunkT.inverse() * hallT;
      new G4PVPlacement(loc, hallL, "HallAir", bunkL, false, 0, false);
    }
    Container hall{hallL, hallT, hz0, hz1, false};

    // station: core r<10 (container) and ring cells r 10..70, Z 1890..2010
    const double sz0 = 1890., sz1 = 2010.;
    auto* coreS = new G4Tubs("StationCore", 0, 10 * cm, 0.5 * (sz1 - sz0) * cm, 0, 360 * deg);
    auto* coreL = new G4LogicalVolume(coreS, M("G4_AIR"), "StationCore");
    placeIn(hall, coreL, G4ThreeVector(0, 0, 0.5 * (sz0 + sz1) * cm));
    gStation.insert(coreL);
    Container core{coreL, G4Transform3D(G4RotationMatrix(), G4ThreeVector(0, 0, 0.5 * (sz0 + sz1) * cm)), sz0, sz1, true};
    const std::vector<double> RE = {10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70};
    const std::vector<double> ZE = {1890, 1910, 1930, 1950, 1970, 1990, 2010};
    for (size_t iz = 0; iz + 1 < ZE.size(); ++iz)
      for (size_t ir = 0; ir + 1 < RE.size(); ++ir) {
        char nm[64]; snprintf(nm, sizeof nm, "Cell_r%02.0f_z%04.0f", RE[ir], ZE[iz]);
        auto* s = new G4Tubs(nm, RE[ir] * cm, RE[ir + 1] * cm, 0.5 * (ZE[iz + 1] - ZE[iz]) * cm, 0, 360 * deg);
        auto* lv = new G4LogicalVolume(s, M("G4_AIR"), nm);
        placeIn(hall, lv, G4ThreeVector(0, 0, 0.5 * (ZE[iz] + ZE[iz + 1]) * cm));
        gStation.insert(lv);
        gCell[lv] = (int)(iz * 10 + ir);
      }

    // dump block (FLUKA Dump3/Dump1/Dump6/Dump5), above the roof concrete, rotated with the bunker
    auto box = [&](const char* nm, double x0, double x1, double y0, double y1, double z0, double z1, const char* mat) {
      auto* s = new G4Box(nm, 0.5 * (x1 - x0) * cm, 0.5 * (y1 - y0) * cm, 0.5 * (z1 - z0) * cm);
      return std::make_pair(new G4LogicalVolume(s, M(mat), nm),
                            G4ThreeVector(0.5 * (x0 + x1) * cm, 0.5 * (y0 + y1) * cm, 0.5 * (z0 + z1) * cm));
    };
    auto d3 = box("Dump3_concrete", -162.0, 158.0, -159.4, 160.6, 2468., 2708., "CONCRETE");
    auto d1 = box("Dump1_iron", -82.0, 78.0, -79.4, 80.6, 2468., 2628., "G4_Fe");
    auto d6 = box("Dump6_stainless", -40.0, 40.0, -40.0, 40.0, 2468., 2548., "STAINLES");
    auto d5 = box("Dump5_polybor", -20.0, 20.0, -20.0, 20.0, 2468., 2508., "POLYBOR");
    G4Transform3D d3T(Rb, Rb * d3.second), d1T(Rb, Rb * d1.second), d6T(Rb, Rb * d6.second), d5T(Rb, Rb * d5.second);
    new G4PVPlacement(world.toGlobal.inverse() * d3T, d3.first, "Dump3_concrete", wL, false, 0);
    new G4PVPlacement(d3T.inverse() * d1T, d1.first, "Dump1_iron", d3.first, false, 0);
    new G4PVPlacement(d1T.inverse() * d6T, d6.first, "Dump6_stainless", d1.first, false, 0);
    new G4PVPlacement(d6T.inverse() * d5T, d5.first, "Dump5_polybor", d6.first, false, 0);
    Container dump5{d5.first, d5T, 2468., 2508., false};

    // ---------------- coaxial pieces (global Z, cm)
    std::vector<Piece> P;
    auto add = [&](const char* nm, const char* mat, double z0, double z1, double rin, double rout, int prof = 0) {
      P.push_back({nm, mat, z0, z1, rin, rout, prof});
    };
    // below the collimator: the 32 cm tube and its steel-ball shielding
    add("Tube_vac", "G4_Galactic", 1500., 1518.27, 0, 16.);
    add("Tube_Al", "G4_Al", 1500., 1518.27, 16., 16.5);
    add("Coll_stballs_low", "STBALL", 1500., 1518.27, 16.5, 40.);
    // second collimator (FLUKA IRON1-4, POLYBOR1-2, B4CCOL1-2, E2TUBE20-22, EA2SH20); aperture from transport
    add("Coll_aperture", "G4_Galactic", 1518.27, 1818.27, 0, -1, 1);
    add("Coll_iron_in", "S235JR", 1518.27, 1718.27, 0, 16., 1);
    add("Coll_iron_out1", "S235JR", 1518.27, 1618.27, 16., 27.);
    add("Coll_Al1", "G4_Al", 1518.27, 1618.27, 27., 27.5);
    add("Coll_stballs1", "STBALL", 1518.27, 1618.27, 27.5, 40.);
    add("Coll_iron_out2", "S235JR", 1618.27, 1718.27, 16., 30.);
    add("Coll_Al2", "G4_Al", 1618.27, 1818.27, 30., 30.5);
    add("Coll_stballs2", "STBALL", 1618.27, 1818.27, 30.5, 40.);
    add("Coll_polybor", "POLYBOR", 1718.27, 1818.27, 0, 30., 1);
    // (r 40-50 between 1800 and 1818.27 is concrete = bunker material; below 1800 soil)
    // floor plug above the collimator exit (FLUKA body15/19/25/6, EA2SH1, B4CCOL1/3, REG2)
    add("Plug_cone_vac", "G4_Galactic", 1818.27, 1830.27, 0, -1, 2);
    add("Plug_polybor15", "POLYBOR", 1818.27, 1823.27, 0, 17.6, 2);
    add("Plug_air_a", "G4_AIR", 1818.27, 1819.27, 17.6, 50.);
    add("Plug_leadring", "G4_Pb", 1819.27, 1823.27, 17.6, 38.5);
    add("Plug_air_b", "G4_AIR", 1819.27, 1823.27, 38.5, 50.);
    add("Plug_polybor19", "POLYBOR", 1823.27, 1830.27, 0, 4.7, 2);
    add("Plug_vac_b", "G4_Galactic", 1823.27, 1830.27, 4.7, 5.0);
    add("Plug_vac_c", "G4_Galactic", 1830.27, 1846.27, 0, 5.0);
    add("Plug_Al_flange", "G4_Al", 1823.27, 1823.77, 5.0, 9.7);
    add("Plug_Al_tube", "G4_Al", 1823.77, 1846.27, 5.0, 6.0);
    add("Plug_lipoly_in", "LIPOLY", 1823.77, 1846.27, 6.0, 9.7);
    add("Plug_lipoly", "LIPOLY", 1823.27, 1846.27, 9.7, 49.);
    add("Plug_air_c", "G4_AIR", 1823.27, 1840., 49., 50.);
    // first part of the in-hall pipe (FLUKA E2TUBE24 terms)
    add("Pipe_vac_floor", "G4_Galactic", 1846.27, 1848.77, 0, 5.0);
    add("Pipe_Al_red", "G4_Al", 1846.27, 1848.77, 5.0, 9.2);
    add("Pipe_Al_floor", "G4_Al", 1846.27, 1848.77, 9.2, 9.7);
    if (C.config != "nopipe") {
      double zi1 = (C.insert && insTop > 1849.87) ? insTop : 1849.87;
      add("Pipe_vac_a", "G4_Galactic", 1848.77, 1849.87, 0, 9.2);
      if (zi1 > 1849.87) {
        add("Insert_cone_vac", "G4_Galactic", 1849.87, zi1, 0, -1, 2);
        add("Insert_lead", "G4_Pb", 1849.87, zi1, 0, 8.0, 2);   // FLUKA REG1: lead from the cone to r = 8 cm
        add("Insert_vac_out", "G4_Galactic", 1849.87, zi1, 8.0, 9.2);
      }
      add("Pipe_vac_b", "G4_Galactic", zi1, lowEnd - tw, 0, 9.2);
      add("Pipe_window_low", C.winMat.c_str(), lowEnd - tw, lowEnd, 0, 9.2);
      add("Pipe_Al_low", "G4_Al", 1848.77, lowEnd, 9.2, 9.7);
    } else {
      add("Pipe_window_low", C.winMat.c_str(), 1848.77, 1848.77 + tw, 0, 9.7);
    }
    // upper pipe: window at upStart, 9.2/9.7 Al pipe to 2212.5, 15.85/16.5 Al tube to the roof
    if (upStart < 2212.) {
      add("Pipe_window_up", C.winMat.c_str(), upStart, upStart + tw, 0, 9.2);
      add("PipeUp_vac", "G4_Galactic", upStart + tw, 2212.5, 0, 9.2);
      add("PipeUp_Al", "G4_Al", upStart, 2212., 9.2, 9.7);
      add("PipeUp_flange", "G4_Al", 2212., 2212.5, 9.2, 16.5);
    }
    if (upStart < 2390.) {
      add("PipeBk_vac", "G4_Galactic", std::max(2212.5, upStart + tw), 2390., 0, 15.85);
      add("PipeBk_Al", "G4_Al", std::max(2212.5, upStart), 2390., 15.85, 16.5);
      if (upStart >= 2212.) add("Pipe_window_up", C.winMat.c_str(), upStart, upStart + tw, 0, 15.85);
    } else {
      add("Pipe_window_up", C.winMat.c_str(), 2390., 2390. + tw, 0, 7.5);
    }
    // roof and dump inlet (FLUKA Inlet, E2TUBE28-32)
    add("Roof_inlet_vac", "G4_Galactic", (upStart >= 2390. ? 2390. + tw : 2390.), 2481., 0, 7.5);
    add("Roof_polybor", "POLYBOR", 2390., 2481., 7.5, 15.85);
    add("Roof_polybor2", "POLYBOR", 2481., 2486., 0, 15.85);
    add("Roof_tube_Al", "G4_Al", 2390., 2491., 15.85, 16.5);
    add("Dump_vac", "G4_Galactic", 2486., 2491., 0, 15.85);
    add("Dump_vac2", "G4_Galactic", 2506., 2508., 0, 16.5);

    // distribute pieces over containers: soil (<1800), bunker concrete (1800-1840 and 2390-2468),
    // hall air (1840-2390, outside the station core), station core (1890-2010), dump5 (2468-2508)
    Container bunkerLow{bunkL, bunkT, 1800., 1840., false}, bunkerRoof{bunkL, bunkT, 2390., 2468., false};
    Container hallLow{hallL, hallT, 1840., 1890., false}, hallHigh{hallL, hallT, 2010., 2390., false};
    for (auto& p : P) {
      placePiece(soil, p);
      placePiece(bunkerLow, p);
      placePiece(bunkerRoof, p);
      placePiece(hallLow, p);
      placePiece(hallHigh, p);
      placePiece(core, p);
      placePiece(dump5, p);
    }

    if (!C.xs.empty()) {   // a gas box far from everything, so its tables are built
      auto* gs = new G4Box("GasBox", 10 * cm, 10 * cm, 10 * cm);
      auto* gl = new G4LogicalVolume(gs, M("ArIso95"), "GasBox");
      new G4PVPlacement(nullptr, G4ThreeVector(1000 * cm, 1000 * cm, 2900 * cm), gl, "GasBox", wL, false, 0);
    }
    // production cuts: 1 mm everywhere, 1 cm in soil (deep shielding)
    auto* soilR = new G4Region("SoilRegion");
    soilL->SetRegion(soilR); soilR->AddRootLogicalVolume(soilL);
    auto* cuts = new G4ProductionCuts(); cuts->SetProductionCut(1 * cm); soilR->SetProductionCuts(cuts);

    // register all logical volumes for ids
    std::function<void(G4LogicalVolume*)> reg = [&](G4LogicalVolume* lv) {
      volId(lv);
      for (size_t i = 0; i < lv->GetNoDaughters(); ++i) reg(lv->GetDaughter(i)->GetLogicalVolume());
    };
    reg(wL);
    return wP;
  }
};

// ------------------------------------------------------------------ primaries
class Primary : public G4VUserPrimaryGeneratorAction {
 public:
  std::vector<SrcRec> src;
  Primary() {
    FILE* f = fopen(C.source.c_str(), "rb");
    if (!f) G4Exception("Primary", "src", FatalException, "cannot open source");
    fseek(f, 0, SEEK_END); long nb = ftell(f); long ntot = nb / (long)sizeof(SrcRec);
    long n = std::min(C.n, ntot - C.first);
    if (n <= 0) G4Exception("Primary", "src", FatalException, "first beyond source");
    src.resize(n);
    fseek(f, C.first * (long)sizeof(SrcRec), SEEK_SET);
    if ((long)fread(src.data(), sizeof(SrcRec), n, f) != n) G4Exception("Primary", "src", FatalException, "short read");
    fclose(f);
    C.n = n;
    G4cout << "source: " << ntot << " entries, using " << C.first << " .. " << C.first + n << G4endl;
  }
  void GeneratePrimaries(G4Event* ev) override {
    const SrcRec& s = src[ev->GetEventID()];
    auto* pd = s.type == 1 ? (G4ParticleDefinition*)G4Gamma::Definition() : (G4ParticleDefinition*)G4Neutron::Definition();
    auto* v = new G4PrimaryVertex(G4ThreeVector(s.x * cm, s.y * cm, s.z * cm), s.t * ns);
    auto* p = new G4PrimaryParticle(pd);
    p->SetKineticEnergy(s.E * MeV);
    p->SetMomentumDirection(G4ThreeVector(s.ux, s.uy, s.uz));
    v->SetPrimary(p);
    ev->AddPrimaryVertex(v);
    gEv.srcType = s.type; gEv.srcE = s.E; gEv.rdisk = s.rdisk; gEv.evt = s.idx; gEv.fvol = -1;
    gEv.fpos = G4ThreeVector(); gEv.w = s.w;
  }
};

// ------------------------------------------------------------------ scoring
static const double PLANES[3] = {1900., 1950., 2000.};

static void fill(Rec& r, const G4Track* tr, const G4ThreeVector& pos, const G4ThreeVector& dir, double E, double t) {
  r.evt = (int32_t)gEv.evt;
  r.pdg = tr->GetDefinition()->GetPDGEncoding();
  r.E = (float)(E / MeV);
  r.x = (float)(pos.x() / cm); r.y = (float)(pos.y() / cm); r.z = (float)(pos.z() / cm);
  r.ux = (float)dir.x(); r.uy = (float)dir.y(); r.uz = (float)dir.z();
  r.t = (float)(t / ns);
  r.w = (float)(gEv.w * tr->GetWeight());
  r.cvol = (int16_t)volId(tr->GetLogicalVolumeAtVertex());
  r.cproc = (int16_t)procId(tr->GetCreatorProcess());
  r.fvol = (int16_t)gEv.fvol;
  r.src = (int16_t)gEv.srcType;
  r.srcE = (float)gEv.srcE; r.rdisk = (float)gEv.rdisk;
  const auto& v = tr->GetVertexPosition();
  r.vx = (float)(v.x() / cm); r.vy = (float)(v.y() / cm); r.vz = (float)(v.z() / cm);
  r.fx = (float)(gEv.fpos.x() / cm); r.fy = (float)(gEv.fpos.y() / cm); r.fz = (float)(gEv.fpos.z() / cm);
  r.gen = tr->GetParentID() == 0 ? 0 : 1;
  r.trk = (int16_t)std::min(tr->GetTrackID(), 32767);
}
static void write(const Rec& r) { fwrite(&r, sizeof r, 1, gOut); ++gNrec; }

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* st) override {
    G4Track* tr = st->GetTrack();
    const G4StepPoint* a = st->GetPreStepPoint();
    const G4StepPoint* b = st->GetPostStepPoint();
    const G4LogicalVolume* lva = a->GetTouchableHandle()->GetVolume()->GetLogicalVolume();

    // station entry
    if (b->GetStepStatus() == fGeomBoundary && b->GetTouchableHandle()->GetVolume()) {
      const G4LogicalVolume* lvb = b->GetTouchableHandle()->GetVolume()->GetLogicalVolume();
      if (gStation.count(lvb) && !gStation.count(lva) && st->GetStepLength() > 1e-4 * mm) {  // zero steps in the mother between sibling cells are not entries
        Rec r{}; r.kind = 0; r.id = 0; r.L = 0;
        fill(r, tr, b->GetPosition(), b->GetMomentumDirection(), b->GetKineticEnergy(), b->GetGlobalTime());
        write(r);
      }
    }
    // plane crossings (r < 150 cm)
    const G4ThreeVector& pa = a->GetPosition();
    const G4ThreeVector& pb = b->GetPosition();
    double za = pa.z() / cm, zb = pb.z() / cm;
    for (int k = 0; k < 3; ++k) {
      double Zp = PLANES[k];
      if ((za < Zp && zb >= Zp) || (za >= Zp && zb < Zp)) {
        double f = (zb != za) ? (Zp - za) / (zb - za) : 0;
        G4ThreeVector pc = pa + f * (pb - pa);
        double r2 = (pc.x() * pc.x() + pc.y() * pc.y()) / (cm * cm);
        if (r2 < 150. * 150.) {
          G4ThreeVector d = (pb - pa).unit();
          Rec r{}; r.kind = 1; r.id = (int16_t)k;
          r.L = (float)std::min(100.0, 1.0 / std::max(std::fabs(d.z()), 1e-9));
          double E = a->GetKineticEnergy() + f * (b->GetKineticEnergy() - a->GetKineticEnergy());
          double t = a->GetGlobalTime() + f * (b->GetGlobalTime() - a->GetGlobalTime());
          fill(r, tr, pc, d, E, t);
          write(r);
        }
      }
    }
    // track length in ring cells
    auto ic = gCell.find(lva);
    if (ic != gCell.end() && st->GetStepLength() > 0) {
      Rec r{}; r.kind = 2; r.id = (int16_t)ic->second; r.L = (float)(st->GetStepLength() / cm);
      G4ThreeVector mid = 0.5 * (pa + pb);
      fill(r, tr, mid, a->GetMomentumDirection(), a->GetKineticEnergy(), a->GetGlobalTime());
      write(r);
    }
    // primary's first interaction (after the scoring above, so a crossing in this step is still "direct")
    if (tr->GetParentID() == 0 && gEv.fvol < 0) {
      const G4VProcess* pr = b->GetProcessDefinedStep();
      std::string pn = pr ? pr->GetProcessName() : "";
      if (pn != "Transportation" && pn != "CoupledTransportation" && pn != "") {
        gEv.fvol = volId(lva);
        gEv.fpos = b->GetPosition();
      }
    }
    // kills
    if (pb.z() < 1500. * cm || pb.z() > C.zkill * cm) { tr->SetTrackStatus(fStopAndKill); return; }
    if (b->GetGlobalTime() > C.tkill * ns) { tr->SetTrackStatus(fStopAndKill); return; }
    if (tr->GetDefinition() == G4Neutron::Definition() && b->GetKineticEnergy() < C.ekillN * MeV)
      tr->SetTrackStatus(fStopAndKill);
  }
};

class Stacking : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    if (t->GetGlobalTime() > C.tkill * ns) return fKill;
    if (t->GetDefinition() == G4Neutron::Definition() && t->GetKineticEnergy() < C.ekillN * MeV) return fKill;
    // neutrinos
    int a = std::abs(t->GetDefinition()->GetPDGEncoding());
    if (a == 12 || a == 14 || a == 16) return fKill;
    return fUrgent;
  }
};

class RunAct : public G4UserRunAction {
 public:
  std::clock_t c0;
  void BeginOfRunAction(const G4Run*) override {
    c0 = std::clock();
    gOut = fopen((C.out + ".rec").c_str(), "wb");
  }
  void EndOfRunAction(const G4Run* run) override {
    if (gOut) fclose(gOut);
    double cpu = double(std::clock() - c0) / CLOCKS_PER_SEC;
    std::ofstream j(C.out + ".json");
    j << "{\n \"events\": " << run->GetNumberOfEvent() << ",\n \"first\": " << C.first << ",\n \"records\": " << gNrec
      << ",\n \"cpu_s\": " << cpu << ",\n \"config\": \"" << C.config << "\",\n \"physics\": \"" << C.physics
      << "\",\n \"source\": \"" << C.source << "\",\n \"ekill_n_MeV\": " << C.ekillN << ",\n \"tkill_ns\": " << C.tkill
      << ",\n \"win_mat\": \"" << C.winMat << "\",\n \"win_um\": " << C.winUm << ",\n \"low_end\": " << C.lowEnd
      << ",\n \"up_start\": " << C.upStart << ",\n \"insert\": " << (C.insert ? "true" : "false")
      << ",\n \"rec_size\": " << sizeof(Rec) << ",\n \"volumes\": [";
    for (size_t i = 0; i < gVolName.size(); ++i) j << (i ? ", " : "") << "\"" << gVolName[i] << "\"";
    j << "],\n \"processes\": [";
    for (size_t i = 0; i < gProcName.size(); ++i) j << (i ? ", " : "") << "\"" << gProcName[i] << "\"";
    j << "]\n}\n";
    G4cout << "run done: " << run->GetNumberOfEvent() << " events, " << gNrec << " records, cpu " << cpu << " s" << G4endl;
  }
};

class Actions : public G4VUserActionInitialization {
 public:
  void Build() const override {
    SetUserAction(new Primary);
    SetUserAction(new Stepping);
    SetUserAction(new Stacking);
    SetUserAction(new RunAct);
  }
};

// ------------------------------------------------------------------ Pb attenuation tables
static void writeXS(const std::string& path) {
  G4Material* pb = G4Material::GetMaterial("G4_Pb");
  std::ofstream o(path);
  o << "# Pb (G4_Pb, 11.35 g/cm3), physics " << C.physics << "\n# E_MeV  mu_gamma_total_1_per_cm  "
    << "Sigma_n_total_1_per_cm  Sigma_n_nonelastic_1_per_cm (inelastic+capture)\n";
  G4EmCalculator em;
  auto* hs = G4HadronicProcessStore::Instance();
  auto* n = G4Neutron::Definition();
  auto* gm = G4Gamma::Definition();
  for (int i = 0; i <= 120; ++i) {
    double E = std::pow(10., -3 + i * 0.05) * MeV;   // 1 keV .. 1e3 MeV
    double mu = 0;
    for (const char* p : {"phot", "compt", "conv", "Rayl"}) mu += em.ComputeCrossSectionPerVolume(E, gm, p, pb);
    // photonuclear
    mu += hs->GetInelasticCrossSectionPerVolume(gm, E, pb);
    double el = hs->GetElasticCrossSectionPerVolume(n, E, pb);
    double in = hs->GetInelasticCrossSectionPerVolume(n, E, pb);
    double ca = hs->GetCaptureCrossSectionPerVolume(n, E, pb);
    o << E / MeV << " " << mu * cm << " " << (el + in + ca) * cm << " " << (in + ca) * cm << "\n";
  }
  G4cout << "wrote " << path << G4endl;
  // chamber gas tables (Ar/iC4H10 95/5 by volume, 1 atm, 20 C): stopping powers and neutron cross sections
  G4Material* gas = G4Material::GetMaterial("ArIso95");
  std::ofstream q(path + ".gas");
  q << "# gas " << gas->GetName() << " rho " << gas->GetDensity() / (g / cm3) << " g/cm3\n"
    << "# E_MeV restricted (10 keV) dEdx_MeV_per_cm: e- e+ proton pi+ mu+ deuteron alpha | mu_gamma_1_per_cm (gas) | "
    << "neutron per-atom barn: sel_H sel_C sel_Ar sinel_C sinel_Ar\n";
  auto* tab = G4ParticleTable::GetParticleTable();
  const char* parts[7] = {"e-", "e+", "proton", "pi+", "mu+", "deuteron", "alpha"};
  const G4Element* eH = G4Element::GetElement("H");
  const G4Element* eC = G4Element::GetElement("C");
  const G4Element* eAr = G4Element::GetElement("Ar");
  for (int i = 0; i <= 140; ++i) {
    double E = std::pow(10., -3 + i * 0.05) * MeV;   // 1 keV .. 1e4 MeV
    q << E / MeV;
    for (auto* pn : parts) {
      auto* pd = tab->FindParticle(pn);
      std::string pr = std::string(pn);
      const char* proc = (pr == "e-" || pr == "e+") ? "eIoni" : (pr == "mu+") ? "muIoni" : (pr == "alpha") ? "ionIoni" : "hIoni";
      q << " " << em.ComputeDEDX(E, pd, proc, gas, 10 * keV) / (MeV / cm);   // restricted, delta rays above 10 keV escape
    }
    double mug = 0;
    for (const char* p : {"phot", "compt", "conv", "Rayl"}) mug += em.ComputeCrossSectionPerVolume(E, gm, p, gas);
    q << " " << mug * cm;
    q << " " << hs->GetElasticCrossSectionPerAtom(n, E, eH, gas) / barn << " " << hs->GetElasticCrossSectionPerAtom(n, E, eC, gas) / barn
      << " " << hs->GetElasticCrossSectionPerAtom(n, E, eAr, gas) / barn << " " << hs->GetInelasticCrossSectionPerAtom(n, E, eC, gas) / barn
      << " " << hs->GetInelasticCrossSectionPerAtom(n, E, eAr, gas) / barn << "\n";
  }
}

// ------------------------------------------------------------------ main
int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--source") C.source = nx();
    else if (a == "--first") C.first = std::stol(nx());
    else if (a == "--n") C.n = std::stol(nx());
    else if (a == "--out") C.out = nx();
    else if (a == "--config") C.config = nx();
    else if (a == "--physics") C.physics = nx();
    else if (a == "--seed") C.seed = std::stol(nx());
    else if (a == "--ekill-n") C.ekillN = std::stod(nx());
    else if (a == "--tkill") C.tkill = std::stod(nx());
    else if (a == "--zkill") C.zkill = std::stod(nx());
    else if (a == "--win-mat") C.winMat = nx();
    else if (a == "--win-um") C.winUm = std::stod(nx());
    else if (a == "--low-end") C.lowEnd = std::stod(nx());
    else if (a == "--up-start") C.upStart = std::stod(nx());
    else if (a == "--no-insert") C.insert = false;
    else if (a == "--bunker-angle") C.bunkerAngle = std::stod(nx());
    else if (a == "--xs") C.xs = nx();
    else { G4cerr << "unknown option " << a << G4endl; return 1; }
  }
  G4Random::setTheSeed(C.seed);
  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
  rm->SetUserInitialization(new Geometry);
  G4PhysListFactory fac;
  auto* pl = fac.GetReferencePhysList(C.physics);
  if (!pl) { G4cerr << "unknown physics list " << C.physics << G4endl; return 1; }
  pl->SetDefaultCutValue(1 * mm);
  rm->SetUserInitialization(pl);
  if (!C.xs.empty()) {
    C.config = "ours";
    struct NoPrim : G4VUserPrimaryGeneratorAction { void GeneratePrimaries(G4Event*) override {} };
    rm->SetUserAction(new NoPrim);
    rm->Initialize();
    rm->BeamOn(0);
    writeXS(C.xs);
    delete rm;
    return 0;
  }
  rm->SetUserInitialization(new Actions);
  rm->Initialize();
  rm->BeamOn((int)C.n);
  delete rm;
  return 0;
}
