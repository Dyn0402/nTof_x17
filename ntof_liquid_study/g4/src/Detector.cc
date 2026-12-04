// Detector.cc -- see Detector.hh.
#include "Detector.hh"

#include <cmath>
#include <stdexcept>

#include "Config.hh"
#include "G4Box.hh"
#include "G4Ellipsoid.hh"
#include "G4IntersectionSolid.hh"
#include "G4LogicalBorderSurface.hh"
#include "G4LogicalVolume.hh"
#include "G4MultiUnion.hh"
#include "G4OpticalSurface.hh"
#include "G4PVPlacement.hh"
#include "G4PhysicalConstants.hh"
#include "G4SubtractionSolid.hh"
#include "G4SystemOfUnits.hh"
#include "G4Trd.hh"
#include "G4Tubs.hh"
#include "G4VisAttributes.hh"
#include "Optics.hh"
#include "Randomize.hh"

G4VSolid* Detector::sLiquid = nullptr;
double Detector::sLiqVol = 0, Detector::sAirVol = 0, Detector::sBulge = 0;

namespace {
// Monte Carlo volume of the part of `s` with p.up > level (mm3), on a fixed set of points
struct VolumeSampler {
  std::vector<G4ThreeVector> pts;  // points inside s
  double boxVol = 0;
  int nTot = 0;
  VolumeSampler(const G4VSolid* s, int n) {
    G4ThreeVector lo, hi;
    s->BoundingLimits(lo, hi);
    boxVol = (hi.x() - lo.x()) * (hi.y() - lo.y()) * (hi.z() - lo.z());
    nTot = n;
    CLHEP::HepJamesRandom eng(12345);
    for (int i = 0; i < n; ++i) {
      G4ThreeVector p(lo.x() + (hi.x() - lo.x()) * eng.flat(), lo.y() + (hi.y() - lo.y()) * eng.flat(),
                      lo.z() + (hi.z() - lo.z()) * eng.flat());
      if (s->Inside(p) != kOutside) pts.push_back(p);
    }
  }
  double Total() const { return boxVol * pts.size() / nTot; }
  double Above(const G4ThreeVector& up, double level) const {
    int k = 0;
    for (auto& p : pts)
      if (p.dot(up) > level) ++k;
    return boxVol * k / nTot;
  }
};

G4ThreeVector GravityDir(const std::string& g) {
  if (g == "-x") return {-1, 0, 0};
  if (g == "+x") return {1, 0, 0};
  if (g == "-y") return {0, -1, 0};
  if (g == "+y") return {0, 1, 0};
  if (g == "-z") return {0, 0, -1};
  if (g == "+z") return {0, 0, 1};
  throw std::runtime_error("gravity must be one of -x,+x,-y,+y,-z,+z");
}
}  // namespace

void Detector::Extent(double lo[3], double hi[3]) {
  G4ThreeVector l, h;
  sLiquid->BoundingLimits(l, h);
  for (int i = 0; i < 3; ++i) {
    lo[i] = l[i];
    hi[i] = h[i];
  }
}

G4VPhysicalVolume* Detector::Construct() {
  auto* worldS = new G4Box("World", 1.5 * m, 1.5 * m, 1.5 * m);
  auto* worldLV = new G4LogicalVolume(worldS, Optics::Air(), "World");
  worldLV->SetVisAttributes(G4VisAttributes::GetInvisible());
  auto* worldPV = new G4PVPlacement(nullptr, {}, worldLV, "World", nullptr, false, 0, true);
  // build the materials now (master thread), so that the tables exist before physics
  Optics::Liquid();
  Optics::Glass();
  Optics::Acrylic();
  auto g = Config::I().S("geom");
  if (g == "ntof")
    BuildNtof(worldLV);
  else if (g == "box")
    BuildBox(worldLV);
  else
    throw std::runtime_error("geom must be ntof or box");
  return worldPV;
}

// ------------------------------------------------------------------------------------------
G4VPhysicalVolume* Detector::BuildNtof(G4LogicalVolume* worldLV) {
  auto& c = Config::I();
  const double Uo = c.D("ntof_slab_u") * cm / 2, Vo = c.D("ntof_slab_v") * cm / 2;
  const double To = c.D("ntof_slab_t") * cm / 2, wall = c.D("ntof_wall") * cm;
  const double funL = c.D("ntof_funnel_len") * cm, nkL = c.D("ntof_neck_len") * cm;
  const double nkR = c.D("ntof_neck_r") * cm;
  const double Ui = Uo - wall, Ti = To - wall, nkRi = nkR - wall;
  const double slabLo = -(Vo - wall), slabHi = Vo;          // interior slab in y
  const double slabHY = (slabHi - slabLo) / 2, slabCY = (slabHi + slabLo) / 2;
  const double pmtIns = c.D("ntof_pmt_insert") * nkL;
  const double pmtFace = Vo + funL + pmtIns;                  // PMT window plane (y)
  const double iFunL = funL - wall;                           // interior funnel length
  const double funSlopeU = (Ui - nkRi) / funL, funSlopeT = (nkRi - Ti) / funL;
  const double iFunU2 = nkRi + funSlopeU * wall, iFunT2 = nkRi - funSlopeT * wall;
  const double stubLo = Vo + iFunL;

  // dome height from the fill volume (same prismatoid arithmetic as MX17_Full_Geant)
  double hCap = c.D("ntof_bulge_cm") * cm;
  {
    double vSlab = (2 * Ui) * (2 * slabHY) * (2 * Ti);
    double A1 = (2 * Ui) * (2 * Ti), A2 = (2 * iFunU2) * (2 * iFunT2), Am = (Ui + iFunU2) * (Ti + iFunT2);
    double vFun = iFunL / 6.0 * (A1 + 4 * Am + A2);
    double vStub = pi * nkRi * nkRi * (pmtFace - stubLo);
    if (hCap < 0) {
      double vFill = c.D("ntof_fill_l") * 1000.0 * cm3;
      hCap = std::max(0.0, (vFill - vSlab - vFun - vStub) / 2.0 / (2.0 / 3.0 * pi * Ui * slabHY));
    }
  }
  sBulge = hCap;

  auto* full = new G4MultiUnion("LiquidFull");
  const G4RotationMatrix rotToY = [] {
    G4RotationMatrix r;
    r.rotateX(-90. * deg);  // local z -> +y
    return r;
  }();
  full->AddNode(*new G4Box("iSlab", Ui, slabHY, Ti), G4Transform3D(G4RotationMatrix(), {0, slabCY, 0}));
  full->AddNode(*new G4Trd("iFunnel", Ui, iFunU2, Ti, iFunT2, iFunL / 2),
                G4Transform3D(rotToY, {0, Vo + iFunL / 2, 0}));
  full->AddNode(*new G4Tubs("iStub", 0, nkRi, (pmtFace - stubLo) / 2, 0, twopi),
                G4Transform3D(rotToY, {0, (pmtFace + stubLo) / 2, 0}));
  if (hCap > 0.01 * mm) {
    full->AddNode(*new G4Ellipsoid("iCapF", Ui, slabHY, hCap, -std::min(hCap, Ti), hCap), G4Transform3D(G4RotationMatrix(), {0, slabCY, Ti}));
    full->AddNode(*new G4Ellipsoid("iCapB", Ui, slabHY, hCap, -hCap, std::min(hCap, Ti)), G4Transform3D(G4RotationMatrix(), {0, slabCY, -Ti}));
  }
  full->Voxelize();

  // air bubble at the top
  G4VSolid* wet = full;
  G4VSolid* air = nullptr;
  VolumeSampler vs(full, 3000000);
  sLiqVol = vs.Total();
  double airMl = c.D("air_ml");
  if (airMl > 0) {
    G4ThreeVector up = -GravityDir(c.S("gravity"));
    double lo = -1 * m, hi = 1 * m, target = airMl * cm3;
    for (int it = 0; it < 60; ++it) {
      double mid = 0.5 * (lo + hi);
      if (vs.Above(up, mid) > target) lo = mid; else hi = mid;
    }
    double level = 0.5 * (lo + hi);
    sAirVol = vs.Above(up, level);
    const double H = 1 * m;
    auto* half = new G4Box("Above", H, H, H);
    G4Transform3D tr(G4RotationMatrix(), up * (level + H));
    wet = new G4SubtractionSolid("LiquidWet", full, half, tr);
    air = new G4IntersectionSolid("AirBubble", full, half, tr);
    sLiqVol -= sAirVol;
    G4cout << "air bubble: " << sAirVol / cm3 << " cm3 above level " << level / cm << " cm along "
           << up << G4endl;
  }
  sLiquid = wet;

  // container: opaque, no RINDEX; the liner is the border surface liquid -> container
  auto* canS = new G4Box("Can", 35 * cm, 50 * cm, 15 * cm);
  auto* canLV = new G4LogicalVolume(canS, Optics::Opaque(), "Can");
  auto* canPV = new G4PVPlacement(nullptr, {0, 10 * cm, 0}, canLV, "Can", worldLV, false, 0, true);
  const G4ThreeVector off(0, -10 * cm, 0);  // can-local position of the cell origin

  auto* liqLV = new G4LogicalVolume(wet, Optics::Liquid(), "Liquid");
  liqLV->SetVisAttributes(new G4VisAttributes(G4Color(0.3, 0.8, 0.9, 0.4)));
  auto* liqPV = new G4PVPlacement(nullptr, off, liqLV, "Liquid", canLV, false, 0, false);
  const auto linerType = c.S("ntof_liner");
  auto* liner = linerType == "metal" ? Optics::MetalLiner() : Optics::GenericLiner(linerType.c_str(), c.D("liner_R"));
  new G4LogicalBorderSurface("LiqLiner", liqPV, canPV, liner);
  if (air) {
    auto* airLV = new G4LogicalVolume(air, Optics::Air(), "Bubble");
    auto* airPV = new G4PVPlacement(nullptr, off, airLV, "Bubble", canLV, false, 0, false);
    new G4LogicalBorderSurface("AirLiner", airPV, canPV, liner);
  }
  // PMT window (wetted) and photocathode, along +y
  const double rG = c.D("pmt_r_glass") * cm, tG = c.D("pmt_glass_t") * cm, rPC = c.D("pmt_r_pc") * cm;
  if (rG > nkRi) throw std::runtime_error("pmt_r_glass larger than the neck bore");
  auto* glassLV = new G4LogicalVolume(new G4Tubs("Glass", 0, rG, tG / 2, 0, twopi), Optics::Glass(), "Glass");
  auto* glassPV = new G4PVPlacement(new G4RotationMatrix(rotToY.inverse()), off + G4ThreeVector(0, pmtFace + tG / 2, 0),
                                    glassLV, "Glass", canLV, false, 0, true);
  auto* catLV = new G4LogicalVolume(new G4Tubs("Cathode", 0, rPC, 0.05 * mm, 0, twopi), Optics::Cathode(), "Cathode");
  auto* catPV = new G4PVPlacement(new G4RotationMatrix(rotToY.inverse()),
                                  off + G4ThreeVector(0, pmtFace + tG + 0.05 * mm, 0), catLV, "Cathode", canLV, false, 0, true);
  new G4LogicalBorderSurface("Photocathode", glassPV, catPV, Optics::Photocathode());

  G4cout << "n_TOF cell: interior slab " << 2 * Ui / cm << " x " << 2 * slabHY / cm << " x " << 2 * Ti / cm
         << " cm, bulge " << hCap / mm << " mm/face, liquid " << sLiqVol / cm3 << " cm3"
         << ", PMT window at y = " << pmtFace / cm << " cm, photocathode r = " << rPC / cm << " cm"
         << ", liner " << linerType << " R0(430, LAB) = "
         << (linerType == "metal" ? Optics::MetalR0At430() : c.D("liner_R")) << G4endl;
  return liqPV;
}

// ------------------------------------------------------------------------------------------
G4VPhysicalVolume* Detector::BuildBox(G4LogicalVolume* worldLV) {
  auto& c = Config::I();
  const double X = c.D("box_x") * cm / 2, Y = c.D("box_y") * cm / 2, Z = c.D("box_z") * cm / 2;
  const double rG = c.D("pmt_r_glass") * cm, tG = c.D("pmt_glass_t") * cm, rPC = c.D("pmt_r_pc") * cm;
  const int nEnds = c.Int("pmt_ends"), nPer = c.Int("pmt_per_end");
  const auto wallType = c.S("wall");
  const double tA = wallType == "acrylic" ? c.D("acr_t") * cm : 0.0;
  const double gap = wallType == "acrylic" ? c.D("gap_t") * cm : 0.0;
  const double tCat = 0.1 * mm;
  const double pmtSpan = tG + tCat + 0.01 * mm;
  const double maxR = std::max(rG, 0.0);

  auto* liqS = new G4Box("LiquidBox", X, Y, Z);
  sLiquid = liqS;
  sLiqVol = 8 * X * Y * Z;
  auto* liqLV = new G4LogicalVolume(liqS, Optics::Liquid(), "Liquid");
  liqLV->SetVisAttributes(new G4VisAttributes(G4Color(0.3, 0.8, 0.9, 0.4)));

  // the PMTs sit just beyond the end face at x = +-xe
  const double xe = X + tA;
  const double halfY = std::max(Y + tA + gap, maxR + 1 * mm), halfZ = std::max(Z + tA + gap, maxR + 1 * mm);
  const double halfX = xe + pmtSpan + gap + 1 * mm;
  auto* canLV = new G4LogicalVolume(new G4Box("Can", halfX + 5 * mm, halfY + 5 * mm, halfZ + 5 * mm),
                                    Optics::Opaque(), "Can");
  auto* canPV = new G4PVPlacement(nullptr, {}, canLV, "Can", worldLV, false, 0, true);

  G4LogicalVolume* pmtMother = canLV;
  G4VPhysicalVolume* liqPV = nullptr;
  if (wallType == "acrylic") {
    auto* gapLV = new G4LogicalVolume(new G4Box("AirGap", halfX, halfY, halfZ), Optics::Air(), "AirGap");
    auto* gapPV = new G4PVPlacement(nullptr, {}, gapLV, "AirGap", canLV, false, 0, true);
    auto* acrLV = new G4LogicalVolume(new G4Box("Acrylic", X + tA, Y + tA, Z + tA), Optics::Acrylic(), "Acrylic");
    auto* acrPV = new G4PVPlacement(nullptr, {}, acrLV, "Acrylic", gapLV, false, 0, true);
    liqPV = new G4PVPlacement(nullptr, {}, liqLV, "Liquid", acrLV, false, 0, true);
    new G4LogicalBorderSurface("Wrap", gapPV, canPV, Optics::Wrap());
    auto* aa = Optics::AcrylicAir();
    new G4LogicalBorderSurface("AcrAir", acrPV, gapPV, aa);
    new G4LogicalBorderSurface("AirAcr", gapPV, acrPV, aa);
    pmtMother = gapLV;
  } else {
    liqPV = new G4PVPlacement(nullptr, {}, liqLV, "Liquid", canLV, false, 0, true);
    auto* s = wallType == "metal" ? Optics::MetalLiner() : Optics::WhiteLiner();
    new G4LogicalBorderSurface("Liner", liqPV, canPV, s);
  }

  G4RotationMatrix* rotX = new G4RotationMatrix();
  rotX->rotateY(90. * deg);  // tube axis along x
  auto* glassLV = new G4LogicalVolume(new G4Tubs("Glass", 0, rG, tG / 2, 0, twopi), Optics::Glass(), "Glass");
  auto* catLV = new G4LogicalVolume(new G4Tubs("Cathode", 0, rPC, tCat / 2, 0, twopi), Optics::Cathode(), "Cathode");
  auto* pc = Optics::Photocathode();
  int id = 0;
  for (int e = 0; e < nEnds; ++e) {
    double sgn = e == 0 ? +1 : -1;
    for (int k = 0; k < nPer; ++k) {
      double y = -Y + (k + 0.5) * (2 * Y / nPer);
      auto* gPV = new G4PVPlacement(rotX, {sgn * (xe + tG / 2), y, 0}, glassLV, "Glass", pmtMother, false, id, true);
      auto* cPV = new G4PVPlacement(rotX, {sgn * (xe + tG + tCat / 2), y, 0}, catLV, "Cathode", pmtMother, false, id, true);
      new G4LogicalBorderSurface("PC" + std::to_string(id), gPV, cPV, pc);
      ++id;
    }
  }
  G4cout << "box: liquid " << 2 * X / cm << " x " << 2 * Y / cm << " x " << 2 * Z / cm << " cm (" << sLiqVol / cm3
         << " cm3), wall " << wallType << ", " << id << " PMTs, photocathode r = " << rPC / cm << " cm" << G4endl;
  return liqPV;
}
