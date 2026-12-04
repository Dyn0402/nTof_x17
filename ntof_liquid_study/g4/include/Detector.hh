// Detector.hh -- the liquid cell geometries.
//
//  geom=ntof : the n_TOF cell as built (MX17_Full_Geant LS vessel, STEP "LS X17.step").
//              Cell frame: x = u (slab width), y = v (long axis, neck and PMT at +y),
//              z = w (depth, along the arm, away from the target).  The interior slab is
//              centred on the origin.  The liquid touches the Al liner everywhere; the PMT
//              window closes the neck and is wetted.  An optional air bubble sits at the
//              top (opposite to `gravity`).
//  geom=box  : a rectangular volume of liquid for the design scan.  x = long axis (PMT
//              ends), y = width, z = depth, centred on the origin.  wall=acrylic: clear
//              acrylic walls, an air gap and a wrap, PMTs coupled to the acrylic end walls;
//              wall=metal|white: the reflector is in contact with the liquid and the PMT
//              windows are wetted.
#pragma once

#include "G4VUserDetectorConstruction.hh"

class G4VSolid;
class G4LogicalVolume;

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override;
  // the wet liquid solid, placed with the identity transform (local = global)
  static const G4VSolid* LiquidSolid() { return sLiquid; }
  static double LiquidVolume() { return sLiqVol; }   // mm3
  static double AirVolume() { return sAirVol; }      // mm3
  static double BulgeHeight() { return sBulge; }     // mm, per face (ntof)
  static void Extent(double lo[3], double hi[3]);    // bounding box of the liquid, mm

 private:
  G4VPhysicalVolume* BuildNtof(G4LogicalVolume* world);
  G4VPhysicalVolume* BuildBox(G4LogicalVolume* world);
  static G4VSolid* sLiquid;
  static double sLiqVol, sAirVol, sBulge;
};
