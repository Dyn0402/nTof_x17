// Optics.hh -- materials with their optical properties, and the optical surfaces.
//
// Sources of the tables are given in Optics.cc next to each one.  Every number that is a
// free parameter of the study (light yield, attenuation, reflectivities, QE scale) comes
// from Config, so a scan never needs a recompile.
#pragma once

class G4Material;
class G4OpticalSurface;

namespace Optics {
G4Material* Liquid();     // LAB + PPO + bis-MSB
G4Material* Air();
G4Material* Glass();      // borosilicate PMT window
G4Material* Acrylic();
G4Material* Opaque();     // vacuum-density, no RINDEX: kills any photon that enters it
G4Material* Cathode();    // no RINDEX; the photocathode surface does the detection

G4OpticalSurface* MetalLiner(); // Al in contact with the liquid (n_TOF liner)
G4OpticalSurface* WhiteLiner(); // Lambertian reflector in contact with the liquid
G4OpticalSurface* GenericLiner(const char* type, double R);  // specular | lambert
G4OpticalSurface* Wrap();       // reflector outside an air gap (Tyvek / ESR / black)
G4OpticalSurface* AcrylicAir(); // outer acrylic surface (polished or ground)
G4OpticalSurface* Photocathode();
G4OpticalSurface* Absorber();

double MetalR0At430();          // normal-incidence R of the liner in LAB at 430 nm (as built)
}  // namespace Optics
