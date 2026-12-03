// heed_muon.cc -- primary ionisation of a cosmic muon in Ar/iC4H10 90/10 (n_TOF gas) with Garfield's Heed.
// Adapted from MX17_Geant/response/validation/heed_vs_g4/heed_mip.cc (A. Kallitsopoulou / D. Neff).
//
//   heed_muon <gap_mm> <theta_deg> <n_events> <out> <p_GeV> [P_mbar 960] [T_K 295] [seed 1]
//
// Bare gas slab 0 < z < gap (x, y within +-10 cm), mu- with momentum p, delta electrons transported inside the slab.
// Writes <out>.txt: n_clusters n_electrons E_dep[eV] per event.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "Garfield/ComponentConstant.hh"
#include "Garfield/MediumMagboltz.hh"
#include "Garfield/Random.hh"
#include "Garfield/RandomEngineRoot.hh"
#include "Garfield/Sensor.hh"
#include "Garfield/TrackHeed.hh"

using namespace Garfield;

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "usage: heed_muon <gap_mm> <theta_deg> <n> <out> <p_GeV> [P_mbar] [T_K] [seed]\n";
    return 1;
  }
  const double gap = std::atof(argv[1]) * 0.1;
  const double theta = std::atof(argv[2]) * M_PI / 180.;
  const int n = std::atoi(argv[3]);
  const std::string out = argv[4];
  const double p = std::atof(argv[5]) * 1.e9;
  const double pmbar = argc > 6 ? std::atof(argv[6]) : 960.;
  const double tk = argc > 7 ? std::atof(argv[7]) : 295.;
  const unsigned seed = argc > 8 ? std::atoi(argv[8]) : 1;
  Random::SetEngine(RandomEngineRoot(seed));
  MediumMagboltz gas;
  gas.SetComposition("ar", 90., "ic4h10", 10.);
  gas.SetTemperature(tk);
  gas.SetPressure(pmbar * 0.750062);  // Torr
  ComponentConstant cmp;
  cmp.SetElectricField(0., 0., 233.);
  cmp.SetArea(-10., -10., 0., 10., 10., gap);
  cmp.SetMedium(&gas);
  Sensor sensor;
  sensor.AddComponent(&cmp);
  sensor.SetArea(-10., -10., 0., 10., 10., gap);
  TrackHeed track(&sensor);
  track.SetParticle("mu-");
  track.SetMomentum(p);
  track.EnableDeltaElectronTransport();
  std::ofstream f(out + ".txt");
  f << "# heed_muon ArIso9010 gap_mm=" << gap * 10 << " theta_deg=" << theta * 180. / M_PI << " p_GeV=" << p / 1e9
    << " P_mbar=" << pmbar << " T_K=" << tk << "\n# n_clusters n_electrons E_dep_eV\n";
  double sumN = 0.;
  for (int i = 0; i < n; ++i) {
    track.NewTrack(0., 0., 0., 0., std::sin(theta), 0., std::cos(theta));
    int ncl = 0;
    long ne = 0;
    double edep = 0.;
    for (const auto& cl : track.GetClusters()) {
      ++ncl;
      ne += cl.electrons.size();
      edep += cl.energy;
    }
    f << ncl << " " << ne << " " << edep << "\n";
    sumN += ne;
  }
  std::printf("HEED p=%.2f GeV gap=%.2f mm theta=%.0f n=%d mean_ne=%.2f\n", p / 1e9, gap * 10, theta * 180. / M_PI, n,
              sumN / n);
  return 0;
}
