// Config.hh -- one flat key=value configuration for the whole application.
//
// Every parameter of the geometry, the optics and the source is a key here, with its
// default in Defaults() below.  The command line overrides them (--set key=value), the
// full set is printed at start-up and stored in the output file, so a result can always
// be traced to the parameters that made it.  The map is filled on the master thread
// before the run starts and only read afterwards, so the workers may read it freely.
#pragma once

#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

class Config {
 public:
  static Config& I() {
    static Config c;
    return c;
  }
  void Set(const std::string& k, const std::string& v) {
    if (!fMap.count(k)) throw std::runtime_error("unknown config key: " + k);
    fMap[k] = v;
  }
  std::string S(const std::string& k) const {
    auto it = fMap.find(k);
    if (it == fMap.end()) throw std::runtime_error("missing config key: " + k);
    return it->second;
  }
  double D(const std::string& k) const { return std::stod(S(k)); }
  int Int(const std::string& k) const { return std::stoi(S(k)); }
  bool B(const std::string& k) const {
    auto s = S(k);
    return s == "1" || s == "true" || s == "yes";
  }
  std::string Dump() const {
    std::ostringstream o;
    for (auto& [k, v] : fMap) o << k << "=" << v << "\n";
    return o.str();
  }

 private:
  Config() { Defaults(); }
  void Defaults() {
    // ---------------- geometry -----------------------------------------------------
    fMap["geom"] = "ntof";            // ntof | box
    // n_TOF cell (MX17_Full_Geant SimConfig.hh, STEP "LS X17.step"), cm
    fMap["ntof_slab_u"] = "45.12";    // outer width
    fMap["ntof_slab_v"] = "45.06";    // outer length (neck at +v)
    fMap["ntof_slab_t"] = "2.12";     // outer thickness, unbulged
    fMap["ntof_wall"] = "0.26";       // CFRP wall
    fMap["ntof_funnel_len"] = "9.0";
    fMap["ntof_neck_len"] = "12.97";
    fMap["ntof_neck_r"] = "2.5";      // outer radius; bore = neck_r - wall
    fMap["ntof_pmt_insert"] = "0.5";  // PMT window depth into the neck, fraction
    fMap["ntof_fill_l"] = "6.5";      // fill volume; the excess over the flat interior bulges the faces
    fMap["ntof_bulge_cm"] = "-1";     // dome height per face; <0 = solve from ntof_fill_l
    fMap["air_ml"] = "0";             // air bubble volume (at the top, see gravity)
    fMap["gravity"] = "-x";           // direction of gravity in the cell frame: A/D -x, B/C -y
    // generic box / bar (design scan), cm.  x = long axis (PMT ends), y = width, z = depth
    fMap["box_x"] = "55";
    fMap["box_y"] = "18";
    fMap["box_z"] = "8";
    fMap["wall"] = "acrylic";         // acrylic | metal | white
    fMap["acr_t"] = "1.0";            // acrylic wall thickness, cm
    fMap["acr_finish"] = "polished";  // polished | ground (outer acrylic surface)
    fMap["acr_sigma_alpha"] = "0.02"; // rad, for ground
    fMap["acr_att_m"] = "3.0";        // acrylic absorption length at 430 nm, m
    fMap["gap_t"] = "0.05";           // air gap between acrylic and wrap, cm
    fMap["wrap"] = "diffuse";         // diffuse (Tyvek-like) | specular (ESR-like) | black
    fMap["wrap_R"] = "0.95";
    fMap["pmt_ends"] = "2";           // 1: PMT(s) at +x only, 2: both ends
    fMap["pmt_per_end"] = "1";        // PMTs per end face, spread along y
    // ---------------- reflector in contact with the liquid ------------------------------
    // metal: Al with a complex refractive index (angle- and polarisation-dependent Fresnel
    // reflectance).  metal_R0 < 0 keeps clean Al (R0 ~ 0.89 at 430 nm in LAB); otherwise
    // the extinction coefficient is scaled so that the normal-incidence R in LAB at 430 nm
    // equals metal_R0 (a tarnished, oxidised or wrinkled foil).
    fMap["metal_R0"] = "-1";
    // n_TOF cell: what the liquid touches.  metal = Al (above); specular | lambert = a
    // generic reflector of reflectivity liner_R (e.g. a dark CFRP/epoxy surface, R ~ 0.05)
    fMap["ntof_liner"] = "metal";
    fMap["liner_R"] = "0.05";
    fMap["metal_finish"] = "polished";  // polished | ground
    fMap["metal_sigma_alpha"] = "0.1";  // rad, facet slope spread for ground
    // white: a Lambertian reflector in contact with the liquid (PTFE, TiO2 paint)
    fMap["white_R"] = "0.93";
    // ---------------- liquid ------------------------------------------------------------
    fMap["ly"] = "10000";             // photons / MeV (LAB + 2.5 g/L PPO + bis-MSB, JUNO ~1e4)
    fMap["birks_mm_per_mev"] = "0.0756";  // JUNO kB = 6.5e-3 g/cm2/MeV / 0.86 g/cm3
    fMap["liq_att_m"] = "15";         // absorption length at 430 nm, m (JUNO-grade > 20)
    fMap["liq_rayleigh_m"] = "30";    // Rayleigh scattering length at 430 nm, m
    fMap["liq_n"] = "1.49";           // refractive index at 430 nm
    fMap["wls"] = "1";                // bis-MSB absorption / re-emission of the UV part
    fMap["tau1"] = "4.4";             // ns, fast component (Daya Bay / JUNO LS values)
    fMap["tau2"] = "35";
    fMap["tau3"] = "270";
    fMap["f1"] = "0.80";              // yield fractions
    fMap["f2"] = "0.17";
    fMap["f3"] = "0.03";
    fMap["rise"] = "0.7";             // ns
    fMap["cerenkov"] = "1";
    // ---------------- PMT ------------------------------------------------------------------
    fMap["pmt_r_glass"] = "2.2";      // window radius, cm (n_TOF: fits the 44.8 mm bore)
    fMap["pmt_r_pc"] = "1.7";         // photocathode radius, cm (1.5" tube ~34 mm)
    fMap["pmt_glass_t"] = "0.2";      // window thickness, cm
    fMap["qe_scale"] = "1.0";         // multiplies the typical bialkali QE curve (peak 0.27)
    fMap["pmt_ce"] = "0.90";          // photoelectron collection efficiency
    // ---------------- source ----------------------------------------------------------------
    // muon | gamma | electron | photon
    fMap["src"] = "muon";
    fMap["src_E_MeV"] = "3000";
    fMap["src_x"] = "0";              // cm, cell/bar frame
    fMap["src_y"] = "0";
    fMap["src_z"] = "0";              // photon/gamma/electron point; muon start plane is below
    fMap["src_random_face"] = "0";    // 1: muon (x,y) uniform in [xmin,xmax] x [ymin,ymax]
    fMap["src_xmin"] = "-22";
    fMap["src_xmax"] = "22";
    fMap["src_ymin"] = "-22";
    fMap["src_ymax"] = "22";
    fMap["src_cosmin"] = "1.0";       // muon direction: cos(theta) to the face normal uniform in [cosmin, 1]
    fMap["src_nph"] = "1000";         // photon mode: photons per event
    fMap["src_uniform"] = "0";        // photon mode: random point inside the liquid each event
    fMap["src_iso"] = "1";            // gamma/electron: isotropic (else along +z)
    // ---------------- output -----------------------------------------------------------------
    fMap["max_times"] = "3000";
    fMap["out_file"] = "lsopt.root";  // set by --out       // pe times stored per event (the count is always complete)
  }
  std::map<std::string, std::string> fMap;
};
