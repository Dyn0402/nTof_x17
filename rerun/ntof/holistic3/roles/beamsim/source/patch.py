s=open('hall_g4.cc').read()
def R(a,b,n=1):
    global s
    assert s.count(a)>=1,a; s=s.replace(a,b) if n==0 else s.replace(a,b,n)
R('struct SrcRec { float x, y, z, ux, uy, uz, E, t, w, rdisk; int32_t type, idx; };','struct SrcRec { float x, y, z, ux, uy, uz, E, t, w; int32_t pdg, cls, idx; };')
R('s.type == 1 ?','s.pdg == 22 ?')
R('gEv.srcType = s.type;','gEv.srcType = s.cls;'); R('gEv.rdisk = s.rdisk;','gEv.rdisk = std::hypot(s.x+s.ux/s.uz*13.27, s.y+s.uy/s.uz*13.27);')
# source file: .npy with a header -> skip it
R('FILE* f = fopen(C.source.c_str(), "rb");','FILE* f = fopen(C.source.c_str(), "rb"); long off=0; if (f && C.source.size()>4 && C.source.substr(C.source.size()-4)==".npy") { unsigned char h[10]; if(fread(h,1,10,f)!=10) return; off=10+h[8]+256*h[9]; }')
R('long ntot = nb / (long)sizeof(SrcRec);','long ntot = (nb-off) / (long)sizeof(SrcRec);')
R('fseek(f, C.first * (long)sizeof(SrcRec), SEEK_SET);','fseek(f, off + C.first * (long)sizeof(SrcRec), SEEK_SET);')
# full time and energy range
R('double ekillN = 1e-3;','double ekillN = 0;'); R('double tkill = 101000.;','double tkill = 1.2e8;')
# S2 plane: replace the scoring by one plane; tracks end there
a=s.index('    // station entry\n'); b=s.index("    // primary's first interaction (after the scoring above")
s=s[:a]+'''    // S2: first upward crossing of the plane, then kill
    const G4ThreeVector& pa = a->GetPosition(); const G4ThreeVector& pb = b->GetPosition();
    double za = pa.z() / cm, zb = pb.z() / cm;
    if (za < C.plane && zb >= C.plane) {
      double f = (C.plane - za) / (zb - za); G4ThreeVector pc = pa + f * (pb - pa);
      if (std::hypot(pc.x(), pc.y()) < 450. * cm) {
        Rec r{}; r.kind = 3; double E = a->GetKineticEnergy() + f * (b->GetKineticEnergy() - a->GetKineticEnergy());
        fill(r, tr, pc, (pb - pa).unit(), E, a->GetGlobalTime() + f * (b->GetGlobalTime() - a->GetGlobalTime())); write(r);
      }
      tr->SetTrackStatus(fStopAndKill); return;
    }
'''+s[b:]
R('  double zkill = 1e9;','  double plane = 1847.;\n  double zkill = 1e9;')
R('else if (a == "--zkill")','else if (a == "--plane") C.plane = std::stod(nx());\n    else if (a == "--zkill")')
# bound hydrogen in the polyethylenes
R('mix("POLYBOR", 1.0, {{el("H"), .1351}','mix("POLYBOR", 1.0, {{tsH(), .1351}'); R('mix("LIPOLY", 1.06, {{el("H"), .132142}','mix("LIPOLY", 1.06, {{tsH(), .132142}')
R('static G4Material* M(const std::string& n) {','static G4Element* tsH() { static G4Element* e = nullptr; if (!e) { e = new G4Element("TS_H_of_Polyethylene", "H_POLYETHYLENE", 1., 1.0079 * g / mole); } return e; }\nstatic G4Material* M(const std::string& n) {')
R('#include "G4GeometryManager.hh"','#include "G4GeometryManager.hh"\n#include "G4ThermalNeutrons.hh"')
R('  pl->SetDefaultCutValue(1 * mm);','  pl->SetDefaultCutValue(1 * mm);\n  pl->RegisterPhysics(new G4ThermalNeutrons(0));')
open('hall_s2.cc','w').write(s)
c=open('CMakeLists.txt').read().replace('hall_g4 hall_g4.cc','hall_s2 hall_s2.cc').replace('target_link_libraries(hall_g4','target_link_libraries(hall_s2'); open('CMakeLists.txt','w').write(c)
