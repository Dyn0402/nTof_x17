import re
def res(f,how):
    s=open(f).read(); i=[0]
    def r(m): i[0]+=1; return how(m.group(1),m.group(2))
    s=re.sub(r'<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> [0-9a-f]+\n',r,s,flags=re.S); open(f,'w').write(s); print(f,i)
res('src/SteppingAction.cc',lambda a,b:a+b)
res('src/X17PrimaryGenerator.cc',lambda a,b:a)
res('src/DetectorConstruction.cc',lambda a,b:b.split('    auto* he3LV')[0]+a[a.index('    G4Material*'):])
f='src/X17PrimaryGenerator.cc'; s=open(f).read()
o='''    const double ph = CLHEP::twopi * G4UniformRand(), cp = std::cos(ph), sp = std::sin(ph);
    // hall (x, y, h) -> unrotated'''
assert o in s
i=s.index(o); j=s.index('    const double t0 = r.t - c.flashPSH0_cm',i)
new='''    // --flash-ps-turn: hall x = FLUKA x, hall y = FLUKA z (hall_g4 frame, a mirror image of the real hall): the proper map is
    // chamber x = -(X s + Z c), z = X c - Z s (ear2_beam.beam.to_chamber). Mode 0: random azimuth (old); 1: fixed for all records;
    // 2: fixed for in-beam records (ib = 1), random for the outside field. The pipe axis stands at (flashPSAxisX, flashPSAxisZ).
    const double ph = CLHEP::twopi * G4UniformRand(), cp = std::cos(ph), sp = std::sin(ph);
    double X0 = r.x * 10.0, Z0 = -r.y * 10.0, dX = r.ux, dZ = -r.uy; const double Y0 = (r.h - c.flashPSH0_cm) * 10.0, dY = r.uz;
    if (c.flashPSTurn_deg >= 0. && (c.flashPSMode == 1 || r.ib == 1)) {
        const double a = c.flashPSTurn_deg * CLHEP::deg, s = std::sin(a), k = std::cos(a), XF = r.x * 10., ZF = r.y * 10.;
        X0 = -(XF * s + ZF * k); Z0 = XF * k - ZF * s; dX = -(r.ux * s + r.uy * k); dZ = r.ux * k - r.uy * s;
    } else {
        const double x1 = cp * X0 - sp * Z0, z1 = sp * X0 + cp * Z0, a1 = cp * dX - sp * dZ, b1 = sp * dX + cp * dZ; X0 = x1; Z0 = z1; dX = a1; dZ = b1;
    }
    const G4ThreeVector pos((X0 + c.flashPSAxisX) * mm, Y0 * mm, (Z0 + c.flashPSAxisZ) * mm);
    const G4ThreeVector dir = G4ThreeVector(dX, dY, dZ).unit();
'''
s=s[:i]+new+s[j:]; open(f,'w').write(s)
f='include/SimConfig.hh'; s=open(f).read(); o='    std::string flashPSFile;\n'; assert o in s
s=s.replace(o,o+'    double      flashPSTurn_deg = -1., flashPSAxisX = 0., flashPSAxisZ = 0.; int flashPSMode = 2;   // --flash-ps-turn, --flash-ps-axis, --flash-ps-mode\n'); open(f,'w').write(s)
f='mx17_full_sim.cc'; s=open(f).read(); o='        else if (a == "--flash-ps-h0"'; assert s.count(o)==1
s=s.replace(o,'''        else if (a == "--flash-ps-nokill") { config.flashPSHalfY_mm = 1e5; config.flashPSRmax_mm = 1e5; }
        else if (a == "--flash-ps-turn" && i+1<argc) config.flashPSTurn_deg = std::stod(argv[++i]);
        else if (a == "--flash-ps-mode" && i+1<argc) config.flashPSMode = std::stoi(argv[++i]);
        else if (a == "--flash-ps-axis" && i+2<argc) { config.flashPSAxisX = std::stod(argv[++i]); config.flashPSAxisZ = std::stod(argv[++i]); }
'''+o); open(f,'w').write(s)
