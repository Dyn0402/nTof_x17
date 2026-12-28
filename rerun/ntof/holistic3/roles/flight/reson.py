"""reson.py -- capture integral (b) of each resonance and expected contrast: isotopic composition x integral sigma dE/E, thin sample"""
import numpy as np,rf
M={'Ag':[('47_107_Silver',.518),('47_109_Silver',.482)],'Sb':[('51_121_Antimony',.572),('51_123_Antimony',.428)],'Br':[('35_79_Bromine',.507),('35_81_Bromine',.493)],'Mn':[('25_55_Manganese',1)],'Au':[('79_197_Gold',1)],'Cu':[('29_63_Copper',.692),('29_65_Copper',.308)],'Al':[('13_27_Aluminum',1)],'In':[('49_115_Indium',.957)],'W':[('74_182_Tungsten',.265),('74_183_Tungsten',.143),('74_186_Tungsten',.284)],'Fe':[('26_56_Iron',.917)],'Cl':[('17_35_Chlorine',.758)]}
E=np.geomspace(1,1e4,400001);u=np.log(E);v=rf.vel(E)
for m,l in M.items():
    s=sum(a*np.interp(E,*rf.xs('Capture',n)) for n,a in l); I=np.cumsum(s)*(u[1]-u[0]); out=[]
    b=np.geomspace(1,1e4,201)          # 4.6 % energy bins = 2.3 % in time
    J=np.interp(b,E,I);h=np.diff(J)
    for i in range(1,199):
        if h[i]>h[i-1] and h[i]>=h[i+1] and h[i]>.03*h.max() : bb=(b[i]*b[i+1])**.5; w=h[max(i-1,0):i+2].sum(); out.append(f'{bb:.4g} eV {19.4/rf.vel(bb):.0f} us {w:.3g} b')
    print(m,'|',' ; '.join(out[:9]))
