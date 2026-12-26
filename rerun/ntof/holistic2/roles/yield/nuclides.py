"""nuclides.py -- expected atoms per nominal pulse of 8Li, 16N, ... in the capsule CFRP (and 12B from its oxygen), from ENDF/B-VIII.0 residual yields, fold x posed column. -> nuclides.csv"""
from fold import *
C=2.750064317956512e-05; O=C*(.0826/15.999)/(.8968/12.011); rows=[]     # atoms per mb seen by the beam
def add(name,g,s,n,src): y=np.interp(E,g,s,left=0,right=0); fo=(F*y*D).sum(); rows.append(dict(nuclide=name,source=src,I_mb=(y*D).sum(),fold=fo,atoms_per_pulse=fo*n,peak_mb=s.max()))
def res(f,za,mt103=None,cut=20):
    t=T(f); g=np.geomspace(5,150,4000); s=0*g
    try: E5,s5=t.xs(5); pr=t.products(5)
    except KeyError: pr=[]
    for z,x,y in pr:
        if z==za: s=s+np.interp(g,x,y,left=0)*np.interp(g,E5,s5,left=0)*(g>=cut)
    if mt103: a,b=t.xs(mt103); s=s+np.interp(g,a,b,left=0)*(g<cut)
    return g,s
add('8Li',*res('xs/006_C_012.endf',3008),C,'12C, ENDF/B-VIII.0 MT5'); add('16N',*res('xs/008_O_016.endf',7016,103),O,'16O, ENDF/B-VIII.0 MT103+MT5'); add('12B',*res('xs/008_O_016.endf',5012),O,'16O, ENDF/B-VIII.0 MT5')
rows.append(dict(nuclide='12B',source='12C, all shapes scaled to n_TOF EAR1',fold=2.283e7,atoms_per_pulse=2.283e7*C))
R=pd.DataFrame(rows); R.to_csv('nuclides.csv',index=False); print(R.to_string())
