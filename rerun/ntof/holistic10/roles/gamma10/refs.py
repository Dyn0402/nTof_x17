"""refs: measured capture-photon spectra of natural elements from three sources: CapGam/ENSDF (natural(), sigma x abundance), IAEA/EGAF adopted lines (TECDOC table 7.3, partial cross sections per natural atom), ENDF/B-VIII.0. Compared per capture and per band."""
import sys,re; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/xs/cap'); from spectra import *; import pandas as pd
def num(s):
    m=re.match(r'([\d.]+)(?:\([\d.]+\))?(?:E([-+]?\d+))?',s); return float(m[1])*10**int(m[2] or 0)
L=open('dl/t.txt').read().split('\n')[4753:15444]; P={}; pat=re.compile(r'(?:^|\s)([A-Z][a-z]?)\s+(\d+\.?\d*(?:\(\d+\))?)(d?)\s+(\d[\d.]*(?:\([\d.]+\))?(?:E[-+]?\d+)?)\s+(\d[\d.]*(?:\([\d.]+\))?(?:E[-+]?\d+)?)')
for l in L:
    for m in pat.finditer(l):
        if m[3]: continue
        P.setdefault(m[1],{})[round(num(m[2]),2)]=num(m[4])
DEC={'Al':[1778.92],'Mn':[846.754,1810.72,2113.05],'Na':[1368.66,2754.13],'Cl':[1642.71,2167.4],'Cu':[1039.2],'V':[1434.1]}
def egaf(z):
    d=P.get(SY[z]); 
    if not d: return None
    e=np.array(sorted(d)); s=np.array([d[k] for k in e]); k=np.array([min([abs(x-q) for q in DEC.get(SY[z],[1e9])])>.3 for x in e]); sig=sum(a/100*c for _,a,c,_ in ISO[z]); return hist(e[k]/1e3,s[k]/sig),len(e)
if __name__=='__main__':
    R=[]
    for z in SY:
        c=natural(z,CG); e=egaf(z); n=natural(z,endf_iso); Q=c[3]; b=lambda h,x,y:(h*mid)[(mid>x)&(mid<y)].sum()
        for nm,h in(('CapGam',c[0]),('EGAF',e and e[0]),('ENDF',n and n[0]),('G4 11.2.1',g4(H+'spectra_g4/o112',z)[0]),('G4 11.4.3',g4(H+'spectra_g4/o114',z)[0])):
            if h is not None: R.append(dict(el=SY[z],src=nm,mult=h.sum(),sumQ=(h*mid).sum()/Q,**{f'E{x}-{y}':b(h,x,y) for x,y in((0,1),(1,3),(3,5),(5,8),(8,12),(3,12))}))
    R=pd.DataFrame(R).round(3); R.to_csv('refs.csv',index=False); print(R.to_string(index=False))
