"""candidate elements: capture resonance energies from the G4NDL files (own peak finder on the tabulated 0 K cross section)"""
import numpy as np,zlib,re,os
G='/home/dylan/Software/geant4/install/share/Geant4/data/G4NDL4.7.1/Capture/CrossSection/'
def rd(name):
    b=open(G+name+'.z','rb').read()
    try:s=zlib.decompress(b)
    except zlib.error:s=zlib.decompress(b[4:])
    w=s.split()
    for i in range(12):
        try:
            n=int(w[i]);a=np.array(w[i+1:i+1+2*n],float)
            if n>50 and len(a)==2*n and (np.diff(a[::2])>=0).all(): return a[::2],a[1::2]
        except ValueError: pass
def peaks(name,lo=1,hi=1000,top=12):
    E,s=rd(name); m=(E>lo)&(E<hi);E,s=E[m],s[m]; p=np.where((s[1:-1]>s[:-2])&(s[1:-1]>=s[2:]))[0]+1
    out=[]
    for i in p:
        q=(E>E[i]*.985)&(E<E[i]*1.015); out.append((E[i],np.trapezoid(s[q],np.log(E[q]))))
    out.sort(key=lambda x:-x[1]); return [(round(a,2),round(b,1)) for a,b in out[:top]]
if __name__=='__main__':
    for n in ('35_79_Bromine','35_81_Bromine'): print(n,sorted(peaks(n)))
