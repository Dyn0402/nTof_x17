"""sigma_np.py -- 12C(n,p)12B cross section [mb] against neutron energy [MeV], read from the vector graphics of Fig. 11 of Zugec et al., EPJ A 52 (2016) 101 (arXiv:1604.05749):
TALYS-1.6 tuned to the n_TOF integral measurement (default) and TENDL-2009 (alternative shape).  Input: page 12 as svg (pdftocairo -svg -f 12 -l 12).  Output sigma_np.csv, sigma_np_tendl.csv."""
import re,sys,numpy as np
s=open(sys.argv[1]).read(); num=lambda d:np.array(re.findall(r'(-?[\d.]+) (-?[\d.]+)',d),float)
P=[(m.group(0),num(m.group(1))) for m in re.finditer(r'<path [^>]*? d="([^"]*)"[^>]*>',s) if '302.457139, 734.83823' in m.group(0)]
c=[q for t,q in P if len(q)>40]; ticks=[q for t,q in P if len(q)==2]
hor=[q for q in ticks if abs(q[0,1]-q[1,1])<1e-6 and abs(q[:,0].min()-ticks[0][0,0])<1e3]; ver=[q for q in ticks if abs(q[0,0]-q[1,0])<1e-6]
L=sorted({(round(q[0,1],2),round(abs(q[0,0]-q[1,0]),1),round(q[:,0].min(),1)) for q in hor}); V=sorted({(round(q[0,0],2),round(abs(q[0,1]-q[1,1]),1),round(q[:,1].min(),1)) for q in ver})
if len(sys.argv)>2: print(L,V,[ (len(q),q[0],q[-1]) for q in c]); sys.exit()
x0=min(v[0] for v in V if v[1]>8); x1=max(v[0] for v in V if v[1]>8); xm=min(l[2] for l in L)
long=[l for l in L if abs(l[2]-xm)<.5 and l[1]>=max(k[1] for k in L if abs(k[2]-xm)<.5 and k[1]<30)-1]; y=[l[0] for l in long]; print('E axis',x0,x1,'decade ticks',y)
y2,y0=np.median(np.diff(y)),y[0]
for q,n in ((max(c,key=lambda q:q[-1,1]),'sigma_np.csv'),(min(c,key=lambda q:q[-1,1]),'sigma_np_tendl.csv')):
    E=(q[:,0]-x0)/(x1-x0)*200; S=10**(-2+(q[:,1]-y0)/y2); k=S>.0101; np.savetxt(n,np.c_[E[k],S[k]],fmt='%.4g',delimiter=',',header='E_MeV,sigma_mb',comments=''); print(n,len(E),'max %.1f mb at %.1f MeV'%(S.max(),E[S.argmax()]),'at 14, 16, 30, 50, 100 MeV',np.interp([14,16,30,50,100],E,S).round(2),'int sigma dE/E 13.6-200',np.trapezoid(S/E,E).round(1),'mb (paper, TALYS: 35.7)')
