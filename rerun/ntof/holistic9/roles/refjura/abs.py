# absolute rates of run_149 against geometry x flux: x-slope test, east minus west; two flux formulas
from fit import *; import sys; sys.path.insert(0,'../jura')
m=pd.read_parquet('lines.parquet'); m=m[(m.run=='run_149')]; H=21.8*3600*259/260
g=np.arange(-245,246,7.); X,Y=np.meshgrid(g,g,indexing='ij'); G=np.zeros((2,)+SX.shape); act=lambda x,y,xc:(np.abs(x-xc)<199.3)&(np.abs(y)<181)
def tr(x0,y0,a,b,s): xw,yw=x0+s*332*a,y0+s*332*b; xp,yp=x0+s*424*a,y0+s*424*b; c=(-118.07,85.37) if s>0 else (119.02,-84.42); return (np.abs(xw*s+25)<200)&(np.abs(yw)<250)&(np.abs(yp)<150)&((np.abs(xp-c[0])<100)|(np.abs(xp-c[1])<100))
for s in(0,1):
    for i in range(SX.shape[0]):
        for j in range(0,SX.shape[1],4):
            a=SX[i,0]; b=(SY[0,j]+.0075)*(1-2*s); ok=act(X+D/2*a,Y+D/2*b,-16.35)&act(X-D/2*a,Y-D/2*b,17.3)&(tr(X,Y,a,b,1)|tr(X,Y,a,b,-1)); G[s,i,j:j+4]=ok.sum()*49e-6/(1+a*a+b*b)**2
N=soil(); J=np.load('../jura/fluxes.npz'); e0=J['e']
def lj(az,el): return J['F'][np.floor(az).astype(int)%360,np.clip(np.searchsorted(e0,el)-1,0,len(e0)-1)]
Fm=smear(flux(sky['X']+N)); P={}
for nm,f in(('mine',lambda a,e:look(Fm,a,e)),('jura flux',lj)):
    P[nm]=[f((np.degrees(np.arctan2(1-2*s,SX*(1-2*s)))+1.1)%360,ELV)*G[s]*d1*d2*H for s in(0,1)]
fl=G[0]*d1*d2*H; b=[0,2.5,5,7.5,10,12.5,15,17.5,20,22.5,25]; E,W=m[m.sy>0],m[m.sy<0]
for nm,p in P.items():
    print(nm)
    for lo,hi in zip(b[:-1],b[1:]):
        z=(ELV>=lo)&(ELV<hi); e_,w_=((q.el>=lo)&(q.el<hi)).sum() if False else 0,0
        ne=((E.el>=lo)&(E.el<hi)).sum(); nw=((W.el>=lo)&(W.el<hi)).sum(); pe,pw=p[0][z].sum(),p[1][z].sum(); print('  %4.1f-%4.1f seen E %d W %d calc E %.0f W %.0f  E-W seen %d calc %.0f ratio %.2f | all/calc %.2f | floor per unit %.0f'%(lo,hi,ne,nw,pe,pw,ne-nw,pe-pw,(ne-nw)/(pe-pw) if abs(pe-pw)>20 else np.nan,(ne+nw)/(pe+pw),fl[z].sum()))
    z=ELV<7.5; ne,nw=(E.el<7.5).sum(),(W.el<7.5).sum(); c=p[0][z].sum()-p[1][z].sum(); print('  <7.5: E-W seen %d calc %.0f: %.2f +- %.2f'%(ne-nw,c,(ne-nw)/c,np.sqrt(ne+nw)/c))
    for lo,hi in((0,.05),(.05,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.5)):
        z=(np.abs(SX)>=lo)&(np.abs(SX)<hi)&(SY>.2)&(SY<.45); n=((m.sx.abs()>=lo)&(m.sx.abs()<hi)&m.sy.abs().between(.2,.45)).sum(); c=(p[0]+p[1])[z].sum(); print('  |sx| %.2f-%.2f at |sy| .2-.45: %.3f +- %.3f'%(lo,hi,n/c,n**.5/c))
