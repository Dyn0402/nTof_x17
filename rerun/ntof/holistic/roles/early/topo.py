"""topo.py -- own-arm pairs at matched plastic energy (>= EP MeV on the hydrogen-step scale) and wall >= production edge: per target and arm, 2-20 ms, side-band subtracted: rate, plastic spectrum, wall tail, two groups, group x bar, dt, height ln(top/bottom) -> topo.csv, topo_spec.npz"""
from times import *; from lib import *
WT=np.array([29.,37.,40.,40.]); WT16=dict(A=61,B=95,C=92,D=95); EP=float(os.environ.get('EP',3.6)); ARM='ABCD'; TB=np.array([.25,.35,.5,.7,1,1.4,2,2.8,4,5.6,8,11.2,16,20.])
X={c:load(r) for c,r in G.items() if any(os.path.exists(f'{D}d/e_{x}.npz') for x in r)}; g=gains(X,X['3He prod'],list(MV),MV); rows=[]; S={}; XT={}
def trig(P,c,a,shift):
    q=P[P['arm']==a]; e=np.where(q['bar']==1,q['p']/(MV[f'PSS{ARM[a]}1']*g[c,f'PSS{ARM[a]}1'][1]),q['p']/(MV[f'PSS{ARM[a]}2']*g[c,f'PSS{ARM[a]}2'][1])); w=q['w1']+q['w2']; k=(w>=WT[a])&(e>=EP); q=q[k]; e=e[k]; w=w[k]
    L=q['dt'][(q['t']>2)]; h,b=np.histogram(L,np.arange(-100,101,2)); c0=b[h.argmax()]+1; c0=np.median(L[np.abs(L-c0)<8]); s=np.abs(q['dt']-c0-shift)<12; q=q[s]; e=e[s]; w=w[s]
    o=np.lexsort((-w,np.round(q['t']*5e3),q['bunch'])); q=q[o]; e=e[o]; w=w[o]; key=q['bunch']*1e6+q['t']; nw=np.r_[True,np.diff(key)>2e-4] if len(q) else np.zeros(0,bool); grp=np.cumsum(nw)-1; mult=np.zeros(nw.sum(),int)
    if len(q): 
        for gg in range(4): m=np.zeros(nw.sum(),bool); m[grp[q['grp']==gg]]=True; mult+=m
    return q[nw],e[nw],w[nw],mult,c0
for c,(P,H,Q,TE,AE) in X.items():
    for a in range(4):
        if g[c,f'PSS{ARM[a]}1'][1]>1.3 or g[c,f'PSS{ARM[a]}2'][1]>1.3: continue
        q,e,w,m,c0=trig(P,c,a,0); zq,ze,zw,zm,_=trig(P,c,a,60); zq2,ze2,zw2,zm2,_=trig(P,c,a,-60); k=(q['t']>=2)&(q['t']<20); z=(zq['t']>=2)&(zq['t']<20); n=k.sum(); B=z.sum()
        fr=lambda f1,f0:(f1.sum()-f0.sum())/(n-B); er=lambda f1,f0:np.sqrt(f1.sum()+f0.sum()+1)/(n-B)
        cr=lambda q:((q['grp']==0)&(q['bar']==2))|((q['grp']==3)&(q['bar']==1)); w16=WT16[ARM[a]]
        lr=np.log(q['w1']/q['w2']); r=dict(cfg=c,arm=ARM[a],Q=Q.sum(),n=n,acc=B/n,rate=(n-B)/Q.sum(),e_rate=(n+B)**.5/Q.sum(),wtail=fr(w[k]>w16,zw[z]>w16),e_wtail=er(w[k]>w16,zw[z]>w16),two=fr(m[k]>=2,zm[z]>=2),e_two=er(m[k]>=2,zm[z]>=2),cross=fr(cr(q[k]),cr(zq[z])),e_cross=er(cr(q[k]),cr(zq[z])),hardE=fr(e[k]>5.5,ze[z]>5.5),e_hardE=er(e[k]>5.5,ze[z]>5.5),dt0=np.median(q['dt'][k]),e_dt=1.25*np.std(q['dt'][k])/n**.5)
        for gg in range(4): x=lr[k&(q['grp']==gg)]; r[f'lr{gg}']=np.median(x); r[f'elr{gg}']=1.25*np.std(x)/len(x)**.5; r[f'iq{gg}']=np.subtract(*np.percentile(x,[75,25]))
        for gg in range(4):
            for b in(1,2): r[f'c{gg}{b}']=(((q['grp']==gg)&(q['bar']==b))[k].sum()-((zq['grp']==gg)&(zq['bar']==b))[z].sum())/(n-B)
        rows.append(r); S[f'{c}|{ARM[a]}|T']=np.histogram(q['t'],TB)[0]; S[f'{c}|{ARM[a]}|TB']=np.histogram(zq['t'],TB)[0]*.5+np.histogram(zq2['t'],TB)[0]*.5; EE=np.arange(EP,9.1,.3); S[f'{c}|{ARM[a]}|E']=np.histogram(e[k],EE)[0]-np.histogram(ze[z],EE)[0]; S[f'{c}|{ARM[a]}|Q']=Q.sum()
R=pd.DataFrame(rows); R.to_csv(D+'topo.csv',index=False); np.savez(D+'topo_spec.npz',TB=TB,EE=EE,**S); pd.set_option('display.width',250)
if __name__=='__main__':
    print(R.sort_values(['arm','cfg'])[['arm','cfg','Q','n','acc','rate','e_rate','wtail','e_wtail','two','e_two','cross','e_cross','hardE','e_hardE','dt0','e_dt']].round(3).to_string()); print(R.sort_values(['arm','cfg'])[['arm','cfg']+[f'{x}{i}' for x in('lr','elr','iq') for i in range(4)]+[f'c{i}{b}' for i in range(4) for b in(1,2)]].round(2).to_string())
    print(TB)
    for a in ARM:
        for c in X:
            if f'{c}|{a}|T' in S: y=(S[f'{c}|{a}|T']-S[f'{c}|{a}|TB'])/S[f'{c}|{a}|Q']; print(a,f'{c:9s}',y.round(2))
