"""coin.py <run> [lo hi] -- coincidences of a hard plastic pulse (3-7 MeV, tag) with pulses in the other arms, from w_<run>.npz. Offsets per counter pair measured from the time difference; window +-15 ns (walls, plastics), accidentals 70-310 ns on both sides, same bunch.
-> coin_<run>_<win>.npz: for each tag arm/bar and partner kind: energy histogram signal and accidental"""
import sys,numpy as np,pandas as pd; from ntof_calorimetry import scint_cal as sc
B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/coinc10/run/'; PER={224570:'prod',224345:'none',224450:'pre',224457:'pre'}; BARS=[a+str(i) for a in 'ABCD' for i in(1,2)]; WIN=float(__import__('os').environ.get('WIN','9')); EB=np.r_[.3,.5,.8,1.,1.75,2.5,3.,5.,7.,12.]; WB=np.r_[.15,.3,.5,.8,1.2,2.,3.,6.]; OPP={0:2,1:3,2:0,3:1}   # index of ABCD
def load(r):
    """plastics: key, t[ms], E per bar; walls: groups with both ends within 30 ns, key = mean, E"""
    z=np.load(B+f'w_{r}.npz'); P=z['P']; b=z['bunches']; P=P[np.isin(P['bunch'],b[:,0])]; pl={}; wa={}; li={}
    for a in range(4):
        for d in(1,2):
            q=P[(P['fam']==0)&(P['arm']==a)&(P['det']==d)]; k=q['bunch']*1e9+q['tof']; o=np.argsort(k); q=q[o]; pl[a*2+d-1]=(k[o],q['t']/1e6,sc.plastic_MeV(q['mV'],'ABCD'[a]+str(d),period=PER[r])[0])
        for g in range(4):
            u=P[(P['fam']==1)&(P['arm']==a)&(P['det']==2*g+1)]; v=P[(P['fam']==1)&(P['arm']==a)&(P['det']==2*g+2)]
            if len(u)<10 or len(v)<10: continue
            ku=u['bunch']*1e9+u['tof']; o=np.argsort(ku); ku=ku[o]; mu=u['mV'][o]; kv=v['bunch']*1e9+v['tof']; o=np.argsort(kv); kv=kv[o]; mv=v['mV'][o]; j=np.clip(np.searchsorted(kv,ku),1,len(kv)-1); j=np.where(np.abs(kv[j]-ku)<np.abs(kv[j-1]-ku),j,j-1); ok=np.abs(kv[j]-ku)<30; K=.5*(ku+kv[j])[ok]; E=sc.wall_MeV((mu+mv[j])[ok],'ABCD'[a]+str(g+1))[0]; o=np.argsort(K); wa[a*4+g]=(K[o],(K[o]%1e9)/1e6,E[o])
        q=P[(P['fam']==2)&(P['arm']==a)]; k=q['bunch']*1e9+q['tof']; o=np.argsort(k); li[a]=(k[o],q['t'][o]/1e6,q['mV'][o])
    return pl,wa,li,b[:,1].sum()/7e12
def near(K,q,lo,hi):
    """all pairs (i in q, j in K) with lo < K-q < hi"""
    a=np.searchsorted(K,q+lo); b=np.searchsorted(K,q+hi); n=b-a; i=np.repeat(np.arange(len(q)),n); return i,np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n)+np.repeat(a,n)
def offset(k1,k2):
    i,j=near(k2,k1,-320,320); d=k2[j]-k1[i]; h,e=np.histogram(d,np.arange(-100,101,2)); s=np.convolve(h,np.ones(5),'same'); c=e[s.argmax()]+1; m=np.abs(d-c)<10; return (np.median(d[m]) if m.sum()>20 else 0.),d,s.max(),np.median(s)
if __name__=='__main__':
    r=int(sys.argv[1]); pl,wa,li,Q=load(r); print(r,'pulses of 7e12',round(Q,1),{BARS[i]:len(v[0]) for i,v in pl.items()})
    off=np.zeros((8,8)); ow=np.zeros((8,16)); wd=[]
    for i in range(8):
        k,t,E=pl[i]; m=(E>2)&(t<20)
        for j in range(8):
            if i//2==j//2: continue
            k2=pl[j][0][pl[j][2]>.8]; o,d,p,b=offset(k[m],k2); off[i,j]=o; s=np.abs(d-o)<40; h=np.histogram(d[s]-o,np.arange(-40,41,4))[0]; wd.append((BARS[i],BARS[j],round(float(o),1),h.tolist()))
        for g in wa:
            k2=wa[g][0][wa[g][2]>.5]; o,d,p,b=offset(k[m],k2); ow[i,g]=o
    for x in wd[:12]: print(x)
    print('wall offsets',ow.round(0).tolist()); np.savez(f'off_{r}.npz',off=off,ow=ow)
