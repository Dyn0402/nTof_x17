"""cr2.py -- counts of A-C crossing candidates, windows ON / OFF (both topologies) / CTL, matched and mismatched place, by |s|"""
from lib import *
GC={'A':[-165,-75,31,121],'C':[163,76,-34,-122]}; SG={'A':(-1,1),'C':(1,-1)}
PG={'A':[-146,-74,20,117],'C':[145,75,-20,-114]}
def mask_probe(p,wx,px):
    m=np.zeros(len(wx),int)
    for g in range(4):
        for b in range(2):
            ok=(np.abs(wx-GC[p][g])<85)&(px*SG[p][b]>-35); m|=np.where(ok,1<<(2*g+b),0)
    return m
def mask_tag(a,x):
    m=np.zeros(len(x),int)
    for g in range(4): m|=np.where(np.abs(x-GC[a][g])<80,1<<g,0)
    return m
if __name__=='__main__':
    d=pd.read_parquet('cache/xall.parquet'); d=d[d.si.map({v:RUN[k] for k,v in SI.items()})>=84]
    for p in 'AC':
        q=(d.probe==p).to_numpy(); d.loc[q,'mp']=mask_probe(p,d.wx[q].to_numpy(),d.px[q].to_numpy()); d.loc[~q,'mt']=mask_tag(p,d.twx[~q].to_numpy())
    d['mp']=d.mp.astype(int); d['mt']=d.mt.astype(int)
    for w in ('on','off','ctl'): d['P_'+w]=(d['pb_'+w].astype(int)&d.mp)>0; d['N_'+w]=(d['pb_'+w]>0)&~d['P_'+w]; d['T_'+w]=(d['tb_'+w].astype(int)&d.mt)>0
    d['hit']=(d.dd<70)&(d.ot.abs()<600); d['j']=np.digitize(d.ms,E2)-1; d['far']=d.s.abs()>40
    d['fid']=(d.mx.abs()<150)&(d.my.abs()<140)&(d.wy.abs()<150)&(d.py.abs()<150); d.to_parquet('cache/xsel.parquet')
    if __name__=='__main__':
        for p in 'AC':
          for far in (True,False):
            print('probe',p,'far' if far else 'near')
            for c in (False,True):
                g=d[(d.probe==p)&d.fid&(d.far==far)&(d.ded==c)]; r=[]
                for j in range(len(E2)-1):
                    x=g[g.j==j]; on=x.T_on&x.P_on; onN=x.T_on&x.N_on; o1=x.T_on&x.P_off; o2=x.T_off&x.P_on; o1N=x.T_on&x.N_off; o2N=x.T_off&x.N_on
                    r.append(dict(lo=E2[j],on=on.sum(),hit=(on&x.hit).sum(),offT=o1.sum()*.04,offP=o2.sum()*.04,hoff=((o1|o2)&x.hit).sum()*.04,ctlT=(x.T_on&x.P_ctl).sum()/90,mis=onN.sum(),hmis=(onN&x.hit).sum(),offN=(o1N.sum()+o2N.sum())*.04))
                r=pd.DataFrame(r); r['f']=r.hit/r.on; print('ded' if c else 'par'); print(r.round(2).to_string())
    