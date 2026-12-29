"""wfit.py -- data(t) = P x prompt + W x wandered + edge; per target and energy window and with shared W. Prompt/wandered = Geant4 clusters with delay below/above the cut. -> wfit.csv"""
import os,sys,io,contextlib; R4='/media/ucla/work/ntof_pass2/holistic4/'; os.chdir(R4+'response'); src=open('early2.py').read(); src=src[:src.index('MS={n:')].replace("H=os.getcwd()+'/'",f"H='{R4}response/'"); exec(src); os.chdir('/media/ucla/work/ntof_pass2/holistic5/slow')
Z=np.load(R4+'moder/cube.npz'); T=Z['T']; L_SIM,L_TRUE=19.50,19.66
WN=dict(soft=(1,1.75,0,3),step=(1.75,2.5,3,6),e25_3=(2.5,3,6,8),hard=(3,7,8,24)); PERS=('none','B4C','3He')
def split(p,cut,clock=True,nrep=6):
    """[window][prompt/wandered][time] sum of weights and of squares"""
    x=X[p]; rng=np.random.default_rng(4); tof=72.2985*19.5/np.sqrt(x['E0'])*1e-3; dl=x['ms']-tof; ms=x['ms']+(tof*(L_TRUE/L_SIM-1) if clock else 0); O={k:np.zeros((2,2,8,len(T)-1)) for k in WN}
    for i,b in enumerate(BARS):
        q=np.flatnonzero((x['arm']=='DBAC'.index(b[0]))&(x['p'][:,int(b[1])-1]>1e-3)); e=x['p'][q,int(b[1])-1]; w=x['w'][q]*np.where(x['kind'][q]==1,LU[x['Z'][q],np.minimum((e*2).astype(int),23)],1.); far=dl[q]>cut
        for _ in range(nrep):
            s=smear(e,rng.normal(size=len(e)),*RP.ab(b))
            for k,(lo,hi,_1,_2) in WN.items():
                for c in(0,1): m=(s>=lo)&(s<hi)&(far==c); O[k][0,c,i]+=np.histogram(ms[q][m],T,weights=w[m])[0]/nrep; O[k][1,c,i]+=np.histogram(ms[q][m],T,weights=w[m]**2)[0]/nrep
    return O
bi=lambda arms:[i for i,b in enumerate(BARS) if b[0] in arms]
def D(p,k,arms='ABCD'):
    u,v=WN[k][2:]; I=bi(arms); E='E_3He' if p=='3He' else 'E_none'; s=lambda n,i:Z[n][i][I][:,:,u:v].sum((0,2)); d=Z[f'D_{p}_0'][I][:,:,u:v].sum((0,2)); return d,Z[f'V_{p}_0'][I][:,:,u:v].sum((0,2))+(.02*d)**2,s(E,0),s(E,1)
def lsq(d,v,A,vA,it=3):
    a=np.ones(len(A))
    for _ in range(it): s=np.sqrt(v+(a[:,None]**2*vA).sum(0)); B=A/s; C=np.linalg.inv(B@B.T); a=C@B@(d/s)
    return a,C,(((d-a@A)/s)**2).sum()
if __name__=='__main__':
    R=[]
    for cut in(1.,2.):
        SP={p:split(p,cut) for p in PERS}
        for arms in('ABCD','AC','BD') if cut==2. else('ABCD',):
            for p in PERS:
                for k in WN:
                    d,v,e,ve=D(p,k,arms); O=SP[p][k][:,:,bi(arms)].sum(2); a,C,c=lsq(d-e,v+ve,O[0],O[1]); y=(d-e); g=O[0].sum(0); f=(y*g/(v+ve+O[1].sum(0))).sum()/(g*g/(v+ve+O[1].sum(0))).sum(); c1=((y-f*g)**2/(v+ve+f*f*O[1].sum(0))).sum()
                    R.append(dict(cut=cut,arms=arms,per=p,win=k,P=a[0],eP=C[0,0]**.5,W=a[1],eW=C[1,1]**.5,chi2=c,ndf=7,one=f,chi2_one=c1,ratio=' '.join(f'{q:.2f}' for q in y/(a@O[0])),raw=' '.join(f'{q:.2f}' for q in y/g)))
    R=pd.DataFrame(R); R.to_csv('wfit.csv',index=False); pd.set_option('display.width',260); pd.set_option('display.max_colwidth',60); print(R.round(2).to_string())
