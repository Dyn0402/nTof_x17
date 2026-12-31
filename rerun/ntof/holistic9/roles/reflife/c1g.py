"""c1g.py -- (4) gain from cosmics above 14 MeV (12B ends at 13.4): beam windows (30-54, 54-79 ms), windows without protons of beam runs (split by time since the last pulse), against beam-off runs. ML in g on 14-45 MeV of the beam-side histogram, absolute normalisation by live time."""
from com import *; import os; os.chdir('/media/ucla/work/ntof_pass2/holistic2/lifetime'); sys.path.insert(0,'.'); from ev import E_of,mV_of,K,F,C
Z=pd.read_parquet('/media/dylan/data/x17/holistic2/ref_life/zero.parquet'); Z=Z[Z.t<80]; Z['n']=Z.groupby(['run','b']).E.transform('size'); O=B.zo; TO=B.TOFF
A=B.W; zb=A[A.beam&~(A.q>.1)&(A.ps>1.7e9)&A.run.isin(B.RUN)&~A.run.isin(B.BAD)]; bad=Z[Z.n>12][['run','b']].drop_duplicates(); zb=zb.merge(bad,on=['run','b'],how='left',indicator=True); zb=zb[zb._merge=='left_only'].drop(columns='_merge'); jj=np.searchsorted(T,zb.ps); zb['la']=zb.ps-T[np.maximum(jj-1,0)]; zb['nx']=T[np.minimum(jj,len(T)-1)]-zb.ps; zb=zb[(zb.nx>.09)&(zb.la>1.)]
z=Z[Z.beam].merge(zb[['run','b','la']],on=['run','b'])
D='/media/dylan/data/x17/holistic2/lifetime/ev/'; X=[]
for r in B.RUN:
    q=np.load(f'{D}{r}.npz')['T']; q=q[(q['ctl']==0)&(q['E']>12)&(q['t']>=30)&(q['t']<79)]; X.append(np.rec.fromarrays([np.full(len(q),r),q['b'],q['t'],q['a']*2+q['bar'],q['E']],names='run,b,t,i,E'))
X=np.concatenate(X); kk=X['run'].astype('i8')*100000+X['b']; X=X[np.isin(kk,key)]
ED=np.array([14,16,18,20,23,26,30,35,45.]); G=np.arange(.85,1.25,.005)
def gain(i,Eb,live,lo=14.):
    a,b=i//2,i%2; e=O.E.to_numpy()[O.i.to_numpy()==i]; mv=mV_of(a,b,e); lim=.97*K[a,b]*F[a,b]/C[a,b] if C[a,b]>0 else 1e9; ed=ED[ED>=lo]; mE=mV_of(a,b,ed); h=np.histogram(mV_of(a,b,Eb),mE)[0]; L=[]
    for g in G: m=np.histogram(mv*g,mE)[0]*live/TO; m=np.maximum(m,.3); r=live/TO; L.append(2*(m-h+h*np.log(np.maximum(h,1)/m)).sum())
    # smooth parabola around min; error enlarged for beam-off statistics
    L=np.array(L); p=np.polyfit(G,L,4); gg=np.linspace(.86,1.24,2000); y=np.polyval(p,gg); k=y.argmin(); s=(gg[y<y[k]+1]); return gg[k],(s.max()-s.min())/2*np.sqrt(1+live/TO),L.min()
NN=['A1','A2','B1','B2','C1','C2','D1','D2']; nw=len(W); print('live s: beam windows',nw*.049,'zero windows',len(zb)*.08,'beam-off',TO)
for i in (range(8) if len(sys.argv)<2 else []):
    o=[gain(i,X['E'][(X['i']==i)],nw*.049)]+[gain(i,X['E'][(X['i']==i)&(X['t']>=u)&(X['t']<v)],nw*(v-u)*1e-3) for u,v in((30,54),(54,79))]+[gain(i,z.E.to_numpy()[z.i.to_numpy()==i],len(zb)*.08)]
    for u,v in((1,5),(5,1e9)): m=(z.la>=u)&(z.la<v)&(z.i==i); o.append(gain(i,z.E.to_numpy()[m],((zb.la>=u)&(zb.la<v)).sum()*.08))
    print(NN[i],' '.join('%.3f+-%.3f(%.0f)'%q for q in o),flush=True)
print('C1 zero windows: compare with g=1.108 and .987, by threshold')
for lo in(8.,10.,14.):
    edz=np.array([lo,45.]) if lo<14 else None
    for ia in(4,0,5):
        e=O.E.to_numpy()[O.i.to_numpy()==ia]; mv=mV_of(ia//2,ia%2,e); 
        for l,m in(('all',z.la>0),('la>5',z.la>5)):
            q=zb.la>5 if l!='all' else zb.la>0; lv=q.sum()*.08; n=((z.i==ia)&m&(z.E>=lo)).sum(); print(NN[ia],lo,l,'seen',n,'expected g=1:%.1f g=1.05:%.1f g=1.108:%.1f'%tuple((mv*g>=mV_of(ia//2,ia%2,lo)).sum()*lv/TO for g in(1,1.05,1.108)))
print('C1 beam windows >=14 MeV, by class and history')
for l,s in(('par',W.cl==0),('ded',W.cl==1),('pulse 1.2 s before',W.l1>.2),('none 1.2+2.4 s before',(W.l1<.05)&(W.l2<.05))):
    kx=key[s.to_numpy()]; q=X[np.isin(X['run'].astype('i8')*100000+X['b'],kx)]; print(l,'C1 %.3f+-%.3f'%gain(4,q['E'][q['i']==4],s.sum()*.049)[:2])
