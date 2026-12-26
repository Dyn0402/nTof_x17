"""scalib.py A|C N -- how much must the prompt sharing in y vary to give the measured misfit?  Simulated lone electrons digitised with sigma_p0_y drawn per event, reconstructed with the bundle's 0.30 mm; misfit = sqrt(chi2/dof - 0.8) / y charge x 1000 (constant with charge in the data). -> scalib_{arm}.csv"""
import os,sys,pickle; Qd='/media/ucla/work/ntof_pass2/holistic2/csecond/'; arm,N=sys.argv[1],int(sys.argv[2]); os.environ['CSBASE']='/media/ucla/work/ntof_pass2/overlay_runs/'; sys.path.insert(0,Qd); from dgc2 import *; from wft import model as wm
def _elec(steps,rng,v,hyper,_e=DG.electrons):      # prompt width of the y view = SIGY[0]; x keeps the bundle's
    r0=rng.bit_generator.state; a=_e(steps,rng,v,hyper)
    if a is None or SIGY[0] is None: return a
    rng.bit_generator.state=r0; b=_e(steps,rng,v,{**hyper,'sigma_p0':SIGY[0]}); a['v']=b['v']; return a
SIGY=[None]; DG.electrons=_elec
D=P+'/holistic/digi/'; Z=pickle.load(open(D+f'overlay_{arm}.pkl','rb')); s=pd.read_parquet(D+f'sel_{arm}.parquet'); s=s[s.kind=='lone_p'].iloc[-12000:-12000+N]; x=pd.read_parquet(D+f'steps_{arm}.parquet'); k=x.key.to_numpy(); pin,res,v=pins(arm); init(SIMB[arm],Z['state'],arm); H0=dict(wm.HYPER); out=[]
Q=lambda c,q:np.percentile(np.sqrt(np.maximum(c-.8,0))/q*1000,[16,50,84]).round(3)
e=pd.read_parquet(O+f'ev_{arm}.parquet',columns=['n','chi2dof_x','chi2dof_y','x_q_sum','y_q_sum']); e=e[(e.n==1)&(e.y_q_sum>1500)&(e.x_q_sum>1500)]; print(arm,'data y',Q(e.chi2dof_y,e.y_q_sum),'x',Q(e.chi2dof_x,e.x_q_sum)); out.append(dict(arm=arm,sigma='data',**dict(zip(('y16','y50','y84'),Q(e.chi2dof_y,e.y_q_sum))),one=np.nan,q=e.y_q_sum.median()))
for nm,(lo,hi) in {'0.30 fixed':(.3,.3),'0.10-0.40':(.1,.4),'0.05-0.30':(.05,.3),'0.05-0.15':(.05,.15),'0.10-0.55':(.1,.55)}.items():
    R=[]; rs=np.random.default_rng(8)
    for q in s.itertuples():
        i,j=np.searchsorted(k,[q.key,q.key+1]); rng=np.random.default_rng(int(q.key)); o=Z['events'][rng.integers(len(Z['events']))]; SIGY[0]=rs.uniform(lo,hi)
        W=DG.digitise_event(x.iloc[i:j][['u','v','w','edep','time']].reset_index(drop=True),o,pin[int(o['ftst_x'])]+float(rng.choice(res)),ADC[arm],1/(1+YX[arm]),v,np.random.default_rng(int(rng.integers(1<<31)))); r=DG.reco_event(1,W,dict(x=int(o['ftst_x']),y=int(o['ftst_y']))); g=good(r['cand']) if r else []; R.append((len(g),g[0][1]['chi2']/g[0][1]['dof'],g[0][1]['q_sum']) if g else (0,np.nan,np.nan))
    R=np.array(R); m=R[:,2]>1500; y=Q(R[m,1],R[m,2]); print(arm,nm,'n',m.sum(),'misfit y',y,'one good track %.3f'%(R[:,0]==1).mean(),flush=True); out.append(dict(arm=arm,sigma=nm,y16=y[0],y50=y[1],y84=y[2],one=(R[:,0]==1).mean(),q=np.nanmedian(R[m,2])))
pd.DataFrame(out).to_csv(O+f'scalib_{arm}.csv',index=False)
