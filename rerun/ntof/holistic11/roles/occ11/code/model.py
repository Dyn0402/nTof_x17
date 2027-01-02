"""model.py -- puts everything together per time bin: anchor factors, occupancy per drift window, signal, internal pairs, accidental pairs, protons needed. -> occupancy.csv, sb.csv, inputs.csv"""
from occlib import *; import signal_occ as so, json
TB=np.array([1,1.42,2.6,4.5,7,10,15,22,33,50,100,200,400,1000.]); nb=len(TB)-1; DT=np.diff(TB); WIN=.80; TAU=.010; PULSES=1.68e18/7e12     # drift window (mean A, C, D) us; coincidence +-5 ns
H_=pd.read_csv('../trk_h.csv'); O_=pd.read_csv('../occ_h.csv'); O_=O_[O_.t0>=1].reset_index(drop=True); On=pd.read_csv('../occ_n.csv'); On=On[On.t0>=1].reset_index(drop=True)
c=pd.read_csv(H+'holistic8/early/coinc_224570.csv'); c=c[c.cls=='ded']
def reb(x,col):          # measured table in the bins of this study, rate averaged over the overlap
    return np.array([(x[col]*np.clip(np.minimum(x.t1,b)-np.maximum(x.t0,a),0,None)).sum()/(b-a) for a,b in zip(TB[:-1],TB[1:])])
wM=np.mean([reb(c[c.what=='arm '+a],'wall') for a in 'ABCD'],0); tM=np.mean([reb(c[c.what=='arm '+a],'all') for a in 'ABCD'],0); two=sum(reb(c[c.what==p],'all') for p in('AC','BD','AB','BC','CD','AD'))
# --- electrons: anchor = measured wall rate / simulated wall rate
Fw=wM/H_.wall.to_numpy(); eFw=Fw*H_.e_wall/H_.wall
# --- heavy recoils: charge of room10 (high statistics) / charge and strips per recoil of this study; anchor = bare strip
st=pd.read_csv('../strip_anchor.csv'); rec=pd.read_csv('../recoil.csv').iloc[0]
qs=np.array([(st.sim_mean*np.clip(np.minimum(st.t1,b)-np.maximum(st.t0,a),0,None)).sum()/(b-a) for a,b in zip(TB[:-1],TB[1:])]); qm=np.array([(st.meas_med*np.clip(np.minimum(st.t1,b)-np.maximum(st.t0,a),0,None)).sum()/(b-a) for a,b in zip(TB[:-1],TB[1:])])
el=(O_['e cross']+O_['e short']).to_numpy(); ee=np.hypot(O_['e_e cross'],O_['e_e short']).to_numpy(); qe=rec.q_el*el
rr=np.where(TB[1:]<=7,np.clip(qs-qe,0,None)/rec.q,0); Fr=np.where(TB[1:]<=7,np.clip(qm/np.maximum(qs,1),1,None),1.)
k_=(TB[:-1]>=4.5)&(TB[1:]<=50); I=lambda v:(v*DT)[k_].sum(); F0=I(wM)/I(H_.wall.to_numpy()); eF0=F0*((H_.e_wall.to_numpy()*DT)[k_]**2).sum()**.5/I(H_.wall.to_numpy()); k4=TB[:-1]>=4.5; rt=(el0:=(O_['e cross']+O_['e short']).to_numpy())
rat=lambda k:(rt*DT)[k].sum()/(H_.wall.to_numpy()*DT)[k].sum(); R0=rat(k4); print('electron tracks per wall hit: 4.5-50 us %.2f, 50-1000 us %.2f, used %.2f'%(rat(k_),rat(TB[:-1]>=50),R0)); Fe=np.where(k4,wM*R0/rt,F0)      # from 4.5 us: electrons = measured wall rate x simulated tracks per wall hit
pM=dict(a=6.5); pS=(O_.pl1.to_numpy()*DT); e_=(O_.e_pl1.to_numpy()*DT); kk=(TB[:-1]>=4.5)&(TB[1:]<=22); print('wall factor 4.5-50 us %.2f +- %.2f'%(F0,eF0),' plastic > 1 MeV 4.5-22 us sim %.2f +- %.2f, 10-22 us %.2f +- %.2f'%(pS[kk].sum()/17.5,(e_[kk]**2).sum()**.5/17.5,pS[5:7].sum()/12,(e_[5:7]**2).sum()**.5/12))
OC=[]
for i in range(nb):
    r=dict(t0=TB[i],t1=TB[i+1],el_sim=el[i],e_el=ee[i],F_el=Fe[i],rec_sim=rr[i],F_rec=Fr[i])
    for k,fe,fr in(('lo',1.,1.),('mid',Fe[i],min(Fr[i],4.)**.5 if Fr[i]>1 else 1.),('hi',1.3*Fe[i],Fr[i])):
        ne,nr=el[i]*fe*WIN,rr[i]*fr*WIN; occ=(ne*O_.strips_x[i]+nr*rec.strips)/512; r['n_'+k]=ne+nr; r['strip_'+k]=1-np.exp(-occ); r['voxel_'+k]=1-np.exp(-occ*.1/WIN)        # strip x 100 ns cell
        r['clean_'+k]=np.exp(-(ne*(O_.strips_x[i]+25)+nr*(rec.strips+25))/512)**2        # no other track on the strips of a 25-strip electron track, both views
    OC.append(r)
OC=pd.DataFrame(OC); OC.to_csv('../occupancy.csv',index=False)
# --- signal: captures per time bin with the G4 gas path
S=so.S; E=so.c; n=so.N*so.NP; t=S.tof(E); ab=1-np.exp(-so.snp(E)*so.nd*so.L); fac=n*ab/so.snp(E)*1e-6; cap=fac*(S.e1(E)+S.m1(E)); HY,_,_=S.hyp(E)
A2=pd.read_csv('../accept2.csv'); aX=A2[(A2['sample']=='X17')&A2.step.str.contains('12 mrad')].iloc[0]; aI=A2[(A2['sample']!='X17')&A2.step.str.contains('12 mrad')].iloc[0]; mix=pd.read_csv('../mix.csv').iloc[0]; EF=np.array([.889,.2,.854,.630])
fT=json.load(open('../point.json'))
SB=[]
for i in range(nb):
    k=(t>=TB[i])&(t<TB[i+1]); c_=cap[k].sum(); r=dict(t0=TB[i],t1=TB[i+1],captures=c_,X_atomki=(fac*HY['ATOMKI'])[k].sum(),X_table=(fac*HY['table'])[k].sum(),ipc=c_*2.13e-3)
    r['S_atomki']=r['X_atomki']*aX.in100_140/1e3; r['S_table']=r['X_table']*aX.in100_140/1e3; r['B_ipc']=r['ipc']*.1505*aI.in100_140/1e3
    for nm,fac_t,fac_w in(('lo',.4,.7),('mid',1.,1.),('hi',2.,1.4)):
        tr=(tM[i] if TB[i]>=4.5 else tM[4]*1.)*fT['trig']*fac_t; w=(wM[i] if TB[i]>=4.5 else max(wM[i],wM[3]))*.09*fac_w     # pointing triggers, pointing wall tracks, per us and arm
        r['B_acc_'+nm]=12*tr*w*TAU*DT[i]*PULSES*mix.f_vertex_100_140*(EF.sum()**2-(EF**2).sum())/12
    SB.append(r)
SB=pd.DataFrame(SB); A1=pd.read_csv('../accept.csv'); f=lambda a:float(A1[(A1['sample']==a)&A1.sel.str.startswith('S2')&(A1.angle=='100-140')].per1000.iloc[0])
gX,gI=f('X17')/aX.in100_140,f('IPC E1 > 90 deg')/aI.in100_140; eB=(EF.sum()**2-(EF**2).sum())/12; SB['gain_ideal_X']=gX; SB.to_csv('../sb.csv',index=False)
need=lambda S,B:max(9*B/S**2,3/S)      # Z >= 3 and at least 3 events
W={f'{a:g}-{b:g}':(SB.t0>=a)&(SB.t1<=b) for a,b in((1,1.42),(1,2.6),(1.42,4.5),(2.6,15),(4.5,50),(50,1000),(1,1000))}; Q=[]
for w,k in W.items():
    for st_ in('atomki','table'):
        S_,I_,A_=SB['S_'+st_][k].sum(),SB.B_ipc[k].sum(),SB.B_acc_mid[k].sum(); g=(lambda s,i,a:(s,i,a,need(s,i+a)))
        for det,(s,i_,a) in dict(measured=(S_,I_,A_),ideal=(S_*gX,I_*gI,A_/eB)).items():
            Q.append(dict(window=w,strength=st_,detector=det,S=s,B_ipc=i_,B_acc=a,Z=s/np.sqrt(i_+a),x_needed=need(s,i_+a),x_lo=need(s,i_+a*(SB.B_acc_lo[k].sum()/A_)),x_hi=need(s,i_+a*(SB.B_acc_hi[k].sum()/A_)),x_no_acc=need(s,i_),x_no_bg=3/s,acc_reduction_to_ipc=a/i_))
Q=pd.DataFrame(Q); Q.to_csv('../needed.csv',index=False); pd.set_option('display.width',250); print('F wall',Fw.round(2)); print(OC.round(3).T.to_string()); print(SB.T.to_string(float_format=lambda x:f'{x:.3g}')); print(Q.to_string(float_format=lambda x:f'{x:.3g}')); print('sums',SB[[c for c in SB if c[:2] in('S_','B_','X_')]].sum().round(3).to_dict(),'measured two-arm triggers/us',two.round(2))
