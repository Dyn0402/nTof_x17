"""contra.py -- why holistic2 (role ephys, dca.py) found captures from the capsule = 0.9 x Geant4 and captrk 1.6-1.8. The SAME tracks and weights of ephys (stage3_r4 cache), counted with both definitions: distance to the leaning axis < 30 mm minus the level at 40-90 mm (ephys), and |px| < 40 mm minus the side band 60-120 mm (ref4b; captrk's template gives the same total). Then containment of each cut from simulated tracks. -> contra.csv"""
import os,sys; H=os.getcwd(); sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic2/ephys','/home/dylan/PycharmProjects/nTof_x17/ntof_calorimetry']; os.chdir('/media/ucla/work/ntof_pass2/holistic2/ephys'); src=open('dca.py').read().split("eb=lambda")[0]; exec(src.replace("'x_local','p0_y'","'x_local','y_local','tanx','tany','p0_y','tag','event_id','q_total'")); eb=lambda lo,hi:np.exp(-lo/T)-np.exp(-hi/T); R=[]
for a in 'AC':
    q=d[d.arm==a].copy(); px=q.x_local-239.6*q.tanx; q['px']=(px-np.median(px[(q.ms>40)&(q.dca_source_mm<30)])).abs(); q['W']=wt(q,a,40); q['one']=~q.sort_values('q_total',ascending=False).duplicated(['tag','event_id']).reindex(q.index); L=q[q.ms>=35]; q.dca_source_mm.pipe(lambda s:print(a,'late: dca median %.1f, share dca<30 %.3f, |px|<40 %.3f'%(s[q.ms>40].median(),(s[q.ms>40]<30).mean(),(q.px[q.ms>40]<40).mean())))
    for lo,hi in ((3,5),(5,8),(8,12)):
        z=q[(q.ms>=lo)&(q.ms<hi)]; w=wt(z,a,lo); 
        def est(sig,side,k,g=None):
            S=lambda t,ww:np.array([ww[sig(t)].sum(),ww[side(t)].sum()]); n=S(z,w); V=S(z,w**2)
            # late part: 12B (lifetime fixed) + constant fitted to the same two counts in 8 slices
            FB=[(26,30),(30,35),(35,40),(40,47),(47,55),(55,64),(64,74)]; y=[];e=[]
            for l_,h_ in FB: t=q[(q.ms>=l_)&(q.ms<h_)]; y.append(S(t,t.W.to_numpy())); e.append(S(t,t.W.to_numpy()**2)**.5)
            y,e=np.array(y),np.array(e); lt=[];cst=[]
            for j in (0,1): M=np.array([[eb(l_,h_),h_-l_] for l_,h_ in FB])/e[:,j,None]; x=np.linalg.lstsq(M,y[:,j]/e[:,j],rcond=None)[0]; lt.append(x[0]*eb(lo,hi)+x[1]*(hi-lo)); cst.append(x[1])
            lt=np.array(lt); old=S(L,L.W.to_numpy())*eb(lo,hi)/eb(35,74); c=n-lt; o=n-old; return c[0]-k*c[1],o[0]-k*o[1],np.sqrt(V[0]+k*k*V[1]),n[0],old[0],lt[0],k*o[1]
        A=est(lambda t:(t.dca_source_mm<30).to_numpy(),lambda t:t.dca_source_mm.between(40,90).to_numpy(),3/5); B_=est(lambda t:(t.px<40).to_numpy(),lambda t:t.px.between(60,120).to_numpy(),40/60)
        R.append(dict(arm=a,lo=lo,hi=hi,dca30=A[1],dca30_newlate=A[0],e_dca=A[2],px40=B_[1],px40_newlate=B_[0],e_px=B_[2],in_dca=A[3],b12_old_dca=A[4],b12_new_dca=A[5],under_dca=A[6],in_px=B_[3],b12_old_px=B_[4],b12_new_px=B_[5],under_px=B_[6]))
R=pd.DataFrame(R); os.chdir(H); R.to_csv('contra.csv',index=False); pd.set_option('display.width',250); print(R.round(3).to_string())
P=pd.read_csv('../captrk/peak.csv')
for a in 'AC':
    for lo,hi,c in ((3,5,'par'),(5,8,'par'),(8,12,'both')): u=P[(P.arm==a)&(P.cls==c)&(P.lo>=lo)&(P.hi<=hi)]; print(a,lo,hi,'captrk template total %.3f  prediction x1.16 %.3f'%(u.caps.sum(),u.pred.sum()*1.16))
