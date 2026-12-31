"""lu114: photon weights right/Geant4 11.4.3 per element and deposit, made as fold.py made right/11.2.1"""
import os,re; os.chdir('/media/ucla/work/ntof_pass2/holistic3/xs/cap'); import sys; sys.path.insert(0,'.')
s=open('fold.py').read(); s=s[:s.index('rows=[]; RW=[]')]; exec(s)
D_='/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/'; O=[]; F=[]
for z in SY:
    g2=g4(D_+'o112',z)[0]; g3=g4(D_+'o114',z)[0]; ha,hb,src=right(z); da,d2,d3=[cnt(h,sm=False) for h in(ha,g2,g3)]
    f=dict(Z=z)
    for w in W: f[w+'2'],f[w+'3'],f[w+'R']=[cnt(h)[win[w]].sum() for h in(g2,g3,ha)]
    F.append(f)
    for k in range(24): a,b,c=[d[5*k:5*k+5].sum() for d in(da,d2,d3)]; one=z in(1,13,82); O.append(dict(Z=z,lo=k*.5,right=a,g2=b,g3=c,w2=1. if one else a/b if b>2e-4 else np.nan,w3=1. if one else a/c if c>2e-4 else np.nan))
O=pd.DataFrame(O); ref=pd.read_csv('reweight_capture.csv'); print('repeat of the old table, max dev',np.nanmax(abs(O.w2.to_numpy()/ref.weight.to_numpy()-1))); M='/media/ucla/work/ntof_pass2/holistic10/refroom10/'; O.to_csv(M+'lu114.csv',index=False); F=pd.DataFrame(F).set_index('Z'); F['F_hard2']=F.hardR/F.hard2; F['F_hard3']=F.hardR/F.hard3; F['F_soft2']=F.softR/F.soft2; F['F_soft3']=F.softR/F.soft3; F['hs3/hs2']=(F.hard3/F.soft3)/(F.hard2/F.soft2); F.to_csv(M+'folded.csv'); print(F.iloc[:,6:].round(2).to_string())
