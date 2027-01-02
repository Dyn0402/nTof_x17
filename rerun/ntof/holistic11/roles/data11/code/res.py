"""res.py -- capture cross sections of natural elements (G4NDL4.7.1, 0 K or room as stored), three strongest resonances between .5 eV and 20 keV, arrival time at 19.5 m. Fixed before the fine time spectrum is looked at -> res_list.csv, xs.npz"""
import zlib,glob,re,numpy as np,pandas as pd
G='/home/dylan/Software/geant4-11.4.3/share/Geant4/data/G4NDL4.7.1/Capture/CrossSection/'
AB={11:{23:1},12:{24:.79,25:.10,26:.11},13:{27:1},14:{28:.9223,29:.0467,30:.031},15:{31:1},16:{32:.95,33:.0075,34:.042},17:{35:.7576,37:.2424},19:{39:.9326,41:.0673},20:{40:.969,42:.0065,43:.00135,44:.0209},22:{46:.0825,47:.0744,48:.7372,49:.0541,50:.0518},23:{50:.0025,51:.9975},24:{50:.0434,52:.8379,53:.095,54:.0236},25:{55:1},26:{54:.0585,56:.9175,57:.0212,58:.0028},27:{59:1},28:{58:.6808,60:.2622,61:.0114,62:.0363,64:.0093},29:{63:.6915,65:.3085},30:{64:.4917,66:.2773,67:.0404,68:.1845,70:.0061},33:{75:1},35:{79:.5069,81:.4931},40:{90:.5145,91:.1122,92:.1715,94:.1738,96:.028},42:{92:.1453,94:.0915,95:.1584,96:.1667,97:.096,98:.2439,100:.0982},47:{107:.5184,109:.4816},48:{110:.125,111:.128,112:.241,113:.1223,114:.2873,116:.075},49:{113:.043,115:.957},50:{116:.1454,117:.0768,118:.2422,119:.0859,120:.3258,122:.0463,124:.058},51:{121:.5721,123:.4279},53:{127:1},55:{133:1},56:{134:.024,135:.066,136:.0785,137:.112,138:.717},62:{147:.15,149:.138,152:.267,154:.227},64:{155:.148,157:.1565,158:.248},72:{177:.186,178:.273,179:.136,180:.351},73:{181:1},74:{182:.265,183:.143,184:.306,186:.284},79:{197:1},80:{199:.169,200:.231,201:.132,202:.299},82:{204:.014,206:.241,207:.221,208:.524},83:{209:1}}
SYM=dict(zip([11,12,13,14,15,16,17,19,20,22,23,24,25,26,27,28,29,30,33,35,40,42,47,48,49,50,51,53,55,56,62,64,72,73,74,79,80,82,83],'Na Mg Al Si P S Cl K Ca Ti V Cr Mn Fe Co Ni Cu Zn As Br Zr Mo Ag Cd In Sn Sb I Cs Ba Sm Gd Hf Ta W Au Hg Pb Bi'.split()))
def rd(z,a):
    f=[x for x in glob.glob(G+f'{z}_{a}_*') if '_m' not in x]
    if not f: return None
    s=open(f[0],'rb').read(); s=zlib.decompress(s) if f[0].endswith('.z') else s; w=s.decode().split(); i=next(k for k in range(len(w)) if w[k].lstrip('-').isdigit() and k+1<len(w) and re.fullmatch(r'-?\d+',w[k+1]) and re.fullmatch(r'\d+',w[k+2]) and int(w[k+2])>20); n=int(w[i+2]); v=np.array(w[i+3:i+3+2*n],float).reshape(-1,2); return v
EG=np.geomspace(.01,3e5,200001); X={}; R=[]
for z,iso in AB.items():
    s=np.zeros(len(EG)); miss=0
    for a,f in iso.items():
        v=rd(z,a)
        if v is None: miss+=f; continue
        s+=f*np.interp(EG,v[:,0],v[:,1])
    X[SYM[z]]=s; d=np.log(EG[1]/EG[0]); w=int(np.log(1.1)/d/2); c=np.cumsum(s*d); I=np.zeros(len(s)); I[w:-w]=c[2*w:]-c[:-2*w]; base=np.interp(np.log(EG),np.log(EG)[::2000],np.array([np.median(s[max(0,i-6000):i+6000]) for i in range(0,len(s),2000)]))
    q=np.where((EG>.5)&(EG<2e4),s,0); 
    for k in range(3):
        j=q.argmax(); 
        if q[j]<3*base[j]: break
        R.append(dict(el=SYM[z],E_eV=EG[j],peak_b=s[j],integral_b=I[j],t_us=72.2985*19.5/EG[j]**.5,missing_iso=round(miss,3))); q[np.abs(np.log(EG/EG[j]))<.15]=0
R=pd.DataFrame(R); R.to_csv('res_list.csv',index=False,float_format='%.4g'); np.savez('xs.npz',EG=EG,**X); print(R.to_string())
