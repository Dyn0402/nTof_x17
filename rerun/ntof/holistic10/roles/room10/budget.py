"""budget.py -- from the page's 3He share and aluminium captures to the new ones -> budget.csv"""
import pandas as pd
al0,he0=6689.45,.3626; pAl,pHe=1.0349,1.0376; al,he=5967.4,.3236
R=[('page (final place, free hydrogen, beam starts 15 cm above the capsule)',al0,he0),('same Geant4 at the place that was simulated (first fit)',al0/pAl,he0/pHe),('hydrogen of the resin bound (ref7: .97, .963)',al0/pAl*.97,he0/pHe*.963),('exit window and air (measured in my own runs: .969+-.011, .978+-.007)',al0/pAl*.97*.969,he0/pHe*.963*.978),('ROOM1231, as simulated',al,he),('ROOM1231, moved to the final place',al*pAl,he*pHe),('the same, without window and air (if the flux file is valid at the target)',al*pAl/.969,he*pHe/.978)]
d=pd.DataFrame(R,columns=['step','al_captures_3_16ms','he3_share_8_25ms']); d['al/page']=d.iloc[:,1]/al0; d['he/page']=d.iloc[:,2]/he0; d['tracks_ratio']=1.10*al0/d.iloc[:,1]; d.to_csv('budget.csv',index=False); print(d.round(3).to_string())
